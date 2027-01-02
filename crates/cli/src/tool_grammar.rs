//! GBNF generation for `tool_choice` tool calls over the dialect's tool-call delimiters,
//! built with the JSON-Schema converter so parameter values reuse its hardened budgets,
//! `$ref` resolution, and GBNF formatting.
//!
//! The grammar for one tool call wraps its argument sequence in the dialect's open and
//! close tags. Required parameters (named by the schema's `required` array) appear in
//! declaration order; optional parameters repeat in any order. A parameter schema that
//! can produce a string (`SchemaInfo::resolves_to_string`) renders as raw text — a
//! `const`/`enum` string schema becomes literal alternatives, anything else
//! string-producing becomes a rule matching any text that never completes the value's
//! close tag — because the server's tool-call parser reads string parameter bodies raw,
//! without stripping JSON quoting. Every other value schema is converted as JSON text. A
//! tool whose `parameters` are absent or carry no properties and no
//! `additionalProperties: false` additionally accepts arbitrary parameter tags, so
//! parameterless tool stubs take any arguments.

use std::collections::BTreeSet;
use std::sync::Arc;

use serde_json::Value;

use crate::chat::{ToolCallBodyFormat, ToolCallGrammar};
use crate::json_schema::{
    GrammarBuilder, GrammarOptions, JsonSchemaError, OrderedJson, SchemaInfo, build_grammar,
    class_escape, gbnf_format_literal,
};

/// Upper bound on the number of tool declarations a single tool-call grammar may cover,
/// so an oversized `tools` array fails fast as a request error.
pub(crate) const MAX_TOOL_GRAMMAR_TOOLS: usize = 256;

/// Builds the GBNF text for tool calls over `tools`, restricted to the function names in
/// `allowed` (every entry must name a declared function tool).
///
/// `parallel` allows one or more calls (separated by whitespace); otherwise exactly one.
/// `think_close` is set only for an eager grammar whose render already opened a reasoning
/// block: the root first matches the rest of the reasoning block and its close tag, so a
/// reasoning budget that forces the close tag satisfies the grammar too.
pub(crate) fn build_tool_call_grammar(
    tools: &[Value],
    allowed: &[String],
    tool_grammar: &ToolCallGrammar,
    parallel: bool,
    think_close: Option<&str>,
) -> Result<String, String> {
    if allowed.len() > MAX_TOOL_GRAMMAR_TOOLS {
        return Err(format!(
            "invalid tool grammar: tools exceeds the {MAX_TOOL_GRAMMAR_TOOLS}-tool limit"
        ));
    }
    let body = tool_grammar.body();
    let open_tag = tool_grammar.open_tag();
    let close_tag = tool_grammar.close_tag();
    build_grammar(
        |builder| {
            let mut call_rules = Vec::with_capacity(allowed.len());
            for (idx, name) in allowed.iter().enumerate() {
                builder.check_budget()?;
                let function = function_tool(tools, name).ok_or(JsonSchemaError {
                    message: format!("tool `{name}` is not declared"),
                })?;
                let args_part = match add_tool_rule(builder, idx, name, function, body)
                    .map_err(|message| JsonSchemaError { message })?
                {
                    Some(rule) => format!(" {rule}"),
                    None => String::new(),
                };
                let wrapped = match *body {
                    ToolCallBodyFormat::TaggedFunction {
                        function_open_prefix,
                        function_open_suffix,
                        function_close,
                        ..
                    } => format!(
                        "{open} \"\\n\"? {fn_open} {name_lit} {fn_suf}{args_part} \"\\n\"? \
                         {fn_close} \"\\n\"? {close}",
                        open = gbnf_format_literal(open_tag),
                        fn_open = gbnf_format_literal(function_open_prefix),
                        name_lit = gbnf_format_literal(name),
                        fn_suf = gbnf_format_literal(function_open_suffix),
                        fn_close = gbnf_format_literal(function_close),
                        close = gbnf_format_literal(close_tag),
                    ),
                    ToolCallBodyFormat::BareNameKeyValue { .. } => format!(
                        "{open} {name_lit}{args_part} \"\\n\"? {close}",
                        open = gbnf_format_literal(open_tag),
                        name_lit = gbnf_format_literal(name),
                        close = gbnf_format_literal(close_tag),
                    ),
                };
                call_rules.push(builder.add_rule(&format!("tool-{idx}-call"), &wrapped));
            }
            let calls = if call_rules.len() == 1 {
                call_rules.remove(0)
            } else {
                format!("( {} )", call_rules.join(" | "))
            };
            let tool_calls = if parallel {
                builder.add_rule("tool-calls", &format!("{calls} ( space {calls} )*"))
            } else {
                builder.add_rule("tool-calls", &calls)
            };
            let root = match think_close {
                Some(tag) => {
                    let until = add_until_rule(builder, "until-think-close", tag)
                        .map_err(|message| JsonSchemaError { message })?;
                    format!(
                        "{until} {think_lit} space {tool_calls} space",
                        think_lit = gbnf_format_literal(tag),
                    )
                }
                None => format!("space {tool_calls} space"),
            };
            builder.add_rule("root", &root);
            Ok(())
        },
        GrammarOptions::default(),
    )
    .map_err(|err| tool_grammar_error("tool grammar", None, err))
}

/// Builds the GBNF text for a JSON schema when the chat render already opened a reasoning
/// block (`started_in_think == true`): the root matches any reasoning text through
/// `think_close` and then the schema body (`{until} {think_lit} {body_rule}`), so a reasoning
/// budget (including `reasoning_budget_tokens: 0`) that forces `think_close` satisfies the
/// grammar.
pub(crate) fn build_json_schema_grammar_with_think_close(
    schema: &OrderedJson,
    think_close: &str,
) -> Result<String, String> {
    build_grammar(
        |builder| {
            let mut copy = schema.clone();
            builder.resolve_refs_scoped(&mut copy, "schema-root")?;
            let body_rule = builder.add_schema("schema-root", &copy, 0)?;
            let until = add_until_rule(builder, "until-think-close", think_close)
                .map_err(|message| JsonSchemaError { message })?;
            let root = format!(
                "{until} {think_lit} {body_rule}",
                think_lit = gbnf_format_literal(think_close),
            );
            builder.add_rule("root", &root);
            Ok(())
        },
        GrammarOptions::default(),
    )
    .map_err(|err| format!("invalid json_schema: {err}"))
}

/// Finds the function tool named `name` in `tools` (either the OpenAI wrapper shape
/// `{"type":"function","function":{..}}` or a bare function object).
fn function_tool<'a>(tools: &'a [Value], name: &str) -> Option<&'a Value> {
    tools.iter().find_map(|tool| {
        let function = tool.get("function").unwrap_or(tool);
        let func_name = function.get("name").and_then(Value::as_str)?;
        (func_name == name).then_some(function)
    })
}

/// Adds the argument-sequence rule for one tool and returns its rule name, or `None`
/// when the tool accepts zero parameters (`properties` empty and
/// `additionalProperties: false`).
fn add_tool_rule(
    builder: &mut GrammarBuilder<'_>,
    idx: usize,
    name: &str,
    function: &Value,
    body: &ToolCallBodyFormat,
) -> Result<Option<String>, String> {
    let mut params = match function.get("parameters") {
        None | Some(Value::Null) => OrderedJson::Object(Arc::new(Vec::new())),
        Some(value) if value.is_object() => OrderedJson::from_serde_value(value, 0)
            .map_err(|err| tool_grammar_error(&format!("tool `{name}` parameters"), None, err))?,
        Some(_) => return Err(format!("tool `{name}` parameters must be a JSON object")),
    };
    GrammarBuilder::validate_keyword_types(&params)
        .map_err(|err| tool_grammar_error(&format!("tool `{name}` parameters"), None, err))?;
    let scope = format!("tool-{idx}");
    builder
        .resolve_refs_scoped(&mut params, &scope)
        .map_err(|err| {
            tool_grammar_error(&format!("tool `{name}` parameters"), Some(&scope), err)
        })?;
    let mut schema_info = SchemaInfo::new();
    schema_info
        .resolve_scoped_refs(&params, &scope)
        .map_err(|err| {
            tool_grammar_error(&format!("tool `{name}` parameters"), Some(&scope), err)
        })?;
    let effective = schema_info.deref_root(&params).map_err(|err| {
        tool_grammar_error(&format!("tool `{name}` parameters"), Some(&scope), err)
    })?;
    if !effective.is_object() {
        return Err(format!(
            "tool `{name}` parameters must resolve to a JSON object"
        ));
    }
    GrammarBuilder::validate_keyword_types(effective).map_err(|err| {
        tool_grammar_error(&format!("tool `{name}` parameters"), Some(&scope), err)
    })?;

    if let Some(schema_type) = effective.get("type").filter(|v| !v.is_null()) {
        let allows_object = match schema_type {
            OrderedJson::String(s) => s.as_ref() == "object",
            OrderedJson::Array(items) => {
                items.iter().all(OrderedJson::is_string)
                    && items.iter().any(|t| t.as_str() == Some("object"))
            }
            _ => false,
        };
        if !allows_object {
            return Err(format!(
                "tool `{name}` parameters `type` must allow an object"
            ));
        }
    }

    let properties: Vec<(String, OrderedJson)> = match effective.get("properties") {
        None | Some(OrderedJson::Null) => Vec::new(),
        Some(value) => value
            .as_object()
            .ok_or_else(|| format!("tool `{name}` parameters `properties` must be a JSON object"))?
            .iter()
            .map(|(key, val)| (key.clone(), val.clone()))
            .collect(),
    };
    let required: BTreeSet<String> = match effective.get("required") {
        None | Some(OrderedJson::Null) => BTreeSet::new(),
        Some(value) => {
            let items = value.as_array().ok_or_else(|| {
                format!("tool `{name}` parameters `required` must be a JSON array")
            })?;
            let mut set = BTreeSet::new();
            for item in items {
                let s = item.as_str().ok_or_else(|| {
                    format!("tool `{name}` parameters `required` entries must be strings")
                })?;
                set.insert(s.to_owned());
            }
            set
        }
    };
    let additional_properties_false = match effective.get("additionalProperties") {
        None | Some(OrderedJson::Null) | Some(OrderedJson::Bool(true)) => false,
        Some(OrderedJson::Bool(false)) => true,
        Some(value) if value.is_object() => false,
        Some(_) => {
            return Err(format!(
                "tool `{name}` parameters `additionalProperties` must be a boolean or object"
            ));
        }
    };

    let value_close = match *body {
        ToolCallBodyFormat::TaggedFunction {
            parameter_close, ..
        } => parameter_close,
        ToolCallBodyFormat::BareNameKeyValue {
            arg_value_close, ..
        } => arg_value_close,
    };
    let mut required_rules = Vec::new();
    let mut optional_rules = Vec::new();
    for (pidx, (prop_name, prop_schema)) in properties.iter().enumerate() {
        builder.check_budget().map_err(|err| {
            tool_grammar_error(&format!("tool `{name}` parameters"), Some(&scope), err)
        })?;
        let value_rule =
            add_value_rule(builder, idx, pidx, prop_schema, &schema_info, value_close)?;
        let block = builder.add_rule(
            &format!("tool-{idx}-arg-{pidx}"),
            &declared_param_block(body, prop_name, &value_rule),
        );
        if required.contains(prop_name) {
            required_rules.push(block);
        } else {
            optional_rules.push(block);
        }
    }
    // A tool with no declared properties and no `additionalProperties: false` accepts
    // arbitrary parameter tags, so parameterless tool stubs take any arguments.
    if properties.is_empty() && !additional_properties_false {
        let key_close = match *body {
            ToolCallBodyFormat::TaggedFunction {
                parameter_open_suffix,
                ..
            } => parameter_open_suffix,
            ToolCallBodyFormat::BareNameKeyValue { arg_key_close, .. } => arg_key_close,
        };
        let key_rule = add_until_rule(builder, &format!("tool-{idx}-arg-generic-key"), key_close)?;
        let value_rule = add_until_rule(
            builder,
            &format!("tool-{idx}-arg-generic-value"),
            value_close,
        )?;
        let block = builder.add_rule(
            &format!("tool-{idx}-arg-generic"),
            &generic_param_block(body, &key_rule, &value_rule),
        );
        optional_rules.push(block);
    }

    let mut args = required_rules.join(" ");
    if !optional_rules.is_empty() {
        if !args.is_empty() {
            args.push(' ');
        }
        args.push_str(&format!("( {} )*", optional_rules.join(" | ")));
    }
    if args.is_empty() {
        Ok(None)
    } else {
        Ok(Some(builder.add_rule(&format!("tool-{idx}-args"), &args)))
    }
}

/// Adds the value rule for one property: raw literal alternatives for `const`/`enum`
/// string schemas, an until-the-close-tag rule for other string-producing schemas, and
/// the JSON-schema conversion for everything else.
fn add_value_rule(
    builder: &mut GrammarBuilder<'_>,
    idx: usize,
    pidx: usize,
    schema: &OrderedJson,
    schema_info: &SchemaInfo,
    value_close: &str,
) -> Result<String, String> {
    let scope = format!("tool-{idx}");
    GrammarBuilder::validate_keyword_types(schema)
        .map_err(|err| tool_grammar_error("tool parameter schema", Some(&scope), err))?;
    if schema_info.resolves_to_string(schema) {
        if let Some(value) = schema.get("const").and_then(OrderedJson::as_str) {
            return Ok(gbnf_format_literal(value));
        }
        let enum_values = schema.get("enum").and_then(OrderedJson::as_array);
        if let Some(values) = enum_values
            && !values.is_empty()
            && values.iter().all(OrderedJson::is_string)
        {
            let alternatives = values
                .iter()
                .filter_map(OrderedJson::as_str)
                .map(gbnf_format_literal)
                .collect::<Vec<_>>()
                .join(" | ");
            return Ok(format!("( {alternatives} )"));
        }
        add_until_rule(
            builder,
            &format!("tool-{idx}-arg-{pidx}-until"),
            value_close,
        )
    } else {
        builder
            .add_schema(&format!("tool-{idx}-arg-{pidx}-schema"), schema, 0)
            .map_err(|err| tool_grammar_error("tool parameter schema", Some(&scope), err))
    }
}

/// The parameter block for one declared property: the key as a literal, the value as a
/// rule reference, each side free to take the formatting newline the model writes.
fn declared_param_block(body: &ToolCallBodyFormat, key: &str, value_rule: &str) -> String {
    match *body {
        ToolCallBodyFormat::TaggedFunction {
            parameter_open_prefix,
            parameter_open_suffix,
            parameter_close,
            ..
        } => format!(
            "\"\\n\"? {open} {key} {suf} \"\\n\"? {value} \"\\n\"? {close} \"\\n\"?",
            open = gbnf_format_literal(parameter_open_prefix),
            key = gbnf_format_literal(key),
            suf = gbnf_format_literal(parameter_open_suffix),
            value = value_rule,
            close = gbnf_format_literal(parameter_close),
        ),
        ToolCallBodyFormat::BareNameKeyValue {
            arg_key_open,
            arg_key_close,
            arg_value_open,
            arg_value_close,
        } => format!(
            "\"\\n\"? {kopen} {key} {kclose} \"\\n\"? {vopen} {value} {vclose}",
            kopen = gbnf_format_literal(arg_key_open),
            key = gbnf_format_literal(key),
            kclose = gbnf_format_literal(arg_key_close),
            vopen = gbnf_format_literal(arg_value_open),
            value = value_rule,
            vclose = gbnf_format_literal(arg_value_close),
        ),
    }
}

/// The parameter block for a generic (any-name) parameter tag: the key and the value both
/// run until their own close tags.
fn generic_param_block(body: &ToolCallBodyFormat, key_rule: &str, value_rule: &str) -> String {
    match *body {
        ToolCallBodyFormat::TaggedFunction {
            parameter_open_prefix,
            parameter_open_suffix,
            parameter_close,
            ..
        } => format!(
            "\"\\n\"? {open} {key} {suf} \"\\n\"? {value} \"\\n\"? {close} \"\\n\"?",
            open = gbnf_format_literal(parameter_open_prefix),
            key = key_rule,
            suf = gbnf_format_literal(parameter_open_suffix),
            value = value_rule,
            close = gbnf_format_literal(parameter_close),
        ),
        ToolCallBodyFormat::BareNameKeyValue {
            arg_key_open,
            arg_key_close,
            arg_value_open,
            arg_value_close,
        } => format!(
            "\"\\n\"? {kopen} {key} {kclose} \"\\n\"? {vopen} {value} {vclose}",
            kopen = gbnf_format_literal(arg_key_open),
            key = key_rule,
            kclose = gbnf_format_literal(arg_key_close),
            vopen = gbnf_format_literal(arg_value_open),
            value = value_rule,
            vclose = gbnf_format_literal(arg_value_close),
        ),
    }
}

/// Adds the rules matching any text that never completes `close`, and returns the rule
/// name. The construction is a character-level minimal DFA over `close`'s characters: it
/// requires `close`'s first character to appear nowhere else in `close` (true for every
/// dialect delimiter), so every restart returns to state 1 and every break returns to
/// state 0 after consuming a non-matching character. Runs between tag starts are `+`
/// loops and restarts iterate flatly, keeping parse-stack depth O(1) on long blocks.
fn add_until_rule(
    builder: &mut GrammarBuilder<'_>,
    base: &str,
    close: &str,
) -> Result<String, String> {
    let chars: Vec<char> = close.chars().collect();
    let Some(&first_char) = chars.first() else {
        return Err("tool grammar close tag must not be empty".to_owned());
    };
    // The tag's first character appears as a quoted literal in the passage rules and as
    // an escaped class member in the run/break classes; a bare `<` in rule text would
    // parse as a vocabulary-token element, so the literal is always quoted.
    let first = class_escape(first_char);
    let first_lit = gbnf_format_literal(&first_char.to_string());
    if chars.len() == 1 {
        return Ok(builder.add_rule(base, &format!("[^{first}]*")));
    }
    if chars[1..].iter().any(|&c| c == chars[0]) {
        return Err(format!(
            "tool grammar close tag {close:?} repeats its first character, which the \
             until-rule matcher does not support"
        ));
    }
    let add_checked = |builder: &mut GrammarBuilder<'_>, name: &str, rule: &str| {
        let added = builder.add_rule(name, rule);
        if added != name {
            Err(format!("tool grammar rule name `{name}` collided"))
        } else {
            Ok(added)
        }
    };
    let run = add_checked(builder, &format!("{base}-run"), &format!("[^{first}]+"))?;
    let root_rule = if chars.len() == 2 {
        let brk = format!("[^{first}{}]", class_escape(chars[1]));
        format!("( {run} | {first_lit}+ {brk} )* {first_lit}*")
    } else {
        let mut pre_expr = format!(
            "{}?",
            gbnf_format_literal(&chars[chars.len() - 2].to_string())
        );
        for &ch in chars[1..chars.len() - 2].iter().rev() {
            pre_expr = format!("( {} {pre_expr} )?", gbnf_format_literal(&ch.to_string()));
        }
        let pre = add_checked(builder, &format!("{base}-pre"), &pre_expr)?;
        let restart = add_checked(
            builder,
            &format!("{base}-restart"),
            &format!("{pre} {first_lit}"),
        )?;
        let mut breaks = Vec::with_capacity(chars.len() - 1);
        for j in 1..chars.len() {
            let break_class = format!("[^{first}{}]", class_escape(chars[j]));
            if j == 1 {
                breaks.push(break_class);
            } else {
                let prefix: String = chars[1..j].iter().collect();
                breaks.push(format!("{} {break_class}", gbnf_format_literal(&prefix)));
            }
        }
        let brk = add_checked(builder, &format!("{base}-break"), &breaks.join(" | "))?;
        format!(
            "( {run} | {first_lit} ( {restart} )* {brk} )* \
             ( {first_lit} ( {restart} )* {pre} )?"
        )
    };
    add_checked(builder, base, &root_rule)
}

/// Wraps a conversion failure with the part of the request it came from, stripping any
/// internal per-tool `$ref` namespace prefix so error messages report `#/…` pointers.
fn tool_grammar_error(part: &str, scope: Option<&str>, err: JsonSchemaError) -> String {
    let message = match scope {
        Some(s) if !s.is_empty() => err.message.replace(&format!("{s}#/"), "#/"),
        _ => err.message,
    };
    format!("invalid {part}: {message}")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use fwe_runtime::grammar::{Grammar, GrammarSampler, GrammarVocab};
    use serde_json::json;

    use super::*;

    fn byte_vocab_with_eos() -> Result<Arc<GrammarVocab>, Box<dyn std::error::Error>> {
        let mut pieces: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        pieces.push(Vec::new()); // 256: EOG
        Ok(Arc::new(GrammarVocab::new(pieces, &[256])?))
    }

    fn matches_grammar(
        gbnf: &str,
        vocab: &Arc<GrammarVocab>,
        text: &str,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let grammar = Arc::new(Grammar::compile(gbnf, "root", Some(vocab))?);
        let mut sampler = GrammarSampler::new(grammar, Arc::clone(vocab));
        for &byte in text.as_bytes() {
            let tok = u32::from(byte);
            if !sampler.allows(tok) {
                return Ok(false);
            }
            sampler.accept(tok)?;
        }
        Ok(sampler.allows(256))
    }

    #[test]
    fn until_rule_accepts_partial_prefixes_and_rejects_early_close()
    -> Result<(), Box<dyn std::error::Error>> {
        let vocab = byte_vocab_with_eos()?;
        let think_close = concat!("</", "think", ">");
        let tools = [
            json!({"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "additionalProperties": false}}}),
        ];
        let gbnf = build_tool_call_grammar(
            &tools,
            &["ping".to_owned()],
            &ToolCallGrammar::CHATML,
            false,
            Some(think_close),
        )?;
        let call = concat!(
            "<",
            "tool_call",
            ">\n<function=ping>\n</function>\n</",
            "tool_call",
            ">"
        );
        for reasoning in [
            "",
            "plain reasoning\n",
            "compare a < b and c </ d",
            "prefix </thin",
            "restarts <<</thin",
        ] {
            let full = format!("{reasoning}{think_close}{call}");
            assert!(
                matches_grammar(&gbnf, &vocab, &full)?,
                "valid reasoning {reasoning:?} must match"
            );
        }
        // Two close tags (an embedded close tag inside reasoning) must be rejected.
        let embedded = format!("early {think_close} more {think_close}{call}");
        assert!(
            !matches_grammar(&gbnf, &vocab, &embedded)?,
            "reasoning containing the close tag itself must be rejected"
        );
        Ok(())
    }

    #[test]
    fn rejects_malformed_tool_parameter_keywords_and_oversized_tool_lists() {
        for bad_params in [
            json!({"type": "integer"}),
            json!({"type": "object", "properties": 123}),
            json!({"type": "object", "required": "n"}),
            json!({"type": "object", "required": [123]}),
            json!({"type": "object", "additionalProperties": 123}),
            json!({"type": "object", "properties": {"s": {"type": "string", "enum": 5}}}),
        ] {
            let tools =
                [json!({"type": "function", "function": {"name": "f", "parameters": bad_params}})];
            let res = build_tool_call_grammar(
                &tools,
                &["f".to_owned()],
                &ToolCallGrammar::CHATML,
                false,
                None,
            );
            assert!(res.is_err(), "bad parameters {bad_params} must fail");
        }

        let many_tools: Vec<Value> = (0..=MAX_TOOL_GRAMMAR_TOOLS)
            .map(|i| json!({"type": "function", "function": {"name": format!("t{i}")}}))
            .collect();
        let allowed: Vec<String> = (0..=MAX_TOOL_GRAMMAR_TOOLS)
            .map(|i| format!("t{i}"))
            .collect();
        assert!(
            build_tool_call_grammar(&many_tools, &allowed, &ToolCallGrammar::CHATML, true, None)
                .is_err(),
            "tool list above MAX_TOOL_GRAMMAR_TOOLS must fail fast"
        );
    }

    #[test]
    fn isolates_per_tool_refs_and_dereferences_top_level_parameter_refs()
    -> Result<(), Box<dyn std::error::Error>> {
        let vocab = byte_vocab_with_eos()?;
        // Tools `a` and `b` both define `#/$defs/V` with incompatible types (`integer`
        // vs `boolean`); tool `c` uses a chained top-level `$ref` (`#/$defs/Outer -> #/$defs/P`)
        // with `required: ["n"]` and `additionalProperties: false`.
        let tools = [
            json!({
                "type": "function",
                "function": {
                    "name": "a",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"$ref": "#/$defs/V"}},
                        "required": ["x"],
                        "$defs": {"V": {"type": "integer"}}
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "b",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"$ref": "#/$defs/V"}},
                        "required": ["x"],
                        "$defs": {"V": {"type": "boolean"}}
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "c",
                    "parameters": {
                        "$ref": "#/$defs/Outer",
                        "$defs": {
                            "Outer": {"$ref": "#/$defs/P"},
                            "P": {
                                "type": "object",
                                "properties": {"n": {"type": "integer"}},
                                "required": ["n"],
                                "additionalProperties": false
                            }
                        }
                    }
                }
            }),
        ];
        let allowed = ["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let gbnf =
            build_tool_call_grammar(&tools, &allowed, &ToolCallGrammar::CHATML, false, None)?;
        let wrap = |inner: &str| {
            format!(
                "{open}\n{inner}\n{close}",
                open = concat!("<", "tool_call", ">"),
                close = concat!("</", "tool_call", ">")
            )
        };
        let p_close = concat!("</", "parameter", ">");

        assert!(matches_grammar(
            &gbnf,
            &vocab,
            &wrap(&format!(
                "<function=a>\n<parameter=x>5{p_close}\n</function>"
            ))
        )?);
        assert!(!matches_grammar(
            &gbnf,
            &vocab,
            &wrap(&format!(
                "<function=a>\n<parameter=x>true{p_close}\n</function>"
            ))
        )?);
        assert!(matches_grammar(
            &gbnf,
            &vocab,
            &wrap(&format!(
                "<function=b>\n<parameter=x>true{p_close}\n</function>"
            ))
        )?);
        assert!(!matches_grammar(
            &gbnf,
            &vocab,
            &wrap(&format!(
                "<function=b>\n<parameter=x>5{p_close}\n</function>"
            ))
        )?);

        // A top-level `$ref` enforces `required: ["n"]` and `additionalProperties: false`.
        assert!(matches_grammar(
            &gbnf,
            &vocab,
            &wrap(&format!(
                "<function=c>\n<parameter=n>42{p_close}\n</function>"
            ))
        )?);
        assert!(!matches_grammar(
            &gbnf,
            &vocab,
            &wrap("<function=c>\n</function>")
        )?);
        assert!(!matches_grammar(
            &gbnf,
            &vocab,
            &wrap(&format!(
                "<function=c>\n<parameter=zzz>hello{p_close}\n</function>"
            ))
        )?);

        // Circular top-level `$ref` fails cleanly as a conversion error and reports the
        // client-visible `#/$defs/A` pointer rather than the internal tool scope.
        let cycle = [json!({
            "type": "function",
            "function": {
                "name": "loop_tool",
                "parameters": {
                    "$ref": "#/$defs/A",
                    "$defs": {"A": {"$ref": "#/$defs/A"}}
                }
            }
        })];
        let Err(cycle_err) = build_tool_call_grammar(
            &cycle,
            &["loop_tool".to_owned()],
            &ToolCallGrammar::CHATML,
            false,
            None,
        ) else {
            return Err("circular top-level $ref must fail".into());
        };
        assert!(
            cycle_err.contains("#/$defs/A") && !cycle_err.contains("tool-0"),
            "unexpected cycle error text: {cycle_err}"
        );

        // Colliding object-typed `$defs` across tools (plus `$ref` inside an `anyOf`
        // array) keep distinct rule names and schemas: `obj_a` takes `{"k": integer}` or
        // `null`, while `obj_b` takes `{"k": boolean}` only.
        let obj_tools = [
            json!({
                "type": "function",
                "function": {
                    "name": "obj_a",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "p": {"anyOf": [{"$ref": "#/$defs/Payload"}, {"type": "null"}]}
                        },
                        "required": ["p"],
                        "additionalProperties": false,
                        "$defs": {
                            "Payload": {
                                "type": "object",
                                "properties": {"k": {"type": "integer"}},
                                "required": ["k"],
                                "additionalProperties": false
                            }
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "obj_b",
                    "parameters": {
                        "type": "object",
                        "properties": {"p": {"$ref": "#/$defs/Payload"}},
                        "required": ["p"],
                        "additionalProperties": false,
                        "$defs": {
                            "Payload": {
                                "type": "object",
                                "properties": {"k": {"type": "boolean"}},
                                "required": ["k"],
                                "additionalProperties": false
                            }
                        }
                    }
                }
            }),
        ];
        let obj_gbnf = build_tool_call_grammar(
            &obj_tools,
            &["obj_a".to_owned(), "obj_b".to_owned()],
            &ToolCallGrammar::CHATML,
            false,
            None,
        )?;
        assert!(matches_grammar(
            &obj_gbnf,
            &vocab,
            &wrap(&format!(
                "<function=obj_a>\n<parameter=p>{{\"k\": 7}}{p_close}\n</function>"
            ))
        )?);
        assert!(matches_grammar(
            &obj_gbnf,
            &vocab,
            &wrap(&format!(
                "<function=obj_a>\n<parameter=p>null{p_close}\n</function>"
            ))
        )?);
        assert!(!matches_grammar(
            &obj_gbnf,
            &vocab,
            &wrap(&format!(
                "<function=obj_a>\n<parameter=p>{{\"k\": true}}{p_close}\n</function>"
            ))
        )?);
        assert!(matches_grammar(
            &obj_gbnf,
            &vocab,
            &wrap(&format!(
                "<function=obj_b>\n<parameter=p>{{\"k\": true}}{p_close}\n</function>"
            ))
        )?);
        assert!(!matches_grammar(
            &obj_gbnf,
            &vocab,
            &wrap(&format!(
                "<function=obj_b>\n<parameter=p>{{\"k\": 7}}{p_close}\n</function>"
            ))
        )?);

        // Top-level `$ref` targets that resolve to a boolean schema (`true`) or to a
        // non-object `type` (`"string"`) fail validation rather than degrading to stubs.
        for bad_target in [json!(true), json!({"type": "string"})] {
            let bad_tools = [json!({
                "type": "function",
                "function": {
                    "name": "bad_top",
                    "parameters": {
                        "$ref": "#/$defs/Target",
                        "$defs": {"Target": bad_target}
                    }
                }
            })];
            assert!(
                build_tool_call_grammar(
                    &bad_tools,
                    &["bad_top".to_owned()],
                    &ToolCallGrammar::CHATML,
                    false,
                    None,
                )
                .is_err(),
                "non-object top-level $ref target must fail"
            );
        }
        Ok(())
    }

    #[test]
    fn parallel_flag_two_char_until_and_zero_arg_strict_tools_are_enforced()
    -> Result<(), Box<dyn std::error::Error>> {
        let vocab = byte_vocab_with_eos()?;
        let strict_zero = json!({
            "type": "function",
            "function": {
                "name": "strict_ping",
                "parameters": {"type": "object", "additionalProperties": false}
            }
        });
        let stub_zero = json!({
            "type": "function",
            "function": {"name": "stub_ping"}
        });
        let open = concat!("<", "tool_call", ">");
        let close = concat!("</", "tool_call", ">");
        let p_close = concat!("</", "parameter", ">");
        let one_strict = format!("{open}\n<function=strict_ping>\n</function>\n{close}");
        let strict_with_arg = format!(
            "{open}\n<function=strict_ping>\n<parameter=x>1{p_close}\n</function>\n{close}"
        );
        let stub_with_arg =
            format!("{open}\n<function=stub_ping>\n<parameter=x>1{p_close}\n</function>\n{close}");

        // `additionalProperties: false` on a zero-property tool rejects any parameter tag,
        // whereas a parameterless stub accepts arbitrary parameter tags.
        let gbnf_single = build_tool_call_grammar(
            &[strict_zero.clone(), stub_zero.clone()],
            &["strict_ping".to_owned(), "stub_ping".to_owned()],
            &ToolCallGrammar::CHATML,
            false,
            None,
        )?;
        assert!(matches_grammar(&gbnf_single, &vocab, &one_strict)?);
        assert!(!matches_grammar(&gbnf_single, &vocab, &strict_with_arg)?);
        assert!(matches_grammar(&gbnf_single, &vocab, &stub_with_arg)?);

        // `parallel = false` rejects two calls; `parallel = true` accepts two calls.
        let two_calls = format!("{one_strict}\n{one_strict}");
        assert!(!matches_grammar(&gbnf_single, &vocab, &two_calls)?);
        let gbnf_parallel = build_tool_call_grammar(
            &[strict_zero],
            &["strict_ping".to_owned()],
            &ToolCallGrammar::CHATML,
            true,
            Some("</"),
        )?;
        // A two-character `think_close = "</"` accepts `"a < b "` before `"</"` and two
        // parallel calls after it, while rejecting an embedded `"</"` inside reasoning.
        assert!(matches_grammar(
            &gbnf_parallel,
            &vocab,
            &format!("a < b </{two_calls}")
        )?);
        assert!(!matches_grammar(
            &gbnf_parallel,
            &vocab,
            &format!("early </ more </{one_strict}")
        )?);
        Ok(())
    }
}
