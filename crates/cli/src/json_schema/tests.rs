//! Converted-schema tests: fixture parity against the reference converter, the
//! order-preserving JSON visitor, and the untrusted-schema depth guards.

use super::{
    MAX_SCHEMA_DEPTH, OrderedJson, SchemaInfo, build_repetition, gbnf_format_literal,
    json_schema_to_grammar,
};
use std::sync::Arc;

/// Array and object constructors for the `Arc`-backed variants.
#[allow(dead_code)]
fn oj_array(items: Vec<OrderedJson>) -> OrderedJson {
    OrderedJson::Array(Arc::new(items))
}

#[allow(dead_code)]
fn oj_object(members: Vec<(String, OrderedJson)>) -> OrderedJson {
    OrderedJson::Object(Arc::new(members))
}

/// Whether the JSON text `text` is exactly one sentence of the grammar `gbnf`:
/// the grammar is compiled over a single-byte-piece vocabulary (plus one
/// end-of-generation token), and a sampler must accept every byte and then the
/// end-of-generation token.
fn grammar_matches(gbnf: &str, text: &str) -> Result<bool, String> {
    use fwe_runtime::grammar::{Grammar, GrammarSampler, GrammarVocab};

    let vocab_size = 257usize;
    let mut pieces: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    pieces.push(b"<eog>".to_vec());
    let vocab = std::sync::Arc::new(
        GrammarVocab::new(pieces, &[256]).map_err(|err| -> String { format!("vocab: {err}") })?,
    );
    let grammar = std::sync::Arc::new(
        Grammar::compile(gbnf, "root", None).map_err(|err| format!("compile: {err}"))?,
    );
    let mut sampler = GrammarSampler::new(grammar, vocab);
    let mut candidates: Vec<(u32, f64)> = (0..vocab_size as u32).map(|t| (t, 1.0)).collect();
    sampler
        .apply(&mut candidates)
        .map_err(|err| format!("apply: {err}"))?;
    for &b in text.as_bytes() {
        if !sampler.allows(u32::from(b)) {
            return Ok(false);
        }
        sampler
            .accept(u32::from(b))
            .map_err(|err| format!("accept {b}: {err}"))?;
    }
    Ok(sampler.allows(256))
}

/// One committed converter case: the schema, the expected status, and for successes the
/// exact grammar the reference converter produces for it.
struct ConverterCase {
    name: String,
    success: bool,
    schema: String,
    grammar: Option<String>,
}

fn converter_cases() -> Vec<ConverterCase> {
    let raw: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../testdata/json_schema_grammar_cases.json"))
            .unwrap_or_default();
    raw.into_iter()
        .map(|case| ConverterCase {
            name: case["name"].as_str().unwrap_or_default().to_owned(),
            success: case["status"] == "SUCCESS",
            schema: case["schema"].as_str().unwrap_or_default().to_owned(),
            grammar: case["grammar"].as_str().map(str::to_owned),
        })
        .collect()
}

fn compile_ok(gbnf: &str) -> bool {
    fwe_runtime::grammar::Grammar::compile(gbnf, "root", None).is_ok()
}

#[test]
fn converter_matches_the_reference_grammar_byte_for_byte() -> Result<(), Box<dyn std::error::Error>>
{
    let cases = converter_cases();
    assert!(cases.len() >= 75, "the committed case set is present");
    let mut successes = 0;
    let mut failures = 0;
    for case in &cases {
        let schema = OrderedJson::parse(&case.schema)?;
        match json_schema_to_grammar(&schema) {
            Ok(actual) => {
                assert!(case.success, "case {} unexpectedly succeeded", case.name);
                let expected = case.grammar.as_deref().unwrap_or_default();
                assert!(
                    actual.ends_with('\n'),
                    "case {} must end with a newline",
                    case.name
                );
                assert_eq!(
                    actual.trim_end_matches('\n'),
                    expected.trim_end_matches('\n'),
                    "case {} drifted from the reference",
                    case.name
                );
                assert!(
                    compile_ok(&actual),
                    "case {} produced an uncompilable grammar:\n{actual}",
                    case.name
                );
                successes += 1;
            }
            Err(err) => {
                assert!(
                    !case.success,
                    "case {} unexpectedly failed: {err}",
                    case.name
                );
                failures += 1;
            }
        }
    }
    assert!(successes >= 70, "most cases convert: {successes}");
    assert!(failures >= 2, "the failure cases fail: {failures}");
    Ok(())
}

#[test]
fn structured_extraction_schemas_convert_and_compile() -> Result<(), Box<dyn std::error::Error>> {
    let cases = converter_cases();
    for name in ["bounding_box_list_schema", "event_flyer_extraction_schema"] {
        let Some(case) = cases.iter().find(|c| c.name == name) else {
            return Err(format!("{name} is in the fixture").into());
        };
        let schema = OrderedJson::parse(&case.schema)?;
        let actual = json_schema_to_grammar(&schema)?;
        let expected = case.grammar.as_deref().unwrap_or_default();
        assert_eq!(actual.trim(), expected.trim(), "{name} drifted");
        assert!(
            compile_ok(&actual),
            "{name} produced an uncompilable grammar"
        );
    }
    Ok(())
}

#[test]
fn ordered_json_visitor_preserves_key_order_and_overwrites_in_place()
-> Result<(), Box<dyn std::error::Error>> {
    let parsed =
        OrderedJson::parse(r#"{"b": 1, "a": {"n": [1, 2, null, true, -3.5]}, "b": 2, "c": "x"}"#)?;
    let OrderedJson::Object(members) = &parsed else {
        return Err("top level must be an object".into());
    };
    let keys: Vec<&str> = members.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["b", "a", "c"], "first-seen order holds");
    assert_eq!(
        members[0].1,
        OrderedJson::Int(2),
        "the repeated key overwrote in place"
    );
    let OrderedJson::Object(inner) = &members[1].1 else {
        return Err("nested object".into());
    };
    assert_eq!(inner[0].0, "n");
    let OrderedJson::Array(items) = &inner[0].1 else {
        return Err("nested array".into());
    };
    assert_eq!(
        items.as_slice(),
        &[
            OrderedJson::Int(1),
            OrderedJson::Int(2),
            OrderedJson::Null,
            OrderedJson::Bool(true),
            OrderedJson::Float(-3.5),
        ]
    );
    assert_eq!(
        parsed.dump(),
        r#"{"b":2,"a":{"n":[1,2,null,true,-3.5]},"c":"x"}"#
    );
    Ok(())
}

#[test]
fn literal_formatting_escapes_like_the_reference() {
    assert_eq!(gbnf_format_literal("plain"), "\"plain\"");
    assert_eq!(
        gbnf_format_literal("quote\" back\\ slash\r\n"),
        "\"quote\\\" back\\\\ slash\\r\\n\""
    );
}

#[test]
fn repetition_shapes_match_the_reference() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(build_repetition("x", 0, 1, "")?, "x?");
    assert_eq!(build_repetition("x", 1, super::MAX_COUNT, "")?, "x+");
    assert_eq!(build_repetition("x", 0, super::MAX_COUNT, "")?, "x*");
    assert_eq!(build_repetition("x", 2, 4, "")?, "x{2,4}");
    assert_eq!(build_repetition("x", 3, super::MAX_COUNT, "")?, "x{3,}");
    assert_eq!(
        build_repetition("x", 0, 3, "\",\" space")?,
        "(x (\",\" space x){0,2})?"
    );
    assert_eq!(
        build_repetition("x", 2, super::MAX_COUNT, "\",\" space")?,
        "x (\",\" space x)+"
    );
    assert_eq!(build_repetition("x", 0, 0, "")?, "");
    Ok(())
}

#[test]
fn resolves_to_string_follows_the_reference_probes() -> Result<(), Box<dyn std::error::Error>> {
    let mut info = SchemaInfo::new();
    let string_schema = OrderedJson::parse(r#"{"type": "string"}"#)?;
    let number_schema = OrderedJson::parse(r#"{"type": "integer"}"#)?;
    assert!(info.resolves_to_string(&string_schema));
    assert!(!info.resolves_to_string(&number_schema));

    // A $ref to a string schema resolves through the recorded reference.
    let referenced =
        OrderedJson::parse(r##"{"$ref": "#/$defs/str", "$defs": {"str": {"type": "string"}}}"##)?;
    info.resolve_scoped_refs(&referenced, "")?;
    assert!(info.resolves_to_string(&referenced));

    // A two-hop $ref chain resolves through the intermediate reference.
    let chained = OrderedJson::parse(
        r##"{"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"type": "string"}}}"##,
    )?;
    info.resolve_scoped_refs(&chained, "")?;
    let got = info.resolves_to_string(&chained);
    assert!(
        got,
        "the two-hop chain resolves to a string; refs registered by resolve_scoped_refs"
    );

    // A cyclic $ref chain is not a string, and does not recurse forever. A fresh probe
    // per schema, like the serve path uses.
    let mut fresh = SchemaInfo::new();
    let cyclic = OrderedJson::parse(
        r##"{"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}}"##,
    )?;
    fresh.resolve_scoped_refs(&cyclic, "")?;
    assert!(!fresh.resolves_to_string(&cyclic));

    // Union, enum, const and string-keyword probes.
    for (text, want) in [
        (
            r#"{"oneOf": [{"type": "string"}, {"type": "number"}]}"#,
            true,
        ),
        (
            r#"{"oneOf": [{"type": "object"}, {"type": "array"}]}"#,
            false,
        ),
        (r#"{"allOf": [{"type": "string"}, {"minLength": 1}]}"#, true),
        (
            r#"{"allOf": [{"type": "string"}, {"type": "integer"}]}"#,
            false,
        ),
        (
            r#"{"anyOf": [{"anyOf": [{"type": "integer"}, {"type": "string"}]}, {"type": "boolean"}]}"#,
            true,
        ),
        (r#"{"enum": ["a"]}"#, true),
        (r#"{"const": "a"}"#, true),
        (r#"{"const": 3}"#, false),
        (r#"{"type": ["string", "null"]}"#, true),
        (r#"{"pattern": "^a$"}"#, true),
        (r#"{"format": "date-time"}"#, true),
        (r#"{"type": "string", "maxLength": 4}"#, true),
    ] {
        let schema = OrderedJson::parse(text)?;
        assert_eq!(info.resolves_to_string(&schema), want, "{text}");
    }
    Ok(())
}

#[test]
fn deep_nesting_and_cyclic_refs_error_instead_of_overflowing()
-> Result<(), Box<dyn std::error::Error>> {
    // Run on a 2 MiB stack — the server's connection-thread size — so a regression to
    // unbounded recursion overflows (aborting the test process) instead of passing.
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            // Nested allOf wrappers past the converter's depth cap, built as an AST (the
            // JSON body parse itself already rejects nesting past its own recursion
            // limit, so the converter cap is exercised on a hand-built tree).
            let integer =
                OrderedJson::parse(r#"{"type": "integer"}"#).map_err(|err| err.message)?;
            let mut schema = oj_object(vec![("allOf".to_owned(), oj_array(vec![integer]))]);
            for _ in 0..200 {
                schema = oj_object(vec![("allOf".to_owned(), oj_array(vec![schema]))]);
            }
            assert!(
                json_schema_to_grammar(&schema).is_err(),
                "deep nesting must be an error, not a stack overflow"
            );

            // A $ref cycle: resolve_refs caches each ref, and the visit depth cap
            // answers with an error instead of recursing without bound.
            let cyclic = OrderedJson::parse(
                r##"{"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"}"##,
            )
            .map_err(|err| err.message)?;
            // The converter mirrors the reference (a self-referential rule); the request
            // fails because that grammar cannot compile.
            if let Ok(grammar) = json_schema_to_grammar(&cyclic) {
                assert!(
                    fwe_runtime::grammar::Grammar::compile(&grammar, "root", None).is_err(),
                    "a cyclic $ref grammar must not compile, got:\n{grammar}"
                )
            };

            // A pattern with group nesting past the pattern transformer's cap.
            let mut pattern = String::from("a");
            for _ in 0..300 {
                pattern = format!("({pattern})");
            }
            let patterned = OrderedJson::parse(&format!(
                r#"{{"type": "string", "pattern": "^{pattern}$"}}"#
            ))
            .map_err(|err| err.message)?;
            assert!(
                json_schema_to_grammar(&patterned).is_err(),
                "deeply nested pattern groups must be an error"
            );
            Ok(())
        })?;
    handle.join().map_err(|_| "test thread panicked")??;
    Ok(())
}

#[test]
fn out_of_range_bounds_are_errors() -> Result<(), Box<dyn std::error::Error>> {
    for text in [
        r#"{"type": "integer", "minimum": 9223372036854775808}"#,
        r#"{"type": "integer", "maximum": 18446744073709551615}"#,
        r#"{"type": "integer", "exclusiveMaximum": -9223372036854775808}"#,
        r#"{"type": "string", "maxLength": 18446744073709551615}"#,
        r#"{"type": "array", "items": {"type": "string"}, "minItems": -1}"#,
        r#"{"type": "array", "items": {"type": "string"}, "maxItems": 18446744073709551615}"#,
    ] {
        let schema = OrderedJson::parse(text)?;
        assert!(
            json_schema_to_grammar(&schema).is_err(),
            "out-of-range bound must be an error: {text}"
        );
    }
    // The maximum in-range bound still converts.
    let schema = OrderedJson::parse(r#"{"type": "string", "maxLength": 1200}"#)?;
    assert!(json_schema_to_grammar(&schema).is_ok());
    Ok(())
}

#[test]
fn schema_depth_cap_is_at_the_documented_limit() {
    assert_eq!(MAX_SCHEMA_DEPTH, 128);
}

// ---- untrusted-schema hardening (depth, work, size and memory budgets) ----

/// Non-ASCII regex patterns: every probe converts without panicking, the
/// syntactically valid ones produce grammars the GBNF parser accepts, and the
/// escaped-into-class ones produce grammars it rejects (a request error, not a
/// crash).
#[test]
fn non_ascii_patterns_never_panic() -> Result<(), Box<dyn std::error::Error>> {
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            for (pattern, compiles) in [
                ("^\u{e9}$", true),
                ("^a\u{e9}$", true),
                ("^\u{e9}a$", true),
                ("^\u{e9}+$", true),
                ("^\u{e9}{2}$", true),
                ("^\u{e9}{2,}$", true),
                ("^(\u{e9})$", true),
                ("^\u{65e5}\u{672c}$", true),
                ("^\u{1f600}?$", true),
                ("^a\u{1f600}b$", true),
                ("^a.\u{e9}$", true),
                ("^a\u{e9}.$", true),
                ("^[\\\u{e9}]$", false),
                ("^\\\u{e9}$", false),
                ("^a\\\u{e9}$", false),
            ] {
                let schema = OrderedJson::parse(&format!(
                    r#"{{"type": "string", "pattern": {}}}"#,
                    OrderedJson::String(Arc::from(pattern.to_owned())).dump()
                ))
                .map_err(|err| err.message)?;
                let outcome = json_schema_to_grammar(&schema);
                match outcome {
                    Ok(grammar) => {
                        let compiled =
                            fwe_runtime::grammar::Grammar::compile(&grammar, "root", None);
                        assert_eq!(
                            compiled.is_ok(),
                            compiles,
                            "pattern {pattern} grammar:\n{grammar}"
                        );
                    }
                    Err(err) => {
                        return Err(format!(
                            "pattern {pattern} must convert, got: {}",
                            err.message
                        ));
                    }
                }
            }
            Ok(())
        })?;
    handle.join().map_err(|_| "test thread panicked")??;
    Ok(())
}

#[test]
fn conversion_budgets_stop_runaway_schemas() -> Result<(), Box<dyn std::error::Error>> {
    // An exponentially fanning type array (each alternative carries the nested
    // schema) hits the conversion-visit budget long before it can generate
    // unbounded rules.
    let mut schema = OrderedJson::parse(r#"{"type": "string"}"#)?;
    for _ in 0..24 {
        schema = oj_object(vec![
            (
                "type".to_owned(),
                oj_array(vec![
                    OrderedJson::String(Arc::from("object")),
                    OrderedJson::String(Arc::from("object")),
                ]),
            ),
            (
                "properties".to_owned(),
                oj_object(vec![("a".to_owned(), schema)]),
            ),
        ]);
    }
    let started = std::time::Instant::now();
    let outcome = json_schema_to_grammar(&schema);
    assert!(outcome.is_err(), "the fan-out schema must hit a budget");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "the budget must stop the fan-out quickly"
    );

    // More than 16 type alternatives is an error.
    let many: Vec<OrderedJson> = (0..17)
        .map(|_| OrderedJson::String(Arc::from("object")))
        .collect();
    let schema = oj_object(vec![("type".to_owned(), oj_array(many))]);
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "more than 16 type alternatives must be an error"
    );

    // A schema whose rules would exceed the byte budget is an error.
    let mut enum_values = Vec::new();
    for i in 0..40_000usize {
        enum_values.push(OrderedJson::String(Arc::from(
            format!("value-{i:06}-padding-padding").as_str(),
        )));
    }
    let schema = oj_object(vec![("enum".to_owned(), oj_array(enum_values))]);
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "rule text over the byte budget must be an error"
    );
    Ok(())
}

#[test]
fn colliding_rule_names_resolve_in_amortized_constant_time()
-> Result<(), Box<dyn std::error::Error>> {
    // Distinct property names that clean to the same rule name used to rescan the
    // suffix space from zero for every rule.
    let mut properties = Vec::new();
    for i in 0..2_000u32 {
        let name = format!("a{}", char::from_u32(0x4e00 + i).unwrap_or('x'));
        properties.push((
            crate::json_schema::OrderedJson::String(Arc::from(name.as_str())).dump(),
            OrderedJson::parse(r#"{"type": "string"}"#)?,
        ));
    }
    // Required properties keep the object rule flat; the work under test is the
    // 2,000 colliding add_rule calls.
    let mut required = Vec::new();
    for (name, _) in &properties {
        required.push(OrderedJson::String(Arc::from(name.clone())));
    }
    let schema = oj_object(vec![
        ("type".to_owned(), OrderedJson::String(Arc::from("object"))),
        ("properties".to_owned(), oj_object(properties)),
        ("required".to_owned(), oj_array(required)),
        ("additionalProperties".to_owned(), OrderedJson::Bool(false)),
    ]);
    let started = std::time::Instant::now();
    let outcome = json_schema_to_grammar(&schema);
    if let Err(err) = &outcome {
        return Err(format!("2,000 colliding names convert, got: {}", err.message).into());
    }
    assert!(
        started.elapsed() < std::time::Duration::from_secs(1),
        "collision suffixing must be amortized constant time, took {:?}",
        started.elapsed()
    );
    Ok(())
}

#[test]
fn ref_resolution_shares_targets_and_rejects_bad_pointers() -> Result<(), Box<dyn std::error::Error>>
{
    // Leading-zero array indices are not JSON Pointer indices.
    let schema = OrderedJson::parse(r##"{"$ref": "#/d/00", "d": ["x"]}"##)?;
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "a leading-zero array index must be an error"
    );

    // More than MAX_RESOLVED_REFS distinct references is an error.
    let mut defs = Vec::new();
    for i in 0..1_100usize {
        defs.push((
            format!("k{i}"),
            OrderedJson::parse(r#"{"type": "string"}"#)?,
        ));
    }
    let mut properties = Vec::new();
    for i in 0..1_100usize {
        properties.push((
            format!("p{i}"),
            oj_object(vec![(
                "$ref".to_owned(),
                OrderedJson::String(Arc::from(format!("#/$defs/k{i}").as_str())),
            )]),
        ));
    }
    let schema = oj_object(vec![
        ("$defs".to_owned(), oj_object(defs)),
        ("type".to_owned(), OrderedJson::String(Arc::from("object"))),
        ("properties".to_owned(), oj_object(properties)),
    ]);
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "more resolved refs than the budget must be an error"
    );
    Ok(())
}

#[test]
fn large_objects_deserialize_in_linear_time() -> Result<(), Box<dyn std::error::Error>> {
    let mut body = String::from("{");
    for i in 0..50_000usize {
        if i > 0 {
            body.push(',');
        }
        body.push_str(&format!("\"k{i:06}\": {i}"));
    }
    body.push('}');
    let started = std::time::Instant::now();
    let parsed = OrderedJson::parse(&body)?;
    assert!(
        started.elapsed() < std::time::Duration::from_secs(10),
        "50,000 keys must deserialize in linear time, took {:?}",
        started.elapsed()
    );
    let OrderedJson::Object(members) = &parsed else {
        return Err("an object".into());
    };
    assert_eq!(members.len(), 50_000);
    assert_eq!(members[0].0, "k000000");
    assert_eq!(members[49_999].0, "k049999");
    Ok(())
}

#[test]
fn property_name_ties_are_char_keyed_and_length_capped() -> Result<(), Box<dyn std::error::Error>> {
    // A non-ASCII declared key is excluded by its real code point: the generated
    // grammar compiles and the exclusion class carries the character.
    let schema = OrderedJson::parse(
        r#"{"type": "object",
                "properties": {"\u{e9}": {"type": "string"}},
                "additionalProperties": true}"#
            .replace("\\u{e9}", "\u{e9}")
            .as_str(),
    )?;
    let grammar = json_schema_to_grammar(&schema)?;
    assert!(
        grammar.contains('\u{e9}'),
        "the exclusion class must carry the real character:\n{grammar}"
    );
    assert!(
        fwe_runtime::grammar::Grammar::compile(&grammar, "root", None).is_ok(),
        "the non-ASCII exclusion grammar must compile:\n{grammar}"
    );

    // A single property name past the character cap is an error, not a deep
    // recursion (run on a 2 MiB stack, the server's connection-thread size, where a
    // regression would overflow and abort the test process).
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            let name = "x".repeat(3_000);
            let schema = oj_object(vec![
                ("type".to_owned(), OrderedJson::String(Arc::from("object"))),
                (
                    "properties".to_owned(),
                    oj_object(vec![(
                        name,
                        OrderedJson::parse(r#"{"type": "string"}"#).map_err(|err| err.message)?,
                    )]),
                ),
                ("additionalProperties".to_owned(), OrderedJson::Bool(true)),
            ]);
            assert!(
                json_schema_to_grammar(&schema).is_err(),
                "a 3,000-character property name must be an error"
            );
            Ok(())
        })?;
    handle.join().map_err(|_| "test thread panicked")??;
    Ok(())
}

// ---- keyword type strictness ----

#[test]
fn wrong_typed_keywords_are_errors() -> Result<(), Box<dyn std::error::Error>> {
    for text in [
        r#"{"oneOf": "x"}"#,
        r#"{"anyOf": 3}"#,
        r#"{"allOf": {}}"#,
        r#"{"enum": "red"}"#,
        r#"{"type": "object", "properties": {"a": {"type": "string"}}, "required": "a"}"#,
        r#"{"type": "string", "pattern": 5}"#,
        r#"{"type": "string", "format": 5}"#,
    ] {
        let schema = OrderedJson::parse(text)?;
        assert!(
            json_schema_to_grammar(&schema).is_err(),
            "a wrong-typed keyword must be an error: {text}"
        );
    }
    Ok(())
}

#[test]
fn depth_caps_apply_to_every_recursion_entry() -> Result<(), Box<dyn std::error::Error>> {
    // Nested `items` exhausts the visit cap.
    let mut schema = OrderedJson::parse(r#"{"type": "string"}"#)?;
    for _ in 0..200 {
        schema = oj_object(vec![("items".to_owned(), oj_array(vec![schema]))]);
    }
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "deeply nested items must be an error"
    );

    // Nested `properties` exhaust the object-rule cap.
    let mut schema = OrderedJson::parse(r#"{"type": "string"}"#)?;
    for _ in 0..200 {
        schema = oj_object(vec![(
            "properties".to_owned(),
            oj_object(vec![("a".to_owned(), schema)]),
        )]);
    }
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "deeply nested properties must be an error"
    );

    // A long allOf/$ref chain exhausts the component cap: every component is a
    // reference to the next reference, so the component walk recurses once per hop.
    let mut defs = Vec::new();
    for i in 0..300usize {
        let body = if i == 299 {
            OrderedJson::parse(r#"{"type": "string"}"#)?
        } else {
            oj_object(vec![(
                "$ref".to_owned(),
                OrderedJson::String(Arc::from(format!("#/$defs/r{}", i + 1).as_str())),
            )])
        };
        defs.push((format!("r{i}"), body));
    }
    let schema = oj_object(vec![
        ("$defs".to_owned(), oj_object(defs)),
        (
            "allOf".to_owned(),
            oj_array(vec![oj_object(vec![(
                "$ref".to_owned(),
                OrderedJson::String(Arc::from("#/$defs/r0")),
            )])]),
        ),
    ]);
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "a deep allOf/$ref chain must be an error"
    );

    // A direct $ref self-cycle terminates through the resolving guard and produces a
    // grammar (which then fails to compile as left-recursive).
    let cyclic =
        OrderedJson::parse(r##"{"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"}"##)?;
    let grammar = json_schema_to_grammar(&cyclic)
        .map_err(|err| -> Box<dyn std::error::Error> { err.message.into() })?;
    assert!(
        fwe_runtime::grammar::Grammar::compile(&grammar, "root", None).is_err(),
        "the self-referential rule must not compile"
    );
    Ok(())
}

#[test]
fn count_and_range_bounds_are_checked() -> Result<(), Box<dyn std::error::Error>> {
    // A maxLength above the count ceiling (but inside i64) is an error.
    let schema = OrderedJson::parse(r#"{"type": "string", "maxLength": 2147483648}"#)?;
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "maxLength past the count ceiling must be an error"
    );

    // A pattern range with an inverted bound is an error.
    let schema = OrderedJson::parse(r#"{"type": "string", "pattern": "^a{2,1}$"}"#)?;
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "an inverted pattern range must be an error"
    );

    // An inverted item repetition emits the reference's literal range, which the
    // GBNF parser rejects (a request error at compile time).
    assert_eq!(
        super::build_repetition("x", 3, 1, "")?,
        "x{3,1}",
        "the reference emits the literal inverted range"
    );
    assert!(
        fwe_runtime::grammar::Grammar::compile("root ::= x{3,1}", "root", None).is_err(),
        "an inverted range must not compile"
    );

    // A float count is truncated like the reference's numeric conversion.
    let float_bound = OrderedJson::parse(r#"{"type": "string", "maxLength": 4.9}"#)?;
    let int_bound = OrderedJson::parse(r#"{"type": "string", "maxLength": 4}"#)?;
    assert_eq!(
        json_schema_to_grammar(&float_bound)?,
        json_schema_to_grammar(&int_bound)?,
        "a float bound truncates to its integer part"
    );

    // An integral float const keeps its one-decimal form.
    let schema = OrderedJson::parse(r#"{"const": 5.0}"#)?;
    assert_eq!(
        json_schema_to_grammar(&schema)?,
        "root ::= \"5.0\" space\nspace ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n",
        "an integral float const dumps with one decimal"
    );
    Ok(())
}

#[test]
fn exclusive_and_negative_integer_bounds_shape_the_grammar()
-> Result<(), Box<dyn std::error::Error>> {
    // exclusiveMinimum/exclusiveMaximum shift the bounds by one.
    let schema =
        OrderedJson::parse(r#"{"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 3}"#)?;
    let grammar = json_schema_to_grammar(&schema)?;
    assert!(
        grammar.contains("[1-2]"),
        "the exclusive bounds must constrain to 1..=2:\n{grammar}"
    );
    assert!(compile_ok(&grammar));

    // A negative range negates both bounds.
    let schema = OrderedJson::parse(r#"{"type": "integer", "minimum": -100, "maximum": -10}"#)?;
    let grammar = json_schema_to_grammar(&schema)?;
    assert_eq!(
        grammar,
        "root ::= (\"-\" (([1-8] [0-9] | [9] [0-9]) | \"100\")) space\n\
             space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n",
        "a negative range emits the exact negated form"
    );
    assert!(compile_ok(&grammar));
    Ok(())
}

#[test]
fn unsupported_pattern_syntax_warns_without_failing() -> Result<(), Box<dyn std::error::Error>> {
    // A lookaround is skipped with a warning; the conversion still succeeds.
    let schema = OrderedJson::parse(r#"{"type": "string", "pattern": "^(?=a)b$"}"#)?;
    assert!(
        json_schema_to_grammar(&schema).is_ok(),
        "an unsupported lookaround must warn, not fail"
    );
    Ok(())
}
// ---- exclusion and pointer behaviour pinned through the sampler ----

#[test]
fn declared_keys_are_excluded_from_additional_properties() -> Result<(), Box<dyn std::error::Error>>
{
    let names = ["first-name", "\u{e9}", "a]b", "a\\b", "^", "line\nbreak"];
    let mut properties = Vec::new();
    for name in names {
        properties.push((
            name.to_owned(),
            OrderedJson::parse(r#"{"type": "string"}"#)?,
        ));
    }
    let schema = oj_object(vec![
        ("type".to_owned(), OrderedJson::String(Arc::from("object"))),
        ("properties".to_owned(), oj_object(properties)),
        ("additionalProperties".to_owned(), OrderedJson::Bool(true)),
    ]);
    let grammar = json_schema_to_grammar(&schema)?;

    // Every declared key with an integer value can only parse through the
    // additional-property path, which must exclude it. The text carries each key in
    // its JSON-escaped form, the same form the exclusion trie walked.
    let json_escape = |name: &str| -> String {
        let mut out = String::new();
        for c in name.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c => out.push(c),
            }
        }
        out
    };
    for name in names {
        let text = format!("{{\"{}\": 1}}", json_escape(name));
        assert!(
            !grammar_matches(&grammar, &text)?,
            "the declared key {name:?} must not come back as an additional property"
        );
    }
    // Undeclared keys parse through the additional-property path.
    assert!(grammar_matches(&grammar, r#"{"other": 1}"#)?);
    assert!(grammar_matches(&grammar, "{\"\u{e9}a\": 1}")?);
    // A declared key with its declared type plus an additional one is fine.
    assert!(grammar_matches(
        &grammar,
        r#"{"first-name": "ok", "other": 1}"#
    )?);
    Ok(())
}

#[test]
fn json_pointer_array_indices_reject_leading_zeros() -> Result<(), Box<dyn std::error::Error>> {
    let ok = OrderedJson::parse(r##"{"$ref": "#/d/0", "d": [{"type": "string"}]}"##)?;
    assert!(
        json_schema_to_grammar(&ok).is_ok(),
        "index 0 is a valid JSON Pointer array index"
    );
    let bad = OrderedJson::parse(r##"{"$ref": "#/d/00", "d": [{"type": "string"}]}"##)?;
    assert!(
        json_schema_to_grammar(&bad).is_err(),
        "a leading-zero array index must be an error"
    );
    Ok(())
}

#[test]
fn resolved_reference_count_is_bounded() -> Result<(), Box<dyn std::error::Error>> {
    let build = |count: usize| -> Result<OrderedJson, Box<dyn std::error::Error>> {
        let mut defs = Vec::new();
        let mut properties = Vec::new();
        let mut required = Vec::new();
        for i in 0..count {
            defs.push((
                format!("k{i}"),
                OrderedJson::parse(r#"{"type": "string"}"#)?,
            ));
            properties.push((
                format!("p{i}"),
                oj_object(vec![(
                    "$ref".to_owned(),
                    OrderedJson::String(Arc::from(format!("#/$defs/k{i}").as_str())),
                )]),
            ));
            required.push(OrderedJson::String(Arc::from(format!("p{i}").as_str())));
        }
        Ok(oj_object(vec![
            ("$defs".to_owned(), oj_object(defs)),
            ("type".to_owned(), OrderedJson::String(Arc::from("object"))),
            ("properties".to_owned(), oj_object(properties)),
            ("required".to_owned(), oj_array(required)),
        ]))
    };
    // At the budget the conversion succeeds (required properties keep the object
    // rule flat, so no other cap fires first).
    assert!(
        json_schema_to_grammar(&build(1_024)?).is_ok(),
        "1,024 distinct references convert"
    );
    // One more reference is an error naming the reference budget.
    let outcome = json_schema_to_grammar(&build(1_025)?);
    let Err(err) = outcome else {
        return Err("1,025 distinct references must be an error".into());
    };
    assert!(
        err.message.contains("references"),
        "the error must name the reference budget: {}",
        err.message
    );
    Ok(())
}

#[test]
fn generated_rule_count_is_bounded() -> Result<(), Box<dyn std::error::Error>> {
    // One visit, well under the byte budget, but more than the allowed number of
    // generated rules: every distinct (..){2} group registers its own rule.
    let mut pattern = String::from("^");
    for i in 0..4_100usize {
        pattern.push_str(&format!("(a{i:04}z){{2}}"));
    }
    pattern.push('$');
    let schema = oj_object(vec![
        ("type".to_owned(), OrderedJson::String(Arc::from("string"))),
        (
            "pattern".to_owned(),
            OrderedJson::String(Arc::from(pattern.as_str())),
        ),
    ]);
    let Err(err) = json_schema_to_grammar(&schema) else {
        return Err("4,100 distinct pattern groups must exceed the rule budget".into());
    };
    assert!(
        err.message.contains("rules"),
        "the error must name the rule budget: {}",
        err.message
    );
    Ok(())
}

#[test]
fn utf8_character_classes_match_by_code_point() -> Result<(), Box<dyn std::error::Error>> {
    let schema = OrderedJson::parse(r#"{"type": "string", "pattern": "^[a-\u00e9]+$"}"#)?;
    let grammar = json_schema_to_grammar(&schema)?;
    assert!(
        grammar_matches(&grammar, "\"a\u{e9}\"")?,
        "a through U+00E9 matches a and e-acute"
    );
    assert!(
        !grammar_matches(&grammar, "\"\u{100}\"")?,
        "U+0100 is outside the class"
    );
    Ok(())
}

#[test]
fn deep_ref_chains_hit_the_visit_depth_cap() -> Result<(), Box<dyn std::error::Error>> {
    let mut defs = Vec::new();
    for i in 0..150usize {
        let body = if i == 149 {
            OrderedJson::parse(r#"{"type": "string"}"#)?
        } else {
            oj_object(vec![(
                "$ref".to_owned(),
                OrderedJson::String(Arc::from(format!("#/$defs/r{}", i + 1).as_str())),
            )])
        };
        defs.push((format!("r{i}"), body));
    }
    let schema = oj_object(vec![
        ("$defs".to_owned(), oj_object(defs)),
        (
            "$ref".to_owned(),
            OrderedJson::String(Arc::from("#/$defs/r0")),
        ),
    ]);
    let Err(err) = json_schema_to_grammar(&schema) else {
        return Err("a 150-hop reference chain must exceed the depth cap".into());
    };
    assert!(
        err.message.contains("nests deeper than"),
        "the error must name the depth cap: {}",
        err.message
    );
    Ok(())
}

#[test]
fn negating_the_extreme_integer_bound_is_an_error() -> Result<(), Box<dyn std::error::Error>> {
    // maximum = i64::MIN inside a negative range negates the extreme bound.
    let schema = OrderedJson::parse(
        r#"{"type": "integer", "minimum": -1, "maximum": -9223372036854775808}"#,
    )?;
    assert!(
        json_schema_to_grammar(&schema).is_err(),
        "negating i64::MIN must be a clean error"
    );
    // The mirrored shape (minimum at the sentinel) converts like the reference.
    let schema = OrderedJson::parse(
        r#"{"type": "integer", "minimum": -9223372036854775808, "maximum": -1}"#,
    )?;
    assert!(
        json_schema_to_grammar(&schema).is_ok(),
        "a sentinel minimum means unbounded below"
    );
    Ok(())
}

#[test]
fn wrong_typed_keywords_are_errors_wherever_they_appear() -> Result<(), Box<dyn std::error::Error>>
{
    for text in [
        r#"{"allOf": [{"anyOf": 5}]}"#,
        r#"{"type": "integer", "pattern": 5}"#,
        r#"{"required": "a"}"#,
        r#"{"const": 1, "enum": "x"}"#,
        r#"{"properties": {"a": {}}, "allOf": {}}"#,
        r##"{"$ref": "#/$defs/a", "oneOf": 5}"##,
    ] {
        let schema = OrderedJson::parse(text)?;
        assert!(
            json_schema_to_grammar(&schema).is_err(),
            "a wrong-typed keyword must be an error: {text}"
        );
    }
    Ok(())
}

// ---- clone-amplification vectors ----

#[test]
fn all_of_property_multiplication_is_bounded() -> Result<(), Box<dyn std::error::Error>> {
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            // 1. Merged-property cap: one shared 500-property $ref target referenced 20
            // times in allOf (1 distinct ref, 20 component visits, 10,000 merged
            // properties > MAX_SCHEMA_VISITS).
            let mut target_properties = Vec::new();
            for i in 0..500usize {
                target_properties.push((
                    format!("t{i}"),
                    OrderedJson::parse(r#"{"type": "string"}"#).map_err(|e| e.message)?,
                ));
            }
            let target = oj_object(vec![
                ("type".to_owned(), OrderedJson::String(Arc::from("object"))),
                ("properties".to_owned(), oj_object(target_properties)),
            ]);
            let ref_node = oj_object(vec![(
                "$ref".to_owned(),
                OrderedJson::String(Arc::from("#/$defs/t")),
            )]);
            let schema = oj_object(vec![
                (
                    "$defs".to_owned(),
                    oj_object(vec![("t".to_owned(), target)]),
                ),
                ("allOf".to_owned(), oj_array(vec![ref_node.clone(); 20])),
            ]);
            let started = std::time::Instant::now();
            let Err(err) = json_schema_to_grammar(&schema) else {
                return Err("20 x 500 merged properties must hit the allOf property cap".into());
            };
            assert!(
                started.elapsed() < std::time::Duration::from_secs(1),
                "the allOf property cap must fail fast"
            );
            assert!(
                err.message.contains("allOf merges more than"),
                "expected allOf property budget message, got: {}",
                err.message
            );

            // 2. Component-visit cap: one shared empty-object $ref target referenced
            // 4,100 times in allOf (1 distinct ref, 0 merged properties, > 4,096 visits).
            let empty_target = oj_object(vec![(
                "type".to_owned(),
                OrderedJson::String(Arc::from("object")),
            )]);
            let schema = oj_object(vec![
                (
                    "$defs".to_owned(),
                    oj_object(vec![("t".to_owned(), empty_target)]),
                ),
                ("allOf".to_owned(), oj_array(vec![ref_node.clone(); 4_100])),
            ]);
            let started = std::time::Instant::now();
            let Err(err) = json_schema_to_grammar(&schema) else {
                return Err("4,100 allOf component visits must hit the visit cap".into());
            };
            assert!(
                started.elapsed() < std::time::Duration::from_secs(1),
                "the allOf visit cap must fail fast"
            );
            assert!(
                err.message.contains("conversions to resolve"),
                "expected visit budget message, got: {}",
                err.message
            );

            // 3. Merged-enum cap: one shared 500-item enum $ref target referenced 20
            // times in allOf (1 distinct ref, 20 visits, 10,000 enum items > 4,096).
            let enum_items: Vec<OrderedJson> = (0..500i64).map(OrderedJson::Int).collect();
            let enum_target = oj_object(vec![("enum".to_owned(), oj_array(enum_items))]);
            let schema = oj_object(vec![
                (
                    "$defs".to_owned(),
                    oj_object(vec![("t".to_owned(), enum_target)]),
                ),
                ("allOf".to_owned(), oj_array(vec![ref_node; 20])),
            ]);
            let started = std::time::Instant::now();
            let Err(err) = json_schema_to_grammar(&schema) else {
                return Err("20 x 500 allOf enum items must hit the allOf enum cap".into());
            };
            assert!(
                started.elapsed() < std::time::Duration::from_secs(1),
                "the allOf enum cap must fail fast"
            );
            assert!(
                err.message.contains("enum values"),
                "expected allOf enum budget message, got: {}",
                err.message
            );
            Ok(())
        })?;
    handle.join().map_err(|_| "test thread panicked")??;
    Ok(())
}

#[test]
fn wide_optional_objects_convert_past_depth_cap_and_fail_fast_at_rule_cap()
-> Result<(), Box<dyn std::error::Error>> {
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            // 140 optional properties (> MAX_SCHEMA_DEPTH = 128, well under
            // MAX_GENERATED_RULES = 4,096) succeed and compile cleanly because the
            // optional-property suffix chain is built iteratively in linear time.
            let mut props_140 = Vec::new();
            for i in 0..140usize {
                props_140.push((
                    format!("p{i}"),
                    OrderedJson::parse(r#"{"type": "string"}"#).map_err(|e| e.message)?,
                ));
            }
            let wide_ok = oj_object(vec![
                ("type".to_owned(), OrderedJson::String(Arc::from("object"))),
                ("properties".to_owned(), oj_object(props_140)),
            ]);
            let grammar = json_schema_to_grammar(&wide_ok).map_err(|e| e.message)?;
            assert!(
                compile_ok(&grammar),
                "140 optional properties must produce a compilable grammar"
            );

            // 4,095 optional properties trip MAX_GENERATED_RULES, stop immediately,
            // and return a short, bounded error message.
            let mut props_4095 = Vec::new();
            for i in 0..4_095usize {
                props_4095.push((format!("{i}"), oj_object(Vec::new())));
            }
            let wide_err = oj_object(vec![
                ("type".to_owned(), OrderedJson::String(Arc::from("object"))),
                ("properties".to_owned(), oj_object(props_4095)),
            ]);
            let started = std::time::Instant::now();
            let Err(err) = json_schema_to_grammar(&wide_err) else {
                return Err("4,095 optional properties must exceed the rule budget".into());
            };
            assert!(
                started.elapsed() < std::time::Duration::from_secs(1),
                "4,095 optional properties must fail fast, took {:?}",
                started.elapsed()
            );
            assert!(
                err.message.contains("more than 4096 rules"),
                "expected rule budget error, got: {}",
                err.message
            );
            assert!(
                err.message.len() < 256,
                "error message must stay short, got {} bytes",
                err.message.len()
            );
            Ok(())
        })?;
    handle.join().map_err(|_| "test thread panicked")??;
    Ok(())
}

#[test]
fn type_array_clones_share_subtrees() -> Result<(), Box<dyn std::error::Error>> {
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            // A 40-deep type-array chain over a 2 MB leaf: the Arc-backed tree keeps
            // every clone a refcount bump, so conversion stays fast and bounded by
            // the visit budget.
            let leaf_description = "x".repeat(2_000_000);
            let mut schema = oj_object(vec![(
                "description".to_owned(),
                OrderedJson::String(Arc::from(leaf_description.as_str())),
            )]);
            for _ in 0..40 {
                schema = oj_object(vec![
                    (
                        "type".to_owned(),
                        oj_array(vec![OrderedJson::String(Arc::from("object")); 16]),
                    ),
                    (
                        "properties".to_owned(),
                        oj_object(vec![("a".to_owned(), schema)]),
                    ),
                ]);
            }
            let started = std::time::Instant::now();
            let outcome = json_schema_to_grammar(&schema);
            assert!(
                started.elapsed() < std::time::Duration::from_secs(2),
                "the type-array chain must fail fast on the visit budget"
            );
            assert!(
                outcome.is_err(),
                "40 deep x 16 alternatives hits the budget"
            );
            Ok(())
        })?;
    handle.join().map_err(|_| "test thread panicked")??;
    Ok(())
}

#[test]
fn nested_distinct_refs_share_overlapping_subtrees() -> Result<(), Box<dyn std::error::Error>> {
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            // 100 nested distinct pointers (#/n/a, #/n/a/a, ... 100 deep) where
            // every target subtree carries the same 2 MB leaf. Arc-backed storage
            // shares the leaf across targets, so conversion stays fast and bounded
            // instead of copying the leaf once per level.
            let leaf_description = "x".repeat(2_000_000);
            let leaf = oj_object(vec![(
                "description".to_owned(),
                OrderedJson::String(Arc::from(leaf_description.as_str())),
            )]);
            // The chain under "n": level d = {"a": level d+1}, with the leaf at the
            // bottom, so pointer #/n + "/a".repeat(k) reaches depth k.
            let mut chain = leaf.clone();
            for _ in 0..100usize {
                chain = oj_object(vec![("a".to_owned(), chain)]);
            }
            let mut properties = Vec::new();
            let mut required = Vec::new();
            for k in 1..=100usize {
                properties.push((
                    format!("p{k}"),
                    oj_object(vec![(
                        "$ref".to_owned(),
                        OrderedJson::String(Arc::from(format!("#/n{}", "/a".repeat(k)).as_str())),
                    )]),
                ));
                required.push(OrderedJson::String(Arc::from(format!("p{k}").as_str())));
            }
            let schema = oj_object(vec![
                ("n".to_owned(), chain),
                ("type".to_owned(), OrderedJson::String(Arc::from("object"))),
                ("properties".to_owned(), oj_object(properties)),
                ("required".to_owned(), oj_array(required)),
            ]);
            let started = std::time::Instant::now();
            let outcome = json_schema_to_grammar(&schema);
            assert!(
                started.elapsed() < std::time::Duration::from_secs(2),
                "nested distinct refs must resolve fast"
            );
            assert!(
                outcome.is_ok(),
                "100 nested pointers under the depth and ref budgets convert"
            );
            Ok(())
        })?;
    handle.join().map_err(|_| "test thread panicked")??;
    Ok(())
}
