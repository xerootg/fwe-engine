//! Converted-schema tests: fixture parity against the reference converter, the
//! order-preserving JSON visitor, and the untrusted-schema depth guards.

use super::{
    MAX_SCHEMA_DEPTH, OrderedJson, SchemaInfo, build_repetition, gbnf_format_literal,
    json_schema_to_grammar,
};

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
                assert_eq!(
                    actual.trim(),
                    expected.trim(),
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
        items,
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
    let mut referenced =
        OrderedJson::parse(r##"{"$ref": "#/$defs/str", "$defs": {"str": {"type": "string"}}}"##)?;
    info.resolve_refs(&mut referenced)?;
    assert!(info.resolves_to_string(&referenced));

    // A two-hop $ref chain resolves through the intermediate reference.
    let mut chained = OrderedJson::parse(
        r##"{"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"type": "string"}}}"##,
    )?;
    info.resolve_refs(&mut chained)?;
    let got = info.resolves_to_string(&chained);
    assert!(
        got,
        "the two-hop chain resolves to a string; refs registered by resolve_refs"
    );

    // A cyclic $ref chain is not a string, and does not recurse forever. A fresh probe
    // per schema, like the serve path uses.
    let mut fresh = SchemaInfo::new();
    let mut cyclic = OrderedJson::parse(
        r##"{"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}}"##,
    )?;
    fresh.resolve_refs(&mut cyclic)?;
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
            let mut schema = OrderedJson::Object(vec![(
                "allOf".to_owned(),
                OrderedJson::Array(vec![integer]),
            )]);
            for _ in 0..200 {
                schema = OrderedJson::Object(vec![(
                    "allOf".to_owned(),
                    OrderedJson::Array(vec![schema]),
                )]);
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
