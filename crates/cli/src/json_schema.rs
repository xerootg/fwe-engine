//! JSON Schema to GBNF conversion: an order-preserving JSON AST, the schema converter, and
//! the schema probes behind `response_format` / `json_schema` on `fwe serve`.
//!
//! The converter follows the reference `json-schema-to-grammar` implementation: rule naming,
//! the sorted rule table, the builtin primitive and string-format rules, repetition and
//! integer-range construction, regex-to-GBNF pattern conversion, and `#/` JSON-Pointer
//! `$ref` resolution produce the same rule text the reference produces for the committed
//! fixture's schema shapes. Beyond that parity, the converter is hardened for untrusted
//! HTTP schemas with these deliberate differences:
//!
//! 1. everything bounded by [`MAX_SCHEMA_DEPTH`], [`MAX_SCHEMA_VISITS`],
//!    [`MAX_GENERATED_RULES`], [`MAX_GENERATED_BYTES`], [`MAX_RESOLVED_REFS`],
//!    [`MAX_TYPE_ALTERNATIVES`] and [`MAX_PROPERTY_NAME_CHARS`] is a request error instead
//!    of unbounded work, memory or recursion;
//! 2. integer bounds use checked arithmetic — out-of-range bounds, non-numeric counts and
//!    non-string `$ref`s are request errors;
//! 3. present-but-wrong-typed keywords (`oneOf`, `anyOf`, `allOf`, `enum`, `required`,
//!    `pattern`, `format`) are request errors wherever the converter visits a schema;
//! 4. external `$ref` URIs and `$ref`s that do not resolve are request errors, and `$ref`
//!    chains are walked past sibling keys;
//! 5. the additional-properties exclusion trie walks the JSON-escaped property key
//!    characters (the text a key takes inside JSON) with GBNF hex and backslash class
//!    escaping, so declared keys — ASCII or not — exclude their real JSON form;
//! 6. curly-brace pattern ranges with an inverted bound and non-numeric pattern counts
//!    are errors.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};

/// Upper bound on schema traversal depth (`$ref` resolution, schema visiting, pattern
/// conversion), so a deeply nested or self-referencing schema is a request error instead
/// of a call-stack overflow, which would abort the whole server process.
pub const MAX_SCHEMA_DEPTH: usize = 128;

/// Largest repetition/bounds count the converter accepts; at exactly this value a
/// `maxItems` / `maxLength` bound means "unbounded", as in the reference.
pub const MAX_COUNT: i64 = i32::MAX as i64;

/// An order-preserving JSON value: object keys keep their first-seen order and a repeated
/// key overwrites the value in place (last occurrence wins without moving the position),
/// matching the reference's ordered JSON. Heap variants are `Arc`-backed, so cloning a
/// schema subtree is an atomic refcount bump.
#[derive(Debug, Clone, PartialEq)]
pub enum OrderedJson {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    String(Arc<str>),
    Array(Arc<Vec<OrderedJson>>),
    Object(Arc<Vec<(String, OrderedJson)>>),
}

impl OrderedJson {
    /// Parses `text`, rejecting trailing content.
    #[allow(dead_code)] // the request path deserializes; parse is the programmatic entry
    pub fn parse(text: &str) -> Result<Self, JsonSchemaError> {
        serde_json::from_str(text).map_err(|err| JsonSchemaError {
            message: format!("invalid JSON: {err}"),
        })
    }

    /// Converts a parsed `serde_json::Value` into [`OrderedJson`] directly without
    /// serializing and re-parsing, bounded by [`MAX_SCHEMA_DEPTH`].
    pub(crate) fn from_serde_value(
        value: &serde_json::Value,
        depth: usize,
    ) -> Result<Self, JsonSchemaError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(JsonSchemaError {
                message: format!("schema nests deeper than {MAX_SCHEMA_DEPTH} levels"),
            });
        }
        match value {
            serde_json::Value::Null => Ok(Self::Null),
            serde_json::Value::Bool(b) => Ok(Self::Bool(*b)),
            serde_json::Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Ok(Self::Int(i))
                } else if let Some(u) = n.as_u64() {
                    Ok(Self::Uint(u))
                } else if let Some(f) = n.as_f64() {
                    Ok(Self::Float(f))
                } else {
                    Err(JsonSchemaError {
                        message: format!("unsupported JSON number: {n}"),
                    })
                }
            }
            serde_json::Value::String(s) => Ok(Self::String(Arc::from(s.as_str()))),
            serde_json::Value::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(Self::from_serde_value(item, depth + 1)?);
                }
                Ok(Self::Array(Arc::new(out)))
            }
            serde_json::Value::Object(map) => {
                let mut out = Vec::with_capacity(map.len());
                for (k, v) in map {
                    out.push((k.clone(), Self::from_serde_value(v, depth + 1)?));
                }
                Ok(Self::Object(Arc::new(out)))
            }
        }
    }

    /// The member `key` of an object, if present.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(members) => members
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    /// Whether this is an object containing `key`.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[must_use]
    pub fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }

    #[must_use]
    pub fn is_string(&self) -> bool {
        matches!(self, Self::String(_))
    }

    #[must_use]
    pub fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }

    /// The string value, or `None` for any other type.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// The array elements, or `None` for any other type.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// The object members, or `None` for any other type.
    #[must_use]
    pub fn as_object(&self) -> Option<&[(String, Self)]> {
        match self {
            Self::Object(members) => Some(members.as_slice()),
            _ => None,
        }
    }

    /// The signed integer value: `Int` as is, a `Uint` within range, or a `Float` truncated
    /// toward zero like the reference's numeric conversion; `None` otherwise.
    #[must_use]
    pub fn as_i64_lossy(&self) -> Option<i64> {
        match *self {
            Self::Int(v) => Some(v),
            Self::Uint(v) => i64::try_from(v).ok(),
            Self::Float(f) if f.is_finite() && f >= i64::MIN as f64 && f <= i64::MAX as f64 => {
                Some(f as i64)
            }
            _ => None,
        }
    }

    /// The integral value in the converter's accepted count range (`0..=[MAX_COUNT]`).
    fn as_count(&self, what: &str) -> Result<i64, JsonSchemaError> {
        let Some(v) = self.as_i64_lossy() else {
            return Err(Self::type_error(what, self));
        };
        if !(0..=MAX_COUNT).contains(&v) {
            return Err(JsonSchemaError {
                message: format!("{what} {v} is outside the supported range 0..={MAX_COUNT}"),
            });
        }
        Ok(v)
    }

    /// The integral value as a full-range signed integer.
    fn as_int_value(&self, what: &str) -> Result<i64, JsonSchemaError> {
        self.as_i64_lossy()
            .ok_or_else(|| Self::type_error(what, self))
    }

    fn type_error(what: &str, value: &Self) -> JsonSchemaError {
        JsonSchemaError {
            message: format!("{what} must be an integer, got {}", value.dump()),
        }
    }

    /// The compact JSON text of this value, with the reference's escaping.
    #[must_use]
    pub fn dump(&self) -> String {
        let mut out = String::new();
        self.dump_into(&mut out);
        out
    }

    fn dump_into(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Int(v) => out.push_str(&v.to_string()),
            Self::Uint(v) => out.push_str(&v.to_string()),
            Self::Float(f) => {
                // Integral floats below 1e16 keep one decimal, matching the reference's
                // number printer in that range; larger or non-integral floats use the
                // shortest round-trip form, which can differ from the reference.
                if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 {
                    out.push_str(&format!("{f:.1}"));
                } else {
                    out.push_str(&format!("{f}"));
                }
            }
            Self::String(s) => dump_json_string(s, out),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.dump_into(out);
                }
                out.push(']');
            }
            Self::Object(members) => {
                out.push('{');
                for (i, (key, value)) in members.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    dump_json_string(key, out);
                    out.push(':');
                    value.dump_into(out);
                }
                out.push('}');
            }
        }
    }
}

/// Appends `s` as a JSON string literal: the quote and backslash escaped, control
/// characters below 0x20 as the reference's short escapes or `\u00XX`.
fn dump_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

impl<'de> Deserialize<'de> for OrderedJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct OrderedJsonVisitor;
        impl<'de> Visitor<'de> for OrderedJsonVisitor {
            type Value = OrderedJson;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(OrderedJson::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(OrderedJson::Int(v))
            }

            fn visit_i128<E: de::Error>(self, v: i128) -> Result<Self::Value, E> {
                Ok(OrderedJson::Int(
                    i64::try_from(v).map_err(|_| de::Error::custom("integer out of range"))?,
                ))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(match i64::try_from(v) {
                    Ok(v) => OrderedJson::Int(v),
                    Err(_) => OrderedJson::Uint(v),
                })
            }

            fn visit_u128<E: de::Error>(self, v: u128) -> Result<Self::Value, E> {
                Ok(match u64::try_from(v) {
                    Ok(v) => OrderedJsonVisitor.visit_u64::<E>(v)?,
                    Err(_) => OrderedJson::Float(v as f64),
                })
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
                Ok(OrderedJson::Float(v))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(OrderedJson::String(Arc::from(v)))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(OrderedJson::Null)
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(OrderedJson::Null)
            }

            fn visit_some<D: Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> Result<Self::Value, D::Error> {
                OrderedJson::deserialize(deserializer)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(OrderedJson::Array(Arc::new(items)))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                // First-seen key order holds; a repeated key overwrites in place. Small
                // objects scan linearly; past a threshold an index map keeps large
                // objects linear-time.
                const INDEX_THRESHOLD: usize = 16;
                let mut members: Vec<(String, OrderedJson)> = Vec::new();
                let mut index: HashMap<String, usize> = HashMap::new();
                while let Some((key, value)) = map.next_entry::<String, OrderedJson>()? {
                    if members.len() == INDEX_THRESHOLD {
                        index = members
                            .iter()
                            .enumerate()
                            .map(|(i, (name, _))| (name.clone(), i))
                            .collect();
                    }
                    if members.len() < INDEX_THRESHOLD {
                        match members.iter_mut().find(|(name, _)| *name == key) {
                            Some(entry) => entry.1 = value,
                            None => members.push((key, value)),
                        }
                    } else {
                        match index.get(&key) {
                            Some(&i) => members[i].1 = value,
                            None => {
                                index.insert(key.clone(), members.len());
                                members.push((key, value));
                            }
                        }
                    }
                }
                Ok(OrderedJson::Object(Arc::new(members)))
            }
        }
        deserializer.deserialize_any(OrderedJsonVisitor)
    }
}

/// Why a schema could not be converted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonSchemaError {
    /// The accumulated conversion error lines (the reference joins its error list).
    pub message: String,
}

impl fmt::Display for JsonSchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for JsonSchemaError {}

/// The shared whitespace rule every grammar carries.
pub const SPACE_RULE: &str = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

struct BuiltinRule {
    content: &'static str,
    deps: &'static [&'static str],
}

const PRIMITIVE_RULES: &[(&str, BuiltinRule)] = &[
    (
        "boolean",
        BuiltinRule {
            content: "(\"true\" | \"false\") space",
            deps: &[],
        },
    ),
    (
        "decimal-part",
        BuiltinRule {
            content: "[0-9]{1,16}",
            deps: &[],
        },
    ),
    (
        "integral-part",
        BuiltinRule {
            content: "[0] | [1-9] [0-9]{0,15}",
            deps: &[],
        },
    ),
    (
        "number",
        BuiltinRule {
            content: "(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)? space",
            deps: &["integral-part", "decimal-part"],
        },
    ),
    (
        "integer",
        BuiltinRule {
            content: "(\"-\"? integral-part) space",
            deps: &["integral-part"],
        },
    ),
    (
        "value",
        BuiltinRule {
            content: "object | array | string | number | boolean | null",
            deps: &["object", "array", "string", "number", "boolean", "null"],
        },
    ),
    (
        "object",
        BuiltinRule {
            content: "\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? \"}\" space",
            deps: &["string", "value"],
        },
    ),
    (
        "array",
        BuiltinRule {
            content: "\"[\" space ( value (\",\" space value)* )? \"]\" space",
            deps: &["value"],
        },
    ),
    (
        "uuid",
        BuiltinRule {
            content: "\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\" space",
            deps: &[],
        },
    ),
    (
        "char",
        BuiltinRule {
            content: "[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})",
            deps: &[],
        },
    ),
    (
        "string",
        BuiltinRule {
            content: "\"\\\"\" char* \"\\\"\" space",
            deps: &["char"],
        },
    ),
    (
        "null",
        BuiltinRule {
            content: "\"null\" space",
            deps: &[],
        },
    ),
];

const STRING_FORMAT_RULES: &[(&str, BuiltinRule)] = &[
    (
        "date",
        BuiltinRule {
            content: "[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )",
            deps: &[],
        },
    ),
    (
        "time",
        BuiltinRule {
            content: "([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )",
            deps: &[],
        },
    ),
    (
        "date-time",
        BuiltinRule {
            content: "date \"T\" time",
            deps: &["date", "time"],
        },
    ),
    (
        "date-string",
        BuiltinRule {
            content: "\"\\\"\" date \"\\\"\" space",
            deps: &["date"],
        },
    ),
    (
        "time-string",
        BuiltinRule {
            content: "\"\\\"\" time \"\\\"\" space",
            deps: &["time"],
        },
    ),
    (
        "date-time-string",
        BuiltinRule {
            content: "\"\\\"\" date-time \"\\\"\" space",
            deps: &["date-time"],
        },
    ),
];

fn builtin(name: &str) -> Option<&'static BuiltinRule> {
    PRIMITIVE_RULES
        .iter()
        .chain(STRING_FORMAT_RULES.iter())
        .find(|(n, _)| *n == name)
        .map(|(_, rule)| rule)
}

fn is_reserved_name(name: &str) -> bool {
    name == "root"
        || PRIMITIVE_RULES.iter().any(|(n, _)| *n == name)
        || STRING_FORMAT_RULES.iter().any(|(n, _)| *n == name)
}

/// Escapes one character for a GBNF character class, using only the escapes the GBNF
/// parser accepts (hex forms for the specials the parser has no named escape for, so `-`
/// cannot form an accidental range and `^` cannot empty a negated class).
pub(crate) fn class_escape(c: char) -> String {
    match c {
        ']' => "\\]".to_owned(),
        '\\' => "\\\\".to_owned(),
        '-' => "\\x2D".to_owned(),
        '^' => "\\x5E".to_owned(),
        '"' => "\\\"".to_owned(),
        c if (c as u32) < 0x20 || (c as u32) == 0x7F => format!("\\x{:02X}", c as u32),
        c => c.to_string(),
    }
}

/// Escapes a literal for a GBNF quoted string.
pub fn gbnf_format_literal(literal: &str) -> String {
    let mut escaped = String::with_capacity(literal.len());
    for c in literal.chars() {
        match c {
            '\r' => escaped.push_str("\\r"),
            '\n' => escaped.push_str("\\n"),
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            c => escaped.push(c),
        }
    }
    format!("\"{escaped}\"")
}

/// Builds the GBNF repetition of `item_rule` for `[min_items, max_items]` with an optional
/// separator rule, exactly as the reference builds them.
pub fn build_repetition(
    item_rule: &str,
    min_items: i64,
    max_items: i64,
    separator_rule: &str,
) -> Result<String, JsonSchemaError> {
    let has_max = max_items != MAX_COUNT;

    if max_items == 0 {
        return Ok(String::new());
    }
    if min_items == 0 && max_items == 1 {
        return Ok(format!("{item_rule}?"));
    }

    if separator_rule.is_empty() {
        if min_items == 1 && !has_max {
            return Ok(format!("{item_rule}+"));
        }
        if min_items == 0 && !has_max {
            return Ok(format!("{item_rule}*"));
        }
        let max = if has_max {
            max_items.to_string()
        } else {
            String::new()
        };
        return Ok(format!("{item_rule}{{{min_items},{max}}}"));
    }

    let inner_min = if min_items == 0 {
        0
    } else {
        min_items.checked_sub(1).ok_or_else(|| JsonSchemaError {
            message: "repetition bound underflow".into(),
        })?
    };
    let inner_max = if has_max {
        max_items.checked_sub(1).ok_or_else(|| JsonSchemaError {
            message: "repetition bound underflow".into(),
        })?
    } else {
        max_items
    };
    let mut result = format!(
        "{item_rule} {}",
        build_repetition(
            &format!("({separator_rule} {item_rule})"),
            inner_min,
            inner_max,
            "",
        )?
    );
    if min_items == 0 {
        result = format!("({result})?");
    }
    Ok(result)
}

fn digit_range(out: &mut String, from: char, to: char) {
    out.push('[');
    if from == to {
        out.push(from);
    } else {
        out.push(from);
        out.push('-');
        out.push(to);
    }
    out.push(']');
}

fn more_digits(out: &mut String, min_digits: i32, max_digits: i32) {
    out.push_str("[0-9]");
    if min_digits == max_digits && min_digits == 1 {
        return;
    }
    out.push('{');
    out.push_str(&min_digits.to_string());
    if max_digits != min_digits {
        out.push(',');
        if max_digits != i32::MAX {
            out.push_str(&max_digits.to_string());
        }
    }
    out.push('}');
}

/// The shared-prefix decomposition of one digit position.
#[allow(clippy::only_used_in_recursion)] // the reference threads the same bound through
fn uniform_range(
    out: &mut String,
    from: &str,
    to: &str,
    decimals_left: i32,
) -> Result<(), JsonSchemaError> {
    let from = from.as_bytes();
    let to = to.as_bytes();
    let mut i = 0usize;
    while i < from.len() && i < to.len() && from[i] == to[i] {
        i += 1;
    }
    if i > 0 {
        out.push('"');
        out.push_str(
            std::str::from_utf8(&from[..i]).map_err(|_| JsonSchemaError {
                message: "integer bound is not a digit string".into(),
            })?,
        );
        out.push('"');
    }
    if i < from.len() && i < to.len() {
        if i > 0 {
            out.push(' ');
        }
        let sub_len = from.len() - i - 1;
        let from_c = from[i] as char;
        let to_c = to[i] as char;
        if sub_len > 0 {
            let from_sub = std::str::from_utf8(&from[i + 1..]).map_err(|_| JsonSchemaError {
                message: "integer bound is not a digit string".into(),
            })?;
            let to_sub = std::str::from_utf8(&to[i + 1..]).map_err(|_| JsonSchemaError {
                message: "integer bound is not a digit string".into(),
            })?;
            let sub_zeros = "0".repeat(sub_len);
            let sub_nines = "9".repeat(sub_len);

            let mut to_reached = false;
            out.push('(');
            if from_sub == sub_zeros {
                digit_range(
                    out,
                    from_c,
                    char::from_u32(u32::from(to_c) - 1).ok_or_else(|| JsonSchemaError {
                        message: "integer range underflow".into(),
                    })?,
                );
                out.push(' ');
                more_digits(out, sub_len as i32, sub_len as i32);
            } else {
                out.push('[');
                out.push(from_c);
                out.push_str("] (");
                uniform_range(out, from_sub, &sub_nines, decimals_left)?;
                out.push(')');
                if u32::from(from_c) + 1 < u32::from(to_c) {
                    out.push_str(" | ");
                    if to_sub == sub_nines {
                        digit_range(
                            out,
                            char::from_u32(u32::from(from_c) + 1).ok_or_else(|| {
                                JsonSchemaError {
                                    message: "integer range overflow".into(),
                                }
                            })?,
                            to_c,
                        );
                        to_reached = true;
                    } else {
                        digit_range(
                            out,
                            char::from_u32(u32::from(from_c) + 1).ok_or_else(|| {
                                JsonSchemaError {
                                    message: "integer range overflow".into(),
                                }
                            })?,
                            char::from_u32(u32::from(to_c) - 1).ok_or_else(|| JsonSchemaError {
                                message: "integer range underflow".into(),
                            })?,
                        );
                    }
                    out.push(' ');
                    more_digits(out, sub_len as i32, sub_len as i32);
                }
            }
            if !to_reached {
                out.push_str(" | ");
                digit_range(out, to_c, to_c);
                out.push(' ');
                uniform_range(out, &sub_zeros, to_sub, decimals_left)?;
            }
            out.push(')');
        } else {
            out.push('[');
            out.push(from_c);
            out.push('-');
            out.push(to_c);
            out.push(']');
        }
    }
    Ok(())
}

/// Builds the GBNF alternation matching the integers in `[min_value, max_value]`, exactly
/// as the reference's integer-range builder does (`decimals_left` bounds the digit runs of
/// an unbounded side, `top_level` selects the no-leading-zero form).
pub fn build_min_max_int(
    min_value: i64,
    max_value: i64,
    out: &mut String,
    decimals_left: i32,
    top_level: bool,
) -> Result<(), JsonSchemaError> {
    let has_min = min_value != i64::MIN;
    let has_max = max_value != i64::MAX;
    let decimals_left = if decimals_left < 1 { 1 } else { decimals_left };

    if has_min && has_max {
        if min_value < 0 && max_value < 0 {
            out.push_str("\"-\" (");
            build_min_max_int(
                max_value.checked_neg().ok_or_else(|| JsonSchemaError {
                    message: "integer bound overflow".into(),
                })?,
                min_value.checked_neg().ok_or_else(|| JsonSchemaError {
                    message: "integer bound overflow".into(),
                })?,
                out,
                decimals_left,
                true,
            )?;
            out.push(')');
            return Ok(());
        }

        let mut min_value = min_value;
        if min_value < 0 {
            out.push_str("\"-\" (");
            build_min_max_int(
                0,
                min_value.checked_neg().ok_or_else(|| JsonSchemaError {
                    message: "integer bound overflow".into(),
                })?,
                out,
                decimals_left,
                true,
            )?;
            out.push_str(") | ");
            min_value = 0;
        }

        let mut min_s = min_value.to_string();
        let max_s = max_value.to_string();
        let min_digits = min_s.len();
        let max_digits = max_s.len();

        for digits in min_digits..max_digits {
            uniform_range(out, &min_s, &"9".repeat(digits), decimals_left)?;
            min_s = format!("1{}", "0".repeat(digits));
            out.push_str(" | ");
        }
        uniform_range(out, &min_s, &max_s, decimals_left)?;
        return Ok(());
    }

    let less_decimals = std::cmp::max(decimals_left - 1, 1);

    if has_min {
        if min_value < 0 {
            out.push_str("\"-\" (");
            build_min_max_int(
                i64::MIN,
                min_value.checked_neg().ok_or_else(|| JsonSchemaError {
                    message: "integer bound overflow".into(),
                })?,
                out,
                decimals_left,
                false,
            )?;
            out.push_str(") | [0] | [1-9] ");
            more_digits(out, 0, decimals_left - 1);
        } else if min_value == 0 {
            if top_level {
                out.push_str("[0] | [1-9] ");
                more_digits(out, 0, less_decimals);
            } else {
                more_digits(out, 1, decimals_left);
            }
        } else if min_value <= 9 {
            let c = char::from_u32(
                u32::try_from(min_value).map_err(|_| JsonSchemaError {
                    message: "integer bound overflow".into(),
                })? + u32::from('0'),
            )
            .ok_or_else(|| JsonSchemaError {
                message: "integer bound overflow".into(),
            })?;
            let range_start = if top_level { '1' } else { '0' };
            if c > range_start {
                digit_range(
                    out,
                    range_start,
                    char::from_u32(u32::from(c) - 1).ok_or_else(|| JsonSchemaError {
                        message: "integer range underflow".into(),
                    })?,
                );
                out.push(' ');
                more_digits(out, 1, less_decimals);
                out.push_str(" | ");
            }
            digit_range(out, c, '9');
            out.push(' ');
            more_digits(out, 0, less_decimals);
        } else {
            let min_s = min_value.to_string();
            let len = min_s.len();
            let c = min_s.chars().next().ok_or_else(|| JsonSchemaError {
                message: "integer bound is empty".into(),
            })?;
            let rest: i64 = min_s[1..].parse().map_err(|_| JsonSchemaError {
                message: "integer bound is not a digit string".into(),
            })?;

            if c > '1' {
                digit_range(
                    out,
                    if top_level { '1' } else { '0' },
                    char::from_u32(u32::from(c) - 1).ok_or_else(|| JsonSchemaError {
                        message: "integer range underflow".into(),
                    })?,
                );
                out.push(' ');
                more_digits(out, len as i32, less_decimals);
                out.push_str(" | ");
            }
            digit_range(out, c, c);
            out.push_str(" (");
            build_min_max_int(rest, i64::MAX, out, less_decimals, false)?;
            out.push(')');
            if c < '9' {
                out.push_str(" | ");
                digit_range(
                    out,
                    char::from_u32(u32::from(c) + 1).ok_or_else(|| JsonSchemaError {
                        message: "integer range overflow".into(),
                    })?,
                    '9',
                );
                out.push(' ');
                more_digits(out, len as i32 - 1, less_decimals);
            }
        }
        return Ok(());
    }

    if has_max {
        if max_value >= 0 {
            if top_level {
                out.push_str("\"-\" [1-9] ");
                more_digits(out, 0, less_decimals);
                out.push_str(" | ");
            }
            build_min_max_int(0, max_value, out, decimals_left, true)?;
        } else {
            out.push_str("\"-\" (");
            build_min_max_int(
                max_value.checked_neg().ok_or_else(|| JsonSchemaError {
                    message: "integer bound overflow".into(),
                })?,
                i64::MAX,
                out,
                decimals_left,
                false,
            )?;
            out.push(')');
        }
        return Ok(());
    }

    Err(JsonSchemaError {
        message: "at least one of min_value or max_value must be set".into(),
    })
}

/// Upper bound on `visit` calls per conversion, so a schema whose alternatives fan out
/// (`{"type": ["object", "object"], ...}` nested in itself) is a fast request error
/// instead of exponential rule generation.
pub const MAX_SCHEMA_VISITS: usize = 4_096;

/// Upper bound on the rules one conversion may register.
pub const MAX_GENERATED_RULES: usize = 4_096;

/// Upper bound on the total rule text one conversion may produce.
pub const MAX_GENERATED_BYTES: usize = 1_048_576;

/// Upper bound on the `type` alternatives of one schema (JSON Schema defines seven
/// primitive types).
pub const MAX_TYPE_ALTERNATIVES: usize = 16;

/// Upper bound on the resolved `$ref` targets one conversion records.
pub const MAX_RESOLVED_REFS: usize = 1_024;

/// Longest property name (counted on the JSON-escaped key form) the additional-properties
/// exclusion trie accepts; longer names are a request error, keeping the trie walk shallow
/// enough for a debug-build stack.
pub const MAX_PROPERTY_NAME_CHARS: usize = 256;

/// Maximum number of error lines joined into a [`JsonSchemaError`] message.
const MAX_REPORTED_ERRORS: usize = 16;

/// Maximum byte length of a joined [`JsonSchemaError`] message.
const MAX_ERROR_MESSAGE_BYTES: usize = 4_096;

/// The state one schema conversion accumulates: the rule table with its budgets, the
/// resolved `$ref` targets, and the errors and warnings the conversion produces.
struct SchemaConverter {
    dotall: bool,
    rules: BTreeMap<String, String>,
    /// Per base name, the lowest suffix that may still be free, so collision suffixing is
    /// amortized constant time instead of a rescan from zero.
    next_rule_suffix: HashMap<String, usize>,
    /// Resolved `$ref` targets, shared through `Arc` so many references to one large node
    /// cost one copy.
    refs: HashMap<String, Arc<OrderedJson>>,
    refs_being_resolved: HashSet<String>,
    errors: Vec<String>,
    warnings: Vec<String>,
    visits: usize,
    all_of_enum_items: usize,
    rule_bytes: usize,
    budget_exceeded: bool,
}

impl SchemaConverter {
    fn new(dotall: bool) -> Self {
        let mut rules = BTreeMap::new();
        rules.insert("space".to_owned(), SPACE_RULE.to_owned());
        Self {
            dotall,
            rules,
            next_rule_suffix: HashMap::new(),
            refs: HashMap::new(),
            refs_being_resolved: HashSet::new(),
            errors: Vec::new(),
            warnings: Vec::new(),
            visits: 0,
            all_of_enum_items: 0,
            rule_bytes: 0,
            budget_exceeded: false,
        }
    }

    /// Inserts a rule under a name known to be free, within the size budgets. Once a
    /// budget is exceeded, records the error once and becomes a no-op so callers cannot
    /// accumulate millions of duplicate error lines.
    fn insert_new_rule(&mut self, key: &str, rule: &str) {
        if self.budget_exceeded {
            return;
        }
        if self.rules.len() >= MAX_GENERATED_RULES {
            self.budget_exceeded = true;
            self.errors.push(format!(
                "the schema generates more than {MAX_GENERATED_RULES} rules"
            ));
            return;
        }
        if self.rule_bytes + rule.len() > MAX_GENERATED_BYTES {
            self.budget_exceeded = true;
            self.errors.push(format!(
                "the schema generates more than {MAX_GENERATED_BYTES} bytes of rules"
            ));
            return;
        }
        self.rule_bytes += rule.len();
        self.rules.insert(key.to_owned(), rule.to_owned());
    }

    fn add_rule(&mut self, name: &str, rule: &str) -> String {
        let esc_name: String = replace_invalid_rule_chars(name);
        match self.rules.get(&esc_name) {
            Some(existing) if *existing == rule => return esc_name,
            Some(_) => {}
            None => {
                self.insert_new_rule(&esc_name, rule);
                return esc_name;
            }
        }
        let mut i = self.next_rule_suffix.get(&esc_name).copied().unwrap_or(0);
        let key = loop {
            let key = format!("{esc_name}{i}");
            match self.rules.get(&key) {
                Some(existing) if *existing == rule => return key,
                Some(_) => i += 1,
                None => break key,
            }
        };
        self.next_rule_suffix.insert(esc_name, i + 1);
        self.insert_new_rule(&key, rule);
        key
    }

    /// [`Self::add_primitive`] for a rule looked up by its own table key.
    fn add_known_primitive(&mut self, name: &str) -> String {
        self.add_known_primitive_by(name, name)
    }

    /// [`Self::add_primitive`] for a table key whose rule name may differ.
    fn add_known_primitive_by(&mut self, rule_name: &str, table_key: &str) -> String {
        match builtin(table_key) {
            Some(rule) => self.add_primitive(rule_name, rule),
            None => {
                self.errors.push(format!("Rule {table_key} not known"));
                String::new()
            }
        }
    }

    fn add_primitive(&mut self, name: &str, rule: &BuiltinRule) -> String {
        let n = self.add_rule(name, rule.content);
        for dep in rule.deps {
            let Some(dep_rule) = builtin(dep) else {
                self.errors.push(format!("Rule {dep} not known"));
                continue;
            };
            if !self.rules.contains_key(*dep) {
                self.add_primitive(dep, dep_rule);
            }
        }
        n
    }

    fn generate_union_rule(
        &mut self,
        name: &str,
        alt_schemas: &[OrderedJson],
        depth: usize,
    ) -> Result<String, JsonSchemaError> {
        let mut rules = Vec::with_capacity(alt_schemas.len());
        for (i, alt) in alt_schemas.iter().enumerate() {
            let alt_name = if name.is_empty() {
                format!("alternative-{i}")
            } else {
                format!("{name}-{i}")
            };
            rules.push(self.visit(alt, &alt_name, depth)?);
        }
        Ok(rules.join(" | "))
    }

    fn get_dot(&mut self) -> String {
        let rule = if self.dotall {
            "[\\U00000000-\\U0010FFFF]"
        } else {
            "[^\\x0A\\x0D]"
        };
        self.add_rule("dot", rule)
    }

    /// Converts a `^...$` regular expression into a GBNF sequence.
    fn visit_pattern(&mut self, pattern: &str, name: &str) -> String {
        if !(pattern.starts_with('^') && pattern.ends_with('$')) {
            self.errors
                .push("Pattern must start with '^' and end with '$'".to_owned());
            return String::new();
        }
        let sub_pattern = &pattern[1..pattern.len() - 1];
        let mut sub_rule_ids: HashMap<String, String> = HashMap::new();
        let mut state = PatternState {
            sub_pattern,
            i: 0,
            sub_rule_ids: &mut sub_rule_ids,
        };
        let transformed = match self.transform(&mut state, name, 0) {
            Ok(result) => result,
            Err(()) => return String::new(),
        };
        let body = if transformed.1 {
            format!("\"{}\"", transformed.0)
        } else {
            transformed.0
        };
        self.add_rule(name, &format!("\"\\\"\" ({body}) \"\\\"\" space"))
    }

    /// One pass of the pattern transformer: a `literal_or_rule` sequence joined into a
    /// single rule reference or quoted literal.
    fn transform(
        &mut self,
        state: &mut PatternState<'_>,
        name: &str,
        depth: usize,
    ) -> Result<(String, bool), ()> {
        if depth > MAX_SCHEMA_DEPTH {
            self.errors
                .push("Pattern nests deeper than the supported depth".to_owned());
            return Err(());
        }
        // The walk tracks byte offsets into `sub_pattern` (ASCII marker bytes like `(`,
        // `?` and `:` can be compared at the byte level because multi-byte characters
        // never contain bytes below 0x80), but every character is read through
        // [`char_at`] and every advance steps one whole UTF-8 character, so no slice
        // index can land inside a multi-byte character.
        let sub_pattern = state.sub_pattern;
        let char_at = |i: usize| -> char {
            sub_pattern
                .get(i..)
                .and_then(|rest| rest.chars().next())
                .unwrap_or('\u{fffd}')
        };
        let mut i = state.i;
        let start = i;
        let length = sub_pattern.len();
        let bytes = sub_pattern.as_bytes();
        let mut seq: Vec<(String, bool)> = Vec::new();

        let join_seq = |seq: &[(String, bool)]| -> (String, bool) {
            let mut ret: Vec<(String, bool)> = Vec::new();
            let mut literal = String::new();
            for (s, is_literal) in seq {
                if *is_literal {
                    literal.push_str(s);
                } else {
                    if !literal.is_empty() {
                        ret.push((std::mem::take(&mut literal), true));
                    }
                    ret.push((s.clone(), false));
                }
            }
            if !literal.is_empty() {
                ret.push((literal, true));
            }
            let results: Vec<String> = ret
                .iter()
                .map(|(s, is_literal)| {
                    if *is_literal {
                        format!("\"{s}\"")
                    } else {
                        s.clone()
                    }
                })
                .collect();
            (results.join(" "), false)
        };

        let to_rule = |ls: &(String, bool)| -> String {
            if ls.1 {
                format!("\"{}\"", ls.0)
            } else {
                ls.0.clone()
            }
        };

        while i < length {
            if self.budget_exceeded {
                return Err(());
            }
            let c = char_at(i);
            if c == '.' {
                let dot = self.get_dot();
                seq.push((dot, false));
                i += 1;
            } else if c == '(' {
                i += 1;
                if i < length && bytes[i] == b'?' {
                    if i + 1 < length && bytes[i + 1] == b':' {
                        i += 2; // non-capturing group: treat as a regular group
                    } else {
                        // Lookahead/lookbehind is not supported; skip the group.
                        self.warnings.push("Unsupported pattern syntax".to_owned());
                        let mut d = 1;
                        while i < length && d > 0 {
                            if bytes[i] == b'\\' && i + 1 < length {
                                i += 1 + char_at(i + 1).len_utf8();
                            } else {
                                if bytes[i] == b'(' {
                                    d += 1;
                                } else if bytes[i] == b')' {
                                    d -= 1;
                                }
                                i += char_at(i).len_utf8();
                            }
                        }
                        continue;
                    }
                }
                state.i = i;
                let (inner, _) = self.transform(state, name, depth + 1)?;
                i = state.i;
                seq.push((format!("({inner})"), false));
            } else if c == ')' {
                i += 1;
                if start > 0
                    && bytes[start - 1] != b'('
                    && !(start >= 2 && bytes[start - 2] == b'?' && bytes[start - 1] == b':')
                {
                    self.errors.push("Unbalanced parentheses".to_owned());
                }
                state.i = i;
                return Ok(join_seq(&seq));
            } else if c == '[' {
                let mut square_brackets = String::from("[");
                i += 1;
                while i < length && bytes[i] != b']' {
                    if bytes[i] == b'\\' && i + 1 < length {
                        square_brackets.push('\\');
                        let escaped = char_at(i + 1);
                        square_brackets.push(escaped);
                        i += 1 + escaped.len_utf8();
                    } else {
                        let ch = char_at(i);
                        square_brackets.push(ch);
                        i += ch.len_utf8();
                    }
                }
                if i >= length {
                    self.errors.push("Unbalanced square brackets".to_owned());
                }
                square_brackets.push(']');
                i += 1;
                seq.push((square_brackets, false));
            } else if c == '|' {
                seq.push(("|".to_owned(), false));
                i += 1;
            } else if c == '*' || c == '+' || c == '?' {
                match seq.last_mut() {
                    Some(last) => *last = (format!("{}{c}", to_rule(last)), false),
                    None => {
                        self.errors
                            .push("Quantifier without a preceding element".to_owned());
                        return Err(());
                    }
                }
                i += 1;
            } else if c == '{' {
                let mut curly_brackets = String::from("{");
                i += 1;
                while i < length && bytes[i] != b'}' {
                    curly_brackets.push(char_at(i));
                    i += char_at(i).len_utf8();
                }
                if i >= length {
                    self.errors.push("Unbalanced curly brackets".to_owned());
                }
                curly_brackets.push('}');
                i += 1;
                let nums: Vec<&str> = curly_brackets[1..curly_brackets.len() - 1]
                    .split(',')
                    .collect();
                let mut min_times: i64 = 0;
                let mut max_times: i64 = MAX_COUNT;
                if nums.len() == 1 {
                    match nums[0].trim().parse::<i64>() {
                        Ok(v) if (0..=MAX_COUNT).contains(&v) => min_times = v,
                        _ => {
                            self.errors
                                .push("Invalid number in curly brackets".to_owned());
                            return Err(());
                        }
                    }
                    max_times = min_times;
                } else if nums.len() != 2 {
                    self.errors
                        .push("Wrong number of values in curly brackets".to_owned());
                } else {
                    if !nums[0].trim().is_empty() {
                        match nums[0].trim().parse::<i64>() {
                            Ok(v) if (0..=MAX_COUNT).contains(&v) => min_times = v,
                            _ => {
                                self.errors
                                    .push("Invalid number in curly brackets".to_owned());
                                return Err(());
                            }
                        }
                    }
                    if !nums[1].trim().is_empty() {
                        match nums[1].trim().parse::<i64>() {
                            Ok(v) if (0..=MAX_COUNT).contains(&v) => max_times = v,
                            _ => {
                                self.errors
                                    .push("Invalid number in curly brackets".to_owned());
                                return Err(());
                            }
                        }
                    }
                }
                let Some(last) = seq.last_mut() else {
                    self.errors
                        .push("Quantifier without a preceding element".to_owned());
                    return Err(());
                };
                let sub_is_literal = last.1;
                if !sub_is_literal {
                    // The reference numbers generated rules after inserting the key, so
                    // the first generated rule of a pattern is `name-1`.
                    state.sub_rule_ids.entry(last.0.clone()).or_default();
                    let next_id = state.sub_rule_ids.len();
                    if let Some(entry) = state.sub_rule_ids.get_mut(&last.0.clone()) {
                        if entry.is_empty() {
                            *entry = self.add_rule(&format!("{name}-{next_id}"), &last.0);
                        }
                        last.0 = entry.clone();
                    }
                }
                let sub = last.0.clone();
                let built = if min_times > max_times {
                    self.errors
                        .push("Repetition upper bound below its lower bound".to_owned());
                    return Err(());
                } else {
                    build_repetition(
                        &if sub_is_literal {
                            format!("\"{sub}\"")
                        } else {
                            sub.clone()
                        },
                        min_times,
                        max_times,
                        "",
                    )
                    .map_err(|_| ())?
                };
                *last = (built, false);
            } else {
                let mut literal = String::new();
                let is_non_literal = |c: char| NON_LITERAL_CHARS.contains(c);
                while i < length {
                    if bytes[i] == b'\\' && i + 1 < length {
                        let next = char_at(i + 1);
                        if ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS.contains(next) {
                            i += 1;
                            literal.push(char_at(i));
                            i += 1;
                        } else {
                            literal.push('\\');
                            literal.push(next);
                            i += 1 + next.len_utf8();
                        }
                    } else if bytes[i] == b'"' {
                        literal.push_str("\\\"");
                        i += 1;
                    } else {
                        let ch = char_at(i);
                        let next_is_special =
                            sub_pattern[i..].chars().nth(1).is_some_and(is_non_literal);
                        if !is_non_literal(ch)
                            && (i + ch.len_utf8() == length
                                || literal.is_empty()
                                || bytes[i + 1] == b'.'
                                || !next_is_special)
                        {
                            literal.push(ch);
                            i += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                if !literal.is_empty() {
                    seq.push((literal, true));
                } else {
                    // Nothing consumable at this position; skip one character to make
                    // progress.
                    i += char_at(i).len_utf8();
                }
            }
        }
        state.i = i;
        Ok(join_seq(&seq))
    }

    /// Builds a string rule that matches any JSON string but the given ones: a trie walk
    /// over the JSON-escaped key characters, with GBNF class escaping, so declared keys
    /// exclude their exact JSON form.
    fn not_strings(&mut self, strings: &[String]) -> Result<String, JsonSchemaError> {
        struct TrieNode {
            children: BTreeMap<char, TrieNode>,
            is_end_of_string: bool,
        }
        impl TrieNode {
            fn new() -> Self {
                Self {
                    children: BTreeMap::new(),
                    is_end_of_string: false,
                }
            }
            fn insert(&mut self, s: &str) -> Result<(), JsonSchemaError> {
                let mut node = self;
                let mut chars = 0usize;
                for c in s.chars() {
                    chars += 1;
                    if chars > MAX_PROPERTY_NAME_CHARS {
                        return Err(JsonSchemaError {
                            message: format!(
                                "property names longer than {MAX_PROPERTY_NAME_CHARS} \
                                 characters are not supported"
                            ),
                        });
                    }
                    node = node.children.entry(c).or_insert_with(TrieNode::new);
                }
                node.is_end_of_string = true;
                Ok(())
            }
        }

        let mut trie = TrieNode::new();
        for s in strings {
            // The grammar matches JSON text, where a key appears in its JSON-escaped
            // form (the same text the property's own `-kv` literal carries) — walk that.
            let dumped = OrderedJson::String(Arc::from(s.as_str())).dump();
            let escaped_key = &dumped[1..dumped.len() - 1];
            trie.insert(escaped_key)?;
        }

        let char_rule = self.add_known_primitive("char");

        fn visit(
            node: &TrieNode,
            char_rule: &str,
            out: &mut String,
        ) -> Result<(), JsonSchemaError> {
            let mut rejects = String::new();
            let mut first = true;
            for (c, child) in &node.children {
                if first {
                    first = false;
                } else {
                    out.push_str(" | ");
                }
                let escaped = class_escape(*c);
                rejects.push_str(&escaped);
                out.push('[');
                out.push_str(&escaped);
                out.push(']');
                if !child.children.is_empty() {
                    out.push_str(" (");
                    visit(child, char_rule, out)?;
                    out.push(')');
                } else if child.is_end_of_string {
                    out.push_str(&format!(" {char_rule}+"));
                }
            }
            if !node.children.is_empty() {
                if !first {
                    out.push_str(" | ");
                }
                out.push_str(&format!("[^\"{rejects}] {char_rule}*"));
            }
            Ok(())
        }

        let mut out = String::from("[\"] ( ");
        visit(&trie, &char_rule, &mut out)?;
        out.push_str(" )");
        if !trie.is_end_of_string {
            out.push('?');
        }
        out.push_str(" [\"] space");
        Ok(out)
    }

    fn resolve_ref(&mut self, ref_str: &str, depth: usize) -> Result<String, JsonSchemaError> {
        let (scope, fragment) = ref_str.split_once('#').unwrap_or(("", ref_str));
        let ref_name = if scope.is_empty() {
            format!("ref{}", replace_invalid_rule_chars(fragment))
        } else {
            format!(
                "{}-ref{}",
                replace_invalid_rule_chars(scope),
                replace_invalid_rule_chars(fragment)
            )
        };
        if !self.rules.contains_key(&ref_name) && !self.refs_being_resolved.contains(ref_str) {
            self.refs_being_resolved.insert(ref_str.to_owned());
            let resolved = self
                .refs
                .get(ref_str)
                .cloned()
                .unwrap_or_else(|| Arc::new(OrderedJson::Null));
            // The reference replaces the ref name with the visited rule's final name.
            let final_name = self.visit(&resolved, &ref_name, depth)?;
            self.refs_being_resolved.remove(ref_str);
            return Ok(final_name);
        }
        Ok(ref_name)
    }

    fn build_object_rule(
        &mut self,
        properties: &[(String, OrderedJson)],
        required: &BTreeSet<String>,
        name: &str,
        additional_properties: Option<&OrderedJson>,
        depth: usize,
    ) -> Result<String, JsonSchemaError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(JsonSchemaError {
                message: format!("schema nests deeper than {MAX_SCHEMA_DEPTH} levels"),
            });
        }
        let mut required_props: Vec<String> = Vec::new();
        let mut optional_props: Vec<String> = Vec::new();
        let mut prop_kv_rule_names: HashMap<String, String> = HashMap::new();
        let mut prop_names: Vec<String> = Vec::new();
        for (prop_name, prop_schema) in properties {
            if self.budget_exceeded {
                self.check_errors()?;
            }
            let kv_base = if name.is_empty() {
                prop_name.clone()
            } else {
                format!("{name}-{prop_name}")
            };
            let prop_rule_name = self.visit(prop_schema, &kv_base, depth + 1)?;
            let kv_rule = self.add_rule(
                &format!("{kv_base}-kv"),
                &format!(
                    "{} space \":\" space {prop_rule_name}",
                    format_literal(&OrderedJson::String(Arc::from(prop_name.as_str())).dump())
                ),
            );
            prop_kv_rule_names.insert(prop_name.clone(), kv_rule);
            if required.contains(prop_name) {
                required_props.push(prop_name.clone());
            } else {
                optional_props.push(prop_name.clone());
            }
            prop_names.push(prop_name.clone());
        }
        let open_properties = match additional_properties {
            Some(OrderedJson::Bool(true)) => true,
            Some(OrderedJson::Bool(_)) | None => false,
            Some(value) if value.is_object() => true,
            Some(_) => false,
        };
        if open_properties {
            let sub_name = if name.is_empty() {
                "additional".to_owned()
            } else {
                format!("{name}-additional")
            };
            let value_rule = match additional_properties {
                Some(value) if value.is_object() => {
                    self.visit(value, &format!("{sub_name}-value"), depth + 1)?
                }
                _ => self.add_known_primitive("value"),
            };
            let key_rule = if prop_names.is_empty() {
                self.add_known_primitive("string")
            } else {
                let not_strings = self.not_strings(&prop_names)?;
                self.add_rule(&format!("{sub_name}-k"), &not_strings)
            };
            let kv_rule = self.add_rule(
                &format!("{sub_name}-kv"),
                &format!("{key_rule} \":\" space {value_rule}"),
            );
            prop_kv_rule_names.insert("*".to_owned(), kv_rule);
            optional_props.push("*".to_owned());
        }

        let mut rule = String::from("\"{\" space ");
        for (i, prop) in required_props.iter().enumerate() {
            if i > 0 {
                rule.push_str(" \",\" space ");
            }
            rule.push_str(prop_kv_rule_names.get(prop).map_or("", String::as_str));
        }

        if !optional_props.is_empty() {
            rule.push_str(" (");
            if !required_props.is_empty() {
                rule.push_str(" \",\" space ( ");
            }

            // Build the optional-property suffix `-rest` rules in one linear bottom-up
            // pass: `rest_name_after[j]` is the rule covering `optional_props[j + 1..]`,
            // registered under `{rule_prefix}{optional_props[j]}-rest` from the rightmost
            // suffix leftward — the exact registration order of the reference's recursive
            // helper, without its O(n^2) recomputation or call-stack recursion.
            let rule_prefix = if name.is_empty() {
                String::new()
            } else {
                format!("{name}-")
            };
            let m = optional_props.len();
            let mut rest_name_after: Vec<Option<String>> = vec![None; m];
            let mut next_opt_tail = String::new();
            for j in (1..m).rev() {
                if self.budget_exceeded {
                    self.check_errors()?;
                }
                let k_next = &optional_props[j];
                let kv_next = prop_kv_rule_names.get(k_next).map_or("", String::as_str);
                let mut opt_tail = format!(
                    "( \",\" space {kv_next} ){}",
                    if k_next == "*" { "*" } else { "?" }
                );
                if !next_opt_tail.is_empty() {
                    opt_tail.push(' ');
                    opt_tail.push_str(&next_opt_tail);
                }
                let k_prev = &optional_props[j - 1];
                let registered = self.add_rule(&format!("{rule_prefix}{k_prev}-rest"), &opt_tail);
                next_opt_tail = registered.clone();
                rest_name_after[j - 1] = Some(registered);
            }

            for (i, k) in optional_props.iter().enumerate() {
                if self.budget_exceeded {
                    self.check_errors()?;
                }
                if i > 0 {
                    rule.push_str(" | ");
                }
                let kv_rule_name = prop_kv_rule_names.get(k).map_or("", String::as_str);
                if k == "*" {
                    rule.push_str(&format!("{kv_rule_name} ( \",\" space {kv_rule_name} )*"));
                } else {
                    rule.push_str(kv_rule_name);
                }
                if let Some(rest_name) = &rest_name_after[i] {
                    rule.push(' ');
                    rule.push_str(rest_name);
                }
            }
            if !required_props.is_empty() {
                rule.push_str(" )");
            }
            rule.push_str(" )?");
        }

        rule.push_str(" \"}\" space");

        Ok(rule)
    }

    /// Validates the types of the structural keywords wherever they appear, so a
    /// wrong-typed keyword is a request error even where the converter would not read it.
    fn validate_schema_keyword_types(schema: &OrderedJson) -> Result<(), JsonSchemaError> {
        let Some(members) = schema.as_object() else {
            return Ok(());
        };
        for (key, value) in members {
            let wrong = match key.as_str() {
                "oneOf" | "anyOf" | "allOf" | "enum" | "required" => !value.is_array(),
                "pattern" | "format" => !value.is_string(),
                _ => false,
            };
            if wrong {
                return Err(Self::keyword_type_error(key, value));
            }
        }
        Ok(())
    }

    /// A present-but-wrong-typed keyword is a request error, like the reference's type
    /// checks.
    fn keyword_type_error(keyword: &str, value: &OrderedJson) -> JsonSchemaError {
        JsonSchemaError {
            message: format!(
                "{keyword} must be of the expected type, got {}",
                value.dump()
            ),
        }
    }

    fn generate_constant_rule(value: &OrderedJson) -> String {
        format_literal(&value.dump())
    }

    fn visit(
        &mut self,
        schema: &OrderedJson,
        name: &str,
        depth: usize,
    ) -> Result<String, JsonSchemaError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(JsonSchemaError {
                message: format!("schema nests deeper than {MAX_SCHEMA_DEPTH} levels"),
            });
        }
        self.visits += 1;
        if self.visits > MAX_SCHEMA_VISITS {
            return Err(JsonSchemaError {
                message: format!(
                    "the schema needs more than {MAX_SCHEMA_VISITS} conversions to resolve"
                ),
            });
        }
        Self::validate_schema_keyword_types(schema)?;
        let schema_type = schema.get("type").cloned().unwrap_or(OrderedJson::Null);
        let schema_format = match schema.get("format") {
            None => "",
            Some(OrderedJson::String(text)) => text.as_ref(),
            Some(other) => {
                return Err(Self::keyword_type_error("format", other));
            }
        };
        let rule_name = if is_reserved_name(name) {
            format!("{name}-")
        } else if name.is_empty() {
            "root".to_owned()
        } else {
            name.to_owned()
        };

        if let Some(reference) = schema.get("$ref").and_then(OrderedJson::as_str) {
            let target = self.resolve_ref(reference, depth + 1)?;
            return Ok(self.add_rule(&rule_name, &target));
        }
        let one_of = schema.get("oneOf");
        let any_of = schema.get("anyOf");
        for (keyword, value) in [("oneOf", one_of), ("anyOf", any_of)] {
            if let Some(value) = value {
                value
                    .as_array()
                    .ok_or_else(|| Self::keyword_type_error(keyword, value))?;
            }
        }
        if one_of.is_some() || any_of.is_some() {
            let alt_schemas = one_of
                .and_then(OrderedJson::as_array)
                .or_else(|| any_of.and_then(OrderedJson::as_array))
                .unwrap_or(&[]);
            let rule = self.generate_union_rule(name, alt_schemas, depth + 1)?;
            return Ok(self.add_rule(&rule_name, &rule));
        }
        if let Some(types) = schema_type.as_array() {
            if types.len() > MAX_TYPE_ALTERNATIVES {
                return Err(JsonSchemaError {
                    message: format!("a type array lists more than {MAX_TYPE_ALTERNATIVES} types"),
                });
            }
            let mut schema_types = Vec::with_capacity(types.len());
            for t in types {
                let mut schema_copy = schema.clone();
                set_member(&mut schema_copy, "type", t.clone());
                schema_types.push(schema_copy);
            }
            let rule = self.generate_union_rule(name, &schema_types, depth + 1)?;
            return Ok(self.add_rule(&rule_name, &rule));
        }
        if let Some(value) = schema.get("const") {
            let rule = format!("{} space", Self::generate_constant_rule(value));
            return Ok(self.add_rule(&rule_name, &rule));
        }
        if let Some(enum_value) = schema.get("enum") {
            let values = enum_value
                .as_array()
                .ok_or_else(|| Self::keyword_type_error("enum", enum_value))?;
            let enum_values: Vec<String> =
                values.iter().map(Self::generate_constant_rule).collect();
            let rule = format!("({}) space", enum_values.join(" | "));
            return Ok(self.add_rule(&rule_name, &rule));
        }
        let type_is_null_or_object =
            schema_type.is_null() || schema_type.as_str() == Some("object");
        let additional_relevant = schema
            .get("additionalProperties")
            .is_some_and(|ap| *ap != OrderedJson::Bool(true));
        if type_is_null_or_object && (schema.contains("properties") || additional_relevant) {
            let mut required = BTreeSet::new();
            if let Some(required_value) = schema.get("required") {
                let items = required_value
                    .as_array()
                    .ok_or_else(|| Self::keyword_type_error("required", required_value))?;
                for item in items {
                    if let Some(s) = item.as_str() {
                        required.insert(s.to_owned());
                    }
                }
            }
            let mut properties: Vec<(String, OrderedJson)> = Vec::new();
            if let Some(props) = schema.get("properties").and_then(OrderedJson::as_object) {
                properties.extend(props.iter().cloned());
            }
            let additional = schema.get("additionalProperties");
            let object_rule =
                self.build_object_rule(&properties, &required, name, additional, depth + 1)?;
            return Ok(self.add_rule(&rule_name, &object_rule));
        }
        let type_allows_all_of = type_is_null_or_object || schema_type.as_str() == Some("string");
        if type_allows_all_of && let Some(all_of_value) = schema.get("allOf") {
            all_of_value
                .as_array()
                .ok_or_else(|| Self::keyword_type_error("allOf", all_of_value))?;
            let mut required: BTreeSet<String> = BTreeSet::new();
            let mut properties: Vec<(String, OrderedJson)> = Vec::new();
            let mut enum_values: BTreeMap<String, usize> = BTreeMap::new();
            let all_of: Vec<OrderedJson> = schema
                .get("allOf")
                .and_then(OrderedJson::as_array)
                .map(<[OrderedJson]>::to_vec)
                .unwrap_or_default();
            for t in &all_of {
                if let Some(any) = t.get("anyOf").and_then(OrderedJson::as_array) {
                    for tt in any {
                        self.add_all_of_component(
                            tt,
                            false,
                            &mut required,
                            &mut properties,
                            &mut enum_values,
                            depth + 1,
                        )?;
                    }
                } else {
                    self.add_all_of_component(
                        t,
                        true,
                        &mut required,
                        &mut properties,
                        &mut enum_values,
                        depth + 1,
                    )?;
                }
            }
            if !enum_values.is_empty() {
                let enum_intersection: Vec<String> = enum_values
                    .iter()
                    .filter(|(_, count)| **count == all_of.len())
                    .map(|(rule, _)| rule.clone())
                    .collect();
                if !enum_intersection.is_empty() {
                    let rule = format!("({}) space", enum_intersection.join(" | "));
                    return Ok(self.add_rule(&rule_name, &rule));
                }
            }
            let object_rule =
                self.build_object_rule(&properties, &required, name, None, depth + 1)?;
            return Ok(self.add_rule(&rule_name, &object_rule));
        }
        let type_allows_array = schema_type.is_null() || schema_type.as_str() == Some("array");
        let has_items = schema.contains("items");
        let has_prefix_items = schema.contains("prefixItems");
        if type_allows_array && (has_items || has_prefix_items) {
            let items = if has_items {
                schema.get("items")
            } else {
                schema.get("prefixItems")
            };
            let Some(items) = items else {
                self.errors
                    .push("items or prefixItems must be present".to_owned());
                return Ok(String::new());
            };
            if let Some(tuple) = items.as_array() {
                let mut rule = String::from("\"[\" space ");
                for (i, item) in tuple.iter().enumerate() {
                    if i > 0 {
                        rule.push_str(" \",\" space ");
                    }
                    let item_name = if name.is_empty() {
                        format!("tuple-{i}")
                    } else {
                        format!("{name}-tuple-{i}")
                    };
                    rule.push_str(&self.visit(item, &item_name, depth + 1)?);
                }
                rule.push_str(" \"]\" space");
                return Ok(self.add_rule(&rule_name, &rule));
            }
            let item_name = if name.is_empty() {
                "item".to_owned()
            } else {
                format!("{name}-item")
            };
            let item_rule_name = self.visit(items, &item_name, depth + 1)?;
            let min_items = match schema.get("minItems") {
                Some(v) => v.as_count("minItems")?,
                None => 0,
            };
            let max_items = match schema.get("maxItems") {
                Some(v) => v.as_count("maxItems")?,
                None => MAX_COUNT,
            };
            let repetition =
                build_repetition(&item_rule_name, min_items, max_items, "\",\" space")?;
            let rule = format!("\"[\" space {repetition} \"]\" space");
            return Ok(self.add_rule(&rule_name, &rule));
        }
        let type_allows_string = schema_type.is_null() || schema_type.as_str() == Some("string");
        if type_allows_string && let Some(pattern_value) = schema.get("pattern") {
            let pattern = pattern_value
                .as_str()
                .ok_or_else(|| Self::keyword_type_error("pattern", pattern_value))?;
            return Ok(self.visit_pattern(pattern, &rule_name));
        }
        if type_allows_string && is_uuid_format(schema_format) {
            let target = if rule_name == "root" {
                "root"
            } else {
                schema_format
            };
            let Some(uuid_rule) = builtin("uuid") else {
                self.errors.push("Rule uuid not known".to_owned());
                return Ok(String::new());
            };
            return Ok(self.add_primitive(target, uuid_rule));
        }
        if type_allows_string
            && let Some((name_key, _)) = STRING_FORMAT_RULES
                .iter()
                .find(|(n, _)| *n == format!("{schema_format}-string"))
        {
            let prim_name = format!("{schema_format}-string");
            let Some(format_rule) = builtin(name_key) else {
                self.errors.push(format!("Rule {name_key} not known"));
                return Ok(String::new());
            };
            let prim = self.add_primitive(&prim_name, format_rule);
            return Ok(self.add_rule(&rule_name, &prim));
        }
        if schema_type.as_str() == Some("string")
            && (schema.contains("minLength") || schema.contains("maxLength"))
        {
            let char_rule = self.add_known_primitive("char");
            let min_len = match schema.get("minLength") {
                Some(v) => v.as_count("minLength")?,
                None => 0,
            };
            let max_len = match schema.get("maxLength") {
                Some(v) => v.as_count("maxLength")?,
                None => MAX_COUNT,
            };
            let repetition = build_repetition(&char_rule, min_len, max_len, "")?;
            let rule = format!("\"\\\"\" {repetition} \"\\\"\" space");
            return Ok(self.add_rule(&rule_name, &rule));
        }
        if schema_type.as_str() == Some("integer")
            && (schema.contains("minimum")
                || schema.contains("exclusiveMinimum")
                || schema.contains("maximum")
                || schema.contains("exclusiveMaximum"))
        {
            let mut min_value = i64::MIN;
            let mut max_value = i64::MAX;
            if let Some(v) = schema.get("minimum") {
                min_value = v.as_int_value("minimum")?;
            } else if let Some(v) = schema.get("exclusiveMinimum") {
                min_value = v
                    .as_int_value("exclusiveMinimum")?
                    .checked_add(1)
                    .ok_or_else(|| JsonSchemaError {
                        message: "exclusiveMinimum overflows the integer range".into(),
                    })?;
            }
            if let Some(v) = schema.get("maximum") {
                max_value = v.as_int_value("maximum")?;
            } else if let Some(v) = schema.get("exclusiveMaximum") {
                max_value = v
                    .as_int_value("exclusiveMaximum")?
                    .checked_sub(1)
                    .ok_or_else(|| JsonSchemaError {
                        message: "exclusiveMaximum underflows the integer range".into(),
                    })?;
            }
            let mut out = String::from("(");
            build_min_max_int(min_value, max_value, &mut out, 16, true)?;
            out.push_str(") space");
            return Ok(self.add_rule(&rule_name, &out));
        }
        if schema_is_empty(schema) || schema_type.as_str() == Some("object") {
            let prim = self.add_known_primitive("object");
            return Ok(self.add_rule(&rule_name, &prim));
        }
        if schema_type.is_null() && schema.is_object() {
            // No type constraint and no recognized structural keyword: any value.
            let prim = self.add_known_primitive("value");
            return Ok(self.add_rule(&rule_name, &prim));
        }
        let known_type = schema_type
            .as_str()
            .is_some_and(|t| PRIMITIVE_RULES.iter().any(|(n, _)| *n == t));
        if !known_type {
            self.errors
                .push(format!("Unrecognized schema: {}", schema.dump()));
            return Ok(String::new());
        }
        let type_name = schema_type.as_str().unwrap_or_default();
        let target = if rule_name == "root" {
            "root"
        } else {
            type_name
        };
        Ok(self.add_known_primitive_by(target, type_name))
    }

    fn add_all_of_component(
        &mut self,
        comp_schema: &OrderedJson,
        is_required: bool,
        required: &mut BTreeSet<String>,
        properties: &mut Vec<(String, OrderedJson)>,
        enum_values: &mut BTreeMap<String, usize>,
        depth: usize,
    ) -> Result<(), JsonSchemaError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(JsonSchemaError {
                message: format!("schema nests deeper than {MAX_SCHEMA_DEPTH} levels"),
            });
        }
        Self::validate_schema_keyword_types(comp_schema)?;
        // Merged components multiply a shared target's properties once per component;
        // count the work and bound the merged list so the multiplication stays a fast
        // request error.
        self.visits += 1;
        if self.visits > MAX_SCHEMA_VISITS {
            return Err(JsonSchemaError {
                message: format!(
                    "the schema needs more than {MAX_SCHEMA_VISITS} conversions to resolve"
                ),
            });
        }
        if let Some(reference) = comp_schema.get("$ref").and_then(OrderedJson::as_str) {
            let resolved = self
                .refs
                .get(reference)
                .cloned()
                .unwrap_or_else(|| Arc::new(OrderedJson::Null));
            return self.add_all_of_component(
                &resolved,
                is_required,
                required,
                properties,
                enum_values,
                depth + 1,
            );
        }
        if let Some(props) = comp_schema
            .get("properties")
            .and_then(OrderedJson::as_object)
        {
            for (key, value) in props {
                if properties.len() >= MAX_SCHEMA_VISITS {
                    return Err(JsonSchemaError {
                        message: format!("allOf merges more than {MAX_SCHEMA_VISITS} properties"),
                    });
                }
                properties.push((key.clone(), value.clone()));
                if is_required {
                    required.insert(key.clone());
                }
            }
            return Ok(());
        }
        if let Some(values) = comp_schema.get("enum").and_then(OrderedJson::as_array) {
            for v in values {
                self.all_of_enum_items += 1;
                if self.all_of_enum_items > MAX_SCHEMA_VISITS {
                    return Err(JsonSchemaError {
                        message: format!("allOf merges more than {MAX_SCHEMA_VISITS} enum values"),
                    });
                }
                let rule = Self::generate_constant_rule(v);
                *enum_values.entry(rule).or_insert(0) += 1;
            }
        }
        Ok(())
    }

    /// Resolves every internal `#/` JSON-Pointer `$ref` of `schema`, recording the
    /// referenced (sub)schemas. Pointers always walk the root document, as in the
    /// reference; external URIs are unsupported.
    fn prefix_internal_refs(
        node: &mut OrderedJson,
        url: &str,
        depth: usize,
    ) -> Result<(), JsonSchemaError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(JsonSchemaError {
                message: format!("schema nests deeper than {MAX_SCHEMA_DEPTH} levels"),
            });
        }
        match node {
            OrderedJson::Array(items) => {
                let items = Arc::make_mut(items);
                for item in items.iter_mut() {
                    Self::prefix_internal_refs(item, url, depth + 1)?;
                }
                Ok(())
            }
            OrderedJson::Object(members) => {
                let members = Arc::make_mut(members);
                for (key, value) in members.iter_mut() {
                    if key == "$ref" {
                        if let OrderedJson::String(s) = value
                            && s.starts_with("#/")
                        {
                            *value = OrderedJson::String(Arc::from(format!("{url}{s}")));
                        }
                    } else {
                        Self::prefix_internal_refs(value, url, depth + 1)?;
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn resolve_refs(
        &mut self,
        schema: &mut OrderedJson,
        url: &str,
        depth: usize,
    ) -> Result<(), JsonSchemaError> {
        if !url.is_empty() {
            Self::prefix_internal_refs(schema, url, depth)?;
        }
        let root_copy = schema.clone();
        self.resolve_refs_walk(schema, &root_copy, url, depth)
    }

    fn resolve_refs_walk(
        &mut self,
        node: &OrderedJson,
        root: &OrderedJson,
        url: &str,
        depth: usize,
    ) -> Result<(), JsonSchemaError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(JsonSchemaError {
                message: format!("schema nests deeper than {MAX_SCHEMA_DEPTH} levels"),
            });
        }
        match node {
            OrderedJson::Array(items) => {
                for item in items.iter() {
                    self.resolve_refs_walk(item, root, url, depth + 1)?;
                }
                Ok(())
            }
            OrderedJson::Object(_) => {
                // A `$ref` must be a string; anything else is a request error like the
                // reference's type check.
                let reference = match node.get("$ref") {
                    Some(OrderedJson::String(text)) => Some(text.to_string()),
                    Some(other) => {
                        return Err(JsonSchemaError {
                            message: format!("$ref must be a string, got {}", other.dump()),
                        });
                    }
                    None => None,
                };
                if let Some(reference) = reference
                    && !self.refs.contains_key(&reference)
                {
                    if self.refs.len() >= MAX_RESOLVED_REFS {
                        return Err(JsonSchemaError {
                            message: format!(
                                "the schema resolves more than {MAX_RESOLVED_REFS} references"
                            ),
                        });
                    }
                    let expected_prefix = format!("{url}#/");
                    let Some(rest) = reference.strip_prefix(&expected_prefix) else {
                        return Err(JsonSchemaError {
                            message: format!("Unsupported ref: {reference}"),
                        });
                    };
                    // The pointer walks the root by reference; only the resolved target
                    // is cloned once and shared through an `Arc`.
                    let mut current: &OrderedJson = root;
                    for sel in rest.split('/') {
                        // RFC 6901 array indices are "0" or a non-zero digit run.
                        if current.is_array() && sel.len() > 1 && sel.starts_with('0') {
                            return Err(JsonSchemaError {
                                message: format!(
                                    "Error resolving ref {reference}: {sel} is not a JSON \
                                     Pointer array index"
                                ),
                            });
                        }
                        let resolved = match current {
                            OrderedJson::Object(_) => current.get(sel),
                            OrderedJson::Array(items) => {
                                sel.parse::<usize>().ok().and_then(|index| items.get(index))
                            }
                            _ => None,
                        };
                        let Some(next) = resolved else {
                            return Err(JsonSchemaError {
                                message: format!(
                                    "Error resolving ref {reference}: {sel} not in {}",
                                    current.dump()
                                ),
                            });
                        };
                        current = next;
                    }
                    self.refs.insert(reference, Arc::new(current.clone()));
                }
                // The reference stops walking at a `$ref` node; fwe also walks the
                // remaining members, so `$ref` chains that hang off a referencing root
                // (or target) resolve too.
                if let OrderedJson::Object(members) = node {
                    for (name, value) in members.iter() {
                        if name == "$ref" {
                            continue;
                        }
                        self.resolve_refs_walk(value, root, url, depth + 1)?;
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn check_errors(&self) -> Result<(), JsonSchemaError> {
        if !self.errors.is_empty() {
            let shown: Vec<&str> = self
                .errors
                .iter()
                .take(MAX_REPORTED_ERRORS)
                .map(String::as_str)
                .collect();
            let mut joined = format!("JSON schema conversion failed:\n{}", shown.join("\n"));
            if self.errors.len() > MAX_REPORTED_ERRORS {
                joined.push_str(&format!(
                    "\n... ({} more errors)",
                    self.errors.len() - MAX_REPORTED_ERRORS
                ));
            }
            if joined.len() > MAX_ERROR_MESSAGE_BYTES {
                let mut end = MAX_ERROR_MESSAGE_BYTES;
                while !joined.is_char_boundary(end) {
                    end -= 1;
                }
                joined.truncate(end);
                joined.push_str("...");
            }
            return Err(JsonSchemaError { message: joined });
        }
        if !self.warnings.is_empty() {
            eprintln!(
                "WARNING: JSON schema conversion was incomplete: {}",
                self.warnings.join("; ")
            );
        }
        Ok(())
    }

    fn format_grammar(&self) -> String {
        let mut out = String::new();
        for (name, rule) in &self.rules {
            out.push_str(name);
            out.push_str(" ::= ");
            out.push_str(rule);
            out.push('\n');
        }
        out
    }
}

const NON_LITERAL_CHARS: &str = "|.()[]{}*+?";
const ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS: &str = "^$.[]()|{}*+?";

struct PatternState<'a> {
    sub_pattern: &'a str,
    i: usize,
    sub_rule_ids: &'a mut HashMap<String, String>,
}

fn replace_invalid_rule_chars(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut pending_dash = false;
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '-' {
            if pending_dash {
                out.push('-');
                pending_dash = false;
            }
            out.push(c);
        } else {
            pending_dash = true;
        }
    }
    if pending_dash && out.is_empty() {
        out.push('-');
    }
    out
}

fn format_literal(literal: &str) -> String {
    let mut escaped = String::with_capacity(literal.len());
    for c in literal.chars() {
        match c {
            '\r' => escaped.push_str("\\r"),
            '\n' => escaped.push_str("\\n"),
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            c => escaped.push(c),
        }
    }
    format!("\"{escaped}\"")
}

fn is_uuid_format(format: &str) -> bool {
    if format == "uuid" {
        return true;
    }
    if let Some(rest) = format.strip_prefix("uuid") {
        return matches!(rest, "1" | "2" | "3" | "4" | "5");
    }
    false
}

/// Whether the schema carries no members (the reference's `json.empty()`), which selects
/// the generic object rule.
fn schema_is_empty(schema: &OrderedJson) -> bool {
    matches!(schema, OrderedJson::Object(members) if members.is_empty())
        || matches!(schema, OrderedJson::Null)
}

/// Sets or replaces `key` in an object, keeping the first-seen position.
fn set_member(schema: &mut OrderedJson, key: &str, value: OrderedJson) {
    if let OrderedJson::Object(members) = schema {
        let members = Arc::make_mut(members);
        match members.iter_mut().find(|(name, _)| name == key) {
            Some(entry) => entry.1 = value,
            None => members.push((key.to_owned(), value)),
        }
    }
}

/// Options for the grammar builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GrammarOptions {
    /// Whether `.` in patterns matches newlines too.
    pub dotall: bool,
}

/// The callback surface the reference's `build_grammar` hands its caller.
pub struct GrammarBuilder<'a> {
    converter: &'a mut SchemaConverter,
}

impl GrammarBuilder<'_> {
    /// Registers `rule` under `name` (collision-suffixed) and returns its final name.
    pub fn add_rule(&mut self, name: &str, rule: &str) -> String {
        self.converter.add_rule(name, rule)
    }

    /// Fails fast if the converter has already hit its rule, byte, or visit budget.
    pub(crate) fn check_budget(&self) -> Result<(), JsonSchemaError> {
        if self.converter.budget_exceeded {
            self.converter.check_errors()?;
        }
        Ok(())
    }

    /// Validates the structural keyword types on `schema` when `visit` is bypassed (for
    /// example on tool parameter wrappers or raw string parameter rules).
    pub(crate) fn validate_keyword_types(schema: &OrderedJson) -> Result<(), JsonSchemaError> {
        SchemaConverter::validate_schema_keyword_types(schema)
    }

    /// Visits `schema` as rule `name` (`"root"` and `""` both denote the root).
    pub fn add_schema(
        &mut self,
        name: &str,
        schema: &OrderedJson,
        depth: usize,
    ) -> Result<String, JsonSchemaError> {
        self.converter
            .visit(schema, if name == "root" { "" } else { name }, depth)
    }

    /// Resolves the `$ref`s of `schema` in place.
    pub fn resolve_refs(
        &mut self,
        schema: &mut OrderedJson,
        depth: usize,
    ) -> Result<(), JsonSchemaError> {
        self.converter.resolve_refs(schema, "", depth)
    }

    /// Resolves the `$ref`s of `schema` under an isolated `scope` prefix so multiple
    /// independent root schemas (such as per-tool `parameters`) can share one builder
    /// without colliding on `#/$defs/...` names.
    pub(crate) fn resolve_refs_scoped(
        &mut self,
        schema: &mut OrderedJson,
        scope: &str,
    ) -> Result<(), JsonSchemaError> {
        self.converter.resolve_refs(schema, scope, 0)
    }
}

/// Runs `cb` against a fresh converter and returns the formatted grammar.
pub fn build_grammar(
    cb: impl FnOnce(&mut GrammarBuilder<'_>) -> Result<(), JsonSchemaError>,
    options: GrammarOptions,
) -> Result<String, JsonSchemaError> {
    let mut converter = SchemaConverter::new(options.dotall);
    {
        let mut builder = GrammarBuilder {
            converter: &mut converter,
        };
        cb(&mut builder)?;
    }
    converter.check_errors()?;
    Ok(converter.format_grammar())
}

/// Converts `schema` into the GBNF grammar the reference produces for it.
pub fn json_schema_to_grammar(schema: &OrderedJson) -> Result<String, JsonSchemaError> {
    build_grammar(
        |builder| {
            let mut copy = schema.clone();
            builder.resolve_refs(&mut copy, 0)?;
            builder.add_schema("", &copy, 0)?;
            Ok(())
        },
        GrammarOptions::default(),
    )
}

/// Probes a resolved schema for structural information.
pub struct SchemaInfo {
    converter: SchemaConverter,
}

impl Default for SchemaInfo {
    fn default() -> Self {
        Self::new()
    }
}

impl SchemaInfo {
    #[must_use]
    pub fn new() -> Self {
        Self {
            converter: SchemaConverter::new(false),
        }
    }

    /// Resolves the `$ref`s of `schema` in place.
    #[allow(dead_code)]
    pub fn resolve_refs(&mut self, schema: &mut OrderedJson) -> Result<(), JsonSchemaError> {
        self.converter.resolve_refs(schema, "", 0)
    }

    /// Resolves the `$ref`s of `schema` under `scope` (matching
    /// [`GrammarBuilder::resolve_refs_scoped`] when `schema` has not yet been prefixed,
    /// or walking an already-prefixed `schema` when called after the builder).
    pub(crate) fn resolve_already_scoped_refs(
        &mut self,
        schema: &OrderedJson,
        scope: &str,
    ) -> Result<(), JsonSchemaError> {
        self.converter.resolve_refs_walk(schema, schema, scope, 0)
    }

    /// Follows any chain of top-level `$ref`s on `schema` (rejecting cycles) and returns
    /// the resolved target schema, or `schema` itself when it carries no top-level `$ref`.
    pub(crate) fn deref_root<'a>(
        &'a self,
        mut schema: &'a OrderedJson,
    ) -> Result<&'a OrderedJson, JsonSchemaError> {
        let mut visited = BTreeSet::new();
        while let Some(reference) = schema.get("$ref").and_then(OrderedJson::as_str) {
            if !visited.insert(reference.to_owned()) {
                return Err(JsonSchemaError {
                    message: format!("circular top-level $ref: {reference}"),
                });
            }
            let Some(target) = self.converter.refs.get(reference) else {
                return Err(JsonSchemaError {
                    message: format!("unresolved top-level $ref: {reference}"),
                });
            };
            schema = target.as_ref();
        }
        Ok(schema)
    }

    /// Whether any branch of `schema` can produce a string value.
    #[must_use]
    pub fn resolves_to_string(&self, schema: &OrderedJson) -> bool {
        fn check(
            converter: &SchemaConverter,
            s: &OrderedJson,
            visited_refs: &mut BTreeSet<String>,
            depth: usize,
        ) -> bool {
            if depth > MAX_SCHEMA_DEPTH {
                return false;
            }
            if !s.is_object() {
                return false;
            }
            if let Some(reference) = s.get("$ref").and_then(OrderedJson::as_str) {
                if visited_refs.contains(reference) {
                    return false;
                }
                visited_refs.insert(reference.to_owned());
                return converter
                    .refs
                    .get(reference)
                    .is_some_and(|target| check(converter, target, visited_refs, depth + 1));
            }
            if let Some(schema_type) = s.get("type") {
                match schema_type {
                    OrderedJson::String(t) if t.as_ref() == "string" => return true,
                    OrderedJson::Array(types)
                        if types.iter().any(|t| t.as_str() == Some("string")) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
            for key in ["oneOf", "anyOf"] {
                if let Some(alts) = s.get(key).and_then(OrderedJson::as_array)
                    && alts
                        .iter()
                        .any(|alt| check(converter, alt, visited_refs, depth + 1))
                {
                    return true;
                }
            }
            if let Some(components) = s.get("allOf").and_then(OrderedJson::as_array)
                && !components.is_empty()
                && components
                    .iter()
                    .all(|component| check(converter, component, visited_refs, depth + 1))
            {
                return true;
            }
            if let Some(value) = s.get("const")
                && value.is_string()
            {
                return true;
            }
            if let Some(values) = s.get("enum").and_then(OrderedJson::as_array)
                && values.iter().any(OrderedJson::is_string)
            {
                return true;
            }
            if s.contains("pattern") || s.contains("minLength") || s.contains("maxLength") {
                return true;
            }
            if let Some(format) = s.get("format").and_then(OrderedJson::as_str)
                && (matches!(
                    format,
                    "date"
                        | "time"
                        | "date-time"
                        | "uri"
                        | "email"
                        | "hostname"
                        | "ipv4"
                        | "ipv6"
                        | "uuid"
                ) || format.starts_with("uuid"))
            {
                return true;
            }
            false
        }
        check(&self.converter, schema, &mut BTreeSet::new(), 0)
    }
}

#[cfg(test)]
mod tests;
