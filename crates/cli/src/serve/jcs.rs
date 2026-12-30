//! RFC 8785 JSON Canonicalization Scheme (JCS), plus the number rule the signals prefix
//! chain adds on top of it (`§Chain definition` of `docs/spec/scheduler-signals.md`).
//!
//! JCS serializes a JSON value with object keys sorted by UTF-16 code units, strings with
//! minimal escaping, and every number in the ECMAScript `Number.prototype.toString` form of
//! its IEEE-754 double. The chain hashes that form; the chat renderer, however, prints a
//! number the way `serde_json` prints the parsed value (`1.0` stays `1.0`, an integer above
//! 2^53 keeps every digit), which JCS folds together. [`chain_form`] therefore refuses any
//! value holding a number whose rendered text differs from its canonical text, so two
//! values that hash alike always render alike.

use std::fmt::Write as _;

use serde_json::{Number, Value};

/// Why a value has no canonical chain form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CanonicalError {
    /// A number that is NaN or infinite (unreachable for parsed JSON).
    NonFinite,
    /// A number whose rendered text differs from its canonical text, or whose canonical
    /// text does not parse back to the same value.
    AmbiguousNumber(String),
}

impl std::fmt::Display for CanonicalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinite => f.write_str("JSON number is not finite"),
            Self::AmbiguousNumber(text) => write!(
                f,
                "JSON number `{text}` renders differently from its canonical form"
            ),
        }
    }
}

impl std::error::Error for CanonicalError {}

/// The RFC 8785 canonical form of `value`: what a router following the spec hashes. The
/// server hashes [`chain_form`], which equals this wherever it succeeds.
#[cfg(test)]
pub(super) fn canonical(value: &Value) -> Result<String, CanonicalError> {
    let mut out = String::new();
    write_value(value, &mut out, &|n| es_number_of(n))?;
    Ok(out)
}

/// The canonical form the prefix chain hashes: [`canonical`], refused when any number's
/// rendered text (`serde_json`'s) differs from its canonical text, or when the canonical
/// text would parse back to a different value. With that refusal, equal chain forms imply
/// equal parsed values, and so equal renders.
pub(super) fn chain_form(value: &Value) -> Result<String, CanonicalError> {
    let mut out = String::new();
    write_value(value, &mut out, &|n| {
        let canonical = es_number_of(n)?;
        let rendered = n.to_string();
        let parses_back = serde_json::from_str::<Number>(&canonical).is_ok_and(|back| back == *n);
        if rendered == canonical && parses_back {
            Ok(canonical)
        } else {
            Err(CanonicalError::AmbiguousNumber(rendered))
        }
    })?;
    Ok(out)
}

fn es_number_of(n: &Number) -> Result<String, CanonicalError> {
    let x = n.as_f64().ok_or(CanonicalError::NonFinite)?;
    es_number(x).ok_or(CanonicalError::NonFinite)
}

type NumberForm<'a> = &'a dyn Fn(&Number) -> Result<String, CanonicalError>;

fn write_value(
    value: &Value,
    out: &mut String,
    number: NumberForm<'_>,
) -> Result<(), CanonicalError> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&number(n)?),
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out, number)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (i, (key, item)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(key, out);
                out.push(':');
                write_value(item, out, number)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// RFC 8785 string escaping (the ECMAScript `JSON.stringify` rules): `"` and `\` escaped,
/// the C0 controls with a short form as `\b \t \n \f \r`, the other C0 controls as
/// lower-case `\u00xx`, everything else literal.
fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{0c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// ECMAScript `Number.prototype.toString` of `x` (ECMA-262 `Number::toString`, radix 10),
/// the number form RFC 8785 prescribes; `None` for NaN and the infinities, which JSON
/// cannot carry. Negative zero prints as `0`.
pub(super) fn es_number(x: f64) -> Option<String> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some("0".to_owned());
    }
    // Rust's `{:e}` prints a shortest digit string that round-trips, which fixes `k`, the
    // digit count. Among the `k`-digit strings that round-trip, ECMAScript takes the one
    // closest to `x`: the correctly rounded `k`-digit form, which `{:.prec$e}` prints
    // exactly. Both come out as `d.ddde<exp>`: the `s` and `n` of the ECMAScript algorithm
    // (value = s × 10^(n−k)).
    let shortest = format!("{:e}", x.abs());
    let k_digits = shortest
        .split_once('e')?
        .0
        .chars()
        .filter(char::is_ascii_digit)
        .count();
    let sci = format!("{:.prec$e}", x.abs(), prec = k_digits.checked_sub(1)?);
    let (mantissa, exp) = sci.split_once('e')?;
    let exp: i32 = exp.parse().ok()?;
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let k = i32::try_from(digits.len()).ok()?;
    let n = exp + 1;
    let mut out = String::new();
    if x < 0.0 {
        out.push('-');
    }
    if k <= n && n <= 21 {
        out.push_str(&digits);
        out.extend(std::iter::repeat_n('0', usize::try_from(n - k).ok()?));
    } else if 0 < n && n <= 21 {
        let split = usize::try_from(n).ok()?;
        out.push_str(&digits[..split]);
        out.push('.');
        out.push_str(&digits[split..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', usize::try_from(-n).ok()?));
        out.push_str(&digits);
    } else {
        let e = n - 1;
        out.push_str(&digits[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        let _ = write!(out, "{}", e.unsigned_abs());
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RFC 8785 Appendix B: IEEE-754 bit patterns and their canonical text.
    #[test]
    fn numbers_match_the_rfc_appendix() {
        let vectors: [(u64, &str); 24] = [
            (0x0000_0000_0000_0000, "0"),
            (0x8000_0000_0000_0000, "0"),
            (0x0000_0000_0000_0001, "5e-324"),
            (0x8000_0000_0000_0001, "-5e-324"),
            (0x7fef_ffff_ffff_ffff, "1.7976931348623157e+308"),
            (0xffef_ffff_ffff_ffff, "-1.7976931348623157e+308"),
            (0x4340_0000_0000_0000, "9007199254740992"),
            (0xc340_0000_0000_0000, "-9007199254740992"),
            (0x4430_0000_0000_0000, "295147905179352830000"),
            (0x44b5_2d02_c7e1_4af5, "9.999999999999997e+22"),
            (0x44b5_2d02_c7e1_4af6, "1e+23"),
            (0x44b5_2d02_c7e1_4af7, "1.0000000000000001e+23"),
            (0x444b_1ae4_d6e2_ef4e, "999999999999999700000"),
            (0x444b_1ae4_d6e2_ef4f, "999999999999999900000"),
            (0x444b_1ae4_d6e2_ef50, "1e+21"),
            (0x3eb0_c6f7_a0b5_ed8c, "9.999999999999997e-7"),
            (0x3eb0_c6f7_a0b5_ed8d, "0.000001"),
            (0x41b3_de43_5555_5553, "333333333.3333332"),
            (0x41b3_de43_5555_5554, "333333333.33333325"),
            (0x41b3_de43_5555_5555, "333333333.3333333"),
            (0x41b3_de43_5555_5556, "333333333.3333334"),
            (0x41b3_de43_5555_5557, "333333333.33333343"),
            (0xbecb_f647_612f_3696, "-0.0000033333333333333333"),
            (0x4314_3ff3_c1cb_0959, "1424953923781206.2"),
        ];
        for (bits, want) in vectors {
            assert_eq!(
                es_number(f64::from_bits(bits)).as_deref(),
                Some(want),
                "bits {bits:#018x}"
            );
        }
        assert_eq!(es_number(f64::NAN), None);
        assert_eq!(es_number(f64::INFINITY), None);
    }

    /// RFC 8785 section 3.2.2: the canonical form of the specification's sample object.
    #[test]
    fn sample_object_matches_the_rfc() -> Result<(), Box<dyn std::error::Error>> {
        let mut value: Value = serde_json::from_str(
            r#"{
                "numbers": [],
                "string": "\u20ac$\u000F\u000aA'\u0042\u0022\u005c\\\"\/",
                "literals": [null, true, false]
            }"#,
        )?;
        // The numbers enter as doubles built by Rust's correctly rounded parser, so the
        // check does not depend on how `serde_json` rounds long literals.
        let numbers = [333_333_333.333_333_3_f64, 1e30, 4.50, 2e-3, 1e-27]
            .into_iter()
            .map(|x| Number::from_f64(x).map(Value::Number).ok_or("finite"))
            .collect::<Result<Vec<_>, _>>()?;
        value["numbers"] = Value::Array(numbers);
        assert_eq!(
            canonical(&value)?,
            "{\"literals\":[null,true,false],\"numbers\":[333333333.3333333,1e+30,4.5,0.002,1e-27],\
             \"string\":\"\u{20ac}$\\u000f\\nA'B\\\"\\\\\\\\\\\"/\"}"
        );
        Ok(())
    }

    /// RFC 8785 section 3.2.3: object keys sort by UTF-16 code units, so a supplementary-plane
    /// key (a surrogate pair) sorts before a high BMP key.
    #[test]
    fn keys_sort_by_utf16_code_units() -> Result<(), Box<dyn std::error::Error>> {
        let value: Value = serde_json::from_str(
            r#"{
                "\u20ac": "Euro Sign",
                "\r": "Carriage Return",
                "\ufb33": "Hebrew Letter Dalet With Dagesh",
                "1": "One",
                "\ud83d\ude00": "Emoji: Grinning Face",
                "\u0080": "Control",
                "\u00f6": "Latin Small Letter O With Diaeresis"
            }"#,
        )?;
        let keys_in_order: Vec<&str> = [
            "\r",
            "1",
            "\u{80}",
            "\u{f6}",
            "\u{20ac}",
            "\u{1f600}",
            "\u{fb33}",
        ]
        .to_vec();
        let text = canonical(&value)?;
        let mut last = 0usize;
        for key in keys_in_order {
            let mut needle = String::new();
            write_string(key, &mut needle);
            needle.push(':');
            let at = text.find(&needle).ok_or("key missing")?;
            assert!(at >= last, "key {key:?} out of order in {text}");
            last = at;
        }
        Ok(())
    }

    /// The chain form refuses every number whose rendered text differs from its canonical
    /// text, and accepts the ones that agree.
    #[test]
    fn chain_form_refuses_numbers_that_render_differently() -> Result<(), Box<dyn std::error::Error>>
    {
        for literal in ["1.0", "1e2", "-0.0", "0.0", "9007199254740993", "100.5e1"] {
            let value: Value = serde_json::from_str(&format!("{{\"x\":{literal}}}"))?;
            assert!(
                matches!(chain_form(&value), Err(CanonicalError::AmbiguousNumber(_))),
                "{literal} must have no chain form"
            );
        }
        for (literal, form) in [
            ("1", "1"),
            ("-7", "-7"),
            ("0.5", "0.5"),
            ("1e-7", "1e-7"),
            ("9007199254740992", "9007199254740992"),
            ("0.25", "0.25"),
            ("1e21", "1e+21"),
            ("1.5e300", "1.5e+300"),
        ] {
            let value: Value = serde_json::from_str(&format!("{{\"x\":{literal}}}"))?;
            assert_eq!(chain_form(&value)?, format!("{{\"x\":{form}}}"));
        }
        Ok(())
    }
}
