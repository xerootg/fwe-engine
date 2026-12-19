//! fwe-core's ggml reference (dequantization, activation quantization, NEON-order `vec_dot`)
//! against the fork CPU build, for every quantized tensor of the tiny GGUF.
//!
//! The golds are `data/ggml_dots.txt`, made by `tools/glm5-ref/quantdump.cpp`; each line digests
//! every row of one tensor: its dequantized values, its dot with a fixed activation, and that
//! activation's quantized bytes. The activation is rebuilt here exactly as the tool builds it.

use std::error::Error;

use fwe_core::ggml_dot::{ActivationFormat, DotWeight, quantize_activation_row, vec_dot};
use fwe_core::ggml_quant::{QuantType, dequantize_row};
use fwe_formats::gguf::{GgmlType, GgufFile};
use fwe_glm5_fixture::{fnv1a64, tiny_glm5_gguf};

const GOLDS: &str = include_str!("../data/ggml_dots.txt");

/// `quantdump.cpp`'s activation: an integer hash of the column mapped exactly into `[-1, 1)`.
fn activation(c: u32) -> f32 {
    let mut h = c.wrapping_mul(0x9E37_79B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    ((h >> 8) as i32 - 0x0080_0000) as f32 / 8_388_608.0
}

/// `quantdump.cpp`'s tie activation: scaled elements on or next to half-integers.
fn tie_activation(c: u32) -> f32 {
    let max = 0.3_f32;
    let s = -127.0_f32 / max;
    if c.is_multiple_of(256) {
        max
    } else if c % 256 == 255 {
        -max
    } else {
        ((c % 200) as f32 - 99.5) / s
    }
}

struct Gold<'a> {
    name: &'a str,
    ggml_type: &'a str,
    rows: usize,
    cols: usize,
    dequant: &'a str,
    dot: &'a str,
    vec_dot_type: &'a str,
    activation: &'a str,
    flat_dot: u32,
    ties: &'a str,
}

fn golds() -> Result<Vec<Gold<'static>>, Box<dyn Error>> {
    GOLDS
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let f: Vec<&str> = line.split(' ').collect();
            let [
                name,
                ggml_type,
                rows,
                cols,
                dequant,
                dot,
                vec_dot_type,
                activation,
                flat_dot,
                ties,
            ] = f[..]
            else {
                return Err(format!("malformed gold line: {line}").into());
            };
            Ok(Gold {
                name,
                ggml_type,
                rows: rows.parse()?,
                cols: cols.parse()?,
                dequant,
                dot,
                vec_dot_type,
                activation,
                flat_dot: u32::from_str_radix(flat_dot, 16)?,
                ties,
            })
        })
        .collect()
}

fn hex(v: u64) -> String {
    format!("{v:016x}")
}

#[test]
fn every_quantized_tensor_matches_the_fork_cpu_build() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tiny.gguf");
    std::fs::write(&path, tiny_glm5_gguf()?)?;
    let mut gguf = GgufFile::open(&path)?;
    let quantized: Vec<String> = gguf
        .tensors()
        .iter()
        .filter(|t| !matches!(t.ggml_type(), GgmlType::F32 | GgmlType::F16 | GgmlType::I32))
        .map(|t| t.name().to_owned())
        .collect();
    let golds = golds()?;
    assert_eq!(
        golds.iter().map(|g| g.name).collect::<Vec<_>>(),
        quantized,
        "the golds cover exactly the quantized tensors, in file order"
    );

    let mut failures = Vec::new();
    for gold in &golds {
        let info = gguf.tensor(gold.name).ok_or("tensor vanished")?;
        let qtype = info.ggml_type().to_core_quant_type()?;
        let gold_type = match gold.ggml_type {
            "q8_0" => QuantType::Q8_0,
            "q2_K" => QuantType::Q2K,
            "q3_K" => QuantType::Q3K,
            "q4_K" => QuantType::Q4K,
            "q5_K" => QuantType::Q5K,
            "q6_K" => QuantType::Q6K,
            "iq2_xs" => QuantType::Iq2Xs,
            "iq3_xxs" => QuantType::Iq3Xxs,
            "iq4_xs" => QuantType::Iq4Xs,
            other => return Err(format!("unknown ggml type {other}").into()),
        };
        assert_eq!(qtype, gold_type, "{}", gold.name);
        let weight = DotWeight::try_from(qtype)?;
        let expected_format = match gold.vec_dot_type {
            "q8_0" => ActivationFormat::Q8_0,
            "q8_K" => ActivationFormat::Q8K,
            other => return Err(format!("unknown vec_dot_type {other}").into()),
        };
        assert_eq!(weight.activation_format(), expected_format, "{}", gold.name);
        let bytes = gguf.read_tensor_bytes(gold.name, 1 << 26)?;
        let row_bytes = qtype.row_bytes(gold.cols)?;
        assert_eq!(bytes.len(), row_bytes * gold.rows, "{}", gold.name);

        let x: Vec<f32> = (0..gold.cols as u32).map(activation).collect();
        let mut xq = vec![0_u8; weight.activation_format().row_bytes(gold.cols)?];
        quantize_activation_row(weight.activation_format(), &x, &mut xq)?;

        let mut dequant = Vec::with_capacity(gold.rows * gold.cols * 4);
        let mut dots = Vec::with_capacity(gold.rows * 4);
        let mut row = vec![0.0_f32; gold.cols];
        for r in bytes.chunks_exact(row_bytes) {
            dequantize_row(qtype, r, &mut row)?;
            dequant.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            dots.extend(vec_dot(weight, r, &xq)?.to_le_bytes());
        }
        // The whole tensor as one row, less its last block, against the activation extended.
        let format = weight.activation_format();
        let flat_len = gold.rows * gold.cols - qtype.block_elements();
        let fx: Vec<f32> = (0..flat_len as u32).map(activation).collect();
        let mut fq = vec![0_u8; format.row_bytes(flat_len)?];
        quantize_activation_row(format, &fx, &mut fq)?;
        let flat = vec_dot(weight, &bytes[..bytes.len() - qtype.block_bytes()], &fq)?;

        let tx: Vec<f32> = (0..gold.cols as u32).map(tie_activation).collect();
        let mut tq = vec![0_u8; format.row_bytes(gold.cols)?];
        quantize_activation_row(format, &tx, &mut tq)?;

        let got = (
            hex(fnv1a64(&dequant)),
            hex(fnv1a64(&dots)),
            hex(fnv1a64(&xq)),
            flat.to_bits(),
            hex(fnv1a64(&tq)),
        );
        let want = (
            gold.dequant.to_owned(),
            gold.dot.to_owned(),
            gold.activation.to_owned(),
            gold.flat_dot,
            gold.ties.to_owned(),
        );
        if got != want {
            failures.push(format!(
                "{} {}: got {got:?}, fork {want:?}",
                gold.name, gold.ggml_type
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} tensors differ:\n{}",
        failures.len(),
        golds.len(),
        failures.join("\n")
    );
    Ok(())
}
