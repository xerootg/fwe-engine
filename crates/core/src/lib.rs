//! Pure domain model, validated configuration, exact math, and backend contracts.
//!
//! This crate intentionally has zero external dependencies, zero I/O, zero serialization,
//! and zero `unsafe` code.

#![forbid(unsafe_code)]

pub mod attention;
pub mod backend;
pub mod config;
pub mod cptc;
pub mod digest;
pub mod elastic;
pub mod expert_bank;
pub mod gdn;
pub mod ggml_dot;
pub mod ggml_ops;
pub mod ggml_quant;
pub mod glm5;
pub mod glm5_ffn;
pub mod glm5_indexer;
pub mod glm5_mla;
pub mod glm5_vision;
pub mod glm5_vision_tower;
pub mod ieee_glm5_ops;
pub mod ieee_int8_tile;
pub mod ieee_kda;
pub mod ieee_lane32;
pub mod ieee_mla_indexer;
pub mod kda;
pub mod ops;
pub mod quant;
pub mod qwen4;
pub mod reference_order;
pub mod rope;
pub mod splitmix64;
pub mod tensor;
