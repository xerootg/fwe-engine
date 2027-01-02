//! Edge persistence, bounded file I/O, GGUF v3 reader, and hardware-native bundle packer.
//!
//! All `serde` DTOs live in this crate and parse directly into validated `fwe-core`
//! domain types at load time.

pub mod bundle;
pub mod disk_cache_os;
pub mod expert_store;
pub mod gguf;
pub mod gguf_writer;
pub mod image_io;
pub mod io;
pub mod mmproj;
pub mod model_bundle;
pub mod packer;
pub mod routing_trace;
pub mod signal_os;
pub mod tokenizer;
mod unicode_cat;
