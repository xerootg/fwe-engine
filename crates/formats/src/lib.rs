//! Edge persistence, bounded file I/O, and hardware-native weight bundle codecs.
//!
//! All `serde` DTOs live in this crate and parse directly into validated `fwe-core`
//! domain types at load time.

pub mod bundle;
pub mod io;
