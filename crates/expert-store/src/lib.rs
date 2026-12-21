//! The expert store on disk, served into a bank of host slots.
//!
//! GLM-5.3-Flash keeps most of its bytes in routed experts. A store file (K3XS v1,
//! [`fwe_formats::expert_store`]) holds one record per expert; a bank keeps the records a
//! routing is likely to need again in host memory. This crate is the one place where the
//! operating-system side of that lives, and it decides nothing itself: which slot holds which
//! record stays [`fwe_core::expert_bank`]'s decision, and the store file's layout and
//! validation stay [`fwe_formats::expert_store`]'s.
//!
//! - [`aligned`]: the system's page size ([`page_size`]) and page-aligned anonymous memory.
//! - [`region`]: the bank region, one page-aligned allocation sliced into slots as the bank
//!   geometry plans them. A slot counts as filled only once a whole record landed in it.
//! - [`file`]: the store file, opened read-only and read in whole records, through the page
//!   cache or with direct I/O. [`file::RecordSource`] is the seam every read comes through.
//! - [`pool`]: read workers that perform the reads of a fill plan, each reported exactly once.
//! - [`bank`]: the store's bank. A lookup turns a routing into resident slots and misses with
//!   their file offsets; a fill reads the misses into their slots.
//! - [`rng`]: seeded randomness for driving a bank when no routing trace is at hand.
//!
//! The crate needs Linux.

#[cfg(not(target_os = "linux"))]
compile_error!(
    "fwe-expert-store needs Linux: it maps, locks and populates memory and opens files with O_DIRECT"
);

pub mod aligned;
pub mod bank;
pub mod error;
pub mod file;
pub mod pool;
pub mod region;
pub mod rng;

pub use aligned::page_size;
pub use error::Error;
