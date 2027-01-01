//! The expert store on disk, served into a bank of host slots.
//!
//! GLM-5.3-Flash keeps most of its bytes in routed experts. A store file (K3XS v1,
//! [`fwe_formats::expert_store`]) holds one record per expert; a bank keeps the records a
//! routing is likely to need again in host memory. This crate is the one place where the
//! expert store's `unsafe` code and raw system calls live, and it decides nothing itself: which
//! slot holds which record, and whether that record landed, stays [`fwe_core::expert_bank`]'s
//! decision, and the store file's layout, its plain reader and its writer stay
//! [`fwe_formats::expert_store`]'s.
//!
//! - [`aligned`]: the system's page size ([`page_size`]) and page-aligned anonymous memory.
//! - [`region`]: the bank region, one page-aligned allocation sliced into slots as the bank
//!   geometry plans them. Memory and nothing else: landing is the bank's.
//! - `file`: the store file, opened read-only and read in whole records, through the page
//!   cache or with direct I/O. [`file::RecordSource`] is the seam every read comes through.
//! - `pool`: read workers that perform the reads of a fill plan, each reported exactly once.
//! - [`bank`]: the store's bank. A lookup turns a routing into resident slots and misses with
//!   their file offsets; a fill reads the misses into their slots and lands each record in the
//!   core bank as its read completes.
//! - [`valve`]: the memory valve that keeps the host's `MemAvailable` above a reserve by
//!   releasing the bank's least recently used resident slots and re-arming them when the host
//!   has been calm for a while.
//! - [`rng`]: seeded randomness for driving a bank when no routing trace is at hand.
//!
//! The crate needs Linux.

#[cfg(not(target_os = "linux"))]
compile_error!(
    "fwe-expert-store needs Linux: it maps, locks and populates memory and opens files with O_DIRECT"
);

pub mod aligned;
pub mod bank;
pub mod elastic_vm;
pub mod error;
pub mod file;
pub mod nvme_p2p;
pub(crate) mod pool;
pub mod region;
pub mod rng;
pub mod valve;

pub use aligned::page_size;
pub use error::Error;
