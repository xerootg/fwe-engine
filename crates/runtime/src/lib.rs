//! Placement planning, pre-allocated decode arenas, and zero-alloc heterogeneous scheduling.
//!
//! Hot execution paths allocate zero heap memory, acquire zero locks, and cannot panic.

pub mod arena;
pub mod planner;
pub mod scheduler;
