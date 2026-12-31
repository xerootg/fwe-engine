//! Placement planning, pre-allocated decode arenas, hybrid caches, and Qwen3.8 execution.
//!
//! Hot execution paths allocate zero heap memory, acquire zero locks, and cannot panic.

pub mod arena;
pub mod cache;
pub mod glm5_gpu;
pub mod glm5_ieee_ref;
pub mod glm5_model;
pub mod grammar;
pub mod model;
pub mod planner;
pub mod qwen4_model;
pub mod reasoning_budget;
pub mod runner;
pub mod sampling;
pub mod scheduler;
pub mod seq_state;
pub mod speculate;
pub mod stage_digest;
pub mod state_io;
