//! POTR codec. Milestone 3: the iterative pruning controller (`prune`). SH compaction,
//! quantization, octree and serialization follow in milestones 4-5.

pub mod prune;

pub use prune::{
    delta_mse_max_from_q, prune, select, IterationStats, PruneConfig, PruneResult, Selection,
};
