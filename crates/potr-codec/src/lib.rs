//! POTR codec. Milestone 3: the iterative pruning controller (`prune`). Milestone 4: SH
//! energy compaction (`compact`), the colour model (`color`) and attribute quantization
//! (`quant`). Milestone 5: the octree (`octree`) and the `.potr` bitstream
//! (`bitstream`: serialization, zstd, decoder).

pub mod bitstream;
pub mod color;
pub mod compact;
pub mod octree;
pub mod prune;
pub mod quant;

pub use color::ColorModel;
pub use compact::{
    alpha_from_q, compact, compact_splat, lambda_from_q, CompactCameras, CompactConfig,
    CompactMode, CompactResult, CompactStats, Visibility, WeightNorm,
};
pub use prune::{
    delta_mse_max_from_q, prune, select, IterationStats, PruneConfig, PruneResult, Selection,
};
pub use quant::{
    quantize_attributes, quantize_dequantize, AcStats, QuantConfig, QuantizedAttributes, ScaleDomain,
};
