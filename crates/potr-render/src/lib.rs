//! potr-render: headless Vulkan (wgpu) 3D Gaussian Splatting rasterizer.
//!
//! The render pipeline (projection -> depth sort -> tile binning -> tile sort ->
//! per-tile rasterization) and the GPU sort/scan primitives are ported from Brush
//! (<https://github.com/ArthurBrussee/brush>, Apache-2.0; see `NOTICE` and
//! `third_party/BRUSH_UPSTREAM.md`). The numerics are switched to the INRIA
//! reference rasterizer (decisions D-RAST and D-BRUSH in `docs/decisions.md`).

pub mod backward;
pub mod gpu;
pub mod kernel;
pub mod lpips;
pub mod metrics;
pub mod primitives;
pub mod reference;
pub mod reference_backward;
pub mod removal;
pub mod renderer;
pub mod sh;
pub mod synthetic;
pub mod types;

pub use backward::{BackwardOptions, BackwardPass};
pub use gpu::{Capabilities, GpuContext};
pub use lpips::{Lpips, LpipsWeights};
pub use removal::{
    removal_costs, render_targets, CameraRemoval, PdForm, RemovalOptions, RemovalPass,
    RemovalStats, SparseImportance, TargetSource,
};
pub use renderer::{ForwardInfo, ForwardState, GpuSplats, RenderOutput, Renderer, SplatBuffers};
pub use types::{num_sh_coeffs, Camera, RenderOptions, Splats};
