//! GPU backward pass of the rasterizer (milestone 6, D-BWD): gradients of a per-pixel
//! loss gradient dL/dpixel with respect to the raw INRIA parameters (means, log-scales,
//! unnormalised quaternions, opacity logits, SH coefficients).
//!
//! Two kernels run after a forward pass of the same view (its [`ForwardState`]):
//! * `backward_raster.wgsl`: per tile, back to front (INRIA `BACKWARD::renderCUDA`),
//!   accumulating per splat dL/d(mean2D, conic, opacity, colour) with f32 atomics
//!   (native `atomic<f32>` when the device has SHADER_FLOAT32_ATOMIC, else a
//!   compare-exchange loop), optionally pre-summed over the subgroup (D-BWDATOM);
//! * `backward_project.wgsl`: per splat, from those to the raw parameters (INRIA
//!   `BACKWARD::preprocess` + the PyTorch activations).
//!
//! Gradient accumulation order is not deterministic (float atomics), like INRIA's.

use anyhow::{ensure, Result};
use std::collections::HashMap;

use crate::gpu::GpuContext;
use crate::kernel::{read_back_many, shader_module, storage, uniform, Kernel};
use crate::renderer::{cam_uniform, check_binding, ForwardState, GpuSplats, RasterParams};
use crate::types::{Camera, RenderOptions, Splats};

/// Floats per splat in the screen-space gradient buffer (9 used, padded to 3 vec4).
const V2D_STRIDE: u64 = 12;

#[derive(Clone, Copy, Debug)]
pub struct BackwardOptions {
    /// Sum each subgroup's per-pixel gradients before the atomic adds (fewer atomics).
    /// Ignored without subgroup support.
    pub subgroup_aggregation: bool,
    /// Use the compare-exchange fallback even if native f32 atomics exist.
    pub force_cas_atomics: bool,
}

impl Default for BackwardOptions {
    fn default() -> Self {
        Self {
            subgroup_aggregation: true,
            force_cas_atomics: false,
        }
    }
}

const ATOMICS_NATIVE: &str = r#"
@group(0) @binding(6) var<storage, read_write> v2d: array<atomic<f32>>;
fn add_grad(i: u32, v: f32) {
    atomicAdd(&v2d[i], v);
}
"#;

const ATOMICS_CAS: &str = r#"
@group(0) @binding(6) var<storage, read_write> v2d: array<atomic<u32>>;
fn add_grad(i: u32, v: f32) {
    var old = atomicLoad(&v2d[i]);
    loop {
        let r = atomicCompareExchangeWeak(&v2d[i], old, bitcast<u32>(bitcast<f32>(old) + v));
        if (r.exchanged) {
            break;
        }
        old = r.old_value;
    }
}
"#;

const ADD9: &str = r#"
fn add9(k: u32, a: vec4<f32>, b: vec4<f32>, c: f32) {
    let o = k * V2D_STRIDE;
    if (a.x != 0.0) { add_grad(o, a.x); }
    if (a.y != 0.0) { add_grad(o + 1u, a.y); }
    if (a.z != 0.0) { add_grad(o + 2u, a.z); }
    if (a.w != 0.0) { add_grad(o + 3u, a.w); }
    if (b.x != 0.0) { add_grad(o + 4u, b.x); }
    if (b.y != 0.0) { add_grad(o + 5u, b.y); }
    if (b.z != 0.0) { add_grad(o + 6u, b.z); }
    if (b.w != 0.0) { add_grad(o + 7u, b.w); }
    if (c != 0.0) { add_grad(o + 8u, c); }
}
"#;

const ACCUMULATE_PLAIN: &str = r#"
fn accumulate(k: u32, a: vec4<f32>, b: vec4<f32>, c: f32, contrib: bool, lid: u32) {
    if (contrib) {
        add9(k, a, b, c);
    }
}
"#;

const ACCUMULATE_SUBGROUP: &str = r#"
// Called by every invocation in uniform control flow with a workgroup-uniform k;
// non-contributing lanes pass zeros. See removal.rs (ACCUMULATE_SUBGROUP) for why no
// branch may depend on subgroupAny before the last subgroup operation.
fn accumulate(k: u32, a: vec4<f32>, b: vec4<f32>, c: f32, contrib: bool, lid: u32) {
    let any_contrib = subgroupAny(contrib);
    let sa = subgroupAdd(a);
    let sb = subgroupAdd(b);
    let sc = subgroupAdd(c);
    let first = subgroupBroadcastFirst(lid);
    if (any_contrib && first == lid) {
        add9(k, sa, sb, sc);
    }
}
"#;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct RasterKey {
    native_atomics: bool,
    subgroups: bool,
}

/// GPU gradient buffers, same layout as the parameters ([`Splats`]).
pub struct GradBuffers<'a> {
    pub means: &'a wgpu::Buffer,
    pub rotations: &'a wgpu::Buffer,
    pub log_scales: &'a wgpu::Buffer,
    pub opacity_logits: &'a wgpu::Buffer,
    pub sh: &'a wgpu::Buffer,
}

/// GPU resources of the backward pass (persistent across views).
pub struct BackwardPass {
    raster: HashMap<RasterKey, Kernel>,
    project: Kernel,
    v2d: wgpu::Buffer,
    dl_dpixel: wgpu::Buffer,
    g_means: wgpu::Buffer,
    g_rotations: wgpu::Buffer,
    g_log_scales: wgpu::Buffer,
    g_opacity: wgpu::Buffer,
    g_sh: wgpu::Buffer,
    /// Splat capacity of the gradient buffers and SH floats per splat.
    capacity: (u64, u64),
    pixel_capacity: u64,
    /// Splats and SH floats per splat of the last run (for downloads).
    last: Option<(u32, u32)>,
}

impl BackwardPass {
    pub fn new(ctx: &GpuContext) -> Self {
        let d = &ctx.device;
        let m = shader_module(
            d,
            "backward_project",
            include_str!("shaders/backward_project.wgsl"),
        );
        let s = |l| storage(d, l, 16);
        Self {
            raster: HashMap::new(),
            project: Kernel::new(d, &m, "backward_project", "main"),
            v2d: s("v2d_grads"),
            dl_dpixel: s("dl_dpixel"),
            g_means: s("grad_means"),
            g_rotations: s("grad_rotations"),
            g_log_scales: s("grad_log_scales"),
            g_opacity: s("grad_opacity"),
            g_sh: s("grad_sh"),
            capacity: (0, 0),
            pixel_capacity: 0,
            last: None,
        }
    }

    /// Whether native f32 atomics are used on this device with these options.
    pub fn native_atomics(ctx: &GpuContext, opts: &BackwardOptions) -> bool {
        ctx.caps.shader_float32_atomic && !opts.force_cas_atomics
    }

    fn raster_kernel(&mut self, ctx: &GpuContext, opts: &BackwardOptions) -> RasterKey {
        let key = RasterKey {
            native_atomics: Self::native_atomics(ctx, opts),
            subgroups: opts.subgroup_aggregation && ctx.caps.subgroup,
        };
        self.raster.entry(key).or_insert_with(|| {
            let atomics = if key.native_atomics {
                ATOMICS_NATIVE
            } else {
                ATOMICS_CAS
            };
            let acc = if key.subgroups {
                ACCUMULATE_SUBGROUP
            } else {
                ACCUMULATE_PLAIN
            };
            let src = include_str!("shaders/backward_raster.wgsl")
                .replace("//#ATOMICS", atomics)
                .replace("//#ACCUMULATE", &format!("{ADD9}\n{acc}"));
            let module = shader_module(&ctx.device, "backward_raster", &src);
            Kernel::new(&ctx.device, &module, "backward_raster", "main")
        });
        key
    }

    fn ensure_buffers(&mut self, ctx: &GpuContext, n: u64, sh_per: u64, np: u64) -> Result<()> {
        let d = &ctx.device;
        if n > self.capacity.0 || sh_per != self.capacity.1 {
            let n_alloc = (n + n / 4).max(1);
            check_binding(ctx, n_alloc * V2D_STRIDE * 4, "screen-space gradients")?;
            check_binding(ctx, n_alloc * sh_per * 4, "SH gradients")?;
            self.v2d = storage(d, "v2d_grads", n_alloc * V2D_STRIDE * 4);
            self.g_means = storage(d, "grad_means", n_alloc * 12);
            self.g_rotations = storage(d, "grad_rotations", n_alloc * 16);
            self.g_log_scales = storage(d, "grad_log_scales", n_alloc * 12);
            self.g_opacity = storage(d, "grad_opacity", n_alloc * 4);
            self.g_sh = storage(d, "grad_sh", n_alloc * sh_per * 4);
            self.capacity = (n_alloc, sh_per);
        }
        if np > self.pixel_capacity {
            check_binding(ctx, np * 12, "dL/dpixel")?;
            self.dl_dpixel = storage(d, "dl_dpixel", np * 12);
            self.pixel_capacity = np;
        }
        Ok(())
    }

    /// Record and submit the backward pass for the view in `state` (which must be the
    /// forward pass of `splats` from `cam` with `opts`), given dL/dpixel as interleaved
    /// RGB per pixel (the gradient with respect to the rendered colour, background
    /// included). Gradients overwrite [`BackwardPass::grads`].
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        ctx: &GpuContext,
        splats: &GpuSplats,
        state: &ForwardState,
        cam: &Camera,
        opts: &RenderOptions,
        dl_dpixel: &[f32],
        bopts: &BackwardOptions,
    ) -> Result<()> {
        ensure!(state.is_valid(), "the forward state holds no rendered view");
        ensure!(
            state.num_splats == splats.num_splats
                && state.width == cam.width
                && state.height == cam.height,
            "the forward state does not belong to this model / camera"
        );
        let np = state.num_pixels();
        ensure!(
            dl_dpixel.len() as u64 == np * 3,
            "dL/dpixel has {} values, expected {}",
            dl_dpixel.len(),
            np * 3
        );
        let n = splats.num_splats as u64;
        let sh_per = splats.coeffs_per_splat as u64 * 3;
        self.ensure_buffers(ctx, n, sh_per, np)?;
        let d = &ctx.device;
        ctx.queue
            .write_buffer(&self.dl_dpixel, 0, bytemuck::cast_slice(dl_dpixel));
        let raster_params = uniform(
            d,
            "bwd_raster_params",
            &RasterParams {
                dims: [state.width, state.height, state.grid_w, state.grid_h],
                bg: [
                    opts.background[0],
                    opts.background[1],
                    opts.background[2],
                    0.0,
                ],
            },
        );
        let cam_buf = uniform(d, "bwd_cam", &cam_uniform(cam, opts, splats));
        let key = self.raster_kernel(ctx, bopts);
        let mut enc = d.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.v2d, 0, Some(n.max(1) * V2D_STRIDE * 4));
        {
            let raster = &self.raster[&key];
            raster.dispatch(
                d,
                &mut enc,
                &[
                    (0, state.ranges()),
                    (1, state.sorted_isect_ids()),
                    (2, state.projected()),
                    (3, state.final_t()),
                    (4, state.n_contrib()),
                    (5, &self.dl_dpixel),
                    (6, &self.v2d),
                    (7, &raster_params),
                ],
                [state.grid_w, state.grid_h, 1],
            );
        }
        let b = splats.buffers();
        self.project.dispatch_linear(
            d,
            &mut enc,
            &[
                (0, b.means),
                (1, b.rotations),
                (2, b.log_scales),
                (3, b.opacity_logits),
                (4, b.sh),
                (5, state.tiles_touched()),
                (6, &self.v2d),
                (7, &self.g_means),
                (8, &self.g_rotations),
                (9, &self.g_log_scales),
                (10, &self.g_opacity),
                (11, &self.g_sh),
                (12, &cam_buf),
            ],
            splats.num_splats.div_ceil(256),
        );
        ctx.queue.submit(Some(enc.finish()));
        self.last = Some((splats.num_splats, sh_per as u32));
        Ok(())
    }

    /// The gradient buffers of the last [`BackwardPass::run`].
    pub fn grads(&self) -> GradBuffers<'_> {
        GradBuffers {
            means: &self.g_means,
            rotations: &self.g_rotations,
            log_scales: &self.g_log_scales,
            opacity_logits: &self.g_opacity,
            sh: &self.g_sh,
        }
    }

    /// Read the gradients of the last run back, in the layout of [`Splats`] (each field
    /// holds dL/d(that parameter)).
    pub fn download(&self, ctx: &GpuContext, sh_degree: u32) -> Result<Splats> {
        let (n, sh_per) = self.last.ok_or_else(|| anyhow::anyhow!("no backward run"))?;
        let n = n as u64;
        let data = read_back_many(
            &ctx.device,
            &ctx.queue,
            &[
                (&self.g_means, n * 12),
                (&self.g_rotations, n * 16),
                (&self.g_log_scales, n * 12),
                (&self.g_opacity, n * 4),
                (&self.g_sh, n * sh_per as u64 * 4),
            ],
        );
        Ok(Splats {
            means: bytemuck::pod_collect_to_vec(&data[0]),
            rotations: bytemuck::pod_collect_to_vec(&data[1]),
            log_scales: bytemuck::pod_collect_to_vec(&data[2]),
            opacity_logits: bytemuck::pod_collect_to_vec(&data[3]),
            sh_degree,
            sh: bytemuck::pod_collect_to_vec(&data[4]),
        })
    }

    /// Read back the raw screen-space gradients (9 per splat: dx, dy, dconic a, b (half),
    /// c, dopacity, dr, dg, db) of the last run (tests).
    pub fn download_screen_space(&self, ctx: &GpuContext) -> Result<Vec<[f32; 9]>> {
        let (n, _) = self.last.ok_or_else(|| anyhow::anyhow!("no backward run"))?;
        let data = read_back_many(
            &ctx.device,
            &ctx.queue,
            &[(&self.v2d, n as u64 * V2D_STRIDE * 4)],
        );
        let v: Vec<f32> = bytemuck::pod_collect_to_vec(&data[0]);
        Ok(v.chunks_exact(V2D_STRIDE as usize)
            .map(|c| std::array::from_fn(|i| c[i]))
            .collect())
    }
}
