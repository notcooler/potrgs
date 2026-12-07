//! Per-splat importance (POTR eqs. 6-7) and removal cost ΔMSE (eqs. 8-11).
//!
//! For every camera the forward pass is run into a [`ForwardState`] and a second
//! per-pixel pass (`shaders/removal.wgsl`) replays each pixel's compositing and adds,
//! per splat k (original indexing),
//! * `Σ_x T_{i_k} α_{i_k}` (importance, eq. 6 before the 1/P), and
//! * `Σ_x Σ_ch PD_k(x)² + 2 PD_k(x) (c(x) − c_t(x))` (ΔSE summed over pixels, eq. 10)
//!
//! into 64-bit fixed-point accumulators (D-ATOM). The host converts them to f64,
//! normalises by 1/P (and 1/3 for ΔSE) per camera and averages over the N cameras in
//! f64 (eqs. 7 and 11).
//!
//! Fixed-point format (D-ATOM): a per-pixel value v is added as round(v · 2^S).
//! * ΔSE: |ΔSE| ≤ 9 per pixel when colours, background and target are in [0, 1]
//!   (|PD| ≤ 1, |c − c_t| ≤ 1 per channel: PD² + 2|PD||c − c_t| ≤ 3, times 3 channels).
//!   With a 12 margin, a splat's per-camera sum is below 12 P, so
//!   S = min(40, ⌊log2(2^63 / (12 P))⌋) cannot overflow (S = 40 up to P = 699k pixels,
//!   e.g. Truck's 979x546; S = 39 for 1297x840). The resolution 2^-40 ≈ 9e-13 per pixel
//!   value is far below anything that matters at ΔMSE_MAX = 10^-9.8 (a splat seen in
//!   one camera of 200 at P = 5e5 crosses the threshold at Σ_x ΔSE ≈ 0.05).
//! * Importance: 0 < T α ≤ 1 per pixel, sum ≤ P: S = min(40, ⌊log2(2^63 / P)⌋).
//!
//! Colours above 1 (SH colours are not clamped above) could in principle exceed the
//! bound; the shader detects signed overflow of every atomic add and per-pixel values
//! beyond 2^62, and the host then recomputes that camera with a 2^-12 smaller scale.

use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::time::Instant;

use crate::gpu::GpuContext;
use crate::kernel::{read_back_many, shader_module, storage, uniform, Kernel};
use crate::renderer::{check_binding, ForwardState, GpuSplats, Renderer};
use crate::types::{Camera, RenderOptions};

/// How PD_k(x) (eq. 9) is evaluated. Both give the same quantity; they differ only in
/// floating-point error (D-PDNUM).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PdForm {
    /// Back-to-front: PD = α T_i (B_{i+1} − c_k), with B the normalised colour behind
    /// the splat. No cancellation. Default.
    #[default]
    Suffix,
    /// Eq. 9's middle line front to back with the partial colours:
    /// PD = P_i − P_{i+1}/(1−α) + α/(1−α) c.
    PaperForward,
}

/// Which 64-bit atomics the pass uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicsMode {
    /// `atomicAdd` on `atomic<i64>` (wgpu SHADER_INT64_ATOMIC_ALL_OPS).
    NativeI64,
    /// Two u32 atomics per value with an explicit carry (exact 64-bit two's complement
    /// addition, works on any Vulkan device).
    U32Pair,
}

#[derive(Clone, Copy, Debug)]
pub struct RemovalOptions {
    pub render: RenderOptions,
    pub form: PdForm,
    /// Sum the pixels of a subgroup before the atomic add (fewer atomics, f32 partial
    /// sums over ≤ 64 pixels). Ignored if the device has no subgroup support.
    pub subgroup_aggregation: bool,
    /// Use the two-u32 fallback even if native i64 atomics are available.
    pub force_u32_atomics: bool,
    /// Keep the per-camera sparse importance lists (needed by SH compaction).
    pub collect_per_camera: bool,
}

impl Default for RemovalOptions {
    fn default() -> Self {
        Self {
            render: RenderOptions::default(),
            form: PdForm::Suffix,
            subgroup_aggregation: true,
            force_u32_atomics: false,
            collect_per_camera: false,
        }
    }
}

/// Where c_t(x) comes from.
#[derive(Clone, Copy, Debug)]
pub enum TargetSource<'a> {
    /// c_t = the current render c (initial state of the encoder, D-ETA): the cross term
    /// is zero. Bit-identical to passing renders of the same model, without the memory.
    Current,
    /// One interleaved RGB f32 image per camera, at the camera's size.
    Images(&'a [Vec<f32>]),
}

/// Importance I_k(s) of the splats visible in one camera (I_k(s) > 0), sorted by index.
#[derive(Clone, Debug, Default)]
pub struct SparseImportance {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

/// Removal-pass result for one camera, in f64.
#[derive(Clone, Debug)]
pub struct CameraRemoval {
    pub num_pixels: u64,
    /// Σ_x Σ_ch ΔSE_k(x) (not normalised).
    pub delta_se: Vec<f64>,
    /// I_k(s) = (1/P) Σ_x T α.
    pub importance: Vec<f64>,
    /// Number of times the camera had to be recomputed with a smaller scale.
    pub retries: u32,
}

/// Scene-level removal statistics over all cameras.
#[derive(Clone, Debug, Default)]
pub struct RemovalStats {
    /// ΔMSE_k (eq. 11).
    pub delta_mse: Vec<f64>,
    /// I_k (eq. 7).
    pub importance: Vec<f64>,
    /// Per camera, the splats with I_k(s) > 0 and their I_k(s) (if requested).
    pub per_camera_importance: Option<Vec<SparseImportance>>,
    pub num_cameras: usize,
    /// Wall time per camera, ms: the interval from its start to the next camera's start
    /// (the readback of camera s overlaps the GPU work of camera s + 1).
    pub camera_ms: Vec<f64>,
    pub total_ms: f64,
    /// Host time spent in forward passes (includes the blocking intersection-count
    /// readback, i.e. waiting for the previous camera's GPU work).
    pub forward_ms: f64,
    /// Host time spent mapping and converting the accumulators to f64.
    pub collect_ms: f64,
    /// Total GPU time of the removal kernels (timestamp queries), if supported.
    pub removal_gpu_ms: Option<f64>,
    pub retries: u32,
    pub atomics: Option<AtomicsMode>,
    /// MSE of the current render against the target images,
    /// (1/N) Σ_s (1/P) Σ_x (1/3) Σ_ch (c − c_t)², with the same normalisation as ΔMSE_k
    /// (None for `TargetSource::Current`, where it is 0 by definition).
    pub mse_vs_target: Option<f64>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RemovalParams {
    dims: [u32; 4],
    bg: [f32; 4],
    scale: [f32; 4],
    flags: [u32; 4],
}

const STATUS_BITS: [(u32, &str); 3] = [
    (1, "ΔSE accumulator overflow"),
    (2, "importance accumulator overflow"),
    (4, "per-pixel value out of fixed-point range"),
];

/// 2^62: largest per-pixel fixed-point magnitude accepted by the shader.
const MAX_PIXEL_FIXED: f32 = 4.611_686e18;

/// Default fixed-point exponents for a camera with `p` pixels (see module docs).
pub fn default_scales(p: u64) -> (i32, i32) {
    let p = p.max(1) as f64;
    let s_dse = ((2f64.powi(63) / (12.0 * p)).log2().floor() as i32).min(40);
    let s_imp = ((2f64.powi(63) / p).log2().floor() as i32).min(40);
    (s_dse, s_imp)
}

const ATOMICS_NATIVE: &str = r#"
@group(0) @binding(8) var<storage, read_write> acc_dse: array<atomic<i64>>;
@group(0) @binding(9) var<storage, read_write> acc_imp: array<atomic<i64>>;

fn signed_overflow(old: i64, v: i64) -> bool {
    let nw = old + v;
    return (old < 0li) == (v < 0li) && (nw < 0li) != (old < 0li);
}

// i64 from the exact (lo, hi) split: much faster on RDNA2 than i64(f32). The low word
// is widened in two 16-bit halves: i64(u32) of values >= 2^31 sign-extends with
// naga 26 + this driver (observed), so only values < 2^31 are converted.
fn to_i64(x: f32) -> i64 {
    let p = split64(x);
    return (i64(bitcast<i32>(p.y)) << 32u) | (i64(p.x >> 16u) << 16u) | i64(p.x & 0xffffu);
}

fn add_dse(k: u32, x: f32) {
    let v = to_i64(x);
    let old = atomicAdd(&acc_dse[k], v);
    if (signed_overflow(old, v)) {
        atomicOr(&status[0], STATUS_DSE_OVERFLOW);
    }
}

fn add_imp(k: u32, x: f32) {
    let v = to_i64(x);
    let old = atomicAdd(&acc_imp[k], v);
    if (signed_overflow(old, v)) {
        atomicOr(&status[0], STATUS_IMP_OVERFLOW);
    }
}
"#;

const ATOMICS_U32_PAIR: &str = r#"
// Little-endian 64-bit two's complement values as (lo, hi) u32 pairs.
@group(0) @binding(8) var<storage, read_write> acc_dse: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> acc_imp: array<atomic<u32>>;

// Returns true on signed 64-bit overflow of the accumulator.
fn add_pair_dse(k: u32, v: vec2<u32>) -> bool {
    let old_lo = atomicAdd(&acc_dse[2u * k], v.x);
    let carry = select(0u, 1u, old_lo + v.x < old_lo);
    let add_hi = v.y + carry;
    let old_hi = bitcast<i32>(atomicAdd(&acc_dse[2u * k + 1u], add_hi));
    let b = bitcast<i32>(add_hi);
    let nw = old_hi + b;
    return (old_hi < 0) == (b < 0) && (nw < 0) != (old_hi < 0);
}

fn add_pair_imp(k: u32, v: vec2<u32>) -> bool {
    let old_lo = atomicAdd(&acc_imp[2u * k], v.x);
    let carry = select(0u, 1u, old_lo + v.x < old_lo);
    let add_hi = v.y + carry;
    let old_hi = bitcast<i32>(atomicAdd(&acc_imp[2u * k + 1u], add_hi));
    let b = bitcast<i32>(add_hi);
    let nw = old_hi + b;
    return (old_hi < 0) == (b < 0) && (nw < 0) != (old_hi < 0);
}

fn add_dse(k: u32, x: f32) {
    if (add_pair_dse(k, split64(x))) {
        atomicOr(&status[0], STATUS_DSE_OVERFLOW);
    }
}

fn add_imp(k: u32, x: f32) {
    if (add_pair_imp(k, split64(x))) {
        atomicOr(&status[0], STATUS_IMP_OVERFLOW);
    }
}
"#;

const SPLIT64: &str = r#"
// Exact split of an integer-valued f32 with |x| < 2^62 into (lo, hi) two's complement.
fn split64(x: f32) -> vec2<u32> {
    let m = abs(x);
    let hi_m = floor(m * (1.0 / 4294967296.0));
    let lo_m = m - hi_m * 4294967296.0;
    var lo = u32(lo_m);
    var hi = u32(hi_m);
    if (x < 0.0) {
        hi = ~hi + select(0u, 1u, lo == 0u);
        lo = ~lo + 1u;
    }
    return vec2<u32>(lo, hi);
}

"#;

const ACC_ADD: &str = r#"
fn acc_add(k: u32, dse: f32, imp: f32) {
    let xd = round(dse * params.scale.x);
    let xi = round(imp * params.scale.y);
    if (!fixed_ok(xd) || !fixed_ok(xi)) {
        atomicOr(&status[0], STATUS_PIXEL_RANGE);
        return;
    }
    if (xd != 0.0) {
        add_dse(k, xd);
    }
    if (xi != 0.0) {
        add_imp(k, xi);
    }
}
"#;

const ACCUMULATE_PLAIN: &str = r#"
// Called by every invocation in uniform control flow; k is workgroup-uniform.
fn accumulate(k: u32, dse: f32, imp: f32, contrib: bool, lid: u32) {
    if (contrib) {
        acc_add(k, dse, imp);
    }
}
"#;

const ACCUMULATE_SUBGROUP: &str = r#"
// Called by every invocation in uniform control flow; k is workgroup-uniform, so the
// subgroup's values (0 for non-contributing pixels) are summed in f32 and added once.
// All subgroup operations are executed unconditionally: WGSL requires them in uniform
// control flow, and the result of subgroupAny is not uniform for WGSL's analysis, so
// no branch (or early return) may depend on it before the last subgroup op. When no
// lane contributes, every lane's values are 0 and nothing is added, exactly as before.
fn accumulate(k: u32, dse: f32, imp: f32, contrib: bool, lid: u32) {
    let any_contrib = subgroupAny(contrib);
    let s = subgroupAdd(vec2<f32>(dse, imp));
    // naga has no subgroupElect: the lane holding the subgroup's first index adds.
    let first = subgroupBroadcastFirst(lid);
    if (any_contrib && first == lid) {
        acc_add(k, s.x, s.y);
    }
}
"#;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct KernelKey {
    form: PdForm,
    atomics: AtomicsMode,
    subgroups: bool,
}

/// GPU resources of the removal pass (persistent across cameras and calls).
pub struct RemovalPass {
    kernels: HashMap<KernelKey, Kernel>,
    acc_dse: wgpu::Buffer,
    acc_imp: wgpu::Buffer,
    acc_capacity: u64,
    target: wgpu::Buffer,
    target_capacity: u64,
    weights: wgpu::Buffer,
    weights_capacity: u64,
    status: wgpu::Buffer,
    staging: [wgpu::Buffer; 2],
    staging_capacity: u64,
    sq_err: Kernel,
    partials: wgpu::Buffer,
    partials_capacity: u64,
    /// Timestamps around the removal kernel (if supported): query set, resolve buffer,
    /// tick period in ns.
    timestamps: Option<(wgpu::QuerySet, wgpu::Buffer, f64)>,
}

/// Staging layout: [ΔSE acc | importance acc | status u32, pad u32 | t0 u64, t1 u64 |
/// squared-error partials (f32 per 256 pixels, only with a target image)].
const STAGING_TAIL: u64 = 32;

/// Bytes of squared-error partial sums for `num_pixels` pixels (one f32 per 256).
fn partials_bytes(num_pixels: u64) -> u64 {
    num_pixels.div_ceil(256) * 4
}

/// Σ of the f32 partials in f64.
fn sum_partials(bytes: &[u8]) -> f64 {
    bytemuck::cast_slice::<u8, f32>(bytes)
        .iter()
        .map(|&v| v as f64)
        .sum()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SqErrParams {
    num_pixels: u32,
    _pad: [u32; 3],
}

/// A camera whose removal pass is submitted and whose readback is pending.
struct Pending {
    cam_index: usize,
    staging: usize,
    num_splats: u32,
    num_pixels: u64,
    scales: (i32, i32),
    has_target: bool,
    submission: wgpu::SubmissionIndex,
    start: Instant,
}

impl RemovalPass {
    pub fn new(ctx: &GpuContext) -> Self {
        let d = &ctx.device;
        let staging = || {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("removal_staging"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            kernels: HashMap::new(),
            acc_dse: storage(d, "acc_dse", 16),
            acc_imp: storage(d, "acc_imp", 16),
            acc_capacity: 16,
            target: storage(d, "target_rgb", 16),
            target_capacity: 16,
            weights: storage(d, "pixel_weights", 16),
            weights_capacity: 16,
            status: storage(d, "removal_status", 16),
            staging: [staging(), staging()],
            staging_capacity: 16,
            sq_err: {
                let m = shader_module(d, "sq_err", include_str!("shaders/sq_err.wgsl"));
                Kernel::new(d, &m, "sq_err", "sq_err")
            },
            partials: storage(d, "sq_err_partials", 16),
            partials_capacity: 16,
            timestamps: ctx.caps.timestamp_query.then(|| {
                (
                    d.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("removal_timestamps"),
                        ty: wgpu::QueryType::Timestamp,
                        count: 2,
                    }),
                    d.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("removal_ts_resolve"),
                        size: 16,
                        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    ctx.queue.get_timestamp_period() as f64,
                )
            }),
        }
    }

    /// The atomics mode that will be used on this device.
    pub fn atomics_mode(ctx: &GpuContext, opts: &RemovalOptions) -> AtomicsMode {
        if ctx.caps.shader_int64_atomic_all_ops && ctx.caps.shader_int64 && !opts.force_u32_atomics
        {
            AtomicsMode::NativeI64
        } else {
            AtomicsMode::U32Pair
        }
    }

    fn kernel(&mut self, ctx: &GpuContext, opts: &RemovalOptions) -> &Kernel {
        let key = KernelKey {
            form: opts.form,
            atomics: Self::atomics_mode(ctx, opts),
            subgroups: opts.subgroup_aggregation && ctx.caps.subgroup,
        };
        self.kernels.entry(key).or_insert_with(|| {
            let atomics = match key.atomics {
                AtomicsMode::NativeI64 => ATOMICS_NATIVE,
                AtomicsMode::U32Pair => ATOMICS_U32_PAIR,
            };
            let accumulate = if key.subgroups {
                ACCUMULATE_SUBGROUP
            } else {
                ACCUMULATE_PLAIN
            };
            let src = include_str!("shaders/removal.wgsl")
                .replace("//#ATOMICS", atomics)
                .replace(
                    "//#ACCUMULATE",
                    &format!("{SPLIT64}\n{ACC_ADD}\n{accumulate}"),
                );
            let module = shader_module(&ctx.device, "removal", &src);
            let entry = match key.form {
                PdForm::Suffix => "removal_suffix",
                PdForm::PaperForward => "removal_forward",
            };
            Kernel::new(&ctx.device, &module, "removal", entry)
        })
    }

    fn ensure_buffers(&mut self, ctx: &GpuContext, num_splats: u32, num_pixels: u64) -> Result<()> {
        let d = &ctx.device;
        let acc_bytes = (num_splats as u64 * 8).max(16);
        if acc_bytes > self.acc_capacity {
            check_binding(ctx, acc_bytes, "removal accumulator")?;
            self.acc_dse = storage(d, "acc_dse", acc_bytes);
            self.acc_imp = storage(d, "acc_imp", acc_bytes);
            self.acc_capacity = acc_bytes;
        }
        let pbytes = partials_bytes(num_pixels).max(16);
        if pbytes > self.partials_capacity {
            check_binding(ctx, pbytes, "squared-error partials")?;
            self.partials = storage(d, "sq_err_partials", pbytes);
            self.partials_capacity = pbytes;
        }
        let staging_bytes = 2 * acc_bytes + STAGING_TAIL + partials_bytes(num_pixels);
        if staging_bytes > self.staging_capacity {
            let mk = || {
                d.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("removal_staging"),
                    size: staging_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            self.staging = [mk(), mk()];
            self.staging_capacity = staging_bytes;
        }
        let img_bytes = (num_pixels * 12).max(16);
        if img_bytes > self.target_capacity {
            check_binding(ctx, img_bytes, "target image")?;
            self.target = storage(d, "target_rgb", img_bytes);
            self.target_capacity = img_bytes;
        }
        Ok(())
    }

    /// Record and submit the removal pass for the view currently in `state`. Results go
    /// to `staging[staging_index]` (ΔSE, importance, status), which is then mapped.
    #[allow(clippy::too_many_arguments)]
    fn submit(
        &mut self,
        ctx: &GpuContext,
        state: &ForwardState,
        target: Option<&[f32]>,
        weights: Option<&[f32]>,
        opts: &RemovalOptions,
        scales: (i32, i32),
        staging_index: Option<usize>,
    ) -> Result<Option<wgpu::SubmissionIndex>> {
        ensure!(state.is_valid(), "the forward state holds no rendered view");
        let n = state.num_splats;
        let np = state.num_pixels();
        self.ensure_buffers(ctx, n, np)?;
        let q = &ctx.queue;
        if let Some(t) = target {
            ensure!(
                t.len() as u64 == np * 3,
                "target image has {} values, expected {}",
                t.len(),
                np * 3
            );
            q.write_buffer(&self.target, 0, bytemuck::cast_slice(t));
        }
        if let Some(w) = weights {
            ensure!(w.len() as u64 == np, "pixel weights length mismatch");
            let bytes = (np * 4).max(16);
            if bytes > self.weights_capacity {
                check_binding(ctx, bytes, "pixel weights")?;
                self.weights = storage(&ctx.device, "pixel_weights", bytes);
                self.weights_capacity = bytes;
            }
            q.write_buffer(&self.weights, 0, bytemuck::cast_slice(w));
        }
        let bg = state.background;
        let params = RemovalParams {
            dims: [state.width, state.height, state.grid_w, state.grid_h],
            bg: [bg[0], bg[1], bg[2], 0.0],
            scale: [
                2f32.powi(scales.0),
                2f32.powi(scales.1),
                MAX_PIXEL_FIXED,
                0.0,
            ],
            flags: [target.is_some() as u32, weights.is_some() as u32, 0, 0],
        };
        let d = &ctx.device;
        let params_buf = uniform(d, "removal_params", &params);
        let mut enc = d.create_command_encoder(&Default::default());
        let acc_bytes = n as u64 * 8;
        enc.clear_buffer(&self.status, 0, None);
        if acc_bytes > 0 {
            enc.clear_buffer(&self.acc_dse, 0, Some(acc_bytes));
            enc.clear_buffer(&self.acc_imp, 0, Some(acc_bytes));
        }
        let (acc_dse, acc_imp, tgt, wts, status) = (
            self.acc_dse.clone(),
            self.acc_imp.clone(),
            self.target.clone(),
            self.weights.clone(),
            self.status.clone(),
        );
        let mut bindings = vec![
            (0, state.ranges()),
            (1, state.sorted_isect_ids()),
            (2, state.projected()),
            (3, state.color()),
            (6, &tgt),
            (7, &wts),
            (8, &acc_dse),
            (9, &acc_imp),
            (10, &status),
            (11, &params_buf),
        ];
        // Only the back-to-front form reads the final T and n_contrib (the auto-derived
        // layout contains exactly the bindings an entry point uses).
        if opts.form == PdForm::Suffix {
            bindings.push((4, state.final_t()));
            bindings.push((5, state.n_contrib()));
        }
        let ts = self
            .timestamps
            .as_ref()
            .map(|(qs, b, _)| (qs.clone(), b.clone()));
        let write_ts = |enc: &mut wgpu::CommandEncoder, i: u32| {
            if let Some((qs, _)) = &ts {
                let _p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("removal_timestamp"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(i),
                        end_of_pass_write_index: None,
                    }),
                });
            }
        };
        write_ts(&mut enc, 0);
        let kernel = self.kernel(ctx, opts);
        kernel.dispatch(d, &mut enc, &bindings, [state.grid_w, state.grid_h, 1]);
        write_ts(&mut enc, 1);
        let pbytes = partials_bytes(np);
        if target.is_some() {
            let sq_params = uniform(
                d,
                "sq_err_params",
                &SqErrParams {
                    num_pixels: np as u32,
                    _pad: [0; 3],
                },
            );
            self.sq_err.dispatch_linear(
                d,
                &mut enc,
                &[
                    (0, state.color()),
                    (1, &self.target),
                    (2, &self.partials),
                    (3, &sq_params),
                ],
                np.div_ceil(256) as u32,
            );
        }
        let Some(si) = staging_index else {
            q.submit(Some(enc.finish()));
            return Ok(None);
        };
        let staging = &self.staging[si];
        if acc_bytes > 0 {
            enc.copy_buffer_to_buffer(&self.acc_dse, 0, staging, 0, acc_bytes);
            enc.copy_buffer_to_buffer(&self.acc_imp, 0, staging, acc_bytes, acc_bytes);
        }
        enc.copy_buffer_to_buffer(&self.status, 0, staging, 2 * acc_bytes, 4);
        if let Some((qs, resolve)) = &ts {
            enc.resolve_query_set(qs, 0..2, resolve, 0);
            enc.copy_buffer_to_buffer(resolve, 0, staging, 2 * acc_bytes + 8, 16);
        }
        let map_bytes = if target.is_some() {
            enc.copy_buffer_to_buffer(
                &self.partials,
                0,
                staging,
                2 * acc_bytes + STAGING_TAIL,
                pbytes,
            );
            2 * acc_bytes + STAGING_TAIL + pbytes
        } else {
            2 * acc_bytes + STAGING_TAIL
        };
        let idx = q.submit(Some(enc.finish()));
        staging
            .slice(..map_bytes)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
        Ok(Some(idx))
    }

    /// Run the removal pass for one camera and read the result back (blocking).
    /// `target`: c_t as interleaved RGB (None: c_t = c). `weights`: optional per-pixel
    /// weights multiplying every contribution (tests use them to mask pixels).
    #[allow(clippy::too_many_arguments)]
    pub fn run_camera(
        &mut self,
        ctx: &GpuContext,
        renderer: &Renderer,
        splats: &GpuSplats,
        state: &mut ForwardState,
        cam: &Camera,
        target: Option<&[f32]>,
        weights: Option<&[f32]>,
        opts: &RemovalOptions,
    ) -> Result<CameraRemoval> {
        let np = cam.width as u64 * cam.height as u64;
        let ((dse, imp, scales, _se), retries) = run_with_scales(
            ctx,
            renderer,
            self,
            splats,
            state,
            cam,
            target,
            weights,
            opts,
            default_scales(np),
        )?;
        let (inv_d, inv_i) = (2f64.powi(-scales.0), 2f64.powi(-scales.1) / np as f64);
        Ok(CameraRemoval {
            num_pixels: np,
            delta_se: dse.iter().map(|&v| v as f64 * inv_d).collect(),
            importance: imp.iter().map(|&v| v as f64 * inv_i).collect(),
            retries,
        })
    }

    /// MSE of the model's renders against `targets` over `cams`, normalised like
    /// ΔMSE_k: (1/N) Σ_s (1/P) Σ_x (1/3) Σ_ch (c − c_t)². Forward pass plus the
    /// squared-error reduction only (no removal kernel).
    pub fn measure_mse(
        &mut self,
        ctx: &GpuContext,
        renderer: &Renderer,
        splats: &GpuSplats,
        cams: &[Camera],
        targets: &[Vec<f32>],
        render: &RenderOptions,
    ) -> Result<f64> {
        ensure!(!cams.is_empty(), "no cameras");
        ensure!(
            targets.len() == cams.len(),
            "one target image per camera expected"
        );
        let mut state = ForwardState::new(ctx);
        let mut sum = 0.0;
        for (cam, t) in cams.iter().zip(targets) {
            renderer.forward(ctx, splats, cam, render, &mut state)?;
            let np = state.num_pixels();
            ensure!(t.len() as u64 == np * 3, "target image size mismatch");
            self.ensure_buffers(ctx, 0, np)?;
            let d = &ctx.device;
            ctx.queue
                .write_buffer(&self.target, 0, bytemuck::cast_slice(t));
            let params = uniform(
                d,
                "sq_err_params",
                &SqErrParams {
                    num_pixels: np as u32,
                    _pad: [0; 3],
                },
            );
            let mut enc = d.create_command_encoder(&Default::default());
            self.sq_err.dispatch_linear(
                d,
                &mut enc,
                &[
                    (0, state.color()),
                    (1, &self.target),
                    (2, &self.partials),
                    (3, &params),
                ],
                np.div_ceil(256) as u32,
            );
            ctx.queue.submit(Some(enc.finish()));
            let data = read_back_many(d, &ctx.queue, &[(&self.partials, partials_bytes(np))]);
            sum += sum_partials(&data[0]) / (3.0 * np as f64);
        }
        Ok(sum / cams.len() as f64)
    }

    /// Map a pending camera's staging buffer and fold it into the running sums.
    /// Returns the shader status (nonzero if the camera overflowed and must be
    /// recomputed; nothing is added then) and the removal kernel's GPU time in ms.
    fn collect(
        &mut self,
        ctx: &GpuContext,
        p: &Pending,
        acc: &mut Accumulated,
        sparse: Option<&mut Vec<SparseImportance>>,
    ) -> Result<(u32, Option<f64>)> {
        let _ = ctx
            .device
            .poll(wgpu::PollType::WaitForSubmissionIndex(p.submission.clone()));
        let acc_bytes = p.num_splats as u64 * 8;
        let staging = &self.staging[p.staging];
        let map_bytes = 2 * acc_bytes
            + STAGING_TAIL
            + if p.has_target {
                partials_bytes(p.num_pixels)
            } else {
                0
            };
        let gpu_ms;
        let status = {
            let view = staging.slice(..map_bytes).get_mapped_range();
            let tail = &view[2 * acc_bytes as usize..];
            gpu_ms = self.timestamps.as_ref().map(|(_, _, period)| {
                let t0 = u64::from_le_bytes(tail[8..16].try_into().unwrap());
                let t1 = u64::from_le_bytes(tail[16..24].try_into().unwrap());
                t1.wrapping_sub(t0) as f64 * period * 1e-6
            });
            let status = u32::from_le_bytes(
                view[2 * acc_bytes as usize..2 * acc_bytes as usize + 4]
                    .try_into()
                    .unwrap(),
            );
            if status == 0 {
                let dse: &[i64] = bytemuck::cast_slice(&view[..acc_bytes as usize]);
                let imp: &[i64] =
                    bytemuck::cast_slice(&view[acc_bytes as usize..2 * acc_bytes as usize]);
                acc.add(dse, imp, p.num_pixels, p.scales, sparse);
                if p.has_target {
                    let tail = (2 * acc_bytes + STAGING_TAIL) as usize;
                    acc.add_sq_err(sum_partials(&view[tail..map_bytes as usize]), p.num_pixels);
                }
            }
            status
        };
        staging.unmap();
        Ok((status, gpu_ms))
    }
}

fn retry_or_fail(status: u32, scales: &mut (i32, i32), retries: &mut u32, cam: &str) -> Result<()> {
    let what: Vec<&str> = STATUS_BITS
        .iter()
        .filter(|(b, _)| status & b != 0)
        .map(|(_, s)| *s)
        .collect();
    *retries += 1;
    if scales.0 < 16 || *retries > 3 {
        bail!(
            "removal pass for view '{cam}' failed: {} (values are not finite or far out of \
             range)",
            what.join(", ")
        );
    }
    log::warn!(
        "removal pass for view '{cam}': {}; recomputing with a 2^-12 smaller scale",
        what.join(", ")
    );
    scales.0 -= 12;
    scales.1 -= 12;
    Ok(())
}

/// Running f64 sums over cameras.
struct Accumulated {
    delta_mse_sum: Vec<f64>,
    importance_sum: Vec<f64>,
    /// Σ over cameras of (1/3P) Σ_x Σ_ch (c − c_t)².
    mse_sum: f64,
}

impl Accumulated {
    fn add_sq_err(&mut self, se: f64, num_pixels: u64) {
        self.mse_sum += se / (3.0 * num_pixels as f64);
    }

    fn add(
        &mut self,
        dse: &[i64],
        imp: &[i64],
        num_pixels: u64,
        scales: (i32, i32),
        sparse: Option<&mut Vec<SparseImportance>>,
    ) {
        let p = num_pixels as f64;
        let inv_d = 2f64.powi(-scales.0) / (3.0 * p);
        let inv_i = 2f64.powi(-scales.1) / p;
        for (s, &v) in self.delta_mse_sum.iter_mut().zip(dse) {
            if v != 0 {
                *s += v as f64 * inv_d;
            }
        }
        for (s, &v) in self.importance_sum.iter_mut().zip(imp) {
            if v != 0 {
                *s += v as f64 * inv_i;
            }
        }
        if let Some(list) = sparse {
            let mut sp = SparseImportance::default();
            for (k, &v) in imp.iter().enumerate() {
                if v != 0 {
                    sp.indices.push(k as u32);
                    sp.values.push((v as f64 * inv_i) as f32);
                }
            }
            list.push(sp);
        }
    }
}

/// Render c_t for every camera (interleaved RGB f32 including background, as the
/// renderer outputs it). Memory: 12 bytes per pixel per camera, kept on the CPU.
pub fn render_targets(
    ctx: &GpuContext,
    renderer: &Renderer,
    splats: &GpuSplats,
    cams: &[Camera],
    opts: &RenderOptions,
) -> Result<Vec<Vec<f32>>> {
    cams.iter()
        .map(|c| Ok(renderer.render(ctx, splats, c, opts)?.rgb))
        .collect()
}

/// ΔMSE_k and I_k over all `cams` (eqs. 7 and 11). The GPU work of camera s overlaps
/// the host-side f64 conversion of camera s - 1.
pub fn removal_costs(
    ctx: &GpuContext,
    renderer: &Renderer,
    pass: &mut RemovalPass,
    splats: &GpuSplats,
    cams: &[Camera],
    targets: TargetSource,
    opts: &RemovalOptions,
) -> Result<RemovalStats> {
    let start = Instant::now();
    ensure!(!cams.is_empty(), "no cameras");
    if let TargetSource::Images(imgs) = targets {
        ensure!(
            imgs.len() == cams.len(),
            "one target image per camera expected"
        );
    }
    let n = splats.num_splats as usize;
    let mut acc = Accumulated {
        delta_mse_sum: vec![0.0; n],
        importance_sum: vec![0.0; n],
        mse_sum: 0.0,
    };
    let mut sparse = opts
        .collect_per_camera
        .then(|| Vec::with_capacity(cams.len()));
    let mut camera_ms = vec![0.0; cams.len()];
    let mut retries = 0;
    // Size every buffer for the largest view up front: the staging buffers must not be
    // reallocated while one of them is mapped for a pending camera.
    let max_pixels = cams
        .iter()
        .map(|c| c.width as u64 * c.height as u64)
        .max()
        .unwrap_or(0);
    pass.ensure_buffers(ctx, splats.num_splats, max_pixels)?;
    let mut state = ForwardState::new(ctx);
    let target_of = |s: usize| match targets {
        TargetSource::Current => None,
        TargetSource::Images(imgs) => Some(imgs[s].as_slice()),
    };

    let mut pending: Option<Pending> = None;
    let (mut forward_ms, mut collect_ms) = (0.0, 0.0);
    let mut removal_gpu_ms: Option<f64> = None;
    for s in 0..=cams.len() {
        let next = if s < cams.len() {
            let t0 = Instant::now();
            let cam = &cams[s];
            renderer
                .forward(ctx, splats, cam, &opts.render, &mut state)
                .with_context(|| format!("forward pass of view '{}'", cam.name))?;
            forward_ms += t0.elapsed().as_secs_f64() * 1e3;
            let np = state.num_pixels();
            let scales = default_scales(np);
            let si = s % 2;
            let sub = pass
                .submit(ctx, &state, target_of(s), None, opts, scales, Some(si))?
                .expect("staging submission");
            Some(Pending {
                cam_index: s,
                staging: si,
                num_splats: splats.num_splats,
                num_pixels: np,
                scales,
                has_target: target_of(s).is_some(),
                submission: sub,
                start: t0,
            })
        } else {
            None
        };
        if let Some(p) = pending.take() {
            let tc = Instant::now();
            let (status, gpu_ms) = pass.collect(ctx, &p, &mut acc, sparse.as_mut())?;
            if let Some(g) = gpu_ms {
                *removal_gpu_ms.get_or_insert(0.0) += g;
            }
            collect_ms += tc.elapsed().as_secs_f64() * 1e3;
            if status != 0 {
                // Recompute this camera alone with a smaller scale (blocking). The
                // forward state is overwritten; the next camera's work was already
                // submitted, so queue order keeps it intact.
                let cam = &cams[p.cam_index];
                let mut scales = p.scales;
                let mut r = 0;
                retry_or_fail(status, &mut scales, &mut r, &cam.name)?;
                let res = run_with_scales(
                    ctx,
                    renderer,
                    pass,
                    splats,
                    &mut state,
                    cam,
                    target_of(p.cam_index),
                    None,
                    opts,
                    scales,
                )?;
                retries += r + res.1;
                let (dse, imp, sc, se) = res.0;
                acc.add(&dse, &imp, p.num_pixels, sc, sparse.as_mut());
                if let Some(se) = se {
                    acc.add_sq_err(se, p.num_pixels);
                }
                // The next camera's results were computed from `state` before it was
                // overwritten; they are still pending in their staging buffer.
            }
            // Throughput interval: from this camera's start to the next camera's start
            // (or the end), since camera s's readback overlaps camera s + 1's GPU work.
            let next_start = next.as_ref().map_or_else(Instant::now, |n| n.start);
            camera_ms[p.cam_index] = (next_start - p.start).as_secs_f64() * 1e3;
        }
        pending = next;
    }

    let nc = cams.len() as f64;
    for v in acc.delta_mse_sum.iter_mut() {
        *v /= nc;
    }
    for v in acc.importance_sum.iter_mut() {
        *v /= nc;
    }
    Ok(RemovalStats {
        delta_mse: acc.delta_mse_sum,
        importance: acc.importance_sum,
        per_camera_importance: sparse,
        num_cameras: cams.len(),
        camera_ms,
        total_ms: start.elapsed().as_secs_f64() * 1e3,
        forward_ms,
        collect_ms,
        removal_gpu_ms,
        retries,
        atomics: Some(RemovalPass::atomics_mode(ctx, opts)),
        mse_vs_target: match targets {
            TargetSource::Current => None,
            TargetSource::Images(_) => Some(acc.mse_sum / nc),
        },
    })
}

/// (ΔSE accumulators, importance accumulators, scales, Σ squared error vs the target).
type RawCamera = (Vec<i64>, Vec<i64>, (i32, i32), Option<f64>);

/// Blocking recompute of one camera with explicit scales, retrying on overflow.
#[allow(clippy::too_many_arguments)]
fn run_with_scales(
    ctx: &GpuContext,
    renderer: &Renderer,
    pass: &mut RemovalPass,
    splats: &GpuSplats,
    state: &mut ForwardState,
    cam: &Camera,
    target: Option<&[f32]>,
    weights: Option<&[f32]>,
    opts: &RemovalOptions,
    mut scales: (i32, i32),
) -> Result<(RawCamera, u32)> {
    let mut retries = 0;
    loop {
        renderer.forward(ctx, splats, cam, &opts.render, state)?;
        pass.submit(ctx, state, target, weights, opts, scales, None)?;
        let acc_bytes = splats.num_splats as u64 * 8;
        let np = state.num_pixels();
        let data = read_back_many(
            &ctx.device,
            &ctx.queue,
            &[
                (&pass.acc_dse, acc_bytes),
                (&pass.acc_imp, acc_bytes),
                (&pass.status, 4),
                (&pass.partials, partials_bytes(np)),
            ],
        );
        let status = u32::from_le_bytes(data[2][..4].try_into().unwrap());
        if status != 0 {
            retry_or_fail(status, &mut scales, &mut retries, &cam.name)?;
            continue;
        }
        return Ok((
            (
                bytemuck::pod_collect_to_vec(&data[0]),
                bytemuck::pod_collect_to_vec(&data[1]),
                scales,
                target.map(|_| sum_partials(&data[3])),
            ),
            retries,
        ));
    }
}
