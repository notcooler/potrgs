//! GPU forward renderer: project -> depth sort -> tile binning -> tile sort ->
//! per-tile rasterize. Structure follows Brush (see NOTICE and D-BRUSH); the numerics
//! follow the INRIA reference rasterizer (D-RAST).
//!
//! The forward pass leaves all of its intermediates on the GPU in a [`ForwardState`]
//! (projected splats, the tile-sorted intersection list, per-tile ranges, per-pixel
//! colour with and without background, final transmittance and `n_contrib`), so later
//! passes over the same camera (the removal-cost / importance pass, and the backward
//! pass of milestone 6) can consume them without re-rendering. The state's buffers are
//! persistent and grow on demand; they are not reallocated per call.
//!
//! One blocking host round trip per view remains: the total number of (splat, tile)
//! intersections is read back after the prefix sum so that the intersection buffers
//! can be sized (and the u32 overflow check evaluated) before the second half of the
//! pipeline is recorded. Avoiding it would require allocating for the worst case
//! (#splats x #tiles), which is not possible for real scenes.

use anyhow::{bail, ensure, Result};
use std::sync::Mutex;
use std::time::Instant;

use crate::gpu::GpuContext;
use crate::kernel::{read_back_many, shader_module, storage, storage_init, uniform, Kernel};
use crate::primitives::Primitives;
use crate::types::{Camera, RenderOptions, Splats};

pub const TILE_SIZE: u32 = 16;

/// Model parameters resident on the GPU.
pub struct GpuSplats {
    pub num_splats: u32,
    pub sh_degree: u32,
    pub coeffs_per_splat: u32,
    means: wgpu::Buffer,
    rotations: wgpu::Buffer,
    log_scales: wgpu::Buffer,
    opacity_logits: wgpu::Buffer,
    sh: wgpu::Buffer,
    /// `original_index[i]`: index in the uploaded model of current splat i (identity
    /// after [`GpuSplats::upload`], composed by every [`GpuSplats::retain`]).
    original_index: Vec<u32>,
    /// Row-gather kernel used by `retain`, built on first use.
    gather: Option<Kernel>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GatherParams {
    n_out: u32,
    row: u32,
    _pad: [u32; 2],
}

impl GpuSplats {
    pub fn upload(ctx: &GpuContext, splats: &Splats) -> Result<Self> {
        splats.validate()?;
        let d = &ctx.device;
        let n = splats.len();
        ensure!(n < (1 << 31), "too many splats");
        check_binding(ctx, splats.sh.len() as u64 * 4, "SH buffer")?;
        check_binding(ctx, n as u64 * 48, "projected-splat buffer")?;
        Ok(Self {
            num_splats: n as u32,
            sh_degree: splats.sh_degree,
            coeffs_per_splat: splats.coeffs_per_splat() as u32,
            means: storage_init(d, "means", bytemuck::cast_slice::<_, f32>(&splats.means)),
            rotations: storage_init(
                d,
                "rotations",
                bytemuck::cast_slice::<_, f32>(&splats.rotations),
            ),
            log_scales: storage_init(
                d,
                "log_scales",
                bytemuck::cast_slice::<_, f32>(&splats.log_scales),
            ),
            opacity_logits: storage_init(d, "opacity_logits", &splats.opacity_logits),
            sh: storage_init(d, "sh", &splats.sh),
            original_index: (0..n as u32).collect(),
            gather: None,
        })
    }

    /// The parameter buffers (raw INRIA parameterisation, f32), e.g. for an optimizer
    /// that updates them in place (milestone 6). Layouts as in [`Splats`]: means 3,
    /// rotations 4 (w, x, y, z), log-scales 3, opacity logit 1, SH coeffs*3 per splat.
    pub fn buffers(&self) -> SplatBuffers<'_> {
        SplatBuffers {
            means: &self.means,
            rotations: &self.rotations,
            log_scales: &self.log_scales,
            opacity_logits: &self.opacity_logits,
            sh: &self.sh,
        }
    }

    /// Index in the originally uploaded model of every current splat (ascending).
    pub fn original_index(&self) -> &[u32] {
        &self.original_index
    }

    /// Keep only the splats with `keep[i] == true` (current indexing), preserving their
    /// order, entirely on the GPU: only the kept indices (4 bytes per kept splat) are
    /// uploaded and a gather kernel copies the parameter rows bit for bit into new
    /// buffers. The result renders bit-identically to uploading the CPU-filtered model.
    /// The index map to the original model is updated.
    pub fn retain(&mut self, ctx: &GpuContext, keep: &[bool]) -> Result<()> {
        ensure!(
            keep.len() == self.num_splats as usize,
            "retain mask has {} entries for {} splats",
            keep.len(),
            self.num_splats
        );
        let kept: Vec<u32> = (0..keep.len() as u32)
            .filter(|&i| keep[i as usize])
            .collect();
        if kept.len() == keep.len() {
            return Ok(());
        }
        let d = &ctx.device;
        let gather = self.gather.get_or_insert_with(|| {
            let m = shader_module(d, "gather", include_str!("shaders/gather.wgsl"));
            Kernel::new(d, &m, "gather_rows", "gather_rows")
        });
        let n_out = kept.len() as u32;
        let idx = storage_init(d, "retain_idx", &kept);
        let mut enc = d.create_command_encoder(&Default::default());
        let mut gather_buf = |src: &wgpu::Buffer, row: u32, label: &str| -> wgpu::Buffer {
            let dst = storage(d, label, n_out as u64 * row as u64 * 4);
            let params = uniform(
                d,
                "gather_params",
                &GatherParams {
                    n_out,
                    row,
                    _pad: [0; 2],
                },
            );
            gather.dispatch_linear(
                d,
                &mut enc,
                &[(0, src), (1, &dst), (2, &idx), (3, &params)],
                (n_out as u64 * row as u64).div_ceil(256) as u32,
            );
            dst
        };
        let means = gather_buf(&self.means, 3, "means");
        let rotations = gather_buf(&self.rotations, 4, "rotations");
        let log_scales = gather_buf(&self.log_scales, 3, "log_scales");
        let opacity_logits = gather_buf(&self.opacity_logits, 1, "opacity_logits");
        let sh = gather_buf(&self.sh, self.coeffs_per_splat * 3, "sh");
        ctx.queue.submit(Some(enc.finish()));
        self.means = means;
        self.rotations = rotations;
        self.log_scales = log_scales;
        self.opacity_logits = opacity_logits;
        self.sh = sh;
        self.num_splats = n_out;
        self.original_index = kept
            .iter()
            .map(|&i| self.original_index[i as usize])
            .collect();
        Ok(())
    }

    /// Read the parameters back to the host (for tests and debugging).
    pub fn download(&self, ctx: &GpuContext) -> Splats {
        let n = self.num_splats as u64;
        let nsh = n * self.coeffs_per_splat as u64 * 3;
        let data = read_back_many(
            &ctx.device,
            &ctx.queue,
            &[
                (&self.means, n * 12),
                (&self.rotations, n * 16),
                (&self.log_scales, n * 12),
                (&self.opacity_logits, n * 4),
                (&self.sh, nsh * 4),
            ],
        );
        Splats {
            means: bytemuck::pod_collect_to_vec(&data[0]),
            rotations: bytemuck::pod_collect_to_vec(&data[1]),
            log_scales: bytemuck::pod_collect_to_vec(&data[2]),
            opacity_logits: bytemuck::pod_collect_to_vec(&data[3]),
            sh_degree: self.sh_degree,
            sh: bytemuck::pod_collect_to_vec(&data[4]),
        }
    }
}

/// Borrowed parameter buffers of a [`GpuSplats`].
pub struct SplatBuffers<'a> {
    pub means: &'a wgpu::Buffer,
    pub rotations: &'a wgpu::Buffer,
    pub log_scales: &'a wgpu::Buffer,
    pub opacity_logits: &'a wgpu::Buffer,
    pub sh: &'a wgpu::Buffer,
}

/// A storage buffer must fit both the device's buffer-size and storage-binding limits
/// (every buffer is bound whole). Checked before allocating, so oversize scenes give
/// an error instead of a wgpu validation panic.
pub fn check_binding(ctx: &GpuContext, bytes: u64, what: &str) -> Result<()> {
    let limit =
        (ctx.limits.max_storage_buffer_binding_size as u64).min(ctx.limits.max_buffer_size) & !3;
    if bytes > limit {
        bail!(
            "{what} needs {bytes} bytes, more than the device allows for one storage \
             binding ({limit} bytes); the scene or image is too large for this GPU"
        );
    }
    Ok(())
}

/// Result of one render, read back to the host.
#[derive(Clone, Debug)]
pub struct RenderOutput {
    pub width: u32,
    pub height: u32,
    /// Interleaved RGB, row-major, `C + T_final * bg` (not clamped).
    pub rgb: Vec<f32>,
    /// Final transmittance per pixel.
    pub final_t: Vec<f32>,
    /// INRIA `n_contrib`: 1 + index (within the tile list) of the last contributing splat.
    pub n_contrib: Vec<u32>,
    /// Number of (splat, tile) pairs.
    pub num_intersections: u32,
    /// GPU execution time from timestamp queries, if supported.
    pub gpu_time_ms: Option<f64>,
    /// Host wall-clock time for the whole call, including readback.
    pub wall_time_ms: f64,
}

/// What a forward pass produced (the data itself stays in the [`ForwardState`]).
#[derive(Clone, Copy, Debug)]
pub struct ForwardInfo {
    pub width: u32,
    pub height: u32,
    pub num_intersections: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CamUniform {
    view: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    intr: [f32; 4],
    tanfov: [f32; 4],
    dims: [u32; 4],
    counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TileParams {
    n: u32,
    grid_w: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct RasterParams {
    pub dims: [u32; 4],
    pub bg: [f32; 4],
}

struct Timestamps {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    period_ns: f64,
}

/// A persistent storage buffer that grows (never shrinks) on demand.
pub struct GrowBuffer {
    label: &'static str,
    buf: wgpu::Buffer,
    size: u64,
}

impl GrowBuffer {
    fn new(ctx: &GpuContext, label: &'static str) -> Self {
        Self {
            label,
            buf: storage(&ctx.device, label, 16),
            size: 16,
        }
    }

    /// Make room for `bytes` bytes (contents are not preserved when it grows).
    fn ensure(&mut self, ctx: &GpuContext, bytes: u64) -> Result<()> {
        check_binding(ctx, bytes, self.label)?;
        if bytes > self.size {
            // Rounded down to a multiple of 4 (the limit itself may be 2^31 - 1).
            let limit = (ctx.limits.max_storage_buffer_binding_size as u64)
                .min(ctx.limits.max_buffer_size)
                & !3;
            // 25 % headroom so slowly growing counts do not reallocate every call.
            let size = (bytes + bytes / 4)
                .min(limit)
                .max(bytes)
                .next_multiple_of(4);
            self.buf = storage(&ctx.device, self.label, size);
            self.size = size;
        }
        Ok(())
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }
}

/// GPU-resident intermediates of the forward pass for one camera, reused across calls.
///
/// After [`Renderer::forward`] the buffers describe the last rendered view:
/// * `projected`: 3 x vec4<f32> per splat, original splat indexing:
///   (x, y, conic.x, conic.y), (conic.z, opacity, r, g), (b, depth, radius, 0);
/// * `sorted_isect_ids()`: splat index per intersection, sorted by (tile, depth);
/// * `ranges`: [start, end) into that list per tile (row-major tiles);
/// * `out_rgb`: colour with background `C + T bg`; `out_c`: colour without background
///   (the paper's P_K); `out_t`: final transmittance; `out_n`: INRIA `n_contrib`.
pub struct ForwardState {
    projected: GrowBuffer,
    rects: GrowBuffer,
    tiles_touched: GrowBuffer,
    depth_keys: GrowBuffer,
    depth_ids: GrowBuffer,
    depth_keys_tmp: GrowBuffer,
    depth_ids_tmp: GrowBuffer,
    offsets: GrowBuffer,
    isect_tiles: GrowBuffer,
    isect_ids: GrowBuffer,
    isect_tiles_tmp: GrowBuffer,
    isect_ids_tmp: GrowBuffer,
    ranges: GrowBuffer,
    out_rgb: GrowBuffer,
    out_c: GrowBuffer,
    out_t: GrowBuffer,
    out_n: GrowBuffer,
    status: wgpu::Buffer,
    count_staging: wgpu::Buffer,
    sorted_in_tmp: bool,
    valid: bool,
    pub width: u32,
    pub height: u32,
    pub grid_w: u32,
    pub grid_h: u32,
    pub num_splats: u32,
    pub num_intersections: u32,
    pub background: [f32; 3],
}

impl ForwardState {
    pub fn new(ctx: &GpuContext) -> Self {
        let g = |l| GrowBuffer::new(ctx, l);
        Self {
            projected: g("projected"),
            rects: g("rects"),
            tiles_touched: g("tiles_touched"),
            depth_keys: g("depth_keys"),
            depth_ids: g("depth_ids"),
            depth_keys_tmp: g("depth_keys_tmp"),
            depth_ids_tmp: g("depth_ids_tmp"),
            offsets: g("isect_offsets"),
            isect_tiles: g("isect_tiles"),
            isect_ids: g("isect_ids"),
            isect_tiles_tmp: g("isect_tiles_tmp"),
            isect_ids_tmp: g("isect_ids_tmp"),
            ranges: g("tile_ranges"),
            out_rgb: g("out_rgb"),
            out_c: g("out_c"),
            out_t: g("out_t"),
            out_n: g("out_n"),
            status: storage(&ctx.device, "forward_status", 16),
            count_staging: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("isect_count_staging"),
                size: 8,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sorted_in_tmp: false,
            valid: false,
            width: 0,
            height: 0,
            grid_w: 0,
            grid_h: 0,
            num_splats: 0,
            num_intersections: 0,
            background: [0.0; 3],
        }
    }

    /// The state holds the result of a completed forward pass.
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    pub fn num_pixels(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    pub fn projected(&self) -> &wgpu::Buffer {
        self.projected.buffer()
    }
    pub fn sorted_isect_ids(&self) -> &wgpu::Buffer {
        if self.sorted_in_tmp {
            self.isect_ids_tmp.buffer()
        } else {
            self.isect_ids.buffer()
        }
    }
    pub fn ranges(&self) -> &wgpu::Buffer {
        self.ranges.buffer()
    }
    /// Tiles touched per splat (original indexing); 0 for splats culled in this view
    /// (INRIA `radii == 0`).
    pub fn tiles_touched(&self) -> &wgpu::Buffer {
        self.tiles_touched.buffer()
    }
    /// RGB including `T_final * bg` (f32 x 3 per pixel).
    pub fn color(&self) -> &wgpu::Buffer {
        self.out_rgb.buffer()
    }
    /// RGB without background (P_K, f32 x 3 per pixel).
    pub fn color_no_bg(&self) -> &wgpu::Buffer {
        self.out_c.buffer()
    }
    pub fn final_t(&self) -> &wgpu::Buffer {
        self.out_t.buffer()
    }
    pub fn n_contrib(&self) -> &wgpu::Buffer {
        self.out_n.buffer()
    }
}

/// The camera uniform shared by the projection kernels (forward and backward).
pub(crate) fn cam_uniform(cam: &Camera, opts: &RenderOptions, splats: &GpuSplats) -> CamUniform {
    let (w, h) = (cam.width, cam.height);
    let (grid_w, grid_h) = tile_grid(w, h);
    let n = splats.num_splats;
    let r = &cam.rotation;
    let t = &cam.translation;
    let c = cam.center();
    CamUniform {
        view: [
            [r[0][0] as f32, r[1][0] as f32, r[2][0] as f32, 0.0],
            [r[0][1] as f32, r[1][1] as f32, r[2][1] as f32, 0.0],
            [r[0][2] as f32, r[1][2] as f32, r[2][2] as f32, 0.0],
            [t[0] as f32, t[1] as f32, t[2] as f32, 1.0],
        ],
        cam_pos: [c[0] as f32, c[1] as f32, c[2] as f32, 0.0],
        intr: [cam.fx as f32, cam.fy as f32, cam.cx as f32, cam.cy as f32],
        tanfov: [
            cam.tan_fov_x() as f32,
            cam.tan_fov_y() as f32,
            opts.near,
            0.0,
        ],
        dims: [w, h, grid_w, grid_h],
        counts: [n, splats.coeffs_per_splat, splats.sh_degree, 0],
    }
}

pub struct Renderer {
    project: Kernel,
    gather_counts: Kernel,
    check_offsets: Kernel,
    emit: Kernel,
    tile_ranges: Kernel,
    rasterize: Kernel,
    prims: Primitives,
    timestamps: Option<Timestamps>,
    /// State used by the convenience [`Renderer::render`].
    state: Mutex<Option<ForwardState>>,
}

fn tile_grid(width: u32, height: u32) -> (u32, u32) {
    (width.div_ceil(TILE_SIZE), height.div_ceil(TILE_SIZE))
}

impl Renderer {
    pub fn new(ctx: &GpuContext) -> Self {
        let d = &ctx.device;
        let project = shader_module(d, "project", include_str!("shaders/project.wgsl"));
        let tiles = shader_module(d, "tiles", include_str!("shaders/tiles.wgsl"));
        let raster = shader_module(d, "rasterize", include_str!("shaders/rasterize.wgsl"));
        let timestamps = ctx.caps.timestamp_query.then(|| Timestamps {
            set: d.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("render_timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 4,
            }),
            resolve: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp_resolve"),
                size: 32,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            period_ns: ctx.queue.get_timestamp_period() as f64,
        });
        Self {
            project: Kernel::new(d, &project, "project", "main"),
            gather_counts: Kernel::new(d, &tiles, "gather_counts", "gather_counts"),
            check_offsets: Kernel::new(d, &tiles, "check_offsets", "check_offsets"),
            emit: Kernel::new(d, &tiles, "emit", "emit"),
            tile_ranges: Kernel::new(d, &tiles, "tile_ranges", "tile_ranges"),
            rasterize: Kernel::new(d, &raster, "rasterize", "main"),
            prims: Primitives::new(d),
            timestamps,
            state: Mutex::new(None),
        }
    }

    fn timestamp(&self, encoder: &mut wgpu::CommandEncoder, index: u32) {
        if let Some(ts) = &self.timestamps {
            // An empty pass whose only job is to write a timestamp.
            let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("timestamp"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &ts.set,
                    beginning_of_pass_write_index: Some(index),
                    end_of_pass_write_index: None,
                }),
            });
        }
    }

    /// Run the forward pass for one view into `state`. All GPU work is submitted when
    /// this returns (not necessarily finished); results stay on the GPU.
    pub fn forward(
        &self,
        ctx: &GpuContext,
        splats: &GpuSplats,
        cam: &Camera,
        opts: &RenderOptions,
        state: &mut ForwardState,
    ) -> Result<ForwardInfo> {
        state.valid = false;
        let d = &ctx.device;
        let q = &ctx.queue;
        let (w, h) = (cam.width, cam.height);
        ensure!(w > 0 && h > 0, "empty image size");
        let (grid_w, grid_h) = tile_grid(w, h);
        ensure!(grid_w < 65536 && grid_h < 65536, "image too large");
        let num_tiles = grid_w * grid_h;
        let n = splats.num_splats;
        let num_pixels = w as u64 * h as u64;
        ensure!(num_pixels < (1u64 << 31), "image too large");

        // --- Pass 1: project, depth sort, intersection offsets. ---
        let n64 = n as u64;
        state.projected.ensure(ctx, n64 * 48)?;
        state.rects.ensure(ctx, n64 * 8)?;
        for b in [
            &mut state.tiles_touched,
            &mut state.depth_keys,
            &mut state.depth_ids,
            &mut state.depth_keys_tmp,
            &mut state.depth_ids_tmp,
        ] {
            b.ensure(ctx, n64 * 4)?;
        }
        state.offsets.ensure(ctx, (n64 + 1) * 4)?;

        let cam_u = cam_uniform(cam, opts, splats);
        let cam_buf = uniform(d, "cam", &cam_u);
        let tile_params = uniform(
            d,
            "tile_params",
            &TileParams {
                n,
                grid_w,
                _pad: [0; 2],
            },
        );

        let mut enc = d.create_command_encoder(&Default::default());
        self.timestamp(&mut enc, 0);
        enc.clear_buffer(&state.status, 0, None);
        self.project.dispatch_linear(
            d,
            &mut enc,
            &[
                (0, &splats.means),
                (1, &splats.rotations),
                (2, &splats.log_scales),
                (3, &splats.opacity_logits),
                (4, &splats.sh),
                (5, state.projected.buffer()),
                (6, state.rects.buffer()),
                (7, state.tiles_touched.buffer()),
                (8, state.depth_keys.buffer()),
                (9, state.depth_ids.buffer()),
                (10, &cam_buf),
            ],
            n.div_ceil(256),
        );
        // Stable sort by depth (ties keep splat-index order, like INRIA's stable sort).
        let in_tmp = self.prims.radix_sort(
            d,
            &mut enc,
            state.depth_keys.buffer(),
            state.depth_ids.buffer(),
            state.depth_keys_tmp.buffer(),
            state.depth_ids_tmp.buffer(),
            n,
            32,
        );
        let sorted_ids = if in_tmp {
            state.depth_ids_tmp.buffer()
        } else {
            state.depth_ids.buffer()
        };
        self.gather_counts.dispatch_linear(
            d,
            &mut enc,
            &[
                (0, sorted_ids),
                (1, state.tiles_touched.buffer()),
                (2, state.offsets.buffer()),
                (9, &tile_params),
            ],
            (n + 1).div_ceil(256),
        );
        self.prims
            .exclusive_scan(d, &mut enc, state.offsets.buffer(), n + 1);
        self.check_offsets.dispatch_linear(
            d,
            &mut enc,
            &[
                (3, state.offsets.buffer()),
                (9, &tile_params),
                (10, &state.status),
            ],
            n.div_ceil(256),
        );
        self.timestamp(&mut enc, 1);
        enc.copy_buffer_to_buffer(state.offsets.buffer(), n64 * 4, &state.count_staging, 0, 4);
        enc.copy_buffer_to_buffer(&state.status, 0, &state.count_staging, 4, 4);
        q.submit(Some(enc.finish()));
        // The one blocking round trip of the forward pass (see the module docs).
        let (num_isects, overflow) = {
            let slice = state.count_staging.slice(..);
            slice.map_async(wgpu::MapMode::Read, |r| r.expect("map failed"));
            let _ = d.poll(wgpu::PollType::Wait);
            let v: Vec<u32> = bytemuck::pod_collect_to_vec(&slice.get_mapped_range());
            state.count_staging.unmap();
            (v[0], v[1] != 0)
        };
        if overflow {
            bail!(
                "the number of (splat, tile) intersections for view '{}' exceeds 2^32-1; \
                 the scene or image is too large for this renderer",
                cam.name
            );
        }

        // --- Pass 2: emit intersections, sort by tile, rasterize. ---
        let ni = num_isects as u64;
        for b in [
            &mut state.isect_tiles,
            &mut state.isect_ids,
            &mut state.isect_tiles_tmp,
            &mut state.isect_ids_tmp,
        ] {
            b.ensure(ctx, ni * 4)?;
        }
        state.ranges.ensure(ctx, num_tiles as u64 * 8)?;
        state.out_rgb.ensure(ctx, num_pixels * 12)?;
        state.out_c.ensure(ctx, num_pixels * 12)?;
        state.out_t.ensure(ctx, num_pixels * 4)?;
        state.out_n.ensure(ctx, num_pixels * 4)?;
        let range_params = uniform(
            d,
            "range_params",
            &TileParams {
                n: num_isects,
                grid_w,
                _pad: [0; 2],
            },
        );
        let raster_params = uniform(
            d,
            "raster_params",
            &RasterParams {
                dims: [w, h, grid_w, grid_h],
                bg: [
                    opts.background[0],
                    opts.background[1],
                    opts.background[2],
                    0.0,
                ],
            },
        );

        let mut enc = d.create_command_encoder(&Default::default());
        self.timestamp(&mut enc, 2);
        enc.clear_buffer(state.ranges.buffer(), 0, None);
        self.emit.dispatch_linear(
            d,
            &mut enc,
            &[
                (0, sorted_ids),
                (1, state.tiles_touched.buffer()),
                (3, state.offsets.buffer()),
                (4, state.rects.buffer()),
                (5, state.isect_tiles.buffer()),
                (6, state.isect_ids.buffer()),
                (9, &tile_params),
            ],
            n.div_ceil(256),
        );
        let tile_bits = 32 - (num_tiles.max(2) - 1).leading_zeros();
        let in_tmp = self.prims.radix_sort(
            d,
            &mut enc,
            state.isect_tiles.buffer(),
            state.isect_ids.buffer(),
            state.isect_tiles_tmp.buffer(),
            state.isect_ids_tmp.buffer(),
            num_isects,
            tile_bits,
        );
        state.sorted_in_tmp = in_tmp;
        let sorted_tiles = if in_tmp {
            state.isect_tiles_tmp.buffer()
        } else {
            state.isect_tiles.buffer()
        };
        self.tile_ranges.dispatch_linear(
            d,
            &mut enc,
            &[
                (7, sorted_tiles),
                (8, state.ranges.buffer()),
                (9, &range_params),
            ],
            num_isects.div_ceil(256),
        );
        self.rasterize.dispatch(
            d,
            &mut enc,
            &[
                (0, state.ranges.buffer()),
                (1, state.sorted_isect_ids()),
                (2, state.projected.buffer()),
                (3, state.out_rgb.buffer()),
                (4, state.out_t.buffer()),
                (5, state.out_n.buffer()),
                (6, &raster_params),
                (7, state.out_c.buffer()),
            ],
            [grid_w, grid_h, 1],
        );
        self.timestamp(&mut enc, 3);
        if let Some(ts) = &self.timestamps {
            enc.resolve_query_set(&ts.set, 0..4, &ts.resolve, 0);
        }
        q.submit(Some(enc.finish()));

        state.valid = true;
        state.width = w;
        state.height = h;
        state.grid_w = grid_w;
        state.grid_h = grid_h;
        state.num_splats = n;
        state.num_intersections = num_isects;
        state.background = opts.background;
        Ok(ForwardInfo {
            width: w,
            height: h,
            num_intersections: num_isects,
        })
    }

    /// GPU time of the last forward pass in ms (timestamp queries), if supported.
    /// Blocks until the GPU is idle.
    fn read_gpu_time(&self, ctx: &GpuContext) -> Option<f64> {
        let ts = self.timestamps.as_ref()?;
        let data = read_back_many(&ctx.device, &ctx.queue, &[(&ts.resolve, 32)]);
        let raw: Vec<u64> = bytemuck::pod_collect_to_vec(&data[0]);
        let ticks = raw[1].wrapping_sub(raw[0]) + raw[3].wrapping_sub(raw[2]);
        Some(ticks as f64 * ts.period_ns * 1e-6)
    }

    /// Read the image of the last forward pass in `state` back to the host.
    pub fn read_output(
        &self,
        ctx: &GpuContext,
        state: &ForwardState,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>)> {
        ensure!(state.valid, "no forward pass in this state");
        let np = state.num_pixels();
        let data = read_back_many(
            &ctx.device,
            &ctx.queue,
            &[
                (state.out_rgb.buffer(), np * 12),
                (state.out_t.buffer(), np * 4),
                (state.out_n.buffer(), np * 4),
            ],
        );
        Ok((
            bytemuck::pod_collect_to_vec(&data[0]),
            bytemuck::pod_collect_to_vec(&data[1]),
            bytemuck::pod_collect_to_vec(&data[2]),
        ))
    }

    /// Render one view and read it back (uses an internal, persistent [`ForwardState`]).
    pub fn render(
        &self,
        ctx: &GpuContext,
        splats: &GpuSplats,
        cam: &Camera,
        opts: &RenderOptions,
    ) -> Result<RenderOutput> {
        let start = Instant::now();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let state = guard.get_or_insert_with(|| ForwardState::new(ctx));
        let info = self.forward(ctx, splats, cam, opts, state)?;
        let (rgb, final_t, n_contrib) = self.read_output(ctx, state)?;
        let gpu_time_ms = self.read_gpu_time(ctx);
        Ok(RenderOutput {
            width: info.width,
            height: info.height,
            rgb,
            final_t,
            n_contrib,
            num_intersections: info.num_intersections,
            gpu_time_ms,
            wall_time_ms: start.elapsed().as_secs_f64() * 1e3,
        })
    }
}
