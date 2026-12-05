# Brush upstream reference

- Repository: https://github.com/ArthurBrussee/brush (Apache-2.0)
- Commit: `d43bd1e6b232c4d85112bdf7ad1c317b3973915e`
  (2026-11-22, "Bump Rust to 1.100, rerun, glam and CI actions (#566)")
- Local reference clone (not committed, gitignored): `third_party/brush-upstream/`
  (`git clone https://github.com/ArthurBrussee/brush third_party/brush-upstream`
  then `git checkout d43bd1e6b232c4d85112bdf7ad1c317b3973915e`)

At this commit Brush's kernels are CubeCL Rust (`#[cube]`) on top of burn (git
`main`, unpinned) and burn-wgpu, which Brush runs on WebGPU/WGSL and explicitly not
on Vulkan on Windows/Linux. potrgs therefore ports the kernels it needs to
hand-written WGSL driven by plain wgpu (decision D-BRUSH in `docs/decisions.md`).
Nothing is copied verbatim; every file below is a modified port.

| potrgs file | derived from (upstream) | main changes |
|---|---|---|
| `crates/potr-render/src/shaders/project.wgsl` | `crates/brush-render/src/kernels/project_forward.rs`, `project_visible.rs`, `helpers.rs`, `sh.rs`, `camera_model/pinhole.rs` | INRIA culling/radius/tile rectangle/SH/J-clamp (see below); no Mip-Splatting, min-scale floor or non-pinhole models; no visible-splat compaction |
| `crates/potr-render/src/shaders/tiles.wgsl` | `kernels/map_gaussians.rs`, `get_tile_offset.rs` | INRIA rectangle emission; tile ranges by neighbour comparison |
| `crates/potr-render/src/shaders/rasterize.wgsl` | `kernels/rasterize.rs` | INRIA compositing constants and order; row-major pixels; outputs final T, n_contrib and colour without background; f32 RGB output |
| `crates/potr-render/src/shaders/sort.wgsl`, `primitives.rs` | `crates/brush-sort/src/kernels.rs`, `lib.rs` | 4-bit LSD radix sort reorganised (contiguous keys per thread, packed 16-bit rank counters) |
| `crates/potr-render/src/shaders/scan.wgsl`, `primitives.rs` | `crates/brush-scan/src/kernels.rs`, `lib.rs` | simple block scan + recursive block sums |
| `crates/potr-render/src/renderer.rs` | `crates/brush-render/src/render.rs` | host orchestration in plain wgpu; two-stage depth-then-tile sort; persistent `ForwardState`; u32 intersection-count overflow check |
| `crates/potr-render/src/shaders/removal.wgsl` | tile/batch structure of `kernels/rasterize.rs` and `bwd/kernels/rasterize_backwards.rs` (back-to-front batch iteration) | new POTR removal-cost / importance pass with 64-bit fixed-point atomics; no Brush numerics |

## Brush behaviours replaced by INRIA behaviour (D-RAST / D-BRUSH)

1. Alpha clamp `min(0.999, ...)` -> `min(0.99, ...)`.
2. Early stop `next_T <= 1e-4` -> INRIA's `test_T = T (1 - alpha) < 1e-4`, checked
   before accumulating (Brush had the same ordering, only the comparison differed).
3. Tile coverage: Brush's opacity-aware ellipse extent (`ln(255 o)`) and exact per-row
   tile spans -> INRIA's `radius = ceil(3 sqrt(lambda_max))` (lambda clamp 0.1) and
   `getRect` rectangle (truncating division). This changes the image: INRIA drops
   contributions outside the 3-sigma rectangle and Brush includes them.
4. Near culling `z < 0.01` -> INRIA `z <= 0.2`; Brush's on-screen test, opacity <
   1/255 cull, NaN guards and `det <= 0` test -> INRIA's `det == 0` and
   zero-area-rectangle tests only.
5. Jacobian clamp: Brush's per-side limits `(1.15 W - cx) / fx` and
   `(-0.15 W - cx) / fx` -> INRIA's symmetric `±1.3 tan(fov/2)` (identical for a
   centred principal point).
6. Mip-Splatting compensation and the min-scale (3D filter) floor removed; the 2D
   dilation is always +0.3.
7. SH: Sloan-form constants -> INRIA's `SH_C0..SH_C3` expressions and order; colour
   clamped with `max(c + 0.5, 0)` only (Brush also clamps to ±100 and scrubs NaN).
8. Depth order: Brush compacts visible splats with an atomic counter (tie order
   non-deterministic) -> stable depth sort over all splats by index, reproducing
   INRIA's stable 64-bit-key sort including ties.
9. Pixel sampling: INRIA samples pixel i at x = i with centre `fx x/z + cx - 0.5`;
   equivalent to Brush's `+0.5` convention, implemented in INRIA's form.
