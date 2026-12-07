# Decisions log

Each entry records a choice the paper does not pin down (or a project-level choice),
the reasoning, and the config knob that controls it. "Paper" quotes refer to arXiv
2601.14821v1. If the official IDLabMedia/POTR code is published, replace the
interpretations with its exact behaviour and note it here.

Status: **adopted** = current default; **tune** = default to be calibrated against the
paper's figures and tables; **open** = not yet decided.

---

## Project level

**D-STACK** (adopted). Rust + wgpu on the Vulkan backend, rasterizer forked from Brush.
gsplat is CUDA-only. spirula-studio is GPL-3.0 and its trainer and renderer differ
from INRIA 3DGS, so it is used only to produce input models.

**D-SCOPE** (adopted). Phase 1 reproduces POTR and POTR-FT faithfully. No
optimisations that change results until the Table I numbers are matched.

**D-SUBAGENT** (adopted). Implementation is subagent-driven: one implementer per task
from a written brief, followed by an independent reviewer subagent.

**D-BRUSH** (adopted). The rasterizer is a WGSL port of Brush's render pipeline,
vendored into `potr-render` (option a), not a git dependency on Brush crates. Upstream
commit `d43bd1e6b232c4d85112bdf7ad1c317b3973915e` (2026-11-22), recorded with the
file-by-file mapping in `third_party/BRUSH_UPSTREAM.md`; attribution in `NOTICE`.
Reasons: at that commit Brush's kernels are CubeCL `#[cube]` Rust compiled through
burn (unpinned git `main`) and burn-wgpu, which Brush runs on WebGPU and deliberately
not on Vulkan on Windows/Linux; burn `main` also needs a newer compiler than ours.
Adding the per-pixel removal-cost replay pass with per-splat 64-bit atomics
(milestone 2) and a backward pass (milestone 6) is much simpler in plain WGSL + wgpu
than inside burn's fusion/autodiff machinery. Kept from Brush: the pipeline
structure (project -> depth sort -> tile binning -> tile sort -> one 16x16 workgroup
per tile with cooperative 256-splat batch loads), the count/scan/scatter radix sort
and the block scan. Brush's backward kernels (`bwd/kernels/*.rs`) are the template
for the future backward pass; they do not come for free with this choice. Every Brush
behaviour that differs from INRIA was switched to INRIA (full list in
`third_party/BRUSH_UPSTREAM.md`): alpha clamp 0.999 -> 0.99; stop test `<= 1e-4`
-> INRIA `test_T < 1e-4` before accumulating; opacity-aware ellipse tile bounds ->
INRIA 3-sigma radius and `getRect` rectangle (D-TILE); near plane 0.01 -> 0.2 with
no other culling; asymmetric Jacobian clamp -> INRIA ±1.3·tan(fov/2); Mip-Splatting
compensation and min-scale floor removed; Sloan-form SH -> INRIA constants and
order, no ±100 clamp; atomic visible-splat compaction (non-deterministic tie order)
-> stable depth sort over all splats (D-SORT).

**D-WGPU** (adopted). wgpu 26 (`vulkan` + `wgsl` features only), the newest release
whose MSRV (1.84) fits the installed MSVC toolchain (1.85); workspace
`rust-version = 1.85` with the MSRV-aware resolver. Adapter limits are requested in
full (the default 128 MiB storage-binding limit is too small for real scenes).
Optional features requested when present, never required: SHADER_INT64,
SHADER_INT64_ATOMIC_MIN_MAX, SHADER_INT64_ATOMIC_ALL_OPS, SHADER_FLOAT32_ATOMIC,
SUBGROUP, SUBGROUP_BARRIER, TIMESTAMP_QUERY(_INSIDE_ENCODERS/_PASSES). On the RX 6600
(AMD driver 26.11.2) all are present except SHADER_FLOAT32_ATOMIC, so D-ATOM can use
64-bit integer atomics.

**D-TOOLCHAIN** (adopted). The development machine has no Visual Studio / Windows SDK,
so the MSVC target cannot link. Builds use the self-contained
`stable-x86_64-pc-windows-gnullvm` toolchain with `rust-lld` and the MinGW CRT shipped
by rustup (`.cargo/config.toml`, scoped to that target; no external C toolchain).
On this machine a rustup directory override selects that toolchain, so plain
`cargo test` / `cargo run` work (`rustup override unset` reverts; elsewhere use
`cargo +stable-x86_64-pc-windows-gnullvm ...`). MSVC (with VS installed) and Linux
builds are unaffected. Behaviour is identical; only the linker differs.

## Rendering

**D-RAST** (adopted). Match the INRIA reference rasterizer exactly: +0.3 screen-space
dilation, α = min(0.99, o·G), skip α < 1/255, stop when T < 1e-4, 16×16 tiles,
colour = max(SH+0.5, 0), black background unless the dataset uses white. Any Brush
behaviour that differs (for example antialiasing or mip filtering, or different
thresholds) is switched to INRIA behaviour.

**D-DIR** (adopted). The view direction d for SH is (µ − camera centre), normalised,
as in INRIA ("direction d extending from the camera to the splat center").

**D-TILE** (adopted). Tile coverage is INRIA's: radius = ceil(3·sqrt(λ_max)) with
λ = mid ± sqrt(max(0.1, mid² − det)) of the dilated 2D covariance, rectangle
`getRect` with C truncation, clamped to the grid; every pixel of a covered tile
evaluates the splat. Brush's tighter opacity-aware bounds are not used because they
change the image: INRIA drops contributions (alpha ≥ 1/255) that fall outside the
3-sigma rectangle, Brush keeps them. The renderer also returns per-pixel final T and
INRIA's `n_contrib`.

**D-SORT** (adopted). INRIA sorts (tile << 32 | depth bits) with a stable radix sort
over splats emitted in index order. Without 64-bit keys we sort twice, both stably:
all splats by f32 depth bits (culled splats last), then the intersections, emitted
in that depth order, by tile id. This gives exactly INRIA's order, ties included.

**D-INTR** (adopted). Camera model = INRIA's: FoV from the COLMAP (or cameras.json)
focal length and size, rendered at the image's (possibly downscaled) size with
fx = W / (2·tan(FoVx/2)) and the principal point at the image centre; COLMAP's
cx, cy are ignored, as INRIA does. Pixel i is sampled at x = i with splat centre
fx·x/z + cx − 0.5 (equivalent to sampling at i + 0.5). Only PINHOLE and
SIMPLE_PINHOLE are accepted (other COLMAP models only with all-zero distortion).

**D-REF** (adopted). The CPU reference rasterizer (`potr_render::reference`, f64)
applies the same rules. f32-vs-f64 near-ties (alpha within 2e-5 relative of 1/255,
test_T within 2e-5 relative of 1e-4, tile-rectangle edges within float noise of a
rounding boundary, neighbours in depth order within 2 f32 ulp) are flagged per pixel
and excluded from GPU-vs-CPU comparisons; all other pixels must agree to < 1e-3
(observed ≤ 1e-6).

**D-NAN** (adopted). Degenerate inputs. Quaternions are normalised like torch
`F.normalize` (q / max(|q|, 1e-12)): a zero quaternion stays zero, which INRIA's
quaternion-to-matrix formula turns into the identity rotation (so the covariance is
S², not degenerate). A splat whose quaternion, projected position, 2D covariance,
conic, radius, opacity or SH colour is not finite (NaN/inf, e.g. exp(scale)
overflowing f32 at log-scale > 88.7) is culled. INRIA culls such splats only
implicitly (CUDA converts NaN to 0 in `getRect`, giving an empty rectangle) and would
render a NaN SH colour as NaN; we cull explicitly and deterministically. Finiteness is
tested on the f32 bit pattern because WGSL compilers may assume floats are finite, and
the SH colour is tested before `max(c + 0.5, 0)` because the GPU `max` maps NaN to 0.
The f64 CPU reference applies the same rules (it treats values that overflow f32 as
non-finite). Inputs without such values render bit-identically to milestone 1.

**D-ISECT** (adopted). The (splat, tile) intersection count is a u32 prefix sum. The
scan is exact modulo 2^32, so overflow is detected exactly by checking that the prefix
sums never decrease (`check_offsets` kernel); the render then fails with an error.
Every storage buffer is checked against the device's buffer and storage-binding limits
(2^31 − 1 bytes on the RX 6600) before it is allocated, so oversize scenes give an
error instead of a wgpu validation panic.

**D-FWDSTATE** (adopted). The forward pass keeps its intermediates on the GPU in a
`ForwardState` (projected splats, tile-sorted intersection ids, tile ranges, colour
with and without background, final T, n_contrib) with persistent buffers that grow
by 25 % when needed and never shrink. Consumers: the removal/importance pass, later
the backward pass. One blocking host round trip per view remains: the intersection
count (and the overflow flag) is read back after the prefix sum to size the
intersection buffers; avoiding it would need worst-case (#splats × #tiles)
allocations. The small per-dispatch uniforms, bind groups and sort/scan scratch are
still created per call. Output is bit-identical to milestone 1 (FNV-1a checksum of all
test-view renders printed by `potr eval`: Truck `069f6503d2ae57d1`, Train
`79f54b6e59999374`, unchanged).

## Removal cost

**D-ATOM** (adopted). Per camera, per splat, the GPU accumulates Σ_x ΔSE (3 channels)
and Σ_x T α as 64-bit two's-complement fixed point: each per-pixel value v is added as
round(v · 2^S). The host converts to f64, applies 1/(3P) resp. 1/P per camera, sums
over cameras in f64 and divides by N (eqs. 7, 11).
- Scale: ΔSE per pixel is ≤ 9 when colours, background and c_t lie in [0, 1]
  (|PD| ≤ 1, |c − c_t| ≤ 1: PD² + 2|PD||c − c_t| ≤ 3 per channel). With a margin of
  12, S_ΔSE = min(40, ⌊log2(2^63 / (12 P))⌋) cannot overflow: 40 for P ≤ 699k
  (T&T/DB 979×546), 39 for 1297×840, 37 at 4 Mpx. Importance: T α ≤ 1,
  S_I = min(40, ⌊log2(2^63 / P)⌋). Resolution 2^-40 ≈ 9e-13 per pixel value, many
  orders below what matters at ΔMSE_MAX = 10^-9.8 (a splat seen in 1 of 200 views at
  P = 5e5 crosses it at Σ_x ΔSE ≈ 0.05).
- Safety: SH colours are not clamped above 1, so the bound can in principle be
  exceeded. The shader flags signed overflow of every atomic add (from the returned
  old value; conservative under concurrency, never misses a final overflow) and
  per-pixel values beyond 2^62 or non-finite; the host then recomputes that camera
  with a 2^-12 smaller scale (up to 3 times, then an error). Never silently wrong.
- Atomics: native `atomicAdd` on `atomic<i64>` when the device has
  SHADER_INT64 + SHADER_INT64_ATOMIC_ALL_OPS (RX 6600: yes); otherwise an exact
  two-u32 emulation (atomicAdd on the low word, carry detected from the returned old
  value, atomicAdd of high + carry), which needs no 64-bit shader support at all.
  Both give bit-identical sums (integer addition is associative; tested). The f32
  value is split exactly into (lo, hi) words in f32 arithmetic; on RDNA2 building the
  i64 from that split is much faster than `i64(f32)` (removal kernel 12 ms vs 17 ms
  per Truck view). naga 26 + the AMD driver sign-extend `i64(u32)` for values
  ≥ 2^31, so the low word is widened in 16-bit halves (caught by the native-vs-u32
  identity test and Σ_k I_k(s) = coverage).
- Contention: optional subgroup pre-aggregation (default on when SUBGROUP exists).
  All pixels of a tile visit the same splat in the same loop iteration, so the
  subgroup's values are summed in f32 (≤ 64 lanes) and one lane does the atomic add.
  On Truck it changes ΔMSE by 5e-9 relative (median; ≤ 2e-6 above 1e-12) and is ~1 ms
  faster per view; `--no-subgroup` disables it. Knobs: `RemovalOptions::{
  subgroup_aggregation, force_u32_atomics}`. These figures are for c_t = c (cross term
  0). With a nonzero cross term 2·PD·(c − c_t) (pruning iterations ≥ 2), ΔSE sums
  positive and negative per-pixel values, and the milestone-2 review measured per-camera
  differences up to 5e-5 relative (subgroup vs not) for splats above 1e-6 of the
  maximum, from cancellation in the f32 subgroup partial sums.
- Uniform control flow (milestone 3): WGSL requires subgroup operations in uniform
  control flow and does not treat the result of `subgroupAny` as uniform, so the
  aggregation no longer returns early when no lane contributes; `subgroupAny`,
  `subgroupAdd` and `subgroupBroadcastFirst` are executed by every lane and only the
  atomic add is conditional. Results are byte-identical to the milestone-2 shader
  (Truck `removal-cost --out` output compared with `cmp`), but the removal kernel is
  slower on the RX 6600: 16.8 ms instead of 12.0 ms per Truck view (plain atomics,
  `--no-subgroup`: 12.9 ms). Making the plain path the default would change results
  in the last bits (above); left as is pending a decision.

**D-PK** (adopted; revised in milestone 2). The removal cost is the exact colour
change c̃_k(x) − c(x) of the rendered pixel, background included. With
c = P_K + T_K·bg and T_K growing by 1/(1−α) when splat k is removed,
c̃ − c = P_i − P_{i+1}/(1−α) + α/(1−α)·P_K + bg·T_K·(1/(1−α) − 1)
     = P_i − P_{i+1}/(1−α) + α/(1−α)·c(x),
i.e. eq. 9 with P_K replaced by the full pixel colour c(x) (for a black background
they coincide). Equivalently PD = α·T_i·(B_{i+1} − c_k), where B_{i+1} is the
normalised colour seen behind splat i (background included). The earlier entry
("bg does not enter PD") was not exact for non-black backgrounds; the brute-force
tests use white and coloured backgrounds.

**D-PDNUM** (adopted). How PD is evaluated in f32. Default `Suffix`: a back-to-front
replay of each pixel's contributors (list positions < n_contrib, same alpha / skip
rules as the forward pass), B by back-to-front compositing from bg, T_i = T_{i+1} /
(1 − α) from the final T, PD = α T_i (B − c_k): no cancellation. Option
`PaperForward` (`--form paper`): eq. 9's middle line literally, front to back with
the forward pass's partial colours, which loses ~|c|·eps/(1−α) absolute per pixel. On
the synthetic tests both match brute force to < 5e-5 relative for splats above 1e-4
of the largest; below that, Suffix still matches to < 1e-3 for every splat, while
PaperForward fails for splats below ~1e-6 of the largest. On Truck the two differ by
4e-7 (median) / 5e-4 (max) relative and select the same below-threshold set (with
c_t = c). With a nonzero cross term (pruning iterations ≥ 2) the milestone-2 review
measured per-camera differences up to 1e-2 relative (Suffix vs PaperForward) for
splats above 1e-6 of the maximum, from cancellation between PD² and 2·PD·(c − c_t). The
removal shader recomputes alpha with the same expression as the rasterizer; a
compiler contracting it differently could flip a decision exactly at 1/255 (not
observed: Σ_k I_k(s) equals the mean coverage 1 − T to ~1e-7).

**D-ETERM** (adopted). Early termination. Removing splat k raises the transmittance of
later splats; at pixels where INRIA's `test_T < 1e-4` stop fired, the true re-render
then composites further splats (and the stop can move), which the paper's closed form
ignores. We implement the closed form exactly as the paper does. Measured against
brute force (CPU f64, drop k and re-composite with all rules): at pixels without a
stop the closed form is exact (max rel 2e-10, f64); including stopped pixels, in a
scene with 4 % stopped pixels 148/200 splats change by up to 0.9 % relative (white
bg), and in a dense scene with 17 % stopped pixels 139/1200 splats change by up to
3.4 % relative (2.7e-3 of the largest |ΔSE|). The GPU is validated against brute force
with stopped pixels masked out (per-pixel weights), and against the CPU closed form on
all pixels. On real data (milestone-2 review, Truck): 62-67 % of the pixels hit the
T < 1e-4 stop; for pixels where removing the splat moves the stop point, the closed
form errs by 0.3-3 % relative per splat (up to 13 % for one mid-range splat with a
white background); splats that only trigger the stop (the splat at which
test_T < 1e-4 fires is not composited, so it is no contributor) get exactly 0 while
the true per-camera change of removing them is ~1e-10 to 1e-7. Note that the CPU brute-force
reference (`reference.rs`, `reference_removal`) only loops over contributors, so it
does not exercise splats beyond the stop either.

**D-ETA** (adopted). c_t is the colour rendered by the encoder's own input model at
the start of encoding, with the same rasterizer (paper footnote 1). Ground truth is
not used. Storage: f32 RGB (with background) per training view on the CPU, uploaded
per view (Truck: 219 × 979×546×12 B ≈ 1.4 GB; 13 MB per 1297×840 view), not f16/8-bit.
While c_t is the render of the current model (first pruning iteration) the removal
pass is run with `TargetSource::Current` (c_t = c, cross term 0), which is
bit-identical to passing the renders (tested) and needs no memory.

**D-SPARSEI** (adopted). The per-camera I_k(s) needed by SH compaction are returned
(on request) as one sorted (splat index, I_k(s) as f32) list per camera, containing
exactly the splats with I_k(s) > 0. The compaction is done on the CPU from the dense
per-camera accumulator readback (which is needed anyway for ΔSE), not with a GPU
compaction. Memory ≈ 8 bytes × visible splats per view.

**D-CAMS** (adopted). The removal cost and importance use the training cameras only
(test views excluded), at the evaluation resolution.

**D-RENDERJSON** (adopted). `potr render` with a `cameras.json` and no `--images`
renders at the size stored in cameras.json (the full COLMAP size), not INRIA's
training/eval resolution; it logs a warning.

## Pruning

**D-A** (tune). a = 10 in m(x), taken from Fig. 4. Knob: `prune.a`.

**D-CAND** (adopted). Only splats with ΔMSE_k < ΔMSE_MAX are candidates for S in an
iteration. If the candidates' total importance is less than B_prune, all of them are
removed.

**D-BUDGET** (adopted). B_prune uses eq. 14 with "#remaining iterations" counting the
current iteration (48, 47, …, 1). The final iteration therefore removes every
remaining candidate.

**D-ORDER-SH** (tune). SH compaction runs after all pruning iterations (Fig. 2 order).
The paper mentions running it after half of the iterations as an option. Knob:
`compact_after_iteration` (default = 48).

**D-M** (adopted). m(x) of eq. 15 is used literally. It is not monotone: for x < 0,
(√(1 − 2ax) − 1)/a is positive and grows like √|x| (Fig. 4 shows m(−1) ≈ 0.36 and
m(1) = 1 for a = 10). Sorting ascending by m therefore takes splats with small |ΔMSE|
first and penalises negative ΔMSE less than positive ΔMSE of the same magnitude
(a → 0 gives |x|).

**D-SEL** (adopted). Construction of S (eq. 13): candidates are visited in ascending
m(ΔMSE_k/ΔMSE_MAX), ties by index; each visited splat is added to S and the loop stops
as soon as Σ_S I_k ≥ B_prune, so the splat that reaches the budget is included ("until
the budget is reached"). If Σ_C I_k ≤ B_prune, all candidates are removed: this is the
last iteration (B = Σ_C I_k, D-BUDGET) and the degenerate case B = 0 where every
candidate has I_k = 0 (the literal "until Σ ≥ 0" would remove nothing). An empty C
removes nothing. Ties: the current indices are ordered like the original indices
(`GpuSplats::retain` keeps the order), so ties are broken by original index;
selection is deterministic (tested), and so is the whole controller because the
removal pass is (fixed-point integer accumulation, fixed-order reductions).

**D-ZEROI** (adopted). Never-visible splats (I_k = 0 in every training view) have
ΔMSE_k = 0 exactly, hence m = 0. In iteration 1, c_t = c, so every ΔMSE_k ≥ 0
(ΔSE = PD²) and 0 is the minimum of m: they come first in the order, add nothing to
Σ_S I, and are all added before the budget can be reached (B > 0 whenever any visible
splat is a candidate). So the paper's rule removes them all in the first iteration,
for free, as intended (tested). Later iterations create no new zero-importance splats:
removing splats only raises the transmittance of the others.

**D-EARLYSTOP** (adopted). If an iteration has no candidates the model is unchanged, so
every later iteration would recompute the same ΔMSE_k and select nothing; the
controller stops there (`PruneResult::stopped_early`). Results are identical to
running all iterations.

**D-RETAIN** (adopted). Removal happens on the GPU (`GpuSplats::retain(mask)`): the
kept indices (4 bytes per kept splat) are uploaded and a gather kernel copies the
parameter rows bit for bit into new buffers, preserving order; `original_index()`
maps current to original indices, and the output PLY is the CPU model filtered by that
map (`Splats::select`). The retained model renders bit-identically to an upload of the
CPU-filtered model (tested).

**D-MSEMEAS** (adopted). Per-iteration statistics include the eq. 12 prediction
Σ_{k∈S} ΔMSE_k and the measured change of the MSE vs c_t over the training views,
normalised like ΔMSE ((1/N) Σ_s (1/3P) Σ_x Σ_ch (c − c_t)²). The MSE is computed on the
GPU from the forward pass that the next iteration's removal pass runs anyway (f32
partial sums per 256 pixels, summed in f64 on the host); after the last iteration one
extra forward-only pass measures it.

**D-SWEEP** (adopted). Fig. 8 / Fig. 12 curves come from separate pruning runs from the
original model, one per ΔMSE_MAX (and per iteration count for Fig. 12), not from
snapshots of one run. `potr prune-sweep` reports per run: % splats removed, test PSNR
and SSIM vs ground truth when images exist (8-bit quantized renders, as `potr eval`),
test PSNR vs the original model's renders (float, clamped; usable without images),
training-view MSE vs c_t, and the pruning time. c_t and the baseline test renders are
computed once and shared by all runs.

**D-NOIMG** (adopted). Datasets whose images are not available (here Mip-NeRF 360:
only the pretrained models with `cameras.json` are present) are pruned with the
cameras of `cameras.json` (all views; split by name with llffhold 8 as usual) at the
size INRIA would have trained at: the size of the files in the cfg_args `images`
folder, derived from the full-resolution size in cameras.json as round(W/N) with halves
rounded up for `images_N` (the Mip-NeRF 360 release's downscaled folders: garden
5187x3361 → 1297x840, bicycle 4946x3286 → 1237x822), then INRIA's `-r` rule (these
models use `-r 1`). No ground-truth metrics are available then; quality is reported as
PSNR vs the original model's renders on the test views.

## SH energy compaction

**D-W** (tune, important). Weight normalisation for the importance weighting. Taken
literally, eqs. 20–21 multiply the rows of Y and C by I_k(s). Those values are
fractions of the image (often 1e-6 or smaller), which would make the data term
negligible next to λ ≈ 0.3 and zero out every AC coefficient, contradicting Fig. 9.
So the weights must be normalised somehow. Default: divide by max_s I_k(s) per splat.
Alternatives (`sum`, `mean`, `none`, √I) are available as knobs. Calibrate against
Fig. 9 (Truck: PSNR vs log10 λ, sparsity at λ = 10^1.1, α = 0.9) and the Table III
steps. Knob: `compact.weight_norm`.

**D-VIS** (adopted). The rows of Y are the cameras where I_k(s) > 0. A splat seen by
no camera keeps DC only (and would normally have been pruned).

**D-YCOCG** (adopted). YCoCg is applied linearly to the coefficients:
Y = R/4 + G/2 + B/4, Co = R/2 − B/2, Cg = −R/4 + G/2 − B/4 (non-reversible,
floating point). The stored coefficients are in YCoCg, and the decoder converts them
back to RGB. The +0.5 offset is applied only after evaluation. Knob: `compact.color`.

**D-PAR** (adopted). Parallel-column removal is computed on the weighted Y, in
column order 1..16. A column i is zeroed if |cos(col_i, col_j)| > α for some kept
column j < i (the DC column included). Zero-norm columns are zeroed. The decision is
shared across the three channels, because Y and the weights do not depend on the
channel.

**D-2PASS** (adopted). "Almost zero" means the coefficient would quantize to 0:
|L'_i| < 0.5/SF_SH. Pass 2 re-solves with those columns removed. Knob:
`compact.zero_eps`.

**D-CPU** (adopted). Compaction runs on the CPU (rayon) in f64 with a 16×16
Cholesky solve, as in the paper's CPU implementation.

## Codec

**D-QDOMAIN** (tune). The domains attributes are quantized in:

- **scale**: log (as stored in the PLY). With SF 2001, a linear domain would destroy
  small splats.
- **opacity**: after the sigmoid, in [0,1]. With SF 101 and the +0.25 dequantization
  shift, only the activated domain makes sense.
- **rotation**: the normalised quaternion, with its sign flipped so w ≥ 0. Only x, y
  and z are stored, and w = √(1 − x² − y² − z²).
- **SH (DC and AC)**: raw coefficients in YCoCg.

Knob per attribute.

**D-DCDIFF** (adopted). The quantized DC values are delta-coded per channel against
the previous splat in octree order.

**D-INTW** (tune). Every quantized component plane is serialized as a
little-endian, planar, fixed-width signed integer. The width is the smallest of
i8, i16 or i32 that fits the plane, and it is recorded in the header. Calibrate
against Table IV's bytes per property.

**D-OCT** (adopted).

- The root is the axis-aligned cube enclosing all positions.
- A leaf is split while it contains more than one splat or fails eq. 23, measured
  against the leaf centre.
- There is a hard maximum depth of 21. At that depth, a leaf may hold several
  splats; their count is written as a varint into a separate stream.
- Every visited node emits one occupancy byte, and 0x00 marks a leaf.
- The children are traversed depth-first in octant order (bit i = octant i,
  x-fastest).

**D-ZSTD** (adopted). A small uncompressed header (magic, version, counts, SFs,
octree bounds, integer widths) is followed by a single zstd frame at level 22 over
all property streams, in the order: octree, opacity, scale, rotation, DC, AC.

## Fine-tuning

**D-FT** (adopted). The routine continues INRIA training from iteration 30k for 500
iterations per cycle (R_FT = 2):

- **Loss**: 0.8·L1 + 0.2·(1 − SSIM).
- **Adam**: ε = 1e-15. Learning rates: position 1.6e-6 × scene extent (the final
  decayed value), f_dc 2.5e-3, f_rest 2.5e-3/20, opacity 0.05 (INRIA's original
  release, used for the pretrained models; knob), scaling 5e-3, rotation 1e-3.
- No densification, no opacity reset, fresh optimizer state, random training-view
  order.

## Evaluation

**D-EVAL** (adopted). The datasets and splits are as in SPEC.md. PSNR is computed on
[0,1] images clipped like INRIA's metrics script; SSIM uses an 11×11 Gaussian with
σ = 1.5. LPIPS comes later, in milestone 7, using VGG as in INRIA's metrics.

**D-RES** (adopted). Image resolution follows INRIA `loadCam`: `-r 1|2|4|8` divides
the image-file size (Python `round`, half to even); `-r N` (other) targets width N;
the default `-1` keeps the file size unless it is wider than 1600 px, in which case
it is scaled to 1600 px wide (`int(w / (w/1600))`, `int(h / (w/1600))`). The FoV is
unchanged (D-INTR). The resolution, `images` folder and `white_background` default
to the model's `cfg_args` when present; command-line flags override. Note that the
`tandt_db` images are already ~979x546 (COLMAP size 1957x1091), so T&T/DB render at
the file size.

**D-SPLIT** (adopted). Views are sorted by INRIA image name (file name up to the first
'.', Python string order); index % 8 == 0 is a test view (`llffhold = 8`). The split
is taken from the dataset's COLMAP model, not from `cameras.json`.

**D-RESIZE** (adopted). When an image must be resized (an `images` folder whose size
differs from the render size), the 8-bit image is resampled with the `image` crate's
Catmull-Rom filter (bicubic, a = −0.5, support widened when downsampling), the
closest match to PIL's default bicubic `resize` that INRIA uses. Not bit-exact with
PIL; irrelevant for the standard datasets, which are evaluated at the file size.
Alpha channels multiply the colour (INRIA `gt_alpha_mask`), i.e. RGBA ground truths
are premultiplied (composited on black), as INRIA does.

**D-JPEG** (adopted). Ground-truth JPEGs are decoded with the `image` crate
(zune-jpeg), which is not bit-exact with PIL/libjpeg (different IDCT and chroma
upsampling). On T&T this changes the mean PSNR by about +0.003 dB versus INRIA's
numbers; accepted.

**D-EVALQ** (adopted). INRIA's metrics script reads the 8-bit PNGs written by
`render.py` (torchvision `save_image`: x·255 + 0.5, clamped, truncated), so
`potr eval` quantizes renders the same way before PSNR/SSIM (ground truths are 8-bit
already). `--no-quantize` evaluates the float render clamped to [0,1]. PSNR and SSIM
are computed per image and averaged over test views; SSIM uses zero padding like
`F.conv2d(padding = 5)`.

