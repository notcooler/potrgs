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
Update 2026-12-10: since milestone 5 (zstd) the self-contained setup no longer builds
on Windows: `zstd-sys` compiles C and needs clang, and `potr-gui` needs import libraries
(opengl32, gdi32, ...) that rustup's MinGW set lacks. The gnullvm target now links with
llvm-mingw's `x86_64-w64-mingw32-clang` (its `bin/` on PATH), which provides both.
Checked: Truck eval with this build gives 24.989 / 0.8750, checksum `069f6503d2ae57d1`
(RX 6600), identical to before.

**D-GUI** (adopted, 2026-12-10). `potr-gui` (crate `crates/potr-gui`) is an egui
desktop front end built with eframe 0.32 (the newest eframe with MSRV <= 1.85) on the
**glow** (OpenGL) backend, not eframe's wgpu backend, so the workspace keeps a single
wgpu (26, Vulkan only) with unchanged features. The GUI runs the `potr` CLI as a
subprocess (found next to the GUI executable, else on `PATH`) and only builds command
lines (`encode` / `finetune-encode`, `decode`, `eval`), streams the output and parses
the printed summary lines. No compression, rendering or metric code is linked into the
GUI, so it cannot change results, and the CLI stays the single source of truth for every
option and number. Preview renders come from `potr eval --save-renders <dir> --per-view
<csv>` (plus the extra arguments eval accepts, e.g. `--frame`) into
`<temp>/potr-gui/preview/<kind>-<time>/` (`renders/`, `gt/`); older preview folders are
deleted when a new preview starts.
LPIPS is offered only when the CLI's default weights file
(`data/weights/lpips_vgg.bin`) is found; it is passed as an absolute `--lpips-weights`.
File dialogs use `rfd` with the XDG portal on Linux (no GTK build dependency).

**D-ADAPTER** (adopted, 2026-12-07). `GpuContext::new` refuses a CPU Vulkan adapter
(llvmpipe/lavapipe) unless `POTR_ALLOW_CPU_ADAPTER` is set. On the cloud box an
automatic NVIDIA userspace upgrade (kernel module 580.95 vs libraries 580.196) made
the NVIDIA ICD fail, and wgpu silently picked llvmpipe: runs were slow or failed on the
128 MiB binding limit, and timings were meaningless. GPU tests skip (as when no adapter
exists) instead of running on the CPU. Results are unaffected.
CI (2026-12-24, `.github/workflows/build.yml`) sets the variable on purpose: hosted runners
have no GPU, so the GPU tests run on llvmpipe there. That checks correctness against the
tests' tolerances, not parity checksums or timings.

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

**D-W** (adopted, calibrated on Truck, milestone 4). Weight normalisation for the
importance weighting. Taken literally, eqs. 20–21 multiply the rows of Y and C by
I_k(s), the fraction of the image (often 1e-6 or less), which would zero out every AC
coefficient at any λ on Fig. 9's axis. The row multiplier is r_s = (I_k(s)/norm)^p
(p: D-WPOW). Options (`compact::WeightNorm`, `--weight-norm`): `none` (raw I), `pixels`
(I·P_s = Σ_x Tα, the importance in pixel units, i.e. eq. 6 without the 1/P),
`max` / `sum` / `mean` (per splat, max_s I = 1 / Σ_s I = 1 / mean_s I = 1).
**Default: `pixels`.** Evidence (made with the first D-PAR reading `default`; the
normalisation ranking does not depend on it; `docs/results/m4/fig9_truck_norms.csv` and `.png`,
`fig9_truck_pixels.png`; Truck pruned at q = 0.5, 945,638 splats, all attributes but
positions quantized, test PSNR vs GT):

| | sparsity | PSNR | paper (Fig. 9) |
|---|---|---|---|
| no compaction | 0.494 | 24.950 | ≈ 24.92 |
| DC only, λ = +∞ | 1 | 23.411 | ≈ 23.5 |
| DC only, naive | 1 | 22.954 | ≈ 23, below λ = +∞ |
| pixels, λ = 10^-2, α = 1 | 0.702 | 24.953 | ≈ 24.97 (peak) |
| pixels, λ = 10^1.1, α = 0.9 | 0.952 (10.6× fewer non-zero: 21,533,922 → 2,024,637) | 24.772 | 10× fewer, 24.82 |
| mean, λ = 10^1.1, α = 0.9 | 0.942 (8.6×) | 24.553 | |
| max, λ = 10^1.1, α = 0.9 | 0.992 | 23.515 | |
| pixels, Table II (λ = 10^-0.5, α = 0.818) | 0.919 (6.2×) | 24.819 | |
| max, Table II | 0.943 | 24.347 | |

`pixels` is the only option that puts the curves where Fig. 9 has them: the PSNR falls
gradually over the whole axis 10^-2..10^5 (`max` reaches DC-only by 10^2.5, `mean` by
10^3.5), the 10-fold reduction lands at 10^1.1 with α = 0.9 at −0.18 dB from the
minimal-λ peak (paper −0.15), the mean |x̂| of non-zero AC stays roughly constant (1.4–2
for α = 1, 1.8–4.4 for α = 0.9; paper "relatively constant", axis 0–6), and the
Table II point costs a modest 0.13 dB (0.029 dB with the revised D-PAR reading). `max` costs 0.6 dB at Table II. Not
reproduced: the paper's +0.05 dB rise at minimal regularisation (we get +0.003).
Caveat: eq. 6 defines I_k(s) with the 1/P, so `pixels` is not the literal formula.
For a scene whose training views all have P pixels it equals the literal eqs. 20–21
(raw I) with λ divided by P², so the effective λ is scene-dependent: Bicycle
(1237×822 = 1,016,814 px) gets a (1,016,814/534,534)² = 3.6× weaker effective λ than
Truck (979×546 = 534,534 px) at the same nominal λ. A scene-independent alternative is
`none` with λ scaled by a fixed reference P_ref² (see the milestone-4 review evidence
in D-PAR). Knob: `compact.weight_norm`.

**D-WPOW** (adopted, knob). The paper multiplies the rows of Y and C by I_k(s)
(eqs. 20–21), so the normal equations carry I². We do the same (p = 1). `--weight-power`
changes the exponent (p = 0.5 gives normal equations weighted by I, i.e. "√I rows").

**D-DCINV** (adopted). A splat seen by no training camera (no rows) keeps its DC
coefficient unchanged and its AC coefficients are set to 0. Without data the ridge
objective has no information about DC (it is unregularised and undetermined), and every
λ > 0 sends AC to 0; keeping DC is the minimum change and matches the naive DC-only
baseline for these splats. They normally do not survive pruning (D-ZEROI); on the
unpruned Truck there are 423,080 of them.

**D-RIDGE** (adopted). Numerics of the per-splat solve. Because C = Y·L,
YᵀR²C = (YᵀR²Y)·L, so only the 16×16 Gram matrix G = YᵀR²Y is accumulated (f64) and
the right-hand side is G·L in the working colour model (C is the linear, pre-offset,
unclamped SH colour). The AC diagonal gets max(λ_c, ridge_eps·max diag G) with
ridge_eps = 1e-12 (only matters for λ = 0, where rank-deficient systems then give the
minimum-AC-norm least-squares solution). If Cholesky still fails, extra ridge
(1e-10·max diag, ×100 per retry) is added and counted (`retries`; 0 on Truck).
λ = +∞ is handled as the DC-only solve DC = (G·L)_0 / G_00.

**D-VIS** (adopted). The rows of Y are the cameras where I_k(s) > 0. A splat seen by
no camera keeps DC only (and would normally have been pruned).

**D-YCOCG** (adopted). YCoCg is applied linearly to the coefficients:
Y = R/4 + G/2 + B/4, Co = R/2 − B/2, Cg = −R/4 + G/2 − B/4 (non-reversible,
floating point). The stored coefficients are in YCoCg, and the decoder converts them
back to RGB. The +0.5 offset is applied only after evaluation. Knob: `compact.color`.

**D-PAR** (adopted, revised after the milestone-4 review). Parallel-column removal:
column i ≥ 1 is zeroed (L'_i = 0) if |cos(col_i, col_j)| > α for an earlier kept AC
column j (column order 1..15). **Default reading (`unweighted-nodc`): the cosine is
taken on the unweighted Y (the SH basis at the sampled directions, pure geometry), and
DC is not one of the compared columns.** The paper's sentence ("column vectors of Y
often exhibit quasi-parallelism … due to the limited set of sampled directions") talks
about Y itself, before the importance substitution of modification 1, and its point
is energy spread between AC columns; comparing AC columns with the constant DC column
removes every AC basis that is roughly constant over the sampled directions, which is
where most of the excess loss came from. The decision is shared by the three channels.
Zero-norm columns (G_ii ≤ 1e-12·G_00 on the weighted Gram) are always zeroed. α ≥ 1
disables the test. Knobs: `compact.parallel_mode` / `--parallel-mode`
(default | nodc | unweighted | unweighted-nodc | all | band | centred | pass2only),
`compact.alpha`, `--no-parallel`.

Evidence. The first reading (`default`: weighted Y, DC included) cost ~4× the paper's
loss at Table II's α (milestone-4 review). All readings were swept with a fixed
importance pass. Bicycle pruned at q = 0.443 (2,657,326 splats), RGB, all attributes
but positions quantized, PSNR on the full-resolution `images` downsampled ×4
(D-EVAL360); quantized, uncompacted model 25.362; Table II point λ = 10^-0.443,
α = 0.791 (`bicycle_full_rgb_*.csv`). Paper Table III: +SH compaction (RGB) −0.02 dB.

| reading | AC sparsity | Δ PSNR at Table II | Δ with λ × 3.6 (λ_ref, D-W) |
|---|---|---|---|
| none (no compaction) | 0.193 | 0 | |
| α = 1 (no parallel test) | 0.502 | 0.000 | |
| default (weighted, DC) | 0.820 | −0.090 | |
| nodc | 0.786 | −0.052 | −0.079 |
| unweighted | 0.788 | −0.036 | −0.057 |
| **unweighted-nodc** | 0.757 | **−0.016** | −0.040 |
| band (same SH band only) | 0.657 | −0.002 | −0.017 |
| centred (correlation) | 0.776 | −0.045 | −0.072 |

Table III chain with `unweighted-nodc` (Bicycle, full-res ×4): quantized 25.362 →
+SH compaction (RGB) 25.346 (−0.016; paper 25.05 → 25.03) → +RGB→YCoCg 25.338 (−0.008;
paper → 25.01); non-zero AC 80.7 % → 24.3 % → 11.4 % (`bicycle_full_ycocg_*.csv`).
On images_4 (`par_bicycle_rgb.csv`, review protocol) the order is the same: default −0.094,
all −0.158, pass2only −0.101, nodc −0.058, centred −0.051, unweighted −0.042,
unweighted-nodc −0.023, band −0.008.

Truck pruned at q = 0.5, YCoCg, Fig. 9 (`par_truck.csv`, `fig9_truck_par.csv/.png`;
quantized uncompacted 24.950, paper ≈ 24.92): at λ = 10^1.1, α = 0.9 the paper has ~10×
fewer non-zero AC at 24.82.

| reading | sparsity (× fewer non-zero) | PSNR | Table II point (λ = 10^-0.5, α = 0.818) |
|---|---|---|---|
| default | 0.952 (10.6×) | 24.772 | 0.919, 24.819 |
| nodc | 0.950 (10.1×) | 24.781 | 0.906, 24.863 |
| unweighted | 0.938 (8.2×) | 24.809 | 0.889, 24.902 |
| **unweighted-nodc** | 0.938 (8.1×) | **24.809** | 0.880, 24.921 |
| band | 0.932 (7.5×) | 24.824 | 0.854, 24.920 |
| centred | 0.951 (10.2×) | 24.768 | 0.905, 24.864 |
| all | 0.960 | 24.698 | 0.937, 24.675 |
| pass2only | 0.964 | 24.762 | 0.947, 24.800 |

With `unweighted-nodc`, 10× fewer non-zero AC on Truck is reached at λ ≈ 10^1.4
(24.77), so Fig. 9's showcase point is matched to within ~0.05 dB in PSNR and ~20 % in
sparsity, while Bicycle's Table III step matches (−0.016 vs −0.02). `band` fits
Bicycle about as well only with the scene-independent λ (−0.017) but removes far fewer
columns (Bicycle 2.4× vs 3.3× fewer non-zero AC than uncompacted). The Bicycle size
step (Table III 91.44 → 57.40 MB, −37 %) still has to be checked with the
milestone-5 codec. The readings `all` and `pass2only` are worse everywhere.

**D-2PASS** (adopted). "Almost zero" means the coefficient would quantize to 0 with
eq. 22: x ∈ [−0.5/SF_SH, 0.5/SF_SH) (the quantizer's own test). The test is per channel
(the values differ per channel), only AC coefficients are fixed, and pass 2 re-solves
that channel's ridge problem (same λ_c, same Γ) on the remaining support; coefficients
of pass 2 that again fall below the threshold are not iterated further (two passes
only). Pass 2 keeps the same λ ("finds the optimal values for the remaining
coefficients" of the same objective): an unregularised pass 2 (`pass2_lambda_factor` =
0, `fig9_truck_pixels_pass2ls.csv`) raises PSNR at λ = 10^1.1, α = 0.9 to 24.90 but the
mean |x̂| of the non-zero AC jumps to ~10 (α = 1: 25–63), far outside Fig. 9's 0–6
axis, so it is not what the paper did. Knobs: `compact.zero_threshold` (|x| < t
instead), `compact.pass2_lambda_factor`, `--no-two-pass`.

**D-CPU** (adopted). Compaction runs on the CPU (rayon) in f64 with a 16×16
Cholesky solve, as in the paper's CPU implementation.

## Codec

**D-QDOMAIN** (tune). The domains attributes are quantized in:

- **scale**: see D-QSCALE. The codec (`potr encode`) quantizes the activated
  (linear) scale; `QuantConfig::from_q` keeps the log domain used by the milestone 4
  results (`ScaleDomain::Log`), and `--scale-domain log` selects it in the encoder.
- **opacity**: after the sigmoid, in [0,1]. With SF 101 and the +0.25 dequantization
  shift, only the activated domain makes sense.
- **rotation**: the normalised quaternion, with its sign flipped so w ≥ 0. Only x, y
  and z are stored, and w = √(1 − x² − y² − z²).
- **SH (DC and AC)**: raw coefficients in YCoCg.

Knob per attribute.

**D-QOPACITY** (adopted). Dequantized opacity (x̂ + 0.25)/SF exceeds 1 for x̂ = SF
(opacity ≥ 0.995 at SF 101). When the dequantized model is written back to the INRIA
parameterisation (logits), opacity is clamped to [1e-6, 1 − 1e-6]. The renderer's
α = min(0.99, o·G) makes the difference negligible. The bitstream (milestone 5) stores
x̂ unchanged.

**D-QSH** (adopted). DC and AC SH coefficients both use SF_SH (Table II gives one SF
for SH). They are quantized in the compaction's colour model (YCoCg by default; RGB for
the Table III "+SH compaction" row) and converted back to RGB after dequantization
(`quant::QuantizedAttributes`).

**D-FIG9STAT** (adopted). Fig. 9's top two panels are reported as (a) sparsity = the
fraction of all AC values (splats × 15 × 3 channels, in the coded colour model) whose
quantized value x̂ is 0, and (b) "Avg. L1-norm non-zero AC coef." = mean |x̂| over the
non-zero quantized AC values, in quantization units (the CSV also has it divided by
SF). Fig. 9's "post-quantization" PSNR uses the model with every attribute but the
positions quantized and dequantized (positions are quantized by the octree in
milestone 5).

**D-DCDIFF** (adopted). The quantized DC values are delta-coded per channel against
the previous splat in octree order.

**D-DCDIFF detail** (adopted, milestone 5). The first splat is coded against 0, and
the differences use wrapping i32 arithmetic (invertible for any value, also for
saturated outliers). The width of each DC plane is chosen after the delta.

**D-INTW** (adopted, calibrated, milestone 5). Every quantized component plane is
serialized as a little-endian, planar, fixed-width signed integer. The width is the
smallest of i8, i16 or i32 that fits the plane, and it is recorded in the header (one
byte per plane). Knob: `--min-width 1|2|4` (minimum width).
Calibration on Bicycle, Table III "+Serialization & Quantization" (unpruned, RGB,
no compaction, no zstd, q = 0.443): minimal widths give 427.1 MB (69.7 B/splat: AC
planes all fit i8); `--min-width 2` gives 709.2 MB (115.7 B/splat) against the paper's
715.5 MB (116.7 B/splat). So the paper almost certainly stored every attribute as
16-bit integers; the remaining 1.0 B/splat is in the octree (ours 5.4 B/splat raw).
It barely matters after zstd: Truck 16.096 MB (minimal) vs 16.023 MB (min width 2,
−0.5 %). The default stays minimal (smallest raw stream; the compressed size, which
is what Table I reports, is equal within 0.5 %); use `--min-width 2` to reproduce the
uncompressed row.

**D-QSCALE** (adopted, calibrated, milestone 5). The scale is quantized in the
activated (linear) domain: x̂ = ⌊½ + e^s·SF_scale⌋, x̃ = x̂/SF_scale, written back to
the PLY as ln(max(x̃, 1e-9)) (`quant::SCALE_MIN`; x̂ = 0 cannot be a log). Evidence:
Table IV gives 2.40 B/splat for the compressed scale. On the pruned Truck the
zero-order entropy of the three quantized planes is 5.38 B/splat in the log domain
(14.3 bits per component) but 2.34 B/splat in the linear domain; the log domain cannot
reach Table IV at SF 2001. Measured: Bicycle (q = 0.443, after all steps) 2.79
B/splat by ablation (paper 2.40); Truck file 19.16 MB (log) → 16.10 MB (linear) at
the same PSNR (24.817 → 24.816); unpruned Bicycle row-1 model 25.405 (log) vs 25.401
(linear). About 20 % of the components quantize to 0 (sub-2.5e-4 axes); they render
as flat or point-like splats, dilated by the +0.3 low-pass, which costs nothing
measurable. Knob: `--scale-domain linear|log`.

**D-BITSTREAM** (adopted, milestone 5). `.potr` layout (all little-endian; the full
specification is in `crates/potr-codec/src/bitstream.rs`). Header: magic "POTR", u32
version 1, u32 flags (bit 0 = zstd), u8 colour model, u8 SH degree, u8 octree max
depth, u8 scale domain, u64 splats, f64 SF_SH / SF_opacity / SF_rotation / SF_scale,
f64 octree centre (x, y, z) and half edge, u64 occupancy / count / raw payload /
stored payload lengths, u16 plane count, u8 width per plane (177 bytes for SH
degree 3). Payload, in order: occupancy bytes, count varints, opacity, scale (3
planes), rotation x, y, z, DC (3 planes, delta-coded), AC channel-major (channel 0
coefficients 1..15, then channel 1, then channel 2: the order of INRIA's `f_rest_*`).
The SFs are stored as f64, so the decoder dequantizes with exactly the encoder's
arithmetic (`QuantizedAttributes::dequantize`), which makes decode(encode(x))
bit-identical to the encoder's dequantized model. An empty model is rejected. The decoder
validates every header field against the actual data with checked arithmetic (payload
sizes, raw length = body length without zstd, splat count ≤ payload bytes, leaf
counts, `try_reserve` for leaf expansion), so crafted or truncated files give an error,
never a panic or an unbounded allocation (unit tests `crafted_*`).

**D-PROPSIZE** (adopted, milestone 5). Table IV's compressed size of a property
("approximated through its ablation") is size(zstd(all streams)) −
size(zstd(all streams without that property)), with the octree occupancy and count
streams counted as "position". The differences do not add up to the full size
(Bicycle row 5: Σ = 16.78 B/splat, file 16.51 B/splat). `--property-sizes` (7 extra zstd
runs, in parallel).

**D-EVALPOTR** (adopted, milestone 5). `potr eval` (and every command that loads a
model) accepts a `.potr`, decoded in memory. `potr encode` and `potr decode` copy the
source model's `cfg_args` / `cameras.json` next to their outputs as sidecars
(`x.cfg_args`), so a `.potr` is evaluated with the source model's image folder,
resolution and background. When `--images`, `--resolution` or `--white-background` are
given to `potr encode`, they are written into the output's `cfg_args` sidecar, so
`potr eval x.potr` without flags uses the encoding's protocol (D-EVAL360:
`images='images'`, `resolution=4` for outdoor Mip-NeRF 360).

**D-OCT** (adopted; details fixed in milestone 5).

- The root is the axis-aligned cube enclosing all positions: centre = AABB centre,
  half edge = half of the largest AABB extent (f64; a single splat or all-coincident
  splats give half = 0, which still works).
- A leaf is split while it contains more than one splat or fails eq. 23, measured
  against the leaf centre.
- There is a hard maximum depth of 21. At that depth, a leaf may hold several
  splats; their count is written as a varint into a separate stream.
- Every visited node emits one occupancy byte, and 0x00 marks a leaf.
- The children are traversed depth-first in octant order (bit i = octant i,
  x-fastest).
- Details: octant bit a is set when coordinate a ≥ the node centre; child centre =
  centre ± half/2, half/2 (f64, the same function in the encoder and the decoder);
  positions are the leaf centres cast to f32. Every leaf at the maximum depth (and
  only those) has a count in the LEB128 varint stream, even if it is 1; leaves above
  it hold exactly one splat. Splats sharing a leaf keep their input order. Eq. 23 uses
  the f64 distance with a strict "<"; min_s ‖µ − eye_s‖ is a brute-force search over
  the training-camera centres (D-CAMS, rayon; 0.1–0.5 s for millions of splats).
- Measured (q = 0.5 unless stated): Truck 6.89 nodes per splat, mean leaf depth 17.6,
  2.8 % of leaves at max depth, 0.14 % of splats violate eq. 23 at max depth;
  Bicycle (q = 0.443, pruned) 6.71 nodes per splat, compressed position 3.34 B/splat
  (Table IV 3.58).

**D-ZSTD** (adopted). A small uncompressed header (magic, version, counts, SFs,
octree bounds, integer widths) is followed by a single zstd frame at level 22 over
all property streams, in the order: octree, opacity, scale, rotation, DC, AC.
Milestone 5 details: the `zstd` crate 0.13.6 (libzstd 1.6.0 via zstd-sys
2.2.0+zstd.1.6.0), level 22, every other parameter at its default (window chosen by
libzstd from the level and the source size, no long-distance matching),
single-threaded. **Default: the one-shot `bulk` API**; `--zstd-mode stream` uses the
streaming encoder with the source size pledged up front and the content size in the
frame header (as the `zstd` CLI does for a file). The decoder is a streaming decoder
that reads either frame (memory bounded by the data actually decoded). Measured on
the same raw payloads (`examples/zstd_modes.rs`, `docs/results/m5/zstd_modes.log`):
Compressor noise (coordinator check, 2026-12-08): the two Bicycle q = 0.443 prunes
(images_4-size vs full-res/4, statistically identical attributes, raw payloads
211.96 / 211.92 MB) give 42.925 vs 43.857 MB with our libzstd 1.6.0 bulk level 22
(+2.2%; per-property ablation even shows opacity 0.33 vs 0.67 B/splat), but only
42.99 vs 43.12 MB with the zstd 1.4.8 CLI at `-22 --ultra` (+0.3%; −19: 43.07 / 43.15;
`--long=28`: 42.93 / 43.16). So sizes carry roughly ±1–2% of compressor noise at level
22, and Table IV per-property ablations are noisier still. Compare sizes to the paper
with that tolerance.

| payload | bulk | stream, pledged | stream, unpledged |
|---|---|---|---|
| Truck q = 0.5 (79.35 MB raw) | 16,715,737 | 16,307,909 (−2.44 %) | 16,307,906 |
| Bicycle row 5 (211.92 MB raw) | 43,856,854 | 43,924,917 (+0.16 %) | 43,924,913 |

Setting window log 27 and/or long-distance matching explicitly on the pledged
streaming encoder changes nothing (identical sizes). The two APIs disagree in sign,
so the earlier default (bulk) stays, with the knob. Full
runs agree that the sign varies (bulk vs stream): Bicycle row 2 177.35 vs 177.42 MB,
row 3 83.37 vs 83.40, row 4 57.22 vs 57.03; Train 13.381 vs 13.327. The +1 MB between the M5 Bicycle
row 5 before and after the review fixes (42.93 → 43.93 MB) is therefore not the
zstd mode (0.07 MB here) but the input: a different pruned model
(`bicycle_q0443_full.ply`, D-EVAL360) and the D-PAR-fixed compaction. `--zstd-level`
(default 22): level 17 is about +0.8 % in size at half the zstd time, which is the likely
explanation of Fig. 11's encoding times (~100–150 s for the largest scenes, including
pruning); not adopted, because Sec. IV-E states level 22. `--zstd-threads N` enables
zstd's multithreaded mode, but at level 22 its job size (several × the 128 MB window)
covers the whole payload of our models, so it gives no speed-up (unpruned Bicycle
with 8 workers still ran on one core, `bicycle_row2_mt8.log`). Level 22 is slow:
0.2–1.2 MB/s of raw payload here (Truck 83 MB raw → ~70 s; Bicycle pruned 215 MB →
~220 s; unpruned 427 MB → ~1,200 s), which dominates our encoding time after
pruning; `--no-zstd` stores the payload raw (Table III's first codec row).

**D-QGAP** (open, milestone 5). Table III's "+Serialization & Quantization" row costs
the paper 0.36 dB on Bicycle (25.46 → 25.10) but us only 0.06 dB (25.462 → 25.401,
D-EVAL360, q = 0.443). Per-attribute ablation on the unpruned Bicycle (only that
attribute quantized; M5 review): positions −0.002 dB, opacity −0.044, scale −0.003,
rotation 0, DC 0, AC −0.010; all together −0.061. Alternatives tested: eq. 23 with a
squared norm −1.28 dB (ruled out: far too much); SH quantization by truncation
(without the ½) −0.13; octree depth capped at 16: −0.32 dB on Bicycle (close to the
paper) but only −0.05 on the pruned Truck, and it would mean fewer position bytes
(1.83 vs 2.87 B/splat) whereas the paper's position bytes (3.58) are higher than ours
(3.34). Best candidate, but inconsistent with Table IV, so no default change. The
offset carries through the later rows (paper 25.10 → 25.05 → 25.03 → 25.01, ours
25.401 → 25.356 → 25.340 → 25.332): the step of each later stage matches the paper
within 0.01 dB, only the quantization step differs.

## Fine-tuning

**D-FT** (adopted). The routine continues INRIA training from iteration 30k for 500
iterations per cycle (R_FT = 2):

- **Loss**: 0.8·L1 + 0.2·(1 − SSIM).
- **Adam**: ε = 1e-15. Learning rates: position 1.6e-6 × scene extent (the final
  decayed value), f_dc 2.5e-3, f_rest 2.5e-3/20, opacity 0.05 (INRIA's original
  release, used for the pretrained models; knob), scaling 5e-3, rotation 1e-3.
- No densification, no opacity reset, fresh optimizer state, random training-view
  order.

**D-BWD** (adopted, milestone 6). The GPU backward
(`potr-render/src/backward.rs`, `shaders/backward_{raster,project}.wgsl`) ports
INRIA's `backward.cu` (diff-gaussian-rasterization of the original release),
including its approximations. It computes INRIA's gradients, not the exact gradients
of our forward pass:

- T is recovered by division, T/(1 − α).
- The 0.99 alpha clamp is not differentiated.
- Only positions below n_contrib are replayed.
- The background term is −T_final/(1−α)·⟨bg, dL/dC⟩.
- dL/dconic.b uses the half convention (×0.5), and the cov2D backward uses
  denom2inv = 1/(det² + 1e-7).
- J clamp: tx, ty are zeroed by x_grad_mul, and dJ/dtz uses the clamped tx.
- The SH clamp mask is (raw + 0.5 < 0), and the view-direction gradient flows into
  the mean.
- The mean2D gradient is taken in pixel units with 1/(w + 1e-7).
- Activation backward steps: quaternion normalize (torch F.normalize), exp scale,
  sigmoid opacity.

The CPU f64 reference (`reference_backward.rs`) offers both `GradMode::Inria` and
`GradMode::Exact`. Exact mode is checked against finite differences, and the GPU is
checked against Inria mode (`tests/backward.rs`, `potr grad-check`).

**D-BWDATOM** (adopted). Per-splat screen-space gradients are accumulated with f32
atomics (`SHADER_FLOAT32_ATOMIC`). Within a subgroup they are pre-summed first, as in
Brush: when any lane touches the same splat, `subgroupAdd` runs and one lane adds the
total. Without the feature there is a CAS-loop fallback. Like INRIA's atomicAdd, the
summation order is not deterministic, so two runs differ in the last bits. Knobs:
`--no-bwd-subgroup`, and `force_cas_atomics` in the API.

**D-SSIMGRAD** (adopted). The loss and dL/drender are computed on the CPU in f64
(`potr-train/src/loss.rs`), after reading back the f32 render.

- SSIM is INRIA's: 11×11 Gaussian (σ 1.5), zero padding, C1 0.01², C2 0.03², mean
  over channels and pixels.
- The exact analytic gradient is blurᵀ(∂f/∂μ₁) + 2x·blurᵀ(∂f/∂E[x²]) +
  y·blurᵀ(∂f/∂E[xy]), where the blur is self-adjoint. It is checked against finite
  differences.
- The L1 gradient is sign/n, with 0 at ties (torch abs backward).
- INRIA uses f32 autograd on the GPU, so the differences are at f32 rounding level.
- Cost: about 120 ms per 979×546 view on 9 cores, the largest share of an iteration.
  A GPU loss is the obvious speed-up, and it would not change results beyond rounding.

**D-LR** (adopted). The position learning rate is INRIA's `get_expon_lr_func` past
max_steps, i.e. lr_final × spatial_lr_scale = 1.6e-6 × cameras_extent.
cameras_extent is getNerfppNorm's radius: 1.1 × the maximum distance of the training
camera centres from their mean (Truck: 5.848). The other learning rates are constant,
as in INRIA. Knobs: `--extent`, `--position-lr`, `--feature-lr`, `--opacity-lr`,
`--scaling-lr`, `--rotation-lr`, `--lambda-dssim`.
Alternative reading (M6 review, 2026-12-08): INRIA's `GaussianModel.load_ply` never sets
`spatial_lr_scale` (it stays 0 from `__init__`, gaussian_model.py:58,
scene/__init__.py:77-83), so literally loading the decoded PLY into INRIA's trainer
gives a position learning rate of **0**. `--position-lr 0` reproduces that. Check
against the official POTR code when it appears. Also, train.py skips
`optimizer.step()` at the final iteration, so a literal continuation does 499 steps,
not 500 (negligible).

**D-FTVIEW** (adopted). Views are picked as in INRIA train.py: pop a uniformly random
entry from a stack that is refilled with all training views once empty, so every view
is used once per epoch. The RNG is ChaCha8 rather than Python's `random`, so the order
is not INRIA's. The seed is `--seed`, plus cycle − 1 in finetune-encode. Training
images are loaded at the evaluation resolution with the same loader as evaluation
(D-RESIZE, D-JPEG).

**D-FTCLAMP** (adopted). The render is not clamped before the loss, matching the
original INRIA release that trained the pretrained models; later versions clamp to
[0, 1]. Knob: `--clamp-render`, which also masks the gradient outside [0, 1] like
torch's clamp backward.

**D-FTCYCLE** (adopted). `potr finetune-encode` runs as follows:

- Cycle 0 is `potr encode` at the given q.
- Each cycle r = 1..R_FT decodes the previous `.potr`, fine-tunes it for 500
  iterations, writes the result as a PLY (with the original model's cfg_args and
  cameras sidecars), and encodes it from scratch like any input. "From scratch" means:
  - c_t is the tuned model's own renders;
  - full iterative pruning at the same q;
  - compaction with the same q.
- The last encoding is the output.

Sec. IV-F says the encoder "employs the original (fine-tuneless) encoder and decoder
as an internal black-box component". We read that as each cycle's encode seeing only
the fine-tuned model, with nothing carried over from the earlier pass.

## Evaluation

**D-EVAL** (adopted). The datasets and splits are as in SPEC.md. PSNR is computed on
[0,1] images clipped like INRIA's metrics script; SSIM uses an 11×11 Gaussian with
σ = 1.5. LPIPS is VGG as in INRIA's metrics (D-LPIPS, milestone 7).

**D-LPIPS** (adopted, milestone 7). LPIPS is INRIA metrics.py's
`lpipsPyTorch.lpips(render, gt, net_type='vgg')` (INRIA repo commit 472689c), ported
to wgpu (`potr-render/src/lpips.rs`, `shaders/lpips.wgsl`):

- Inputs are the 8-bit render (D-EVALQ) and ground truth as [0, 1] f32, **not** mapped
  to [-1, 1]: lpipsPyTorch applies LPIPS' ScalingLayer z-score (mean −0.030, −0.088,
  −0.188; std 0.458, 0.448, 0.450, constants meant for [-1, 1] inputs) directly to the
  [0, 1] tensors that metrics.py passes. We reproduce that quirk, since Table I's
  numbers come from it.
- torchvision `vgg16(IMAGENET1K_V1).features`, taps after relu1_2 / relu2_2 / relu3_3 /
  relu4_3 / relu5_3, each divided by (channel L2 norm + 1e-10), squared difference
  weighted by the LPIPS v0.1 linear layers, spatial mean, sum over the 5 layers; one
  value per test image, averaged over the test views.
- Weights: `scripts/fetch_lpips_weights.py` downloads
  https://download.pytorch.org/models/vgg16-397923af.pth (sha256 397923af8e79cdbb…5bf0)
  and https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth
  (sha256 a78928a0af1e5f0f…2868), parses PyTorch's legacy format with the Python
  standard library and writes `data/weights/lpips_vgg.bin` (13 convs + 5 linear layers,
  f32; sha256 41f86b0ea4233e5b…5191). Knob: `--lpips-weights`.
- GPU rather than CPU: one VGG16 pass over two ~1 Mpx images is ~1.2 TFLOP; 1,600
  NeRF-Synthetic test views per row and every Table I row make a CPU (rayon) version
  hours slower. The conv is an f32 implicit GEMM (64 channels × 128 pixels per
  workgroup; images above ~8.4 Mpx exceed the 65,535-workgroup grid and give an error); the spatial means are summed in f64 on the host. A f64 CPU reference
  (`lpips_cpu`) checks it in unit tests (relative error < 1e-4 per layer).
- Validation (`scripts/validate_lpips.py`, `docs/results/m7/README`): against INRIA's
  own metrics.py output for the NeRF-Synthetic chair model (per_view.json, 200 views)
  the per-image difference is ≤ 2.5e-6; on the same 200 render/gt PNG pairs, against
  lpipsPyTorch in full f32 (TF32 off) it is ≤ 3.8e-9 (mean 1.0e-9), and against
  PyTorch's defaults (cuDNN TF32 allowed on Ampere, what metrics.py gets) ≤ 1.9e-6.
  Truck (32 test views, 979×546, our renders and decoded ground truths): vs f32 torch
  ≤ 2.1e-8, vs TF32 defaults ≤ 1.3e-5 (mean 7e-6). The converted weights equal
  torch's tensors exactly. LPIPS is thus reproducible far below Table I's 3 digits.

`potr eval --lpips` (and `--per-view x.csv`), `potr encode --eval --lpips`,
`potr finetune(-encode) --lpips`, and `potr lpips --renders R --gt G` for PNG folders.

**D-BLENDER** (adopted, milestone 7). NeRF-Synthetic scenes (a dataset root with
`transforms_train.json`) are read like INRIA's `readNerfSyntheticInfo` /
`readCamerasFromTransforms` (commit 472689c): the given train/test split
(`transforms_train.json` / `transforms_test.json`, frame order; `transforms_val.json`
unused; llffhold ignored), image `<root>/<file_path>.png`, c2w with its y and z
columns negated (Blender/OpenGL → COLMAP), w2c = inverse (f64, general 3×3 inverse),
FoVx = `camera_angle_x` and FoVy from the same focal length at the image height,
principal point at the centre, render size from the PNG (800×800) and the `-r` rule.
The ground truth is composited as INRIA does: RGBA/255 in f64, rgb·a + bg·(1 − a),
×255 cast to `np.byte` (truncation; the bytes are reread as uint8), /255; bg is the
model's background (cfg_args `white_background=True` for the D-NERFSYNTH models).
Unlike D-RESIZE's COLMAP path, alpha is not premultiplied onto black. All commands that
take `--dataset` accept a Blender root (`potr_io::dataset_split`). Check: our eval of
the INRIA-trained chair model gives 35.801 / 0.9874 / 0.0118 against the trainer's own
results.json 35.80105 / 0.98742 / 0.011801 (per view: |ΔPSNR| ≤ 1.5e-4 dB, |ΔSSIM| ≤
4.8e-6, |ΔLPIPS| ≤ 2.5e-6), which also confirms render parity with INRIA's CUDA
rasterizer on a white background.

**D-SIDECAR** (adopted, milestone 7; completes D-EVALPOTR). Every command that writes a
derived model (`prune --out`, `compact --out`, `encode`, `encode --dequantized-ply`,
`finetune --out`, `finetune-encode --out` and its per-cycle `cycle0.potr` / `ft{r}.ply`) copies the source model's cfg_args /
cameras.json and then records the `--images`, `--resolution` and
`--white-background` flags actually used in the sidecar cfg_args, so `potr eval x`
without flags uses the protocol the model was produced with. Before, `prune`,
`compact`, `finetune` and the final `finetune-encode` output kept the source
cfg_args (e.g. `images_4` for Mip-NeRF 360 instead of D-EVAL360's `images` + `-r 4`).

**D-RES** (adopted). Image resolution follows INRIA `loadCam`: `-r 1|2|4|8` divides
the image-file size (Python `round`, half to even); `-r N` (other) targets width N;
the default `-1` keeps the file size unless it is wider than 1600 px, in which case
it is scaled to 1600 px wide (`int(w / (w/1600))`, `int(h / (w/1600))`). The FoV is
unchanged (D-INTR). The resolution, `images` folder and `white_background` default
to the model's `cfg_args` when present; command-line flags override. Note that the
`tandt_db` images are already ~979x546 (COLMAP size 1957x1091), so T&T/DB render at
the file size.

**D-NERFSYNTH** (adopted with the user, 2026-12-07). INRIA's `models.zip` has no
NeRF-Synthetic models; the paper trained them "using the configuration provided by
3DGS's initial implementation". We train them once with INRIA's own CUDA trainer
(graphdeco-inria/gaussian-splatting, pinned to a commit from the era of the pretrained
models, recorded in `docs/results/nerfsynth/README`), default 30k-iteration config with
`--eval` and white background, in an isolated Python venv outside the workspace. CUDA
is used only to produce these input models; potrgs itself stays CUDA-free. Result
(docs/results/nerfsynth/README): mean 288k splats / 71.4 MB / 33.33 / .9695 / .0303
against Table I's 289k / 71.8 / 33.79 / .970 / .030. The 0.46 dB PSNR gap is
unexplained (our models match the original 3DGS paper's 33.32); NeRF-Synthetic rows
are therefore compared by their deltas from the baseline (D-QDATASET).

**D-EVAL360** (adopted, 2026-12-07). Mip-NeRF 360 is evaluated (and encoded) from the
full-resolution `images` folder downsampled by the loader (`--images images
--resolution 4` outdoor, `2` indoor; D-RES/D-RESIZE), not from the pre-downsampled
`images_4` / `images_2` files that INRIA's `cfg_args` name. Evidence
(`docs/results/m7_protocol_360.txt`, INRIA pretrained models, unpruned): the 9-scene
mean is 27.493 / 0.8222 this way against Table I's baseline 27.47 / .821, whereas
`images_N` gives 27.338 / 0.8139; Bicycle gives 25.462 / 0.7748 against Table III's
25.46 / .775 (images_4: 25.191). The paper's "downscaled 4×/2×" (V-A-1) is therefore
read as resizing the originals. Render sizes can differ by one pixel (Bicycle:
4946×3286 / 4 → 1236×822 with Python's half-to-even `round`, against 1237×822 for
the `images_4` files), which also slightly changes the importance/pruning inputs. T&T and DB are unaffected (their `tandt_db` images are used
as-is). Knob: `--images` / `--resolution`.

**D-ITER** (adopted, M7 review). A model folder resolves to the highest saved
`point_cloud/iteration_N`. If N ≠ 30000 (INRIA's default end of training) `potr` logs a
loud warning, and the global `--iteration N` forces one (model folders only). Reason: the
M7 ship sweep encodes started while ship was still training and silently used
iteration 7000 (229,814 splats instead of 329,935), which looked like a ~1 dB loss of
POTR on ship.

**D-QDATASET** (adopted, milestone 7). q per dataset (Sec. V-A-3: "q to 0.5 in spirit,
but ... we alter it slightly per dataset such that POTR's objective quality slightly
exceeds those of other compression works"). Their q values are not given, and the
rule cannot be applied literally (the paper's own POTR row is below C3DGS on Mip-NeRF
360 PSNR/SSIM). Rule: per dataset, q is chosen so that our mean POTR PSNR drop from
our own baseline equals the paper's (Table I POTR − Baseline: T&T −0.09, 360 −0.39,
DB −0.12, NeRF-Synthetic −0.45 dB), by linear interpolation of the mean PSNR over a q
sweep (0.3/0.4/0.5, 360 also 0.2, NeRF-Synthetic also 0.6; zstd 22, every scene),
rounded to the nearest 0.05. Matching the drop rather than the absolute PSNR keeps
the operating point comparable where our baseline differs (NeRF-Synthetic: 33.33 vs
the paper's 33.79, D-NERFSYNTH; DB +0.09; T&T +0.03); size and #splats are then
compared, not tuned. POTR-FT uses the same q. Result (docs/results/m7/table1.md, q
sweep section, which also lists the q matching the paper's absolute PSNR (a) and size
(b)): T&T 0.341 → **0.35**, Mip-NeRF 360 0.290 → **0.30**, Deep Blending 0.567 →
**0.55**, NeRF-Synthetic 0.293 → **0.30** (values with every sweep point; T&T 0.35 and
DB 0.55/0.60 were added after the first pass). DB was first set to 0.60 from the
0.5/0.6 points alone; its POTR-FT was run at both 0.60 and 0.55 (potr_ft.csv), the
table uses 0.55. Ties at x.x25/x.x75 round up. Conditioning: the paper's ΔPSNR is a difference of
2-decimal numbers (±0.01 dB). Where our Δ(q) curve is flat, that uncertainty moves q a
lot: DB (Δ −0.157 @0.5, −0.123 @0.55, −0.114 @0.60) gives q ≈ 0.54 to > 0.6 for ±0.01
and reaches 0.5 for ±0.02 (17.4 MB / 768k there vs the paper's 16.5 / 785k); T&T gives
0.33–0.36 (±0.02: 0.30–0.40, 10.4–13.1 MB). The chosen values stand; table1.md reports
this sensitivity per dataset. NeRF-Synthetic was recomputed after the M7 review (ship
re-encoded from iteration 30000, D-ITER; q 0.2/0.25 added; it was 0.375 → 0.40 with
the wrong ship model). Because of the conditioning, table1.md's headline comparison is
quality at the paper's size (interpolated over the sweep); this rule is the second view. Knob: `--q`;
`docs/results/m7/q_choice.csv` holds the choice used by `scripts/m7_table.py`.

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


## Datasets

**D-FRAME** (adopted, 2026-12-09; project choice, not in the paper). Some trainers
export the model rotated relative to the COLMAP cameras it was trained on (Spirula
Studio `--export-y-up`: model = (−x, −z, −y) of the COLMAP frame, a proper 180°
rotation, no scale or offset). With the cameras used unchanged they see only part of
the model, the metrics are wrong and pruning deletes everything they cannot see (one
whole side of the scene in the measured case). Knob: `--frame <SPEC>` on every command
that loads dataset cameras (`render`, `eval`, `removal-cost`, `prune`, `prune-sweep`,
`compact`, `compact-sweep`, `encode`, `finetune`, `finetune-encode`, `grad-check`).
SPEC: `identity`, `auto`, or three comma-separated signed axes naming the COLMAP axis
each model axis equals (`-x,-z,-y` → model = (−colmap_x, −colmap_z, −colmap_y)); each of
x, y, z exactly once; a reflection (det −1) is rejected, since a mirrored model cannot
be matched by moving cameras. Default: the frame recorded in the model's cfg_args (key
`potr_frame`, see below), else `identity`, under which the cameras are not touched, so
every Phase 1 result is bitwise unchanged. Transform, with model = M · colmap:
world-to-camera R' = R · Mᵀ, t' = t (a model point M·p projects exactly as p did;
camera centres map to M·C).

Frame check (runs once per command when the cameras come from a COLMAP sparse model
with `points3D.bin`/`.txt`; skipped with a debug log otherwise, and a points3D read
error only skips it with a warning): model points = splat centres with opacity
sigmoid > 0.5 (logit > 0), every k-th one (fixed stride) if more than 1M; both sets
voxelized at 1 % of the diagonal of points3D's per-axis 1st–99th percentile box (robust
to outliers; points > 2^20 voxels from the origin are dropped); score = IoU of the
occupied voxel sets of the model and M·points3D, for all 24 proper signed axis
permutations (ties: identity first). The IoUs of the frame in use and of the best
rotation are always logged (info). Mismatch = the best is not the frame in use,
IoU_best ≥ 1.5 × IoU_current and IoU_best ≥ 0.1: a warning naming the `--frame` to pass.
A softer warning when every candidate is below 0.05 (barely any overlap: a
scale/offset difference that `--frame`, which only corrects axis rotations, cannot
fix). Thresholds: correctly aligned paper scenes score only Truck 0.246, Train 0.189,
DrJohnson 0.332, Playroom 0.209, with the second-best rotation at 0.042 / 0.041 /
0.085 / 0.052 (sparse points3D vs dense splats), so the 1.5× ratio does the
separation and the 0.1 floor only rejects noise (a floor of 0.2 would miss a y-up
Train export). The Spirula scene scores 0.637 at the right rotation vs 0.019 at
identity. Cost: ≈ 0.1 s for the fit (517k opaque centres of a 3M model, 470k points),
plus reading points3D. On that scene eval PSNR 16.845 → 21.941 (SSIM 0.2885 → 0.5671)
with `--frame -x,-z,-y` or `--frame auto`.

`auto` needs COLMAP points3D (an error for cameras.json / NeRF-Synthetic). It switches
to the best rotation only under the mismatch criterion above and otherwise keeps
identity; it fails with an error when every rotation is below 0.05 (nothing to choose
from). Its decision is logged either way.

Recording: `prune`, `compact`, `encode` and `finetune(-encode)` store an explicitly
given `--frame` in their output's cfg_args sidecar as `potr_frame='<spec>'` (next to
`images` / `resolution` / `white_background`, the existing eval-settings mechanism;
`auto` is stored as `auto` and re-fit when read; `finetune-encode` resolves the frame
once, reuses it for every cycle and stores the resolved spec). Without `--frame` the
source sidecar, which those commands copy, keeps its value. Commands read it as their
default `--frame`; an explicit `--frame` overrides it. Absent key → identity, as before.
