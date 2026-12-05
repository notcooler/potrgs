# potrgs — faithful Vulkan re-implementation of POTR

Reference: B. Ramlot, M. Courteaux, P. Lambert, G. Van Wallendael,
*POTR: Post-Training 3DGS Compression*, arXiv 2601.14821 (IEEE TCSVT 2026).
Local copy: `potr.pdf`. Official code (github.com/IDLabMedia/POTR) is unreleased
("coming soon") as of 2026-12-05; this project follows the paper's text.

## Goal

Phase 1 (this spec): reproduce POTR and POTR-FT **as described in the paper** and
match Table I within tolerance. No improvements until the reproduction matches.
Phase 2 (later, out of scope here): make it faster and better.

## Constraints

- GPU work runs on **Vulkan only** (via wgpu's Vulkan backend). No CUDA anywhere.
- Runs **headless**: no window or surface; picks the Vulkan adapter automatically.
- Development machine: Windows 11, AMD RX 6600 (8 GB), Ryzen 5 5600 (12 threads),
  16 GB RAM. Must also work on a headless Linux machine with a Vulkan GPU.
- Language: Rust (cargo workspace). License: Apache-2.0. The rasterizer is forked
  from Brush (ArthurBrussee/brush, Apache-2.0), with its notices kept.
- Every interpretation of something the paper leaves unspecified goes into
  `docs/decisions.md` and becomes a config option.

## Inputs and outputs

| Command | Needs | Produces |
|---|---|---|
| `potr encode` | INRIA-layout 3DGS PLY + cameras (COLMAP `sparse/0` or 3DGS `cameras.json`) | `.potr` bitstream |
| `potr decode` | `.potr` | INRIA-layout PLY |
| `potr finetune-encode` | PLY + cameras + training images | `.potr` (POTR-FT) |
| `potr eval` | PLY or `.potr` + dataset with test images | PSNR / SSIM (LPIPS later), size, #splats, fps |
| `potr export` | `.potr` or PLY | PLY / SPZ |
| `potr render` | PLY + cameras | PNGs (debugging and parity) |

Input models: the INRIA pretrained models (for validation) or the user's own models,
for example from spirula-studio trained as plain pinhole 3DGS with SH degree 3 and
no bilateral grid, PPISP, 3DGUT or distortion, exported in the INRIA PLY layout.

## Crates

- `potr-render`: headless wgpu context, the Brush-derived 3DGS rasterizer (forward
  and backward), the **removal-cost pass**, and the per-camera importance pass.
- `potr-codec`: pruning controller, SH energy compaction (CPU, rayon, f64),
  quantization, octree, serialization, zstd, decoder.
- `potr-train`: the INRIA-faithful fine-tuning loop (loss, Adam) used by POTR-FT.
- `potr-cli`: the `potr` binary.
- `potr-io` (or a module inside codec): PLY, COLMAP, cameras.json, image loading.

## Paper → code map

### Rendering (Sec. III, eqs. 1–5). `potr-render`

Standard 3DGS, matching INRIA's rasterizer: EWA projection with a +0.3 low-pass
dilation, α = min(0.99, o·G2D), skip α < 1/255, stop when T < 1e-4, tile-based
front-to-back compositing, SH degree 3, colour = max(0, SH(d) + 0.5), black
background unless the dataset specifies otherwise. Exit criterion: the INRIA
pretrained Truck model reaches the paper's baseline PSNR (Table I baseline row,
T&T average 23.36; per-scene values come from INRIA's published results).

### Importance (Sec. IV-A, eqs. 6–7). `potr-render`

I_k(s) = (1/P) Σ_x T_{i_k} α_{i_k}, accumulated per splat per camera.
I_k = mean over cameras. The per-camera values are needed sparsely by SH compaction
(only splats visible in camera s), so they are stored as a sparse (splat, camera, I)
list or recomputed on the fly.

### Removal cost (Sec. IV-B, eqs. 8–11). `potr-render`

A second pass per camera replays each pixel's compositing using the forward pass's
final colour P_K:

- PD_k(x) = P_{i_k} − P_{i_k+1}/(1−α) + α/(1−α) · P_K, where for a non-black
  background P_K must be the full pixel colour c(x) = P_K + T_K·bg so that PD is the
  exact change c̃_k − c (D-PK)
- ΔSE_k(x) = PD² + 2·PD·(c(x) − c_t(x)), summed over the 3 channels
- ΔMSE_k = (1/N) Σ_s (1/P) Σ_x (1/3) Σ_ch ΔSE

c_t is fixed: the render of the input model at encoder start. Accumulation per splat
must be precise enough for thresholds around 10^-9.8 (see D-ATOM).
Exit criterion: on a small scene, ΔMSE_k matches brute force (actually remove splat k
and re-render) to within a tight relative error.

### Iterative pruning (Sec. IV-C, eqs. 12–15). `potr-codec`

48 iterations. Each iteration recomputes ΔMSE_k and I_k for the remaining splats.
B_prune = (1/#remaining iterations) · Σ_{k: ΔMSE_k < ΔMSE_MAX} I_k. Sort the
candidates by m(ΔMSE_k / ΔMSE_MAX), with m(x) = x for x ≥ 0 and
(√(1−2ax) − 1)/a otherwise, a = 10. Add splats to S in that order until
Σ_{k∈S} I_k ≥ B_prune, then remove S.

### SH energy compaction (Sec. IV-D, eqs. 16–21). `potr-codec`, CPU, f64

Per splat and per channel, in YCoCg: L' = (YᵀY + ΓᵀΓ)⁻¹ YᵀC. Here Y is the
N_vis × 16 matrix of SH basis values for the directions camera→splat over the
cameras that see the splat, and C = Y·L is the current SH colour of each view. Rows
are weighted by I_k(s) (eqs. 20–21). Γ = √λ·diag(0, 1, …, 1), with λ_Y = λ and
λ_Co = λ_Cg = 3λ. Columns that are parallel enough (|cos| > α) to an earlier
column are zeroed. Second pass: coefficients that are almost zero are fixed to 0
and the rest re-solved.

### Codec (Sec. IV-E, eq. 22–23, Table II). `potr-codec`

- Attributes are quantized uniformly: x̂ = ⌊½ + x·SF⌋, x̃ = x̂/SF. Opacity is
  dequantized as (x̂ + 0.25)/SF. The real quaternion component is omitted.
  DC is differentially encoded.
- Positions go into an octree: a leaf is split while it holds more than one splat
  or fails ‖µ − µ̂‖ < max(γ, β·min_s ‖µ − eye_s‖). The tree is serialized
  depth-first, one occupancy byte per node on first visit. The leaf order defines
  the splat order for every attribute.
- Serialization is property-contiguous, followed by zstd (level 22).

### Hyperparameters (Table II) from q ∈ [0, 1]

λ = 10^-q, α = sigmoid(3q), ΔMSE_MAX = 10^(−8.8−2q), β = 1.4e-4·q,
γ = 5.0·10^(−3−5q), SF_SH = 1+100q, SF_opacity = 1+200q, SF_rotation = 1+400q,
SF_scale = 1+4000q, 48 pruning iterations. q is nominally 0.5 and adjusted per
dataset so the quality slightly exceeds the other methods' (V-A-3).

### POTR-FT (Sec. IV-F, Fig. 5). `potr-train`

Encode, then R_FT = 2 cycles of decode → fine-tune 500 iterations → encode.
Fine-tuning follows the INRIA routine as if continuing past iteration 30k:
L = 0.8·L1 + 0.2·(1 − SSIM), INRIA's per-parameter Adam learning rates with the
position learning rate at its final decayed value, fresh Adam state, no
densification, no opacity reset, SH degree 3, random view order. Each re-encode
uses its own input's renders as c_t (black-box encoder).

## Evaluation (Sec. V-A)

Follows 3DGS.zip: every 8th image is a test image for COLMAP datasets, and
NeRF-Synthetic uses its given split. Outdoor Mip-NeRF 360 scenes use `images_4`
and indoor ones `images_2`; T&T and DB use INRIA's tandt_db images. Metrics:
PSNR, SSIM, LPIPS (later), file size, #splats, fps.

## Milestones (each ends when its check passes)

1. **Render parity**: workspace, headless wgpu/Vulkan, Brush rasterizer fork,
   PLY, COLMAP and cameras.json loading, `potr render` and `potr eval`. The Truck
   baseline PSNR matches INRIA's.
2. **Removal cost and importance passes**: ΔMSE matches brute force.
3. **Pruning controller**: the PSNR vs. % pruned curve has the shape of Fig. 8 /
   Fig. 12 on Garden or Truck.
4. **SH compaction**: the sparsity and PSNR behaviour of Fig. 9 on Truck, and the
   Table III step sizes.
5. **Codec**: decode(encode(x)) matches the dequantized model bit-exactly. Truck
   matches Table I size and quality.
6. **POTR-FT**: the Table I FT rows.
7. **All four datasets**: the whole of Table I.

## Working method

Subagent-driven development: each milestone task is implemented by an implementer
subagent from a written brief and then checked by a separate reviewer subagent
against this spec, `docs/decisions.md` and the milestone's exit criterion.
