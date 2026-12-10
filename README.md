# potrgs

A CUDA-free, headless re-implementation of **POTR: Post-Training 3DGS Compression**
(Ramlot, Courteaux, Lambert, Van Wallendael;
[arXiv 2601.14821](https://arxiv.org/abs/2601.14821), IEEE TCSVT 2026), written in Rust
on [wgpu](https://wgpu.rs) with the Vulkan backend.

POTR shrinks an already-trained 3D Gaussian Splatting (3DGS) model without retraining it.
It prunes splats that barely affect the renders, compacts the spherical-harmonics (SH)
colour data, and codes the result with quantization, an octree and zstd. POTR-FT adds a
short fine-tuning step between encodes for a better size/quality trade-off.

> **Status:** all seven milestones of the reproduction (Phase 1) are implemented. The
> results are in the paper's range but not identical; see [Results](#results). The official
> POTR code was unreleased when this was written, so a number of details are interpretations
> of the paper, all logged in [docs/decisions.md](docs/decisions.md).

## Features

- Runs on any Vulkan GPU (AMD, NVIDIA, Intel). No CUDA, no window or display needed.
  It refuses CPU adapters such as llvmpipe.
- A rasterizer that reproduces the INRIA 3DGS reference renders, ported from
  [Brush](https://github.com/ArthurBrussee/brush) to WGSL, with a backward pass.
- GPU removal-cost (ΔMSE) and importance passes, checked against brute-force removal.
- Full encoder and decoder: pruning, SH energy compaction, quantization, octree,
  zstd, with a bit-exact round trip.
- POTR-FT fine-tuning with INRIA's training routine.
- PSNR, SSIM and LPIPS (VGG) evaluation, matching INRIA's `metrics.py`.

## Requirements

- Rust 1.85 or newer.
- A working Vulkan driver and loader. On Ubuntu, `scripts/setup_linux.sh` (run as root)
  installs `libvulkan1`, `vulkan-tools` and the build tools, and installs Rust if missing.
  Check that `vulkaninfo --summary` lists your GPU and not just `llvmpipe`. In NVIDIA
  containers set `NVIDIA_DRIVER_CAPABILITIES=all`.
- Windows without Visual Studio: build with the `stable-x86_64-pc-windows-gnullvm`
  toolchain and [llvm-mingw](https://github.com/mstorsjo/llvm-mingw) (ucrt-x86_64 zip)
  with its `bin/` on PATH (see `.cargo/config.toml`). Linux needs nothing special.
- About 8 GB of GPU memory is enough for the T&T scenes. The datasets need tens of GB of disk.

## Build

```bash
cargo build --release
```

The binary is `target/release/potr`.

### GUI

`potr-gui` is a small desktop window for `encode` / `finetune-encode`: pick the model,
the dataset and the output file, set q, press **Compress**, and watch the log. It then
shows the file size, splat count and PSNR / SSIM, can decode the result to a PLY, and
can render the test views to compare the compressed model (and the original) with the
ground truth side by side. It runs the `potr` CLI underneath, so results are identical.

```bash
cargo build --release -p potr-cli -p potr-gui
target/release/potr-gui
```

`potr-gui` looks for `potr` next to itself first, then on `PATH`. On Linux, building
needs no `-dev` packages. At run time it loads libxkbcommon, libxcb or Wayland, and
OpenGL (libGL / libEGL), which any desktop has. The file dialogs need
`xdg-desktop-portal`; without it, type or paste the paths instead.

## Quick start

You need three things:

- A **trained 3DGS model**: an INRIA-format `.ply` (or an INRIA model folder with
  `point_cloud/iteration_N/point_cloud.ply`). Models trained with the original 3DGS code
  work as they are.
- Its **dataset**: the COLMAP dataset the model was trained on (a folder with `sparse/0`
  and the image folder). POTR renders the model from these cameras to decide what can be
  removed.
- A **Vulkan GPU** (check with `potr info`).

Pre-built binaries for Linux and Windows are on the
[Releases page](https://github.com/notcooler/potrgs/releases); or build from source (see
[Build](#build)). Then:

```bash
# Check that a GPU is found
potr info

# Compress a model
potr encode --model <model.ply or model folder> --dataset <dataset folder> --out out.potr --q 0.5

# Turn the .potr file back into a PLY that any 3DGS viewer can open
potr decode out.potr --out decoded.ply
```

`--q` is the quality knob in [0, 1]: lower gives a smaller file and lower quality. Add
`--eval` to `encode` to print PSNR / SSIM of the compressed model on the test views. For a
better size/quality trade-off, `finetune-encode` takes the same options and adds a short
fine-tuning step:

```bash
potr finetune-encode --model <model> --dataset <dataset folder> --out out.potr --q 0.5
```

If you built from source, replace `potr` with `cargo run --release --`. See
[Commands](#commands) for every command and [docs/examples.md](docs/examples.md) for a
worked example with the Tanks & Temples data.

## Commands

Run `potr <command> --help` for every option.

| Command | What it does |
|---|---|
| `info` | Print the Vulkan adapter and its optional features. |
| `render` | Render a model from a set of cameras to PNGs. |
| `eval` | PSNR / SSIM (and LPIPS with the weights below) on the test views of a COLMAP dataset. |
| `lpips` | LPIPS (VGG) between same-named PNGs of two folders. |
| `removal-cost` | Per-splat ΔMSE (eqs. 8–11) and importance (eqs. 6–7), as CSV or binary. |
| `prune` | Iterative pruning (eqs. 12–15); writes an INRIA-layout PLY. |
| `prune-sweep` | Prune over ΔMSE_MAX and iteration counts: the Fig. 8 / Fig. 12 curves. |
| `compact` | SH energy compaction (eqs. 16–21) of a model; prints AC sparsity. |
| `compact-sweep` | Fig. 9: AC sparsity and PSNR over a λ × α grid. |
| `encode` | Prune, compact, quantize, octree, serialize and zstd into a `.potr` file. |
| `decode` | `.potr` to an INRIA-layout PLY. |
| `export` | `.potr` or PLY to an INRIA-layout PLY (SPZ is not implemented). |
| `finetune` | Fine-tune a PLY or `.potr` with INRIA's routine, no densification. |
| `finetune-encode` | POTR-FT (Fig. 5): encode, then R_FT cycles of decode, fine-tune, re-encode. |
| `grad-check` | Verify the backward pass against finite differences and a CPU reference. |

### Common options

- `--model`: an INRIA PLY, or an INRIA model folder (the highest saved iteration is used;
  `--iteration N` picks another, and a non-30000 one prints a warning).
- `--dataset`: dataset root containing `sparse/0` and the image folders.
- `--images`, `--resolution` (INRIA `-r`), `--white-background`: default to the model's `cfg_args`.
- `--llffhold` (default 8): every n-th image is a test image.
- `--frame`: rotate the dataset cameras into the model's frame when a trainer exported the
  model with other axes, e.g. `--frame -x,-z,-y` or `--frame auto` (fit against COLMAP
  points3D). potr warns when the model and the cameras look rotated relative to each
  other. Default: the frame that `prune` / `compact` / `encode` recorded in the model's
  `cfg_args` sidecar, else `identity` (D-FRAME).
- `--q`: the quality parameter in [0, 1] from which all Table II hyperparameters derive
  (default 0.5). Lower q means a smaller file and lower quality. Individual values such as
  `--delta-mse-max`, `--lambda` and `--alpha` override it.
- `--iterations`: pruning iterations of `encode` (default 48; `prune` has its own iteration option, see `--help`).
- `--eval`, `--lpips`: evaluate the encoded model on the test views, with or without LPIPS.

LPIPS needs converted weights: run `scripts/fetch_lpips_weights.py` once; it writes
`data/weights/lpips_vgg.bin`.

## How it works

POTR is a pipeline over a finished model and its training cameras.

1. **Render.** A tile-based rasterizer that matches the INRIA reference: EWA projection,
   front-to-back α-blending, SH degree 3. It runs as WGSL compute shaders in `potr-render`.
2. **Importance** (Sec. IV-A). For each splat, the mean over cameras of the
   transmittance-weighted opacity it contributes to the image.
3. **Removal cost** (Sec. IV-B). A second GPU pass replays each pixel's compositing and
   computes, for every splat, how much the image MSE would grow if that splat were removed.
4. **Iterative pruning** (Sec. IV-C). Over 48 iterations, the splats with the lowest
   removal cost are removed until each iteration's share of the importance budget is
   spent. Costs and importances are recomputed after every step.
5. **SH energy compaction** (Sec. IV-D). A per-splat weighted ridge regression in YCoCg
   moves SH energy into few coefficients, so most AC coefficients quantize to zero.
6. **Codec** (Sec. IV-E). Uniform quantization per attribute, positions in an octree,
   property-contiguous serialization, then zstd level 22.
7. **POTR-FT** (Sec. IV-F). Two cycles of decode, 500 iterations of INRIA-style
   fine-tuning (L1 + SSIM, fresh Adam, no densification) and re-encode.

All quality knobs derive from the single `q` (Table II of the paper). Anything the paper
leaves open is an explicit, configurable choice in [docs/decisions.md](docs/decisions.md).

## Results

Tanks & Temples, mean over Truck and Train (ours / paper):

| Method | PSNR | SSIM | LPIPS | Size (MB) | Splats (k) |
|---|---|---|---|---|---|
| Baseline | 23.39 / 23.36 | 0.841 / 0.838 | 0.183 / 0.186 | 442 | 1,784 |
| POTR (q = 0.35) | 23.30 / 23.27 | 0.835 / 0.834 | 0.190 / 0.191 | 11.9 / 11.3 | 689 / 690 |
| POTR-FT | 23.37 / 23.34 | 0.838 / 0.837 | 0.188 / 0.189 | 10.2 / 9.36 | 601 / 594 |

All four datasets, with the per-dataset q and the known gaps, are in
`docs/results/m7/table1.md`. Known deviations: quantization costs less quality here than in
the paper, the AC coefficients take about 30 % more bytes than Table IV, and our
NeRF-Synthetic baseline is 33.33 dB against the paper's 33.79 (see
[docs/HANDOFF.md](docs/HANDOFF.md)). The `.potr` size depends on zstd, and encoding is
slow at level 22: `--zstd-level 17` is about 0.8 % larger and half the time.

Re-running the experiments: `scripts/m5_runs.sh`, `scripts/m6_runs.sh`, `scripts/m7_runs.sh`
and `scripts/m7_table.py`. Plots: `scripts/plot_prune_sweep.py`, `scripts/plot_compact_sweep.py`.

## Repository layout

| Path | Contents |
|---|---|
| `crates/potr-render` | Headless wgpu context, rasterizer (forward and backward), removal-cost and importance passes, metrics. |
| `crates/potr-io` | PLY, COLMAP, `cameras.json`, NeRF-Synthetic and image loading. |
| `crates/potr-codec` | Pruning controller, SH compaction, quantization, octree, bitstream, decoder. |
| `crates/potr-train` | Fine-tuning loop for POTR-FT. |
| `crates/potr-cli` | The `potr` binary. |
| `scripts/` | Setup, data download, experiment runs and plots. |
| `docs/` | `HANDOFF.md` (state), `decisions.md` (interpretations), `results/`. |
| `third_party/` | Notes on the Brush upstream the rasterizer derives from. |

## Testing

```bash
cargo test --workspace --release
```

After any renderer change, re-run the Truck eval and confirm PSNR 24.989 and SSIM 0.8750.
The render checksum is `069f6503d2ae57d1` on an RX 6600 and `212c7ba5a53c155c` on an
RTX 3060; PSNR should not move by more than about 1e-3 dB between GPUs.

## Documentation

- [SPEC.md](SPEC.md): what is built, the equation-to-module map and the milestones.
- [docs/decisions.md](docs/decisions.md): every interpretation and project choice.
- [docs/HANDOFF.md](docs/HANDOFF.md): current state, verified numbers, open items.
- [docs/examples.md](docs/examples.md): downloading the evaluation data and a worked Truck example.

## Contributing

Read `docs/HANDOFF.md`, `SPEC.md` and `docs/decisions.md` first. Phase 1 is reproduction
only: do not make changes that alter results, and log every new interpretation in
`docs/decisions.md`.

## License and acknowledgements

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The rasterizer derives from
[Brush](https://github.com/ArthurBrussee/brush) (Apache-2.0). The rendering rules follow the
INRIA 3D Gaussian Splatting reference rasterizer (Kerbl et al., SIGGRAPH 2023); no INRIA
source code is included. This is an independent re-implementation. The official code is at
[IDLabMedia/POTR](https://github.com/IDLabMedia/POTR).
