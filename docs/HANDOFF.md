# Handoff: project state as of 2026-12-07 (evening, cloud box)

This file lets a new session (on a cloud GPU box, for example) continue the work
without the original conversation. Read it after `CLAUDE.md`, `SPEC.md` and
`docs/decisions.md`.

## What this project is

A faithful, CUDA-free re-implementation of **POTR: Post-Training 3DGS Compression**
(Ramlot et al., arXiv 2601.14821, IEEE TCSVT 2026). It is written in Rust with wgpu
on the Vulkan backend and runs headless. Phase 1 reproduces the paper's Table I
(POTR and POTR-FT). Phase 2, making it faster and better, starts only after that.
The official code (github.com/IDLabMedia/POTR) was still "coming soon" on
2026-12-05. Re-check it, because any decision in `docs/decisions.md` that is only an
interpretation should switch to its exact behaviour.

## Decisions made with the user (planning session, 2026-12-05)

| Topic | Decision |
|---|---|
| Scope | Everything in the paper, POTR-FT included. No improvements until Table I matches. |
| Stack | Rust + wgpu (Vulkan only, headless). The rasterizer was ported from Brush into our own WGSL; Brush is not a dependency. Apache-2.0. |
| Training tool | The user trains their own models with spirula-studio. It is a source of input PLYs only, not a code base: its trainer and renderer are not INRIA 3DGS, and it is GPL-3.0. |
| Inputs | POTR takes a PLY plus its cameras. POTR-FT and evaluation also need the dataset images. |
| Output | Our own `.potr` bitstream, plus PLY/SPZ export. |
| Gaps in the paper | Each choice is logged in `docs/decisions.md` and exposed as a config option, then tuned against the paper's figures and tables. |
| Validation | INRIA pretrained models. Truck first, then all four datasets. |
| Working method | **Subagent-driven development**: an implementer subagent per milestone, working from a self-contained brief, then an independent reviewer subagent. The main session coordinates and verifies. |

## Milestones (see SPEC.md for the exit criteria)

| # | Milestone | Status (2026-12-07, cloud box) |
|---|---|---|
| 1 | Render parity | **Done, reviewed, committed** |
| 2 | Removal cost (eqs. 8–11) and importance (eqs. 6–7) | **Done, reviewed, committed** |
| 3 | Iterative pruning (eqs. 12–15) | **Done, reviewed** (pass; 2 small fixes applied). Uncommitted |
| 4 | SH energy compaction (eqs. 16–21) | **Done, reviewed, fixes verified** (D-W `pixels`, D-PAR `unweighted-nodc`). Uncommitted |
| 5 | Codec (quant, octree, bitstream, zstd, decoder) | **Done, reviewed, fixes verified** (decoder hardening, bulk zstd default + `--zstd-mode`, encode sidecars). Uncommitted |
| 6 | POTR-FT (backward pass, fine-tune loop) | **Done, reviewed: pass** (backward matches INRIA's CUDA rasterizer on a full Truck view to ≤ 1.5e-3 rel L2). T&T FT deltas −13.6% MB / +0.07 dB vs paper −17.2% / +0.07. Uncommitted |
| 7 | All four datasets, full Table I, LPIPS | **Done, reviewed, fixes verified** (review caught the 7k-iteration ship model; NS redone at q 0.30; D-ITER guard). `docs/results/m7/table1.md`. **Phase 1 complete** |

### Key verified numbers

- **Table I (M7, `docs/results/m7/table1.md`)**, means over scenes, ours / paper
  (PSNR, SSIM, LPIPS, MB, k splats). q per dataset by D-QDATASET (match the paper's
  ΔPSNR from baseline): T&T 0.35, 360 0.30, DB 0.55, NS 0.30. Headline view in table1.md:
  quality at the paper's size (T&T 23.29 @11.3 MB, 360 27.27 @26.0, DB 29.33 @16.5, NS Δ −0.28 @3.48).
  - T&T: base 23.39/.841/.183/442/1,784 vs 23.36/.838/.186; POTR 23.30/.835/.190/11.9/689
    vs 23.27/.834/.191/11.3/690; FT 23.37/.838/.188/10.2/601 vs 23.34/.837/.189/9.36/594.
  - 360: base 27.49/.822/.205; POTR 27.13/.811/.219/20.1/1,306 vs 27.08/.806/.226/26.0/1,500;
    FT 27.36/.818/.213/16.1/1,069 vs 27.20/.808/.223/21.3/1,285.
  - DB: base 29.52/.902/.243; POTR 29.39/.898/.252/19.3/828 vs 29.31/.897/.253/16.5/785;
    FT 29.48/.903/.248/14.5/636 vs 29.44/.902/.250/11.8/585.
  - NeRF-Synthetic (own INRIA-trained models, baseline 33.33 vs paper 33.79; compare
    deltas): POTR −0.44 dB, 3.60 % size, 46 % splats vs −0.45 / 4.87 % / 53 %; FT −0.35 /
    2.84 % / 37 % vs −0.42 / 3.93 % / 44 %.
- **LPIPS (D-LPIPS):** wgpu VGG port; vs lpipsPyTorch f32 ≤ 2.1e-8 per image (Truck),
  vs INRIA's own metrics.py output (NS chair, TF32) ≤ 2.5e-6.
- **NeRF-Synthetic loader (D-BLENDER):** all 8 INRIA-trained scenes match the trainer's
  results.json to |ΔPSNR| ≤ 7e-6 dB, |ΔSSIM| ≤ 2e-6, |ΔLPIPS| ≤ 4e-6.

- **Render parity:** Truck 24.989 / 0.8750, Train 21.789 / 0.8073 (T&T 23.39 vs paper
  23.36). Checksums: RX 6600 Truck `069f6503d2ae57d1`; RTX 3060 (driver 580.95 and
  580.196) Truck `212c7ba5a53c155c`, Train `5ba74d7f890fa799`.
- **Mip-NeRF 360 baseline (D-EVAL360):** evaluate from full-res `images` downsampled by
  the loader (`--images images --resolution 4` outdoor, `2` indoor). 9-scene mean
  27.493 / 0.8222 vs Table I 27.47 / .821; Bicycle 25.462 / 0.7748 vs Table III 25.46 /
  .775. `images_N` gives 27.338. Per scene: `docs/results/m7_protocol_360.txt`.
- **Pruning (M3):** Truck q = 0.5 → 945,638 splats on the RTX 3060 (945,986 on the RX
  6600; subgroup-size f32 pre-aggregation, D-ATOM), test 24.954 / 0.8728 on both.
  Bicycle q calibration: q = 0.443 → 2,656,822 splats with the full-res/4 protocol
  (paper 2,656k; `data/pruned/bicycle_q0443_full.ply`); 2,657,326 with images_4.
  The Garden 10^-10.5 "795 s/iteration" was one 37,692 s iteration while the old PC
  slept; not a code problem.
- **SH compaction (M4):** Truck q = 0.5: AC non-zero 4.2× fewer, 24.954 → 24.921.
  Bicycle Table III step (RGB) −0.016 dB vs paper −0.02. See `docs/results/m4/README`.
- **Codec (M5), q = 0.5 / 0.443 (final M5 runs; see `docs/results/m5/README`):**
  - T&T: Truck 16.72 MB / 945.6k / 24.918, Train 13.38 MB / 616.1k / 21.769; average
    15.05 MB / 781k / 23.34 vs paper POTR 11.3 MB / 690k / 23.27 (we sit at a higher
    quality/size point; q per dataset is milestone 7).
  - Bicycle Table III (ours vs paper): quant 427.1 (709.2 at 16-bit planes) vs 715.5 MB;
    +zstd 177.4 vs 189.3; +pruning 82.39 MB / 25.357 vs 91.44 / 25.05; +SH 55.94 /
    25.341 vs 57.40 / 25.03; +YCoCg 42.93 / 25.333 vs 41.53 / 25.01. Table IV B/splat:
    pos 3.33/3.58, scale 2.50/2.40, opacity 0.33/0.72, rot 3.25/3.29, DC 2.20/2.24,
    AC 3.99/3.03.
  - Round trip decode(encode(x)) is bit-exact (decoded PLY `cmp`-identical).

## Open items and known issues

1. **D-QGAP:** quantization costs the paper 0.36 dB on Bicycle, us 0.06. Per-attribute
   ablation: opacity −0.044, AC −0.010, the rest ≈ 0. Best (unproven) candidate: an
   octree depth cap ≈ 16 (−0.32 on Bicycle, −0.05 on Truck), but it contradicts the
   paper's larger position bytes. No default change.
2. **AC bytes 32% above Table IV** after the D-PAR fix (unweighted-nodc removes fewer
   columns; Truck Fig. 9 point reaches 8.1× instead of 10×). Trade-off accepted for
   now; revisit with milestone 7 q tuning.
3. **T&T size:** at q = 0.5 we are 33% larger and 0.07 dB better than Table I. Tune q
   per dataset in milestone 7 (the paper does the same, V-A-3).
4. **Subgroup aggregation is slower after the WGSL-uniformity fix** (D-ATOM; unchanged).
5. **NeRF-Synthetic models** are not in INRIA's `models.zip`. Decided with the user:
   train them once with INRIA's CUDA trainer on this box (D-NERFSYNTH). Done
   (`docs/results/nerfsynth/README`, commit 472689c, torch 2.1.2+cu121): mean 288k
   splats / 71.4 MB / 33.33 / .9695 / .0303 vs Table I baseline 289k / 71.8 / 33.79 /
   .970 / .030. The 0.46 dB PSNR gap is not explained by the paper's text (our
   number resembles commonly quoted original-3DGS NeRF-Synthetic results, ~33.3 —
   unchecked recollection); compare NeRF-Synthetic POTR rows as deltas from the
   baseline.
6. **LPIPS** (VGG): done in milestone 7 (D-LPIPS).
7. **zstd level 22 dominates encode time** (50–450 s); level 17 is +0.8% size at half
   the time (D-ZSTD).
8. **Machine:** `unattended-upgrades` replaced the NVIDIA userspace driver mid-session
   once (module/library mismatch → silent llvmpipe). `potr` now refuses CPU adapters
   (D-ADAPTER). Holding the NVIDIA packages was not done (needs the user). `/tmp` is
   wiped at boot: keep results under `docs/results/` or `data/`.
9. **Model iteration (D-ITER):** the first M7 ship runs used iteration_7000 (ship was still
   training); fixed and rerun. Now a non-30000 highest iteration warns; `--iteration N`
   forces one. With the right model ship POTR is ordinary (−0.22 dB at q 0.4); its SH
   compaction step is very sensitive to D-W (pixels −0.49, max −1.28, none −4.06 dB).

## Environment notes

- **Original dev box:** Windows 11, AMD RX 6600 8 GB, Ryzen 5 5600, 16 GB RAM, no
  Visual Studio.
  - **Toolchain:** builds with the `stable-x86_64-pc-windows-gnullvm` toolchain, set
    as a rustup override, linking with llvm-mingw (`C:\Users\cooler\tools\llvm-mingw\bin`
    must be on PATH; see `.cargo/config.toml` and D-TOOLCHAIN). Not needed on Linux.
  - **Driver bug:** the AMD driver with naga 26 sign-extends `i64(u32)` for values
    ≥ 2^31. It is worked around in the removal shader; keep the workaround.
- **Crate downloads:** on that network they needed `CARGO_HTTP_CHECK_REVOKE=false`.
  Probably not needed elsewhere.
- **Current cloud box:** Ubuntu 22.04, RTX 3060 12 GB, driver 580.196, 9 cores, 49 GB
  RAM. Set up with `scripts/setup_linux.sh` (libvulkan1 loader was missing; the NVIDIA
  ICD alone is not enough), then `scripts/fetch_data.sh`. Agents build with separate
  `CARGO_TARGET_DIR`s so long runs never see a rebuilt binary.
- **Linux / cloud GPU:**
  - **Vulkan inside the container:** wgpu needs a working Vulkan ICD. On NVIDIA
    containers set `NVIDIA_DRIVER_CAPABILITIES=all` (or at least `graphics,compute,utility`)
    and install `libvulkan1` and `vulkan-tools`. Then check that `vulkaninfo --summary`
    lists the GPU, not just llvmpipe.
  - **First checks:** run `cargo run --release -- info`. Then run
    `cargo test --workspace --release` and the Truck parity eval, which must give the
    numbers above. The checksum may differ on another GPU vendor; the PSNR should not
    move by more than about 1e-3 dB.
- **Data:** run `scripts/fetch_data.sh`. It downloads everything into `data/`, which is
  gitignored, using the layout the code expects:
  - `data/models/<scene>/` (INRIA pretrained)
  - `data/tandt/{truck,train}`
  - `data/db/{drjohnson,playroom}`
  - `data/360/<scene>` (Mip-NeRF 360)
- **Paper:** the PDF and its extracted text are not in git (copyright). The fetch
  script downloads the arXiv PDF and, if `pdftotext` is available, writes
  `docs/reference/potr.txt`. Subagent briefs refer to that file.

## Commands

```
potr info
potr render  --model <dir|ply> --cameras <colmap dir|cameras.json> [--images <dir>] --out <dir>
potr eval    --model data/models/truck --dataset data/tandt/truck
potr removal-cost --model data/models/truck --dataset data/tandt/truck [--out stats.bin|csv]
potr prune   --model data/models/truck --dataset data/tandt/truck --out data/pruned/truck_q05.ply --q 0.5 [--stats s.csv]
potr prune-sweep ...   (see --help; plot with scripts/plot_prune_sweep.py)
```

## Data after the cloud box was retired (2026-12-09)

The cloud box was deleted. Everything is re-downloadable with `scripts/fetch_data.sh`
(datasets, INRIA models), `scripts/fetch_lpips_weights.py` (LPIPS) and the NeRF-Synthetic
dataset link in `docs/results/nerfsynth/README`, except our INRIA-trained NeRF-Synthetic
models: they are on the GitHub release `data-nerfsynth-models` (restore instructions and
sha256 in that README). Pruned/encoded/scratch outputs were not kept; all reported numbers,
CSVs and logs are in `docs/results/`.

## On-disk layout of the old cloud box (historical)

- `/root/potrgs/data/` (68 GB): datasets, INRIA models, `models_nerfsynth/` (our
  INRIA-trained NeRF-Synthetic models), `pruned/`, `encoded/`, `weights/` (LPIPS).
- `/root/inria-3dgs/`: INRIA trainer at 472689c + venv (torch 2.1.2+cu121, local
  CUDA 12.1 nvcc) used for D-NERFSYNTH and LPIPS validation.
- `/root/potrgs-m7-scratch/`: all milestone 7 encodes/FT outputs and logs behind
  `docs/results/m7/` (2.4 GB). `/root/potrgs-m{5,6,7}review/`, `-m6-scratch/`:
  reviewers' scratch. `/root/potrgs-*-target/`: per-agent cargo target dirs
  (deletable). `/tmp` is wiped at boot: never keep results there.

## Next steps, in order

1. Milestone 5: done. Known: sizes carry ±1–2% libzstd level-22 noise (Bicycle 42.93 vs 43.86 MB for two statistically identical prunes; the zstd 1.4.8 CLI gives 42.99 vs 43.12; D-ZSTD); `prune`/`compact` sidecars still copy the source `cfg_args` instead of recording `--images/--resolution`.
2. Milestone 6: done (see `docs/results/m6/README`).
3. Milestone 7: done (unreviewed); next: independent review, then Phase 2 decisions.
