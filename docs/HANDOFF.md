# Handoff: project state as of 2026-12-07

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

| # | Milestone | Status |
|---|---|---|
| 1 | Render parity: workspace, headless Vulkan, INRIA-exact rasterizer, I/O, `render`/`eval` | **Done, reviewed, committed** |
| 2 | Removal-cost (ΔMSE, eqs. 8–11) and importance (eqs. 6–7) passes | **Done, reviewed, committed** |
| 3 | Iterative pruning controller (eqs. 12–15), `prune` / `prune-sweep` | **Implemented, not reviewed** (the implementer was stopped while waiting on its last runs); committed as WIP |
| 4 | SH energy compaction (eqs. 16–21) | Not started |
| 5 | Codec: quantization, octree, serialization, zstd, decoder | Not started |
| 6 | POTR-FT: backward pass, INRIA-exact fine-tune loop | Not started |
| 7 | All four datasets, full Table I, LPIPS | Not started |

### Key verified numbers

- **Render parity (milestone 1)**:

  | Scene | PSNR / SSIM | Render checksum |
  |---|---|---|
  | Truck | 24.989 / 0.8750 | `069f6503d2ae57d1` |
  | Train | 21.789 / 0.8073 | `79f54b6e59999374` |

  The T&T average of **23.39** matches the POTR paper's Table I baseline of 23.36.
  The INRIA metrics were re-implemented in torch, and they agree with ours.
- **Removal cost (milestone 2)**: matches a brute-force removal to ≤ 7e-5 relative on
  real Truck splats (pixels where the early stop moves are masked out). It is
  deterministic: two runs are byte-identical.
  - Truck: 2,541,226 splats, 1,766,082 of them below 10^-9.8. One pass over 219
    views takes about 7.5 s on an RX 6600.
- **Pruning (milestone 3, unreviewed)**; raw data in `docs/results/m3/`:
  - **Truck, q = 0.5, 48 iterations:**

    | | Before | After |
    |---|---|---|
    | Splats | 2,541,226 | 945,986 (62.8 % removed) |
    | Test PSNR | 24.989 | 24.954 |
    | Test SSIM | 0.8750 | 0.8728 |

    It took 267 s, about 5.5 s per iteration on an RX 6600.
  - **Truck sweep** (`truck_sweep_48.csv` and `.png`): 51.8 % of splats removed costs
    -0.004 dB, and 83.6 % costs -0.65 dB. This matches Fig. 8's "first ~40 % removed
    quasi-losslessly".
  - **Garden** (no ground-truth images locally; the comparison is against the original
    model's renders): the sweep and the iteration-count study are done. More
    iterations give a better trade-off, as in Fig. 12. **Anomaly to investigate:**
    the ΔMSE_MAX = 10^-10.5 run took 38,164 s (795 s per iteration) against about 8 s
    per iteration for the other runs. The likely causes are memory pressure (16 GB of
    RAM, about 2.1 GB of c_t, the per-camera lists) or the machine sleeping. Check it
    before trusting timings.
  - **Bicycle q calibration** (Table III: "+Pruning" goes 6,132k → 2,656k): **not
    done**. Only the unpruned row exists in `bicycle_q_16.csv`.

## Open items and known issues

1. **Review milestone 3.** Check the controller against eqs. 12–15 and D-M, D-SEL,
   D-ZEROI, D-EARLYSTOP, D-RETAIN, D-MSEMEAS, D-SWEEP and D-NOIMG. Find the cause of
   the Garden 10^-10.5 slowdown, then run the Bicycle q calibration.
2. **Subgroup aggregation is slower after the WGSL-uniformity fix.** The removal kernel
   now takes 16.8 ms per Truck view, against 12.0 ms before. The plain-atomics path
   takes 12.9 ms but changes the last bits of the results. Not decided yet (see
   D-ATOM).
3. **D-W (milestone 4) is the riskiest interpretation.** Taken literally, the
   importance weights in eqs. 20–21 are ~1e-6, which would zero out every AC
   coefficient. Normalisation is therefore assumed, by default the per-splat maximum.
   Calibrate it against Fig. 9 and Table III.
4. **NeRF-Synthetic models are not in INRIA's pretrained `models.zip`.** The paper
   trained them itself with the original 3DGS configuration. We have no full trainer:
   POTR-FT only fine-tunes. Decide with the user how to produce them before
   milestone 7. Options: add densification to our trainer, use INRIA's CUDA trainer
   once on an NVIDIA box, or skip that dataset.
5. **LPIPS** (VGG, as in INRIA's metrics) is still to be done in milestone 7.

## Environment notes

- **Original dev box:** Windows 11, AMD RX 6600 8 GB, Ryzen 5 5600, 16 GB RAM, no
  Visual Studio.
  - **Toolchain:** builds with the `stable-x86_64-pc-windows-gnullvm` toolchain, set
    as a rustup override (see `.cargo/config.toml` and D-TOOLCHAIN). Not needed on
    Linux.
  - **Driver bug:** the AMD driver with naga 26 sign-extends `i64(u32)` for values
    ≥ 2^31. It is worked around in the removal shader; keep the workaround.
- **Crate downloads:** on that network they needed `CARGO_HTTP_CHECK_REVOKE=false`.
  Probably not needed elsewhere.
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

## Next steps, in order

1. Review milestone 3 with a reviewer subagent, fix its findings, finish the Bicycle
   calibration, and commit.
2. Milestone 4: SH compaction on the CPU, using rayon and f64.
3. Milestone 5: the codec.
4. Milestone 6: POTR-FT.
5. Milestone 7: all datasets, after resolving open item 4 with the user.
