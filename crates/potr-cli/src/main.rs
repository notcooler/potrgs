//! `potr`: POTR 3DGS compression (Vulkan). `info`, `render`, `eval`, `removal-cost`,
//! `prune`, `prune-sweep`, `compact`, `compact-sweep`, `encode`, `decode`, `export`,
//! `finetune`, `finetune-encode`, `grad-check`.

mod compact_cmd;
mod encode_cmd;
mod finetune_cmd;
mod prune_cmd;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::time::Instant;

use potr_io::{
    colmap_views_with_images, json_views, llff_split, read_ply,
    save_png, Resolution, SplitKind, View,
};
use potr_render::metrics::{psnr, quantize_u8, ssim};
use potr_render::removal::{PdForm, RemovalOptions, RemovalPass, TargetSource};
use potr_render::{
    removal_costs, render_targets, ForwardState, GpuContext, GpuSplats, RenderOptions, Renderer,
};

#[derive(Parser)]
#[command(
    name = "potr",
    version = env!("POTR_BUILD_VERSION"),
    about = "POTR post-training 3DGS compression (Vulkan / wgpu)"
)]
struct Cli {
    /// For an INRIA model folder: use point_cloud/iteration_N instead of the highest
    /// saved iteration (D-ITER).
    #[arg(long, global = true)]
    iteration: Option<u64>,
    #[command(subcommand)]
    command: Command,
}

/// `--iteration` (global flag), read by [`load_model`].
static MODEL_ITERATION: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();

#[derive(Subcommand)]
enum Command {
    /// Print the Vulkan adapter and the optional features it exposes.
    Info,
    /// Render a model from a set of cameras to PNGs.
    Render {
        /// INRIA PLY, or an INRIA model folder (uses the highest iteration).
        #[arg(long)]
        model: PathBuf,
        /// COLMAP dataset / sparse model directory, or an INRIA cameras.json.
        #[arg(long)]
        cameras: PathBuf,
        /// Image folder used to determine the render size (INRIA resolution rules).
        /// Defaults to `<cameras>/images` for a COLMAP dataset root.
        #[arg(long)]
        images: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "test")]
        split: SplitKind,
        /// INRIA -r: -1 (auto, cap width at 1600), 1/2/4/8 (factor) or a target width.
        #[arg(long, allow_hyphen_values = true)]
        resolution: Option<i64>,
        /// White background (default: from cfg_args, else black).
        #[arg(long)]
        white_background: bool,
        /// Every n-th view (sorted by name) is a test view.
        #[arg(long, default_value_t = 8)]
        llffhold: usize,
        #[command(flatten)]
        frame: FrameArgs,
    },
    /// Evaluate a model on the test views of a COLMAP dataset (PSNR / SSIM).
    Eval {
        /// INRIA PLY, INRIA model folder (highest iteration) or `.potr` (decoded in
        /// memory; settings from its `.cfg_args` sidecar if present).
        #[arg(long)]
        model: PathBuf,
        /// Dataset root with sparse/0 and the image folders.
        #[arg(long)]
        dataset: PathBuf,
        /// Image folder name inside the dataset (default: cfg_args `images`, else `images`).
        #[arg(long)]
        images: Option<String>,
        /// INRIA -r (default: cfg_args `resolution`, else -1).
        #[arg(long, allow_hyphen_values = true)]
        resolution: Option<i64>,
        /// White background (default: from cfg_args, else black).
        #[arg(long)]
        white_background: bool,
        /// Compute metrics on float renders instead of 8-bit PNG-quantized renders.
        #[arg(long)]
        no_quantize: bool,
        #[arg(long, default_value_t = 8)]
        llffhold: usize,
        /// Also write the renders (and ground truths) as PNGs here.
        #[arg(long)]
        save_renders: Option<PathBuf>,
        #[command(flatten)]
        lpips: LpipsArgs,
        /// Per-view metrics CSV (name,psnr,ssim[,lpips]).
        #[arg(long)]
        per_view: Option<PathBuf>,
        #[command(flatten)]
        frame: FrameArgs,
    },
    /// LPIPS (VGG, as INRIA's metrics.py) between same-named PNGs of two folders.
    Lpips {
        #[arg(long)]
        renders: PathBuf,
        #[arg(long)]
        gt: PathBuf,
        /// Converted weights (scripts/fetch_lpips_weights.py).
        #[arg(long, default_value = potr_render::lpips::DEFAULT_WEIGHTS)]
        weights: PathBuf,
        /// Per-image CSV (name,lpips).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Per-splat removal cost ΔMSE_k (eqs. 8-11) and importance I_k (eqs. 6-7) over
    /// the training views (D-CAMS), with c_t = the model's own render (D-ETA).
    RemovalCost {
        /// INRIA PLY, or an INRIA model folder (uses the highest iteration).
        #[arg(long)]
        model: PathBuf,
        /// Dataset root with sparse/0 and the image folders.
        #[arg(long)]
        dataset: PathBuf,
        /// Image folder name inside the dataset (default: cfg_args `images`, else `images`).
        #[arg(long)]
        images: Option<String>,
        /// INRIA -r (default: cfg_args `resolution`, else -1).
        #[arg(long, allow_hyphen_values = true)]
        resolution: Option<i64>,
        /// White background (default: from cfg_args, else black).
        #[arg(long)]
        white_background: bool,
        #[arg(long, default_value_t = 8)]
        llffhold: usize,
        /// Write per-splat ΔMSE and I_k: `.csv` (index,delta_mse,importance) or binary
        /// (magic "POTRRC01", u64 n, f64 delta_mse[n], f64 importance[n], little-endian).
        #[arg(long)]
        out: Option<PathBuf>,
        /// c_t from another model's renders instead of the model's own (D-ETA default).
        #[arg(long)]
        target_model: Option<PathBuf>,
        /// PD evaluation: `suffix` (back-to-front, default) or `paper` (eq. 9 literally).
        #[arg(long, default_value = "suffix")]
        form: String,
        /// Disable subgroup pre-aggregation of the atomic adds.
        #[arg(long)]
        no_subgroup: bool,
        /// Use the two-u32 atomics fallback even if native i64 atomics exist.
        #[arg(long)]
        u32_atomics: bool,
        #[command(flatten)]
        frame: FrameArgs,
    },
    /// Iterative pruning (Sec. IV-C, eqs. 12-15) against the input model's own renders
    /// on the training views; writes the pruned model as an INRIA PLY.
    Prune {
        #[command(flatten)]
        scene: prune_cmd::SceneArgs,
        /// Output PLY (INRIA layout).
        #[arg(long)]
        out: PathBuf,
        /// Quality parameter: ΔMSE_MAX = 10^(-8.8 - 2q) (Table II).
        #[arg(long, default_value_t = 0.5)]
        q: f64,
        /// Explicit ΔMSE_MAX (overrides --q).
        #[arg(long)]
        delta_mse_max: Option<f64>,
        /// Number of pruning iterations (Table II: 48).
        #[arg(long, default_value_t = prune_cmd::DEFAULT_ITERS)]
        iterations: u32,
        /// Per-iteration statistics CSV.
        #[arg(long)]
        stats: Option<PathBuf>,
    },
    /// Fig. 8 / Fig. 12 curves: prune the original model once per (iterations,
    /// ΔMSE_MAX) pair and report % removed, test PSNR (vs ground truth and vs the
    /// original model's renders) and train MSE vs c_t.
    PruneSweep {
        #[command(flatten)]
        scene: prune_cmd::SceneArgs,
        /// log10 ΔMSE_MAX values: "start:end:step" or a comma-separated list.
        #[arg(long, default_value = prune_cmd::DEFAULT_SWEEP, allow_hyphen_values = true)]
        log10_delta_mse_max: String,
        /// Iteration counts (comma-separated), e.g. 1,4,8,16,32,48 for Fig. 12.
        #[arg(long, default_value = "48")]
        iterations: String,
        /// Output CSV (one row per run, plus the unpruned baseline).
        #[arg(long)]
        out: PathBuf,
        /// Skip SSIM (faster).
        #[arg(long)]
        no_ssim: bool,
    },
    /// SH energy compaction (Sec. IV-D, eqs. 16-21) of a (pruned) model; prints AC
    /// sparsity after quantization and optionally test metrics; writes an INRIA PLY.
    Compact {
        #[command(flatten)]
        scene: prune_cmd::SceneArgs,
        #[command(flatten)]
        opts: compact_cmd::CompactArgs,
        /// Output PLY (RGB SH; dequantized if --quantize).
        #[arg(long)]
        out: Option<PathBuf>,
        /// λ (default 10^-q, Table II).
        #[arg(long)]
        lambda: Option<f64>,
        /// α (default sigmoid(3q), Table II).
        #[arg(long)]
        alpha: Option<f64>,
        /// Importance normalisation: none | pixels | max | sum | mean (D-W).
        #[arg(long, default_value = "pixels")]
        weight_norm: potr_codec::WeightNorm,
        /// Quantize all attributes but positions (eq. 22, Table II SFs) in the output.
        #[arg(long)]
        quantize: bool,
        /// Report test PSNR / SSIM before and after.
        #[arg(long)]
        eval: bool,
    },
    /// Fig. 9: AC sparsity, mean |AC| and test PSNR/SSIM of the compacted and quantized
    /// model over a λ × α grid, plus the "no compaction" and "DC only" baselines.
    CompactSweep {
        #[command(flatten)]
        scene: prune_cmd::SceneArgs,
        #[command(flatten)]
        opts: compact_cmd::CompactArgs,
        /// log10 λ values: comma-separated values and/or "start:end:step" ranges.
        #[arg(long, default_value = "-2:5:0.5,1.1", allow_hyphen_values = true)]
        log10_lambda: String,
        /// α values (comma-separated). 1.0 = no parallel-column removal.
        #[arg(long, default_value = "1.0,0.9,0.7")]
        alpha: String,
        /// Importance normalisations to sweep (comma-separated; D-W).
        #[arg(long, default_value = "pixels")]
        weight_norm: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        no_ssim: bool,
        /// Skip the baselines (no compaction, DC only).
        #[arg(long)]
        no_baselines: bool,
        /// Skip the Table II point.
        #[arg(long)]
        no_table2: bool,
    },
    /// Encode a model (Fig. 2): prune → SH energy compaction → quantize → octree →
    /// serialize → zstd, writing a `.potr` bitstream.
    Encode(encode_cmd::EncodeArgs),
    /// Decode a `.potr` bitstream to an INRIA-layout PLY.
    Decode {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Export a `.potr` (decoded) or PLY as an INRIA-layout PLY (SPZ: not implemented).
    Export {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Fine-tune a model (PLY or .potr) with INRIA's training routine on the training
    /// views (no densification, no opacity reset): POTR-FT, Sec. IV-F.
    Finetune(finetune_cmd::FinetuneArgs),
    /// POTR-FT (Fig. 5): encode, then R_FT times decode -> fine-tune -> re-encode.
    FinetuneEncode(finetune_cmd::FinetuneEncodeArgs),
    /// Check the backward pass on a downscaled real view: CPU vs finite differences,
    /// GPU vs CPU.
    GradCheck(finetune_cmd::GradCheckArgs),
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"),
    )
    .init();
    let cli = Cli::parse();
    MODEL_ITERATION.set(cli.iteration).ok();
    match cli.command {
        Command::Info => info(),
        Command::Finetune(a) => finetune_cmd::finetune_cmd(a),
        Command::FinetuneEncode(a) => finetune_cmd::finetune_encode_cmd(a),
        Command::GradCheck(a) => finetune_cmd::grad_check_cmd(a),
        Command::Encode(a) => encode_cmd::encode_cmd(a),
        Command::Decode { input, out } => encode_cmd::decode_cmd(&input, &out),
        Command::Export { model, out } => {
            anyhow::ensure!(
                out.extension().is_some_and(|e| e.eq_ignore_ascii_case("ply")),
                "only PLY export is implemented (SPZ is not)"
            );
            encode_cmd::decode_cmd(&model, &out)
        }
        Command::Render {
            model,
            cameras,
            images,
            out,
            split,
            resolution,
            white_background,
            llffhold,
            frame,
        } => render(
            &model,
            &cameras,
            images.as_deref(),
            &out,
            split,
            resolution,
            white_background,
            llffhold,
            &frame,
        ),
        Command::Eval {
            model,
            dataset,
            images,
            resolution,
            white_background,
            no_quantize,
            llffhold,
            save_renders,
            lpips,
            per_view,
            frame,
        } => eval(EvalArgs {
            model: &model,
            dataset: &dataset,
            images,
            resolution,
            white: white_background,
            quantize: !no_quantize,
            llffhold,
            save: save_renders.as_deref(),
            lpips: lpips.weights_if_enabled(),
            per_view: per_view.as_deref(),
            frame,
        }),
        Command::Lpips {
            renders,
            gt,
            weights,
            out,
        } => lpips_dirs(&renders, &gt, &weights, out.as_deref()),
        Command::RemovalCost {
            model,
            dataset,
            images,
            resolution,
            white_background,
            llffhold,
            out,
            target_model,
            form,
            no_subgroup,
            u32_atomics,
            frame,
        } => {
            let form = match form.as_str() {
                "suffix" => PdForm::Suffix,
                "paper" => PdForm::PaperForward,
                f => bail!("unknown --form {f} (suffix | paper)"),
            };
            removal_cost(RemovalCostArgs {
                model: &model,
                dataset: &dataset,
                images,
                resolution,
                white: white_background,
                llffhold,
                out: out.as_deref(),
                target_model: target_model.as_deref(),
                form,
                subgroup: !no_subgroup,
                u32_atomics,
                frame,
            })
        }
        Command::Prune {
            scene,
            out,
            q,
            delta_mse_max,
            iterations,
            stats,
        } => prune_cmd::prune_cmd(prune_cmd::PruneArgs {
            scene,
            out,
            q,
            delta_mse_max,
            iterations,
            stats,
        }),
        Command::PruneSweep {
            scene,
            log10_delta_mse_max,
            iterations,
            out,
            no_ssim,
        } => prune_cmd::sweep_cmd(prune_cmd::SweepArgs {
            scene,
            log10_dmax: prune_cmd::parse_list_f64(&log10_delta_mse_max)?,
            iterations: iterations
                .split(',')
                .map(|v| v.trim().parse::<u32>().map_err(Into::into))
                .collect::<Result<Vec<_>>>()?,
            out,
            no_ssim,
        }),
        Command::Compact {
            scene,
            opts,
            out,
            lambda,
            alpha,
            weight_norm,
            quantize,
            eval,
        } => compact_cmd::compact_cmd(compact_cmd::CompactCmd {
            scene,
            opts,
            out,
            lambda,
            alpha,
            weight_norm,
            quantize,
            eval,
        }),
        Command::CompactSweep {
            scene,
            opts,
            log10_lambda,
            alpha,
            weight_norm,
            out,
            no_ssim,
            no_baselines,
            no_table2,
        } => compact_cmd::sweep_cmd(compact_cmd::SweepCmd {
            scene,
            opts,
            log10_lambda: compact_cmd::parse_values(&log10_lambda)?,
            alphas: alpha
                .split(',')
                .map(|v| v.trim().parse::<f64>().map_err(Into::into))
                .collect::<Result<Vec<_>>>()?,
            weight_norms: weight_norm
                .split(',')
                .map(|v| v.trim().parse())
                .collect::<Result<Vec<_>>>()?,
            out,
            no_ssim,
            no_baselines,
            no_table2,
        }),
    }
}

fn info() -> Result<()> {
    let ctx = GpuContext::new()?;
    let i = &ctx.adapter_info;
    println!("adapter:  {}", i.name);
    println!("type:     {:?}", i.device_type);
    println!("backend:  {:?}", i.backend);
    println!("driver:   {} ({})", i.driver, i.driver_info);
    println!("vendor:   0x{:04x}  device: 0x{:04x}", i.vendor, i.device);
    println!("optional features (requested if available, never required):");
    for (name, on) in ctx.caps.list() {
        println!("  {:<34} {}", name, if on { "yes" } else { "no" });
    }
    let l = &ctx.limits;
    println!("limits:");
    println!("  max_buffer_size                    {}", l.max_buffer_size);
    println!(
        "  max_storage_buffer_binding_size    {}",
        l.max_storage_buffer_binding_size
    );
    println!(
        "  max_compute_workgroup_storage_size {}",
        l.max_compute_workgroup_storage_size
    );
    println!(
        "  max_compute_invocations_per_wg     {}",
        l.max_compute_invocations_per_workgroup
    );
    println!(
        "  max_compute_workgroups_per_dim     {}",
        l.max_compute_workgroups_per_dimension
    );
    println!(
        "  timestamp period (ns)              {}",
        ctx.queue.get_timestamp_period()
    );
    Ok(())
}

fn load_model(path: &Path) -> Result<(potr_render::Splats, potr_io::ModelPaths)> {
    if encode_cmd::is_potr(path) {
        let t = Instant::now();
        let splats = encode_cmd::load_any(path)?;
        let bytes = std::fs::metadata(path)?.len();
        log::info!(
            "decoded {} ({} bytes = {:.3} MB, {} splats) in {:.2}s",
            path.display(),
            bytes,
            bytes as f64 / 1e6,
            splats.len(),
            t.elapsed().as_secs_f64()
        );
        // cfg_args / cameras.json sidecars written by `potr encode` (x.cfg_args).
        let (sc, sj) = potr_io::sidecar_paths(path);
        let cfg_args = if sc.is_file() {
            Some(potr_io::parse_cfg_args(&std::fs::read_to_string(&sc)?)?)
        } else {
            None
        };
        let paths = potr_io::ModelPaths {
            ply: path.to_path_buf(),
            cfg_args,
            cameras_json: sj.is_file().then_some(sj),
        };
        return Ok((splats, paths));
    }
    // --iteration applies to model folders only (derived PLYs, e.g. finetune-encode's
    // per-cycle models, are files).
    let it = MODEL_ITERATION.get().copied().flatten().filter(|_| path.is_dir());
    let paths = potr_io::resolve_model_iteration(path, it)?;
    let t = Instant::now();
    let splats = read_ply(&paths.ply)?;
    log::info!(
        "loaded {} ({} splats, SH degree {}) in {:.2}s",
        paths.ply.display(),
        splats.len(),
        splats.sh_degree,
        t.elapsed().as_secs_f64()
    );
    if let Some(cfg) = &paths.cfg_args {
        if let Some(d) = cfg.sh_degree {
            if d != splats.sh_degree {
                log::warn!(
                    "cfg_args sh_degree {d} differs from the PLY's degree {}",
                    splats.sh_degree
                );
            }
        }
    }
    Ok((splats, paths))
}

fn background(white_flag: bool, paths: &potr_io::ModelPaths) -> [f32; 3] {
    let white = white_flag
        || paths
            .cfg_args
            .as_ref()
            .and_then(|c| c.white_background)
            .unwrap_or(false);
    if white {
        [1.0; 3]
    } else {
        [0.0; 3]
    }
}

fn resolution_arg(cli: Option<i64>, paths: &potr_io::ModelPaths) -> Result<Resolution> {
    Resolution::from_arg(
        cli.or(paths.cfg_args.as_ref().and_then(|c| c.resolution))
            .unwrap_or(-1),
    )
}

#[allow(clippy::too_many_arguments)]
fn render(
    model: &Path,
    cameras: &Path,
    images: Option<&Path>,
    out: &Path,
    split: SplitKind,
    resolution: Option<i64>,
    white: bool,
    llffhold: usize,
    frame: &FrameArgs,
) -> Result<()> {
    let (splats, paths) = load_model(model)?;
    let res = resolution_arg(resolution, &paths)?;
    let mut views = if cameras.extension().is_some_and(|e| e == "json") {
        if images.is_none() {
            log::warn!(
                "rendering cameras.json without --images: views use the size stored in \
                 cameras.json (the full COLMAP size), not INRIA's training/eval resolution"
            );
        }
        llff_split(json_views(cameras, images, res)?, llffhold).select(split)
    } else if cameras.is_dir() && potr_io::is_blender(cameras) {
        // NeRF-Synthetic: the given split (images only set the render size).
        potr_io::dataset_split(cameras, "images", res, llffhold, background(white, &paths))?
            .select(split)
    } else if cameras.is_dir() {
        let img_dir = match images {
            Some(d) => d.to_path_buf(),
            None => cameras.join(
                paths
                    .cfg_args
                    .as_ref()
                    .and_then(|c| c.images.clone())
                    .unwrap_or_else(|| "images".into()),
            ),
        };
        llff_split(colmap_views_with_images(cameras, &img_dir, res)?, llffhold).select(split)
    } else {
        bail!("--cameras must be a COLMAP directory or a cameras.json file");
    };
    frame.apply(&splats, &paths, Some(cameras), views.iter_mut())?;
    std::fs::create_dir_all(out)?;

    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let gpu = GpuSplats::upload(&ctx, &splats)?;
    let opts = RenderOptions {
        background: background(white, &paths),
        ..Default::default()
    };
    for v in &views {
        let o = renderer.render(&ctx, &gpu, &v.camera, &opts)?;
        let p = out.join(format!("{}.png", v.name));
        save_png(&p, &o.rgb, o.width, o.height)?;
        println!(
            "{:<24} {}x{}  {} intersections  {}",
            v.name,
            o.width,
            o.height,
            o.num_intersections,
            fmt_time(&o)
        );
    }
    println!("wrote {} renders to {}", views.len(), out.display());
    Ok(())
}

fn fmt_time(o: &potr_render::RenderOutput) -> String {
    match o.gpu_time_ms {
        Some(g) => format!("gpu {g:.2} ms, wall {:.2} ms", o.wall_time_ms),
        None => format!("wall {:.2} ms", o.wall_time_ms),
    }
}

/// `--lpips` / `--lpips-weights` (D-LPIPS).
#[derive(clap::Args, Clone, Debug)]
pub struct LpipsArgs {
    /// Also compute LPIPS (VGG, as INRIA's metrics.py; D-LPIPS) on the test views.
    #[arg(long)]
    pub lpips: bool,
    /// Converted LPIPS-VGG weights (scripts/fetch_lpips_weights.py).
    #[arg(long, default_value = potr_render::lpips::DEFAULT_WEIGHTS)]
    pub lpips_weights: PathBuf,
}

impl LpipsArgs {
    pub fn weights_if_enabled(&self) -> Option<PathBuf> {
        self.lpips.then(|| self.lpips_weights.clone())
    }
}

/// `--frame` (D-FRAME): the model's axes relative to the COLMAP cameras.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct FrameArgs {
    /// Model frame relative to the dataset cameras (D-FRAME): `identity` (cameras
    /// unchanged), `auto` (fit against COLMAP points3D) or the signed COLMAP axis each
    /// model axis equals, e.g. `-x,-z,-y` for a y-up export. The cameras are rotated
    /// into the model frame. Default: the frame recorded in the model's cfg_args
    /// (`potr_frame`, written by prune / compact / encode), else identity. With COLMAP
    /// points3D a frame check warns when another rotation fits the model much better.
    #[arg(long, allow_hyphen_values = true)]
    pub frame: Option<potr_io::FrameSpec>,
    /// Set internally once the frame has been resolved and checked (finetune-encode
    /// runs several encodes): skips the frame check.
    #[arg(skip)]
    pub frame_resolved: bool,
}

impl FrameArgs {
    /// The frame to use: `--frame`, else the model's cfg_args `potr_frame`, else
    /// identity.
    pub fn spec(&self, paths: &potr_io::ModelPaths) -> Result<potr_io::FrameSpec> {
        if let Some(f) = &self.frame {
            return Ok(f.clone());
        }
        Ok(match potr_io::frame::from_cfg_args(paths.cfg_args.as_ref())? {
            Some(f) => {
                log::info!(
                    "frame {f} recorded in the cfg_args of {} (D-FRAME; --frame overrides)",
                    paths.ply.display()
                );
                f
            }
            None => potr_io::FrameSpec::Identity,
        })
    }

    /// Resolve the frame for the model (`splats`, `paths`) and the cameras of
    /// `dataset` (COLMAP root or sparse dir, cameras.json, NeRF-Synthetic root), run
    /// the frame check, and rotate `views`. Identity leaves the views untouched.
    pub fn apply<'a>(
        &self,
        splats: &potr_render::Splats,
        paths: &potr_io::ModelPaths,
        dataset: Option<&Path>,
        views: impl IntoIterator<Item = &'a mut View>,
    ) -> Result<()> {
        potr_io::frame::resolve_and_apply(
            &self.spec(paths)?,
            splats,
            dataset,
            !self.frame_resolved,
            views,
        )?;
        Ok(())
    }

    /// Resolve once (with the check) and pin the result, so later loads of the same
    /// scene apply it without re-checking.
    pub fn pin(
        &mut self,
        splats: &potr_render::Splats,
        paths: &potr_io::ModelPaths,
        dataset: Option<&Path>,
    ) -> Result<()> {
        if self.frame_resolved {
            return Ok(());
        }
        let m = potr_io::frame::resolve(&self.spec(paths)?, splats, dataset, true)?;
        self.frame = Some(m.map_or(potr_io::FrameSpec::Identity, potr_io::FrameSpec::Axes));
        self.frame_resolved = true;
        Ok(())
    }
}

/// Train/test views of `dataset` with the model's (or the flags') images folder,
/// resolution and background: NeRF-Synthetic or COLMAP (`potr_io::dataset_split`).
pub(crate) fn scene_split(
    dataset: &Path,
    images: Option<String>,
    resolution: Option<i64>,
    white: bool,
    llffhold: usize,
    paths: &potr_io::ModelPaths,
) -> Result<(potr_io::Split, String, Resolution, [f32; 3])> {
    let res = resolution_arg(resolution, paths)?;
    let images = images
        .or_else(|| paths.cfg_args.as_ref().and_then(|c| c.images.clone()))
        .unwrap_or_else(|| "images".into());
    let bg = background(white, paths);
    let split = potr_io::dataset_split(dataset, &images, res, llffhold, bg)?;
    Ok((split, images, res, bg))
}

struct EvalArgs<'a> {
    model: &'a Path,
    dataset: &'a Path,
    images: Option<String>,
    resolution: Option<i64>,
    white: bool,
    quantize: bool,
    llffhold: usize,
    save: Option<&'a Path>,
    lpips: Option<PathBuf>,
    per_view: Option<&'a Path>,
    frame: FrameArgs,
}

fn eval(a: EvalArgs) -> Result<()> {
    let (splats, paths) = load_model(a.model)?;
    let (mut split, images, res, bg) = scene_split(
        a.dataset,
        a.images,
        a.resolution,
        a.white,
        a.llffhold,
        &paths,
    )?;
    a.frame
        .apply(&splats, &paths, Some(a.dataset), split.train.iter_mut().chain(&mut split.test))?;
    let test: Vec<View> = split.test;
    anyhow::ensure!(!test.is_empty(), "no test views");
    println!(
        "model {}  splats {}  dataset {}  images {}  resolution {:?}  background {:?}  test views {}  train views {}",
        paths.ply.display(),
        splats.len(),
        a.dataset.display(),
        if potr_io::is_blender(a.dataset) { "(nerf-synthetic)" } else { images.as_str() },
        res,
        bg,
        test.len(),
        split.train.len()
    );
    if let Some(s) = a.save {
        std::fs::create_dir_all(s.join("renders"))?;
        std::fs::create_dir_all(s.join("gt"))?;
    }

    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let gpu = GpuSplats::upload(&ctx, &splats)?;
    let lpips = a
        .lpips
        .as_deref()
        .map(|p| potr_render::Lpips::from_file(&ctx, p))
        .transpose()?;
    let opts = RenderOptions {
        background: bg,
        ..Default::default()
    };
    // Warm-up (pipeline compilation, allocations).
    renderer.render(&ctx, &gpu, &test[0].camera, &opts)?;

    let (mut sum_psnr, mut sum_ssim, mut sum_lpips, mut sum_gpu, mut sum_wall) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut have_gpu_time = true;
    let mut rows = Vec::new();
    // FNV-1a over the raw f32 bits of every render: proves bit-identical output
    // across renderer refactors (the PSNR alone is quantized).
    let mut checksum: u64 = 0xcbf29ce484222325;
    for v in &test {
        let gt = potr_io::load_view_image(v)?;
        let o = renderer.render(&ctx, &gpu, &v.camera, &opts)?;
        for x in o.rgb.iter().chain(&o.final_t) {
            checksum = (checksum ^ x.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
        let img = if a.quantize {
            quantize_u8(&o.rgb)
        } else {
            potr_render::metrics::clamp01(&o.rgb)
        };
        let (w, h) = (v.camera.width as usize, v.camera.height as usize);
        let p = psnr(&img, &gt);
        let s = ssim(&img, &gt, w, h);
        let l = match &lpips {
            Some(l) => Some(l.distance(&ctx, &img, &gt, w as u32, h as u32)?),
            None => None,
        };
        sum_psnr += p;
        sum_ssim += s;
        sum_lpips += l.unwrap_or(0.0);
        sum_wall += o.wall_time_ms;
        match o.gpu_time_ms {
            Some(g) => sum_gpu += g,
            None => have_gpu_time = false,
        }
        println!(
            "{:<24} {}x{}  PSNR {:7.3}  SSIM {:.4}{}  {}",
            v.name,
            w,
            h,
            p,
            s,
            l.map_or(String::new(), |l| format!("  LPIPS {l:.4}")),
            fmt_time(&o)
        );
        rows.push((v.name.clone(), p, s, l));
        if let Some(dir) = a.save {
            save_png(
                &dir.join("renders").join(format!("{}.png", v.name)),
                &o.rgb,
                o.width,
                o.height,
            )?;
            save_png(
                &dir.join("gt").join(format!("{}.png", v.name)),
                &gt,
                o.width,
                o.height,
            )?;
        }
    }
    let n = test.len() as f64;
    println!("----");
    println!("test views      {}", test.len());
    println!("splats          {}", splats.len());
    let file_bytes = std::fs::metadata(&paths.ply).map_or(0, |m| m.len());
    println!(
        "file size       {} bytes ({:.3} MB)",
        file_bytes,
        file_bytes as f64 / 1e6
    );
    println!("mean PSNR       {:.3}", sum_psnr / n);
    println!("mean SSIM       {:.4}", sum_ssim / n);
    if lpips.is_some() {
        println!("mean LPIPS      {:.4}", sum_lpips / n);
    }
    println!("render checksum {checksum:016x} (FNV-1a of f32 rgb + T)");
    if have_gpu_time {
        println!(
            "render (GPU)    {:.2} ms/frame (timestamp queries)",
            sum_gpu / n
        );
    }
    println!(
        "render (wall)   {:.2} ms/frame (incl. readback)",
        sum_wall / n
    );
    if let Some(pv) = a.per_view {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(pv)?);
        writeln!(f, "name,psnr,ssim,lpips")?;
        for (name, p, s, l) in &rows {
            writeln!(
                f,
                "{name},{p:.6},{s:.6},{}",
                l.map_or(String::new(), |l| format!("{l:.7}"))
            )?;
        }
    }
    Ok(())
}

/// `potr lpips`: LPIPS between same-named PNGs (8-bit, /255 like torchvision's
/// `to_tensor`) of two folders.
fn lpips_dirs(renders: &Path, gt: &Path, weights: &Path, out: Option<&Path>) -> Result<()> {
    let ctx = GpuContext::new()?;
    let l = potr_render::Lpips::from_file(&ctx, weights)?;
    let mut names: Vec<_> = std::fs::read_dir(renders)?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".png"))
        .collect();
    names.sort();
    anyhow::ensure!(!names.is_empty(), "no PNGs in {}", renders.display());
    let load = |p: &Path| -> Result<(Vec<f32>, u32, u32)> {
        let img = image::open(p).with_context(|| format!("loading {}", p.display()))?.to_rgb8();
        let (w, h) = img.dimensions();
        Ok((img.into_raw().iter().map(|&b| b as f32 / 255.0).collect(), w, h))
    };
    let mut sum = 0.0;
    let mut rows = Vec::new();
    let t = Instant::now();
    for n in &names {
        let (x, w, h) = load(&renders.join(n))?;
        let (y, w2, h2) = load(&gt.join(n))?;
        anyhow::ensure!((w, h) == (w2, h2), "{n}: size mismatch");
        let d = l.distance(&ctx, &x, &y, w, h)?;
        println!("{n:<24} {w}x{h}  LPIPS {d:.7}");
        sum += d;
        rows.push((n.clone(), d));
    }
    println!(
        "mean LPIPS {:.7} over {} images ({:.2} s/image)",
        sum / names.len() as f64,
        names.len(),
        t.elapsed().as_secs_f64() / names.len() as f64
    );
    if let Some(out) = out {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
        writeln!(f, "name,lpips")?;
        for (n, d) in rows {
            writeln!(f, "{n},{d:.9}")?;
        }
    }
    Ok(())
}

struct RemovalCostArgs<'a> {
    model: &'a Path,
    dataset: &'a Path,
    images: Option<String>,
    resolution: Option<i64>,
    white: bool,
    llffhold: usize,
    out: Option<&'a Path>,
    target_model: Option<&'a Path>,
    form: PdForm,
    subgroup: bool,
    u32_atomics: bool,
    frame: FrameArgs,
}

/// Value at quantile q (0..=1) of sorted data (nearest rank).
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i]
}

fn removal_cost(a: RemovalCostArgs) -> Result<()> {
    let (splats, paths) = load_model(a.model)?;
    let (mut split, _, _, bg) = scene_split(
        a.dataset,
        a.images,
        a.resolution,
        a.white,
        a.llffhold,
        &paths,
    )?;
    a.frame
        .apply(&splats, &paths, Some(a.dataset), split.train.iter_mut().chain(&mut split.test))?;
    let train = split.train;
    anyhow::ensure!(!train.is_empty(), "no training views");
    let cams: Vec<potr_render::Camera> = train.iter().map(|v| v.camera.clone()).collect();
    let (w0, h0) = (cams[0].width, cams[0].height);
    println!(
        "model {}  splats {}  training views {}  size {}x{} (first view)  background {:?}",
        paths.ply.display(),
        splats.len(),
        cams.len(),
        w0,
        h0,
        bg
    );

    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let gpu = GpuSplats::upload(&ctx, &splats)?;
    let ropts = RenderOptions {
        background: bg,
        ..Default::default()
    };
    let opts = RemovalOptions {
        render: ropts,
        form: a.form,
        subgroup_aggregation: a.subgroup,
        force_u32_atomics: a.u32_atomics,
        collect_per_camera: false,
    };
    let mut pass = RemovalPass::new(&ctx);
    println!(
        "atomics {:?}  subgroup aggregation {}  PD form {:?}",
        RemovalPass::atomics_mode(&ctx, &opts),
        a.subgroup && ctx.caps.subgroup,
        a.form
    );

    // Warm-up: pipeline compilation and buffer growth, then a forward-only baseline.
    let mut state = ForwardState::new(&ctx);
    pass.run_camera(
        &ctx, &renderer, &gpu, &mut state, &cams[0], None, None, &opts,
    )?;
    let t = Instant::now();
    for c in &cams {
        renderer.forward(&ctx, &gpu, c, &ropts, &mut state)?;
    }
    ctx.wait();
    let fwd_ms = t.elapsed().as_secs_f64() * 1e3;

    let target_imgs;
    let targets = match a.target_model {
        Some(tm) => {
            let (ts, _) = load_model(tm)?;
            let tg = GpuSplats::upload(&ctx, &ts)?;
            let t = Instant::now();
            target_imgs = render_targets(&ctx, &renderer, &tg, &cams, &ropts)?;
            println!(
                "rendered {} target images in {:.2}s ({:.0} MB)",
                target_imgs.len(),
                t.elapsed().as_secs_f64(),
                target_imgs.iter().map(|v| v.len() * 4).sum::<usize>() as f64 / 1e6
            );
            TargetSource::Images(&target_imgs)
        }
        None => TargetSource::Current,
    };
    let stats = removal_costs(&ctx, &renderer, &mut pass, &gpu, &cams, targets, &opts)?;

    let n = stats.delta_mse.len();
    let mut d = stats.delta_mse.clone();
    d.sort_by(|x, y| x.total_cmp(y));
    let mut im = stats.importance.clone();
    im.sort_by(|x, y| x.total_cmp(y));
    let neg = stats.delta_mse.iter().filter(|&&v| v < 0.0).count();
    let invisible = stats.importance.iter().filter(|&&v| v == 0.0).count();
    let thr = 10f64.powf(-9.8);
    let below: Vec<usize> = (0..n).filter(|&k| stats.delta_mse[k] < thr).collect();
    let imp_total: f64 = stats.importance.iter().sum();
    let imp_below: f64 = below.iter().map(|&k| stats.importance[k]).sum();
    println!("----");
    println!("splats                      {n}");
    println!("cameras (training)          {}", stats.num_cameras);
    println!("invisible (I_k = 0)         {invisible}");
    println!("negative ΔMSE               {neg}");
    println!(
        "ΔMSE < 10^-9.8 (q = 0.5)    {} ({:.1} %), importance share {:.2} %",
        below.len(),
        100.0 * below.len() as f64 / n.max(1) as f64,
        100.0 * imp_below / imp_total.max(1e-300)
    );
    let qs = [0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0];
    println!("quantile        ΔMSE_k          I_k");
    for q in qs {
        println!(
            "  {:>5.2}  {:>14.6e}  {:>11.4e}",
            q,
            quantile(&d, q),
            quantile(&im, q)
        );
    }
    println!(
        "Σ_k I_k = {:.6} (mean coverage 1 - T over the training views)",
        imp_total
    );
    let mut ms = stats.camera_ms.clone();
    ms.sort_by(|x, y| x.total_cmp(y));
    println!(
        "time: total {:.2} s, per camera mean {:.1} ms, median {:.1} ms, max {:.1} ms \
         (forward-only pass: {:.1} ms/camera); overflow retries {}",
        stats.total_ms / 1e3,
        stats.total_ms / stats.num_cameras as f64,
        quantile(&ms, 0.5),
        quantile(&ms, 1.0),
        fwd_ms / cams.len() as f64,
        stats.retries
    );
    println!(
        "host breakdown per camera: forward + wait {:.1} ms, readback/f64 conversion {:.1} ms",
        stats.forward_ms / stats.num_cameras as f64,
        stats.collect_ms / stats.num_cameras as f64
    );
    if let Some(g) = stats.removal_gpu_ms {
        println!(
            "removal kernel GPU time      {:.1} ms/camera (timestamp queries)",
            g / stats.num_cameras as f64
        );
    }

    if let Some(out) = a.out {
        let t = Instant::now();
        if out.extension().is_some_and(|e| e == "csv") {
            use std::io::Write;
            let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
            writeln!(f, "index,delta_mse,importance")?;
            for k in 0..n {
                writeln!(f, "{k},{:e},{:e}", stats.delta_mse[k], stats.importance[k])?;
            }
        } else {
            let mut bytes = Vec::with_capacity(16 + n * 16);
            bytes.extend_from_slice(b"POTRRC01");
            bytes.extend_from_slice(&(n as u64).to_le_bytes());
            for v in &stats.delta_mse {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in &stats.importance {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(out, bytes)?;
        }
        println!(
            "wrote {} ({:.1}s)",
            out.display(),
            t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// Copy the source model's cfg_args / cameras.json next to a derived PLY (sidecars,
/// `potr_io::write_sidecars`) so it is evaluated with the same settings.
pub(crate) fn write_sidecars_logged(src: &Path, out: &Path) -> Result<()> {
    if potr_io::write_sidecars(src, out)? {
        log::info!(
            "wrote {} (cfg_args of {})",
            potr_io::sidecar_paths(out).0.display(),
            src.display()
        );
    } else {
        log::warn!(
            "{} has no cfg_args; {} will be loaded with default resolution/images",
            src.display(),
            out.display()
        );
    }
    Ok(())
}
