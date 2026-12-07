//! `potr`: POTR 3DGS compression (Vulkan). `info`, `render`, `eval`, `removal-cost`,
//! `prune`, `prune-sweep`.

mod prune_cmd;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::time::Instant;

use potr_io::{
    colmap_views_with_images, json_views, llff_split, load_image, read_ply, resolve_model,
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
    version,
    about = "POTR post-training 3DGS compression (Vulkan / wgpu)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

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
    },
    /// Evaluate a model on the test views of a COLMAP dataset (PSNR / SSIM).
    Eval {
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
        /// Compute metrics on float renders instead of 8-bit PNG-quantized renders.
        #[arg(long)]
        no_quantize: bool,
        #[arg(long, default_value_t = 8)]
        llffhold: usize,
        /// Also write the renders (and ground truths) as PNGs here.
        #[arg(long)]
        save_renders: Option<PathBuf>,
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
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"),
    )
    .init();
    match Cli::parse().command {
        Command::Info => info(),
        Command::Render {
            model,
            cameras,
            images,
            out,
            split,
            resolution,
            white_background,
            llffhold,
        } => render(
            &model,
            &cameras,
            images.as_deref(),
            &out,
            split,
            resolution,
            white_background,
            llffhold,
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
        } => eval(
            &model,
            &dataset,
            images,
            resolution,
            white_background,
            !no_quantize,
            llffhold,
            save_renders.as_deref(),
        ),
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
    let paths = resolve_model(path)?;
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
) -> Result<()> {
    let (splats, paths) = load_model(model)?;
    let res = resolution_arg(resolution, &paths)?;
    let views = if cameras.extension().is_some_and(|e| e == "json") {
        if images.is_none() {
            log::warn!(
                "rendering cameras.json without --images: views use the size stored in \
                 cameras.json (the full COLMAP size), not INRIA's training/eval resolution"
            );
        }
        json_views(cameras, images, res)?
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
        colmap_views_with_images(cameras, &img_dir, res)?
    } else {
        bail!("--cameras must be a COLMAP directory or a cameras.json file");
    };
    let views = llff_split(views, llffhold).select(split);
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

#[allow(clippy::too_many_arguments)]
fn eval(
    model: &Path,
    dataset: &Path,
    images: Option<String>,
    resolution: Option<i64>,
    white: bool,
    quantize: bool,
    llffhold: usize,
    save: Option<&Path>,
) -> Result<()> {
    let (splats, paths) = load_model(model)?;
    let res = resolution_arg(resolution, &paths)?;
    let images = images
        .or_else(|| paths.cfg_args.as_ref().and_then(|c| c.images.clone()))
        .unwrap_or_else(|| "images".into());
    let views = colmap_views_with_images(dataset, &dataset.join(&images), res)?;
    let split = llff_split(views, llffhold);
    let test: Vec<View> = split.test;
    anyhow::ensure!(!test.is_empty(), "no test views");
    let bg = background(white, &paths);
    println!(
        "model {}  splats {}  dataset {}  images {}  resolution {:?}  background {:?}  test views {}  train views {}",
        paths.ply.display(),
        splats.len(),
        dataset.display(),
        images,
        res,
        bg,
        test.len(),
        split.train.len()
    );
    if let Some(s) = save {
        std::fs::create_dir_all(s.join("renders"))?;
        std::fs::create_dir_all(s.join("gt"))?;
    }

    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let gpu = GpuSplats::upload(&ctx, &splats)?;
    let opts = RenderOptions {
        background: bg,
        ..Default::default()
    };
    // Warm-up (pipeline compilation, allocations).
    renderer.render(&ctx, &gpu, &test[0].camera, &opts)?;

    let (mut sum_psnr, mut sum_ssim, mut sum_gpu, mut sum_wall) = (0.0, 0.0, 0.0, 0.0);
    let mut have_gpu_time = true;
    // FNV-1a over the raw f32 bits of every render: proves bit-identical output
    // across renderer refactors (the PSNR alone is quantized).
    let mut checksum: u64 = 0xcbf29ce484222325;
    for v in &test {
        let path = v
            .image_path
            .as_ref()
            .with_context(|| format!("no image for test view {}", v.name))?;
        let gt = load_image(path, v.camera.width, v.camera.height)?;
        let o = renderer.render(&ctx, &gpu, &v.camera, &opts)?;
        for x in o.rgb.iter().chain(&o.final_t) {
            checksum = (checksum ^ x.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
        let img = if quantize {
            quantize_u8(&o.rgb)
        } else {
            potr_render::metrics::clamp01(&o.rgb)
        };
        let (w, h) = (v.camera.width as usize, v.camera.height as usize);
        let p = psnr(&img, &gt);
        let s = ssim(&img, &gt, w, h);
        sum_psnr += p;
        sum_ssim += s;
        sum_wall += o.wall_time_ms;
        match o.gpu_time_ms {
            Some(g) => sum_gpu += g,
            None => have_gpu_time = false,
        }
        println!(
            "{:<24} {}x{}  PSNR {:7.3}  SSIM {:.4}  {}",
            v.name,
            w,
            h,
            p,
            s,
            fmt_time(&o)
        );
        if let Some(dir) = save {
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
    println!("mean PSNR       {:.3}", sum_psnr / n);
    println!("mean SSIM       {:.4}", sum_ssim / n);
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
    let res = resolution_arg(a.resolution, &paths)?;
    let images = a
        .images
        .or_else(|| paths.cfg_args.as_ref().and_then(|c| c.images.clone()))
        .unwrap_or_else(|| "images".into());
    let views = colmap_views_with_images(a.dataset, &a.dataset.join(&images), res)?;
    let train = llff_split(views, a.llffhold).train;
    anyhow::ensure!(!train.is_empty(), "no training views");
    let cams: Vec<potr_render::Camera> = train.iter().map(|v| v.camera.clone()).collect();
    let bg = background(a.white, &paths);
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
