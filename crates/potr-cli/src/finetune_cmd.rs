//! `potr finetune`, `potr finetune-encode` and `potr grad-check` (milestone 6, POTR-FT,
//! Sec. IV-F, Fig. 5).
//!
//! finetune-encode = encode (as `potr encode`) and then R_FT times: decode → fine-tune
//! (INRIA routine, potr-train) → encode the fine-tuned model as a fresh input (its own
//! renders are c_t; full pruning and compaction at the same q) (D-FTCYCLE).

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use potr_io::{load_image, write_ply, View};
use potr_render::backward::{BackwardOptions, BackwardPass};
use potr_render::reference::{render_reference, SplatParams};
use potr_render::reference_backward::{
    project_all_params, reference_backward, render_params, GradMode, ParamGrads,
};
use potr_render::{Camera, ForwardState, GpuContext, GpuSplats, RenderOptions, Renderer, Splats};
use potr_train::{cameras_extent, finetune, FineTuneConfig, TrainView};

use crate::compact_cmd::CompactArgs;
use crate::encode_cmd::{encode_cmd, eval_test, load_any, EncodeArgs};
use crate::prune_cmd::SceneArgs;
use crate::{background, load_model};

/// Fine-tuning knobs (D-FT, D-LR).
#[derive(clap::Args, Clone)]
pub struct FtArgs {
    /// Fine-tuning iterations per cycle (paper: 500).
    #[arg(long, default_value_t = 500)]
    pub iterations: u32,
    /// Seed of the random training-view order.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Spatial learning-rate scale (default: INRIA cameras_extent of the training
    /// cameras, getNerfppNorm radius).
    #[arg(long)]
    pub extent: Option<f64>,
    /// Final (decayed) position learning rate before × extent (INRIA 1.6e-6).
    #[arg(long, default_value_t = potr_train::inria::POSITION_LR_FINAL)]
    pub position_lr: f64,
    /// f_dc learning rate (f_rest uses it / 20).
    #[arg(long, default_value_t = potr_train::inria::FEATURE_LR)]
    pub feature_lr: f64,
    /// Opacity learning rate (INRIA's original release: 0.05; later versions 0.025).
    #[arg(long, default_value_t = potr_train::inria::OPACITY_LR)]
    pub opacity_lr: f64,
    #[arg(long, default_value_t = potr_train::inria::SCALING_LR)]
    pub scaling_lr: f64,
    #[arg(long, default_value_t = potr_train::inria::ROTATION_LR)]
    pub rotation_lr: f64,
    /// λ of (1 − λ) L1 + λ (1 − SSIM).
    #[arg(long, default_value_t = potr_train::inria::LAMBDA_DSSIM)]
    pub lambda_dssim: f64,
    /// Clamp renders to [0, 1] before the loss (newer INRIA; the original does not).
    #[arg(long)]
    pub clamp_render: bool,
    /// No subgroup pre-aggregation of the backward atomics.
    #[arg(long)]
    pub no_bwd_subgroup: bool,
}

impl FtArgs {
    fn config(&self, train: &[Camera], bg: [f32; 3]) -> FineTuneConfig {
        let extent = self.extent.unwrap_or_else(|| cameras_extent(train));
        let mut c = FineTuneConfig::inria(extent, self.iterations);
        c.lrs.position = self.position_lr * extent;
        c.lrs.f_dc = self.feature_lr;
        c.lrs.f_rest = self.feature_lr / 20.0;
        c.lrs.opacity = self.opacity_lr;
        c.lrs.scaling = self.scaling_lr;
        c.lrs.rotation = self.rotation_lr;
        c.lambda_dssim = self.lambda_dssim;
        c.seed = self.seed;
        c.background = bg;
        c.clamp_render = self.clamp_render;
        c.backward = BackwardOptions {
            subgroup_aggregation: !self.no_bwd_subgroup,
            ..Default::default()
        };
        c
    }
}

#[derive(clap::Args, Clone)]
pub struct FinetuneArgs {
    #[command(flatten)]
    pub scene: SceneArgs,
    #[command(flatten)]
    pub ft: FtArgs,
    /// Output PLY (INRIA layout).
    #[arg(long)]
    pub out: PathBuf,
    /// Per-iteration CSV (iteration, view, loss, l1, ssim, ms).
    #[arg(long)]
    pub log: Option<PathBuf>,
    /// Skip the test-view evaluation before and after.
    #[arg(long)]
    pub no_eval: bool,
    #[command(flatten)]
    pub lpips: crate::LpipsArgs,
}

/// Training views with their ground-truth images, test views, background.
pub struct FtScene {
    pub splats: Splats,
    pub train: Vec<TrainView>,
    pub test: Vec<View>,
    pub background: [f32; 3],
}

/// Load the model, the train/test split (D-CAMS / D-SPLIT) and the training images at
/// the evaluation resolution (D-RES / D-EVAL360).
pub fn load_ft_scene(a: &SceneArgs) -> Result<FtScene> {
    let (splats, paths) = load_model(&a.model)?;
    let ds = a
        .dataset
        .as_ref()
        .context("fine-tuning needs --dataset (training images)")?;
    let (mut split, _, _, bg) = crate::scene_split(
        ds,
        a.images.clone(),
        a.resolution,
        a.white_background,
        a.llffhold,
        &paths,
    )?;
    a.frame
        .apply(&splats, &paths, Some(ds), split.train.iter_mut().chain(&mut split.test))?;
    ensure!(!split.train.is_empty(), "no training views");
    let t = Instant::now();
    let train = split
        .train
        .par_iter()
        .map(|v| {
            Ok(TrainView {
                camera: v.camera.clone(),
                image: potr_io::load_view_image(v)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    log::info!(
        "loaded {} training images ({}x{} first) in {:.1} s",
        train.len(),
        train[0].camera.width,
        train[0].camera.height,
        t.elapsed().as_secs_f64()
    );
    Ok(FtScene {
        splats,
        train,
        test: split.test,
        background: bg,
    })
}

fn run_finetune(
    ctx: &GpuContext,
    renderer: &Renderer,
    splats: &Splats,
    sc: &FtScene,
    ft: &FtArgs,
    log_csv: Option<&Path>,
) -> Result<(Splats, potr_train::FineTuneResult)> {
    let cams: Vec<Camera> = sc.train.iter().map(|v| v.camera.clone()).collect();
    let cfg = ft.config(&cams, sc.background);
    println!(
        "finetune: {} iterations, {} splats, {} training views, extent {:.4}, lr position {:.4e} \
         f_dc {:.3e} f_rest {:.3e} opacity {:.3e} scaling {:.3e} rotation {:.3e}, \
         Adam eps {:.0e}, λ_dssim {}, seed {}, clamp render {}",
        cfg.iterations,
        splats.len(),
        sc.train.len(),
        cameras_extent(&cams),
        cfg.lrs.position,
        cfg.lrs.f_dc,
        cfg.lrs.f_rest,
        cfg.lrs.opacity,
        cfg.lrs.scaling,
        cfg.lrs.rotation,
        cfg.adam.eps,
        cfg.lambda_dssim,
        cfg.seed,
        cfg.clamp_render
    );
    let mut ema = 0.0;
    let res = finetune(ctx, renderer, splats, &sc.train, &cfg, |s| {
        ema = 0.4 * s.loss + 0.6 * ema;
        if s.iteration % 50 == 0 || s.iteration == 1 {
            log::info!(
                "it {:>5}  view {:>4}  loss {:.5} (ema {:.5})  l1 {:.5}  ssim {:.4}  {:.1} ms",
                s.iteration,
                s.view,
                s.loss,
                ema,
                s.l1,
                s.ssim,
                s.ms
            );
        }
    })?;
    let n = res.iterations.len().max(1) as f64;
    let tm = &res.timing;
    let first: Vec<f64> = res.iterations.iter().take(50).map(|s| s.loss).collect();
    let last: Vec<f64> = res.iterations.iter().rev().take(50).map(|s| s.loss).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    println!(
        "finetune: done in {:.1} s ({:.1} ms/it: forward {:.1}, readback {:.1}, loss {:.1}, \
         backward+Adam submit {:.1}); mean loss first 50 its {:.5}, last 50 its {:.5}",
        tm.total,
        1e3 * tm.total / n,
        1e3 * tm.forward / n,
        1e3 * tm.readback / n,
        1e3 * tm.loss / n,
        1e3 * tm.backward_submit / n,
        mean(&first),
        mean(&last)
    );
    if let Some(p) = log_csv {
        let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
        writeln!(f, "iteration,view,loss,l1,ssim,ms")?;
        for s in &res.iterations {
            writeln!(
                f,
                "{},{},{:.7},{:.7},{:.6},{:.2}",
                s.iteration, s.view, s.loss, s.l1, s.ssim, s.ms
            )?;
        }
    }
    Ok((res.splats.clone(), res))
}

pub fn finetune_cmd(a: FinetuneArgs) -> Result<()> {
    let sc = load_ft_scene(&a.scene)?;
    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let lp = a
        .lpips
        .weights_if_enabled()
        .map(|p| potr_render::Lpips::from_file(&ctx, &p))
        .transpose()?;
    if !a.no_eval {
        let m = eval_test(&ctx, &renderer, &sc.splats, &sc.test, sc.background, lp.as_ref())?;
        println!("before: test {}  ({} splats)", m.fmt(), sc.splats.len());
    }
    let (out, _) = run_finetune(&ctx, &renderer, &sc.splats, &sc, &a.ft, a.log.as_deref())?;
    if !a.no_eval {
        let m = eval_test(&ctx, &renderer, &out, &sc.test, sc.background, lp.as_ref())?;
        println!("after:  test {}", m.fmt());
    }
    write_ply(&a.out, &out)?;
    crate::write_sidecars_logged(&a.scene.model, &a.out)?;
    crate::encode_cmd::record_eval_settings(&a.out, &a.scene)?;
    println!("wrote {}", a.out.display());
    Ok(())
}

#[derive(clap::Args, Clone)]
pub struct FinetuneEncodeArgs {
    #[command(flatten)]
    pub scene: SceneArgs,
    /// Compaction knobs; also --q (all Table II hyperparameters) and --color.
    #[command(flatten)]
    pub compact: CompactArgs,
    #[command(flatten)]
    pub ft: FtArgs,
    /// Number of decode → fine-tune → encode cycles R_FT (paper: 2).
    #[arg(long, default_value_t = 2)]
    pub cycles: u32,
    /// Output .potr (the last cycle's encoding).
    #[arg(long)]
    pub out: PathBuf,
    /// Directory for the per-cycle files (default: <out without extension>_ft/).
    #[arg(long)]
    pub workdir: Option<PathBuf>,
    /// Per-cycle summary CSV.
    #[arg(long)]
    pub stats: Option<PathBuf>,
    /// Pruning iterations of each encode (Table II: 48).
    #[arg(long, default_value_t = potr_codec::prune::DEFAULT_ITERATIONS)]
    pub prune_iterations: u32,
    #[arg(long, default_value = "pixels")]
    pub weight_norm: potr_codec::WeightNorm,
    #[arg(long, default_value = "linear")]
    pub scale_domain: potr_codec::ScaleDomain,
    #[arg(long, default_value_t = potr_codec::bitstream::DEFAULT_ZSTD_LEVEL)]
    pub zstd_level: i32,
    #[arg(long, default_value_t = 1)]
    pub min_width: u8,
    /// Start from an existing cycle-0 encoding (skips the first encode).
    #[arg(long)]
    pub initial: Option<PathBuf>,
    /// LPIPS in every evaluation (D-LPIPS).
    #[command(flatten)]
    pub lpips: crate::LpipsArgs,
}

impl FinetuneEncodeArgs {
    fn encode_args(&self, model: &Path, out: PathBuf, stats: PathBuf) -> EncodeArgs {
        EncodeArgs {
            scene: SceneArgs {
                model: model.to_path_buf(),
                ..self.scene.clone()
            },
            compact: self.compact.clone(),
            out,
            stats: Some(stats),
            no_prune: false,
            no_compact: false,
            no_zstd: false,
            zstd_level: self.zstd_level,
            zstd_threads: 0,
            zstd_mode: Default::default(),
            iterations: self.prune_iterations,
            delta_mse_max: None,
            lambda: None,
            alpha: None,
            weight_norm: self.weight_norm,
            gamma: None,
            beta: None,
            max_depth: potr_codec::octree::DEFAULT_MAX_DEPTH,
            scale_domain: self.scale_domain,
            min_width: self.min_width,
            property_sizes: false,
            eval: true,
            lpips: self.lpips.clone(),
            dequantized_ply: None,
            no_verify: false,
        }
    }
}

/// (splats, bytes, psnr, ssim, lpips (may be empty), total s) from an encode stats CSV.
fn read_encode_stats(p: &Path) -> Result<(usize, usize, f64, f64, String, f64)> {
    let text = std::fs::read_to_string(p)?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().context("empty stats")?.split(',').collect();
    let row: Vec<&str> = lines.next().context("no stats row")?.split(',').collect();
    let get = |k: &str| -> Result<&str> {
        let i = head
            .iter()
            .position(|h| *h == k)
            .with_context(|| format!("no column {k}"))?;
        Ok(row[i])
    };
    Ok((
        get("splats")?.parse()?,
        get("bytes")?.parse()?,
        get("psnr")?.parse()?,
        get("ssim")?.parse()?,
        get("lpips").unwrap_or("").to_string(),
        get("t_total")?.parse()?,
    ))
}

pub fn finetune_encode_cmd(mut a: FinetuneEncodeArgs) -> Result<()> {
    let wall = Instant::now();
    // Resolve and check --frame once (D-FRAME); every encode / scene load below
    // applies the pinned rotation without re-checking.
    {
        let (splats, paths) = load_model(&a.scene.model)?;
        a.scene.frame.pin(&splats, &paths, a.scene.dataset.as_deref())?;
    }
    let workdir = a.workdir.clone().unwrap_or_else(|| {
        let stem = a.out.file_stem().map_or("out".into(), |s| s.to_string_lossy().to_string());
        a.out.with_file_name(format!("{stem}_ft"))
    });
    std::fs::create_dir_all(&workdir)?;
    let enc_path = |r: u32| workdir.join(format!("cycle{r}.potr"));
    let stats_path = |r: u32| workdir.join(format!("cycle{r}.csv"));
    let mut rows: Vec<String> = Vec::new();
    let header = "cycle,stage,splats,bytes,mb,psnr,ssim,lpips,seconds";

    // Cycle 0: plain POTR.
    match &a.initial {
        Some(p) => {
            std::fs::copy(p, enc_path(0))?;
            crate::write_sidecars_logged(&a.scene.model, &enc_path(0))?;
            crate::encode_cmd::record_eval_settings(&enc_path(0), &a.scene)?;
            println!("=== cycle 0: using {} ===", p.display());
        }
        None => {
            println!("=== cycle 0: encode {} ===", a.scene.model.display());
            let t = Instant::now();
            encode_cmd(a.encode_args(&a.scene.model, enc_path(0), stats_path(0)))?;
            println!("cycle 0 encode: {:.1} s", t.elapsed().as_secs_f64());
        }
    }
    if let Ok((n, b, p, s, l, tt)) = read_encode_stats(&stats_path(0)) {
        rows.push(format!("0,encode,{n},{b},{:.4},{p:.4},{s:.5},{l},{tt:.1}", b as f64 / 1e6));
    }

    // Training images: loaded once (the model is replaced per cycle).
    let sc = load_ft_scene(&a.scene)?;
    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let lp = a
        .lpips
        .weights_if_enabled()
        .map(|p| potr_render::Lpips::from_file(&ctx, &p))
        .transpose()?;
    for r in 1..=a.cycles {
        println!("=== cycle {r}: decode -> finetune -> encode ===");
        let dec = load_any(&enc_path(r - 1))?;
        let t = Instant::now();
        let log = workdir.join(format!("ft{r}_iterations.csv"));
        let ft_args = FtArgs {
            // A different view order per cycle (INRIA would continue its RNG stream).
            seed: a.ft.seed.wrapping_add(r as u64 - 1),
            ..a.ft.clone()
        };
        let (tuned, res) = run_finetune(&ctx, &renderer, &dec, &sc, &ft_args, Some(&log))?;
        let ft_s = t.elapsed().as_secs_f64();
        let m0 = eval_test(&ctx, &renderer, &dec, &sc.test, sc.background, lp.as_ref())?;
        let m1 = eval_test(&ctx, &renderer, &tuned, &sc.test, sc.background, lp.as_ref())?;
        println!(
            "cycle {r}: decoded model test {} -> fine-tuned {} ({} splats, {:.1} ms/it)",
            m0.fmt(),
            m1.fmt(),
            tuned.len(),
            1e3 * res.timing.total / res.iterations.len().max(1) as f64
        );
        rows.push(format!(
            "{r},finetune,{},,,{:.4},{:.5},{},{ft_s:.1}",
            tuned.len(),
            m1.psnr,
            m1.ssim,
            m1.lpips.map_or(String::new(), |l| format!("{l:.5}"))
        ));
        let ply = workdir.join(format!("ft{r}.ply"));
        write_ply(&ply, &tuned)?;
        crate::write_sidecars_logged(&a.scene.model, &ply)?;
        crate::encode_cmd::record_eval_settings(&ply, &a.scene)?;
        let t = Instant::now();
        encode_cmd(a.encode_args(&ply, enc_path(r), stats_path(r)))?;
        println!("cycle {r} encode: {:.1} s", t.elapsed().as_secs_f64());
        if let Ok((n, b, p, s, l, tt)) = read_encode_stats(&stats_path(r)) {
            rows.push(format!("{r},encode,{n},{b},{:.4},{p:.4},{s:.5},{l},{tt:.1}", b as f64 / 1e6));
        }
    }
    let last = enc_path(a.cycles);
    std::fs::copy(&last, &a.out)?;
    crate::write_sidecars_logged(&a.scene.model, &a.out)?;
    crate::encode_cmd::record_eval_settings(&a.out, &a.scene)?;
    println!("=== summary ({:.1} s) ===", wall.elapsed().as_secs_f64());
    println!("{header}");
    for r in &rows {
        println!("{r}");
    }
    if let Some(p) = &a.stats {
        let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
        writeln!(f, "{header}")?;
        for r in &rows {
            writeln!(f, "{r}")?;
        }
    }
    println!("wrote {}", a.out.display());
    Ok(())
}

// ---------------------------------------------------------------------------------
// grad-check: gradients on a crop of a real scene.

#[derive(clap::Args, Clone)]
pub struct GradCheckArgs {
    #[command(flatten)]
    pub scene: SceneArgs,
    /// Index of the test view to use.
    #[arg(long, default_value_t = 0)]
    pub view: usize,
    /// Render at 1/downscale of the evaluation resolution.
    #[arg(long, default_value_t = 8)]
    pub downscale: u32,
    /// Random subset of the splats visible in the view.
    #[arg(long, default_value_t = 3000)]
    pub max_splats: usize,
    /// Splats differentiated numerically (all their parameters).
    #[arg(long, default_value_t = 40)]
    pub sample: usize,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
}

const GROUPS: [&str; 6] = ["mean", "rotation", "log_scale", "opacity", "f_dc", "f_rest"];

fn flat_param(g: &ParamGrads, k: usize) -> f64 {
    match k {
        0..=2 => g.mean[k],
        3..=6 => g.rotation[k - 3],
        7..=9 => g.log_scale[k - 7],
        10 => g.opacity_logit,
        _ => g.sh[k - 11],
    }
}

fn flat_splats(g: &Splats, i: usize, k: usize) -> f64 {
    let nc = g.coeffs_per_splat() * 3;
    (match k {
        0..=2 => g.means[i][k],
        3..=6 => g.rotations[i][k - 3],
        7..=9 => g.log_scales[i][k - 7],
        10 => g.opacity_logits[i],
        _ => g.sh[i * nc + k - 11],
    }) as f64
}

fn param_mut(p: &mut SplatParams, k: usize) -> &mut f64 {
    match k {
        0..=2 => &mut p.mean[k],
        3..=6 => &mut p.rotation[k - 3],
        7..=9 => &mut p.log_scale[k - 7],
        10 => &mut p.opacity_logit,
        _ => &mut p.sh[k - 11],
    }
}

fn group(k: usize) -> usize {
    match k {
        0..=2 => 0,
        3..=6 => 1,
        7..=9 => 2,
        10 => 3,
        11..=13 => 4,
        _ => 5,
    }
}

/// (max, median) of |a − b| / (|b| + floor · max|b|) per group.
fn errors(a: &[Vec<f64>; 6], b: &[Vec<f64>; 6], floor: f64) -> [(f64, f64, usize); 6] {
    std::array::from_fn(|g| {
        let m = b[g].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let mut e: Vec<f64> = a[g]
            .iter()
            .zip(&b[g])
            .map(|(x, y)| (x - y).abs() / (y.abs() + floor * m).max(1e-300))
            .collect();
        e.sort_by(|x, y| x.total_cmp(y));
        let n = e.len();
        if n == 0 {
            (0.0, 0.0, 0)
        } else {
            (e[n - 1], e[n / 2], n)
        }
    })
}

pub fn grad_check_cmd(a: GradCheckArgs) -> Result<()> {
    let (full, paths) = load_model(&a.scene.model)?;
    let ds = a.scene.dataset.as_ref().context("--dataset needed")?;
    let mut test = crate::scene_split(
        ds,
        a.scene.images.clone(),
        a.scene.resolution,
        a.scene.white_background,
        a.scene.llffhold,
        &paths,
    )?
    .0
    .test;
    a.scene.frame.apply(&full, &paths, Some(ds), test.iter_mut())?;
    let v = test.get(a.view).context("no such test view")?;
    let (w, h) = (
        (v.camera.width / a.downscale).max(16),
        (v.camera.height / a.downscale).max(16),
    );
    let cam = v.camera.with_inria_resolution(w, h);
    let opts = RenderOptions {
        background: background(a.scene.white_background, &paths),
        ..Default::default()
    };
    // Random subset of the visible splats.
    let all = SplatParams::all(&full);
    let visible: Vec<usize> = project_all_params(&all, full.sh_degree, &cam, &opts)
        .iter()
        .map(|p| p.index)
        .collect();
    let mut rng = potr_render::synthetic::Rng::new(a.seed);
    let mut pick = visible.clone();
    for i in (1..pick.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        pick.swap(i, j);
    }
    pick.truncate(a.max_splats);
    pick.sort();
    let sub = full.select(&pick.iter().map(|&i| i as u32).collect::<Vec<_>>());
    let params = SplatParams::all(&sub);
    let deg = sub.sh_degree;
    println!(
        "view {} at {}x{}: {} visible splats of {}, using {}",
        v.name,
        w,
        h,
        visible.len(),
        full.len(),
        sub.len()
    );
    // dL/dpixel: the real training loss against the (resized) ground truth.
    let gt_path = v.image_path.as_ref().context("no image")?;
    let gt = match v.composite {
        Some(bg) => potr_io::load_blender_image(gt_path, bg, w, h)?,
        None => load_image(gt_path, w, h)?,
    };
    let render: Vec<f32> = render_params(&params, deg, &cam, &opts)
        .iter()
        .map(|&x| x as f32)
        .collect();
    let lo = potr_train::l1_dssim(&render, &gt, w as usize, h as usize, 0.2);
    let amb = render_reference(&sub, &cam, &opts).ambiguous;
    let mut dl: Vec<f64> = lo.grad.iter().map(|&g| g as f64).collect();
    let n_amb = amb.iter().filter(|&&x| x).count();
    for (p, &am) in amb.iter().enumerate() {
        if am {
            dl[p * 3..p * 3 + 3].fill(0.0);
        }
    }
    println!(
        "loss {:.5} (l1 {:.5}, ssim {:.4}); {} of {} pixels f32/f64-ambiguous (weight 0); render PSNR vs \
         GT n/a (subset)",
        lo.loss,
        lo.l1,
        lo.ssim,
        n_amb,
        w * h
    );
    let (_, cpu_inria) = reference_backward(&params, deg, &cam, &opts, &dl, GradMode::Inria);
    let (_, cpu_exact) = reference_backward(&params, deg, &cam, &opts, &dl, GradMode::Exact);

    // GPU.
    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let g = GpuSplats::upload(&ctx, &sub)?;
    let mut st = ForwardState::new(&ctx);
    renderer.forward(&ctx, &g, &cam, &opts, &mut st)?;
    let mut bp = BackwardPass::new(&ctx);
    let dlf: Vec<f32> = dl.iter().map(|&x| x as f32).collect();
    bp.run(&ctx, &g, &st, &cam, &opts, &dlf, &BackwardOptions::default())?;
    let gpu = bp.download(&ctx, deg)?;

    let nparam = 11 + params[0].sh.len();
    let mut gpu_g: [Vec<f64>; 6] = Default::default();
    let mut inria_g: [Vec<f64>; 6] = Default::default();
    for (i, cg) in cpu_inria.iter().enumerate() {
        for k in 0..nparam {
            gpu_g[group(k)].push(flat_splats(&gpu, i, k));
            inria_g[group(k)].push(flat_param(cg, k));
        }
    }
    // Finite differences on a sample of splats, all parameters (parallel).
    let mut sample: Vec<usize> = (0..params.len()).collect();
    for i in (1..sample.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        sample.swap(i, j);
    }
    sample.truncate(a.sample);
    let loss_of = |ps: &[SplatParams]| -> f64 {
        render_params(ps, deg, &cam, &opts)
            .iter()
            .zip(&dl)
            .map(|(c, w)| c * w)
            .sum()
    };
    let t = Instant::now();
    let jobs: Vec<(usize, usize)> = sample
        .iter()
        .flat_map(|&i| (0..nparam).map(move |k| (i, k)))
        .collect();
    let fd: Vec<Option<f64>> = jobs
        .par_iter()
        .map(|&(i, k)| {
            let mut work = params.clone();
            let x0 = *param_mut(&mut work[i], k);
            let mut d = |hs: f64| {
                *param_mut(&mut work[i], k) = x0 + hs;
                let lp = loss_of(&work);
                *param_mut(&mut work[i], k) = x0 - hs;
                let lm = loss_of(&work);
                *param_mut(&mut work[i], k) = x0;
                (lp - lm) / (2.0 * hs)
            };
            let d1 = d(1e-5);
            let d2 = d(5e-6);
            ((d1 - d2).abs() <= 1e-7 * (1.0 + d1.abs())).then_some(d2)
        })
        .collect();
    let mut fd_g: [Vec<f64>; 6] = Default::default();
    let mut ex_g: [Vec<f64>; 6] = Default::default();
    let mut gs_g: [Vec<f64>; 6] = Default::default();
    let mut ci_g: [Vec<f64>; 6] = Default::default();
    let mut disc = 0;
    for (&(i, k), f) in jobs.iter().zip(&fd) {
        match f {
            Some(f) => {
                fd_g[group(k)].push(*f);
                ex_g[group(k)].push(flat_param(&cpu_exact[i], k));
                gs_g[group(k)].push(flat_splats(&gpu, i, k));
                ci_g[group(k)].push(flat_param(&cpu_inria[i], k));
            }
            None => disc += 1,
        }
    }
    println!(
        "finite differences: {} splats x {} parameters in {:.1} s, {} entries excluded \
         (step-size inconsistent: threshold crossed)",
        sample.len(),
        nparam,
        t.elapsed().as_secs_f64(),
        disc
    );
    let e1 = errors(&ex_g, &fd_g, 1e-3);
    let e2 = errors(&gpu_g, &inria_g, 1e-3);
    let e3 = errors(&gs_g, &fd_g, 1e-3);
    let e4 = errors(&ci_g, &fd_g, 1e-3);
    println!(
        "{:<10} {:>26} {:>26} {:>26} {:>26}",
        "group", "CPU exact vs FD", "GPU vs CPU INRIA", "GPU vs FD", "CPU INRIA vs FD"
    );
    println!(
        "{:<10} {:>26} {:>26} {:>26} {:>26}",
        "", "max / median (n)", "max / median (n)", "max / median (n)", "max / median (n)"
    );
    for gi in 0..6 {
        let f = |e: (f64, f64, usize)| format!("{:.1e} / {:.1e} ({})", e.0, e.1, e.2);
        println!(
            "{:<10} {:>26} {:>26} {:>26} {:>26}",
            GROUPS[gi],
            f(e1[gi]),
            f(e2[gi]),
            f(e3[gi]),
            f(e4[gi])
        );
    }
    println!(
        "(relative error |a-b| / (|b| + 1e-3 max|b|) per entry; the GPU computes INRIA's \
         gradients, which ignore the 0.99 alpha clamp and differentiate the J clamp \
         approximately, so GPU vs FD ~ CPU INRIA vs FD)"
    );
    Ok(())
}
