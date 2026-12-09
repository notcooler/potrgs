//! `potr prune` and `potr prune-sweep` (milestone 3, POTR Sec. IV-C).

use anyhow::{ensure, Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use potr_codec::prune::{
    delta_mse_max_from_q, prune, IterationStats, PruneConfig, PruneResult, DEFAULT_A,
    DEFAULT_ITERATIONS,
};
use potr_io::{
    colmap_views_with_images, json_views_derived, llff_split, write_ply, View,
};
use potr_render::metrics::{clamp01, psnr, quantize_u8, ssim};
use potr_render::removal::{RemovalOptions, RemovalPass};
use potr_render::{render_targets, Camera, GpuContext, GpuSplats, RenderOptions, Renderer, Splats};

use crate::{background, load_model, resolution_arg};

/// Options shared by `prune` and `prune-sweep`.
#[derive(clap::Args, Clone, Debug)]
pub struct SceneArgs {
    /// INRIA PLY, or an INRIA model folder (uses the highest iteration).
    #[arg(long)]
    pub model: PathBuf,
    /// Dataset root with sparse/0 and the image folders. Without it the cameras come
    /// from the model's cameras.json at the size of the cfg_args `images` folder
    /// derived from the full-resolution size (D-NOIMG); no ground truth then.
    #[arg(long)]
    pub dataset: Option<PathBuf>,
    /// Image folder name inside the dataset (default: cfg_args `images`, else `images`).
    #[arg(long)]
    pub images: Option<String>,
    /// INRIA -r (default: cfg_args `resolution`, else -1).
    #[arg(long, allow_hyphen_values = true)]
    pub resolution: Option<i64>,
    /// White background (default: from cfg_args, else black).
    #[arg(long)]
    pub white_background: bool,
    #[arg(long, default_value_t = 8)]
    pub llffhold: usize,
    /// a in the mapping function m(x) (eq. 15, D-A).
    #[arg(long, default_value_t = DEFAULT_A)]
    pub a: f64,
    /// Disable subgroup pre-aggregation in the removal pass.
    #[arg(long)]
    pub no_subgroup: bool,
    #[command(flatten)]
    pub frame: crate::FrameArgs,
}

/// A loaded model with its training and test views.
pub struct Scene {
    pub splats: Splats,
    pub ply: PathBuf,
    pub train: Vec<Camera>,
    pub test: Vec<View>,
    pub has_gt: bool,
    pub background: [f32; 3],
}

pub fn load_scene(a: &SceneArgs) -> Result<Scene> {
    let (splats, paths) = load_model(&a.model)?;
    let res = resolution_arg(a.resolution, &paths)?;
    let images = a
        .images
        .clone()
        .or_else(|| paths.cfg_args.as_ref().and_then(|c| c.images.clone()))
        .unwrap_or_else(|| "images".into());
    let bg = background(a.white_background, &paths);
    let (mut split, has_gt) = match &a.dataset {
        Some(ds) if potr_io::is_blender(ds) => (
            potr_io::dataset_split(ds, &images, res, a.llffhold, bg)?,
            true,
        ),
        Some(ds) => {
            let dir = ds.join(&images);
            let has = dir.is_dir();
            (
                llff_split(colmap_views_with_images(ds, &dir, res)?, a.llffhold),
                has,
            )
        }
        None => {
            let cj = paths.cameras_json.clone().with_context(|| {
                format!(
                    "no --dataset given and no cameras.json next to {}",
                    paths.ply.display()
                )
            })?;
            log::info!(
                "no dataset: cameras from {} at the derived size of '{images}' (D-NOIMG); no ground truth",
                cj.display()
            );
            (
                llff_split(json_views_derived(&cj, &images, res)?, a.llffhold),
                false,
            )
        }
    };
    if a.dataset.is_some()
        && paths.cfg_args.is_none()
        && (a.images.is_none() || a.resolution.is_none())
    {
        log::warn!(
            "!!! no cfg_args found for {} (neither <model>/cfg_args nor a {} sidecar): \
             using images folder '{images}' and resolution {:?}; if the model was trained \
             at another resolution (e.g. Mip-NeRF 360 images_4 / -r 1), pass --images and \
             --resolution or the metrics are wrong",
            paths.ply.display(),
            potr_io::sidecar_paths(&paths.ply).0.display(),
            res
        );
    }
    a.frame.apply(
        &splats,
        &paths,
        a.dataset.as_deref(),
        split.train.iter_mut().chain(&mut split.test),
    )?;
    ensure!(!split.train.is_empty(), "no training views");
    Ok(Scene {
        splats,
        ply: paths.ply.clone(),
        train: split.train.iter().map(|v| v.camera.clone()).collect(),
        test: split.test,
        has_gt,
        background: bg,
    })
}

/// Test-view metrics of one model.
#[derive(Clone, Copy, Debug, Default)]
pub struct TestMetrics {
    /// vs ground truth (8-bit quantized renders, like `potr eval`).
    pub psnr_gt: Option<f64>,
    pub ssim_gt: Option<f64>,
    /// vs the original model's renders (float, clamped to [0,1]).
    pub psnr_base: Option<f64>,
}

/// GPU + model state for evaluating pruned models.
pub struct Evaluator<'a> {
    pub ctx: &'a GpuContext,
    pub renderer: &'a Renderer,
    pub opts: RenderOptions,
    pub test: &'a [View],
    pub gts: Option<Vec<Vec<f32>>>,
    pub base: Vec<Vec<f32>>,
    pub with_ssim: bool,
}

impl<'a> Evaluator<'a> {
    pub fn new(
        ctx: &'a GpuContext,
        renderer: &'a Renderer,
        scene: &'a Scene,
        original: &GpuSplats,
        with_ssim: bool,
    ) -> Result<Self> {
        let opts = RenderOptions {
            background: scene.background,
            ..Default::default()
        };
        let gts = if scene.has_gt {
            Some(
                scene
                    .test
                    .iter()
                    .map(|v| {
                        potr_io::load_view_image(v)
                    })
                    .collect::<Result<Vec<_>>>()?,
            )
        } else {
            None
        };
        let mut base = Vec::with_capacity(scene.test.len());
        for v in &scene.test {
            base.push(clamp01(
                &renderer.render(ctx, original, &v.camera, &opts)?.rgb,
            ));
        }
        Ok(Self {
            ctx,
            renderer,
            opts,
            test: &scene.test,
            gts,
            base,
            with_ssim,
        })
    }

    pub fn eval(&self, g: &GpuSplats) -> Result<TestMetrics> {
        if self.test.is_empty() {
            return Ok(TestMetrics::default());
        }
        let (mut pg, mut sg, mut pb) = (0.0, 0.0, 0.0);
        for (i, v) in self.test.iter().enumerate() {
            let rgb = self
                .renderer
                .render(self.ctx, g, &v.camera, &self.opts)?
                .rgb;
            pb += psnr(&clamp01(&rgb), &self.base[i]);
            if let Some(gts) = &self.gts {
                let q = quantize_u8(&rgb);
                pg += psnr(&q, &gts[i]);
                if self.with_ssim {
                    sg += ssim(
                        &q,
                        &gts[i],
                        v.camera.width as usize,
                        v.camera.height as usize,
                    );
                }
            }
        }
        let n = self.test.len() as f64;
        Ok(TestMetrics {
            psnr_gt: self.gts.as_ref().map(|_| pg / n),
            ssim_gt: (self.gts.is_some() && self.with_ssim).then_some(sg / n),
            psnr_base: Some(pb / n),
        })
    }
}

fn fmt_opt(v: Option<f64>, prec: usize) -> String {
    v.map_or_else(|| "-".into(), |x| format!("{x:.prec$}"))
}

fn removal_options(a: &SceneArgs, bg: [f32; 3]) -> RemovalOptions {
    RemovalOptions {
        render: RenderOptions {
            background: bg,
            ..Default::default()
        },
        subgroup_aggregation: !a.no_subgroup,
        ..Default::default()
    }
}

fn psnr_of_mse(mse: f64) -> f64 {
    -10.0 * mse.log10()
}

pub fn write_iteration_csv(path: &Path, iters: &[IterationStats]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        f,
        "iteration,splats_before,splats_after,candidates,candidate_importance,budget,\
         selected_importance,predicted_delta_mse,mse_before,mse_after,actual_delta_mse,\
         removal_s,iteration_s"
    )?;
    for it in iters {
        writeln!(
            f,
            "{},{},{},{},{:e},{:e},{:e},{:e},{:e},{:e},{:e},{:.3},{:.3}",
            it.iteration,
            it.splats_before,
            it.splats_after,
            it.candidates,
            it.candidate_importance,
            it.budget,
            it.selected_importance,
            it.predicted_delta_mse,
            it.mse_before,
            it.mse_after,
            it.actual_delta_mse(),
            it.removal_ms / 1e3,
            it.total_ms / 1e3
        )?;
    }
    Ok(())
}

pub struct PruneArgs {
    pub scene: SceneArgs,
    pub out: PathBuf,
    pub q: f64,
    pub delta_mse_max: Option<f64>,
    pub iterations: u32,
    pub stats: Option<PathBuf>,
}

pub fn prune_cmd(a: PruneArgs) -> Result<()> {
    let total = Instant::now();
    let scene = load_scene(&a.scene)?;
    let dmax = a.delta_mse_max.unwrap_or_else(|| delta_mse_max_from_q(a.q));
    println!(
        "model {}  splats {}  train views {}  test views {} ({})  size {}x{}  background {:?}",
        scene.ply.display(),
        scene.splats.len(),
        scene.train.len(),
        scene.test.len(),
        if scene.has_gt {
            "with ground truth"
        } else {
            "no ground truth"
        },
        scene.train[0].width,
        scene.train[0].height,
        scene.background
    );
    println!(
        "ΔMSE_MAX {:.4e} (log10 {:.2}{})  iterations {}  a {}",
        dmax,
        dmax.log10(),
        if a.delta_mse_max.is_some() {
            String::new()
        } else {
            format!(", q = {}", a.q)
        },
        a.iterations,
        a.scene.a
    );
    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let mut pass = RemovalPass::new(&ctx);
    let removal = removal_options(&a.scene, scene.background);
    let mut g = GpuSplats::upload(&ctx, &scene.splats)?;

    let t = Instant::now();
    let targets = render_targets(&ctx, &renderer, &g, &scene.train, &removal.render)?;
    println!(
        "c_t: {} training renders of the input model in {:.2} s ({:.0} MB)",
        targets.len(),
        t.elapsed().as_secs_f64(),
        targets.iter().map(|v| v.len() * 4).sum::<usize>() as f64 / 1e6
    );
    let ev = Evaluator::new(&ctx, &renderer, &scene, &g, true)?;
    let before = ev.eval(&g)?;

    let cfg = PruneConfig {
        iterations: a.iterations,
        a: a.scene.a,
        ..PruneConfig::new(dmax, removal)
    };
    println!(
        "{:>4} {:>10} {:>10} {:>10} {:>11} {:>11} {:>11} {:>11} {:>7}",
        "iter",
        "before",
        "after",
        "|C|",
        "B_prune",
        "Σ_S ΔMSE",
        "actual ΔMSE",
        "MSE vs c_t",
        "time s"
    );
    let res: PruneResult = prune(
        &ctx,
        &renderer,
        &mut pass,
        &mut g,
        &scene.train,
        &targets,
        &cfg,
        |it| {
            println!(
                "{:>4} {:>10} {:>10} {:>10} {:>11.4e} {:>11.4e} {:>11.4e} {:>11.4e} {:>7.2}",
                it.iteration,
                it.splats_before,
                it.splats_after,
                it.candidates,
                it.budget,
                it.predicted_delta_mse,
                it.actual_delta_mse(),
                it.mse_after,
                it.total_ms / 1e3
            )
        },
    )?;
    let after = ev.eval(&g)?;
    let n0 = scene.splats.len();
    let n1 = res.kept.len();
    let pruned = scene.splats.select(&res.kept);
    write_ply(&a.out, &pruned)?;
    crate::write_sidecars_logged(&a.scene.model, &a.out)?;
    crate::encode_cmd::record_eval_settings(&a.out, &a.scene)?;
    if let Some(p) = &a.stats {
        write_iteration_csv(p, &res.iterations)?;
    }
    let it_ms: Vec<f64> = res.iterations.iter().map(|i| i.total_ms).collect();
    println!("----");
    println!(
        "splats            {n0} -> {n1} ({:.2} % removed)",
        100.0 * (n0 - n1) as f64 / n0 as f64
    );
    println!(
        "test PSNR vs GT   {} -> {}",
        fmt_opt(before.psnr_gt, 3),
        fmt_opt(after.psnr_gt, 3)
    );
    println!(
        "test SSIM vs GT   {} -> {}",
        fmt_opt(before.ssim_gt, 4),
        fmt_opt(after.ssim_gt, 4)
    );
    println!(
        "test PSNR vs original renders  {}",
        fmt_opt(after.psnr_base, 3)
    );
    println!(
        "train MSE vs c_t  {:.4e} (PSNR {:.2} dB); Σ over iterations of predicted ΔMSE {:.4e}",
        res.final_mse,
        psnr_of_mse(res.final_mse),
        res.iterations
            .iter()
            .map(|i| i.predicted_delta_mse)
            .sum::<f64>()
    );
    println!(
        "pruning time      {:.1} s over {} iterations{} (first {:.2} s, mean {:.2} s, last {:.2} s per iteration)",
        res.total_ms / 1e3,
        res.iterations.len(),
        if res.stopped_early { " (stopped early: no candidates left)" } else { "" },
        it_ms[0] / 1e3,
        it_ms.iter().sum::<f64>() / it_ms.len() as f64 / 1e3,
        it_ms[it_ms.len() - 1] / 1e3
    );
    println!("wrote {}", a.out.display());
    println!("total wall time   {:.1} s", total.elapsed().as_secs_f64());
    Ok(())
}

pub struct SweepArgs {
    pub scene: SceneArgs,
    pub log10_dmax: Vec<f64>,
    pub iterations: Vec<u32>,
    pub out: PathBuf,
    pub no_ssim: bool,
}

/// Parse "a:b:step" or a comma-separated list of values.
pub fn parse_list_f64(s: &str) -> Result<Vec<f64>> {
    if let Some((range, step)) = s.rsplit_once(':').and_then(|(r, st)| {
        let (a, b) = r.split_once(':')?;
        Some(((a.to_string(), b.to_string()), st.to_string()))
    }) {
        let (a, b): (f64, f64) = (range.0.trim().parse()?, range.1.trim().parse()?);
        let step: f64 = step.trim().parse()?;
        ensure!(step != 0.0 && (b - a) / step >= 0.0, "bad range {s}");
        let n = ((b - a) / step + 1e-9).floor() as usize;
        return Ok((0..=n).map(|i| a + step * i as f64).collect());
    }
    s.split(',')
        .map(|v| v.trim().parse::<f64>().map_err(Into::into))
        .collect()
}

pub fn sweep_cmd(a: SweepArgs) -> Result<()> {
    let scene = load_scene(&a.scene)?;
    println!(
        "model {}  splats {}  train views {}  test views {} ({})  size {}x{}",
        scene.ply.display(),
        scene.splats.len(),
        scene.train.len(),
        scene.test.len(),
        if scene.has_gt {
            "with ground truth"
        } else {
            "no ground truth"
        },
        scene.train[0].width,
        scene.train[0].height
    );
    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let mut pass = RemovalPass::new(&ctx);
    let removal = removal_options(&a.scene, scene.background);
    let original = GpuSplats::upload(&ctx, &scene.splats)?;
    let targets = render_targets(&ctx, &renderer, &original, &scene.train, &removal.render)?;
    let ev = Evaluator::new(&ctx, &renderer, &scene, &original, !a.no_ssim)?;
    let base = ev.eval(&original)?;
    drop(original);

    let mut f = std::fs::File::create(&a.out)?;
    writeln!(
        f,
        "iterations,log10_delta_mse_max,delta_mse_max,splats_before,splats_after,removed_pct,\
         psnr_gt,ssim_gt,psnr_vs_original,train_mse_ct,train_psnr_ct,time_s,time_per_iteration_s,\
         iterations_run"
    )?;
    let n0 = scene.splats.len();
    writeln!(
        f,
        "0,,,{n0},{n0},0,{},{},{},0,inf,0,0,0",
        fmt_opt(base.psnr_gt, 4),
        fmt_opt(base.ssim_gt, 5),
        fmt_opt(base.psnr_base, 4)
    )?;
    println!(
        "{:>5} {:>7} {:>10} {:>8} {:>8} {:>7} {:>9} {:>9} {:>8} {:>8}",
        "iters",
        "log10",
        "splats",
        "removed%",
        "PSNR_gt",
        "SSIM_gt",
        "PSNR_orig",
        "PSNR_ct",
        "time s",
        "s/iter"
    );
    println!(
        "{:>5} {:>7} {:>10} {:>8.2} {:>8} {:>7} {:>9} {:>9} {:>8} {:>8}",
        0,
        "-",
        n0,
        0.0,
        fmt_opt(base.psnr_gt, 3),
        fmt_opt(base.ssim_gt, 4),
        "inf",
        "inf",
        "-",
        "-"
    );
    for &iters in &a.iterations {
        for &l in &a.log10_dmax {
            let dmax = 10f64.powf(l);
            let cfg = PruneConfig {
                iterations: iters,
                a: a.scene.a,
                ..PruneConfig::new(dmax, removal)
            };
            let mut g = GpuSplats::upload(&ctx, &scene.splats)?;
            let res = prune(
                &ctx,
                &renderer,
                &mut pass,
                &mut g,
                &scene.train,
                &targets,
                &cfg,
                |_| {},
            )?;
            let m = ev.eval(&g)?;
            let n1 = res.kept.len();
            let removed = 100.0 * (n0 - n1) as f64 / n0 as f64;
            let secs = res.total_ms / 1e3;
            let per_iter = secs / res.iterations.len() as f64;
            writeln!(
                f,
                "{iters},{l},{dmax:e},{n0},{n1},{removed:.4},{},{},{},{:e},{:.4},{secs:.2},{per_iter:.3},{}",
                fmt_opt(m.psnr_gt, 4),
                fmt_opt(m.ssim_gt, 5),
                fmt_opt(m.psnr_base, 4),
                res.final_mse,
                psnr_of_mse(res.final_mse),
                res.iterations.len()
            )?;
            f.flush()?;
            println!(
                "{:>5} {:>7.2} {:>10} {:>8.2} {:>8} {:>7} {:>9} {:>9.2} {:>8.1} {:>8.2}",
                iters,
                l,
                n1,
                removed,
                fmt_opt(m.psnr_gt, 3),
                fmt_opt(m.ssim_gt, 4),
                fmt_opt(m.psnr_base, 2),
                psnr_of_mse(res.final_mse),
                secs,
                per_iter
            );
        }
    }
    println!("wrote {}", a.out.display());
    Ok(())
}

pub const DEFAULT_SWEEP: &str = "-11:-6.5:0.5";
pub const DEFAULT_ITERS: u32 = DEFAULT_ITERATIONS;
