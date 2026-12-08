//! `potr compact` and `potr compact-sweep` (milestone 4, POTR Sec. IV-D, Fig. 9).

use anyhow::{ensure, Context, Result};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use potr_codec::color::{from_working, ColorModel};
use potr_codec::compact::{
    alpha_from_q, compact, lambda_from_q, CompactCameras, CompactConfig, CompactMode, ParallelMode,
    Visibility, WeightNorm,
};
use potr_codec::quant::{quantize_attributes, AcStats, QuantConfig};
use potr_io::write_ply;
use potr_render::removal::{removal_costs, RemovalOptions, RemovalPass, TargetSource};
use potr_render::{GpuContext, GpuSplats, RenderOptions, Renderer, Splats};

use crate::prune_cmd::{load_scene, Evaluator, Scene, SceneArgs, TestMetrics};

/// Compaction knobs shared by `compact` and `compact-sweep`.
#[derive(clap::Args, Clone, Debug)]
pub struct CompactArgs {
    /// Quality parameter q (Table II): λ = 10^-q, α = sigmoid(3q), SF = 1 + k·q.
    #[arg(long, default_value_t = 0.5)]
    pub q: f64,
    /// Chroma λ factor: λ_Co = λ_Cg = factor · λ (paper: 3).
    #[arg(long, default_value_t = 3.0)]
    pub chroma_factor: f64,
    /// Exponent p of the row weights (I/norm)^p (eqs. 20-21: 1, D-WPOW).
    #[arg(long, default_value_t = 1.0)]
    pub weight_power: f64,
    /// Colour model: ycocg | rgb (D-YCOCG).
    #[arg(long, default_value = "ycocg")]
    pub color: ColorModel,
    /// Pass-2 zero test |x| < t instead of "quantizes to 0" (D-2PASS).
    #[arg(long)]
    pub zero_threshold: Option<f64>,
    /// Disable the two-pass regularization.
    #[arg(long)]
    pub no_two_pass: bool,
    /// λ of the second pass relative to the first (1 = same ridge; 0 = least squares).
    #[arg(long, default_value_t = 1.0)]
    pub pass2_lambda_factor: f64,
    /// Disable parallel-column removal.
    #[arg(long)]
    pub no_parallel: bool,
    /// Parallel-column test reading(s) (D-PAR): default | nodc | unweighted |
    /// unweighted-nodc | all | band | centred | pass2only. `compact` uses the first,
    /// `compact-sweep` sweeps all of them (comma-separated).
    #[arg(long, default_value = "unweighted-nodc")]
    pub parallel_mode: String,
}

impl CompactArgs {
    pub fn parallel_modes(&self) -> Result<Vec<ParallelMode>> {
        self.parallel_mode
            .split(',')
            .map(|v| v.trim().parse())
            .collect()
    }

    fn config(&self, norm: WeightNorm) -> CompactConfig {
        CompactConfig {
            chroma_factor: self.chroma_factor,
            weight_norm: norm,
            weight_power: self.weight_power,
            color: self.color,
            zero_threshold: self.zero_threshold,
            two_pass: !self.no_two_pass,
            pass2_lambda_factor: self.pass2_lambda_factor,
            parallel_removal: !self.no_parallel,
            parallel_mode: self
                .parallel_modes()
                .ok()
                .and_then(|m| m.first().copied())
                .unwrap_or_default(),
            ..CompactConfig::from_q(self.q)
        }
    }

    fn quant(&self) -> QuantConfig {
        QuantConfig {
            color: self.color,
            ..QuantConfig::from_q(self.q)
        }
    }
}

/// Peak resident memory of this process (Linux VmHWM), in MB.
pub fn peak_rss_mb() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

/// Importance pass on the training views (c_t = current render), returning the
/// per-splat visibility lists.
fn visibility(
    ctx: &GpuContext,
    renderer: &Renderer,
    g: &GpuSplats,
    scene: &Scene,
    no_subgroup: bool,
) -> Result<(Visibility, f64, f64)> {
    let t = Instant::now();
    let mut pass = RemovalPass::new(ctx);
    let opts = RemovalOptions {
        render: RenderOptions {
            background: scene.background,
            ..Default::default()
        },
        subgroup_aggregation: !no_subgroup,
        collect_per_camera: true,
        ..Default::default()
    };
    let stats = removal_costs(
        ctx,
        renderer,
        &mut pass,
        g,
        &scene.train,
        TargetSource::Current,
        &opts,
    )?;
    let pass_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let per = stats
        .per_camera_importance
        .context("per-camera importance missing")?;
    let vis = Visibility::from_per_camera(&per, scene.splats.len())?;
    Ok((vis, pass_s, t.elapsed().as_secs_f64()))
}

fn fmt_opt(v: Option<f64>, prec: usize) -> String {
    v.map_or_else(|| "-".into(), |x| format!("{x:.prec$}"))
}

pub struct CompactCmd {
    pub scene: SceneArgs,
    pub opts: CompactArgs,
    pub out: Option<PathBuf>,
    pub lambda: Option<f64>,
    pub alpha: Option<f64>,
    pub weight_norm: WeightNorm,
    pub quantize: bool,
    pub eval: bool,
}

pub fn compact_cmd(a: CompactCmd) -> Result<()> {
    let total = Instant::now();
    let t = Instant::now();
    let scene = load_scene(&a.scene)?;
    let load_s = t.elapsed().as_secs_f64();
    ensure!(scene.splats.sh_degree == 3, "SH degree 3 expected");
    let mut cfg = a.opts.config(a.weight_norm);
    if let Some(l) = a.lambda {
        cfg.lambda = l;
    }
    if let Some(al) = a.alpha {
        cfg.alpha = al;
    }
    let qcfg = a.opts.quant();
    println!(
        "model {}  splats {}  train views {}  test views {}",
        scene.ply.display(),
        scene.splats.len(),
        scene.train.len(),
        scene.test.len()
    );
    println!(
        "λ {:.4e} (log10 {:.2})  α {:.4}  chroma ×{}  weight norm {} power {}  colour {}  two-pass {} (pass-2 λ ×{})  parallel {} ({})  SF_SH {}",
        cfg.lambda,
        cfg.lambda.log10(),
        cfg.alpha,
        cfg.chroma_factor,
        cfg.weight_norm,
        cfg.weight_power,
        cfg.color,
        cfg.two_pass,
        cfg.pass2_lambda_factor,
        cfg.parallel_removal,
        cfg.parallel_mode,
        cfg.sf_sh
    );
    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let g = GpuSplats::upload(&ctx, &scene.splats)?;
    let (vis, pass_s, transpose_s) = visibility(&ctx, &renderer, &g, &scene, a.scene.no_subgroup)?;
    println!(
        "importance pass {:.2} s ({} views), transpose {:.2} s: {} (splat, camera) pairs, {:.0} MB",
        pass_s,
        scene.train.len(),
        transpose_s,
        vis.cams.len(),
        vis.bytes() as f64 / 1e6
    );
    let cams = CompactCameras::from_cameras(&scene.train);
    let before: AcStats = quantize_attributes(&scene.splats, None, &qcfg).ac_stats();
    let res = compact(&scene.splats, &cams, &vis, &cfg)?;
    let s = &res.stats;
    println!(
        "compaction {:.2} s on {} threads ({:.0} splats/s): {} invisible splats, mean {:.1} views/splat, \
         {} AC columns removed as parallel/zero, {} AC values zeroed by pass 2, {} Cholesky retries",
        s.ms / 1e3,
        rayon::current_num_threads(),
        s.splats as f64 / (s.ms / 1e3),
        s.invisible,
        s.rows as f64 / s.splats.max(1) as f64,
        s.parallel_removed,
        s.two_pass_zeroed,
        s.retries
    );
    let t = Instant::now();
    let qa = quantize_attributes(&scene.splats, Some(&res.sh), &qcfg);
    let after = qa.ac_stats();
    let out_model = if a.quantize {
        qa.dequantize(&scene.splats.means)
    } else {
        Splats {
            sh: from_working(&res.sh, res.color),
            ..scene.splats.clone()
        }
    };
    let quant_s = t.elapsed().as_secs_f64();
    println!(
        "AC sparsity (quantized, SF {}): {:.4} -> {:.4}  ({:.2}x fewer non-zero)",
        qcfg.sf_sh,
        before.sparsity(),
        after.sparsity(),
        (before.total - before.zero) as f64 / (after.total - after.zero).max(1) as f64
    );
    println!(
        "mean |x̂| of non-zero AC (quantization units): {:.3} -> {:.3}",
        before.mean_abs_nonzero(),
        after.mean_abs_nonzero()
    );
    if a.eval {
        let ev = Evaluator::new(&ctx, &renderer, &scene, &g, true)?;
        let m0 = ev.eval(&g)?;
        let gq = GpuSplats::upload(&ctx, &out_model)?;
        let m1 = ev.eval(&gq)?;
        println!(
            "test PSNR {} -> {}   SSIM {} -> {}   PSNR vs input renders {}  ({})",
            fmt_opt(m0.psnr_gt, 3),
            fmt_opt(m1.psnr_gt, 3),
            fmt_opt(m0.ssim_gt, 4),
            fmt_opt(m1.ssim_gt, 4),
            fmt_opt(m1.psnr_base, 3),
            if a.quantize {
                "compacted + quantized; positions unquantized"
            } else {
                "compacted, unquantized"
            }
        );
    }
    if let Some(p) = &a.out {
        write_ply(p, &out_model)?;
        crate::write_sidecars_logged(&a.scene.model, p)?;
        crate::encode_cmd::record_eval_settings(p, &a.scene)?;
        println!("wrote {}", p.display());
    }
    println!(
        "timings: load {:.2} s, importance {:.2} s, transpose {:.2} s, compaction {:.2} s, quantize {:.2} s, total {:.1} s; peak RSS {} MB",
        load_s,
        pass_s,
        transpose_s,
        s.ms / 1e3,
        quant_s,
        total.elapsed().as_secs_f64(),
        fmt_opt(peak_rss_mb(), 0)
    );
    Ok(())
}

/// "a:b:step" ranges and single values, comma separated.
pub fn parse_values(s: &str) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    for part in s.split(',') {
        let p: Vec<&str> = part.split(':').collect();
        match p.len() {
            1 => v.push(p[0].trim().parse()?),
            3 => {
                let (a, b, st): (f64, f64, f64) =
                    (p[0].trim().parse()?, p[1].trim().parse()?, p[2].trim().parse()?);
                ensure!(st > 0.0 && b >= a, "bad range {part}");
                let n = ((b - a) / st + 1e-9).floor() as usize;
                v.extend((0..=n).map(|i| a + st * i as f64));
            }
            _ => anyhow::bail!("bad value list entry '{part}'"),
        }
    }
    ensure!(v.iter().all(|x| x.is_finite()), "non-finite value in '{s}'");
    v.sort_by(|a, b| a.total_cmp(b));
    v.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    Ok(v)
}

pub struct SweepCmd {
    pub scene: SceneArgs,
    pub opts: CompactArgs,
    pub log10_lambda: Vec<f64>,
    pub alphas: Vec<f64>,
    pub weight_norms: Vec<WeightNorm>,
    pub out: PathBuf,
    pub no_ssim: bool,
    pub no_baselines: bool,
    pub no_table2: bool,
}

pub fn sweep_cmd(a: SweepCmd) -> Result<()> {
    let scene = load_scene(&a.scene)?;
    ensure!(scene.splats.sh_degree == 3, "SH degree 3 expected");
    println!(
        "model {}  splats {}  train views {}  test views {}",
        scene.ply.display(),
        scene.splats.len(),
        scene.train.len(),
        scene.test.len()
    );
    let ctx = GpuContext::new()?;
    let renderer = Renderer::new(&ctx);
    let g = GpuSplats::upload(&ctx, &scene.splats)?;
    let (vis, pass_s, _) = visibility(&ctx, &renderer, &g, &scene, a.scene.no_subgroup)?;
    println!("importance pass {pass_s:.2} s (computed once for the sweep)");
    let cams = CompactCameras::from_cameras(&scene.train);
    let ev = Evaluator::new(&ctx, &renderer, &scene, &g, !a.no_ssim)?;
    let unq = ev.eval(&g)?;
    drop(g);
    let qcfg = a.opts.quant();

    let mut f = std::io::BufWriter::new(std::fs::File::create(&a.out)?);
    writeln!(
        f,
        "label,weight_norm,weight_power,pass2_lambda_factor,color,log10_lambda,lambda,alpha,two_pass,parallel,parallel_mode,\
         sparsity,mean_abs_nonzero_q,mean_abs_nonzero,nonzero_ac,psnr,ssim,psnr_vs_input,\
         compact_s,eval_s"
    )?;
    writeln!(
        f,
        "unquantized,,,,,,,,,,,,,,,{},{},{},0,0",
        fmt_opt(unq.psnr_gt, 4),
        fmt_opt(unq.ssim_gt, 5),
        fmt_opt(unq.psnr_base, 4)
    )?;
    println!(
        "unquantized input: PSNR {}  SSIM {}",
        fmt_opt(unq.psnr_gt, 3),
        fmt_opt(unq.ssim_gt, 4)
    );
    println!(
        "{:<12} {:>6} {:>15} {:>7} {:>5} {:>8} {:>7} {:>8} {:>7} {:>7} {:>6}",
        "label", "norm", "parallel", "log10λ", "α", "sparsity", "mean|q|", "PSNR", "SSIM", "comp s", "eval s"
    );

    let run = |label: &str, cfg: CompactConfig, f: &mut dyn Write| -> Result<()> {
        let res = compact(&scene.splats, &cams, &vis, &cfg)?;
        let te = Instant::now();
        let qa = quantize_attributes(&scene.splats, Some(&res.sh), &qcfg);
        let st = qa.ac_stats();
        let model = qa.dequantize(&scene.splats.means);
        let gq = GpuSplats::upload(&ctx, &model)?;
        let m: TestMetrics = ev.eval(&gq)?;
        let eval_s = te.elapsed().as_secs_f64();
        let ll = if cfg.mode == CompactMode::Ridge {
            format!("{:.3}", cfg.lambda.log10())
        } else {
            String::new()
        };
        writeln!(
            f,
            "{label},{},{},{},{},{ll},{:e},{},{},{},{},{:.6},{:.4},{:.6},{},{},{},{},{:.3},{:.3}",
            cfg.weight_norm,
            cfg.weight_power,
            cfg.pass2_lambda_factor,
            cfg.color,
            cfg.lambda,
            cfg.alpha,
            cfg.two_pass,
            cfg.parallel_removal,
            cfg.parallel_mode,
            st.sparsity(),
            st.mean_abs_nonzero(),
            st.mean_abs_nonzero() / qcfg.sf_sh,
            st.total - st.zero,
            fmt_opt(m.psnr_gt, 4),
            fmt_opt(m.ssim_gt, 5),
            fmt_opt(m.psnr_base, 4),
            res.stats.ms / 1e3,
            eval_s
        )?;
        f.flush()?;
        println!(
            "{:<12} {:>6} {:>15} {:>7} {:>5.2} {:>8.4} {:>7.3} {:>8} {:>7} {:>7.2} {:>6.2}",
            label,
            cfg.weight_norm.to_string(),
            cfg.parallel_mode.to_string(),
            if ll.is_empty() { "-".into() } else { ll.clone() },
            cfg.alpha,
            st.sparsity(),
            st.mean_abs_nonzero(),
            fmt_opt(m.psnr_gt, 3),
            fmt_opt(m.ssim_gt, 4),
            res.stats.ms / 1e3,
            eval_s
        );
        Ok(())
    };

    let base = a.opts.config(a.weight_norms[0]);
    if !a.no_baselines {
        run(
            "none",
            CompactConfig {
                mode: CompactMode::Identity,
                ..base
            },
            &mut f,
        )?;
        run(
            "dc_naive",
            CompactConfig {
                mode: CompactMode::DcOnlyNaive,
                ..base
            },
            &mut f,
        )?;
        run(
            "dc_inf",
            CompactConfig {
                mode: CompactMode::DcOnly,
                ..base
            },
            &mut f,
        )?;
    }
    let modes = a.opts.parallel_modes()?;
    for &mode in &modes {
        for &norm in &a.weight_norms {
            for &al in &a.alphas {
                for &ll in &a.log10_lambda {
                    let cfg = CompactConfig {
                        lambda: 10f64.powf(ll),
                        alpha: al,
                        parallel_mode: mode,
                        ..a.opts.config(norm)
                    };
                    run("ridge", cfg, &mut f)?;
                }
            }
        }
        if !a.no_table2 {
            // Table II point at this q.
            let cfg = CompactConfig {
                parallel_mode: mode,
                ..a.opts.config(a.weight_norms[0])
            };
            run("table2", cfg, &mut f)?;
        }
    }
    println!(
        "(table2 = Table II at q = {}: λ = {:.4}, α = {:.4})",
        a.opts.q,
        lambda_from_q(a.opts.q),
        alpha_from_q(a.opts.q)
    );
    println!("wrote {}; peak RSS {} MB", a.out.display(), fmt_opt(peak_rss_mb(), 0));
    Ok(())
}
