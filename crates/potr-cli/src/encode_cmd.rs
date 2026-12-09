//! `potr encode` / `potr decode` (milestone 5, POTR Sec. IV-E, Fig. 2).
//!
//! encode = prune(q) → SH energy compaction(q) (importance pass on the pruned model)
//! → quantize (eq. 22) → octree (eq. 23) → serialize → zstd. Every stage can be
//! skipped for the Table III ablations.

use anyhow::{ensure, Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use potr_codec::bitstream::{
    bit_identical, decode, encode_quantized, property_sizes, Encoded, Property, ZstdParams,
    DEFAULT_ZSTD_LEVEL,
};
use potr_codec::compact::{compact, CompactCameras, CompactConfig, Visibility, WeightNorm};
use potr_codec::octree::{tolerances, OctreeConfig};
use potr_codec::prune::{delta_mse_max_from_q, prune, PruneConfig};
use potr_codec::quant::{quantize_attributes, QuantConfig};
use potr_io::{write_ply, View};
use potr_render::metrics::{psnr, quantize_u8, ssim};
use potr_render::removal::{removal_costs, RemovalOptions, RemovalPass, TargetSource};
use potr_render::{render_targets, GpuContext, GpuSplats, RenderOptions, Renderer, Splats};

use crate::compact_cmd::{peak_rss_mb, CompactArgs};
use crate::prune_cmd::{load_scene, SceneArgs};

#[derive(clap::Args, Clone, Debug)]
pub struct EncodeArgs {
    #[command(flatten)]
    pub scene: SceneArgs,
    /// Compaction knobs; also --q (all Table II hyperparameters) and --color.
    #[command(flatten)]
    pub compact: CompactArgs,
    /// Output .potr file.
    #[arg(long)]
    pub out: PathBuf,
    /// Write a one-row CSV with timings, splat counts and per-property sizes.
    #[arg(long)]
    pub stats: Option<PathBuf>,
    /// Skip pruning (Table III ablations).
    #[arg(long)]
    pub no_prune: bool,
    /// Skip SH energy compaction (coefficients are only converted to --color).
    #[arg(long)]
    pub no_compact: bool,
    /// Store the payload uncompressed (Table III "+Serialization & Quantization").
    #[arg(long)]
    pub no_zstd: bool,
    #[arg(long, default_value_t = DEFAULT_ZSTD_LEVEL)]
    pub zstd_level: i32,
    /// zstd worker threads (0 = single-threaded, the default; D-ZSTD).
    #[arg(long, default_value_t = 0)]
    pub zstd_threads: u32,
    /// zstd API: bulk (one-shot, default) | stream (pledged size, as the zstd CLI; D-ZSTD).
    #[arg(long, default_value = "bulk")]
    pub zstd_mode: potr_codec::bitstream::ZstdMode,
    /// Pruning iterations (Table II: 48).
    #[arg(long, default_value_t = potr_codec::prune::DEFAULT_ITERATIONS)]
    pub iterations: u32,
    /// Explicit ΔMSE_MAX (default 10^(-8.8-2q)).
    #[arg(long)]
    pub delta_mse_max: Option<f64>,
    /// λ (default 10^-q).
    #[arg(long)]
    pub lambda: Option<f64>,
    /// α (default sigmoid(3q)).
    #[arg(long)]
    pub alpha: Option<f64>,
    /// Importance normalisation of the compaction weights (D-W).
    #[arg(long, default_value = "pixels")]
    pub weight_norm: WeightNorm,
    /// γ of eq. 23 (default 5·10^(-3-5q)).
    #[arg(long)]
    pub gamma: Option<f64>,
    /// β of eq. 23 (default 1.4e-4·q).
    #[arg(long)]
    pub beta: Option<f64>,
    /// Maximum octree depth (D-OCT).
    #[arg(long, default_value_t = potr_codec::octree::DEFAULT_MAX_DEPTH)]
    pub max_depth: u32,
    /// Scale quantization domain: linear (activated) | log (D-QSCALE).
    #[arg(long, default_value = "linear")]
    pub scale_domain: potr_codec::ScaleDomain,
    /// Minimum plane width in bytes, 1 | 2 | 4 (D-INTW: 1 = smallest that fits).
    #[arg(long, default_value_t = 1)]
    pub min_width: u8,
    /// Table IV: compressed size of each property by ablation (7 extra zstd runs).
    #[arg(long)]
    pub property_sizes: bool,
    /// Evaluate the encoder's dequantized model on the test views.
    #[arg(long)]
    pub eval: bool,
    /// LPIPS in the --eval metrics (D-LPIPS).
    #[command(flatten)]
    pub lpips: crate::LpipsArgs,
    /// Also write the encoder's dequantized model as a PLY.
    #[arg(long)]
    pub dequantized_ply: Option<PathBuf>,
    /// Skip decoding the written file and comparing it with the encoder's model.
    #[arg(long)]
    pub no_verify: bool,
}

/// Importance pass on the training views (c_t = current render) → visibility lists.
fn visibility(
    ctx: &GpuContext,
    renderer: &Renderer,
    g: &GpuSplats,
    train: &[potr_render::Camera],
    bg: [f32; 3],
    no_subgroup: bool,
    n: usize,
) -> Result<Visibility> {
    let mut pass = RemovalPass::new(ctx);
    let opts = RemovalOptions {
        render: RenderOptions {
            background: bg,
            ..Default::default()
        },
        subgroup_aggregation: !no_subgroup,
        collect_per_camera: true,
        ..Default::default()
    };
    let stats = removal_costs(ctx, renderer, &mut pass, g, train, TargetSource::Current, &opts)?;
    let per = stats
        .per_camera_importance
        .context("per-camera importance missing")?;
    Visibility::from_per_camera(&per, n)
}

/// Test-view metrics of one model.
#[derive(Clone, Copy, Debug)]
pub struct EvalMetrics {
    pub psnr: f64,
    pub ssim: f64,
    /// LPIPS-VGG (D-LPIPS), when an evaluator was given.
    pub lpips: Option<f64>,
}

impl EvalMetrics {
    /// "PSNR p  SSIM s[  LPIPS l]".
    pub fn fmt(&self) -> String {
        format!(
            "PSNR {:.3}  SSIM {:.4}{}",
            self.psnr,
            self.ssim,
            self.lpips.map_or(String::new(), |l| format!("  LPIPS {l:.4}"))
        )
    }
}

/// Test-view PSNR / SSIM (and LPIPS) against ground truth (8-bit renders, as
/// `potr eval`).
pub fn eval_test(
    ctx: &GpuContext,
    renderer: &Renderer,
    splats: &Splats,
    test: &[View],
    bg: [f32; 3],
    lpips: Option<&potr_render::Lpips>,
) -> Result<EvalMetrics> {
    ensure!(!test.is_empty(), "no test views");
    let g = GpuSplats::upload(ctx, splats)?;
    let opts = RenderOptions {
        background: bg,
        ..Default::default()
    };
    let (mut p, mut s, mut l) = (0.0, 0.0, 0.0);
    for v in test {
        let gt = potr_io::load_view_image(v)?;
        let img = quantize_u8(&renderer.render(ctx, &g, &v.camera, &opts)?.rgb);
        p += psnr(&img, &gt);
        s += ssim(&img, &gt, v.camera.width as usize, v.camera.height as usize);
        if let Some(lp) = lpips {
            l += lp.distance(ctx, &img, &gt, v.camera.width, v.camera.height)?;
        }
    }
    let n = test.len() as f64;
    Ok(EvalMetrics {
        psnr: p / n,
        ssim: s / n,
        lpips: lpips.map(|_| l / n),
    })
}

#[derive(Default)]
struct Timings {
    load: f64,
    prune: f64,
    importance: f64,
    compact: f64,
    quantize: f64,
    tolerances: f64,
    octree: f64,
    serialize: f64,
    zstd: f64,
    write: f64,
}

impl Timings {
    fn total(&self) -> f64 {
        self.load
            + self.prune
            + self.importance
            + self.compact
            + self.quantize
            + self.tolerances
            + self.octree
            + self.serialize
            + self.zstd
            + self.write
    }
}

pub fn encode_cmd(a: EncodeArgs) -> Result<()> {
    let wall = Instant::now();
    let mut tm = Timings::default();
    let q = a.compact.q;
    let t = Instant::now();
    let scene = load_scene(&a.scene)?;
    tm.load = t.elapsed().as_secs_f64();
    let n_in = scene.splats.len();
    ensure!(n_in > 0, "empty model");
    println!(
        "model {}  splats {}  train views {}  test views {}  q {}",
        scene.ply.display(),
        n_in,
        scene.train.len(),
        scene.test.len(),
        q
    );
    let need_gpu = !a.no_prune || !a.no_compact || a.eval;
    let gpu = if need_gpu {
        let ctx = GpuContext::new()?;
        let renderer = Renderer::new(&ctx);
        Some((ctx, renderer))
    } else {
        None
    };

    // 1. Pruning (Sec. IV-C).
    let pruned = if a.no_prune {
        scene.splats.clone()
    } else {
        let (ctx, renderer) = gpu.as_ref().unwrap();
        let t = Instant::now();
        let removal = RemovalOptions {
            render: RenderOptions {
                background: scene.background,
                ..Default::default()
            },
            subgroup_aggregation: !a.scene.no_subgroup,
            ..Default::default()
        };
        let mut pass = RemovalPass::new(ctx);
        let mut g = GpuSplats::upload(ctx, &scene.splats)?;
        let targets = render_targets(ctx, renderer, &g, &scene.train, &removal.render)?;
        let dmax = a.delta_mse_max.unwrap_or_else(|| delta_mse_max_from_q(q));
        let cfg = PruneConfig {
            iterations: a.iterations,
            a: a.scene.a,
            ..PruneConfig::new(dmax, removal)
        };
        let res = prune(
            ctx,
            renderer,
            &mut pass,
            &mut g,
            &scene.train,
            &targets,
            &cfg,
            |_| {},
        )?;
        drop(g);
        tm.prune = t.elapsed().as_secs_f64();
        println!(
            "prune: ΔMSE_MAX {:.3e}, {} iterations: {} -> {} splats ({:.2} % removed) in {:.1} s",
            dmax,
            res.iterations.len(),
            n_in,
            res.kept.len(),
            100.0 * (n_in - res.kept.len()) as f64 / n_in as f64,
            tm.prune
        );
        scene.splats.select(&res.kept)
    };
    let n = pruned.len();

    // 2. SH energy compaction (Sec. IV-D) on the pruned model.
    let qcfg = QuantConfig {
        color: a.compact.color,
        scale_domain: a.scale_domain,
        ..QuantConfig::from_q(q)
    };
    let compacted_sh = if a.no_compact {
        None
    } else {
        let (ctx, renderer) = gpu.as_ref().unwrap();
        let t = Instant::now();
        let g = GpuSplats::upload(ctx, &pruned)?;
        let vis = visibility(
            ctx,
            renderer,
            &g,
            &scene.train,
            scene.background,
            a.scene.no_subgroup,
            n,
        )?;
        drop(g);
        tm.importance = t.elapsed().as_secs_f64();
        let o = &a.compact;
        let cfg = CompactConfig {
            chroma_factor: o.chroma_factor,
            weight_norm: a.weight_norm,
            weight_power: o.weight_power,
            color: o.color,
            zero_threshold: o.zero_threshold,
            two_pass: !o.no_two_pass,
            pass2_lambda_factor: o.pass2_lambda_factor,
            parallel_removal: !o.no_parallel,
            lambda: a.lambda.unwrap_or_else(|| potr_codec::lambda_from_q(q)),
            alpha: a.alpha.unwrap_or_else(|| potr_codec::alpha_from_q(q)),
            ..CompactConfig::from_q(q)
        };
        let t = Instant::now();
        let cams = CompactCameras::from_cameras(&scene.train);
        let res = compact(&pruned, &cams, &vis, &cfg)?;
        tm.compact = t.elapsed().as_secs_f64();
        println!(
            "compact: λ {:.4e} α {:.4} colour {} weights {}: importance pass {:.1} s, solve {:.1} s",
            cfg.lambda, cfg.alpha, cfg.color, cfg.weight_norm, tm.importance, tm.compact
        );
        Some(res.sh)
    };

    // 3. Quantization (eq. 22).
    let t = Instant::now();
    let qa = quantize_attributes(&pruned, compacted_sh.as_deref(), &qcfg);
    tm.quantize = t.elapsed().as_secs_f64();
    let ac = qa.ac_stats();

    // 4. Octree (eq. 23) + serialization + zstd.
    let ocfg = OctreeConfig {
        gamma: a.gamma.unwrap_or_else(|| potr_codec::octree::gamma_from_q(q)),
        beta: a.beta.unwrap_or_else(|| potr_codec::octree::beta_from_q(q)),
        max_depth: a.max_depth,
    };
    let t = Instant::now();
    let eyes: Vec<[f64; 3]> = scene.train.iter().map(|c| c.center()).collect();
    let tol = tolerances(&pruned.means, &eyes, &ocfg);
    tm.tolerances = t.elapsed().as_secs_f64();
    let zl = (!a.no_zstd).then_some(a.zstd_level);
    let zp = ZstdParams {
        mode: a.zstd_mode,
        threads: a.zstd_threads,
    };
    let enc: Encoded = encode_quantized(&pruned.means, &tol, ocfg.max_depth, &qa, zl, zp, a.min_width)?;
    tm.octree = enc.octree_ms / 1e3;
    tm.serialize = enc.serialize_ms / 1e3;
    tm.zstd = enc.zstd_ms / 1e3;
    let t = Instant::now();
    std::fs::write(&a.out, &enc.bytes)?;
    crate::write_sidecars_logged(&a.scene.model, &a.out)?;
    record_eval_settings(&a.out, &a.scene)?;
    tm.write = t.elapsed().as_secs_f64();
    let size = enc.bytes.len();
    let os = &enc.octree.stats;
    println!(
        "octree: γ {:.3e} β {:.3e} max depth {}: {} nodes ({:.3} per splat), {} leaves, {} at max depth \
         ({} splats share a leaf, {} violate eq. 23), mean depth {:.2}, mean |µ-µ̂| {:.3e} (max {:.3e})",
        ocfg.gamma,
        ocfg.beta,
        ocfg.max_depth,
        os.nodes,
        os.nodes as f64 / n as f64,
        os.leaves,
        os.max_depth_leaves,
        os.shared_splats,
        os.violating,
        os.mean_depth,
        os.mean_error,
        os.max_error
    );
    println!(
        "quantized: SF sh {} opacity {} rotation {} scale {} ({}) colour {}; AC sparsity {:.4}; plane widths {:?}",
        qcfg.sf_sh,
        qcfg.sf_opacity,
        qcfg.sf_rotation,
        qcfg.sf_scale,
        qcfg.scale_domain,
        qcfg.color,
        ac.sparsity(),
        enc.streams.widths
    );
    let mb = |b: f64| b / 1e6;
    println!(
        "wrote {}: {} bytes ({:.3} MB, {:.3} bytes/splat), {} splats, raw payload {:.3} MB, header {} bytes",
        a.out.display(),
        size,
        mb(size as f64),
        size as f64 / n as f64,
        n,
        mb(enc.streams.payload_len() as f64),
        enc.streams.header_len()
    );

    // Table IV: per-property sizes.
    let mut prop_rows = Vec::new();
    if a.property_sizes {
        let t = Instant::now();
        let ps = property_sizes(&enc.streams, a.zstd_level, zp)?;
        let ablation_s = t.elapsed().as_secs_f64();
        println!(
            "{:<10} {:>12} {:>9} {:>14} {:>9} {:>7}",
            "property", "raw bytes", "raw B/sp", "ablation bytes", "B/splat", "share"
        );
        let tot: i64 = ps.rows.iter().map(|r| r.2).sum();
        for &(p, raw, c) in &ps.rows {
            println!(
                "{:<10} {:>12} {:>9.3} {:>14} {:>9.3} {:>6.1}%",
                p.name(),
                raw,
                raw as f64 / n as f64,
                c,
                c as f64 / n as f64,
                100.0 * c as f64 / tot as f64
            );
        }
        println!(
            "{:<10} {:>12} {:>9.3} {:>14} {:>9.3}   (full compressed payload {} bytes = {:.3} B/splat; ablations in {:.1} s)",
            "sum",
            ps.rows.iter().map(|r| r.1).sum::<usize>(),
            ps.rows.iter().map(|r| r.1).sum::<usize>() as f64 / n as f64,
            tot,
            tot as f64 / n as f64,
            ps.full_compressed,
            ps.full_compressed as f64 / n as f64,
            ablation_s
        );
        prop_rows = ps.rows;
    }

    // Verification: decode the file and compare with the encoder's dequantized model.
    let model = enc.dequantized();
    if !a.no_verify {
        let t = Instant::now();
        let bytes = std::fs::read(&a.out)?;
        let d = decode(&bytes)?.to_splats();
        let verify_s = t.elapsed().as_secs_f64();
        ensure!(
            bit_identical(&d, &model),
            "decode(encode(x)) differs from the encoder's dequantized model"
        );
        println!("verify: decode(file) is bit-identical to the encoder's dequantized model (decode {verify_s:.2} s)");
    }
    if let Some(p) = &a.dequantized_ply {
        write_ply(p, &model)?;
        crate::write_sidecars_logged(&a.scene.model, p)?;
        record_eval_settings(p, &a.scene)?;
        println!("wrote {}", p.display());
    }
    let mut metrics = None;
    if a.eval {
        let (ctx, renderer) = gpu.as_ref().unwrap();
        let lp = a
            .lpips
            .weights_if_enabled()
            .map(|p| potr_render::Lpips::from_file(ctx, &p))
            .transpose()?;
        let m = eval_test(ctx, renderer, &model, &scene.test, scene.background, lp.as_ref())?;
        println!("eval (encoder's dequantized model): test {}", m.fmt());
        metrics = Some(m);
    }
    println!(
        "timings (s): load {:.2}, prune {:.2}, importance {:.2}, compaction {:.2}, quantize {:.2}, \
         tolerances {:.2}, octree {:.2}, serialize {:.2}, zstd {:.2}, write {:.2}; encode total {:.1} \
         (excl. load {:.1}); wall {:.1}; peak RSS {:.0} MB",
        tm.load,
        tm.prune,
        tm.importance,
        tm.compact,
        tm.quantize,
        tm.tolerances,
        tm.octree,
        tm.serialize,
        tm.zstd,
        tm.write,
        tm.total(),
        tm.total() - tm.load,
        wall.elapsed().as_secs_f64(),
        peak_rss_mb().unwrap_or(f64::NAN)
    );
    if let Some(p) = &a.stats {
        write_stats(
            p,
            &a,
            n_in,
            n,
            size,
            &enc,
            &tm,
            &prop_rows,
            metrics,
            ac.sparsity(),
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_stats(
    p: &Path,
    a: &EncodeArgs,
    n_in: usize,
    n: usize,
    size: usize,
    enc: &Encoded,
    tm: &Timings,
    props: &[(Property, usize, i64)],
    metrics: Option<EvalMetrics>,
    sparsity: f64,
) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
    let mut head = vec![
        "model", "q", "prune", "compact", "zstd", "color", "splats_in", "splats", "bytes",
        "mb", "bytes_per_splat", "octree_nodes", "max_depth_leaves", "ac_sparsity", "psnr",
        "ssim", "t_load", "t_prune", "t_importance", "t_compact", "t_quantize",
        "t_tolerances", "t_octree", "t_serialize", "t_zstd", "t_write", "t_total",
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<_>>();
    let mut row = vec![
        a.scene.model.display().to_string(),
        a.compact.q.to_string(),
        (!a.no_prune).to_string(),
        (!a.no_compact).to_string(),
        (!a.no_zstd).to_string(),
        a.compact.color.to_string(),
        n_in.to_string(),
        n.to_string(),
        size.to_string(),
        format!("{:.4}", size as f64 / 1e6),
        format!("{:.4}", size as f64 / n as f64),
        enc.octree.stats.nodes.to_string(),
        enc.octree.stats.max_depth_leaves.to_string(),
        format!("{sparsity:.5}"),
        metrics.map_or(String::new(), |m| format!("{:.4}", m.psnr)),
        metrics.map_or(String::new(), |m| format!("{:.5}", m.ssim)),
    ];
    for v in [
        tm.load,
        tm.prune,
        tm.importance,
        tm.compact,
        tm.quantize,
        tm.tolerances,
        tm.octree,
        tm.serialize,
        tm.zstd,
        tm.write,
        tm.total(),
    ] {
        row.push(format!("{v:.3}"));
    }
    head.push("lpips".into());
    row.push(metrics.and_then(|m| m.lpips).map_or(String::new(), |l| format!("{l:.5}")));
    for p in Property::ALL {
        head.push(format!("raw_{}", p.name()));
        row.push(enc.streams.raw_size(p).to_string());
    }
    for &(p, _, c) in props {
        head.push(format!("ablation_{}", p.name()));
        row.push(c.to_string());
    }
    writeln!(f, "{}", head.join(","))?;
    writeln!(f, "{}", row.join(","))?;
    Ok(())
}

/// Split the inside of `Namespace(...)` into top-level `key=value` entries (commas
/// inside quotes do not split).
fn namespace_entries(text: &str) -> Vec<String> {
    let t = text.trim();
    let inner = t
        .strip_prefix("Namespace(")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or("");
    let (mut out, mut cur, mut quote) = (Vec::new(), String::new(), None::<char>);
    for ch in inner.chars() {
        match (quote, ch) {
            (None, ',') => {
                out.push(std::mem::take(&mut cur).trim().to_string());
                continue;
            }
            (None, '\'' | '"') => quote = Some(ch),
            (Some(q), c) if c == q => quote = None,
            _ => {}
        }
        cur.push(ch);
    }
    out.push(cur.trim().to_string());
    out.retain(|e| !e.is_empty());
    out
}

/// `text` (a cfg_args Namespace, possibly empty) with `key` set to `value`.
pub fn set_namespace_key(text: &str, key: &str, value: &str) -> String {
    let mut e: Vec<String> = namespace_entries(text)
        .into_iter()
        .filter(|e| e.split('=').next().map(str::trim) != Some(key))
        .collect();
    e.push(format!("{key}={value}"));
    e.sort();
    format!("Namespace({})", e.join(", "))
}

/// Record in the output's cfg_args sidecar the image folder, resolution and background
/// actually used for encoding when they were given on the command line, so that
/// `potr eval x.potr` without flags uses the same protocol (e.g. D-EVAL360's
/// `--images images --resolution 4`).
pub(crate) fn record_eval_settings(out: &Path, sc: &SceneArgs) -> Result<()> {
    if sc.images.is_none()
        && sc.resolution.is_none()
        && !sc.white_background
        && sc.frame.frame.is_none()
    {
        return Ok(());
    }
    let (cfg, _) = potr_io::sidecar_paths(out);
    let mut text = std::fs::read_to_string(&cfg).unwrap_or_else(|_| "Namespace()".into());
    if let Some(i) = &sc.images {
        text = set_namespace_key(&text, "images", &format!("'{i}'"));
    }
    if let Some(r) = sc.resolution {
        text = set_namespace_key(&text, "resolution", &r.to_string());
    }
    if sc.white_background {
        text = set_namespace_key(&text, "white_background", "True");
    }
    // D-FRAME: an explicit --frame (finetune-encode: the resolved one) becomes the
    // default of the derived model. Without --frame the copied source sidecar's
    // value (if any) stays.
    if let Some(f) = &sc.frame.frame {
        text = set_namespace_key(&text, potr_io::frame::CFG_ARGS_KEY, &format!("'{f}'"));
    }
    potr_io::parse_cfg_args(&text).context("writing the cfg_args sidecar")?;
    std::fs::write(&cfg, text)?;
    log::info!("recorded the encoding's eval settings in {}", cfg.display());
    Ok(())
}

/// `potr decode` / `potr export`: .potr (or PLY) → INRIA PLY.
pub fn decode_cmd(input: &Path, out: &Path) -> Result<()> {
    let t = Instant::now();
    let splats = load_any(input)?;
    write_ply(out, &splats)?;
    crate::write_sidecars_logged(input, out)?;
    println!(
        "wrote {} ({} splats) in {:.2} s",
        out.display(),
        splats.len(),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Read a `.potr` (decoded) or a PLY.
pub fn load_any(input: &Path) -> Result<Splats> {
    if is_potr(input) {
        let bytes = std::fs::read(input)?;
        let d = decode(&bytes).with_context(|| format!("decoding {}", input.display()))?;
        log::info!(
            "decoded {} ({} bytes, {} splats)",
            input.display(),
            bytes.len(),
            d.positions.len()
        );
        Ok(d.to_splats())
    } else {
        potr_io::read_ply(input)
    }
}

pub fn is_potr(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("potr"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespace_edit() {
        let src = "Namespace(eval=True, images='images_4', model_path='./a, b', resolution=1, white_background=False)";
        let t = set_namespace_key(src, "images", "'images'");
        let t = set_namespace_key(&t, "resolution", "4");
        let c = potr_io::parse_cfg_args(&t).unwrap();
        assert_eq!(c.images.as_deref(), Some("images"));
        assert_eq!(c.resolution, Some(4));
        assert_eq!(c.white_background, Some(false));
        assert!(t.contains("model_path='./a, b'"));
        let c = potr_io::parse_cfg_args(&set_namespace_key("Namespace()", "resolution", "2")).unwrap();
        assert_eq!(c.resolution, Some(2));
    }
}
