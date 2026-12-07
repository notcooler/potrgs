//! GPU tests of milestone 3: `GpuSplats::retain`, the squared-error measurement, the
//! eq. 12 prediction for small removals, and the pruning controller end to end on a
//! synthetic scene. Skip (pass with a message) without a Vulkan adapter.

use potr_codec::prune::{prune, select, PruneConfig};
use potr_render::removal::{RemovalOptions, RemovalPass, TargetSource};
use potr_render::synthetic::{axis_angle, camera_at, random_splats, Rng, SceneParams};
use potr_render::{
    removal_costs, render_targets, Camera, GpuContext, GpuSplats, RenderOptions, Renderer, Splats,
};

fn gpu() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("SKIPPED: no Vulkan adapter available ({e})");
            None
        }
    }
}

fn cameras(n: u32) -> Vec<Camera> {
    (0..n)
        .map(|k| {
            let rot = axis_angle([0.1, 1.0, 0.0], 0.04 * (k as f64 - n as f64 / 2.0));
            let w = 96 + 4 * k;
            let mut c = camera_at(
                w,
                72,
                85.0,
                85.0,
                w as f64 / 2.0,
                36.0,
                rot,
                [0.08 * k as f64 - 0.2, 0.02 * (k % 3) as f64, -0.3],
            );
            c.name = format!("cam{k}");
            c
        })
        .collect()
}

/// A dense random scene plus splats no camera sees (behind the cameras), so that
/// iteration 1 has zero-importance splats to remove.
fn scene(seed: u64, n: usize) -> Splats {
    scene_with(seed, n, (0.0, 2.0))
}

fn scene_with(seed: u64, n: usize, opacity_logit: (f64, f64)) -> Splats {
    let mut s = random_splats(
        &SceneParams {
            num_splats: n,
            scale: (0.02, 0.25),
            opacity_logit,
            ..Default::default()
        },
        seed,
    );
    let mut rng = Rng::new(seed ^ 0xabc);
    let nc = s.coeffs_per_splat() * 3;
    // Interleave 20 invisible splats (z < 0: behind every camera) at random positions.
    for j in 0..20 {
        let at = (rng.next_u64() % s.len() as u64) as usize;
        s.means.insert(at, [0.1 * j as f32, 0.0, -5.0]);
        s.rotations.insert(at, [1.0, 0.0, 0.0, 0.0]);
        s.log_scales.insert(at, [-2.0; 3]);
        s.opacity_logits.insert(at, 2.0);
        let sh: Vec<f32> = (0..nc).map(|_| 0.3).collect();
        s.sh.splice(at * nc..at * nc, sh);
    }
    s.validate().unwrap();
    s
}

fn white() -> RenderOptions {
    RenderOptions {
        background: [1.0, 1.0, 1.0],
        ..Default::default()
    }
}

#[test]
fn retain_matches_cpu_filtered_upload_bit_for_bit() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let splats = scene(5, 700);
    let cams = cameras(3);
    let mut g = GpuSplats::upload(&ctx, &splats).unwrap();
    let mut rng = Rng::new(77);
    let mut expected: Vec<u32> = (0..splats.len() as u32).collect();
    // Three successive random retains, the last one keeping nothing but 1 splat.
    for (round, p_keep) in [0.7, 0.4, 0.0].into_iter().enumerate() {
        let n = g.num_splats as usize;
        let mut keep: Vec<bool> = (0..n).map(|_| rng.uniform() < p_keep).collect();
        if round == 2 {
            keep[n / 2] = true;
        }
        g.retain(&ctx, &keep).unwrap();
        let mut it = keep.iter();
        expected.retain(|_| *it.next().unwrap());
        assert_eq!(g.original_index(), expected.as_slice());
        let cpu = splats.select(&expected);
        // Parameters are copied bit for bit.
        assert_eq!(g.download(&ctx), cpu);
        let fresh = GpuSplats::upload(&ctx, &cpu).unwrap();
        for cam in &cams {
            for opts in [RenderOptions::default(), white()] {
                let a = renderer.render(&ctx, &g, cam, &opts).unwrap();
                let b = renderer.render(&ctx, &fresh, cam, &opts).unwrap();
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a.rgb), bits(&b.rgb), "round {round} {}", cam.name);
                assert_eq!(bits(&a.final_t), bits(&b.final_t));
                assert_eq!(a.n_contrib, b.n_contrib);
            }
        }
    }
    // Keeping everything is a no-op; retaining down to nothing works too.
    let before = g.original_index().to_vec();
    g.retain(&ctx, &vec![true; g.num_splats as usize]).unwrap();
    assert_eq!(g.original_index(), before.as_slice());
    g.retain(&ctx, &vec![false; g.num_splats as usize]).unwrap();
    assert_eq!(g.num_splats, 0);
    let out = renderer.render(&ctx, &g, &cams[0], &white()).unwrap();
    assert!(out.rgb.iter().all(|&v| v == 1.0));
}

/// CPU MSE with the ΔMSE normalisation: mean over cameras of (1/3P) Σ (c − c_t)².
fn cpu_mse(
    ctx: &GpuContext,
    r: &Renderer,
    g: &GpuSplats,
    cams: &[Camera],
    t: &[Vec<f32>],
    o: &RenderOptions,
) -> f64 {
    let mut s = 0.0;
    for (c, tc) in cams.iter().zip(t) {
        let img = r.render(ctx, g, c, o).unwrap().rgb;
        let se: f64 = img
            .iter()
            .zip(tc)
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum();
        s += se / img.len() as f64;
    }
    s / cams.len() as f64
}

#[test]
fn measured_mse_and_eq12_prediction_for_small_removals() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let mut pass = RemovalPass::new(&ctx);
    // Translucent splats: no pixel reaches INRIA's T < 1e-4 stop, so a single-splat
    // removal is described exactly by the closed form (D-ETERM).
    let splats = scene_with(9, 500, (-2.0, 1.0));
    let cams = cameras(4);
    let ropts = white();
    let opts = RemovalOptions {
        render: ropts,
        ..Default::default()
    };
    let mut g = GpuSplats::upload(&ctx, &splats).unwrap();
    let targets = render_targets(&ctx, &renderer, &g, &cams, &ropts).unwrap();
    let st = removal_costs(
        &ctx,
        &renderer,
        &mut pass,
        &g,
        &cams,
        TargetSource::Current,
        &opts,
    )
    .unwrap();
    // Visible splats sorted by ΔMSE; take single small ones and a small group.
    let mut vis: Vec<usize> = (0..st.delta_mse.len())
        .filter(|&k| st.importance[k] > 0.0)
        .collect();
    vis.sort_by(|&a, &b| st.delta_mse[a].total_cmp(&st.delta_mse[b]));
    let n = g.num_splats as usize;
    let mut worst_single: f64 = 0.0;
    for &k in &vis[vis.len() / 2..vis.len() / 2 + 5] {
        let mut h = GpuSplats::upload(&ctx, &splats).unwrap();
        let mut keep = vec![true; n];
        keep[k] = false;
        h.retain(&ctx, &keep).unwrap();
        let got = pass
            .measure_mse(&ctx, &renderer, &h, &cams, &targets, &ropts)
            .unwrap();
        let cpu = cpu_mse(&ctx, &renderer, &h, &cams, &targets, &ropts);
        assert!((got - cpu).abs() <= 1e-6 * cpu.max(1e-12), "{got} vs {cpu}");
        // |S| = 1: eq. 12 is the closed form itself (exact up to D-ETERM / f32).
        let rel = (st.delta_mse[k] - got).abs() / got;
        worst_single = worst_single.max(rel);
    }
    println!("single-splat removal: max rel |ΔMSE_k − measured| = {worst_single:.3e}");
    assert!(worst_single < 1e-3, "{worst_single}");

    // A small group (2 % of the visible splats with the smallest ΔMSE): the sum of the
    // individual costs predicts the measured change closely (few overlaps).
    let group: Vec<usize> = vis[..vis.len() / 50].to_vec();
    let pred: f64 = group.iter().map(|&k| st.delta_mse[k]).sum();
    let mut keep = vec![true; n];
    for &k in &group {
        keep[k] = false;
    }
    g.retain(&ctx, &keep).unwrap();
    let got = pass
        .measure_mse(&ctx, &renderer, &g, &cams, &targets, &ropts)
        .unwrap();
    let rel = (pred - got).abs() / got;
    println!(
        "group of {} splats: predicted {pred:.4e}, measured {got:.4e}, rel {rel:.3e}",
        group.len()
    );
    assert!(rel < 0.1, "{rel}");
    // The removal pass's own measurement (with explicit targets) agrees.
    let st2 = removal_costs(
        &ctx,
        &renderer,
        &mut pass,
        &g,
        &cams,
        TargetSource::Images(&targets),
        &opts,
    )
    .unwrap();
    let m2 = st2.mse_vs_target.unwrap();
    assert!((m2 - got).abs() <= 1e-9 * got.max(1e-15), "{m2} vs {got}");
}

#[test]
fn controller_end_to_end_is_deterministic_and_consistent() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let mut pass = RemovalPass::new(&ctx);
    let splats = scene(21, 1200);
    let cams = cameras(5);
    let ropts = white();
    let removal = RemovalOptions {
        render: ropts,
        ..Default::default()
    };
    let g0 = GpuSplats::upload(&ctx, &splats).unwrap();
    let targets = render_targets(&ctx, &renderer, &g0, &cams, &ropts).unwrap();
    // Threshold at the median ΔMSE of the input.
    let st = removal_costs(
        &ctx,
        &renderer,
        &mut pass,
        &g0,
        &cams,
        TargetSource::Current,
        &removal,
    )
    .unwrap();
    let mut d = st.delta_mse.clone();
    d.sort_by(|a, b| a.total_cmp(b));
    let dmax = d[d.len() / 2];
    let invisible: Vec<u32> = (0..st.importance.len() as u32)
        .filter(|&k| st.importance[k as usize] == 0.0)
        .collect();
    assert!(invisible.len() >= 20, "{}", invisible.len());

    let cfg = PruneConfig {
        iterations: 6,
        ..PruneConfig::new(dmax, removal)
    };
    let run = |pass: &mut RemovalPass| {
        let mut g = GpuSplats::upload(&ctx, &splats).unwrap();
        let mut seen = Vec::new();
        let r = prune(&ctx, &renderer, pass, &mut g, &cams, &targets, &cfg, |it| {
            seen.push(it.iteration)
        })
        .unwrap();
        (r, g, seen)
    };
    let (a, ga, seen) = run(&mut pass);
    let (b, _, _) = run(&mut pass);
    assert_eq!(a.kept, b.kept, "pruning must be deterministic");
    assert_eq!(a.final_mse, b.final_mse);
    assert_eq!(seen, (1..=a.iterations.len() as u32).collect::<Vec<_>>());
    assert_eq!(ga.original_index(), a.kept.as_slice());
    // Iteration 1 removes every never-visible splat (ΔMSE = I = 0, m = 0 comes first).
    let first = &a.iterations[0];
    assert_eq!(first.mse_before, 0.0);
    for k in &invisible {
        assert!(a.kept.binary_search(k).is_err(), "invisible splat {k} kept");
    }
    // Bookkeeping.
    let mut prev_after = splats.len() as u32;
    for it in &a.iterations {
        assert_eq!(it.splats_before, prev_after);
        assert!(it.splats_after <= it.splats_before);
        assert!(it.selected_importance + 1e-15 >= it.budget || it.candidates == 0);
        assert!(it.mse_after.is_finite());
        prev_after = it.splats_after;
        println!(
            "iter {}: {} -> {}, |C| {}, B {:.3e}, pred {:.3e}, actual {:.3e}",
            it.iteration,
            it.splats_before,
            it.splats_after,
            it.candidates,
            it.budget,
            it.predicted_delta_mse,
            it.actual_delta_mse()
        );
    }
    assert_eq!(prev_after as usize, a.kept.len());
    // Consecutive iterations chain: mse_after(t) = mse_before(t + 1).
    for w in a.iterations.windows(2) {
        assert_eq!(w[0].mse_after, w[1].mse_before);
    }
    // The final MSE is the MSE of the pruned model (CPU check).
    let cpu = cpu_mse(&ctx, &renderer, &ga, &cams, &targets, &ropts);
    assert!(
        (a.final_mse - cpu).abs() <= 1e-6 * cpu,
        "{} vs {cpu}",
        a.final_mse
    );
    // After the last iteration no splat of the final model is a candidate any more...
    // except those whose ΔMSE dropped below the threshold during the last iteration's
    // removals; check the last iteration removed all of its candidates (D-BUDGET).
    let last = a.iterations.last().unwrap();
    if !a.stopped_early {
        assert_eq!(
            last.splats_before as usize - last.splats_after as usize,
            last.candidates
        );
    }
    // Something substantial was pruned, at a small quality cost.
    assert!(a.kept.len() < splats.len() * 3 / 4, "{}", a.kept.len());
    // The pruned model is a CPU-filtered subset that renders identically.
    let cpu_model = splats.select(&a.kept);
    assert_eq!(ga.download(&ctx), cpu_model);
    // The selection function on the input's costs reproduces iteration 1.
    let s1 = select(&st.delta_mse, &st.importance, dmax, cfg.a, cfg.iterations);
    assert_eq!(
        s1.remove.len(),
        (first.splats_before - first.splats_after) as usize
    );
}

#[test]
fn controller_edge_cases() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let mut pass = RemovalPass::new(&ctx);
    let splats = scene(3, 300);
    let cams = cameras(2);
    let ropts = RenderOptions::default();
    let removal = RemovalOptions {
        render: ropts,
        ..Default::default()
    };
    let g0 = GpuSplats::upload(&ctx, &splats).unwrap();
    let targets = render_targets(&ctx, &renderer, &g0, &cams, &ropts).unwrap();
    // A tiny threshold: only the invisible splats (ΔMSE = 0 < ΔMSE_MAX) are candidates;
    // they go in iteration 1 (B = 0 → all candidates), then C is empty → early stop.
    let cfg = PruneConfig {
        iterations: 10,
        ..PruneConfig::new(1e-30, removal)
    };
    let mut g = GpuSplats::upload(&ctx, &splats).unwrap();
    let r = prune(
        &ctx,
        &renderer,
        &mut pass,
        &mut g,
        &cams,
        &targets,
        &cfg,
        |_| {},
    )
    .unwrap();
    assert_eq!(r.iterations[0].budget, 0.0);
    assert!(r.stopped_early);
    assert_eq!(r.iterations.len(), 2);
    assert_eq!(r.iterations[1].candidates, 0);
    assert_eq!(r.final_mse, 0.0); // invisible splats change nothing
    assert!(r.kept.len() <= splats.len() - 20);
    // A huge threshold with one iteration: everything is removed.
    let cfg = PruneConfig {
        iterations: 1,
        ..PruneConfig::new(1e3, removal)
    };
    let mut g = GpuSplats::upload(&ctx, &splats).unwrap();
    let r = prune(
        &ctx,
        &renderer,
        &mut pass,
        &mut g,
        &cams,
        &targets,
        &cfg,
        |_| {},
    )
    .unwrap();
    assert!(r.kept.is_empty());
    assert_eq!(g.num_splats, 0);
    assert!(r.final_mse > 0.0);
}
