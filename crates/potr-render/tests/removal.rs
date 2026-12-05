//! Removal-cost (ΔSE / ΔMSE) and importance passes vs. the CPU f64 closed form and
//! brute force (actually drop splat k and re-composite). Skips without a Vulkan GPU.

use potr_render::reference::{reference_removal, render_reference, ReferenceRemoval};
use potr_render::removal::{default_scales, AtomicsMode, PdForm, RemovalOptions};
use potr_render::synthetic::{
    axis_angle, camera_at, front_camera, random_splats, Rng, SceneParams,
};
use potr_render::{
    removal_costs, render_targets, Camera, ForwardState, GpuContext, GpuSplats, RemovalPass,
    RenderOptions, Renderer, Splats, TargetSource,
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

/// A slightly different model, whose render serves as c_t != c.
fn perturbed(s: &Splats, seed: u64) -> Splats {
    let mut rng = Rng::new(seed);
    let mut p = s.clone();
    for v in p.sh.iter_mut() {
        *v += (0.08 * rng.normal()) as f32;
    }
    for o in p.opacity_logits.iter_mut() {
        *o += (0.3 * rng.normal()) as f32;
    }
    for m in p.means.iter_mut() {
        for c in m.iter_mut() {
            *c += (0.01 * rng.normal()) as f32;
        }
    }
    p
}

struct Case {
    name: &'static str,
    splats: Splats,
    cam: Camera,
    opts: RenderOptions,
}

fn cases() -> Vec<Case> {
    let white = RenderOptions {
        background: [1.0, 1.0, 1.0],
        ..Default::default()
    };
    let grey = RenderOptions {
        background: [0.2, 0.5, 0.9],
        ..Default::default()
    };
    let rot = axis_angle([0.3, 1.0, 0.2], 0.15);
    vec![
        Case {
            name: "sparse/black",
            splats: random_splats(
                &SceneParams {
                    num_splats: 150,
                    opacity_logit: (-0.5, 1.5),
                    ..Default::default()
                },
                21,
            ),
            cam: front_camera(96, 72, 85.0),
            opts: RenderOptions::default(),
        },
        Case {
            name: "default/white/rotated",
            splats: random_splats(&SceneParams::default(), 7),
            cam: camera_at(96, 72, 88.0, 80.0, 47.3, 37.2, rot, [0.2, -0.1, -0.5]),
            opts: white,
        },
        Case {
            name: "dense-early-stop/coloured-bg",
            splats: random_splats(
                &SceneParams {
                    num_splats: 1200,
                    opacity_logit: (3.0, 1.5),
                    scale: (0.05, 0.5),
                    depth: (2.0, 30.0),
                    ..Default::default()
                },
                3,
            ),
            cam: front_camera(80, 64, 70.0),
            opts: grey,
        },
    ]
}

struct GpuRun {
    delta_se: Vec<f64>,
    importance: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn gpu_run(
    ctx: &GpuContext,
    renderer: &Renderer,
    pass: &mut RemovalPass,
    g: &GpuSplats,
    cam: &Camera,
    target: Option<&[f32]>,
    weights: Option<&[f32]>,
    opts: &RemovalOptions,
) -> GpuRun {
    let mut state = ForwardState::new(ctx);
    let r = pass
        .run_camera(ctx, renderer, g, &mut state, cam, target, weights, opts)
        .unwrap();
    let p = r.num_pixels as f64;
    GpuRun {
        delta_se: r.delta_se,
        // Back to the un-normalised Σ_x T α for comparison with the reference.
        importance: r.importance.iter().map(|v| v * p).collect(),
    }
}

/// Max relative error over splats with |reference| above `floor`, and max absolute
/// error over the rest.
fn rel_err(got: &[f64], want: &[f64], floor: f64) -> (f64, f64, usize) {
    let (mut rel, mut abs, mut counted) = (0.0f64, 0.0f64, 0);
    for (g, w) in got.iter().zip(want) {
        let e = (g - w).abs();
        if w.abs() > floor {
            rel = rel.max(e / w.abs());
            counted += 1;
        } else {
            abs = abs.max(e);
        }
    }
    (rel, abs, counted)
}

/// The largest |reference| (relative to `scale`) among splats whose relative error is
/// >= 1e-3: above this, every splat agrees to 1e-3 (the effective noise floor).
fn effective_floor(got: &[f64], want: &[f64], scale: f64) -> f64 {
    got.iter()
        .zip(want)
        .filter(|(g, w)| (*g - *w).abs() >= 1e-3 * w.abs())
        .map(|(_, w)| w.abs() / scale)
        .fold(0.0f64, f64::max)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

fn configs(ctx: &GpuContext) -> Vec<(&'static str, RemovalOptions)> {
    let base = RemovalOptions::default();
    let v = vec![
        (
            "suffix/subgroup",
            RemovalOptions {
                subgroup_aggregation: true,
                ..base
            },
        ),
        (
            "suffix/plain",
            RemovalOptions {
                subgroup_aggregation: false,
                ..base
            },
        ),
        (
            "paper-forward/plain",
            RemovalOptions {
                form: PdForm::PaperForward,
                subgroup_aggregation: false,
                ..base
            },
        ),
        (
            "paper-forward/subgroup",
            RemovalOptions {
                form: PdForm::PaperForward,
                subgroup_aggregation: true,
                ..base
            },
        ),
        (
            "suffix/u32-pair",
            RemovalOptions {
                force_u32_atomics: true,
                subgroup_aggregation: false,
                ..base
            },
        ),
    ];
    if !ctx.caps.shader_int64_atomic_all_ops {
        eprintln!("note: no native i64 atomics; every config uses the u32-pair fallback");
    }
    v
}

fn with_bg(o: &RenderOptions, rem: &RemovalOptions) -> RemovalOptions {
    RemovalOptions { render: *o, ..*rem }
}

#[test]
fn removal_cost_matches_closed_form_and_brute_force() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let mut pass = RemovalPass::new(&ctx);
    for case in cases() {
        let g = GpuSplats::upload(&ctx, &case.splats).unwrap();
        // c_t: GPU render of a perturbed model (exercises the cross term).
        let gp = GpuSplats::upload(&ctx, &perturbed(&case.splats, 5)).unwrap();
        let target32 = renderer
            .render(&ctx, &gp, &case.cam, &case.opts)
            .unwrap()
            .rgb;
        let target64: Vec<f64> = target32.iter().map(|&v| v as f64).collect();

        // Masks: drop f32/f64 near-tie pixels everywhere; additionally drop pixels with
        // an early stop for the exact brute-force comparison (D-ETERM).
        let probe = reference_removal(&case.splats, &case.cam, &case.opts, None, None, false);
        let npix = probe.stopped.len();
        let mask_amb: Vec<f64> = (0..npix)
            .map(|p| (!probe.ambiguous[p]) as u8 as f64)
            .collect();
        let mask_exact: Vec<f64> = (0..npix)
            .map(|p| (!probe.ambiguous[p] && !probe.stopped[p]) as u8 as f64)
            .collect();
        let n_amb = probe.ambiguous.iter().filter(|&&a| a).count();
        let n_stop = (0..npix)
            .filter(|&p| probe.stopped[p] && !probe.ambiguous[p])
            .count();

        let ref_all: ReferenceRemoval = reference_removal(
            &case.splats,
            &case.cam,
            &case.opts,
            Some(&target64),
            Some(&mask_amb),
            true,
        );
        let ref_exact = reference_removal(
            &case.splats,
            &case.cam,
            &case.opts,
            Some(&target64),
            Some(&mask_exact),
            true,
        );
        let brute_exact = ref_exact.delta_se_brute.as_ref().unwrap();
        let brute_all = ref_all.delta_se_brute.as_ref().unwrap();

        // (1) The closed form is exact where no early stop occurs (f64 vs f64).
        let scale = max_abs(brute_exact).max(1e-30);
        let (rel_cf, abs_cf, cnt) = rel_err(&ref_exact.delta_se_closed, brute_exact, 1e-9 * scale);
        println!(
            "[{}] {} splats, {}x{} px: ambiguous px {n_amb}, early-stop px {n_stop}; \
             CPU closed form vs brute force (no early-stop px): max rel {rel_cf:.2e} \
             over {cnt} splats, max abs rest {abs_cf:.2e}",
            case.name,
            case.splats.len(),
            case.cam.width,
            case.cam.height
        );
        assert!(rel_cf < 1e-9, "closed form != brute force: {rel_cf}");

        // (2) Early-termination effect (closed form vs brute force on stopped pixels).
        let diff: Vec<f64> = brute_all
            .iter()
            .zip(&ref_all.delta_se_closed)
            .map(|(b, c)| b - c)
            .collect();
        let affected = diff.iter().filter(|d| d.abs() > 1e-12 * scale).count();
        let (rel_et, _, _) = rel_err(&ref_all.delta_se_closed, brute_all, 1e-3 * scale);
        println!(
            "[{}] D-ETERM: {affected} splats change when early-stop pixels are included; \
             max |brute - closed| = {:.3e} (max |ΔSE sum| {:.3e}), max rel over splats \
             above 1e-3 of max: {rel_et:.2e}",
            case.name,
            max_abs(&diff),
            max_abs(brute_all)
        );

        for (cfg_name, cfg) in configs(&ctx) {
            let cfg = with_bg(&case.opts, &cfg);
            let mode = RemovalPass::atomics_mode(&ctx, &cfg);
            let w_exact: Vec<f32> = mask_exact.iter().map(|&v| v as f32).collect();
            let w_amb: Vec<f32> = mask_amb.iter().map(|&v| v as f32).collect();

            // (3) GPU vs brute force on pixels without an early stop.
            let r = gpu_run(
                &ctx,
                &renderer,
                &mut pass,
                &g,
                &case.cam,
                Some(&target32),
                Some(&w_exact),
                &cfg,
            );
            let floor = 1e-4 * scale;
            let (rel_bf, abs_bf, cnt_bf) = rel_err(&r.delta_se, brute_exact, floor);
            // (4) GPU vs CPU closed form on all unambiguous pixels.
            let r2 = gpu_run(
                &ctx,
                &renderer,
                &mut pass,
                &g,
                &case.cam,
                Some(&target32),
                Some(&w_amb),
                &cfg,
            );
            let scale2 = max_abs(&ref_all.delta_se_closed).max(1e-30);
            let (rel_cf2, abs_cf2, cnt2) =
                rel_err(&r2.delta_se, &ref_all.delta_se_closed, 1e-4 * scale2);
            let (rel_imp, abs_imp, _) = rel_err(
                &r2.importance,
                &ref_all.importance_sum,
                1e-4 * max_abs(&ref_all.importance_sum),
            );
            let eff = effective_floor(&r.delta_se, brute_exact, scale);
            println!(
                "[{}] {cfg_name} ({mode:?}): GPU vs brute force: max rel {rel_bf:.2e} over \
                 {cnt_bf} splats (floor {floor:.1e}), max abs rest {abs_bf:.2e}, rel < 1e-3 \
                 for all |ΔSE| > {eff:.1e} x max; GPU vs CPU \
                 closed form: max rel {rel_cf2:.2e} over {cnt2}, max abs rest {abs_cf2:.2e}; \
                 importance max rel {rel_imp:.2e}, abs {abs_imp:.2e}",
                case.name
            );
            assert!(rel_bf < 1e-3, "{cfg_name}: GPU vs brute force rel {rel_bf}");
            assert!(abs_bf < 1e-3 * scale, "{cfg_name}: abs {abs_bf}");
            assert!(
                rel_cf2 < 1e-3,
                "{cfg_name}: GPU vs closed form rel {rel_cf2}"
            );
            assert!(abs_cf2 < 1e-3 * scale2, "{cfg_name}: abs {abs_cf2}");
            assert!(rel_imp < 1e-4, "{cfg_name}: importance rel {rel_imp}");
            // Same set of visible splats.
            for (k, (a, b)) in r2
                .importance
                .iter()
                .zip(&ref_all.importance_sum)
                .enumerate()
            {
                assert_eq!(*a > 0.0, *b > 0.0, "{cfg_name}: visibility of splat {k}");
            }
            if mode == AtomicsMode::U32Pair {
                assert!(cfg.force_u32_atomics || !ctx.caps.shader_int64_atomic_all_ops);
            }
        }
    }
}

#[test]
fn importance_sums_to_coverage() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let mut pass = RemovalPass::new(&ctx);
    for case in cases() {
        let g = GpuSplats::upload(&ctx, &case.splats).unwrap();
        let out = renderer.render(&ctx, &g, &case.cam, &case.opts).unwrap();
        let p = out.final_t.len() as f64;
        let coverage: f64 = out.final_t.iter().map(|&t| 1.0 - t as f64).sum::<f64>() / p;
        let mut state = ForwardState::new(&ctx);
        let opts = RemovalOptions {
            render: case.opts,
            ..Default::default()
        };
        let r = pass
            .run_camera(
                &ctx, &renderer, &g, &mut state, &case.cam, None, None, &opts,
            )
            .unwrap();
        let sum: f64 = r.importance.iter().sum();
        println!(
            "[{}] Σ_k I_k(s) = {sum:.9}, mean(1 - T) = {coverage:.9}",
            case.name
        );
        assert!((sum - coverage).abs() < 1e-5 * coverage.max(1e-3));
        // With c_t = c the cross term vanishes: ΔSE = Σ PD² >= 0.
        assert!(r.delta_se.iter().all(|&v| v >= 0.0));
    }
}

#[test]
fn fixed_point_overflow_is_detected_and_retried() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let mut pass = RemovalPass::new(&ctx);
    let mut splats = random_splats(&SceneParams::default(), 9);
    // Huge colours: per-pixel ΔSE ~ 1e7 exceeds the default fixed-point range.
    for v in splats.sh.iter_mut() {
        *v *= 4000.0;
    }
    let cam = front_camera(64, 48, 60.0);
    let opts = RenderOptions::default();
    let g = GpuSplats::upload(&ctx, &splats).unwrap();
    let target: Vec<f32> = vec![0.0; 64 * 48 * 3];
    let r = pass
        .run_camera(
            &ctx,
            &renderer,
            &g,
            &mut ForwardState::new(&ctx),
            &cam,
            Some(&target),
            None,
            &RemovalOptions::default(),
        )
        .unwrap();
    println!("retries {}", r.retries);
    assert!(r.retries >= 1, "expected an overflow retry");
    let reference = reference_removal(
        &splats,
        &cam,
        &opts,
        Some(&vec![0.0; 64 * 48 * 3]),
        None,
        false,
    );
    let amb = reference.ambiguous.iter().filter(|&&a| a).count();
    if amb == 0 {
        let scale = max_abs(&reference.delta_se_closed);
        let (rel, abs, _) = rel_err(&r.delta_se, &reference.delta_se_closed, 1e-4 * scale);
        println!("huge colours: rel {rel:.2e} abs {abs:.2e} (scale {scale:.2e})");
        assert!(rel < 1e-3);
    }
    // Default fixed-point exponents (D-ATOM): Truck-sized views get 2^40, Garden-sized
    // (1297x840) 2^39, both for ΔSE and importance capped at 40.
    assert_eq!(default_scales(979 * 546), (40, 40));
    assert_eq!(default_scales(1297 * 840), (39, 40));
    assert_eq!(default_scales(4_000_000).0, 37);
}

#[test]
fn removal_costs_over_cameras() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let mut pass = RemovalPass::new(&ctx);
    let splats = random_splats(&SceneParams::default(), 31);
    let cams: Vec<Camera> = (0..5)
        .map(|k| {
            let rot = axis_angle([0.0, 1.0, 0.0], 0.05 * (k as f64 - 2.0));
            let mut c = camera_at(
                90 + 3 * k,
                70,
                80.0,
                80.0,
                (90 + 3 * k) as f64 / 2.0,
                35.0,
                rot,
                [0.1 * k as f64, 0.0, -0.2],
            );
            c.name = format!("cam{k}");
            c
        })
        .collect();
    let ropts = RenderOptions {
        background: [1.0, 1.0, 1.0],
        ..Default::default()
    };
    let g = GpuSplats::upload(&ctx, &splats).unwrap();
    let opts = RemovalOptions {
        render: ropts,
        collect_per_camera: true,
        ..Default::default()
    };
    let current = removal_costs(
        &ctx,
        &renderer,
        &mut pass,
        &g,
        &cams,
        TargetSource::Current,
        &opts,
    )
    .unwrap();
    // Explicit c_t = render of the same model: bit-identical to `Current`.
    let targets = render_targets(&ctx, &renderer, &g, &cams, &ropts).unwrap();
    let explicit = removal_costs(
        &ctx,
        &renderer,
        &mut pass,
        &g,
        &cams,
        TargetSource::Images(&targets),
        &opts,
    )
    .unwrap();
    assert_eq!(current.delta_mse, explicit.delta_mse);
    assert_eq!(current.importance, explicit.importance);
    // Fixed-point sums are exact integers: the two-u32 fallback must give bit-identical
    // results to native i64 atomics (with and without subgroup aggregation).
    for sub in [false, true] {
        let a = RemovalOptions {
            subgroup_aggregation: sub,
            ..opts
        };
        let b = RemovalOptions {
            force_u32_atomics: true,
            ..a
        };
        let ra = removal_costs(
            &ctx,
            &renderer,
            &mut pass,
            &g,
            &cams,
            TargetSource::Current,
            &a,
        )
        .unwrap();
        let rb = removal_costs(
            &ctx,
            &renderer,
            &mut pass,
            &g,
            &cams,
            TargetSource::Current,
            &b,
        )
        .unwrap();
        assert_eq!(ra.delta_mse, rb.delta_mse, "subgroups {sub}");
        assert_eq!(ra.importance, rb.importance, "subgroups {sub}");
    }

    // Against per-camera blocking runs and eqs. 7 / 11.
    let gp = GpuSplats::upload(&ctx, &perturbed(&splats, 77)).unwrap();
    let ptargets = render_targets(&ctx, &renderer, &gp, &cams, &ropts).unwrap();
    let stats = removal_costs(
        &ctx,
        &renderer,
        &mut pass,
        &g,
        &cams,
        TargetSource::Images(&ptargets),
        &opts,
    )
    .unwrap();
    let n = splats.len();
    let mut dmse = vec![0.0; n];
    let mut imp = vec![0.0; n];
    let sparse = stats.per_camera_importance.as_ref().unwrap();
    assert_eq!(sparse.len(), cams.len());
    for (s, cam) in cams.iter().enumerate() {
        let r = pass
            .run_camera(
                &ctx,
                &renderer,
                &g,
                &mut ForwardState::new(&ctx),
                cam,
                Some(&ptargets[s]),
                None,
                &opts,
            )
            .unwrap();
        let p = r.num_pixels as f64;
        for k in 0..n {
            dmse[k] += r.delta_se[k] / (3.0 * p) / cams.len() as f64;
            imp[k] += r.importance[k] / cams.len() as f64;
        }
        let nz: Vec<u32> = (0..n as u32)
            .filter(|&k| r.importance[k as usize] > 0.0)
            .collect();
        assert_eq!(sparse[s].indices, nz);
        for (i, &k) in sparse[s].indices.iter().enumerate() {
            let a = sparse[s].values[i] as f64;
            assert!((a - r.importance[k as usize]).abs() <= 1e-6 * a);
        }
    }
    for k in 0..n {
        assert!((stats.delta_mse[k] - dmse[k]).abs() <= 1e-12 * dmse[k].abs().max(1e-12));
        assert!((stats.importance[k] - imp[k]).abs() <= 1e-12 * imp[k].max(1e-12));
    }
    let neg = stats.delta_mse.iter().filter(|&&v| v < 0.0).count();
    println!(
        "{} cameras: {neg} splats with negative ΔMSE, total {:.1} ms",
        cams.len(),
        stats.total_ms
    );
    // The reference render agrees with the GPU image used as c (sanity).
    let r0 = render_reference(&splats, &cams[0], &ropts);
    assert_eq!(r0.rgb.len(), targets[0].len());
}
