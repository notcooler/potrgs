//! Milestone 6 gradient checks (D-BWD):
//! * the CPU f64 backward in exact mode against central finite differences of the f64
//!   reference forward pass (validates the algebra);
//! * the GPU backward against the CPU backward in INRIA mode (validates the WGSL port,
//!   all atomics variants), with f32/f64 near-tie pixels given zero loss weight.
//!
//! Uses the real Vulkan device for the GPU tests; skips if there is none.

use potr_render::backward::{BackwardOptions, BackwardPass};
use potr_render::reference::{render_reference, SplatParams};
use potr_render::reference_backward::{reference_backward, render_params, GradMode, ParamGrads};
use potr_render::synthetic::{axis_angle, camera_at, front_camera, random_splats, Rng, SceneParams};
use potr_render::{Camera, ForwardState, GpuContext, GpuSplats, RenderOptions, Renderer, Splats};

fn gpu() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("SKIPPED: no Vulkan adapter available ({e})");
            None
        }
    }
}

const GROUPS: [&str; 6] = ["mean", "rotation", "log_scale", "opacity", "f_dc", "f_rest"];

/// Flatten parameter gradients into the six INRIA parameter groups.
fn groups_of(g: &[ParamGrads]) -> [Vec<f64>; 6] {
    let mut out: [Vec<f64>; 6] = Default::default();
    for p in g {
        out[0].extend(p.mean);
        out[1].extend(p.rotation);
        out[2].extend(p.log_scale);
        out[3].push(p.opacity_logit);
        out[4].extend(&p.sh[..3]);
        out[5].extend(&p.sh[3..]);
    }
    out
}

fn groups_of_splats(g: &Splats) -> [Vec<f64>; 6] {
    let nc = g.coeffs_per_splat() * 3;
    let mut out: [Vec<f64>; 6] = Default::default();
    for i in 0..g.len() {
        out[0].extend(g.means[i].map(|v| v as f64));
        out[1].extend(g.rotations[i].map(|v| v as f64));
        out[2].extend(g.log_scales[i].map(|v| v as f64));
        out[3].push(g.opacity_logits[i] as f64);
        out[4].extend(g.sh[i * nc..i * nc + 3].iter().map(|&v| v as f64));
        out[5].extend(g.sh[i * nc + 3..(i + 1) * nc].iter().map(|&v| v as f64));
    }
    out
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

/// Max over entries of |got - want| / (|want| + floor · max|want|).
fn rel_err(got: &[f64], want: &[f64], floor: f64) -> f64 {
    assert_eq!(got.len(), want.len());
    let f = floor * max_abs(want);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / (w.abs() + f).max(1e-300))
        .fold(0.0, f64::max)
}

fn weights(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.range(-1.0, 1.0)).collect()
}

fn loss(params: &[SplatParams], deg: u32, cam: &Camera, opts: &RenderOptions, w: &[f64]) -> f64 {
    render_params(params, deg, cam, opts)
        .iter()
        .zip(w)
        .map(|(c, w)| c * w)
        .sum()
}

/// Mutable access to parameter `k` of a splat in the order mean(3), rotation(4),
/// log_scale(3), opacity(1), sh(...).
fn param_mut(p: &mut SplatParams, k: usize) -> &mut f64 {
    match k {
        0..=2 => &mut p.mean[k],
        3..=6 => &mut p.rotation[k - 3],
        7..=9 => &mut p.log_scale[k - 7],
        10 => &mut p.opacity_logit,
        _ => &mut p.sh[k - 11],
    }
}

fn group_of_param(k: usize) -> usize {
    match k {
        0..=2 => 0,
        3..=6 => 1,
        7..=9 => 2,
        10 => 3,
        11..=13 => 4,
        _ => 5,
    }
}

struct FdReport {
    /// Max relative error per group (entries with a discontinuity excluded), with a
    /// floor of 1e-3 x the group's largest |gradient|.
    max_rel: [f64; 6],
    checked: usize,
    discontinuous: usize,
}

/// Central differences with steps h and h/2; entries where the two disagree (a
/// threshold crossed: alpha 1/255, tile rectangle, early stop) are excluded.
fn finite_difference_check(
    params: &[SplatParams],
    deg: u32,
    cam: &Camera,
    opts: &RenderOptions,
    w: &[f64],
    analytic: &[ParamGrads],
) -> FdReport {
    let nparam = 11 + params[0].sh.len();
    let h = 1e-5;
    let mut fd_groups: [Vec<f64>; 6] = Default::default();
    let mut an_groups: [Vec<f64>; 6] = Default::default();
    let mut discontinuous = 0;
    let mut checked = 0;
    let an_flat = |i: usize, k: usize| -> f64 {
        let g = &analytic[i];
        match k {
            0..=2 => g.mean[k],
            3..=6 => g.rotation[k - 3],
            7..=9 => g.log_scale[k - 7],
            10 => g.opacity_logit,
            _ => g.sh[k - 11],
        }
    };
    let mut work = params.to_vec();
    // At most ~24 splats are differentiated (the forward pass is re-run per entry).
    let stride = params.len().div_ceil(24);
    for i in (0..params.len()).step_by(stride) {
        for k in 0..nparam {
            let x0 = *param_mut(&mut work[i], k);
            let mut eval = |step: f64| {
                *param_mut(&mut work[i], k) = x0 + step;
                let lp = loss(&work, deg, cam, opts, w);
                *param_mut(&mut work[i], k) = x0 - step;
                let lm = loss(&work, deg, cam, opts, w);
                *param_mut(&mut work[i], k) = x0;
                (lp - lm) / (2.0 * step)
            };
            let d1 = eval(h);
            let d2 = eval(h / 2.0);
            if (d1 - d2).abs() > 1e-7 * (1.0 + d1.abs()) {
                discontinuous += 1;
                continue;
            }
            checked += 1;
            let gi = group_of_param(k);
            fd_groups[gi].push(d2);
            an_groups[gi].push(an_flat(i, k));
        }
    }
    let mut max_rel = [0.0; 6];
    for g in 0..6 {
        if !fd_groups[g].is_empty() {
            max_rel[g] = rel_err(&an_groups[g], &fd_groups[g], 1e-3);
        }
    }
    FdReport {
        max_rel,
        checked,
        discontinuous,
    }
}

struct Case {
    name: &'static str,
    splats: Splats,
    cam: Camera,
    opts: RenderOptions,
}

fn cases() -> Vec<Case> {
    let light = SceneParams {
        num_splats: 24,
        opacity_logit: (-1.5, 0.8),
        scale: (0.1, 0.5),
        ..Default::default()
    };
    let opaque = SceneParams {
        num_splats: 24,
        opacity_logit: (4.0, 1.0),
        xy_extent: (8.0, 6.0),
        scale: (0.1, 0.6),
        ..Default::default()
    };
    let dense = SceneParams {
        num_splats: 60,
        opacity_logit: (3.0, 1.0),
        scale: (0.3, 0.9),
        ..Default::default()
    };
    let deg1 = SceneParams {
        num_splats: 20,
        sh_degree: 1,
        opacity_logit: (0.0, 1.0),
        ..Default::default()
    };
    let rot_cam = camera_at(
        56,
        40,
        50.0,
        52.0,
        28.0,
        20.0,
        axis_angle([0.3, 1.0, 0.2], 0.25),
        [-0.8, 0.3, -0.5],
    );
    vec![
        Case {
            name: "light (no clamps)",
            splats: random_splats(&light, 11),
            cam: front_camera(64, 48, 60.0),
            opts: RenderOptions::default(),
        },
        Case {
            name: "opaque, J clamp, white bg, rotated camera",
            splats: random_splats(&opaque, 12),
            cam: rot_cam,
            opts: RenderOptions {
                background: [1.0, 1.0, 1.0],
                ..Default::default()
            },
        },
        Case {
            name: "dense (early stop), coloured bg",
            splats: random_splats(&dense, 13),
            cam: front_camera(48, 40, 45.0),
            opts: RenderOptions {
                background: [0.2, 0.5, 0.9],
                ..Default::default()
            },
        },
        Case {
            name: "SH degree 1",
            splats: random_splats(&deg1, 14),
            cam: front_camera(40, 36, 40.0),
            opts: RenderOptions::default(),
        },
    ]
}

/// (visible splats whose tx/tz or ty/tz is outside the Jacobian clamp, pixels where
/// some contributor's alpha is clamped at 0.99, pixels stopped by T < 1e-4).
fn clamp_counts(c: &Case) -> (usize, usize, usize) {
    use potr_render::reference::{composite_pixel, project_all, tile_lists};
    let proj = project_all(&c.splats, &c.cam, &c.opts);
    let (limx, limy) = (1.3 * c.cam.tan_fov_x(), 1.3 * c.cam.tan_fov_y());
    let jclamped = proj
        .iter()
        .filter(|p| {
            let v = c.cam.world_to_cam(c.splats.means[p.index].map(|x| x as f64));
            (v[0] / v[2]).abs() > limx || (v[1] / v[2]).abs() > limy
        })
        .count();
    let lists = tile_lists(&proj, &c.cam);
    let gw = c.cam.width.div_ceil(16);
    let (mut aclamped, mut stopped) = (0, 0);
    for y in 0..c.cam.height {
        for x in 0..c.cam.width {
            let mut any = false;
            let r = composite_pixel(&proj, &lists[((y / 16) * gw + x / 16) as usize], x, y, |cb| {
                any |= cb.alpha >= 0.99;
            });
            aclamped += any as usize;
            stopped += r.stopped as usize;
        }
    }
    (jclamped, aclamped, stopped)
}

#[test]
fn cpu_exact_backward_matches_finite_differences() {
    for (ci, c) in cases().into_iter().enumerate() {
        let deg = c.splats.sh_degree;
        let counts = clamp_counts(&c);
        println!(
            "{}: {} J-clamped splats, {} pixels with a 0.99-clamped alpha, {} stopped pixels",
            c.name, counts.0, counts.1, counts.2
        );
        match ci {
            0 => assert_eq!((counts.0, counts.1, counts.2), (0, 0, 0)),
            1 => assert!(counts.0 > 0 && counts.1 > 0),
            2 => assert!(counts.2 > 0),
            _ => {}
        }
        let params = SplatParams::all(&c.splats);
        let npix = (c.cam.width * c.cam.height) as usize;
        let w = weights(npix * 3, 100 + ci as u64);
        let (_, an) = reference_backward(&params, deg, &c.cam, &c.opts, &w, GradMode::Exact);
        let rep = finite_difference_check(&params, deg, &c.cam, &c.opts, &w, &an);
        println!(
            "{:<45} checked {:>5}, discontinuous {:>3}; max rel err per group {}",
            c.name,
            rep.checked,
            rep.discontinuous,
            GROUPS
                .iter()
                .zip(rep.max_rel)
                .map(|(g, e)| format!("{g} {e:.1e}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        assert!(rep.discontinuous * 20 < rep.checked, "too many discontinuities");
        for (g, e) in GROUPS.iter().zip(rep.max_rel) {
            assert!(e < 1e-4, "{}: group {g}: max rel err {e:.3e}", c.name);
        }
    }
}

#[test]
fn inria_mode_differs_from_exact_only_where_clamped() {
    // Without the alpha clamp and the Jacobian clamp, INRIA's gradient is the exact one
    // (up to the 1e-7 in 1 / (det² + 1e-7)).
    let c = &cases()[0];
    let params = SplatParams::all(&c.splats);
    let w = weights((c.cam.width * c.cam.height) as usize * 3, 7);
    let deg = c.splats.sh_degree;
    let (_, a) = reference_backward(&params, deg, &c.cam, &c.opts, &w, GradMode::Inria);
    let (_, b) = reference_backward(&params, deg, &c.cam, &c.opts, &w, GradMode::Exact);
    for (g, (x, y)) in GROUPS.iter().zip(groups_of(&a).iter().zip(groups_of(&b).iter())) {
        let e = rel_err(x, y, 1e-6);
        assert!(e < 1e-5, "group {g}: {e:.3e}");
    }
    // The opaque case has clamped alphas: the opacity gradients must differ there.
    let c = &cases()[1];
    let params = SplatParams::all(&c.splats);
    let w = weights((c.cam.width * c.cam.height) as usize * 3, 8);
    let (_, a) = reference_backward(&params, 3, &c.cam, &c.opts, &w, GradMode::Inria);
    let (_, b) = reference_backward(&params, 3, &c.cam, &c.opts, &w, GradMode::Exact);
    let ga = groups_of(&a);
    let gb = groups_of(&b);
    assert!(rel_err(&ga[3], &gb[3], 1e-6) > 1e-3);
}

/// GPU gradients vs the CPU INRIA-mode reference. Pixels flagged ambiguous by the
/// reference renderer (f32/f64 near-ties) get zero loss weight.
fn gpu_vs_cpu(ctx: &GpuContext, c: &Case, bopts: &BackwardOptions, seed: u64) -> [f64; 6] {
    let deg = c.splats.sh_degree;
    let npix = (c.cam.width * c.cam.height) as usize;
    let amb = render_reference(&c.splats, &c.cam, &c.opts).ambiguous;
    let mut w = weights(npix * 3, seed);
    for p in 0..npix {
        if amb[p] {
            w[p * 3..p * 3 + 3].fill(0.0);
        }
    }
    let params = SplatParams::all(&c.splats);
    let (_, cpu) = reference_backward(&params, deg, &c.cam, &c.opts, &w, GradMode::Inria);

    let renderer = Renderer::new(ctx);
    let g = GpuSplats::upload(ctx, &c.splats).unwrap();
    let mut st = ForwardState::new(ctx);
    renderer.forward(ctx, &g, &c.cam, &c.opts, &mut st).unwrap();
    let mut bp = BackwardPass::new(ctx);
    let wf: Vec<f32> = w.iter().map(|&v| v as f32).collect();
    bp.run(ctx, &g, &st, &c.cam, &c.opts, &wf, bopts).unwrap();
    let gpu = bp.download(ctx, deg).unwrap();
    let gc = groups_of(&cpu);
    let gg = groups_of_splats(&gpu);
    std::array::from_fn(|i| rel_err(&gg[i], &gc[i], 1e-3))
}

#[test]
fn gpu_backward_matches_cpu_inria_mode() {
    let Some(ctx) = gpu() else { return };
    let mut variants = vec![("default", BackwardOptions::default())];
    variants.push((
        "no subgroup",
        BackwardOptions {
            subgroup_aggregation: false,
            ..Default::default()
        },
    ));
    variants.push((
        "CAS atomics",
        BackwardOptions {
            force_cas_atomics: true,
            ..Default::default()
        },
    ));
    for (ci, c) in cases().iter().enumerate() {
        for (vn, v) in &variants {
            let e = gpu_vs_cpu(&ctx, c, v, 200 + ci as u64);
            println!(
                "{:<45} {:<12} max rel err per group {}",
                c.name,
                vn,
                GROUPS
                    .iter()
                    .zip(e)
                    .map(|(g, e)| format!("{g} {e:.1e}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            for (g, e) in GROUPS.iter().zip(e) {
                assert!(e < 2e-3, "{} / {vn}: group {g}: {e:.3e}", c.name);
            }
        }
    }
}

#[test]
fn gpu_backward_culled_and_invisible_splats_get_zero() {
    let Some(ctx) = gpu() else { return };
    let mut s = random_splats(
        &SceneParams {
            num_splats: 10,
            ..Default::default()
        },
        5,
    );
    // Splat 0 behind the camera, splat 1 far outside the view.
    s.means[0] = [0.0, 0.0, -3.0];
    s.means[1] = [500.0, 0.0, 5.0];
    let cam = front_camera(32, 32, 30.0);
    let opts = RenderOptions::default();
    let renderer = Renderer::new(&ctx);
    let g = GpuSplats::upload(&ctx, &s).unwrap();
    let mut st = ForwardState::new(&ctx);
    renderer.forward(&ctx, &g, &cam, &opts, &mut st).unwrap();
    let mut bp = BackwardPass::new(&ctx);
    // Run twice with different weights: stale values must not survive.
    for seed in [1, 2] {
        let wf: Vec<f32> = weights(32 * 32 * 3, seed).iter().map(|&v| v as f32).collect();
        bp.run(&ctx, &g, &st, &cam, &opts, &wf, &BackwardOptions::default())
            .unwrap();
    }
    let gr = bp.download(&ctx, 3).unwrap();
    for i in 0..2 {
        assert_eq!(gr.means[i], [0.0; 3]);
        assert_eq!(gr.rotations[i], [0.0; 4]);
        assert_eq!(gr.log_scales[i], [0.0; 3]);
        assert_eq!(gr.opacity_logits[i], 0.0);
        assert!(gr.sh[i * 48..(i + 1) * 48].iter().all(|&v| v == 0.0));
    }
    assert!(gr.means[2..].iter().any(|m| m.iter().any(|&v| v != 0.0)));
}
