//! GPU rasterizer vs. the f64 CPU reference, and GPU sort/scan primitives.
//! Uses the real Vulkan device; skips (passes with a message) if there is none.

use potr_render::kernel::{read_back, storage_init};
use potr_render::primitives::Primitives;
use potr_render::reference::render_reference;
use potr_render::synthetic::{
    axis_angle, camera_at, front_camera, random_splats, Rng, SceneParams,
};
use potr_render::{Camera, GpuContext, GpuSplats, RenderOptions, Renderer, Splats};

fn gpu() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("SKIPPED: no Vulkan adapter available ({e})");
            None
        }
    }
}

struct Diff {
    max_abs: f64,
    max_abs_t: f64,
    n_contrib_mismatch: usize,
    ambiguous: usize,
    pixels: usize,
}

fn compare(ctx: &GpuContext, splats: &Splats, cam: &Camera, opts: &RenderOptions) -> Diff {
    let renderer = Renderer::new(ctx);
    let gpu_splats = GpuSplats::upload(ctx, splats).unwrap();
    let out = renderer.render(ctx, &gpu_splats, cam, opts).unwrap();
    let reference = render_reference(splats, cam, opts);
    let npix = (cam.width * cam.height) as usize;
    let mut d = Diff {
        max_abs: 0.0,
        max_abs_t: 0.0,
        n_contrib_mismatch: 0,
        ambiguous: 0,
        pixels: npix,
    };
    for p in 0..npix {
        if reference.ambiguous[p] {
            d.ambiguous += 1;
            continue;
        }
        for ch in 0..3 {
            let e = (out.rgb[p * 3 + ch] as f64 - reference.rgb[p * 3 + ch]).abs();
            d.max_abs = d.max_abs.max(e);
        }
        d.max_abs_t = d
            .max_abs_t
            .max((out.final_t[p] as f64 - reference.final_t[p]).abs());
        if out.n_contrib[p] != reference.n_contrib[p] {
            d.n_contrib_mismatch += 1;
        }
    }
    println!(
        "{} splats {}x{}: max |rgb diff| = {:.3e}, max |T diff| = {:.3e}, n_contrib mismatches = {}, ambiguous pixels = {}/{}, intersections = {}",
        splats.len(),
        cam.width,
        cam.height,
        d.max_abs,
        d.max_abs_t,
        d.n_contrib_mismatch,
        d.ambiguous,
        d.pixels,
        out.num_intersections
    );
    d
}

fn assert_close(d: &Diff) {
    assert_close_frac(d, 0.01);
}

/// `max_ambiguous` bounds the fraction of pixels excluded as f32/f64 near-ties.
fn assert_close_frac(d: &Diff, max_ambiguous: f64) {
    assert!(d.max_abs < 1e-3, "max abs pixel diff {} >= 1e-3", d.max_abs);
    assert!(d.max_abs_t < 1e-3, "max abs T diff {} >= 1e-3", d.max_abs_t);
    assert_eq!(d.n_contrib_mismatch, 0, "n_contrib differs");
    assert!(
        (d.ambiguous as f64) <= max_ambiguous * d.pixels as f64,
        "too many ambiguous pixels: {}/{}",
        d.ambiguous,
        d.pixels
    );
}

#[test]
fn gpu_matches_reference_small_scene() {
    let Some(ctx) = gpu() else { return };
    let splats = random_splats(&SceneParams::default(), 1);
    let cam = front_camera(128, 96, 110.0);
    let d = compare(&ctx, &splats, &cam, &RenderOptions::default());
    assert_close(&d);
}

#[test]
fn gpu_matches_reference_rotated_camera_white_bg() {
    let Some(ctx) = gpu() else { return };
    let splats = random_splats(&SceneParams::default(), 7);
    // Slightly rotated, translated camera with an off-centre principal point.
    let rot = axis_angle([0.3, 1.0, 0.2], 0.15);
    let cam = camera_at(128, 96, 115.0, 105.0, 61.3, 50.2, rot, [0.2, -0.1, -0.5]);
    let opts = RenderOptions {
        background: [1.0, 1.0, 1.0],
        ..Default::default()
    };
    let d = compare(&ctx, &splats, &cam, &opts);
    assert_close(&d);
}

#[test]
fn gpu_matches_reference_dense_scene_early_stop() {
    let Some(ctx) = gpu() else { return };
    // Many opaque splats: > 256 splats per tile (several batches) and T < 1e-4 stops.
    let params = SceneParams {
        num_splats: 4000,
        opacity_logit: (3.0, 1.5),
        scale: (0.05, 0.6),
        ..Default::default()
    };
    let splats = random_splats(&params, 3);
    let cam = front_camera(128, 96, 110.0);
    let d = compare(&ctx, &splats, &cam, &RenderOptions::default());
    // With 4000 splats in a 6-unit depth range, some f32 depths coincide to within
    // 2 ulp; their (large) overlaps are excluded, so allow more ambiguous pixels.
    assert_close_frac(&d, 0.5);
}

#[test]
fn gpu_matches_reference_low_sh_degrees_and_odd_size() {
    let Some(ctx) = gpu() else { return };
    for deg in 0..3 {
        let params = SceneParams {
            sh_degree: deg,
            ..Default::default()
        };
        let splats = random_splats(&params, 10 + deg as u64);
        let cam = front_camera(77, 53, 70.0);
        let d = compare(&ctx, &splats, &cam, &RenderOptions::default());
        assert_close(&d);
    }
}

#[test]
fn gpu_empty_scene_is_background() {
    let Some(ctx) = gpu() else { return };
    let splats = Splats {
        sh_degree: 3,
        ..Default::default()
    };
    let renderer = Renderer::new(&ctx);
    let g = GpuSplats::upload(&ctx, &splats).unwrap();
    let opts = RenderOptions {
        background: [0.25, 0.5, 1.0],
        ..Default::default()
    };
    let out = renderer
        .render(&ctx, &g, &front_camera(40, 30, 40.0), &opts)
        .unwrap();
    for p in out.rgb.chunks(3) {
        assert_eq!(p, &[0.25, 0.5, 1.0]);
    }
    assert!(out.final_t.iter().all(|&t| t == 1.0));
}

#[test]
fn gpu_radix_sort_is_stable_and_correct() {
    let Some(ctx) = gpu() else { return };
    let prims = Primitives::new(&ctx.device);
    let mut rng = Rng::new(42);
    for &(n, bits) in &[(1usize, 32u32), (1000, 32), (300_001, 13), (2_500_003, 32)] {
        // Few distinct keys in the low bits to exercise stability.
        let keys: Vec<u32> = (0..n)
            .map(|_| {
                let k = rng.next_u64() as u32;
                if bits < 32 {
                    k & ((1 << bits) - 1)
                } else {
                    k & 0xFFFF_0FFF
                }
            })
            .collect();
        let vals: Vec<u32> = (0..n as u32).collect();
        let d = &ctx.device;
        let kb = storage_init(d, "k", &keys);
        let vb = storage_init(d, "v", &vals);
        let kt = storage_init(d, "kt", &keys);
        let vt = storage_init(d, "vt", &vals);
        let mut enc = d.create_command_encoder(&Default::default());
        let in_tmp = prims.radix_sort(d, &mut enc, &kb, &vb, &kt, &vt, n as u32, bits);
        ctx.queue.submit(Some(enc.finish()));
        let (ko, vo) = if in_tmp { (&kt, &vt) } else { (&kb, &vb) };
        let k_gpu: Vec<u32> =
            bytemuck::pod_collect_to_vec(&read_back(d, &ctx.queue, ko, n as u64 * 4));
        let v_gpu: Vec<u32> =
            bytemuck::pod_collect_to_vec(&read_back(d, &ctx.queue, vo, n as u64 * 4));
        let mut expected: Vec<(u32, u32)> =
            keys.iter().copied().zip(vals.iter().copied()).collect();
        expected.sort_by_key(|&(k, _)| k); // stable
        let got: Vec<(u32, u32)> = k_gpu.into_iter().zip(v_gpu).collect();
        assert!(got == expected, "radix sort mismatch for n = {n}");
    }
}

#[test]
fn gpu_exclusive_scan() {
    let Some(ctx) = gpu() else { return };
    let prims = Primitives::new(&ctx.device);
    let mut rng = Rng::new(5);
    for &n in &[1usize, 1023, 1024, 1025, 70_000, 3_000_001] {
        let data: Vec<u32> = (0..n).map(|_| (rng.next_u64() % 17) as u32).collect();
        let d = &ctx.device;
        let b = storage_init(d, "scan", &data);
        let mut enc = d.create_command_encoder(&Default::default());
        prims.exclusive_scan(d, &mut enc, &b, n as u32);
        ctx.queue.submit(Some(enc.finish()));
        let got: Vec<u32> =
            bytemuck::pod_collect_to_vec(&read_back(d, &ctx.queue, &b, n as u64 * 4));
        let mut acc = 0u32;
        for (i, v) in data.iter().enumerate() {
            assert_eq!(got[i], acc, "scan mismatch at {i} for n = {n}");
            acc += v;
        }
    }
}

/// Truck-sized smoke test (2.5M splats, 1600x900): exercises 2D dispatch wrapping and
/// large buffers, and compares a few pixel rows against the CPU reference.
/// Slow-ish (CPU reference); run with `cargo test --release -- --ignored`.
#[test]
#[ignore]
fn gpu_large_scene_smoke() {
    let Some(ctx) = gpu() else { return };
    let params = SceneParams {
        num_splats: 2_500_000,
        scale: (0.01, 0.6),
        opacity_logit: (-1.0, 2.0),
        xy_extent: (6.0, 4.0),
        ..Default::default()
    };
    let mut splats = random_splats(&params, 99);
    // Distinct depths at least ~6 ulp apart (a permutation of 2 + 1e-4 k), so that no
    // f32 depth ties make pixels ambiguous; x/y keep their angular spread.
    let n = splats.len();
    for (i, m) in splats.means.iter_mut().enumerate() {
        let z = 2.0 + 1e-4 * ((i * 7919) % n) as f64;
        let s = z / m[2] as f64;
        *m = [(m[0] as f64 * s) as f32, (m[1] as f64 * s) as f32, z as f32];
    }
    let cam = front_camera(1600, 900, 1100.0);
    let renderer = Renderer::new(&ctx);
    let g = GpuSplats::upload(&ctx, &splats).unwrap();
    let opts = RenderOptions::default();
    let _ = renderer.render(&ctx, &g, &cam, &opts).unwrap();
    let out = renderer.render(&ctx, &g, &cam, &opts).unwrap();
    println!(
        "2.5M splats 1600x900: {} intersections, gpu {:?} ms, wall {:.1} ms",
        out.num_intersections, out.gpu_time_ms, out.wall_time_ms
    );
    let reference = render_reference(&splats, &cam, &opts);
    let mut max_abs = 0.0f64;
    let mut amb = 0;
    for (p, a) in reference.ambiguous.iter().enumerate() {
        if *a {
            amb += 1;
            continue;
        }
        for ch in 0..3 {
            max_abs = max_abs.max((out.rgb[p * 3 + ch] as f64 - reference.rgb[p * 3 + ch]).abs());
        }
    }
    println!(
        "max |rgb diff| = {max_abs:.3e}, ambiguous {amb}/{}",
        1600 * 900
    );
    assert!(max_abs < 1e-3);
    // With 2.5M splats most pixels see some splat whose tile rectangle edge is within
    // f32 noise of a rounding boundary; still require a meaningful sample.
    assert!(1600 * 900 - amb >= 5000, "too few unambiguous pixels");
}

/// `n` identical splats right in front of the camera, each large enough that its tile
/// rectangle covers the whole image.
fn full_screen_splats(n: usize) -> Splats {
    let mut s = Splats {
        sh_degree: 0,
        ..Default::default()
    };
    for _ in 0..n {
        s.means.push([0.0, 0.0, 5.0]);
        s.rotations.push([1.0, 0.0, 0.0, 0.0]);
        s.log_scales.push([4.0, 4.0, 0.0]);
        s.opacity_logits.push(0.0);
        s.sh.extend_from_slice(&[0.5, 0.5, 0.5]);
    }
    s
}

/// R1: more than 2^32 - 1 (splat, tile) intersections must be an error, not a silently
/// wrapped count, and intersection buffers beyond the binding limit an error, not a
/// wgpu validation panic. The renderer stays usable afterwards.
#[test]
fn gpu_intersection_overflow_is_an_error() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let cam = front_camera(4096, 4096, 3000.0); // 256 x 256 = 65536 tiles
    let opts = RenderOptions::default();

    // 65537 splats x 65536 tiles > 2^32.
    let g = GpuSplats::upload(&ctx, &full_screen_splats(65_537)).unwrap();
    let err = renderer.render(&ctx, &g, &cam, &opts).unwrap_err();
    println!("overflow: {err}");
    assert!(err.to_string().contains("exceeds 2^32"), "{err}");

    // 20000 x 65536 = 1.3e9 intersections: fits u32, but 5.2 GB per buffer.
    let g = GpuSplats::upload(&ctx, &full_screen_splats(20_000)).unwrap();
    let err = renderer.render(&ctx, &g, &cam, &opts).unwrap_err();
    println!("too large: {err}");
    assert!(err.to_string().contains("too large"), "{err}");

    // Still works.
    let splats = random_splats(&SceneParams::default(), 1);
    let d = compare(&ctx, &splats, &front_camera(64, 48, 55.0), &opts);
    assert_close(&d);
}

/// R2: a zero quaternion is normalised like torch F.normalize (stays zero, which
/// INRIA's quaternion-to-matrix formula turns into the identity rotation).
#[test]
fn gpu_zero_quaternion_matches_reference() {
    let Some(ctx) = gpu() else { return };
    let mut splats = random_splats(&SceneParams::default(), 4);
    for k in (0..splats.len()).step_by(3) {
        splats.rotations[k] = [0.0; 4];
    }
    let d = compare(
        &ctx,
        &splats,
        &front_camera(96, 72, 85.0),
        &RenderOptions::default(),
    );
    assert_close(&d);
}

/// R2: splats with NaN / inf inputs or an overflowing exp(scale) are culled
/// deterministically: the image is bit-identical to the scene without them.
#[test]
fn gpu_non_finite_splats_are_culled() {
    let Some(ctx) = gpu() else { return };
    let clean = random_splats(&SceneParams::default(), 12);
    let nc = clean.coeffs_per_splat();
    let template = random_splats(
        &SceneParams {
            num_splats: 8,
            ..Default::default()
        },
        13,
    );
    let renderer = Renderer::new(&ctx);
    let cam = front_camera(96, 72, 85.0);
    let cases = [
        "exp(scale) overflow",
        "NaN mean x",
        "inf mean z",
        "NaN quaternion",
        "inf quaternion",
        "NaN opacity",
        "NaN SH",
        "NaN scale",
    ];
    let mut all = clean.clone();
    for (i, what) in cases.iter().enumerate() {
        let mut dirty = clean.clone();
        for d in [&mut dirty, &mut all] {
            d.means.push(template.means[i]);
            d.rotations.push(template.rotations[i]);
            d.log_scales.push(template.log_scales[i]);
            d.opacity_logits.push(template.opacity_logits[i]);
            d.sh.extend_from_slice(&template.sh[i * nc * 3..(i + 1) * nc * 3]);
            let k = d.len() - 1;
            match i {
                0 => d.log_scales[k] = [100.0, 0.0, 0.0],
                1 => d.means[k][0] = f32::NAN,
                2 => d.means[k][2] = f32::INFINITY,
                3 => d.rotations[k][1] = f32::NAN,
                4 => d.rotations[k][0] = f32::INFINITY,
                5 => d.opacity_logits[k] = f32::NAN,
                6 => d.sh[k * nc * 3] = f32::NAN,
                _ => d.log_scales[k][2] = f32::NAN,
            }
        }
        check_culled(&ctx, &renderer, &clean, &dirty, &cam, what);
    }
    check_culled(&ctx, &renderer, &clean, &all, &cam, "all of them");
}

fn check_culled(
    ctx: &GpuContext,
    renderer: &Renderer,
    clean: &Splats,
    dirty: &Splats,
    cam: &Camera,
    what: &str,
) {
    for bg in [[0.0; 3], [1.0, 0.5, 0.25]] {
        let opts = RenderOptions {
            background: bg,
            ..Default::default()
        };
        let a = renderer
            .render(ctx, &GpuSplats::upload(ctx, clean).unwrap(), cam, &opts)
            .unwrap();
        let b = renderer
            .render(ctx, &GpuSplats::upload(ctx, dirty).unwrap(), cam, &opts)
            .unwrap();
        assert!(
            b.rgb.iter().all(|v| v.is_finite()),
            "{what}: non-finite pixels"
        );
        assert!(a.rgb == b.rgb, "{what}: image changed");
        assert!(a.final_t == b.final_t, "{what}: T changed");
        assert_eq!(a.num_intersections, b.num_intersections, "{what}");
        // The CPU reference culls them too.
        let r = render_reference(dirty, cam, &opts);
        assert!(
            r.rgb == render_reference(clean, cam, &opts).rgb,
            "{what}: reference"
        );
    }
}

/// The forward state is reused across views of different sizes and splat counts
/// (buffers grow, never shrink) without changing results.
#[test]
fn gpu_forward_state_reuse_is_consistent() {
    let Some(ctx) = gpu() else { return };
    let renderer = Renderer::new(&ctx);
    let small = random_splats(&SceneParams::default(), 2);
    let big = random_splats(
        &SceneParams {
            num_splats: 3000,
            ..Default::default()
        },
        3,
    );
    let opts = RenderOptions::default();
    let (gs, gb) = (
        GpuSplats::upload(&ctx, &small).unwrap(),
        GpuSplats::upload(&ctx, &big).unwrap(),
    );
    let c1 = front_camera(64, 48, 55.0);
    let c2 = front_camera(200, 130, 170.0);
    let first = renderer.render(&ctx, &gs, &c1, &opts).unwrap();
    let _ = renderer.render(&ctx, &gb, &c2, &opts).unwrap();
    let again = renderer.render(&ctx, &gs, &c1, &opts).unwrap();
    assert_eq!(first.rgb, again.rgb);
    assert_eq!(first.n_contrib, again.n_contrib);
}
