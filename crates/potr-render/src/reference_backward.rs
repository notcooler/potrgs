//! CPU f64 reference of the backward pass (milestone 6, D-BWD).
//!
//! Two modes:
//! * [`GradMode::Inria`]: the gradient INRIA's diff-gaussian-rasterization computes
//!   (and the GPU backward replicates), with its approximations: the 0.99 alpha clamp
//!   is ignored, the Jacobian clamp only zeroes the tx/ty path (dJ/dtz uses the clamped
//!   tx, ty), and the conic->covariance step uses 1 / (det² + 1e-7).
//! * [`GradMode::Exact`]: the true derivative of the reference forward pass (alpha clamp
//!   -> zero gradient, exact derivative of the clamped Jacobian, 1 / det²). This is
//!   what finite differences of [`render_params`] measure; it validates the algebra
//!   shared by both modes.
//!
//! Both modes use the same per-pixel replay as the forward pass (contributors before
//! INRIA's `test_T < 1e-4` stop, alpha >= 1/255).

use crate::reference::{composite_pixel, project_params, tile_lists, ProjectedSplat, SplatParams};
use crate::sh::{sh_basis, SH_C1, SH_C2, SH_C3};
use crate::types::{num_sh_coeffs, Camera, RenderOptions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradMode {
    Inria,
    Exact,
}

/// Screen-space gradients of one splat, in the GPU's v2d layout: mean 2D in pixel
/// units, conic (a, b, c) with INRIA's half convention for b (dL/db_scalar / 2),
/// opacity (activated), colour (after the clamp).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScreenGrads {
    pub xy: [f64; 2],
    pub conic: [f64; 3],
    pub opacity: f64,
    pub color: [f64; 3],
}

/// Gradients with respect to the raw parameters of one splat.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParamGrads {
    pub mean: [f64; 3],
    pub rotation: [f64; 4],
    pub log_scale: [f64; 3],
    pub opacity_logit: f64,
    pub sh: Vec<f64>,
}

/// Project all splats (f64 parameters) and sort them by (f32 depth, index), exactly
/// like [`crate::reference::project_all`].
pub fn project_all_params(
    params: &[SplatParams],
    sh_degree: u32,
    cam: &Camera,
    opts: &RenderOptions,
) -> Vec<ProjectedSplat> {
    let mut v: Vec<ProjectedSplat> = params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| project_params(p, i, sh_degree, cam, opts))
        .collect();
    v.sort_by(|a, b| {
        (a.depth as f32)
            .total_cmp(&(b.depth as f32))
            .then(a.index.cmp(&b.index))
    });
    v
}

/// f64 render (interleaved RGB including `T_final * bg`) from f64 parameters.
pub fn render_params(
    params: &[SplatParams],
    sh_degree: u32,
    cam: &Camera,
    opts: &RenderOptions,
) -> Vec<f64> {
    let projected = project_all_params(params, sh_degree, cam, opts);
    let lists = tile_lists(&projected, cam);
    let (w, h) = (cam.width, cam.height);
    let gw = w.div_ceil(16);
    let mut rgb = vec![0.0; (w * h) as usize * 3];
    for y in 0..h {
        for x in 0..w {
            let list = &lists[((y / 16) * gw + x / 16) as usize];
            let r = composite_pixel(&projected, list, x, y, |_| {});
            let pid = (y * w + x) as usize;
            for ch in 0..3 {
                rgb[pid * 3 + ch] = r.color[ch] + r.final_t * opts.background[ch] as f64;
            }
        }
    }
    rgb
}

/// Screen-space gradients (per splat, original indexing) for dL/dpixel (interleaved
/// RGB per pixel).
pub fn screen_space_grads(
    params: &[SplatParams],
    sh_degree: u32,
    cam: &Camera,
    opts: &RenderOptions,
    dl_dpixel: &[f64],
    mode: GradMode,
) -> Vec<ScreenGrads> {
    let projected = project_all_params(params, sh_degree, cam, opts);
    let lists = tile_lists(&projected, cam);
    let (w, h) = (cam.width, cam.height);
    assert_eq!(dl_dpixel.len(), (w * h) as usize * 3);
    let gw = w.div_ceil(16);
    let bg = opts.background.map(|v| v as f64);
    let mut out = vec![ScreenGrads::default(); params.len()];
    for y in 0..h {
        for x in 0..w {
            let pid = (y * w + x) as usize;
            let list = &lists[((y / 16) * gw + x / 16) as usize];
            let mut contribs = Vec::new();
            let res = composite_pixel(&projected, list, x, y, |c| contribs.push(c));
            let dpix = [dl_dpixel[pid * 3], dl_dpixel[pid * 3 + 1], dl_dpixel[pid * 3 + 2]];
            let t_final = res.final_t;
            let bg_dot = bg[0] * dpix[0] + bg[1] * dpix[1] + bg[2] * dpix[2];
            let mut accum_rec = [0.0f64; 3];
            let mut last_alpha = 0.0f64;
            let mut last_color = [0.0f64; 3];
            let (pxf, pyf) = (x as f64, y as f64);
            for cb in contribs.iter().rev() {
                let p = &projected[cb.projected_index];
                let d = [p.xy[0] - pxf, p.xy[1] - pyf];
                let power = -0.5 * (p.conic[0] * d[0] * d[0] + p.conic[2] * d[1] * d[1])
                    - p.conic[1] * d[0] * d[1];
                let g = power.exp();
                let alpha = cb.alpha;
                let t = cb.t_before;
                let g_out = &mut out[p.index];
                let mut dl_dalpha = 0.0;
                for ch in 0..3 {
                    let c = p.color[ch];
                    accum_rec[ch] = last_alpha * last_color[ch] + (1.0 - last_alpha) * accum_rec[ch];
                    last_color[ch] = c;
                    dl_dalpha += (c - accum_rec[ch]) * dpix[ch];
                    g_out.color[ch] += alpha * t * dpix[ch];
                }
                dl_dalpha *= t;
                last_alpha = alpha;
                dl_dalpha += (-t_final / (1.0 - alpha)) * bg_dot;
                // dalpha/dG = opacity, or 0 where the 0.99 clamp is active (exact mode).
                let clamped = p.opacity * g > 0.99;
                let dalpha_dg = if mode == GradMode::Exact && clamped {
                    0.0
                } else {
                    p.opacity
                };
                let dl_dg = dalpha_dg * dl_dalpha;
                let gdx = g * d[0];
                let gdy = g * d[1];
                let dg_ddelx = -gdx * p.conic[0] - gdy * p.conic[1];
                let dg_ddely = -gdy * p.conic[2] - gdx * p.conic[1];
                g_out.xy[0] += dl_dg * dg_ddelx;
                g_out.xy[1] += dl_dg * dg_ddely;
                g_out.conic[0] += -0.5 * gdx * d[0] * dl_dg;
                g_out.conic[1] += -0.5 * gdx * d[1] * dl_dg;
                g_out.conic[2] += -0.5 * gdy * d[1] * dl_dg;
                let dalpha_do = if mode == GradMode::Exact && clamped {
                    0.0
                } else {
                    g
                };
                g_out.opacity += dalpha_do * dl_dalpha;
            }
        }
    }
    out
}

type M3 = [[f64; 3]; 3];

fn matmul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn matvec(a: &M3, v: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| a[i][k] * v[k]).sum())
}

fn mat_t_vec(a: &M3, v: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| a[k][i] * v[k]).sum())
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Projection backward for one splat: screen-space gradients -> raw parameters.
/// The splat must be visible (not culled) in `cam`.
pub fn project_backward(
    sp: &SplatParams,
    sh_degree: u32,
    cam: &Camera,
    sg: &ScreenGrads,
    mode: GradMode,
) -> ParamGrads {
    let nc = num_sh_coeffs(sh_degree);
    let mean = sp.mean;
    let pv = cam.world_to_cam(mean);
    let q = sp.rotation;
    let qlen = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let qn = if qlen > 0.0 {
        q.map(|v| v / qlen.max(1e-12))
    } else {
        [0.0; 4]
    };
    let [r, x, y, z] = qn;
    let rot: M3 = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - r * z), 2.0 * (x * z + r * y)],
        [2.0 * (x * y + r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - r * x)],
        [2.0 * (x * z - r * y), 2.0 * (y * z + r * x), 1.0 - 2.0 * (x * x + y * y)],
    ];
    let s = sp.log_scale.map(|v| v.exp());
    // M = R diag(s), Sigma = M M^T.
    let m: M3 = std::array::from_fn(|a| std::array::from_fn(|k| rot[a][k] * s[k]));
    let mut sigma = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] = (0..3).map(|k| m[a][k] * m[b][k]).sum();
        }
    }

    let (fx, fy) = (cam.fx, cam.fy);
    let limx = 1.3 * cam.tan_fov_x();
    let limy = 1.3 * cam.tan_fov_y();
    let tz = pv[2];
    let txtz = pv[0] / tz;
    let tytz = pv[1] / tz;
    let tx = txtz.clamp(-limx, limx) * tz;
    let ty = tytz.clamp(-limy, limy) * tz;
    let j = [
        [fx / tz, 0.0, -(fx * tx) / (tz * tz)],
        [0.0, fy / tz, -(fy * ty) / (tz * tz)],
    ];
    let w = &cam.rotation;
    // T = J W (2x3), rows t0, t1.
    let t: [[f64; 3]; 2] =
        std::array::from_fn(|a| std::array::from_fn(|b| (0..3).map(|k| j[a][k] * w[k][b]).sum()));
    let st0 = matvec(&sigma, &t[0]);
    let st1 = matvec(&sigma, &t[1]);
    let a = dot3(&t[0], &st0) + 0.3;
    let b = dot3(&t[0], &st1);
    let c = dot3(&t[1], &st1) + 0.3;

    let gcon = sg.conic;
    let denom = a * c - b * b;
    let denom2inv = match mode {
        GradMode::Inria => 1.0 / (denom * denom + 1e-7),
        GradMode::Exact => 1.0 / (denom * denom),
    };
    let dl_da = denom2inv * (-c * c * gcon[0] + 2.0 * b * c * gcon[1] + (denom - a * c) * gcon[2]);
    let dl_dc = denom2inv * (-a * a * gcon[2] + 2.0 * a * b * gcon[1] + (denom - a * c) * gcon[0]);
    let dl_db =
        denom2inv * 2.0 * (b * c * gcon[0] - (denom + 2.0 * b * b) * gcon[1] + a * b * gcon[2]);
    // dL/dSigma = T^T [[da, db/2], [db/2, dc]] T.
    let mut dsigma = [[0.0; 3]; 3];
    for p in 0..3 {
        for q in 0..3 {
            dsigma[p][q] = dl_da * t[0][p] * t[0][q]
                + 0.5 * dl_db * (t[0][p] * t[1][q] + t[1][p] * t[0][q])
                + dl_dc * t[1][p] * t[1][q];
        }
    }
    let dl_dt0: [f64; 3] = std::array::from_fn(|k| 2.0 * dl_da * st0[k] + dl_db * st1[k]);
    let dl_dt1: [f64; 3] = std::array::from_fn(|k| dl_db * st0[k] + 2.0 * dl_dc * st1[k]);
    // t_i = J_i W: dL/dJ_i = W dL/dt_i.
    let dj0 = matvec(w, &dl_dt0);
    let dj1 = matvec(w, &dl_dt1);
    let (tz2, tz3) = (1.0 / (tz * tz), 1.0 / (tz * tz * tz));
    let x_in = (-limx..=limx).contains(&txtz);
    let y_in = (-limy..=limy).contains(&tytz);
    let mut dl_dpv = match mode {
        GradMode::Inria => [
            if x_in { -fx * tz2 * dj0[2] } else { 0.0 },
            if y_in { -fy * tz2 * dj1[2] } else { 0.0 },
            -fx * tz2 * dj0[0] - fy * tz2 * dj1[1]
                + 2.0 * fx * tx * tz3 * dj0[2]
                + 2.0 * fy * ty * tz3 * dj1[2],
        ],
        GradMode::Exact => {
            // J02 = -fx tx / tz^2 with tx = t.x (inside) or lim * tz (clamped).
            let (dx, dzx) = if x_in {
                (-fx * tz2 * dj0[2], 2.0 * fx * tx * tz3 * dj0[2])
            } else {
                (0.0, fx * tx * tz3 * dj0[2])
            };
            let (dy, dzy) = if y_in {
                (-fy * tz2 * dj1[2], 2.0 * fy * ty * tz3 * dj1[2])
            } else {
                (0.0, fy * ty * tz3 * dj1[2])
            };
            [dx, dy, -fx * tz2 * dj0[0] - fy * tz2 * dj1[1] + dzx + dzy]
        }
    };
    // Mean 2D (pixel units): px = fx x pw + cx - 0.5, pw = 1 / (z + 1e-7).
    let pw = 1.0 / (pv[2] + 0.0000001);
    dl_dpv[0] += sg.xy[0] * fx * pw;
    dl_dpv[1] += sg.xy[1] * fy * pw;
    dl_dpv[2] += -(sg.xy[0] * fx * pv[0] + sg.xy[1] * fy * pv[1]) * pw * pw;
    let mut dl_dmean = mat_t_vec(w, &dl_dpv);

    // SH colour.
    let cpos = cam.center();
    let dir_orig = [mean[0] - cpos[0], mean[1] - cpos[1], mean[2] - cpos[2]];
    let len = dot3(&dir_orig, &dir_orig).sqrt();
    let dir = dir_orig.map(|v| v / len);
    let basis = sh_basis(sh_degree, dir);
    let mut raw = [0.5f64; 3];
    for (i, bv) in basis.iter().enumerate().take(nc) {
        for (ch, rv) in raw.iter_mut().enumerate() {
            *rv += bv * sp.sh[i * 3 + ch];
        }
    }
    let dl_drgb: [f64; 3] = std::array::from_fn(|ch| if raw[ch] < 0.0 { 0.0 } else { sg.color[ch] });
    let mut g_sh = vec![0.0; nc * 3];
    for i in 0..nc {
        for ch in 0..3 {
            g_sh[i * 3 + ch] = basis[i] * dl_drgb[ch];
        }
    }
    // d(basis)/d(dir) (partials, x y z independent), contracted with the coefficients.
    let dbasis = sh_basis_grad(sh_degree, dir);
    let mut dl_ddir = [0.0f64; 3];
    for (i, db) in dbasis.iter().enumerate().take(nc) {
        for ch in 0..3 {
            let coef = sp.sh[i * 3 + ch] * dl_drgb[ch];
            for k in 0..3 {
                dl_ddir[k] += db[k] * coef;
            }
        }
    }
    // Normalisation of the direction.
    let sum2 = len * len;
    let inv32 = 1.0 / (sum2 * sum2 * sum2).sqrt();
    let v = dir_orig;
    let dn = [
        ((sum2 - v[0] * v[0]) * dl_ddir[0] - v[1] * v[0] * dl_ddir[1] - v[2] * v[0] * dl_ddir[2])
            * inv32,
        (-v[0] * v[1] * dl_ddir[0] + (sum2 - v[1] * v[1]) * dl_ddir[1] - v[2] * v[1] * dl_ddir[2])
            * inv32,
        (-v[0] * v[2] * dl_ddir[0] - v[1] * v[2] * dl_ddir[1] + (sum2 - v[2] * v[2]) * dl_ddir[2])
            * inv32,
    ];
    for k in 0..3 {
        dl_dmean[k] += dn[k];
    }

    // 3D covariance: dL/dM = 2 dSigma M.
    let dm = matmul(&dsigma, &m).map(|row| row.map(|v| 2.0 * v));
    let dl_ds: [f64; 3] = std::array::from_fn(|k| (0..3).map(|a| rot[a][k] * dm[a][k]).sum());
    let d: M3 = std::array::from_fn(|a| std::array::from_fn(|k| dm[a][k] * s[k]));
    let dq = [
        2.0 * (-z * d[0][1] + y * d[0][2] + z * d[1][0] - x * d[1][2] - y * d[2][0] + x * d[2][1]),
        2.0 * (y * d[0][1] + z * d[0][2] + y * d[1][0] - 2.0 * x * d[1][1] - r * d[1][2]
            + z * d[2][0]
            + r * d[2][1]
            - 2.0 * x * d[2][2]),
        2.0 * (-2.0 * y * d[0][0] + x * d[0][1] + r * d[0][2] + x * d[1][0] + z * d[1][2]
            - r * d[2][0]
            + z * d[2][1]
            - 2.0 * y * d[2][2]),
        2.0 * (-2.0 * z * d[0][0] - r * d[0][1] + x * d[0][2] + r * d[1][0] - 2.0 * z * d[1][1]
            + y * d[1][2]
            + x * d[2][0]
            + y * d[2][1]),
    ];
    // F.normalize backward.
    let g_rot = if qlen > 0.0 {
        let dqn: f64 = (0..4).map(|k| qn[k] * dq[k]).sum();
        std::array::from_fn(|k| (dq[k] - qn[k] * dqn) / qlen)
    } else {
        [0.0; 4]
    };
    let o = 1.0 / (1.0 + (-sp.opacity_logit).exp());
    ParamGrads {
        mean: dl_dmean,
        rotation: g_rot,
        log_scale: std::array::from_fn(|k| dl_ds[k] * s[k]),
        opacity_logit: sg.opacity * (1.0 - o) * o,
        sh: g_sh,
    }
}

/// Partial derivatives of the 16 SH basis functions (INRIA convention, [`sh_basis`])
/// with respect to the direction components x, y, z (treated as independent).
pub fn sh_basis_grad(degree: u32, dir: [f64; 3]) -> [[f64; 3]; 16] {
    let mut g = [[0.0; 3]; 16];
    if degree == 0 {
        return g;
    }
    let [x, y, z] = dir;
    g[1] = [0.0, -SH_C1, 0.0];
    g[2] = [0.0, 0.0, SH_C1];
    g[3] = [-SH_C1, 0.0, 0.0];
    if degree == 1 {
        return g;
    }
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, yz, xz) = (x * y, y * z, x * z);
    g[4] = [SH_C2[0] * y, SH_C2[0] * x, 0.0];
    g[5] = [0.0, SH_C2[1] * z, SH_C2[1] * y];
    g[6] = [SH_C2[2] * -2.0 * x, SH_C2[2] * -2.0 * y, SH_C2[2] * 4.0 * z];
    g[7] = [SH_C2[3] * z, 0.0, SH_C2[3] * x];
    g[8] = [SH_C2[4] * 2.0 * x, SH_C2[4] * -2.0 * y, 0.0];
    if degree == 2 {
        return g;
    }
    g[9] = [SH_C3[0] * 6.0 * xy, SH_C3[0] * 3.0 * (xx - yy), 0.0];
    g[10] = [SH_C3[1] * yz, SH_C3[1] * xz, SH_C3[1] * xy];
    g[11] = [
        SH_C3[2] * -2.0 * xy,
        SH_C3[2] * (-3.0 * yy + 4.0 * zz - xx),
        SH_C3[2] * 8.0 * yz,
    ];
    g[12] = [
        SH_C3[3] * -6.0 * xz,
        SH_C3[3] * -6.0 * yz,
        SH_C3[3] * 3.0 * (2.0 * zz - xx - yy),
    ];
    g[13] = [
        SH_C3[4] * (-3.0 * xx + 4.0 * zz - yy),
        SH_C3[4] * -2.0 * xy,
        SH_C3[4] * 8.0 * xz,
    ];
    g[14] = [SH_C3[5] * 2.0 * xz, SH_C3[5] * -2.0 * yz, SH_C3[5] * (xx - yy)];
    g[15] = [SH_C3[6] * 3.0 * (xx - yy), SH_C3[6] * -6.0 * xy, 0.0];
    g
}

/// Full CPU backward: screen-space gradients and parameter gradients of every splat
/// (zero for splats culled in `cam`).
pub fn reference_backward(
    params: &[SplatParams],
    sh_degree: u32,
    cam: &Camera,
    opts: &RenderOptions,
    dl_dpixel: &[f64],
    mode: GradMode,
) -> (Vec<ScreenGrads>, Vec<ParamGrads>) {
    let sg = screen_space_grads(params, sh_degree, cam, opts, dl_dpixel, mode);
    let nc = num_sh_coeffs(sh_degree);
    let pg = params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if project_params(p, i, sh_degree, cam, opts).is_some() {
                project_backward(p, sh_degree, cam, &sg[i], mode)
            } else {
                ParamGrads {
                    sh: vec![0.0; nc * 3],
                    ..Default::default()
                }
            }
        })
        .collect();
    (sg, pg)
}
