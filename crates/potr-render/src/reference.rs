//! Slow, straightforward CPU reference rasterizer in f64.
//!
//! Implements exactly the INRIA rules the GPU renderer implements (D-RAST): near
//! culling at z <= near, EWA projection with the 1.3·tan(fov/2) clamp and +0.3
//! dilation, 3-sigma radius and tile rectangle, per-tile lists sorted by depth with
//! ties in splat-index order, and INRIA's per-pixel compositing order.
//!
//! Besides validating the GPU renderer it is the ground truth for brute-force
//! ΔMSE checks in later milestones, so the building blocks are public.
//!
//! Because the GPU works in f32 and this module in f64, a decision that lies on a
//! threshold (alpha vs 1/255, test_T vs 1e-4, tile-rectangle edges, equal depths) may
//! go either way. Pixels influenced by such near-ties are flagged in
//! [`ReferenceOutput::ambiguous`] so tests can exclude them.

use crate::sh::sh_to_color_f64;
use crate::types::{Camera, RenderOptions, Splats};

const TILE: f64 = 16.0;
/// Relative tolerance for flagging threshold near-ties.
const TIE_REL: f64 = 2e-5;

/// A splat after INRIA's preprocess step.
#[derive(Clone, Debug)]
pub struct ProjectedSplat {
    pub index: usize,
    /// Pixel-space centre in INRIA convention (pixel i sampled at x = i).
    pub xy: [f64; 2],
    /// Inverse 2D covariance (a, b, c): power = -0.5 (a dx² + c dy²) - b dx dy.
    pub conic: [f64; 3],
    pub opacity: f64,
    pub color: [f64; 3],
    pub depth: f64,
    pub radius: f64,
    /// Tile rectangle [min, max) in tile units.
    pub rect_min: [u32; 2],
    pub rect_max: [u32; 2],
    /// Edges of the tile rectangle (min x, min y, max x, max y) that lie within float
    /// noise of a rounding boundary, so f32 evaluation may move them by one tile.
    pub rect_ambiguous: [bool; 4],
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `v` is within `rel` (relative, at least absolute for |v| < 1) of an integer.
fn near_integer(v: f64, rel: f64) -> bool {
    (v - v.round()).abs() < rel * v.abs().max(1.0)
}

/// One splat's raw (INRIA, pre-activation) parameters in f64: the CPU reference works
/// on these so that finite differences are not limited by f32 storage (milestone 6).
#[derive(Clone, Debug, PartialEq)]
pub struct SplatParams {
    pub mean: [f64; 3],
    /// Quaternion (w, x, y, z), not necessarily normalised.
    pub rotation: [f64; 4],
    pub log_scale: [f64; 3],
    pub opacity_logit: f64,
    /// SH coefficients, coefficient-major with RGB innermost (as [`Splats::sh`]).
    pub sh: Vec<f64>,
}

impl SplatParams {
    /// Splat `i` of `splats` (exact f32 -> f64 conversion).
    pub fn from_splats(splats: &Splats, i: usize) -> Self {
        let nc = splats.coeffs_per_splat() * 3;
        Self {
            mean: splats.means[i].map(|v| v as f64),
            rotation: splats.rotations[i].map(|v| v as f64),
            log_scale: splats.log_scales[i].map(|v| v as f64),
            opacity_logit: splats.opacity_logits[i] as f64,
            sh: splats.sh[i * nc..(i + 1) * nc]
                .iter()
                .map(|&v| v as f64)
                .collect(),
        }
    }

    /// All splats of a model.
    pub fn all(splats: &Splats) -> Vec<Self> {
        (0..splats.len()).map(|i| Self::from_splats(splats, i)).collect()
    }
}

/// INRIA preprocessCUDA for one splat. Returns `None` if the splat is culled or
/// touches no tile.
pub fn project_splat(
    splats: &Splats,
    i: usize,
    cam: &Camera,
    opts: &RenderOptions,
) -> Option<ProjectedSplat> {
    project_params(
        &SplatParams::from_splats(splats, i),
        i,
        splats.sh_degree,
        cam,
        opts,
    )
}

/// [`project_splat`] for f64 parameters; `index` is stored in the result.
pub fn project_params(
    sp: &SplatParams,
    i: usize,
    sh_degree: u32,
    cam: &Camera,
    opts: &RenderOptions,
) -> Option<ProjectedSplat> {
    let mean = sp.mean;
    let pv = cam.world_to_cam(mean);
    if pv[2] <= opts.near as f64 {
        return None;
    }

    // Covariance Sigma = R S² Rᵀ.
    // torch F.normalize (D-NAN): a zero quaternion stays zero (identity rotation below).
    let q = sp.rotation;
    if q.iter().any(|v| !v.is_finite()) || pv.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(1e-12);
    let (r, x, y, z) = (q[0] / qn, q[1] / qn, q[2] / qn, q[3] / qn);
    let rot = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - r * z),
            2.0 * (x * z + r * y),
        ],
        [
            2.0 * (x * y + r * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - r * x),
        ],
        [
            2.0 * (x * z - r * y),
            2.0 * (y * z + r * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let s = sp.log_scale.map(|v| v.exp());
    let mut sigma = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] = (0..3).map(|k| rot[a][k] * s[k] * s[k] * rot[b][k]).sum();
        }
    }

    // computeCov2D.
    let (fx, fy) = (cam.fx, cam.fy);
    let limx = 1.3 * cam.tan_fov_x();
    let limy = 1.3 * cam.tan_fov_y();
    let tz = pv[2];
    let tx = (pv[0] / tz).clamp(-limx, limx) * tz;
    let ty = (pv[1] / tz).clamp(-limy, limy) * tz;
    let j = [
        [fx / tz, 0.0, -(fx * tx) / (tz * tz)],
        [0.0, fy / tz, -(fy * ty) / (tz * tz)],
    ];
    let w = &cam.rotation;
    let mut t = [[0.0f64; 3]; 2];
    for a in 0..2 {
        for b in 0..3 {
            t[a][b] = (0..3).map(|k| j[a][k] * w[k][b]).sum();
        }
    }
    let quad = |u: &[f64; 3], v: &[f64; 3]| -> f64 {
        let mut acc = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                acc += u[a] * sigma[a][b] * v[b];
            }
        }
        acc
    };
    let cov = [
        quad(&t[0], &t[0]) + 0.3,
        quad(&t[0], &t[1]),
        quad(&t[1], &t[1]) + 0.3,
    ];

    let det = cov[0] * cov[2] - cov[1] * cov[1];
    // Non-finite geometry is culled (D-NAN).
    // The GPU works in f32: values that overflow f32 make it cull the splat too.
    let f32_overflow = |v: f64| !(v as f32).is_finite();
    if det == 0.0
        || f32_overflow(det)
        || cov.iter().any(|&v| f32_overflow(v))
        || s.iter().any(|&v| f32_overflow(v))
    {
        return None;
    }
    let conic = [cov[2] / det, -cov[1] / det, cov[0] / det];
    let mid = 0.5 * (cov[0] + cov[2]);
    let l1 = mid + (mid * mid - det).max(0.1).sqrt();
    let l2 = mid - (mid * mid - det).max(0.1).sqrt();
    let r3 = 3.0 * l1.max(l2).sqrt();
    let radius = r3.ceil();
    // An uncertain radius can move every edge (f32 error of r3 is ~1e-6 relative).
    let radius_ambiguous = near_integer(r3, 2e-6);
    let mut rect_ambiguous = [false; 4];

    let pw = 1.0 / (pv[2] + 0.0000001);
    let xy = [
        fx * pv[0] * pw + cam.cx - 0.5,
        fy * pv[1] * pw + cam.cy - 0.5,
    ];

    let grid = [
        cam.width.div_ceil(16) as i64,
        cam.height.div_ceil(16) as i64,
    ];
    let mut rect_min = [0u32; 2];
    let mut rect_max = [0u32; 2];
    for a in 0..2 {
        let lo = (xy[a] - radius) / TILE;
        let hi = (xy[a] + radius + TILE - 1.0) / TILE;
        // Only edges that are not clamped to the grid can move.
        let g = grid[a] as f64;
        rect_ambiguous[a] =
            (lo > -1.0 && lo < g + 1.0) && (radius_ambiguous || near_integer(lo, 1e-6));
        rect_ambiguous[a + 2] =
            (hi > -1.0 && hi < g + 1.0) && (radius_ambiguous || near_integer(hi, 1e-6));
        // C-style truncation toward zero, then clamp.
        rect_min[a] = (lo.trunc() as i64).max(0).min(grid[a]) as u32;
        rect_max[a] = (hi.trunc() as i64).max(0).min(grid[a]) as u32;
    }
    if (rect_max[0] - rect_min[0]) as u64 * (rect_max[1] - rect_min[1]) as u64 == 0 {
        return None;
    }

    let c = cam.center();
    let dir = [mean[0] - c[0], mean[1] - c[1], mean[2] - c[2]];
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let color = sh_to_color_f64(sh_degree, &sp.sh, dir.map(|v| v / len));

    let opacity = sigmoid(sp.opacity_logit);
    if !radius.is_finite()
        || xy.iter().any(|v| !v.is_finite())
        || color.iter().any(|v| !v.is_finite())
        || !opacity.is_finite()
    {
        return None;
    }

    Some(ProjectedSplat {
        index: i,
        xy,
        conic,
        opacity,
        color,
        depth: pv[2],
        radius,
        rect_min,
        rect_max,
        rect_ambiguous,
    })
}

/// Project all splats and return them sorted by (depth, index).
pub fn project_all(splats: &Splats, cam: &Camera, opts: &RenderOptions) -> Vec<ProjectedSplat> {
    let mut v: Vec<ProjectedSplat> = (0..splats.len())
        .filter_map(|i| project_splat(splats, i, cam, opts))
        .collect();
    // Depths are compared as f32 like the GPU key (INRIA sorts on the f32 depth bits).
    v.sort_by(|a, b| {
        (a.depth as f32)
            .total_cmp(&(b.depth as f32))
            .then(a.index.cmp(&b.index))
    });
    v
}

/// Per-tile lists of indices into the depth-sorted projected splats.
pub fn tile_lists(projected: &[ProjectedSplat], cam: &Camera) -> Vec<Vec<usize>> {
    let gw = cam.width.div_ceil(16);
    let gh = cam.height.div_ceil(16);
    let mut lists = vec![Vec::new(); (gw * gh) as usize];
    for (k, p) in projected.iter().enumerate() {
        for ty in p.rect_min[1]..p.rect_max[1] {
            for tx in p.rect_min[0]..p.rect_max[0] {
                lists[(ty * gw + tx) as usize].push(k);
            }
        }
    }
    lists
}

/// One splat's contribution to a pixel during compositing.
#[derive(Clone, Copy, Debug)]
pub struct Contribution {
    /// Index into the depth-sorted projected splats.
    pub projected_index: usize,
    pub alpha: f64,
    /// Transmittance before this splat.
    pub t_before: f64,
}

/// Result of compositing one pixel.
#[derive(Clone, Debug, Default)]
pub struct PixelResult {
    /// Colour without background.
    pub color: [f64; 3],
    pub final_t: f64,
    pub n_contrib: u32,
    /// A threshold decision was within float noise.
    pub ambiguous: bool,
    /// Compositing stopped at INRIA's `test_T < 1e-4` before the end of the list.
    pub stopped: bool,
}

/// INRIA renderCUDA compositing for pixel (px, py) over a depth-sorted list.
/// `on_contrib` is called for every contributing splat in front-to-back order.
pub fn composite_pixel(
    projected: &[ProjectedSplat],
    list: &[usize],
    px: u32,
    py: u32,
    mut on_contrib: impl FnMut(Contribution),
) -> PixelResult {
    let (pxf, pyf) = (px as f64, py as f64);
    let mut t = 1.0f64;
    let mut c = [0.0f64; 3];
    let mut contributor = 0u32;
    let mut last = 0u32;
    let mut ambiguous = false;
    let mut stopped = false;
    for &k in list {
        contributor += 1;
        let p = &projected[k];
        let dx = p.xy[0] - pxf;
        let dy = p.xy[1] - pyf;
        let power = -0.5 * (p.conic[0] * dx * dx + p.conic[2] * dy * dy) - p.conic[1] * dx * dy;
        if power > 0.0 {
            continue;
        }
        let alpha = (p.opacity * power.exp()).min(0.99);
        let thr = 1.0 / 255.0;
        if (alpha - thr).abs() < TIE_REL * thr {
            ambiguous = true;
        }
        if alpha < thr {
            continue;
        }
        let test_t = t * (1.0 - alpha);
        if (test_t - 1e-4).abs() < TIE_REL * 1e-4 {
            ambiguous = true;
        }
        if test_t < 0.0001 {
            stopped = true;
            break;
        }
        on_contrib(Contribution {
            projected_index: k,
            alpha,
            t_before: t,
        });
        for ch in 0..3 {
            c[ch] += p.color[ch] * alpha * t;
        }
        t = test_t;
        last = contributor;
    }
    PixelResult {
        color: c,
        final_t: t,
        n_contrib: last,
        ambiguous,
        stopped,
    }
}

/// Full reference render.
#[derive(Clone, Debug)]
pub struct ReferenceOutput {
    pub width: u32,
    pub height: u32,
    /// Interleaved RGB including `T_final * bg`.
    pub rgb: Vec<f64>,
    pub final_t: Vec<f64>,
    pub n_contrib: Vec<u32>,
    /// Pixels whose value may legitimately differ between f32 and f64 evaluation.
    pub ambiguous: Vec<bool>,
}

pub fn render_reference(splats: &Splats, cam: &Camera, opts: &RenderOptions) -> ReferenceOutput {
    let projected = project_all(splats, cam, opts);
    let lists = tile_lists(&projected, cam);
    let (w, h) = (cam.width, cam.height);
    let gw = w.div_ceil(16);
    let npix = (w * h) as usize;
    let mut out = ReferenceOutput {
        width: w,
        height: h,
        rgb: vec![0.0; npix * 3],
        final_t: vec![1.0; npix],
        n_contrib: vec![0; npix],
        ambiguous: vec![false; npix],
    };

    // An uncertain rectangle edge may include or exclude the tile row/column on
    // either side of it: flag those two strips.
    let flag_tiles = |x0: u32, y0: u32, x1: u32, y1: u32, amb: &mut Vec<bool>| {
        for y in (y0 * 16)..(y1 * 16).min(h) {
            for x in (x0 * 16)..(x1 * 16).min(w) {
                amb[(y * w + x) as usize] = true;
            }
        }
    };
    for p in projected.iter() {
        let [ax0, ay0, ax1, ay1] = p.rect_ambiguous;
        let (x0, y0) = (
            p.rect_min[0].saturating_sub(1),
            p.rect_min[1].saturating_sub(1),
        );
        let (x1, y1) = (p.rect_max[0] + 1, p.rect_max[1] + 1);
        if ax0 {
            flag_tiles(x0, y0, p.rect_min[0] + 1, y1, &mut out.ambiguous);
        }
        if ax1 {
            flag_tiles(
                p.rect_max[0].saturating_sub(1),
                y0,
                x1,
                y1,
                &mut out.ambiguous,
            );
        }
        if ay0 {
            flag_tiles(x0, y0, x1, p.rect_min[1] + 1, &mut out.ambiguous);
        }
        if ay1 {
            flag_tiles(
                x0,
                p.rect_max[1].saturating_sub(1),
                x1,
                y1,
                &mut out.ambiguous,
            );
        }
    }
    // Neighbours in depth order whose f32 depths are within 2 ulp may be swapped on
    // the GPU; that matters only where both are in the same tile list.
    for k in 1..projected.len() {
        let (a, b) = (&projected[k - 1], &projected[k]);
        let ulps = (b.depth as f32)
            .to_bits()
            .abs_diff((a.depth as f32).to_bits());
        if ulps <= 2 {
            flag_tiles(
                a.rect_min[0].max(b.rect_min[0]),
                a.rect_min[1].max(b.rect_min[1]),
                a.rect_max[0].min(b.rect_max[0]),
                a.rect_max[1].min(b.rect_max[1]),
                &mut out.ambiguous,
            );
        }
    }

    for y in 0..h {
        for x in 0..w {
            let list = &lists[((y / 16) * gw + x / 16) as usize];
            let res = composite_pixel(&projected, list, x, y, |_| {});
            let pid = (y * w + x) as usize;
            for ch in 0..3 {
                out.rgb[pid * 3 + ch] = res.color[ch] + res.final_t * opts.background[ch] as f64;
            }
            out.final_t[pid] = res.final_t;
            out.n_contrib[pid] = res.n_contrib;
            out.ambiguous[pid] |= res.ambiguous;
        }
    }
    out
}

/// CPU f64 removal costs for one camera: the paper's closed form (eqs. 9-10, with the
/// background, D-PK) and, optionally, brute force (drop splat k, re-composite the
/// pixel with exactly the same rules, take the exact ΔSE).
#[derive(Clone, Debug)]
pub struct ReferenceRemoval {
    pub width: u32,
    pub height: u32,
    /// Render c(x) including the background.
    pub rgb: Vec<f64>,
    /// Per splat (original index): Σ over pixels with weight != 0 of
    /// weight · Σ_ch ΔSE from the closed form.
    pub delta_se_closed: Vec<f64>,
    /// Same from brute force (only if requested).
    pub delta_se_brute: Option<Vec<f64>>,
    /// Per splat: Σ_x weight · T α.
    pub importance_sum: Vec<f64>,
    /// Pixels whose compositing stopped at `test_T < 1e-4` (D-ETERM).
    pub stopped: Vec<bool>,
    /// Pixels flagged as f32/f64 near-ties by the reference renderer.
    pub ambiguous: Vec<bool>,
}

/// Closed-form (and optionally brute-force) ΔSE and importance sums over the pixels of
/// one camera. `target`: c_t(x) as interleaved RGB (None: c_t = c). `weights`: per-pixel
/// weight (None: 1).
pub fn reference_removal(
    splats: &Splats,
    cam: &Camera,
    opts: &RenderOptions,
    target: Option<&[f64]>,
    weights: Option<&[f64]>,
    brute_force: bool,
) -> ReferenceRemoval {
    let base = render_reference(splats, cam, opts);
    let projected = project_all(splats, cam, opts);
    let lists = tile_lists(&projected, cam);
    let (w, h) = (cam.width, cam.height);
    let gw = w.div_ceil(16);
    let npix = (w as usize) * (h as usize);
    let n = splats.len();
    let bg = opts.background.map(|v| v as f64);
    let mut out = ReferenceRemoval {
        width: w,
        height: h,
        rgb: base.rgb.clone(),
        delta_se_closed: vec![0.0; n],
        delta_se_brute: brute_force.then(|| vec![0.0; n]),
        importance_sum: vec![0.0; n],
        stopped: vec![false; npix],
        ambiguous: base.ambiguous.clone(),
    };
    for y in 0..h {
        for x in 0..w {
            let pid = (y * w + x) as usize;
            let wt = weights.map_or(1.0, |v| v[pid]);
            let list = &lists[((y / 16) * gw + x / 16) as usize];
            let mut contribs = Vec::new();
            let res = composite_pixel(&projected, list, x, y, |c| contribs.push(c));
            out.stopped[pid] = res.stopped;
            if wt == 0.0 {
                continue;
            }
            let c: [f64; 3] = std::array::from_fn(|ch| res.color[ch] + res.final_t * bg[ch]);
            let ct: [f64; 3] = match target {
                Some(t) => std::array::from_fn(|ch| t[pid * 3 + ch]),
                None => c,
            };
            let mut p_i = [0.0f64; 3];
            for cb in &contribs {
                let ps = &projected[cb.projected_index];
                let a = cb.alpha;
                let mut dse = 0.0;
                for ch in 0..3 {
                    let p_next = p_i[ch] + ps.color[ch] * a * cb.t_before;
                    // Eq. 9 (middle line) with P_K replaced by c (background included).
                    let pd = p_i[ch] - p_next / (1.0 - a) + a / (1.0 - a) * c[ch];
                    dse += pd * pd + 2.0 * pd * (c[ch] - ct[ch]);
                    p_i[ch] = p_next;
                }
                out.delta_se_closed[ps.index] += wt * dse;
                out.importance_sum[ps.index] += wt * cb.t_before * a;
                if let Some(bf) = out.delta_se_brute.as_mut() {
                    let without: Vec<usize> = list
                        .iter()
                        .copied()
                        .filter(|&k| k != cb.projected_index)
                        .collect();
                    let r = composite_pixel(&projected, &without, x, y, |_| {});
                    let mut exact = 0.0;
                    for ch in 0..3 {
                        let c_new = r.color[ch] + r.final_t * bg[ch];
                        exact += (c_new - ct[ch]).powi(2) - (c[ch] - ct[ch]).powi(2);
                    }
                    bf[ps.index] += wt * exact;
                }
            }
        }
    }
    out
}
