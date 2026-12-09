//! Model frame vs camera frame (D-FRAME, project choice, not in the paper).
//!
//! Some trainers export the model rotated relative to the COLMAP cameras it was trained
//! on (e.g. Spirula Studio `--export-y-up`: model = (−x, −z, −y) of the COLMAP frame).
//! `--frame` rotates the cameras into the model frame; the frame check compares the
//! model's splat centres with COLMAP's points3D under all 24 proper axis rotations and
//! warns when another rotation fits much better.
//!
//! Convention: M maps COLMAP world coordinates to model coordinates, q = M·p. A
//! world-to-camera rotation R becomes R·Mᵀ (translation unchanged), so a model point
//! q = M·p projects exactly as p did with the original camera.

use anyhow::{bail, ensure, Result};
use potr_render::{Camera, Splats};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

use crate::dataset::{is_blender, View};

/// 3x3 matrix, row-major.
pub type Mat3 = [[f64; 3]; 3];

pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Warn (and let `auto` switch) when the best rotation's IoU is at least this many
/// times the current one's...
pub const WARN_RATIO: f64 = 1.5;
/// ...and at least this. Correctly aligned scenes score as low as 0.19 (Train), so
/// the ratio does the real separation; this floor only rejects noise.
pub const WARN_MIN_IOU: f64 = 0.1;
/// Below this IoU for every rotation, model and points3D barely overlap.
pub const NO_OVERLAP_IOU: f64 = 0.05;
/// Voxel size as a fraction of the robust points3D bounding diagonal.
pub const VOXEL_FRACTION: f64 = 0.01;
/// Model centres used by the fit at most (fixed-stride subsampling above).
pub const MAX_MODEL_POINTS: usize = 1_000_000;

/// cfg_args key (`Namespace(..., potr_frame='-x,-z,-y')`) in which `potr` records the
/// `--frame` a derived model (prune / compact / encode output) was made with; read back
/// as the default `--frame` of that model.
pub const CFG_ARGS_KEY: &str = "potr_frame";

/// The frame recorded in a model's cfg_args ([`CFG_ARGS_KEY`]), if any.
pub fn from_cfg_args(cfg: Option<&crate::CfgArgs>) -> Result<Option<FrameSpec>> {
    match cfg.and_then(|c| c.raw.get(CFG_ARGS_KEY)) {
        Some(v) => Ok(Some(v.parse().map_err(|e| {
            anyhow::anyhow!("cfg_args {CFG_ARGS_KEY}={v}: {e}")
        })?)),
        None => Ok(None),
    }
}

/// `--frame`: how the model's axes relate to the COLMAP cameras' world axes.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum FrameSpec {
    /// Use the cameras unchanged (default; bitwise identical to no flag).
    #[default]
    Identity,
    /// Fit the rotation with the frame check and apply the best one.
    Auto,
    /// A proper signed axis permutation M (model = M · colmap), never the identity.
    Axes(Mat3),
}

impl std::str::FromStr for FrameSpec {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let t = s.trim().to_ascii_lowercase();
        match t.as_str() {
            "identity" => return Ok(Self::Identity),
            "auto" => return Ok(Self::Auto),
            _ => {}
        }
        let m = parse_axes(&t)?;
        Ok(if m == IDENTITY { Self::Identity } else { Self::Axes(m) })
    }
}

impl std::fmt::Display for FrameSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Identity => write!(f, "identity"),
            Self::Auto => write!(f, "auto"),
            Self::Axes(m) => write!(f, "{}", spec_name(m)),
        }
    }
}

/// Parse "a,b,c": model axis i equals the signed COLMAP axis named by the i-th entry
/// (`-x,-z,-y` → model = (−colmap_x, −colmap_z, −colmap_y)). Each of x, y, z exactly
/// once; reflections are rejected.
pub fn parse_axes(s: &str) -> Result<Mat3> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    ensure!(
        parts.len() == 3,
        "'{s}': expected identity, auto or three comma-separated signed axes \
         such as -x,-z,-y"
    );
    let mut m = [[0.0; 3]; 3];
    let mut used = [false; 3];
    for (i, p) in parts.iter().enumerate() {
        let p = p.to_ascii_lowercase();
        let (sign, axis) = match p.strip_prefix('-') {
            Some(a) => (-1.0, a),
            None => (1.0, p.strip_prefix('+').unwrap_or(&p)),
        };
        let a = match axis {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => bail!("'{s}': '{p}' is not a signed axis (x, -x, y, -y, z, -z)"),
        };
        ensure!(!used[a], "'{s}': axis {axis} is used more than once");
        used[a] = true;
        m[i][a] = sign;
    }
    ensure!(
        det(&m) > 0.0,
        "'{s}' is a reflection (determinant −1): a mirrored model cannot be \
         matched by moving the cameras, only by mirroring the model itself; flip the sign \
         of one axis if the reflection was not intended"
    );
    Ok(m)
}

/// Inverse of [`parse_axes`] for a signed axis permutation ("x,y,z" for the identity).
pub fn spec_string(m: &Mat3) -> String {
    m.iter()
        .map(|row| {
            let a = (0..3).find(|&j| row[j] != 0.0).unwrap_or(0);
            format!("{}{}", if row[a] < 0.0 { "-" } else { "" }, ["x", "y", "z"][a])
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn det(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn mul_vec(m: &Mat3, p: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2],
    ]
}

/// The 24 proper signed axis permutations (det +1), identity first.
pub fn proper_rotations() -> Vec<Mat3> {
    const PERMS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let mut out = Vec::with_capacity(24);
    for perm in PERMS {
        for signs in 0..8u32 {
            let mut m = [[0.0; 3]; 3];
            for i in 0..3 {
                m[i][perm[i]] = if signs >> i & 1 == 1 { -1.0 } else { 1.0 };
            }
            if det(&m) > 0.0 {
                out.push(m);
            }
        }
    }
    debug_assert_eq!(out.len(), 24);
    debug_assert_eq!(out[0], IDENTITY);
    out
}

/// The camera seeing model space: rotation' = rotation · Mᵀ, translation unchanged.
pub fn transform_camera(c: &Camera, m: &Mat3) -> Camera {
    let r = &c.rotation;
    let mut rot = [[0.0; 3]; 3];
    for (i, row) in rot.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            // (R Mᵀ)_ij = Σ_k R_ik M_jk
            *v = r[i][0] * m[j][0] + r[i][1] * m[j][1] + r[i][2] * m[j][2];
        }
    }
    Camera {
        rotation: rot,
        ..c.clone()
    }
}

/// Splat centres used by the fit: opacity sigmoid > 0.5 (logit > 0), every k-th one
/// (fixed stride) if more than [`MAX_MODEL_POINTS`].
pub fn model_points(splats: &Splats) -> Vec<[f32; 3]> {
    let opaque: Vec<[f32; 3]> = splats
        .means
        .iter()
        .zip(&splats.opacity_logits)
        .filter(|(_, &o)| o > 0.0)
        .map(|(m, _)| *m)
        .collect();
    let stride = opaque.len().div_ceil(MAX_MODEL_POINTS).max(1);
    if stride == 1 {
        opaque
    } else {
        opaque.into_iter().step_by(stride).collect()
    }
}

/// Voxel size: [`VOXEL_FRACTION`] of the diagonal of the per-axis 1st–99th percentile
/// box of `pts`. None if degenerate.
pub fn voxel_size(pts: &[[f64; 3]]) -> Option<f64> {
    if pts.len() < 2 {
        return None;
    }
    let mut d2 = 0.0;
    for a in 0..3 {
        let mut v: Vec<f64> = pts.iter().map(|p| p[a]).filter(|x| x.is_finite()).collect();
        if v.len() < 2 {
            return None;
        }
        let n = v.len();
        let lo = ((n - 1) as f64 * 0.01).round() as usize;
        let hi = ((n - 1) as f64 * 0.99).round() as usize;
        let (_, &mut l, _) = v.select_nth_unstable_by(lo, f64::total_cmp);
        let (_, &mut h, _) = v.select_nth_unstable_by(hi, f64::total_cmp);
        d2 += (h - l) * (h - l);
    }
    let s = VOXEL_FRACTION * d2.sqrt();
    (s.is_finite() && s > 0.0).then_some(s)
}

const KEY_BITS: u32 = 21;
const KEY_OFF: i64 = 1 << (KEY_BITS - 1);

/// Packed voxel key; None for non-finite points or points more than 2^20 voxels from
/// the origin (far outliers).
fn voxel_key(p: [f64; 3], inv: f64) -> Option<u64> {
    let mut k = 0u64;
    for x in p {
        let v = (x * inv).floor();
        if !(v >= -(KEY_OFF as f64) && v < KEY_OFF as f64) {
            return None;
        }
        k = (k << KEY_BITS) | (v as i64 + KEY_OFF) as u64;
    }
    Some(k)
}

/// Sorted, deduplicated voxel keys.
fn voxel_set(pts: impl ParallelIterator<Item = [f64; 3]>, inv: f64) -> Vec<u64> {
    let mut keys: Vec<u64> = pts.filter_map(|p| voxel_key(p, inv)).collect();
    keys.par_sort_unstable();
    keys.dedup();
    keys
}

fn intersection(a: &[u64], b: &[u64]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

/// Voxel IoU of the model centres with M·points3D for every [`proper_rotations`]
/// candidate (same order). None if the points are degenerate.
pub fn fit_rotations(model: &[[f32; 3]], points3d: &[[f64; 3]]) -> Option<Vec<(Mat3, f64)>> {
    let vs = voxel_size(points3d)?;
    let inv = 1.0 / vs;
    let a = voxel_set(
        model.par_iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]),
        inv,
    );
    if a.is_empty() {
        return None;
    }
    Some(
        proper_rotations()
            .into_par_iter()
            .map(|m| {
                let b = voxel_set(points3d.par_iter().map(|p| mul_vec(&m, p)), inv);
                let i = intersection(&a, &b);
                let u = a.len() + b.len() - i;
                (m, if u == 0 { 0.0 } else { i as f64 / u as f64 })
            })
            .collect(),
    )
}

/// Result of [`check`]: IoU of the frame in use and of the best rotation.
#[derive(Clone, Debug)]
pub struct FrameCheck {
    pub current: Mat3,
    pub current_iou: f64,
    pub best: Mat3,
    pub best_iou: f64,
    /// Should the user be warned that model and cameras are in different frames?
    pub mismatch: bool,
    /// Every rotation below [`NO_OVERLAP_IOU`].
    pub no_overlap: bool,
}

/// Compare the frame in use (`current`) with the best of the 24 rotations.
pub fn check(model: &[[f32; 3]], points3d: &[[f64; 3]], current: &Mat3) -> Option<FrameCheck> {
    let all = fit_rotations(model, points3d)?;
    // Highest IoU; ties keep the earlier candidate (identity first).
    let (best, best_iou) = all
        .iter()
        .fold(None::<(Mat3, f64)>, |acc, &(m, v)| match acc {
            Some((_, bv)) if bv >= v => acc,
            _ => Some((m, v)),
        })?;
    let current_iou = all.iter().find(|(m, _)| m == current).map_or(0.0, |x| x.1);
    Some(FrameCheck {
        current: *current,
        current_iou,
        best,
        best_iou,
        mismatch: best != *current
            && best_iou >= WARN_RATIO * current_iou
            && best_iou >= WARN_MIN_IOU,
        no_overlap: all.iter().all(|x| x.1 < NO_OVERLAP_IOU),
    })
}

/// The COLMAP points3D of a camera source (dataset root / sparse dir), if any. Read
/// errors are logged and treated as "no points" so the check can never fail a command.
fn load_points(source: Option<&Path>) -> Option<Vec<[f64; 3]>> {
    let src = source?;
    if !src.is_dir() || is_blender(src) {
        log::debug!("frame check skipped: {} is not a COLMAP model", src.display());
        return None;
    }
    match crate::colmap::read_sparse_points(src) {
        Ok(Some((p, pts))) => {
            log::debug!("frame check: {} points from {}", pts.len(), p.display());
            Some(pts)
        }
        Ok(None) => {
            log::debug!("frame check skipped: no points3D under {}", src.display());
            None
        }
        Err(e) => {
            log::warn!("frame check skipped: cannot read points3D under {}: {e:#}", src.display());
            None
        }
    }
}

/// Resolve `--frame` for `splats` and the cameras of `source` (a COLMAP dataset root or
/// sparse dir; anything else has no points3D). Runs the frame check when `check` (or
/// for `auto`) and logs it. Returns the rotation to apply, None for the identity.
pub fn resolve(
    spec: &FrameSpec,
    splats: &Splats,
    source: Option<&Path>,
    check_frame: bool,
) -> Result<Option<Mat3>> {
    if !check_frame && *spec != FrameSpec::Auto {
        return Ok(match spec {
            FrameSpec::Axes(m) => Some(*m),
            _ => None,
        });
    }
    let t_read = Instant::now();
    let points = load_points(source);
    let read_secs = t_read.elapsed().as_secs_f64();
    if *spec == FrameSpec::Auto && points.is_none() {
        bail!(
            "--frame auto needs a COLMAP sparse model with points3D.bin / points3D.txt \
             (cameras.json and NeRF-Synthetic datasets have none); pass the axes \
             explicitly, e.g. --frame -x,-z,-y"
        );
    }
    let current = match spec {
        FrameSpec::Axes(m) => *m,
        _ => IDENTITY,
    };
    let Some(points) = points else {
        return Ok((current != IDENTITY).then_some(current));
    };
    let t = Instant::now();
    let model = model_points(splats);
    let c = check(&model, &points, &current);
    let secs = t.elapsed().as_secs_f64();
    let Some(c) = c else {
        if *spec == FrameSpec::Auto {
            bail!("--frame auto: the model or points3D is empty or degenerate");
        }
        log::debug!("frame check skipped: degenerate model or points3D");
        return Ok((current != IDENTITY).then_some(current));
    };
    log::info!(
        "frame check ({} model centres, {} points3D; read {read_secs:.2} s, fit {secs:.2} s): IoU {:.3} for the frame in \
         use ({}), best {:.3} for --frame {}",
        model.len(),
        points.len(),
        c.current_iou,
        spec_name(&c.current),
        c.best_iou,
        spec_name(&c.best)
    );
    if c.no_overlap {
        log::warn!(
            "the model and the COLMAP points3D barely overlap under every axis rotation \
             (best voxel IoU {:.3}): they may differ by a scale or offset, which potr \
             cannot correct (--frame only corrects axis rotations); check that the model \
             was trained on these cameras",
            c.best_iou
        );
    }
    if *spec == FrameSpec::Auto {
        ensure!(
            !c.no_overlap,
            "--frame auto: the model and the COLMAP points3D barely overlap under every axis \
             rotation (best voxel IoU {:.3} < {NO_OVERLAP_IOU}), so no rotation can be \
             chosen; they may differ by a scale or offset, which --frame cannot correct",
            c.best_iou
        );
        if c.mismatch {
            log::info!(
                "--frame auto: chose {} (IoU {:.3} vs identity {:.3})",
                spec_name(&c.best),
                c.best_iou,
                c.current_iou
            );
            return Ok(Some(c.best));
        }
        log::info!(
            "--frame auto: kept identity (IoU {:.3}); the best other rotation, {} (IoU \
             {:.3}), does not reach {WARN_RATIO}x identity and {WARN_MIN_IOU}",
            c.current_iou,
            spec_name(&c.best),
            c.best_iou
        );
        return Ok(None);
    }
    if c.mismatch && !c.no_overlap {
        log::warn!(
            "!!! the model and the cameras appear to be in different frames: the model's \
             splat centres match the COLMAP points3D far better rotated by --frame {} \
             (voxel IoU {:.3}) than in the frame in use, {} (IoU {:.3}). The cameras then \
             see only part of the model, metrics are wrong and pruning would delete \
             everything the cameras cannot see. Pass --frame {} (or --frame auto).",
            spec_name(&c.best),
            c.best_iou,
            spec_name(&c.current),
            c.current_iou,
            spec_name(&c.best)
        );
    }
    Ok((current != IDENTITY).then_some(current))
}

fn spec_name(m: &Mat3) -> String {
    if *m == IDENTITY {
        "identity".into()
    } else {
        spec_string(m)
    }
}

/// Apply a resolved frame to views (no-op for None, so identity leaves the cameras
/// bitwise unchanged).
pub fn apply<'a>(m: Option<&Mat3>, views: impl IntoIterator<Item = &'a mut View>) {
    let Some(m) = m else { return };
    let mut n = 0;
    for v in views {
        v.camera = transform_camera(&v.camera, m);
        n += 1;
    }
    log::info!(
        "frame {}: rotated {n} cameras into the model frame (R' = R·Mᵀ, t unchanged; D-FRAME)",
        spec_string(m)
    );
}

/// [`resolve`] then [`apply`].
pub fn resolve_and_apply<'a>(
    spec: &FrameSpec,
    splats: &Splats,
    source: Option<&Path>,
    check_frame: bool,
    views: impl IntoIterator<Item = &'a mut View>,
) -> Result<Option<Mat3>> {
    let m = resolve(spec, splats, source, check_frame)?;
    apply(m.as_ref(), views);
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// splitmix64: deterministic test randomness. `rand` is a dev-dependency, but on the
    /// self-contained gnullvm toolchain (D-TOOLCHAIN) linking it fails: its getrandom
    /// needs bcrypt / advapi32 import libraries the toolchain does not ship.
    struct Rng(u64);
    impl Rng {
        fn gen_range(&mut self, r: std::ops::Range<f64>) -> f64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            r.start + (r.end - r.start) * ((z >> 11) as f64 / (1u64 << 53) as f64)
        }
    }

    #[test]
    fn parse_valid() {
        assert_eq!("identity".parse::<FrameSpec>().unwrap(), FrameSpec::Identity);
        assert_eq!("AUTO".parse::<FrameSpec>().unwrap(), FrameSpec::Auto);
        assert_eq!("x,y,z".parse::<FrameSpec>().unwrap(), FrameSpec::Identity);
        let m = parse_axes("-x,-z,-y").unwrap();
        assert_eq!(m, [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]]);
        assert_eq!(spec_string(&m), "-x,-z,-y");
        assert_eq!(parse_axes("+y, -x, z").unwrap(), [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        for m in proper_rotations() {
            assert_eq!(parse_axes(&spec_string(&m)).unwrap(), m);
        }
    }

    #[test]
    fn parse_invalid() {
        for s in ["x,x,z", "x,-x,y", "x,y", "x,y,z,x", "a,b,c", "", "x,y,w"] {
            assert!(s.parse::<FrameSpec>().is_err(), "{s} accepted");
        }
        let e = "-x,y,z".parse::<FrameSpec>().unwrap_err().to_string();
        assert!(e.contains("reflection"), "{e}");
        assert!(parse_axes("y,x,z").is_err());
    }

    #[test]
    fn cfg_args_frame() {
        let c = crate::parse_cfg_args("Namespace(images='images_4', potr_frame='-x,-z,-y', resolution=1)")
            .unwrap();
        assert_eq!(
            from_cfg_args(Some(&c)).unwrap(),
            Some(FrameSpec::Axes(parse_axes("-x,-z,-y").unwrap()))
        );
        let c = crate::parse_cfg_args("Namespace(images='images_4')").unwrap();
        assert_eq!(from_cfg_args(Some(&c)).unwrap(), None);
        assert_eq!(from_cfg_args(None).unwrap(), None);
        let c = crate::parse_cfg_args("Namespace(potr_frame='-x,y,z')").unwrap();
        assert!(from_cfg_args(Some(&c)).is_err());
        assert_eq!(FrameSpec::Axes(parse_axes("y,z,x").unwrap()).to_string(), "y,z,x");
    }

    #[test]
    fn rotations() {
        let r = proper_rotations();
        assert_eq!(r.len(), 24);
        for (i, a) in r.iter().enumerate() {
            assert!((det(a) - 1.0).abs() < 1e-12);
            assert!(!r[..i].contains(a));
        }
    }

    fn project(c: &Camera, p: [f64; 3]) -> [f64; 3] {
        let mut x = mul_vec(&c.rotation, &p);
        for i in 0..3 {
            x[i] += c.translation[i];
        }
        x
    }

    #[test]
    fn transform_matches_rotated_world() {
        let rot = crate::colmap::qvec_to_rotmat({
            let q = [0.9f64, 0.2, -0.3, 0.25];
            let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
            [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
        });
        let cam = Camera {
            name: "c".into(),
            width: 100,
            height: 80,
            fx: 90.0,
            fy: 90.0,
            cx: 50.0,
            cy: 40.0,
            rotation: rot,
            translation: [0.3, -1.2, 2.5],
        };
        let mut rng = Rng(3);
        for m in proper_rotations() {
            let c2 = transform_camera(&cam, &m);
            assert_eq!(c2.translation, cam.translation);
            for _ in 0..10 {
                let p = [rng.gen_range(-5.0..5.0), rng.gen_range(-5.0..5.0), rng.gen_range(-5.0..5.0)];
                let a = project(&cam, p);
                let b = project(&c2, mul_vec(&m, &p));
                for i in 0..3 {
                    assert!((a[i] - b[i]).abs() < 1e-12);
                }
            }
            // Camera centre C = -Rᵀ t maps to M·C.
            let centre = |c: &Camera| {
                let (r, t) = (&c.rotation, &c.translation);
                [0, 1, 2].map(|j| -(r[0][j] * t[0] + r[1][j] * t[1] + r[2][j] * t[2]))
            };
            let (c0, c1) = (centre(&cam), centre(&c2));
            let mc0 = mul_vec(&m, &c0);
            for i in 0..3 {
                assert!((c1[i] - mc0[i]).abs() < 1e-12);
            }
        }
    }

    /// Anisotropic, asymmetric point set away from the origin (a box with distinct
    /// extents plus an off-centre blob), so no non-trivial rotation maps it onto itself.
    fn cloud(n: usize, seed: u64) -> Vec<[f64; 3]> {
        let mut rng = Rng(seed);
        (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    [
                        3.0 + rng.gen_range(-0.5..0.5),
                        1.0 + rng.gen_range(-0.3..0.3),
                        0.5 + rng.gen_range(-0.2..0.2),
                    ]
                } else {
                    [rng.gen_range(0.5..8.0), rng.gen_range(0.2..3.0), rng.gen_range(0.1..1.0)]
                }
            })
            .collect()
    }

    #[test]
    fn fit_recovers_rotation() {
        let pts = cloud(60_000, 1);
        let sample = cloud(80_000, 2);
        // y,z,x is not its own transpose, so a transposed M would fail; then all 24.
        let mut truths = vec![parse_axes("y,z,x").unwrap()];
        truths.extend(proper_rotations().into_iter().skip(1));
        for truth in truths {
            assert_ne!(truth, IDENTITY);
            // The model: a different sample of the same scene, in the rotated frame.
            let model: Vec<[f32; 3]> = sample
                .iter()
                .map(|p| mul_vec(&truth, p).map(|v| v as f32))
                .collect();
            let c = check(&model, &pts, &IDENTITY).unwrap();
            assert_eq!(c.best, truth, "{}", spec_string(&truth));
            assert!(c.mismatch, "{} {c:?}", spec_string(&truth));
            assert!(c.best_iou > 0.3 && c.best_iou > 3.0 * c.current_iou, "{c:?}");
            // With the right frame in use there is nothing to report.
            let c = check(&model, &pts, &truth).unwrap();
            assert!(!c.mismatch && c.current_iou == c.best_iou);
        }
    }

    #[test]
    fn identity_best_on_unrotated() {
        let pts = cloud(60_000, 4);
        let model: Vec<[f32; 3]> = cloud(80_000, 5).iter().map(|p| p.map(|v| v as f32)).collect();
        let c = check(&model, &pts, &IDENTITY).unwrap();
        assert_eq!(c.best, IDENTITY);
        assert!(!c.mismatch && !c.no_overlap);
    }

    #[test]
    fn points3d_bin_roundtrip() {
        let mut b = Vec::new();
        b.extend_from_slice(&2u64.to_le_bytes());
        for (id, xyz, track) in [(7u64, [1.0f64, 2.0, 3.0], 2u64), (9, [-4.0, 5.5, 0.25], 0)] {
            b.extend_from_slice(&id.to_le_bytes());
            for v in xyz {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&[10, 20, 30]);
            b.extend_from_slice(&0.5f64.to_le_bytes());
            b.extend_from_slice(&track.to_le_bytes());
            for k in 0..track as u32 {
                b.extend_from_slice(&k.to_le_bytes());
                b.extend_from_slice(&(k + 100).to_le_bytes());
            }
        }
        let p = crate::colmap::parse_points3d_bin(&b).unwrap();
        assert_eq!(p, vec![[1.0, 2.0, 3.0], [-4.0, 5.5, 0.25]]);
        assert!(crate::colmap::parse_points3d_bin(&b[..b.len() - 1]).is_err());
    }
}
