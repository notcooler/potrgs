//! Spherical-harmonics energy compaction (POTR Sec. IV-D, eqs. 16–21; decisions D-W,
//! D-WPOW, D-VIS, D-YCOCG, D-PAR, D-2PASS, D-CPU, D-DCINV, D-RIDGE in `docs/decisions.md`).
//!
//! Per splat and per channel of the working colour model:
//!
//! L' = argmin_x ‖R(Y x − C)‖² + ‖Γ x‖²  =  (YᵀR²Y + ΓᵀΓ)⁻¹ YᵀR²C
//!
//! * Y: N_vis × M SH basis values (INRIA order and constants) at d = normalize(µ − eye_s)
//!   for the training cameras s with I_k(s) > 0 (D-DIR, D-VIS).
//! * C = Y L: the current (pre-offset, unclamped) colours, so YᵀR²C = (YᵀR²Y) L and only
//!   the Gram matrix G = YᵀR²Y is needed.
//! * R = diag(r_s), r_s = (I_k(s) / norm)^p: eqs. 20–21 multiply the rows by I_k(s)
//!   (p = 1, normal equations carry I²); the normalisation (D-W) and the power (D-WPOW)
//!   are knobs.
//! * Γ = √λ_c diag(0, 1, …, 1): λ_Y = λ, λ_Co = λ_Cg = chroma_factor·λ (RGB: all λ).
//! * Parallel columns (D-PAR): column i ≥ 1 is dropped (L'_i = 0) if
//!   |cos(Y_i, Y_j)| > α for an earlier kept column j (DC included), measured on RY and
//!   shared by the three channels; (near-)zero columns are dropped too.
//! * Two passes (D-2PASS): AC coefficients of pass 1 that quantize to zero
//!   (|x| < 0.5/SF_SH) are fixed to 0 and the rest is re-solved (same λ) per channel.
//!
//! Splats seen by no training camera keep their DC and lose their AC (D-VIS, D-DCINV).
//! All arithmetic is f64; the systems (≤ 16×16) are solved by Cholesky (D-CPU, D-RIDGE).

use anyhow::{ensure, Result};
use rayon::prelude::*;
use std::time::Instant;

use crate::color::{rgb_to, ColorModel};
use crate::quant::{quantizes_to_zero, sf_sh_from_q};
use potr_render::sh::sh_basis;
use potr_render::{num_sh_coeffs, SparseImportance, Splats};

/// How the per-camera importances I_k(s) of one splat are normalised before they
/// multiply the rows (D-W).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightNorm {
    /// Raw I_k(s) (fraction of the image's pixels): eqs. 20–21 literally.
    None,
    /// I_k(s) · P_s, i.e. Σ_x T α in pixel units (not divided by the pixel count).
    Pixels,
    /// I_k(s) / max_s I_k(s) (per splat).
    Max,
    /// I_k(s) / Σ_s I_k(s) (per splat).
    Sum,
    /// I_k(s) / mean_s I_k(s) over the cameras that see the splat.
    Mean,
}

impl std::str::FromStr for WeightNorm {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "none" => Self::None,
            "pixels" => Self::Pixels,
            "max" => Self::Max,
            "sum" => Self::Sum,
            "mean" => Self::Mean,
            _ => anyhow::bail!("unknown weight normalisation '{s}' (none|pixels|max|sum|mean)"),
        })
    }
}

impl std::fmt::Display for WeightNorm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::Pixels => "pixels",
            Self::Max => "max",
            Self::Sum => "sum",
            Self::Mean => "mean",
        })
    }
}

/// Readings of the parallel-column test (D-PAR; default `UnweightedNoDc`). Column i ≥ 1
/// is dropped if |cos(col_i, col_j)| > α for some column j < i of the compared set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ParallelMode {
    /// Weighted columns (RY), compared with the kept earlier columns, DC included
    /// (the milestone-4 first reading).
    Default,
    /// As `Default`, DC excluded from the comparison.
    NoDc,
    /// Unweighted columns (pure geometry), DC included.
    Unweighted,
    /// Unweighted columns, DC excluded (default, D-PAR).
    #[default]
    UnweightedNoDc,
    /// Compared with all earlier columns, removed ones included.
    AllPreceding,
    /// Only columns of the same SH band (degree) are compared (DC never).
    PerBand,
    /// Correlation of the weighted, centred columns (DC never compared).
    Centred,
    /// Pass 1 solves without the test; the removal is applied with the pass-2 zeros.
    Pass2Only,
}

/// Flags of a [`ParallelMode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelTest {
    pub weighted: bool,
    pub include_dc: bool,
    pub all_preceding: bool,
    pub per_band: bool,
    pub centred: bool,
    pub pass2_only: bool,
}

impl ParallelMode {
    pub const ALL: [ParallelMode; 8] = [
        Self::Default,
        Self::NoDc,
        Self::Unweighted,
        Self::UnweightedNoDc,
        Self::AllPreceding,
        Self::PerBand,
        Self::Centred,
        Self::Pass2Only,
    ];

    pub fn test(self) -> ParallelTest {
        let d = ParallelTest {
            weighted: true,
            include_dc: true,
            all_preceding: false,
            per_band: false,
            centred: false,
            pass2_only: false,
        };
        match self {
            Self::Default => d,
            Self::NoDc => ParallelTest { include_dc: false, ..d },
            Self::Unweighted => ParallelTest { weighted: false, ..d },
            Self::UnweightedNoDc => ParallelTest { weighted: false, include_dc: false, ..d },
            Self::AllPreceding => ParallelTest { all_preceding: true, ..d },
            Self::PerBand => ParallelTest { per_band: true, ..d },
            Self::Centred => ParallelTest { centred: true, include_dc: false, ..d },
            Self::Pass2Only => ParallelTest { pass2_only: true, ..d },
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::NoDc => "nodc",
            Self::Unweighted => "unweighted",
            Self::UnweightedNoDc => "unweighted-nodc",
            Self::AllPreceding => "all",
            Self::PerBand => "band",
            Self::Centred => "centred",
            Self::Pass2Only => "pass2only",
        }
    }
}

impl std::str::FromStr for ParallelMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|m| m.name() == s.to_ascii_lowercase())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown parallel mode '{s}' ({})",
                    Self::ALL.map(|m| m.name()).join("|")
                )
            })
    }
}

impl std::fmt::Display for ParallelMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// What to do with the SH coefficients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CompactMode {
    /// Energy compaction (eqs. 17–21).
    #[default]
    Ridge,
    /// Fig. 9 baseline "DC only (λ = +∞)": AC := 0, DC re-solved (weighted least squares).
    DcOnly,
    /// Fig. 9 baseline "DC only (naive)": AC := 0, DC unchanged.
    DcOnlyNaive,
    /// "No energy compaction": coefficients unchanged (only converted to `color`).
    Identity,
}

/// SH energy compaction hyperparameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompactConfig {
    pub mode: CompactMode,
    /// λ (= λ_Y). `f64::INFINITY` behaves like `CompactMode::DcOnly`.
    pub lambda: f64,
    /// Parallel-column threshold α on |cos| (D-PAR). α ≥ 1 disables the removal.
    pub alpha: f64,
    /// λ_Co = λ_Cg = chroma_factor · λ in YCoCg (paper: 3). Unused for RGB.
    pub chroma_factor: f64,
    pub weight_norm: WeightNorm,
    /// Rows are multiplied by (I/norm)^weight_power (eqs. 20–21: 1; D-WPOW).
    pub weight_power: f64,
    pub color: ColorModel,
    /// SF_SH of the quantizer; pass 2 zeroes AC values that quantize to 0 (D-2PASS).
    pub sf_sh: f64,
    /// Overrides the pass-2 zero test with |x| < zero_threshold.
    pub zero_threshold: Option<f64>,
    pub two_pass: bool,
    /// λ of pass 2 relative to pass 1 (D-2PASS): 1 = same ridge problem on the reduced
    /// support (default), 0 = plain weighted least squares on the reduced support.
    pub pass2_lambda_factor: f64,
    pub parallel_removal: bool,
    /// Which columns are compared and how (D-PAR readings).
    pub parallel_mode: ParallelMode,
    /// Relative ridge added to the AC diagonal when λ_c is smaller (λ = 0 and
    /// rank-deficient systems; D-RIDGE): ridge_eps · max diagonal of the Gram matrix.
    pub ridge_eps: f64,
    /// Columns with ‖RY_i‖² ≤ zero_col_eps · ‖RY_0‖² count as zero columns (D-PAR).
    pub zero_col_eps: f64,
}

/// Table II: λ = 10^-q.
pub fn lambda_from_q(q: f64) -> f64 {
    10f64.powf(-q)
}

/// Table II: α = sigmoid(3q).
pub fn alpha_from_q(q: f64) -> f64 {
    1.0 / (1.0 + (-3.0 * q).exp())
}

impl CompactConfig {
    /// Table II defaults for quality parameter q.
    pub fn from_q(q: f64) -> Self {
        Self {
            mode: CompactMode::Ridge,
            lambda: lambda_from_q(q),
            alpha: alpha_from_q(q),
            chroma_factor: 3.0,
            weight_norm: WeightNorm::Pixels,
            weight_power: 1.0,
            color: ColorModel::YCoCg,
            sf_sh: sf_sh_from_q(q),
            zero_threshold: None,
            two_pass: true,
            pass2_lambda_factor: 1.0,
            parallel_removal: true,
            parallel_mode: ParallelMode::UnweightedNoDc,
            ridge_eps: 1e-12,
            zero_col_eps: 1e-12,
        }
    }

    /// λ of channel `ch` of the working colour model.
    pub fn channel_lambda(&self, ch: usize) -> f64 {
        match (self.color, ch) {
            (ColorModel::YCoCg, 1 | 2) => self.chroma_factor * self.lambda,
            _ => self.lambda,
        }
    }

    fn is_zero(&self, x: f64) -> bool {
        match self.zero_threshold {
            Some(t) => x.abs() < t,
            None => quantizes_to_zero(x, self.sf_sh),
        }
    }
}

/// Per-splat camera visibility: the training cameras with I_k(s) > 0 (CSR, cameras
/// ascending per splat).
#[derive(Clone, Debug, Default)]
pub struct Visibility {
    pub offsets: Vec<u64>,
    pub cams: Vec<u32>,
    pub importance: Vec<f32>,
}

impl Visibility {
    /// Transpose the per-camera lists of the removal pass (D-SPARSEI).
    pub fn from_per_camera(per_cam: &[SparseImportance], num_splats: usize) -> Result<Self> {
        for c in per_cam {
            ensure!(c.indices.len() == c.values.len(), "sparse list length mismatch");
            ensure!(
                c.indices.windows(2).all(|w| w[0] < w[1]),
                "per-camera indices must be strictly ascending"
            );
            ensure!(
                c.indices.last().is_none_or(|&i| (i as usize) < num_splats),
                "splat index out of range"
            );
        }
        // Splat ranges handled by one task; each camera's sorted list is cut into the
        // same ranges with a binary search, so every task writes a contiguous block.
        let chunk = num_splats.div_ceil(rayon::current_num_threads() * 8).max(1);
        let bounds: Vec<usize> = (0..num_splats.div_ceil(chunk))
            .map(|c| c * chunk)
            .chain(std::iter::once(num_splats))
            .collect();
        let slice_of = |c: &SparseImportance, lo: usize, hi: usize| {
            let a = c.indices.partition_point(|&i| (i as usize) < lo);
            let b = c.indices.partition_point(|&i| (i as usize) < hi);
            a..b
        };
        let mut counts = vec![0u64; num_splats + 1];
        counts[1..]
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(t, cnt)| {
                let lo = t * chunk;
                let hi = lo + cnt.len();
                for c in per_cam {
                    for &i in &c.indices[slice_of(c, lo, hi)] {
                        cnt[i as usize - lo] += 1;
                    }
                }
            });
        for i in 0..num_splats {
            counts[i + 1] += counts[i];
        }
        let total = counts[num_splats] as usize;
        let mut cams = vec![0u32; total];
        let mut importance = vec![0f32; total];
        // Split the outputs into the tasks' contiguous blocks.
        let mut blocks = Vec::with_capacity(bounds.len());
        let (mut rc, mut ri) = (cams.as_mut_slice(), importance.as_mut_slice());
        for w in bounds.windows(2) {
            let len = (counts[w[1]] - counts[w[0]]) as usize;
            let (c0, c1) = std::mem::take(&mut rc).split_at_mut(len);
            let (i0, i1) = std::mem::take(&mut ri).split_at_mut(len);
            blocks.push((w[0], w[1], c0, i0));
            rc = c1;
            ri = i1;
        }
        let offsets = &counts;
        blocks.into_par_iter().for_each(|(lo, hi, bc, bi)| {
            let base = offsets[lo];
            let mut fill: Vec<usize> = (lo..hi).map(|k| (offsets[k] - base) as usize).collect();
            for (s, c) in per_cam.iter().enumerate() {
                let r = slice_of(c, lo, hi);
                for (&i, &v) in c.indices[r.clone()].iter().zip(&c.values[r]) {
                    let p = &mut fill[i as usize - lo];
                    bc[*p] = s as u32;
                    bi[*p] = v;
                    *p += 1;
                }
            }
        });
        Ok(Self {
            offsets: counts,
            cams,
            importance,
        })
    }

    pub fn num_splats(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn range(&self, k: usize) -> std::ops::Range<usize> {
        self.offsets[k] as usize..self.offsets[k + 1] as usize
    }

    pub fn bytes(&self) -> usize {
        self.offsets.len() * 8 + self.cams.len() * 4 + self.importance.len() * 4
    }
}

/// The training cameras as seen by the compaction.
#[derive(Clone, Debug, Default)]
pub struct CompactCameras {
    pub centers: Vec<[f64; 3]>,
    /// Pixel count P_s (for `WeightNorm::Pixels`).
    pub pixels: Vec<f64>,
}

impl CompactCameras {
    pub fn from_cameras(cams: &[potr_render::Camera]) -> Self {
        Self {
            centers: cams.iter().map(|c| c.center()).collect(),
            pixels: cams
                .iter()
                .map(|c| c.width as f64 * c.height as f64)
                .collect(),
        }
    }
}

/// Row multipliers r_s for one splat from its I_k(s) (and the cameras' pixel counts).
pub fn row_weights(importance: &[f64], pixels: &[f64], norm: WeightNorm, power: f64) -> Vec<f64> {
    let scale = match norm {
        WeightNorm::None | WeightNorm::Pixels => 1.0,
        WeightNorm::Max => 1.0 / importance.iter().cloned().fold(0.0, f64::max),
        WeightNorm::Sum => 1.0 / importance.iter().sum::<f64>(),
        WeightNorm::Mean => importance.len() as f64 / importance.iter().sum::<f64>(),
    };
    importance
        .iter()
        .zip(pixels)
        .map(|(&i, &p)| {
            let w = if norm == WeightNorm::Pixels { i * p } else { i * scale };
            if power == 1.0 {
                w
            } else {
                w.powf(power)
            }
        })
        .collect()
}

/// Result for one splat.
#[derive(Clone, Copy, Debug, Default)]
pub struct SplatCompaction {
    /// L' per coefficient and channel (working colour model).
    pub coeffs: [[f64; 3]; 16],
    /// AC columns removed by D-PAR (incl. zero columns), shared over channels.
    pub parallel_removed: u32,
    /// AC values fixed to 0 by pass 2 (summed over channels).
    pub two_pass_zeroed: u32,
    /// Systems that needed extra ridge because Cholesky failed.
    pub retries: u32,
}

/// 16×16 Gram matrix (full storage).
type Mat = [[f64; 16]; 16];

/// G = Σ_s r_s² b(d_s) b(d_s)ᵀ for the first n coefficients.
fn gram(dirs: &[[f64; 3]], weights: &[f64], degree: u32, n: usize) -> Mat {
    let mut g = [[0.0; 16]; 16];
    for (d, &r) in dirs.iter().zip(weights) {
        let b = sh_basis(degree, *d);
        let w2 = r * r;
        for i in 0..n {
            let bi = w2 * b[i];
            for j in i..n {
                g[i][j] += bi * b[j];
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            g[i][j] = g[j][i];
        }
    }
    g
}

/// In-place Cholesky solve of the m×m SPD system `a x = b` (b overwritten by x).
/// Returns false if a pivot is not positive.
pub fn cholesky_solve(a: &mut [[f64; 16]; 16], b: &mut [f64; 16], m: usize) -> bool {
    for j in 0..m {
        let d = a[j][j] - a[j][..j].iter().map(|v| v * v).sum::<f64>();
        if d.is_nan() || d <= 0.0 || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        a[j][j] = d;
        for i in j + 1..m {
            let mut s = a[i][j];
            for k in 0..j {
                s -= a[i][k] * a[j][k];
            }
            a[i][j] = s / d;
        }
    }
    for i in 0..m {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i][k] * b[k];
        }
        b[i] = s / a[i][i];
    }
    for i in (0..m).rev() {
        let mut s = b[i];
        for k in i + 1..m {
            s -= a[k][i] * b[k];
        }
        b[i] = s / a[i][i];
    }
    true
}

/// Solve (G_SS + reg·diag(AC)) x = rhs_S on the support `sup` (sorted, DC first if
/// present). Returns x on the support and the number of extra-ridge retries.
fn solve_support(g: &Mat, rhs: &[f64; 16], sup: &[usize], reg: f64) -> ([f64; 16], u32) {
    let m = sup.len();
    let mut retries = 0;
    let mut extra = 0.0;
    let max_diag = sup.iter().map(|&i| g[i][i]).fold(0.0, f64::max);
    loop {
        let mut a = [[0.0; 16]; 16];
        let mut b = [0.0; 16];
        for (p, &i) in sup.iter().enumerate() {
            b[p] = rhs[i];
            for (q, &j) in sup.iter().enumerate() {
                a[p][q] = g[i][j];
            }
            if i != 0 {
                a[p][p] += reg + extra;
            }
        }
        if cholesky_solve(&mut a, &mut b, m) {
            return (b, retries);
        }
        retries += 1;
        extra = if extra == 0.0 {
            1e-10 * max_diag.max(1e-300)
        } else {
            extra * 100.0
        };
        if retries > 20 {
            // Give up: DC from its own equation, AC zero.
            let mut x = [0.0; 16];
            if sup.first() == Some(&0) && g[0][0] > 0.0 {
                x[0] = rhs[0] / g[0][0];
            }
            return (x, retries);
        }
    }
}

/// Compact one splat. `l` are its coefficients in the working colour model
/// (`n = num_sh_coeffs(degree)` entries); `dirs`/`weights` are the unit directions
/// eye → µ and row multipliers r_s of the cameras that see it.
pub fn compact_splat(
    l: &[[f64; 3]],
    degree: u32,
    dirs: &[[f64; 3]],
    weights: &[f64],
    cfg: &CompactConfig,
) -> SplatCompaction {
    let n = num_sh_coeffs(degree);
    assert_eq!(l.len(), n);
    let mut out = SplatCompaction::default();
    for (i, c) in l.iter().enumerate() {
        out.coeffs[i] = *c;
    }
    let dc_only = cfg.mode == CompactMode::DcOnly || cfg.lambda == f64::INFINITY;
    match cfg.mode {
        CompactMode::Identity => return out,
        CompactMode::DcOnlyNaive => {
            for c in out.coeffs.iter_mut().skip(1) {
                *c = [0.0; 3];
            }
            return out;
        }
        _ => {}
    }
    // No camera sees the splat: keep DC, drop AC (D-VIS, D-DCINV).
    if dirs.is_empty() {
        for c in out.coeffs.iter_mut().skip(1) {
            *c = [0.0; 3];
        }
        return out;
    }
    let g = gram(dirs, weights, degree, n);
    // rhs = YᵀR²C = G L per channel.
    let mut rhs = [[0.0; 16]; 3];
    for (ch, r) in rhs.iter_mut().enumerate() {
        for i in 0..n {
            r[i] = (0..n).map(|j| g[i][j] * l[j][ch]).sum();
        }
    }
    if dc_only || n == 1 {
        for ch in 0..3 {
            out.coeffs[0][ch] = if g[0][0] > 0.0 { rhs[ch][0] / g[0][0] } else { l[0][ch] };
        }
        for c in out.coeffs.iter_mut().skip(1) {
            *c = [0.0; 3];
        }
        return out;
    }
    // D-PAR: kept columns (shared over channels).
    let pt = cfg.parallel_mode.test();
    let gu;
    let gp: &Mat = if pt.weighted {
        &g
    } else {
        gu = gram(dirs, &vec![1.0; dirs.len()], degree, n);
        &gu
    };
    // Cosine (or correlation, on centred columns) between columns i and j of the test
    // matrix.
    let cos = |i: usize, j: usize| -> f64 {
        if pt.centred {
            let c = |a: usize, b: usize| gp[a][b] - gp[a][0] * gp[b][0] / gp[0][0];
            let d = c(i, i) * c(j, j);
            if d > 0.0 {
                c(i, j) / d.sqrt()
            } else {
                0.0
            }
        } else {
            gp[i][j] / (gp[i][i] * gp[j][j]).sqrt()
        }
    };
    let band = |i: usize| (i as f64).sqrt().floor() as usize;
    let par_active = cfg.parallel_removal && cfg.alpha < 1.0;
    let mut kept: Vec<usize> = vec![0];
    let mut nonzero: Vec<usize> = vec![0];
    for i in 1..n {
        if g[i][i] <= cfg.zero_col_eps * g[0][0] {
            out.parallel_removed += 1;
            continue;
        }
        nonzero.push(i);
        if par_active {
            let candidates: Box<dyn Iterator<Item = usize>> = if pt.all_preceding {
                Box::new(0..i)
            } else {
                Box::new(kept.clone().into_iter())
            };
            let parallel = candidates
                .filter(|&j| j != 0 || (pt.include_dc && !pt.centred))
                .filter(|&j| !pt.per_band || band(j) == band(i))
                .any(|j| cos(i, j).abs() > cfg.alpha);
            if parallel {
                out.parallel_removed += 1;
                continue;
            }
        }
        kept.push(i);
    }
    // In the "pass2only" reading pass 1 ignores the parallel test; its result is applied
    // together with the pass-2 zero test.
    let (pass1_support, par_kept) = if pt.pass2_only {
        (nonzero, Some(kept))
    } else {
        (kept, None)
    };
    let kept = pass1_support;
    let max_diag = (0..n).map(|i| g[i][i]).fold(0.0, f64::max);
    let mut new = [[0.0; 3]; 16];
    for ch in 0..3 {
        let reg = cfg.channel_lambda(ch).max(cfg.ridge_eps * max_diag);
        let (x, r) = solve_support(&g, &rhs[ch], &kept, reg);
        out.retries += r;
        let mut sup = kept.clone();
        let mut x = x;
        if cfg.two_pass {
            let keep2: Vec<usize> = kept
                .iter()
                .enumerate()
                .filter(|&(p, &i)| {
                    i == 0
                        || (!cfg.is_zero(x[p])
                            && par_kept.as_ref().is_none_or(|pk| pk.contains(&i)))
                })
                .map(|(_, &i)| i)
                .collect();
            if keep2.len() < kept.len() || cfg.pass2_lambda_factor != 1.0 {
                out.two_pass_zeroed += (kept.len() - keep2.len()) as u32;
                let reg2 = (cfg.channel_lambda(ch) * cfg.pass2_lambda_factor)
                    .max(cfg.ridge_eps * max_diag);
                let (x2, r2) = solve_support(&g, &rhs[ch], &keep2, reg2);
                out.retries += r2;
                x = x2;
                sup = keep2;
            }
        }
        for (p, &i) in sup.iter().enumerate() {
            new[i][ch] = x[p];
        }
    }
    out.coeffs = new;
    out
}

/// Aggregate statistics of a compaction run.
#[derive(Clone, Debug, Default)]
pub struct CompactStats {
    pub splats: usize,
    /// Splats seen by no training camera.
    pub invisible: usize,
    /// Σ over splats of the number of cameras that see it.
    pub rows: u64,
    pub parallel_removed: u64,
    pub two_pass_zeroed: u64,
    pub retries: u64,
    pub ms: f64,
}

/// Output of [`compact`]: SH coefficients in the working colour model (layout of
/// `Splats::sh`), to be quantized directly (D-QDOMAIN) or converted back to RGB with
/// [`crate::color::from_working`].
#[derive(Clone, Debug)]
pub struct CompactResult {
    pub sh: Vec<f32>,
    pub color: ColorModel,
    pub stats: CompactStats,
}

/// Compact every splat of `splats` (rayon, f64).
pub fn compact(
    splats: &Splats,
    cams: &CompactCameras,
    vis: &Visibility,
    cfg: &CompactConfig,
) -> Result<CompactResult> {
    let t = Instant::now();
    let ns = splats.len();
    ensure!(
        vis.num_splats() == ns,
        "visibility has {} splats, model {}",
        vis.num_splats(),
        ns
    );
    let degree = splats.sh_degree;
    let nc = num_sh_coeffs(degree);
    let per = nc * 3;
    let mut sh = vec![0f32; ns * per];
    let stats = sh
        .par_chunks_mut(per)
        .enumerate()
        .with_min_len(256)
        .map_init(
            || (Vec::new(), Vec::new(), Vec::new()),
            |(dirs, imp, pix): &mut (Vec<[f64; 3]>, Vec<f64>, Vec<f64>), (k, out)| {
                let mu = splats.means[k].map(|v| v as f64);
                dirs.clear();
                imp.clear();
                pix.clear();
                for e in vis.range(k) {
                    let s = vis.cams[e] as usize;
                    let c = cams.centers[s];
                    let d = [mu[0] - c[0], mu[1] - c[1], mu[2] - c[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if len.is_nan() || len <= 0.0 {
                        continue;
                    }
                    dirs.push([d[0] / len, d[1] / len, d[2] / len]);
                    imp.push(vis.importance[e] as f64);
                    pix.push(cams.pixels[s]);
                }
                let w = row_weights(imp, pix, cfg.weight_norm, cfg.weight_power);
                let src = &splats.sh[k * per..(k + 1) * per];
                let mut l = [[0.0; 3]; 16];
                for i in 0..nc {
                    l[i] = rgb_to(
                        cfg.color,
                        [src[i * 3] as f64, src[i * 3 + 1] as f64, src[i * 3 + 2] as f64],
                    );
                }
                let r = compact_splat(&l[..nc], degree, dirs, &w, cfg);
                for i in 0..nc {
                    for ch in 0..3 {
                        out[i * 3 + ch] = r.coeffs[i][ch] as f32;
                    }
                }
                CompactStats {
                    splats: 1,
                    invisible: dirs.is_empty() as usize,
                    rows: dirs.len() as u64,
                    parallel_removed: r.parallel_removed as u64,
                    two_pass_zeroed: r.two_pass_zeroed as u64,
                    retries: r.retries as u64,
                    ms: 0.0,
                }
            },
        )
        .reduce(CompactStats::default, |a, b| CompactStats {
            splats: a.splats + b.splats,
            invisible: a.invisible + b.invisible,
            rows: a.rows + b.rows,
            parallel_removed: a.parallel_removed + b.parallel_removed,
            two_pass_zeroed: a.two_pass_zeroed + b.two_pass_zeroed,
            retries: a.retries + b.retries,
            ms: 0.0,
        });
    Ok(CompactResult {
        sh,
        color: cfg.color,
        stats: CompactStats {
            ms: t.elapsed().as_secs_f64() * 1e3,
            ..stats
        },
    })
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random numbers in [-1, 1).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    fn unit(v: [f64; 3]) -> [f64; 3] {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|x| x / n)
    }

    fn random_dirs(n: usize, seed: u64) -> Vec<[f64; 3]> {
        let mut r = Lcg(seed);
        (0..n).map(|_| unit([r.next(), r.next(), r.next()])).collect()
    }

    fn random_coeffs(seed: u64) -> Vec<[f64; 3]> {
        let mut r = Lcg(seed);
        (0..16)
            .map(|i| {
                let s = if i == 0 { 1.0 } else { 0.3 };
                [s * r.next(), s * r.next(), s * r.next()]
            })
            .collect()
    }

    fn colour(l: &[[f64; 3]], d: [f64; 3]) -> [f64; 3] {
        let b = sh_basis(3, d);
        let mut c = [0.0; 3];
        for i in 0..16 {
            for ch in 0..3 {
                c[ch] += b[i] * l[i][ch];
            }
        }
        c
    }

    fn exact_cfg() -> CompactConfig {
        CompactConfig {
            lambda: 0.0,
            alpha: 1.0,
            two_pass: false,
            ..CompactConfig::from_q(0.5)
        }
    }

    #[test]
    fn full_rank_reproduces_coefficients() {
        let l = random_coeffs(1);
        let dirs = random_dirs(40, 2);
        let mut r = Lcg(3);
        let w: Vec<f64> = (0..40).map(|_| 0.1 + r.next().abs()).collect();
        let res = compact_splat(&l, 3, &dirs, &w, &exact_cfg());
        for i in 0..16 {
            for ch in 0..3 {
                assert!(
                    (res.coeffs[i][ch] - l[i][ch]).abs() < 1e-6,
                    "coef {i} ch {ch}: {} vs {}",
                    res.coeffs[i][ch],
                    l[i][ch]
                );
            }
        }
        assert_eq!(res.parallel_removed, 0);
    }

    #[test]
    fn few_directions_reproduce_sampled_colours() {
        let l = random_coeffs(4);
        let dirs = random_dirs(5, 5);
        let w = vec![1.0, 0.5, 0.2, 0.9, 0.7];
        let res = compact_splat(&l, 3, &dirs, &w, &exact_cfg());
        for d in &dirs {
            let a = colour(&l, *d);
            let b = colour(&res.coeffs, *d);
            for ch in 0..3 {
                assert!((a[ch] - b[ch]).abs() < 1e-7, "{a:?} vs {b:?}");
            }
        }
        // The minimum-norm-like alias has less AC energy than the original.
        let e = |c: &[[f64; 3]]| -> f64 { c[1..16].iter().flatten().map(|x| x * x).sum() };
        assert!(e(&res.coeffs) < e(&l));
    }

    #[test]
    fn parallel_columns_detected() {
        // All directions in the plane y = 0 near +z: column 1 (−C1·y) is zero, and
        // column 2 (C1·z ≈ C1) is nearly parallel to DC.
        let dirs: Vec<[f64; 3]> = (0..10)
            .map(|i| unit([0.05 * (i as f64 - 4.5), 0.0, 1.0]))
            .collect();
        let w = vec![1.0; 10];
        let l = random_coeffs(6);
        let cfg = CompactConfig {
            alpha: 0.99,
            two_pass: false,
            parallel_mode: ParallelMode::Default,
            ..CompactConfig::from_q(0.5)
        };
        let res = compact_splat(&l, 3, &dirs, &w, &cfg);
        // y = 0 zeroes columns 1, 4, 5, 9, 10, 11 (all contain y).
        for i in [1, 4, 5, 9, 10, 11, 2] {
            assert_eq!(res.coeffs[i], [0.0; 3], "column {i} should be removed");
        }
        let g = gram(&dirs, &w, 3, 16);
        let cos02 = g[0][2] / (g[0][0] * g[2][2]).sqrt();
        assert!(cos02 > 0.99);
        // Column 3 (−C1·x) is orthogonal-ish to DC (x symmetric about 0): kept.
        let cos03 = g[0][3] / (g[0][0] * g[3][3]).sqrt();
        assert!(cos03.abs() < 0.1);
        assert_ne!(res.coeffs[3], [0.0; 3]);
        // With α = 1 only the zero columns go.
        let res1 = compact_splat(&l, 3, &dirs, &w, &CompactConfig { alpha: 1.0, ..cfg });
        assert_eq!(res1.parallel_removed, 6);
        assert!(res.parallel_removed > res1.parallel_removed);
        // DC excluded: column 2 (≈ constant) is no longer compared with DC.
        let nodc = compact_splat(
            &l,
            3,
            &dirs,
            &w,
            &CompactConfig { parallel_mode: ParallelMode::NoDc, ..cfg },
        );
        assert_ne!(nodc.coeffs[2], [0.0; 3]);
        assert!(nodc.parallel_removed < res.parallel_removed);
        // Per band never compares with DC either; all-preceding removes at least as much.
        let band = compact_splat(
            &l,
            3,
            &dirs,
            &w,
            &CompactConfig { parallel_mode: ParallelMode::PerBand, ..cfg },
        );
        assert_ne!(band.coeffs[2], [0.0; 3]);
        let all = compact_splat(
            &l,
            3,
            &dirs,
            &w,
            &CompactConfig { parallel_mode: ParallelMode::AllPreceding, ..cfg },
        );
        assert!(all.parallel_removed >= res.parallel_removed);
        // Pass-2-only: same columns end up zero, but pass 1 used all of them.
        let p2 = compact_splat(
            &l,
            3,
            &dirs,
            &w,
            &CompactConfig { parallel_mode: ParallelMode::Pass2Only, two_pass: true, ..cfg },
        );
        for i in [1, 4, 5, 9, 10, 11, 2] {
            assert_eq!(p2.coeffs[i], [0.0; 3], "column {i}");
        }
        // Unweighted equals weighted for equal weights.
        let uw = compact_splat(
            &l,
            3,
            &dirs,
            &w,
            &CompactConfig { parallel_mode: ParallelMode::Unweighted, ..cfg },
        );
        assert_eq!(uw.parallel_removed, res.parallel_removed);
        for m in ParallelMode::ALL {
            assert_eq!(m.name().parse::<ParallelMode>().unwrap(), m);
        }
    }

    /// Brute-force optimum of ‖R(Yx − C)‖² + Σ λ x_i² restricted to `support`.
    fn reference_ridge(
        l: &[[f64; 3]],
        dirs: &[[f64; 3]],
        w: &[f64],
        lambda: f64,
        support: &[usize],
        ch: usize,
    ) -> Vec<f64> {
        // Normal equations solved by Gaussian elimination with partial pivoting.
        let m = support.len();
        let mut a = vec![vec![0.0; m + 1]; m];
        for (d, &r) in dirs.iter().zip(w) {
            let b = sh_basis(3, *d);
            let c = colour(l, *d)[ch];
            for p in 0..m {
                for q in 0..m {
                    a[p][q] += r * r * b[support[p]] * b[support[q]];
                }
                a[p][m] += r * r * b[support[p]] * c;
            }
        }
        for p in 0..m {
            if support[p] != 0 {
                a[p][p] += lambda;
            }
        }
        for col in 0..m {
            let piv = (col..m)
                .max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap())
                .unwrap();
            a.swap(col, piv);
            for row in 0..m {
                if row != col {
                    let f = a[row][col] / a[col][col];
                    for k in col..=m {
                        a[row][k] -= f * a[col][k];
                    }
                }
            }
        }
        (0..m).map(|p| a[p][m] / a[p][p]).collect()
    }

    #[test]
    fn cholesky_matches_reference() {
        let l = random_coeffs(7);
        let dirs = random_dirs(25, 8);
        let mut r = Lcg(9);
        let w: Vec<f64> = (0..25).map(|_| r.next().abs() + 0.01).collect();
        let cfg = CompactConfig {
            lambda: 0.3,
            alpha: 1.0,
            two_pass: false,
            color: ColorModel::Rgb,
            ..CompactConfig::from_q(0.5)
        };
        let res = compact_splat(&l, 3, &dirs, &w, &cfg);
        let sup: Vec<usize> = (0..16).collect();
        for ch in 0..3 {
            let x = reference_ridge(&l, &dirs, &w, 0.3, &sup, ch);
            for i in 0..16 {
                assert!((x[i] - res.coeffs[i][ch]).abs() < 1e-10, "{} {}", x[i], res.coeffs[i][ch]);
            }
        }
    }

    #[test]
    fn chroma_regularised_harder() {
        let l = random_coeffs(17);
        let dirs = random_dirs(30, 18);
        let w = vec![1.0; 30];
        let cfg = CompactConfig {
            lambda: 0.5,
            alpha: 1.0,
            two_pass: false,
            ..CompactConfig::from_q(0.5)
        };
        let res = compact_splat(&l, 3, &dirs, &w, &cfg);
        let sup: Vec<usize> = (0..16).collect();
        for (ch, lam) in [(0, 0.5), (1, 1.5), (2, 1.5)] {
            let x = reference_ridge(&l, &dirs, &w, lam, &sup, ch);
            for i in 0..16 {
                assert!((x[i] - res.coeffs[i][ch]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn two_pass_zeroes_and_resolves_optimally() {
        let l = random_coeffs(10);
        let dirs = random_dirs(12, 11);
        let mut r = Lcg(12);
        let w: Vec<f64> = (0..12).map(|_| r.next().abs() + 0.05).collect();
        let base = CompactConfig {
            lambda: 2.0,
            alpha: 1.0,
            two_pass: false,
            color: ColorModel::Rgb,
            zero_threshold: Some(0.05),
            ..CompactConfig::from_q(0.5)
        };
        let p1 = compact_splat(&l, 3, &dirs, &w, &base);
        let p2 = compact_splat(&l, 3, &dirs, &w, &CompactConfig { two_pass: true, ..base });
        let mut zeroed = 0;
        for ch in 0..3 {
            let sup: Vec<usize> = (0..16)
                .filter(|&i| i == 0 || p1.coeffs[i][ch].abs() >= 0.05)
                .collect();
            assert!(sup.len() < 16, "test needs some small coefficients");
            zeroed += 16 - sup.len();
            let x = reference_ridge(&l, &dirs, &w, 2.0, &sup, ch);
            for i in 0..16 {
                let expect = sup.iter().position(|&s| s == i).map_or(0.0, |p| x[p]);
                assert!((p2.coeffs[i][ch] - expect).abs() < 1e-10);
            }
        }
        assert_eq!(p2.two_pass_zeroed as usize, zeroed);
        // Default zero test is the quantizer's: [−0.5/SF, 0.5/SF).
        let q = CompactConfig::from_q(0.5);
        assert!(q.is_zero(0.0098) && !q.is_zero(0.0099) && q.is_zero(-0.0098));
    }

    #[test]
    fn pass2_unregularised_is_least_squares_on_support() {
        let l = random_coeffs(30);
        let dirs = random_dirs(40, 31);
        let w = vec![1.0; 40];
        let base = CompactConfig {
            lambda: 3.0,
            alpha: 1.0,
            color: ColorModel::Rgb,
            zero_threshold: Some(0.05),
            two_pass: false,
            ..CompactConfig::from_q(0.5)
        };
        let p1 = compact_splat(&l, 3, &dirs, &w, &base);
        let p2 = compact_splat(
            &l,
            3,
            &dirs,
            &w,
            &CompactConfig { two_pass: true, pass2_lambda_factor: 0.0, ..base },
        );
        for ch in 0..3 {
            let sup: Vec<usize> = (0..16)
                .filter(|&i| i == 0 || p1.coeffs[i][ch].abs() >= 0.05)
                .collect();
            let x = reference_ridge(&l, &dirs, &w, 0.0, &sup, ch);
            for i in 0..16 {
                let expect = sup.iter().position(|&s| s == i).map_or(0.0, |p| x[p]);
                assert!((p2.coeffs[i][ch] - expect).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn equal_weights_match_unweighted() {
        let l = random_coeffs(13);
        let dirs = random_dirs(20, 14);
        let cfg = CompactConfig {
            lambda: 0.7,
            alpha: 0.95,
            weight_norm: WeightNorm::Pixels,
            ..CompactConfig::from_q(0.5)
        };
        // Max-normalised equal importances are all 1 = unweighted ridge.
        let w = row_weights(&[3e-6; 20], &[1.0; 20], WeightNorm::Max, 1.0);
        assert!(w.iter().all(|&x| (x - 1.0).abs() < 1e-15));
        let a = compact_splat(&l, 3, &dirs, &w, &cfg);
        let b = compact_splat(&l, 3, &dirs, &[1.0; 20], &cfg);
        for i in 0..16 {
            for ch in 0..3 {
                assert!((a.coeffs[i][ch] - b.coeffs[i][ch]).abs() < 1e-12);
            }
        }
        let sup: Vec<usize> = (0..16).collect();
        let x = reference_ridge(&l, &dirs, &[1.0; 20], 0.7, &sup, 0);
        let nopar = compact_splat(
            &l,
            3,
            &dirs,
            &[1.0; 20],
            &CompactConfig { alpha: 1.0, two_pass: false, ..cfg },
        );
        for i in 0..16 {
            assert!((x[i] - nopar.coeffs[i][0]).abs() < 1e-10);
        }
    }

    #[test]
    fn weight_norms() {
        let i = [1.0, 3.0, 4.0];
        let p = [10.0, 10.0, 20.0];
        assert_eq!(row_weights(&i, &p, WeightNorm::None, 1.0), vec![1.0, 3.0, 4.0]);
        assert_eq!(row_weights(&i, &p, WeightNorm::Pixels, 1.0), vec![10.0, 30.0, 80.0]);
        assert_eq!(row_weights(&i, &p, WeightNorm::Max, 1.0), vec![0.25, 0.75, 1.0]);
        assert_eq!(row_weights(&i, &p, WeightNorm::Sum, 1.0), vec![0.125, 0.375, 0.5]);
        let m = row_weights(&i, &p, WeightNorm::Mean, 0.5);
        assert!((m[2] - (4.0f64 / (8.0 / 3.0)).sqrt()).abs() < 1e-15);
    }

    #[test]
    fn baselines_and_invisible() {
        let l = random_coeffs(15);
        let dirs = random_dirs(8, 16);
        let w = vec![1.0; 8];
        let cfg = CompactConfig::from_q(0.5);
        let naive = compact_splat(&l, 3, &dirs, &w, &CompactConfig { mode: CompactMode::DcOnlyNaive, ..cfg });
        assert_eq!(naive.coeffs[0], l[0]);
        assert!(naive.coeffs[1..].iter().all(|c| *c == [0.0; 3]));
        let inf = compact_splat(&l, 3, &dirs, &w, &CompactConfig { lambda: f64::INFINITY, ..cfg });
        // DC = weighted mean colour / C0.
        for ch in 0..3 {
            let mean: f64 = dirs.iter().map(|d| colour(&l, *d)[ch]).sum::<f64>() / 8.0;
            assert!((inf.coeffs[0][ch] * potr_render::sh::SH_C0 - mean).abs() < 1e-12);
        }
        assert!(inf.coeffs[1..].iter().all(|c| *c == [0.0; 3]));
        // Huge λ converges to the DC-only solution.
        let big = compact_splat(&l, 3, &dirs, &w, &CompactConfig { lambda: 1e12, two_pass: false, ..cfg });
        for ch in 0..3 {
            assert!((big.coeffs[0][ch] - inf.coeffs[0][ch]).abs() < 1e-9);
        }
        let none = compact_splat(&l, 3, &[], &[], &cfg);
        assert_eq!(none.coeffs[0], l[0]);
        assert!(none.coeffs[1..].iter().all(|c| *c == [0.0; 3]));
        let id = compact_splat(&l, 3, &dirs, &w, &CompactConfig { mode: CompactMode::Identity, ..cfg });
        assert_eq!(&id.coeffs[..16], &l[..]);
    }

    #[test]
    fn visibility_transpose() {
        let per = vec![
            SparseImportance { indices: vec![0, 2], values: vec![0.1, 0.2] },
            SparseImportance { indices: vec![2], values: vec![0.3] },
        ];
        let v = Visibility::from_per_camera(&per, 3).unwrap();
        assert_eq!(v.offsets, vec![0, 1, 1, 3]);
        assert_eq!(v.cams, vec![0, 0, 1]);
        assert_eq!(v.importance, vec![0.1, 0.2, 0.3]);
    }

    #[test]
    fn visibility_transpose_matches_naive() {
        let n = 5000;
        let mut r = Lcg(99);
        let per: Vec<SparseImportance> = (0..37)
            .map(|_| {
                let idx: Vec<u32> = (0..n as u32).filter(|_| r.next() > 0.3).collect();
                let values = idx.iter().map(|&i| i as f32 * 0.5 + 1.0).collect();
                SparseImportance { indices: idx, values }
            })
            .collect();
        let v = Visibility::from_per_camera(&per, n).unwrap();
        for k in 0..n {
            let naive: Vec<(u32, f32)> = per
                .iter()
                .enumerate()
                .filter_map(|(s, c)| {
                    c.indices.binary_search(&(k as u32)).ok().map(|p| (s as u32, c.values[p]))
                })
                .collect();
            let got: Vec<(u32, f32)> =
                v.range(k).map(|e| (v.cams[e], v.importance[e])).collect();
            assert_eq!(got, naive, "splat {k}");
        }
    }

    #[test]
    fn compact_model_end_to_end() {
        // Two splats, one invisible; λ = 0 full rank reproduces in YCoCg and back.
        let l = random_coeffs(20);
        let mut sh = Vec::new();
        for _ in 0..2 {
            for c in &l {
                sh.extend(c.map(|v| v as f32));
            }
        }
        let splats = Splats {
            means: vec![[0.0; 3], [1.0, 0.0, 0.0]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]; 2],
            log_scales: vec![[0.0; 3]; 2],
            opacity_logits: vec![0.0; 2],
            sh_degree: 3,
            sh,
        };
        let dirs = random_dirs(30, 21);
        let cams = CompactCameras {
            centers: dirs.iter().map(|d| d.map(|x| -5.0 * x)).collect(),
            pixels: vec![100.0; 30],
        };
        let per: Vec<SparseImportance> = (0..30)
            .map(|_| SparseImportance { indices: vec![0], values: vec![0.5] })
            .collect();
        let vis = Visibility::from_per_camera(&per, 2).unwrap();
        let res = compact(&splats, &cams, &vis, &exact_cfg()).unwrap();
        assert_eq!(res.stats.invisible, 1);
        let rgb = crate::color::from_working(&res.sh, res.color);
        for i in 0..48 {
            assert!((rgb[i] - splats.sh[i]).abs() < 1e-5, "{i}");
        }
        assert!((rgb[48..51].iter().zip(&splats.sh[48..51])).all(|(a, b)| (a - b).abs() < 1e-6));
        assert!(rgb[51..].iter().all(|&v| v.abs() < 1e-6));
    }
}
