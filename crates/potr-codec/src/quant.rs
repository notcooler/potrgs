//! Uniform attribute quantization (POTR Sec. IV-E, eq. 22; Table II; D-QDOMAIN,
//! D-QOPACITY).
//!
//! x̂ = ⌊½ + x·SF⌋ and x̃ = x̂ / SF, except opacity, which is dequantized as
//! (x̂ + 0.25) / SF. Domains (D-QDOMAIN):
//! * scale: log scale as stored in the PLY;
//! * opacity: activated, sigmoid(logit) ∈ (0, 1);
//! * rotation: the normalised quaternion with its sign flipped so w ≥ 0; x, y, z are
//!   stored and w = √(max(0, 1 − x² − y² − z²));
//! * SH (DC and AC): the raw coefficients in the codec's colour model (YCoCg by default,
//!   D-YCOCG).
//!
//! Positions are not handled here (octree, milestone 5).

use crate::color::{from_working, to_working, ColorModel};
use potr_render::Splats;

/// Scale factors (Table II).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantConfig {
    pub sf_sh: f64,
    pub sf_opacity: f64,
    pub sf_rotation: f64,
    pub sf_scale: f64,
    /// Colour model of the SH coefficients that are quantized.
    pub color: ColorModel,
    /// Domain of the scale quantizer (D-QDOMAIN, D-QSCALE; milestone 5 addition).
    pub scale_domain: ScaleDomain,
}

/// Domain in which the scales are quantized (D-QSCALE).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScaleDomain {
    /// log scale as stored in the PLY (milestone 4 default).
    #[default]
    Log,
    /// activated scale exp(s); x̂ = 0 dequantizes to [`SCALE_MIN`].
    Linear,
}

impl std::str::FromStr for ScaleDomain {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "log" => Ok(Self::Log),
            "linear" | "lin" => Ok(Self::Linear),
            _ => anyhow::bail!("unknown scale domain {s} (log | linear)"),
        }
    }
}

impl std::fmt::Display for ScaleDomain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Log => "log",
            Self::Linear => "linear",
        })
    }
}

/// Smallest activated scale written back to a PLY when the linear-domain quantizer
/// gives x̂ ≤ 0 (D-QSCALE): ln(0) does not exist.
pub const SCALE_MIN: f64 = 1e-9;

impl QuantConfig {
    /// Table II: SF_SH = 1 + 100q, SF_opacity = 1 + 200q, SF_rotation = 1 + 400q,
    /// SF_scale = 1 + 4000q. Colour model YCoCg (D-YCOCG).
    pub fn from_q(q: f64) -> Self {
        Self {
            sf_sh: sf_sh_from_q(q),
            sf_opacity: 1.0 + 200.0 * q,
            sf_rotation: 1.0 + 400.0 * q,
            sf_scale: 1.0 + 4000.0 * q,
            color: ColorModel::YCoCg,
            scale_domain: ScaleDomain::Log,
        }
    }
}

/// Table II: SF_SH = 1 + 100q.
pub fn sf_sh_from_q(q: f64) -> f64 {
    1.0 + 100.0 * q
}

/// Eq. 22: x̂ = ⌊½ + x·SF⌋.
#[inline]
pub fn quantize(x: f64, sf: f64) -> i32 {
    (0.5 + x * sf).floor() as i32
}

/// Eq. 22: x̃ = x̂ / SF.
#[inline]
pub fn dequantize(q: i32, sf: f64) -> f64 {
    q as f64 / sf
}

/// Opacity: x̃ = (x̂ + 0.25) / SF.
#[inline]
pub fn dequantize_opacity(q: i32, sf: f64) -> f64 {
    (q as f64 + 0.25) / sf
}

/// True if `x` quantizes to 0 with scale factor `sf`, i.e. x ∈ [−0.5/SF, 0.5/SF).
#[inline]
pub fn quantizes_to_zero(x: f64, sf: f64) -> bool {
    quantize(x, sf) == 0
}

/// Largest activated opacity written back to a PLY: (x̂ + 0.25)/SF can exceed 1 for
/// x̂ = SF, whose logit does not exist (D-QOPACITY).
pub const OPACITY_MAX: f64 = 1.0 - 1e-6;

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

/// Integer planes of all quantized attributes except positions. Layouts follow
/// [`Splats`]; `sh` is in `cfg.color`.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedAttributes {
    pub cfg: QuantConfig,
    pub sh_degree: u32,
    pub opacity: Vec<i32>,
    pub log_scales: Vec<[i32; 3]>,
    /// x, y, z of the normalised quaternion with w ≥ 0.
    pub rotations: Vec<[i32; 3]>,
    /// `(splat * n_coeffs + coeff) * 3 + channel`, colour model `cfg.color`.
    pub sh: Vec<i32>,
}

/// Normalised quaternion (w, x, y, z) with w ≥ 0 (zero quaternion → identity, which is
/// what the renderer does with it, D-NAN).
pub fn canonical_quaternion(q: [f32; 4]) -> [f64; 4] {
    let q = q.map(|v| v as f64);
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n.is_finite() && n > 1e-12 {
        let s = if q[0] < 0.0 { -1.0 / n } else { 1.0 / n };
        q.map(|v| v * s)
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// Quantize every attribute except positions. `sh` holds the SH coefficients in
/// `cfg.color` (layout of `Splats::sh`); pass `None` to use the model's own RGB
/// coefficients (converted to `cfg.color` first).
pub fn quantize_attributes(
    splats: &Splats,
    sh: Option<&[f32]>,
    cfg: &QuantConfig,
) -> QuantizedAttributes {
    let converted;
    let sh = match sh {
        Some(s) => {
            assert_eq!(s.len(), splats.sh.len(), "SH length mismatch");
            s
        }
        None => {
            converted = to_working(&splats.sh, cfg.color);
            &converted
        }
    };
    QuantizedAttributes {
        cfg: *cfg,
        sh_degree: splats.sh_degree,
        opacity: splats
            .opacity_logits
            .iter()
            .map(|&l| quantize(sigmoid(l as f64), cfg.sf_opacity))
            .collect(),
        log_scales: splats
            .log_scales
            .iter()
            .map(|s| {
                s.map(|v| match cfg.scale_domain {
                    ScaleDomain::Log => quantize(v as f64, cfg.sf_scale),
                    ScaleDomain::Linear => quantize((v as f64).exp(), cfg.sf_scale),
                })
            })
            .collect(),
        rotations: splats
            .rotations
            .iter()
            .map(|&r| {
                let c = canonical_quaternion(r);
                [
                    quantize(c[1], cfg.sf_rotation),
                    quantize(c[2], cfg.sf_rotation),
                    quantize(c[3], cfg.sf_rotation),
                ]
            })
            .collect(),
        sh: sh.iter().map(|&v| quantize(v as f64, cfg.sf_sh)).collect(),
    }
}

impl QuantizedAttributes {
    /// Dequantized SH coefficients in `cfg.color`.
    pub fn dequantized_sh(&self) -> Vec<f32> {
        self.sh
            .iter()
            .map(|&q| dequantize(q, self.cfg.sf_sh) as f32)
            .collect()
    }

    /// The dequantized model in the INRIA parameterisation (RGB SH, logits, log scales),
    /// with the given (unquantized) positions.
    pub fn dequantize(&self, means: &[[f32; 3]]) -> Splats {
        assert_eq!(means.len(), self.opacity.len(), "means length mismatch");
        let c = &self.cfg;
        Splats {
            means: means.to_vec(),
            sh_degree: self.sh_degree,
            opacity_logits: self
                .opacity
                .iter()
                .map(|&q| {
                    let o = dequantize_opacity(q, c.sf_opacity).clamp(1e-6, OPACITY_MAX);
                    logit(o) as f32
                })
                .collect(),
            log_scales: self
                .log_scales
                .iter()
                .map(|s| {
                    s.map(|q| match c.scale_domain {
                        ScaleDomain::Log => dequantize(q, c.sf_scale) as f32,
                        ScaleDomain::Linear => {
                            dequantize(q, c.sf_scale).max(SCALE_MIN).ln() as f32
                        }
                    })
                })
                .collect(),
            rotations: self
                .rotations
                .iter()
                .map(|r| {
                    let [x, y, z] = r.map(|q| dequantize(q, c.sf_rotation));
                    let w = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
                    [w as f32, x as f32, y as f32, z as f32]
                })
                .collect(),
            sh: from_working(&self.dequantized_sh(), c.color),
        }
    }

    /// AC statistics of the quantized SH (all channels).
    pub fn ac_stats(&self) -> AcStats {
        ac_stats(&self.sh, potr_render::num_sh_coeffs(self.sh_degree))
    }
}

/// Sparsity and magnitude of the quantized AC coefficients (Fig. 9 top two panels).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AcStats {
    /// Total number of AC values (splats × (n_coeffs − 1) × 3).
    pub total: u64,
    pub zero: u64,
    /// Σ |x̂| over the non-zero AC values (integer units).
    pub l1_nonzero: u64,
}

impl AcStats {
    /// Fraction of AC values that quantize to 0.
    pub fn sparsity(&self) -> f64 {
        self.zero as f64 / self.total.max(1) as f64
    }
    /// Mean |x̂| (integer quantization units) of the non-zero AC values.
    pub fn mean_abs_nonzero(&self) -> f64 {
        let nz = self.total - self.zero;
        if nz == 0 {
            0.0
        } else {
            self.l1_nonzero as f64 / nz as f64
        }
    }
}

/// AC statistics of quantized SH planes (`n_coeffs` coefficients × 3 channels per splat).
pub fn ac_stats(sh: &[i32], n_coeffs: usize) -> AcStats {
    let per = n_coeffs * 3;
    let mut s = AcStats::default();
    for splat in sh.chunks_exact(per) {
        for &v in &splat[3..] {
            s.total += 1;
            if v == 0 {
                s.zero += 1;
            } else {
                s.l1_nonzero += v.unsigned_abs() as u64;
            }
        }
    }
    s
}

/// Quantize all attributes (positions kept) and return the dequantized model.
pub fn quantize_dequantize(splats: &Splats, sh: Option<&[f32]>, cfg: &QuantConfig) -> Splats {
    quantize_attributes(splats, sh, cfg).dequantize(&splats.means)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eq22_rounding() {
        assert_eq!(quantize(0.0, 51.0), 0);
        assert_eq!(quantize(0.5 / 51.0 - 1e-12, 51.0), 0);
        assert_eq!(quantize(0.5 / 51.0 + 1e-12, 51.0), 1);
        assert_eq!(quantize(-0.5 / 51.0, 51.0), 0);
        assert_eq!(quantize(-0.5 / 51.0 - 1e-12, 51.0), -1);
        assert!(quantizes_to_zero(0.009, 51.0));
        assert!(!quantizes_to_zero(0.0099, 51.0));
        assert_eq!(dequantize(3, 2.0), 1.5);
        assert_eq!(dequantize_opacity(0, 101.0), 0.25 / 101.0);
        let c = QuantConfig::from_q(0.5);
        assert_eq!(
            (c.sf_sh, c.sf_opacity, c.sf_rotation, c.sf_scale),
            (51.0, 101.0, 201.0, 2001.0)
        );
    }

    #[test]
    fn round_trip_close() {
        let s = Splats {
            means: vec![[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]],
            rotations: vec![[-0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]],
            log_scales: vec![[-3.0, -4.5, -2.0], [0.1, 0.2, 0.3]],
            opacity_logits: vec![2.0, -9.0],
            sh_degree: 1,
            sh: (0..24).map(|i| (i as f32 - 12.0) * 0.05).collect(),
        };
        let cfg = QuantConfig::from_q(0.5);
        let d = quantize_dequantize(&s, None, &cfg);
        assert_eq!(d.means, s.means);
        for (a, b) in d.log_scales.iter().flatten().zip(s.log_scales.iter().flatten()) {
            assert!((a - b).abs() <= 0.5 / 2001.0 + 1e-6);
        }
        // Rotation equals the original up to sign.
        let r = d.rotations[0];
        for (a, b) in r.iter().zip([0.5f32, -0.5, -0.5, -0.5]) {
            assert!((a - b).abs() < 1e-2, "{r:?}");
        }
        assert_eq!(d.rotations[1], [1.0, 0.0, 0.0, 0.0]);
        let o0 = 1.0 / (1.0 + (-d.opacity_logits[0] as f64).exp());
        assert!((o0 - sigmoid(2.0)).abs() <= 0.75 / 101.0);
        for (a, b) in d.sh.iter().zip(&s.sh) {
            // YCoCg step 1/51 maps to at most ~1.5 steps in RGB.
            assert!((a - b).abs() < 2.0 / 51.0, "{a} {b}");
        }
        // Opacity of 1 does not produce an infinite logit.
        let one = Splats {
            opacity_logits: vec![30.0, 30.0],
            ..s.clone()
        };
        let d1 = quantize_dequantize(&one, None, &cfg);
        assert!(d1.opacity_logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn linear_scale_domain() {
        let s = Splats {
            means: vec![[0.0; 3]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]],
            log_scales: vec![[-1.0, -9.0, 0.5]],
            opacity_logits: vec![0.0],
            sh_degree: 0,
            sh: vec![0.0; 3],
        };
        let cfg = QuantConfig {
            scale_domain: ScaleDomain::Linear,
            ..QuantConfig::from_q(0.5)
        };
        let qa = quantize_attributes(&s, None, &cfg);
        assert_eq!(qa.log_scales[0], [736, 0, 3299]); // ⌊½ + e^s · 2001⌋
        let d = qa.dequantize(&s.means);
        assert!((d.log_scales[0][0] as f64 - (736.0f64 / 2001.0).ln()).abs() < 1e-6);
        assert_eq!(d.log_scales[0][1], SCALE_MIN.ln() as f32);
    }

    #[test]
    fn ac_stats_counts() {
        // degree 1: 4 coeffs × 3 = 12 per splat, 9 AC values.
        let sh = vec![5, 5, 5, 0, 1, -2, 0, 0, 0, 3, 0, 0];
        let s = ac_stats(&sh, 4);
        assert_eq!(s.total, 9);
        assert_eq!(s.zero, 6);
        assert_eq!(s.l1_nonzero, 6);
        assert!((s.mean_abs_nonzero() - 2.0).abs() < 1e-12);
    }
}
