//! Colour model of the SH coefficients (D-YCOCG). The transform is linear and applied to
//! every coefficient (DC and AC); the +0.5 offset is applied only after evaluation.
//!
//! Y = R/4 + G/2 + B/4, Co = R/2 − B/2, Cg = −R/4 + G/2 − B/4;
//! R = Y + Co − Cg, G = Y + Cg, B = Y − Co − Cg.

/// The colour model SH coefficients are compacted and quantized in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorModel {
    /// Luminance–chrominance (paper default, D-YCOCG).
    #[default]
    YCoCg,
    /// INRIA's RGB coefficients unchanged (Table III "+SH compaction" row).
    Rgb,
}

impl std::str::FromStr for ColorModel {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "ycocg" => Ok(Self::YCoCg),
            "rgb" => Ok(Self::Rgb),
            _ => anyhow::bail!("unknown colour model '{s}' (ycocg | rgb)"),
        }
    }
}

impl std::fmt::Display for ColorModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::YCoCg => "ycocg",
            Self::Rgb => "rgb",
        })
    }
}

#[inline]
pub fn rgb_to_ycocg([r, g, b]: [f64; 3]) -> [f64; 3] {
    [
        0.25 * r + 0.5 * g + 0.25 * b,
        0.5 * r - 0.5 * b,
        -0.25 * r + 0.5 * g - 0.25 * b,
    ]
}

#[inline]
pub fn ycocg_to_rgb([y, co, cg]: [f64; 3]) -> [f64; 3] {
    [y + co - cg, y + cg, y - co - cg]
}

/// RGB coefficient triple → working colour model.
#[inline]
pub fn rgb_to(model: ColorModel, c: [f64; 3]) -> [f64; 3] {
    match model {
        ColorModel::YCoCg => rgb_to_ycocg(c),
        ColorModel::Rgb => c,
    }
}

/// Working colour model triple → RGB.
#[inline]
pub fn to_rgb(model: ColorModel, c: [f64; 3]) -> [f64; 3] {
    match model {
        ColorModel::YCoCg => ycocg_to_rgb(c),
        ColorModel::Rgb => c,
    }
}

/// Convert interleaved RGB SH (`[.., r, g, b, ..]`) to `model`.
pub fn to_working(rgb: &[f32], model: ColorModel) -> Vec<f32> {
    map_triples(rgb, |c| rgb_to(model, c))
}

/// Convert interleaved SH in `model` back to RGB.
pub fn from_working(sh: &[f32], model: ColorModel) -> Vec<f32> {
    map_triples(sh, |c| to_rgb(model, c))
}

fn map_triples(v: &[f32], f: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<f32> {
    assert_eq!(v.len() % 3, 0);
    let mut out = Vec::with_capacity(v.len());
    for t in v.chunks_exact(3) {
        let c = f([t[0] as f64, t[1] as f64, t[2] as f64]);
        out.extend(c.map(|x| x as f32));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ycocg_round_trip() {
        for c in [[1.0, 0.0, 0.0], [0.2, -0.7, 3.5], [0.0, 1.0, 0.0], [-1.0, 2.0, 0.5]] {
            let back = ycocg_to_rgb(rgb_to_ycocg(c));
            for i in 0..3 {
                assert!((back[i] - c[i]).abs() < 1e-14);
            }
        }
        // Grey has zero chroma.
        let g = rgb_to_ycocg([0.3, 0.3, 0.3]);
        assert!((g[0] - 0.3).abs() < 1e-15 && g[1].abs() < 1e-15 && g[2].abs() < 1e-15);
        let v: Vec<f32> = (0..48).map(|i| (i as f32 * 0.37).sin()).collect();
        let back = from_working(&to_working(&v, ColorModel::YCoCg), ColorModel::YCoCg);
        for (a, b) in back.iter().zip(&v) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(to_working(&v, ColorModel::Rgb), v);
    }
}
