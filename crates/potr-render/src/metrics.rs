//! Image metrics matching INRIA's `utils/image_utils.psnr` and `utils/loss_utils.ssim`.
//!
//! Images are interleaved RGB `f32` in [0, 1] (callers clamp/quantize first, like
//! INRIA's metrics script, which reads 8-bit PNGs).

use rayon::prelude::*;

/// PSNR = 20 log10(1 / sqrt(MSE)) with the MSE over all pixels and channels.
/// Identical images give `f64::INFINITY`.
pub fn psnr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let se: f64 = a
        .par_iter()
        .zip(b.par_iter())
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum();
    let mse = se / a.len() as f64;
    20.0 * (1.0 / mse.sqrt()).log10()
}

/// Normalised 1D Gaussian window (INRIA `gaussian(window_size, sigma)`).
fn gaussian_window(size: usize, sigma: f64) -> Vec<f64> {
    let c = (size / 2) as f64;
    let g: Vec<f64> = (0..size)
        .map(|x| (-((x as f64 - c).powi(2)) / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f64 = g.iter().sum();
    g.into_iter().map(|v| v / s).collect()
}

/// Separable "same" convolution with zero padding (F.conv2d with padding = k/2).
fn blur(img: &[f64], w: usize, h: usize, k: &[f64]) -> Vec<f64> {
    let r = k.len() / 2;
    let mut tmp = vec![0.0; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (i, kv) in k.iter().enumerate() {
                let xx = x as isize + i as isize - r as isize;
                if xx >= 0 && (xx as usize) < w {
                    acc += kv * img[y * w + xx as usize];
                }
            }
            *out = acc;
        }
    });
    let mut out = vec![0.0; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (i, kv) in k.iter().enumerate() {
                let yy = y as isize + i as isize - r as isize;
                if yy >= 0 && (yy as usize) < h {
                    acc += kv * tmp[yy as usize * w + x];
                }
            }
            *o = acc;
        }
    });
    out
}

/// SSIM with an 11x11 Gaussian window (sigma 1.5), zero padding, C1 = 0.01²,
/// C2 = 0.03², averaged over all pixels and channels (INRIA `ssim`, size_average).
pub fn ssim(a: &[f32], b: &[f32], width: usize, height: usize) -> f64 {
    assert_eq!(a.len(), width * height * 3);
    assert_eq!(b.len(), a.len());
    let k = gaussian_window(11, 1.5);
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;
    let n = width * height;
    let mut total = 0.0;
    for ch in 0..3 {
        let x: Vec<f64> = (0..n).map(|i| a[i * 3 + ch] as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| b[i * 3 + ch] as f64).collect();
        let xx: Vec<f64> = x.iter().map(|v| v * v).collect();
        let yy: Vec<f64> = y.iter().map(|v| v * v).collect();
        let xy: Vec<f64> = x.iter().zip(&y).map(|(p, q)| p * q).collect();
        let mu1 = blur(&x, width, height, &k);
        let mu2 = blur(&y, width, height, &k);
        let s11 = blur(&xx, width, height, &k);
        let s22 = blur(&yy, width, height, &k);
        let s12 = blur(&xy, width, height, &k);
        total += (0..n)
            .into_par_iter()
            .map(|i| {
                let (m1, m2) = (mu1[i], mu2[i]);
                let sigma1 = s11[i] - m1 * m1;
                let sigma2 = s22[i] - m2 * m2;
                let sigma12 = s12[i] - m1 * m2;
                ((2.0 * m1 * m2 + C1) * (2.0 * sigma12 + C2))
                    / ((m1 * m1 + m2 * m2 + C1) * (sigma1 + sigma2 + C2))
            })
            .sum::<f64>();
    }
    total / (3 * n) as f64
}

/// Quantize to 8 bits like torchvision `save_image` (x * 255 + 0.5, clamped,
/// truncated) and back to [0, 1]. INRIA's metrics run on such PNGs.
pub fn quantize_u8(img: &[f32]) -> Vec<f32> {
    img.iter().map(|&v| to_u8(v) as f32 / 255.0).collect()
}

/// torchvision `save_image` conversion of one value.
pub fn to_u8(v: f32) -> u8 {
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Clamp to [0, 1].
pub fn clamp01(img: &[f32]) -> Vec<f32> {
    img.iter().map(|v| v.clamp(0.0, 1.0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Vec<f32>, Vec<f32>, usize, usize) {
        // Same images as the pure-Python INRIA-style reference used to get the
        // expected values below (conv2d with zero padding, 11x11 window, sigma 1.5).
        let (w, h) = (5usize, 4usize);
        let mut a = Vec::new();
        let mut b = Vec::new();
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    a.push(((x * 7 + y * 3 + c * 5) % 11) as f32 / 10.0);
                    b.push(((x * 5 + y * 2 + c * 3) % 13) as f32 / 12.0);
                }
            }
        }
        (a, b, w, h)
    }

    #[test]
    fn identical_images() {
        let (a, _, w, h) = fixture();
        assert_eq!(psnr(&a, &a), f64::INFINITY);
        assert!((ssim(&a, &a, w, h) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn known_small_case() {
        let (a, b, w, h) = fixture();
        // f32 inputs vs Python f64 inputs: agree to ~1e-7.
        assert!((ssim(&a, &b, w, h) - 0.4715274250408466).abs() < 1e-6);
        assert!((psnr(&a, &b) - 6.537013701007561).abs() < 1e-5);
        // Constant offset of 0.1 -> MSE 0.01 -> 20 dB.
        let c: Vec<f32> = a.iter().map(|v| v + 0.1).collect();
        assert!((psnr(&a, &c) - 20.0).abs() < 1e-4);
    }

    #[test]
    fn quantization_matches_torchvision() {
        assert_eq!(to_u8(0.5), 128);
        assert_eq!(to_u8(-0.2), 0);
        assert_eq!(to_u8(1.7), 255);
        assert_eq!(to_u8(0.998), 254);
        assert_eq!(quantize_u8(&[100.0 / 255.0]), vec![100.0 / 255.0]);
    }
}
