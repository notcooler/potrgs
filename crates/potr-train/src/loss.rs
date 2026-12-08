//! INRIA's training loss L = (1 − λ)·L1 + λ·(1 − SSIM) with λ = 0.2 and its exact
//! gradient with respect to the rendered image (milestone 6, D-SSIMGRAD).
//!
//! L1 is `torch.abs(render − gt).mean()` (gradient sign(render − gt)/n, 0 at ties, as
//! torch's `abs` backward). SSIM is INRIA's `utils/loss_utils.ssim`: per channel, an
//! 11×11 Gaussian window (σ = 1.5) applied as `F.conv2d(padding = 5)` (zero padding),
//! C1 = 0.01², C2 = 0.03², the SSIM map averaged over all channels and pixels. Only the
//! render receives a gradient (the ground truth is constant). Computed on the CPU in
//! f64 (rayon), separable; INRIA computes it in f32 on the GPU.

use rayon::prelude::*;

const C1: f64 = 0.01 * 0.01;
const C2: f64 = 0.03 * 0.03;
const WINDOW: usize = 11;
const SIGMA: f64 = 1.5;

/// Normalised 1D Gaussian window (INRIA `gaussian(11, 1.5)`).
fn window() -> [f64; WINDOW] {
    let c = (WINDOW / 2) as f64;
    let g: [f64; WINDOW] =
        std::array::from_fn(|x| (-((x as f64 - c).powi(2)) / (2.0 * SIGMA * SIGMA)).exp());
    let s: f64 = g.iter().sum();
    g.map(|v| v / s)
}

/// Separable "same" convolution of a planar w×h image with zero padding. The kernel is
/// symmetric, so this operator is self-adjoint (it is its own transpose).
fn blur(img: &[f64], w: usize, h: usize, k: &[f64; WINDOW]) -> Vec<f64> {
    let r = WINDOW / 2;
    let mut tmp = vec![0.0; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let src = &img[y * w..(y + 1) * w];
        for (x, out) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            if x >= r && x + r < w {
                // Interior: fixed 11 taps (same order of summation as the border path).
                let s = &src[x - r..x + r + 1];
                for t in 0..WINDOW {
                    acc += k[t] * s[t];
                }
            } else {
                let lo = x.saturating_sub(r);
                let hi = (x + r).min(w - 1);
                for xx in lo..=hi {
                    acc += k[xx + r - x] * src[xx];
                }
            }
            *out = acc;
        }
    });
    let mut out = vec![0.0; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(h - 1);
        for yy in lo..=hi {
            let kv = k[yy + r - y];
            let src = &tmp[yy * w..(yy + 1) * w];
            for (o, s) in row.iter_mut().zip(src) {
                *o += kv * s;
            }
        }
    });
    out
}

/// SSIM map sum and the gradient of the summed map / `total` for one channel.
fn ssim_channel(
    x: &[f32],
    y: &[f32],
    ch: usize,
    w: usize,
    h: usize,
    total: f64,
) -> (f64, Vec<f64>) {
    let n = w * h;
    let k = window();
    let xc: Vec<f64> = (0..n).into_par_iter().map(|i| x[i * 3 + ch] as f64).collect();
    let yc: Vec<f64> = (0..n).into_par_iter().map(|i| y[i * 3 + ch] as f64).collect();
    let xx: Vec<f64> = xc.par_iter().map(|v| v * v).collect();
    let yy: Vec<f64> = yc.par_iter().map(|v| v * v).collect();
    let xy: Vec<f64> = xc.par_iter().zip(&yc).map(|(a, b)| a * b).collect();
    let m: Vec<Vec<f64>> = [&xc, &yc, &xx, &yy, &xy]
        .par_iter()
        .map(|s| blur(s, w, h, &k))
        .collect();
    let (mu1, mu2, e11, e22, e12) = (&m[0], &m[1], &m[2], &m[3], &m[4]);
    // Per pixel: the map value and its partials w.r.t. mu1, E[x²], E[xy] (/ total).
    let mut g_mu1 = vec![0.0; n];
    let mut g_e11 = vec![0.0; n];
    let mut g_e12 = vec![0.0; n];
    let fs: Vec<f64> = g_mu1
        .par_iter_mut()
        .zip(g_e11.par_iter_mut())
        .zip(g_e12.par_iter_mut())
        .enumerate()
        .map(|(i, ((gm, g11), g12))| {
            let (m1, m2) = (mu1[i], mu2[i]);
            let s1 = e11[i] - m1 * m1;
            let s2 = e22[i] - m2 * m2;
            let s12 = e12[i] - m1 * m2;
            let a1 = 2.0 * m1 * m2 + C1;
            let a2 = 2.0 * s12 + C2;
            let b1 = m1 * m1 + m2 * m2 + C1;
            let b2 = s1 + s2 + C2;
            let f = a1 * a2 / (b1 * b2);
            let d_mu1 = 2.0 * m2 * (a2 - a1) / (b1 * b2) - 2.0 * m1 * f * (1.0 / b1 - 1.0 / b2);
            *gm = d_mu1 / total;
            *g11 = -f / b2 / total;
            *g12 = 2.0 * a1 / (b1 * b2) / total;
            f
        })
        .collect();
    let sum = fs.par_iter().sum::<f64>();
    let g: Vec<Vec<f64>> = [&g_mu1, &g_e11, &g_e12]
        .par_iter()
        .map(|s| blur(s, w, h, &k))
        .collect();
    let grad = (0..n)
        .into_par_iter()
        .map(|i| g[0][i] + 2.0 * xc[i] * g[1][i] + yc[i] * g[2][i])
        .collect();
    (sum, grad)
}

/// SSIM (INRIA `ssim`, mean over channels and pixels) of `x` against `y` and its
/// gradient with respect to `x`. Images are interleaved RGB, w×h.
pub fn ssim_with_grad(x: &[f32], y: &[f32], w: usize, h: usize) -> (f64, Vec<f64>) {
    let n = w * h;
    assert_eq!(x.len(), n * 3);
    assert_eq!(y.len(), n * 3);
    let total = (3 * n) as f64;
    let per: Vec<(f64, Vec<f64>)> = (0..3)
        .into_par_iter()
        .map(|ch| ssim_channel(x, y, ch, w, h, total))
        .collect();
    let sum = per[0].0 + per[1].0 + per[2].0;
    let grad = (0..3 * n)
        .into_par_iter()
        .map(|j| per[j % 3].1[j / 3])
        .collect();
    (sum / total, grad)
}

/// Loss value, its parts and dL/drender (interleaved RGB, f32 for the GPU backward).
#[derive(Clone, Debug)]
pub struct LossOutput {
    pub loss: f64,
    pub l1: f64,
    pub ssim: f64,
    pub grad: Vec<f32>,
}

/// L = (1 − λ)·L1 + λ·(1 − SSIM) (INRIA train.py with `lambda_dssim` = λ).
pub fn l1_dssim(render: &[f32], gt: &[f32], w: usize, h: usize, lambda_dssim: f64) -> LossOutput {
    let n = render.len();
    assert_eq!(gt.len(), n);
    let l1 = render
        .par_iter()
        .zip(gt.par_iter())
        .map(|(&a, &b)| (a as f64 - b as f64).abs())
        .sum::<f64>()
        / n as f64;
    let (s, sgrad) = ssim_with_grad(render, gt, w, h);
    let wl1 = (1.0 - lambda_dssim) / n as f64;
    let grad: Vec<f32> = render
        .par_iter()
        .zip(gt.par_iter())
        .zip(sgrad.par_iter())
        .map(|((&a, &b), &gs)| {
            let d = a as f64 - b as f64;
            let sign = if d > 0.0 {
                1.0
            } else if d < 0.0 {
                -1.0
            } else {
                0.0
            };
            (wl1 * sign - lambda_dssim * gs) as f32
        })
        .collect();
    LossOutput {
        loss: (1.0 - lambda_dssim) * l1 + lambda_dssim * (1.0 - s),
        l1,
        ssim: s,
        grad,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, seed: u64) -> Vec<f32> {
        let mut rng = potr_render::synthetic::Rng::new(seed);
        (0..w * h * 3).map(|_| rng.uniform() as f32).collect()
    }

    #[test]
    fn ssim_matches_metrics_module() {
        let (w, h) = (23, 17);
        let a = image(w, h, 1);
        let b = image(w, h, 2);
        let (s, _) = ssim_with_grad(&a, &b, w, h);
        let r = potr_render::metrics::ssim(&a, &b, w, h);
        assert!((s - r).abs() < 1e-12, "{s} vs {r}");
        let (s1, _) = ssim_with_grad(&a, &a, w, h);
        assert!((s1 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn ssim_gradient_matches_finite_differences() {
        // Small images with structure (smooth + noise) so that sigma terms matter;
        // also wider than the window in one direction and narrower in the other.
        for &(w, h) in &[(19usize, 13usize), (7, 25)] {
            let mut a = image(w, h, 3);
            let b = image(w, h, 4);
            for (i, v) in a.iter_mut().enumerate() {
                *v = 0.5 * *v + 0.5 * b[i];
            }
            let (_, g) = ssim_with_grad(&a, &b, w, h);
            // f64 central differences on an f64 copy of the input.
            let k = window();
            let ssim64 = |x: &[f64]| -> f64 {
                let n = w * h;
                let mut tot = 0.0;
                for ch in 0..3 {
                    let xc: Vec<f64> = (0..n).map(|i| x[i * 3 + ch]).collect();
                    let yc: Vec<f64> = (0..n).map(|i| b[i * 3 + ch] as f64).collect();
                    let m1 = blur(&xc, w, h, &k);
                    let m2 = blur(&yc, w, h, &k);
                    let e11 = blur(&xc.iter().map(|v| v * v).collect::<Vec<_>>(), w, h, &k);
                    let e22 = blur(&yc.iter().map(|v| v * v).collect::<Vec<_>>(), w, h, &k);
                    let e12 =
                        blur(&xc.iter().zip(&yc).map(|(p, q)| p * q).collect::<Vec<_>>(), w, h, &k);
                    for i in 0..n {
                        let s1 = e11[i] - m1[i] * m1[i];
                        let s2 = e22[i] - m2[i] * m2[i];
                        let s12 = e12[i] - m1[i] * m2[i];
                        tot += ((2.0 * m1[i] * m2[i] + C1) * (2.0 * s12 + C2))
                            / ((m1[i] * m1[i] + m2[i] * m2[i] + C1) * (s1 + s2 + C2));
                    }
                }
                tot / (3 * n) as f64
            };
            let mut x: Vec<f64> = a.iter().map(|&v| v as f64).collect();
            let hstep = 1e-5;
            let mut max_rel = 0.0f64;
            let gmax = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for i in 0..x.len() {
                let x0 = x[i];
                x[i] = x0 + hstep;
                let p = ssim64(&x);
                x[i] = x0 - hstep;
                let m = ssim64(&x);
                x[i] = x0;
                let fd = (p - m) / (2.0 * hstep);
                max_rel = max_rel.max((fd - g[i]).abs() / (fd.abs() + 1e-3 * gmax));
            }
            // Central differences of the f64 SSIM are good to ~1e-11 absolute here
            // (rounding at small steps, the 1/B2 curvature at large ones): ~1e-6 rel.
            assert!(max_rel < 1e-5, "{w}x{h}: max rel err {max_rel:.3e}");
        }
    }

    #[test]
    fn loss_combines_l1_and_ssim() {
        let (w, h) = (16, 12);
        let a = image(w, h, 5);
        let b = image(w, h, 6);
        let lo = l1_dssim(&a, &b, w, h, 0.2);
        let (s, sg) = ssim_with_grad(&a, &b, w, h);
        let l1: f64 = a.iter().zip(&b).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>()
            / a.len() as f64;
        assert!((lo.loss - (0.8 * l1 + 0.2 * (1.0 - s))).abs() < 1e-12);
        let n = a.len() as f64;
        for i in 0..a.len() {
            let sign = (a[i] as f64 - b[i] as f64).signum();
            let want = 0.8 * sign / n - 0.2 * sg[i];
            assert!((lo.grad[i] as f64 - want).abs() <= 1e-7 * want.abs().max(1e-9));
        }
    }
}
