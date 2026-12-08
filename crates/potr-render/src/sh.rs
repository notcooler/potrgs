//! Real spherical harmonics up to degree 3, with INRIA's constants and evaluation
//! order (`computeColorFromSH` in diff-gaussian-rasterization/forward.cu).

pub const SH_C0: f64 = 0.28209479177387814;
pub const SH_C1: f64 = 0.4886025119029199;
pub const SH_C2: [f64; 5] = [
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
];
pub const SH_C3: [f64; 7] = [
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
];

/// The 16 SH basis values for a unit direction (INRIA sign conventions), so that the
/// raw colour is `sum_i basis[i] * coeff[i]`. Entries above the degree are zero.
pub fn sh_basis(degree: u32, dir: [f64; 3]) -> [f64; 16] {
    let mut b = [0.0; 16];
    b[0] = SH_C0;
    if degree == 0 {
        return b;
    }
    let [x, y, z] = dir;
    b[1] = -SH_C1 * y;
    b[2] = SH_C1 * z;
    b[3] = -SH_C1 * x;
    if degree == 1 {
        return b;
    }
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, yz, xz) = (x * y, y * z, x * z);
    b[4] = SH_C2[0] * xy;
    b[5] = SH_C2[1] * yz;
    b[6] = SH_C2[2] * (2.0 * zz - xx - yy);
    b[7] = SH_C2[3] * xz;
    b[8] = SH_C2[4] * (xx - yy);
    if degree == 2 {
        return b;
    }
    b[9] = SH_C3[0] * y * (3.0 * xx - yy);
    b[10] = SH_C3[1] * xy * z;
    b[11] = SH_C3[2] * y * (4.0 * zz - xx - yy);
    b[12] = SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
    b[13] = SH_C3[4] * x * (4.0 * zz - xx - yy);
    b[14] = SH_C3[5] * z * (xx - yy);
    b[15] = SH_C3[6] * x * (xx - 3.0 * yy);
    b
}

/// INRIA colour: max(SH(d) + 0.5, 0) per channel. `coeffs` is coefficient-major with
/// RGB innermost (`coeffs[i * 3 + ch]`), `num_sh_coeffs(degree)` coefficients.
pub fn sh_to_color(degree: u32, coeffs: &[f32], dir: [f64; 3]) -> [f64; 3] {
    let n = crate::types::num_sh_coeffs(degree);
    let c64: Vec<f64> = coeffs[..n * 3].iter().map(|&v| v as f64).collect();
    sh_to_color_f64(degree, &c64, dir)
}

/// [`sh_to_color`] with f64 coefficients.
pub fn sh_to_color_f64(degree: u32, coeffs: &[f64], dir: [f64; 3]) -> [f64; 3] {
    let basis = sh_basis(degree, dir);
    let n = crate::types::num_sh_coeffs(degree);
    let mut c = [0.0f64; 3];
    for (i, b) in basis.iter().enumerate().take(n) {
        for ch in 0..3 {
            c[ch] += b * coeffs[i * 3 + ch];
        }
    }
    // NaN stays NaN (f64::max would return 0) so callers can cull it (D-NAN).
    c.map(|v| {
        if v.is_finite() {
            (v + 0.5).max(0.0)
        } else {
            f64::NAN
        }
    })
}
