//! Host-side scene types shared by the GPU renderer, the CPU reference and I/O.

/// A 3DGS model in the INRIA parameterisation (raw, pre-activation values).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Splats {
    /// Centres µ.
    pub means: Vec<[f32; 3]>,
    /// Quaternions (w, x, y, z), not necessarily normalised (normalised at render time).
    pub rotations: Vec<[f32; 4]>,
    /// log of the per-axis scales.
    pub log_scales: Vec<[f32; 3]>,
    /// Opacity logits (opacity = sigmoid(logit)).
    pub opacity_logits: Vec<f32>,
    /// Spherical-harmonics degree (0..=3).
    pub sh_degree: u32,
    /// SH coefficients, `len() * num_sh_coeffs(sh_degree) * 3` values. Layout is INRIA's
    /// `features` tensor: coefficient-major, RGB innermost
    /// (`sh[(splat * n_coeffs + coeff) * 3 + channel]`). Coefficient 0 is the DC term.
    pub sh: Vec<f32>,
}

/// Number of SH coefficients per channel for a degree.
pub const fn num_sh_coeffs(degree: u32) -> usize {
    ((degree + 1) * (degree + 1)) as usize
}

impl Splats {
    pub fn len(&self) -> usize {
        self.means.len()
    }

    pub fn is_empty(&self) -> bool {
        self.means.is_empty()
    }

    pub fn coeffs_per_splat(&self) -> usize {
        num_sh_coeffs(self.sh_degree)
    }

    /// The splats at `indices` (in that order), e.g. the survivors of pruning.
    pub fn select(&self, indices: &[u32]) -> Splats {
        let nc = self.coeffs_per_splat() * 3;
        let mut out = Splats {
            sh_degree: self.sh_degree,
            means: Vec::with_capacity(indices.len()),
            rotations: Vec::with_capacity(indices.len()),
            log_scales: Vec::with_capacity(indices.len()),
            opacity_logits: Vec::with_capacity(indices.len()),
            sh: Vec::with_capacity(indices.len() * nc),
        };
        for &i in indices {
            let i = i as usize;
            out.means.push(self.means[i]);
            out.rotations.push(self.rotations[i]);
            out.log_scales.push(self.log_scales[i]);
            out.opacity_logits.push(self.opacity_logits[i]);
            out.sh.extend_from_slice(&self.sh[i * nc..(i + 1) * nc]);
        }
        out
    }

    /// Check that all arrays agree in length.
    pub fn validate(&self) -> anyhow::Result<()> {
        let n = self.len();
        anyhow::ensure!(self.sh_degree <= 3, "SH degree {} > 3", self.sh_degree);
        anyhow::ensure!(self.rotations.len() == n, "rotations length mismatch");
        anyhow::ensure!(self.log_scales.len() == n, "scales length mismatch");
        anyhow::ensure!(self.opacity_logits.len() == n, "opacity length mismatch");
        anyhow::ensure!(
            self.sh.len() == n * self.coeffs_per_splat() * 3,
            "SH length {} != {} * {} * 3",
            self.sh.len(),
            n,
            self.coeffs_per_splat()
        );
        Ok(())
    }
}

/// A pinhole camera (no distortion).
///
/// Pixel convention: pixel (i, j) covers [i, i+1) x [j, j+1) and its centre is at
/// (i + 0.5, j + 0.5); a camera-space point projects to `fx * x / z + cx`. With the
/// INRIA camera model, `cx = width / 2`, `cy = height / 2` (INRIA ignores COLMAP's
/// principal point, see D-INTR).
#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// World-to-camera rotation (row-major), COLMAP convention (x right, y down, z forward).
    pub rotation: [[f64; 3]; 3],
    /// World-to-camera translation.
    pub translation: [f64; 3],
}

impl Camera {
    /// Camera centre in world space: -Rᵀ t.
    pub fn center(&self) -> [f64; 3] {
        let r = &self.rotation;
        let t = &self.translation;
        let mut c = [0.0; 3];
        for (i, ci) in c.iter_mut().enumerate() {
            *ci = -(r[0][i] * t[0] + r[1][i] * t[1] + r[2][i] * t[2]);
        }
        c
    }

    /// Transform a world point to camera space.
    pub fn world_to_cam(&self, p: [f64; 3]) -> [f64; 3] {
        let r = &self.rotation;
        let t = &self.translation;
        [
            r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0],
            r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1],
            r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2],
        ]
    }

    /// tan(FoVx / 2) as INRIA defines it for a centred principal point: W / (2 fx).
    pub fn tan_fov_x(&self) -> f64 {
        self.width as f64 / (2.0 * self.fx)
    }

    /// tan(FoVy / 2) = H / (2 fy).
    pub fn tan_fov_y(&self) -> f64 {
        self.height as f64 / (2.0 * self.fy)
    }

    /// Horizontal field of view in radians (INRIA `focal2fov`).
    pub fn fov_x(&self) -> f64 {
        2.0 * self.tan_fov_x().atan()
    }

    /// Vertical field of view in radians.
    pub fn fov_y(&self) -> f64 {
        2.0 * self.tan_fov_y().atan()
    }

    /// INRIA camera model: the same field of view rendered at a new resolution,
    /// with the principal point at the image centre.
    pub fn with_inria_resolution(&self, width: u32, height: u32) -> Camera {
        let tx = self.tan_fov_x();
        let ty = self.tan_fov_y();
        Camera {
            width,
            height,
            fx: width as f64 / (2.0 * tx),
            fy: height as f64 / (2.0 * ty),
            cx: width as f64 / 2.0,
            cy: height as f64 / 2.0,
            ..self.clone()
        }
    }
}

/// Options that affect the rendered image.
#[derive(Clone, Copy, Debug)]
pub struct RenderOptions {
    /// Background colour added as `T_final * bg` (D-PK). Default black.
    pub background: [f32; 3],
    /// Near-plane culling distance (INRIA `in_frustum`: cull if z <= 0.2).
    pub near: f32,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            background: [0.0; 3],
            near: 0.2,
        }
    }
}
