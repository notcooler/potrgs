//! Deterministic synthetic scenes for tests (here and in later milestones).

use crate::types::{num_sh_coeffs, Camera, Splats};

/// SplitMix64-based generator; tiny and dependency-free so scenes are reproducible
/// across crates.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Parameters of a random scene placed in front of a camera at the origin looking
/// down +z.
#[derive(Clone, Debug)]
pub struct SceneParams {
    pub num_splats: usize,
    pub sh_degree: u32,
    /// Splat centres: x in [-xy_extent.0, xy_extent.0], y likewise, z in depth range.
    pub xy_extent: (f64, f64),
    pub depth: (f64, f64),
    /// Range of the (linear) scales.
    pub scale: (f64, f64),
    /// Mean and std of the opacity logits.
    pub opacity_logit: (f64, f64),
    /// Std of the DC coefficient and of the higher-order coefficients.
    pub sh_std: (f64, f64),
}

impl Default for SceneParams {
    fn default() -> Self {
        Self {
            num_splats: 200,
            sh_degree: 3,
            xy_extent: (2.5, 2.0),
            depth: (2.0, 8.0),
            scale: (0.03, 0.4),
            opacity_logit: (0.0, 2.0),
            sh_std: (0.8, 0.25),
        }
    }
}

pub fn random_splats(params: &SceneParams, seed: u64) -> Splats {
    let mut rng = Rng::new(seed);
    let n = params.num_splats;
    let nc = num_sh_coeffs(params.sh_degree);
    let mut s = Splats {
        sh_degree: params.sh_degree,
        ..Default::default()
    };
    for _ in 0..n {
        let z = rng.range(params.depth.0, params.depth.1);
        // Spread with depth so the scene fills the view.
        let f = z / params.depth.1;
        s.means.push([
            (rng.range(-params.xy_extent.0, params.xy_extent.0) * f) as f32,
            (rng.range(-params.xy_extent.1, params.xy_extent.1) * f) as f32,
            z as f32,
        ]);
        s.rotations.push([
            rng.normal() as f32,
            rng.normal() as f32,
            rng.normal() as f32,
            rng.normal() as f32,
        ]);
        s.log_scales.push([
            rng.range(params.scale.0, params.scale.1).ln() as f32,
            rng.range(params.scale.0, params.scale.1).ln() as f32,
            rng.range(params.scale.0, params.scale.1).ln() as f32,
        ]);
        s.opacity_logits
            .push((params.opacity_logit.0 + params.opacity_logit.1 * rng.normal()) as f32);
        for c in 0..nc {
            let std = if c == 0 {
                params.sh_std.0
            } else {
                params.sh_std.1
            };
            for _ in 0..3 {
                s.sh.push((std * rng.normal()) as f32);
            }
        }
    }
    s
}

/// A camera at the origin looking down +z with a centred principal point.
pub fn front_camera(width: u32, height: u32, focal: f64) -> Camera {
    Camera {
        name: "front".into(),
        width,
        height,
        fx: focal,
        fy: focal,
        cx: width as f64 / 2.0,
        cy: height as f64 / 2.0,
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.0; 3],
    }
}

/// Rotation matrix from a unit axis and angle (Rodrigues).
pub fn axis_angle(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [x, y, z] = axis.map(|v| v / n);
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

/// A camera whose centre is `center` and whose world-to-camera rotation is `rotation`.
#[allow(clippy::too_many_arguments)]
pub fn camera_at(
    width: u32,
    height: u32,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    rotation: [[f64; 3]; 3],
    center: [f64; 3],
) -> Camera {
    // t = -R c
    let mut t = [0.0; 3];
    for (i, ti) in t.iter_mut().enumerate() {
        *ti =
            -(rotation[i][0] * center[0] + rotation[i][1] * center[1] + rotation[i][2] * center[2]);
    }
    Camera {
        name: "custom".into(),
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        rotation,
        translation: t,
    }
}
