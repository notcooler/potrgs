//! INRIA `cameras.json` (written by `scene/__init__.py` via `camera_to_JSON`).
//!
//! Each entry stores the camera-to-world rotation (`rotation`, row-major) and the
//! camera centre (`position`), the original image size and the focal lengths in
//! pixels at that size.

use anyhow::{Context, Result};
use potr_render::Camera;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JsonCamera {
    pub id: i64,
    pub img_name: String,
    pub width: u32,
    pub height: u32,
    pub position: [f64; 3],
    pub rotation: [[f64; 3]; 3],
    pub fx: f64,
    pub fy: f64,
}

impl JsonCamera {
    /// Convert to a world-to-camera [`Camera`] at the stored resolution, principal point
    /// at the image centre (INRIA).
    pub fn to_camera(&self) -> Camera {
        let c2w = &self.rotation;
        let mut r = [[0.0; 3]; 3];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = c2w[j][i];
            }
        }
        let p = &self.position;
        let mut t = [0.0; 3];
        for (i, ti) in t.iter_mut().enumerate() {
            *ti = -(r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2]);
        }
        Camera {
            name: self.img_name.clone(),
            width: self.width,
            height: self.height,
            fx: self.fx,
            fy: self.fy,
            cx: self.width as f64 / 2.0,
            cy: self.height as f64 / 2.0,
            rotation: r,
            translation: t,
        }
    }

    /// Inverse of [`to_camera`] (for fixtures and exporting).
    pub fn from_camera(id: i64, cam: &Camera) -> Self {
        let r = &cam.rotation;
        let mut c2w = [[0.0; 3]; 3];
        for (i, row) in c2w.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = r[j][i];
            }
        }
        Self {
            id,
            img_name: cam.name.clone(),
            width: cam.width,
            height: cam.height,
            position: cam.center(),
            rotation: c2w,
            fx: cam.fx,
            fy: cam.fy,
        }
    }
}

pub fn read_cameras_json(path: &Path) -> Result<Vec<JsonCamera>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

pub fn write_cameras_json(path: &Path, cams: &[JsonCamera]) -> Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(cams)?)?;
    Ok(())
}
