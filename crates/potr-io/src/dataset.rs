//! Dataset views, INRIA resolution handling, train/test split and image loading.

use anyhow::{bail, ensure, Context, Result};
use potr_render::Camera;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::cameras_json::read_cameras_json;
use crate::colmap::{qvec_to_rotmat, read_sparse_model};

/// Width above which INRIA auto-downscales when no `-r` is given.
pub const INRIA_MAX_AUTO_WIDTH: u32 = 1600;

/// INRIA's `-r/--resolution` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolution {
    /// `-1` (default): keep the image size unless it is wider than 1600 px, in which
    /// case scale it to 1600 px wide.
    Auto,
    /// `1, 2, 4, 8`: divide the image size by this factor (Python `round`).
    Factor(u32),
    /// Any other value: target width in pixels.
    Width(u32),
}

impl Resolution {
    /// From INRIA's integer argument.
    pub fn from_arg(r: i64) -> Result<Self> {
        Ok(match r {
            -1 => Self::Auto,
            1 | 2 | 4 | 8 => Self::Factor(r as u32),
            r if r > 0 => Self::Width(r as u32),
            r => bail!("invalid resolution {r}"),
        })
    }

    /// Render size for an image of `orig_w x orig_h` pixels, exactly as INRIA
    /// `utils/camera_utils.loadCam` computes it (resolution_scale = 1).
    pub fn apply(self, orig_w: u32, orig_h: u32) -> (u32, u32) {
        let (w, h) = (orig_w as f64, orig_h as f64);
        match self {
            Self::Factor(r) => (py_round(w / r as f64) as u32, py_round(h / r as f64) as u32),
            Self::Auto | Self::Width(_) => {
                let global_down = match self {
                    Self::Auto if orig_w > INRIA_MAX_AUTO_WIDTH => w / INRIA_MAX_AUTO_WIDTH as f64,
                    Self::Auto => 1.0,
                    Self::Width(t) => w / t as f64,
                    Self::Factor(_) => unreachable!(),
                };
                let scale = global_down * 1.0;
                ((w / scale) as u32, (h / scale) as u32)
            }
        }
    }
}

/// Python 3 `round()` for non-negative values: round half to even.
pub fn py_round(v: f64) -> f64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - v.signum()
    } else {
        r
    }
}

/// INRIA image name: file name up to the first '.'.
pub fn image_name(path_or_name: &str) -> String {
    let base = path_or_name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(path_or_name);
    base.split('.').next().unwrap_or(base).to_string()
}

/// One view of a dataset: the camera at render resolution and the matching image.
#[derive(Clone, Debug)]
pub struct View {
    pub name: String,
    pub camera: Camera,
    pub image_path: Option<PathBuf>,
}

/// Train/test split.
#[derive(Clone, Debug, Default)]
pub struct Split {
    pub train: Vec<View>,
    pub test: Vec<View>,
}

/// Which views to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitKind {
    Train,
    Test,
    All,
}

impl std::str::FromStr for SplitKind {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "train" => Self::Train,
            "test" => Self::Test,
            "all" => Self::All,
            _ => bail!("split must be train, test or all"),
        })
    }
}

/// INRIA / 3DGS.zip split (D-EVAL): views sorted by image name, index % llffhold == 0
/// is a test view.
pub fn llff_split(mut views: Vec<View>, llffhold: usize) -> Split {
    views.sort_by(|a, b| a.name.cmp(&b.name));
    let mut split = Split::default();
    for (i, v) in views.into_iter().enumerate() {
        if i % llffhold == 0 {
            split.test.push(v);
        } else {
            split.train.push(v);
        }
    }
    split
}

impl Split {
    pub fn select(&self, kind: SplitKind) -> Vec<View> {
        match kind {
            SplitKind::Train => self.train.clone(),
            SplitKind::Test => self.test.clone(),
            SplitKind::All => {
                let mut all: Vec<View> = self.train.iter().chain(&self.test).cloned().collect();
                all.sort_by(|a, b| a.name.cmp(&b.name));
                all
            }
        }
    }
}

/// Map from INRIA image name to file, for every image in `dir`.
fn index_images(dir: &Path) -> Result<HashMap<String, PathBuf>> {
    let mut map = HashMap::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        if path.is_file() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                map.insert(image_name(name), path);
            }
        }
    }
    Ok(map)
}

/// Size of the image file at `path`.
pub fn image_size(path: &Path) -> Result<(u32, u32)> {
    image::image_dimensions(path).with_context(|| format!("reading size of {}", path.display()))
}

/// Camera at the size INRIA would render the given image at (same FoV, centred
/// principal point, see D-INTR). Without an image, the camera's own size is used.
fn camera_for_image(base: &Camera, image: Option<&Path>, res: Resolution) -> Result<Camera> {
    let (ow, oh) = match image {
        Some(p) => image_size(p)?,
        None => (base.width, base.height),
    };
    let (w, h) = res.apply(ow, oh);
    if res == Resolution::Auto && ow > INRIA_MAX_AUTO_WIDTH {
        log::info!(
            "{}: {}x{} wider than {INRIA_MAX_AUTO_WIDTH} px, rendered at {w}x{h} (INRIA default; pass a resolution to override)",
            base.name,
            ow,
            oh
        );
    }
    Ok(base.with_inria_resolution(w, h))
}

/// Views of a COLMAP dataset (`<root>/sparse/0`, images in `<root>/<images>`).
/// Following INRIA, the FoV comes from the COLMAP intrinsics at the COLMAP image size
/// and the render size from the image file (so `images_N` folders scale the focal
/// length accordingly). If the images folder does not exist, the COLMAP size is used.
pub fn colmap_views(root: &Path, images: &str, res: Resolution) -> Result<Vec<View>> {
    colmap_views_with_images(root, &root.join(images), res)
}

/// Like [`colmap_views`] with an explicit images directory. `sparse` may be the
/// dataset root, `sparse/` or `sparse/0`.
pub fn colmap_views_with_images(
    sparse: &Path,
    img_dir: &Path,
    res: Resolution,
) -> Result<Vec<View>> {
    let model = read_sparse_model(sparse)?;
    let index = if img_dir.is_dir() {
        Some(index_images(img_dir)?)
    } else {
        log::warn!(
            "images folder {} not found; using COLMAP image sizes",
            img_dir.display()
        );
        None
    };
    let mut views = Vec::with_capacity(model.images.len());
    for im in &model.images {
        let cam = &model.cameras[&im.camera_id];
        let (fx, fy, _cx, _cy) = cam.pinhole()?;
        let name = image_name(&im.name);
        let base = Camera {
            name: name.clone(),
            width: cam.width as u32,
            height: cam.height as u32,
            fx,
            fy,
            cx: cam.width as f64 / 2.0,
            cy: cam.height as f64 / 2.0,
            rotation: qvec_to_rotmat(im.qvec),
            translation: im.tvec,
        };
        let image_path = match &index {
            Some(index) => Some(
                index
                    .get(&name)
                    .with_context(|| format!("image '{name}' not found in {}", img_dir.display()))?
                    .clone(),
            ),
            None => None,
        };
        let camera = camera_for_image(&base, image_path.as_deref(), res)?;
        views.push(View {
            name,
            camera,
            image_path,
        });
    }
    views.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(views)
}

/// Views from an INRIA `cameras.json`, optionally matched to images in `images_dir`.
pub fn json_views(path: &Path, images_dir: Option<&Path>, res: Resolution) -> Result<Vec<View>> {
    let cams = read_cameras_json(path)?;
    let index = images_dir.map(index_images).transpose()?;
    let mut views = Vec::with_capacity(cams.len());
    for jc in &cams {
        let base = jc.to_camera();
        let image_path = match (&index, images_dir) {
            (Some(index), Some(dir)) => Some(
                index
                    .get(&jc.img_name)
                    .with_context(|| {
                        format!("image '{}' not found in {}", jc.img_name, dir.display())
                    })?
                    .clone(),
            ),
            _ => None,
        };
        let camera = camera_for_image(&base, image_path.as_deref(), res)?;
        views.push(View {
            name: jc.img_name.clone(),
            camera,
            image_path,
        });
    }
    views.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(views)
}

/// Downscale factor N of an `images_N` folder name (`images` → 1); None otherwise.
pub fn images_folder_factor(name: &str) -> Option<u32> {
    let base = name.trim_end_matches(['/', '\\']);
    let base = base.rsplit(['/', '\\']).next().unwrap_or(base);
    if base == "images" {
        return Some(1);
    }
    base.strip_prefix("images_")?
        .parse()
        .ok()
        .filter(|&n| n > 0)
}

/// Size of the files in an `images_N` folder of a full-resolution `w x h` image, for
/// datasets whose images are not available (D-NOIMG): round(w / N) with halves rounded
/// up, as the Mip-NeRF 360 release's downscaled folders were produced (garden
/// 5187x3361 → 1297x840, bicycle 4946x3286 → 1237x822).
pub fn derived_folder_size(w: u32, h: u32, factor: u32) -> (u32, u32) {
    let f = factor as f64;
    (
        (w as f64 / f + 0.5).floor() as u32,
        (h as f64 / f + 0.5).floor() as u32,
    )
}

/// Views from an INRIA `cameras.json` without images (D-NOIMG): the render size is
/// what INRIA would use for the files of the `images` folder named in `cfg_args`
/// (`images_N`: [`derived_folder_size`]), followed by the `-r` rule.
pub fn json_views_derived(path: &Path, images_folder: &str, res: Resolution) -> Result<Vec<View>> {
    let factor = images_folder_factor(images_folder).with_context(|| {
        format!("cannot derive the image size of folder '{images_folder}' (expected images or images_N)")
    })?;
    let cams = read_cameras_json(path)?;
    let mut views = Vec::with_capacity(cams.len());
    for jc in &cams {
        let base = jc.to_camera();
        let (fw, fh) = derived_folder_size(jc.width, jc.height, factor);
        let (w, h) = res.apply(fw, fh);
        views.push(View {
            name: jc.img_name.clone(),
            camera: base.with_inria_resolution(w, h),
            image_path: None,
        });
    }
    views.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(views)
}

/// Load an image as interleaved RGB f32 in [0, 1] at `width x height`.
///
/// Matches INRIA's `PILtoTorch(image.resize(resolution))`: bicubic resampling of the
/// 8-bit image when the size changes (the `image` crate's Catmull-Rom filter, which
/// like PIL widens its support when downsampling; see D-RESIZE), then /255. An alpha
/// channel multiplies the colour (INRIA's `gt_alpha_mask`), i.e. composites on black.
pub fn load_image(path: &Path, width: u32, height: u32) -> Result<Vec<f32>> {
    let img = image::open(path).with_context(|| format!("loading {}", path.display()))?;
    let has_alpha = img.color().has_alpha();
    let mut rgba = img.to_rgba8();
    if rgba.dimensions() != (width, height) {
        rgba = image::imageops::resize(
            &rgba,
            width,
            height,
            image::imageops::FilterType::CatmullRom,
        );
    }
    ensure!(rgba.dimensions() == (width, height));
    let mut out = Vec::with_capacity((width * height * 3) as usize);
    for p in rgba.pixels() {
        let a = if has_alpha { p[3] as f32 / 255.0 } else { 1.0 };
        for ch in 0..3 {
            out.push(p[ch] as f32 / 255.0 * a);
        }
    }
    Ok(out)
}

/// Save interleaved RGB f32 as an 8-bit PNG (torchvision `save_image` rounding).
pub fn save_png(path: &Path, rgb: &[f32], width: u32, height: u32) -> Result<()> {
    let bytes: Vec<u8> = rgb
        .iter()
        .map(|&v| potr_render::metrics::to_u8(v))
        .collect();
    image::save_buffer(path, &bytes, width, height, image::ColorType::Rgb8)
        .with_context(|| format!("writing {}", path.display()))
}
