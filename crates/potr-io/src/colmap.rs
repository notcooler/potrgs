//! COLMAP sparse model reader (binary and text), as used by INRIA's
//! `scene/colmap_loader.py`. Writers are provided too (used for test fixtures).

use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct ColmapCamera {
    pub id: u32,
    pub model: String,
    pub width: u64,
    pub height: u64,
    pub params: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ColmapImage {
    pub id: u32,
    /// World-to-camera rotation quaternion (w, x, y, z).
    pub qvec: [f64; 4],
    /// World-to-camera translation.
    pub tvec: [f64; 3],
    pub camera_id: u32,
    pub name: String,
}

/// COLMAP camera models: (id, name, number of params).
const MODELS: &[(i32, &str, usize)] = &[
    (0, "SIMPLE_PINHOLE", 3),
    (1, "PINHOLE", 4),
    (2, "SIMPLE_RADIAL", 4),
    (3, "RADIAL", 5),
    (4, "OPENCV", 8),
    (5, "OPENCV_FISHEYE", 8),
    (6, "FULL_OPENCV", 12),
    (7, "FOV", 5),
    (8, "SIMPLE_RADIAL_FISHEYE", 4),
    (9, "RADIAL_FISHEYE", 5),
    (10, "THIN_PRISM_FISHEYE", 12),
];

fn model_by_id(id: i32) -> Result<(&'static str, usize)> {
    MODELS
        .iter()
        .find(|m| m.0 == id)
        .map(|m| (m.1, m.2))
        .with_context(|| format!("unknown COLMAP camera model id {id}"))
}

fn model_by_name(name: &str) -> Result<(i32, usize)> {
    MODELS
        .iter()
        .find(|m| m.1 == name)
        .map(|m| (m.0, m.2))
        .with_context(|| format!("unknown COLMAP camera model '{name}'"))
}

impl ColmapCamera {
    /// (fx, fy, cx, cy) for pinhole cameras. SIMPLE_PINHOLE and PINHOLE are accepted,
    /// like INRIA. Other models are accepted only if all their distortion
    /// parameters are exactly zero (an undistorted model stored under another name);
    /// otherwise this is an error: undistort the dataset first.
    pub fn pinhole(&self) -> Result<(f64, f64, f64, f64)> {
        let p = &self.params;
        match self.model.as_str() {
            "SIMPLE_PINHOLE" => Ok((p[0], p[0], p[1], p[2])),
            "PINHOLE" => Ok((p[0], p[1], p[2], p[3])),
            "SIMPLE_RADIAL" | "RADIAL" if p[3..].iter().all(|&v| v == 0.0) => {
                log::warn!(
                    "camera {}: {} with zero distortion treated as pinhole",
                    self.id,
                    self.model
                );
                Ok((p[0], p[0], p[1], p[2]))
            }
            "OPENCV" | "FULL_OPENCV" if p[4..].iter().all(|&v| v == 0.0) => {
                log::warn!(
                    "camera {}: {} with zero distortion treated as pinhole",
                    self.id,
                    self.model
                );
                Ok((p[0], p[1], p[2], p[3]))
            }
            m => bail!(
                "camera {}: COLMAP model {m} is not supported (only PINHOLE / SIMPLE_PINHOLE; \
                 undistort the images first, e.g. with `colmap image_undistorter`)",
                self.id
            ),
        }
    }
}

/// qvec (w, x, y, z) -> rotation matrix (COLMAP `qvec2rotmat`).
pub fn qvec_to_rotmat(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * y * y - 2.0 * z * z,
            2.0 * x * y - 2.0 * w * z,
            2.0 * z * x + 2.0 * w * y,
        ],
        [
            2.0 * x * y + 2.0 * w * z,
            1.0 - 2.0 * x * x - 2.0 * z * z,
            2.0 * y * z - 2.0 * w * x,
        ],
        [
            2.0 * z * x - 2.0 * w * y,
            2.0 * y * z + 2.0 * w * x,
            1.0 - 2.0 * x * x - 2.0 * y * y,
        ],
    ]
}

// ---------------------------------------------------------------- binary

struct Bin<R: Read>(R);

impl<R: Read> Bin<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.0
            .read_exact(&mut b)
            .context("unexpected end of COLMAP binary file")?;
        Ok(b)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.bytes()?))
    }
    fn cstr(&mut self) -> Result<String> {
        let mut s = Vec::new();
        loop {
            let [c] = self.bytes::<1>()?;
            if c == 0 {
                break;
            }
            s.push(c);
        }
        String::from_utf8(s).context("image name is not UTF-8")
    }
}

pub fn read_cameras_bin(path: &Path) -> Result<BTreeMap<u32, ColmapCamera>> {
    let mut r = Bin(BufReader::new(std::fs::File::open(path)?));
    let n = r.u64()?;
    let mut cams = BTreeMap::new();
    for _ in 0..n {
        let id = r.i32()? as u32;
        let (model, np) = model_by_id(r.i32()?)?;
        let width = r.u64()?;
        let height = r.u64()?;
        let params = (0..np).map(|_| r.f64()).collect::<Result<Vec<_>>>()?;
        cams.insert(
            id,
            ColmapCamera {
                id,
                model: model.to_string(),
                width,
                height,
                params,
            },
        );
    }
    Ok(cams)
}

pub fn read_images_bin(path: &Path) -> Result<Vec<ColmapImage>> {
    let mut r = Bin(BufReader::new(std::fs::File::open(path)?));
    let n = r.u64()?;
    let mut images = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let id = r.i32()? as u32;
        let qvec = [r.f64()?, r.f64()?, r.f64()?, r.f64()?];
        let tvec = [r.f64()?, r.f64()?, r.f64()?];
        let camera_id = r.i32()? as u32;
        let name = r.cstr()?;
        let num_points = r.u64()?;
        // x, y (f64) and point3D id (i64) per 2D point.
        std::io::copy(&mut (&mut r.0).take(num_points * 24), &mut std::io::sink())?;
        images.push(ColmapImage {
            id,
            qvec,
            tvec,
            camera_id,
            name,
        });
    }
    Ok(images)
}

pub fn write_cameras_bin(path: &Path, cams: &[ColmapCamera]) -> Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    w.write_all(&(cams.len() as u64).to_le_bytes())?;
    for c in cams {
        let (mid, np) = model_by_name(&c.model)?;
        ensure!(
            c.params.len() == np,
            "wrong number of params for {}",
            c.model
        );
        w.write_all(&(c.id as i32).to_le_bytes())?;
        w.write_all(&mid.to_le_bytes())?;
        w.write_all(&c.width.to_le_bytes())?;
        w.write_all(&c.height.to_le_bytes())?;
        for p in &c.params {
            w.write_all(&p.to_le_bytes())?;
        }
    }
    w.flush()?;
    Ok(())
}

/// Write images.bin; each image gets `points_per_image` dummy 2D points.
pub fn write_images_bin(path: &Path, images: &[ColmapImage], points_per_image: u64) -> Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    w.write_all(&(images.len() as u64).to_le_bytes())?;
    for im in images {
        w.write_all(&(im.id as i32).to_le_bytes())?;
        for v in im.qvec.iter().chain(im.tvec.iter()) {
            w.write_all(&v.to_le_bytes())?;
        }
        w.write_all(&(im.camera_id as i32).to_le_bytes())?;
        w.write_all(im.name.as_bytes())?;
        w.write_all(&[0])?;
        w.write_all(&points_per_image.to_le_bytes())?;
        for k in 0..points_per_image {
            w.write_all(&(k as f64).to_le_bytes())?;
            w.write_all(&(2.0 * k as f64).to_le_bytes())?;
            w.write_all(&(-1i64).to_le_bytes())?;
        }
    }
    w.flush()?;
    Ok(())
}

// ---------------------------------------------------------------- text

pub fn read_cameras_txt(path: &Path) -> Result<BTreeMap<u32, ColmapCamera>> {
    let r = BufReader::new(std::fs::File::open(path)?);
    let mut cams = BTreeMap::new();
    for line in r.lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let e: Vec<&str> = line.split_whitespace().collect();
        ensure!(e.len() >= 4, "bad cameras.txt line: '{line}'");
        let id: u32 = e[0].parse()?;
        let model = e[1].to_string();
        let (_, np) = model_by_name(&model)?;
        let params = e[4..]
            .iter()
            .map(|v| v.parse::<f64>())
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            params.len() == np,
            "camera {id}: {model} needs {np} params, got {}",
            params.len()
        );
        cams.insert(
            id,
            ColmapCamera {
                id,
                model,
                width: e[2].parse()?,
                height: e[3].parse()?,
                params,
            },
        );
    }
    Ok(cams)
}

/// images.txt: an image line followed by a 2D-points line (possibly empty), as read by
/// INRIA `read_extrinsics_text`.
pub fn read_images_txt(path: &Path) -> Result<Vec<ColmapImage>> {
    let mut r = BufReader::new(std::fs::File::open(path)?);
    let mut images = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            break;
        }
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let e: Vec<&str> = l.split_whitespace().collect();
        ensure!(e.len() >= 10, "bad images.txt line: '{l}'");
        let f = |i: usize| -> Result<f64> { Ok(e[i].parse::<f64>()?) };
        images.push(ColmapImage {
            id: e[0].parse()?,
            qvec: [f(1)?, f(2)?, f(3)?, f(4)?],
            tvec: [f(5)?, f(6)?, f(7)?],
            camera_id: e[8].parse()?,
            // Names may contain spaces in principle; INRIA takes elems[9] only.
            name: e[9].to_string(),
        });
        // Skip the points line.
        line.clear();
        r.read_line(&mut line)?;
    }
    Ok(images)
}

pub fn write_cameras_txt(path: &Path, cams: &[ColmapCamera]) -> Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(w, "# Camera list with one line of data per camera:")?;
    writeln!(w, "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]")?;
    for c in cams {
        let params: Vec<String> = c.params.iter().map(|p| format!("{p:?}")).collect();
        writeln!(
            w,
            "{} {} {} {} {}",
            c.id,
            c.model,
            c.width,
            c.height,
            params.join(" ")
        )?;
    }
    w.flush()?;
    Ok(())
}

pub fn write_images_txt(path: &Path, images: &[ColmapImage]) -> Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(w, "# Image list with two lines of data per image:")?;
    for im in images {
        let [qw, qx, qy, qz] = im.qvec;
        let [tx, ty, tz] = im.tvec;
        writeln!(
            w,
            "{} {qw:?} {qx:?} {qy:?} {qz:?} {tx:?} {ty:?} {tz:?} {} {}",
            im.id, im.camera_id, im.name
        )?;
        // Alternate empty and non-empty points lines.
        if im.id % 2 == 0 {
            writeln!(w)?;
        } else {
            writeln!(w, "1.5 2.5 -1 3.5 4.5 7")?;
        }
    }
    w.flush()?;
    Ok(())
}

// ---------------------------------------------------------------- model dir

/// A COLMAP sparse model.
#[derive(Clone, Debug)]
pub struct SparseModel {
    pub cameras: BTreeMap<u32, ColmapCamera>,
    pub images: Vec<ColmapImage>,
}

/// Locate the sparse model directory: accepts the dataset root (containing
/// `sparse/0`), `sparse/`, or the directory holding `cameras.{bin,txt}` itself.
pub fn find_sparse_dir(dir: &Path) -> Result<PathBuf> {
    for cand in [
        dir.join("sparse").join("0"),
        dir.join("0"),
        dir.to_path_buf(),
    ] {
        if cand.join("cameras.bin").is_file() || cand.join("cameras.txt").is_file() {
            return Ok(cand);
        }
    }
    bail!(
        "no COLMAP sparse model (cameras.bin / cameras.txt) found under {}",
        dir.display()
    )
}

/// Read a sparse model, preferring the binary files like INRIA does.
pub fn read_sparse_model(dir: &Path) -> Result<SparseModel> {
    let dir = find_sparse_dir(dir)?;
    let (cameras, images) = if dir.join("cameras.bin").is_file() && dir.join("images.bin").is_file()
    {
        (
            read_cameras_bin(&dir.join("cameras.bin")).context("reading cameras.bin")?,
            read_images_bin(&dir.join("images.bin")).context("reading images.bin")?,
        )
    } else {
        (
            read_cameras_txt(&dir.join("cameras.txt")).context("reading cameras.txt")?,
            read_images_txt(&dir.join("images.txt")).context("reading images.txt")?,
        )
    };
    for im in &images {
        ensure!(
            cameras.contains_key(&im.camera_id),
            "image {} references unknown camera {}",
            im.name,
            im.camera_id
        );
    }
    Ok(SparseModel { cameras, images })
}

// ---------------------------------------------------------------- points3D

/// Point positions of a COLMAP `points3D.bin`. Record: u64 id, 3×f64 xyz, 3×u8 rgb,
/// f64 error, u64 track length, then track length × (u32 image id, u32 point2D idx).
pub fn read_points3d_bin(path: &Path) -> Result<Vec<[f64; 3]>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse_points3d_bin(&bytes).with_context(|| format!("parsing {}", path.display()))
}

/// [`read_points3d_bin`] on an in-memory buffer.
pub fn parse_points3d_bin(b: &[u8]) -> Result<Vec<[f64; 3]>> {
    fn take<'a>(b: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
        let end = pos.checked_add(n).context("points3D.bin: overflow")?;
        ensure!(end <= b.len(), "unexpected end of points3D.bin");
        let s = &b[*pos..end];
        *pos = end;
        Ok(s)
    }
    let mut pos = 0usize;
    let u64_at = |s: &[u8]| u64::from_le_bytes(s.try_into().unwrap());
    let f64_at = |s: &[u8]| f64::from_le_bytes(s.try_into().unwrap());
    let n = u64_at(take(b, &mut pos, 8)?);
    // A record is at least 51 bytes: guards the allocation against a corrupt count.
    ensure!(n <= (b.len() / 51) as u64 + 1, "points3D.bin: bad point count {n}");
    let mut pts = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let rec = take(b, &mut pos, 8 + 24 + 3 + 8 + 8)?;
        let xyz = [f64_at(&rec[8..16]), f64_at(&rec[16..24]), f64_at(&rec[24..32])];
        let track_len = u64_at(&rec[43..51]);
        let skip = usize::try_from(track_len)
            .ok()
            .and_then(|t| t.checked_mul(8))
            .context("points3D.bin: bad track length")?;
        take(b, &mut pos, skip)?;
        pts.push(xyz);
    }
    Ok(pts)
}

/// Point positions of a COLMAP `points3D.txt` (`POINT3D_ID X Y Z R G B ERROR TRACK[]`).
pub fn read_points3d_txt(path: &Path) -> Result<Vec<[f64; 3]>> {
    let f = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut pts = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let v: Vec<&str> = line.split_whitespace().collect();
        ensure!(v.len() >= 4, "points3D.txt: bad line '{line}'");
        pts.push([v[1].parse()?, v[2].parse()?, v[3].parse()?]);
    }
    Ok(pts)
}

/// The sparse model's points3D (binary preferred, like INRIA), if the model has them.
/// `dir` is anything [`find_sparse_dir`] accepts. `Ok(None)`: no sparse model or no
/// points3D file.
pub fn read_sparse_points(dir: &Path) -> Result<Option<(PathBuf, Vec<[f64; 3]>)>> {
    let Ok(dir) = find_sparse_dir(dir) else {
        return Ok(None);
    };
    let (bin, txt) = (dir.join("points3D.bin"), dir.join("points3D.txt"));
    if bin.is_file() {
        Ok(Some((bin.clone(), read_points3d_bin(&bin)?)))
    } else if txt.is_file() {
        Ok(Some((txt.clone(), read_points3d_txt(&txt)?)))
    } else {
        Ok(None)
    }
}
