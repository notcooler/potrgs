//! `.potr` bitstream: serialization, zstd and the decoder (POTR Sec. IV-E; D-INTW,
//! D-DCDIFF, D-ZSTD, D-BITSTREAM).
//!
//! Layout (all little-endian):
//!
//! ```text
//! header   magic "POTR", u32 version, u32 flags (bit 0: payload is zstd),
//!          u8 colour model (0 RGB, 1 YCoCg), u8 SH degree, u8 octree max depth,
//!          u8 scale domain (0 log, 1 linear),
//!          u64 #splats, f64 SF_SH, SF_opacity, SF_rotation, SF_scale,
//!          f64 octree centre x, y, z, f64 octree half edge,
//!          u64 occupancy bytes, u64 count bytes, u64 raw payload bytes,
//!          u64 stored payload bytes, u16 #planes, u8 width[#planes]
//! payload  zstd frame (or raw) over the property streams, in this order:
//!          octree occupancy, octree counts, opacity, scale (3 planes), rotation
//!          (x, y, z planes), DC (3 planes, delta-coded), AC (channel-major: channel 0
//!          coefficients 1..n, channel 1, channel 2)
//! ```
//!
//! Every component plane is a fixed-width (1, 2 or 4 byte) signed integer array, the
//! smallest width that holds all its values (D-INTW). DC is delta-coded per channel
//! against the previous splat in octree order, with wrapping i32 arithmetic (D-DCDIFF).

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;

use crate::color::ColorModel;
use crate::octree::{decode_positions, Octree, OctreeBounds};
use crate::quant::{QuantConfig, QuantizedAttributes, ScaleDomain};
use potr_render::{num_sh_coeffs, Splats};

pub const MAGIC: &[u8; 4] = b"POTR";
pub const VERSION: u32 = 1;
/// zstd level (D-ZSTD).
pub const DEFAULT_ZSTD_LEVEL: i32 = 22;

/// The property groups of Table IV (the octree's count varints belong to Position).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Property {
    Position,
    Opacity,
    Scale,
    Rotation,
    Dc,
    Ac,
}

impl Property {
    pub const ALL: [Property; 6] = [
        Property::Position,
        Property::Opacity,
        Property::Scale,
        Property::Rotation,
        Property::Dc,
        Property::Ac,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Property::Position => "position",
            Property::Opacity => "opacity",
            Property::Scale => "scale",
            Property::Rotation => "rotation",
            Property::Dc => "dc",
            Property::Ac => "ac",
        }
    }
}

/// Smallest width in bytes (1, 2 or 4) of a signed integer plane.
pub fn plane_width(v: &[i32]) -> u8 {
    let (lo, hi) = v
        .iter()
        .fold((0i32, 0i32), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    if lo >= i8::MIN as i32 && hi <= i8::MAX as i32 {
        1
    } else if lo >= i16::MIN as i32 && hi <= i16::MAX as i32 {
        2
    } else {
        4
    }
}

fn write_plane(out: &mut Vec<u8>, v: &[i32], w: u8) {
    match w {
        1 => out.extend(v.iter().map(|&x| x as i8 as u8)),
        2 => {
            for &x in v {
                out.extend_from_slice(&(x as i16).to_le_bytes());
            }
        }
        _ => {
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

fn read_plane(buf: &[u8], pos: &mut usize, n: usize, w: u8) -> Result<Vec<i32>> {
    let bytes = n
        .checked_mul(w as usize)
        .context("plane size overflow")?;
    let end = pos.checked_add(bytes).context("plane size overflow")?;
    let s = buf.get(*pos..end).context("payload truncated")?;
    *pos = end;
    Ok(match w {
        1 => s.iter().map(|&b| b as i8 as i32).collect(),
        2 => s
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as i32)
            .collect(),
        4 => s
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        _ => bail!("bad plane width {w}"),
    })
}

/// Quantized attributes in octree order (`order[i]` = source index of splat i).
pub fn permute(qa: &QuantizedAttributes, order: &[u32]) -> QuantizedAttributes {
    let nc = num_sh_coeffs(qa.sh_degree) * 3;
    let mut sh = Vec::with_capacity(order.len() * nc);
    for &k in order {
        let k = k as usize;
        sh.extend_from_slice(&qa.sh[k * nc..(k + 1) * nc]);
    }
    QuantizedAttributes {
        cfg: qa.cfg,
        sh_degree: qa.sh_degree,
        opacity: order.iter().map(|&k| qa.opacity[k as usize]).collect(),
        log_scales: order.iter().map(|&k| qa.log_scales[k as usize]).collect(),
        rotations: order.iter().map(|&k| qa.rotations[k as usize]).collect(),
        sh,
    }
}

#[derive(Clone, Copy)]
enum Plane {
    Opacity,
    Scale(usize),
    Rotation(usize),
    /// Delta-coded DC of a channel.
    Dc(usize),
    /// (channel, coefficient ≥ 1).
    Ac(usize, usize),
}

impl Plane {
    fn property(self) -> Property {
        match self {
            Plane::Opacity => Property::Opacity,
            Plane::Scale(_) => Property::Scale,
            Plane::Rotation(_) => Property::Rotation,
            Plane::Dc(_) => Property::Dc,
            Plane::Ac(..) => Property::Ac,
        }
    }
}

/// The component planes in stream order: opacity (1), scale (3), rotation (3),
/// DC (3, delta-coded), AC (3 × (n_coeffs − 1), channel-major).
fn plane_list(sh_degree: u32) -> Vec<Plane> {
    let nc = num_sh_coeffs(sh_degree);
    let mut p = vec![Plane::Opacity];
    p.extend((0..3).map(Plane::Scale));
    p.extend((0..3).map(Plane::Rotation));
    p.extend((0..3).map(Plane::Dc));
    for ch in 0..3 {
        p.extend((1..nc).map(|k| Plane::Ac(ch, k)));
    }
    p
}

fn plane_values(qa: &QuantizedAttributes, plane: Plane) -> Vec<i32> {
    let nc = num_sh_coeffs(qa.sh_degree);
    let n = qa.opacity.len();
    match plane {
        Plane::Opacity => qa.opacity.clone(),
        Plane::Scale(a) => qa.log_scales.iter().map(|s| s[a]).collect(),
        Plane::Rotation(a) => qa.rotations.iter().map(|r| r[a]).collect(),
        Plane::Dc(ch) => {
            let mut prev = 0i32;
            (0..n)
                .map(|i| {
                    let x = qa.sh[i * nc * 3 + ch];
                    let d = x.wrapping_sub(prev);
                    prev = x;
                    d
                })
                .collect()
        }
        Plane::Ac(ch, k) => (0..n).map(|i| qa.sh[(i * nc + k) * 3 + ch]).collect(),
    }
}

/// The uncompressed property streams of an encoded model.
#[derive(Clone, Debug)]
pub struct Streams {
    pub num_splats: u64,
    pub cfg: QuantConfig,
    pub sh_degree: u32,
    pub bounds: OctreeBounds,
    pub max_depth: u32,
    pub occupancy: Vec<u8>,
    pub counts: Vec<u8>,
    pub widths: Vec<u8>,
    /// Serialized planes, per property, in stream order (Position excluded).
    pub props: Vec<(Property, Vec<u8>)>,
}

impl Streams {
    /// Serialize `qa_ordered` (attributes already in octree order, see [`permute`]).
    pub fn new(octree: &Octree, qa_ordered: &QuantizedAttributes) -> Self {
        Self::with_min_width(octree, qa_ordered, 1)
    }

    /// As [`Streams::new`], with every plane at least `min_width` bytes wide
    /// (1, 2 or 4; D-INTW calibration knob).
    pub fn with_min_width(octree: &Octree, qa_ordered: &QuantizedAttributes, min_width: u8) -> Self {
        let planes: Vec<(Property, u8, Vec<u8>)> = plane_list(qa_ordered.sh_degree)
            .into_par_iter()
            .map(|pl| {
                let v = plane_values(qa_ordered, pl);
                let w = plane_width(&v).max(min_width);
                let mut b = Vec::with_capacity(v.len() * w as usize);
                write_plane(&mut b, &v, w);
                (pl.property(), w, b)
            })
            .collect();
        let mut widths = Vec::with_capacity(planes.len());
        let mut props: Vec<(Property, Vec<u8>)> = Vec::new();
        for (prop, w, b) in planes {
            widths.push(w);
            if props.last().is_none_or(|(p, _)| *p != prop) {
                props.push((prop, Vec::new()));
            }
            props.last_mut().unwrap().1.extend_from_slice(&b);
        }
        Self {
            num_splats: qa_ordered.opacity.len() as u64,
            cfg: qa_ordered.cfg,
            sh_degree: qa_ordered.sh_degree,
            bounds: octree.bounds,
            max_depth: octree.max_depth,
            occupancy: octree.occupancy.clone(),
            counts: octree.counts.clone(),
            widths,
            props,
        }
    }

    /// Raw (uncompressed) size of each property's stream(s).
    pub fn raw_size(&self, p: Property) -> usize {
        match p {
            Property::Position => self.occupancy.len() + self.counts.len(),
            _ => self
                .props
                .iter()
                .filter(|(q, _)| *q == p)
                .map(|(_, b)| b.len())
                .sum(),
        }
    }

    /// Uncompressed payload size.
    pub fn payload_len(&self) -> usize {
        Property::ALL.iter().map(|&p| self.raw_size(p)).sum()
    }

    /// The payload (all streams concatenated), optionally without one property.
    pub fn payload(&self, without: Option<Property>) -> Vec<u8> {
        let mut out = Vec::new();
        if without != Some(Property::Position) {
            out.extend_from_slice(&self.occupancy);
            out.extend_from_slice(&self.counts);
        }
        for (p, b) in &self.props {
            if without != Some(*p) {
                out.extend_from_slice(b);
            }
        }
        out
    }

    fn header(&self, zstd: bool, raw_len: usize, stored_len: usize) -> Vec<u8> {
        let mut h = Vec::with_capacity(128 + self.widths.len());
        h.extend_from_slice(MAGIC);
        h.extend_from_slice(&VERSION.to_le_bytes());
        h.extend_from_slice(&(zstd as u32).to_le_bytes());
        h.push(match self.cfg.color {
            ColorModel::Rgb => 0,
            ColorModel::YCoCg => 1,
        });
        h.push(self.sh_degree as u8);
        h.push(self.max_depth as u8);
        h.push(match self.cfg.scale_domain {
            ScaleDomain::Log => 0,
            ScaleDomain::Linear => 1,
        });
        h.extend_from_slice(&self.num_splats.to_le_bytes());
        for v in [
            self.cfg.sf_sh,
            self.cfg.sf_opacity,
            self.cfg.sf_rotation,
            self.cfg.sf_scale,
            self.bounds.centre[0],
            self.bounds.centre[1],
            self.bounds.centre[2],
            self.bounds.half,
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            self.occupancy.len() as u64,
            self.counts.len() as u64,
            raw_len as u64,
            stored_len as u64,
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        h.extend_from_slice(&(self.widths.len() as u16).to_le_bytes());
        h.extend_from_slice(&self.widths);
        h
    }

    /// The complete `.potr` file. `zstd_level = None` stores the payload uncompressed
    /// (Table III "+Serialization & Quantization").
    pub fn to_bytes(&self, zstd_level: Option<i32>, zp: ZstdParams) -> Result<Vec<u8>> {
        let raw = self.payload(None);
        let stored = match zstd_level {
            Some(l) => zstd_compress(&raw, l, zp)?,
            None => raw.clone(),
        };
        let mut out = self.header(zstd_level.is_some(), raw.len(), stored.len());
        out.extend_from_slice(&stored);
        Ok(out)
    }

    /// Header size in bytes.
    pub fn header_len(&self) -> usize {
        self.header(false, 0, 0).len()
    }
}

/// How the zstd frame is produced (D-ZSTD). Both give standard frames that the same
/// decoder reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZstdMode {
    /// One-shot `bulk` API (`ZSTD_compress2`-style with the source size known). Default.
    #[default]
    Bulk,
    /// Streaming encoder with the source size pledged up front and the content size in
    /// the frame header (as the `zstd` CLI does for a file).
    Stream,
}

impl std::str::FromStr for ZstdMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "bulk" => Ok(Self::Bulk),
            "stream" => Ok(Self::Stream),
            _ => bail!("unknown zstd mode {s} (bulk | stream)"),
        }
    }
}

impl std::fmt::Display for ZstdMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Bulk => "bulk",
            Self::Stream => "stream",
        })
    }
}

/// zstd settings besides the level. `threads` = 0: single-threaded (default); > 0:
/// zstd's multithreaded mode with that many workers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZstdParams {
    pub mode: ZstdMode,
    pub threads: u32,
}

/// zstd at `level` with default window / long-distance settings (D-ZSTD).
pub fn zstd_compress(raw: &[u8], level: i32, p: ZstdParams) -> Result<Vec<u8>> {
    match p.mode {
        ZstdMode::Bulk => {
            let mut c = zstd::bulk::Compressor::new(level)?;
            if p.threads > 0 {
                c.multithread(p.threads)?;
            }
            Ok(c.compress(raw)?)
        }
        ZstdMode::Stream => {
            use std::io::Write;
            let mut e =
                zstd::stream::Encoder::new(Vec::with_capacity(raw.len() / 4 + 1024), level)?;
            e.set_pledged_src_size(Some(raw.len() as u64))?;
            e.include_contentsize(true)?;
            if p.threads > 0 {
                e.multithread(p.threads)?;
            }
            e.write_all(raw)?;
            Ok(e.finish()?)
        }
    }
}

/// Decompress one zstd frame of exactly `raw_len` bytes. Memory grows with the data
/// actually decoded, so a crafted header cannot force a huge allocation.
fn zstd_decompress(body: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let d = zstd::stream::read::Decoder::with_buffer(body)?;
    let mut out = Vec::with_capacity(raw_len.min(body.len().saturating_mul(16)));
    d.take(raw_len as u64 + 1).read_to_end(&mut out)?;
    ensure!(out.len() == raw_len, "zstd payload size mismatch");
    Ok(out)
}

/// Table IV style property sizes: for each property, its raw size and the size of the
/// compressed payload with it versus without it (ablation). All compressions run in
/// parallel.
#[derive(Clone, Debug)]
pub struct PropertySizes {
    pub full_compressed: usize,
    /// (property, raw bytes, full − compressed-without-property bytes).
    pub rows: Vec<(Property, usize, i64)>,
}

pub fn property_sizes(s: &Streams, level: i32, zp: ZstdParams) -> Result<PropertySizes> {
    let variants: Vec<Option<Property>> = std::iter::once(None)
        .chain(Property::ALL.iter().copied().map(Some))
        .collect();
    let sizes: Vec<usize> = variants
        .par_iter()
        .map(|&w| zstd_compress(&s.payload(w), level, zp).map(|c| c.len()))
        .collect::<Result<_>>()?;
    let full = sizes[0];
    Ok(PropertySizes {
        full_compressed: full,
        rows: Property::ALL
            .iter()
            .zip(&sizes[1..])
            .map(|(&p, &c)| (p, s.raw_size(p), full as i64 - c as i64))
            .collect(),
    })
}

/// A decoded `.potr`: the integer attributes and the quantized positions, in octree
/// order.
#[derive(Clone, Debug)]
pub struct Decoded {
    pub qa: QuantizedAttributes,
    pub positions: Vec<[f32; 3]>,
    pub bounds: OctreeBounds,
    pub max_depth: u32,
    pub zstd: bool,
    pub widths: Vec<u8>,
}

impl Decoded {
    /// The dequantized model in the INRIA parameterisation.
    pub fn to_splats(&self) -> Splats {
        self.qa.dequantize(&self.positions)
    }
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let s = self
            .b
            .get(self.p..self.p + n)
            .context("header truncated")?;
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into()?))
    }
}

/// Decode a `.potr` file: zstd → deserialize (→ dequantize with [`Decoded::to_splats`]).
pub fn decode(bytes: &[u8]) -> Result<Decoded> {
    let mut c = Cursor { b: bytes, p: 0 };
    ensure!(c.take(4)? == MAGIC, "not a .potr file (bad magic)");
    let version = c.u32()?;
    ensure!(version == VERSION, "unsupported .potr version {version}");
    let flags = c.u32()?;
    ensure!(flags & !1 == 0, "unknown flags {flags:#x}");
    let zstd = flags & 1 == 1;
    let color = match c.u8()? {
        0 => ColorModel::Rgb,
        1 => ColorModel::YCoCg,
        v => bail!("unknown colour model {v}"),
    };
    let sh_degree = c.u8()? as u32;
    ensure!(sh_degree <= 3, "SH degree {sh_degree} > 3");
    let max_depth = c.u8()? as u32;
    let scale_domain = match c.u8()? {
        0 => ScaleDomain::Log,
        1 => ScaleDomain::Linear,
        v => bail!("unknown scale domain {v}"),
    };
    let n = usize::try_from(c.u64()?)?;
    ensure!(n > 0, "empty model");
    let cfg = QuantConfig {
        sf_sh: c.f64()?,
        sf_opacity: c.f64()?,
        sf_rotation: c.f64()?,
        sf_scale: c.f64()?,
        color,
        scale_domain,
    };
    let bounds = OctreeBounds {
        centre: [c.f64()?, c.f64()?, c.f64()?],
        half: c.f64()?,
    };
    let occ_len = usize::try_from(c.u64()?)?;
    let cnt_len = usize::try_from(c.u64()?)?;
    let raw_len = usize::try_from(c.u64()?)?;
    let stored_len = usize::try_from(c.u64()?)?;
    let n_planes = c.u16()? as usize;
    let nc = num_sh_coeffs(sh_degree);
    ensure!(
        n_planes == 10 + 3 * (nc - 1),
        "{n_planes} planes for SH degree {sh_degree}"
    );
    let widths = c.take(n_planes)?.to_vec();
    ensure!(
        widths.iter().all(|w| matches!(w, 1 | 2 | 4)),
        "bad plane widths"
    );
    let body = &bytes[c.p..];
    ensure!(
        body.len() == stored_len,
        "payload is {} bytes, header says {stored_len}",
        body.len()
    );
    let plane_bytes = widths
        .iter()
        .try_fold(0usize, |acc, &w| acc.checked_add((w as usize).checked_mul(n)?))
        .context("payload size overflow")?;
    let expect_raw = occ_len
        .checked_add(cnt_len)
        .and_then(|v| v.checked_add(plane_bytes))
        .context("payload size overflow")?;
    ensure!(raw_len == expect_raw, "inconsistent payload size");
    ensure!(n <= raw_len, "more splats than payload bytes");
    let raw = if zstd {
        zstd_decompress(body, raw_len)?
    } else {
        ensure!(stored_len == raw_len, "raw payload size mismatch");
        body.to_vec()
    };
    ensure!(raw.len() == raw_len, "payload size mismatch");

    let occupancy = &raw[..occ_len];
    let counts = &raw[occ_len..occ_len + cnt_len];
    let positions = decode_positions(occupancy, counts, bounds, max_depth, n)?;
    let mut pos = occ_len + cnt_len;
    let mut wi = widths.iter().copied();
    let mut next = |pos: &mut usize| read_plane(&raw, pos, n, wi.next().unwrap());
    let opacity = next(&mut pos)?;
    let sc: Vec<Vec<i32>> = (0..3).map(|_| next(&mut pos)).collect::<Result<_>>()?;
    let ro: Vec<Vec<i32>> = (0..3).map(|_| next(&mut pos)).collect::<Result<_>>()?;
    let dc: Vec<Vec<i32>> = (0..3).map(|_| next(&mut pos)).collect::<Result<_>>()?;
    let mut sh = vec![0i32; n * nc * 3];
    for (ch, d) in dc.iter().enumerate() {
        let mut prev = 0i32;
        for (i, &v) in d.iter().enumerate() {
            prev = prev.wrapping_add(v);
            sh[i * nc * 3 + ch] = prev;
        }
    }
    for ch in 0..3 {
        for k in 1..nc {
            let v = next(&mut pos)?;
            for (i, x) in v.into_iter().enumerate() {
                sh[(i * nc + k) * 3 + ch] = x;
            }
        }
    }
    ensure!(pos == raw.len(), "trailing payload bytes");
    Ok(Decoded {
        qa: QuantizedAttributes {
            cfg,
            sh_degree,
            opacity,
            log_scales: (0..n).map(|i| [sc[0][i], sc[1][i], sc[2][i]]).collect(),
            rotations: (0..n).map(|i| [ro[0][i], ro[1][i], ro[2][i]]).collect(),
            sh,
        },
        positions,
        bounds,
        max_depth,
        zstd,
        widths,
    })
}

/// Everything the encoder produces after pruning and compaction.
#[derive(Clone, Debug)]
pub struct Encoded {
    pub octree: Octree,
    /// Attributes in octree order.
    pub qa: QuantizedAttributes,
    pub streams: Streams,
    pub bytes: Vec<u8>,
    pub octree_ms: f64,
    pub serialize_ms: f64,
    pub zstd_ms: f64,
}

impl Encoded {
    /// The encoder's own dequantized model (what the decoder must reproduce).
    pub fn dequantized(&self) -> Splats {
        self.qa.dequantize(&self.octree.positions)
    }
}

/// Octree + serialization + zstd of quantized attributes `qa` (source order) with
/// positions `means` and per-splat eq. 23 tolerances `tol`.
pub fn encode_quantized(
    means: &[[f32; 3]],
    tol: &[f64],
    max_depth: u32,
    qa: &QuantizedAttributes,
    zstd_level: Option<i32>,
    zstd: ZstdParams,
    min_width: u8,
) -> Result<Encoded> {
    ensure!(!means.is_empty(), "cannot encode an empty model");
    ensure!(matches!(min_width, 1 | 2 | 4), "min width must be 1, 2 or 4");
    ensure!(qa.opacity.len() == means.len(), "attribute count mismatch");
    let t = std::time::Instant::now();
    let octree = Octree::build(means, tol, max_depth)?;
    let octree_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    let qa = permute(qa, &octree.order);
    let streams = Streams::with_min_width(&octree, &qa, min_width);
    let serialize_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    let bytes = streams.to_bytes(zstd_level, zstd)?;
    let zstd_ms = t.elapsed().as_secs_f64() * 1e3;
    Ok(Encoded {
        octree,
        qa,
        streams,
        bytes,
        octree_ms,
        serialize_ms,
        zstd_ms,
    })
}

/// True if two models are bit-identical (all f32 attributes compared by bits).
pub fn bit_identical(a: &Splats, b: &Splats) -> bool {
    fn eq<const N: usize>(x: &[[f32; N]], y: &[[f32; N]]) -> bool {
        x.len() == y.len()
            && x.iter()
                .zip(y)
                .all(|(p, q)| p.iter().zip(q).all(|(u, v)| u.to_bits() == v.to_bits()))
    }
    fn eq1(x: &[f32], y: &[f32]) -> bool {
        x.len() == y.len() && x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits())
    }
    a.sh_degree == b.sh_degree
        && eq(&a.means, &b.means)
        && eq(&a.rotations, &b.rotations)
        && eq(&a.log_scales, &b.log_scales)
        && eq1(&a.opacity_logits, &b.opacity_logits)
        && eq1(&a.sh, &b.sh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::octree::{tolerances, OctreeConfig};
    use crate::quant::quantize_attributes;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) as f32
        }
        fn r(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.f()
        }
    }

    fn random_model(n: usize, degree: u32, seed: u64) -> Splats {
        let mut g = Rng(seed);
        let nc = num_sh_coeffs(degree) * 3;
        let mut means: Vec<[f32; 3]> = (0..n)
            .map(|_| [g.r(-50.0, 50.0), g.r(-5.0, 5.0), g.r(0.0, 1.0)])
            .collect();
        // Duplicates and near-coincident points (force max depth).
        for i in (0..n).step_by(7).skip(1) {
            means[i] = means[i - 1];
        }
        for i in (3..n).step_by(11) {
            means[i] = [means[i - 3][0] + 1e-7, means[i - 3][1], means[i - 3][2]];
        }
        Splats {
            means,
            rotations: (0..n)
                .map(|_| [g.r(-1.0, 1.0), g.r(-1.0, 1.0), g.r(-1.0, 1.0), g.r(-1.0, 1.0)])
                .collect(),
            log_scales: (0..n)
                .map(|_| [g.r(-20.0, 3.0), g.r(-8.0, 3.0), g.r(-3.0, 1.0)])
                .collect(),
            opacity_logits: (0..n).map(|_| g.r(-30.0, 30.0)).collect(),
            sh_degree: degree,
            sh: (0..n * nc)
                .map(|i| {
                    if i % 13 == 0 {
                        g.r(-2000.0, 2000.0) // forces 4-byte planes
                    } else {
                        g.r(-1.5, 1.5)
                    }
                })
                .collect(),
        }
    }

    fn round_trip(s: &Splats, q: f64, color: ColorModel, zstd: Option<i32>) -> Encoded {
        let e = round_trip_cfg(s, q, color, zstd, ScaleDomain::Log, 1);
        round_trip_cfg(s, q, color, zstd, ScaleDomain::Linear, 2);
        e
    }

    fn round_trip_cfg(
        s: &Splats,
        q: f64,
        color: ColorModel,
        zstd: Option<i32>,
        scale_domain: ScaleDomain,
        min_width: u8,
    ) -> Encoded {
        let cfg = QuantConfig {
            color,
            scale_domain,
            ..QuantConfig::from_q(q)
        };
        let qa = quantize_attributes(s, None, &cfg);
        let ocfg = OctreeConfig::from_q(q);
        let eyes = [[0.0, 0.0, -10.0], [30.0, 0.0, -10.0]];
        let tol = tolerances(&s.means, &eyes, &ocfg);
        let e = encode_quantized(&s.means, &tol, ocfg.max_depth, &qa, zstd, ZstdParams::default(), min_width).unwrap();
        assert!(e.streams.widths.iter().all(|&w| w >= min_width));
        let d = decode(&e.bytes).unwrap();
        assert_eq!(d.qa, e.qa);
        assert!(bit_identical(&d.to_splats(), &e.dequantized()));
        assert_eq!(d.positions, e.octree.positions);
        // The ordered attributes are a permutation of the source ones.
        assert_eq!(permute(&qa, &e.octree.order), e.qa);
        e
    }

    #[test]
    fn round_trip_random() {
        for (n, deg, seed) in [(5000usize, 3u32, 1u64), (777, 1, 2), (64, 0, 3)] {
            let s = random_model(n, deg, seed);
            for color in [ColorModel::YCoCg, ColorModel::Rgb] {
                let e = round_trip(&s, 0.5, color, Some(3));
                let e2 = round_trip(&s, 0.5, color, None);
                assert_eq!(e.streams.payload(None), e2.streams.payload(None));
            }
        }
        // Coincident points force max-depth leaves with several splats.
        let s = random_model(5000, 3, 1);
        let e = round_trip(&s, 0.5, ColorModel::YCoCg, Some(3));
        assert!(e.octree.stats.shared_splats > 0);
        assert!(e.streams.widths.contains(&4));
        assert!(e.streams.widths.contains(&1));
    }

    #[test]
    fn single_splat_and_all_coincident() {
        let s = random_model(1, 3, 9);
        let e = round_trip(&s, 0.5, ColorModel::YCoCg, Some(22));
        assert_eq!(e.octree.occupancy, vec![0]);
        assert_eq!(e.octree.positions, s.means);
        let mut s = random_model(10, 3, 10);
        s.means = vec![[3.0, -1.0, 2.0]; 10];
        let e = round_trip(&s, 0.5, ColorModel::YCoCg, Some(3));
        assert_eq!(e.octree.positions, s.means);
        for q in [0.0, 1.0] {
            round_trip(&random_model(300, 3, 11), q, ColorModel::YCoCg, Some(1));
        }
    }

    #[test]
    fn extreme_values() {
        let mut s = random_model(50, 3, 4);
        s.opacity_logits[0] = 1e30;
        s.opacity_logits[1] = -1e30;
        s.log_scales[2] = [1e30, -1e30, 0.0];
        s.sh[0] = 1e30;
        s.sh[3 * 16] = -1e30; // next splat's DC: delta overflows i32 (wrapping)
        s.rotations[3] = [0.0; 4];
        s.means[4] = [1e30, -1e30, 0.0];
        round_trip(&s, 0.5, ColorModel::YCoCg, Some(3));
    }

    #[test]
    fn rejects_bad_input() {
        let s = Splats {
            sh_degree: 3,
            ..Default::default()
        };
        let qa = quantize_attributes(&s, None, &QuantConfig::from_q(0.5));
        assert!(encode_quantized(&[], &[], 21, &qa, Some(3), ZstdParams::default(), 1).is_err());
        let s = random_model(100, 3, 5);
        let qa = quantize_attributes(&s, None, &QuantConfig::from_q(0.5));
        let tol = vec![1e-3; 100];
        let e = encode_quantized(&s.means, &tol, 21, &qa, Some(3), ZstdParams::default(), 1).unwrap();
        assert!(decode(&e.bytes[..e.bytes.len() - 1]).is_err());
        let mut b = e.bytes.clone();
        b[0] = b'X';
        assert!(decode(&b).is_err());
        let mut nan = s.clone();
        nan.means[0][1] = f32::NAN;
        assert!(encode_quantized(&nan.means, &tol, 21, &qa, None, ZstdParams::default(), 1).is_err());
    }

    /// Overwrite a u64 header field at byte offset `at`.
    fn set_u64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn crafted_headers_are_rejected() {
        // Header offsets: n 16, occ_len 88, cnt_len 96, raw_len 104, stored_len 112.
        let s = random_model(200, 3, 12);
        let qa = quantize_attributes(&s, None, &QuantConfig::from_q(0.5));
        let tol = vec![1e-3; 200];
        for z in [Some(3), None] {
            let e = encode_quantized(&s.means, &tol, 21, &qa, z, ZstdParams::default(), 1).unwrap();
            let raw_len = u64::from_le_bytes(e.bytes[104..112].try_into().unwrap());
            for (at, v) in [
                (16, 1u64 << 63),
                (16, u64::MAX),
                (16, u64::MAX / 55 + 1),
                (88, u64::MAX),
                (96, u64::MAX - 5),
                (104, u64::MAX),
                (104, raw_len + 1),
                (104, raw_len - 1),
                (112, u64::MAX),
            ] {
                let mut b = e.bytes.clone();
                set_u64(&mut b, at, v);
                assert!(decode(&b).is_err(), "field {at} = {v} accepted (zstd {z:?})");
            }
            // Consistent but lying sizes: shift bytes from the occupancy to the counts.
            let mut b = e.bytes.clone();
            let occ = u64::from_le_bytes(b[88..96].try_into().unwrap());
            let cnt = u64::from_le_bytes(b[96..104].try_into().unwrap());
            set_u64(&mut b, 88, occ - 1);
            set_u64(&mut b, 96, cnt + 1);
            assert!(decode(&b).is_err());
        }
        // Raw mode whose header claims a larger raw payload than the body (old panic).
        let e = encode_quantized(&s.means, &tol, 21, &qa, None, ZstdParams::default(), 1).unwrap();
        let mut b = e.bytes.clone();
        let occ = u64::from_le_bytes(b[88..96].try_into().unwrap());
        let raw_len = u64::from_le_bytes(b[104..112].try_into().unwrap());
        set_u64(&mut b, 88, occ + 1000);
        set_u64(&mut b, 104, raw_len + 1000);
        assert!(decode(&b).is_err());
        // zstd frame decoding to more or fewer bytes than the header says.
        let e = encode_quantized(&s.means, &tol, 21, &qa, Some(3), ZstdParams::default(), 1).unwrap();
        let mut b = e.bytes.clone();
        let occ = u64::from_le_bytes(b[88..96].try_into().unwrap());
        let raw_len = u64::from_le_bytes(b[104..112].try_into().unwrap());
        set_u64(&mut b, 88, occ + 7);
        set_u64(&mut b, 104, raw_len + 7);
        assert!(decode(&b).is_err());
    }

    #[test]
    fn bulk_and_streaming_zstd_both_decode() {
        let raw: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8 ^ (i / 7) as u8).collect();
        let stream = ZstdParams {
            mode: ZstdMode::Stream,
            threads: 0,
        };
        for c in [
            zstd_compress(&raw, 5, stream).unwrap(),
            zstd_compress(&raw, 5, ZstdParams::default()).unwrap(),
        ] {
            assert_eq!(zstd_decompress(&c, raw.len()).unwrap(), raw);
            assert!(zstd_decompress(&c, raw.len() - 1).is_err());
            assert!(zstd_decompress(&c, raw.len() + 1).is_err());
        }
    }

    #[test]
    fn multithreaded_zstd_decodes() {
        let s = random_model(3000, 3, 8);
        let qa = quantize_attributes(&s, None, &QuantConfig::from_q(0.5));
        let tol = vec![1e-4; 3000];
        let e = encode_quantized(&s.means, &tol, 21, &qa, Some(5), ZstdParams { mode: ZstdMode::Bulk, threads: 3 }, 1).unwrap();
        let d = decode(&e.bytes).unwrap();
        assert!(bit_identical(&d.to_splats(), &e.dequantized()));
    }

    #[test]
    fn property_ablation() {
        let s = random_model(2000, 3, 6);
        let qa = quantize_attributes(&s, None, &QuantConfig::from_q(0.5));
        let tol = vec![1e-3; 2000];
        let e = encode_quantized(&s.means, &tol, 21, &qa, Some(3), ZstdParams::default(), 1).unwrap();
        let ps = property_sizes(&e.streams, 3, ZstdParams::default()).unwrap();
        assert_eq!(
            ps.full_compressed + e.streams.header_len(),
            e.bytes.len()
        );
        let raw: usize = ps.rows.iter().map(|r| r.1).sum();
        assert_eq!(raw, e.streams.payload(None).len());
        assert!(ps.rows.iter().all(|r| r.2 > 0));
    }
}
