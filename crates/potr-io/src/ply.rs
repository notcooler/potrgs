//! INRIA 3DGS PLY reader/writer.
//!
//! Layout written by INRIA `GaussianModel.save_ply` (binary_little_endian, all float):
//! `x y z nx ny nz f_dc_0..2 f_rest_0..(3*(K-1)-1) opacity scale_0..2 rot_0..3`, where
//! `f_rest` is channel-major (the K-1 higher-order coefficients of R, then of G, then
//! of B; `_features_rest.transpose(1, 2).flatten(1)`), `opacity` is the logit,
//! `scale_*` are log-scales and `rot_*` is the unnormalised quaternion (w, x, y, z).
//!
//! The reader looks properties up by name (any order), sorts `f_rest_*` by their
//! numeric suffix like INRIA `load_ply`, ignores unknown properties (normals etc.),
//! and accepts any scalar property type.

use anyhow::{bail, ensure, Context, Result};
use potr_render::{num_sh_coeffs, Splats};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
enum ScalarType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl ScalarType {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            other => bail!("unsupported PLY property type '{other}'"),
        })
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn read_le(self, b: &[u8]) -> f64 {
        match self {
            Self::I8 => b[0] as i8 as f64,
            Self::U8 => b[0] as f64,
            Self::I16 => i16::from_le_bytes([b[0], b[1]]) as f64,
            Self::U16 => u16::from_le_bytes([b[0], b[1]]) as f64,
            Self::I32 => i32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
            Self::U32 => u32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
            Self::F32 => f32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
            Self::F64 => f64::from_le_bytes(b[..8].try_into().unwrap()),
        }
    }
}

#[derive(Debug)]
struct Property {
    name: String,
    ty: ScalarType,
    offset: usize,
}

#[derive(Debug)]
struct Header {
    num_vertices: usize,
    properties: Vec<Property>,
    stride: usize,
}

fn parse_header<R: BufRead>(r: &mut R) -> Result<Header> {
    let mut line = String::new();
    let mut read_line = |line: &mut String| -> Result<()> {
        line.clear();
        let n = r.read_line(line)?;
        ensure!(n > 0, "unexpected end of PLY header");
        Ok(())
    };
    read_line(&mut line)?;
    ensure!(
        line.trim_end() == "ply",
        "not a PLY file (missing 'ply' magic)"
    );
    let mut format_ok = false;
    let mut num_vertices = None;
    let mut properties = Vec::new();
    let mut in_vertex = false;
    let mut seen_vertex = false;
    let mut stride = 0usize;
    loop {
        read_line(&mut line)?;
        let toks: Vec<&str> = line.split_whitespace().collect();
        match toks.as_slice() {
            ["end_header"] => break,
            ["format", fmt, _ver] => {
                ensure!(
                    *fmt == "binary_little_endian",
                    "unsupported PLY format '{fmt}' (only binary_little_endian is supported)"
                );
                format_ok = true;
            }
            ["comment", ..] | ["obj_info", ..] | [] => {}
            ["element", name, count] => {
                let count: usize = count.parse().context("bad element count")?;
                if *name == "vertex" {
                    num_vertices = Some(count);
                    in_vertex = true;
                    seen_vertex = true;
                } else {
                    ensure!(
                        seen_vertex || count == 0,
                        "PLY element '{name}' before 'vertex' is not supported"
                    );
                    in_vertex = false;
                }
            }
            ["property", "list", ..] => {
                ensure!(
                    !in_vertex,
                    "list properties in the vertex element are not supported"
                );
            }
            ["property", ty, name] => {
                if in_vertex {
                    let ty = ScalarType::parse(ty)?;
                    properties.push(Property {
                        name: name.to_string(),
                        ty,
                        offset: stride,
                    });
                    stride += ty.size();
                }
            }
            _ => bail!("unrecognised PLY header line: '{}'", line.trim_end()),
        }
    }
    ensure!(format_ok, "PLY header has no format line");
    let num_vertices = num_vertices.context("PLY has no 'vertex' element")?;
    Ok(Header {
        num_vertices,
        properties,
        stride,
    })
}

/// Read an INRIA-layout 3DGS PLY.
pub fn read_ply(path: &Path) -> Result<Splats> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut r = BufReader::with_capacity(1 << 20, file);
    read_ply_from(&mut r).with_context(|| format!("reading {}", path.display()))
}

pub fn read_ply_from<R: BufRead>(r: &mut R) -> Result<Splats> {
    let header = parse_header(r)?;
    let find =
        |name: &str| -> Option<&Property> { header.properties.iter().find(|p| p.name == name) };
    let req = |name: &str| -> Result<&Property> {
        find(name).with_context(|| format!("missing required PLY property '{name}'"))
    };

    let pos = [req("x")?, req("y")?, req("z")?];
    let dc = [req("f_dc_0")?, req("f_dc_1")?, req("f_dc_2")?];
    let opacity = req("opacity")?;
    let scale = [req("scale_0")?, req("scale_1")?, req("scale_2")?];
    let rot = [req("rot_0")?, req("rot_1")?, req("rot_2")?, req("rot_3")?];

    let mut rest: Vec<(usize, &Property)> = header
        .properties
        .iter()
        .filter_map(|p| {
            p.name
                .strip_prefix("f_rest_")
                .map(|s| s.parse::<usize>().map(|i| (i, p)))
        })
        .collect::<Result<_, _>>()
        .context("bad f_rest_* property name")?;
    rest.sort_by_key(|(i, _)| *i);
    for (k, (i, _)) in rest.iter().enumerate() {
        ensure!(
            *i == k,
            "f_rest_* properties are not contiguous (missing f_rest_{k})"
        );
    }
    let sh_degree = match rest.len() {
        0 => 0,
        9 => 1,
        24 => 2,
        45 => 3,
        n => bail!("unsupported number of f_rest_* properties: {n} (expected 0, 9, 24 or 45)"),
    };
    let nc = num_sh_coeffs(sh_degree);
    let n_rest = nc - 1;

    let n = header.num_vertices;
    let mut s = Splats {
        sh_degree,
        means: Vec::with_capacity(n),
        rotations: Vec::with_capacity(n),
        log_scales: Vec::with_capacity(n),
        opacity_logits: Vec::with_capacity(n),
        sh: Vec::with_capacity(n * nc * 3),
    };
    let mut buf = vec![0u8; header.stride];
    let get = |buf: &[u8], p: &Property| -> f32 { p.ty.read_le(&buf[p.offset..]) as f32 };
    for v in 0..n {
        r.read_exact(&mut buf)
            .with_context(|| format!("PLY truncated at vertex {v} of {n}"))?;
        s.means.push(pos.map(|p| get(&buf, p)));
        s.rotations.push(rot.map(|p| get(&buf, p)));
        s.log_scales.push(scale.map(|p| get(&buf, p)));
        s.opacity_logits.push(get(&buf, opacity));
        // Coefficient-major, RGB innermost.
        for p in dc {
            s.sh.push(get(&buf, p));
        }
        for j in 0..n_rest {
            for ch in 0..3 {
                s.sh.push(get(&buf, rest[ch * n_rest + j].1));
            }
        }
    }
    Ok(s)
}

/// Write an INRIA-layout PLY (normals written as zeros, like INRIA).
pub fn write_ply(path: &Path, s: &Splats) -> Result<()> {
    s.validate()?;
    let file =
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    write_ply_to(&mut w, s)?;
    w.flush()?;
    Ok(())
}

pub fn write_ply_to<W: Write>(w: &mut W, s: &Splats) -> Result<()> {
    s.validate()?;
    let nc = s.coeffs_per_splat();
    let n_rest = nc - 1;
    let mut header = String::new();
    header.push_str("ply\nformat binary_little_endian 1.0\n");
    header.push_str(&format!("element vertex {}\n", s.len()));
    let mut names: Vec<String> = [
        "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    names.extend((0..3 * n_rest).map(|i| format!("f_rest_{i}")));
    names.push("opacity".into());
    names.extend((0..3).map(|i| format!("scale_{i}")));
    names.extend((0..4).map(|i| format!("rot_{i}")));
    for name in &names {
        header.push_str(&format!("property float {name}\n"));
    }
    header.push_str("end_header\n");
    w.write_all(header.as_bytes())?;

    let mut row: Vec<f32> = Vec::with_capacity(names.len());
    for i in 0..s.len() {
        row.clear();
        row.extend_from_slice(&s.means[i]);
        row.extend_from_slice(&[0.0; 3]);
        let sh = &s.sh[i * nc * 3..(i + 1) * nc * 3];
        row.extend_from_slice(&sh[0..3]);
        for ch in 0..3 {
            for j in 0..n_rest {
                row.push(sh[(1 + j) * 3 + ch]);
            }
        }
        row.push(s.opacity_logits[i]);
        row.extend_from_slice(&s.log_scales[i]);
        row.extend_from_slice(&s.rotations[i]);
        w.write_all(bytemuck::cast_slice(&row))?;
    }
    Ok(())
}
