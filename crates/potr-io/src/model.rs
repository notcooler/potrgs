//! INRIA pretrained-model folders and their `cfg_args`.
//!
//! Layout: `<model>/point_cloud/iteration_<N>/point_cloud.ply`, `<model>/cameras.json`,
//! `<model>/cfg_args` (a Python `argparse.Namespace` repr).

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Parsed `cfg_args`. Only the fields potr uses are typed; all are kept in `raw`.
#[derive(Clone, Debug, Default)]
pub struct CfgArgs {
    pub resolution: Option<i64>,
    pub white_background: Option<bool>,
    pub sh_degree: Option<u32>,
    pub images: Option<String>,
    pub source_path: Option<String>,
    pub eval: Option<bool>,
    pub raw: BTreeMap<String, String>,
}

/// Parse `Namespace(key=value, ...)` with Python literal values (strings in single or
/// double quotes, ints, floats, True/False/None).
pub fn parse_cfg_args(text: &str) -> Result<CfgArgs> {
    let t = text.trim();
    let inner = t
        .strip_prefix("Namespace(")
        .and_then(|s| s.strip_suffix(')'))
        .context("cfg_args is not a Namespace(...) repr")?;
    let mut raw = BTreeMap::new();
    let chars: Vec<char> = inner.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        while i < chars.len() && (chars[i] == ',' || chars[i].is_whitespace()) {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let key_start = i;
        while i < chars.len() && chars[i] != '=' {
            i += 1;
        }
        let key: String = chars[key_start..i]
            .iter()
            .collect::<String>()
            .trim()
            .to_string();
        i += 1; // '='
        let value = if i < chars.len() && (chars[i] == '\'' || chars[i] == '"') {
            let q = chars[i];
            i += 1;
            let mut v = String::new();
            while i < chars.len() && chars[i] != q {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                }
                v.push(chars[i]);
                i += 1;
            }
            i += 1;
            v
        } else {
            // Unquoted: up to the next top-level comma.
            let start = i;
            let mut depth = 0i32;
            while i < chars.len() && !(chars[i] == ',' && depth == 0) {
                match chars[i] {
                    '(' | '[' | '{' => depth += 1,
                    ')' | ']' | '}' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            chars[start..i]
                .iter()
                .collect::<String>()
                .trim()
                .to_string()
        };
        raw.insert(key, value);
    }
    let get_bool = |k: &str| -> Option<bool> {
        raw.get(k).and_then(|v| match v.as_str() {
            "True" => Some(true),
            "False" => Some(false),
            _ => None,
        })
    };
    Ok(CfgArgs {
        resolution: raw.get("resolution").and_then(|v| v.parse().ok()),
        white_background: get_bool("white_background"),
        sh_degree: raw.get("sh_degree").and_then(|v| v.parse().ok()),
        images: raw.get("images").cloned(),
        source_path: raw.get("source_path").cloned(),
        eval: get_bool("eval"),
        raw,
    })
}

/// Paths of a model given either a `.ply` file or an INRIA model folder.
#[derive(Clone, Debug)]
pub struct ModelPaths {
    pub ply: PathBuf,
    pub cfg_args: Option<CfgArgs>,
    pub cameras_json: Option<PathBuf>,
}

/// Resolve `--model`: a PLY file, or a model folder (the highest
/// `point_cloud/iteration_<N>/point_cloud.ply` is used).
pub fn resolve_model(path: &Path) -> Result<ModelPaths> {
    if path.is_file() {
        // A PLY inside an INRIA folder: pick up cfg_args from <model>/.
        let root = path
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent());
        let (cfg_args, cameras_json) = match root {
            Some(r) if r.join("cfg_args").is_file() => read_root_extras(r)?,
            _ => (None, None),
        };
        return Ok(ModelPaths {
            ply: path.to_path_buf(),
            cfg_args,
            cameras_json,
        });
    }
    if !path.is_dir() {
        bail!("model path {} does not exist", path.display());
    }
    let pc = path.join("point_cloud");
    let mut best: Option<(u64, PathBuf)> = None;
    if pc.is_dir() {
        for e in std::fs::read_dir(&pc)? {
            let p = e?.path();
            let it = p
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_prefix("iteration_"))
                .and_then(|n| n.parse::<u64>().ok());
            if let Some(it) = it {
                let ply = p.join("point_cloud.ply");
                if ply.is_file() && best.as_ref().is_none_or(|(b, _)| it > *b) {
                    best = Some((it, ply));
                }
            }
        }
    }
    let ply = match best {
        Some((_, ply)) => ply,
        None if path.join("point_cloud.ply").is_file() => path.join("point_cloud.ply"),
        None => bail!(
            "no point_cloud/iteration_*/point_cloud.ply under {}",
            path.display()
        ),
    };
    let (cfg_args, cameras_json) = read_root_extras(path)?;
    Ok(ModelPaths {
        ply,
        cfg_args,
        cameras_json,
    })
}

fn read_root_extras(root: &Path) -> Result<(Option<CfgArgs>, Option<PathBuf>)> {
    let cfg = root.join("cfg_args");
    let cfg_args = if cfg.is_file() {
        let text = std::fs::read_to_string(&cfg)?;
        Some(parse_cfg_args(&text).with_context(|| format!("parsing {}", cfg.display()))?)
    } else {
        None
    };
    let cj = root.join("cameras.json");
    Ok((cfg_args, cj.is_file().then_some(cj)))
}
