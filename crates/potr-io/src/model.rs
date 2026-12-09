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

/// INRIA's default final training iteration; a model folder whose highest saved
/// iteration differs is reported loudly (a partially trained model, D-ITER).
pub const EXPECTED_ITERATION: u64 = 30_000;

/// Resolve `--model`: a PLY file, or a model folder (the highest
/// `point_cloud/iteration_<N>/point_cloud.ply` is used).
pub fn resolve_model(path: &Path) -> Result<ModelPaths> {
    resolve_model_iteration(path, None)
}

/// Like [`resolve_model`]; for a model folder, `iteration` forces
/// `point_cloud/iteration_<N>` instead of the highest one. Picking the highest
/// iteration when it is not [`EXPECTED_ITERATION`] logs a warning (D-ITER).
pub fn resolve_model_iteration(path: &Path, iteration: Option<u64>) -> Result<ModelPaths> {
    if path.is_file() {
        if iteration.is_some() {
            bail!("--iteration only applies to a model folder, not {}", path.display());
        }
        // Sidecars written next to a derived PLY (`<stem>.cfg_args`,
        // `<stem>.cameras.json`, see `write_sidecars`) take precedence.
        let (sc, sj) = sidecar_paths(path);
        if sc.is_file() {
            let text = std::fs::read_to_string(&sc)?;
            let cfg = parse_cfg_args(&text).with_context(|| format!("parsing {}", sc.display()))?;
            return Ok(ModelPaths {
                ply: path.to_path_buf(),
                cfg_args: Some(cfg),
                cameras_json: sj.is_file().then_some(sj),
            });
        }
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
    let ply = if let Some(n) = iteration {
        let p = pc.join(format!("iteration_{n}")).join("point_cloud.ply");
        if !p.is_file() {
            bail!("{} does not exist (--iteration {n})", p.display());
        }
        p
    } else {
        match best {
        Some((it, ply)) => {
            if it != EXPECTED_ITERATION {
                log::warn!(
                    "!!! {}: highest saved iteration is {it}, not {EXPECTED_ITERATION}; the model \
                     may be partially trained. Pass --iteration N to choose explicitly",
                    path.display()
                );
            }
            ply
        }
        None if path.join("point_cloud.ply").is_file() => path.join("point_cloud.ply"),
        None => bail!(
            "no point_cloud/iteration_*/point_cloud.ply under {}",
            path.display()
        ),
        }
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

/// Sidecar files of a PLY: `<dir>/<stem>.cfg_args` and `<dir>/<stem>.cameras.json`.
pub fn sidecar_paths(ply: &Path) -> (PathBuf, PathBuf) {
    (ply.with_extension("cfg_args"), ply.with_extension("cameras.json"))
}

/// The cfg_args and cameras.json files `resolve_model(src)` would use.
pub fn model_extras(src: &Path) -> (Option<PathBuf>, Option<PathBuf>) {
    let root = if src.is_file() {
        let (sc, sj) = sidecar_paths(src);
        if sc.is_file() {
            return (Some(sc), sj.is_file().then_some(sj));
        }
        match src.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            Some(r) if r.join("cfg_args").is_file() => r.to_path_buf(),
            _ => return (None, None),
        }
    } else {
        src.to_path_buf()
    };
    let (c, j) = (root.join("cfg_args"), root.join("cameras.json"));
    (c.is_file().then_some(c), j.is_file().then_some(j))
}

/// Copy the source model's cfg_args (and cameras.json) next to a derived PLY as
/// sidecars, so that loading the derived PLY uses the same resolution, image folder
/// and background. Returns whether a cfg_args was written.
pub fn write_sidecars(src_model: &Path, out_ply: &Path) -> Result<bool> {
    let (c, j) = model_extras(src_model);
    let (sc, sj) = sidecar_paths(out_ply);
    if let Some(j) = j {
        if j != sj {
            std::fs::copy(&j, &sj).with_context(|| format!("writing {}", sj.display()))?;
        }
    }
    match c {
        Some(c) => {
            if c != sc {
                std::fs::copy(&c, &sc).with_context(|| format!("writing {}", sc.display()))?;
            }
            Ok(true)
        }
        None => Ok(false),
    }
}

#[cfg(test)]
mod sidecar_tests {
    use super::*;

    #[test]
    fn sidecars_round_trip() {
        let dir = std::env::temp_dir().join(format!("potr_sidecar_{}", std::process::id()));
        let model = dir.join("model");
        let it = model.join("point_cloud/iteration_30000");
        std::fs::create_dir_all(&it).unwrap();
        std::fs::write(it.join("point_cloud.ply"), b"x").unwrap();
        std::fs::write(
            model.join("cfg_args"),
            "Namespace(images='images_4', resolution=1, white_background=False)",
        )
        .unwrap();
        let out = dir.join("pruned.ply");
        std::fs::write(&out, b"x").unwrap();
        assert!(resolve_model(&out).unwrap().cfg_args.is_none());
        assert!(write_sidecars(&model, &out).unwrap());
        let r = resolve_model(&out).unwrap();
        let c = r.cfg_args.unwrap();
        assert_eq!(c.images.as_deref(), Some("images_4"));
        assert_eq!(c.resolution, Some(1));
        // A derived model of a derived model keeps them.
        let out2 = dir.join("compact.ply");
        std::fs::write(&out2, b"x").unwrap();
        assert!(write_sidecars(&out, &out2).unwrap());
        assert!(resolve_model(&out2).unwrap().cfg_args.is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
