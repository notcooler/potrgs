//! Pure parsing of `potr` output: the encode summary from stdout and the per-view CSV
//! of `potr eval --per-view`. Anything that does not parse is simply left out.

/// What the GUI shows after an encode / finetune-encode run.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Summary {
    pub splats_in: Option<u64>,
    pub splats_out: Option<u64>,
    pub psnr: Option<f64>,
    pub ssim: Option<f64>,
    pub lpips: Option<f64>,
}

impl Summary {
    /// Take in one stdout line of `potr encode` or `potr finetune-encode`. For
    /// finetune-encode the last encode (the final cycle) wins.
    pub fn feed(&mut self, line: &str) {
        let line = line.trim();
        // "model <path>  splats N  train views ..." (first line of every encode).
        if line.starts_with("model ") && self.splats_in.is_none() {
            self.splats_in = value_after(line, "  splats ");
        }
        // "wrote <path>: B bytes (X MB, Y bytes/splat), N splats, raw payload ..."
        if line.starts_with("wrote ") {
            if let Some((head, _)) = line.rsplit_once(" splats, raw payload") {
                self.splats_out = head.rsplit(' ').next().and_then(|n| n.parse().ok());
            }
        }
        // "eval (encoder's dequantized model): test PSNR p  SSIM s[  LPIPS l]"
        if let Some(rest) = line.strip_prefix("eval (encoder's dequantized model): test ") {
            self.psnr = value_after(rest, "PSNR ");
            self.ssim = value_after(rest, "SSIM ");
            self.lpips = value_after(rest, "LPIPS ");
        }
    }
}

#[cfg(test)]
fn parse_summary<'a>(lines: impl IntoIterator<Item = &'a str>) -> Summary {
    let mut s = Summary::default();
    lines.into_iter().for_each(|l| s.feed(l));
    s
}

/// Drop the oldest part of `log` (whole lines) so that about `cap / 2` bytes remain
/// once it exceeds `cap`. Never splits a UTF-8 character.
pub fn trim_log(log: &mut String, cap: usize) {
    if log.len() <= cap {
        return;
    }
    let mut cut = log.len() - cap / 2;
    while !log.is_char_boundary(cut) {
        cut += 1;
    }
    let cut = log[cut..].find('\n').map_or(cut, |i| cut + i + 1);
    log.replace_range(..cut, "…\n");
}

/// Of the user's extra arguments, the ones `potr eval` also accepts (scene and
/// metric options, with their values); encode-only options are dropped.
pub fn eval_args(extra: &[String]) -> Vec<String> {
    // (flag, takes a value): from the `Eval` command in crates/potr-cli/src/main.rs.
    const EVAL: [(&str, bool); 9] = [
        ("--images", true),
        ("--resolution", true),
        ("--white-background", false),
        ("--no-quantize", false),
        ("--llffhold", true),
        ("--frame", true),
        ("--iteration", true),
        ("--lpips", false),
        ("--lpips-weights", true),
    ];
    let mut out = Vec::new();
    let mut it = extra.iter().peekable();
    while let Some(a) = it.next() {
        let flag = a.split('=').next().unwrap_or(a);
        match EVAL.iter().find(|(f, _)| *f == flag) {
            Some((_, takes)) => {
                out.push(a.clone());
                if *takes && !a.contains('=') {
                    out.extend(it.next().cloned());
                }
            }
            // Dropped: skip its value(s) too.
            None => {
                while it.peek().is_some_and(|v| !v.starts_with("--")) {
                    it.next();
                }
            }
        }
    }
    out
}

/// The whitespace-separated token right after `key`, parsed.
fn value_after<T: std::str::FromStr>(text: &str, key: &str) -> Option<T> {
    let i = text.find(key)? + key.len();
    text[i..].split_whitespace().next()?.parse().ok()
}

/// One row of the per-view CSV (`name,psnr,ssim,lpips`; lpips may be empty).
#[derive(Debug, Clone, PartialEq)]
pub struct ViewMetrics {
    pub name: String,
    pub psnr: f64,
    pub ssim: f64,
    pub lpips: Option<f64>,
}

pub fn parse_per_view_csv(text: &str) -> Vec<ViewMetrics> {
    text.lines()
        .skip(1)
        .filter_map(|l| {
            let mut f = l.trim().split(',');
            Some(ViewMetrics {
                name: f.next()?.to_string(),
                psnr: f.next()?.parse().ok()?,
                ssim: f.next()?.parse().ok()?,
                lpips: f.next().and_then(|v| v.parse().ok()),
            })
        })
        .collect()
}

/// Split the "extra arguments" text field like a shell would for simple cases:
/// whitespace separates, double quotes group.
pub fn split_args(text: &str) -> Vec<String> {
    let (mut out, mut cur, mut quoted, mut any) = (Vec::new(), String::new(), false, false);
    for c in text.chars() {
        match c {
            '"' => (quoted, any) = (!quoted, true),
            c if c.is_whitespace() && !quoted => {
                if any {
                    out.push(std::mem::take(&mut cur));
                }
                any = false;
            }
            c => {
                cur.push(c);
                any = true;
            }
        }
    }
    if any {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Lines in the exact formats printed by crates/potr-cli/src/encode_cmd.rs and
    // finetune_cmd.rs.
    const ENCODE: &str = "\
model C:/data/models/truck/point_cloud/iteration_30000/point_cloud.ply  splats 2541226  train views 219  test views 32  q 0.5
prune: ΔMSE_MAX 1.585e-10, 48 iterations: 2541226 -> 1056723 splats (58.42 % removed) in 101.3 s
compact: λ 3.1623e-1 α 0.8176 colour ycbcr weights pixels: importance pass 4.1 s, solve 60.2 s
wrote C:/my data/out file.potr: 9876543 bytes (9.877 MB, 9.346 bytes/splat), 1056723 splats, raw payload 30.123 MB, header 412 bytes
verify: decode(file) is bit-identical to the encoder's dequantized model (decode 1.20 s)
eval (encoder's dequantized model): test PSNR 24.871  SSIM 0.8702
timings (s): load 2.00, prune 101.30";

    #[test]
    fn encode_summary() {
        let s = parse_summary(ENCODE.lines());
        assert_eq!(s.splats_in, Some(2541226));
        assert_eq!(s.splats_out, Some(1056723));
        assert_eq!(s.psnr, Some(24.871));
        assert_eq!(s.ssim, Some(0.8702));
        assert_eq!(s.lpips, None);
    }

    /// Real stdout of `potr encode --q 0.350 --zstd-level 17 --eval` on Truck (RX 6600,
    /// 2026-12-10), paths shortened.
    #[test]
    fn encode_summary_real_truck() {
        let text = include_str!("../tests/fixtures/encode_truck_stdout.txt");
        let s = parse_summary(text.lines());
        assert_eq!(s.splats_in, Some(2541226));
        assert_eq!(s.splats_out, Some(819897));
        assert_eq!((s.psnr, s.ssim, s.lpips), (Some(24.854), Some(0.8682), None));
    }

    #[test]
    fn finetune_encode_uses_last_cycle() {
        let text = "\
=== cycle 0: encode C:/m ===
model C:/m/point_cloud.ply  splats 1000  train views 10  test views 2  q 0.2
wrote C:/w/cycle0.potr: 500 bytes (0.001 MB, 0.625 bytes/splat), 800 splats, raw payload 0.002 MB, header 400 bytes
eval (encoder's dequantized model): test PSNR 20.000  SSIM 0.7000  LPIPS 0.3000
=== cycle 1: decode -> finetune -> encode ===
model C:/w/ft1.ply  splats 800  train views 10  test views 2  q 0.2
wrote C:/w/cycle1.potr: 450 bytes (0.000 MB, 0.643 bytes/splat), 700 splats, raw payload 0.002 MB, header 400 bytes
eval (encoder's dequantized model): test PSNR 21.500  SSIM 0.7500  LPIPS 0.2500
wrote C:/out.potr";
        let s = parse_summary(text.lines());
        assert_eq!(s.splats_in, Some(1000));
        assert_eq!(s.splats_out, Some(700));
        assert_eq!(
            (s.psnr, s.ssim, s.lpips),
            (Some(21.5), Some(0.75), Some(0.25))
        );
    }

    #[test]
    fn garbage_gives_empty_summary() {
        let s = parse_summary([
            "",
            "wrote",
            "model",
            "eval (encoder's dequantized model): test PSNR x",
        ]);
        assert_eq!(s, Summary::default());
    }

    #[test]
    fn per_view_csv() {
        let v = parse_per_view_csv("name,psnr,ssim,lpips\n000001,25.123456,0.876543,\n000009,23.5,0.8,0.1234567\nbad,row\n");
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].name, "000001");
        assert_eq!(v[0].lpips, None);
        assert_eq!(v[1].lpips, Some(0.1234567));
    }

    #[test]
    fn trim_log_multibyte() {
        // ΔMSE / µ are 2-byte characters: cut points land inside them.
        for cap in 2..60 {
            let mut log = "prune: ΔMSE µ ΔΔΔ\nline two µµµ\nthird ΔMSE line\n".repeat(3);
            trim_log(&mut log, cap);
            assert!(log.starts_with("…\n"));
            assert!(log.len() <= cap / 2 + 60, "cap {cap}: {}", log.len());
        }
        let mut short = "µ\n".to_string();
        trim_log(&mut short, 100);
        assert_eq!(short, "µ\n");
    }

    #[test]
    fn eval_args_keeps_scene_flags() {
        let a = split_args("--q 0.3 --frame -x,-z,-y --zstd-level 3 --images images_4 --resolution=-1 --no-verify --white-background --iteration 7000 --lambda 0.1");
        assert_eq!(
            eval_args(&a),
            [
                "--frame",
                "-x,-z,-y",
                "--images",
                "images_4",
                "--resolution=-1",
                "--white-background",
                "--iteration",
                "7000"
            ]
        );
    }

    #[test]
    fn split_args_quotes() {
        assert_eq!(
            split_args(r#" --a 1  --b "x y" "" "#),
            ["--a", "1", "--b", "x y", ""]
        );
        assert!(split_args("   ").is_empty());
    }
}
