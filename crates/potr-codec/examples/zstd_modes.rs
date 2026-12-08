//! Compare zstd modes on the raw payload of `.potr` files (D-ZSTD calibration).
//! Usage: cargo run --release -p potr-codec --example zstd_modes -- <file.potr>... [--level 22]
use rayon::prelude::*;
use std::io::{Read, Write};
use zstd::zstd_safe::CParameter;

type Variant<'a> = (&'a str, Box<dyn Fn() -> usize + Sync + 'a>);

fn stream(raw: &[u8], level: i32, pledge: bool, params: &[CParameter]) -> usize {
    let mut e = zstd::stream::Encoder::new(Vec::new(), level).unwrap();
    if pledge {
        e.set_pledged_src_size(Some(raw.len() as u64)).unwrap();
    }
    for &p in params {
        e.set_parameter(p).unwrap();
    }
    e.write_all(raw).unwrap();
    e.finish().unwrap().len()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let level = args
        .iter()
        .position(|a| a == "--level")
        .map(|i| args[i + 1].parse().unwrap())
        .unwrap_or(22);
    for path in args.iter().filter(|a| a.ends_with(".potr")) {
        let bytes = std::fs::read(path).unwrap();
        let n_planes = u16::from_le_bytes([bytes[120], bytes[121]]) as usize;
        let body = &bytes[122 + n_planes..];
        let mut raw = Vec::new();
        zstd::stream::read::Decoder::new(body).unwrap().read_to_end(&mut raw).unwrap();
        let variants: Vec<Variant> = vec![
            ("bulk", Box::new(|| zstd::bulk::compress(&raw, level).unwrap().len())),
            ("stream pledged", Box::new(|| stream(&raw, level, true, &[]))),
            ("stream unpledged", Box::new(|| stream(&raw, level, false, &[]))),
            ("stream pledged wlog27", Box::new(|| stream(&raw, level, true, &[CParameter::WindowLog(27)]))),
            ("stream pledged ldm", Box::new(|| stream(&raw, level, true, &[CParameter::EnableLongDistanceMatching(true)]))),
            ("stream pledged wlog27 ldm", Box::new(|| stream(&raw, level, true, &[CParameter::WindowLog(27), CParameter::EnableLongDistanceMatching(true)]))),
        ];
        let res: Vec<(String, usize, f64)> = variants
            .par_iter()
            .map(|(name, f)| {
                let t = std::time::Instant::now();
                let n = f();
                (name.to_string(), n, t.elapsed().as_secs_f64())
            })
            .collect();
        println!("{path}: raw payload {} bytes, level {level}", raw.len());
        for (name, n, s) in res {
            println!("  {name:<28} {n:>12} bytes  {s:>7.1} s");
        }
    }
}
