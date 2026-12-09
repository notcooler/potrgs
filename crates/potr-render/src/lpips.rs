//! LPIPS (VGG16, v0.1) on the GPU, matching INRIA's `metrics.py`, which calls
//! lpipsPyTorch's `lpips(render, gt, net_type='vgg')` (decision D-LPIPS):
//!
//! - inputs are the [0, 1] images **as is** (lpipsPyTorch does not map them to
//!   [-1, 1]), z-scored with LPIPS' ScalingLayer constants
//!   mean (-0.030, -0.088, -0.188), std (0.458, 0.448, 0.450);
//! - torchvision `vgg16(IMAGENET1K_V1).features`, taps after relu1_2, relu2_2,
//!   relu3_3, relu4_3 and relu5_3;
//! - each tap is divided by its channel L2 norm + 1e-10, the squared difference is
//!   weighted by the LPIPS v0.1 linear layer, averaged over the pixels, and the five
//!   layer means are summed.
//!
//! The convolutions run in f32 (implicit GEMM, `shaders/lpips.wgsl`); the spatial means
//! are taken on the host in f64. Weights come from `scripts/fetch_lpips_weights.py`
//! (`data/weights/lpips_vgg.bin`). [`lpips_cpu`] is an f64 reference for tests.

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Mutex;

use crate::gpu::GpuContext;
use crate::kernel::{self, Kernel};

/// LPIPS ScalingLayer constants as lpipsPyTorch registers them (f32).
pub const LPIPS_MEAN: [f32; 3] = [-0.030, -0.088, -0.188];
pub const LPIPS_STD: [f32; 3] = [0.458, 0.448, 0.450];
/// Default location of the converted weights (relative to the workspace root).
pub const DEFAULT_WEIGHTS: &str = "data/weights/lpips_vgg.bin";

/// torchvision `vgg16.features` conv layer indices; all are 3x3, padding 1, + ReLU.
const VGG_CONV_INDICES: [usize; 13] = [0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28];
/// Channel counts of the 13 convs.
const VGG_CHANNELS: [(usize, usize); 13] = [
    (3, 64),
    (64, 64),
    (64, 128),
    (128, 128),
    (128, 256),
    (256, 256),
    (256, 256),
    (256, 512),
    (512, 512),
    (512, 512),
    (512, 512),
    (512, 512),
    (512, 512),
];
/// Number of convs before each tap (relu1_2, relu2_2, relu3_3, relu4_3, relu5_3); a
/// 2x2 max pool precedes every block but the first.
const BLOCKS: [usize; 5] = [2, 2, 3, 3, 3];
pub const TAP_CHANNELS: [usize; 5] = [64, 128, 256, 512, 512];

/// One 3x3 conv: weight in PyTorch layout [cout][cin][3][3].
#[derive(Clone, Debug)]
pub struct ConvLayer {
    pub cin: usize,
    pub cout: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// The VGG16 feature convs and the five LPIPS linear layers.
#[derive(Clone, Debug)]
pub struct LpipsWeights {
    pub convs: Vec<ConvLayer>,
    pub lins: Vec<Vec<f32>>,
}

impl LpipsWeights {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| {
            format!(
                "reading LPIPS weights {} (run scripts/fetch_lpips_weights.py)",
                path.display()
            )
        })?;
        Self::from_bytes(&bytes).with_context(|| format!("parsing {}", path.display()))
    }

    /// Parse the `POTRLPV1` container written by `scripts/fetch_lpips_weights.py`.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        let mut pos = 0usize;
        let mut take = |n: usize| -> Result<&[u8]> {
            ensure!(pos + n <= b.len(), "truncated weights file");
            let s = &b[pos..pos + n];
            pos += n;
            Ok(s)
        };
        ensure!(take(8)? == b"POTRLPV1", "bad magic");
        let u32le = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap()) as usize;
        let count = u32le(take(4)?);
        let mut map = std::collections::HashMap::new();
        for _ in 0..count {
            let nl = u32le(take(4)?);
            let name = String::from_utf8(take(nl)?.to_vec())?;
            let nd = u32le(take(4)?);
            ensure!(nd <= 8, "bad ndim");
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(u32le(take(4)?));
            }
            let n: usize = dims.iter().product();
            let data: Vec<f32> = take(n * 4)?
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            map.insert(name, (dims, data));
        }
        let mut convs = Vec::new();
        for (i, &(cin, cout)) in VGG_CONV_INDICES.iter().zip(&VGG_CHANNELS) {
            let (wd, w) = map
                .remove(&format!("features.{i}.weight"))
                .with_context(|| format!("missing features.{i}.weight"))?;
            let (bd, bias) = map
                .remove(&format!("features.{i}.bias"))
                .with_context(|| format!("missing features.{i}.bias"))?;
            ensure!(wd == [cout, cin, 3, 3] && bd == [cout], "features.{i}: bad shape");
            convs.push(ConvLayer {
                cin,
                cout,
                weight: w,
                bias,
            });
        }
        let mut lins = Vec::new();
        for (i, &c) in TAP_CHANNELS.iter().enumerate() {
            let (d, w) = map
                .remove(&format!("lin{i}.weight"))
                .with_context(|| format!("missing lin{i}.weight"))?;
            ensure!(d == [1, c, 1, 1], "lin{i}: bad shape");
            lins.push(w);
        }
        Ok(Self { convs, lins })
    }
}

/// Interleaved RGB [0,1] -> planar z-scored f32 (lpipsPyTorch `z_score`, in f32).
fn z_score_planar(rgb: &[f32], hw: usize, out: &mut Vec<f32>) {
    for c in 0..3 {
        out.extend((0..hw).map(|p| (rgb[p * 3 + c] - LPIPS_MEAN[c]) / LPIPS_STD[c]));
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ConvParams {
    cin: u32,
    cout: u32,
    h: u32,
    w: u32,
    kdim: u32,
    in_stride: u32,
    out_stride: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PoolParams {
    planes: u32,
    h: u32,
    w: u32,
    oh: u32,
    ow: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DistParams {
    c: u32,
    hw: u32,
    stride: u32,
    pad: u32,
}

struct Scratch {
    hw: usize,
    ping: wgpu::Buffer,
    pong: wgpu::Buffer,
    dist: Vec<wgpu::Buffer>,
}

/// GPU LPIPS-VGG evaluator (weights uploaded once, scratch buffers reused).
pub struct Lpips {
    conv: Kernel,
    pool: Kernel,
    dist: Kernel,
    /// Transposed conv weights [cin*9][cout], biases, channel counts.
    conv_wt: Vec<wgpu::Buffer>,
    conv_b: Vec<wgpu::Buffer>,
    channels: Vec<(usize, usize)>,
    lin: Vec<wgpu::Buffer>,
    scratch: Mutex<Option<Scratch>>,
}

impl Lpips {
    pub fn new(ctx: &GpuContext, w: &LpipsWeights) -> Self {
        let dev = &ctx.device;
        let module = kernel::shader_module(dev, "lpips", include_str!("shaders/lpips.wgsl"));
        let mut conv_wt = Vec::new();
        let mut conv_b = Vec::new();
        let mut channels = Vec::new();
        for l in &w.convs {
            let k = l.cin * 9;
            let mut t = vec![0f32; k * l.cout];
            for m in 0..l.cout {
                for kk in 0..k {
                    t[kk * l.cout + m] = l.weight[m * k + kk];
                }
            }
            conv_wt.push(kernel::storage_init(dev, "lpips_wt", &t));
            conv_b.push(kernel::storage_init(dev, "lpips_bias", &l.bias));
            channels.push((l.cin, l.cout));
        }
        let lin = w
            .lins
            .iter()
            .map(|l| kernel::storage_init(dev, "lpips_lin", l))
            .collect();
        Self {
            conv: Kernel::new(dev, &module, "lpips_conv", "conv3x3_relu"),
            pool: Kernel::new(dev, &module, "lpips_pool", "maxpool2"),
            dist: Kernel::new(dev, &module, "lpips_dist", "layer_dist"),
            conv_wt,
            conv_b,
            channels,
            lin,
            scratch: Mutex::new(None),
        }
    }

    /// Load the weights from `path` and build the evaluator.
    pub fn from_file(ctx: &GpuContext, path: &Path) -> Result<Self> {
        Ok(Self::new(ctx, &LpipsWeights::load(path)?))
    }

    /// LPIPS distance between two interleaved RGB images in [0, 1] of size w x h.
    pub fn distance(&self, ctx: &GpuContext, x: &[f32], y: &[f32], w: u32, h: u32) -> Result<f64> {
        Ok(self.layer_distances(ctx, x, y, w, h)?.iter().sum())
    }

    /// Per-layer terms (spatial mean of the weighted squared feature difference).
    pub fn layer_distances(
        &self,
        ctx: &GpuContext,
        x: &[f32],
        y: &[f32],
        w: u32,
        h: u32,
    ) -> Result<[f64; 5]> {
        let (wu, hu) = (w as usize, h as usize);
        let hw = wu * hu;
        ensure!(x.len() == hw * 3 && y.len() == hw * 3, "image size mismatch");
        ensure!(w >= 16 && h >= 16, "LPIPS-VGG needs at least 16x16 pixels");
        let dev = &ctx.device;
        let bytes = (2 * 64 * hw * 4) as u64;
        if bytes > ctx.limits.max_storage_buffer_binding_size as u64 {
            bail!(
                "image {w}x{h} too large for LPIPS on this device ({bytes} byte feature maps)"
            );
        }
        // The conv grid's x dimension is ceil(hw / 128) workgroups (≤ 65,535).
        let max_groups = ctx.limits.max_compute_workgroups_per_dimension as usize;
        ensure!(
            hw.div_ceil(128) <= max_groups,
            "image {w}x{h} too large for LPIPS ({} conv workgroups > {max_groups})",
            hw.div_ceil(128)
        );
        let mut guard = self.scratch.lock().unwrap();
        if guard.as_ref().is_none_or(|s| s.hw < hw) {
            *guard = None; // free the old buffers first
            let mut dist = Vec::new();
            let (mut dw, mut dh) = (wu, hu);
            for b in 0..5 {
                if b > 0 {
                    dw /= 2;
                    dh /= 2;
                }
                dist.push(kernel::storage(dev, "lpips_dist", (dw * dh * 4) as u64));
            }
            *guard = Some(Scratch {
                hw,
                ping: kernel::storage(dev, "lpips_ping", bytes),
                pong: kernel::storage(dev, "lpips_pong", bytes),
                dist,
            });
        }
        let s = guard.as_ref().unwrap();
        // Distance buffers are sized for the cached image; recreate them per call
        // when the size differs (small).
        let mut own_dist = Vec::new();
        let dist_bufs: &[wgpu::Buffer] = if s.hw == hw {
            &s.dist
        } else {
            let (mut dw, mut dh) = (wu, hu);
            for b in 0..5 {
                if b > 0 {
                    dw /= 2;
                    dh /= 2;
                }
                own_dist.push(kernel::storage(dev, "lpips_dist", (dw * dh * 4) as u64));
            }
            &own_dist
        };

        let mut input = Vec::with_capacity(hw * 6);
        z_score_planar(x, hw, &mut input);
        z_score_planar(y, hw, &mut input);
        ctx.queue
            .write_buffer(&s.ping, 0, bytemuck::cast_slice(&input));

        let mut enc = dev.create_command_encoder(&Default::default());
        let (mut cur, mut other) = (&s.ping, &s.pong);
        let (mut cw, mut ch) = (wu, hu);
        let mut c = 3usize;
        let mut li = 0usize;
        let mut sizes = [(0usize, 0usize); 5];
        for (b, &nconv) in BLOCKS.iter().enumerate() {
            if b > 0 {
                let (ow, oh) = (cw / 2, ch / 2);
                let p = PoolParams {
                    planes: (2 * c) as u32,
                    h: ch as u32,
                    w: cw as u32,
                    oh: oh as u32,
                    ow: ow as u32,
                    pad: [0; 3],
                };
                let u = kernel::uniform(dev, "lpips_pool", &p);
                let total = (2 * c * ow * oh) as u32;
                self.pool.dispatch_linear(
                    dev,
                    &mut enc,
                    &[(0, &u), (1, cur), (2, other)],
                    total.div_ceil(256),
                );
                std::mem::swap(&mut cur, &mut other);
                (cw, ch) = (ow, oh);
            }
            for _ in 0..nconv {
                let (cin, cout) = self.channels[li];
                debug_assert_eq!(cin, c);
                let chw = cw * ch;
                let p = ConvParams {
                    cin: cin as u32,
                    cout: cout as u32,
                    h: ch as u32,
                    w: cw as u32,
                    kdim: (cin * 9) as u32,
                    in_stride: (cin * chw) as u32,
                    out_stride: (cout * chw) as u32,
                    pad: 0,
                };
                let u = kernel::uniform(dev, "lpips_conv", &p);
                self.conv.dispatch(
                    dev,
                    &mut enc,
                    &[
                        (0, &u),
                        (1, cur),
                        (2, &self.conv_wt[li]),
                        (3, &self.conv_b[li]),
                        (4, other),
                    ],
                    [chw.div_ceil(128) as u32, (cout / 64) as u32, 2],
                );
                std::mem::swap(&mut cur, &mut other);
                c = cout;
                li += 1;
            }
            let chw = cw * ch;
            let p = DistParams {
                c: c as u32,
                hw: chw as u32,
                stride: (c * chw) as u32,
                pad: 0,
            };
            let u = kernel::uniform(dev, "lpips_dist", &p);
            self.dist.dispatch_linear(
                dev,
                &mut enc,
                &[(0, &u), (1, cur), (2, &self.lin[b]), (3, &dist_bufs[b])],
                (chw as u32).div_ceil(256),
            );
            sizes[b] = (cw, ch);
        }
        ctx.queue.submit(Some(enc.finish()));
        let reqs: Vec<(&wgpu::Buffer, u64)> = dist_bufs
            .iter()
            .zip(&sizes)
            .map(|(b, &(w, h))| (b, (w * h * 4) as u64))
            .collect();
        let data = kernel::read_back_many(dev, &ctx.queue, &reqs);
        let mut out = [0f64; 5];
        for (b, d) in data.iter().enumerate() {
            let v: &[f32] = bytemuck::cast_slice(d);
            ensure!(!v.is_empty(), "LPIPS layer {b} is empty");
            out[b] = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        }
        Ok(out)
    }
}

/// f64 CPU reference of the same network (slow; for tests on small images).
pub fn lpips_cpu(wts: &LpipsWeights, x: &[f32], y: &[f32], w: usize, h: usize) -> [f64; 5] {
    let feats = |img: &[f32]| -> Vec<(Vec<f64>, usize, usize, usize)> {
        let hw = w * h;
        let mut cur: Vec<f64> = (0..3)
            .flat_map(|c| {
                (0..hw).map(move |p| ((img[p * 3 + c] - LPIPS_MEAN[c]) / LPIPS_STD[c]) as f64)
            })
            .collect();
        let (mut cw, mut ch, mut c) = (w, h, 3usize);
        let mut taps = Vec::new();
        let mut li = 0;
        for (b, &nconv) in BLOCKS.iter().enumerate() {
            if b > 0 {
                let (ow, oh) = (cw / 2, ch / 2);
                let mut o = vec![0.0; c * ow * oh];
                for ci in 0..c {
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let i = |yy: usize, xx: usize| cur[ci * cw * ch + yy * cw + xx];
                            o[ci * ow * oh + oy * ow + ox] = i(2 * oy, 2 * ox)
                                .max(i(2 * oy, 2 * ox + 1))
                                .max(i(2 * oy + 1, 2 * ox))
                                .max(i(2 * oy + 1, 2 * ox + 1));
                        }
                    }
                }
                cur = o;
                (cw, ch) = (ow, oh);
            }
            for _ in 0..nconv {
                let l = &wts.convs[li];
                let chw = cw * ch;
                let mut o = vec![0.0; l.cout * chw];
                o.par_chunks_mut(chw).enumerate().for_each(|(m, plane)| {
                    for yy in 0..ch {
                        for xx in 0..cw {
                            let mut acc = l.bias[m] as f64;
                            for ci in 0..l.cin {
                                for ky in 0..3 {
                                    let sy = yy as isize + ky as isize - 1;
                                    if sy < 0 || sy >= ch as isize {
                                        continue;
                                    }
                                    for kx in 0..3 {
                                        let sx = xx as isize + kx as isize - 1;
                                        if sx < 0 || sx >= cw as isize {
                                            continue;
                                        }
                                        acc += l.weight[((m * l.cin + ci) * 3 + ky) * 3 + kx]
                                            as f64
                                            * cur[ci * chw + sy as usize * cw + sx as usize];
                                    }
                                }
                            }
                            plane[yy * cw + xx] = acc.max(0.0);
                        }
                    }
                });
                cur = o;
                c = l.cout;
                li += 1;
            }
            taps.push((cur.clone(), c, cw, ch));
        }
        taps
    };
    let fx = feats(x);
    let fy = feats(y);
    let mut out = [0.0; 5];
    for b in 0..5 {
        let (a, c, cw, ch) = (&fx[b].0, fx[b].1, fx[b].2, fx[b].3);
        let bb = &fy[b].0;
        let hw = cw * ch;
        let mut sum = 0.0;
        for p in 0..hw {
            let nx = (0..c).map(|k| a[k * hw + p].powi(2)).sum::<f64>().sqrt() + 1e-10;
            let ny = (0..c).map(|k| bb[k * hw + p].powi(2)).sum::<f64>().sqrt() + 1e-10;
            sum += (0..c)
                .map(|k| wts.lins[b][k] as f64 * (a[k * hw + p] / nx - bb[k * hw + p] / ny).powi(2))
                .sum::<f64>();
        }
        out[b] = sum / hw as f64;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn weights_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(DEFAULT_WEIGHTS)
    }

    fn random_weights(seed: u64) -> LpipsWeights {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let convs = VGG_CHANNELS
            .iter()
            .map(|&(cin, cout)| {
                let s = (2.0 / (cin as f32 * 9.0)).sqrt();
                ConvLayer {
                    cin,
                    cout,
                    weight: (0..cout * cin * 9).map(|_| rng.gen_range(-s..s) * 1.7).collect(),
                    bias: (0..cout).map(|_| rng.gen_range(-0.1..0.1)).collect(),
                }
            })
            .collect();
        let lins = TAP_CHANNELS
            .iter()
            .map(|&c| (0..c).map(|_| rng.gen_range(0.0..0.2)).collect())
            .collect();
        LpipsWeights { convs, lins }
    }

    fn images(seed: u64, w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let x: Vec<f32> = (0..w * h * 3)
            .map(|i| {
                let p = i / 3;
                (((p % w) as f32 * 0.07).sin() * 0.4 + 0.5 + rng.gen_range(-0.1..0.1)).clamp(0.0, 1.0)
            })
            .collect();
        let y: Vec<f32> = x
            .iter()
            .map(|&v| (v + rng.gen_range(-0.15..0.15)).clamp(0.0, 1.0))
            .collect();
        (x, y)
    }

    fn check(wts: &LpipsWeights, w: usize, h: usize, seed: u64) {
        let Ok(ctx) = GpuContext::new() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let l = Lpips::new(&ctx, wts);
        let (x, y) = images(seed, w, h);
        let g = l.layer_distances(&ctx, &x, &y, w as u32, h as u32).unwrap();
        let c = lpips_cpu(wts, &x, &y, w, h);
        for b in 0..5 {
            let rel = (g[b] - c[b]).abs() / c[b].abs().max(1e-12);
            assert!(rel < 1e-4, "layer {b}: gpu {} cpu {} rel {rel}", g[b], c[b]);
        }
        // Identical images give 0 (up to f32 contraction differences).
        let z = l.distance(&ctx, &x, &x, w as u32, h as u32).unwrap();
        assert!(z.abs() < 1e-12, "identical images: {z}");
    }

    #[test]
    fn gpu_matches_cpu_random_weights_odd_size() {
        check(&random_weights(1), 53, 37, 7);
    }

    #[test]
    fn gpu_matches_cpu_real_weights() {
        let p = weights_path();
        if !p.is_file() {
            eprintln!("{} missing; skipping", p.display());
            return;
        }
        check(&LpipsWeights::load(&p).unwrap(), 67, 45, 3);
    }
}
