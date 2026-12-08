//! potr-train: the INRIA-faithful fine-tuning routine of POTR-FT (Sec. IV-F, D-FT).
//!
//! Fine-tuning continues INRIA 3DGS training "as if past iteration 30k": loss
//! 0.8·L1 + 0.2·(1 − SSIM) on one random training view per iteration (INRIA's
//! `viewpoint_stack.pop(randint(...))`, refilled when empty), Adam (β 0.9/0.999,
//! ε 1e-15) with fresh state and INRIA's per-group learning rates, the position rate at
//! its final decayed value 1.6e-6 × cameras_extent, SH degree 3, no densification, no
//! opacity reset, the dataset's background (black for T&T). Forward and backward run on
//! the GPU (potr-render); the loss and its gradient on the CPU (f64).

pub mod adam;
pub mod loss;

use anyhow::{ensure, Result};
use rand::{Rng, SeedableRng};
use std::time::Instant;

use potr_render::backward::{BackwardOptions, BackwardPass};
use potr_render::kernel::read_back;
use potr_render::{Camera, ForwardState, GpuContext, GpuSplats, RenderOptions, Renderer, Splats};

pub use adam::{Adam, AdamConfig, LearningRates};
pub use loss::{l1_dssim, ssim_with_grad, LossOutput};

/// INRIA `getNerfppNorm(train_cam_infos)["radius"]`: 1.1 × the largest distance of a
/// training-camera centre from the mean centre. INRIA uses it as `cameras_extent`, the
/// spatial learning-rate scale of the positions.
pub fn cameras_extent(cams: &[Camera]) -> f64 {
    if cams.is_empty() {
        return 0.0;
    }
    let centres: Vec<[f64; 3]> = cams.iter().map(|c| c.center()).collect();
    let n = centres.len() as f64;
    let mean: [f64; 3] = std::array::from_fn(|k| centres.iter().map(|c| c[k]).sum::<f64>() / n);
    let diag = centres
        .iter()
        .map(|c| {
            ((c[0] - mean[0]).powi(2) + (c[1] - mean[1]).powi(2) + (c[2] - mean[2]).powi(2)).sqrt()
        })
        .fold(0.0, f64::max);
    diag * 1.1
}

/// INRIA OptimizationParams defaults (the release used for the pretrained models).
pub mod inria {
    pub const POSITION_LR_INIT: f64 = 0.00016;
    pub const POSITION_LR_FINAL: f64 = 0.0000016;
    pub const POSITION_LR_DELAY_MULT: f64 = 0.01;
    pub const POSITION_LR_MAX_STEPS: u32 = 30_000;
    pub const FEATURE_LR: f64 = 0.0025;
    pub const OPACITY_LR: f64 = 0.05;
    pub const SCALING_LR: f64 = 0.005;
    pub const ROTATION_LR: f64 = 0.001;
    pub const LAMBDA_DSSIM: f64 = 0.2;
    pub const ITERATIONS: u32 = 30_000;

    /// INRIA `get_expon_lr_func(lr_init, lr_final, lr_delay_steps = 0, ...)` at `step`
    /// (log-linear from init to final over max_steps, clipped). With
    /// lr_delay_steps = 0 the delay multiplier is 1.
    pub fn expon_lr(lr_init: f64, lr_final: f64, max_steps: u32, step: u32) -> f64 {
        if lr_init == 0.0 && lr_final == 0.0 {
            return 0.0;
        }
        let t = (step as f64 / max_steps as f64).clamp(0.0, 1.0);
        (lr_init.ln() * (1.0 - t) + lr_final.ln() * t).exp()
    }
}

/// Fine-tuning configuration (D-FT, D-LR).
#[derive(Clone, Debug)]
pub struct FineTuneConfig {
    pub iterations: u32,
    pub lrs: LearningRates,
    pub adam: AdamConfig,
    pub lambda_dssim: f64,
    /// Seed of the view-order RNG.
    pub seed: u64,
    pub background: [f32; 3],
    /// Clamp the render to [0, 1] before the loss (newer INRIA versions do; the
    /// original release that trained the pretrained models does not). Default false.
    pub clamp_render: bool,
    pub backward: BackwardOptions,
}

impl FineTuneConfig {
    /// INRIA's settings continued past iteration 30k (D-FT): positions at the final
    /// decayed rate × `extent` (cameras_extent), the other groups at their constant
    /// rates.
    pub fn inria(extent: f64, iterations: u32) -> Self {
        let pos = inria::expon_lr(
            inria::POSITION_LR_INIT * extent,
            inria::POSITION_LR_FINAL * extent,
            inria::POSITION_LR_MAX_STEPS,
            inria::ITERATIONS + 1,
        );
        Self {
            iterations,
            lrs: LearningRates {
                position: pos,
                f_dc: inria::FEATURE_LR,
                f_rest: inria::FEATURE_LR / 20.0,
                opacity: inria::OPACITY_LR,
                scaling: inria::SCALING_LR,
                rotation: inria::ROTATION_LR,
            },
            adam: AdamConfig::default(),
            lambda_dssim: inria::LAMBDA_DSSIM,
            seed: 0,
            background: [0.0; 3],
            clamp_render: false,
            backward: BackwardOptions::default(),
        }
    }
}

/// A training view: camera and ground-truth image (interleaved RGB in [0, 1]).
#[derive(Clone, Debug)]
pub struct TrainView {
    pub camera: Camera,
    pub image: Vec<f32>,
}

/// Per-iteration record.
#[derive(Clone, Copy, Debug)]
pub struct IterStats {
    pub iteration: u32,
    pub view: usize,
    pub loss: f64,
    pub l1: f64,
    pub ssim: f64,
    /// Host wall time of the iteration, ms.
    pub ms: f64,
}

/// Timing totals (host wall time, s).
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    /// Forward pass incl. its blocking intersection-count readback (which also waits
    /// for the previous iteration's backward + Adam).
    pub forward: f64,
    pub readback: f64,
    pub loss: f64,
    /// Recording + submitting backward and Adam (GPU work overlaps the next forward).
    pub backward_submit: f64,
    pub total: f64,
}

#[derive(Clone, Debug)]
pub struct FineTuneResult {
    pub splats: Splats,
    pub iterations: Vec<IterStats>,
    pub timing: Timing,
}

/// INRIA's camera choice: pop a uniformly random element of the stack of remaining
/// views (`viewpoint_stack.pop(randint(0, len - 1))`), refilling it with all views in
/// order when empty.
pub struct ViewPicker {
    stack: Vec<usize>,
    n: usize,
    rng: rand_chacha::ChaCha8Rng,
}

impl ViewPicker {
    pub fn new(n: usize, seed: u64) -> Self {
        Self {
            stack: Vec::new(),
            n,
            rng: rand_chacha::ChaCha8Rng::seed_from_u64(seed),
        }
    }

    pub fn next_view(&mut self) -> usize {
        if self.stack.is_empty() {
            self.stack = (0..self.n).collect();
        }
        let k = self.rng.gen_range(0..self.stack.len());
        self.stack.remove(k)
    }
}

/// Fine-tune `splats` for `cfg.iterations` iterations on `views` (training views only).
/// `progress` is called after every iteration.
pub fn finetune(
    ctx: &GpuContext,
    renderer: &Renderer,
    splats: &Splats,
    views: &[TrainView],
    cfg: &FineTuneConfig,
    mut progress: impl FnMut(&IterStats),
) -> Result<FineTuneResult> {
    ensure!(!views.is_empty(), "no training views");
    ensure!(!splats.is_empty(), "empty model");
    for v in views {
        ensure!(
            v.image.len() == v.camera.width as usize * v.camera.height as usize * 3,
            "ground-truth image of view {} has the wrong size",
            v.camera.name
        );
    }
    let start = Instant::now();
    let gpu = GpuSplats::upload(ctx, splats)?;
    let adam = Adam::new(ctx, &gpu, cfg.lrs, cfg.adam)?;
    let mut state = ForwardState::new(ctx);
    let mut bwd = BackwardPass::new(ctx);
    let ropts = RenderOptions {
        background: cfg.background,
        ..Default::default()
    };
    let mut picker = ViewPicker::new(views.len(), cfg.seed);
    let mut stats = Vec::with_capacity(cfg.iterations as usize);
    let mut timing = Timing::default();
    for it in 1..=cfg.iterations {
        let t0 = Instant::now();
        let vi = picker.next_view();
        let v = &views[vi];
        let (w, h) = (v.camera.width as usize, v.camera.height as usize);
        renderer.forward(ctx, &gpu, &v.camera, &ropts, &mut state)?;
        let t1 = Instant::now();
        let raw: Vec<f32> = bytemuck::pod_collect_to_vec(&read_back(
            &ctx.device,
            &ctx.queue,
            state.color(),
            (w * h * 12) as u64,
        ));
        let t2 = Instant::now();
        let clamped: Vec<f32>;
        let img: &[f32] = if cfg.clamp_render {
            clamped = raw.iter().map(|x| x.clamp(0.0, 1.0)).collect();
            &clamped
        } else {
            &raw
        };
        let mut lo = l1_dssim(img, &v.image, w, h, cfg.lambda_dssim);
        if cfg.clamp_render {
            // torch clamp backward: the gradient passes only where 0 <= x <= 1.
            for (g, x) in lo.grad.iter_mut().zip(&raw) {
                if !(0.0..=1.0).contains(x) {
                    *g = 0.0;
                }
            }
        }
        let t3 = Instant::now();
        bwd.run(ctx, &gpu, &state, &v.camera, &ropts, &lo.grad, &cfg.backward)?;
        adam.step(ctx, &gpu, &bwd.grads(), it)?;
        let t4 = Instant::now();
        timing.forward += (t1 - t0).as_secs_f64();
        timing.readback += (t2 - t1).as_secs_f64();
        timing.loss += (t3 - t2).as_secs_f64();
        timing.backward_submit += (t4 - t3).as_secs_f64();
        let s = IterStats {
            iteration: it,
            view: vi,
            loss: lo.loss,
            l1: lo.l1,
            ssim: lo.ssim,
            ms: (t4 - t0).as_secs_f64() * 1e3,
        };
        progress(&s);
        stats.push(s);
    }
    ctx.wait();
    let out = gpu.download(ctx);
    timing.total = start.elapsed().as_secs_f64();
    Ok(FineTuneResult {
        splats: out,
        iterations: stats,
        timing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_lr_is_the_final_decayed_value() {
        let c = FineTuneConfig::inria(5.0, 500);
        assert!((c.lrs.position - 1.6e-6 * 5.0).abs() < 1e-18);
        assert!((c.lrs.f_rest - 2.5e-3 / 20.0).abs() < 1e-18);
        // The schedule itself: init at 0, final at 30k, log-linear in between.
        let mid = inria::expon_lr(1.6e-4, 1.6e-6, 30_000, 15_000);
        assert!((mid - 1.6e-5).abs() < 1e-15);
    }

    #[test]
    fn cameras_extent_matches_nerfpp_norm() {
        let mk = |c: [f64; 3]| potr_render::synthetic::camera_at(
            8, 8, 8.0, 8.0, 4.0, 4.0, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], c,
        );
        let cams = vec![mk([0.0, 0.0, 0.0]), mk([2.0, 0.0, 0.0]), mk([1.0, 3.0, 0.0])];
        // mean (1, 1, 0); distances sqrt(2), sqrt(2), 2 -> 2.2.
        assert!((cameras_extent(&cams) - 2.2).abs() < 1e-12);
    }

    #[test]
    fn view_picker_visits_every_view_once_per_epoch() {
        let mut p = ViewPicker::new(7, 3);
        for _ in 0..3 {
            let mut seen: Vec<usize> = (0..7).map(|_| p.next_view()).collect();
            seen.sort();
            assert_eq!(seen, (0..7).collect::<Vec<_>>());
        }
    }
}
