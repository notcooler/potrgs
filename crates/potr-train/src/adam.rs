//! GPU Adam (torch.optim.Adam semantics, D-FT) over the parameter buffers of a
//! [`GpuSplats`], one parameter group per INRIA group (xyz, f_dc, f_rest, opacity,
//! scaling, rotation). State (m, v) starts at zero; the step count is passed per call.

use anyhow::{ensure, Result};
use potr_render::backward::GradBuffers;
use potr_render::kernel::{shader_module, storage, uniform, Kernel};
use potr_render::{GpuContext, GpuSplats};

/// Learning rates per INRIA parameter group (constant over the run).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LearningRates {
    /// xyz (already multiplied by the spatial scale).
    pub position: f64,
    pub f_dc: f64,
    pub f_rest: f64,
    pub opacity: f64,
    pub scaling: f64,
    pub rotation: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamConfig {
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
}

impl Default for AdamConfig {
    /// INRIA: `torch.optim.Adam(l, lr=0.0, eps=1e-15)` with torch's default betas.
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-15,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AdamParams {
    n: u32,
    row: u32,
    n_first: u32,
    _pad0: u32,
    step_first: f32,
    step_rest: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc2_sqrt: f32,
    _pad1: [f32; 2],
}

/// First and second moments of one parameter buffer.
struct Moments {
    m: wgpu::Buffer,
    v: wgpu::Buffer,
    len: u64,
}

pub struct Adam {
    kernel: Kernel,
    /// means, rotations, log_scales, opacity, sh.
    moments: [Moments; 5],
    num_splats: u32,
    sh_row: u32,
    pub config: AdamConfig,
    pub lrs: LearningRates,
}

impl Adam {
    /// Fresh (zero) optimizer state for `splats`.
    pub fn new(ctx: &GpuContext, splats: &GpuSplats, lrs: LearningRates, config: AdamConfig) -> Result<Self> {
        let d = &ctx.device;
        let m = shader_module(d, "adam", include_str!("shaders/adam.wgsl"));
        let n = splats.num_splats as u64;
        let sh_row = splats.coeffs_per_splat * 3;
        let lens = [n * 3, n * 4, n * 3, n, n * sh_row as u64];
        let mk = |len: u64| -> Result<Moments> {
            potr_render::renderer::check_binding(ctx, len * 4, "Adam state")?;
            // `storage` buffers are created zeroed (wgpu zero-initialises).
            Ok(Moments {
                m: storage(d, "adam_m", len * 4),
                v: storage(d, "adam_v", len * 4),
                len,
            })
        };
        Ok(Self {
            kernel: Kernel::new(d, &m, "adam", "adam"),
            moments: [mk(lens[0])?, mk(lens[1])?, mk(lens[2])?, mk(lens[3])?, mk(lens[4])?],
            num_splats: splats.num_splats,
            sh_row,
            config,
            lrs,
        })
    }

    /// One optimizer step (`step` = 1, 2, ... since the state was created) with the
    /// gradients in `grads`. Submitted, not waited for.
    pub fn step(&self, ctx: &GpuContext, splats: &GpuSplats, grads: &GradBuffers, step: u32) -> Result<()> {
        ensure!(step >= 1, "Adam steps start at 1");
        ensure!(
            splats.num_splats == self.num_splats,
            "the model changed size since the optimizer was created"
        );
        let c = &self.config;
        let bc1 = 1.0 - c.beta1.powi(step as i32);
        let bc2_sqrt = (1.0 - c.beta2.powi(step as i32)).sqrt();
        let d = &ctx.device;
        let b = splats.buffers();
        let l = &self.lrs;
        // (param, grad, row, n_first, lr_first, lr_rest)
        let groups: [(&wgpu::Buffer, &wgpu::Buffer, u32, u32, f64, f64); 5] = [
            (b.means, grads.means, 3, 3, l.position, l.position),
            (b.rotations, grads.rotations, 4, 4, l.rotation, l.rotation),
            (b.log_scales, grads.log_scales, 3, 3, l.scaling, l.scaling),
            (b.opacity_logits, grads.opacity_logits, 1, 1, l.opacity, l.opacity),
            (b.sh, grads.sh, self.sh_row, 3, l.f_dc, l.f_rest),
        ];
        let mut enc = d.create_command_encoder(&Default::default());
        for (k, (param, grad, row, n_first, lr_first, lr_rest)) in groups.into_iter().enumerate() {
            let mo = &self.moments[k];
            let params = uniform(
                d,
                "adam_params",
                &AdamParams {
                    n: mo.len as u32,
                    row,
                    n_first,
                    _pad0: 0,
                    step_first: (lr_first / bc1) as f32,
                    step_rest: (lr_rest / bc1) as f32,
                    beta1: c.beta1 as f32,
                    beta2: c.beta2 as f32,
                    eps: c.eps as f32,
                    bc2_sqrt: bc2_sqrt as f32,
                    _pad1: [0.0; 2],
                },
            );
            self.kernel.dispatch_linear(
                d,
                &mut enc,
                &[(0, param), (1, grad), (2, &mo.m), (3, &mo.v), (4, &params)],
                (mo.len as u32).div_ceil(256),
            );
        }
        ctx.queue.submit(Some(enc.finish()));
        Ok(())
    }
}
