// Copyright 2026 the potrgs authors. Licensed under the Apache License 2.0.
//
// One Adam step over a flat parameter buffer, exactly torch.optim.Adam's single-tensor
// update (torch 1.12, as used by INRIA 3DGS), in f32:
//   m = m * beta1 + (1 - beta1) * g
//   v = v * beta2 + (1 - beta2) * g * g
//   denom = sqrt(v) / sqrt(1 - beta2^t) + eps
//   p = p - (lr / (1 - beta1^t)) * m / denom
// Within each row of `row` floats, the first `n_first` use step_first (lr_first / bc1),
// the rest step_rest (for the SH buffer: f_dc vs f_rest learning rates).

struct AdamParams {
    n: u32,
    row: u32,
    n_first: u32,
    _pad0: u32,
    step_first: f32,   // lr_first / (1 - beta1^t)
    step_rest: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc2_sqrt: f32,     // sqrt(1 - beta2^t)
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<storage, read_write> param: array<f32>;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> exp_avg: array<f32>;
@group(0) @binding(3) var<storage, read_write> exp_avg_sq: array<f32>;
@group(0) @binding(4) var<uniform> p: AdamParams;

@compute @workgroup_size(256)
fn adam(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = linear_workgroup(wid, nwg) * 256u + lid;
    if (i >= p.n) {
        return;
    }
    let g = grad[i];
    let m = exp_avg[i] * p.beta1 + (1.0 - p.beta1) * g;
    let v = exp_avg_sq[i] * p.beta2 + (1.0 - p.beta2) * g * g;
    exp_avg[i] = m;
    exp_avg_sq[i] = v;
    let denom = sqrt(v) / p.bc2_sqrt + p.eps;
    var step = p.step_rest;
    if ((i % p.row) < p.n_first) {
        step = p.step_first;
    }
    param[i] = param[i] + (-step) * (m / denom);
}
