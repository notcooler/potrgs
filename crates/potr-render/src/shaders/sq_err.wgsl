// Copyright 2026 the potrgs authors. Licensed under the Apache License 2.0.
//
// Squared error of the current render c(x) against the fixed target c_t(x):
// partials[g] = sum over the 256 pixels of workgroup g of sum_ch (c - c_t)^2, summed
// in f32 with a fixed-order tree reduction (deterministic). The host adds the
// partials in f64 and divides by 3P: the MSE vs c_t that eq. 12 predicts changes by
// sum_{k in S} ΔMSE_k when S is removed.

struct SqErrParams {
    num_pixels: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> color: array<f32>;
@group(0) @binding(1) var<storage, read> target_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> partials: array<f32>;
@group(0) @binding(3) var<uniform> params: SqErrParams;

var<workgroup> s_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn sq_err(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let g = linear_workgroup(wid, nwg);
    let p = g * 256u + lid;
    var v = 0.0;
    if (p < params.num_pixels) {
        let i = p * 3u;
        let d = vec3<f32>(color[i], color[i + 1u], color[i + 2u])
            - vec3<f32>(target_rgb[i], target_rgb[i + 1u], target_rgb[i + 2u]);
        v = dot(d, d);
    }
    s_sum[lid] = v;
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        workgroupBarrier();
        if (lid < stride) {
            s_sum[lid] = s_sum[lid] + s_sum[lid + stride];
        }
    }
    // Dispatches wrapped into a 2D grid can have surplus workgroups past the end.
    if (lid == 0u && g * 256u < params.num_pixels) {
        partials[g] = s_sum[0];
    }
}
