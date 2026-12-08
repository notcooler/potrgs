// Copyright 2026 the potrgs authors. Licensed under the Apache License 2.0.
//
// LPIPS (VGG16, v0.1) as in INRIA's lpipsPyTorch: 3x3 conv + bias + ReLU (implicit
// GEMM), 2x2 max pooling, and the per-pixel layer distance
// sum_c lin[c] * (fx / (|fx| + 1e-10) - fy / (|fy| + 1e-10))^2.
// Feature maps are planar f32 [batch][channel][h][w]; the batch is (x, y).

struct ConvParams {
    cin: u32,
    cout: u32,
    h: u32,
    w: u32,
    kdim: u32,          // cin * 9
    in_stride: u32,     // elements per batch item of the input
    out_stride: u32,    // elements per batch item of the output
    pad: u32,
}

@group(0) @binding(0) var<uniform> cp: ConvParams;
@group(0) @binding(1) var<storage, read> c_in: array<f32>;
// Weights transposed to [kdim][cout] (k = ci * 9 + ky * 3 + kx), so loads coalesce.
@group(0) @binding(2) var<storage, read> c_wt: array<f32>;
@group(0) @binding(3) var<storage, read> c_bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c_out: array<f32>;

// Tile: 64 output channels x 128 pixels x 16 k per step; 256 threads, each computes
// 4 channels x 8 pixels.
var<workgroup> sa: array<vec4<f32>, 256>;   // [16 k][16 vec4 of channels]
var<workgroup> sb: array<vec4<f32>, 512>;   // [16 k][32 vec4 of pixels]

fn conv_store(base: u32, hw: u32, m: u32, bias: vec4<f32>, n: u32, v: vec4<f32>) {
    if (n < hw) {
        let r = max(v + bias, vec4<f32>(0.0));
        c_out[base + m * hw + n] = r.x;
        c_out[base + (m + 1u) * hw + n] = r.y;
        c_out[base + (m + 2u) * hw + n] = r.z;
        c_out[base + (m + 3u) * hw + n] = r.w;
    }
}

@compute @workgroup_size(256)
fn conv3x3_relu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let hw = cp.h * cp.w;
    let n0 = wg.x * 128u;
    let m0 = wg.y * 64u;
    let in_base = wg.z * cp.in_stride;
    let out_base = wg.z * cp.out_stride;

    // Pixel loads: column ln, k rows lk0 + 2 j.
    let ln = li % 128u;
    let lk0 = li / 128u;
    let n = n0 + ln;
    let nvalid = n < hw;
    let py = i32(n / cp.w);
    let px = i32(n % cp.w);
    // Weight loads: channel am, k rows ak0 + 4 j.
    let am = li % 64u;
    let ak0 = li / 64u;
    // Micro-tile.
    let tm = li / 16u;
    let tn = li % 16u;

    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    var a4 = vec4<f32>(0.0);
    var a5 = vec4<f32>(0.0);
    var a6 = vec4<f32>(0.0);
    var a7 = vec4<f32>(0.0);

    for (var k0 = 0u; k0 < cp.kdim; k0 += 16u) {
        for (var j = 0u; j < 4u; j++) {
            let kk = ak0 + 4u * j;
            let k = k0 + kk;
            var v = 0.0;
            if (k < cp.kdim) {
                v = c_wt[k * cp.cout + m0 + am];
            }
            sa[kk * 16u + am / 4u][am % 4u] = v;
        }
        for (var j = 0u; j < 8u; j++) {
            let kk = lk0 + 2u * j;
            let k = k0 + kk;
            var v = 0.0;
            if (k < cp.kdim && nvalid) {
                let ci = k / 9u;
                let r = k % 9u;
                let yy = py + i32(r / 3u) - 1;
                let xx = px + i32(r % 3u) - 1;
                if (yy >= 0 && yy < i32(cp.h) && xx >= 0 && xx < i32(cp.w)) {
                    v = c_in[in_base + ci * hw + u32(yy) * cp.w + u32(xx)];
                }
            }
            sb[kk * 32u + ln / 4u][ln % 4u] = v;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk++) {
            let a = sa[kk * 16u + tm];
            let b0 = sb[kk * 32u + tn * 2u];
            let b1 = sb[kk * 32u + tn * 2u + 1u];
            a0 = fma(a, vec4<f32>(b0.x), a0);
            a1 = fma(a, vec4<f32>(b0.y), a1);
            a2 = fma(a, vec4<f32>(b0.z), a2);
            a3 = fma(a, vec4<f32>(b0.w), a3);
            a4 = fma(a, vec4<f32>(b1.x), a4);
            a5 = fma(a, vec4<f32>(b1.y), a5);
            a6 = fma(a, vec4<f32>(b1.z), a6);
            a7 = fma(a, vec4<f32>(b1.w), a7);
        }
        workgroupBarrier();
    }

    let m = m0 + tm * 4u;
    let bias = vec4<f32>(c_bias[m], c_bias[m + 1u], c_bias[m + 2u], c_bias[m + 3u]);
    let nb = n0 + tn * 8u;
    conv_store(out_base, hw, m, bias, nb, a0);
    conv_store(out_base, hw, m, bias, nb + 1u, a1);
    conv_store(out_base, hw, m, bias, nb + 2u, a2);
    conv_store(out_base, hw, m, bias, nb + 3u, a3);
    conv_store(out_base, hw, m, bias, nb + 4u, a4);
    conv_store(out_base, hw, m, bias, nb + 5u, a5);
    conv_store(out_base, hw, m, bias, nb + 6u, a6);
    conv_store(out_base, hw, m, bias, nb + 7u, a7);
}

struct PoolParams {
    planes: u32,   // batch * channels
    h: u32,
    w: u32,
    oh: u32,
    ow: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> pp: PoolParams;
@group(0) @binding(1) var<storage, read> p_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> p_out: array<f32>;

// torch MaxPool2d(kernel 2, stride 2), floor mode.
@compute @workgroup_size(256)
fn maxpool2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
            @builtin(local_invocation_index) li: u32) {
    let idx = linear_workgroup(wid, nwg) * 256u + li;
    let ohw = pp.oh * pp.ow;
    if (idx >= pp.planes * ohw) {
        return;
    }
    let plane = idx / ohw;
    let r = idx % ohw;
    let oy = r / pp.ow;
    let ox = r % pp.ow;
    let base = plane * pp.h * pp.w + (2u * oy) * pp.w + 2u * ox;
    let v = max(max(p_in[base], p_in[base + 1u]), max(p_in[base + pp.w], p_in[base + pp.w + 1u]));
    p_out[idx] = v;
}

struct DistParams {
    c: u32,
    hw: u32,
    stride: u32,   // elements per batch item (c * hw)
    pad: u32,
}

@group(0) @binding(0) var<uniform> dp: DistParams;
@group(0) @binding(1) var<storage, read> d_feat: array<f32>;
@group(0) @binding(2) var<storage, read> d_lin: array<f32>;
@group(0) @binding(3) var<storage, read_write> d_out: array<f32>;

@compute @workgroup_size(256)
fn layer_dist(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
              @builtin(local_invocation_index) li: u32) {
    let p = linear_workgroup(wid, nwg) * 256u + li;
    if (p >= dp.hw) {
        return;
    }
    var sx = 0.0;
    var sy = 0.0;
    for (var c = 0u; c < dp.c; c++) {
        let fx = d_feat[c * dp.hw + p];
        let fy = d_feat[dp.stride + c * dp.hw + p];
        sx += fx * fx;
        sy += fy * fy;
    }
    let nx = sqrt(sx) + 1e-10;
    let ny = sqrt(sy) + 1e-10;
    var d = 0.0;
    for (var c = 0u; c < dp.c; c++) {
        let e = d_feat[c * dp.hw + p] / nx - d_feat[dp.stride + c * dp.hw + p] / ny;
        d += d_lin[c] * (e * e);
    }
    d_out[p] = d;
}
