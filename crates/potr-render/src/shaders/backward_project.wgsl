// Copyright 2026 the potrgs authors. Licensed under the Apache License 2.0.
//
// Backward pass of the per-splat projection (milestone 6, D-BWD): from the
// accumulated screen-space gradients (backward_raster.wgsl, v2d) to the raw INRIA
// parameters. Replicates INRIA diff-gaussian-rasterization BACKWARD::preprocess
// (computeCov2DCUDA, preprocessCUDA, computeColorFromSH, computeCov3D) plus the
// PyTorch activations of the INRIA model (exp scale, F.normalize rotation, sigmoid
// opacity), including INRIA's approximations:
//   * conic -> 2D covariance with denom2inv = 1 / (denom^2 + 1e-7);
//   * Jacobian clamp: where tx/tz (ty/tz) is outside +-1.3 tan(fov/2) the gradient
//     through J's tx (ty) is zeroed, and dJ/dtz uses the clamped tx, ty (INRIA's
//     x_grad_mul / y_grad_mul); not the exact derivative of the clamped forward;
//   * SH colour: zero gradient for channels clamped by max(c + 0.5, 0); the view
//     direction's gradient flows into the mean (dnormvdv);
//   * the mean-2D gradient via the perspective division with INRIA's 1/(z + 1e-7).
// Splats culled in this view (tiles_touched == 0, INRIA radii == 0) get zero
// gradients. Every output entry is written, so the gradient buffers need no clearing.

struct Cam {
    view: mat4x4<f32>,      // world -> camera (column-major)
    cam_pos: vec4<f32>,     // xyz
    intr: vec4<f32>,        // fx, fy, cx, cy
    tanfov: vec4<f32>,      // tan(fovx/2), tan(fovy/2), near, 0
    dims: vec4<u32>,        // width, height, grid_w, grid_h
    counts: vec4<u32>,      // num splats, coeffs per splat, sh degree, 0
}

@group(0) @binding(0) var<storage, read> means: array<f32>;
@group(0) @binding(1) var<storage, read> rots: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> log_scales: array<f32>;
@group(0) @binding(3) var<storage, read> opacity_logits: array<f32>;
@group(0) @binding(4) var<storage, read> sh: array<f32>;
@group(0) @binding(5) var<storage, read> tiles_touched: array<u32>;
// 3 vec4 per splat: (dx, dy, dconic.a, dconic.b_half), (dconic.c, dopacity, dr, dg), (db, 0, 0, 0)
@group(0) @binding(6) var<storage, read> v2d: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> g_means: array<f32>;
@group(0) @binding(8) var<storage, read_write> g_rots: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> g_log_scales: array<f32>;
@group(0) @binding(10) var<storage, read_write> g_opacity: array<f32>;
@group(0) @binding(11) var<storage, read_write> g_sh: array<f32>;
@group(0) @binding(12) var<uniform> cam: Cam;

const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_1: f32 = -1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_3: f32 = -1.0925484305920792;
const SH_C2_4: f32 = 0.5462742152960396;
const SH_C3_0: f32 = -0.5900435899266435;
const SH_C3_1: f32 = 2.890611442640554;
const SH_C3_2: f32 = -0.4570457994644658;
const SH_C3_3: f32 = 0.3731763325901154;
const SH_C3_4: f32 = -0.4570457994644658;
const SH_C3_5: f32 = 1.445305721320277;
const SH_C3_6: f32 = -0.5900435899266435;

fn coeff(base: u32, i: u32) -> vec3<f32> {
    let b = base + i * 3u;
    return vec3<f32>(sh[b], sh[b + 1u], sh[b + 2u]);
}

fn put_sh(base: u32, i: u32, v: vec3<f32>) {
    let b = base + i * 3u;
    g_sh[b] = v.x;
    g_sh[b + 1u] = v.y;
    g_sh[b + 2u] = v.z;
}

// Same expression and order as project.wgsl color_from_sh (before the clamp), so the
// clamp decision is the forward pass's.
fn raw_color(base: u32, deg: u32, dir: vec3<f32>) -> vec3<f32> {
    var result = SH_C0 * coeff(base, 0u);
    if (deg > 0u) {
        let x = dir.x;
        let y = dir.y;
        let z = dir.z;
        result = result - SH_C1 * y * coeff(base, 1u) + SH_C1 * z * coeff(base, 2u) - SH_C1 * x * coeff(base, 3u);
        if (deg > 1u) {
            let xx = x * x;
            let yy = y * y;
            let zz = z * z;
            let xy = x * y;
            let yz = y * z;
            let xz = x * z;
            result = result +
                SH_C2_0 * xy * coeff(base, 4u) +
                SH_C2_1 * yz * coeff(base, 5u) +
                SH_C2_2 * (2.0 * zz - xx - yy) * coeff(base, 6u) +
                SH_C2_3 * xz * coeff(base, 7u) +
                SH_C2_4 * (xx - yy) * coeff(base, 8u);
            if (deg > 2u) {
                result = result +
                    SH_C3_0 * y * (3.0 * xx - yy) * coeff(base, 9u) +
                    SH_C3_1 * xy * z * coeff(base, 10u) +
                    SH_C3_2 * y * (4.0 * zz - xx - yy) * coeff(base, 11u) +
                    SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * coeff(base, 12u) +
                    SH_C3_4 * x * (4.0 * zz - xx - yy) * coeff(base, 13u) +
                    SH_C3_5 * z * (xx - yy) * coeff(base, 14u) +
                    SH_C3_6 * x * (xx - 3.0 * yy) * coeff(base, 15u);
            }
        }
    }
    result += vec3<f32>(0.5);
    return result;
}

// INRIA computeColorFromSH backward: writes dL/dsh and returns dL/dmean (direction part).
fn sh_backward(base: u32, deg: u32, dir_orig: vec3<f32>, dl_drgb: vec3<f32>) -> vec3<f32> {
    let dir = dir_orig / length(dir_orig);
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    var drgb_dx = vec3<f32>(0.0);
    var drgb_dy = vec3<f32>(0.0);
    var drgb_dz = vec3<f32>(0.0);
    put_sh(base, 0u, SH_C0 * dl_drgb);
    if (deg > 0u) {
        put_sh(base, 1u, (-SH_C1 * y) * dl_drgb);
        put_sh(base, 2u, (SH_C1 * z) * dl_drgb);
        put_sh(base, 3u, (-SH_C1 * x) * dl_drgb);
        drgb_dx = -SH_C1 * coeff(base, 3u);
        drgb_dy = -SH_C1 * coeff(base, 1u);
        drgb_dz = SH_C1 * coeff(base, 2u);
        if (deg > 1u) {
            let xx = x * x;
            let yy = y * y;
            let zz = z * z;
            let xy = x * y;
            let yz = y * z;
            let xz = x * z;
            put_sh(base, 4u, (SH_C2_0 * xy) * dl_drgb);
            put_sh(base, 5u, (SH_C2_1 * yz) * dl_drgb);
            put_sh(base, 6u, (SH_C2_2 * (2.0 * zz - xx - yy)) * dl_drgb);
            put_sh(base, 7u, (SH_C2_3 * xz) * dl_drgb);
            put_sh(base, 8u, (SH_C2_4 * (xx - yy)) * dl_drgb);
            drgb_dx += SH_C2_0 * y * coeff(base, 4u) + SH_C2_2 * 2.0 * -x * coeff(base, 6u) + SH_C2_3 * z * coeff(base, 7u) + SH_C2_4 * 2.0 * x * coeff(base, 8u);
            drgb_dy += SH_C2_0 * x * coeff(base, 4u) + SH_C2_1 * z * coeff(base, 5u) + SH_C2_2 * 2.0 * -y * coeff(base, 6u) + SH_C2_4 * 2.0 * -y * coeff(base, 8u);
            drgb_dz += SH_C2_1 * y * coeff(base, 5u) + SH_C2_2 * 2.0 * 2.0 * z * coeff(base, 6u) + SH_C2_3 * x * coeff(base, 7u);
            if (deg > 2u) {
                put_sh(base, 9u, (SH_C3_0 * y * (3.0 * xx - yy)) * dl_drgb);
                put_sh(base, 10u, (SH_C3_1 * xy * z) * dl_drgb);
                put_sh(base, 11u, (SH_C3_2 * y * (4.0 * zz - xx - yy)) * dl_drgb);
                put_sh(base, 12u, (SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)) * dl_drgb);
                put_sh(base, 13u, (SH_C3_4 * x * (4.0 * zz - xx - yy)) * dl_drgb);
                put_sh(base, 14u, (SH_C3_5 * z * (xx - yy)) * dl_drgb);
                put_sh(base, 15u, (SH_C3_6 * x * (xx - 3.0 * yy)) * dl_drgb);
                drgb_dx += SH_C3_0 * coeff(base, 9u) * 3.0 * 2.0 * xy +
                    SH_C3_1 * coeff(base, 10u) * yz +
                    SH_C3_2 * coeff(base, 11u) * -2.0 * xy +
                    SH_C3_3 * coeff(base, 12u) * -3.0 * 2.0 * xz +
                    SH_C3_4 * coeff(base, 13u) * (-3.0 * xx + 4.0 * zz - yy) +
                    SH_C3_5 * coeff(base, 14u) * 2.0 * xz +
                    SH_C3_6 * coeff(base, 15u) * 3.0 * (xx - yy);
                drgb_dy += SH_C3_0 * coeff(base, 9u) * 3.0 * (xx - yy) +
                    SH_C3_1 * coeff(base, 10u) * xz +
                    SH_C3_2 * coeff(base, 11u) * (-3.0 * yy + 4.0 * zz - xx) +
                    SH_C3_3 * coeff(base, 12u) * -3.0 * 2.0 * yz +
                    SH_C3_4 * coeff(base, 13u) * -2.0 * xy +
                    SH_C3_5 * coeff(base, 14u) * -2.0 * yz +
                    SH_C3_6 * coeff(base, 15u) * -3.0 * 2.0 * xy;
                drgb_dz += SH_C3_1 * coeff(base, 10u) * xy +
                    SH_C3_2 * coeff(base, 11u) * 4.0 * 2.0 * yz +
                    SH_C3_3 * coeff(base, 12u) * 3.0 * (2.0 * zz - xx - yy) +
                    SH_C3_4 * coeff(base, 13u) * 4.0 * 2.0 * xz +
                    SH_C3_5 * coeff(base, 14u) * (xx - yy);
            }
        }
    }
    let dl_ddir = vec3<f32>(dot(drgb_dx, dl_drgb), dot(drgb_dy, dl_drgb), dot(drgb_dz, dl_drgb));
    // INRIA dnormvdv(dir_orig, dl_ddir).
    let v = dir_orig;
    let sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
    let invsum32 = 1.0 / sqrt(sum2 * sum2 * sum2);
    return vec3<f32>(
        ((sum2 - v.x * v.x) * dl_ddir.x - v.y * v.x * dl_ddir.y - v.z * v.x * dl_ddir.z) * invsum32,
        (-v.x * v.y * dl_ddir.x + (sum2 - v.y * v.y) * dl_ddir.y - v.z * v.y * dl_ddir.z) * invsum32,
        (-v.x * v.z * dl_ddir.x - v.y * v.z * dl_ddir.y + (sum2 - v.z * v.z) * dl_ddir.z) * invsum32,
    );
}

fn outer(a: vec3<f32>, b: vec3<f32>) -> mat3x3<f32> {
    // Column k = a * b[k].
    return mat3x3<f32>(a * b.x, a * b.y, a * b.z);
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = linear_workgroup(wid, nwg) * 256u + lid;
    if (idx >= cam.counts.x) {
        return;
    }
    let nc = cam.counts.y;
    let deg = cam.counts.z;
    let base = idx * nc * 3u;
    if (tiles_touched[idx] == 0u) {
        g_means[idx * 3u] = 0.0;
        g_means[idx * 3u + 1u] = 0.0;
        g_means[idx * 3u + 2u] = 0.0;
        g_rots[idx] = vec4<f32>(0.0);
        g_log_scales[idx * 3u] = 0.0;
        g_log_scales[idx * 3u + 1u] = 0.0;
        g_log_scales[idx * 3u + 2u] = 0.0;
        g_opacity[idx] = 0.0;
        for (var i = 0u; i < nc * 3u; i++) {
            g_sh[base + i] = 0.0;
        }
        return;
    }

    let gv0 = v2d[idx * 3u];
    let gv1 = v2d[idx * 3u + 1u];
    let gv2 = v2d[idx * 3u + 2u];
    let gxy = gv0.xy;
    let gcon = vec3<f32>(gv0.z, gv0.w, gv1.x);
    let gop = gv1.y;
    let gcol = vec3<f32>(gv1.z, gv1.w, gv2.x);

    let p = vec3<f32>(means[idx * 3u], means[idx * 3u + 1u], means[idx * 3u + 2u]);
    let pv = (cam.view * vec4<f32>(p, 1.0)).xyz;

    // Forward recomputation (project.wgsl).
    let q_raw = rots[idx];
    let qlen2 = dot(q_raw, q_raw);
    var q = vec4<f32>(0.0);
    if (qlen2 > 0.0) {
        q = normalize(q_raw);
    }
    let r = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    let R = mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y)),
        vec3<f32>(2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x)),
        vec3<f32>(2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y)),
    );
    let s = exp(vec3<f32>(log_scales[idx * 3u], log_scales[idx * 3u + 1u], log_scales[idx * 3u + 2u]));
    let M = mat3x3<f32>(R[0] * s.x, R[1] * s.y, R[2] * s.z);
    let sigma = M * transpose(M);

    let fx = cam.intr.x;
    let fy = cam.intr.y;
    let limx = 1.3 * cam.tanfov.x;
    let limy = 1.3 * cam.tanfov.y;
    let txtz = pv.x / pv.z;
    let tytz = pv.y / pv.z;
    let tx = min(limx, max(-limx, txtz)) * pv.z;
    let ty = min(limy, max(-limy, tytz)) * pv.z;
    let tz = pv.z;
    let j0 = vec3<f32>(fx / tz, 0.0, -(fx * tx) / (tz * tz));
    let j1 = vec3<f32>(0.0, fy / tz, -(fy * ty) / (tz * tz));
    let W = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t0 = j0 * W;
    let t1 = j1 * W;
    let st0 = sigma * t0;
    let st1 = sigma * t1;
    let a = dot(t0, st0) + 0.3;
    let b = dot(t0, st1);
    let c = dot(t1, st1) + 0.3;

    // Conic -> 2D covariance (INRIA computeCov2DCUDA).
    let denom = a * c - b * b;
    let denom2inv = 1.0 / ((denom * denom) + 0.0000001);
    var dl_da = 0.0;
    var dl_db = 0.0;
    var dl_dc = 0.0;
    if (denom2inv != 0.0) {
        dl_da = denom2inv * (-c * c * gcon.x + 2.0 * b * c * gcon.y + (denom - a * c) * gcon.z);
        dl_dc = denom2inv * (-a * a * gcon.z + 2.0 * a * b * gcon.y + (denom - a * c) * gcon.x);
        dl_db = denom2inv * 2.0 * (b * c * gcon.x - (denom + 2.0 * b * b) * gcon.y + a * b * gcon.z);
    }
    // dL/dSigma (symmetric) = T^T [[da, db/2], [db/2, dc]] T, T = J W (rows t0, t1).
    let dsigma = outer(t0, t0) * dl_da + (outer(t0, t1) + outer(t1, t0)) * (0.5 * dl_db) + outer(t1, t1) * dl_dc;
    // dL/dT rows.
    let dl_dt0 = st0 * (2.0 * dl_da) + st1 * dl_db;
    let dl_dt1 = st0 * dl_db + st1 * (2.0 * dl_dc);
    // T = J W: dL/dJ row i = W dL/dt_i.
    let dj0 = W * dl_dt0;
    let dj1 = W * dl_dt1;
    let tzi = 1.0 / tz;
    let tz2 = tzi * tzi;
    let tz3 = tz2 * tzi;
    let x_grad_mul = select(1.0, 0.0, txtz < -limx || txtz > limx);
    let y_grad_mul = select(1.0, 0.0, tytz < -limy || tytz > limy);
    var dl_dpv = vec3<f32>(
        x_grad_mul * -fx * tz2 * dj0.z,
        y_grad_mul * -fy * tz2 * dj1.z,
        -fx * tz2 * dj0.x - fy * tz2 * dj1.y + (2.0 * fx * tx) * tz3 * dj0.z + (2.0 * fy * ty) * tz3 * dj1.z,
    );
    // Mean 2D: px = fx x pw + cx - 0.5, py = fy y pw + cy - 0.5, pw = 1 / (z + 1e-7).
    let pw = 1.0 / (pv.z + 0.0000001);
    dl_dpv += vec3<f32>(
        gxy.x * fx * pw,
        gxy.y * fy * pw,
        -(gxy.x * fx * pv.x + gxy.y * fy * pv.y) * pw * pw,
    );
    // Camera -> world: dL/dp = W^T dL/dpv.
    var dl_dmean = dl_dpv * W;

    // SH colour.
    let dir_orig = p - cam.cam_pos.xyz;
    let raw = raw_color(base, deg, dir_orig / length(dir_orig));
    let keep = select(vec3<f32>(1.0), vec3<f32>(0.0), raw < vec3<f32>(0.0));
    dl_dmean += sh_backward(base, deg, dir_orig, gcol * keep);
    for (var i = (deg + 1u) * (deg + 1u) * 3u; i < nc * 3u; i++) {
        g_sh[base + i] = 0.0;
    }

    // 3D covariance (INRIA computeCov3D): Sigma = M M^T, M = R diag(s).
    let dM = 2.0 * (dsigma * M);
    let dl_ds = vec3<f32>(dot(R[0], dM[0]), dot(R[1], dM[1]), dot(R[2], dM[2]));
    // dR[k][a] = dL/dR_(a,k) (column k).
    let dR = mat3x3<f32>(dM[0] * s.x, dM[1] * s.y, dM[2] * s.z);
    let D00 = dR[0].x;
    let D10 = dR[0].y;
    let D20 = dR[0].z;
    let D01 = dR[1].x;
    let D11 = dR[1].y;
    let D21 = dR[1].z;
    let D02 = dR[2].x;
    let D12 = dR[2].y;
    let D22 = dR[2].z;
    let dq = vec4<f32>(
        2.0 * (-z * D01 + y * D02 + z * D10 - x * D12 - y * D20 + x * D21),
        2.0 * (y * D01 + z * D02 + y * D10 - 2.0 * x * D11 - r * D12 + z * D20 + r * D21 - 2.0 * x * D22),
        2.0 * (-2.0 * y * D00 + x * D01 + r * D02 + x * D10 + z * D12 - r * D20 + z * D21 - 2.0 * y * D22),
        2.0 * (-2.0 * z * D00 - r * D01 + x * D02 + r * D10 - 2.0 * z * D11 + y * D12 + x * D20 + y * D21),
    );
    // F.normalize backward.
    var g_rot = vec4<f32>(0.0);
    if (qlen2 > 0.0) {
        g_rot = (dq - q * dot(q, dq)) / sqrt(qlen2);
    }

    let o = 1.0 / (1.0 + exp(-opacity_logits[idx]));

    g_means[idx * 3u] = dl_dmean.x;
    g_means[idx * 3u + 1u] = dl_dmean.y;
    g_means[idx * 3u + 2u] = dl_dmean.z;
    g_rots[idx] = g_rot;
    let dls = dl_ds * s;
    g_log_scales[idx * 3u] = dls.x;
    g_log_scales[idx * 3u + 1u] = dls.y;
    g_log_scales[idx * 3u + 2u] = dls.z;
    g_opacity[idx] = gop * (1.0 - o) * o;
}
