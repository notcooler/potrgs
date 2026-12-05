// Copyright 2024-2026 Arthur Brussee and the Brush contributors, 2026 the potrgs
// authors. Licensed under the Apache License 2.0.
//
// Per-splat projection, ported from Brush's project_forward / project_visible and
// switched to the INRIA reference behaviour (diff-gaussian-rasterization
// `preprocessCUDA`), see D-BRUSH:
//   * near culling: z <= near (0.2) is culled, nothing else (INRIA in_frustum);
//   * EWA covariance with INRIA's J clamp at 1.3 * tan(fov/2) and +0.3 dilation,
//     no Mip-Splatting compensation and no opacity culling;
//   * screen radius ceil(3 * sqrt(lambda_max)) with lambda clamp 0.1 and INRIA's
//     tile rectangle (getRect); a splat touching no tile is dropped;
//   * colour = max(SH(normalize(mean - campos)) + 0.5, 0) with INRIA's constants.
// Degenerate inputs (D-NAN): the quaternion is normalised like torch F.normalize
// (q / max(|q|, 1e-12), so a zero quaternion stays zero, which INRIA's formula turns
// into the identity rotation), and a splat whose projection, opacity or colour is not
// finite (NaN or inf, e.g. from exp(scale) overflow or NaN inputs) is culled. INRIA
// culls those too, but only through CUDA's float->int conversion of NaN to 0 in
// getRect; here the test is explicit and on bit patterns (WGSL compilers may assume
// floats are finite, so isNan-style comparisons are not reliable).
// Pixel coordinates follow INRIA: pixel (i, j) is sampled at (i, j) and the splat
// centre is fx * x / z + cx - 0.5 (equivalent to sampling at i + 0.5).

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
// 3 vec4 per splat: (x, y, conic.x, conic.y), (conic.z, opacity, r, g), (b, depth, radius, 0)
@group(0) @binding(5) var<storage, read_write> projected: array<vec4<f32>>;
// Tile rectangle per splat: (min.x | min.y << 16, max.x | max.y << 16).
@group(0) @binding(6) var<storage, read_write> rects: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> tiles_touched: array<u32>;
@group(0) @binding(8) var<storage, read_write> depth_keys: array<u32>;
@group(0) @binding(9) var<storage, read_write> depth_ids: array<u32>;
@group(0) @binding(10) var<uniform> cam: Cam;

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

const TILE: f32 = 16.0;

fn coeff(base: u32, i: u32) -> vec3<f32> {
    let b = base + i * 3u;
    return vec3<f32>(sh[b], sh[b + 1u], sh[b + 2u]);
}

// INRIA computeColorFromSH (same evaluation order).
fn color_from_sh(idx: u32, pos: vec3<f32>) -> vec3<f32> {
    let deg = cam.counts.z;
    let base = idx * cam.counts.y * 3u;
    var dir = pos - cam.cam_pos.xyz;
    dir = dir / length(dir);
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
    // max() would turn NaN into 0 (fmax semantics): flag non-finite colours with -1,
    // which the clamp below can never produce (D-NAN).
    if (!finite3(result)) {
        return vec3<f32>(-1.0);
    }
    return max(result, vec3<f32>(0.0));
}

// Not NaN or +-inf, tested on the bit pattern.
fn finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn finite3(v: vec3<f32>) -> bool {
    return finite(v.x) && finite(v.y) && finite(v.z);
}

// C-style float -> int truncation toward zero, clamped to avoid overflow.
fn trunc_i(v: f32) -> i32 {
    return i32(clamp(v, -1.0e9, 1.0e9));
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
    tiles_touched[idx] = 0u;
    // Culled splats sort last; they emit no intersections anyway.
    depth_keys[idx] = 0xFFFFFFFFu;
    depth_ids[idx] = idx;

    let p = vec3<f32>(means[idx * 3u], means[idx * 3u + 1u], means[idx * 3u + 2u]);
    let pv = (cam.view * vec4<f32>(p, 1.0)).xyz;
    if (pv.z <= cam.tanfov.z) {
        return;
    }

    // 3D covariance: Sigma = R S^2 R^T with the normalised quaternion (w, x, y, z).
    // torch F.normalize: q / max(|q|, eps). normalize() is kept for nonzero q so the
    // output stays bit-identical to the milestone-1 renderer.
    let q_raw = rots[idx];
    if (!finite(q_raw.x) || !finite3(q_raw.yzw)) {
        return;
    }
    var q = vec4<f32>(0.0);
    if (dot(q_raw, q_raw) > 0.0) {
        q = normalize(q_raw);
    }
    let r = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    // Columns of the standard rotation matrix.
    let R = mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y)),
        vec3<f32>(2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x)),
        vec3<f32>(2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y)),
    );
    let s = exp(vec3<f32>(log_scales[idx * 3u], log_scales[idx * 3u + 1u], log_scales[idx * 3u + 2u]));
    let M = mat3x3<f32>(R[0] * s.x, R[1] * s.y, R[2] * s.z);
    let sigma = M * transpose(M);

    // INRIA computeCov2D.
    let fx = cam.intr.x;
    let fy = cam.intr.y;
    let limx = 1.3 * cam.tanfov.x;
    let limy = 1.3 * cam.tanfov.y;
    let txtz = pv.x / pv.z;
    let tytz = pv.y / pv.z;
    let tx = min(limx, max(-limx, txtz)) * pv.z;
    let ty = min(limy, max(-limy, tytz)) * pv.z;
    let tz = pv.z;
    // Rows of J (2x3).
    let j0 = vec3<f32>(fx / tz, 0.0, -(fx * tx) / (tz * tz));
    let j1 = vec3<f32>(0.0, fy / tz, -(fy * ty) / (tz * tz));
    // W = rotation part of the view matrix; rows of J W.
    let W = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t0 = j0 * W;
    let t1 = j1 * W;
    let st0 = sigma * t0;
    let st1 = sigma * t1;
    let cov = vec3<f32>(dot(t0, st0) + 0.3, dot(t0, st1), dot(t1, st1) + 0.3);

    let det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0 || !finite(det) || !finite3(cov)) {
        return;
    }
    let det_inv = 1.0 / det;
    let conic = vec3<f32>(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);

    let mid = 0.5 * (cov.x + cov.z);
    let lambda1 = mid + sqrt(max(0.1, mid * mid - det));
    let lambda2 = mid - sqrt(max(0.1, mid * mid - det));
    let radius = ceil(3.0 * sqrt(max(lambda1, lambda2)));

    if (!finite(radius) || !finite3(conic) || !finite3(pv)) {
        return;
    }
    let pw = 1.0 / (pv.z + 0.0000001);
    let point_image = vec2<f32>(fx * pv.x * pw + cam.intr.z - 0.5, fy * pv.y * pw + cam.intr.w - 0.5);

    // INRIA getRect.
    let grid = vec2<i32>(cam.dims.zw);
    let rmin = vec2<i32>(
        min(grid.x, max(0, trunc_i((point_image.x - radius) / TILE))),
        min(grid.y, max(0, trunc_i((point_image.y - radius) / TILE))),
    );
    let rmax = vec2<i32>(
        min(grid.x, max(0, trunc_i((point_image.x + radius + TILE - 1.0) / TILE))),
        min(grid.y, max(0, trunc_i((point_image.y + radius + TILE - 1.0) / TILE))),
    );
    let area = (rmax.x - rmin.x) * (rmax.y - rmin.y);
    if (area == 0 || !finite(point_image.x) || !finite(point_image.y)) {
        return;
    }

    let color = color_from_sh(idx, p);
    let opacity = 1.0 / (1.0 + exp(-opacity_logits[idx]));
    if (color.x < 0.0 || !finite(opacity)) {
        return;
    }

    projected[idx * 3u] = vec4<f32>(point_image, conic.x, conic.y);
    projected[idx * 3u + 1u] = vec4<f32>(conic.z, opacity, color.x, color.y);
    projected[idx * 3u + 2u] = vec4<f32>(color.z, pv.z, radius, 0.0);
    rects[idx] = vec2<u32>(u32(rmin.x) | (u32(rmin.y) << 16u), u32(rmax.x) | (u32(rmax.y) << 16u));
    tiles_touched[idx] = u32(area);
    depth_keys[idx] = bitcast<u32>(pv.z);
}
