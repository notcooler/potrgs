// Copyright 2026 the potrgs authors. Licensed under the Apache License 2.0.
// Tile structure (16x16 workgroup per tile, cooperative 256-splat batch loads) after
// Brush's rasterize / rasterize_backwards kernels.
//
// Removal-cost and importance pass (POTR Sec. IV-A eq. 6 and IV-B eqs. 8-11).
// Consumes the forward pass of the same camera (ForwardState) and accumulates, per
// splat k in original indexing, over the pixels x of this camera:
//   imp[k] += T_{i_k} alpha_{i_k}                                   (eq. 6, x 1/P on host)
//   dse[k] += sum_ch PD_k(x)^2 + 2 PD_k(x) (c(x) - c_t(x))          (eq. 10)
// with PD_k(x) = c~_k(x) - c(x), the exact colour change when splat k is dropped and
// every other contributor keeps its alpha (the paper's closed form, which does not
// model the T < 1e-4 early stop moving, D-ETERM). c(x) includes the background T_K bg,
// and so does c~_k(x) (T_K grows by 1/(1-alpha)), D-PK:
//   PD = P_i - P_{i+1}/(1-alpha) + alpha/(1-alpha) c(x)              (eq. 9 with P_K -> c)
//      = alpha T_i (B_{i+1} - c_k)
// where B_{i+1} is the normalised colour seen behind splat i, background included.
//
// Two entry points evaluate the same quantity:
//   removal_suffix:  back-to-front over each pixel's contributors (as in Brush's and
//                    gsplat's backward pass): B by back-to-front compositing starting
//                    at bg, T_i = T_{i+1} / (1 - alpha). No cancellation (D-PDNUM,
//                    default).
//   removal_forward: eq. 9's middle line literally, front to back with the forward
//                    pass's partial colours P_i; loses ~|c| eps/(1-alpha) absolute per
//                    pixel to cancellation.
// Contributors are exactly the forward pass's: power <= 0, alpha = min(0.99, o G) >=
// 1/255, and (suffix) list position < n_contrib, i.e. before INRIA's test_T < 1e-4
// stop; (forward) the stop test is replayed.
//
// Values are accumulated as 64-bit fixed point: round(v * scale) added with a 64-bit
// atomic (native i64 atomics or a two-u32 carry emulation, chosen at pipeline build,
// D-ATOM). Signed overflow of an accumulator and per-pixel values too large for the
// fixed-point format are reported in status[0] so the host can retry with a smaller
// scale; nothing is silently wrong.

struct RemovalParams {
    dims: vec4<u32>,     // width, height, grid_w, grid_h
    bg: vec4<f32>,
    scale: vec4<f32>,    // dse scale, imp scale, max |fixed value| per pixel, 0
    flags: vec4<u32>,    // x: target image bound (else c_t = c), y: pixel weights bound
}

@group(0) @binding(0) var<storage, read> ranges: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> isect_ids: array<u32>;
@group(0) @binding(2) var<storage, read> projected: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> color: array<f32>;     // c(x), with background
@group(0) @binding(4) var<storage, read> final_t: array<f32>;
@group(0) @binding(5) var<storage, read> n_contrib: array<u32>;
@group(0) @binding(6) var<storage, read> target_rgb: array<f32>;
@group(0) @binding(7) var<storage, read> weights: array<f32>;
// binding 8, 9: accumulators (declared by the atomics snippet)
@group(0) @binding(10) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(11) var<uniform> params: RemovalParams;

const STATUS_DSE_OVERFLOW: u32 = 1u;
const STATUS_IMP_OVERFLOW: u32 = 2u;
const STATUS_PIXEL_RANGE: u32 = 4u;

fn fixed_ok(x: f32) -> bool {
    // Finite (bit test, see project.wgsl) and |x| < 2^62.
    let finite = (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
    return finite && abs(x) < params.scale.z;
}

//#ATOMICS

//#ACCUMULATE

const BLOCK_SIZE: u32 = 256u;

var<workgroup> s_id: array<u32, 256>;
var<workgroup> s_xy: array<vec2<f32>, 256>;
var<workgroup> s_conic_opacity: array<vec4<f32>, 256>;
var<workgroup> s_color: array<vec4<f32>, 256>;
var<workgroup> s_range: vec2<u32>;
var<workgroup> s_max_n: atomic<u32>;
var<workgroup> s_max_n_plain: u32;
var<workgroup> s_num_done: atomic<u32>;
var<workgroup> s_num_done_plain: u32;

fn load_splat(slot: u32, list_index: u32) {
    let id = isect_ids[list_index];
    let p0 = projected[id * 3u];
    let p1 = projected[id * 3u + 1u];
    let p2 = projected[id * 3u + 2u];
    s_id[slot] = id;
    s_xy[slot] = p0.xy;
    s_conic_opacity[slot] = vec4<f32>(p0.z, p0.w, p1.x, p1.y);
    s_color[slot] = vec4<f32>(p1.z, p1.w, p2.x, 0.0);
}

// Same expression as rasterize.wgsl. Returns alpha, or 0 if the splat is skipped.
fn splat_alpha(j: u32, pixf: vec2<f32>) -> f32 {
    let xy = s_xy[j];
    let d = xy - pixf;
    let con_o = s_conic_opacity[j];
    let power = -0.5 * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
    if (power > 0.0) {
        return 0.0;
    }
    let alpha = min(0.99, con_o.w * exp(power));
    if (alpha < 1.0 / 255.0) {
        return 0.0;
    }
    return alpha;
}

struct PixelIn {
    inside: bool,
    pix_id: u32,
    pixf: vec2<f32>,
    c: vec3<f32>,
    diff: vec3<f32>,   // c - c_t
    w: f32,
}

fn pixel_in(pix: vec2<u32>) -> PixelIn {
    var p: PixelIn;
    p.inside = pix.x < params.dims.x && pix.y < params.dims.y;
    p.pix_id = pix.y * params.dims.x + pix.x;
    p.pixf = vec2<f32>(f32(pix.x), f32(pix.y));
    p.c = vec3<f32>(0.0);
    p.diff = vec3<f32>(0.0);
    p.w = 1.0;
    if (p.inside) {
        let i = p.pix_id * 3u;
        p.c = vec3<f32>(color[i], color[i + 1u], color[i + 2u]);
        if (params.flags.x != 0u) {
            p.diff = p.c - vec3<f32>(target_rgb[i], target_rgb[i + 1u], target_rgb[i + 2u]);
        }
        if (params.flags.y != 0u) {
            p.w = weights[p.pix_id];
        }
    }
    return p;
}

@compute @workgroup_size(16, 16)
fn removal_suffix(
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let pix = wid.xy * 16u + lid3.xy;
    let px = pixel_in(pix);
    let tile_id = wid.y * params.dims.z + wid.x;

    if (lid == 0u) {
        s_range = ranges[tile_id];
        atomicStore(&s_max_n, 0u);
    }
    workgroupBarrier();
    var my_n = 0u;
    var T = 1.0;
    if (px.inside) {
        my_n = n_contrib[px.pix_id];
        T = final_t[px.pix_id];
        atomicMax(&s_max_n, my_n);
    }
    workgroupBarrier();
    if (lid == 0u) {
        s_max_n_plain = atomicLoad(&s_max_n);
    }
    let max_n = workgroupUniformLoad(&s_max_n_plain);
    let range = workgroupUniformLoad(&s_range);

    var B = params.bg.xyz;
    let end = range.x + max_n;
    let rounds = (max_n + BLOCK_SIZE - 1u) / BLOCK_SIZE;
    for (var r = 0u; r < rounds; r++) {
        let batch_end = end - r * BLOCK_SIZE;
        let count = min(BLOCK_SIZE, batch_end - range.x);
        workgroupBarrier();
        if (lid < count) {
            // Slot j holds list position batch_end - 1 - j (back to front).
            load_splat(lid, batch_end - 1u - lid);
        }
        workgroupBarrier();
        for (var j = 0u; j < count; j++) {
            let pos = batch_end - 1u - j - range.x;
            var dse = 0.0;
            var imp = 0.0;
            var contrib = false;
            if (pos < my_n) {
                let alpha = splat_alpha(j, px.pixf);
                if (alpha > 0.0) {
                    contrib = true;
                    let ck = s_color[j].xyz;
                    let t_i = T / (1.0 - alpha);
                    let pd = alpha * t_i * (B - ck);
                    dse = (dot(pd, pd) + 2.0 * dot(pd, px.diff)) * px.w;
                    imp = t_i * alpha * px.w;
                    B = alpha * ck + (1.0 - alpha) * B;
                    T = t_i;
                }
            }
            accumulate(s_id[j], dse, imp, contrib, lid);
        }
    }
}

@compute @workgroup_size(16, 16)
fn removal_forward(
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let pix = wid.xy * 16u + lid3.xy;
    let px = pixel_in(pix);
    let tile_id = wid.y * params.dims.z + wid.x;

    if (lid == 0u) {
        s_range = ranges[tile_id];
        atomicStore(&s_num_done, 0u);
    }
    let range = workgroupUniformLoad(&s_range);
    let rounds = (range.y - range.x + BLOCK_SIZE - 1u) / BLOCK_SIZE;
    var to_do = range.y - range.x;

    var done = !px.inside;
    var T = 1.0;
    var C = vec3<f32>(0.0);
    if (done) {
        atomicAdd(&s_num_done, 1u);
    }
    for (var i = 0u; i < rounds; i++) {
        workgroupBarrier();
        if (lid == 0u) {
            s_num_done_plain = atomicLoad(&s_num_done);
        }
        let num_done = workgroupUniformLoad(&s_num_done_plain);
        if (num_done == BLOCK_SIZE) {
            break;
        }
        let progress = i * BLOCK_SIZE + lid;
        if (range.x + progress < range.y) {
            load_splat(lid, range.x + progress);
        }
        workgroupBarrier();

        let was_done = done;
        let count = min(BLOCK_SIZE, to_do);
        for (var j = 0u; j < count; j++) {
            var dse = 0.0;
            var imp = 0.0;
            var contrib = false;
            if (!done) {
                let alpha = splat_alpha(j, px.pixf);
                if (alpha > 0.0) {
                    let test_T = T * (1.0 - alpha);
                    if (test_T < 0.0001) {
                        done = true;
                    } else {
                        contrib = true;
                        let p_i = C;
                        C += s_color[j].xyz * alpha * T;
                        let inv = 1.0 / (1.0 - alpha);
                        let pd = p_i - C * inv + alpha * inv * px.c;
                        dse = (dot(pd, pd) + 2.0 * dot(pd, px.diff)) * px.w;
                        imp = alpha * T * px.w;
                        T = test_T;
                    }
                }
            }
            accumulate(s_id[j], dse, imp, contrib, lid);
        }
        if (done && !was_done) {
            atomicAdd(&s_num_done, 1u);
        }
        to_do -= count;
    }
}
