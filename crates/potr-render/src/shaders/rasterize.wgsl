// Copyright 2024-2026 Arthur Brussee and the Brush contributors, 2026 the potrgs
// authors. Licensed under the Apache License 2.0.
//
// Tile rasterizer: one 16x16 workgroup per tile, one thread per pixel, splats loaded
// cooperatively in batches of 256 into workgroup memory (Brush rasterize.rs). The
// per-pixel compositing replicates INRIA renderCUDA exactly (D-RAST):
//   power = -0.5 (a dx^2 + c dy^2) - b dx dy; skip if power > 0
//   alpha = min(0.99, o * exp(power)); skip if alpha < 1/255
//   test_T = T (1 - alpha); if test_T < 1e-4 -> done, without accumulating
//   C += c * alpha * T; T = test_T
// Outputs: colour (C + T * bg), colour without background (C), final T, and INRIA's n_contrib (index + 1 of the last
// splat that contributed, counted over the tile's list).

struct RasterParams {
    dims: vec4<u32>,   // width, height, grid_w, grid_h
    bg: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> ranges: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> isect_ids: array<u32>;
@group(0) @binding(2) var<storage, read> projected: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_rgb: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_t: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_n: array<u32>;
@group(0) @binding(6) var<uniform> params: RasterParams;
// Colour without background (the paper's P_K), consumed by the removal pass.
@group(0) @binding(7) var<storage, read_write> out_c: array<f32>;

const BLOCK_SIZE: u32 = 256u;

var<workgroup> s_xy: array<vec2<f32>, 256>;
var<workgroup> s_conic_opacity: array<vec4<f32>, 256>;
var<workgroup> s_color: array<vec4<f32>, 256>;
var<workgroup> s_range: vec2<u32>;
var<workgroup> s_num_done: atomic<u32>;
var<workgroup> s_num_done_plain: u32;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let width = params.dims.x;
    let height = params.dims.y;
    let pix = wid.xy * 16u + lid3.xy;
    let pix_id = pix.y * width + pix.x;
    let pixf = vec2<f32>(f32(pix.x), f32(pix.y));
    let inside = pix.x < width && pix.y < height;
    let tile_id = wid.y * params.dims.z + wid.x;

    if (lid == 0u) {
        s_range = ranges[tile_id];
        atomicStore(&s_num_done, 0u);
    }
    let range = workgroupUniformLoad(&s_range);
    let rounds = (range.y - range.x + BLOCK_SIZE - 1u) / BLOCK_SIZE;
    var to_do = range.y - range.x;

    var done = !inside;
    var T = 1.0;
    var contributor = 0u;
    var last_contributor = 0u;
    var C = vec3<f32>(0.0);
    if (done) {
        atomicAdd(&s_num_done, 1u);
    }

    for (var i = 0u; i < rounds; i++) {
        // INRIA: __syncthreads_count(done) == BLOCK_SIZE -> break.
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
            let id = isect_ids[range.x + progress];
            let p0 = projected[id * 3u];
            let p1 = projected[id * 3u + 1u];
            let p2 = projected[id * 3u + 2u];
            s_xy[lid] = p0.xy;
            s_conic_opacity[lid] = vec4<f32>(p0.z, p0.w, p1.x, p1.y);
            s_color[lid] = vec4<f32>(p1.z, p1.w, p2.x, 0.0);
        }
        workgroupBarrier();

        let was_done = done;
        let count = min(BLOCK_SIZE, to_do);
        for (var j = 0u; !done && j < count; j++) {
            contributor++;
            let xy = s_xy[j];
            let d = xy - pixf;
            let con_o = s_conic_opacity[j];
            let power = -0.5 * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0) {
                continue;
            }
            let alpha = min(0.99, con_o.w * exp(power));
            if (alpha < 1.0 / 255.0) {
                continue;
            }
            let test_T = T * (1.0 - alpha);
            if (test_T < 0.0001) {
                done = true;
                continue;
            }
            C += s_color[j].xyz * alpha * T;
            T = test_T;
            last_contributor = contributor;
        }
        if (done && !was_done) {
            atomicAdd(&s_num_done, 1u);
        }
        to_do -= count;
    }

    if (inside) {
        out_rgb[pix_id * 3u] = C.x + T * params.bg.x;
        out_rgb[pix_id * 3u + 1u] = C.y + T * params.bg.y;
        out_rgb[pix_id * 3u + 2u] = C.z + T * params.bg.z;
        out_c[pix_id * 3u] = C.x;
        out_c[pix_id * 3u + 1u] = C.y;
        out_c[pix_id * 3u + 2u] = C.z;
        out_t[pix_id] = T;
        out_n[pix_id] = last_contributor;
    }
}
