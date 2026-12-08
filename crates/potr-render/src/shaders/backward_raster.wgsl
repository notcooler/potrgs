// Copyright 2024-2026 Arthur Brussee and the Brush contributors (tile/batch structure of
// rasterize_backwards), 2026 the potrgs authors. Licensed under the Apache License 2.0.
//
// Backward pass of the tile rasterizer (milestone 6, D-BWD). One 16x16 workgroup per
// tile; the tile's splats are replayed back to front in batches of 256 loaded into
// workgroup memory. The per-pixel arithmetic is INRIA diff-gaussian-rasterization
// `BACKWARD::renderCUDA` exactly, including its approximations:
//   * T is recovered from the final T: T = T / (1 - alpha) (no stored per-splat T);
//   * the 0.99 alpha clamp is ignored by the gradient (dalpha/dG = opacity always);
//   * only list positions < n_contrib (the forward pass's last contributor) are
//     replayed, so the splat at which test_T < 1e-4 fired gets nothing;
//   * the background term -T_final / (1 - alpha) * <bg, dL/dpixel> is added to
//     dL/dalpha;
//   * the conic gradient's off-diagonal entry is INRIA's half-convention
//     (-0.5 G dx dy dL/dG), which the projection backward undoes.
// Mean-2D gradients are in pixel units (INRIA multiplies by 0.5 W for NDC and the
// projection backward divides it out again; the product is the same).
//
// Per splat (original indexing) 9 values are accumulated into v2d (stride 12 floats):
//   [0] dL/dx  [1] dL/dy  [2] dL/dconic.a  [3] dL/dconic.b (half)  [4] dL/dconic.c
//   [5] dL/dopacity  [6..8] dL/dcolor (rgb, after the max(., 0) clamp)
// Splats after the tile's largest n_contrib are skipped for all pixels (they would
// contribute nothing), as in Brush.

struct RasterParams {
    dims: vec4<u32>,   // width, height, grid_w, grid_h
    bg: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> ranges: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> isect_ids: array<u32>;
@group(0) @binding(2) var<storage, read> projected: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> final_t: array<f32>;
@group(0) @binding(4) var<storage, read> n_contrib: array<u32>;
@group(0) @binding(5) var<storage, read> dl_dpixel: array<f32>;
// binding 6: v2d accumulators (declared by the atomics snippet)
@group(0) @binding(7) var<uniform> params: RasterParams;

const V2D_STRIDE: u32 = 12u;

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

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let width = params.dims.x;
    let height = params.dims.y;
    let pix = wid.xy * 16u + lid3.xy;
    let inside = pix.x < width && pix.y < height;
    let pix_id = pix.y * width + pix.x;
    let pixf = vec2<f32>(f32(pix.x), f32(pix.y));
    let tile_id = wid.y * params.dims.z + wid.x;

    if (lid == 0u) {
        s_range = ranges[tile_id];
        atomicStore(&s_max_n, 0u);
    }
    workgroupBarrier();
    var my_n = 0u;
    var T_final = 0.0;
    var dl_dpix = vec3<f32>(0.0);
    if (inside) {
        my_n = n_contrib[pix_id];
        T_final = final_t[pix_id];
        dl_dpix = vec3<f32>(dl_dpixel[pix_id * 3u], dl_dpixel[pix_id * 3u + 1u], dl_dpixel[pix_id * 3u + 2u]);
        atomicMax(&s_max_n, my_n);
    }
    workgroupBarrier();
    if (lid == 0u) {
        s_max_n_plain = atomicLoad(&s_max_n);
    }
    let max_n = workgroupUniformLoad(&s_max_n_plain);
    let range = workgroupUniformLoad(&s_range);

    var T = T_final;
    var accum_rec = vec3<f32>(0.0);
    var last_alpha = 0.0;
    var last_color = vec3<f32>(0.0);
    let bg_dot_dpixel = dot(params.bg.xyz, dl_dpix);

    let end = range.x + max_n;
    let rounds = (max_n + BLOCK_SIZE - 1u) / BLOCK_SIZE;
    for (var r = 0u; r < rounds; r++) {
        let batch_end = end - r * BLOCK_SIZE;
        let count = min(BLOCK_SIZE, batch_end - range.x);
        workgroupBarrier();
        if (lid < count) {
            // Slot j holds list position batch_end - 1 - j (back to front).
            let id = isect_ids[batch_end - 1u - lid];
            let p0 = projected[id * 3u];
            let p1 = projected[id * 3u + 1u];
            let p2 = projected[id * 3u + 2u];
            s_id[lid] = id;
            s_xy[lid] = p0.xy;
            s_conic_opacity[lid] = vec4<f32>(p0.z, p0.w, p1.x, p1.y);
            s_color[lid] = vec4<f32>(p1.z, p1.w, p2.x, 0.0);
        }
        workgroupBarrier();
        for (var j = 0u; j < count; j++) {
            let pos = batch_end - 1u - j - range.x;
            var ga = vec4<f32>(0.0);
            var gb = vec4<f32>(0.0);
            var gc = 0.0;
            var contrib = false;
            if (pos < my_n) {
                let xy = s_xy[j];
                let d = xy - pixf;
                let con_o = s_conic_opacity[j];
                let power = -0.5 * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                if (power <= 0.0) {
                    let G = exp(power);
                    let alpha = min(0.99, con_o.w * G);
                    if (alpha >= 1.0 / 255.0) {
                        contrib = true;
                        T = T / (1.0 - alpha);
                        let dchannel_dcolor = alpha * T;
                        let c = s_color[j].xyz;
                        accum_rec = last_alpha * last_color + (1.0 - last_alpha) * accum_rec;
                        last_color = c;
                        var dl_dalpha = (c.x - accum_rec.x) * dl_dpix.x;
                        dl_dalpha += (c.y - accum_rec.y) * dl_dpix.y;
                        dl_dalpha += (c.z - accum_rec.z) * dl_dpix.z;
                        let gcol = dchannel_dcolor * dl_dpix;
                        dl_dalpha *= T;
                        last_alpha = alpha;
                        dl_dalpha += (-T_final / (1.0 - alpha)) * bg_dot_dpixel;
                        let dl_dg = con_o.w * dl_dalpha;
                        let gdx = G * d.x;
                        let gdy = G * d.y;
                        let dg_ddelx = -gdx * con_o.x - gdy * con_o.y;
                        let dg_ddely = -gdy * con_o.z - gdx * con_o.y;
                        ga = vec4<f32>(
                            dl_dg * dg_ddelx,
                            dl_dg * dg_ddely,
                            -0.5 * gdx * d.x * dl_dg,
                            -0.5 * gdx * d.y * dl_dg,
                        );
                        gb = vec4<f32>(-0.5 * gdy * d.y * dl_dg, G * dl_dalpha, gcol.x, gcol.y);
                        gc = gcol.z;
                    }
                }
            }
            accumulate(s_id[j], ga, gb, gc, contrib, lid);
        }
    }
}
