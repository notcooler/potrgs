// Copyright 2024-2026 Arthur Brussee and the Brush contributors, 2026 the potrgs
// authors. Licensed under the Apache License 2.0.
//
// Tile binning, after Brush's map_gaussians / get_tile_offsets. Splats are first
// sorted by depth (stable, so ties keep splat-index order); intersections are then
// emitted in that order and stably sorted by tile id. This reproduces INRIA's single
// sort on the 64-bit key (tile << 32 | depth) exactly, including tie order.

struct TileParams {
    n: u32,          // number of splats (gather/emit) or intersections (ranges)
    grid_w: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> sorted_ids: array<u32>;
@group(0) @binding(1) var<storage, read> tiles_touched: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts_sorted: array<u32>;
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read> rects: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> isect_tiles: array<u32>;
@group(0) @binding(6) var<storage, read_write> isect_ids: array<u32>;
@group(0) @binding(7) var<storage, read> sorted_tiles: array<u32>;
@group(0) @binding(8) var<storage, read_write> ranges: array<vec2<u32>>;
@group(0) @binding(9) var<uniform> params: TileParams;
// status[0] != 0: the u32 intersection count wrapped around (R1).
@group(0) @binding(10) var<storage, read_write> status: array<atomic<u32>>;

// counts_sorted[i] = tiles_touched[sorted_ids[i]] for i < n, and counts_sorted[n] = 0,
// so that after an exclusive scan counts_sorted[n] holds the total.
@compute @workgroup_size(256)
fn gather_counts(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = linear_workgroup(wid, nwg) * 256u + lid;
    if (i < params.n) {
        counts_sorted[i] = tiles_touched[sorted_ids[i]];
    } else if (i == params.n) {
        counts_sorted[i] = 0u;
    }
}

@compute @workgroup_size(256)
fn emit(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = linear_workgroup(wid, nwg) * 256u + lid;
    if (i >= params.n) {
        return;
    }
    let sid = sorted_ids[i];
    if (tiles_touched[sid] == 0u) {
        return;
    }
    var off = offsets[i];
    let r = rects[sid];
    let min_x = r.x & 0xFFFFu;
    let min_y = r.x >> 16u;
    let max_x = r.y & 0xFFFFu;
    let max_y = r.y >> 16u;
    for (var y = min_y; y < max_y; y++) {
        for (var x = min_x; x < max_x; x++) {
            isect_tiles[off] = y * params.grid_w + x;
            isect_ids[off] = sid;
            off++;
        }
    }
}

// ranges[tile] = [start, end) into the tile-sorted intersection list.
@compute @workgroup_size(256)
fn tile_ranges(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = linear_workgroup(wid, nwg) * 256u + lid;
    if (i >= params.n) {
        return;
    }
    let t = sorted_tiles[i];
    if (i == 0u || sorted_tiles[i - 1u] != t) {
        ranges[t].x = i;
    }
    if (i == params.n - 1u || sorted_tiles[i + 1u] != t) {
        ranges[t].y = i + 1u;
    }
}

// After the exclusive scan of the per-splat tile counts (each < 2^32), the u32 prefix
// sums are exact modulo 2^32, so the true total exceeds u32 iff some prefix decreases:
// offsets[i + 1] < offsets[i]. Run over i < n with params.n = number of splats.
@compute @workgroup_size(256)
fn check_offsets(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = linear_workgroup(wid, nwg) * 256u + lid;
    if (i >= params.n) {
        return;
    }
    if (offsets[i + 1u] < offsets[i]) {
        atomicOr(&status[0], 1u);
    }
}
