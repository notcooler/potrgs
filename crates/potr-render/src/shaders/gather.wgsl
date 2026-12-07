// Copyright 2026 the potrgs authors. Licensed under the Apache License 2.0.
//
// Row gather for GpuSplats::retain: dst[i * row + c] = src[idx[i] * row + c] for
// every kept splat i (32-bit words, copied bit for bit).

struct GatherParams {
    n_out: u32,   // number of kept rows
    row: u32,     // words per row
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> idx: array<u32>;
@group(0) @binding(3) var<uniform> params: GatherParams;

@compute @workgroup_size(256)
fn gather_rows(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // One thread per output word; the row is the slow index so reads of a row are
    // contiguous. Uses u32 arithmetic on (row, col) to stay below 2^32 per index.
    let t = linear_workgroup(wid, nwg) * 256u + lid;
    let row = t / params.row;
    if (row >= params.n_out) {
        return;
    }
    let col = t - row * params.row;
    dst[t] = src[idx[row] * params.row + col];
}
