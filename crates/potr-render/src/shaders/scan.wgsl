// Copyright 2024-2026 Arthur Brussee and the Brush contributors, 2026 the potrgs
// authors. Licensed under the Apache License 2.0.
//
// Exclusive prefix sum over u32, after brush-scan: each workgroup scans a block of
// BLOCK elements and writes the block total; block totals are scanned recursively on
// the host side and added back with `add_block_sums`.

struct ScanParams {
    n: u32,
    num_blocks: u32,
    _pad0: u32,
    _pad1: u32,
}

const WG: u32 = 256u;
const EPT: u32 = 4u;
const BLOCK: u32 = 1024u;

@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(2) var<uniform> params: ScanParams;

var<workgroup> partial: array<u32, 256>;

@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let block = linear_workgroup(wid, nwg);
    if (block >= params.num_blocks) {
        return;
    }
    let base = block * BLOCK + lid * EPT;
    var local_excl: array<u32, 4>;
    var sum = 0u;
    for (var i = 0u; i < EPT; i++) {
        let idx = base + i;
        var v = 0u;
        if (idx < params.n) {
            v = data[idx];
        }
        local_excl[i] = sum;
        sum += v;
    }
    partial[lid] = sum;
    workgroupBarrier();
    // Hillis-Steele inclusive scan of the per-thread sums.
    for (var off = 1u; off < WG; off = off * 2u) {
        var t = 0u;
        if (lid >= off) {
            t = partial[lid - off];
        }
        workgroupBarrier();
        partial[lid] += t;
        workgroupBarrier();
    }
    let thread_excl = partial[lid] - sum;
    for (var i = 0u; i < EPT; i++) {
        let idx = base + i;
        if (idx < params.n) {
            data[idx] = local_excl[i] + thread_excl;
        }
    }
    if (lid == WG - 1u) {
        block_sums[block] = partial[lid];
    }
}

@compute @workgroup_size(256)
fn add_block_sums(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let block = linear_workgroup(wid, nwg);
    if (block >= params.num_blocks) {
        return;
    }
    let s = block_sums[block];
    for (var i = 0u; i < EPT; i++) {
        let idx = block * BLOCK + i * WG + lid;
        if (idx < params.n) {
            data[idx] += s;
        }
    }
}
