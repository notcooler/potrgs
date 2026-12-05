// Copyright 2024-2026 Arthur Brussee and the Brush contributors, 2026 the potrgs
// authors. Licensed under the Apache License 2.0.
//
// Stable LSD radix sort of (u32 key, u32 value) pairs, 4 bits per pass, after
// brush-sort's count -> scan -> scatter structure. Each workgroup owns a block of
// BLOCK keys; thread t owns the EPT contiguous keys starting at t * EPT, so ranking
// keys by (thread, slot) preserves the input order (stability).

struct SortParams {
    n: u32,
    shift: u32,
    num_blocks: u32,
    _pad: u32,
}

const WG: u32 = 256u;
const EPT: u32 = 4u;
const BLOCK: u32 = 1024u;
const BINS: u32 = 16u;

@group(0) @binding(0) var<storage, read> keys_in: array<u32>;
@group(0) @binding(1) var<storage, read> vals_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> hist: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(5) var<uniform> params: SortParams;

var<workgroup> local_hist: array<atomic<u32>, 16>;
// Per-thread digit counts, two 16-bit counters per u32 (bins 2r and 2r+1 in row r),
// laid out row-major: counts[r * WG + thread].
var<workgroup> counts: array<u32, 2048>;
var<workgroup> thread_sums: array<u32, 256>;
var<workgroup> bin_base: array<u32, 16>;

@compute @workgroup_size(256)
fn count(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let block = linear_workgroup(wid, nwg);
    if (block >= params.num_blocks) {
        return;
    }
    if (lid < BINS) {
        atomicStore(&local_hist[lid], 0u);
    }
    workgroupBarrier();
    for (var i = 0u; i < EPT; i++) {
        let idx = block * BLOCK + lid * EPT + i;
        if (idx < params.n) {
            let d = (keys_in[idx] >> params.shift) & 15u;
            atomicAdd(&local_hist[d], 1u);
        }
    }
    workgroupBarrier();
    if (lid < BINS) {
        // Bin-major so that an exclusive scan gives each (bin, block) its output base.
        hist[lid * params.num_blocks + block] = atomicLoad(&local_hist[lid]);
    }
}

@compute @workgroup_size(256)
fn scatter(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let block = linear_workgroup(wid, nwg);
    if (block >= params.num_blocks) {
        return;
    }
    for (var r = 0u; r < 8u; r++) {
        counts[r * WG + lid] = 0u;
    }
    if (lid < BINS) {
        bin_base[lid] = hist[lid * params.num_blocks + block];
    }
    workgroupBarrier();

    var k: array<u32, 4>;
    var v: array<u32, 4>;
    var dig: array<u32, 4>;
    var own_rank: array<u32, 4>;
    for (var i = 0u; i < EPT; i++) {
        let idx = block * BLOCK + lid * EPT + i;
        dig[i] = 16u; // marks "no key"
        if (idx < params.n) {
            k[i] = keys_in[idx];
            v[i] = vals_in[idx];
            let d = (k[i] >> params.shift) & 15u;
            dig[i] = d;
            var r = 0u;
            for (var j = 0u; j < i; j++) {
                if (dig[j] == d) {
                    r++;
                }
            }
            own_rank[i] = r;
            // Only this thread touches its own column, so no atomics are needed.
            counts[(d >> 1u) * WG + lid] += 1u << ((d & 1u) * 16u);
        }
    }
    workgroupBarrier();

    // Exclusive scan of the 2048 packed counters in row-major order. Thread t scans
    // entries [8t, 8t+8) serially, then the thread totals are scanned.
    var serial: array<u32, 8>;
    var acc = 0u;
    for (var j = 0u; j < 8u; j++) {
        let e = counts[lid * 8u + j];
        serial[j] = acc;
        acc += e;
    }
    thread_sums[lid] = acc;
    workgroupBarrier();
    for (var off = 1u; off < WG; off = off * 2u) {
        var t = 0u;
        if (lid >= off) {
            t = thread_sums[lid - off];
        }
        workgroupBarrier();
        thread_sums[lid] += t;
        workgroupBarrier();
    }
    let excl = thread_sums[lid] - acc;
    for (var j = 0u; j < 8u; j++) {
        counts[lid * 8u + j] = serial[j] + excl;
    }
    workgroupBarrier();

    for (var i = 0u; i < EPT; i++) {
        let d = dig[i];
        if (d < 16u) {
            let row = d >> 1u;
            let sh = (d & 1u) * 16u;
            // Both 16-bit halves are monotone along the scan, so the packed
            // difference has no borrow between halves.
            let diff = counts[row * WG + lid] - counts[row * WG];
            let rank = ((diff >> sh) & 0xFFFFu) + own_rank[i];
            let dst = bin_base[d] + rank;
            keys_out[dst] = k[i];
            vals_out[dst] = v[i];
        }
    }
}
