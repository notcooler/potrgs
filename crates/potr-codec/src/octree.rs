//! Position quantization with an octree (POTR Sec. IV-E, eq. 23; D-OCT).
//!
//! The root is the axis-aligned cube enclosing all positions. A node is split while it
//! holds more than one splat, or one splat that fails eq. 23
//! ‖µ − µ̂‖ < max(γ, β·min_s ‖µ − eye_s‖), µ̂ being the node centre; nodes at
//! `max_depth` are always leaves and may hold several splats (their count goes into a
//! varint stream). The tree is serialized depth-first (pre-order): every visited node
//! emits one occupancy byte (bit i set = child octant i exists; octant
//! i = x + 2y + 4z with bit set = upper half, i.e. coordinate ≥ centre), 0x00 = leaf.
//! The leaf order is the splat order of every attribute stream.
//!
//! All geometry is computed in f64 by one function shared by the encoder and the
//! decoder ([`child_centre`]), so the decoded positions (leaf centres, cast to f32)
//! are bit-identical to the encoder's.

use anyhow::{bail, ensure, Result};
use rayon::prelude::*;

/// Table II: γ = 5.0·10^(−3−5q).
pub fn gamma_from_q(q: f64) -> f64 {
    5.0 * 10f64.powf(-3.0 - 5.0 * q)
}

/// Table II: β = 1.4·10^−4·q.
pub fn beta_from_q(q: f64) -> f64 {
    1.4e-4 * q
}

/// Default maximum octree depth (D-OCT).
pub const DEFAULT_MAX_DEPTH: u32 = 21;

/// Octree hyperparameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctreeConfig {
    pub gamma: f64,
    pub beta: f64,
    /// Depth of the deepest leaves (root = depth 0). At most 30.
    pub max_depth: u32,
}

impl OctreeConfig {
    pub fn from_q(q: f64) -> Self {
        Self {
            gamma: gamma_from_q(q),
            beta: beta_from_q(q),
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

/// The root cube: centre and half edge length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctreeBounds {
    pub centre: [f64; 3],
    pub half: f64,
}

impl OctreeBounds {
    /// Cube around the axis-aligned bounding box of `means` (centre = AABB centre,
    /// half = half of the largest AABB extent).
    pub fn enclosing(means: &[[f32; 3]]) -> Result<Self> {
        ensure!(!means.is_empty(), "octree of an empty model");
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for m in means {
            for a in 0..3 {
                let v = m[a] as f64;
                ensure!(v.is_finite(), "non-finite position {m:?}");
                lo[a] = lo[a].min(v);
                hi[a] = hi[a].max(v);
            }
        }
        let centre = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]));
        let half = (0..3).map(|a| 0.5 * (hi[a] - lo[a])).fold(0.0, f64::max);
        Ok(Self { centre, half })
    }
}

/// Centre of child octant `oct` of a node with centre `c` and half edge `half`.
#[inline]
pub fn child_centre(c: [f64; 3], half: f64, oct: usize) -> [f64; 3] {
    let q = 0.5 * half;
    [0, 1, 2].map(|a| if oct >> a & 1 == 1 { c[a] + q } else { c[a] - q })
}

#[inline]
fn octant(p: [f32; 3], c: [f64; 3]) -> usize {
    (p[0] as f64 >= c[0]) as usize
        | ((p[1] as f64 >= c[1]) as usize) << 1
        | ((p[2] as f64 >= c[2]) as usize) << 2
}

#[inline]
fn dist(p: [f32; 3], c: [f64; 3]) -> f64 {
    let d = [0, 1, 2].map(|a| p[a] as f64 - c[a]);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// f32 position of a leaf centre (what the decoder outputs).
#[inline]
pub fn leaf_position(c: [f64; 3]) -> [f32; 3] {
    c.map(|v| v as f32)
}

/// Per-splat eq. 23 tolerance max(γ, β·min_s ‖µ − eye_s‖) (brute force over the
/// cameras, rayon). Without cameras the tolerance is γ.
pub fn tolerances(means: &[[f32; 3]], eyes: &[[f64; 3]], cfg: &OctreeConfig) -> Vec<f64> {
    means
        .par_iter()
        .map(|m| {
            let mut best = f64::INFINITY;
            for e in eyes {
                let d = [0, 1, 2].map(|a| m[a] as f64 - e[a]);
                best = best.min(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            }
            if eyes.is_empty() {
                cfg.gamma
            } else {
                cfg.gamma.max(cfg.beta * best.sqrt())
            }
        })
        .collect()
}

/// Statistics of a built octree.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OctreeStats {
    /// Visited nodes (= occupancy bytes).
    pub nodes: u64,
    pub leaves: u64,
    /// Leaves at `max_depth` (each has a count in the varint stream).
    pub max_depth_leaves: u64,
    /// Splats sharing a leaf with at least one other splat.
    pub shared_splats: u64,
    /// Splats whose leaf centre still violates eq. 23 (only possible at max depth).
    pub violating: u64,
    /// Mean and max ‖µ − µ̂‖.
    pub mean_error: f64,
    pub max_error: f64,
    /// Mean leaf depth over splats.
    pub mean_depth: f64,
}

/// A built octree: its serialization and the splat order it defines.
#[derive(Clone, Debug)]
pub struct Octree {
    pub bounds: OctreeBounds,
    pub max_depth: u32,
    /// One byte per visited node, depth-first.
    pub occupancy: Vec<u8>,
    /// LEB128 varint splat count of every leaf at `max_depth`, in leaf order.
    pub counts: Vec<u8>,
    /// Original splat indices in leaf order.
    pub order: Vec<u32>,
    /// Quantized position (leaf centre) of every splat, in leaf order.
    pub positions: Vec<[f32; 3]>,
    pub stats: OctreeStats,
}

#[derive(Default)]
struct Out {
    occ: Vec<u8>,
    counts: Vec<u8>,
    order: Vec<u32>,
    positions: Vec<[f32; 3]>,
    nodes: u64,
    leaves: u64,
    max_depth_leaves: u64,
    shared: u64,
    violating: u64,
    err_sum: f64,
    err_max: f64,
    depth_sum: u64,
}

impl Out {
    fn append(&mut self, o: Out) {
        self.occ.extend_from_slice(&o.occ);
        self.counts.extend_from_slice(&o.counts);
        self.order.extend_from_slice(&o.order);
        self.positions.extend_from_slice(&o.positions);
        self.nodes += o.nodes;
        self.leaves += o.leaves;
        self.max_depth_leaves += o.max_depth_leaves;
        self.shared += o.shared;
        self.violating += o.violating;
        self.err_sum += o.err_sum;
        self.err_max = self.err_max.max(o.err_max);
        self.depth_sum += o.depth_sum;
    }
}

/// Append `v` as an unsigned LEB128 varint.
pub fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Read an unsigned LEB128 varint at `*pos`.
pub fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let Some(&b) = buf.get(*pos) else {
            bail!("truncated varint");
        };
        *pos += 1;
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("varint too long")
}

struct Ctx<'a> {
    means: &'a [[f32; 3]],
    tol: &'a [f64],
    max_depth: u32,
}

/// Subtrees with at least this many splats above `PAR_DEPTH` are built in parallel.
const PAR_MIN: usize = 1 << 15;
const PAR_DEPTH: u32 = 4;

fn build_node(
    cx: &Ctx,
    idx: &mut [u32],
    tmp: &mut [u32],
    c: [f64; 3],
    half: f64,
    depth: u32,
    out: &mut Out,
) {
    debug_assert!(!idx.is_empty());
    let single_ok = idx.len() == 1 && {
        let k = idx[0] as usize;
        dist(cx.means[k], c) < cx.tol[k]
    };
    if single_ok || depth == cx.max_depth {
        out.occ.push(0);
        out.nodes += 1;
        out.leaves += 1;
        if depth == cx.max_depth {
            out.max_depth_leaves += 1;
            write_varint(&mut out.counts, idx.len() as u64);
            if idx.len() > 1 {
                out.shared += idx.len() as u64;
            }
        }
        let p = leaf_position(c);
        for &k in idx.iter() {
            let e = dist(cx.means[k as usize], c);
            if e >= cx.tol[k as usize] {
                out.violating += 1;
            }
            out.err_sum += e;
            out.err_max = out.err_max.max(e);
            out.depth_sum += depth as u64;
            out.order.push(k);
            out.positions.push(p);
        }
        return;
    }
    // Stable 8-way partition by octant (counting sort through `tmp`).
    let mut count = [0usize; 8];
    for &k in idx.iter() {
        count[octant(cx.means[k as usize], c)] += 1;
    }
    let mut start = [0usize; 9];
    for o in 0..8 {
        start[o + 1] = start[o] + count[o];
    }
    let mut cursor = start;
    for &k in idx.iter() {
        let o = octant(cx.means[k as usize], c);
        tmp[cursor[o]] = k;
        cursor[o] += 1;
    }
    idx.copy_from_slice(tmp);
    let mut occ = 0u8;
    for (o, &n) in count.iter().enumerate() {
        if n > 0 {
            occ |= 1 << o;
        }
    }
    out.occ.push(occ);
    out.nodes += 1;

    let mut parts: Vec<(usize, &mut [u32], &mut [u32])> = Vec::with_capacity(8);
    let (mut ri, mut rt) = (idx, tmp);
    for (o, &n) in count.iter().enumerate() {
        let (a, b) = ri.split_at_mut(n);
        let (ta, tb) = rt.split_at_mut(n);
        ri = b;
        rt = tb;
        if n > 0 {
            parts.push((o, a, ta));
        }
    }
    let h = 0.5 * half;
    if depth < PAR_DEPTH && count.iter().sum::<usize>() >= PAR_MIN {
        let outs: Vec<Out> = parts
            .into_par_iter()
            .map(|(o, a, ta)| {
                let mut sub = Out::default();
                build_node(cx, a, ta, child_centre(c, half, o), h, depth + 1, &mut sub);
                sub
            })
            .collect();
        for s in outs {
            out.append(s);
        }
    } else {
        for (o, a, ta) in parts {
            build_node(cx, a, ta, child_centre(c, half, o), h, depth + 1, out);
        }
    }
}

impl Octree {
    /// Build the octree of `means` with per-splat tolerances from [`tolerances`].
    pub fn build(means: &[[f32; 3]], tol: &[f64], max_depth: u32) -> Result<Self> {
        ensure!(means.len() == tol.len(), "tolerance length mismatch");
        ensure!(max_depth <= 30, "max depth {max_depth} > 30");
        ensure!(means.len() < u32::MAX as usize, "too many splats");
        let bounds = OctreeBounds::enclosing(means)?;
        let mut idx: Vec<u32> = (0..means.len() as u32).collect();
        let mut tmp = vec![0u32; means.len()];
        let cx = Ctx {
            means,
            tol,
            max_depth,
        };
        let mut out = Out::default();
        build_node(
            &cx,
            &mut idx,
            &mut tmp,
            bounds.centre,
            bounds.half,
            0,
            &mut out,
        );
        let n = means.len() as f64;
        Ok(Self {
            bounds,
            max_depth,
            stats: OctreeStats {
                nodes: out.nodes,
                leaves: out.leaves,
                max_depth_leaves: out.max_depth_leaves,
                shared_splats: out.shared,
                violating: out.violating,
                mean_error: out.err_sum / n,
                max_error: out.err_max,
                mean_depth: out.depth_sum as f64 / n,
            },
            occupancy: out.occ,
            counts: out.counts,
            order: out.order,
            positions: out.positions,
        })
    }

    /// Build with the eq. 23 tolerances for the given camera centres.
    pub fn build_with_cameras(
        means: &[[f32; 3]],
        eyes: &[[f64; 3]],
        cfg: &OctreeConfig,
    ) -> Result<Self> {
        let tol = tolerances(means, eyes, cfg);
        Self::build(means, &tol, cfg.max_depth)
    }
}

struct Reader<'a> {
    occ: &'a [u8],
    counts: &'a [u8],
    op: usize,
    cp: usize,
    max_depth: u32,
    limit: usize,
    out: Vec<[f32; 3]>,
}

impl Reader<'_> {
    fn node(&mut self, c: [f64; 3], half: f64, depth: u32) -> Result<()> {
        let Some(&b) = self.occ.get(self.op) else {
            bail!("octree stream truncated");
        };
        self.op += 1;
        if b == 0 {
            let n = if depth == self.max_depth {
                let n = read_varint(self.counts, &mut self.cp)?;
                ensure!(n >= 1, "octree leaf with count 0");
                usize::try_from(n)?
            } else {
                1
            };
            ensure!(
                self.out
                    .len()
                    .checked_add(n)
                    .is_some_and(|t| t <= self.limit),
                "octree holds more splats than the header says"
            );
            let p = leaf_position(c);
            self.out
                .try_reserve(n)
                .map_err(|e| anyhow::anyhow!("octree leaf of {n} splats: {e}"))?;
            self.out.extend(std::iter::repeat_n(p, n));
            return Ok(());
        }
        ensure!(depth < self.max_depth, "octree node below max depth");
        let h = 0.5 * half;
        for o in 0..8 {
            if b >> o & 1 == 1 {
                self.node(child_centre(c, half, o), h, depth + 1)?;
            }
        }
        Ok(())
    }
}

/// Decode the octree streams into the per-splat positions (leaf centres, leaf order).
pub fn decode_positions(
    occupancy: &[u8],
    counts: &[u8],
    bounds: OctreeBounds,
    max_depth: u32,
    num_splats: usize,
) -> Result<Vec<[f32; 3]>> {
    ensure!(max_depth <= 30, "max depth {max_depth} > 30");
    let mut r = Reader {
        occ: occupancy,
        counts,
        op: 0,
        cp: 0,
        max_depth,
        limit: num_splats,
        // Bounded: a leaf costs at least one occupancy byte (D-BITSTREAM hardening).
        out: Vec::with_capacity(num_splats.min(occupancy.len().saturating_mul(8))),
    };
    r.node(bounds.centre, bounds.half, 0)?;
    ensure!(r.op == occupancy.len(), "trailing octree bytes");
    ensure!(r.cp == counts.len(), "trailing octree count bytes");
    ensure!(
        r.out.len() == num_splats,
        "octree holds {} splats, header says {num_splats}",
        r.out.len()
    );
    Ok(r.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table2() {
        assert!((gamma_from_q(0.5) - 5.0e-3 * 10f64.powf(-2.5)).abs() < 1e-18);
        assert!((beta_from_q(0.5) - 7e-5).abs() < 1e-18);
    }

    #[test]
    fn varint_round_trip() {
        let mut b = Vec::new();
        let vals = [0u64, 1, 127, 128, 300, 1 << 35, u64::MAX];
        for &v in &vals {
            write_varint(&mut b, v);
        }
        let mut p = 0;
        for &v in &vals {
            assert_eq!(read_varint(&b, &mut p).unwrap(), v);
        }
        assert_eq!(p, b.len());
    }

    #[test]
    fn two_points_layout() {
        // Two splats in opposite corners: root splits into octants 0 and 7, which are
        // leaves once the tolerance covers the child-centre distance.
        let means = [[0.0f32, 0.0, 0.0], [2.0, 2.0, 2.0]];
        let tol = [1.0, 1.0];
        let t = Octree::build(&means, &tol, 21).unwrap();
        assert_eq!(t.occupancy, vec![0b1000_0001, 0, 0]);
        assert!(t.counts.is_empty());
        assert_eq!(t.order, vec![0, 1]);
        assert_eq!(t.positions, vec![[0.5, 0.5, 0.5], [1.5, 1.5, 1.5]]);
        let d = decode_positions(&t.occupancy, &t.counts, t.bounds, 21, 2).unwrap();
        assert_eq!(d, t.positions);
    }

    #[test]
    fn coincident_points_hit_max_depth() {
        let means = vec![[1.0f32, 2.0, 3.0]; 5];
        let tol = vec![1e-9; 5];
        let t = Octree::build(&means, &tol, 21).unwrap();
        assert_eq!(t.stats.max_depth_leaves, 1);
        assert_eq!(t.occupancy.len(), 22);
        assert_eq!(t.counts, vec![5]);
        assert_eq!(t.stats.shared_splats, 5);
        let d = decode_positions(&t.occupancy, &t.counts, t.bounds, 21, 5).unwrap();
        assert_eq!(d, t.positions);
        // Wrong splat count is rejected.
        assert!(decode_positions(&t.occupancy, &t.counts, t.bounds, 21, 4).is_err());
        assert!(decode_positions(&t.occupancy[..21], &t.counts, t.bounds, 21, 5).is_err());
    }

    #[test]
    fn crafted_counts_are_rejected() {
        let b = OctreeBounds {
            centre: [0.0; 3],
            half: 1.0,
        };
        // A max-depth leaf (depth 0 = max depth) with a count of u64::MAX / 2^63.
        for v in [u64::MAX, 1u64 << 63, usize::MAX as u64] {
            let mut cnt = Vec::new();
            write_varint(&mut cnt, v);
            assert!(decode_positions(&[0], &cnt, b, 0, 5).is_err());
            assert!(decode_positions(&[0], &cnt, b, 0, usize::MAX).is_err());
        }
        // Zero count, truncated varint, non-leaf at max depth.
        assert!(decode_positions(&[0], &[0], b, 0, 1).is_err());
        assert!(decode_positions(&[0], &[0x80], b, 0, 1).is_err());
        assert!(decode_positions(&[1, 0], &[], b, 0, 1).is_err());
        assert!(decode_positions(&[], &[], b, 2, 1).is_err());
    }

    #[test]
    fn criterion_holds_below_max_depth() {
        let mut s = 12345u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) as f32
        };
        let means: Vec<[f32; 3]> = (0..20000)
            .map(|_| [rnd() * 10.0, rnd() * 10.0 - 5.0, rnd() * 3.0])
            .collect();
        let eyes = [[0.0, 0.0, -5.0], [10.0, 0.0, -5.0]];
        let cfg = OctreeConfig::from_q(0.5);
        let tol = tolerances(&means, &eyes, &cfg);
        let t = Octree::build(&means, &tol, cfg.max_depth).unwrap();
        assert_eq!(t.stats.violating, 0);
        let mut seen = vec![false; means.len()];
        for (i, &k) in t.order.iter().enumerate() {
            assert!(!seen[k as usize]);
            seen[k as usize] = true;
            let p = t.positions[i];
            let e = dist(means[k as usize], p.map(|v| v as f64));
            assert!(e < tol[k as usize] * 1.001 + 1e-6, "{e} {}", tol[k as usize]);
        }
        let d = decode_positions(&t.occupancy, &t.counts, t.bounds, cfg.max_depth, means.len())
            .unwrap();
        assert_eq!(d, t.positions);
    }
}
