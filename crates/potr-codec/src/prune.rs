//! Iterative pruning controller (POTR Sec. IV-C, eqs. 12-15; decisions D-CAND,
//! D-BUDGET, D-A, D-M, D-SEL, D-ZEROI, D-EARLYSTOP in `docs/decisions.md`).
//!
//! Every iteration t = 1..n recomputes ΔMSE_k and I_k of the remaining splats over the
//! training cameras against the fixed targets c_t (the input model's renders, D-ETA),
//! then
//! * candidates C = {k : ΔMSE_k < ΔMSE_MAX} (D-CAND),
//! * budget B = Σ_{k∈C} I_k / (n − t + 1) (eq. 14, D-BUDGET: the current iteration
//!   counts as remaining, so the last one has B = Σ_C I_k),
//! * C is sorted ascending by m(ΔMSE_k / ΔMSE_MAX) (eq. 15), ties by index (the current
//!   index order is the original index order, `GpuSplats::retain` keeps it), and
//! * splats are added to S in that order until Σ_S I_k ≥ B (eq. 13); the splat that
//!   reaches the budget is included (D-SEL). If Σ_C I_k ≤ B (last iteration, or every
//!   candidate has I_k = 0) all of C is removed.
//!
//! S is removed on the GPU (`GpuSplats::retain`), no re-upload.

use anyhow::{ensure, Result};
use std::time::Instant;

use potr_render::removal::{removal_costs, RemovalOptions, RemovalPass, TargetSource};
use potr_render::{Camera, GpuContext, GpuSplats, Renderer};

/// Table II: 48 pruning iterations.
pub const DEFAULT_ITERATIONS: u32 = 48;
/// Fig. 4 / D-A: a = 10.
pub const DEFAULT_A: f64 = 10.0;

/// Table II: ΔMSE_MAX = 10^(−8.8 − 2q).
pub fn delta_mse_max_from_q(q: f64) -> f64 {
    10f64.powf(-8.8 - 2.0 * q)
}

/// Eq. 15: m(x) = x for x ≥ 0, (√(1 − 2ax) − 1)/a for x < 0. Not monotone: negative
/// x map to positive values that grow like √|x|, so small |ΔMSE| come first and
/// negative ΔMSE are penalised less than positive ones of the same size (Fig. 4).
pub fn m(x: f64, a: f64) -> f64 {
    if x >= 0.0 {
        x
    } else {
        ((1.0 - 2.0 * a * x).sqrt() - 1.0) / a
    }
}

/// Pruning hyperparameters.
#[derive(Clone, Copy, Debug)]
pub struct PruneConfig {
    pub delta_mse_max: f64,
    /// Number of pruning iterations n (Table II: 48).
    pub iterations: u32,
    /// a in m(x) (D-A: 10).
    pub a: f64,
    /// Removal-pass options (background, PD form, atomics).
    pub removal: RemovalOptions,
}

impl PruneConfig {
    pub fn new(delta_mse_max: f64, removal: RemovalOptions) -> Self {
        Self {
            delta_mse_max,
            iterations: DEFAULT_ITERATIONS,
            a: DEFAULT_A,
            removal,
        }
    }
}

/// One iteration's choice of S.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selection {
    /// Indices (into the arrays given to [`select`]) to remove, ascending.
    pub remove: Vec<u32>,
    /// |C|.
    pub num_candidates: usize,
    /// Σ_{k∈C} I_k.
    pub candidate_importance: f64,
    /// B_prune (eq. 14).
    pub budget: f64,
    /// Σ_{k∈S} I_k.
    pub selected_importance: f64,
    /// Σ_{k∈S} ΔMSE_k: the eq. 12 prediction of the MSE change.
    pub predicted_delta_mse: f64,
}

/// Choose S for one iteration (eqs. 13-15). `remaining_iterations` = n − t + 1 ≥ 1.
/// Deterministic: ties in m are broken by index.
pub fn select(
    delta_mse: &[f64],
    importance: &[f64],
    delta_mse_max: f64,
    a: f64,
    remaining_iterations: u32,
) -> Selection {
    assert_eq!(delta_mse.len(), importance.len());
    assert!(remaining_iterations >= 1);
    assert!(delta_mse_max > 0.0);
    let mut cand: Vec<(f64, u32)> = (0..delta_mse.len())
        .filter(|&k| delta_mse[k] < delta_mse_max)
        .map(|k| (m(delta_mse[k] / delta_mse_max, a), k as u32))
        .collect();
    let candidate_importance: f64 = cand.iter().map(|&(_, k)| importance[k as usize]).sum();
    let budget = candidate_importance / remaining_iterations as f64;
    // A non-finite I_k would make B NaN, and every candidate would then be removed.
    assert!(budget.is_finite(), "pruning budget is not finite: {budget}");
    let mut sel = Selection {
        num_candidates: cand.len(),
        candidate_importance,
        budget,
        ..Default::default()
    };
    if candidate_importance <= budget {
        // Last iteration (B = Σ_C I_k) or no candidate importance at all: remove all of C.
        sel.remove = cand.iter().map(|&(_, k)| k).collect();
    } else {
        // B > 0 here. Ascending m, ties by index; the splat that reaches B is included.
        cand.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        let mut acc = 0.0;
        for &(_, k) in &cand {
            sel.remove.push(k);
            acc += importance[k as usize];
            if acc >= budget {
                break;
            }
        }
        sel.remove.sort_unstable();
    }
    for &k in &sel.remove {
        sel.selected_importance += importance[k as usize];
        sel.predicted_delta_mse += delta_mse[k as usize];
    }
    sel
}

/// Statistics of one pruning iteration.
#[derive(Clone, Debug)]
pub struct IterationStats {
    /// 1-based t.
    pub iteration: u32,
    pub splats_before: u32,
    pub splats_after: u32,
    pub candidates: usize,
    pub candidate_importance: f64,
    pub budget: f64,
    pub selected_importance: f64,
    /// Σ_{k∈S} ΔMSE_k (eq. 12).
    pub predicted_delta_mse: f64,
    /// MSE vs c_t over the training views before removing S (0 in iteration 1, where
    /// the model is the input model).
    pub mse_before: f64,
    /// MSE vs c_t after removing S (measured by the next iteration's pass, or by a final
    /// forward-only pass).
    pub mse_after: f64,
    /// Time of the ΔMSE/I recomputation over all cameras.
    pub removal_ms: f64,
    /// Whole iteration (removal pass, selection, GPU compaction).
    pub total_ms: f64,
}

impl IterationStats {
    /// Measured MSE change caused by this iteration's removal.
    pub fn actual_delta_mse(&self) -> f64 {
        self.mse_after - self.mse_before
    }
}

/// Result of [`prune`].
#[derive(Clone, Debug)]
pub struct PruneResult {
    pub iterations: Vec<IterationStats>,
    /// Original indices of the surviving splats (ascending).
    pub kept: Vec<u32>,
    /// MSE vs c_t over the training views after pruning.
    pub final_mse: f64,
    /// True if the loop stopped before n iterations because C was empty (the model no
    /// longer changes, so every later iteration would also be empty; D-EARLYSTOP).
    pub stopped_early: bool,
    pub total_ms: f64,
}

/// Run the pruning controller on `splats` in place.
///
/// Precondition (D-ETA): `targets[s]` is the render of `splats` (as passed in) for
/// `cams[s]` with `cfg.removal.render`; iteration 1 therefore runs with c_t = c
/// (`TargetSource::Current`, bit-identical and without uploading the targets).
/// `on_iteration` is called after every iteration with its (partial) statistics;
/// `mse_after` of an iteration is only known after the next one.
#[allow(clippy::too_many_arguments)]
pub fn prune(
    ctx: &GpuContext,
    renderer: &Renderer,
    pass: &mut RemovalPass,
    splats: &mut GpuSplats,
    cams: &[Camera],
    targets: &[Vec<f32>],
    cfg: &PruneConfig,
    mut on_iteration: impl FnMut(&IterationStats),
) -> Result<PruneResult> {
    ensure!(cfg.iterations >= 1, "at least one pruning iteration");
    ensure!(
        cfg.delta_mse_max > 0.0 && cfg.delta_mse_max.is_finite(),
        "ΔMSE_MAX must be positive"
    );
    ensure!(cfg.a > 0.0, "a must be positive");
    ensure!(
        targets.len() == cams.len(),
        "one target per camera expected"
    );
    let start = Instant::now();
    let mut iters: Vec<IterationStats> = Vec::with_capacity(cfg.iterations as usize);
    let mut stopped_early = false;
    for t in 1..=cfg.iterations {
        let t0 = Instant::now();
        let source = if t == 1 {
            TargetSource::Current
        } else {
            TargetSource::Images(targets)
        };
        let stats = removal_costs(ctx, renderer, pass, splats, cams, source, &cfg.removal)?;
        let removal_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mse_before = stats.mse_vs_target.unwrap_or(0.0);
        if let Some(prev) = iters.last_mut() {
            prev.mse_after = mse_before;
        }
        let sel = select(
            &stats.delta_mse,
            &stats.importance,
            cfg.delta_mse_max,
            cfg.a,
            cfg.iterations - t + 1,
        );
        let before = splats.num_splats;
        if !sel.remove.is_empty() {
            let mut keep = vec![true; before as usize];
            for &k in &sel.remove {
                keep[k as usize] = false;
            }
            splats.retain(ctx, &keep)?;
        }
        let it = IterationStats {
            iteration: t,
            splats_before: before,
            splats_after: splats.num_splats,
            candidates: sel.num_candidates,
            candidate_importance: sel.candidate_importance,
            budget: sel.budget,
            selected_importance: sel.selected_importance,
            predicted_delta_mse: sel.predicted_delta_mse,
            mse_before,
            mse_after: f64::NAN,
            removal_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
        };
        log::info!(
            "prune iteration {t}/{}: {} -> {} splats, |C| = {}, B = {:.4e}, Σ_S ΔMSE = {:.4e}, MSE vs c_t {:.4e}, {:.2} s",
            cfg.iterations,
            it.splats_before,
            it.splats_after,
            it.candidates,
            it.budget,
            it.predicted_delta_mse,
            it.mse_before,
            it.total_ms / 1e3
        );
        if let Some(prev) = iters.last() {
            on_iteration(prev);
        }
        iters.push(it);
        if sel.num_candidates == 0 {
            // Nothing removed: the model and hence all ΔMSE_k are unchanged, so every
            // later iteration would select nothing as well.
            stopped_early = t < cfg.iterations;
            break;
        }
    }
    let last = iters.last_mut().expect("at least one iteration");
    let final_mse = if last.splats_after == last.splats_before {
        last.mse_before
    } else {
        pass.measure_mse(ctx, renderer, splats, cams, targets, &cfg.removal.render)?
    };
    last.mse_after = final_mse;
    on_iteration(last);
    Ok(PruneResult {
        iterations: iters,
        kept: splats.original_index().to_vec(),
        final_mse,
        stopped_early,
        total_ms: start.elapsed().as_secs_f64() * 1e3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m_matches_eq_15() {
        let a = 10.0;
        assert_eq!(m(0.0, a), 0.0);
        assert_eq!(m(0.5, a), 0.5);
        assert_eq!(m(1.0, a), 1.0);
        // m(-1) = (√21 − 1)/10 (Fig. 4: about 0.36 at x = −1).
        assert!((m(-1.0, a) - (21f64.sqrt() - 1.0) / 10.0).abs() < 1e-15);
        assert!((m(-1.0, a) - 0.358_257_569_495_584).abs() < 1e-12);
        // Continuous at 0, positive on both sides, slope 1 at 0⁻ (m ≈ −x for small x).
        assert!(m(-1e-9, a) > 0.0 && (m(-1e-9, a) - 1e-9).abs() < 1e-16);
        // Negative values are cheaper than positive ones of the same magnitude.
        for x in [0.01, 0.1, 0.5, 1.0, 10.0] {
            assert!(m(-x, a) < m(x, a), "x = {x}");
        }
        // a → 0 gives |x|.
        assert!((m(-0.3, 1e-9) - 0.3).abs() < 1e-6);
        // Monotone decreasing on x < 0.
        assert!(m(-2.0, a) > m(-1.0, a) && m(-1.0, a) > m(-0.1, a));
    }

    #[test]
    fn q_maps_to_table_ii() {
        assert!((delta_mse_max_from_q(0.5) - 10f64.powf(-9.8)).abs() < 1e-24);
        assert!((delta_mse_max_from_q(0.0) - 10f64.powf(-8.8)).abs() < 1e-22);
        assert!((delta_mse_max_from_q(1.0) - 10f64.powf(-10.8)).abs() < 1e-26);
    }

    #[test]
    fn budget_is_candidate_importance_over_remaining_iterations() {
        let d = [0.1, 0.2, 5.0, 0.3, 0.05];
        let i = [1.0, 2.0, 100.0, 3.0, 4.0];
        // Candidates (< 1): 0, 1, 3, 4 with Σ I = 10; splat 2 is not a candidate.
        let s = select(&d, &i, 1.0, 10.0, 4);
        assert_eq!(s.num_candidates, 4);
        assert_eq!(s.candidate_importance, 10.0);
        assert_eq!(s.budget, 2.5);
        // Order by m = x: 4 (0.05, I 4) reaches 2.5 at once and is included.
        assert_eq!(s.remove, vec![4]);
        assert_eq!(s.selected_importance, 4.0);
        assert_eq!(s.predicted_delta_mse, 0.05);
        // Budget 10/2 = 5: 4 (I 4) then 0 (I 1) reaches exactly 5 → stop (≥).
        let s = select(&d, &i, 1.0, 10.0, 2);
        assert_eq!(s.remove, vec![0, 4]);
        assert_eq!(s.selected_importance, 5.0);
        // Last iteration: B = Σ_C I: every candidate goes, never the non-candidate.
        let s = select(&d, &i, 1.0, 10.0, 1);
        assert_eq!(s.remove, vec![0, 1, 3, 4]);
        assert_eq!(s.budget, 10.0);
    }

    #[test]
    fn crossing_splat_is_included() {
        // Budget 3 (Σ I = 6 over 2 iterations); order 0 (I 2), 1 (I 2), 2 (I 2):
        // after 0 the sum is 2 < 3, splat 1 crosses (4 ≥ 3) and is included.
        let d = [0.1, 0.2, 0.3];
        let i = [2.0, 2.0, 2.0];
        let s = select(&d, &i, 1.0, 10.0, 2);
        assert_eq!(s.remove, vec![0, 1]);
        assert_eq!(s.selected_importance, 4.0);
    }

    #[test]
    fn ordering_uses_m_not_raw_delta_mse() {
        // m: x = −1 → 0.358, 0.3 → 0.3, 0.4 → 0.4, −0.01 → 0.0099, 0.99 → 0.99.
        // Raw ΔMSE order would be 0, 3, 1, 2, 4; m order is 3, 1, 0, 2, 4.
        let d = [-1.0, 0.3, 0.4, -0.01, 0.99];
        let i = [1.0; 5];
        // Σ I = 5; B = 5/5 = 1, 5/4 = 1.25, 5/3 = 1.67, 5/2 = 2.5: the first
        // ⌈B⌉ splats in m order (the crossing one included).
        assert_eq!(select(&d, &i, 1.0, 10.0, 5).remove, vec![3]);
        assert_eq!(select(&d, &i, 1.0, 10.0, 4).remove, vec![1, 3]);
        assert_eq!(select(&d, &i, 1.0, 10.0, 3).remove, vec![1, 3]);
        assert_eq!(select(&d, &i, 1.0, 10.0, 2).remove, vec![0, 1, 3]);
        // With a tiny a, m(x) ≈ |x|: −0.01 still first, then 0.3, 0.4, then −1.
        let s = select(&d, &i, 1.0, 1e-9, 2);
        assert_eq!(s.remove, vec![1, 2, 3]);
    }

    #[test]
    fn ties_are_broken_by_index_and_deterministic() {
        let d = [0.5; 6];
        let i = [1.0; 6];
        // B = 6/3 = 2: the two lowest indices.
        let s = select(&d, &i, 1.0, 10.0, 3);
        assert_eq!(s.remove, vec![0, 1]);
        for _ in 0..3 {
            assert_eq!(select(&d, &i, 1.0, 10.0, 3), s);
        }
    }

    #[test]
    fn zero_importance_splats_go_first_for_free() {
        // Iteration 1 has c_t = c, so ΔMSE ≥ 0; never-visible splats have ΔMSE = I = 0,
        // hence m = 0, the minimum: they precede every visible candidate and add nothing
        // to Σ_S I, so all of them are removed before the budget can be reached.
        let d = [0.2, 0.0, 0.1, 0.0, 0.0, 0.3];
        let i = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let s = select(&d, &i, 1.0, 10.0, 48);
        assert_eq!(s.remove, vec![1, 2, 3, 4]);
        assert_eq!(s.selected_importance, 1.0);
    }

    #[test]
    fn edge_cases() {
        // Empty model.
        let s = select(&[], &[], 1.0, 10.0, 5);
        assert!(s.remove.is_empty() && s.num_candidates == 0 && s.budget == 0.0);
        // No candidates.
        let s = select(&[2.0, 3.0], &[1.0, 1.0], 1.0, 10.0, 5);
        assert!(s.remove.is_empty() && s.num_candidates == 0);
        // B = 0 because every candidate has I = 0: all candidates removed.
        let s = select(&[0.0, 0.0, 2.0], &[0.0, 0.0, 1.0], 1.0, 10.0, 5);
        assert_eq!(s.remove, vec![0, 1]);
        assert_eq!(s.budget, 0.0);
        // ΔMSE exactly at the threshold is not a candidate (strict <).
        let s = select(&[1.0, 0.999], &[1.0, 1.0], 1.0, 10.0, 1);
        assert_eq!(s.remove, vec![1]);
        // All splats are candidates and it is the last iteration: everything goes.
        let s = select(&[0.1, -0.2, 0.0], &[1.0, 1.0, 0.0], 1.0, 10.0, 1);
        assert_eq!(s.remove, vec![0, 1, 2]);
    }

    #[test]
    fn budget_schedule_removes_all_candidates_by_the_last_iteration() {
        // Simulate n iterations on a static cost list (no interactions): each iteration
        // removes S from the survivors; after n iterations no candidate survives, and
        // every iteration but the last removes at least its share of the importance.
        let n = 48u32;
        let mut d: Vec<f64> = (0..1000)
            .map(|k| ((k * 7919) % 1000) as f64 / 500.0)
            .collect();
        let mut imp: Vec<f64> = (0..1000).map(|k| 1.0 + (k % 13) as f64).collect();
        let mut ids: Vec<u32> = (0..1000).collect();
        for t in 1..=n {
            let s = select(&d, &imp, 1.0, 10.0, n - t + 1);
            assert!(s.selected_importance >= s.budget);
            let mut keep = vec![true; d.len()];
            for &k in &s.remove {
                keep[k as usize] = false;
            }
            let mut it = keep.iter();
            d.retain(|_| *it.next().unwrap());
            let mut it = keep.iter();
            imp.retain(|_| *it.next().unwrap());
            let mut it = keep.iter();
            ids.retain(|_| *it.next().unwrap());
        }
        assert!(d.iter().all(|&v| v >= 1.0));
        assert_eq!(d.len(), 500); // values 0/500 .. 999/500: exactly half are < 1
        assert!(ids.windows(2).all(|w| w[0] < w[1]));
    }
}
