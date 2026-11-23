//! Banded exact top-k search (#57-B).
//!
//! The blend `score = tau*cos + (1-tau)*(1 - |λq - λi|)` bounds every row
//! by its λ distance to the query lambda, because `cos <= 1`:
//!
//! ```text
//! score(q, i) <= tau + (1 - tau) * (1 - min(|λq - λi|, 1))
//! ```
//!
//! Walking rows outward from λq in non-decreasing λ distance and scoring
//! only along the way yields the exact top-k: the walk stops when the next
//! band's bound falls strictly below the current k-th best score, and all
//! unvisited rows share that (worse) bound. Only exact float comparisons
//! are made against the same formulas the scan uses, so scores are
//! bit-identical. Worst case degrades to a full scan (e.g. tau = 1).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use arrowspace::core::ArrowSpace;
use ordered_float::OrderedFloat;
use smartcore::linalg::basic::arrays::Array2;

use crate::persistence::StorageError;

/// Validate the blend weight at the query boundary.
///
/// `tau` is a convex blend coefficient: only finite values in `[0, 1]`
/// keep the score in similarity range **and** make the banded walk's
/// bound `tau + (1-tau)*(1-d)` an upper bound that worsens monotonically
/// with the lambda distance (the exactness argument needs both blend
/// coefficients non-negative). Every query surface — library, CLI, REPL,
/// server — routes through here so the scan and the banded path share one
/// input contract.
pub fn validate_tau(tau: f64) -> Result<(), StorageError> {
    if !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
        return Err(StorageError::QueryError(format!(
            "tau must be finite and within [0, 1], got {tau}"
        )));
    }
    Ok(())
}

/// L2 norm of stored row `i`, accumulated in the same order as
/// `ArrowItem::norm` so cosine values stay bit-identical to the scan path.
pub fn row_norm(space: &ArrowSpace, i: usize) -> f64 {
    space
        .data
        .get_row(i)
        .iterator(0)
        .map(|&x| x * x)
        .sum::<f64>()
        .sqrt()
}

fn score_row(
    space: &ArrowSpace,
    q: &[f64],
    q_norm: f64,
    i: usize,
    row_norm_i: f64,
    lambda_q: f64,
    tau: f64,
) -> f64 {
    let dot: f64 = q
        .iter()
        .zip(space.data.get_row(i).iterator(0))
        .map(|(a, b)| a * b)
        .sum();
    let denom = q_norm * row_norm_i;
    let cosine = if denom > 0.0 { dot / denom } else { 0.0 };
    let lambda_diff = (lambda_q - space.lambdas[i]).abs();
    let lambda_sim = 1.0 - lambda_diff.min(1.0);
    tau * cosine + (1.0 - tau) * lambda_sim
}

/// Exact top-k over `row_order` (pairs `(λ_i, i)` in non-decreasing λ),
/// returning hits ranked score-desc / index-asc plus the number of rows
/// scored.
///
/// Precondition: `tau` passed [`validate_tau`] — the early-stop bound is
/// only valid for a convex blend (`0 <= tau <= 1`). The `debug_assert`
/// below compiles out in release builds and the contract rests on callers
/// routing through [`validate_tau`]; if this function ever becomes public
/// outside the workspace, turn the assert into a typed `Result` return.
pub fn search_banded(
    space: &ArrowSpace,
    row_order: &[(f64, usize)],
    row_norms: &[f64],
    q: &[f64],
    lambda_q: f64,
    tau: f64,
    k: usize,
) -> (Vec<(usize, f64)>, usize) {
    debug_assert!(tau.is_finite() && (0.0..=1.0).contains(&tau));
    let n = row_order.len();
    if k == 0 || n == 0 {
        return (Vec::new(), 0);
    }

    let q_norm = q.iter().map(|&x| x * x).sum::<f64>().sqrt();

    let hi0 = row_order.partition_point(|(lambda, _)| *lambda < lambda_q);
    let mut below = hi0 as isize - 1;
    let mut above = hi0;

    // Min-heap of the retained set ordered worst-first: lowest score, then
    // highest index (the scan's stable-sort tie rule).
    let mut heap: BinaryHeap<Reverse<(OrderedFloat<f64>, Reverse<usize>)>> =
        BinaryHeap::with_capacity(k);
    let mut visited = 0usize;

    loop {
        // Next unvisited row closest to lambda_q; distances are picked in
        // non-decreasing order.
        let next = match (
            if below >= 0 {
                Some(row_order[below as usize])
            } else {
                None
            },
            if above < n {
                Some(row_order[above])
            } else {
                None
            },
        ) {
            (Some(a), Some(b)) => {
                if (a.0 - lambda_q).abs() <= (b.0 - lambda_q).abs() {
                    below -= 1;
                    a
                } else {
                    above += 1;
                    b
                }
            }
            (Some(a), None) => {
                below -= 1;
                a
            }
            (None, Some(b)) => {
                above += 1;
                b
            }
            (None, None) => break,
        };

        if heap.len() == k {
            let Reverse((worst_score, _)) = *heap.peek().expect("heap of len k");
            let dist = (next.0 - lambda_q).abs().min(1.0);
            let bound = tau + (1.0 - tau) * (1.0 - dist);
            if bound < worst_score.0 {
                break;
            }
        }

        visited += 1;
        let score = score_row(space, q, q_norm, next.1, row_norms[next.1], lambda_q, tau);
        let key = (OrderedFloat(score), Reverse(next.1));
        if heap.len() < k {
            heap.push(Reverse(key));
        } else if key > heap.peek().expect("heap of len k").0 {
            heap.pop();
            heap.push(Reverse(key));
        }
    }

    let mut hits: Vec<(usize, f64)> = heap
        .into_iter()
        .map(|Reverse((score, Reverse(index)))| (index, score.0))
        .collect();
    hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
    (hits, visited)
}
