//! Tombstones (soft delete, `remove`): flagged row indices disappear from
//! query results while unflagged rows keep their relative order and scores.
//! Rows stay in the immutable artifacts — the filter is a query-path concern.

use crate::tests::{init, set_up_with_cmd_build_vanilla, tmp_dir};
use smartcore::linalg::basic::arrays::Array2;

/// A tombstoned row must never surface in query results: the previous
/// runner-up becomes the top hit, and every returned index is unflagged.
#[tokio::test(flavor = "multi_thread")]
async fn test_query_skips_tombstoned_rows() {
    init();
    let tmp = tmp_dir("test_query_skips_tombstoned_rows");
    let (_input, mut db, _data) = set_up_with_cmd_build_vanilla("tomb_q", tmp.path()).await;

    let q: Vec<f64> = db.arrowspace.data.get_row(0).iterator(0).copied().collect();
    let baseline = db.query_eigen_scored(q.clone(), 0.9).await.unwrap();
    assert_eq!(baseline[0].0, 0, "self-hit first on a clean index");
    assert!(
        baseline.len() >= 2,
        "baseline must return at least two results: {baseline:?}"
    );
    let runner_up = baseline[1].0;

    // Flag row 0 removed (soft delete; artifacts untouched).
    db.repository.removed = vec![0];
    let results = db.query_eigen_scored(q, 0.9).await.unwrap();
    assert!(!results.is_empty(), "unflagged rows must remain answerable");
    assert!(
        !results.iter().any(|(idx, _)| *idx == 0),
        "tombstoned row must not appear in results: {results:?}"
    );
    assert_eq!(
        results[0].0, runner_up,
        "previous runner-up must become the top hit: {results:?}"
    );
}

/// Tombstoning every row in the lambda window yields an empty result set
/// (the CLI maps it to NoResults, rc 5) rather than surfacing flagged rows.
#[tokio::test(flavor = "multi_thread")]
async fn test_query_all_tombstoned_returns_empty() {
    init();
    let tmp = tmp_dir("test_query_all_tombstoned_returns_empty");
    let (_input, mut db, _data) = set_up_with_cmd_build_vanilla("tomb_all", tmp.path()).await;

    let q: Vec<f64> = db.arrowspace.data.get_row(0).iterator(0).copied().collect();
    let baseline = db.query_eigen_scored(q.clone(), 0.9).await.unwrap();
    assert!(!baseline.is_empty(), "baseline must answer");

    db.repository.removed = (0..db.repository.nrows).collect();
    let results = db.query_eigen_scored(q, 0.9).await.unwrap();
    assert!(
        results.is_empty(),
        "every row tombstoned must return no results: {results:?}"
    );
}
