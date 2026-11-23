//! Phase C of #57: the Laplacian is loaded once per instance.
//!
//! `prepare_laplacian` re-read the edge-list artifact from lance and
//! rebuilt CSR on every query. Artifact sets are immutable per
//! generation, so the first load is cached for the life of the instance.

use std::sync::Arc;

use smartcore::linalg::basic::arrays::Array2;

use crate::tests::{set_up_with_cmd_build_vanilla, tmp_dir};

#[tokio::test(flavor = "multi_thread")]
async fn test_prepare_laplacian_served_from_cache_after_first_load() {
    let tmp = tmp_dir("test_laplacian_cache");
    let (_lance, db, data) = set_up_with_cmd_build_vanilla("lap_cache", tmp.path()).await;

    let gl1 = db.prepare_laplacian().await.expect("first load");
    let nnz1 = gl1.matrix.nnz();
    assert!(nnz1 > 0, "fixture graph must be non-degenerate");

    // Destroy the on-disk artifact: a per-query reader would now fail;
    // a cached instance must keep serving the same matrix.
    let laplace_dir = std::fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.to_string_lossy().ends_with("_laplacian.lance"))
        .expect("fixture laplacian artifact exists");
    std::fs::remove_dir_all(&laplace_dir).unwrap();

    let gl2 = db
        .prepare_laplacian()
        .await
        .expect("cached Laplacian must survive artifact removal");
    assert_eq!(gl2.matrix.nnz(), nnz1);
    assert_eq!(gl2.nnodes, gl1.nnodes);

    // The query path rides the cache: still a bit-identical self-hit.
    let q: Vec<f64> = data.get_row(0).iterator(0).copied().collect();
    let results = db
        .query_eigen_scored(q.clone(), 0.62)
        .await
        .expect("query must work from the cached Laplacian");
    assert_eq!(results.first().map(|hit| hit.0), Some(0));

    let banded = db
        .query_eigen_scored_banded(q.clone(), 0.62)
        .await
        .expect("banded query must work from the cached Laplacian");
    assert_eq!(banded, results);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_prepare_laplacian_cache_hit_returns_the_same_allocation() {
    // #58 review: a cache hit must not deep-clone the CSR (indptr +
    // indices + data) — the lance read is gone from the hot path, so the
    // memcpy must go too.
    let tmp = tmp_dir("test_laplacian_cache_no_clone");
    let (_lance, db, _data) = set_up_with_cmd_build_vanilla("lap_cache_arc", tmp.path()).await;

    let gl1 = db.prepare_laplacian().await.expect("first load");
    let gl2 = db.prepare_laplacian().await.expect("cache hit");
    assert!(
        Arc::ptr_eq(&gl1, &gl2),
        "a cache hit must share the allocation, not deep-clone the CSR"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_prepare_laplacian_concurrent_first_loads_share_one_instance() {
    // Racing first queries must not double-build the matrix: every caller
    // converges on the one allocation the cell initialises.
    let tmp = tmp_dir("test_laplacian_cache_race");
    let (_lance, db, _data) = set_up_with_cmd_build_vanilla("lap_cache_race", tmp.path()).await;
    let db = Arc::new(db);

    let mut tasks = Vec::new();
    for _ in 0..8 {
        let db = db.clone();
        tasks.push(tokio::spawn(async move {
            db.prepare_laplacian().await.expect("load")
        }));
    }
    let mut ptrs = std::collections::HashSet::new();
    for task in tasks {
        ptrs.insert(Arc::as_ptr(&task.await.expect("load task panicked")));
    }
    assert_eq!(
        ptrs.len(),
        1,
        "concurrent first loads must converge on one allocation"
    );
}
