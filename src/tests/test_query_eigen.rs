use crate::tests::{
    cosine_similarity, set_up_with_cmd_build_dim_reduction, set_up_with_cmd_build_vanilla, tmp_dir,
};

use log::{debug, info, trace};

use crate::persistence::StorageError;
use arrowspace::core::ArrowSpace;
use smartcore::linalg::basic::arrays::{Array, Array2};

#[tokio::test(flavor = "multi_thread")]
async fn test_query_eigen_with_lance_tempdir_returns_top_hit() {
    let tmp = tmp_dir("test_query_eigen_with_lance_tempdir_returns_top_hit");
    let (_, db, original_data) =
        set_up_with_cmd_build_vanilla("query_eigen_with_lance", tmp.path()).await;
    let metadata = crate::persistence::load_metadata_json(&*db.storage)
        .await
        .unwrap();

    let aspace = ArrowSpace::from_config(metadata.aspace_config.clone().unwrap().to_map());
    assert!(
        aspace.nitems == original_data.shape().0 && aspace.nfeatures == original_data.shape().1,
        "aspace shape should be set"
    );

    // Query
    let q: Vec<f64> = original_data.get_row(5).iterator(0).copied().collect();
    let results = db
        .query_eigen(q.clone(), 0.9)
        .await
        .expect("query_eigen should succeed");

    // At least one result.
    assert!(!results.is_empty());

    trace!("{:?}", q);
    trace!("{:?}", results);

    // query must be in top-10
    assert!(results.iter().any(|(_, v)| *v == q));
    // first result must be query
    assert!(results[0].1 == q);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_query_eigen_alpha_sensitivity() {
    let tmp = tmp_dir("test_query_eigen_alpha_sensitivity");
    let (_, db, original_data) =
        set_up_with_cmd_build_vanilla("query_eigen_alpha_test", tmp.path()).await;
    let metadata = crate::persistence::load_metadata_json(&*db.storage)
        .await
        .unwrap();

    let aspace = ArrowSpace::from_config(metadata.aspace_config.clone().unwrap().to_map());
    assert!(
        aspace.nitems == original_data.shape().0 && aspace.nfeatures == original_data.shape().1,
        "aspace shape should be set"
    );

    // Query with a data point
    let query_idx = 5;
    let q: Vec<f64> = original_data
        .get_row(query_idx)
        .iterator(0)
        .copied()
        .collect();

    // Test different alpha values - can be easily modified
    let alphas = vec![0.22, 0.42, 0.62, 0.82, 0.92];
    let mut all_results = Vec::new();

    // Run query for each alpha
    for &alpha in &alphas {
        info!("Testing query_eigen with alpha={}", alpha);

        let results = db
            .query_eigen(q.clone(), alpha)
            .await
            .unwrap_or_else(|e| panic!("query_eigen should succeed with alpha={alpha}: {e}"));

        assert!(
            !results.is_empty(),
            "Results should not be empty for alpha={}",
            alpha
        );
        assert!(results.len() <= 10, "Should return at most k=10 results");

        // Query vector must be in results (exact match)
        assert!(
            results.iter().any(|(_, v)| *v == q),
            "Query vector should be in top-10 for alpha={}",
            alpha
        );

        // Query should be first result (best match is itself)
        assert_eq!(
            results[0].1, q,
            "Query vector should be top result for alpha={}",
            alpha
        );

        info!("Alpha {}: returned {} results", alpha, results.len());
        all_results.push((alpha, results));
    }

    // Summary statistics
    info!("Comparing results across {} alpha values:", alphas.len());
    for (alpha, results) in &all_results {
        info!("  α={:.2}: {} results", alpha, results.len());
    }

    // All should have query as top result
    for (alpha, results) in &all_results {
        assert_eq!(
            results[0].1, q,
            "Query should be top result for alpha={:.2}",
            alpha
        );
    }

    // Calculate overlap between adjacent alpha pairs
    info!("Result set overlaps between adjacent alphas (excluding query):");
    for i in 0..all_results.len() - 1 {
        let (alpha_curr, results_curr) = &all_results[i];
        let (alpha_next, results_next) = &all_results[i + 1];

        let overlap = results_curr[1..]
            .iter()
            .filter(|v| results_next[1..].contains(v))
            .count();

        let overlap_ratio = if results_curr.len() > 1 {
            overlap as f64 / (results_curr.len() - 1) as f64
        } else {
            0.0
        };

        info!(
            "  α={:.2} ∩ α={:.2}: {}/{} ({:.1}% overlap)",
            alpha_curr,
            alpha_next,
            overlap,
            results_curr.len() - 1,
            overlap_ratio * 100.0
        );

        // Adjacent alphas should have reasonable overlap
        let min_overlap_ratio = 0.3; // At least 30% overlap expected for adjacent values
        assert!(
            overlap_ratio >= min_overlap_ratio,
            "Adjacent alphas {:.2} and {:.2} should have at least {:.0}% overlap, got {:.1}%",
            alpha_curr,
            alpha_next,
            min_overlap_ratio * 100.0,
            overlap_ratio * 100.0
        );
    }

    // Test ranking stability: positions of shared results between adjacent alphas
    info!("Analyzing ranking stability between adjacent alphas:");
    for i in 0..all_results.len() - 1 {
        let (alpha_curr, results_curr) = &all_results[i];
        let (alpha_next, results_next) = &all_results[i + 1];

        let mut total_rank_diff = 0;
        let mut shared_count = 0;

        for (rank_curr, result_curr) in results_curr.iter().enumerate().skip(1) {
            if let Some(rank_next) = results_next.iter().position(|v| v == result_curr) {
                let rank_diff = (rank_curr as i32 - rank_next as i32).abs();
                total_rank_diff += rank_diff;
                shared_count += 1;

                if rank_diff > 3 {
                    debug!(
                        "  Large rank shift: result at rank {} (α={:.2}) → rank {} (α={:.2}), diff={}",
                        rank_curr, alpha_curr, rank_next, alpha_next, rank_diff
                    );
                }
            }
        }

        if shared_count > 0 {
            let avg_rank_diff = total_rank_diff as f64 / shared_count as f64;
            info!(
                "  α={:.2} → α={:.2}: avg rank shift={:.2} over {} shared results",
                alpha_curr, alpha_next, avg_rank_diff, shared_count
            );

            // Average rank change should be moderate for adjacent alphas
            assert!(
                avg_rank_diff <= 3.0,
                "Average rank shift too large between α={:.2} and α={:.2}: {:.2}",
                alpha_curr,
                alpha_next,
                avg_rank_diff
            );
        }
    }

    // Validate cosine similarity trend (higher alpha → higher cosine preference)
    info!("Cosine similarity of second-best results:");
    for (alpha, results) in &all_results {
        if results.len() > 1 {
            let cos_sim = cosine_similarity(&q, &results[1].1);
            info!("  α={:.2}: second result cos_sim={:.4}", alpha, cos_sim);
        }
    }

    // Verify all results have correct dimensions
    for (alpha, results) in &all_results {
        for (i, result) in results.iter().enumerate() {
            assert_eq!(
                result.1.len(),
                aspace.nfeatures,
                "Result {} for alpha={:.2} has wrong dimension",
                i,
                alpha
            );
        }
    }

    // Cross-compare overlaps for all pairs (not just adjacent)
    if all_results.len() > 2 {
        info!("Cross-comparison of all alpha pairs:");
        for i in 0..all_results.len() {
            for j in (i + 2)..all_results.len() {
                let (alpha_i, results_i) = &all_results[i];
                let (alpha_j, results_j) = &all_results[j];

                let overlap = results_i[1..]
                    .iter()
                    .filter(|v| results_j[1..].contains(v))
                    .count();

                let overlap_ratio = if results_i.len() > 1 {
                    overlap as f64 / (results_i.len() - 1) as f64
                } else {
                    0.0
                };

                debug!(
                    "  α={:.2} ∩ α={:.2}: {:.1}% overlap",
                    alpha_i,
                    alpha_j,
                    overlap_ratio * 100.0
                );
            }
        }
    }

    info!(
        "Alpha sensitivity test complete: tested {} alpha values with consistent results",
        alphas.len()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_query_eigen_with_lance_high_dim_unreduced() {
    // #33-A pins dims reduction off: the 180-dim fixture builds unreduced and
    // queries still self-hit. Previously named ..._dim_reduction (the build
    // then ran with JL projection; the pin removed that path).
    let (_tmp, _lance_path, db, original_data) =
        set_up_with_cmd_build_dim_reduction("query_eigen_high_dim").await;
    // Query close to v2 = [1, 1]
    let q: Vec<f64> = original_data.get_row(5).iterator(0).copied().collect();
    let results = db
        .query_eigen(q.clone(), 0.9)
        .await
        .expect("query_eigen should succeed");

    // At least one result.
    assert!(!results.is_empty());

    trace!("{:?}", q);
    trace!("{:?}", results);

    // query must be in top-10
    assert!(results.iter().any(|(_, v)| *v == q));
    // first result must be query
    assert!(results[0].1 == q);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_query_eigen_with_lance_tempdir_dim_mismatch_errors() {
    // Build a small Lance-backed index in a tempdir using the CLI-compatible helper.
    let tmp = tmp_dir("test_query_eigen_with_lance_tempdir_dim_mismatch_errors");
    let (_lance_path, db, _original_data) =
        set_up_with_cmd_build_vanilla("tempdir_dim_mismatch", tmp.path()).await;

    // Wrong dimension query: dataset is 65-D, use 3-D query so ArrowSpace rejects it.
    let q = vec![1.0, 0.0, 1.0];

    let err = db.query_eigen(q, 0.9).await.unwrap_err();
    assert!(
        matches!(err, StorageError::QueryError(_)),
        "expected QueryError, got: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_query_eigen_on_spawned_db_returns_top_hit() {
    // The CLI `query` path spawns a DB from disk (empty ArrowSpace, data lazy).
    // query_eigen must load rawinput before searching. Regression: get_item
    // read an empty matrix and panicked.
    use crate::api::GeneFoldDB;

    let tmp = tmp_dir("test_query_eigen_on_spawned_db_returns_top_hit");
    let (_, db, original_data) =
        set_up_with_cmd_build_vanilla("spawned_query_eigen", tmp.path()).await;
    drop(db);

    let spawned = GeneFoldDB::<crate::persistence::LanceStorage>::spawn(
        tmp.path().to_string_lossy().to_string(),
    )
    .await
    .unwrap();

    let q: Vec<f64> = original_data.get_row(5).iterator(0).copied().collect();
    let results = spawned
        .query_eigen(q.clone(), 0.9)
        .await
        .expect("query_eigen on spawned db should not panic");

    assert!(!results.is_empty());
    assert!(
        results.iter().any(|(_, v)| *v == q),
        "query vector should be among results"
    );
    assert!(results[0].1 == q, "query vector should be top result");
}
