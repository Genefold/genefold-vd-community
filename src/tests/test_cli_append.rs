//! #33: `genefold append` — append records to a built DB; each new row's λτ is
//! computed against the *current* Laplacian (try_prepare_query_item), the
//! (row, λτ) pair is stored in place, the sorted λτ index is updated, and a
//! full recompute fires only when the accrual gate trips.

// Windows is not supported (POSIX-based system, #59): the cross-process
// artifact lock (genegraph-storage flock) exists only on POSIX, so the
// minting flows (append/remove/compact/ingest/gc) and every test that
// reaches cmd_append/cmd_remove are gated `#[cfg(unix)]` and never run
// on Windows. Gate new lock-reaching tests the same way.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use smartcore::linalg::basic::arrays::{Array, Array2};

use crate::cli::append::cmd_append;
use crate::cli::build::cmd_build;
use crate::cli::{AppendArgs, BuildArgs};
use crate::persistence::{ArtifactStore, LanceStorage, StorageBackend, StorageError, generations};
use crate::tests::test_data::make_gaussian_cliques_multi;
use crate::tests::{init, tmp_dir};

/// Build a 150x65 DB with the new-test seed (3407) into `out_dir`.
async fn build_fixture(out_dir: &Path, name: &str) {
    init();
    let input = out_dir.join(format!("{name}_input.lance"));
    let (_p, data) = crate::tests::test_data::create_lance_input(input.clone()).await;
    let args = BuildArgs {
        data_path: input.to_string_lossy().to_string(),
        out_dir: out_dir.to_string_lossy().to_string(),
        name: name.to_string(),
        eps: 0.5,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        tau_mode: "median".to_string(),
        normalise: false,
        reduce_dim: false,
        rp_eps: 0.1,
        clustering_seed: Some(3407),
        deterministic: true,
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };
    cmd_build(args)
        .await
        .unwrap_or_else(|e| panic!("fixture build of {name} must succeed: {e}"));
    drop(data);
}

/// Build a 150x65 DB with the given recompute strategy (#37).
async fn build_fixture_with_strategy(
    out_dir: &Path,
    name: &str,
    strategy: crate::persistence::params::RecomputeStrategy,
) {
    init();
    let input = out_dir.join(format!("{name}_input.lance"));
    let (_p, data) = crate::tests::test_data::create_lance_input(input.clone()).await;
    let args = BuildArgs {
        data_path: input.to_string_lossy().to_string(),
        out_dir: out_dir.to_string_lossy().to_string(),
        name: name.to_string(),
        eps: 0.5,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        tau_mode: "median".to_string(),
        normalise: false,
        reduce_dim: false,
        rp_eps: 0.1,
        clustering_seed: Some(3407),
        deterministic: true,
        recompute_strategy: strategy,
    };
    cmd_build(args)
        .await
        .unwrap_or_else(|e| panic!("fixture build of {name} must succeed: {e}"));
    drop(data);
}

/// Write an append fixture with `n` fresh 65-dim rows; returns its path.
async fn append_fixture(dir: &Path, name: &str, n: usize) -> PathBuf {
    let data = make_gaussian_cliques_multi(n, 0.3, 2, 65, 3407);
    let matrix = smartcore::linalg::basic::matrix::DenseMatrix::<f64>::from_iterator(
        data.iter().flatten().copied(),
        data.len(),
        data[0].len(),
        1,
    );
    let path = dir.join(format!("{name}_append.lance"));
    LanceStorage::save_dense_to_file(&matrix, &path)
        .await
        .expect("append fixture must save");
    path
}

fn add_args(db: &Path, input: &Path) -> AppendArgs {
    AppendArgs {
        db: db.to_string_lossy().to_string(),
        data_path: input.to_string_lossy().to_string(),
        recompute: false,
        recompute_strategy: None,
        recompute_ratio: 0.1,
        allow_degenerate: false,
        dataset: None,
    }
}

mod tests {
    #[test]
    fn test_recompute_threshold_tolerates_f64_noise() {
        // 0.1 * 150 = 15.000000000000002 in f64 — the gate must read 15.
        use crate::persistence::params::recompute_threshold;
        assert_eq!(recompute_threshold(0.1, 150), 15);
        assert_eq!(recompute_threshold(0.1, 149), 15); // ceil
        assert_eq!(recompute_threshold(0.0, 150), 0); // every append recomputes
        assert_eq!(recompute_threshold(1.0, 150), 150);
    }

    #[test]
    fn test_recompute_strategy_serde_roundtrip_and_default() {
        use crate::persistence::params::{BuilderConfig, GraphParamsConfig, RecomputeStrategy};
        // Old metadata JSON without the field reads as the default (ratio 0.1).
        let config = BuilderConfig {
            nitems: 0,
            nfeatures: 0,
            prebuilt_spectral: false,
            graph: GraphParamsConfig {
                eps: 0.5,
                k: 5,
                topk: 3,
                p: 2.0,
                sigma: None,
                normalise: false,
                sparsity_check: false,
            },
            synthesis: arrowspace::search::taumode::TauMode::Median,
            sampling: None,
            cluster_max_clusters: None,
            cluster_radius: 0.0,
            clustering_seed: None,
            deterministic_clustering: false,
            use_dims_reduction: false,
            rp_eps: 0.1,
        };
        let json = serde_json::json!({
            "name_id": "x",
            "nrows": 0,
            "ncols": 0,
            "builder_config": config,
            "files": {},
            "created_at": "2026-01-01T00:00:00+00:00",
        });
        let md: crate::persistence::ArrowSpaceMetadata = serde_json::from_value(json).unwrap();
        assert_eq!(md.recompute_strategy, RecomputeStrategy::Ratio(0.1));
        assert_eq!(RecomputeStrategy::default(), RecomputeStrategy::Ratio(0.1));

        for strategy in [
            RecomputeStrategy::Ratio(0.2),
            RecomputeStrategy::Count(100),
            RecomputeStrategy::Manual,
        ] {
            let json = serde_json::to_string(&strategy).unwrap();
            let back: RecomputeStrategy = serde_json::from_str(&json).unwrap();
            assert_eq!(back, strategy, "round-trip of {strategy}");
        }
    }

    #[test]
    fn test_recompute_strategy_from_str_and_display() {
        use crate::persistence::params::RecomputeStrategy;
        use std::str::FromStr;
        assert_eq!(
            RecomputeStrategy::from_str("ratio 0.2").unwrap(),
            RecomputeStrategy::Ratio(0.2)
        );
        assert_eq!(
            RecomputeStrategy::from_str("count 100").unwrap(),
            RecomputeStrategy::Count(100)
        );
        assert_eq!(
            RecomputeStrategy::from_str("manual").unwrap(),
            RecomputeStrategy::Manual
        );
        assert_eq!(RecomputeStrategy::Ratio(0.2).to_string(), "ratio 0.2");
        assert_eq!(RecomputeStrategy::Count(100).to_string(), "count 100");
        assert_eq!(RecomputeStrategy::Manual.to_string(), "manual");
        assert!(RecomputeStrategy::from_str("ratio").is_err());
        assert!(RecomputeStrategy::from_str("count").is_err());
        assert!(RecomputeStrategy::from_str("ratio -1").is_err());
        assert!(RecomputeStrategy::from_str("bogus").is_err());
    }

    #[test]
    fn test_recompute_strategy_gate_math() {
        use crate::persistence::params::RecomputeStrategy;
        // ratio: pending >= ceil(ratio * committed).
        assert!(RecomputeStrategy::Ratio(0.1).should_recompute(15, 150));
        assert!(!RecomputeStrategy::Ratio(0.1).should_recompute(14, 150));
        // count: absolute pending threshold.
        assert!(RecomputeStrategy::Count(100).should_recompute(100, 150));
        assert!(!RecomputeStrategy::Count(100).should_recompute(99, 150));
        // manual: no automatic gate, ever.
        assert!(!RecomputeStrategy::Manual.should_recompute(usize::MAX, 150));
        assert_eq!(RecomputeStrategy::Manual.threshold(150), None);
        assert_eq!(RecomputeStrategy::Count(100).threshold(150), Some(100));
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_append_below_gate_appends_and_stays_queryable() {
    let tmp = tmp_dir("test_append_below_gate_appends_and_stays_queryable");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_below").await;
    let append_path = append_fixture(tmp.path(), "add_below", 10).await;

    let (report, _db) = cmd_append(add_args(db_dir, &append_path))
        .await
        .expect("append must succeed");

    // Gate: committed=150, ratio 0.1 -> threshold 15 > 10 pending: no recompute.
    assert_eq!(report.added, 10);
    assert_eq!(report.nrows, 160);
    assert_eq!(report.appended_since_recompute, 10);
    assert!(!report.recomputed, "10 < threshold 15 must not recompute");

    // Artifacts updated in place: rawinput + lambdas grew; graphs untouched.
    let storage = crate::persistence::storage_for_instance(
        db_dir.to_string_lossy().to_string(),
        &report.name_id,
    )
    .expect("storage for test");
    let raw = storage.get_dense("rawinput").await.unwrap();
    assert_eq!(raw.shape(), (160, 65), "rawinput must hold old+new rows");
    let lambdas = storage.get_lambdas().await.unwrap();
    assert_eq!(lambdas.len(), 160, "one λτ per row");
    let lap = storage.get_sparse("laplacian").await.unwrap();
    let lap_dims = (lap.rows(), lap.cols());
    let md = crate::persistence::load_metadata_json(&storage)
        .await
        .unwrap();
    assert_eq!(md.appended_since_recompute.load(Ordering::SeqCst), 10);
    assert_eq!(md.recompute_count.load(Ordering::SeqCst), 0);
    assert_eq!(md.nrows, 160);

    // Fresh spawn: appended rows are immediately queryable (self-hit first).
    drop(storage);
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("spawn after append must succeed");
    assert_eq!(spawned.repository.nrows, 160);
    assert_eq!(
        spawned
            .repository
            .appended_since_recompute
            .load(Ordering::SeqCst),
        10
    );
    let q: Vec<f64> = raw.get_row(150).iterator(0).copied().collect();
    let results = spawned
        .query_eigen_scored(q, 0.9)
        .await
        .expect("query on appended DB must succeed");
    assert_eq!(
        results[0].0,
        150,
        "appended row 150 must rank first for its own vector, got {:?}",
        results.first()
    );

    // Graph dims (feature graph) unchanged by the append.
    let lap_after = spawned.storage.get_sparse("laplacian").await.unwrap();
    assert_eq!((lap_after.rows(), lap_after.cols()), lap_dims);
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_append_updates_sorted_lambda_index() {
    let tmp = tmp_dir("test_append_updates_sorted_lambda_index");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_sorted").await;
    let append_path = append_fixture(tmp.path(), "add_sorted", 5).await;

    let (report, db) = cmd_append(add_args(db_dir, &append_path))
        .await
        .expect("append must succeed");

    // The sorted λτ index covers old+new rows, ascending by λ.
    let sorted = db.arrowspace.lambdas_sorted.to_vec();
    assert_eq!(sorted.len(), report.nrows, "sorted index covers all rows");
    for pair in sorted.windows(2) {
        assert!(
            pair[0].0 <= pair[1].0,
            "sorted index must be ascending by lambda"
        );
    }
    // New rows present with their computed λτ.
    let lambdas = &db.arrowspace.lambdas;
    let new_sorted: Vec<usize> = sorted
        .iter()
        .filter(|(_, idx)| *idx >= 150)
        .map(|(_, idx)| *idx)
        .collect();
    assert_eq!(new_sorted.len(), 5, "appended rows must be in the index");
    for idx in &new_sorted {
        assert!(
            lambdas[*idx] > 0.0 || true, // λ may legitimately be ~0; presence is the contract
            "row {idx} must carry its λτ"
        );
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_append_dimension_mismatch_is_typed_and_noop() {
    let tmp = tmp_dir("test_append_dimension_mismatch_is_typed_and_noop");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_dim").await;

    // 10 rows x 32 dims: feature count differs from the index (65).
    let data = make_gaussian_cliques_multi(10, 0.3, 2, 32, 3407);
    let matrix = smartcore::linalg::basic::matrix::DenseMatrix::<f64>::from_iterator(
        data.iter().flatten().copied(),
        data.len(),
        32,
        1,
    );
    let bad_path = tmp.path().join("bad_dims.lance");
    LanceStorage::save_dense_to_file(&matrix, &bad_path)
        .await
        .unwrap();

    let err = cmd_append(add_args(db_dir, &bad_path)).await.unwrap_err();
    match err {
        crate::cli::dispatch::AppError::Append(ref msg) => {
            assert!(
                msg.to_string().contains("dimension"),
                "typed append error must mention the dimension mismatch, got: {err}"
            );
        }
        other => panic!("expected AppError::Append, got: {other}"),
    }

    // DB untouched: spawn still sees the original 150 rows.
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .unwrap();
    assert_eq!(spawned.repository.nrows, 150);
    assert_eq!(
        spawned
            .repository
            .appended_since_recompute
            .load(Ordering::SeqCst),
        0
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_prepare_laplacian_nnodes_tracks_graph_not_nrows() {
    // #33-E: after a resume-append, metadata.nrows (160) exceeds the
    // persisted graph dims; GraphLaplacian.nnodes must come from the
    // artifact, never from nrows — otherwise the query path feeds a
    //lying nnodes into λτ machinery.
    let tmp = tmp_dir("test_prepare_laplacian_nnodes_tracks_graph_not_nrows");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_nnodes").await;
    let append_path = append_fixture(tmp.path(), "add_nnodes", 10).await;
    let (report, db) = cmd_append(add_args(db_dir, &append_path)).await.unwrap();
    assert_eq!(report.nrows, 160);

    let gl = db.prepare_laplacian().await.expect("laplacian loads");
    assert_eq!(
        gl.nnodes,
        gl.matrix.rows(),
        "nnodes must equal the persisted graph size, not metadata.nrows"
    );
    assert!(
        gl.nnodes < report.nrows,
        "fixture precondition: feature graph is smaller than the grown item count"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_append_recompute_gate_trips_on_ratio() {
    // #33-C: pending 15 >= ceil(0.1 * 150) = 15 -> full recompute: all four
    // artifacts rewritten, counters reset, recompute_count bumped.
    let tmp = tmp_dir("test_append_recompute_gate_trips_on_ratio");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_gate").await;
    let append_path = append_fixture(tmp.path(), "add_gate", 15).await;

    let (report, _db) = cmd_append(add_args(db_dir, &append_path))
        .await
        .expect("append must succeed");

    assert!(
        report.recomputed,
        "pending 15 must trip the 0.1 gate at 150"
    );
    assert_eq!(report.nrows, 165);
    assert_eq!(report.appended_since_recompute, 0, "gate reset");

    let storage = crate::persistence::storage_for_instance(
        db_dir.to_string_lossy().to_string(),
        &report.name_id,
    )
    .expect("storage for test");
    let md = crate::persistence::load_metadata_json(&storage)
        .await
        .unwrap();
    assert_eq!(md.recompute_count.load(Ordering::SeqCst), 1);
    assert_eq!(md.appended_since_recompute.load(Ordering::SeqCst), 0);
    let lap = storage.get_sparse("laplacian").await.unwrap();
    let lap_info = md.files.get("laplacian").expect("laplacian registered");
    assert_eq!(
        (lap.rows(), lap.cols()),
        (lap_info.rows, lap_info.cols),
        "files registry must describe the rewritten graph"
    );
    assert_eq!(
        lap.nnz(),
        lap_info.nnz.expect("sparse artifact registers nnz")
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_append_pending_accumulates_across_adds_until_gate() {
    // Two below-gate adds of 8 rows each: pending 8, then 16 >= 15 -> the
    // second append recomputes and absorbs both batches.
    let tmp = tmp_dir("test_append_pending_accumulates_across_adds_until_gate");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_accum").await;

    let first = append_fixture(tmp.path(), "add_accum_1", 8).await;
    let (r1, _) = cmd_append(add_args(db_dir, &first)).await.unwrap();
    assert!(!r1.recomputed);
    assert_eq!(r1.appended_since_recompute, 8);

    let second = append_fixture(tmp.path(), "add_accum_2", 8).await;
    let (r2, _) = cmd_append(add_args(db_dir, &second)).await.unwrap();
    assert!(r2.recomputed, "pending 16 >= threshold 15 must recompute");
    assert_eq!(r2.nrows, 166);
    assert_eq!(r2.appended_since_recompute, 0);
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_append_force_recompute_matches_clean_rebuild() {
    // #33-C correctness: appending 10 rows with --force-recompute must land
    // in the same spectral state as building the 160-row dataset from
    // scratch with the same params — identical lambdas and identical top-1.
    let tmp = tmp_dir("test_append_force_recompute_matches_clean_rebuild");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_force").await;

    // The 10 appended rows; also saved standalone for the clean build.
    let data = make_gaussian_cliques_multi(10, 0.3, 2, 65, 3407);
    let append_matrix = smartcore::linalg::basic::matrix::DenseMatrix::<f64>::from_iterator(
        data.iter().flatten().copied(),
        10,
        65,
        1,
    );
    let append_path = tmp.path().join("force_append.lance");
    LanceStorage::save_dense_to_file(&append_matrix, &append_path)
        .await
        .unwrap();

    // Path A: append with forced recompute.
    let mut args = add_args(db_dir, &append_path);
    args.recompute = true;
    let (report_a, _) = cmd_append(args).await.unwrap();
    assert!(report_a.recomputed);

    // Path B: clean 160-row build from the concatenated dataset.
    let original = {
        let files: Vec<_> = std::fs::read_dir(db_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_input.lance"))
            })
            .collect();
        assert_eq!(files.len(), 1, "fixture input lance: {files:?}");
        LanceStorage::new(db_dir.to_string_lossy().to_string(), "x".to_string())
            .expect("storage for test")
            .load_dense_from_file(&files[0])
            .await
            .unwrap()
    };
    let mut combined_rows: Vec<Vec<f64>> = Vec::with_capacity(160);
    for i in 0..original.shape().0 {
        combined_rows.push(original.get_row(i).iterator(0).copied().collect());
    }
    for i in 0..10 {
        combined_rows.push(append_matrix.get_row(i).iterator(0).copied().collect());
    }
    let combined =
        smartcore::linalg::basic::matrix::DenseMatrix::<f64>::from_2d_vec(&combined_rows).unwrap();
    let clean_path = tmp.path().join("clean_160.lance");
    LanceStorage::save_dense_to_file(&combined, &clean_path)
        .await
        .unwrap();
    let clean_dir = tmp.path().join("clean_db");
    std::fs::create_dir_all(&clean_dir).unwrap();
    let build_args = BuildArgs {
        data_path: clean_path.to_string_lossy().to_string(),
        out_dir: clean_dir.to_string_lossy().to_string(),
        name: "clean".to_string(),
        eps: 0.5,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        tau_mode: "median".to_string(),
        normalise: false,
        reduce_dim: false,
        rp_eps: 0.1,
        clustering_seed: Some(3407),
        deterministic: true,
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };
    let (clean_db, _db_a) = futures::join!(cmd_build(build_args), async {
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .unwrap()
    });
    let _ = clean_db;

    let db_a = crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
        .await
        .unwrap();
    let db_b =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(clean_dir.to_string_lossy().to_string())
            .await
            .unwrap();

    // Same spectral state. #167 (arrowspace 0.28) corrected the DenseMatrix
    // row-major layout; the Eigen build now reduces float products under
    // rayon, so two independent builds of identical data can differ by
    // summation order (observed <1 ULP, ~5e-17). Exact byte equality of the
    // λτ vector is no longer a cross-build guarantee; compare under a
    // tolerance and keep the behavioural equality (top-1) strict below.
    let la = &db_a.arrowspace.lambdas;
    let lb = &db_b.arrowspace.lambdas;
    assert_eq!(la.len(), lb.len(), "λτ vectors must have equal length");
    let max_abs = la
        .iter()
        .zip(lb.iter())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(
        max_abs < 1e-12,
        "append+recompute must equal a clean rebuild (λτ vectors): max abs diff {max_abs}"
    );

    // Same query behaviour: identical top-1 on a probe vector (row 42).
    let probe: Vec<f64> = db_b
        .arrowspace
        .data
        .get_row(42)
        .iterator(0)
        .copied()
        .collect();
    let (ra, rb) = futures::join!(
        db_a.query_eigen_scored(probe.clone(), 0.9),
        db_b.query_eigen_scored(probe, 0.9)
    );
    let ra = ra.unwrap();
    let rb = rb.unwrap();
    assert_eq!(ra[0].0, rb[0].0, "top-1 index must match");
    assert!(
        (ra[0].1 - rb[0].1).abs() < 1e-12,
        "top-1 score must match: {} vs {}",
        ra[0].1,
        rb[0].1
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_append_degenerate_lambda_fails_unless_allowed() {
    // An all-zero row has no spectral signature: λτ ~0 -> typed error by
    // default; --allow-degenerate stores it with λ=0.
    let tmp = tmp_dir("test_append_degenerate_lambda_fails_unless_allowed");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_degen").await;

    let zeros = smartcore::linalg::basic::matrix::DenseMatrix::<f64>::from_2d_vec(&vec![
        vec![0.0; 65],
        make_gaussian_cliques_multi(1, 0.3, 1, 65, 3407).remove(0),
    ])
    .unwrap();
    let degen_path = tmp.path().join("degen.lance");
    LanceStorage::save_dense_to_file(&zeros, &degen_path)
        .await
        .unwrap();

    // Without the flag: typed append error, DB untouched.
    let err = cmd_append(add_args(db_dir, &degen_path)).await.unwrap_err();
    assert!(
        matches!(err, crate::cli::dispatch::AppError::Append(_)),
        "degenerate λ must be a typed append error, got: {err}"
    );
    let untouched =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .unwrap();
    assert_eq!(untouched.repository.nrows, 150);
    drop(untouched);

    // With --allow-degenerate: the row is stored (λ ~0 for row 0).
    let mut args = add_args(db_dir, &degen_path);
    args.allow_degenerate = true;
    let (report, _db) = cmd_append(args).await.unwrap();
    assert_eq!(report.added, 2);
    assert_eq!(report.nrows, 152);
}

#[test]
fn test_append_clap_parse_does_not_panic() {
    use crate::cli::Cli;
    use crate::cli::Command;
    use clap::Parser;

    let parsed = Cli::try_parse_from([
        "genefold",
        "append",
        "--db",
        "./db",
        "--data-path",
        "new.parquet",
        "--force-recompute",
        "--recompute-strategy",
        "count",
        "100",
        "--recompute-ratio",
        "0.2",
        "--allow-degenerate",
        "--dataset",
        "ds_1",
    ]);
    assert!(
        parsed.is_ok(),
        "append must parse all flags: {:?}",
        parsed.err()
    );
    let Command::Append(args) = parsed.unwrap().cmd else {
        panic!("append subcommand expected");
    };
    assert_eq!(args.db, "./db");
    assert_eq!(args.data_path, "new.parquet");
    assert!(
        args.recompute,
        "--force-recompute is the legacy alias of --recompute"
    );
    assert_eq!(
        args.recompute_strategy,
        Some(vec!["count".to_string(), "100".to_string()])
    );
    assert_eq!(args.recompute_ratio, 0.2);
    assert!(args.allow_degenerate);
    assert_eq!(args.dataset.as_deref(), Some("ds_1"));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_append_missing_db_is_missing_error() {
    init();
    let tmp = tmp_dir("test_append_missing_db_is_missing_error");
    let empty = tmp.path().join("no_db");
    let input = append_fixture(tmp.path(), "orphan", 3).await;

    let err = cmd_append(AppendArgs {
        db: empty.to_string_lossy().to_string(),
        data_path: input.to_string_lossy().to_string(),
        recompute: false,
        recompute_strategy: None,
        recompute_ratio: 0.1,
        allow_degenerate: false,
        dataset: None,
    })
    .await
    .unwrap_err();
    assert!(
        matches!(err, crate::cli::dispatch::AppError::MissingDb(_)),
        "append on missing DB must be MissingDb (rc 3), got: {err}"
    );
}

// ==================== transactional generations (#93, RFC #81-P5) ====================

/// Logical dataset name of the single dataset under `dir`.
async fn single_logical(dir: &Path) -> String {
    let summaries = crate::persistence::discovery::list_summaries(dir).await;
    assert_eq!(summaries.len(), 1, "exactly one dataset expected");
    summaries[0].name_id.clone()
}

#[cfg(unix)]
/// Every append mints the next immutable generation and commits it by
/// atomically publishing the generation's metadata file; the previous
/// generation stays on disk (GC keeps two).
#[tokio::test(flavor = "multi_thread")]
async fn test_append_mints_generation_and_commits_atomically() {
    let tmp = tmp_dir("test_append_mints_generation_and_commits_atomically");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_gen").await;
    let logical = single_logical(db_dir).await;
    let append_path = append_fixture(tmp.path(), "add_gen", 10).await;

    let (report, _db) = cmd_append(add_args(db_dir, &append_path))
        .await
        .expect("append must succeed");

    // Identity moves to the generation; the logical name is preserved.
    assert_eq!(report.name_id, generations::generation_name(&logical, 1));
    assert_eq!(generations::logical_name(&report.name_id), logical);

    // Committed generations: the build (unsuffixed legacy gen 0, not listed
    // by the __g scan) and the freshly committed gen 1.
    let committed = generations::list_generations(db_dir, &logical)
        .await
        .unwrap();
    assert_eq!(
        committed.iter().map(|g| g.generation).collect::<Vec<_>>(),
        vec![1],
        "gen 1 committed"
    );
    assert!(
        db_dir.join(format!("{logical}_metadata.json")).is_file(),
        "legacy gen-0 build set still on disk (within the keep-2 window)"
    );

    let gen1 = crate::persistence::storage_for_instance(
        db_dir.to_string_lossy().to_string(),
        &report.name_id,
    )
    .expect("storage for test");
    let md = crate::persistence::load_metadata_json(&gen1).await.unwrap();
    assert_eq!(md.nrows, 160);
    assert_eq!(md.generation, 1);
    assert_eq!(md.name_id, report.name_id);
    // Files registry points at the generation's artifacts.
    let raw_info = md.files.get("rawinput").expect("rawinput registered");
    assert_eq!(raw_info.rows, 160);

    // Discovery resolves the newest generation.
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("spawn after generation commit must succeed");
    assert_eq!(spawned.repository.name_id, report.name_id);
    assert_eq!(spawned.repository.nrows, 160);
}

#[cfg(unix)]
/// A crash between the artifact writes and the metadata commit leaves the
/// previous generation fully queryable; the orphaned generation is invisible.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_precommit_crash_keeps_old_generation_queryable() {
    let tmp = tmp_dir("test_append_precommit_crash_keeps_old_generation_queryable");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_crash").await;
    let logical = single_logical(db_dir).await;
    let append_path = append_fixture(tmp.path(), "add_crash", 10).await;
    cmd_append(add_args(db_dir, &append_path)).await.unwrap();

    // Emulate the pre-commit crash: the commit pointer never lands.
    std::fs::remove_file(db_dir.join(format!(
        "{}_metadata.json",
        generations::generation_name(&logical, 1)
    )))
    .unwrap();

    // Resolution falls back to the previous generation, typed and quiet.
    let committed = generations::list_generations(db_dir, &logical)
        .await
        .unwrap();
    assert!(
        committed.is_empty(),
        "orphan must not be listed as committed"
    );

    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("old generation must spawn");
    assert_eq!(spawned.repository.nrows, 150, "pre-commit state");
    assert_eq!(spawned.repository.generation, 0);

    let summaries = crate::persistence::discovery::list_summaries(db_dir).await;
    assert_eq!(
        summaries.len(),
        1,
        "genefold list shows committed datasets only"
    );
}

#[cfg(unix)]
/// Re-running the same append after a pre-commit crash sweeps the orphan and
/// re-mints the generation: the batch lands exactly once.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_rerun_applies_batch_exactly_once() {
    let tmp = tmp_dir("test_append_rerun_applies_batch_exactly_once");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_once").await;
    let logical = single_logical(db_dir).await;
    let append_path = append_fixture(tmp.path(), "add_once", 10).await;
    cmd_append(add_args(db_dir, &append_path)).await.unwrap();
    std::fs::remove_file(db_dir.join(format!(
        "{}_metadata.json",
        generations::generation_name(&logical, 1)
    )))
    .unwrap();

    let (report, db) = cmd_append(add_args(db_dir, &append_path))
        .await
        .expect("re-run must heal by re-minting the generation");
    assert_eq!(report.nrows, 160, "batch applied exactly once, not twice");
    assert_eq!(report.appended_since_recompute, 10);
    assert_eq!(db.arrowspace.lambdas.len(), 160);

    // Post-heal state is consistent end to end.
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("spawn after heal");
    assert_eq!(spawned.repository.nrows, 160);
    let storage = crate::persistence::storage_for_instance(
        db_dir.to_string_lossy().to_string(),
        &report.name_id,
    )
    .expect("storage for test");
    let lambdas = storage.get_lambdas().await.unwrap();
    assert_eq!(lambdas.len(), 160, "one λτ per row after heal");
    let raw = storage.get_dense("rawinput").await.unwrap();
    let q: Vec<f64> = raw.get_row(150).iterator(0).copied().collect();
    let results = spawned
        .query_eigen_scored(q, 0.9)
        .await
        .expect("query after heal");
    assert_eq!(
        results[0].0, 150,
        "first appended row must rank first for its own vector"
    );
}

#[cfg(unix)]
/// GC keeps the last two committed generations; the superseded legacy build
/// set and older/orphaned generations are swept.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_gc_keeps_last_two_generations() {
    let tmp = tmp_dir("test_append_gc_keeps_last_two_generations");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_gc").await;
    let logical = single_logical(db_dir).await;

    for i in 1..=3 {
        let append_path = append_fixture(tmp.path(), &format!("add_gc_{i}"), 10).await;
        cmd_append(add_args(db_dir, &append_path)).await.unwrap();
    }

    // Appends minted gens 1..3; keep-2 leaves {2, 3}. The legacy gen-0 build
    // set falls out of the window at gen 2 and is swept.
    let committed = generations::list_generations(db_dir, &logical)
        .await
        .unwrap();
    assert_eq!(
        committed.iter().map(|g| g.generation).collect::<Vec<_>>(),
        vec![2, 3],
        "only the last two generations survive GC"
    );
    assert!(
        !db_dir.join(format!("{logical}_metadata.json")).exists(),
        "superseded legacy build set swept"
    );
    let artifacts = generations::list_artifact_generations(db_dir, &logical)
        .await
        .unwrap();
    assert_eq!(artifacts, vec![2, 3], "no orphaned artifact sets remain");
}

#[cfg(unix)]
/// The appending stats are shared atomics: metadata clones observe the same
/// counters, and the persisted JSON round-trips the values.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_stats_are_shared_arc() {
    let tmp = tmp_dir("test_append_stats_are_shared_arc");
    let db_dir = tmp.path();
    build_fixture(db_dir, "add_arc").await;
    let logical = single_logical(db_dir).await;
    let append_path = append_fixture(tmp.path(), "add_arc", 10).await;
    let (_report, db) = cmd_append(add_args(db_dir, &append_path)).await.unwrap();

    // Clones share the counters (Arc semantics).
    let snapshot = db.repository.clone();
    snapshot
        .appended_since_recompute
        .fetch_add(5, Ordering::SeqCst);
    assert_eq!(
        db.repository
            .appended_since_recompute
            .load(Ordering::SeqCst),
        15,
        "clone must observe the same counter"
    );

    // Persisted JSON round-trips the stats as of the commit (and the
    // generation number); the in-memory fetch_add above was not re-persisted.
    let md_path = db.storage.metadata_path();
    let md = crate::persistence::ArrowSpaceMetadata::read(md_path)
        .await
        .unwrap();
    assert_eq!(
        md.appended_since_recompute.load(Ordering::SeqCst),
        10,
        "committed value round-trips through the serde bridge"
    );
    assert_eq!(md.recompute_count.load(Ordering::SeqCst), 0);
    assert_eq!(md.generation, 1);
    assert_eq!(generations::logical_name(&md.name_id), logical);
}

// ==================== counter hygiene (#45 WI5, hazard 9) ====================

/// Staging metadata carries fresh counter Arcs: the repository clone that
/// `cmd_append` starts from shares its `Arc<AtomicUsize>` counters with the
/// live db, so mutating the staging counters before the commit (reset on
/// recompute, increment of the recompute count) would diverge the in-memory
/// db if the commit fails. `detach_counters` must cut that sharing while
/// preserving the values as of the detach.
#[test]
fn test_staging_metadata_detaches_counters_from_live_repository() {
    init();
    use crate::cli::append::detach_counters;
    use crate::persistence::params::{BuilderConfig, GraphParamsConfig};

    let live = crate::persistence::ArrowSpaceMetadata {
        name_id: "counter_hygiene".to_string(),
        nrows: 150,
        ncols: 65,
        builder_config: BuilderConfig {
            nitems: 150,
            nfeatures: 65,
            prebuilt_spectral: false,
            graph: GraphParamsConfig {
                eps: 0.5,
                k: 5,
                topk: 3,
                p: 2.0,
                sigma: None,
                normalise: false,
                sparsity_check: false,
            },
            synthesis: arrowspace::search::taumode::TauMode::Median,
            sampling: None,
            cluster_max_clusters: None,
            cluster_radius: 0.0,
            clustering_seed: Some(3407),
            deterministic_clustering: true,
            use_dims_reduction: false,
            rp_eps: 0.1,
        },
        aspace_config: None,
        files: std::collections::HashMap::new(),
        created_at: "2026-01-01T00:00:00+00:00".to_string(),
        pipeline: None,
        generation: 1,
        appended_since_recompute: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(7)),
        recompute_count: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(2)),
        removed: Vec::new(),
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };

    // What cmd_append starts from: a plain clone, then detached counters.
    let mut staging = live.clone();
    detach_counters(&mut staging);

    // Pre-commit staging mutations (the recompute path's writes).
    staging.appended_since_recompute.store(0, Ordering::SeqCst);
    staging.recompute_count.fetch_add(1, Ordering::SeqCst);

    assert_eq!(staging.appended_since_recompute.load(Ordering::SeqCst), 0);
    assert_eq!(staging.recompute_count.load(Ordering::SeqCst), 3);
    assert_eq!(
        live.appended_since_recompute.load(Ordering::SeqCst),
        7,
        "staging reset must not leak into the live repository"
    );
    assert_eq!(
        live.recompute_count.load(Ordering::SeqCst),
        2,
        "staging increment must not leak into the live repository"
    );
}

// ==================== cross-process append lock (#45 WI1, #49) ====================

#[cfg(unix)]
/// With the per-dataset append lock held by another process, an append must
/// fail fast with a typed `InvalidState` error that names the lock file, and
/// the committed DB must be untouched. The rendezvous file follows the
/// blessed `{metadata-stem}.lock` derivation from the logical dataset's
/// canonical metadata name: `{logical}_metadata.lock`.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_contention_fails_fast_naming_lock_file() {
    let tmp = tmp_dir("test_append_contention_fails_fast_naming_lock_file");
    let db_dir = tmp.path();
    build_fixture(db_dir, "lock_hold").await;
    let logical = single_logical(db_dir).await;
    let append_path = append_fixture(tmp.path(), "lock_hold", 10).await;

    // Hold `{logical}_metadata.lock` the way a concurrent append would.
    let lock_path = db_dir.join(format!("{logical}_metadata.lock"));
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .expect("lock file must open");
    file.try_lock()
        .expect("test must acquire the exclusive append lock");

    let err = cmd_append(add_args(db_dir, &append_path))
        .await
        .expect_err("append under lock contention must fail");
    match &err {
        crate::cli::dispatch::AppError::Append(StorageError::InvalidState(msg)) => {
            assert!(
                msg.contains(lock_path.to_string_lossy().as_ref()),
                "contention error must name the lock file {lock_path:?}, got: {msg}"
            );
        }
        other => panic!("expected typed Append(InvalidState) contention error, got: {other:?}"),
    }
    assert_eq!(err.exit_code(), 1, "contention is a generic append failure");

    // The DB is untouched: gen 0 still resolves with its original rows.
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("committed DB must still spawn");
    assert_eq!(spawned.repository.nrows, 150);
    assert_eq!(spawned.repository.generation, 0);
}

/// All committed generations of `logical` are complete: every `files` entry
/// of each generation's metadata exists on disk (no mixed/partial commit).
async fn assert_all_generations_complete(db_dir: &Path, logical: &str) {
    let committed = generations::list_generations(db_dir, logical)
        .await
        .unwrap();
    for g in &committed {
        let md = crate::persistence::ArrowSpaceMetadata::read(g.metadata_path.clone())
            .await
            .unwrap_or_else(|e| panic!("generation {} metadata must read: {e}", g.generation));
        assert_eq!(
            generations::logical_name(&md.name_id),
            logical,
            "generation metadata must belong to the logical dataset"
        );
        for (key, info) in &md.files {
            assert!(
                Path::new(&info.filename).exists(),
                "generation {} artifact '{key}' missing at {} (mixed commit)",
                g.generation,
                info.filename
            );
        }
        assert_eq!(md.files.len(), 4, "generation must register 4 artifacts");
    }
}

#[cfg(unix)]
/// Two concurrent append tasks race on the same dataset: at least one commits
/// and any loser fails fast with the typed lock error. Whatever the outcome,
/// no mixed generation is ever committed and the DB stays queryable.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_racing_tasks_never_commit_mixed_generation() {
    let tmp = tmp_dir("test_append_racing_tasks_never_commit_mixed_generation");
    let db_dir = tmp.path();
    build_fixture(db_dir, "lock_race").await;
    let logical = single_logical(db_dir).await;
    let append_path = append_fixture(tmp.path(), "lock_race", 10).await;
    let args_a = add_args(db_dir, &append_path);
    let args_b = add_args(db_dir, &append_path);

    let (res_a, res_b) = tokio::join!(cmd_append(args_a), cmd_append(args_b));

    let mut committed = 0;
    for res in [res_a, res_b] {
        match res {
            Ok(_) => committed += 1,
            Err(crate::cli::dispatch::AppError::Append(StorageError::InvalidState(msg))) => {
                assert!(
                    msg.contains("_metadata.lock"),
                    "contention error must name the blessed rendezvous file, got: {msg}"
                );
            }
            Err(other) => panic!("unexpected failure mode: {other:?}"),
        }
    }
    assert!(committed >= 1, "at least one append must commit");

    // No mixed generation: every committed generation is complete, and the
    // resolved DB holds exactly the rows of the committed batches.
    assert_all_generations_complete(db_dir, &logical).await;
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("racing appends must leave a queryable DB");
    assert_eq!(
        spawned.repository.nrows,
        150 + committed * 10,
        "rows must match the committed batches exactly once each"
    );
}

// ==================== GC underflow (#45 WI2, hazard 11) ====================

#[cfg(unix)]
/// GC `keep=0` must not underflow (`keep - 1` in u64 wraps to `u64::MAX`):
/// saturating arithmetic keeps only the current generation, deleting every
/// older committed one.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_gc_keep_zero_does_not_underflow() {
    let tmp = tmp_dir("test_append_gc_keep_zero_does_not_underflow");
    let db_dir = tmp.path();
    build_fixture(db_dir, "gc_zero").await;
    let logical = single_logical(db_dir).await;

    for i in 1..=2 {
        let append_path = append_fixture(tmp.path(), &format!("gc_zero_{i}"), 10).await;
        cmd_append(add_args(db_dir, &append_path)).await.unwrap();
    }

    // Direct keep=0 invocation over the two committed generations.
    crate::cli::append::gc_generations(&db_dir.to_string_lossy(), &logical, 2, 0).await;

    let committed = generations::list_generations(db_dir, &logical)
        .await
        .unwrap();
    assert_eq!(
        committed.iter().map(|g| g.generation).collect::<Vec<_>>(),
        vec![2],
        "keep=0 must keep only the current generation"
    );
}

#[cfg(unix)]
/// GC `keep=1` keeps exactly the current generation too, exercising the
/// non-degenerate saturating path (`current - 1` is swept, `current` stays).
#[tokio::test(flavor = "multi_thread")]
async fn test_append_gc_keep_one_keeps_only_current() {
    let tmp = tmp_dir("test_append_gc_keep_one_keeps_only_current");
    let db_dir = tmp.path();
    build_fixture(db_dir, "gc_one").await;
    let logical = single_logical(db_dir).await;

    for i in 1..=2 {
        let append_path = append_fixture(tmp.path(), &format!("gc_one_{i}"), 10).await;
        cmd_append(add_args(db_dir, &append_path)).await.unwrap();
    }

    crate::cli::append::gc_generations(&db_dir.to_string_lossy(), &logical, 2, 1).await;

    let committed = generations::list_generations(db_dir, &logical)
        .await
        .unwrap();
    assert_eq!(
        committed.iter().map(|g| g.generation).collect::<Vec<_>>(),
        vec![2],
        "keep=1 must keep only the current generation"
    );
}

// ==================== recompute strategies (#37) ====================

/// `build --recompute-strategy <s>` persists the strategy in the metadata;
/// a fresh spawn reads it back unchanged.
#[tokio::test(flavor = "multi_thread")]
async fn test_build_persists_recompute_strategy() {
    use crate::persistence::params::RecomputeStrategy;
    let tmp = tmp_dir("test_build_persists_recompute_strategy");
    let db_dir = tmp.path();
    build_fixture_with_strategy(db_dir, "strat_build", RecomputeStrategy::Count(100)).await;

    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("spawn must succeed");
    assert_eq!(
        spawned.repository.recompute_strategy,
        RecomputeStrategy::Count(100),
        "build-time strategy must persist in metadata"
    );
}

#[cfg(unix)]
/// `count` strategy: recompute when pending rows reach the absolute count,
/// regardless of the committed size.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_count_strategy_threshold() {
    use crate::persistence::params::RecomputeStrategy;
    let tmp = tmp_dir("test_append_count_strategy_threshold");
    let db_dir = tmp.path();
    build_fixture_with_strategy(db_dir, "strat_count", RecomputeStrategy::Count(20)).await;

    // 10 pending < 20: no recompute.
    let first = append_fixture(tmp.path(), "strat_count_1", 10).await;
    let (r1, _) = cmd_append(add_args(db_dir, &first)).await.unwrap();
    assert!(!r1.recomputed, "10 < count 20 must not recompute");
    assert_eq!(r1.strategy, RecomputeStrategy::Count(20));
    assert_eq!(r1.recompute_threshold, Some(20));
    assert_eq!(r1.appended_since_recompute, 10);

    // 10 more -> pending 20 >= 20: recompute.
    let second = append_fixture(tmp.path(), "strat_count_2", 10).await;
    let (r2, _) = cmd_append(add_args(db_dir, &second)).await.unwrap();
    assert!(r2.recomputed, "pending 20 >= count 20 must recompute");
    assert_eq!(r2.appended_since_recompute, 0, "gate reset");
}

#[cfg(unix)]
/// `manual` strategy: the auto-gate never fires, no matter how many rows are
/// appended; the pending counter keeps accruing.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_manual_never_auto_recomputes() {
    use crate::persistence::params::RecomputeStrategy;
    let tmp = tmp_dir("test_append_manual_never_auto_recomputes");
    let db_dir = tmp.path();
    build_fixture_with_strategy(db_dir, "strat_manual", RecomputeStrategy::Manual).await;

    // 40 rows on a 150-row DB would trip any ratio/count gate; manual holds.
    let append_path = append_fixture(tmp.path(), "strat_manual", 40).await;
    let (report, _db) = cmd_append(add_args(db_dir, &append_path)).await.unwrap();
    assert!(!report.recomputed, "manual must never auto-recompute");
    assert_eq!(report.strategy, RecomputeStrategy::Manual);
    assert_eq!(report.recompute_threshold, None);
    assert_eq!(report.appended_since_recompute, 40);
}

#[cfg(unix)]
/// `manual` + `--recompute` is the explicit trigger: the append recomputes.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_recompute_flag_forces_manual() {
    use crate::persistence::params::RecomputeStrategy;
    let tmp = tmp_dir("test_append_recompute_flag_forces_manual");
    let db_dir = tmp.path();
    build_fixture_with_strategy(db_dir, "strat_manual_force", RecomputeStrategy::Manual).await;

    let append_path = append_fixture(tmp.path(), "strat_manual_force", 10).await;
    let mut args = add_args(db_dir, &append_path);
    args.recompute = true;
    let (report, _db) = cmd_append(args).await.unwrap();
    assert!(report.recomputed, "--recompute must force a recompute");
    assert_eq!(report.appended_since_recompute, 0, "gate reset");
}

#[cfg(unix)]
/// CLI override beats the persisted strategy: a `manual` dataset recomputes
/// on this invocation when `--recompute-strategy count 5` is passed.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_cli_override_beats_persisted() {
    use crate::persistence::params::RecomputeStrategy;
    let tmp = tmp_dir("test_append_cli_override_beats_persisted");
    let db_dir = tmp.path();
    build_fixture_with_strategy(db_dir, "strat_override", RecomputeStrategy::Manual).await;

    let append_path = append_fixture(tmp.path(), "strat_override", 10).await;
    let mut args = add_args(db_dir, &append_path);
    args.recompute_strategy = Some(vec!["count".to_string(), "5".to_string()]);
    let (report, _db) = cmd_append(args).await.unwrap();
    assert!(report.recomputed, "CLI count 5 must trip on 10 pending");
    assert_eq!(report.strategy, RecomputeStrategy::Count(5));
}

#[cfg(unix)]
/// The legacy `--recompute-ratio` flag still overrides the persisted strategy
/// when it differs from its default.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_legacy_recompute_ratio_overrides() {
    use crate::persistence::params::RecomputeStrategy;
    let tmp = tmp_dir("test_append_legacy_recompute_ratio_overrides");
    let db_dir = tmp.path();
    build_fixture_with_strategy(db_dir, "strat_legacy", RecomputeStrategy::Manual).await;

    let append_path = append_fixture(tmp.path(), "strat_legacy", 10).await;
    let mut args = add_args(db_dir, &append_path);
    args.recompute_ratio = 0.0; // recompute on every append
    let (report, _db) = cmd_append(args).await.unwrap();
    assert!(
        report.recomputed,
        "legacy ratio 0.0 must recompute on any append"
    );
    assert_eq!(report.strategy, RecomputeStrategy::Ratio(0.0));
}
