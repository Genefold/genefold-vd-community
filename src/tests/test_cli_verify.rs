//! #35-1: `genefold verify` — protocol invariants (P5 immutability, P6b
//! completeness) as a CLI command instead of hand-rolled shasum pipelines.

// Windows is not supported (POSIX-based system, #59): the cross-process
// artifact lock (genegraph-storage flock) exists only on POSIX, so the
// minting flows (append/remove/compact/ingest/gc) and every test that
// reaches cmd_append/cmd_remove are gated `#[cfg(unix)]` and never run
// on Windows. Gate new lock-reaching tests the same way.

use crate::cli::dispatch::{AppError, DispatchOutcome, dispatch};
use crate::cli::verify::{hash_path, verify_db};
use crate::tests::{init, set_up_with_cmd_build_vanilla, tmp_dir};

#[test]
fn test_hash_path_returns_lowercase_sha256_hex() {
    let tmp = tmp_dir("test_hash_path_returns_lowercase_sha256_hex");
    let artifact = tmp.path().join("artifact.lance");
    std::fs::create_dir(&artifact).expect("artifact directory must be created");
    std::fs::write(artifact.join("payload"), b"hello").expect("payload must be written");

    let digest = hash_path(&artifact).expect("artifact hash must succeed");

    assert_eq!(
        digest,
        "934d04afcd85d6f138c6fbde2d2d8c94d7a68f0c2e193e58025dbe1b7034e65b"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_verify_ok_on_freshly_built_db() {
    let tmp = tmp_dir("test_verify_ok_on_freshly_built_db");
    let (_, db, _data) = set_up_with_cmd_build_vanilla("verify_ok", tmp.path()).await;
    let base = tmp.path().to_string_lossy().to_string();

    let report = verify_db(&base, None).await.expect("fresh DB must verify");
    assert_eq!(report.name_id, db.repository.name_id);
    assert_eq!(
        report.artifacts.len(),
        4,
        "rawinput/adjacency/laplacian/lambdas"
    );
    assert!(
        report.artifacts.iter().all(|a| a.ok),
        "all artifacts must load and match metadata: {:?}",
        report.artifacts
    );
    assert!(report.hashes_stable, "reads must not mutate artifacts (P5)");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_verify_missing_db_is_typed_missing() {
    init();
    let tmp = tmp_dir("test_verify_missing_db_is_typed_missing");
    let empty = tmp.path().join("nothing_here");

    let err = verify_db(empty.to_string_lossy().as_ref(), None)
        .await
        .unwrap_err();
    assert!(
        matches!(err, AppError::MissingDb(_)),
        "missing DB must map to MissingDb (rc 3), got: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_verify_partial_db_is_typed_corrupt() {
    let tmp = tmp_dir("test_verify_partial_db_is_typed_corrupt");
    let (_, _db, _data) = set_up_with_cmd_build_vanilla("verify_partial", tmp.path()).await;

    // P6b emulation: builder crash left metadata + a subset of artifacts.
    // Resolve the actual dataset-prefixed artifact via the storage layout.
    let lambdas = {
        let candidates: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_lambdas.lance"))
            })
            .collect();
        assert_eq!(
            candidates.len(),
            1,
            "exactly one lambdas artifact: {candidates:?}"
        );
        candidates[0].clone()
    };
    let backup = tmp.path().join("lambdas.lance.bak");
    std::fs::rename(&lambdas, &backup).expect("move lambdas aside");

    let base = tmp.path().to_string_lossy().to_string();
    let err = verify_db(&base, None).await.unwrap_err();
    match err {
        AppError::CorruptDb(detail) => {
            assert!(
                detail.contains("lambdas"),
                "corruption detail must name the missing artifact, got: {detail}"
            );
        }
        other => panic!("expected CorruptDb (rc 4), got: {other}"),
    }
}

/// Stamp drift a decode cannot see: a graph artifact whose dataset keeps
/// `num_nodes` (the strict reader accepts it) but lost the `kind` stamp
/// still loads square and clean — only the schema-footer cross-check
/// against the registry entry (genegraph-storage 0.64 #115) can fail it,
/// typed, naming the fact.
#[tokio::test(flavor = "multi_thread")]
async fn test_verify_flags_graph_artifact_with_drifted_schema_stamp() {
    use arrow::array::{Float64Array, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use genegraph_storage::lancefmt::write_dataset;

    let tmp = tmp_dir("test_verify_flags_stamp_drift");
    let (_, _db, _data) = set_up_with_cmd_build_vanilla("stamp_drift", tmp.path()).await;
    let base = tmp.path().to_string_lossy().to_string();

    // Healthy DB verifies: the schema cross-check must not false-positive.
    let report = verify_db(&base, None)
        .await
        .expect("healthy DB must verify");
    assert!(
        report.artifacts.iter().all(|a| a.ok),
        "{:?}",
        report.artifacts
    );

    // Overwrite adjacency with a stamp-drifted graph edge-list: valid
    // columns + num_nodes, but no `kind` stamp.
    let adjacency = {
        let candidates: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_adjacency.lance"))
            })
            .collect();
        assert_eq!(
            candidates.len(),
            1,
            "one adjacency artifact: {candidates:?}"
        );
        candidates[0].clone()
    };
    std::fs::remove_dir_all(&adjacency).expect("adjacency artifact must exist");
    let schema = Schema::new_with_metadata(
        vec![
            Field::new("src", DataType::UInt32, false),
            Field::new("dst", DataType::UInt32, false),
            Field::new("weight", DataType::Float64, false),
        ],
        [("num_nodes".to_string(), "128".to_string())]
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>(),
    );
    let batch = RecordBatch::try_new(
        std::sync::Arc::new(schema),
        vec![
            std::sync::Arc::new(UInt32Array::from(vec![0u32, 1, 2])),
            std::sync::Arc::new(UInt32Array::from(vec![1u32, 2, 0])),
            std::sync::Arc::new(Float64Array::from(vec![0.5, 0.5, 0.5])),
        ],
    )
    .expect("edge-list batch must build");
    write_dataset(&batch, &adjacency).expect("stampless dataset must write");

    // The drifted dataset still loads (square, strict reader accepted) —
    // but verify must fail typed naming the stamped-schema fact.
    let err = verify_db(&base, None).await.unwrap_err();
    match err {
        AppError::CorruptDb(detail) => {
            assert!(
                detail.contains("stamped schema mismatch"),
                "the schema cross-check must name the stamp drift, got: {detail}"
            );
            assert!(
                detail.contains("adjacency"),
                "the failure must name the drifted artifact, got: {detail}"
            );
        }
        other => panic!("expected CorruptDb (rc 4), got: {other}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_dispatch_verify_reports_ok() {
    let tmp = tmp_dir("test_dispatch_verify_reports_ok");
    let (_, _db, _data) = set_up_with_cmd_build_vanilla("verify_dispatch", tmp.path()).await;

    let outcome = dispatch(crate::cli::Command::Verify(crate::cli::VerifyArgs {
        db_dir: tmp.path().to_string_lossy().to_string(),
        dataset: None,
    }))
    .await
    .expect("verify dispatch must succeed");

    let DispatchOutcome::Verify(report) = outcome else {
        panic!("verify dispatch must return Verify outcome");
    };
    assert!(report.hashes_stable);
    assert!(report.artifacts.iter().all(|a| a.ok));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_query_check_validates_without_scoring() {
    let tmp = tmp_dir("test_query_check_validates_without_scoring");
    let (_, _db, data) = set_up_with_cmd_build_vanilla("query_check", tmp.path()).await;

    // A valid DB checks out with rc 0 (Ok), no query vector required.
    dispatch(crate::cli::Command::Query(crate::cli::QueryArgs {
        data_path: tmp.path().to_string_lossy().to_string(),
        query_vec: None,
        query_path: None,
        tau: None,
        dataset: None,
        json: false,
        check: true,
        banded: false,
    }))
    .await
    .expect("--check on a valid DB must succeed without a query vector");

    // A partial DB (lambdas moved aside) fails with the typed corrupt error.
    let lambdas = {
        let candidates: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_lambdas.lance"))
            })
            .collect();
        candidates[0].clone()
    };
    std::fs::rename(&lambdas, tmp.path().join("lambdas.lance.bak")).unwrap();
    let err = dispatch(crate::cli::Command::Query(crate::cli::QueryArgs {
        data_path: tmp.path().to_string_lossy().to_string(),
        query_vec: None,
        query_path: None,
        tau: None,
        dataset: None,
        json: false,
        check: true,
        banded: false,
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(err, AppError::CorruptDb(_)),
        "--check on a partial DB must be CorruptDb (rc 4), got: {err}"
    );

    drop(data);
    drop(_db);
}

// ==================== open_db GC-window retry (#45 WI4) ====================

/// Build a 150x65 DB with the new-test seed (3407) into `out_dir`.
async fn build_into(out_dir: &std::path::Path, name: &str) {
    init();
    let input = out_dir.join(format!("{name}_input.lance"));
    let (_p, data) = crate::tests::test_data::create_lance_input(input.clone()).await;
    let args = crate::cli::BuildArgs {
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
    crate::cli::build::cmd_build(args)
        .await
        .unwrap_or_else(|e| panic!("build of {name} must succeed: {e}"));
    drop(data);
}

#[cfg(unix)]
/// A reader that resolved a generation which GC then retired (concurrent
/// append's keep-2 sweep) must recover: one re-resolve picks the surviving
/// generation and the spawn succeeds — no rc 4, no panic.
#[tokio::test(flavor = "multi_thread")]
async fn test_open_db_retry_recovers_when_resolved_generation_is_retired() {
    use crate::cli::verify::spawn_with_gc_retry;
    use crate::persistence::discovery;

    let tmp = tmp_dir("test_open_db_retry_recovers_when_resolved_generation_is_retired");
    let base = tmp.path();
    build_into(base, "gc_retry").await;
    let logical = {
        let summaries = discovery::list_summaries(base).await;
        assert_eq!(summaries.len(), 1);
        summaries[0].name_id.clone()
    };

    // Append once: the newest resolvable dataset is gen 1.
    use crate::persistence::StorageBackend;
    use smartcore::linalg::basic::arrays::Array2;

    let append_data = crate::tests::test_data::make_gaussian_cliques_multi(10, 0.3, 2, 65, 3407);
    let matrix = smartcore::linalg::basic::matrix::DenseMatrix::<f64>::from_iterator(
        append_data.iter().flatten().copied(),
        append_data.len(),
        65,
        1,
    );
    let append_path = tmp.path().join("gc_retry_append.lance");
    crate::persistence::LanceStorage::save_dense_to_file(&matrix, &append_path)
        .await
        .unwrap();
    crate::cli::append::cmd_append(crate::cli::AppendArgs {
        db: base.to_string_lossy().to_string(),
        data_path: append_path.to_string_lossy().to_string(),
        recompute: false,
        recompute_strategy: None,
        recompute_ratio: 0.1,
        allow_degenerate: false,
        dataset: None,
    })
    .await
    .expect("append fixture must commit");

    // The GC window: a reader resolved gen 1, then GC retired it (metadata
    // and artifacts gone; the legacy gen-0 build set survives).
    let stale = discovery::resolve(base, None).await.unwrap();
    assert_eq!(
        stale.name_id,
        crate::persistence::generations::generation_name(&logical, 1)
    );
    let gen1 = &stale.name_id;
    for key in ["rawinput", "adjacency", "laplacian", "lambdas"] {
        std::fs::remove_dir_all(base.join(format!("{gen1}_{key}.lance")))
            .expect("artifact must exist before retirement");
    }
    std::fs::remove_file(base.join(format!("{gen1}_metadata.json"))).unwrap();

    // One re-resolve lands on the surviving gen 0 and the spawn succeeds.
    let db = spawn_with_gc_retry(stale, &base.to_string_lossy(), None)
        .await
        .expect("retry must recover from the GC window");
    assert_eq!(db.repository.generation, 0);
    assert_eq!(db.repository.nrows, 150);
}

/// A failed spawn whose re-resolve picks the same dataset is genuinely
/// corrupt: the original typed failure surfaces as CorruptDb (rc 4).
#[tokio::test(flavor = "multi_thread")]
async fn test_open_db_retry_surfaces_corrupt_when_resolve_picks_same_dataset() {
    use crate::cli::verify::spawn_with_gc_retry;
    use crate::persistence::discovery;

    let tmp = tmp_dir("test_open_db_retry_surfaces_corrupt_when_resolve_picks_same_dataset");
    let base = tmp.path();
    build_into(base, "still_broken").await;

    // P6b emulation: lambdas moved aside, metadata intact — resolve keeps
    // picking the same broken dataset.
    let stale = discovery::resolve(base, None).await.unwrap();
    let lambdas = base.join(format!("{}_lambdas.lance", stale.name_id));
    std::fs::rename(&lambdas, base.join("lambdas.lance.bak")).unwrap();

    let err = spawn_with_gc_retry(stale, &base.to_string_lossy(), None)
        .await
        .unwrap_err();
    match err {
        AppError::CorruptDb(detail) => {
            assert!(
                detail.contains("lambdas"),
                "typed detail must name the missing artifact, got: {detail}"
            );
        }
        other => panic!("expected CorruptDb (rc 4), got: {other}"),
    }
}
