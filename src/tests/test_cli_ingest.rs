//! #52: `genefold ingest` — bulk-store records from a file (bootstrap-or-append).
//!
//! `ingest --vectors <file> --db <dir>` auto-selects the verb: an empty
//! directory bootstraps the canonical build; an existing dataset appends
//! through the transactional generation protocol. `--create-only` /
//! `--append-only` guard against surprise mode selection.

// Windows is not supported (POSIX-based system, #59): the cross-process
// artifact lock (genegraph-storage flock) exists only on POSIX, so the
// minting flows (append/remove/compact/ingest/gc) and every test that
// reaches cmd_append/cmd_remove are gated `#[cfg(unix)]` and never run
// on Windows. Gate new lock-reaching tests the same way.

use std::path::{Path, PathBuf};

use smartcore::linalg::basic::arrays::{Array, Array2};

use crate::cli::ingest::{IngestMode, cmd_ingest};
use crate::cli::remove::cmd_remove;
use crate::cli::{IngestArgs, RemoveArgs};
use crate::persistence::{ArtifactStore, LanceStorage, StorageBackend, StorageError};
use crate::tests::test_data::make_gaussian_cliques_multi;
use crate::tests::{init, tmp_dir};

/// Build a 150x65 DB with the new-test seed (3407) into `out_dir`.
async fn build_fixture(out_dir: &Path, name: &str) {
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
        .unwrap_or_else(|e| panic!("fixture build of {name} must succeed: {e}"));
    drop(data);
}

/// Write an ingest fixture with `n` fresh 65-dim rows; returns its path.
async fn ingest_fixture(dir: &Path, name: &str, n: usize) -> PathBuf {
    let data = make_gaussian_cliques_multi(n, 0.3, 2, 65, 3407);
    let matrix = smartcore::linalg::basic::matrix::DenseMatrix::<f64>::from_iterator(
        data.iter().flatten().copied(),
        data.len(),
        data[0].len(),
        1,
    );
    let path = dir.join(format!("{name}_ingest.lance"));
    LanceStorage::save_dense_to_file(&matrix, &path)
        .await
        .expect("ingest fixture must save");
    path
}

/// Write a 0-row parquet (FSL[65] schema, no rows) — the empty-file fixture.
fn empty_fixture(dir: &Path, name: &str) -> PathBuf {
    use arrow::array::{FixedSizeListArray, Float64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let value_field = Field::new("item", DataType::Float64, false);
    let list_field = Field::new(
        "vector",
        DataType::FixedSizeList(Arc::new(value_field.clone()), 65),
        false,
    );
    let schema = Schema::new(vec![list_field]);
    let values = Float64Array::from(Vec::<f64>::new());
    let list = FixedSizeListArray::new(Arc::new(value_field), 65, Arc::new(values), None);
    let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(list)]).unwrap();
    let path = dir.join(format!("{name}_empty.parquet"));
    let file = std::fs::File::create(&path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    path
}

fn ingest_args(db: &Path, vectors: &Path, name: &str) -> IngestArgs {
    IngestArgs {
        vectors: vectors.to_string_lossy().to_string(),
        db: db.to_string_lossy().to_string(),
        name: name.to_string(),
        recompute: false,
        recompute_strategy: None,
        recompute_ratio: 0.1,
        allow_degenerate: false,
        dataset: None,
        create_only: false,
        append_only: false,
        eps: 0.5,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        normalise: false,
        tau_mode: "median".to_string(),
        clustering_seed: Some(3407),
        deterministic: true,
    }
}

/// Logical dataset name of the single dataset under `dir`.
async fn single_logical(dir: &Path) -> String {
    let summaries = crate::persistence::discovery::list_summaries(dir).await;
    assert_eq!(summaries.len(), 1, "exactly one dataset expected");
    summaries[0].name_id.clone()
}

/// Ingest into an empty directory bootstraps the canonical build; a fresh
/// spawn answers a P1 self-hit on a row.
#[tokio::test(flavor = "multi_thread")]
async fn test_ingest_bootstraps_empty_dir_and_self_hits() {
    let tmp = tmp_dir("test_ingest_bootstraps_empty_dir_and_self_hits");
    let db_dir = tmp.path().join("db");
    std::fs::create_dir_all(&db_dir).unwrap();
    let input = ingest_fixture(tmp.path(), "boot", 150).await;

    let (report, _db) = cmd_ingest(ingest_args(&db_dir, &input, "ingest_boot"))
        .await
        .expect("ingest into an empty dir must bootstrap");

    assert!(matches!(report.mode, IngestMode::Bootstrapped));
    assert_eq!(report.nrows, 150);
    assert_eq!(report.added, 150);
    assert_eq!(report.generation, 0);
    assert!(report.recomputed, "a bootstrap build is a full recompute");

    // P1 self-hit on a row.
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("spawn after bootstrap");
    assert_eq!(spawned.repository.nrows, 150);
    let raw = spawned.storage.get_dense("rawinput").await.unwrap();
    let q: Vec<f64> = raw.get_row(0).iterator(0).copied().collect();
    let results = spawned
        .query_eigen_scored(q, 0.9)
        .await
        .expect("query on bootstrapped DB must succeed");
    assert_eq!(results[0].0, 0, "row 0 must self-hit");
}

#[cfg(unix)]
/// Ingest into an existing DB appends a generation; the appended rows are
/// queryable immediately and tombstones are carried forward.
#[tokio::test(flavor = "multi_thread")]
async fn test_ingest_appends_generation_and_carries_tombstones() {
    let tmp = tmp_dir("test_ingest_appends_generation_and_carries_tombstones");
    let db_dir = tmp.path();
    build_fixture(db_dir, "ingest_append").await;

    // Tombstone rows 3 and 7 (soft delete) -> generation 1.
    let (remove_report, _) = cmd_remove(RemoveArgs {
        db: db_dir.to_string_lossy().to_string(),
        rows: Some("3,7".to_string()),
        compact: false,
        dataset: None,
    })
    .await
    .expect("remove must succeed");
    assert!(remove_report.minted);
    assert_eq!(remove_report.generation, 1);

    let input = ingest_fixture(tmp.path(), "ingest_append", 10).await;
    let (report, _db) = cmd_ingest(ingest_args(db_dir, &input, "ingest_append"))
        .await
        .expect("ingest into an existing DB must append");

    assert!(matches!(report.mode, IngestMode::Appended));
    assert_eq!(report.added, 10);
    assert_eq!(report.nrows, 160);
    assert_eq!(report.generation, 2, "append mints the next generation");

    // Appended rows queryable immediately (fresh spawn); tombstones carried.
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("spawn after ingest-append");
    assert_eq!(spawned.repository.nrows, 160);
    assert_eq!(
        spawned.repository.removed,
        vec![3, 7],
        "tombstones must be carried forward by the ingest append"
    );
    let raw = spawned.storage.get_dense("rawinput").await.unwrap();
    let q: Vec<f64> = raw.get_row(150).iterator(0).copied().collect();
    let results = spawned
        .query_eigen_scored(q, 0.9)
        .await
        .expect("query on appended DB must succeed");
    assert_eq!(results[0].0, 150, "first appended row must self-hit");

    // Tombstoned row 3 stays filtered after the ingest.
    let q3: Vec<f64> = raw.get_row(3).iterator(0).copied().collect();
    let results = spawned
        .query_eigen_scored(q3, 0.9)
        .await
        .expect("query on tombstoned row must succeed");
    assert!(
        !results.iter().any(|(idx, _)| *idx == 3),
        "tombstoned row 3 must stay absent from the top-k, got {:?}",
        results
    );
}

#[cfg(unix)]
/// After `remove --compact` (#50), ingest lands at the live count: appended
/// rows occupy [live, live+m) and self-hit at their new indices.
#[tokio::test(flavor = "multi_thread")]
async fn test_ingest_after_compact_lands_at_live_count() {
    let tmp = tmp_dir("test_ingest_after_compact_lands_at_live_count");
    let db_dir = tmp.path();
    build_fixture(db_dir, "ingest_compact").await;

    // Compact rows 3 and 7: 148 live rows, renumbered.
    let (report, _) = cmd_remove(RemoveArgs {
        db: db_dir.to_string_lossy().to_string(),
        rows: Some("3,7".to_string()),
        compact: true,
        dataset: None,
    })
    .await
    .expect("compact must succeed");
    assert!(report.compacted);
    assert_eq!(report.nrows, 148);

    let input = ingest_fixture(tmp.path(), "ingest_compact", 10).await;
    let (report, _db) = cmd_ingest(ingest_args(db_dir, &input, "ingest_compact"))
        .await
        .expect("ingest after compaction must append");
    assert!(matches!(report.mode, IngestMode::Appended));
    assert_eq!(report.nrows, 158);
    assert_eq!(report.added, 10);

    // Appended rows land at [148, 158): the first appended row self-hits at 148.
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("spawn after ingest");
    let raw = spawned.storage.get_dense("rawinput").await.unwrap();
    assert_eq!(raw.shape(), (158, 65));
    let q: Vec<f64> = raw.get_row(148).iterator(0).copied().collect();
    let results = spawned
        .query_eigen_scored(q, 0.9)
        .await
        .expect("query must succeed");
    assert_eq!(
        results[0].0, 148,
        "appended row must self-hit at the live count"
    );
}

/// An empty file is a typed ingest error (rc 1) on both the append and the
/// bootstrap path; nothing is minted.
#[tokio::test(flavor = "multi_thread")]
async fn test_ingest_empty_file_is_typed_error() {
    let tmp = tmp_dir("test_ingest_empty_file_is_typed_error");
    let db_dir = tmp.path();
    build_fixture(db_dir, "ingest_empty").await;
    let empty = empty_fixture(tmp.path(), "ingest_empty");

    // Append path: existing DB, empty file.
    let err = cmd_ingest(ingest_args(db_dir, &empty, "ingest_empty"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, crate::cli::dispatch::AppError::Ingest(_)),
        "empty file must be a typed ingest error, got: {err}"
    );
    assert_eq!(err.exit_code(), 1);
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .unwrap();
    assert_eq!(spawned.repository.nrows, 150, "append path must be a no-op");

    // Bootstrap path: empty dir, empty file.
    let empty_db = tmp.path().join("empty_db");
    std::fs::create_dir_all(&empty_db).unwrap();
    let err = cmd_ingest(ingest_args(&empty_db, &empty, "ingest_empty"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, crate::cli::dispatch::AppError::Ingest(_)),
        "empty file must fail the bootstrap path too, got: {err}"
    );
    assert_eq!(err.exit_code(), 1);
    assert!(
        std::fs::read_dir(&empty_db).unwrap().next().is_none(),
        "bootstrap path must mint nothing"
    );
}

#[cfg(unix)]
/// A feature-count mismatch against the existing DB is a typed ingest error
/// and a no-op (the append dimension check, reused wholesale).
#[tokio::test(flavor = "multi_thread")]
async fn test_ingest_dimension_mismatch_is_typed_and_noop() {
    let tmp = tmp_dir("test_ingest_dimension_mismatch_is_typed_and_noop");
    let db_dir = tmp.path();
    build_fixture(db_dir, "ingest_dim").await;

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

    let err = cmd_ingest(ingest_args(db_dir, &bad_path, "ingest_dim"))
        .await
        .unwrap_err();
    match &err {
        crate::cli::dispatch::AppError::Ingest(msg) => {
            assert!(
                msg.to_string().contains("dimension"),
                "typed ingest error must mention the dimension mismatch, got: {err}"
            );
        }
        other => panic!("expected AppError::Ingest, got: {other}"),
    }

    // DB untouched.
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .unwrap();
    assert_eq!(spawned.repository.nrows, 150);
}

#[cfg(unix)]
/// Ingest under cross-process lock contention fails fast with a typed error
/// naming the blessed rendezvous file (rc 1).
#[tokio::test(flavor = "multi_thread")]
async fn test_ingest_lock_contention_fails_fast() {
    let tmp = tmp_dir("test_ingest_lock_contention_fails_fast");
    let db_dir = tmp.path();
    build_fixture(db_dir, "ingest_lock").await;
    let logical = single_logical(db_dir).await;
    let input = ingest_fixture(tmp.path(), "ingest_lock", 10).await;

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

    let err = cmd_ingest(ingest_args(db_dir, &input, "ingest_lock"))
        .await
        .expect_err("ingest under lock contention must fail");
    match &err {
        crate::cli::dispatch::AppError::Ingest(StorageError::InvalidState(msg)) => {
            assert!(
                msg.contains(lock_path.to_string_lossy().as_ref()),
                "contention error must name the lock file {lock_path:?}, got: {msg}"
            );
        }
        other => panic!("expected typed Ingest(InvalidState) contention error, got: {other:?}"),
    }
    assert_eq!(err.exit_code(), 1, "contention is a generic ingest failure");
}

/// `--create-only` refuses an existing dataset; `--append-only` refuses an
/// empty directory. Both are typed errors and mint nothing.
#[tokio::test(flavor = "multi_thread")]
async fn test_ingest_guards_create_only_and_append_only() {
    let tmp = tmp_dir("test_ingest_guards_create_only_and_append_only");
    let db_dir = tmp.path();
    build_fixture(db_dir, "ingest_guard").await;
    let input = ingest_fixture(tmp.path(), "ingest_guard", 10).await;

    // --create-only on an existing DB: typed error, nothing appended.
    let mut args = ingest_args(db_dir, &input, "ingest_guard");
    args.create_only = true;
    let err = cmd_ingest(args).await.unwrap_err();
    assert!(
        matches!(err, crate::cli::dispatch::AppError::Ingest(_)),
        "create-only on an existing DB must fail, got: {err}"
    );
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .unwrap();
    assert_eq!(spawned.repository.nrows, 150, "create-only must not append");

    // --append-only on an empty dir: typed error, nothing bootstrapped.
    let empty_db = tmp.path().join("empty_db2");
    std::fs::create_dir_all(&empty_db).unwrap();
    let mut args = ingest_args(&empty_db, &input, "ingest_guard");
    args.append_only = true;
    let err = cmd_ingest(args).await.unwrap_err();
    assert!(
        matches!(err, crate::cli::dispatch::AppError::Ingest(_)),
        "append-only on an empty dir must fail, got: {err}"
    );
    assert!(
        std::fs::read_dir(&empty_db).unwrap().next().is_none(),
        "append-only must not bootstrap"
    );
}

/// The dispatch surface reports an `Ingested` outcome carrying the report.
#[tokio::test(flavor = "multi_thread")]
async fn test_ingest_dispatch_outcome() {
    let tmp = tmp_dir("test_ingest_dispatch_outcome");
    let db_dir = tmp.path().join("db");
    std::fs::create_dir_all(&db_dir).unwrap();
    let input = ingest_fixture(tmp.path(), "dispatch", 50).await;

    let outcome = crate::cli::dispatch::dispatch(crate::cli::Command::Ingest(ingest_args(
        &db_dir,
        &input,
        "ingest_dispatch",
    )))
    .await
    .expect("dispatch must succeed");
    match outcome {
        crate::cli::dispatch::DispatchOutcome::Ingested(report) => {
            assert!(matches!(report.mode, IngestMode::Bootstrapped));
            assert_eq!(report.nrows, 50);
        }
        other => panic!("expected Ingested outcome, got: {other:?}"),
    }
}

#[test]
fn test_ingest_clap_parse_does_not_panic() {
    use crate::cli::Cli;
    use crate::cli::Command;
    use clap::Parser;

    let parsed = Cli::try_parse_from([
        "genefold",
        "ingest",
        "--vectors",
        "new.parquet",
        "--db",
        "./db",
        "--name",
        "ds",
        "--force-recompute",
        "--recompute-strategy",
        "manual",
        "--recompute-ratio",
        "0.2",
        "--allow-degenerate",
        "--dataset",
        "ds_1",
        "--create-only",
        "--eps",
        "0.5",
        "--k",
        "5",
        "--topk",
        "3",
        "--clustering-seed",
        "3407",
    ]);
    assert!(
        parsed.is_ok(),
        "ingest must parse all flags: {:?}",
        parsed.err()
    );
    let Command::Ingest(args) = parsed.unwrap().cmd else {
        panic!("ingest subcommand expected");
    };
    assert_eq!(args.vectors, "new.parquet");
    assert_eq!(args.db, "./db");
    assert_eq!(args.name, "ds");
    assert!(args.recompute);
    assert_eq!(args.recompute_strategy, Some(vec!["manual".to_string()]));
    assert_eq!(args.recompute_ratio, 0.2);
    assert!(args.allow_degenerate);
    assert_eq!(args.dataset.as_deref(), Some("ds_1"));
    assert!(args.create_only);
    assert_eq!(args.eps, 0.5);
    assert_eq!(args.k, 5);
    assert_eq!(args.topk, Some(3));
    assert_eq!(args.clustering_seed, Some(3407));
}
