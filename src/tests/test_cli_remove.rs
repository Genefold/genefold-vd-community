//! `genefold remove` — flag records removed (soft delete, tombstones).
//!
//! The user defines which records via a `--rows` spec (`3,7,10-12`,
//! 0-based indices in the current generation). Flagging mints a new
//! generation whose metadata carries the extended tombstone list through
//! the same transactional protocol and cross-process lock as `append`;
//! artifacts are copied unchanged and the query path filters flagged rows.

// Windows is not supported (POSIX-based system, #59): the cross-process
// artifact lock (genegraph-storage flock) exists only on POSIX, so the
// minting flows (append/remove/compact/ingest/gc) and every test that
// reaches cmd_append/cmd_remove are gated `#[cfg(unix)]` and never run
// on Windows. Gate new lock-reaching tests the same way.

use std::path::Path;

use smartcore::linalg::basic::arrays::Array2;

use crate::cli::build::cmd_build;
use crate::cli::remove::{cmd_remove, parse_rows_spec};
use crate::cli::{BuildArgs, RemoveArgs};
use crate::persistence::LanceStorage;
use crate::persistence::generations;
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

fn remove_args(db: &Path, rows: &str) -> RemoveArgs {
    RemoveArgs {
        db: db.to_string_lossy().to_string(),
        rows: Some(rows.to_string()),
        compact: false,
        dataset: None,
    }
}

/// Single indices, inclusive ranges, unsorted input and duplicates all
/// resolve to a sorted, deduplicated list; malformed specs are typed errors.
#[test]
fn test_rows_spec_parses_indices_and_ranges() {
    assert_eq!(parse_rows_spec("3").unwrap(), vec![3]);
    assert_eq!(parse_rows_spec("10-12").unwrap(), vec![10, 11, 12]);
    assert_eq!(
        parse_rows_spec("3,7,10-12").unwrap(),
        vec![3, 7, 10, 11, 12]
    );
    assert_eq!(parse_rows_spec("7,3").unwrap(), vec![3, 7], "sorted");
    assert_eq!(parse_rows_spec("3,3,3").unwrap(), vec![3], "deduped");
    assert_eq!(parse_rows_spec(" 3 , 7 ").unwrap(), vec![3, 7], "trimmed");
    assert_eq!(parse_rows_spec("0").unwrap(), vec![0], "row 0 is valid");

    assert!(parse_rows_spec("").is_err(), "empty spec rejected");
    assert!(parse_rows_spec("3,").is_err(), "trailing comma rejected");
    assert!(parse_rows_spec(",3").is_err(), "leading comma rejected");
    assert!(parse_rows_spec("a").is_err(), "non-numeric rejected");
    assert!(parse_rows_spec("12-10").is_err(), "reversed range rejected");
    assert!(parse_rows_spec("5-5").is_err(), "empty range rejected");
    assert!(parse_rows_spec("-3").is_err(), "negative rejected");
    assert!(parse_rows_spec("3--5").is_err(), "double dash rejected");
}

#[cfg(unix)]
/// Flagging mints a generation carrying the tombstones; queries skip the
/// flagged rows; a fresh spawn sees the same tombstones (the metadata is
/// the commit pointer); the flagged rows stay physically present.
#[tokio::test(flavor = "multi_thread")]
async fn test_remove_flags_rows_mints_generation_and_filters_queries() {
    let tmp = tmp_dir("test_remove_flags_rows_mints_generation_and_filters_queries");
    let db_dir = tmp.path();
    build_fixture(db_dir, "rm_flag").await;
    let logical = {
        let summaries = crate::persistence::discovery::list_summaries(db_dir).await;
        assert_eq!(summaries.len(), 1);
        summaries[0].name_id.clone()
    };

    let (report, db) = cmd_remove(remove_args(db_dir, "0,5-7"))
        .await
        .expect("remove must succeed");
    assert_eq!(report.flagged, vec![0, 5, 6, 7], "sorted, deduplicated");
    assert_eq!(report.total_removed, 4);
    assert_eq!(report.nrows, 150, "rows stay physically present");
    assert!(report.minted);
    assert_eq!(db.repository.generation, 1);
    assert_eq!(db.repository.removed, vec![0, 5, 6, 7]);

    // The generation is committed and complete (all four artifacts copied).
    let committed = generations::list_generations(db_dir, &logical)
        .await
        .unwrap();
    assert_eq!(
        committed.iter().map(|g| g.generation).collect::<Vec<_>>(),
        vec![1]
    );
    let gen1_md = crate::persistence::ArrowSpaceMetadata::read(
        db_dir.join(format!("{logical}__g1_metadata.json")),
    )
    .await
    .unwrap();
    assert_eq!(gen1_md.removed, vec![0, 5, 6, 7]);
    assert_eq!(gen1_md.files.len(), 4);
    assert!(Path::new(&gen1_md.files["rawinput"].filename).exists());
    assert!(Path::new(&gen1_md.files["lambdas"].filename).exists());

    // Queries skip the flagged rows: row 0's own vector must not hit row 0.
    let q: Vec<f64> = db.arrowspace.data.get_row(0).iterator(0).copied().collect();
    let results = db.query_eigen_scored(q, 0.9).await.unwrap();
    assert!(
        !results
            .iter()
            .any(|(idx, _)| [0usize, 5, 6, 7].contains(idx)),
        "flagged rows must not appear: {results:?}"
    );
    assert!(!results.is_empty(), "live rows remain answerable");

    // A fresh spawn loads the tombstones from the committed metadata.
    let spawned =
        crate::api::GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
            .await
            .expect("spawn after remove");
    assert_eq!(spawned.repository.removed, vec![0, 5, 6, 7]);
    assert_eq!(spawned.repository.nrows, 150);
}

#[cfg(unix)]
/// Out-of-bounds indices are a typed error and mint nothing.
#[tokio::test(flavor = "multi_thread")]
async fn test_remove_out_of_bounds_is_typed_noop() {
    let tmp = tmp_dir("test_remove_out_of_bounds_is_typed_noop");
    let db_dir = tmp.path();
    build_fixture(db_dir, "rm_oob").await;

    let err = cmd_remove(remove_args(db_dir, "3,150")).await.unwrap_err();
    match err {
        crate::cli::dispatch::AppError::Remove(crate::persistence::StorageError::Invalid(
            ref msg,
        )) => {
            assert!(
                msg.contains("out of bounds") && msg.contains("150"),
                "typed error must name the offending index, got: {msg}"
            );
            assert_eq!(err.exit_code(), 1);
        }
        other => panic!("expected typed Remove(Invalid) error, got: {other:?}"),
    }
    // Nothing minted: the build's gen-0 dataset is still the only one.
    let summaries = crate::persistence::discovery::list_summaries(db_dir).await;
    assert_eq!(summaries.len(), 1);
    assert!(
        generations::parse_generation(&summaries[0].name_id).is_none(),
        "no generation minted: {}",
        summaries[0].name_id
    );
}

#[cfg(unix)]
/// Re-flagging already-tombstoned rows is a typed no-op: no generation is
/// minted, the report carries no new flags.
#[tokio::test(flavor = "multi_thread")]
async fn test_remove_already_flagged_is_noop() {
    let tmp = tmp_dir("test_remove_already_flagged_is_noop");
    let db_dir = tmp.path();
    build_fixture(db_dir, "rm_noop").await;

    let (first, db) = cmd_remove(remove_args(db_dir, "3,9")).await.unwrap();
    assert_eq!(first.flagged, vec![3, 9]);
    assert_eq!(db.repository.generation, 1);

    let (second, _db) = cmd_remove(remove_args(db_dir, "3,9,4")).await.unwrap();
    assert_eq!(second.flagged, vec![4], "only the new index is flagged");
    assert!(second.minted, "a new index was requested");
    assert_eq!(second.total_removed, 3);

    // Fully-redundant remove: no-op, no new generation.
    let (third, db) = cmd_remove(remove_args(db_dir, "3,4,9")).await.unwrap();
    assert!(third.flagged.is_empty());
    assert!(!third.minted);
    assert_eq!(db.repository.generation, 2, "no generation minted");
    assert_eq!(db.repository.removed, vec![3, 4, 9]);
}

#[cfg(unix)]
/// Appends interplay with tombstones: later appends carry the tombstone
/// list forward, rows land at the next free indices, and flagged rows stay
/// filtered while appended rows remain queryable.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_after_remove_preserves_tombstones() {
    use crate::persistence::{LanceStorage, StorageBackend};

    let tmp = tmp_dir("test_append_after_remove_preserves_tombstones");
    let db_dir = tmp.path();
    build_fixture(db_dir, "rm_app").await;

    let (_, db) = cmd_remove(remove_args(db_dir, "3")).await.unwrap();
    assert_eq!(db.repository.generation, 1);

    // Append 10 fresh rows.
    let data = crate::tests::test_data::make_gaussian_cliques_multi(10, 0.3, 2, 65, 3407);
    let matrix = smartcore::linalg::basic::matrix::DenseMatrix::<f64>::from_iterator(
        data.iter().flatten().copied(),
        data.len(),
        65,
        1,
    );
    let batch = tmp.path().join("rm_app_batch.lance");
    LanceStorage::save_dense_to_file(&matrix, &batch)
        .await
        .unwrap();
    let (report, db) = crate::cli::append::cmd_append(crate::cli::AppendArgs {
        db: db_dir.to_string_lossy().to_string(),
        data_path: batch.to_string_lossy().to_string(),
        recompute: false,
        recompute_strategy: None,
        recompute_ratio: 0.1,
        allow_degenerate: false,
        dataset: None,
    })
    .await
    .expect("append after remove must succeed");
    assert_eq!(report.nrows, 160);
    assert_eq!(
        db.repository.generation, 2,
        "remove minted gen 1, append mints gen 2"
    );
    assert_eq!(db.repository.removed, vec![3], "tombstones carried forward");

    // Row 3's vector must not surface even in the newer generation.
    let q3: Vec<f64> = db.arrowspace.data.get_row(3).iterator(0).copied().collect();
    let results = db.query_eigen_scored(q3, 0.9).await.unwrap();
    assert!(
        !results.iter().any(|(idx, _)| *idx == 3),
        "tombstoned row 3 must stay filtered after appends: {results:?}"
    );
    // And an appended row is queryable at its new index.
    let q150: Vec<f64> = db
        .arrowspace
        .data
        .get_row(150)
        .iterator(0)
        .copied()
        .collect();
    let results = db.query_eigen_scored(q150, 0.9).await.unwrap();
    assert_eq!(results[0].0, 150, "appended row self-hit at index 150");
}

#[cfg(unix)]
/// `genefold remove` dispatches and reports; the outcome carries the flag
/// summary.
#[tokio::test(flavor = "multi_thread")]
async fn test_dispatch_remove_reports_flags() {
    let tmp = tmp_dir("test_dispatch_remove_reports_flags");
    let db_dir = tmp.path();
    build_fixture(db_dir, "rm_dispatch").await;

    let outcome =
        crate::cli::dispatch::dispatch(crate::cli::Command::Remove(crate::cli::RemoveArgs {
            db: db_dir.to_string_lossy().to_string(),
            rows: Some("2".to_string()),
            compact: false,
            dataset: None,
        }))
        .await
        .expect("remove dispatch must succeed");
    let crate::cli::dispatch::DispatchOutcome::Removed(report) = outcome else {
        panic!("remove dispatch must return Removed");
    };
    assert_eq!(report.flagged, vec![2]);
    assert!(report.minted);
    assert_eq!(report.total_removed, 1);
}
