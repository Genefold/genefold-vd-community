//! `genefold remove --compact` — physical compaction of tombstoned rows
//! (hard delete as rebuild, #50).
//!
//! Compaction mints a generation whose artifacts hold live rows only: the
//! spectrum is rebuilt over the live matrix with the exact machinery of the
//! gate-tripped append recompute, `removed` resets to empty (physically
//! gone) and the gate counters reset (`appended_since_recompute = 0`,
//! `recompute_count += 1`). Vacuum-style: row indices renumber, so
//! consumers must treat compacted generations as re-identified. Soft delete
//! stays the default; compaction is explicit via `--compact`.

// Windows is not supported (POSIX-based system, #59): the cross-process
// artifact lock (genegraph-storage flock) exists only on POSIX, so the
// minting flows (append/remove/compact/ingest/gc) and every test that
// reaches cmd_append/cmd_remove are gated `#[cfg(unix)]` and never run
// on Windows. Gate new lock-reaching tests the same way.

use std::path::Path;

use smartcore::linalg::basic::arrays::{Array, Array2};
use smartcore::linalg::basic::matrix::DenseMatrix;

use crate::api::GeneFoldDB;
use crate::cli::build::cmd_build;
use crate::cli::remove::{cmd_remove, select_live_rows};
use crate::cli::verify::{open_db, verify_db};
use crate::cli::{BuildArgs, RemoveArgs};
use crate::persistence::{ArrowSpaceMetadata, ArtifactStore, LanceStorage, StorageBackend};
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

fn remove_args(db: &Path, rows: Option<&str>, compact: bool) -> RemoveArgs {
    RemoveArgs {
        db: db.to_string_lossy().to_string(),
        rows: rows.map(str::to_string),
        compact,
        dataset: None,
    }
}

async fn logical_of(db_dir: &Path) -> String {
    let summaries = crate::persistence::discovery::list_summaries(db_dir).await;
    assert_eq!(summaries.len(), 1, "fixture must hold exactly one dataset");
    summaries[0].name_id.clone()
}

/// Live-row selection preserves the original row order and drops exactly
/// the flagged indices.
#[test]
fn test_select_live_rows_drops_flagged_indices_preserving_order() {
    let m = DenseMatrix::from_2d_vec(&vec![
        vec![1.0, 2.0, 3.0],
        vec![4.0, 5.0, 6.0],
        vec![7.0, 8.0, 9.0],
    ])
    .unwrap();
    let live = select_live_rows(&m, &[1]).unwrap();
    assert_eq!(live.shape(), (2, 3));
    let row0: Vec<f64> = live.get_row(0).iterator(0).copied().collect();
    let row1: Vec<f64> = live.get_row(1).iterator(0).copied().collect();
    assert_eq!(row0, vec![1.0, 2.0, 3.0], "row 0 survives untouched");
    assert_eq!(
        row1,
        vec![7.0, 8.0, 9.0],
        "row 2 shifts up, order preserved"
    );

    let none = select_live_rows(&m, &[]).unwrap();
    assert_eq!(none.shape(), (3, 3), "empty tombstone list keeps all rows");
}

#[cfg(unix)]
/// `--compact --rows` flags the requested rows and physically drops every
/// tombstoned row in the same generation: artifacts hold live rows only,
/// `removed` resets to empty, the gate counters reset like a recompute, and
/// surviving rows renumber (old row j → j minus the removed rows below it).
#[tokio::test(flavor = "multi_thread")]
async fn test_remove_compact_mints_generation_with_live_rows_only() {
    let tmp = tmp_dir("test_remove_compact_mints_generation_with_live_rows_only");
    let db_dir = tmp.path();
    build_fixture(db_dir, "cmp_live").await;
    let logical = logical_of(db_dir).await;

    // Old row vectors, captured before compaction for the renumbering and
    // hard-delete checks. The Eigen pipeline persists λ per row over a
    // centroid graph, so rawinput is the physical row store.
    let db0 = open_db(&db_dir.to_string_lossy(), None).await.unwrap();
    let q_old1: Vec<f64> = db0
        .arrowspace
        .data
        .get_row(1)
        .iterator(0)
        .copied()
        .collect();
    let q_old8: Vec<f64> = db0
        .arrowspace
        .data
        .get_row(8)
        .iterator(0)
        .copied()
        .collect();
    let flagged_vecs: Vec<Vec<f64>> = [0usize, 5, 6, 7]
        .iter()
        .map(|&i| {
            db0.arrowspace
                .data
                .get_row(i)
                .iterator(0)
                .copied()
                .collect()
        })
        .collect();
    drop(db0);

    let (report, db) = cmd_remove(remove_args(db_dir, Some("0,5-7"), true))
        .await
        .expect("compact must succeed");
    assert_eq!(report.flagged, vec![0, 5, 6, 7], "sorted, deduplicated");
    assert_eq!(report.total_removed, 0, "tombstones are physically gone");
    assert_eq!(report.nrows, 146, "150 - 4 tombstoned rows");
    assert!(report.minted);
    assert!(report.compacted);
    assert_eq!(db.repository.generation, 1);
    assert!(db.repository.removed.is_empty(), "removed resets to empty");
    assert_eq!(db.repository.nrows, 146);

    // Artifacts physically hold live rows only.
    let raw = db.storage.get_dense("rawinput").await.unwrap();
    assert_eq!(raw.shape(), (146, 65));
    let lambdas = db.storage.get_lambdas().await.unwrap();
    assert_eq!(lambdas.len(), 146, "λ rebuilt over live rows only");
    // Graph rebuilt over the live matrix (the append-recompute machinery):
    // a square, consistent, non-empty centroid graph.
    let adjacency = db.storage.get_sparse("adjacency").await.unwrap();
    let laplacian = db.storage.get_sparse("laplacian").await.unwrap();
    assert_eq!(adjacency.rows(), adjacency.cols(), "square graph");
    assert_eq!(
        (adjacency.rows(), adjacency.cols()),
        (laplacian.rows(), laplacian.cols())
    );
    assert!(adjacency.nnz() > 0, "non-degenerate graph");

    // Hard delete: no compacted row equals any tombstoned row's vector.
    for i in 0..146 {
        let row: Vec<f64> = raw.get_row(i).iterator(0).copied().collect();
        assert!(
            !flagged_vecs.contains(&row),
            "tombstoned row must be physically gone (found at new index {i})"
        );
    }

    // Committed metadata of the compacted generation: counters reset like a
    // recompute (the gate math understands this state).
    let md = ArrowSpaceMetadata::read(db_dir.join(format!("{logical}__g1_metadata.json")))
        .await
        .unwrap();
    assert!(md.removed.is_empty(), "tombstones physically gone");
    assert_eq!(md.nrows, 146);
    assert_eq!(md.files.len(), 4);
    assert_eq!(
        md.appended_since_recompute
            .load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    assert_eq!(
        md.recompute_count.load(std::sync::atomic::Ordering::SeqCst),
        1
    );

    // Fresh spawn: the compacted generation is the default resolution.
    let spawned = GeneFoldDB::<LanceStorage>::spawn(db_dir.to_string_lossy().to_string())
        .await
        .expect("spawn after compact");
    assert!(spawned.repository.removed.is_empty());
    assert_eq!(spawned.repository.nrows, 146);

    // Renumbering: old row 1 → new 0 (removed row 0 below it);
    // old row 8 → new 4 (removed rows 0,5,6,7 below it).
    let results = db.query_eigen_scored(q_old1, 0.9).await.unwrap();
    assert_eq!(results[0].0, 0, "old row 1 renumbers to 0");
    assert!(results[0].1 > 0.99, "self-hit on the identical vector");
    let results = db.query_eigen_scored(q_old8, 0.9).await.unwrap();
    assert_eq!(results[0].0, 4, "old row 8 renumbers to 4");
    assert!(results[0].1 > 0.99, "self-hit on the identical vector");
}

#[cfg(unix)]
/// `--compact` without `--rows` vacuums previously flagged rows only: the
/// soft-tombstoned generation compacts into a live-rows-only generation.
#[tokio::test(flavor = "multi_thread")]
async fn test_remove_compact_without_rows_vacuums_existing_tombstones() {
    let tmp = tmp_dir("test_remove_compact_without_rows_vacuums_existing_tombstones");
    let db_dir = tmp.path();
    build_fixture(db_dir, "cmp_vac").await;

    let (_, db) = cmd_remove(remove_args(db_dir, Some("3,9"), false))
        .await
        .expect("soft remove must succeed");
    assert_eq!(db.repository.generation, 1);

    let (report, db) = cmd_remove(remove_args(db_dir, None, true))
        .await
        .expect("compact must succeed");
    assert!(
        report.flagged.is_empty(),
        "no new rows flagged by a rows-less compact"
    );
    assert!(report.minted);
    assert!(report.compacted);
    assert_eq!(report.nrows, 148, "150 - 2 tombstoned rows");
    assert_eq!(report.generation, 2);
    assert!(db.repository.removed.is_empty());

    // Old row 10 → new index 8 (removed rows 3 and 9 below it).
    let q_old10: Vec<f64> = db.arrowspace.data.get_row(8).iterator(0).copied().collect();
    // Recompute the old vector from the pre-compaction generation instead:
    // row 8 of the compacted index IS old row 10.
    let results = db.query_eigen_scored(q_old10, 0.9).await.unwrap();
    assert_eq!(results[0].0, 8, "compacted row self-hits at its new index");
}

#[cfg(unix)]
/// `--compact` with no tombstones anywhere is a typed no-op: no generation
/// minted, no physical rewrite.
#[tokio::test(flavor = "multi_thread")]
async fn test_remove_compact_without_tombstones_is_typed_noop() {
    let tmp = tmp_dir("test_remove_compact_without_tombstones_is_typed_noop");
    let db_dir = tmp.path();
    build_fixture(db_dir, "cmp_noop").await;

    let (report, db) = cmd_remove(remove_args(db_dir, None, true))
        .await
        .expect("compact no-op must succeed");
    assert!(!report.minted);
    assert!(!report.compacted);
    assert_eq!(report.nrows, 150);
    assert_eq!(db.repository.generation, 0, "no generation minted");

    let summaries = crate::persistence::discovery::list_summaries(db_dir).await;
    assert_eq!(summaries.len(), 1);
    assert!(
        crate::persistence::generations::parse_generation(&summaries[0].name_id).is_none(),
        "no generation minted: {}",
        summaries[0].name_id
    );
}

#[cfg(unix)]
/// Compaction leaving zero live rows is a typed error (degenerate input,
/// mirroring the nnz=0 rejection); nothing is minted.
#[tokio::test(flavor = "multi_thread")]
async fn test_remove_compact_all_rows_tombstoned_is_typed_error() {
    let tmp = tmp_dir("test_remove_compact_all_rows_tombstoned_is_typed_error");
    let db_dir = tmp.path();
    build_fixture(db_dir, "cmp_all").await;

    let (_, db) = cmd_remove(remove_args(db_dir, Some("0-149"), false))
        .await
        .expect("soft remove of all rows must succeed");
    assert_eq!(db.repository.generation, 1);

    let err = cmd_remove(remove_args(db_dir, None, true))
        .await
        .unwrap_err();
    match err {
        crate::cli::dispatch::AppError::Remove(crate::persistence::StorageError::Invalid(
            ref msg,
        )) => {
            assert!(
                msg.contains("live rows") && msg.contains("150"),
                "typed error must name the degenerate outcome, got: {msg}"
            );
            assert_eq!(err.exit_code(), 1);
        }
        other => panic!("expected typed Remove(Invalid) error, got: {other:?}"),
    }

    // Nothing minted: still gen 1 only, tombstoned state untouched.
    let spawned = open_db(&db_dir.to_string_lossy(), None).await.unwrap();
    assert_eq!(spawned.repository.generation, 1);
    assert_eq!(spawned.repository.nrows, 150);
    assert_eq!(spawned.repository.removed.len(), 150);
    let committed = crate::persistence::generations::list_generations(
        db_dir,
        crate::persistence::generations::logical_name(&spawned.repository.name_id),
    )
    .await
    .unwrap();
    assert_eq!(
        committed.iter().map(|g| g.generation).collect::<Vec<_>>(),
        vec![1],
        "no compaction generation minted"
    );
}

#[cfg(unix)]
/// After compaction the next free index is the live count: an appended
/// batch lands at [live, live+m) and self-hits there; the (empty)
/// tombstone list carries forward.
#[tokio::test(flavor = "multi_thread")]
async fn test_append_after_compact_lands_at_live_count() {
    let tmp = tmp_dir("test_append_after_compact_lands_at_live_count");
    let db_dir = tmp.path();
    build_fixture(db_dir, "cmp_app").await;

    let (_, db) = cmd_remove(remove_args(db_dir, Some("0,5-7"), true))
        .await
        .expect("compact must succeed");
    assert_eq!(db.repository.nrows, 146);

    let data = crate::tests::test_data::make_gaussian_cliques_multi(10, 0.3, 2, 65, 3407);
    let matrix =
        DenseMatrix::<f64>::from_iterator(data.iter().flatten().copied(), data.len(), 65, 1);
    let batch = tmp.path().join("cmp_app_batch.lance");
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
    .expect("append after compact must succeed");
    assert_eq!(report.nrows, 156, "live count + appended batch");
    assert_eq!(
        db.repository.generation, 2,
        "compact minted gen 1, append mints gen 2"
    );
    assert!(
        db.repository.removed.is_empty(),
        "tombstones carried forward (empty)"
    );

    // The first appended row self-hits at index 146 = live count.
    let q146: Vec<f64> = db
        .arrowspace
        .data
        .get_row(146)
        .iterator(0)
        .copied()
        .collect();
    let results = db.query_eigen_scored(q146, 0.9).await.unwrap();
    assert_eq!(results[0].0, 146, "appended row lands at the live count");
}

#[cfg(unix)]
/// After compaction the compacted generation verifies clean (shapes match
/// the live counts) and the pre-compaction generation stays queryable by
/// gen-qualified id with its tombstones intact (GC keep-2 window).
#[tokio::test(flavor = "multi_thread")]
async fn test_remove_compact_verifies_and_previous_generation_stays_queryable() {
    let tmp = tmp_dir("test_remove_compact_verifies_and_previous_generation_stays_queryable");
    let db_dir = tmp.path();
    build_fixture(db_dir, "cmp_ver").await;
    let logical = logical_of(db_dir).await;

    let (_, db) = cmd_remove(remove_args(db_dir, Some("0,5-7"), false))
        .await
        .expect("soft remove must succeed");
    assert_eq!(db.repository.generation, 1);

    let (report, db) = cmd_remove(remove_args(db_dir, Some("3"), true))
        .await
        .expect("compact must succeed");
    assert!(report.compacted);
    assert_eq!(report.nrows, 145, "150 minus rows 0,3,5,6,7");
    assert_eq!(db.repository.generation, 2);

    // The compacted generation verifies clean.
    let vreport = verify_db(&db_dir.to_string_lossy(), None).await.unwrap();
    assert!(vreport.all_ok(), "compacted generation must verify clean");
    assert_eq!(vreport.nrows, 145);
    assert!(vreport.hashes_stable);

    // GC window: gens 1 and 2 committed; the legacy gen-0 set is swept.
    let committed = crate::persistence::generations::list_generations(db_dir, &logical)
        .await
        .unwrap();
    assert_eq!(
        committed.iter().map(|g| g.generation).collect::<Vec<_>>(),
        vec![1, 2],
        "keep-2 window: pre-compaction generation survives"
    );
    assert!(
        !db_dir.join(format!("{logical}_metadata.json")).exists(),
        "legacy gen-0 build swept once it leaves the window"
    );

    // Rollback: the gen-qualified id pins the pre-compaction generation.
    let old = open_db(&db_dir.to_string_lossy(), Some(&format!("{logical}__g1")))
        .await
        .expect("pre-compaction generation must stay queryable");
    assert_eq!(old.repository.nrows, 150, "rows physically present there");
    assert_eq!(
        old.repository.removed,
        vec![0, 5, 6, 7],
        "tombstones intact"
    );
}

#[cfg(unix)]
/// Compaction after a below-gate append rebuilds the whole spectrum over
/// live rows: the stale 150-node graph does not survive — the new
/// generation's graph artifacts match the live count.
#[tokio::test(flavor = "multi_thread")]
async fn test_remove_compact_after_below_gate_append_rebuilds_spectrum() {
    let tmp = tmp_dir("test_remove_compact_after_below_gate_append_rebuilds_spectrum");
    let db_dir = tmp.path();
    build_fixture(db_dir, "cmp_gate").await;

    // Below-gate append: nrows grows to 160; λs are per-row (160) while
    // the graph stays the stale centroid graph of the original build.
    let data = crate::tests::test_data::make_gaussian_cliques_multi(10, 0.3, 2, 65, 3407);
    let matrix =
        DenseMatrix::<f64>::from_iterator(data.iter().flatten().copied(), data.len(), 65, 1);
    let batch = tmp.path().join("cmp_gate_batch.lance");
    LanceStorage::save_dense_to_file(&matrix, &batch)
        .await
        .unwrap();
    let (_, db) = crate::cli::append::cmd_append(crate::cli::AppendArgs {
        db: db_dir.to_string_lossy().to_string(),
        data_path: batch.to_string_lossy().to_string(),
        recompute: false,
        recompute_strategy: None,
        recompute_ratio: 0.1,
        allow_degenerate: false,
        dataset: None,
    })
    .await
    .expect("below-gate append must succeed");
    assert_eq!(db.repository.generation, 1);
    assert_eq!(db.repository.nrows, 160);
    let stale = db.storage.get_sparse("adjacency").await.unwrap();
    assert_eq!(stale.rows(), stale.cols());
    let stale_lambdas = db.storage.get_lambdas().await.unwrap();
    assert_eq!(stale_lambdas.len(), 160, "per-row λs outnumber the graph");

    // Compact one tombstoned row: full rebuild over the 159 live rows.
    let q_old150: Vec<f64> = db
        .arrowspace
        .data
        .get_row(150)
        .iterator(0)
        .copied()
        .collect();
    let dropped_vec: Vec<f64> = db.arrowspace.data.get_row(2).iterator(0).copied().collect();
    let (_, db) = cmd_remove(remove_args(db_dir, Some("2"), true))
        .await
        .expect("compact must succeed");
    assert_eq!(db.repository.generation, 2);
    assert_eq!(db.repository.nrows, 159);
    assert!(
        db.repository
            .appended_since_recompute
            .load(std::sync::atomic::Ordering::SeqCst)
            == 0,
        "compaction resets the gate accrual"
    );
    let raw = db.storage.get_dense("rawinput").await.unwrap();
    assert_eq!(raw.shape(), (159, 65));
    let adjacency = db.storage.get_sparse("adjacency").await.unwrap();
    let laplacian = db.storage.get_sparse("laplacian").await.unwrap();
    assert_eq!(adjacency.rows(), adjacency.cols(), "square rebuilt graph");
    assert_eq!(
        (adjacency.rows(), adjacency.cols()),
        (laplacian.rows(), laplacian.cols())
    );
    assert!(adjacency.nnz() > 0, "non-degenerate rebuilt graph");
    let lambdas = db.storage.get_lambdas().await.unwrap();
    assert_eq!(lambdas.len(), 159, "spectrum rebuilt over live rows only");
    // Hard delete: the tombstoned row's vector is physically gone.
    for i in 0..159 {
        let row: Vec<f64> = raw.get_row(i).iterator(0).copied().collect();
        assert!(
            row != dropped_vec,
            "tombstoned row 2 must be physically gone"
        );
    }

    // Old row 150 (first appended, live) renumbers to 149 (one removed row
    // below it) and self-hits on the rebuilt spectrum.
    let results = db.query_eigen_scored(q_old150, 0.9).await.unwrap();
    assert_eq!(results[0].0, 149, "old row 150 renumbers to 149");

    // The rebuilt generation verifies clean.
    let vreport = verify_db(&db_dir.to_string_lossy(), None).await.unwrap();
    assert!(vreport.all_ok());
}

#[cfg(unix)]
/// `remove --compact` dispatches with the compaction reported.
#[tokio::test(flavor = "multi_thread")]
async fn test_dispatch_remove_compact_reports_compaction() {
    let tmp = tmp_dir("test_dispatch_remove_compact_reports_compaction");
    let db_dir = tmp.path();
    build_fixture(db_dir, "cmp_disp").await;

    let outcome = crate::cli::dispatch::dispatch(crate::cli::Command::Remove(RemoveArgs {
        db: db_dir.to_string_lossy().to_string(),
        rows: Some("2".to_string()),
        compact: true,
        dataset: None,
    }))
    .await
    .expect("remove --compact dispatch must succeed");
    let crate::cli::dispatch::DispatchOutcome::Removed(report) = outcome else {
        panic!("remove dispatch must return Removed");
    };
    assert!(report.compacted);
    assert!(report.minted);
    assert_eq!(report.flagged, vec![2]);
    assert_eq!(report.nrows, 149);
}
