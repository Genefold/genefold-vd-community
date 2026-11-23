//! `genefold gc <db-dir>` (#42 prep): sweep orphaned artifact sets —
//! `{stem}_{key}.lance` groups with no metadata for the stem *or* its
//! logical dataset — while never touching committed datasets or the
//! uncommitted staging of a live logical dataset (that residue is swept
//! transactionally by the next `append`).

// Windows is not supported (POSIX-based system, #59): the cross-process
// artifact lock (genegraph-storage flock) exists only on POSIX, so the
// minting flows (append/remove/compact/ingest/gc) and every test that
// reaches cmd_append/cmd_remove are gated `#[cfg(unix)]` and never run
// on Windows. Gate new lock-reaching tests the same way.

use std::path::Path;
use std::path::PathBuf;

use smartcore::linalg::basic::matrix::DenseMatrix;

use crate::cli::append::cmd_append;
use crate::cli::build::cmd_build;
use crate::cli::dispatch::AppError;
use crate::cli::gc::cmd_gc;
use crate::cli::{AppendArgs, BuildArgs, GcArgs};
use crate::persistence::{ArtifactStore, LanceStorage, StorageBackend};
use crate::tests::test_data::make_gaussian_cliques_multi;
use crate::tests::{init, tmp_dir};
use smartcore::linalg::basic::arrays::Array2;

/// Build a 150x65 DB (seed 3407) into `out_dir`; returns its dataset id.
async fn build_fixture(out_dir: &Path, name: &str) -> String {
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
    let db = cmd_build(args)
        .await
        .unwrap_or_else(|e| panic!("fixture build of {name} must succeed: {e}"));
    drop(data);
    db.repository.name_id
}

/// Write an append fixture with `n` fresh 65-dim rows; returns its path.
async fn append_fixture(dir: &Path, name: &str, n: usize) -> PathBuf {
    let data = make_gaussian_cliques_multi(n, 0.3, 2, 65, 3407);
    let matrix = DenseMatrix::<f64>::from_iterator(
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

/// Real lance artifacts under `stem` with no metadata: the residue a
/// crashed build leaves behind.
async fn create_orphan(base: &Path, stem: &str) {
    let storage =
        crate::persistence::storage_for_instance(base.to_string_lossy().to_string(), stem)
            .expect("storage for test");
    let m = DenseMatrix::<f64>::from_iterator([1.0, 2.0, 3.0, 4.0, 5.0, 6.0].into_iter(), 2, 3, 1);
    storage.put_dense("rawinput", &m).await.unwrap();
    storage.put_lambdas(&[0.5, 0.5]).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn test_gc_sweeps_artifact_sets_without_any_metadata() {
    let tmp = tmp_dir("test_gc_sweeps_artifact_sets_without_any_metadata");
    let db_dir = tmp.path();
    let live = build_fixture(db_dir, "gc_sweeps").await;
    create_orphan(db_dir, "gc_sweeps_deadbeef").await;
    let orphan_raw = db_dir.join("gc_sweeps_deadbeef_rawinput.lance");
    let orphan_lam = db_dir.join("gc_sweeps_deadbeef_lambdas.lance");
    assert!(orphan_raw.is_dir() && orphan_lam.is_dir());

    let report = cmd_gc(GcArgs {
        db_dir: db_dir.to_string_lossy().to_string(),
        dry_run: false,
    })
    .await
    .expect("gc must succeed");

    assert_eq!(
        report.swept,
        vec!["gc_sweeps_deadbeef".to_string()],
        "exactly the orphan stem must be reported"
    );
    assert!(!orphan_raw.exists(), "orphan rawinput must be swept");
    assert!(!orphan_lam.exists(), "orphan lambdas must be swept");

    let verify = crate::cli::verify::verify_db(db_dir.to_string_lossy().as_ref(), None)
        .await
        .expect("live dataset must verify after gc");
    assert_eq!(verify.name_id, live, "the live dataset must be untouched");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_gc_ignores_storage_rendezvous_lock_files() {
    let tmp = tmp_dir("test_gc_ignores_storage_rendezvous_lock_files");
    let db_dir = tmp.path();
    let dataset = build_fixture(db_dir, "gc_lock_file").await;
    let lock_path = db_dir.join(format!("{dataset}_metadata.lock"));
    std::fs::write(&lock_path, b"").expect("rendezvous file must be creatable");

    let report = cmd_gc(GcArgs {
        db_dir: db_dir.to_string_lossy().to_string(),
        dry_run: false,
    })
    .await
    .expect("gc must ignore storage rendezvous files");

    assert!(
        report.swept.is_empty(),
        "a metadata lock file is not an orphan artifact"
    );
    assert_eq!(
        report.live_datasets, 1,
        "the committed dataset remains live"
    );
    assert!(
        lock_path.is_file(),
        "gc must leave rendezvous files in place"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_gc_keeps_committed_generations_of_live_datasets() {
    let tmp = tmp_dir("test_gc_keeps_committed_generations_of_live_datasets");
    let db_dir = tmp.path();
    let legacy = build_fixture(db_dir, "gc_keep").await;

    let append_path = append_fixture(tmp.path(), "gc_keep", 5).await;
    let (report, _db) = cmd_append(AppendArgs {
        db: db_dir.to_string_lossy().to_string(),
        data_path: append_path.to_string_lossy().to_string(),
        recompute: false,
        recompute_strategy: None,
        recompute_ratio: 0.1,
        allow_degenerate: false,
        dataset: None,
    })
    .await
    .expect("append must succeed");
    assert_eq!(report.name_id, format!("{legacy}__g1"));

    create_orphan(db_dir, "gc_keep_deadbeef").await;

    let gc = cmd_gc(GcArgs {
        db_dir: db_dir.to_string_lossy().to_string(),
        dry_run: false,
    })
    .await
    .expect("gc must succeed");
    assert_eq!(gc.swept, vec!["gc_keep_deadbeef".to_string()]);

    // Both committed generations survive: metadata + all four artifacts.
    for id in [&legacy, &report.name_id] {
        assert!(
            db_dir.join(format!("{id}_metadata.json")).exists(),
            "{id} metadata must survive gc"
        );
        for key in ["rawinput", "adjacency", "laplacian", "lambdas"] {
            assert!(
                db_dir.join(format!("{id}_{key}.lance")).is_dir(),
                "{id}_{key} must survive gc"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_gc_dry_run_reports_without_deleting() {
    let tmp = tmp_dir("test_gc_dry_run_reports_without_deleting");
    let db_dir = tmp.path();
    build_fixture(db_dir, "gc_dry").await;
    create_orphan(db_dir, "gc_dry_deadbeef").await;

    let report = cmd_gc(GcArgs {
        db_dir: db_dir.to_string_lossy().to_string(),
        dry_run: true,
    })
    .await
    .expect("dry-run gc must succeed");
    assert_eq!(report.swept, vec!["gc_dry_deadbeef".to_string()]);
    assert!(report.dry_run);
    assert!(
        db_dir.join("gc_dry_deadbeef_rawinput.lance").is_dir(),
        "dry run must not delete"
    );

    let report = cmd_gc(GcArgs {
        db_dir: db_dir.to_string_lossy().to_string(),
        dry_run: false,
    })
    .await
    .expect("gc must succeed");
    assert_eq!(report.swept, vec!["gc_dry_deadbeef".to_string()]);
    assert!(!db_dir.join("gc_dry_deadbeef_rawinput.lance").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_gc_sweeps_residue_of_a_fully_failed_initial_build() {
    // A crashed *initial* build leaves ONLY artifacts: no metadata was ever
    // committed, so the directory holds no live dataset at all. gc must
    // still scan and sweep the recognized orphan stems — it must not
    // no-op behind a missing-metadata precondition.
    init();
    let tmp = tmp_dir("test_gc_sweeps_residue_of_a_fully_failed_initial_build");
    let db_dir = tmp.path();
    create_orphan(db_dir, "gf_deadbuild").await;

    let report = cmd_gc(GcArgs {
        db_dir: db_dir.to_string_lossy().to_string(),
        dry_run: false,
    })
    .await
    .expect("gc must sweep crashed-initial-build residue");

    assert_eq!(report.swept, vec!["gf_deadbuild".to_string()]);
    assert_eq!(
        report.live_datasets, 0,
        "the directory holds no committed dataset"
    );
    assert!(!db_dir.join("gf_deadbuild_rawinput.lance").exists());
    assert!(!db_dir.join("gf_deadbuild_lambdas.lance").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_gc_directory_without_metadata_or_artifacts_is_typed_missing() {
    // MissingDb (rc 3) is retained for a directory that exists but holds
    // neither metadata nor recognized artifact sets: there is nothing to
    // collect and the path is probably not a database directory at all.
    init();
    let tmp = tmp_dir("test_gc_directory_without_metadata_or_artifacts_is_typed_missing");
    let db_dir = tmp.path().join("empty_dir");
    std::fs::create_dir_all(&db_dir).unwrap();
    std::fs::write(db_dir.join("stray.txt"), "not an artifact").unwrap();

    let err = cmd_gc(GcArgs {
        db_dir: db_dir.to_string_lossy().to_string(),
        dry_run: false,
    })
    .await
    .unwrap_err();
    assert!(
        matches!(err, AppError::MissingDb(_)),
        "empty/no-candidate dirs must map to MissingDb (rc 3), got: {err}"
    );
    assert_eq!(err.exit_code(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_gc_missing_dir_is_typed_missing() {
    init();
    let tmp = tmp_dir("test_gc_missing_dir_is_typed_missing");
    let empty = tmp.path().join("nothing_here");

    let err = cmd_gc(GcArgs {
        db_dir: empty.to_string_lossy().to_string(),
        dry_run: false,
    })
    .await
    .unwrap_err();
    assert!(
        matches!(err, AppError::MissingDb(_)),
        "missing DB must map to MissingDb (rc 3), got: {err}"
    );
    assert_eq!(err.exit_code(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_gc_never_touches_uncommitted_staging_of_a_live_logical() {
    let tmp = tmp_dir("test_gc_never_touches_uncommitted_staging_of_a_live_logical");
    let db_dir = tmp.path();
    let legacy = build_fixture(db_dir, "gc_stage").await;

    // A concurrent append's staging shape: generation artifacts with no
    // generation metadata, but the logical dataset is live. Deleting these
    // under a racing append would corrupt its in-flight commit, so gc must
    // conservatively leave them to the next append's own sweep.
    let staging = format!("{legacy}__g7");
    create_orphan(db_dir, &staging).await;

    let report = cmd_gc(GcArgs {
        db_dir: db_dir.to_string_lossy().to_string(),
        dry_run: false,
    })
    .await
    .expect("gc must succeed");
    assert!(
        report.swept.is_empty(),
        "staging of a live logical must not be swept: {:?}",
        report.swept
    );
    assert!(db_dir.join(format!("{staging}_rawinput.lance")).is_dir());
}

#[test]
fn test_gc_clap_parses_db_dir_and_dry_run() {
    use crate::cli::Cli;
    use clap::Parser;

    let parsed =
        Cli::try_parse_from(["genefold", "gc", "/some/db", "--dry-run"]).expect("gc must parse");
    let crate::cli::Command::Gc(args) = parsed.cmd else {
        panic!("gc subcommand expected");
    };
    assert_eq!(args.db_dir, "/some/db");
    assert!(args.dry_run);

    let plain = Cli::try_parse_from(["genefold", "gc", "/some/db"]).expect("gc must parse");
    let crate::cli::Command::Gc(args) = plain.cmd else {
        panic!("gc subcommand expected");
    };
    assert!(!args.dry_run);
}
