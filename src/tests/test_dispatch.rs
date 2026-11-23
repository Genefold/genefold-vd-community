use crate::cli::dispatch::{AppError, dispatch};
use crate::cli::{BuildArgs, Command, RunArgs};
use crate::persistence::StorageError;
use crate::tests::{init, tmp_dir};

#[tokio::test(flavor = "multi_thread")]
async fn test_dispatch_build_failure_is_error_not_exit_zero() {
    crate::tests::init();
    let args = BuildArgs {
        data_path: "/nonexistent/no-such-input.parquet".to_string(),
        out_dir: "/tmp/genefold-dispatch-test".to_string(),
        name: "dispatch_err".to_string(),
        eps: 0.5,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        tau_mode: "median".to_string(),
        normalise: false,
        reduce_dim: false,
        rp_eps: 0.25,
        clustering_seed: Some(3407),
        deterministic: true,
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };

    let err = dispatch(Command::Build(args)).await.unwrap_err();
    assert!(
        matches!(err, AppError::Build(_)),
        "expected AppError::Build, got: {err}"
    );
}

#[test]
fn test_app_error_exit_code_taxonomy() {
    // #35-5: rc=1 generic, rc=3 missing, rc=4 corrupt, rc=5 no-results
    // (rc=2 stays clap's usage error).
    let storage = || StorageError::Invalid("x".to_string());
    assert_eq!(AppError::Build(storage()).exit_code(), 1);
    assert_eq!(AppError::Query(storage()).exit_code(), 1);
    assert_eq!(AppError::Run(storage()).exit_code(), 1);
    assert_eq!(AppError::List(storage()).exit_code(), 1);
    assert_eq!(AppError::MissingDb("no db".into()).exit_code(), 3);
    assert_eq!(AppError::CorruptDb("bad artifacts".into()).exit_code(), 4);
    assert_eq!(AppError::NoResults.exit_code(), 5);
}

#[test]
fn test_run_clap_accepts_db_alias_and_dataset() {
    use crate::cli::Cli;
    use clap::Parser;

    let parsed = Cli::try_parse_from(["genefold", "run", "--db", "./db", "--dataset", "ds_1"])
        .expect("--db alias must parse for run");
    let Command::Run(args) = parsed.cmd else {
        panic!("run subcommand expected");
    };
    assert_eq!(args.repo_dir, "./db");
    assert_eq!(args.dataset.as_deref(), Some("ds_1"));

    let legacy = Cli::try_parse_from(["genefold", "run", "-r", "./db", "--mode", "interactive"])
        .expect("-r must keep working");
    let Command::Run(args) = legacy.cmd else {
        panic!("run subcommand expected");
    };
    assert_eq!(args.repo_dir, "./db");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_dispatch_run_on_missing_db_is_missing_error() {
    init();
    let tmp = tmp_dir("test_dispatch_run_on_missing_db_is_missing_error");
    let empty = tmp.path().join("no_db");

    let err = dispatch(Command::Run(RunArgs {
        repo_dir: empty.to_string_lossy().to_string(),
        dataset: None,
        ..RunArgs::default()
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(err, AppError::MissingDb(_)),
        "run on missing DB must be MissingDb (rc 3), got: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_dispatch_query_on_missing_db_is_missing_error() {
    init();
    let tmp = tmp_dir("test_dispatch_query_on_missing_db_is_missing_error");
    let empty = tmp.path().join("no_db");

    let err = dispatch(Command::Query(crate::cli::QueryArgs {
        data_path: empty.to_string_lossy().to_string(),
        query_vec: Some("[1.0, 2.0]".to_string()),
        query_path: None,
        tau: None,
        dataset: None,
        json: false,
        check: false,
        banded: false,
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(err, AppError::MissingDb(_)),
        "query on missing DB must be MissingDb (rc 3), got: {err}"
    );
}
