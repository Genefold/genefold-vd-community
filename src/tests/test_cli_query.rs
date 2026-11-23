//! #35-2 / #35-6: query prints top-k to stdout (plain + `--json`), the
//! blend weight is `--tau`, and empty result sets map to a typed NoResults.

use clap::Parser;

use crate::cli::dispatch::{AppError, DispatchOutcome, dispatch};
use crate::cli::query::{ensure_results, format_results_json, format_results_plain};
use crate::cli::{Cli, Command, QueryArgs};
use crate::tests::{set_up_with_cmd_build_vanilla, tmp_dir};

#[test]
fn test_format_results_plain_keeps_p1_grep_contract() {
    let text = format_results_plain(&[(0, 1.0), (3, 0.5)]);
    let mut lines = text.lines();
    let first = lines.next().expect("first line");
    assert_eq!(
        first, "Top result: index=0, score=1.000000",
        "P1's `grep 'Top result: index=… score=…'` contract must hold"
    );
    let second = lines.next().expect("second line");
    assert!(
        second.contains("index=3") && second.contains("score=0.500000"),
        "rank lines must carry index and score, got: {second}"
    );
}

#[test]
fn test_format_results_json_round_trips() {
    let text = format_results_json(&[(0, 1.0), (3, 0.5)], 12.5, "ds_x");
    let v: serde_json::Value = serde_json::from_str(&text).expect("valid JSON on stdout");
    assert_eq!(v["n"], 2);
    assert_eq!(v["dataset"], "ds_x");
    assert_eq!(v["took_ms"], 12.5);
    assert_eq!(v["results"][0]["index"], 0);
    assert_eq!(v["results"][0]["score"], 1.0);
    assert_eq!(v["results"][1]["index"], 3);
}

#[test]
fn test_ensure_results_empty_maps_to_no_results() {
    let err = ensure_results(Vec::new()).unwrap_err();
    assert!(
        matches!(err, AppError::NoResults),
        "empty results must be NoResults (rc 5), got: {err}"
    );
    let kept = ensure_results(vec![(1, 0.5)]).expect("non-empty passes through");
    assert_eq!(kept, vec![(1, 0.5)]);
}

#[test]
fn test_query_clap_accepts_db_tau_and_legacy_aliases() {
    let parsed = Cli::try_parse_from([
        "genefold",
        "query",
        "--db",
        "./db",
        "--tau",
        "0.7",
        "--query-vec",
        "[1.0]",
    ])
    .expect("--db/--tau must parse");
    let Command::Query(args) = parsed.cmd else {
        panic!("query subcommand expected");
    };
    assert_eq!(args.data_path, "./db");
    assert_eq!(args.tau, Some(0.7));

    let legacy = Cli::try_parse_from([
        "genefold",
        "query",
        "--data-path",
        "./db",
        "--alpha",
        "0.7",
        "--query-vec",
        "[1.0]",
    ])
    .expect("--data-path/--alpha must keep parsing as aliases");
    let Command::Query(args) = legacy.cmd else {
        panic!("query subcommand expected");
    };
    assert_eq!(args.tau, Some(0.7));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_dispatch_query_returns_scored_results() {
    let tmp = tmp_dir("test_dispatch_query_returns_scored_results");
    let (_, db, data) = set_up_with_cmd_build_vanilla("query_scored", tmp.path()).await;

    use smartcore::linalg::basic::arrays::Array2;
    let q: Vec<f64> = data.get_row(0).iterator(0).copied().collect();
    let q_json = serde_json::to_string(&q).unwrap();
    drop(db);

    let outcome = dispatch(Command::Query(QueryArgs {
        data_path: tmp.path().to_string_lossy().to_string(),
        query_vec: Some(q_json),
        query_path: None,
        tau: Some(0.9),
        dataset: None,
        json: false,
        check: false,
        banded: false,
    }))
    .await
    .expect("query dispatch must succeed");

    let DispatchOutcome::Query(results) = outcome else {
        panic!("query dispatch must return Query outcome");
    };
    assert!(!results.is_empty(), "self-query must return results");
    assert_eq!(results[0].0, 0, "self item ranks first");
    for pair in results.windows(2) {
        assert!(
            pair[0].1 >= pair[1].1,
            "results must be sorted by score descending: {results:?}"
        );
    }
}
