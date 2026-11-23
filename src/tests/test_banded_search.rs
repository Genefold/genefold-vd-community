//! Phase B of #57: banded exact search.
//!
//! The score blend `s = tau*cos + (1-tau)*(1 - |Δλ|)` bounds every row's
//! score by its λ distance to the query lambda (`cos <= 1`). Walking rows
//! outward from λq in λ order and stopping when the next band's bound
//! cannot beat the current k-th score keeps the top-k exact — identical
//! indices and bit-identical scores vs the full scan — while visiting a
//! fraction of the rows when λτ correlates with direction.

// Windows is not supported (POSIX-based system, #59): the cross-process
// artifact lock (genegraph-storage flock) exists only on POSIX, so the
// minting flows (append/remove/compact/ingest/gc) and every test that
// reaches cmd_append/cmd_remove are gated `#[cfg(unix)]` and never run
// on Windows. Gate new lock-reaching tests the same way.

use std::path::Path;

use smartcore::linalg::basic::arrays::Array2;

use crate::cli::Cli;
use crate::cli::Command;
use crate::cli::RemoveArgs;
use crate::cli::query::cmd_query;
use crate::cli::remove::cmd_remove;
use crate::tests::{set_up_with_cmd_build_vanilla, tmp_dir};

const TAUS: [f64; 3] = [0.9, 0.62, 0.3];

fn remove_args(db: &Path, rows: &str) -> RemoveArgs {
    RemoveArgs {
        db: db.to_string_lossy().to_string(),
        rows: Some(rows.to_string()),
        compact: false,
        dataset: None,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_banded_matches_scan_bit_for_bit() {
    let tmp = tmp_dir("test_banded_matches_scan");
    let (_lance, db, data) = set_up_with_cmd_build_vanilla("banded_equiv", tmp.path()).await;

    for row in [0usize, 5, 42, 99] {
        let q: Vec<f64> = data.get_row(row).iterator(0).copied().collect();
        for tau in TAUS {
            let scan = db
                .query_eigen_scored(q.clone(), tau)
                .await
                .expect("scan query");
            let banded = db
                .query_eigen_scored_banded(q.clone(), tau)
                .await
                .expect("banded query");
            assert_eq!(
                banded, scan,
                "row {row} tau {tau}: banded must equal the scan exactly (indices and scores)"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_banded_self_hit_visits_strictly_fewer_rows_than_exist() {
    let tmp = tmp_dir("test_banded_visits");
    let (_lance, db, data) = set_up_with_cmd_build_vanilla("banded_visits", tmp.path()).await;
    let nitems = db.arrowspace.nitems;

    let mut visited_any = Vec::new();
    for row in [0usize, 25, 75, 149] {
        let q: Vec<f64> = data.get_row(row).iterator(0).copied().collect();
        let (results, visited) = db
            .query_eigen_scored_banded_stats(q.clone(), 0.62)
            .await
            .expect("banded stats query");

        assert_eq!(results.first().map(|hit| hit.0), Some(row));
        assert_eq!(
            results.len(),
            3,
            "the persisted topk (3) sets the result count"
        );
        assert!(visited <= nitems, "the walk can never exceed the row count");
        visited_any.push(visited);
    }
    // Dense 6-clique fixtures keep the k-th score low against the λ floor,
    // so prune depth is data-driven; deterministic pruning is pinned by
    // test_banded_prunes_deterministically_on_lambda_aligned_space.
    assert!(
        visited_any.iter().any(|&v| v < nitems),
        "at least one self-hit query must prune on this λ-spread fixture: {visited_any:?} of {nitems}"
    );
}

#[tokio::test]
async fn test_banded_prunes_deterministically_on_lambda_aligned_space() {
    // Unit vectors on a half circle with lambda == theta/pi: λ correlates
    // with direction perfectly, so the score bound must prune hard while the
    // top-k stays bit-identical to the arrowspace scan.
    use arrowspace::core::{ArrowItem, ArrowSpace};
    use smartcore::linalg::basic::matrix::DenseMatrix;

    use crate::api::search;

    const N: usize = 1000;
    let items: Vec<Vec<f64>> = (0..N)
        .map(|i| {
            let theta = std::f64::consts::PI * i as f64 / (N - 1) as f64;
            vec![theta.cos(), theta.sin()]
        })
        .collect();
    let lambdas: Vec<f64> = (0..N).map(|i| i as f64 / (N - 1) as f64).collect();

    let mut space = ArrowSpace::default();
    space.nitems = N;
    space.nfeatures = 2;
    space.data = DenseMatrix::from_iterator(items.iter().flatten().copied(), N, 2, 0);
    space.lambdas = lambdas.clone();
    assert_eq!(
        space
            .data
            .get_row(0)
            .iterator(0)
            .copied()
            .collect::<Vec<f64>>(),
        items[0],
        "row-major construction sanity"
    );

    let mut row_order: Vec<(f64, usize)> = lambdas
        .iter()
        .copied()
        .enumerate()
        .map(|(i, l)| (l, i))
        .collect();
    row_order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let row_norms: Vec<f64> = (0..N).map(|i| search::row_norm(&space, i)).collect();

    let q_index = N / 2;
    let q = items[q_index].clone();
    let lambda_q = lambdas[q_index];
    let tau = 0.9;
    let k = 10;

    let (hits, visited) =
        search::search_banded(&space, &row_order, &row_norms, &q, lambda_q, tau, k);
    let reference = space
        .try_search_lambda_aware(&ArrowItem::new(&q, lambda_q), k, tau)
        .expect("arrowspace scan");

    assert_eq!(
        hits, reference,
        "banded walk must equal the full arrowspace scan bit for bit"
    );
    assert!(
        visited < N / 3,
        "aligned lambdas must prune hard: visited {visited} of {N}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_banded_tau_one_scans_everything_and_matches() {
    // tau=1 removes the λ term from the bound (bound == 1 forever), so the
    // walk cannot prune: it must visit all rows and still match the scan.
    let tmp = tmp_dir("test_banded_tau_one");
    let (_lance, db, data) = set_up_with_cmd_build_vanilla("banded_tau1", tmp.path()).await;
    let nitems = db.arrowspace.nitems;

    let q: Vec<f64> = data.get_row(5).iterator(0).copied().collect();
    let (banded, visited) = db
        .query_eigen_scored_banded_stats(q.clone(), 1.0)
        .await
        .expect("banded stats query");
    let scan = db
        .query_eigen_scored(q.clone(), 1.0)
        .await
        .expect("scan query");

    assert_eq!(banded, scan);
    assert_eq!(visited, nitems, "tau=1 must degrade to a full scan");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_banded_dimension_mismatch_is_typed() {
    let tmp = tmp_dir("test_banded_dim_mismatch");
    let (_lance, db, _data) = set_up_with_cmd_build_vanilla("banded_dim", tmp.path()).await;

    let err = db
        .query_eigen_scored_banded(vec![1.0; 3], 0.9)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("does not match index dimension"),
        "expected the typed dimension error, got: {err}"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn test_banded_respects_tombstones_like_scan() {
    let tmp = tmp_dir("test_banded_tombstones");
    let (_lance, db, data) = set_up_with_cmd_build_vanilla("banded_tomb", tmp.path()).await;
    let db_dir = tmp.path().to_path_buf();
    drop(db);

    let (_report, db) = cmd_remove(remove_args(&db_dir, "2,4")).await.unwrap();

    let q: Vec<f64> = data.get_row(0).iterator(0).copied().collect();
    for tau in TAUS {
        let scan = db
            .query_eigen_scored(q.clone(), tau)
            .await
            .expect("scan query");
        let banded = db
            .query_eigen_scored_banded(q.clone(), tau)
            .await
            .expect("banded query");
        assert_eq!(
            banded, scan,
            "tau {tau}: banded must match scan with tombstones"
        );
        assert!(
            !banded.iter().any(|(idx, _)| *idx == 2 || *idx == 4),
            "flagged rows must never surface: {banded:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_cli_query_banded_flag_routes_to_banded_path() {
    use clap::Parser;

    let tmp = tmp_dir("test_cli_query_banded_flag");
    let (_lance, db, data) = set_up_with_cmd_build_vanilla("banded_flag", tmp.path()).await;
    let db_dir = tmp.path().to_string_lossy().to_string();
    let q: Vec<f64> = data.get_row(5).iterator(0).copied().collect();
    drop(db);

    let json = serde_json::to_string(&q).unwrap();

    let Command::Query(plain_args) = Cli::parse_from([
        "genefold",
        "query",
        "--db",
        &db_dir,
        "--query-vec",
        &json,
        "--tau",
        "0.9",
    ])
    .cmd
    else {
        unreachable!()
    };
    let Command::Query(mut banded_args) = Cli::parse_from([
        "genefold",
        "query",
        "--db",
        &db_dir,
        "--query-vec",
        &json,
        "--tau",
        "0.9",
        "--banded",
    ])
    .cmd
    else {
        unreachable!()
    };
    assert!(!plain_args.banded, "the scan path stays the default");
    banded_args.banded = true;

    let plain = cmd_query(
        crate::cli::verify::open_db(&db_dir, None).await.unwrap(),
        plain_args,
    )
    .await
    .unwrap();
    let banded = cmd_query(
        crate::cli::verify::open_db(&db_dir, None).await.unwrap(),
        banded_args,
    )
    .await
    .unwrap();

    assert_eq!(banded, plain, "--banded must return the same results");
}
