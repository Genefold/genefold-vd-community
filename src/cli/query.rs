use std::time::Instant;

use anyhow::Result;
use serde::Serialize;

use crate::api::GeneFoldDB;
use crate::cli::QueryArgs;
use crate::cli::dispatch::AppError;
use crate::persistence::LanceStorage;
use crate::persistence::StorageError;

use log::{debug, info};

/// Blend weight default for `s = tau·cosine + (1-tau)·λ-proximity` when the
/// caller omits tau (CLI `query`, REPL `query`, #35-6).
pub const DEFAULT_TAU: f64 = 0.62;

/// Plain-text top-k rendering. The first line is load-bearing: AGENTS.md P1
/// greps `Top result: index=…, score=…` — keep the format stable.
pub fn format_results_plain(results: &[(usize, f64)]) -> String {
    let mut out = String::new();
    for (rank, (index, score)) in results.iter().enumerate() {
        if rank == 0 {
            out.push_str(&format!("Top result: index={index}, score={score:.6}\n"));
        } else {
            out.push_str(&format!(
                "  rank {}: index={}, score={score:.6}\n",
                rank + 1,
                index
            ));
        }
    }
    out
}

#[derive(Serialize)]
struct JsonHit {
    index: usize,
    score: f64,
}

#[derive(Serialize)]
struct JsonOutput<'a> {
    dataset: &'a str,
    n: usize,
    took_ms: f64,
    results: Vec<JsonHit>,
}

/// `--json` rendering: scores, indices, latency — machine-readable stdout.
pub fn format_results_json(results: &[(usize, f64)], took_ms: f64, dataset: &str) -> String {
    serde_json::to_string(&JsonOutput {
        dataset,
        n: results.len(),
        took_ms,
        results: results
            .iter()
            .map(|(index, score)| JsonHit {
                index: *index,
                score: *score,
            })
            .collect(),
    })
    .unwrap_or_else(|e| format!("{{\"error\": \"json encode failed: {e}\"}}"))
}

/// Empty result sets are their own failure class (exit code 5, #35-5).
pub fn ensure_results(results: Vec<(usize, f64)>) -> Result<Vec<(usize, f64)>, AppError> {
    if results.is_empty() {
        Err(AppError::NoResults)
    } else {
        Ok(results)
    }
}

pub async fn cmd_query(
    db: GeneFoldDB<LanceStorage>,
    args: QueryArgs,
) -> Result<Vec<(usize, f64)>, AppError> {
    info!("cmd_query: Starting query operation");

    let Some(query_str) = args.query_vec else {
        return Err(AppError::Query(StorageError::QueryError(
            "Only available pattern is to use `query_vec` for now".to_string(),
        )));
    };

    debug!(
        "cmd_query: Raw query_vec string length: {} bytes",
        query_str.len()
    );
    let q: Vec<f64> =
        serde_json::from_str(&query_str).map_err(|e| AppError::Query(StorageError::Serde(e)))?;
    info!(
        "cmd_query: Successfully parsed query vector with {} dimensions",
        q.len()
    );

    let tau = args.tau.unwrap_or(DEFAULT_TAU);
    let start = Instant::now();
    let results = if args.banded {
        debug!("cmd_query: banded exact search requested (#57-B)");
        db.query_eigen_scored_banded(q, tau)
            .await
            .map_err(AppError::Query)?
    } else {
        db.query_eigen_scored(q, tau)
            .await
            .map_err(AppError::Query)?
    };
    let took_ms = start.elapsed().as_secs_f64() * 1000.0;
    info!(
        "cmd_query: Query completed successfully, returned {} results in {took_ms:.1}ms",
        results.len()
    );

    let results = ensure_results(results)?;

    // Results go to stdout (plain or JSON); logs stay off stdout.
    if args.json {
        println!(
            "{}",
            format_results_json(&results, took_ms, &db.repository.name_id)
        );
    } else {
        print!("{}", format_results_plain(&results));
    }

    Ok(results)
}
