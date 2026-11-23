//! #52: `genefold ingest` — bulk-store records from a file
//! (bootstrap-or-append).
//!
//! The common ingest loop — "I have a file of records, put them in the
//! store" — should not require choosing the verb up front. `ingest` probes
//! the `--db` directory and auto-selects:
//!
//! - **Bootstrap**: no dataset exists → the canonical build over the file
//!   (builder pins #33-A apply as always).
//! - **Append**: a dataset exists (latest, or `--dataset <id>` selected) →
//!   every record goes through the existing transactional append RMW — λτ
//!   vs the current Laplacian, recompute gate, artifacts-first commit
//!   pointer, `{logical}_metadata.lock`, GC keep-2.
//!
//! `--create-only` / `--append-only` guard against surprise mode selection.
//! Typed errors are reused wholesale: empty file, dimension mismatch,
//! degenerate λτ, lock contention — no new failure modes.

use std::path::Path;

use anyhow::Result;
use log::info;
use smartcore::linalg::basic::arrays::Array;

use crate::api::GeneFoldDB;
use crate::cli::append::cmd_append;
use crate::cli::build::cmd_build;
use crate::cli::dispatch::AppError;
use crate::cli::{AppendArgs, BuildArgs, IngestArgs};
use crate::persistence::discovery::{self, DiscoveryError};
use crate::persistence::{LanceStorage, StorageBackend, StorageError, absolute_base};

/// Which verb `ingest` executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestMode {
    /// No dataset existed: the canonical build minted a fresh dataset.
    Bootstrapped,
    /// A dataset existed: the transactional append minted a generation.
    Appended,
}

/// Summary of one `ingest` invocation.
#[derive(Debug, Clone)]
pub struct IngestReport {
    pub mode: IngestMode,
    pub name_id: String,
    pub nrows: usize,
    /// Records stored by this invocation (all rows on bootstrap).
    pub added: usize,
    /// Generation of the resolved dataset (0 for a bootstrap build).
    pub generation: u64,
    /// True when the spectrum was rebuilt (always on bootstrap).
    pub recomputed: bool,
}

/// Every `StorageError` surfacing inside `cmd_ingest` is an ingest failure
/// (rc 1), reported as "ingest failed".
fn ingest_err(e: StorageError) -> AppError {
    AppError::Ingest(e)
}

/// Map the append RMW's typed errors onto the ingest surface: storage
/// failures become `AppError::Ingest` (rc 1); missing/corrupt DB states
/// keep their taxonomy (rc 3 / rc 4).
fn map_append_err(e: AppError) -> AppError {
    match e {
        AppError::Append(se) => AppError::Ingest(se),
        other => other,
    }
}

/// `genefold ingest --vectors <file> --db <dir> [--name <dataset>]`.
///
/// Mode selection is a cheap discovery probe (metadata reads only); the
/// authoritative open happens inside the chosen verb (the append RMW runs
/// under the cross-process lock, the build mints a fresh dataset id).
pub async fn cmd_ingest(
    args: IngestArgs,
) -> Result<(IngestReport, GeneFoldDB<LanceStorage>), AppError> {
    // Uniform empty-file guard for both modes: the append RMW checks it too,
    // but the bootstrap build would fail deep in the lance writer with a
    // confusing message. A typed "no records" is the contract.
    let probe_data = LanceStorage::new(absolute_base(&args.db), "ingest_probe".to_string())
        .map_err(ingest_err)?
        .load_dense_from_file(Path::new(&args.vectors))
        .await
        .map_err(ingest_err)?;
    if probe_data.shape().0 == 0 {
        return Err(ingest_err(StorageError::Invalid(format!(
            "no records in {}",
            args.vectors
        ))));
    }

    let base = absolute_base(&args.db);
    match discovery::resolve(Path::new(&base), args.dataset.as_deref()).await {
        Ok(summary) => {
            if args.create_only {
                return Err(ingest_err(StorageError::Invalid(format!(
                    "dataset already exists: {} (use ingest without --create-only to append)",
                    summary.name_id
                ))));
            }
            info!(
                "ingest: appending {} records to existing dataset",
                args.vectors
            );
            let append_args = AppendArgs {
                db: args.db.clone(),
                data_path: args.vectors.clone(),
                recompute: args.recompute,
                recompute_strategy: args.recompute_strategy,
                recompute_ratio: args.recompute_ratio,
                allow_degenerate: args.allow_degenerate,
                dataset: args.dataset.clone(),
            };
            let (report, db) = cmd_append(append_args).await.map_err(map_append_err)?;
            let ingest_report = IngestReport {
                mode: IngestMode::Appended,
                name_id: report.name_id.clone(),
                nrows: report.nrows,
                added: report.added,
                generation: db.repository.generation,
                recomputed: report.recomputed,
            };
            println!(
                "ingested {} records into {}: nrows {} (generation {})",
                report.added, report.name_id, report.nrows, db.repository.generation
            );
            Ok((ingest_report, db))
        }
        Err(DiscoveryError::Missing(_)) => {
            if args.append_only {
                return Err(ingest_err(StorageError::Invalid(format!(
                    "no dataset to append to in {} (use ingest without --append-only to bootstrap)",
                    base
                ))));
            }
            info!("ingest: no dataset in {} — bootstrapping a build", base);
            let build_args = BuildArgs {
                data_path: args.vectors.clone(),
                out_dir: args.db.clone(),
                name: args.name.clone(),
                eps: args.eps,
                k: args.k,
                topk: args.topk,
                p: args.p,
                sigma: args.sigma,
                normalise: args.normalise,
                tau_mode: args.tau_mode.clone(),
                reduce_dim: false,
                rp_eps: 0.1,
                clustering_seed: args.clustering_seed,
                deterministic: args.deterministic,
                recompute_strategy: args
                    .recompute_strategy
                    .as_deref()
                    .map(|parts| {
                        parts
                            .join(" ")
                            .parse::<crate::persistence::params::RecomputeStrategy>()
                            .map_err(|e| ingest_err(StorageError::Invalid(e)))
                    })
                    .transpose()?
                    .unwrap_or_default(),
            };
            let db = cmd_build(build_args).await.map_err(AppError::Ingest)?;
            let nrows = db.repository.nrows;
            let name_id = db.repository.name_id.clone();
            let ingest_report = IngestReport {
                mode: IngestMode::Bootstrapped,
                name_id: name_id.clone(),
                nrows,
                added: nrows,
                generation: 0,
                recomputed: true,
            };
            println!("ingested {nrows} records: bootstrapped dataset {name_id} ({nrows} rows)");
            Ok((ingest_report, db))
        }
        // DatasetNotFound (rc 3) and Unreadable (rc 4) keep their taxonomy:
        // a corrupt directory must not be silently bootstrapped over.
        Err(e) => Err(AppError::from(e)),
    }
}
