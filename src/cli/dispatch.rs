use crate::api::GeneFoldDB;
use crate::cli::Command;
use crate::cli::append::{AppendReport, cmd_append};
use crate::cli::build::cmd_build;
use crate::cli::gc::{GcReport, cmd_gc};
use crate::cli::ingest::{IngestReport, cmd_ingest};
use crate::cli::query::cmd_query;
use crate::cli::remove::{RemoveReport, cmd_remove};
use crate::cli::runner::cmd_run;
use crate::cli::verify::{VerifyReport, cmd_verify, open_db, verify_db};
use crate::persistence::discovery::DatasetSummary;
use crate::persistence::{LanceStorage, StorageError};

/// Successful outcome of a dispatched command.
#[derive(Debug)]
pub enum DispatchOutcome {
    Done,
    Listed(Vec<DatasetSummary>),
    Query(Vec<(usize, f64)>),
    Verify(VerifyReport),
    Append(AppendReport),
    Removed(RemoveReport),
    Ingested(IngestReport),
    Gc(GcReport),
}

/// Top-level CLI failure. Implements `Error`/`Display` so `main` can
/// propagate it and exit non-zero with a readable message.
#[derive(Debug)]
pub enum AppError {
    Build(StorageError),
    Append(StorageError),
    /// `remove` flagging failure (same exit code as append, rc 1).
    Remove(StorageError),
    /// `ingest` failure (bootstrap build or append RMW, rc 1).
    Ingest(StorageError),
    Query(StorageError),
    Run(StorageError),
    List(StorageError),
    Gc(StorageError),
    /// No database/dataset at the given path (exit code 3, #35-5).
    MissingDb(String),
    /// Database exists but artifacts fail to load/validate (exit code 4, #35-5).
    CorruptDb(String),
    /// Query completed but returned no hits (exit code 5, #35-5).
    NoResults,
}

impl AppError {
    /// Exit-code taxonomy (#35-5): 0 ok, 1 generic failure, 2 usage (clap's
    /// own), 3 DB/dataset missing, 4 DB corrupt/partial (P6b), 5 no results.
    pub fn exit_code(&self) -> i32 {
        match self {
            AppError::Build(_)
            | AppError::Append(_)
            | AppError::Remove(_)
            | AppError::Ingest(_)
            | AppError::Query(_)
            | AppError::Run(_)
            | AppError::List(_)
            | AppError::Gc(_) => 1,
            AppError::MissingDb(_) => 3,
            AppError::CorruptDb(_) => 4,
            AppError::NoResults => 5,
        }
    }
}

impl std::fmt::Display for AppError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AppError::Build(e) => write!(f, "build failed: {e}"),
            AppError::Append(e) => write!(f, "append failed: {e}"),
            AppError::Remove(e) => write!(f, "remove failed: {e}"),
            AppError::Ingest(e) => write!(f, "ingest failed: {e}"),
            AppError::Query(e) => write!(f, "query failed: {e}"),
            AppError::Run(e) => write!(f, "run failed: {e}"),
            AppError::List(e) => write!(f, "list failed: {e}"),
            AppError::Gc(e) => write!(f, "gc failed: {e}"),
            AppError::MissingDb(detail) => write!(f, "database missing: {detail}"),
            AppError::CorruptDb(detail) => write!(f, "database corrupt: {detail}"),
            AppError::NoResults => write!(f, "query returned no results"),
        }
    }
}

impl std::error::Error for AppError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AppError::Build(e)
            | AppError::Append(e)
            | AppError::Remove(e)
            | AppError::Ingest(e)
            | AppError::Query(e)
            | AppError::Run(e)
            | AppError::List(e)
            | AppError::Gc(e) => Some(e),
            AppError::MissingDb(_) | AppError::CorruptDb(_) | AppError::NoResults => None,
        }
    }
}

/// Execute a parsed CLI command, propagating failures so the binary
/// can exit non-zero instead of swallowing them.
pub async fn dispatch(cmd: Command) -> Result<DispatchOutcome, AppError> {
    match cmd {
        Command::Build(args) => {
            cmd_build(args).await.map_err(AppError::Build)?;
        }
        Command::Append(args) => {
            let (report, _db) = cmd_append(args).await?;
            return Ok(DispatchOutcome::Append(report));
        }
        Command::Ingest(args) => {
            let (report, _db) = cmd_ingest(args).await?;
            return Ok(DispatchOutcome::Ingested(report));
        }
        Command::Remove(args) => {
            let (report, _db) = cmd_remove(args).await?;
            return Ok(DispatchOutcome::Removed(report));
        }
        Command::Query(args) => {
            if args.check {
                let report = verify_db(&args.data_path, args.dataset.as_deref()).await?;
                println!("db ok: {}", report.name_id);
                return Ok(DispatchOutcome::Verify(report));
            }
            let db: GeneFoldDB<LanceStorage> =
                open_db(&args.data_path, args.dataset.as_deref()).await?;
            let results = cmd_query(db, args).await?;
            return Ok(DispatchOutcome::Query(results));
        }
        Command::Run(args) => {
            cmd_run(args).await?;
        }
        Command::List(args) => {
            let summaries =
                crate::persistence::discovery::list_summaries(std::path::Path::new(&args.db_dir))
                    .await;
            println!("datasets in {}:", args.db_dir);
            for summary in &summaries {
                println!(
                    "  {}  {}x{}  created {}",
                    summary.name_id, summary.nrows, summary.ncols, summary.created_at
                );
            }
            return Ok(DispatchOutcome::Listed(summaries));
        }
        Command::Verify(args) => {
            let report = cmd_verify(args).await?;
            return Ok(DispatchOutcome::Verify(report));
        }
        Command::Gc(args) => {
            let report = cmd_gc(args).await?;
            if report.swept.is_empty() {
                println!("gc: no orphaned artifacts");
            } else {
                let mode = if report.dry_run { " (dry run)" } else { "" };
                println!("gc: {} orphaned artifact set(s){mode}", report.swept.len());
                for stem in &report.swept {
                    println!("  {stem}");
                }
            }
            if report.live_datasets == 0 {
                println!("gc: note — no committed datasets in this directory");
            }
            return Ok(DispatchOutcome::Gc(report));
        }
    }
    Ok(DispatchOutcome::Done)
}
