pub mod append;
pub mod build;
pub mod dispatch;
pub mod gc;
pub mod helpers;
pub mod ingest;
pub mod query;
pub mod remove;
pub mod runner;
pub mod verify;

use clap::{Args, Parser, Subcommand};

use crate::persistence::params::{RecomputeStrategy, parse_recompute_strategy};

#[derive(Parser)]
#[command(
    name = "genefold_vd",
    version,
    about = "ArrowSpace-powered spectral vector datastore"
)]
pub struct Cli {
    #[command(subcommand)]
    pub cmd: Command,
    #[command(flatten)]
    pub verbosity: clap_verbosity_flag::Verbosity,
}

#[derive(Subcommand)]
pub enum Command {
    Build(BuildArgs),
    Append(AppendArgs),
    /// Bulk-store records from a file: bootstraps an empty directory,
    /// appends to an existing dataset (#52)
    Ingest(IngestArgs),
    /// Flag records removed (soft delete): mints a generation whose
    /// metadata carries the tombstone list; queries filter flagged rows
    Remove(RemoveArgs),
    Query(QueryArgs),
    Run(RunArgs),
    /// List datasets under a database directory (#35-3)
    List(ListArgs),
    /// Verify a database: artifacts load (P6b) and reads never mutate (P5) (#35-1)
    Verify(VerifyArgs),
    /// Sweep orphaned artifact sets (no metadata anywhere) from a database dir
    Gc(GcArgs),
}

/// `genefold append --db <dir> --data-path <new.parquet>` (#33): append records
/// with λτ computed against the current Laplacian; the full spectrum
/// recomputes only when the accrual gate trips.
#[derive(Args)]
pub struct AppendArgs {
    /// Directory containing the seeded database to append to
    #[arg(long)]
    pub db: String,

    /// New records (parquet or lance; same feature count as the index)
    #[arg(long)]
    pub data_path: String,

    /// Force a full Laplacian/spectrum recompute after appending (the
    /// `manual` strategy's trigger; `--force-recompute` is the legacy alias)
    #[arg(long, alias = "force-recompute", default_value_t = false)]
    pub recompute: bool,

    /// Recompute strategy override for this invocation (#37): `ratio <f>`,
    /// `count <n>`, or `manual` (e.g. `--recompute-strategy count 100`).
    /// Defaults to the strategy the dataset was built with.
    #[arg(long, num_args = 1..=2)]
    pub recompute_strategy: Option<Vec<String>>,

    /// Legacy: recompute when pending rows reach this fraction of the
    /// committed size (0 recomputes on every append; default 0.1 = 10%
    /// growth). Prefer `--recompute-strategy ratio <f>`.
    #[arg(long, default_value_t = 0.1)]
    pub recompute_ratio: f64,

    /// Store records whose λτ is degenerate (~0) instead of failing
    #[arg(long, default_value_t = false)]
    pub allow_degenerate: bool,

    /// Explicit dataset name_id when the directory holds several (#35-3)
    #[arg(long)]
    pub dataset: Option<String>,
}

/// `genefold ingest --vectors <file> --db <dir>` (#52): bulk-store records
/// from a file without choosing the verb up front. An empty `--db` directory
/// bootstraps the canonical build; an existing dataset appends through the
/// transactional generation protocol (λτ per row, recompute gate, artifacts
/// first, `{logical}_metadata.lock`, GC keep-2). `--create-only` /
/// `--append-only` guard against surprise mode selection.
#[derive(Args)]
pub struct IngestArgs {
    /// File of records to ingest (parquet or lance; `vector` FSL or wide
    /// `col_*` layouts — the same loaders as build/append)
    #[arg(long, alias = "data-path")]
    pub vectors: String,

    /// Directory containing the database: bootstraps a new dataset when
    /// empty, appends to the resolved dataset otherwise
    #[arg(long)]
    pub db: String,

    /// Logical dataset name for a bootstrap build (default "genefold")
    #[arg(long, default_value = "genefold")]
    pub name: String,

    // Shared append flags (pass through to the append RMW)
    /// Force a full Laplacian/spectrum recompute after appending (the
    /// `manual` strategy's trigger; `--force-recompute` is the legacy alias)
    #[arg(long, alias = "force-recompute", default_value_t = false)]
    pub recompute: bool,

    /// Recompute strategy override for this invocation (#37): `ratio <f>`,
    /// `count <n>`, or `manual` (e.g. `--recompute-strategy count 100`).
    /// Defaults to the strategy the dataset was built with.
    #[arg(long, num_args = 1..=2)]
    pub recompute_strategy: Option<Vec<String>>,

    /// Legacy: recompute when pending rows reach this fraction of the
    /// committed size (0 recomputes on every append; default 0.1 = 10%
    /// growth). Prefer `--recompute-strategy ratio <f>`.
    #[arg(long, default_value_t = 0.1)]
    pub recompute_ratio: f64,

    /// Store records whose λτ is degenerate (~0) instead of failing
    #[arg(long, default_value_t = false)]
    pub allow_degenerate: bool,

    /// Explicit dataset name_id when the directory holds several (#35-3)
    #[arg(long)]
    pub dataset: Option<String>,

    // Mode guards
    /// Fail instead of appending when a dataset already exists
    #[arg(long, default_value_t = false, conflicts_with = "append_only")]
    pub create_only: bool,

    /// Fail instead of bootstrapping when no dataset exists
    #[arg(long, default_value_t = false)]
    pub append_only: bool,

    // Bootstrap build knobs (the canonical build; #33-A pins apply)
    #[arg(long, default_value_t = 0.5)]
    pub eps: f64,
    #[arg(long, default_value_t = 12)]
    pub k: usize,
    #[arg(long)]
    pub topk: Option<usize>,
    #[arg(long, default_value_t = 2.0)]
    pub p: f64,
    #[arg(long)]
    pub sigma: Option<f64>,
    #[arg(long, default_value_t = false)]
    pub normalise: bool,
    #[arg(long, default_value = "median")]
    pub tau_mode: String,
    #[arg(long)]
    pub clustering_seed: Option<u64>,
    #[arg(long, default_value_t = false)]
    pub deterministic: bool,
}

/// `genefold remove --db <dir> --rows 3,7,10-12 [--compact]`: flag records
/// removed (soft delete). Rows stay physically present; the new generation's
/// metadata carries the tombstone list and the query path filters it.
/// `--compact` instead physically drops tombstoned rows by rebuilding the
/// spectrum over live rows only (#50) — `--rows` becomes optional (compact
/// existing tombstones only). Vacuum-style: indices renumber.
#[derive(Args)]
pub struct RemoveArgs {
    /// Directory containing the seeded database to flag records in
    #[arg(long)]
    pub db: String,

    /// Comma-separated 0-based row indices and inclusive ranges (e.g. `3,7,10-12`).
    /// Required unless `--compact` (which may run without new flags,
    /// vacuuming existing tombstones).
    #[arg(long, required_unless_present = "compact")]
    pub rows: Option<String>,

    /// Physically drop tombstoned rows by rebuilding the spectrum over live
    /// rows only (#50): `removed` resets to empty and row indices renumber.
    #[arg(long, default_value_t = false)]
    pub compact: bool,

    /// Explicit dataset name_id when the directory holds several (#35-3)
    #[arg(long)]
    pub dataset: Option<String>,
}

/// `genefold list <db-dir>`: enumerate datasets deterministically (#35-3).
#[derive(Args)]
pub struct ListArgs {
    /// Directory containing one or more seeded datasets
    pub db_dir: String,
}

/// `genefold verify <db-dir>`: protocol invariants as a command (#35-1).
#[derive(Args)]
pub struct VerifyArgs {
    /// Directory containing the seeded database
    pub db_dir: String,

    /// Explicit dataset name_id (see `genefold list`)
    #[arg(long)]
    pub dataset: Option<String>,
}

/// `genefold gc <db-dir>`: sweep orphaned artifact sets (#42 prep).
#[derive(Args)]
pub struct GcArgs {
    /// Directory containing one or more seeded datasets
    pub db_dir: String,

    /// Report what would be swept without deleting anything
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
}

#[derive(Args)]
pub struct BuildArgs {
    /// Path for the directory where the database has been
    /// seeded or where it will be seeded
    #[arg(long)]
    pub data_path: String,

    /// Output directory for persisted artifacts (data + metadata)
    #[arg(long, default_value = "./.storage-genefold")]
    pub out_dir: String,

    /// Checkpoint logical name
    #[arg(long, default_value = "genefold")]
    pub name: String,

    // ArrowSpaceBuilder knobs (expose as needed)
    #[arg(long, default_value_t = 0.5)]
    pub eps: f64,
    #[arg(long, default_value_t = 12)]
    pub k: usize,
    #[arg(long)]
    pub topk: Option<usize>,
    #[arg(long, default_value_t = 2.0)]
    pub p: f64,
    #[arg(long)]
    pub sigma: Option<f64>,
    #[arg(long, default_value_t = false)]
    pub normalise: bool,
    // Synthesis (TauMode)
    #[arg(long, default_value = "median")]
    pub tau_mode: String,

    // Random projection for high-D (inert since 0.40: #33 pins dims
    // reduction off; the flag parses for backward compatibility)
    #[arg(long, default_value_t = false)]
    pub reduce_dim: bool,
    #[arg(long, default_value_t = 0.25)]
    pub rp_eps: f64,

    // Clustering
    #[arg(long)]
    /// randomness seed applied to clustering and other
    /// randomness-dependant operations
    pub clustering_seed: Option<u64>,

    // Determinism
    #[arg(long, default_value_t = false)]
    pub deterministic: bool,

    /// Recompute strategy persisted for later appends (#37): `ratio <f>`,
    /// `count <n>`, or `manual` (default `ratio 0.1`)
    #[arg(long, value_parser = parse_recompute_strategy, default_value = "ratio 0.1")]
    pub recompute_strategy: RecomputeStrategy,
}

#[derive(Args)]
pub struct QueryArgs {
    /// Directory for the database files previously seeded
    /// First run cmd_build() on your original parquet or lance dataset to seed
    /// a new database
    #[arg(long, alias = "db")]
    pub data_path: String,

    /// Query as inline JSON array: e.g. '[1.0,2.0,3.0]'
    #[arg(long)]
    pub query_vec: Option<String>,

    /// Query from parquet (DenseMatrix 1 x F)
    #[arg(long)]
    pub query_path: Option<String>,

    /// tau in s = tau·cosine + (1-tau)·λ proximity; tau=1 recovers cosine-equivalent
    /// used only on EigenMaps, default is 0.62 (#35-6; arrowspace calls this
    /// weight "alpha" in its Rust API — same semantics, CLI name is tau)
    #[arg(long, alias = "alpha")]
    pub tau: Option<f64>,

    /// Explicit dataset name_id when the directory holds several (#35-3)
    #[arg(long)]
    pub dataset: Option<String>,

    /// Emit results as JSON (indices, scores, latency) (#35-2)
    #[arg(long, default_value_t = false)]
    pub json: bool,

    /// Use banded exact search (prune on the lambda-distance bound;
    /// identical top-k, fewer rows scored) (#57-B prototype)
    #[arg(long, default_value_t = false)]
    pub banded: bool,

    /// Validate the DB (spawn + artifacts) without scoring a query (#35-1)
    #[arg(long, default_value_t = false)]
    pub check: bool,
}

/// Arguments for running the GeneFold database server
#[derive(Parser, Debug, Clone)]
pub struct RunArgs {
    /// Mode: 'server' for network server, 'interactive' for REPL
    #[arg(long, default_value = "interactive")]
    pub mode: String,

    /// Repository directory containing the dataset (`--db` alias, #35-4)
    #[arg(long, short = 'r', alias = "db")]
    pub repo_dir: String,

    /// Explicit dataset name_id when the directory holds several (#35-3)
    #[arg(long)]
    pub dataset: Option<String>,

    /// Host address to bind server (server mode only)
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// Port to bind server (server mode only)
    #[arg(long, default_value = "8080")]
    pub port: u16,

    /// Number of worker threads for query processing
    #[arg(long, default_value = "4")]
    pub workers: usize,

    /// Maximum number of concurrent connections (server mode)
    #[arg(long, default_value = "100")]
    pub max_connections: usize,

    /// Request timeout in seconds
    #[arg(long, default_value = "30")]
    pub timeout: u64,

    /// Enable metrics collection
    #[arg(long)]
    pub metrics: bool,

    /// Metrics export port (if metrics enabled)
    #[arg(long, default_value = "9090")]
    pub metrics_port: u16,
}

impl Default for RunArgs {
    fn default() -> Self {
        Self {
            mode: "interactive".to_string(),
            repo_dir: ".".to_string(),
            dataset: None,
            host: "127.0.0.1".to_string(),
            port: 8080,
            workers: 4,
            max_connections: 100,
            timeout: 30,
            metrics: false,
            metrics_port: 9090,
        }
    }
}
