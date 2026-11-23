//! #33 / #93: `genefold append` — append records to a built DB as a
//! transactional artifact generation (RFC #81-P5, duva-style commit).
//!
//! Mechanics:
//! 1. Open the committed DB (typed discovery errors) and load the new records.
//! 2. Compute each new row's λτ against the **current** Laplacian — the same
//!    machinery the query path uses (`try_prepare_query_item`).
//! 3. Mint the next generation `{logical}__g{N+1}`: all four artifacts are
//!    written fresh and immutably (never overwritten in place).
//! 4. Commit by atomically publishing the generation's metadata file
//!    (tmp + fsync + rename). The metadata is the single commit pointer: a
//!    crash before it lands leaves the previous generation fully queryable
//!    and the orphan invisible; a crash after leaves a complete new state.
//!    Re-running the same append sweeps the orphan and applies the batch
//!    exactly once.
//! 5. Recompute the full Laplacian + spectrum when the accrual gate trips
//!    (`--recompute-ratio`, `--force-recompute`); below the gate the graph
//!    artifacts are copied into the new generation unchanged and the
//!    accumulated rows are absorbed by the next recompute.
//! 6. GC keeps the last two committed generations; the superseded legacy
//!    (unsuffixed) build set and orphaned artifact sets are swept.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use arrowspace::builder::{ArrowSpaceBuilder, PipelineKind};
use arrowspace::error::ArrowSpaceError;
use arrowspace::sampling::SamplerType;
use genegraph_storage::commit::try_with_metadata_file_lock;
use log::{debug, info, warn};
use smartcore::linalg::basic::arrays::{Array, Array2};
use smartcore::linalg::basic::matrix::DenseMatrix;
use sprs::CsMat;

use crate::api::GeneFoldDB;
use crate::cli::AppendArgs;
use crate::cli::dispatch::AppError;
use crate::cli::verify::open_db;
use crate::persistence::params::{AspaceConfig, BuilderConfig, RecomputeStrategy};
use crate::persistence::{
    ArtifactStore, FileInfo, LanceStorage, StorageBackend, StorageError, absolute_base, discovery,
    generations, save_metadata_json,
};

/// Summary of one `append` invocation.
#[derive(Debug, Clone)]
pub struct AppendReport {
    pub name_id: String,
    pub added: usize,
    pub nrows: usize,
    /// Rows appended since the last full recompute (including this call).
    pub appended_since_recompute: usize,
    /// Pending-row count that trips the recompute gate, if the strategy has
    /// one (`Manual` has no automatic gate).
    pub recompute_threshold: Option<usize>,
    /// The strategy this invocation resolved to (CLI override > persisted).
    pub strategy: RecomputeStrategy,
    pub recomputed: bool,
}

/// Concatenate two matrices row-wise (layout-agnostic via `get_row`).
pub(crate) fn combine_matrices(
    old: &DenseMatrix<f64>,
    new: &DenseMatrix<f64>,
) -> Result<DenseMatrix<f64>, StorageError> {
    let (n0, f0) = old.shape();
    let (n1, f1) = new.shape();
    if f0 != f1 {
        return Err(StorageError::Invalid(format!(
            "feature count mismatch: index has {} features, new records have {}",
            f0, f1
        )));
    }
    let mut rows = Vec::with_capacity(n0 + n1);
    for i in 0..n0 {
        rows.push(old.get_row(i).iterator(0).copied().collect::<Vec<f64>>());
    }
    for i in 0..n1 {
        rows.push(new.get_row(i).iterator(0).copied().collect::<Vec<f64>>());
    }
    DenseMatrix::from_2d_vec(&rows)
        .map_err(|e| StorageError::Invalid(format!("failed to combine matrices: {e}")))
}

/// Builder reconstructed from the persisted typed config with the #33-A
/// pins re-applied. The recompute machinery of the gate-tripped append and
/// of `remove --compact` (#50) — no new spectral code at either call site.
pub(crate) fn rebuild_builder(config: &BuilderConfig) -> ArrowSpaceBuilder {
    // Reconstruct from the persisted typed config, then re-apply the #33-A
    // pins (sampling 1.0, dims reduction off) regardless of legacy metadata.
    let mut builder = ArrowSpaceBuilder::new()
        .with_lambda_graph(
            config.graph.eps,
            config.graph.k,
            config.graph.topk,
            config.graph.p,
            config.graph.sigma,
        )
        .with_synthesis(config.synthesis)
        .with_normalisation(config.graph.normalise)
        .with_inline_sampling(Some(SamplerType::Simple(1.0)))
        .with_dims_reduction(false, None);
    match config.clustering_seed {
        Some(seed) => {
            builder = builder.with_seed(seed);
        }
        None => {
            if config.deterministic_clustering {
                builder = builder.with_seed(42);
            }
        }
    }
    builder
}

/// Files registry of a generation: every artifact lives at the generation's
/// own path, so the registry is rebuilt rather than patched. Canonical
/// collection filetypes (RFC #81-P1) plus the P4 `graph` linkage on
/// rawinput (#46).
pub(crate) fn registry_for(
    staging: &LanceStorage,
    adjacency: &CsMat<f64>,
    laplacian: &CsMat<f64>,
    nrows: usize,
    lambdas_len: usize,
    ncols: usize,
) -> Result<HashMap<String, FileInfo>, StorageError> {
    let mut files = HashMap::new();
    for (key, format, rows, cols, nnz) in [
        ("rawinput", "vectors", nrows, ncols, None),
        (
            "adjacency",
            "graph",
            adjacency.rows(),
            adjacency.cols(),
            Some(adjacency.nnz()),
        ),
        (
            "laplacian",
            "graph",
            laplacian.rows(),
            laplacian.cols(),
            Some(laplacian.nnz()),
        ),
        ("lambdas", "vector", lambdas_len, 1, None),
    ] {
        let path = staging.file_path(key);
        let mut info = FileInfo::new(
            path.to_str().unwrap_or_default().to_string(),
            format,
            (rows, cols),
            nnz,
            None,
        )?;
        if key == "rawinput" {
            info.properties
                .insert("graph".to_string(), "laplacian".to_string());
        }
        files.insert(key.to_string(), info);
    }
    Ok(files)
}

/// GC (best-effort): keep the last `keep` committed generations, sweep
/// orphaned artifact sets (pre-commit crash residue) and the superseded
/// legacy (unsuffixed) build set once it falls out of the window.
pub(crate) async fn gc_generations(base: &str, logical: &str, current: u64, keep: usize) {
    let base_path = Path::new(base);
    let committed = match generations::list_generations(base_path, logical).await {
        Ok(c) => c,
        Err(e) => {
            warn!("append GC: generation listing failed: {e}");
            return;
        }
    };
    for g in &committed {
        // Saturating: keep=0 means "nothing older than the current
        // generation" — `keep - 1` must not wrap (hazard 11, #45).
        if g.generation + (keep as u64).saturating_sub(1) < current
            && let Err(e) = generations::delete_generation(base_path, logical, g.generation).await
        {
            warn!(
                "append GC: could not delete generation {}: {e}",
                g.generation
            );
        }
    }
    let committed_set: std::collections::HashSet<u64> =
        committed.iter().map(|g| g.generation).collect();
    if let Ok(artifact_gens) = generations::list_artifact_generations(base_path, logical).await {
        for orphan_gen in artifact_gens {
            if orphan_gen != current
                && !committed_set.contains(&orphan_gen)
                && let Err(e) = generations::delete_generation(base_path, logical, orphan_gen).await
            {
                warn!("append GC: could not sweep orphan generation {orphan_gen}: {e}");
            }
        }
    }
    // The unsuffixed build set is generation 0; it leaves the window at the
    // same point a committed gen 0 would.
    if current >= keep as u64 {
        let legacy_md = base_path.join(format!("{logical}_metadata.json"));
        if legacy_md.is_file() {
            match crate::persistence::ArrowSpaceMetadata::read(legacy_md.clone()).await {
                Ok(legacy) => {
                    for info in legacy.files.values() {
                        let p = Path::new(&info.filename);
                        if p.is_dir() {
                            let _ = tokio::fs::remove_dir_all(p).await;
                        } else {
                            let _ = tokio::fs::remove_file(p).await;
                        }
                    }
                    let _ = tokio::fs::remove_file(&legacy_md).await;
                }
                Err(e) => {
                    warn!("append GC: legacy build set left in place (unreadable metadata): {e}")
                }
            }
        }
    }
}

/// Every `StorageError` surfacing inside `cmd_append`/`cmd_remove` is an
/// append/flagging failure (rc 1).
pub(crate) fn add_err(e: StorageError) -> AppError {
    AppError::Append(e)
}

/// Replace the staging metadata's counter Arcs with fresh ones carrying the
/// same values (hazard 9, #45 WI5). The repository clone `cmd_append` works
/// from shares its `Arc<AtomicUsize>` counters with the live db; mutating
/// the staging counters before the commit would diverge the in-memory db if
/// the commit fails. Fresh Arcs keep a failed commit side-effect-free.
pub(crate) fn detach_counters(md: &mut crate::persistence::ArrowSpaceMetadata) {
    md.appended_since_recompute = Arc::new(AtomicUsize::new(
        md.appended_since_recompute.load(Ordering::SeqCst),
    ));
    md.recompute_count = Arc::new(AtomicUsize::new(md.recompute_count.load(Ordering::SeqCst)));
}

/// `genefold append --db <dir> --data-path <new.parquet>`.
///
/// Returns the report and the updated in-process DB (immediately queryable).
///
/// # Cross-process append lock — the blessed upstream convention (#45 WI1, #49)
///
/// The whole read-modify-write — open → mint → stage → commit → GC — runs
/// inside [`try_with_metadata_file_lock`]: the advisory flock is held across
/// the entire awaited cycle and acquisition is non-blocking, so
/// cross-process contention surfaces immediately as
/// `StorageError::LockWouldBlock` — mapped here to the typed rc-1 error
/// naming the lock file (the #45 locked fail-fast decision, pinned by the
/// contention and racing specs in-process and in the process harness).
/// Without the lock, two appends mint the same `g{N+1}` from the same
/// snapshot and the pre-mint sweep of one deletes the other's in-flight
/// artifacts (a mixed-artifact commit).
///
/// The rendezvous file is `{base}/{logical}_metadata.lock`, resolved through
/// the blessed `lock_file_for_metadata` derivation (`{metadata-stem}.lock`)
/// from the logical dataset's canonical metadata name `{logical}_metadata.json`
/// — a name that need not exist (the lock file is created on demand), is
/// keyed on the stable **logical** name, spans generation minting, and never
/// collides with any generation's `{logical}__g{N}_metadata.lock`. The cycle
/// additionally runs under the commit actor for the same path (in-process
/// serialization, #100). The lock file is a rendezvous point, not a commit
/// artifact: created on demand and left in place.
pub async fn cmd_append(
    args: AppendArgs,
) -> Result<(AppendReport, GeneFoldDB<LanceStorage>), AppError> {
    if !(args.recompute_ratio.is_finite() && args.recompute_ratio >= 0.0) {
        return Err(AppError::Append(StorageError::Invalid(format!(
            "--recompute-ratio must be a finite value >= 0, got {}",
            args.recompute_ratio
        ))));
    }

    // Cheap discovery probe (metadata reads only) to learn the logical
    // dataset name for the append lock; the authoritative snapshot open
    // happens under the lock below.
    let base_dir = absolute_base(&args.db);
    let probe = discovery::resolve(Path::new(&base_dir), args.dataset.as_deref())
        .await
        .map_err(AppError::from)?;
    let lock_logical = generations::logical_name(&probe.name_id).to_string();

    // The blessed derivation from the logical dataset's canonical metadata
    // name: `{metadata-stem}.lock` → `{logical}_metadata.lock`. The file
    // need not exist (rendezvous point); the logical name keys the lock so
    // exclusion spans generation minting.
    let pseudo_metadata = Path::new(&base_dir).join(format!("{lock_logical}_metadata.json"));
    let rmw = move || async move {
        // The AppError result travels inside the StorageResult: the outer
        // error is reserved for lock/actor infrastructure failures.
        Ok::<_, StorageError>(run_append_rmw(args, lock_logical).await)
    };
    match try_with_metadata_file_lock(&pseudo_metadata, rmw).await {
        Ok(Ok(pair)) => Ok(pair),
        Ok(Err(e)) => Err(e),
        Err(StorageError::LockWouldBlock { path }) => {
            Err(AppError::Append(StorageError::InvalidState(format!(
                "another append is in flight: lock {} is held",
                path.display()
            ))))
        }
        Err(e) => Err(add_err(e)),
    }
}

/// The append read-modify-write proper: open → mint → stage → commit → GC.
/// Runs under the cross-process append lock and the commit actor
/// (see [`cmd_append`]).
async fn run_append_rmw(
    args: AppendArgs,
    lock_logical: String,
) -> Result<(AppendReport, GeneFoldDB<LanceStorage>), AppError> {
    // Read-modify-write open: the snapshot everything below is built on.
    let mut db = open_db(&args.db, args.dataset.as_deref()).await?;
    let logical = generations::logical_name(&db.repository.name_id).to_string();
    if logical != lock_logical {
        return Err(AppError::Append(StorageError::InvalidState(format!(
            "dataset changed while acquiring the append lock: locked '{lock_logical}', \
             resolved '{logical}'"
        ))));
    }
    let next_gen = db.repository.generation + 1;
    let nrows_before = db.repository.nrows;
    let ncols = db.repository.ncols;

    // Load the new records (before any write: typed no-op on failure).
    let new_data = db
        .storage
        .load_dense_from_file(Path::new(&args.data_path))
        .await
        .map_err(AppError::Append)?;
    let (m, new_cols) = new_data.shape();
    if m == 0 {
        return Err(AppError::Append(StorageError::Invalid(format!(
            "no records in {}",
            args.data_path
        ))));
    }
    if new_cols != ncols {
        return Err(AppError::Append(StorageError::Invalid(format!(
            "dimension mismatch: index has {} features, new records have {} \
             (deleting and rebuilding is the only way to change the schema)",
            ncols, new_cols
        ))));
    }

    // λτ of every new row against the current Laplacian (the query-path
    // machinery); normalised against the stored range stats.
    let gl = db.prepare_laplacian().await.map_err(AppError::Append)?;
    let mut new_lambdas = Vec::with_capacity(m);
    for i in 0..m {
        let row: Vec<f64> = new_data.get_row(i).iterator(0).copied().collect();
        match db.arrowspace.try_prepare_query_item(&row, &gl) {
            Ok(lambda) => new_lambdas.push(lambda),
            Err(ArrowSpaceError::DegenerateLambda { raw }) if args.allow_degenerate => {
                debug!("record {i}: degenerate λτ ({raw}) stored by flag");
                new_lambdas.push(raw);
            }
            Err(e) => {
                return Err(AppError::Append(StorageError::QueryError(format!(
                    "record {i}: {e}; raise --eps-equivalent graph params, recompute, or pass --allow-degenerate"
                ))));
            }
        }
    }

    let n_total = nrows_before + m;
    let combined = combine_matrices(&db.arrowspace.data, &new_data).map_err(AppError::Append)?;

    // Gate: committed = rows present at the last recompute. The strategy
    // resolves CLI override > persisted (#37); the legacy --recompute-ratio
    // still overrides when it differs from its default.
    let pending_before = db
        .repository
        .appended_since_recompute
        .load(Ordering::SeqCst);
    let committed = nrows_before - pending_before;
    let strategy = args
        .recompute_strategy
        .as_deref()
        .map(|parts| {
            parts
                .join(" ")
                .parse::<RecomputeStrategy>()
                .map_err(|e| AppError::Append(StorageError::Invalid(e)))
        })
        .transpose()?
        .or_else(|| {
            (args.recompute_ratio != 0.1).then_some(RecomputeStrategy::Ratio(args.recompute_ratio))
        })
        .unwrap_or(db.repository.recompute_strategy);
    let threshold = strategy.threshold(committed);
    let pending = pending_before + m;
    let recomputed = args.recompute || strategy.should_recompute(pending, committed);

    // ---- mint the next generation: artifacts first, commit last ----
    let base = db.storage.get_base();
    // A stale orphan of the same generation number (previous pre-commit
    // crash) is swept so the re-run applies the batch exactly once.
    generations::delete_generation(Path::new(&base), &logical, next_gen)
        .await
        .map_err(add_err)?;
    let staging = LanceStorage::new(base.clone(), logical.clone())
        .map_err(add_err)?
        .scoped_generation(next_gen);

    let mut md = db.repository.clone();
    // Staging counters must be fresh Arcs: the clone shares them with the
    // live repository, and the pre-commit mutations below (reset on
    // recompute, pending accrual) would diverge the in-memory db on a
    // failed commit (hazard 9, #45 WI5).
    detach_counters(&mut md);
    md.name_id = staging.get_name();
    md.generation = next_gen;
    md.created_at = chrono::Utc::now().to_rfc3339();
    md.nrows = n_total;
    md.builder_config.nitems = n_total;

    if recomputed {
        info!(
            "append: gate tripped (pending {pending}, strategy {strategy}, force={}) — full recompute (generation {next_gen})",
            args.recompute
        );
        let config = md.builder_config.clone();
        let (new_aspace, new_gl) = rebuild_builder(&config)
            .clone()
            .build_for_persistence(combined.clone(), PipelineKind::Eigen);

        // Immutable artifact set of the generation.
        staging
            .put_dense("rawinput", &new_aspace.data)
            .await
            .map_err(add_err)?;
        staging
            .put_sparse("adjacency", &new_gl.extract_adjacency())
            .await
            .map_err(add_err)?;
        staging
            .put_sparse("laplacian", &new_gl.matrix().clone())
            .await
            .map_err(add_err)?;
        staging
            .put_lambdas(&new_aspace.lambdas)
            .await
            .map_err(add_err)?;

        md.aspace_config = Some(
            AspaceConfig::from_map(&new_aspace.arrowspace_config_typed())
                .map_err(AppError::Append)?,
        );
        md.files = registry_for(
            &staging,
            &new_gl.extract_adjacency(),
            new_gl.matrix(),
            n_total,
            new_aspace.lambdas.len(),
            ncols,
        )
        .map_err(add_err)?;
        md.appended_since_recompute.store(0, Ordering::SeqCst);
        md.recompute_count.fetch_add(1, Ordering::SeqCst);

        // Commit: atomic publish of the generation's metadata file.
        save_metadata_json(&staging, &md)
            .await
            .map_err(AppError::Append)?;

        db.arrowspace = Box::new(new_aspace);
    } else {
        debug!(
            "append: below gate (pending {pending}, strategy {strategy}) — appending without recompute (generation {next_gen})"
        );
        let mut all_lambdas = db.arrowspace.lambdas.clone();
        all_lambdas.extend_from_slice(&new_lambdas);
        let adjacency = db.storage.get_sparse("adjacency").await.map_err(add_err)?;
        let laplacian = db.storage.get_sparse("laplacian").await.map_err(add_err)?;

        // Immutable artifact set of the generation (graph copied unchanged).
        staging
            .put_dense("rawinput", &combined)
            .await
            .map_err(add_err)?;
        staging
            .put_sparse("adjacency", &adjacency)
            .await
            .map_err(add_err)?;
        staging
            .put_sparse("laplacian", &laplacian)
            .await
            .map_err(add_err)?;
        staging.put_lambdas(&all_lambdas).await.map_err(add_err)?;

        if let Some(cfg) = md.aspace_config.as_mut() {
            cfg.nitems = n_total;
        }
        md.files = registry_for(
            &staging,
            &adjacency,
            &laplacian,
            n_total,
            all_lambdas.len(),
            ncols,
        )
        .map_err(add_err)?;
        md.appended_since_recompute.store(pending, Ordering::SeqCst);

        // Commit: atomic publish of the generation's metadata file.
        save_metadata_json(&staging, &md)
            .await
            .map_err(AppError::Append)?;

        // In-memory swap: rows + λτ + coherent sorted index. The spawned
        // index may already hold entries and build_from is additive, so
        // reset it before the full rebuild over old+new rows.
        db.arrowspace.data = combined;
        db.arrowspace.lambdas = all_lambdas;
        if !db.arrowspace.lambdas.is_empty() {
            db.arrowspace.lambdas_sorted = Default::default();
            db.arrowspace
                .lambdas_sorted
                .build_from(&db.arrowspace.lambdas);
        }
        db.arrowspace.nitems = n_total;
    }

    db.repository = md;
    db.storage = Box::new(staging);

    // Keep the last two committed generations; sweep the rest (best-effort).
    gc_generations(&base, &logical, next_gen, 2).await;

    let report = AppendReport {
        name_id: db.repository.name_id.clone(),
        added: m,
        nrows: n_total,
        appended_since_recompute: db
            .repository
            .appended_since_recompute
            .load(Ordering::SeqCst),
        recompute_threshold: threshold,
        strategy,
        recomputed,
    };

    if recomputed {
        println!(
            "added {m} records to {}: nrows {n_total} — spectrum recomputed (#{})",
            report.name_id,
            db.repository.recompute_count.load(Ordering::SeqCst)
        );
    } else {
        match threshold {
            Some(t) => println!(
                "added {m} records to {}: nrows {n_total}, pending {} (recompute at {t})",
                report.name_id,
                db.repository
                    .appended_since_recompute
                    .load(Ordering::SeqCst)
            ),
            None => println!(
                "added {m} records to {}: nrows {n_total}, pending {} (manual — recompute with --recompute)",
                report.name_id,
                db.repository
                    .appended_since_recompute
                    .load(Ordering::SeqCst)
            ),
        }
    }

    Ok((report, db))
}
