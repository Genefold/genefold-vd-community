//! `genefold remove` — flag records removed (soft delete, tombstones) and
//! `--compact` physical compaction (#50).
//!
//! The user defines which records via `--rows` (`3,7,10-12`, 0-based
//! indices in the current generation's row order). Flagging mints a new
//! generation whose metadata carries the extended tombstone list, through
//! the same transactional protocol and cross-process lock as `append`
//! (the RMW contends with concurrent appends on `{logical}_metadata.lock`).
//!
//! Soft delete keeps rows physically present: the four artifacts are copied
//! into the new generation unchanged and only the metadata moves — the
//! query path filters tombstoned indices. `--compact` is the hard delete:
//! the spectrum is rebuilt over live rows only (the exact machinery of the
//! gate-tripped append recompute), `removed` resets to empty and row
//! indices renumber — consumers must treat compacted generations as
//! re-identified (#50). Re-flagging already-flagged rows is a typed no-op
//! (no generation); compacting with no tombstones is likewise a typed
//! no-op.

use std::path::Path;
use std::sync::atomic::Ordering;

use anyhow::Result;
use arrowspace::builder::PipelineKind;
use log::info;
use smartcore::linalg::basic::arrays::{Array, Array2};
use smartcore::linalg::basic::matrix::DenseMatrix;

use crate::api::GeneFoldDB;
use crate::cli::RemoveArgs;
use crate::cli::append::{detach_counters, gc_generations, rebuild_builder, registry_for};
use crate::cli::dispatch::AppError;
use crate::cli::verify::open_db;
use crate::persistence::params::AspaceConfig;
use crate::persistence::{
    ArtifactStore, LanceStorage, StorageBackend, StorageError, absolute_base, discovery,
    generations, save_metadata_json,
};
use genegraph_storage::commit::try_with_metadata_file_lock;

/// Summary of one `remove` invocation.
#[derive(Debug, Clone)]
pub struct RemoveReport {
    pub name_id: String,
    /// Row indices newly flagged by this invocation (sorted, deduplicated).
    pub flagged: Vec<usize>,
    /// Tombstoned indices after this invocation (0 after compaction —
    /// physically gone).
    pub total_removed: usize,
    /// Row count after this invocation (live count when compacted).
    pub nrows: usize,
    pub generation: u64,
    /// False when there was nothing to do (no generation minted).
    pub minted: bool,
    /// True when a physical compaction was performed (#50): row indices
    /// renumbered, `removed` reset to empty.
    pub compacted: bool,
}

/// Parse a `--rows` spec (`3,7,10-12`): comma-separated 0-based indices and
/// inclusive ranges, resolved to a sorted, deduplicated list. Malformed or
/// empty elements are typed errors; bounds are checked against the
/// authoritative row count under the lock.
pub(crate) fn parse_rows_spec(spec: &str) -> Result<Vec<usize>, StorageError> {
    fn invalid(spec: &str, part: &str) -> StorageError {
        StorageError::Invalid(format!(
            "invalid --rows spec {spec:?}: bad element {part:?} \
             (expected comma-separated indices and a-b ranges, 0-based)"
        ))
    }
    let mut out = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(invalid(spec, part));
        }
        if let Some((a, b)) = part.split_once('-') {
            let a: usize = a.trim().parse().map_err(|_| invalid(spec, part))?;
            let b: usize = b.trim().parse().map_err(|_| invalid(spec, part))?;
            if a >= b {
                return Err(invalid(spec, part));
            }
            out.extend(a..=b);
        } else {
            let n: usize = part.parse().map_err(|_| invalid(spec, part))?;
            out.push(n);
        }
    }
    if out.is_empty() {
        return Err(invalid(spec, spec));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Every `StorageError` surfacing inside `cmd_remove` is a flagging
/// failure (rc 1), reported as "remove failed".
fn add_err(e: StorageError) -> AppError {
    AppError::Remove(e)
}

/// `genefold remove --db <dir> --rows 3,7,10-12 [--compact]`.
///
/// Cross-process lock: identical to `append` — the whole flagging/compaction
/// RMW runs inside [`try_with_metadata_file_lock`] over the logical
/// dataset's blessed rendezvous file (see [`crate::cli::append::cmd_append`]
/// for the derivation and fail-fast mapping).
pub async fn cmd_remove(
    args: RemoveArgs,
) -> Result<(RemoveReport, GeneFoldDB<LanceStorage>), AppError> {
    // Parse the spec up front for fast usage errors (bounds are validated
    // against the authoritative row count under the lock). A rows-less
    // `--compact` vacuums existing tombstones; a rows-less soft remove is
    // a typed error (clap enforces the same rule at the CLI surface).
    let requested = match args.rows.as_deref() {
        Some(spec) => parse_rows_spec(spec).map_err(add_err)?,
        None if args.compact => Vec::new(),
        None => {
            return Err(add_err(StorageError::Invalid(
                "--rows is required unless --compact".to_string(),
            )));
        }
    };

    let base_dir = absolute_base(&args.db);
    let probe = discovery::resolve(Path::new(&base_dir), args.dataset.as_deref())
        .await
        .map_err(AppError::from)?;
    let lock_logical = generations::logical_name(&probe.name_id).to_string();

    let pseudo_metadata = Path::new(&base_dir).join(format!("{lock_logical}_metadata.json"));
    let rmw = move || async move {
        // The AppError result travels inside the StorageResult: the outer
        // error is reserved for lock/actor infrastructure failures.
        Ok::<_, StorageError>(run_remove_rmw(args, requested, lock_logical).await)
    };
    match try_with_metadata_file_lock(&pseudo_metadata, rmw).await {
        Ok(Ok(pair)) => Ok(pair),
        Ok(Err(e)) => Err(e),
        Err(StorageError::LockWouldBlock { path }) => {
            Err(add_err(StorageError::InvalidState(format!(
                "another append is in flight: lock {} is held",
                path.display()
            ))))
        }
        Err(e) => Err(add_err(e)),
    }
}

/// Copy the live rows (indices not in `removed`) of `matrix` into a new
/// dense matrix, preserving the original row order. Order matters: it
/// defines the renumbered indices of the compacted generation.
pub(crate) fn select_live_rows(
    matrix: &DenseMatrix<f64>,
    removed: &[usize],
) -> Result<DenseMatrix<f64>, StorageError> {
    let (nrows, _ncols) = matrix.shape();
    let tombstones: std::collections::HashSet<usize> = removed.iter().copied().collect();
    let mut rows = Vec::with_capacity(nrows.saturating_sub(removed.len()));
    for i in 0..nrows {
        if !tombstones.contains(&i) {
            rows.push(matrix.get_row(i).iterator(0).copied().collect::<Vec<f64>>());
        }
    }
    DenseMatrix::from_2d_vec(&rows)
        .map_err(|e| StorageError::Invalid(format!("failed to select live rows: {e}")))
}

/// The flagging/compaction read-modify-write proper: open → validate →
/// mint (copy or rebuild artifacts, publish metadata) → GC. Runs under the
/// cross-process append lock and the commit actor.
async fn run_remove_rmw(
    args: RemoveArgs,
    requested: Vec<usize>,
    lock_logical: String,
) -> Result<(RemoveReport, GeneFoldDB<LanceStorage>), AppError> {
    let db = open_db(&args.db, args.dataset.as_deref()).await?;
    let logical = generations::logical_name(&db.repository.name_id).to_string();
    if logical != lock_logical {
        return Err(add_err(StorageError::InvalidState(format!(
            "dataset changed while acquiring the append lock: locked '{lock_logical}', \
             resolved '{logical}'"
        ))));
    }
    let nrows = db.repository.nrows;
    let out_of_bounds: Vec<usize> = requested.iter().copied().filter(|i| *i >= nrows).collect();
    if !out_of_bounds.is_empty() {
        return Err(add_err(StorageError::Invalid(format!(
            "--rows out of bounds: {out_of_bounds:?} (index has {nrows} rows, 0-based)"
        ))));
    }

    let already = db.repository.removed.clone();
    let mut removed = already.clone();
    removed.extend_from_slice(&requested);
    removed.sort_unstable();
    removed.dedup();
    let flagged: Vec<usize> = removed
        .iter()
        .copied()
        .filter(|i| !already.contains(i))
        .collect();

    if args.compact {
        return run_compact(db, removed, flagged, nrows).await;
    }

    if flagged.is_empty() {
        // Typed no-op: nothing new to flag, no generation minted.
        let report = RemoveReport {
            name_id: db.repository.name_id.clone(),
            flagged: Vec::new(),
            total_removed: removed.len(),
            nrows,
            generation: db.repository.generation,
            minted: false,
            compacted: false,
        };
        info!(
            "remove: no new records to flag — {} already tombstoned on {}",
            removed.len(),
            report.name_id
        );
        println!(
            "no new records to flag: {} already tombstoned on {}",
            removed.len(),
            report.name_id
        );
        return Ok((report, db));
    }
    run_soft_remove_mint(db, removed, flagged, nrows).await
}

/// Typed no-op when there is nothing to compact, otherwise the physical
/// compaction mint: rebuild the spectrum over live rows only, publish
/// artifacts first and metadata LAST (duva discipline) under the append
/// lock, reset `removed` and the gate counters, GC keep-2.
async fn run_compact(
    mut db: GeneFoldDB<LanceStorage>,
    removed: Vec<usize>,
    flagged: Vec<usize>,
    nrows: usize,
) -> Result<(RemoveReport, GeneFoldDB<LanceStorage>), AppError> {
    if flagged.is_empty() && removed.is_empty() {
        // Typed no-op: no tombstones to vacuum, no physical rewrite.
        let report = RemoveReport {
            name_id: db.repository.name_id.clone(),
            flagged: Vec::new(),
            total_removed: 0,
            nrows,
            generation: db.repository.generation,
            minted: false,
            compacted: false,
        };
        info!(
            "remove: nothing to compact — no tombstones on {}",
            report.name_id
        );
        println!("nothing to compact: no tombstones on {}", report.name_id);
        return Ok((report, db));
    }
    let live = nrows - removed.len();
    if live == 0 {
        return Err(add_err(StorageError::Invalid(format!(
            "compaction would leave 0 live rows: all {nrows} rows are tombstoned \
             (degenerate input — keep at least one live row)"
        ))));
    }

    let next_gen = db.repository.generation + 1;
    let base = db.storage.get_base();
    let logical = logical_name(&db);
    // A stale orphan of the same generation number (previous pre-commit
    // crash) is swept so the re-run compacts exactly once.
    generations::delete_generation(Path::new(&base), &logical, next_gen)
        .await
        .map_err(add_err)?;
    let staging = LanceStorage::new(base.clone(), logical.clone())
        .map_err(add_err)?
        .scoped_generation(next_gen);

    // Live rows only: the pre-compaction physical order defines the
    // renumbered indices (old row j → j minus the removed rows below it).
    let raw = db.storage.get_dense("rawinput").await.map_err(add_err)?;
    let live_matrix = select_live_rows(&raw, &removed).map_err(add_err)?;

    // Full spectrum rebuild over live rows: the exact machinery of the
    // gate-tripped append recompute — no new spectral code (#50).
    let mut md = db.repository.clone();
    // Staging counters must be fresh Arcs (hazard 9, #45 WI5): the compact
    // path mutates them pre-commit (reset + increment) and a failed commit
    // must stay side-effect-free on the in-memory db.
    detach_counters(&mut md);
    let config = md.builder_config.clone();
    let (new_aspace, new_gl) = rebuild_builder(&config)
        .clone()
        .build_for_persistence(live_matrix, PipelineKind::Eigen);

    // Immutable artifact set of the generation (artifacts first).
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

    let ncols = db.repository.ncols;
    md.name_id = staging.get_name();
    md.generation = next_gen;
    md.created_at = chrono::Utc::now().to_rfc3339();
    md.nrows = live;
    md.builder_config.nitems = live;
    md.aspace_config =
        Some(AspaceConfig::from_map(&new_aspace.arrowspace_config_typed()).map_err(add_err)?);
    md.removed = Vec::new();
    md.appended_since_recompute.store(0, Ordering::SeqCst);
    md.recompute_count.fetch_add(1, Ordering::SeqCst);
    md.files = registry_for(
        &staging,
        &new_gl.extract_adjacency(),
        new_gl.matrix(),
        live,
        new_aspace.lambdas.len(),
        ncols,
    )
    .map_err(add_err)?;

    // Commit: atomic publish of the generation's metadata file (LAST).
    save_metadata_json(&staging, &md).await.map_err(add_err)?;

    db.arrowspace = Box::new(new_aspace);
    db.repository = md;
    db.storage = Box::new(staging);

    // Keep the last two committed generations; sweep the rest (best-effort).
    gc_generations(&base, &logical, next_gen, 2).await;

    let report = RemoveReport {
        name_id: db.repository.name_id.clone(),
        flagged,
        total_removed: 0,
        nrows: live,
        generation: next_gen,
        minted: true,
        compacted: true,
    };
    println!(
        "compacted {} tombstoned rows out of {}: {} live rows renumbered on {} (generation {})",
        nrows - live,
        nrows,
        live,
        report.name_id,
        report.generation
    );
    Ok((report, db))
}

/// Logical name of the db's dataset (helper over the repository name_id).
fn logical_name(db: &GeneFoldDB<LanceStorage>) -> String {
    generations::logical_name(&db.repository.name_id).to_string()
}

/// Soft-delete mint: copy the immutable artifact set unchanged, publish the
/// tombstone metadata, GC keep-2.
async fn run_soft_remove_mint(
    mut db: GeneFoldDB<LanceStorage>,
    removed: Vec<usize>,
    flagged: Vec<usize>,
    nrows: usize,
) -> Result<(RemoveReport, GeneFoldDB<LanceStorage>), AppError> {
    let next_gen = db.repository.generation + 1;
    let base = db.storage.get_base();
    let logical = logical_name(&db);
    // A stale orphan of the same generation number (previous pre-commit
    // crash) is swept so the re-run applies the flags exactly once.
    generations::delete_generation(Path::new(&base), &logical, next_gen)
        .await
        .map_err(add_err)?;
    let staging = LanceStorage::new(base.clone(), logical.clone())
        .map_err(add_err)?
        .scoped_generation(next_gen);

    // Immutable artifact set copied unchanged: rows stay physically present;
    // only the metadata (the commit pointer) moves.
    let raw = db.storage.get_dense("rawinput").await.map_err(add_err)?;
    let adjacency = db.storage.get_sparse("adjacency").await.map_err(add_err)?;
    let laplacian = db.storage.get_sparse("laplacian").await.map_err(add_err)?;
    let lambdas = db.storage.get_lambdas().await.map_err(add_err)?;
    staging.put_dense("rawinput", &raw).await.map_err(add_err)?;
    staging
        .put_sparse("adjacency", &adjacency)
        .await
        .map_err(add_err)?;
    staging
        .put_sparse("laplacian", &laplacian)
        .await
        .map_err(add_err)?;
    staging.put_lambdas(&lambdas).await.map_err(add_err)?;

    let mut md = db.repository.clone();
    md.name_id = staging.get_name();
    md.generation = next_gen;
    md.created_at = chrono::Utc::now().to_rfc3339();
    md.removed = removed;
    md.files = registry_for(
        &staging,
        &adjacency,
        &laplacian,
        nrows,
        lambdas.len(),
        db.repository.ncols,
    )
    .map_err(add_err)?;

    // Commit: atomic publish of the generation's metadata file.
    save_metadata_json(&staging, &md).await.map_err(add_err)?;

    db.repository = md;
    db.storage = Box::new(staging);

    // Keep the last two committed generations; sweep the rest (best-effort).
    gc_generations(&base, &logical, next_gen, 2).await;

    let report = RemoveReport {
        name_id: db.repository.name_id.clone(),
        total_removed: db.repository.removed.len(),
        flagged,
        nrows,
        generation: db.repository.generation,
        minted: true,
        compacted: false,
    };
    println!(
        "flagged {} records removed on {}: {} of {} rows tombstoned (generation {})",
        report.flagged.len(),
        report.name_id,
        report.total_removed,
        report.nrows,
        report.generation
    );
    Ok((report, db))
}
