//! `genefold gc <db-dir>`: sweep orphaned artifact sets from a database
//! directory (#42 prep hardening).
//!
//! An artifact stem (`{stem}_{key}.lance` for the four Eigen artifact
//! keys) is **orphaned** when neither the stem nor its logical dataset
//! ([`genegraph_storage::generations::logical_name`]) has a metadata file
//! — the residue of a crashed build or a dataset id that never committed.
//!
//! Conservative by design:
//! - uncommitted staging of a *live* logical dataset (e.g. a concurrent
//!   append's `{logical}__g{N+1}`) is never touched here; the next
//!   `append` sweeps it under its own transactional protocol (#93);
//! - committed datasets are never removed — retire one deliberately by
//!   deleting its generation set or by rebuilding the directory.

use std::collections::BTreeSet;
use std::path::Path;
use std::path::PathBuf;

use crate::cli::GcArgs;
use crate::cli::dispatch::AppError;
use crate::persistence::discovery;
use crate::persistence::{StorageError, absolute_base, generations};

/// The four Eigen artifact keys genefold persists as `{stem}_{key}.lance`.
pub(crate) const ARTIFACT_KEYS: [&str; 4] = ["rawinput", "adjacency", "laplacian", "lambdas"];

/// Outcome of a `genefold gc` run.
#[derive(Debug)]
pub struct GcReport {
    /// Artifact stems swept (or that *would* be swept on a dry run).
    pub swept: Vec<String>,
    /// Committed datasets found under the directory (metadata files).
    pub live_datasets: usize,
    pub dry_run: bool,
}

/// Sweep orphaned artifact sets: stems with no metadata for the stem or
/// its logical dataset.
pub async fn cmd_gc(args: GcArgs) -> Result<GcReport, AppError> {
    let base = absolute_base(&args.db_dir);
    let base_path = Path::new(&base);

    // A missing directory has nothing to scan. A directory that exists is
    // scanned even when no metadata was ever committed: a crashed first
    // build leaves exactly that state, and its artifacts are what gc
    // exists to collect. MissingDb is reserved for directories with
    // neither metadata nor recognized artifact sets.
    if !base_path.is_dir() {
        return Err(AppError::MissingDb(format!(
            "no database directory at {base}"
        )));
    }

    let metas = discovery::list_metadata(base_path);

    // Live identities: every dataset id with a metadata file, plus the
    // logical name each belongs to (generation-suffixed ids resolve to
    // their logical dataset; legacy ids are their own logical).
    let mut live_ids: BTreeSet<String> = BTreeSet::new();
    for path in &metas {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some(id) = name.strip_suffix("_metadata.json") {
            live_ids.insert(id.to_string());
            live_ids.insert(generations::logical_name(id).to_string());
        }
    }

    // Candidate stems: every `{stem}_{key}.lance` under the base.
    let mut stems: BTreeSet<String> = BTreeSet::new();
    let entries =
        std::fs::read_dir(base_path).map_err(|e| AppError::Gc(StorageError::Io(e.to_string())))?;
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if !name.ends_with(".lance") {
            continue;
        }
        for key in ARTIFACT_KEYS {
            if let Some(stem) = name.strip_suffix(&format!("_{key}.lance")) {
                stems.insert(stem.to_string());
                break;
            }
        }
    }

    if metas.is_empty() && stems.is_empty() {
        return Err(AppError::MissingDb(format!(
            "no metadata and no artifact sets in base path {base}"
        )));
    }

    let orphans: Vec<String> = stems
        .iter()
        .filter(|stem| {
            let logical = generations::logical_name(stem);
            !live_ids.contains(stem.as_str()) && !live_ids.contains(logical)
        })
        .cloned()
        .collect();

    let mut swept = Vec::new();
    for stem in orphans {
        if !args.dry_run {
            for path in artifact_paths(base_path, &stem) {
                std::fs::remove_dir_all(&path).map_err(|e| {
                    AppError::Gc(StorageError::Io(format!(
                        "cannot remove {}: {e}",
                        path.display()
                    )))
                })?;
            }
        }
        swept.push(stem);
    }

    Ok(GcReport {
        swept,
        live_datasets: metas.len(),
        dry_run: args.dry_run,
    })
}

/// All known-key artifact paths of `stem` present under `base`.
fn artifact_paths(base: &Path, stem: &str) -> Vec<PathBuf> {
    ARTIFACT_KEYS
        .iter()
        .map(|key| base.join(format!("{stem}_{key}.lance")))
        .filter(|p| p.exists())
        .collect()
}
