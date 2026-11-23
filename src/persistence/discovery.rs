//! Deterministic multi-dataset discovery (#35-3).
//!
//! `StorageBackend::exists` (genegraph-storage) returns the first
//! `*_metadata.json` in `read_dir` order — arbitrary when a heal (P6b) or a
//! repeated build leaves more than one dataset under one `--out-dir`.
//! Discovery here is:
//!
//! - **deterministic**: the same directory always resolves to the same
//!   dataset (newest `created_at`, tie-broken by `name_id`);
//! - **explicit**: `--dataset <name_id>` selects an exact dataset;
//! - **observable**: `genefold list` enumerates everything found.

use std::fmt;
use std::path::{Path, PathBuf};

use log::warn;

use crate::persistence::{ArrowSpaceMetadata, StorageError};

/// One-line view of a persisted dataset (`genefold list`).
#[derive(Debug, Clone)]
pub struct DatasetSummary {
    pub name_id: String,
    pub nrows: usize,
    pub ncols: usize,
    pub created_at: String,
    pub metadata_path: PathBuf,
}

/// Typed discovery failures; the CLI maps these to distinct exit codes.
#[derive(Debug)]
pub enum DiscoveryError {
    /// No `*_metadata.json` exists under the base path.
    Missing(PathBuf),
    /// `--dataset <id>` matched nothing; `available` lists what did.
    DatasetNotFound {
        base: PathBuf,
        wanted: String,
        available: Vec<String>,
    },
    /// A metadata file exists but cannot be parsed.
    Unreadable(PathBuf, StorageError),
}

impl fmt::Display for DiscoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DiscoveryError::Missing(base) => {
                write!(f, "no metadata exists in base path {}", base.display())
            }
            DiscoveryError::DatasetNotFound {
                base,
                wanted,
                available,
            } => write!(
                f,
                "dataset '{wanted}' not found under {} (available: {})",
                base.display(),
                available.join(", ")
            ),
            DiscoveryError::Unreadable(path, e) => {
                write!(f, "unreadable metadata at {}: {e}", path.display())
            }
        }
    }
}

impl std::error::Error for DiscoveryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DiscoveryError::Unreadable(_, e) => Some(e),
            _ => None,
        }
    }
}

/// All `*_metadata.json` files under `base`, sorted by path (deterministic
/// regardless of filesystem `read_dir` order).
pub fn list_metadata(base: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(base) else {
        return found;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let is_metadata = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with("_metadata.json"));
        if is_metadata {
            found.push(path);
        }
    }
    found.sort();
    found
}

/// Read and summarize a single metadata file.
pub async fn load_summary(md_path: &Path) -> Result<DatasetSummary, StorageError> {
    let md = ArrowSpaceMetadata::read(md_path.to_path_buf()).await?;
    Ok(DatasetSummary {
        name_id: md.name_id,
        nrows: md.nrows,
        ncols: md.ncols,
        created_at: md.created_at,
        metadata_path: md_path.to_path_buf(),
    })
}

/// Logical dataset name encoded in a metadata file's name (`x__g1_metadata.json`
/// → `x`, `x_metadata.json` → `x`); `None` when the name is not a metadata file.
fn logical_of_metadata_path(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix("_metadata.json")?;
    Some(genegraph_storage::generations::logical_name(stem).to_string())
}

/// Summaries of every dataset under `base`, sorted by `name_id`.
pub async fn list_summaries(base: &Path) -> Vec<DatasetSummary> {
    let mut summaries = Vec::new();
    for path in list_metadata(base) {
        if let Ok(summary) = load_summary(&path).await {
            summaries.push(summary);
        }
    }
    summaries.sort_by(|a, b| a.name_id.cmp(&b.name_id));
    summaries
}

/// Resolve which dataset a command operates on.
///
/// - `None` (or `.latest`): the newest logical dataset by `created_at`
///   (tie-break: `name_id`). Within a logical dataset the **highest
///   generation** wins — generation numbers are monotonic per dataset and
///   immune to `created_at` clock skew (#93).
/// - `Some(name_id)`: a gen-qualified id resolves exactly; a logical name
///   resolves to that dataset's highest generation; anything else yields
///   [`DiscoveryError::DatasetNotFound`] listing what is available.
pub async fn resolve(
    base: &Path,
    selector: Option<&str>,
) -> Result<DatasetSummary, DiscoveryError> {
    let paths = list_metadata(base);
    if paths.is_empty() {
        return Err(DiscoveryError::Missing(base.to_path_buf()));
    }

    let mut summaries = Vec::with_capacity(paths.len());
    for path in &paths {
        match load_summary(path).await {
            Ok(summary) => summaries.push(summary),
            Err(e) => {
                // Tolerance (hazards 4/5, #45): metadata can vanish or tear
                // between listing and reading (GC window, concurrent
                // rewrite). When a sibling generation of the same logical
                // dataset is readable, this instance is superseded — skip it
                // like `list_summaries` does. rc 4 stays reserved for
                // genuinely corrupt directories (no sibling to fall back to).
                let superseded = logical_of_metadata_path(path).is_some_and(|logical| {
                    paths.iter().any(|other| {
                        other != path
                            && logical_of_metadata_path(other).as_deref() == Some(logical.as_str())
                    })
                });
                if superseded {
                    warn!(
                        "skipping unreadable metadata {} (superseded by a sibling generation): {e}",
                        path.display()
                    );
                } else {
                    return Err(DiscoveryError::Unreadable(path.clone(), e));
                }
            }
        }
    }
    let available: Vec<String> = summaries.iter().map(|s| s.name_id.clone()).collect();

    // Winner per logical dataset: highest generation, tie-broken by
    // (created_at, name_id). The unsuffixed legacy build counts as gen 0.
    let mut by_logical: std::collections::BTreeMap<String, (u64, DatasetSummary)> =
        std::collections::BTreeMap::new();
    for summary in summaries {
        let logical = genegraph_storage::generations::logical_name(&summary.name_id).to_string();
        let generation =
            genegraph_storage::generations::parse_generation(&summary.name_id).unwrap_or(0);
        let take = match by_logical.get(&logical) {
            None => true,
            Some((best_gen, best)) => {
                generation > *best_gen
                    || (generation == *best_gen
                        && (&summary.created_at, &summary.name_id)
                            > (&best.created_at, &best.name_id))
            }
        };
        if take {
            by_logical.insert(logical, (generation, summary));
        }
    }

    match selector {
        Some(".latest") | None => {
            let winners: Vec<&DatasetSummary> = by_logical.values().map(|(_, s)| s).collect();
            if winners.len() > 1 {
                let names: Vec<String> = winners.iter().map(|s| s.name_id.clone()).collect();
                warn!(
                    "multiple datasets in {}: {} — defaulting to the newest; pass --dataset <id> to be explicit",
                    base.display(),
                    names.join(", ")
                );
            }
            // Deterministic total order across logical datasets:
            // (created_at, name_id) ascending; the last element is newest.
            let mut ordered = winners.into_iter().cloned().collect::<Vec<_>>();
            ordered.sort_by(|a, b| (&a.created_at, &a.name_id).cmp(&(&b.created_at, &b.name_id)));
            Ok(ordered.pop().expect("non-empty by construction"))
        }
        Some(wanted) => {
            // Gen-qualified selectors pin an exact committed generation.
            if genegraph_storage::generations::parse_generation(wanted).is_some()
                && let Some((_, s)) = by_logical.values().find(|(_, s)| s.name_id == wanted)
            {
                return Ok(s.clone());
            }
            // Logical-name selectors ride the newest generation.
            if let Some((_, s)) = by_logical.get(wanted) {
                return Ok(s.clone());
            }
            // Legacy/unknown ids fall back to an exact name match.
            if let Some(name) = available.iter().find(|n| n.as_str() == wanted) {
                let path = list_metadata(base)
                    .into_iter()
                    .find(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n == format!("{name}_metadata.json"))
                    })
                    .expect("listed metadata exists");
                return load_summary(&path)
                    .await
                    .map_err(|e| DiscoveryError::Unreadable(path, e));
            }
            Err(DiscoveryError::DatasetNotFound {
                base: base.to_path_buf(),
                wanted: wanted.to_string(),
                available,
            })
        }
    }
}
