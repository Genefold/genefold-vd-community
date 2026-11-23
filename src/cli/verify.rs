//! #35-1: `genefold verify <db-dir>` — protocol invariants as a command.
//!
//! Automates what AGENTS.md P5/P6b hand-rolled: every `files` entry must
//! exist and load (typed errors, P6b completeness), and hashing artifacts
//! before/after the loads must be identical (P5 immutability of reads).
//! Each artifact's stamped schema footer is also cross-checked against
//! its registry entry first (genegraph-storage #115, no column decode):
//! stamp drift fails typed before any load.

use std::path::Path;

use log::info;
use sha2::{Digest, Sha256};
use smartcore::linalg::basic::arrays::Array;

use crate::api::GeneFoldDB;
use crate::cli::VerifyArgs;
use crate::cli::dispatch::AppError;
use crate::persistence::discovery::{self, DiscoveryError};
use crate::persistence::{ArrowSpaceMetadata, ArtifactStore, LanceStorage, StorageBackend};
use genegraph_storage::lancefmt::verify::DatasetFacts;

/// Per-artifact verification result.
#[derive(Debug, Clone)]
pub struct ArtifactCheck {
    pub key: String,
    pub filetype: String,
    pub ok: bool,
    pub detail: String,
    pub sha256: String,
}

/// Full verification report (`genefold verify`, `query --check`).
#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub name_id: String,
    pub nrows: usize,
    pub ncols: usize,
    pub artifacts: Vec<ArtifactCheck>,
    /// `false` when any artifact hash changed across the verify reads (P5).
    pub hashes_stable: bool,
}

impl VerifyReport {
    pub fn all_ok(&self) -> bool {
        self.artifacts.iter().all(|a| a.ok) && self.hashes_stable
    }
}

/// sha256 of a file, or of a directory's sorted file set (lance datasets
/// are directories). Deterministic: relative paths + contents, sorted.
pub fn hash_path(path: &Path) -> Result<String, AppError> {
    let mut hasher = Sha256::new();
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    if path.is_file() {
        files.push(path.to_path_buf());
    } else {
        collect_files(path, &mut files)
            .map_err(|e| AppError::CorruptDb(format!("cannot walk {}: {e}", path.display())))?;
        files.sort();
    }
    if files.is_empty() {
        return Err(AppError::CorruptDb(format!(
            "artifact {} is empty or missing",
            path.display()
        )));
    }
    for file in files {
        let rel = file.strip_prefix(path).unwrap_or(&file);
        hasher.update(rel.to_string_lossy().as_bytes());
        hasher.update([0u8]);
        let bytes = std::fs::read(&file)
            .map_err(|e| AppError::CorruptDb(format!("cannot read {}: {e}", file.display())))?;
        hasher.update(&bytes);
    }
    let mut digest_hex = String::with_capacity(64);
    for byte in hasher.finalize().iter() {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        digest_hex.push(char::from(HEX[usize::from(byte >> 4)]));
        digest_hex.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    Ok(digest_hex)
}

fn collect_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_files(&path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

/// Verify a database directory: resolve the dataset, load every artifact,
/// cross-check shapes, and hash artifacts before/after (P5).
pub async fn verify_db(base: &str, dataset: Option<&str>) -> Result<VerifyReport, AppError> {
    let base = crate::persistence::absolute_base(base);
    let summary = discovery::resolve(Path::new(&base), dataset)
        .await
        .map_err(AppError::from)?;
    let metadata = ArrowSpaceMetadata::read(summary.metadata_path.clone())
        .await
        .map_err(|e| {
            AppError::CorruptDb(format!(
                "unreadable metadata at {}: {e}",
                summary.metadata_path.display()
            ))
        })?;
    let storage = crate::persistence::storage_for_instance(base.clone(), &metadata.name_id)
        .map_err(|e| AppError::CorruptDb(format!("cannot open storage: {e}")))?;

    let mut artifacts: Vec<ArtifactCheck> = Vec::new();
    let mut hashes_stable = true;
    let mut first_failure: Option<String> = None;

    for (key, info) in &metadata.files {
        let path = Path::new(&info.filename);
        let before = match hash_path(path) {
            Ok(h) => h,
            Err(e) => {
                let detail = format!("artifact '{key}' missing or unreadable (partial DB, P6b)");
                info!("{detail}: {e}");
                first_failure.get_or_insert(detail.clone());
                artifacts.push(ArtifactCheck {
                    key: key.clone(),
                    filetype: info.filetype.clone(),
                    ok: false,
                    detail,
                    sha256: String::new(),
                });
                continue;
            }
        };

        let mut ok = true;
        let mut detail = String::new();

        // Schema-footer cross-check (genegraph-storage #115): the
        // dataset's stamped facts must match its registry entry. The
        // footer read decodes no column buffers, so stamp drift a decode
        // cannot see (a lost `kind`, a foreign shape stamp) fails typed
        // here, before any load.
        match storage
            .verify_collection_from_path(path, &DatasetFacts::from_file_info(info))
            .await
        {
            Ok(()) => {}
            Err(e) => {
                ok = false;
                detail = format!("stamped schema mismatch: {e}");
            }
        }

        if ok {
            let loaded: Result<String, String> = match info.filetype.as_str() {
                "dense" | "vectors" => storage
                    .get_dense(key)
                    .await
                    .map(|m| format!("{}x{}", m.shape().0, m.shape().1))
                    .map_err(|e| e.to_string()),
                "sparse" | "graph" => storage
                    .get_sparse(key)
                    .await
                    .map(|m| format!("{}x{} nnz={}", m.rows(), m.cols(), m.nnz()))
                    .map_err(|e| e.to_string()),
                "vector" => storage
                    .get_lambdas()
                    .await
                    .map(|v| format!("len={}", v.len()))
                    .map_err(|e| e.to_string()),
                other => Err(format!("unknown filetype '{other}'")),
            };
            detail = match loaded {
                Ok(d) => d,
                Err(e) => {
                    ok = false;
                    format!("load failed: {e}")
                }
            };
        }

        // Shape cross-checks against metadata (typed, not string-matched).
        if ok {
            let check = match (key.as_str(), info.filetype.as_str()) {
                ("rawinput", "dense" | "vectors") => storage
                    .get_dense(key)
                    .await
                    .map(|m| m.shape() == (metadata.nrows, metadata.ncols))
                    .unwrap_or(false),
                ("lambdas", "vector") => storage
                    .get_lambdas()
                    .await
                    .map(|v| v.len() == metadata.nrows)
                    .unwrap_or(false),
                (_, "sparse" | "graph") => storage
                    .get_sparse(key)
                    .await
                    .map(|m| m.rows() == m.cols())
                    .unwrap_or(false),
                _ => true,
            };
            if !check {
                ok = false;
                detail = format!(
                    "{detail} does not match metadata ({}x{}, {} rows)",
                    metadata.nrows, metadata.ncols, metadata.nrows
                );
            }
        }

        let after = hash_path(path);
        let stable = match after {
            Ok(ref a) => a == &before,
            Err(_) => false,
        };
        if !stable {
            hashes_stable = false;
        }

        if !ok {
            first_failure.get_or_insert(format!("artifact '{key}': {detail}"));
        }
        artifacts.push(ArtifactCheck {
            key: key.clone(),
            filetype: info.filetype.clone(),
            ok,
            detail,
            sha256: before,
        });
    }

    if let Some(failure) = first_failure {
        return Err(AppError::CorruptDb(failure));
    }

    Ok(VerifyReport {
        name_id: metadata.name_id,
        nrows: metadata.nrows,
        ncols: metadata.ncols,
        artifacts,
        hashes_stable,
    })
}

/// Print a human-readable verification report.
pub fn print_report(report: &VerifyReport) {
    let ok_count = report.artifacts.iter().filter(|a| a.ok).count();
    let stability = if report.hashes_stable {
        "stable"
    } else {
        "DRIFTED"
    };
    println!(
        "verified {}: {}/{} artifacts OK, hashes {}",
        report.name_id,
        ok_count,
        report.artifacts.len(),
        stability
    );
    for artifact in &report.artifacts {
        println!(
            "  {:<10} {} [{}] sha256={}",
            artifact.key,
            if artifact.ok { "OK" } else { "FAIL" },
            artifact.detail,
            &artifact.sha256[..16.min(artifact.sha256.len())]
        );
    }
}

/// `genefold verify <db-dir>` entry point.
pub async fn cmd_verify(args: VerifyArgs) -> Result<VerifyReport, AppError> {
    let report = verify_db(&args.db_dir, args.dataset.as_deref()).await?;
    print_report(&report);
    Ok(report)
}

/// Open a DB for query/run/append flows with typed exit-code-bearing errors:
/// discovery failures distinguish missing (rc 3) from corrupt (rc 4).
/// The base path is absolutized so every spawned handle (and any
/// generation staging an `append` mints from it) writes CWD-independent
/// artifact paths.
pub async fn open_db(
    base: &str,
    dataset: Option<&str>,
) -> Result<GeneFoldDB<LanceStorage>, AppError> {
    let base = crate::persistence::absolute_base(base);
    let summary = discovery::resolve(Path::new(&base), dataset)
        .await
        .map_err(AppError::from)?;
    spawn_with_gc_retry(summary, &base, dataset).await
}

/// Spawn from a resolved summary, retrying once when the resolved
/// generation was retired between discovery and artifact load — the GC
/// window of a concurrent `append`'s keep-2 sweep (hazards 2/8, #45 WI4).
///
/// The re-resolve is the recovery: if it now picks a different generation,
/// spawn that. If it picks the same dataset again, the failure is genuine
/// corruption, not a transient race — the original typed error surfaces
/// (rc 4 semantics preserved).
pub(crate) async fn spawn_with_gc_retry(
    summary: discovery::DatasetSummary,
    base: &str,
    dataset: Option<&str>,
) -> Result<GeneFoldDB<LanceStorage>, AppError> {
    match GeneFoldDB::<LanceStorage>::spawn_from(summary.metadata_path.clone(), base.to_string())
        .await
    {
        Ok(db) => Ok(db),
        Err(first) => {
            log::warn!(
                "load of dataset '{}' failed ({first}); re-resolving once (GC window)",
                summary.name_id
            );
            let retried = discovery::resolve(Path::new(base), dataset)
                .await
                .map_err(AppError::from)?;
            if retried.metadata_path == summary.metadata_path {
                return Err(AppError::CorruptDb(format!(
                    "failed to load dataset '{}': {first}",
                    summary.name_id
                )));
            }
            GeneFoldDB::<LanceStorage>::spawn_from(retried.metadata_path, base.to_string())
                .await
                .map_err(|e| {
                    AppError::CorruptDb(format!(
                        "failed to load dataset '{}': {e}",
                        retried.name_id
                    ))
                })
        }
    }
}

impl From<DiscoveryError> for AppError {
    fn from(e: DiscoveryError) -> Self {
        match e {
            DiscoveryError::Missing(_) | DiscoveryError::DatasetNotFound { .. } => {
                AppError::MissingDb(e.to_string())
            }
            DiscoveryError::Unreadable(_, _) => AppError::CorruptDb(e.to_string()),
        }
    }
}
