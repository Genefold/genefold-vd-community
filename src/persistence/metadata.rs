//! Metadata management for ArrowSpace persistence.
//!
//! This module defines the metadata structures used to track ArrowSpace artifacts
//! stored in Lance format. The metadata includes:
//!
//! - **Dataset dimensions**: number of rows (data points) and columns (features)
//! - **Builder configuration**: hyperparameters used to build the ArrowSpace index
//! - **File registry**: paths and specs for all persisted artifacts (dense matrices,
//!   sparse graphs, lambda eigenvalues, etc.)
//! - **Pipeline context**: the pipeline kind (eigen)
//!
//! ## Initialization Flow
//!
//! 1. Build an ArrowSpace index (via `ArrowSpaceBuilder`)
//! 2. Call `ArrowSpaceMetadata::seed_metadata_eigen()`
//!    to generate metadata + file registry
//! 3. Save artifacts via `StorageBackend` (e.g., `LanceStorage`)
//! 4. Load metadata later to reconstruct the index for querying
//!
//! ## Example
//!
//! ```ignore
//! use arrowspace::builder::ArrowSpaceBuilder;
//! use genefold_vd::persistence::ArrowSpaceMetadata;
//! let builder = ArrowSpaceBuilder::new();
//! let (mut aspace, gl) = builder.build_for_persistence(data, "eigen", None);
//! let storage = LanceStorage::seed(...)
//!
//! // Seed metadata and save artifacts
//! let metadata = ArrowSpaceMetadata::seed_metadata_eigen(
//!     "my_index",
//!     builder,
//!     &gl,
//!     &mut aspace,
//!     &storage,
//! ).await?;
//!
//! // Later: load metadata to query
//! let loaded_metadata = storage.load_metadata().await?;
//! ```

use arrowspace::{builder::ArrowSpaceBuilder, core::ArrowSpace, graph::GraphLaplacian};
use log::{debug, info};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::HashMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use genegraph_storage::metadata::FileInfo;

use crate::persistence::params::{
    AspaceConfig, BuilderConfig, RecomputeStrategy, aspace_config_serde, builder_config_serde,
};
use crate::persistence::{StorageBackend, StorageResult};
use crate::{api::PipelineClap, persistence::StorageError};

/// Metadata for an ArrowSpace index persisted to Lance storage.
///
/// Tracks dataset dimensions, builder configuration, file locations, and pipeline context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArrowSpaceMetadata {
    pub name_id: String,
    pub nrows: usize,
    pub ncols: usize,
    #[serde(with = "builder_config_serde")]
    pub builder_config: BuilderConfig,
    #[serde(default, with = "aspace_config_serde")]
    pub aspace_config: Option<AspaceConfig>,
    pub files: HashMap<String, FileInfo>,
    pub created_at: String,
    pub pipeline: Option<PipelineClap>,
    /// Generation number of this committed dataset instance (#93, RFC #81-P5):
    /// 0 is the initial build (unsuffixed legacy layout); every `append`
    /// mints N+1 and commits it by atomically publishing the generation's
    /// metadata file. Monotonic per logical dataset.
    #[serde(default)]
    pub generation: u64,
    /// Rows added via `append` since the last full spectrum recompute (#33).
    /// 0 right after a build or a recompute; the recompute gate reads it.
    /// Shared atomics: metadata clones observe the same counters.
    #[serde(default, with = "append_stats_serde")]
    pub appended_since_recompute: Arc<AtomicUsize>,
    /// How many full Laplacian/spectrum recomputes this dataset has
    /// undergone via `append` (#33). Builds leave it at 0.
    #[serde(default, with = "append_stats_serde")]
    pub recompute_count: Arc<AtomicUsize>,
    /// Tombstones: row indices flagged removed (soft delete). Rows stay in
    /// the immutable artifacts; the query path filters them out and physical
    /// compaction remains a rebuild. Serde default keeps pre-tombstone
    /// metadata JSON loading unchanged.
    #[serde(default)]
    pub removed: Vec<usize>,
    /// Recompute strategy this dataset was built with (#37): every later
    /// `append` consults it unless the invocation overrides it. Serde default
    /// keeps pre-#37 metadata JSON loading unchanged (`ratio 0.1`).
    #[serde(default)]
    pub recompute_strategy: RecomputeStrategy,
}

/// serde bridge: `Arc<AtomicUsize>` persisted as a plain JSON number.
mod append_stats_serde {
    use super::*;

    pub fn serialize<S: Serializer>(v: &Arc<AtomicUsize>, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u64(v.load(Ordering::SeqCst) as u64)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<AtomicUsize>, D::Error> {
        let n = u64::deserialize(d)?;
        Ok(Arc::new(
            AtomicUsize::new(n.min(usize::MAX as u64) as usize),
        ))
    }
}

impl ArrowSpaceMetadata {
    /// Empty metadata object
    /// do not use in test, use seed_metadata_eigen instead
    fn new(name_id: &str, builder: ArrowSpaceBuilder) -> StorageResult<Self> {
        info!(
            "ArrowSpaceMetadata::new: creating metadata for '{}'",
            name_id
        );
        Ok(Self {
            name_id: name_id.to_string(),
            nrows: 0,
            ncols: 0,
            builder_config: BuilderConfig::from_map(&builder.builder_config_typed())?,
            aspace_config: None,
            files: HashMap::new(),
            created_at: chrono::Utc::now().to_rfc3339(),
            pipeline: None,
            generation: 0,
            appended_since_recompute: Arc::new(AtomicUsize::new(0)),
            recompute_count: Arc::new(AtomicUsize::new(0)),
            removed: Vec::new(),
            recompute_strategy: RecomputeStrategy::default(),
        })
    }

    /// Read metadata file from JSON
    pub async fn read(path: PathBuf) -> Result<Self, StorageError> {
        info!("Reading metadata from {:?}", path);
        let s = tokio::fs::read_to_string(path)
            .await
            .map_err(|e| StorageError::Io(e.to_string()))?;
        let md: ArrowSpaceMetadata = serde_json::from_str(&s).map_err(StorageError::Serde)?;
        info!("Metadata read successfully");
        Ok(md)
    }

    /// Standard Eigen pipeline metadata: complete in memory, **not persisted**.
    ///
    /// The caller owns the publish step (`save_metadata_json`) and must run it
    /// LAST, after the artifact set is durable (duva discipline, #45 WI6):
    /// the metadata file is the single commit pointer of a dataset, and
    /// publishing it before the artifacts makes a crashed build the
    /// resolvable-newest partial dataset (hazard 7).
    pub(crate) async fn seed_metadata_eigen<B: StorageBackend>(
        name_id: &str,
        builder: ArrowSpaceBuilder,
        gl: &GraphLaplacian,
        aspace: &mut ArrowSpace,
        storage: &B,
    ) -> Result<ArrowSpaceMetadata, StorageError> {
        info!(
            "ArrowSpaceMetadata::seed_metadata_eigen: seeding metadata for '{}' with nitems={}, nfeatures={}",
            name_id, aspace.nitems, aspace.nfeatures
        );

        let mut md = Self::new(name_id, builder)?
            .with_dimensions(aspace.nitems, aspace.nfeatures)
            .with_pipeline("eigen");
        md.aspace_config = Some(AspaceConfig::from_map(&aspace.arrowspace_config_typed())?);

        debug!("ArrowSpaceMetadata::seed_metadata_eigen: registering files");

        // populate all files needed for Eigen — canonical collection
        // filetypes (RFC #81-P1: kind derives via `for_filetype`; the P4
        // `graph` linkage rides the rawinput user properties, #46)
        let adjacency = &gl.extract_adjacency();
        let laplacian = &gl.matrix().clone();
        let lambdas = aspace.lambdas.as_slice();
        for (key, format, rows, cols, nnz) in [
            ("rawinput", "vectors", aspace.nitems, aspace.nfeatures, None),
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
            ("lambdas", "vector", lambdas.len(), 1, None),
        ] {
            let file_ = storage.file_path(key);
            debug!(
                "ArrowSpaceMetadata::seed_metadata_eigen: adding file {} ({}x{}, nnz={:?})",
                key, rows, cols, nnz
            );
            let mut info = FileInfo::new(
                file_.to_str().unwrap_or_default().to_string(),
                format,
                (rows, cols),
                nnz,
                None,
            )?;
            if key == "rawinput" {
                info.properties
                    .insert("graph".to_string(), "laplacian".to_string());
            }
            md = md.add_file(key, info);
        }

        debug!("ArrowSpaceMetadata::seed_metadata_eigen: metadata built (not published)");

        Ok(md)
    }

    pub fn with_dimensions(mut self, rows: usize, cols: usize) -> Self {
        debug!(
            "ArrowSpaceMetadata::with_dimensions: setting dimensions to {}x{}",
            rows, cols
        );
        self.nrows = rows;
        self.ncols = cols;
        self.builder_config.nitems = rows;
        self.builder_config.nfeatures = cols;
        self
    }

    pub fn with_pipeline(mut self, pipeline: &str) -> Self {
        debug!(
            "ArrowSpaceMetadata::with_pipeline: setting pipeline to '{}'",
            pipeline
        );
        self.pipeline = Some(PipelineClap::from_str(pipeline).unwrap());
        self
    }

    pub fn add_file(mut self, key: &str, info: FileInfo) -> Self {
        debug!(
            "ArrowSpaceMetadata::add_file: adding file '{}' ({})",
            key, info.filename
        );
        self.files.insert(key.to_string(), info);
        self
    }
}

/// Persist app-level metadata (ArrowSpaceMetadata) as JSON at the storage
/// metadata path. Artifact IO goes through genegraph-storage; this JSON file
/// stays application-owned until GeneMetadata grows generic properties.
///
/// The publish is **atomic** (tmp + fsync + rename, genegraph-storage #93):
/// the metadata file is the single commit pointer of a generation and must
/// never be observable half-written.
pub async fn save_metadata_json<B: StorageBackend>(
    storage: &B,
    metadata: &ArrowSpaceMetadata,
) -> StorageResult<PathBuf> {
    let path = storage.metadata_path();
    let s = serde_json::to_string_pretty(metadata).map_err(StorageError::Serde)?;
    genegraph_storage::generations::write_json_atomic(&path, &s)?;
    Ok(path)
}

/// Load app-level metadata JSON written by [`save_metadata_json`].
pub async fn load_metadata_json<B: StorageBackend>(
    storage: &B,
) -> StorageResult<ArrowSpaceMetadata> {
    ArrowSpaceMetadata::read(storage.metadata_path()).await
}
