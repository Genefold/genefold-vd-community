//pub mod adapter;
pub mod db;
pub mod genefold;
pub mod search;
pub mod stats;
pub mod traits;

use arrowspace::core::ArrowSpace;
use arrowspace::graph::GraphLaplacian;
use clap::ValueEnum;
use log::{debug, info};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

use sprs::CsMat;

use crate::api::traits::Database;
use crate::persistence::{ArrowSpaceMetadata, ArtifactStore, StorageBackend, StorageError};

#[derive(Copy, Clone, Eq, PartialEq, ValueEnum, Debug, Serialize, Deserialize)]
pub enum PipelineClap {
    Eigen,
}

impl fmt::Display for PipelineClap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            PipelineClap::Eigen => "eigen",
        };
        write!(f, "{}", s)
    }
}

impl FromStr for PipelineClap {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "eigen" => Ok(PipelineClap::Eigen),
            _ => Err(format!("Invalid pipeline: '{}'. Expected 'eigen'", s)),
        }
    }
}

pub struct GeneFoldDB<B: StorageBackend> {
    pub(crate) pipeline: PipelineClap,
    pub(crate) repository: ArrowSpaceMetadata,
    pub(crate) storage: Box<B>,
    pub(crate) arrowspace: Box<ArrowSpace>,
    /// (λ_i, i) pairs in non-decreasing λ, built once per instance from
    /// the sorted index (#57-B banded search).
    pub(crate) row_order: std::sync::OnceLock<Vec<(f64, usize)>>,
    /// Per-row L2 norms, built once per instance (#57-B banded search).
    pub(crate) row_norms: std::sync::OnceLock<Vec<f64>>,
    /// Reconstructed feature-space GraphLaplacian, loaded once per
    /// instance: artifact sets are immutable per generation, so the first
    /// read serves every later query (#57-C). `Arc` + async cell: cache
    /// hits share the allocation instead of deep-cloning the CSR, and
    /// racing first loads converge on one build (#58 review).
    pub(crate) laplacian_cache: tokio::sync::OnceCell<std::sync::Arc<GraphLaplacian>>,
}

impl<B: ArtifactStore> Database<B> for GeneFoldDB<B> {
    async fn adjacency(&self) -> Result<CsMat<f64>, StorageError> {
        info!("Loading adjacency matrix");

        // Get adjacency file info from metadata
        let adjacency_info = self
            .repository
            .files
            .get("adjacency")
            .ok_or_else(|| StorageError::Invalid("adjacency not found in metadata".into()))?;

        debug!(
            "Adjacency: {} x {}, nnz = {:?}",
            adjacency_info.rows, adjacency_info.cols, adjacency_info.nnz
        );

        // Load from storage (registry-free path; load_sparse reads genegraph's
        // GeneMetadata registry which cannot parse our ArrowSpaceMetadata)
        let adjacency = self.storage.get_sparse("adjacency").await?;

        // Validate dimensions match metadata
        if adjacency.rows() != adjacency_info.rows || adjacency.cols() != adjacency_info.cols {
            return Err(StorageError::Invalid(format!(
                "Adjacency dimensions mismatch: expected {}x{}, got {}x{}",
                adjacency_info.rows,
                adjacency_info.cols,
                adjacency.rows(),
                adjacency.cols()
            )));
        }

        info!(
            "✓ Loaded adjacency: {} x {}, nnz = {}",
            adjacency.rows(),
            adjacency.cols(),
            adjacency.nnz()
        );

        Ok(adjacency)
    }

    async fn laplacian(&self) -> Result<CsMat<f64>, StorageError> {
        info!("Loading Laplacian matrix");

        // Get laplacian file info from metadata
        let laplacian_info = self
            .repository
            .files
            .get("laplacian")
            .ok_or_else(|| StorageError::Invalid("laplacian not found in metadata".into()))?;

        debug!(
            "Laplacian: {} x {}, nnz = {:?}",
            laplacian_info.rows, laplacian_info.cols, laplacian_info.nnz
        );

        // Load from storage (registry-free path; load_sparse reads genegraph's
        // GeneMetadata registry which cannot parse our ArrowSpaceMetadata)
        let laplacian = self.storage.get_sparse("laplacian").await?;

        // Validate dimensions match metadata
        if laplacian.rows() != laplacian_info.rows || laplacian.cols() != laplacian_info.cols {
            return Err(StorageError::Invalid(format!(
                "Laplacian dimensions mismatch: expected {}x{}, got {}x{}",
                laplacian_info.rows,
                laplacian_info.cols,
                laplacian.rows(),
                laplacian.cols()
            )));
        }

        info!(
            "✓ Loaded Laplacian: {} x {}, nnz = {}",
            laplacian.rows(),
            laplacian.cols(),
            laplacian.nnz()
        );

        Ok(laplacian)
    }

    async fn lambdas(&self) -> Result<Vec<f64>, StorageError> {
        info!("Loading lambda eigenvalues");

        // Get lambdas file info from metadata
        let lambdas_info = self
            .repository
            .files
            .get("lambdas")
            .ok_or_else(|| StorageError::Invalid("lambdas not found in metadata".into()))?;

        debug!("Lambdas: {} values", lambdas_info.rows);

        // Load from storage
        let lambdas = self.storage.load_lambdas().await?;

        // Validate length matches metadata
        if lambdas.len() != lambdas_info.rows {
            return Err(StorageError::Invalid(format!(
                "Lambdas length mismatch: expected {}, got {}",
                lambdas_info.rows,
                lambdas.len()
            )));
        }

        info!("✓ Loaded {} lambda values", lambdas.len());

        Ok(lambdas)
    }
}

impl<B: StorageBackend> fmt::Debug for GeneFoldDB<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeneFoldDB")
            .field("pipeline", &self.pipeline)
            .field("name_id", &self.repository.name_id)
            .field("nrows", &self.repository.nrows)
            .field("ncols", &self.repository.ncols)
            .field("storage_base", &self.storage.get_base())
            .field("files_count", &self.repository.files.len())
            .field("created_at", &self.repository.created_at)
            .field(
                "has_projection",
                &self.arrowspace.projection_matrix.is_some(),
            )
            .field("reduced_dim", &self.arrowspace.reduced_dim)
            .field("nclusters", &self.arrowspace.n_clusters)
            .field("has_subcentroids", &self.arrowspace.sub_centroids.is_some())
            .field("has_centroid_map", &self.arrowspace.centroid_map.is_some())
            .finish()
    }
}

impl<B: StorageBackend> fmt::Display for GeneFoldDB<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "GeneFoldDB '{}'", self.repository.name_id)?;
        writeln!(f, "  Pipeline: {:?}", self.pipeline)?;
        writeln!(
            f,
            "  Dimensions: {} rows × {} cols",
            self.repository.nrows, self.repository.ncols
        )?;
        writeln!(f, "  Storage: {}", self.storage.get_base())?;
        writeln!(f, "  Files: {}", self.repository.files.len())?;

        // ArrowSpace info
        if let Some(reduced_dim) = self.arrowspace.reduced_dim {
            writeln!(
                f,
                "  Projected: {} → {} dims",
                self.repository.ncols, reduced_dim
            )?;
        }

        if self.arrowspace.n_clusters > 0 {
            writeln!(f, "  Clusters: {}", self.arrowspace.n_clusters)?;
        }

        write!(f, "  Created: {}", self.repository.created_at)
    }
}
