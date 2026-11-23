use approx::relative_eq;
use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::core::ArrowItem;
use arrowspace::core::ArrowSpace;
use arrowspace::graph::GraphLaplacian;
use log::{debug, info};
use ordered_float::OrderedFloat;
use rayon::prelude::*;
use smartcore::linalg::basic::arrays::Array;
use smartcore::linalg::basic::matrix::DenseMatrix;
use sprs::CsMat;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::api::GeneFoldDB;
use crate::persistence::LanceStorage;
use crate::persistence::{
    ArrowSpaceMetadata, ArtifactStore, StorageBackend, StorageError, save_metadata_json,
};
use genegraph_storage::metadata::FileInfo;

/// Lightweight, non-materialised ArrowSpace view over Lance-backed data.
pub struct ArrowSpaceView<'g, B: StorageBackend> {
    /// Reference to the parent GeneFoldDB
    pub parent: &'g GeneFoldDB<B>,
    /// Logical metadata (name, dims, config)
    pub metadata: ArrowSpaceMetadata,
    /// Optional projected dimension (if JL was enabled)
    pub reduced_dim: Option<usize>,
}

impl<'a, B: ArtifactStore> ArrowSpaceView<'a, B> {
    /// Lazily load a single row from rawinput by index.
    pub async fn load_row(&self, idx: usize) -> Result<Vec<f64>, StorageError> {
        let data = self.parent.storage.get_dense("rawinput").await?;
        if idx >= data.shape().0 {
            return Err(StorageError::Invalid(format!(
                "no row {} in rawinput ({} rows)",
                idx,
                data.shape().0
            )));
        }
        let ncols = self.metadata.ncols;
        Ok((0..ncols).map(|c| *data.get((idx, c))).collect())
    }

    /// Lazily load all lambdas as a Vec<OrderedFloat<f64>
    pub async fn load_all_lambdas(&self) -> Result<Vec<OrderedFloat<f64>>, StorageError> {
        Ok(self
            .parent
            .storage
            .get_lambdas()
            .await?
            .into_iter()
            .map(OrderedFloat)
            .collect())
    }

    /// Lazily load Laplacian as a sparse matrix from storage.
    /// Shape is the true persisted (rows, cols) from the sparse roundtrip,
    /// not a rebuild from metadata.ncols (G10).
    pub async fn load_laplacian(&self) -> Result<CsMat<f64>, StorageError> {
        self.parent.storage.get_sparse("laplacian").await
    }

    /// Reject queries whose dimension does not match the index feature count.
    fn validate_query_dimension(&self, q: &[f64]) -> Result<(), StorageError> {
        if q.len() != self.metadata.ncols {
            return Err(StorageError::QueryError(format!(
                "query dimension {} does not match index dimension {}",
                q.len(),
                self.metadata.ncols
            )));
        }
        Ok(())
    }

    /// Prepare a query using ArrowSpace logic.
    pub async fn prepare_query(&self, q: Vec<f64>) -> Result<(Vec<f64>, f64), StorageError> {
        use log::{debug, info};

        info!(
            "ArrowSpaceView::prepare_query: starting with query dimension {}",
            q.len()
        );

        self.validate_query_dimension(&q)?;

        debug!("ArrowSpaceView::prepare_query: loading Laplacian from Lance");
        let laplacian = self.load_laplacian().await?;

        debug!("ArrowSpaceView::prepare_query: loading lambdas from Lance");
        let _lambdas = self.load_all_lambdas().await?; // kept for consistency, not used directly here

        debug!(
            "ArrowSpaceView::prepare_query: building GraphLaplacian with nnodes={}",
            laplacian.rows()
        );
        // #33-E: nnodes comes from the persisted artifact, not metadata.nrows
        // — after a resume-append, nrows exceeds the graph size.
        let nnodes = laplacian.rows();
        let gl = GraphLaplacian {
            init_data: DenseMatrix::<f64>::new(0, 0, vec![0.0; 0], true).unwrap(),
            matrix: laplacian,
            nnodes,
            graph_params: self.metadata.builder_config.graph_params(),
            energy: false,
        };

        debug!(
            "ArrowSpaceView::prepare_query: creating ArrowSpace with nrows={}, ncols={}",
            self.metadata.nrows, self.metadata.ncols
        );
        let aspace = ArrowSpace::empty_with_projection(
            self.metadata.builder_config.to_map(),
            self.metadata.nrows,
            self.metadata.ncols,
        );

        debug!("ArrowSpaceView::prepare_query: computing lambda_q");
        let lambda_q = aspace
            .try_prepare_query_item(&q, &gl)
            .map_err(|e| StorageError::QueryError(format!("query preparation failed: {e}")))?;

        debug!("ArrowSpaceView::prepare_query: projecting query vector");
        let q_prepared = aspace.project_query(q.as_slice());

        info!(
            "ArrowSpaceView::prepare_query: finished, lambda_q={}, prepared_dim={}",
            lambda_q,
            q_prepared.len()
        );

        Ok((q_prepared, lambda_q))
    }

    /// Lambda-range view over the dataset using an in-memory lambdas Vec.
    pub fn lambda_range_vec(
        &self,
        lambdas: &[OrderedFloat<f64>],
        lambda_q: OrderedFloat<f64>,
        eps: f64,
    ) -> Vec<usize> {
        let low = (lambda_q - eps).max(OrderedFloat(0.0));
        let high = (lambda_q + eps).min(OrderedFloat(1.0));

        lambdas
            .par_iter()
            .enumerate()
            .filter_map(|(i, &lv)| {
                if lv >= low && lv <= high {
                    Some(i)
                } else {
                    None
                }
            })
            .collect()
    }
}

impl<B: ArtifactStore> GeneFoldDB<B> {
    pub async fn seed(
        name: &str,
        storage_dir: &str,
        builder: ArrowSpaceBuilder,
        mut aspace: ArrowSpace,
        gl: GraphLaplacian,
        recompute_strategy: crate::persistence::params::RecomputeStrategy,
    ) -> Result<GeneFoldDB<LanceStorage>, StorageError> {
        // empty storage
        let storage = LanceStorage::new(storage_dir.to_string(), name.to_string())?;

        let adjacency = &gl.extract_adjacency();
        let laplacian = &gl.matrix().clone();
        let lambdas = aspace.lambdas.as_slice();

        // Save core files — artifacts FIRST (duva discipline, #45 WI6):
        // the metadata file is the single commit pointer and is published
        // only after the artifact set is durable, so a crashed build leaves
        // an invisible, gc-sweepable orphan instead of a partial dataset
        // that steals default discovery (hazard 7).
        storage.put_dense("rawinput", &aspace.data).await?;
        storage.put_sparse("adjacency", adjacency).await?;
        storage.put_sparse("laplacian", laplacian).await?;
        storage.put_lambdas(lambdas).await?;

        aspace.drop_data();
        info!("Pipeline artifacts saved successfully");

        if aspace
            .lambdas()
            .iter()
            .all(|&v| relative_eq!(v, 0.0, epsilon = 1e-10))
        {
            aspace.lambdas = storage.get_lambdas().await?;
            if aspace.lambdas.len() != aspace.nitems {
                return Err(StorageError::Invalid(format!(
                    "loaded {} lambdas but the index declares {} rows",
                    aspace.lambdas.len(),
                    aspace.nitems
                )));
            }
        }

        aspace.data = storage.get_dense("rawinput").await?;
        if aspace.data.shape() != (aspace.nitems, aspace.nfeatures) {
            return Err(StorageError::Invalid(format!(
                "loaded rawinput {}x{} but index is {}x{}",
                aspace.data.shape().0,
                aspace.data.shape().1,
                aspace.nitems,
                aspace.nfeatures
            )));
        }

        // Metadata built from the validated artifact state...
        let mut metadata: ArrowSpaceMetadata =
            ArrowSpaceMetadata::seed_metadata_eigen(name, builder, &gl, &mut aspace, &storage)
                .await?;
        metadata.recompute_strategy = recompute_strategy;
        Self::metadata_is_seeded(storage.base_path().as_path(), &metadata.files)?;
        // ...and published LAST: the commit pointer only lands once the
        // dataset is complete (crashes before this line are invisible
        // orphans, sweepable by `gc`).
        save_metadata_json(&storage, &metadata).await?;

        debug!("=== METADATA REGISTRATION SUMMARY ===");
        debug!("Registered files:");
        for (key, info) in &metadata.files {
            debug!(
                "  - {}: {} ({}x{})",
                key, info.filename, info.rows, info.cols
            );
        }
        debug!("ArrowSpace state:");
        debug!("  - subcentroids: {}", aspace.sub_centroids.is_some());
        debug!("  - centroid_map: {}", aspace.centroid_map.is_some());
        debug!(
            "  - subcentroid_lambdas: {}",
            aspace.subcentroid_lambdas.is_some()
        );
        debug!("  - item_norms: {}", aspace.item_norms.is_some());
        debug!(
            "  - cluster_assignments: {} entries",
            aspace.cluster_assignments.len()
        );
        debug!("=====================================");

        let db: GeneFoldDB<LanceStorage> = GeneFoldDB {
            pipeline: metadata.pipeline.unwrap(),
            repository: metadata,
            storage: Box::new(storage),
            arrowspace: Box::new(aspace),
            row_order: std::sync::OnceLock::new(),
            row_norms: std::sync::OnceLock::new(),
            laplacian_cache: tokio::sync::OnceCell::new(),
        };

        Ok(db)
    }

    /// Spawn a database instance from an existing seeded directory,
    /// resolving multi-dataset directories deterministically (newest first).
    pub async fn spawn(base_path: String) -> Result<GeneFoldDB<LanceStorage>, StorageError> {
        Self::spawn_with(base_path, None).await
    }

    /// Spawn with an explicit dataset selector (`--dataset <name_id>`;
    /// `None` / `.latest` resolve deterministically, see
    /// [`crate::persistence::discovery`]).
    pub async fn spawn_with(
        base_path: String,
        selector: Option<&str>,
    ) -> Result<GeneFoldDB<LanceStorage>, StorageError> {
        use crate::persistence::discovery::{self, DiscoveryError};

        let summary = discovery::resolve(Path::new(&base_path), selector)
            .await
            .map_err(|e| match e {
                DiscoveryError::Missing(base) => StorageError::Invalid(format!(
                    "no metadata exists in base path {}",
                    base.display()
                )),
                DiscoveryError::DatasetNotFound { .. } => StorageError::Invalid(e.to_string()),
                DiscoveryError::Unreadable(_, inner) => inner,
            })?;
        Self::spawn_from(summary.metadata_path, base_path).await
    }

    /// Spawn from an explicit metadata path (discovery already resolved).
    pub async fn spawn_from(
        md_path: std::path::PathBuf,
        base_path: String,
    ) -> Result<GeneFoldDB<LanceStorage>, StorageError> {
        let metadata = ArrowSpaceMetadata::read(md_path).await?;
        debug!("Query ArrowSpaceMetadata: {:?}", metadata);
        let storage =
            crate::persistence::storage_for_instance(base_path.clone(), &metadata.name_id)?;
        info!(
            "{} Query storage created on {}",
            storage.get_name(),
            base_path
        );
        let aspace_config = metadata
            .aspace_config
            .clone()
            .ok_or_else(|| StorageError::Invalid("missing aspace_config".into()))?;
        let mut aspace = Box::new(ArrowSpace::from_config(aspace_config.to_map()));
        debug!("Empty ArrowSpace created!");

        // Load lambdas (required)
        let lambdas = storage.get_lambdas().await.map_err(|e| {
            StorageError::Invalid(format!(
                "Failed to load lambdas from storage at '{}': {}",
                storage.file_path("lambdas").display(),
                e
            ))
        })?;

        debug!("Spawned {} lambda values", lambdas.len());
        let raw: Vec<f64> = if aspace_config.range_lambdas > 0.0 {
            lambdas
                .iter()
                .map(|&l| aspace_config.min_lambdas + l * aspace_config.range_lambdas)
                .collect()
        } else {
            lambdas
        };
        aspace.lambdas = raw;
        aspace.normalise_lambdas();

        // Load rawinput into the ArrowSpace: try_search_lambda_aware iterates
        // items via get_item(), which reads .data (empty after from_config).
        // Mirrors the seed() path. Regression: CLI query on a spawned DB
        // panicked on an out-of-range matrix view.
        aspace.data = storage.get_dense("rawinput").await?;
        if aspace.data.shape() != (aspace.nitems, aspace.nfeatures) {
            return Err(StorageError::Invalid(format!(
                "loaded rawinput {}x{} but index is {}x{}",
                aspace.data.shape().0,
                aspace.data.shape().1,
                aspace.nitems,
                aspace.nfeatures
            )));
        }

        // Coherence: from_config starts the sorted λτ index empty; rebuild it
        // over the loaded lambdas so the resumed DB carries complete state.
        if !aspace.lambdas.is_empty() {
            aspace.build_lambdas_sorted();
        }

        let db: GeneFoldDB<LanceStorage> = GeneFoldDB {
            pipeline: metadata.pipeline.unwrap(),
            repository: metadata,
            storage: Box::new(storage),
            arrowspace: aspace,
            row_order: std::sync::OnceLock::new(),
            row_norms: std::sync::OnceLock::new(),
            laplacian_cache: tokio::sync::OnceCell::new(),
        };
        Ok(db)
    }

    /// Load a Lance-backed ArrowSpace view:
    ///
    /// - uses ArrowSpaceMetadata to locate Lance artefacts
    /// - loads rawinput, Laplacian, lambdas from Lance
    /// - rebuilds logical ArrowSpace config (projection, normalisation, etc.)
    ///
    /// The returned view is a lightweight adaptor that lets genefold use
    /// ArrowSpace query logic while reading the full dataset from Lance.
    pub async fn load_view<'g>(&'g self) -> Result<ArrowSpaceView<'g, B>, StorageError> {
        let metadata = self.repository.clone();

        let reduced_dim = metadata
            .aspace_config
            .as_ref()
            .and_then(|config| config.projection.as_ref())
            .map(|projection| projection.reduced_dim);

        Ok(ArrowSpaceView {
            parent: self,
            metadata,
            reduced_dim,
        })
    }

    /// Helper: Load GraphLaplacian from storage with config from metadata.
    ///
    /// The reconstructed Laplacian is cached for the life of the instance
    /// (#57-C): artifact sets are immutable per generation, so the first
    /// read serves every later query and the per-query lance read + CSR
    /// rebuild disappears from the hot path. Cache hits share one `Arc`
    /// allocation (no CSR deep-clone per query) and the async cell
    /// serialises racing first loads onto a single build (#58 review).
    pub(crate) async fn prepare_laplacian(&self) -> Result<Arc<GraphLaplacian>, StorageError> {
        self.laplacian_cache
            .get_or_try_init(|| async {
                debug!("load_graph_laplacian: loading Laplacian matrix from storage");
                let laplacian = self.storage.get_sparse("laplacian").await?;
                let nnodes = laplacian.rows();

                // #33-E: nnodes derives from the persisted artifact shape, not
                // metadata.nrows — after a resume-append, nrows exceeds the graph
                // size and a nrows-derived nnodes would feed a lie to the λτ
                // machinery.
                debug!(
                    "load_graph_laplacian: reconstructing GraphLaplacian with nnodes={}",
                    nnodes
                );

                let gl = GraphLaplacian {
                    init_data: DenseMatrix::<f64>::new(0, 0, vec![0.0; 0], true).map_err(|e| {
                        StorageError::Invalid(format!("Failed to create empty matrix: {}", e))
                    })?,
                    matrix: laplacian,
                    nnodes,
                    graph_params: self.repository.builder_config.graph_params(),
                    energy: false,
                };
                Ok(Arc::new(gl))
            })
            .await
            .map(Arc::clone)
    }

    /// Dataset identity for external consumers (logs, the server crate):
    /// `name_id` and the stored `(nrows, ncols)`.
    pub fn identity(&self) -> (&str, usize, usize) {
        (
            self.repository.name_id.as_str(),
            self.repository.nrows,
            self.repository.ncols,
        )
    }

    /// Eigen pipeline query returning (index, score) pairs (#35-2): the
    /// CLI needs scores for stdout/JSON output; `query_eigen` keeps the
    /// vector-returning surface for existing callers.
    pub async fn query_eigen_scored(
        &self,
        q: Vec<f64>,
        tau: f64,
    ) -> Result<Vec<(usize, f64)>, StorageError> {
        info!(
            "query_eigen_scored: starting query with vector dimension {}",
            q.len()
        );

        crate::api::search::validate_tau(tau)?;
        if q.len() != self.repository.ncols {
            return Err(StorageError::QueryError(format!(
                "query dimension {} does not match index dimension {}",
                q.len(),
                self.repository.ncols
            )));
        }

        let gl = self.prepare_laplacian().await?;
        let k = self.repository.builder_config.graph.topk;

        debug!("query_eigen_scored: searching with k={}, tau={}", k, tau);
        let lambda_q = self
            .arrowspace
            .try_prepare_query_item(&q, &gl)
            .map_err(|e| StorageError::QueryError(format!("query preparation failed: {e}")))?;
        let query_item = ArrowItem::new(&q, lambda_q);

        // Tombstones (soft delete): widen the candidate pool by the number
        // of flagged rows, drop them from the results, truncate back to k —
        // so a flagged row never occupies a slot a live row could fill.
        let removed = &self.repository.removed;
        let results = if removed.is_empty() {
            self.arrowspace
                .try_search_lambda_aware(&query_item, k, tau)
                .map_err(|e| StorageError::QueryError(format!("search failed: {e}")))?
        } else {
            let mut results = self
                .arrowspace
                .try_search_lambda_aware(&query_item, k + removed.len(), tau)
                .map_err(|e| StorageError::QueryError(format!("search failed: {e}")))?;
            let tombstones: std::collections::HashSet<usize> = removed.iter().copied().collect();
            results.retain(|(idx, _)| !tombstones.contains(idx));
            results.truncate(k);
            results
        };

        info!(
            "query_eigen_scored: found {} results via ArrowSpace search",
            results.len()
        );
        Ok(results)
    }

    /// Rows as `(λ_i, i)` in non-decreasing λ, materialised once per
    /// instance from the sorted index (#57-B).
    fn row_order(&self) -> &[(f64, usize)] {
        self.row_order
            .get_or_init(|| self.arrowspace.lambdas_sorted.iterator().collect())
    }

    /// Per-row L2 norms, materialised once per instance (#57-B).
    fn row_norms(&self) -> &[f64] {
        self.row_norms.get_or_init(|| {
            (0..self.arrowspace.nitems)
                .map(|i| crate::api::search::row_norm(&self.arrowspace, i))
                .collect()
        })
    }

    /// Banded exact top-k (#57-B): same results as `query_eigen_scored`,
    /// found by walking rows outward from the query lambda and pruning on
    /// the score bound; worst case is a full scan.
    pub async fn query_eigen_scored_banded(
        &self,
        q: Vec<f64>,
        tau: f64,
    ) -> Result<Vec<(usize, f64)>, StorageError> {
        Ok(self.query_eigen_scored_banded_stats(q, tau).await?.0)
    }

    /// Same as `query_eigen_scored_banded`, plus the number of rows scored
    /// (proof of pruning for tests and latency reporting).
    pub async fn query_eigen_scored_banded_stats(
        &self,
        q: Vec<f64>,
        tau: f64,
    ) -> Result<(Vec<(usize, f64)>, usize), StorageError> {
        info!(
            "query_eigen_scored_banded: starting query with vector dimension {}",
            q.len()
        );

        crate::api::search::validate_tau(tau)?;
        if q.len() != self.repository.ncols {
            return Err(StorageError::QueryError(format!(
                "query dimension {} does not match index dimension {}",
                q.len(),
                self.repository.ncols
            )));
        }

        let gl = self.prepare_laplacian().await?;
        let k = self.repository.builder_config.graph.topk;

        debug!(
            "query_eigen_scored_banded: searching with k={}, tau={}",
            k, tau
        );
        let lambda_q = self
            .arrowspace
            .try_prepare_query_item(&q, &gl)
            .map_err(|e| StorageError::QueryError(format!("query preparation failed: {e}")))?;
        if lambda_q == 0.0 {
            return Err(StorageError::QueryError(format!(
                "search failed: {}",
                arrowspace::error::ArrowSpaceError::DegenerateLambda { raw: lambda_q }
            )));
        }

        // Tombstones widen the pool exactly like the scan path, so a
        // flagged row never occupies a slot a live row could fill.
        let removed = &self.repository.removed;
        let (mut results, visited) = if removed.is_empty() {
            crate::api::search::search_banded(
                &self.arrowspace,
                self.row_order(),
                self.row_norms(),
                &q,
                lambda_q,
                tau,
                k,
            )
        } else {
            let (mut results, visited) = crate::api::search::search_banded(
                &self.arrowspace,
                self.row_order(),
                self.row_norms(),
                &q,
                lambda_q,
                tau,
                k + removed.len(),
            );
            let tombstones: std::collections::HashSet<usize> = removed.iter().copied().collect();
            results.retain(|(idx, _)| !tombstones.contains(idx));
            results.truncate(k);
            (results, visited)
        };
        results.shrink_to_fit();

        info!(
            "query_eigen_scored_banded: scored {} of {} rows, returning {} results",
            visited,
            self.arrowspace.nitems,
            results.len()
        );
        Ok((results, visited))
    }

    /// Eigen pipeline query implemented via ArrowSpace search.
    ///
    /// Uses ArrowSpace's built-in lambda-aware search instead of manually
    /// scoring candidates. This delegates all search logic to ArrowSpace,
    /// which handles lambda preparation, candidate filtering, and scoring.
    pub async fn query_eigen(
        &self,
        q: Vec<f64>,
        alpha: f64,
    ) -> Result<Vec<(usize, Vec<f64>)>, StorageError> {
        let results = self.query_eigen_scored(q, alpha).await?;

        // Convert ArrowItem results back to Vec<Vec<f64>>
        let result_vecs: Vec<(usize, Vec<f64>)> = results
            .into_iter()
            .map(|(idx, _score)| {
                let item = self.arrowspace.get_item(idx);
                (idx, item.item)
            })
            .collect();

        info!("query_eigen: returning {} results", result_vecs.len());
        Ok(result_vecs)
    }

    /// global check after metadata is seeded, all files should be initialised
    fn metadata_is_seeded(
        base_path: &Path,
        files: &HashMap<String, FileInfo>,
    ) -> Result<(), StorageError> {
        for (key, fi) in files {
            let p = base_path.join(&fi.filename);

            // Critical files that must always exist
            let is_critical = matches!(
                key.as_str(),
                "rawinput" | "adjacency" | "laplacian" | "lambdas"
            );

            if is_critical {
                if !p.exists() {
                    return Err(StorageError::Invalid(format!(
                        "Critical file '{}' must exist at {:?}",
                        key, p
                    )));
                }
                debug!("Validated critical file: {:?}", p);
            } else if !p.exists() {
                debug!("Optional file '{}' not found at {:?}", key, p);
            }
        }
        Ok(())
    }
}
