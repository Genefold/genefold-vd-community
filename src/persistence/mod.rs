//! App-owned persistence (#23 Workstream B, #46).
//!
//! Artifact IO rides genegraph-storage's RFC #81 named collections,
//! registry-free: dense artifacts are vector-space collections
//! (`save_vectors_to_path`), graph artifacts are edge-list graph
//! collections with schema-declared f64 weights (`save_graph_to_path` —
//! bit-exact CSR round-trips), lambdas are kind-stamped scalar
//! vector-space collections. genefold owns its registry
//! ([`ArrowSpaceMetadata`], the per-generation commit pointer); no
//! `GeneMetadata` read or write ever occurs on these paths.
//!
//! The #51 producer contract: graph weights are persisted faithfully, and
//! adjacency carries the save-time `weight_range` assertion pinning the
//! kernel's (0, 1] bound — a forgotten producer transform fails loudly
//! instead of silently corrupting downstream lambda-tau scoring.

#![allow(async_fn_in_trait)]
pub mod discovery;
pub mod metadata;
pub mod params;

use genegraph_storage::graph::{GraphEdge, GraphWriteOptions, WeightType};
use genegraph_storage::traits::lance::LanceStorage as LanceIo;
use smartcore::linalg::basic::matrix::DenseMatrix;
use sprs::CsMat;
use std::collections::BTreeMap;

pub use genegraph_storage::StorageError;
pub use genegraph_storage::StorageResult;
pub use genegraph_storage::generations;
pub use genegraph_storage::lance_storage_graph::LanceStorageGraph as LanceStorage;
pub use genegraph_storage::metadata::FileInfo;
pub use genegraph_storage::traits::backend::StorageBackend;
pub use metadata::{ArrowSpaceMetadata, load_metadata_json, save_metadata_json};

/// Open a storage handle for any instance name, plain logical or
/// generation-qualified (`x__gN`): `LanceStorage::new` rejects the reserved
/// suffix since genegraph-storage 0.63 (#117-3), so committed generation
/// names read back through the parent handle + `scoped_generation` mint —
/// the blessed path for gen-qualified access (read-backs included).
pub fn storage_for_instance(base: String, instance: &str) -> StorageResult<LanceStorage> {
    let logical = generations::logical_name(instance).to_string();
    let parent = LanceStorage::new(base, logical)?;
    Ok(match generations::parse_generation(instance) {
        Some(generation) => parent.scoped_generation(generation),
        None => parent,
    })
}

/// Absolute form of a storage base path.
///
/// Relative `--out-dir`/`--db` values used to leak into persisted
/// `FileInfo::filename` entries, binding them to the writing process's
/// CWD (and breaking `metadata_is_seeded`'s base+filename join).
/// Purely lexical ([`std::path::absolute`]): no filesystem access, so it
/// also works for not-yet-created output directories.
pub fn absolute_base(dir: &str) -> String {
    std::path::absolute(dir)
        .unwrap_or_else(|_| std::path::PathBuf::from(dir))
        .to_string_lossy()
        .into_owned()
}

/// Collection-backed artifact IO (RFC #81, #46).
///
/// Registry-free: writes go through the `save_*_to_path` variants so the
/// single commit pointer stays genefold's own [`ArrowSpaceMetadata`]
/// (artifacts first, metadata LAST — duva discipline). Dense artifacts
/// are vector-space collections; graph artifacts are edge-list
/// collections whose f64 weights round-trip a CSR bit-exactly
/// (`StoredGraph::to_csr` at the API boundary); lambdas are scalar
/// vector-space collections gated by the dataset-level `kind` stamp.
pub trait ArtifactStore: StorageBackend + LanceIo {
    fn artifact_uri(&self, key: &str) -> StorageResult<String> {
        Self::path_to_uri(&self.file_path(key))
    }

    async fn put_dense(&self, key: &str, matrix: &DenseMatrix<f64>) -> StorageResult<()> {
        let batch = self.to_dense_record_batch(matrix)?;
        let mut properties = BTreeMap::new();
        if key == "rawinput" {
            // RFC #81-P4 linkage: the vector space references its graph.
            properties.insert("graph".to_string(), "laplacian".to_string());
        }
        self.save_vectors_to_path(&self.file_path(key), &batch, &properties)
            .await
    }

    async fn get_dense(&self, key: &str) -> StorageResult<DenseMatrix<f64>> {
        let batch = self.load_vectors_from_path(&self.file_path(key)).await?;
        self.from_dense_record_batch(&batch)
    }

    async fn put_sparse(&self, key: &str, matrix: &CsMat<f64>) -> StorageResult<()> {
        let mut edges = Vec::with_capacity(matrix.nnz());
        for (r, row) in matrix.outer_iterator().enumerate() {
            for (c, &v) in row.iter() {
                edges.push(GraphEdge::weighted(r as u64, c as u64, v));
            }
        }
        // #51: weights are persisted faithfully — the kernel (the producer's
        // fixed, data-independent transform) bounds adjacency weights in
        // (0, 1]; the assertion turns a forgotten transform into a typed
        // save-time failure. The laplacian is derived (negative
        // off-diagonals plus degrees) and carries no single interval.
        let weight_range = match key {
            "adjacency" => Some((0.0, 1.0)),
            _ => None,
        };
        let options = GraphWriteOptions {
            weight_type: WeightType::F64,
            weight_range,
            num_nodes: Some(matrix.rows() as u64),
            ..Default::default()
        };
        self.save_graph_to_path(&self.file_path(key), &edges, &options)
            .await
    }

    async fn get_sparse(&self, key: &str) -> StorageResult<CsMat<f64>> {
        // Strict read (#108): an unstamped dataset (pre-collections
        // triplets) is refused typed instead of silently resizing to
        // max_id + 1 and dropping trailing isolated vertices — the
        // documented rebuild requirement for old DBs, enforced at the API.
        let stored = self
            .load_graph_from_path_strict(&self.file_path(key))
            .await?;
        stored.to_csr()
    }

    async fn put_lambdas(&self, lambdas: &[f64]) -> StorageResult<()> {
        // Scalar vector-space collection: the upstream writer stamps the
        // dataset `kind` and the neutral `lambda` column name (#107).
        self.save_scalars_to_path(&self.file_path("lambdas"), lambdas)
            .await
    }

    async fn get_lambdas(&self) -> StorageResult<Vec<f64>> {
        self.load_scalars_from_path(&self.file_path("lambdas"))
            .await
    }
}

impl<T: StorageBackend + LanceIo> ArtifactStore for T {}
