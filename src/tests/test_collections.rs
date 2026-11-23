//! Workstream B (#46): artifacts persist as RFC #81 named collections.
//!
//! The ArtifactStore seam is reimplemented on genegraph-storage 0.60
//! collection IO: dense artifacts are vector-space collections
//! (`save_vectors_to_path`), graph artifacts are edge-list graph
//! collections with f64 weights (`save_graph_to_path` — bit-exact CSR
//! round-trips), lambdas are kind-stamped scalar vector-space collections.
//! Graph collections carry the #51 producer-side contract: adjacency
//! weights are kernel-bounded in (0, 1] and the save-time `weight_range`
//! assertion fails loudly if that invariant is ever broken. Legacy
//! triplet-layout graph artifacts fail typed (rebuild required).

use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use genegraph_storage::traits::lance::LanceStorage as LanceIo;
use smartcore::linalg::basic::arrays::Array;
use smartcore::linalg::basic::matrix::DenseMatrix;
use sprs::CsMat;

use crate::cli::BuildArgs;
use crate::cli::build::cmd_build;
use crate::persistence::{ArrowSpaceMetadata, ArtifactStore, LanceStorage};
use crate::tests::{init, tmp_dir};

/// Build a 150x65 DB with the new-test seed (3407) into `out_dir`.
async fn build_fixture(out_dir: &Path, name: &str) {
    init();
    let input = out_dir.join(format!("{name}_input.lance"));
    let (_p, data) = crate::tests::test_data::create_lance_input(input.clone()).await;
    let args = BuildArgs {
        data_path: input.to_string_lossy().to_string(),
        out_dir: out_dir.to_string_lossy().to_string(),
        name: name.to_string(),
        eps: 0.5,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        tau_mode: "median".to_string(),
        normalise: false,
        reduce_dim: false,
        rp_eps: 0.1,
        clustering_seed: Some(3407),
        deterministic: true,
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };
    cmd_build(args)
        .await
        .unwrap_or_else(|e| panic!("fixture build of {name} must succeed: {e}"));
    drop(data);
}

fn scratch_storage(dir: &Path) -> LanceStorage {
    LanceStorage::new(dir.to_string_lossy().to_string(), "collspec".to_string())
        .expect("storage for test")
}

/// CSR with a diagonal, negative off-diagonals and an isolated row — the
/// shape of a real laplacian (degree-0 vertex included).
fn laplacian_like_csr() -> CsMat<f64> {
    let mut trimat = sprs::TriMat::new((4, 4));
    trimat.add_triplet(0, 0, 1.5);
    trimat.add_triplet(0, 1, -0.5);
    trimat.add_triplet(1, 0, -0.5);
    trimat.add_triplet(1, 1, 0.5);
    // row 2: isolated vertex (degree 0) — no stored entries
    trimat.add_triplet(3, 3, 2.0);
    trimat.to_csr()
}

fn assert_bit_exact_triplets(a: &CsMat<f64>, b: &CsMat<f64>) {
    assert_eq!(a.shape(), b.shape(), "shape preserved");
    assert_eq!(a.nnz(), b.nnz(), "structure preserved");
    for (ro, bo) in a.outer_iterator().zip(b.outer_iterator()) {
        for ((ca, &va), (cb, &vb)) in ro.iter().zip(bo.iter()) {
            assert_eq!(ca, cb, "coordinates preserved");
            assert_eq!(
                va.to_bits(),
                vb.to_bits(),
                "values bit-exact at ({ca},{cb})"
            );
        }
    }
}

/// Dense artifacts are vector-space collections: bit-exact round-trip.
#[tokio::test(flavor = "multi_thread")]
async fn test_dense_artifact_roundtrips_bit_exact_through_vectors_collection() {
    let tmp = tmp_dir("test_dense_artifact_roundtrips_bit_exact");
    let storage = scratch_storage(tmp.path());
    let matrix =
        DenseMatrix::from_2d_vec(&vec![vec![0.1, -2.5, 3.25], vec![1.0 / 3.0, 0.0, 7.0]]).unwrap();
    storage.put_dense("rawinput", &matrix).await.unwrap();
    let back = storage.get_dense("rawinput").await.unwrap();
    assert_eq!(back.shape(), (2, 3));
    for r in 0..2 {
        for c in 0..3 {
            assert_eq!(
                back.get((r, c)).to_bits(),
                matrix.get((r, c)).to_bits(),
                "bit-exact at ({r},{c})"
            );
        }
    }
}

/// Graph artifacts are f64 edge-list collections: bit-exact round-trip
/// including isolated vertices and diagonal degrees.
#[tokio::test(flavor = "multi_thread")]
async fn test_graph_artifacts_roundtrip_bit_exact_through_edge_list_collection() {
    let tmp = tmp_dir("test_graph_artifacts_roundtrip_bit_exact");
    let storage = scratch_storage(tmp.path());
    let csr = laplacian_like_csr();
    assert_eq!(csr.nnz(), 5, "fixture holds an isolated row");

    storage.put_sparse("laplacian", &csr).await.unwrap();
    let back = storage.get_sparse("laplacian").await.unwrap();
    assert_bit_exact_triplets(&csr, &back);
}

/// #51: adjacency weights are kernel-bounded in (0, 1]; the save-time
/// `weight_range` assertion fails loudly (typed) if the producer
/// transform is ever forgotten. Other graph keys carry no assertion.
#[tokio::test(flavor = "multi_thread")]
async fn test_adjacency_weight_range_assertion_rejects_out_of_band_kernel() {
    let tmp = tmp_dir("test_adjacency_weight_range_assertion");
    let storage = scratch_storage(tmp.path());

    let mut out_of_band = sprs::TriMat::new((2, 2));
    out_of_band.add_triplet(0, 1, 1.5);
    out_of_band.add_triplet(1, 0, 0.5);
    let out_of_band = out_of_band.to_csr();
    let err = storage
        .put_sparse("adjacency", &out_of_band)
        .await
        .unwrap_err();
    match err {
        crate::persistence::StorageError::Invalid(ref msg) => {
            assert!(
                msg.contains("weight_range") || msg.contains("weight"),
                "typed error must name the weight contract, got: {msg}"
            );
        }
        other => panic!("expected typed weight-range error, got: {other:?}"),
    }

    let mut in_band = sprs::TriMat::new((2, 2));
    in_band.add_triplet(0, 1, 0.5);
    in_band.add_triplet(1, 0, 0.5);
    let in_band = in_band.to_csr();
    storage
        .put_sparse("adjacency", &in_band)
        .await
        .expect("in-band adjacency weights save cleanly");
    let back = storage.get_sparse("adjacency").await.unwrap();
    assert_bit_exact_triplets(&in_band, &back);
}

/// Lambdas are kind-stamped scalar vector-space collections: the round-trip
/// is exact and the dataset kind is stamped for the upstream kind gate.
#[tokio::test(flavor = "multi_thread")]
async fn test_lambdas_roundtrip_kind_gated_scalar_collection() {
    let tmp = tmp_dir("test_lambdas_roundtrip_kind_gated");
    let storage = scratch_storage(tmp.path());
    let lambdas = vec![0.1, -0.2, 3.0e-4, 0.0];

    storage.put_lambdas(&lambdas).await.unwrap();
    let back = storage.get_lambdas().await.unwrap();
    assert_eq!(back.len(), lambdas.len());
    for (a, b) in back.iter().zip(lambdas.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // The dataset kind stamp is what makes the collection uniformly
    // loadable through the upstream scalar reader.
    let batch = storage
        .read_lance_all_batches_async(storage.artifact_uri("lambdas").unwrap())
        .await
        .unwrap();
    assert_eq!(
        batch.schema().metadata().get("kind").map(String::as_str),
        Some("vector-space"),
        "scalar collection must carry the vector-space kind stamp"
    );
}

/// A built DB stamps the canonical collection kinds and the P4 graph
/// linkage on its committed metadata.
#[tokio::test(flavor = "multi_thread")]
async fn test_built_metadata_stamps_collection_kinds_and_graph_linkage() {
    let tmp = tmp_dir("test_built_metadata_stamps_collection_kinds");
    let db_dir = tmp.path();
    build_fixture(db_dir, "coll_meta").await;
    let summaries = crate::persistence::discovery::list_summaries(db_dir).await;
    assert_eq!(summaries.len(), 1);
    let name = summaries[0].name_id.clone();

    let md = ArrowSpaceMetadata::read(db_dir.join(format!("{name}_metadata.json")))
        .await
        .unwrap();
    let rawinput = &md.files["rawinput"];
    assert_eq!(rawinput.filetype, "vectors");
    assert_eq!(
        rawinput.kind,
        Some(genegraph_storage::metadata::CollectionKind::VectorSpace)
    );
    assert_eq!(
        rawinput.properties.get("graph").map(String::as_str),
        Some("laplacian"),
        "P4 linkage: the vector space references its graph"
    );
    for key in ["adjacency", "laplacian"] {
        let info = &md.files[key];
        assert_eq!(info.filetype, "graph");
        assert_eq!(
            info.kind,
            Some(genegraph_storage::metadata::CollectionKind::Graph)
        );
    }
    assert_eq!(md.files["lambdas"].filetype, "vector");
    assert_eq!(
        md.files["lambdas"].kind,
        Some(genegraph_storage::metadata::CollectionKind::VectorSpace)
    );
}

/// The full artifact set of a built DB verifies clean on the collection
/// layout (shapes cross-checked against the metadata registry).
#[tokio::test(flavor = "multi_thread")]
async fn test_verify_passes_on_collection_layout() {
    let tmp = tmp_dir("test_verify_passes_on_collection_layout");
    let db_dir = tmp.path();
    build_fixture(db_dir, "coll_verify").await;
    let report = crate::cli::verify::verify_db(&db_dir.to_string_lossy(), None)
        .await
        .expect("verify must succeed");
    assert!(report.all_ok(), "collection layout verifies clean");
    assert_eq!(report.nrows, 150);
}

/// Legacy triplet-layout graph artifacts (pre-collections) fail typed on
/// load — a rebuild is required, never a panic.
#[tokio::test(flavor = "multi_thread")]
async fn test_legacy_sparse_artifact_fails_typed_rebuild_required() {
    let tmp = tmp_dir("test_legacy_sparse_artifact_fails_typed");
    let storage = scratch_storage(tmp.path());
    // The pre-collections sparse layout: row/col/value triplets.
    let schema = Schema::new(vec![
        Field::new("row", DataType::UInt64, false),
        Field::new("col", DataType::UInt64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(UInt64Array::from(vec![0u64, 1u64])),
            Arc::new(UInt64Array::from(vec![1u64, 0u64])),
            Arc::new(Float64Array::from(vec![0.5, 0.5])),
        ],
    )
    .unwrap();
    let uri = storage.artifact_uri("adjacency").unwrap();
    storage.write_lance_batch_async(uri, batch).await.unwrap();

    let err = storage.get_sparse("adjacency").await.unwrap_err();
    match err {
        crate::persistence::StorageError::Invalid(_) => {}
        other => panic!("expected typed load failure for legacy layout, got: {other:?}"),
    }
}
