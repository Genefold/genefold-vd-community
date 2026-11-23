use crate::persistence::ArtifactStore;
use crate::persistence::LanceStorage;
use crate::persistence::{ArrowSpaceMetadata, StorageBackend};
use crate::persistence::{load_metadata_json, save_metadata_json};
use crate::tests::tmp_dir;
use genegraph_storage::metadata::FileInfo;

use log::debug;
use std::path::PathBuf;

use approx::{assert_relative_eq, relative_eq};
use arrowspace::builder::{ArrowSpaceBuilder, PipelineKind};
use smartcore::linalg::basic::arrays::{Array, Array2};
use smartcore::linalg::basic::matrix::DenseMatrix;
use sprs::CsMat;

/// Initialise a test dataset with basic builder values
/// To instantiate: `let (aspace, gl) = builder.build_for_persistence(data, PipelineKind::Eigen)`
async fn init_test_builder(
    instance_name: &str,
) -> (
    tempfile::TempDir,
    LanceStorage,
    ArrowSpaceBuilder,
    DenseMatrix<f64>,
) {
    let data = crate::tests::test_data::make_energy_test_dataset(50, 100, 42);
    let base = tmp_dir("init_test_builder");
    let storage = LanceStorage::new(
        base.path().to_string_lossy().to_string(),
        instance_name.to_string(),
    )
    .expect("storage for test");

    let data = DenseMatrix::<f64>::from_iterator(data.iter().flatten().copied(), 50, 100, 0);
    let builder = ArrowSpaceBuilder::new()
        .with_seed(9999)
        .with_lambda_graph(0.25, 2, 1, 2.0, None)
        .with_dims_reduction(true, Some(0.1))
        .with_inline_sampling(None);

    (base, storage, builder, data)
}

#[tokio::test(flavor = "multi_thread")]
#[should_panic]
async fn test_no_metadata() {
    crate::tests::init();
    let name = "meta_layout";
    let (_, storage, _, data) = init_test_builder(name).await;

    let path = storage.file_path("test");
    storage.save_dense("rawinput", &data, &path).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metadata_simple() {
    crate::tests::init();
    let name = "meta_layout";
    let (_, storage, builder, data) = init_test_builder(name).await;
    let nrows = data.shape().0;
    let ncols = data.shape().1;

    // Use "eigen"
    let (mut aspace, gl) = builder
        .clone()
        .build_for_persistence(data, PipelineKind::Eigen);

    // Create metadata
    let md = ArrowSpaceMetadata::seed_metadata_eigen(name, builder, &gl, &mut aspace, &storage)
        .await
        .unwrap();
    debug!("Saving metadata first to initialize storage directory");
    let md_path: PathBuf = save_metadata_json(&storage, &md).await.unwrap();

    // Assert metadata file was created
    assert!(
        md_path.exists(),
        "Metadata file should exist at {:?}",
        md_path
    );

    // Assert metadata file is in the expected location
    let expected_path = storage.metadata_path();
    assert_eq!(
        md_path, expected_path,
        "Metadata path should match expected location"
    );

    // Load the metadata back and verify content
    let loaded_md = load_metadata_json(&storage).await.unwrap();

    // Verify basic metadata fields
    assert_eq!(loaded_md.name_id, name, "Metadata name should match");
    assert_eq!(loaded_md.nrows, nrows, "Metadata rows should match");
    assert_eq!(loaded_md.ncols, ncols, "Metadata cols should match");

    // Verify builder configuration was preserved (typed)
    assert_eq!(
        loaded_md.builder_config.clustering_seed,
        Some(9999),
        "Builder seed should be preserved"
    );

    // Verify file entries
    assert!(
        loaded_md.files.contains_key("rawinput"),
        "Metadata should contain rawinput entry"
    );

    let rawinput = loaded_md.files.get("rawinput").unwrap();
    assert_eq!(
        rawinput.filetype, "vectors",
        "rawinput filetype is the vector-space collection format"
    );
    assert_eq!(rawinput.rows, nrows, "File info rows should match");
    assert_eq!(rawinput.cols, ncols, "File info cols should match");
    assert_eq!(
        rawinput.filename, md.files["rawinput"].filename,
        "File info filenames should match {} != {}",
        rawinput.filename, md.files["rawinput"].filename,
    );

    // Verify the files HashMap structure
    assert_eq!(
        loaded_md.files.len(),
        4,
        "Should have exactly the core file entries"
    );

    // Verify the key-value pair in the files HashMap
    let adj_info = loaded_md.files["adjacency"].clone();
    assert_eq!(
        adj_info.filename, md.files["adjacency"].filename,
        "HashMap value filename should match"
    );
    assert_eq!(
        adj_info.filetype, "graph",
        "HashMap value filetype should be the graph collection format"
    );
    assert_eq!(adj_info.rows, nrows, "HashMap value rows should match");
    assert_eq!(adj_info.cols, nrows, "HashMap value cols should match");
    assert!(
        adj_info.nnz.is_some(),
        "Sparse matrix should have nnz field"
    );
    assert_eq!(
        adj_info.size_bytes, None,
        "Size bytes should be None initially"
    );

    // Verify metadata is valid JSON by checking file size
    let metadata = std::fs::metadata(md_path.clone()).unwrap();
    assert!(
        metadata.len() > 0,
        "Metadata file should have non-zero size"
    );

    // Verify JSON structure by reading raw file
    let json_str = std::fs::read_to_string(md_path.clone()).unwrap();
    let json_value: serde_json::Value = serde_json::from_str(&json_str).unwrap();

    // Assert key JSON fields exist
    assert!(
        json_value.get("name_id").is_some(),
        "JSON should have 'name_id' field"
    );
    assert!(
        json_value.get("nrows").is_some(),
        "JSON should have 'nrows' field"
    );
    assert!(
        json_value.get("ncols").is_some(),
        "JSON should have 'ncols' field"
    );
    assert!(
        json_value.get("files").is_some(),
        "JSON should have 'files' field"
    );
    assert!(
        json_value.get("builder_config").is_some(),
        "JSON should have 'builder_config' field"
    );
    assert!(
        json_value.get("created_at").is_some(),
        "JSON should have 'created_at' timestamp"
    );

    // Verify the files object in JSON has the correct structure
    let files_obj = json_value.get("files").unwrap().as_object().unwrap();
    assert!(
        files_obj.contains_key("rawinput"),
        "JSON files object should have 'rawinput' key"
    );

    let rawinput = files_obj.get("rawinput").unwrap().as_object().unwrap();
    assert_eq!(
        rawinput.get("filename").unwrap().as_str().unwrap(),
        md.files["rawinput"].filename,
        "JSON filename should match"
    );
    assert_eq!(
        rawinput.get("filetype").unwrap().as_str().unwrap(),
        "vectors",
        "JSON filetype is the vector-space collection format"
    );
    assert_eq!(
        rawinput.get("kind").unwrap().as_str().unwrap(),
        "vector-space",
        "collection kind is stamped in the committed JSON (RFC #81-P1)"
    );
    assert_eq!(
        rawinput
            .get("properties")
            .unwrap()
            .get("graph")
            .unwrap()
            .as_str()
            .unwrap(),
        "laplacian",
        "P4 graph linkage rides the vector space's properties (#46)"
    );
    assert_eq!(
        rawinput.get("rows").unwrap().as_u64().unwrap(),
        nrows as u64,
        "JSON rows should match"
    );
    assert_eq!(
        rawinput.get("cols").unwrap().as_u64().unwrap(),
        ncols as u64,
        "JSON cols should match"
    );

    // Verify JSON is pretty-printed (contains newlines)
    assert!(
        json_str.contains('\n'),
        "Metadata JSON should be pretty-printed"
    );

    debug!("✓ Metadata file created successfully");
    debug!("✓ Metadata content validated");
    debug!("✓ JSON structure verified");
    debug!("✓ Files HashMap validated with correct key-value pair");
    debug!("  Location: {:?}", md_path);
    debug!("  Size: {} bytes", metadata.len());
    debug!("  Rawdata file: {}", md.files["rawinput"].filename);
}

#[tokio::test(flavor = "multi_thread")]
#[should_panic]
async fn test_lance_dense_missing_metadata() {
    crate::tests::init();
    let name = "missing_metadata";
    let (base, _, _, data) = init_test_builder(name).await;
    let storage = LanceStorage::new(base.path().to_string_lossy().to_string(), name.to_string())
        .expect("storage for test");

    // Use row-major ordering (true parameter)
    let path = storage.file_path("dense");

    storage
        .save_dense("missing_data", &data, &path)
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn test_lance_dense_roundtrip() {
    crate::tests::init();
    let name = "dense_roundtrip";
    let (base, storage, builder, data) = init_test_builder(name).await;
    let nrows = data.shape().0;
    let ncols = data.shape().1;

    // Create expected filename for rawinput
    let expected_filename = base
        .path()
        .join(PathBuf::from(format!("{}_rawinput.lance", name)))
        .to_string_lossy()
        .to_string();

    let data1 = vec![1.0, 2.0, 3.0, 4.0];
    let mat1 = DenseMatrix::new(2, 2, data1, true).unwrap();

    let (mut aspace1, gl1) = builder
        .clone()
        .build_for_persistence(mat1.clone(), PipelineKind::Eigen);

    // Save metadata FIRST to initialize the storage directory
    let md = ArrowSpaceMetadata::seed_metadata_eigen(
        name,
        builder,
        &gl1,
        &mut aspace1,
        &storage.clone(),
    )
    .await
    .unwrap()
    .with_dimensions(nrows, ncols)
    .add_file(
        "rawinput",
        FileInfo::new(
            expected_filename.clone(),
            "dense",
            (nrows, ncols),
            None,
            None,
        )
        .unwrap(),
    );

    let _md_path = save_metadata_json(&storage, &md).await.unwrap();

    storage.put_dense("rawinput", &data).await.unwrap();
    let loaded = storage.get_dense("rawinput").await.unwrap();

    assert_eq!(data.shape(), loaded.shape());
    let (rows, cols) = data.shape();

    for r in 0..rows {
        for c in 0..cols {
            let orig = *data.get((r, c));
            let load = *loaded.get((r, c));
            assert!(
                relative_eq!(orig, load, epsilon = 1e-9),
                "Mismatch at ({}, {}): original={}, loaded={}",
                r,
                c,
                orig,
                load
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_lance_sparse_roundtrip() {
    crate::tests::init();
    let name = "sparse_roundtrip";
    let (_, storage, builder, data) = init_test_builder(name).await;

    // Use "eigen"
    let (mut aspace, gl) = builder
        .clone()
        .build_for_persistence(data, PipelineKind::Eigen);

    // Create metadata
    let md = ArrowSpaceMetadata::seed_metadata_eigen(name, builder, &gl, &mut aspace, &storage)
        .await
        .unwrap();
    debug!("Saving metadata first to initialize storage directory");
    let _md_path: PathBuf = save_metadata_json(&storage, &md).await.unwrap();

    let adjacency = &gl.extract_adjacency();
    storage.put_sparse("adjacency", adjacency).await.unwrap();
    let loaded: CsMat<f64> = storage.get_sparse("adjacency").await.unwrap();

    assert_eq!(adjacency.rows(), loaded.rows());
    assert_eq!(adjacency.cols(), loaded.cols());
    assert_eq!(adjacency.nnz(), loaded.nnz());

    assert_eq!(*adjacency, loaded);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_lambdas_roundtrip() {
    crate::tests::init();
    let name = "lambdas_roundtrip";
    let (_, storage, builder, data) = init_test_builder(name).await;

    // Use "eigen"
    let (mut aspace, gl) = builder
        .clone()
        .build_for_persistence(data, PipelineKind::Eigen);

    // Create metadata
    let md = ArrowSpaceMetadata::seed_metadata_eigen(name, builder, &gl, &mut aspace, &storage)
        .await
        .unwrap();
    debug!("Saving metadata first to initialize storage directory");
    let _md_path: PathBuf = save_metadata_json(&storage, &md).await.unwrap();

    storage.put_lambdas(aspace.lambdas()).await.unwrap();
    let loaded = storage.get_lambdas().await.unwrap();

    assert_eq!(aspace.lambdas().len(), loaded.len());
    for (a, b) in aspace.lambdas().iter().zip(loaded.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-9);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metadata_and_files_layout() {
    crate::tests::init();
    let (_, storage, builder, data) = init_test_builder("meta_layout").await;

    // Use "eigen"
    let (mut aspace, gl) = builder
        .clone()
        .build_for_persistence(data, PipelineKind::Eigen);

    // Build the metadata, publish it (caller-owned, post-artifacts), and
    // verify the layout on disk.
    let md = ArrowSpaceMetadata::seed_metadata_eigen(
        "test_files_layout",
        builder,
        &gl,
        &mut aspace,
        &storage,
    )
    .await
    .unwrap();
    save_metadata_json(&storage, &md).await.unwrap();

    let md_path = storage.metadata_path();
    assert!(md_path.exists());

    let md: ArrowSpaceMetadata = load_metadata_json(&storage).await.unwrap();

    debug!("{:?}", md.files);

    let raw_info = md.files.get("rawinput").expect("rawinput entry missing");
    assert_eq!(raw_info.rows, 50);
    assert_eq!(raw_info.cols, 100);

    let lap_info = md.files.get("laplacian").expect("laplacian entry missing");
    assert_eq!(lap_info.rows, 50);

    let adj_info = md.files.get("adjacency").expect("adjacency entry missing");
    assert_eq!(adj_info.rows, 50);

    let lam_info = md.files.get("lambdas").expect("lambdas entry missing");
    assert_eq!(lam_info.rows, aspace.data.shape().0);
    assert_eq!(lam_info.cols, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_metadata_persistence() {
    crate::tests::init();
    let base = tmp_dir("test_metadata_persistence");
    let name = "metadata";
    let storage = LanceStorage::new(base.path().to_string_lossy().to_string(), name.to_string())
        .expect("storage for test");

    let builder =
        ArrowSpaceBuilder::new()
            .with_seed(42)
            .with_lambda_graph(0.5, 3, 2, 2.0, Some(0.25));

    let data = crate::tests::test_data::make_energy_test_dataset(20, 30, 123);
    let dense = DenseMatrix::<f64>::from_iterator(data.iter().flatten().copied(), 20, 30, 0);

    let (mut aspace, gl) = builder
        .clone()
        .build_for_persistence(dense, PipelineKind::Eigen);

    let md = ArrowSpaceMetadata::seed_metadata_eigen(name, builder, &gl, &mut aspace, &storage)
        .await
        .unwrap();
    save_metadata_json(&storage, &md).await.unwrap();

    let loaded_md = load_metadata_json(&storage).await.unwrap();

    assert_eq!(loaded_md.name_id, name);
    assert_eq!(loaded_md.nrows, 20);
    assert_eq!(loaded_md.ncols, 30);

    assert!(loaded_md.files.contains_key("rawinput"));
    assert!(loaded_md.files.contains_key("adjacency"));
    assert!(loaded_md.files.contains_key("laplacian"));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_concurrent_storage_instances() {
    crate::tests::init();
    let base = tmp_dir("test_concurrent_storage_instances");
    let name = "concurrent";

    let storage1 = LanceStorage::new(
        base.path().to_string_lossy().to_string(),
        "instance1".to_string(),
    )
    .expect("storage for test");
    let storage2 = LanceStorage::new(
        base.path().to_string_lossy().to_string(),
        "instance2".to_string(),
    )
    .expect("storage for test");

    let data1 = vec![1.0, 2.0, 3.0, 4.0];
    let data2 = vec![5.0, 6.0, 7.0, 8.0];

    let mat1 = DenseMatrix::new(2, 2, data1, true).unwrap();
    let mat2 = DenseMatrix::new(2, 2, data2, true).unwrap();

    let builder = ArrowSpaceBuilder::new()
        .with_seed(9999)
        .with_lambda_graph(0.5, 2, 1, 2.0, None)
        .with_dims_reduction(false, None)
        .with_inline_sampling(None);

    let (mut aspace1, gl1) = builder
        .clone()
        .build_for_persistence(mat1.clone(), PipelineKind::Eigen);
    let (mut aspace2, gl2) = builder
        .clone()
        .build_for_persistence(mat2.clone(), PipelineKind::Eigen);

    let path1 = storage1.file_path("test");
    let path2 = storage2.file_path("test");

    debug!("Saving:\n{:?}\n{:?}", path1, path2);
    // Create metadata
    let md1 = ArrowSpaceMetadata::seed_metadata_eigen(
        name,
        builder.clone(),
        &gl1,
        &mut aspace1,
        &storage1,
    )
    .await
    .unwrap();
    let md2 = ArrowSpaceMetadata::seed_metadata_eigen(name, builder, &gl2, &mut aspace2, &storage2)
        .await
        .unwrap();
    debug!("Saving metadata first to initialize storage directory");
    let _md_path1: PathBuf = save_metadata_json(&storage1, &md1).await.unwrap();
    let _md_path2: PathBuf = save_metadata_json(&storage2, &md2).await.unwrap();

    storage1.put_dense("matrix1", &mat1).await.unwrap();
    storage2.put_dense("matrix2", &mat2).await.unwrap();

    let loaded1 = storage1.get_dense("matrix1").await.unwrap();
    let loaded2 = storage2.get_dense("matrix2").await.unwrap();

    for r in 0..2 {
        for c in 0..2 {
            assert_relative_eq!(mat1.get((r, c)), loaded1.get((r, c)), epsilon = 1e-9);
            assert_relative_eq!(mat2.get((r, c)), loaded2.get((r, c)), epsilon = 1e-9);
        }
    }
}

// ==================== seed-order flip (#45 WI6, hazard 7) ====================

/// duva discipline: `seed_metadata_eigen` BUILDS the metadata but must not
/// publish it. The metadata file is the single commit pointer of a dataset;
/// writing it before the artifacts makes a crashed build the
/// resolvable-newest partial dataset (rc-4 partials stealing default
/// discovery, hazard 7). The caller publishes it last, after the artifact
/// set is durable — a crashed build then leaves an invisible, gc-sweepable
/// orphan.
#[tokio::test(flavor = "multi_thread")]
async fn test_seed_metadata_eigen_does_not_publish_commit_pointer() {
    crate::tests::init();
    let name = "seed_order";
    let (_, storage, builder, data) = init_test_builder(name).await;
    let (mut aspace, gl) = builder
        .clone()
        .build_for_persistence(data, PipelineKind::Eigen);

    let md = ArrowSpaceMetadata::seed_metadata_eigen(name, builder, &gl, &mut aspace, &storage)
        .await
        .unwrap();

    // The built metadata is complete in memory (registry, dimensions).
    assert_eq!(
        md.files.len(),
        4,
        "eigen registry: rawinput+adjacency+laplacian+lambdas"
    );
    assert_eq!(md.nrows, 50);
    assert_eq!(md.ncols, 100);

    // ...but nothing was published: no metadata file, no artifacts.
    assert!(
        !storage.metadata_path().exists(),
        "seed_metadata_eigen must not publish the metadata commit pointer"
    );
    assert!(
        !storage.file_path("rawinput").exists(),
        "seed_metadata_eigen writes no artifacts; the caller persists them first"
    );

    // The caller owns the publish step, after its artifact writes.
    save_metadata_json(&storage, &md).await.unwrap();
    assert!(
        storage.metadata_path().exists(),
        "publish lands the pointer"
    );
}
