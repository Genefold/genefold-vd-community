use log::debug;
use std::fs;
use std::path::Path;

use smartcore::linalg::basic::arrays::Array2;
use smartcore::linalg::basic::matrix::DenseMatrix;

use crate::api::{GeneFoldDB, PipelineClap};
use crate::cli::build::cmd_build;
use crate::cli::runner::cmd_run;
use crate::cli::{BuildArgs, RunArgs};
use crate::persistence::LanceStorage;
use crate::persistence::load_metadata_json;
use crate::persistence::{ArrowSpaceMetadata, StorageBackend};
use crate::tests::tmp_dir;

/// Create a test dataset by building it first
async fn create_test_db(base: &Path, name: &str) -> GeneFoldDB<LanceStorage> {
    let data = crate::tests::test_data::make_energy_test_dataset(50, 100, 42);
    let matrix = DenseMatrix::<f64>::from_iterator(data.iter().flatten().copied(), 50, 100, 0);

    let lance_path = base.join(format!("{}_input.lance", name));
    LanceStorage::save_dense_to_file(&matrix, &lance_path)
        .await
        .unwrap();

    // Build the dataset
    let args = BuildArgs {
        data_path: lance_path.to_string_lossy().to_string(),
        out_dir: base.to_string_lossy().to_string(),
        name: name.to_string(),
        eps: 0.25,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        tau_mode: "median".to_string(),
        normalise: true,
        reduce_dim: false,
        rp_eps: 0.1,
        clustering_seed: Some(42),
        deterministic: false,
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };

    // built storage
    cmd_build(args).await.unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_initialize_storage() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_initialize_storage");
    let db = create_test_db(tmp.path(), "test_init").await;
    let metadata = load_metadata_json(&*db.storage).await.unwrap();

    assert_eq!(metadata.nrows, 50);
    assert_eq!(metadata.ncols, 100);
    assert!(metadata.files.contains_key("adjacency"));
    assert!(metadata.files.contains_key("laplacian"));

    debug!("✓ Storage initialized successfully");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_load_metadata() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_load_metadata");
    let db = create_test_db(tmp.path(), "test_metadata").await;
    let metadata = load_metadata_json(&*db.storage).await.unwrap();

    assert!(!metadata.name_id.is_empty());
    assert_eq!(metadata.nrows, 50);
    assert_eq!(metadata.ncols, 100);
    assert!(metadata.files.len() >= 3);

    debug!("✓ Metadata loaded successfully");
    debug!("  Dataset: {}", metadata.name_id);
    debug!("  Files: {}", metadata.files.len());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_metadata_file_discovery() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_metadata_file_discovery");
    let name = format!("{}_{}", "test_discovery", uuid::Uuid::new_v4().simple());
    let db = create_test_db(tmp.path(), &name).await;

    // Find metadata files
    let metadata_files: Vec<_> = fs::read_dir(db.storage.base_path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with("_metadata.json"))
        .collect();

    assert!(!metadata_files.is_empty(), "No metadata files found");
    assert_eq!(
        metadata_files.len(),
        1,
        "Expected exactly one metadata file"
    );

    debug!("✓ Metadata file discovered");
    debug!("  File: {:?}", metadata_files[0].file_name());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_default_args() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_default_args");
    let _db = create_test_db(tmp.path(), "test_defaults");

    let args = RunArgs::default();

    // Verify default values
    assert_eq!(args.mode, "interactive");
    assert_eq!(args.host, "127.0.0.1");
    assert_eq!(args.port, 8080);
    assert_eq!(args.workers, 4);
    assert_eq!(args.max_connections, 100);
    assert_eq!(args.timeout, 30);

    debug!("✓ Default args validated");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_multiple_datasets() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_multiple_datasets");

    // Create multiple datasets
    let repo1 = tmp.path().join("dataset1");
    fs::create_dir_all(&repo1).unwrap();
    let db1 = create_test_db(&repo1, "dataset1").await;

    let repo2 = tmp.path().join("dataset2");
    fs::create_dir_all(&repo2).unwrap();
    let db2 = create_test_db(&repo2, "dataset2").await;

    // Load both
    let metadata1 = load_metadata_json(&*db1.storage).await.unwrap();
    let metadata2 = load_metadata_json(&*db2.storage).await.unwrap();

    assert_ne!(metadata1.name_id, metadata2.name_id);
    assert_eq!(metadata1.nrows, 50);
    assert_eq!(metadata2.nrows, 50);

    debug!("✓ Multiple datasets loaded successfully");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_file_structure_validation() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_file_structure_validation");
    let db = create_test_db(tmp.path(), "test_files").await;
    let metadata = load_metadata_json(&*db.storage).await.unwrap();

    // Verify all files mentioned in metadata exist
    for (name, file_info) in &metadata.files {
        let file_path = db.storage.base_path().join(&file_info.filename);
        assert!(
            file_path.exists(),
            "File {} does not exist: {:?}",
            name,
            file_path
        );
    }

    debug!("✓ All metadata files exist on filesystem");
    debug!("  Files validated: {}", metadata.files.len());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_adjacency_dimensions() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_adjacency_dimensions");
    let db = create_test_db(tmp.path(), "test_adj_dims").await;

    let md_file = db.storage.metadata_path();
    assert!(md_file.exists());
    let metadata = load_metadata_json(&*db.storage).await.unwrap();

    let adj_info = metadata
        .files
        .get("adjacency")
        .expect("adjacency not in metadata");

    assert_eq!(adj_info.rows, 100);
    assert_eq!(adj_info.cols, 100);
    assert!(adj_info.nnz.is_some());
    assert_eq!(adj_info.filetype, "graph");

    debug!("✓ Adjacency dimensions validated");
    debug!("  Dimensions: {} x {}", adj_info.rows, adj_info.cols);
    debug!("  NNZ: {:?}", adj_info.nnz);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_laplacian_dimensions() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_laplacian_dimensions");
    let db = create_test_db(tmp.path(), "test_lap_dims").await;
    let metadata = load_metadata_json(&*db.storage).await.unwrap();

    let lap_info = metadata
        .files
        .get("laplacian")
        .expect("laplacian not in metadata");

    assert_eq!(lap_info.rows, 100);
    assert_eq!(lap_info.cols, 100);
    assert!(lap_info.nnz.is_some());
    assert_eq!(lap_info.filetype, "graph");

    debug!("✓ Laplacian dimensions validated");
    debug!("  Dimensions: {} x {}", lap_info.rows, lap_info.cols);
    debug!("  NNZ: {:?}", lap_info.nnz);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_lambdas_count() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_lambdas_count");
    let db = create_test_db(tmp.path(), "test_lambdas").await;
    let metadata = load_metadata_json(&*db.storage).await.unwrap();

    let lam_info = metadata
        .files
        .get("lambdas")
        .expect("lambdas not in metadata");

    assert!(lam_info.rows > 0);
    assert_eq!(lam_info.cols, 1);
    assert_eq!(lam_info.filetype, "vector");

    debug!("✓ Lambda vector validated");
    debug!("  Count: {}", lam_info.rows);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_builder_config_preservation() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_builder_config_preservation");
    let db = create_test_db(tmp.path(), "test_config").await;
    let metadata = load_metadata_json(&*db.storage).await.unwrap();

    // Verify builder config was saved (typed)
    assert!(
        metadata.builder_config.graph.topk > 0,
        "graph params preserved"
    );
    assert_eq!(
        metadata.builder_config.nitems, metadata.nrows,
        "dimensions preserved in typed config"
    );

    debug!("✓ Builder config preserved in metadata");
    debug!(
        "  Typed config: nitems={}, nfeatures={}, topk={}",
        metadata.builder_config.nitems,
        metadata.builder_config.nfeatures,
        metadata.builder_config.graph.topk
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_pipeline_type() {
    crate::tests::init();
    let tmp = tmp_dir("test_run_pipeline_type");
    let db = create_test_db(tmp.path(), "test_pipeline").await;
    let metadata: ArrowSpaceMetadata = load_metadata_json(&*db.storage).await.unwrap();

    // Verify pipeline was saved
    assert_eq!(metadata.pipeline, Some(PipelineClap::Eigen));

    debug!("✓ Pipeline type preserved");
    debug!("  Pipeline: {:?}", metadata.pipeline);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_cmd_run_missing_db_returns_typed_error() {
    crate::tests::init();
    let args = RunArgs {
        repo_dir: "/nonexistent/genefold-run-test".to_string(),
        ..RunArgs::default()
    };

    let err = cmd_run(args).await.unwrap_err();
    // #35-5: missing DB is its own class (exit code 3), not generic rc=1.
    assert!(
        matches!(err, crate::cli::dispatch::AppError::MissingDb(ref msg) if msg.contains("no metadata exists")),
        "expected MissingDb (rc 3), got: {err}"
    );
}

#[test]
fn test_run_clap_parse_does_not_panic() {
    use crate::cli::Cli;
    use clap::Parser;

    // Regression: RunArgs.verbose clashed with the top-level clap_verbosity
    // flag (both claim arg id "verbose") and clap panicked while parsing any
    // `run` invocation, so the interactive/server reload surface was dead.
    let parsed = Cli::try_parse_from(["genefold", "run", "-r", "/tmp/x", "--mode", "interactive"]);
    assert!(
        parsed.is_ok(),
        "`run` without -v must parse (repo_dir read from -r)"
    );

    let with_v = Cli::try_parse_from([
        "genefold",
        "run",
        "-r",
        "/tmp/x",
        "--mode",
        "interactive",
        "-v",
    ]);
    assert!(with_v.is_ok(), "`run` with global -v must parse");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_run_reload_sparse_artifacts_on_spawned_db() {
    // Runner reload surface: adjacency()/laplacian() went through
    // genegraph's registry-based load_sparse, which cannot parse genefold's
    // ArrowSpaceMetadata and failed with "missing field `base`". Must use the
    // registry-free ArtifactStore::get_sparse like the query path does.
    use crate::api::traits::Database;

    let tmp = tmp_dir("test_run_reload_sparse_artifacts");
    let db = create_test_db(tmp.path(), "test_reload_sparse").await;
    drop(db);

    let spawned: GeneFoldDB<LanceStorage> =
        GeneFoldDB::<LanceStorage>::spawn(tmp.path().to_string_lossy().to_string())
            .await
            .expect("spawn should succeed");

    let adj = spawned
        .adjacency()
        .await
        .expect("adjacency must reload on the spawned DB");
    assert_eq!(adj.rows(), 100, "adjacency rows");
    assert_eq!(adj.cols(), 100, "adjacency cols");
    assert!(adj.nnz() > 0, "adjacency nnz");

    let lap = spawned
        .laplacian()
        .await
        .expect("laplacian must reload on the spawned DB");
    assert_eq!(lap.rows(), 100, "laplacian rows");
    assert_eq!(lap.cols(), 100, "laplacian cols");
    assert!(lap.nnz() > 0, "laplacian nnz");
}
