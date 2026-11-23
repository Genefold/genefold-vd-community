use std::collections::HashMap;

use arrowspace::builder::ArrowSpaceBuilder;

use crate::api::{GeneFoldDB, PipelineClap};
use crate::persistence::ArtifactStore;
use crate::persistence::LanceStorage;
use crate::persistence::StorageBackend;
use crate::persistence::params::BuilderConfig;
use crate::tests::{set_up_with_cmd_build_vanilla, tmp_dir};

use crate::persistence::StorageError;
use log::{debug, info};
use ordered_float::OrderedFloat;
use smartcore::linalg::basic::arrays::Array2;

#[tokio::test(flavor = "multi_thread")]
async fn test_genefolddb_seed_creates_metadata() {
    let tmp = tmp_dir("test_genefolddb_seed_creates_metadata");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmp.path()).await;

    assert_eq!(db.repository.nrows, 150);
    assert_eq!(db.repository.ncols, 65);
    assert_eq!(db.pipeline, PipelineClap::Eigen);
    assert!(db.repository.files.contains_key("rawinput"));
    assert!(db.repository.files.contains_key("laplacian"));
    assert!(db.repository.files.contains_key("lambdas"));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_genefolddb_spawn_loads_existing() {
    crate::tests::init();
    let tmpdir = tmp_dir("test_genefolddb_spawn_loads_existing");

    // Seed database
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmpdir.path()).await;
    let base_path = db.storage.base_path().to_string_lossy().to_string();

    let (exist, path) = LanceStorage::exists(&base_path);

    assert!(exist && path.as_ref().is_some());

    // Spawn from existing
    let db_spawn = GeneFoldDB::<LanceStorage>::spawn(base_path).await.unwrap();

    assert_eq!(db_spawn.repository.nrows, 150);
    assert_eq!(db_spawn.repository.ncols, 65);
    assert_eq!(db_spawn.pipeline, PipelineClap::Eigen);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_genefolddb_load_lambdas() {
    let tmp = tmp_dir("test_genefolddb_load_lambdas");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmp.path()).await;

    let lambdas = db.storage.get_lambdas().await.unwrap();

    assert_eq!(lambdas.len(), 150);
    // Lambdas should be in [0, 1] range (normalized eigenvalues)
    for &lambda in &lambdas {
        assert!(
            (0.0..=1.0).contains(&lambda),
            "lambda out of range: {}",
            lambda
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_genefolddb_prepare_laplacian() {
    let tmp = tmp_dir("test_genefolddb_prepare_laplacian");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmp.path()).await;

    let gl = db.prepare_laplacian().await.unwrap();

    // #33-E: nnodes derives from the persisted graph shape, not metadata.nrows
    // (after a resume-append, nrows exceeds the graph size — the feature graph
    // stays 65x65 while items grow).
    assert_eq!(gl.nnodes, 65);
    assert_eq!(gl.nnodes, gl.matrix.rows());
    assert_eq!(gl.matrix.rows(), 65);
    assert_eq!(gl.matrix.cols(), 65);
    assert!(!gl.energy);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_genefolddb_query_eigen_returns_results() {
    let tmp = tmp_dir("test_genefolddb_query_eigen_returns_results");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmp.path()).await;

    // Create query vector
    let q = db
        .storage
        .get_dense("rawinput")
        .await
        .unwrap()
        .get_row(5)
        .iterator(0)
        .copied()
        .collect();

    let results = db.query_eigen(q, 0.9).await.unwrap();

    assert!(!results.is_empty(), "query_eigen should return results");
    assert!(
        results.len() <= 10,
        "query_eigen should return at most k=10 results"
    );

    // Verify result dimensions
    for result in &results {
        assert_eq!(
            result.1.len(),
            65,
            "result should have same dimension as query"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_genefolddb_query_eigen_dimension_mismatch() {
    let tmp = tmp_dir("test_genefolddb_query_eigen_dimension_mismatch");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmp.path()).await;

    // Query with wrong dimension
    let q = vec![0.5; 15]; // db has ncols=10

    let result = db.query_eigen(q, 0.9).await;

    assert!(
        result.is_err(),
        "query_eigen should fail on dimension mismatch"
    );
    match result {
        Err(crate::persistence::StorageError::QueryError(msg)) => {
            assert!(msg.contains("does not match index dimension"));
        }
        _ => panic!("Expected QueryError"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_genefolddb_query_eigen_empty_query() {
    let tmp = tmp_dir("test_genefolddb_query_eigen_empty_query");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmp.path()).await;

    let q = vec![0.0; 65]; // zero query vector

    let err = db.query_eigen(q, 0.9).await.unwrap_err();
    assert!(
        matches!(err, StorageError::QueryError(_)),
        "expected QueryError, got: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_arrowspaceview_load_row_and_validate_lambdas() {
    let tmp = tmp_dir("test_arrowspaceview_load_row_and_validate_lambdas");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_lambdas_validation", tmp.path()).await;

    let view = db.load_view().await.unwrap();

    // Test row loading
    let row = view.load_row(0).await.unwrap();
    assert_eq!(row.len(), 65, "Row dimension should match ncols");

    // Validate no NaN or infinite values in row
    for (i, &val) in row.iter().enumerate() {
        assert!(
            val.is_finite(),
            "Row value at index {} is not finite: {}",
            i,
            val
        );
    }

    // Load and validate lambdas
    let lambdas = view.load_all_lambdas().await.unwrap();

    // 1. Lambda count matches data point count
    assert_eq!(
        lambdas.len(),
        view.metadata.nrows,
        "Lambda count should match number of data points"
    );

    // 2. All lambdas are in valid range [0, 1] (normalized eigenvalues)
    for (i, &lambda) in lambdas.iter().enumerate() {
        assert!(
            lambda.is_finite(),
            "Lambda at index {} is not finite: {}",
            i,
            lambda
        );
        assert!(
            lambda >= OrderedFloat(0.0) && lambda <= OrderedFloat(1.0),
            "Lambda at index {} out of range [0,1]: {}",
            i,
            lambda
        );
    }

    // 4. First lambda should be close to 0 (smallest eigenvalue of Laplacian)
    assert!(
        *lambdas.iter().min().unwrap() < OrderedFloat(0.1),
        "First lambda should be near 0, got {}",
        lambdas[0]
    );

    // 6. Lambda variance is reasonable (not degenerate)
    let mean: f64 = lambdas.iter().sum::<OrderedFloat<f64>>().into_inner() / lambdas.len() as f64;
    let variance: f64 =
        lambdas.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / lambdas.len() as f64;

    assert!(
        variance > 1e-6,
        "Lambda variance too low ({}), may indicate degenerate spectrum",
        variance
    );

    // 7. Lambda gap: check there's separation between min and max
    let lambda_range = lambdas.last().unwrap() - lambdas.first().unwrap();
    assert!(
        lambda_range > OrderedFloat(0.01),
        "Lambda range too small ({}), spectrum may be degenerate",
        lambda_range
    );

    // 8. Test lambda distribution statistics
    let median_idx = lambdas.len() / 2;
    let median = lambdas[median_idx];
    info!(
        "Lambda statistics: min={:.6}, median={:.6}, max={:.6}, mean={:.6}, variance={:.6}",
        lambdas[0],
        median,
        lambdas.last().unwrap(),
        mean,
        variance
    );

    // 9. Validate lambda-range query works with these lambdas
    let test_lambda = lambdas[median_idx];
    let eps = 0.1;
    let candidates = view.lambda_range_vec(lambdas.as_slice(), test_lambda, eps);

    assert!(
        !candidates.is_empty(),
        "Lambda-range query should find candidates"
    );

    // All candidates should have lambdas within [test_lambda - eps, test_lambda + eps]
    for &idx in &candidates {
        let candidate_lambda = lambdas[idx];
        assert!(
            (candidate_lambda - test_lambda).abs() <= eps,
            "Candidate {} has lambda {} outside range [{}, {}]",
            idx,
            candidate_lambda,
            test_lambda - eps,
            test_lambda + eps
        );
    }

    // 10. Test stability: reload and verify lambdas are identical
    let lambdas_reload = view.load_all_lambdas().await.unwrap();
    assert_eq!(
        lambdas.len(),
        lambdas_reload.len(),
        "Reloaded lambdas should have same length"
    );

    for (i, (&orig, &reload)) in lambdas.iter().zip(lambdas_reload.iter()).enumerate() {
        assert!(
            (orig - reload).abs() < 1e-10,
            "Lambda {} changed on reload: {} != {}",
            i,
            orig,
            reload
        );
    }

    debug!(
        "Lambda validation complete: all {} lambdas passed checks",
        lambdas.len()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_arrowspaceview_load_all_lambdas() {
    let tmp = tmp_dir("test_arrowspaceview_load_all_lambdas");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmp.path()).await;

    let view = db.load_view().await.unwrap();
    let lambdas = view.load_all_lambdas().await.unwrap();

    assert_eq!(lambdas.len(), 150);
}

#[tokio::test]
async fn test_arrowspaceview_lambda_range() {
    let tmp = tmp_dir("test_arrowspaceview_lambda_range");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmp.path()).await;

    let view = db.load_view().await.unwrap();
    let lambdas = view.load_all_lambdas().await.unwrap();

    // Find items with lambda near 0.5 ± 0.1
    let candidates = view.lambda_range_vec(&lambdas, OrderedFloat(0.5), 0.1);

    // Verify all candidates are within range
    for &idx in &candidates {
        let lambda = lambdas[idx];
        assert!(lambda >= OrderedFloat(0.4) && lambda <= OrderedFloat(0.6));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_arrowspaceview_prepare_query_dim_mismatch_errors() {
    let tmp = tmp_dir("test_arrowspaceview_prepare_query_dim_mismatch");
    let (_, db, _) = set_up_with_cmd_build_vanilla("test_seed", tmp.path()).await;

    let view = db.load_view().await.unwrap();
    let q = vec![1.0, 0.0, 1.0]; // dataset is 65-D

    let err = view.prepare_query(q).await.unwrap_err();
    assert!(
        matches!(err, StorageError::QueryError(_)),
        "expected QueryError, got: {err}"
    );
}

fn full_builder_config_map() -> HashMap<String, arrowspace::builder::ConfigValue> {
    ArrowSpaceBuilder::new().builder_config_typed()
}

#[test]
fn test_builder_config_from_map_valid() {
    let map = full_builder_config_map();
    let config = BuilderConfig::from_map(&map).expect("full builder map parses");
    assert_eq!(
        config.nitems,
        map.get("nitems").unwrap().as_usize().unwrap()
    );
    assert_eq!(
        config.nfeatures,
        map.get("nfeatures").unwrap().as_usize().unwrap()
    );
    assert_eq!(
        config.graph.eps,
        map.get("lambda_eps").unwrap().as_f64().unwrap()
    );
    assert_eq!(
        config.graph.k,
        map.get("lambda_k").unwrap().as_usize().unwrap()
    );
    assert_eq!(
        config.graph.topk,
        map.get("lambda_topk").unwrap().as_usize().unwrap()
    );
    assert_eq!(
        config.graph.p,
        map.get("lambda_p").unwrap().as_f64().unwrap()
    );
    assert!(config.graph.normalise == map.get("normalise").unwrap().as_bool().unwrap());
    assert!(config.graph.sparsity_check == map.get("sparsity_check").unwrap().as_bool().unwrap());
}

#[test]
fn test_builder_config_from_map_missing_key_is_typed_error() {
    let mut map = full_builder_config_map();
    map.remove("lambda_eps");
    let err = BuilderConfig::from_map(&map).unwrap_err();
    assert!(
        matches!(err, crate::persistence::StorageError::Invalid(ref msg) if msg.contains("lambda_eps")),
        "expected Invalid mentioning lambda_eps, got: {err}"
    );
}

#[test]
fn test_builder_config_from_map_wrong_type_is_typed_error() {
    let mut map = full_builder_config_map();
    map.insert(
        "lambda_k".to_string(),
        arrowspace::builder::ConfigValue::F64(5.0),
    );
    let err = BuilderConfig::from_map(&map).unwrap_err();
    assert!(
        matches!(err, crate::persistence::StorageError::Invalid(ref msg) if msg.contains("lambda_k")),
        "expected Invalid mentioning lambda_k, got: {err}"
    );
}

#[test]
fn test_builder_config_from_map_wrong_type_bool_is_typed_error() {
    let mut map = full_builder_config_map();
    map.insert(
        "normalise".to_string(),
        arrowspace::builder::ConfigValue::Usize(1),
    );
    let err = BuilderConfig::from_map(&map).unwrap_err();
    assert!(
        matches!(err, crate::persistence::StorageError::Invalid(ref msg) if msg.contains("normalise")),
        "expected Invalid mentioning normalise, got: {err}"
    );
}

#[test]
fn test_builder_config_to_map_roundtrips_upstream_keys() {
    let map = full_builder_config_map();
    let config = BuilderConfig::from_map(&map).expect("parses");
    assert_eq!(config.to_map(), map, "typed -> map must equal upstream map");
}

#[test]
fn test_builder_config_serde_roundtrip_field_fidelity() {
    let map = full_builder_config_map();
    let config = config_from_map(&map);
    let json = serde_json::to_string(&config).expect("serialize");
    let back: BuilderConfig = serde_json::from_str(&json).expect("deserialize");

    // field-level fidelity (#30 acceptance)
    assert_eq!(back, config);
    assert_eq!(back.nitems, config.nitems);
    assert_eq!(back.nfeatures, config.nfeatures);
    assert_eq!(back.prebuilt_spectral, config.prebuilt_spectral);
    assert_eq!(back.graph, config.graph);
    assert_eq!(back.graph.eps, config.graph.eps);
    assert_eq!(back.graph.k, config.graph.k);
    assert_eq!(back.graph.topk, config.graph.topk);
    assert_eq!(back.graph.p, config.graph.p);
    assert_eq!(back.graph.sigma, config.graph.sigma);
    assert_eq!(back.graph.normalise, config.graph.normalise);
    assert_eq!(back.graph.sparsity_check, config.graph.sparsity_check);
    assert_eq!(back.synthesis, config.synthesis);
    assert_eq!(back.sampling, config.sampling);
    assert_eq!(back.cluster_max_clusters, config.cluster_max_clusters);
    assert_eq!(back.cluster_radius, config.cluster_radius);
    assert_eq!(back.clustering_seed, config.clustering_seed);
    assert_eq!(
        back.deterministic_clustering,
        config.deterministic_clustering
    );
    assert_eq!(back.use_dims_reduction, config.use_dims_reduction);
    assert_eq!(back.rp_eps, config.rp_eps);
}

#[test]
fn test_builder_config_legacy_map_json_still_deserializes() {
    // genefold-vd <= 0.28.0 persisted builder_config as a raw ConfigValue map:
    // that JSON must keep loading through the fallback adapter.
    let map = full_builder_config_map();
    let legacy_json = serde_json::to_string(&map).expect("serialize legacy map");
    let value: serde_json::Value = serde_json::from_str(&legacy_json).expect("json");
    let back = crate::persistence::params::builder_config_serde::deserialize(value)
        .expect("legacy fallback");
    assert_eq!(
        back,
        config_from_map(&map),
        "legacy fallback preserves all fields"
    );
    assert_eq!(back.to_map(), map, "legacy fallback preserves all keys");
}

fn config_from_map(map: &HashMap<String, arrowspace::builder::ConfigValue>) -> BuilderConfig {
    BuilderConfig::from_map(map).expect("parses")
}

#[test]
fn test_aspace_config_serde_roundtrip_with_projection() {
    use crate::persistence::params::aspace_config_serde;

    // legacy raw-map form (genefold-vd <= 0.28.0): Option-bearing ConfigValue
    // variants serialize their payload flat (e.g. {"OptionUsize": 10}).
    let legacy = r#"{"nitems": {"Usize": 10}, "nfeatures": {"Usize": 5},
        "min_lambdas": {"F64": 0.1}, "max_lambdas": {"F64": 9.9}, "range_lambdas": {"F64": 9.8},
        "pj_mtx_original_dim": {"OptionUsize": 10},
        "pj_mtx_reduced_dim": {"OptionUsize": 4},
        "pj_mtx_seed": {"OptionU64": 42},
        "extra_reduced_dim": {"Bool": false},
        "taumode": {"TauMode": "Median"},
        "n_clusters": {"Usize": 3}, "cluster_radius": {"F64": 0.5}}"#;

    let value: serde_json::Value = serde_json::from_str(legacy).expect("json");
    let config = aspace_config_serde::deserialize(value)
        .expect("legacy fallback")
        .expect("aspace_config present");
    assert_eq!(config.nitems, 10);
    assert_eq!(config.nfeatures, 5);
    let projection = config.projection.as_ref().expect("projection present");
    assert_eq!(projection.original_dim, 10);
    assert_eq!(projection.reduced_dim, 4);
    assert_eq!(projection.seed, 42);
    assert!(!config.extra_reduced_dim);
    assert_eq!(config.n_clusters, 3);

    // typed round-trip: typed JSON -> adapter -> same fields
    let typed_json = serde_json::to_string(&config).expect("serialize typed");
    let back = aspace_config_serde::deserialize(
        serde_json::from_str::<serde_json::Value>(&typed_json).expect("json"),
    )
    .expect("typed fallback")
    .expect("aspace_config present");
    assert_eq!(back, config, "field-level fidelity");
}
