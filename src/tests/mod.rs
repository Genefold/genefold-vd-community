mod test_api_base;
mod test_banded_search;
mod test_cli_append;
mod test_cli_build;
mod test_cli_compact;
mod test_cli_gc;
mod test_cli_ingest;
mod test_cli_query;
mod test_cli_remove;
mod test_cli_run;
mod test_cli_verify;
mod test_collections;
mod test_data;
mod test_discovery;
mod test_dispatch;
mod test_genefold;
mod test_lance_layer;
mod test_laplacian_cache;
mod test_lock_keys;
mod test_metadata_compat;
mod test_query_eigen;
mod test_run_query;
mod test_tau_validation;
mod test_tombstones;

use std::path::{Path, PathBuf};
use std::sync::Once;

static INIT: Once = Once::new();

pub fn init() {
    INIT.call_once(|| {
        // Read RUST_LOG env variable, default to "info" if not set
        let env = env_logger::Env::default().default_filter_or("debug");

        // don't panic if called multiple times across binaries
        let _ = env_logger::Builder::from_env(env)
            .is_test(true) // nicer formatting for tests
            .try_init();
    });
}

/// Test-scoped temp directory, removed (with all artifacts) on drop.
pub(crate) fn tmp_dir(test_name: &str) -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("{test_name}_"))
        .rand_bytes(8)
        .tempdir()
        .expect("failed to create temp dir")
}

use crate::api::GeneFoldDB;
use crate::cli::BuildArgs;
use crate::cli::build::cmd_build;
use crate::persistence::LanceStorage;
use crate::tests::test_data::{create_lance_input, create_lance_input_high_dim};
use log::debug;
use smartcore::linalg::basic::matrix::DenseMatrix;

pub(crate) async fn set_up_with_cmd_build_vanilla(
    name: &str,
    tmpdir: &Path,
) -> (PathBuf, GeneFoldDB<LanceStorage>, DenseMatrix<f64>) {
    crate::tests::init();
    debug!("----------------------- SET UP TEST VANILLA --------------------------------");
    let workspace_name = name;
    let lance_path = tmpdir.join(format!("{}_input.lance", workspace_name));

    let args = BuildArgs {
        data_path: lance_path.to_string_lossy().to_string(),
        out_dir: tmpdir.to_string_lossy().to_string(),
        name: String::from(name),
        eps: 0.5,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        tau_mode: "median".to_string(),
        normalise: false,
        reduce_dim: false,
        rp_eps: 0.1,
        clustering_seed: Some(42),
        deterministic: true,
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };

    let (lance_input_path, original_data) = create_lance_input(lance_path.clone()).await;

    let result = cmd_build(args).await;
    assert!(lance_path.exists());
    assert!(result.is_ok(), "Build failed: {:?}", result.err());

    debug!("----------------------- END SET UP TEST --------------------------------");
    (lance_input_path, result.unwrap(), original_data)
}

pub(crate) async fn set_up_with_cmd_build_dim_reduction(
    name: &str,
) -> (
    tempfile::TempDir,
    PathBuf,
    GeneFoldDB<LanceStorage>,
    DenseMatrix<f64>,
) {
    crate::tests::init();
    debug!("----------------------- SET UP TEST DIM REDUCTION --------------------------------");
    let tmp = tmp_dir(name);
    let workspace_name = name;
    let lance_path = tmp.path().join(format!("{}_input.lance", workspace_name));

    let args = BuildArgs {
        data_path: lance_path.to_string_lossy().to_string(),
        out_dir: tmp.path().to_string_lossy().to_string(),
        name: String::from(name),
        eps: 0.5,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        tau_mode: "median".to_string(),
        normalise: false,
        reduce_dim: true,
        rp_eps: 0.25,
        clustering_seed: Some(42),
        deterministic: true,
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };

    let (lance_input_path, original_data) = create_lance_input_high_dim(lance_path.clone()).await;

    let result = cmd_build(args).await;
    assert!(lance_path.exists());
    assert!(result.is_ok(), "Build failed: {:?}", result.err());

    debug!("----------------------- END SET UP TEST --------------------------------");
    (tmp, lance_input_path, result.unwrap(), original_data)
}

// for quick comparison with cosine distance
fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    dot / (norm_a * norm_b).max(1e-12)
}
