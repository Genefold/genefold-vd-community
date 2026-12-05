use log::debug;
use std::fs;
use std::sync::atomic::Ordering;

use approx::assert_relative_eq;
use smartcore::linalg::basic::arrays::{Array, Array2};
use smartcore::linalg::basic::matrix::DenseMatrix;

use crate::cli::BuildArgs;
use crate::cli::build::cmd_build;
use crate::persistence::ArtifactStore;
use crate::persistence::LanceStorage;
use crate::persistence::StorageBackend;
use crate::tests::set_up_with_cmd_build_dim_reduction;
use crate::tests::set_up_with_cmd_build_vanilla;
use crate::tests::test_data::create_parquet_input;
use crate::tests::tmp_dir;

#[tokio::test(flavor = "multi_thread")]
async fn test_metadata_append_counters_default_on_fresh_build() {
    // #33-E: append bookkeeping lives in the metadata — a fresh build has
    // zero appended rows and zero recomputes; `append` mutates them later.
    let tmp = tmp_dir("test_metadata_append_counters_default");
    let (_, db, _data) = set_up_with_cmd_build_vanilla("counters_fresh", tmp.path()).await;
    let md = crate::persistence::load_metadata_json(&*db.storage)
        .await
        .unwrap();

    assert_eq!(md.appended_since_recompute.load(Ordering::SeqCst), 0);
    assert_eq!(md.recompute_count.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_build_pins_sampling_full_and_dims_reduction_off() {
    // #33-A: genefold-vd pins the arrowspace builder until further notice —
    // sampling 1.0 (the upstream default is Simple(0.6), i.e. a 60% subsample)
    // and dims reduction off, regardless of the CLI flags passed.
    use arrowspace::sampling::SamplerType;

    let (_tmp, _input, db, _data) = set_up_with_cmd_build_dim_reduction("build_pins").await;
    let md = crate::persistence::load_metadata_json(&*db.storage)
        .await
        .unwrap();

    assert_eq!(
        md.builder_config.sampling,
        Some(SamplerType::Simple(1.0)),
        "sampling must be pinned to 1.0 (full dataset), got {:?}",
        md.builder_config.sampling
    );
    assert!(
        !md.builder_config.use_dims_reduction,
        "dims reduction must be pinned off (#33)"
    );
    assert!(
        md.aspace_config.and_then(|c| c.projection).is_none(),
        "no JL projection may be persisted while reduction is pinned off"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_load_dense_from_lance() {
    let tmp = tmp_dir("test_load_dense_from_lance");
    let (lance_path, db, original_data) =
        set_up_with_cmd_build_vanilla("load_dense_from_lance", tmp.path()).await;

    let loaded = db.storage.load_dense_from_file(&lance_path).await.unwrap();

    assert_eq!(original_data.shape(), loaded.shape());
    let (rows, cols) = original_data.shape();

    for r in 0..rows {
        for c in 0..cols {
            let orig = *original_data.get((r, c));
            let load = *loaded.get((r, c));
            assert!(
                (orig - load).abs() < 1e-9,
                "Mismatch at ({}, {}): {} != {}",
                r,
                c,
                orig,
                load
            );
        }
    }

    debug!(
        "✓ Successfully loaded {}x{} matrix from Lance file",
        rows, cols
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_load_dense_from_parquet() {
    crate::tests::init();
    let tmp = tmp_dir("test_load_dense_from_parquet");
    let (parquet_path, original_data) = create_parquet_input(tmp.path(), "load_parquet").await;

    let storage = LanceStorage::new(
        tmp.path().to_string_lossy().to_string(),
        "loader".to_string(),
    )
    .expect("storage for test");

    let loaded = storage.load_dense_from_file(&parquet_path).await.unwrap();

    assert_eq!(original_data.shape(), loaded.shape());
    let (rows, cols) = original_data.shape();

    for r in 0..rows {
        for c in 0..cols {
            let orig = *original_data.get((r, c));
            let load = *loaded.get((r, c));
            assert!(
                (orig - load).abs() < 1e-9,
                "Mismatch at ({}, {}): {} != {}",
                r,
                c,
                orig,
                load
            );
        }
    }

    debug!(
        "✓ Successfully loaded {}x{} matrix from Parquet file",
        rows, cols
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_save_load_roundtrip_lance() {
    crate::tests::init();
    let tmp = tmp_dir("test_save_load_roundtrip_lance");
    let storage = LanceStorage::new(
        tmp.path().to_string_lossy().to_string(),
        "roundtrip".to_string(),
    )
    .expect("storage for test");

    let data = crate::tests::test_data::make_energy_test_dataset(30, 50, 123);
    let original = DenseMatrix::<f64>::from_iterator(data.iter().flatten().copied(), 30, 50, 0);

    let path = tmp.path().join("test_roundtrip.lance");
    LanceStorage::save_dense_to_file(&original, &path)
        .await
        .unwrap();

    let loaded = storage.load_dense_from_file(&path).await.unwrap();

    assert_eq!(original.shape(), loaded.shape());
    let (rows, cols) = original.shape();

    for r in 0..rows {
        for c in 0..cols {
            assert_relative_eq!(original.get((r, c)), loaded.get((r, c)), epsilon = 1e-9);
        }
    }

    debug!("✓ Lance save/load roundtrip successful: {}x{}", rows, cols);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_save_load_roundtrip_parquet() {
    let tmp = tmp_dir("test_save_load_roundtrip_parquet");
    let (lance_path, db, original_data) =
        set_up_with_cmd_build_vanilla("save_load_roundtrip", tmp.path()).await;

    let loaded = db.storage.load_dense_from_file(&lance_path).await.unwrap();

    assert_eq!(original_data.shape(), loaded.shape());
    let (rows, cols) = original_data.shape();

    for r in 0..rows {
        for c in 0..cols {
            assert_relative_eq!(
                original_data.get((r, c)),
                loaded.get((r, c)),
                epsilon = 1e-9
            );
        }
    }

    debug!(
        "✓ Parquet save/load roundtrip successful: {}x{}",
        rows, cols
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_cmd_build_with_lance_input() {
    let tmp = tmp_dir("test_cmd_build_with_lance_input");
    let (lance_path, db, _) =
        set_up_with_cmd_build_vanilla("cmd_build_with_lance", tmp.path()).await;

    let args = BuildArgs {
        data_path: lance_path.to_string_lossy().to_string(),
        out_dir: db.storage.base_path().to_string_lossy().to_string(),
        name: "test_lance_build".to_string(),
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

    let result = cmd_build(args).await;
    assert!(
        result.is_ok(),
        "Build with Lance input failed: {:?}",
        result.err()
    );

    let out_files: Vec<_> = fs::read_dir(db.storage.base_path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();

    assert!(
        out_files.iter().any(|f| f.ends_with("_metadata.json")),
        "Metadata file not found in output"
    );

    debug!("✓ Build command with Lance input completed successfully");
    debug!("  Output files: {:?}", out_files);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_cmd_build_with_parquet_input() {
    crate::tests::init();
    let tmp = tmp_dir("test_cmd_build_with_parquet_input");
    let (parquet_path, _) = create_parquet_input(tmp.path(), "build_parquet").await;

    let args = BuildArgs {
        data_path: parquet_path.to_string_lossy().to_string(),
        out_dir: tmp.path().to_string_lossy().to_string(),
        name: "test_parquet_build".to_string(),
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

    let result = cmd_build(args).await;
    assert!(
        result.is_ok(),
        "Build with Parquet input failed: {:?}",
        result.err()
    );

    let out_files: Vec<_> = fs::read_dir(&tmp)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();

    assert!(
        out_files.iter().any(|f| f.ends_with("_metadata.json")),
        "Metadata file not found in output"
    );

    debug!("✓ Build command with Parquet input completed successfully");
    debug!("  Output files: {:?}", out_files);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_cmd_build_different_tau_modes() {
    let tmp = tmp_dir("test_cmd_build_different_tau_modes");
    let (parquet_path, _) = create_parquet_input(tmp.path(), "tau_modes").await;

    let tau_modes = vec!["median", "mean", "fixed:0.5", "pct:0.75"];

    for tau_mode in tau_modes {
        let args = BuildArgs {
            data_path: parquet_path.to_string_lossy().to_string(),
            out_dir: tmp.path().to_string_lossy().to_string(),
            name: format!("test_{}", tau_mode.replace(':', "_")),
            eps: 0.25,
            k: 5,
            topk: Some(3),
            p: 2.0,
            sigma: None,
            tau_mode: tau_mode.to_string(),
            normalise: true,
            reduce_dim: false,
            rp_eps: 0.1,
            clustering_seed: Some(42),
            deterministic: false,
            recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
        };

        let result = cmd_build(args).await;
        assert!(
            result.is_ok(),
            "Build failed for tau_mode={}: {:?}",
            tau_mode,
            result.err()
        );

        debug!("✓ Build succeeded with tau_mode={}", tau_mode);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_cmd_build_output_structure() {
    let tmp = tmp_dir("test_cmd_build_output_structure");
    let (lance_path, db, _) = set_up_with_cmd_build_vanilla("output_check", tmp.path()).await;

    let args = BuildArgs {
        data_path: lance_path.to_string_lossy().to_string(),
        out_dir: db.storage.base_path().to_string_lossy().to_string(),
        name: "test_output".to_string(),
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

    let result = cmd_build(args).await;
    assert!(result.is_ok(), "Build failed: {:?}", result.err());

    let out_files: Vec<_> = fs::read_dir(db.storage.base_path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name())
        .collect();

    let metadata_file = out_files
        .iter()
        .find(|f| f.to_string_lossy().ends_with("_metadata.json"))
        .expect("Metadata file not found");

    let metadata_path = db.storage.base_path().join(metadata_file);
    let json_str = fs::read_to_string(&metadata_path).unwrap();
    let json_value: serde_json::Value = serde_json::from_str(&json_str).unwrap();

    assert!(json_value.get("name_id").is_some(), "Missing name_id");
    assert!(json_value.get("nrows").is_some(), "Missing nrows");
    assert!(json_value.get("ncols").is_some(), "Missing ncols");
    assert!(json_value.get("files").is_some(), "Missing files");
    assert!(
        json_value.get("builder_config").is_some(),
        "Missing builder_config"
    );

    debug!("✓ Build output structure validated");
    debug!("  Metadata: {:?}", metadata_path);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_cmd_build_deterministic() {
    let tmp = tmp_dir("test_cmd_build_deterministic");
    let (lance_path, db, _) = set_up_with_cmd_build_vanilla("deterministic", tmp.path()).await;

    let args = BuildArgs {
        data_path: lance_path.to_string_lossy().to_string(),
        out_dir: db.storage.base_path().to_string_lossy().to_string(),
        name: "test_deterministic".to_string(),
        eps: 0.25,
        k: 5,
        topk: Some(3),
        p: 2.0,
        sigma: None,
        tau_mode: "median".to_string(),
        normalise: true,
        reduce_dim: false,
        rp_eps: 0.1,
        clustering_seed: None,
        deterministic: true,
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };

    let result = cmd_build(args).await;
    assert!(
        result.is_ok(),
        "Deterministic build failed: {:?}",
        result.err()
    );

    debug!("✓ Deterministic build completed successfully");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_load_unsupported_format_returns_typed_error() {
    crate::tests::init();
    let tmp = tmp_dir("test_load_unsupported_format");
    let storage = LanceStorage::new(
        tmp.path().to_string_lossy().to_string(),
        "unsupported".to_string(),
    )
    .expect("storage for test");

    let csv_path = tmp.path().join("test.csv");
    fs::write(&csv_path, "1,2,3\n4,5,6\n").unwrap();

    let error = storage.load_dense_from_file(&csv_path).await.unwrap_err();
    assert!(matches!(
        error,
        crate::persistence::StorageError::UnsupportedFormat(_)
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_build_from_shared_calibrated_dataset() {
    // Reuses the pyarrowspace-calibrated fixture (tests/data/eigenmaps_controlled.parquet,
    // 1000x128 col_* wide layout, see tests/data/README.md). Must build with the same
    // graph hyperparameters as pyarrowspace (eps=0.5, sigma=0.5, k=12): the default
    // eps=0.001 leaves this unit-norm dataset disconnected and every lambda degenerate.
    use crate::api::GeneFoldDB;

    crate::tests::init();
    let tmp = tmp_dir("test_build_from_shared_calibrated_dataset");
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/eigenmaps_controlled.parquet");
    assert!(fixture.exists(), "shared fixture missing: {:?}", fixture);

    let args = BuildArgs {
        data_path: fixture.to_string_lossy().to_string(),
        out_dir: tmp.path().to_string_lossy().to_string(),
        name: "calibrated".to_string(),
        eps: 0.5,
        k: 12,
        topk: Some(3),
        p: 2.0,
        sigma: Some(0.5),
        tau_mode: "median".to_string(),
        normalise: true,
        reduce_dim: false,
        rp_eps: 0.25,
        clustering_seed: Some(3407),
        deterministic: true,
        recompute_strategy: crate::persistence::params::RecomputeStrategy::default(),
    };

    cmd_build(args)
        .await
        .expect("build of the shared calibrated dataset must succeed");

    let db = GeneFoldDB::<LanceStorage>::spawn(tmp.path().to_string_lossy().to_string())
        .await
        .expect("spawn of the calibrated DB must succeed");

    let loaded = db
        .storage
        .load_dense_from_file(&fixture)
        .await
        .expect("fixture must be readable in its wide col_* layout");
    assert_eq!(loaded.shape(), (1000, 128), "fixture shape");

    // Query with row 0: the self item must rank first, matching pyarrowspace parity.
    let q = db
        .storage
        .get_dense("rawinput")
        .await
        .unwrap()
        .get_row(0)
        .iterator(0)
        .copied()
        .collect::<Vec<f64>>();
    assert_eq!(q.len(), 128, "query dimension");
    let results = db.query_eigen(q, 0.9).await.expect("query must succeed");
    assert_eq!(results.len(), 3, "topk=3 results");
    assert_eq!(results[0].0, 0, "self item ranks first");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_cli_build_default_flags_yield_nondegenerate_graph() {
    // arrowspace 0.28 (#167) fixed the DenseMatrix row-major layout. The old
    // CLI default eps=1e-3 was only survivable on the pre-fix scrambled
    // buffer; on true signals it collapses the bootstrap graph to zero edges
    // and the Lance writer rejects the empty adjacency collection. Parsing the
    // real CLI with no tuning flags exercises the shipped defaults: they must
    // land inside the documented 0.5-4.0 eps regime and build a queryable,
    // non-degenerate index.
    use clap::Parser;

    use crate::api::GeneFoldDB;
    use crate::api::traits::Database;
    use crate::cli::{Cli, Command};

    crate::tests::init();
    let tmp = tmp_dir("test_cli_build_default_flags");
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/eigenmaps_controlled.parquet");
    let out_dir = tmp.path().to_string_lossy().to_string();

    let parsed = Cli::try_parse_from([
        "genefold",
        "build",
        "--data-path",
        fixture.to_str().unwrap(),
        "--out-dir",
        &out_dir,
        "--name",
        "default_flags",
        "--clustering-seed",
        "3407",
    ])
    .expect("build with only required flags parses");
    let Command::Build(args) = parsed.cmd else {
        panic!("expected Build subcommand");
    };
    assert!(
        (0.5..=4.0).contains(&args.eps),
        "default eps {} is outside the calibrated 0.5-4.0 regime (#167)",
        args.eps
    );
    let eps = args.eps;
    let k = args.k;

    cmd_build(args)
        .await
        .unwrap_or_else(|e| panic!("default-flag build must not collapse the graph: {e}"));

    let db = GeneFoldDB::<LanceStorage>::spawn(out_dir)
        .await
        .expect("spawn of the default-flag DB");
    let adj = db.adjacency().await.expect("adjacency reloads");
    assert!(
        adj.nnz() > 0,
        "default eps={eps} k={k} produced an empty graph (nnz=0)"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_build_with_relative_out_dir_persists_absolute_paths() {
    // Relative --out-dir values used to leak into `FileInfo::filename`:
    // persisted paths were bound to the building process's CWD, and the
    // base+filename double-join in `metadata_is_seeded` pointed at a
    // nonexistent path. Builds must succeed from a relative out_dir and
    // persist absolute artifact paths that read from any CWD.
    crate::tests::init();
    let cwd = std::env::current_dir().unwrap();
    let tmp = tempfile::Builder::new()
        .prefix("rel_out_")
        .rand_bytes(8)
        .tempdir_in(cwd.join("target"))
        .unwrap();
    let rel = tmp
        .path()
        .strip_prefix(&cwd)
        .expect("tempdir_in(target) is lexically under the crate root")
        .to_path_buf();

    let input = tmp.path().join("rel_build_input.lance");
    let (_p, data) = crate::tests::test_data::create_lance_input(input.clone()).await;
    let args = BuildArgs {
        data_path: input.to_string_lossy().to_string(),
        out_dir: rel.to_string_lossy().to_string(),
        name: "rel_build".to_string(),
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
        .expect("build with a relative out_dir must succeed");
    drop(data);

    let summary = crate::persistence::discovery::resolve(rel.as_path(), None)
        .await
        .expect("relative base must still resolve");
    let md = crate::persistence::ArrowSpaceMetadata::read(summary.metadata_path)
        .await
        .unwrap();
    for (key, info) in &md.files {
        assert!(
            std::path::Path::new(&info.filename).is_absolute(),
            "files[{key}].filename must be absolute, got: {}",
            info.filename
        );
    }

    // Reads keep working through the same relative base string.
    crate::cli::verify::verify_db(rel.to_string_lossy().as_ref(), None)
        .await
        .expect("verify must work through the relative base");
}
