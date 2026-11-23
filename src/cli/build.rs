use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use arrowspace::builder::{ArrowSpaceBuilder, PipelineKind};
use arrowspace::core::ArrowSpace;
use arrowspace::graph::GraphLaplacian;
use arrowspace::sampling::SamplerType;
use log::{debug, info};
use smartcore::linalg::basic::arrays::Array;

use crate::api::GeneFoldDB;
use crate::cli::BuildArgs;
use crate::cli::helpers::parse_tau_mode;
use crate::persistence::LanceStorage;
use crate::persistence::{StorageBackend, StorageError};

pub async fn cmd_build(args: BuildArgs) -> Result<GeneFoldDB<LanceStorage>, StorageError> {
    let start_time = Instant::now();

    // Persist absolute paths: a relative --out-dir would otherwise leak
    // into FileInfo::filename (CWD-bound) and break lance's file:// URI
    // resolution and seed's base+filename existence checks.
    let out_dir = crate::persistence::absolute_base(&args.out_dir);

    // Generate unique name
    let name = format!("{}_{}", args.name, uuid::Uuid::new_v4().simple());
    debug!("Generated dataset name: {}", name);

    // Load input data
    info!("⏱  Loading input data...");
    let load_start = Instant::now();
    let raw_input_path = &PathBuf::from(args.data_path);
    let data = LanceStorage::new(out_dir.clone(), name.clone())?
        .load_dense_from_file(raw_input_path)
        .await?;
    let load_duration = load_start.elapsed();

    info!(
        "✓  Loaded matrix: {} rows × {} cols ({:.2}s)",
        data.shape().0,
        data.shape().1,
        load_duration.as_secs_f64()
    );

    // Configure builder
    info!("⏱  Configuring builder...");
    let config_start = Instant::now();

    // #33-A pins (until further notice): sampling 1.0 — the upstream default
    // Simple(0.6) subsamples the dataset for clustering — and dims reduction
    // off. The --reduce-dim/--rp-eps flags parse but are inert.
    let mut builder = ArrowSpaceBuilder::new()
        .with_lambda_graph(
            args.eps,
            args.k,
            args.topk.unwrap_or(args.k.min(6)),
            args.p,
            args.sigma,
        )
        .with_synthesis(parse_tau_mode(&args.tau_mode))
        .with_normalisation(args.normalise)
        .with_inline_sampling(Some(SamplerType::Simple(1.0)))
        .with_dims_reduction(false, None);

    if let Some(seed) = args.clustering_seed {
        debug!("Using clustering seed: {}", seed);
        builder = builder.with_seed(seed);
    } else if args.deterministic {
        debug!("Using deterministic mode with seed=42");
        builder = builder.with_seed(42);
    }

    let config_duration = config_start.elapsed();
    info!(
        "✓  Builder configured ({:.3}s)",
        config_duration.as_secs_f64()
    );

    debug!("Builder params:");
    debug!(
        "  eps={}, k={}, topk={}",
        args.eps,
        args.k,
        args.topk.unwrap_or(args.k.min(6))
    );
    debug!("  p={}, sigma={:?}", args.p, args.sigma);
    debug!("  tau_mode={}, normalise={}", args.tau_mode, args.normalise);
    debug!("  sampling=Simple(1.0), dims_reduction=false (pinned, #33)");

    info!("⏱  Building Eigen pipeline...");
    let build_start = Instant::now();

    let (aspace, gl): (ArrowSpace, GraphLaplacian) = builder
        .clone()
        .build_for_persistence(data, PipelineKind::Eigen);
    let build_duration = build_start.elapsed();

    info!(
        "✓  Eigen space built ({:.2}s)",
        build_duration.as_secs_f64()
    );
    debug!(
        "  ArrowSpace: {} items, {} lambdas",
        aspace.nitems,
        aspace.lambdas().len()
    );

    let db: GeneFoldDB<LanceStorage> = GeneFoldDB::<LanceStorage>::seed(
        &name,
        &out_dir,
        builder,
        aspace,
        gl,
        args.recompute_strategy,
    )
    .await?;

    info!("⏱  Saving eigenmaps...");
    let save_start = Instant::now();

    let save_duration = save_start.elapsed();
    info!("✓  Eigenmaps saved ({:.2}s)", save_duration.as_secs_f64());
    total_duration_log(start_time, &out_dir, &name);
    Ok(db)
}

fn total_duration_log(start_time: Instant, out_dir: &str, name: &str) {
    let total_duration = start_time.elapsed();

    info!("═══════════════════════════════════════════════════════");
    info!("✓  Build complete");
    info!("   Total time: {:.2}s", total_duration.as_secs_f64());
    info!("   Output: {}", out_dir);
    info!("   Dataset: {}", name);
    info!("═══════════════════════════════════════════════════════");
}
