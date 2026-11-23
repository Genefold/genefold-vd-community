//! #35-3: deterministic multi-dataset discovery.
//!
//! `StorageBackend::exists` returns the first `*_metadata.json` in read_dir
//! order, which is filesystem-arbitrary when a heal (P6b) or repeated build
//! leaves more than one dataset in one `--out-dir`. Discovery here must be:
//! deterministic (same input dir -> same pick), explicit (`--dataset <id>`),
//! and observable (`list`).

use std::path::Path;

use crate::cli::build::cmd_build;
use crate::cli::{BuildArgs, Command};
use crate::persistence::LanceStorage;
use crate::persistence::discovery::{self, DiscoveryError};
use crate::tests::{init, tmp_dir};

/// Build a small vanilla DB named `name` into `out_dir` (seed 3407).
async fn build_into(out_dir: &Path, name: &str) {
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
        .unwrap_or_else(|e| panic!("build of {name} must succeed: {e}"));
    drop(data);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_list_metadata_finds_all_datasets_sorted() {
    let tmp = tmp_dir("test_list_metadata_finds_all_datasets_sorted");
    let out = tmp.path();
    build_into(out, "alpha_ds").await;
    build_into(out, "beta_ds").await;

    let found = discovery::list_metadata(out);
    assert_eq!(found.len(), 2, "both datasets must be discovered");
    assert!(
        found[0].file_name() < found[1].file_name(),
        "list must be sorted for determinism, got {found:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_resolve_missing_base_is_typed_missing() {
    init();
    let tmp = tmp_dir("test_resolve_missing_base_is_typed_missing");
    let empty = tmp.path().join("no_db_here");

    let err = discovery::resolve(&empty, None).await.unwrap_err();
    assert!(
        matches!(err, DiscoveryError::Missing(_)),
        "empty base must be Missing, got: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_resolve_single_dataset_returns_it() {
    let tmp = tmp_dir("test_resolve_single_dataset_returns_it");
    let out = tmp.path();
    build_into(out, "only_ds").await;

    let summary = discovery::resolve(out, None).await.expect("must resolve");
    assert!(
        summary.name_id.starts_with("only_ds_"),
        "resolved name_id must belong to the built dataset, got {}",
        summary.name_id
    );
    assert_eq!(summary.nrows, 150);
    assert_eq!(summary.ncols, 65);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_resolve_explicit_dataset_selects_exact_match() {
    let tmp = tmp_dir("test_resolve_explicit_dataset_selects_exact_match");
    let out = tmp.path();
    build_into(out, "alpha_ds").await;
    build_into(out, "beta_ds").await;

    let all = discovery::list_summaries(out).await;
    assert_eq!(all.len(), 2);
    let wanted = all
        .iter()
        .find(|s| s.name_id.starts_with("beta_ds_"))
        .expect("beta dataset must be listed")
        .name_id
        .clone();

    let picked = discovery::resolve(out, Some(&wanted))
        .await
        .expect("explicit selector must resolve");
    assert_eq!(picked.name_id, wanted, "explicit pick must be exact");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_resolve_unknown_dataset_lists_available() {
    let tmp = tmp_dir("test_resolve_unknown_dataset_lists_available");
    let out = tmp.path();
    build_into(out, "alpha_ds").await;

    let err = discovery::resolve(out, Some("no_such_dataset"))
        .await
        .unwrap_err();
    match err {
        DiscoveryError::DatasetNotFound { available, .. } => {
            assert!(
                available.iter().any(|a| a.starts_with("alpha_ds_")),
                "error must list available datasets, got {available:?}"
            );
        }
        other => panic!("expected DatasetNotFound, got {other}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_resolve_multiple_without_selector_is_deterministic() {
    let tmp = tmp_dir("test_resolve_multiple_without_selector_is_deterministic");
    let out = tmp.path();
    build_into(out, "alpha_ds").await;
    build_into(out, "beta_ds").await;

    let first = discovery::resolve(out, None).await.expect("must resolve");
    let second = discovery::resolve(out, None).await.expect("must resolve");
    assert_eq!(
        first.name_id, second.name_id,
        "default resolution must be deterministic across calls"
    );

    let listed = discovery::list_summaries(out).await;
    assert!(
        listed.iter().any(|s| s.name_id == first.name_id),
        "default pick must be one of the listed datasets"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_spawn_picks_the_same_dataset_as_resolve() {
    use crate::api::GeneFoldDB;

    let tmp = tmp_dir("test_spawn_picks_the_same_dataset_as_resolve");
    let out = tmp.path();
    build_into(out, "alpha_ds").await;
    build_into(out, "beta_ds").await;

    let resolved = discovery::resolve(out, None).await.unwrap();
    let spawned = GeneFoldDB::<LanceStorage>::spawn(out.to_string_lossy().to_string())
        .await
        .expect("spawn must succeed with multiple datasets");
    assert_eq!(
        spawned.repository.name_id, resolved.name_id,
        "spawn must use the same deterministic resolution as `resolve`"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_spawn_missing_db_keeps_typed_message() {
    init();
    let tmp = tmp_dir("test_spawn_missing_db_keeps_typed_message");
    let empty = tmp.path().join("no_db_here");

    let err = crate::api::GeneFoldDB::<LanceStorage>::spawn(empty.to_string_lossy().to_string())
        .await
        .unwrap_err();
    match err {
        crate::persistence::StorageError::Invalid(msg) => {
            assert!(
                msg.contains("no metadata exists in base path"),
                "legacy P6b message must be preserved, got: {msg}"
            );
        }
        other => panic!("expected Invalid, got: {other}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_dispatch_list_reports_datasets() {
    let tmp = tmp_dir("test_dispatch_list_reports_datasets");
    let out = tmp.path();
    build_into(out, "alpha_ds").await;
    build_into(out, "beta_ds").await;

    let summaries = crate::cli::dispatch::dispatch(Command::List(crate::cli::ListArgs {
        db_dir: out.to_string_lossy().to_string(),
    }))
    .await
    .expect("list dispatch must succeed");
    let crate::cli::dispatch::DispatchOutcome::Listed(summaries) = summaries else {
        panic!("list dispatch must return Listed");
    };
    assert_eq!(summaries.len(), 2, "both datasets must be listed");

    let default = discovery::resolve(out, None).await.unwrap();
    assert!(
        summaries.iter().any(|s| s.name_id == default.name_id),
        "listed datasets must include the default resolution target"
    );
}

// ==================== generation-aware resolution (#93, RFC #81-P5) ====================

/// Within one logical dataset the highest generation wins, regardless of
/// `created_at` clock skew; a logical-name selector resolves to that winner,
/// a gen-qualified selector resolves exactly.
#[tokio::test(flavor = "multi_thread")]
async fn test_resolve_prefers_highest_generation_of_a_logical_dataset() {
    use crate::persistence::generations;

    let tmp = tmp_dir("test_resolve_prefers_highest_generation_of_a_logical_dataset");
    let out = tmp.path();
    build_into(out, "gen_ds").await;

    let legacy = {
        let summaries = discovery::list_summaries(out).await;
        assert_eq!(summaries.len(), 1);
        summaries[0].name_id.clone()
    };

    // Hand-write a committed gen 2 whose created_at is far in the past: the
    // generation number must win over the clock.
    let legacy_path = discovery::list_metadata(out)[0].clone();
    let mut gen2 = crate::persistence::ArrowSpaceMetadata::read(legacy_path)
        .await
        .unwrap();
    let gen2_name = generations::generation_name(&legacy, 2);
    gen2.name_id = gen2_name.clone();
    gen2.created_at = "2020-01-01T00:00:00+00:00".to_string();
    let bytes = serde_json::to_string_pretty(&gen2).unwrap();
    generations::write_json_atomic(&out.join(format!("{gen2_name}_metadata.json")), &bytes)
        .unwrap();

    // .latest: highest generation of the logical dataset wins.
    let resolved = discovery::resolve(out, None).await.unwrap();
    assert_eq!(
        resolved.name_id, gen2_name,
        "generation number must beat clock skew"
    );

    // Logical-name selector resolves to the same winner.
    let by_logical = discovery::resolve(out, Some(&legacy)).await.unwrap();
    assert_eq!(by_logical.name_id, gen2_name);

    // Gen-qualified selector resolves exactly.
    let exact = discovery::resolve(out, Some(&gen2_name)).await.unwrap();
    assert_eq!(exact.name_id, gen2_name);

    // Unknown selector lists what is available (both instances).
    let err = discovery::resolve(out, Some("nope")).await.unwrap_err();
    match err {
        DiscoveryError::DatasetNotFound { available, .. } => {
            assert!(available.contains(&legacy));
            assert!(available.contains(&gen2_name));
        }
        other => panic!("expected DatasetNotFound, got: {other:?}"),
    }
}

// ==================== discovery tolerance (#45 WI3, hazards 4/5) ====================

/// Metadata that vanishes/corrupts between listing and reading must not
/// hard-fail resolution when a sibling generation of the same logical
/// dataset exists: the unreadable instance is superseded — skip it and
/// resolve the surviving generation. rc 4 stays reserved for genuinely
/// corrupt directories (no sibling to fall back to).
#[tokio::test(flavor = "multi_thread")]
async fn test_resolve_skips_superseded_unreadable_metadata() {
    use crate::persistence::generations;

    let tmp = tmp_dir("test_resolve_skips_superseded_unreadable_metadata");
    let out = tmp.path();
    build_into(out, "sup_ds").await;
    let legacy = {
        let summaries = discovery::list_summaries(out).await;
        assert_eq!(summaries.len(), 1);
        summaries[0].name_id.clone()
    };

    // A committed gen 1 whose metadata file is unreadable garbage — the
    // state a GC race (metadata retired between list and read) or a torn
    // write leaves behind.
    let gen1_name = generations::generation_name(&legacy, 1);
    generations::write_json_atomic(
        &out.join(format!("{gen1_name}_metadata.json")),
        "{\"name_id\": \"torn",
    )
    .unwrap();

    // Resolution must fall back to the surviving sibling, not rc 4.
    let resolved = discovery::resolve(out, None).await.unwrap();
    assert_eq!(
        resolved.name_id, legacy,
        "superseded unreadable generation must be skipped for its sibling"
    );

    // The logical-name selector rides the same tolerance.
    let by_logical = discovery::resolve(out, Some(&legacy)).await.unwrap();
    assert_eq!(by_logical.name_id, legacy);
}

/// An unreadable metadata file with no sibling generation of the same
/// logical dataset is genuinely corrupt: resolution must still fail with
/// the typed `Unreadable` error (rc 4, #35 taxonomy preserved).
#[tokio::test(flavor = "multi_thread")]
async fn test_resolve_unreadable_without_sibling_stays_corrupt() {
    let tmp = tmp_dir("test_resolve_unreadable_without_sibling_stays_corrupt");
    let out = tmp.path();
    build_into(out, "torn_ds").await;

    let md_path = discovery::list_metadata(out)[0].clone();
    std::fs::write(&md_path, "{\"nrows\": ").unwrap();

    let err = discovery::resolve(out, None).await.unwrap_err();
    assert!(
        matches!(err, DiscoveryError::Unreadable(ref p, _) if p == &md_path),
        "corrupt-only directory must stay Unreadable, got: {err}"
    );
}
