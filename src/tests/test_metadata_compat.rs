//! Metadata compatibility across genegraph-storage versions (#42 / PR #96):
//! a metadata JSON written by 0.27.0 carries no `kind`/`properties` on its
//! `FileInfo` entries — both are `#[serde(default)]` since 0.28.0 — so a DB
//! built before the upgrade must keep loading under 0.51.0 without a
//! rebuild.

use crate::persistence::ArrowSpaceMetadata;
use crate::tests::{init, set_up_with_cmd_build_vanilla, tmp_dir};

#[tokio::test(flavor = "multi_thread")]
async fn test_metadata_json_from_027_without_kind_properties_still_loads() {
    init();
    let tmp = tmp_dir("test_metadata_json_from_027_without_kind_properties_still_loads");
    let (_, _db, _data) = set_up_with_cmd_build_vanilla("compat_027", tmp.path()).await;

    // Emulate the 0.27.0 writer: strip the fields 0.28.0 (PR #96) added to
    // FileInfo, then persist the result where the DB's metadata lives.
    let md_path = {
        let candidates: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_metadata.json"))
            })
            .collect();
        assert_eq!(
            candidates.len(),
            1,
            "exactly one metadata file: {candidates:?}"
        );
        candidates[0].clone()
    };
    let legacy = {
        let mut value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&md_path).unwrap()).unwrap();
        for (_, file) in value["files"].as_object_mut().unwrap() {
            file.as_object_mut()
                .unwrap()
                .remove("kind")
                .expect("current writer must emit 'kind'");
            file.as_object_mut().unwrap().remove("properties");
        }
        value
    };
    std::fs::write(&md_path, serde_json::to_string_pretty(&legacy).unwrap()).unwrap();

    // The 0.27-era file loads untouched: defaults fill the new fields.
    let md = ArrowSpaceMetadata::read(md_path).await.unwrap();
    assert!(
        md.name_id.starts_with("compat_027_"),
        "fixture name_id, got: {}",
        md.name_id
    );
    assert_eq!(md.nrows, 150, "fixture shape");
    assert_eq!(md.files.len(), 4, "rawinput/adjacency/laplacian/lambdas");
    assert_eq!(md.generation, 0, "legacy builds are generation 0");
}

// ==================== tombstones (remove-records, soft delete) ====================

/// Tombstones (`removed` row indices) ride the metadata: a JSON written
/// before the field existed deserializes with an empty tombstone list, and
/// a flagged list round-trips. Backward compatibility: pre-tombstone DBs
/// keep loading without a rebuild.
#[tokio::test(flavor = "multi_thread")]
async fn test_metadata_tombstones_default_empty_and_roundtrip() {
    use crate::persistence::generations;

    init();
    let tmp = tmp_dir("test_metadata_tombstones_default_empty_and_roundtrip");
    let (_, _db, _data) = set_up_with_cmd_build_vanilla("tomb_compat", tmp.path()).await;
    let md_path = {
        let candidates: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_metadata.json"))
            })
            .collect();
        assert_eq!(candidates.len(), 1, "exactly one metadata file");
        candidates[0].clone()
    };

    // Strip the field entirely (the pre-tombstone writer's shape).
    let legacy = {
        let mut value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&md_path).unwrap()).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .remove("removed")
            .expect("current writer must emit 'removed'");
        value
    };
    std::fs::write(&md_path, serde_json::to_string_pretty(&legacy).unwrap()).unwrap();

    let md = crate::persistence::ArrowSpaceMetadata::read(md_path.clone())
        .await
        .unwrap();
    assert!(
        md.removed.is_empty(),
        "pre-tombstone metadata must default to no tombstones"
    );

    // Round-trip: set tombstones, republish, reload.
    let mut flagged = md.clone();
    flagged.removed = vec![0, 5, 150 - 1];
    let bytes = serde_json::to_string_pretty(&flagged).unwrap();
    generations::write_json_atomic(&md_path, &bytes).unwrap();

    let reloaded = crate::persistence::ArrowSpaceMetadata::read(md_path)
        .await
        .unwrap();
    assert_eq!(reloaded.removed, vec![0, 5, 149], "tombstones round-trip");
}
