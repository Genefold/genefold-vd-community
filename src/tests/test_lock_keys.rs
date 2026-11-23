use std::path::{Path, PathBuf};
use std::time::Duration;

use genegraph_storage::commit::with_commit_actor;
use tokio::sync::{Notify, oneshot};

use crate::persistence::{StorageError, absolute_base, generations};
use crate::tests::tmp_dir;

#[tokio::test(flavor = "multi_thread")]
async fn metadata_paths_with_redundant_dot_share_one_commit_actor() {
    let tmp = tmp_dir("metadata_lock_path_spellings");
    let base = absolute_base(
        tmp.path()
            .to_str()
            .expect("temporary directory path must be valid UTF-8"),
    );
    let logical = generations::logical_name("path_spelling__g7").to_string();
    let canonical = PathBuf::from(&base).join(format!("{logical}_metadata.json"));
    let alternate = PathBuf::from(format!("{base}/./{logical}_metadata.json"));
    assert_ne!(canonical.to_string_lossy(), alternate.to_string_lossy());

    let first_entered = std::sync::Arc::new(Notify::new());
    let release_first = std::sync::Arc::new(Notify::new());
    let first_path = canonical;
    let first_entered_signal = first_entered.clone();
    let release_signal = release_first.clone();
    let first = tokio::spawn(async move {
        with_commit_actor(&first_path, || async move {
            first_entered_signal.notify_one();
            release_signal.notified().await;
            Ok::<_, StorageError>(())
        })
        .await
    });
    first_entered.notified().await;

    let (second_entered_tx, mut second_entered_rx) = oneshot::channel();
    let second = tokio::spawn(async move {
        with_commit_actor(Path::new(&alternate), || async move {
            let _ = second_entered_tx.send(());
            Ok::<_, StorageError>(())
        })
        .await
    });

    assert!(
        tokio::time::timeout(Duration::from_millis(25), &mut second_entered_rx)
            .await
            .is_err(),
        "the alternate spelling must wait for the first metadata actor"
    );

    release_first.notify_one();
    tokio::time::timeout(Duration::from_secs(2), second_entered_rx)
        .await
        .expect("second actor cycle must start after release")
        .expect("second actor cycle must signal entry");
    first.await.expect("first task must not panic").unwrap();
    second.await.expect("second task must not panic").unwrap();
}
