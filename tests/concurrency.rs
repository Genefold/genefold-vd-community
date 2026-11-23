//! #45 WI7: duva-style process-level concurrency harness.
//!
//! Belt-and-braces over the in-process specs: these drive the real
//! `genefold_vd` binary across process boundaries, where the append lock,
//! GC windows and SIGKILL landings actually bite. State-class assertions
//! only — no sleeps, no timing lotteries.

// Windows is not supported (POSIX-based system, #59): the cross-process
// artifact lock (genegraph-storage flock) exists only on POSIX, so the
// minting flows (append/remove/compact/ingest/gc) and every test that
// reaches cmd_append/cmd_remove are gated `#[cfg(unix)]` and never run
// on Windows. Gate new lock-reaching tests the same way.

mod common;

use common::{GenefoldEnv, NROWS, top1};
use std::process::Child;

/// Drain a child's stderr to EOF (the child exits), reap it, and return
/// (exit code, stderr). Warn-level log volume keeps the pipe small.
fn wait_with_stderr(child: &mut Child) -> (Option<i32>, String) {
    let mut stderr = child.stderr.take().expect("stderr piped");
    let mut buf = String::new();
    std::io::Read::read_to_string(&mut stderr, &mut buf).expect("stderr readable");
    let code = child.wait().expect("child must reap").code();
    (code, buf)
}

#[cfg(unix)]
/// Two racing `append` processes on the same dataset: the cross-process
/// lock fails the loser fast (rc 1, error naming the lock file) or
/// serializes it behind the winner — never a mixed generation, never a
/// partial commit, DB always queryable afterwards.
#[test]
fn two_racing_appends_never_commit_mixed_generation() {
    let env = GenefoldEnv::new("race");
    let fixture = env.build_fixture("race_ds");
    let batch = env.append_fixture("race_batch");

    let db = env.dir.to_str().unwrap().to_string();
    let batch_path = batch.to_str().unwrap().to_string();
    let mut a = env.spawn_bg(&["append", "--db", &db, "--data-path", &batch_path], "warn");
    let mut b = env.spawn_bg(&["append", "--db", &db, "--data-path", &batch_path], "warn");

    let (code_a, err_a) = wait_with_stderr(&mut a);
    let (code_b, err_b) = wait_with_stderr(&mut b);

    let committed = [code_a, code_b]
        .into_iter()
        .filter(|c| *c == Some(0))
        .count();
    assert!(committed >= 1, "at least one append must commit");
    for (code, stderr) in [(code_a, err_a.as_str()), (code_b, err_b.as_str())] {
        if code == Some(0) {
            continue;
        }
        assert_eq!(code, Some(1), "contention must fail fast at rc 1");
        assert!(
            stderr.contains("_metadata.lock"),
            "contention error must name the blessed rendezvous file, stderr: {stderr}"
        );
    }

    // State class: every committed generation is complete and coherent.
    env.verify_ok();

    // Rows match the committed batches exactly once each (150 base).
    let listed = env.list();
    let newest = listed
        .iter()
        .max_by_key(|(name, _)| name.clone())
        .expect("one dataset must be listed");
    assert!(
        [NROWS + 10, NROWS + 20].contains(&newest.1),
        "nrows must be base + one or two batches, got {}",
        newest.1
    );

    // And the DB answers queries with the P1 contract.
    let (code, stdout) = env.query(&fixture.query_vec);
    assert_eq!(code, Some(0), "query after the race must succeed");
    assert_eq!(top1(&stdout).0, 0, "row 0 must rank first");
}

#[cfg(unix)]
/// A query loop running against the DB while appends (and their GC churn)
/// happen in other processes: every query either answers with the P1
/// contract or — in the narrow window where its resolved generation was
/// just retired — recovers via the open_db retry. Never rc 4, never a panic.
#[test]
fn query_loop_during_append_and_gc_churn_never_corrupt() {
    let env = GenefoldEnv::new("churn");
    let fixture = env.build_fixture("churn_ds");

    // Interleave appends (each minting a generation and GCing the tail)
    // with queries; the queries run in fresh processes like live readers.
    for i in 0..3 {
        let batch = env.append_fixture(&format!("churn_batch_{i}"));
        let db = env.dir.to_str().unwrap().to_string();
        let mut append = env.spawn_bg(
            &[
                "append",
                "--db",
                &db,
                "--data-path",
                batch.to_str().unwrap(),
            ],
            "warn",
        );
        // Fire the query while the append (mint → commit → GC) is in
        // flight: the reader must survive the churn.
        let (code, stdout) = env.query(&fixture.query_vec);
        assert_ne!(
            code,
            Some(4),
            "query must never see a corrupt DB during churn: {stdout}"
        );
        assert_eq!(code, Some(0), "query during churn must answer");
        assert_eq!(top1(&stdout).0, 0, "row 0 must rank first during churn");
        assert_eq!(
            wait_with_stderr(&mut append).0,
            Some(0),
            "append {i} must commit"
        );
    }

    env.verify_ok();
}

/// SIGKILL mid-build (right after the first artifact write starts): the
/// post-#45 landing states are (a) invisible orphan — artifacts without
/// metadata, queries exit rc 3, `gc` sweeps, rebuild heals — or (b) the
/// build already completed (valid DB). The pre-#45 partial-with-metadata
/// state (rc 4 from a build crash) is impossible.
#[test]
fn sigkill_mid_build_leaves_recoverable_states() {
    let env = GenefoldEnv::new("kill");
    let fixture = env.build_fixture("kill_seed");
    let dir = env.dir.to_str().unwrap().to_string();
    let input = env.dir.join("kill_seed.lance");

    // A killed build targets a NEW dataset id; the committed seed DB stays
    // resolvable the whole time.
    let mut build = env.spawn_bg(
        &[
            "build",
            "--data-path",
            input.to_str().unwrap(),
            "--out-dir",
            &dir,
            "--name",
            "kill_victim",
            "--clustering-seed",
            "3407",
            "--eps",
            "0.5",
            "--k",
            "5",
            "--topk",
            "3",
        ],
        "info",
    );
    let killed = common::kill_after_log_line(&mut build, "Writing Lance dataset");
    if killed {
        let (code, stdout) = env.query(&fixture.query_vec);
        assert_ne!(
            code,
            Some(4),
            "a killed build must never surface as corrupt: {stdout}"
        );
        match code {
            // Build completed before the kill landed (cache race): valid DB.
            Some(0) => assert_eq!(top1(&stdout).0, 0),
            // Orphan state: invisible to discovery, rc 3.
            Some(3) => {
                assert_eq!(
                    env.run(&["gc", &dir]).status.code(),
                    Some(0),
                    "gc must sweep the orphan"
                );
            }
            other => panic!("unexpected query exit after killed build: {other:?}"),
        }
    }

    // Heal: a fresh build to the same dir must succeed and query like P1.
    let out = env.run(&[
        "build",
        "--data-path",
        input.to_str().unwrap(),
        "--out-dir",
        &dir,
        "--name",
        "kill_heal",
        "--clustering-seed",
        "3407",
        "--eps",
        "0.5",
        "--k",
        "5",
        "--topk",
        "3",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "heal build must succeed; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let (code, stdout) = env.query(&fixture.query_vec);
    assert_eq!(code, Some(0));
    assert_eq!(top1(&stdout).0, 0, "healed DB must match the P1 contract");
    env.verify_ok();
}

/// Build-heal under a query storm: queries fired while a rebuild is in
/// flight always resolve the previously committed dataset — the in-flight
/// build's artifacts belong to a new dataset id and are invisible until its
/// commit pointer lands. Never rc 4.
#[test]
fn build_heal_during_query_storm_never_exposes_partial() {
    let env = GenefoldEnv::new("storm");
    let fixture = env.build_fixture("storm_ds");
    let dir = env.dir.to_str().unwrap().to_string();
    let input = env.dir.join("storm_ds.lance");

    for i in 0..3 {
        let build_name = format!("storm_rebuild_{i}");
        let mut build = env.spawn_bg(
            &[
                "build",
                "--data-path",
                input.to_str().unwrap(),
                "--out-dir",
                &dir,
                "--name",
                &build_name,
                "--clustering-seed",
                "3407",
                "--eps",
                "0.5",
                "--k",
                "5",
                "--topk",
                "3",
            ],
            "warn",
        );

        // Query storm while the build runs: each query resolves the last
        // committed dataset, never the in-flight one.
        for _ in 0..3 {
            let (code, stdout) = env.query(&fixture.query_vec);
            assert_ne!(code, Some(4), "query storm must never hit a partial");
            assert_eq!(code, Some(0), "query storm must be answered");
            assert_eq!(top1(&stdout).0, 0);
        }

        assert_eq!(
            wait_with_stderr(&mut build).0,
            Some(0),
            "rebuild {i} must complete"
        );
    }
    env.verify_ok();
}
