//! Phase A of #57: the long-lived query path.
//!
//! `run --mode server` answers `DBCommand::Query` through an in-process
//! `ServerHandle` (the ingress channel was a stub: its sender was dropped
//! at creation, so the loop exited before serving anything — runner.rs:76).
//! `run --mode interactive` answers `query <json-array> [tau]` and renders
//! exactly what the CLI `query` prints (the P1 contract).

use std::sync::Arc;
use std::time::Duration;

use smartcore::linalg::basic::arrays::Array2;

use crate::api::db::{DBCommand, DBResponse};
use crate::cli::query::format_results_plain;
use crate::cli::runner::{COMMAND_QUEUE_CAPACITY, ServerHandle, execute_repl_command};
use crate::tests::{set_up_with_cmd_build_vanilla, tmp_dir};

const TAU: f64 = 0.9;
const CLI_DEFAULT_TAU: f64 = 0.62;

#[tokio::test(flavor = "multi_thread")]
async fn test_server_handle_answers_query_with_self_hit_top1() {
    let tmp = tmp_dir("test_server_handle_answers_query");
    let (_lance, db, original_data) =
        set_up_with_cmd_build_vanilla("server_query", tmp.path()).await;
    let db = Arc::new(db);

    let handle = ServerHandle::spawn(db.clone());

    let q: Vec<f64> = original_data.get_row(5).iterator(0).copied().collect();
    let response = handle
        .submit(DBCommand::Query(q.clone(), TAU))
        .await
        .expect("server must answer Query");

    let DBResponse::QueryResults(results) = response else {
        panic!("expected QueryResults, got {response:?}");
    };
    assert_eq!(
        results.first().map(|hit| hit.0),
        Some(5),
        "the query row must self-hit as top-1"
    );
    assert_eq!(
        results.len(),
        3,
        "the persisted topk (3) sets the result count"
    );

    handle.shutdown().await;
    handle.join().await.expect("clean exit joins cleanly");
    assert!(!handle.is_alive(), "Shutdown must end the loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_server_loop_survives_idle_and_serves_lambdas() {
    // Regression (runner.rs:76): the ingress sender was dropped at channel
    // creation, rx.recv() returned Ok(None) immediately, and the server
    // loop exited within its first idle timeout without serving anything.
    let tmp = tmp_dir("test_server_loop_survives_idle");
    let (_lance, db, _data) = set_up_with_cmd_build_vanilla("server_idle", tmp.path()).await;
    let db = Arc::new(db);

    let handle = ServerHandle::spawn(db.clone());

    tokio::time::sleep(Duration::from_millis(250)).await;
    assert!(
        handle.is_alive(),
        "the loop must wait for commands, not exit while idle"
    );

    let response = handle
        .submit(DBCommand::LoadLambdas)
        .await
        .expect("the loop must still serve after idling");
    let DBResponse::Lambdas(lambdas) = response else {
        panic!("expected Lambdas, got {response:?}");
    };
    assert_eq!(lambdas.len(), db.repository.nrows);

    handle.shutdown().await;
    handle.join().await.expect("clean exit joins cleanly");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_timed_out_dispatch_replies_and_next_command_is_served() {
    let tmp = tmp_dir("test_timed_out_dispatch_replies_and_next_command_is_served");
    let (_lance, db, _data) =
        set_up_with_cmd_build_vanilla("server_dispatch_timeout", tmp.path()).await;
    let handle = Arc::new(ServerHandle::spawn_with_timeout(
        Arc::new(db),
        Duration::from_millis(50),
    ));
    let started = Arc::new(tokio::sync::Notify::new());

    let slow_handle = handle.clone();
    let slow_started = started.clone();
    let slow = tokio::spawn(async move {
        slow_handle
            .submit(DBCommand::Slow(Duration::from_secs(5), slow_started))
            .await
    });
    started.notified().await;

    let queued_ping = handle
        .enqueue_for_test(DBCommand::Ping)
        .await
        .expect("the actor must accept a request while dispatch is slow");
    let response = tokio::time::timeout(Duration::from_millis(500), async {
        let slow_response = slow.await.expect("slow submit task must not panic");
        let next_response = queued_ping
            .await
            .expect("the actor must reply to the queued command");
        (slow_response, next_response)
    })
    .await
    .expect("timeout handling must not hold the actor for the full slow dispatch");

    let slow_response = response
        .0
        .expect("the timed-out dispatch must return a typed response");
    assert!(
        matches!(&slow_response, DBResponse::Error(message) if message == "request timed out"),
        "expected timeout response, got {slow_response:?}"
    );
    assert!(
        matches!(response.1, DBResponse::Pong),
        "the next request must succeed after timeout"
    );
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_try_submit_rejects_full_queue_without_blocking_queued_requests() {
    let tmp = tmp_dir("test_try_submit_rejects_full_queue");
    let (_lance, db, _data) = set_up_with_cmd_build_vanilla("server_queue_full", tmp.path()).await;
    let handle = Arc::new(ServerHandle::spawn_with_timeout(
        Arc::new(db),
        Duration::from_secs(5),
    ));
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());

    let slow_handle = handle.clone();
    let slow_started = started.clone();
    let slow_release = release.clone();
    let slow = tokio::spawn(async move {
        slow_handle
            .submit(DBCommand::SlowUntil(slow_started, slow_release))
            .await
    });
    started.notified().await;

    let mut queued = Vec::with_capacity(COMMAND_QUEUE_CAPACITY);
    for _ in 0..COMMAND_QUEUE_CAPACITY {
        queued.push(
            handle
                .enqueue_for_test(DBCommand::Ping)
                .await
                .expect("all channel slots must accept queued requests"),
        );
    }

    let busy = handle.try_submit(DBCommand::Ping);
    assert!(matches!(
        busy,
        Err(crate::cli::runner::TrySubmitError::Busy)
    ));

    release.notify_one();
    let responses = tokio::time::timeout(Duration::from_secs(2), async {
        let slow = slow.await.expect("slow task must not panic");
        let mut queued_responses = Vec::with_capacity(queued.len());
        for reply in queued {
            queued_responses.push(reply.await.expect("queued ping must be answered"));
        }
        (slow, queued_responses)
    })
    .await
    .expect("releasing the slow dispatch must drain accepted requests");

    assert!(matches!(responses.0, Ok(DBResponse::Ok)));
    assert!(
        responses
            .1
            .iter()
            .all(|response| matches!(response, DBResponse::Pong)),
        "accepted requests must still receive replies"
    );
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_repl_query_matches_cli_plain_output() {
    let tmp = tmp_dir("test_repl_query_matches_cli");
    let (_lance, db, original_data) = set_up_with_cmd_build_vanilla("repl_query", tmp.path()).await;
    let db = Arc::new(db);

    let q: Vec<f64> = original_data.get_row(5).iterator(0).copied().collect();
    let line = format!("query {} {TAU}", serde_json::to_string(&q).unwrap());

    let reply = execute_repl_command(&db, &line).await;
    let expected = db
        .query_eigen_scored(q.clone(), TAU)
        .await
        .expect("scored query");

    assert!(!reply.exit);
    assert_eq!(
        reply.output,
        format_results_plain(&expected),
        "the REPL query line must print the CLI plain rendering verbatim"
    );
    assert!(
        reply.output.starts_with("Top result: index=5, score="),
        "self-hit must lead, got: {}",
        reply.output
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_repl_query_without_tau_uses_cli_default() {
    let tmp = tmp_dir("test_repl_query_without_tau");
    let (_lance, db, original_data) =
        set_up_with_cmd_build_vanilla("repl_query_default_tau", tmp.path()).await;
    let db = Arc::new(db);

    let q: Vec<f64> = original_data.get_row(7).iterator(0).copied().collect();
    let line = format!("query {}", serde_json::to_string(&q).unwrap());

    let reply = execute_repl_command(&db, &line).await;
    let expected = db
        .query_eigen_scored(q.clone(), CLI_DEFAULT_TAU)
        .await
        .expect("scored query");

    assert_eq!(reply.output, format_results_plain(&expected));
}

#[tokio::test(flavor = "multi_thread")]
async fn test_repl_query_bad_vector_is_typed_error() {
    // The REPL loop must survive a bad line: typed error text, no panic,
    // and the same call with the right arity must work.
    let tmp = tmp_dir("test_repl_query_bad_vector");
    let (lance, db, original_data) =
        set_up_with_cmd_build_vanilla("repl_query_bad", tmp.path()).await;
    let _ = lance;
    let db = Arc::new(db);

    let reply = execute_repl_command(&db, "query not-a-json-array").await;
    assert!(!reply.exit);
    assert!(
        reply.output.starts_with("Error:") && reply.output.contains("query vector"),
        "expected a typed error mentioning the query vector, got: {}",
        reply.output
    );

    let wrong_dim = vec![1.0f64; 3];
    let line = format!("query {} {TAU}", serde_json::to_string(&wrong_dim).unwrap());
    let reply = execute_repl_command(&db, &line).await;
    assert!(
        reply.output.starts_with("Error:"),
        "dimension mismatch must surface as an error line, got: {}",
        reply.output
    );

    let q: Vec<f64> = original_data.get_row(1).iterator(0).copied().collect();
    let line = format!("query {} {TAU}", serde_json::to_string(&q).unwrap());
    let reply = execute_repl_command(&db, &line).await;
    assert!(
        reply.output.starts_with("Top result: index=1, score="),
        "a later good query must still work: {}",
        reply.output
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_repl_help_lists_query_and_exit_still_exits() {
    let tmp = tmp_dir("test_repl_help_lists_query");
    let (_lance, db, _data) = set_up_with_cmd_build_vanilla("repl_help", tmp.path()).await;
    let db = Arc::new(db);

    let help = execute_repl_command(&db, "help").await;
    assert!(!help.exit);
    assert!(
        help.output.contains("query"),
        "help must advertise the query command"
    );

    let exit = execute_repl_command(&db, "exit").await;
    assert!(exit.exit);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_repl_query_rejects_tau_outside_unit_interval() {
    // Tau is a convex blend weight: the API boundary rejects non-finite
    // values and anything outside [0, 1] with a typed error. The REPL rides
    // the same boundary, so the bad line surfaces as an Error: and the
    // loop survives to answer the next query.
    let tmp = tmp_dir("test_repl_rejects_tau");
    let (_lance, db, original_data) = set_up_with_cmd_build_vanilla("repl_tau", tmp.path()).await;
    let db = Arc::new(db);

    let q: Vec<f64> = original_data.get_row(5).iterator(0).copied().collect();
    for tau_line in ["1.5", "-0.1", "NaN"] {
        let line = format!("query {} {tau_line}", serde_json::to_string(&q).unwrap());
        let reply = execute_repl_command(&db, &line).await;
        assert!(!reply.exit);
        assert!(
            reply.output.starts_with("Error:")
                && reply
                    .output
                    .contains("tau must be finite and within [0, 1]"),
            "tau {tau_line} must be rejected: {}",
            reply.output
        );
    }

    let line = format!("query {} {TAU}", serde_json::to_string(&q).unwrap());
    let reply = execute_repl_command(&db, &line).await;
    assert!(
        reply.output.starts_with("Top result: index=5, score="),
        "the loop must survive rejected taus: {}",
        reply.output
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_join_concurrent_callers_both_wait_for_loop_exit() {
    // Contract (#58 review): `join` means "wait until the loop exits" for
    // EVERY caller. A second join racing the first must not return early
    // just because the first consumed the task handle.
    let tmp = tmp_dir("test_join_concurrent_callers");
    let (_lance, db, _data) = set_up_with_cmd_build_vanilla("join_race", tmp.path()).await;
    let handle = Arc::new(ServerHandle::spawn(Arc::new(db)));

    let first = {
        let handle = handle.clone();
        tokio::spawn(async move { handle.join().await })
    };
    let second = {
        let handle = handle.clone();
        tokio::spawn(async move { handle.join().await })
    };

    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !first.is_finished(),
        "join must wait while the loop runs (first caller)"
    );
    assert!(
        !second.is_finished(),
        "join must wait while the loop runs (second caller)"
    );

    handle.submit(DBCommand::Shutdown).await.unwrap();
    first
        .await
        .expect("first join task panicked")
        .expect("first join must succeed on a clean exit");
    second
        .await
        .expect("second join task panicked")
        .expect("second join must succeed on a clean exit");
    assert!(!handle.is_alive(), "the loop is gone after both joins");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_panicking_dispatch_flips_is_alive_and_join_reports_it() {
    // Contract (#58 review): a panicked dispatch must surface honestly —
    // `is_alive` goes false, the panicking submitter gets a typed error,
    // `join` reports the panic, and later submits fail typed. A flag set
    // only on the clean path makes a dead loop look alive forever.
    let tmp = tmp_dir("test_panicking_dispatch");
    let (_lance, db, _data) = set_up_with_cmd_build_vanilla("panic_dispatch", tmp.path()).await;
    let handle = ServerHandle::spawn(Arc::new(db));
    assert!(handle.is_alive());

    let err = handle
        .submit(DBCommand::Panic)
        .await
        .expect_err("the panicking caller's reply channel is dropped");
    assert!(
        err.to_string().contains("server dropped the response"),
        "unexpected error: {err}"
    );

    // The dropped reply fires while the serve task unwinds; `exited`
    // resolves once the supervisor has published the terminal state.
    tokio::time::timeout(Duration::from_secs(5), handle.exited())
        .await
        .expect("the supervisor must publish the panicked exit");
    assert!(
        !handle.is_alive(),
        "a panicked event loop must not report alive"
    );
    let err = handle
        .join()
        .await
        .expect_err("join must report the panicked loop");
    assert!(
        err.to_string().contains("panicked"),
        "join must name the panic, got: {err}"
    );

    let err = handle
        .submit(DBCommand::Ping)
        .await
        .expect_err("submit after the loop died must fail typed");
    assert!(
        err.to_string().contains("server event loop terminated"),
        "unexpected error: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_dropped_reply_channel_keeps_loop_serving() {
    // A client that hangs up before the reply is a debug log, never a dead
    // loop: the next caller is served normally.
    let tmp = tmp_dir("test_dropped_reply_channel");
    let (_lance, db, _data) = set_up_with_cmd_build_vanilla("dropped_reply", tmp.path()).await;
    let handle = ServerHandle::spawn(Arc::new(db));

    handle.submit_and_hang_up(DBCommand::Ping).await;

    let response = handle
        .submit(DBCommand::Ping)
        .await
        .expect("the loop must survive a client that hung up mid-request");
    assert!(matches!(response, DBResponse::Pong));
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_concurrent_submits_receive_their_own_responses() {
    // Request/response pairing per caller: a batch of mixed commands in
    // flight at once must never hand one caller another's response type
    // (the envelope routes each reply to its own submitter).
    let tmp = tmp_dir("test_concurrent_submits");
    let (_lance, db, original_data) =
        set_up_with_cmd_build_vanilla("concurrent_submits", tmp.path()).await;
    let nrows = db.repository.nrows;
    let handle = Arc::new(ServerHandle::spawn(Arc::new(db)));
    let q: Vec<f64> = original_data.get_row(5).iterator(0).copied().collect();

    let mut tasks = Vec::new();
    for i in 0..16 {
        let handle = handle.clone();
        let q = q.clone();
        tasks.push(tokio::spawn(async move {
            if i % 2 == 0 {
                let response = handle.submit(DBCommand::Query(q, TAU)).await.unwrap();
                let DBResponse::QueryResults(hits) = response else {
                    panic!("query caller got {response:?}");
                };
                assert_eq!(hits.len(), 3);
            } else {
                let response = handle.submit(DBCommand::LoadLambdas).await.unwrap();
                let DBResponse::Lambdas(lambdas) = response else {
                    panic!("lambdas caller got {response:?}");
                };
                assert_eq!(lambdas.len(), nrows);
            }
        }));
    }
    for task in tasks {
        task.await.expect("every caller gets its own response");
    }

    handle.shutdown().await;
}
