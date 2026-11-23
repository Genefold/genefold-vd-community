//! TCP wire transport tests for `genefold-vd-server` (#57-A follow-up).
//!
//! The standalone runner must listen on a socket, accept requests and
//! answer every implemented command, reusing the in-process dispatch of
//! the main crate (one code path, wire and in-process alike).

use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use genefold_vd::api::GeneFoldDB;
use genefold_vd::api::db::{DBCommand, DBResponse};
use genefold_vd::cli::BuildArgs;
use genefold_vd::cli::build::cmd_build;
use genefold_vd::cli::query::DEFAULT_TAU;
use genefold_vd::cli::runner::{ServerHandle, execute_repl_command};
use genefold_vd::persistence::{LanceStorage, StorageBackend};
use genefold_vd_server::{
    MAX_LINE_BYTES, ServerConfig, WireRequest, parse_request, run_server, serve_connection,
};
use serde_json::{Value, json};
use smartcore::linalg::basic::arrays::Array2;
use smartcore::linalg::basic::matrix::DenseMatrix;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::net::TcpStream;
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::sync::watch;
use tokio::task::JoinHandle;

const NROWS: usize = 150;
const NCOLS: usize = 65;
const TAU: f64 = 0.9;

/// Deterministic gaussian cliques (seed 3407): 6 clusters, so a stored row
/// queried back self-hits as top-1.
fn gaussian_cliques(seed: u64) -> DenseMatrix<f64> {
    struct Rng(u64);
    impl Rng {
        fn next_f64(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            loop {
                let u = self.next_f64() * 2.0 - 1.0;
                let v = self.next_f64() * 2.0 - 1.0;
                let s = u * u + v * v;
                if s > 0.0 && s < 1.0 {
                    return u * (-2.0 * s.ln() / s).sqrt();
                }
            }
        }
    }

    let mut rng = Rng(seed);
    let n_cliques = 6;
    let per = NROWS / n_cliques;
    let mut means: Vec<Vec<f64>> = Vec::with_capacity(n_cliques);
    for _ in 0..n_cliques {
        means.push((0..NCOLS).map(|_| rng.normal()).collect());
    }
    let mut data: Vec<Vec<f64>> = Vec::with_capacity(NROWS);
    for mean in &means {
        for _ in 0..per {
            data.push((0..NCOLS).map(|j| mean[j] + 0.3 * rng.normal()).collect());
        }
    }
    DenseMatrix::from_iterator(data.iter().flatten().copied(), data.len(), NCOLS, 1)
}

fn row_of(matrix: &DenseMatrix<f64>, i: usize) -> Vec<f64> {
    matrix.get_row(i).iterator(0).copied().collect()
}

async fn seed_fixture_db(dir: &Path) -> (GeneFoldDB<LanceStorage>, DenseMatrix<f64>) {
    let matrix = gaussian_cliques(3407);
    let lance_path = dir.join("input.lance");
    LanceStorage::save_dense_to_file(&matrix, &lance_path)
        .await
        .expect("fixture must save");

    let args = BuildArgs {
        data_path: lance_path.to_string_lossy().to_string(),
        out_dir: dir.to_string_lossy().to_string(),
        name: "wiresrv".to_string(),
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
        recompute_strategy: Default::default(),
    };
    let db = cmd_build(args).await.expect("fixture build");
    (db, matrix)
}

async fn spawn_server(db: GeneFoldDB<LanceStorage>) -> (String, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        run_server(Arc::new(db), listener)
            .await
            .expect("server loop must finish cleanly");
    });
    (addr.to_string(), task)
}

struct Conn {
    reader: BufReader<OwnedReadHalf>,
    writer: OwnedWriteHalf,
}

impl Conn {
    async fn open(addr: &str) -> Self {
        let stream = TcpStream::connect(addr).await.unwrap();
        let (r, w) = stream.into_split();
        Self {
            reader: BufReader::new(r),
            writer: w,
        }
    }

    async fn rpc(&mut self, request: Value) -> Value {
        let mut line = serde_json::to_string(&request).unwrap();
        line.push('\n');
        self.writer.write_all(line.as_bytes()).await.unwrap();
        self.writer.flush().await.unwrap();

        let mut reply = String::new();
        let read = self.reader.read_line(&mut reply).await.unwrap();
        assert!(read > 0, "the server must answer each request");
        let reply: Value = serde_json::from_str(&reply)
            .unwrap_or_else(|e| panic!("reply must be JSON: {reply}{e}"));
        assert_eq!(
            reply["v"],
            json!(1),
            "every response must be versioned: {reply}"
        );
        reply
    }
}

async fn tempdir(tag: &str) -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("{tag}_"))
        .rand_bytes(8)
        .tempdir()
        .unwrap()
}

#[test]
fn test_wire_requests_parse_by_cmd_tag() {
    let q = parse_request(r#"{"cmd":"query","vector":[1.0,2.0],"tau":0.5}"#).unwrap();
    assert!(matches!(q, WireRequest::Query { tau: Some(0.5), .. }));

    let bare = parse_request(r#"{"cmd":"query","vector":[1.0,2.0]}"#).unwrap();
    assert!(matches!(bare, WireRequest::Query { tau: None, .. }));

    for line in [
        r#"{"cmd":"adjacency"}"#,
        r#"{"cmd":"laplacian"}"#,
        r#"{"cmd":"lambdas"}"#,
        r#"{"cmd":"metadata"}"#,
        r#"{"cmd":"ping"}"#,
        r#"{"cmd":"shutdown"}"#,
    ] {
        parse_request(line).unwrap_or_else(|e| panic!("{line} must parse: {e}"));
    }

    assert!(parse_request("not json").is_err());
    assert!(parse_request(r#"{"cmd":"teleport"}"#).is_err());
    assert!(parse_request(r#"{"cmd":"query"}"#).is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn test_server_query_self_hit_over_tcp() {
    let tmp = tempdir("test_server_query_self_hit").await;
    let (db, matrix) = seed_fixture_db(tmp.path()).await;
    let q = row_of(&matrix, 5);
    let (addr, server) = spawn_server(db).await;

    let mut conn = Conn::open(&addr).await;
    let reply = conn
        .rpc(json!({"cmd": "query", "vector": q, "tau": TAU}))
        .await;
    assert_eq!(reply["ok"], json!(true), "reply: {reply}");
    let results = reply["data"]["results"].as_array().unwrap();
    assert_eq!(results.len(), 3, "persisted topk is 3");
    assert_eq!(results[0]["index"], json!(5), "self-hit must lead");
    assert!(results[0]["score"].as_f64().unwrap() > 0.99);

    let down = conn.rpc(json!({"cmd": "shutdown"})).await;
    assert_eq!(down["ok"], json!(true));
    tokio::time::timeout(std::time::Duration::from_secs(5), server)
        .await
        .expect("Shutdown must end the accept loop")
        .expect("server task must not panic");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_server_answers_every_command_verb_over_tcp() {
    let tmp = tempdir("test_server_all_verbs").await;
    let (db, _matrix) = seed_fixture_db(tmp.path()).await;
    let (addr, server) = spawn_server(db).await;
    let mut conn = Conn::open(&addr).await;

    let ping = conn.rpc(json!({"cmd": "ping"})).await;
    assert_eq!(ping["ok"], json!(true));
    assert_eq!(ping["data"], json!("pong"));
    assert_eq!(ping["capabilities"]["read_only"], json!(true));

    let meta = conn.rpc(json!({"cmd": "metadata"})).await;
    assert_eq!(meta["ok"], json!(true));
    assert_eq!(meta["data"]["nrows"], json!(NROWS as u64));
    assert_eq!(meta["data"]["ncols"], json!(NCOLS as u64));

    let adj = conn.rpc(json!({"cmd": "adjacency"})).await;
    assert_eq!(adj["ok"], json!(true), "adjacency reply: {adj}");
    assert_eq!(adj["data"]["order"], json!("row"));
    assert!(adj["data"]["nnz"].as_u64().unwrap() > 0);
    let shape = adj["data"]["shape"].as_array().unwrap();
    assert_eq!(shape.len(), 2);
    assert_eq!(shape[0], shape[1], "the feature graph is square");
    assert_eq!(
        adj["data"]["indptr"].as_array().unwrap().len(),
        shape[0].as_u64().unwrap() as usize + 1
    );

    let lap = conn.rpc(json!({"cmd": "laplacian"})).await;
    assert_eq!(lap["ok"], json!(true));
    assert!(lap["data"]["nnz"].as_u64().unwrap() > 0);

    let lam = conn.rpc(json!({"cmd": "lambdas"})).await;
    assert_eq!(lam["data"]["count"], json!(NROWS as u64));
    assert_eq!(lam["data"]["values"].as_array().unwrap().len(), NROWS);

    let bad = conn.rpc(Value::String("not json".into())).await;
    assert_eq!(bad["ok"], json!(false));
    assert!(bad["error"].as_str().unwrap().contains("request"));

    let mismatch = conn
        .rpc(json!({"cmd": "query", "vector": [1.0, 2.0, 3.0], "tau": TAU}))
        .await;
    assert_eq!(mismatch["ok"], json!(false));
    assert!(
        mismatch["error"]
            .as_str()
            .unwrap()
            .contains("does not match index dimension"),
        "typed dimension error must cross the wire: {mismatch}"
    );

    let down = conn.rpc(json!({"cmd": "shutdown"})).await;
    assert_eq!(down["ok"], json!(true));
    tokio::time::timeout(std::time::Duration::from_secs(5), server)
        .await
        .expect("shutdown must stop the loop")
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn test_server_serves_two_connections_in_order() {
    let tmp = tempdir("test_server_two_conns").await;
    let (db, matrix) = seed_fixture_db(tmp.path()).await;
    let q = row_of(&matrix, 5);
    let (addr, server) = spawn_server(db).await;

    let mut first = Conn::open(&addr).await;
    let got = first
        .rpc(json!({"cmd": "query", "vector": q, "tau": TAU}))
        .await;
    assert_eq!(got["data"]["results"][0]["index"], json!(5));
    drop(first);

    let mut second = Conn::open(&addr).await;
    let lam = second.rpc(json!({"cmd": "lambdas"})).await;
    assert_eq!(lam["data"]["count"], json!(NROWS as u64));
    let down = second.rpc(json!({"cmd": "shutdown"})).await;
    assert_eq!(down["ok"], json!(true));

    tokio::time::timeout(std::time::Duration::from_secs(5), server)
        .await
        .expect("the second connection's shutdown must stop the loop")
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn test_wire_command_mapping_matches_in_process_dispatch() {
    // The wire layer must not invent semantics: each parsed request maps to
    // exactly the DBCommand the in-process handle submits.
    let q = parse_request(r#"{"cmd":"query","vector":[1.0],"tau":0.5}"#).unwrap();
    assert!(matches!(q.to_command(), Some(DBCommand::Query(v, 0.5)) if v == vec![1.0]));

    let bare = parse_request(r#"{"cmd":"query","vector":[1.0]}"#).unwrap();
    assert!(
        matches!(bare.to_command(), Some(DBCommand::Query(v, tau)) if v == vec![1.0] && tau == DEFAULT_TAU)
    );

    assert!(matches!(
        parse_request(r#"{"cmd":"ping"}"#).unwrap().to_command(),
        Some(DBCommand::Ping)
    ));
    assert!(matches!(
        parse_request(r#"{"cmd":"metadata"}"#).unwrap().to_command(),
        Some(DBCommand::GetMetadata)
    ));
    assert!(matches!(
        parse_request(r#"{"cmd":"adjacency"}"#)
            .unwrap()
            .to_command(),
        Some(DBCommand::LoadAdjacency)
    ));
    assert!(matches!(
        parse_request(r#"{"cmd":"shutdown"}"#).unwrap().to_command(),
        Some(DBCommand::Shutdown)
    ));

    // Ping rides the shared dispatch, so an in-process client gets it too
    // (wire and handle cannot drift).
    let tmp = tempdir("test_wire_dispatch_parity").await;
    let (db, _m) = seed_fixture_db(tmp.path()).await;
    let handle = ServerHandle::spawn(Arc::new(db));
    let reply = handle.submit(DBCommand::Ping).await.unwrap();
    assert!(matches!(reply, DBResponse::Pong));
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_repl_database_commands_match_wire_dispatch() {
    let tmp = tempdir("test_repl_wire_dispatch_parity").await;
    let (db, matrix) = seed_fixture_db(tmp.path()).await;
    let db = Arc::new(db);
    let query = row_of(&matrix, 5);
    let input = format!(
        "query {} {TAU}",
        serde_json::to_string(&query).expect("query vector must serialize")
    );

    let repl_reply = execute_repl_command(&db, &input).await;
    let handle = ServerHandle::spawn(db.clone());
    let wire_request =
        parse_request(&json!({"cmd": "query", "vector": query, "tau": TAU}).to_string())
            .expect("wire query must parse");
    let wire_response = handle
        .submit(
            wire_request
                .to_command()
                .expect("wire query must map to a database command"),
        )
        .await
        .expect("wire dispatch must succeed");
    let DBResponse::QueryResults(results) = wire_response else {
        panic!("wire query must return results, got {wire_response:?}");
    };
    assert_eq!(
        repl_reply.output,
        genefold_vd::cli::query::format_results_plain(&results),
        "REPL query output must match the shared wire dispatch"
    );

    let ping = execute_repl_command(&db, "ping").await;
    assert_eq!(ping.output, "pong", "REPL ping must use shared dispatch");
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_full_command_queue_returns_server_busy_over_wire() {
    let tmp = tempdir("test_wire_server_busy").await;
    let (db, _matrix) = seed_fixture_db(tmp.path()).await;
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

    let mut queued = Vec::with_capacity(16);
    for _ in 0..16 {
        queued.push(
            handle
                .try_submit(DBCommand::Ping)
                .expect("the command queue has 16 available slots"),
        );
    }

    let (server_stream, client_stream) = tokio::io::duplex(1024);
    let (server_read, server_write) = tokio::io::split(server_stream);
    let (client_read, mut client_write) = tokio::io::split(client_stream);
    let mut client_reader = BufReader::new(client_read);
    let (stop_tx, _) = watch::channel(false);
    let connection_handle = handle.clone();
    let connection = tokio::spawn(async move {
        serve_connection(
            &connection_handle,
            BufReader::new(server_read),
            server_write,
            &stop_tx,
        )
        .await
    });

    client_write
        .write_all(b"{\"cmd\":\"ping\"}\n")
        .await
        .expect("late client request must be sent");
    let mut line = String::new();
    tokio::time::timeout(
        Duration::from_millis(100),
        client_reader.read_line(&mut line),
    )
    .await
    .expect("busy response must arrive without waiting for queue capacity")
    .expect("busy response must be readable");
    let busy: Value = serde_json::from_str(&line).expect("busy response must be JSON");
    assert_eq!(busy["ok"], json!(false));
    assert_eq!(busy["error"], json!("server busy"));
    assert_eq!(busy["v"], json!(1));

    client_write
        .shutdown()
        .await
        .expect("close the request stream");
    drop(client_write);
    assert!(
        !tokio::time::timeout(Duration::from_secs(1), connection)
            .await
            .expect("client closure must terminate the connection task")
            .expect("connection task must not panic")
            .expect("connection must close cleanly")
    );

    release.notify_one();
    assert!(matches!(slow.await.unwrap(), Ok(DBResponse::Ok)));
    for reply in queued {
        assert!(matches!(reply.await.unwrap(), DBResponse::Pong));
    }
    handle.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_batch_returns_responses_in_request_order() {
    let tmp = tempdir("test_server_batch").await;
    let (db, _matrix) = seed_fixture_db(tmp.path()).await;
    let (addr, server) = spawn_server(db).await;
    let mut conn = Conn::open(&addr).await;

    let batch = conn
        .rpc(json!({
            "cmd": "batch",
            "requests": [{"cmd": "ping"}, {"cmd": "metadata"}]
        }))
        .await;
    assert_eq!(batch["ok"], json!(true), "batch response: {batch}");
    assert_eq!(batch["data"].as_array().unwrap().len(), 2);
    assert_eq!(batch["data"][0]["data"], json!("pong"));
    assert_eq!(batch["data"][0]["capabilities"]["read_only"], json!(true));
    assert_eq!(batch["data"][1]["data"]["nrows"], json!(NROWS as u64));

    let invalid = conn
        .rpc(json!({
            "cmd": "batch",
            "requests": [{"cmd": "shutdown"}]
        }))
        .await;
    assert_eq!(invalid["ok"], json!(false));
    assert_eq!(
        invalid["error"],
        json!("batch cannot contain batch or shutdown requests")
    );

    let shutdown = conn.rpc(json!({"cmd": "shutdown"})).await;
    assert_eq!(shutdown["ok"], json!(true));
    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .expect("shutdown must stop the server")
        .expect("server task must not panic");
}

#[test]
fn test_server_config_defaults_to_thirty_second_request_timeout() {
    assert_eq!(
        ServerConfig::default().request_timeout,
        Duration::from_secs(30)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn test_wire_query_rejects_tau_outside_unit_interval() {
    // The wire shares the API boundary: an out-of-domain tau answers with
    // the typed error and the connection stays usable.
    let tmp = tempdir("test_wire_tau_domain").await;
    let (db, matrix) = seed_fixture_db(tmp.path()).await;
    let q = row_of(&matrix, 5);
    let (addr, server) = spawn_server(db).await;
    let mut conn = Conn::open(&addr).await;

    for tau in [1.5, -0.1] {
        let reply = conn
            .rpc(json!({"cmd": "query", "vector": q, "tau": tau}))
            .await;
        assert_eq!(
            reply["ok"],
            json!(false),
            "tau {tau} must be rejected: {reply}"
        );
        assert!(
            reply["error"]
                .as_str()
                .unwrap()
                .contains("tau must be finite and within [0, 1]"),
            "typed tau error must cross the wire: {reply}"
        );
    }

    let still_works = conn
        .rpc(json!({"cmd": "query", "vector": q, "tau": TAU}))
        .await;
    assert_eq!(still_works["data"]["results"][0]["index"], json!(5));

    let down = conn.rpc(json!({"cmd": "shutdown"})).await;
    assert_eq!(down["ok"], json!(true));
    tokio::time::timeout(std::time::Duration::from_secs(5), server)
        .await
        .expect("shutdown must stop the loop")
        .unwrap();
}

/// A writer whose every write fails: the client is already gone.
struct BrokenWriter;

impl tokio::io::AsyncWrite for BrokenWriter {
    fn poll_write(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        _: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Poll::Ready(Err(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "client gone",
        )))
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_reply_write_failure_still_signals_stop() {
    // Regression (#58 review): the accept loop's stop signal must be sent
    // BEFORE the shutdown reply write is attempted. The in-process loop
    // exits on the command either way; a listener that only learns of the
    // shutdown after a successful write accepts forever behind a dead
    // dispatch when the client has already hung up.
    let tmp = tempdir("test_wire_shutdown_broken_writer").await;
    let (db, _m) = seed_fixture_db(tmp.path()).await;
    let handle = ServerHandle::spawn(Arc::new(db));
    let (stop_tx, mut stop_rx) = watch::channel(false);

    let reader = BufReader::new(&b"{\"cmd\":\"shutdown\"}\n"[..]);
    let result = serve_connection(&handle, reader, BrokenWriter, &stop_tx).await;

    assert!(result.is_err(), "the write failure must propagate");
    tokio::time::timeout(Duration::from_secs(5), stop_rx.changed())
        .await
        .expect("the stop signal must fire despite the failed reply write")
        .expect("stop channel must stay open");
    assert!(*stop_rx.borrow(), "stop must be signalled");
    handle.join().await.expect("clean exit joins cleanly");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_shutdown_from_a_client_that_never_reads_ends_the_server() {
    // End to end: the client sends shutdown and closes the socket at
    // once, never reading the reply. The accept loop must terminate.
    let tmp = tempdir("test_wire_shutdown_no_read").await;
    let (db, _m) = seed_fixture_db(tmp.path()).await;
    let (addr, server) = spawn_server(db).await;

    let mut stream = TcpStream::connect(&addr).await.unwrap();
    stream.write_all(b"{\"cmd\":\"shutdown\"}\n").await.unwrap();
    stream.flush().await.unwrap();
    drop(stream);

    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .expect("the accept loop must end even when the shutdown reply is undeliverable")
        .expect("server task must not panic");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_oversize_request_line_is_rejected_and_connection_closed() {
    // A request line is one JSON object; the read is capped so a client
    // that never sends '\n' cannot grow the buffer without bound. The
    // server answers typed and closes the connection, then keeps serving.
    let tmp = tempdir("test_wire_oversize_line").await;
    let (db, _m) = seed_fixture_db(tmp.path()).await;
    let (addr, server) = spawn_server(db).await;
    let mut conn = Conn::open(&addr).await;

    let payload = vec![b'a'; MAX_LINE_BYTES as usize + 1];
    // The server can reject and close while these writes are still
    // landing; an early close then surfaces here as EPIPE/ECONNRESET on
    // some platforms — the connection-level contract is what matters.
    if conn.writer.write_all(&payload).await.is_ok() {
        conn.writer.flush().await.unwrap();
    }

    // The typed rejection arrives without any newline from the client.
    let mut reply = String::new();
    let read = tokio::time::timeout(Duration::from_secs(5), conn.reader.read_line(&mut reply))
        .await
        .expect("an oversize line must be answered, not waited out")
        .unwrap();
    assert!(read > 0, "the server must answer the oversize line");
    let reply: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["ok"], json!(false), "reply: {reply}");
    assert_eq!(
        reply["v"],
        json!(1),
        "oversize errors must be versioned: {reply}"
    );
    assert!(
        reply["error"].as_str().unwrap().contains("request line"),
        "the typed error must name the request line: {reply}"
    );

    // Then the server closes the connection. A close can surface as a
    // clean EOF (read == 0) or, on macOS with client payload still
    // unread in the socket buffer, as ECONNRESET — both are the close.
    let mut eof = String::new();
    let closed = match tokio::time::timeout(Duration::from_secs(5), conn.reader.read_line(&mut eof))
        .await
        .expect("the server must close the oversize connection")
    {
        Ok(0) => true,
        Ok(_) => panic!("the server must not answer a second line"),
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::BrokenPipe
            ) =>
        {
            true
        }
        Err(e) => panic!("unexpected read error waiting for the close: {e}"),
    };
    assert!(closed, "the connection must close after the cap error");

    // The server survives: a fresh connection is served.
    let mut second = Conn::open(&addr).await;
    let pong = second.rpc(json!({"cmd": "ping"})).await;
    assert_eq!(pong["data"], json!("pong"));
    let down = second.rpc(json!({"cmd": "shutdown"})).await;
    assert_eq!(down["ok"], json!(true));
    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .expect("shutdown must stop the loop")
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn test_concurrent_tcp_clients_pipelined_queries_then_shutdown() {
    // Several sockets in flight at once, each with pipelined queries:
    // every reply must land on its own socket with its own result.
    let tmp = tempdir("test_wire_concurrent_clients").await;
    let (db, matrix) = seed_fixture_db(tmp.path()).await;
    let (addr, server) = spawn_server(db).await;

    let queries: Vec<Vec<f64>> = (0..4).map(|i| row_of(&matrix, i)).collect();
    let mut conns = Vec::new();
    for _ in 0..queries.len() {
        conns.push(Conn::open(&addr).await);
    }

    // Pipeline: write every request first, then read the replies.
    for (conn, q) in conns.iter_mut().zip(&queries) {
        for _ in 0..3 {
            let mut line =
                serde_json::to_string(&json!({"cmd": "query", "vector": q, "tau": TAU})).unwrap();
            line.push('\n');
            conn.writer.write_all(line.as_bytes()).await.unwrap();
        }
        conn.writer.flush().await.unwrap();
    }
    for (i, conn) in conns.iter_mut().enumerate() {
        for _ in 0..3 {
            let mut reply = String::new();
            let read = conn.reader.read_line(&mut reply).await.unwrap();
            assert!(read > 0, "conn {i} must be answered");
            let reply: Value = serde_json::from_str(&reply).unwrap();
            assert_eq!(reply["ok"], json!(true), "conn {i} reply: {reply}");
            assert_eq!(
                reply["data"]["results"][0]["index"],
                json!(i),
                "conn {i} must get its own self-hit"
            );
        }
    }

    let mut control = Conn::open(&addr).await;
    let down = control.rpc(json!({"cmd": "shutdown"})).await;
    assert_eq!(down["ok"], json!(true));
    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .expect("shutdown must stop the loop")
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn test_client_disconnect_mid_request_keeps_server_serving() {
    // A client that sends a query and closes at once: the reply write may
    // fail; the server logs it and keeps serving other clients.
    let tmp = tempdir("test_wire_disconnect_mid_request").await;
    let (db, matrix) = seed_fixture_db(tmp.path()).await;
    let q = row_of(&matrix, 5);
    let (addr, server) = spawn_server(db).await;

    let mut brief = TcpStream::connect(&addr).await.unwrap();
    let mut line =
        serde_json::to_string(&json!({"cmd": "query", "vector": q, "tau": TAU})).unwrap();
    line.push('\n');
    brief.write_all(line.as_bytes()).await.unwrap();
    brief.flush().await.unwrap();
    drop(brief);

    let mut conn = Conn::open(&addr).await;
    let pong = conn.rpc(json!({"cmd": "ping"})).await;
    assert_eq!(pong["data"], json!("pong"));
    let down = conn.rpc(json!({"cmd": "shutdown"})).await;
    assert_eq!(down["ok"], json!(true));
    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .expect("shutdown must stop the loop")
        .unwrap();
}
