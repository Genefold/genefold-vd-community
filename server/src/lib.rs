//! Wire transport for the genefold-vd server (#57-A follow-up).
//!
//! Newline-delimited JSON over TCP. One request per line, one response
//! per line. Requests are tagged by `cmd`:
//!
//! ```text
//! {"cmd":"query","vector":[...],"tau":0.9}
//! {"cmd":"adjacency"} | {"cmd":"laplacian"} | {"cmd":"lambdas"}
//! {"cmd":"metadata"} | {"cmd":"ping"} | {"cmd":"shutdown"}
//! {"cmd":"batch","requests":[{"cmd":"ping"},{"cmd":"metadata"}]}
//! ```
//!
//! Responses are `{"ok":true,"data":...}` or `{"ok":false,"error":"..."}`.
//! `tau` is optional (CLI default 0.62) and must be finite and inside
//! `[0, 1]` — the shared query boundary rejects it typed otherwise.
//! CSR matrices travel as `{"shape":[r,c],"nnz":n,"indptr":[...],
//! "indices":[...],"data":[...],"order":"row"}`.
//!
//! Commands are answered by the main crate's in-process loop
//! ([`ServerHandle`] + [`genefold_vd::api::db::DBCommand`]), so wire and
//! in-process clients share one dispatch and cannot drift apart. The
//! cross-process artifact lock is POSIX-only upstream
//! (genegraph-storage `try_with_file_lock`), so mutating flows
//! (`append`/`remove`) are not served by this binary; it is
//! read/query/shutdown only.
//!
//! The transport trusts localhost clients: no authentication (any client
//! that can reach the port can send `shutdown`), no idle or rate limits.
//! Dispatch has a configurable timeout. The hard bound is
//! [`MAX_LINE_BYTES`] per request and response line. Large responses return
//! a typed error that directs clients to streaming.

use std::sync::Arc;
use std::time::Duration;

use genefold_vd::api::GeneFoldDB;
use genefold_vd::api::db::DBResponse;
use genefold_vd::cli::runner::{DEFAULT_REQUEST_TIMEOUT, ServerHandle, TrySubmitError};
use genefold_vd::persistence::LanceStorage;
use log::{debug, info};
use serde_json::{Value, json};
use sprs::CsMat;
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::net::TcpListener;
use tokio::sync::watch;

pub use genefold_vd::api::db::{WireRequest, parse_request};

/// CSR storage -> JSON. Row and column orderings share the same three
/// arrays; `order` labels which one the client decodes.
fn csr_json(matrix: &CsMat<f64>) -> Value {
    let (rows, cols) = matrix.shape();
    json!({
        "shape": [rows, cols],
        "nnz": matrix.nnz(),
        "order": if matrix.is_csr() { "row" } else { "column" },
        "indptr": matrix.indptr().raw_storage().to_vec(),
        "indices": matrix.indices().to_vec(),
        "data": matrix.data().to_vec(),
    })
}

/// The single DBResponse -> wire mapping. Both transports (socket and
/// in-process handle) see exactly this shape after `decode_response`.
pub fn encode_response(response: DBResponse) -> Value {
    versioned(match response {
        DBResponse::Ok => json!({"ok": true, "data": "ok"}),
        DBResponse::Pong => json!({
            "ok": true,
            "data": "pong",
            "capabilities": {"read_only": true}
        }),
        DBResponse::Batch(responses) => json!({
            "ok": true,
            "data": responses.into_iter().map(encode_response).collect::<Vec<_>>(),
        }),
        DBResponse::Adjacency(matrix) | DBResponse::Laplacian(matrix) => {
            json!({"ok": true, "data": csr_json(&matrix)})
        }
        DBResponse::Lambdas(values) => json!({
            "ok": true,
            "data": {"count": values.len(), "values": values},
        }),
        DBResponse::Metadata(metadata) => match serde_json::to_value(&*metadata) {
            Ok(value) => json!({"ok": true, "data": value}),
            Err(e) => json!({"ok": false, "error": format!("metadata encode failed: {e}")}),
        },
        DBResponse::QueryResults(results) => json!({
            "ok": true,
            "data": {
                "results": results
                    .iter()
                    .map(|(index, score)| json!({"index": index, "score": score}))
                    .collect::<Vec<_>>(),
            },
        }),
        DBResponse::Error(message) => json!({"ok": false, "error": message}),
    })
}

fn versioned(mut value: Value) -> Value {
    if let Some(object) = value.as_object_mut() {
        object.insert("v".to_string(), json!(1));
    }
    value
}

/// Maximum request or response line size. Oversized responses are rejected.
pub const MAX_LINE_BYTES: u64 = 1 << 20;

/// Server limits that apply to each dispatched command.
#[derive(Clone, Copy, Debug)]
pub struct ServerConfig {
    /// Maximum time to dispatch one command. Defaults to 30 seconds.
    pub request_timeout: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
        }
    }
}

/// Serve `listener` until a client sends `{"cmd":"shutdown"}`. Returns
/// after the in-process event loop joined.
pub async fn run_server(
    db: Arc<GeneFoldDB<LanceStorage>>,
    listener: TcpListener,
) -> std::io::Result<()> {
    run_server_with_config(db, listener, ServerConfig::default()).await
}

/// Serve with explicit request limits.
pub async fn run_server_with_config(
    db: Arc<GeneFoldDB<LanceStorage>>,
    listener: TcpListener,
    config: ServerConfig,
) -> std::io::Result<()> {
    let addr = listener.local_addr()?;
    info!("genefold-vd-server listening on {addr}");

    // Per-request reply routing lives in the shared ServerHandle (oneshot
    // envelopes), so concurrent connections cannot cross replies.
    let handle = Arc::new(ServerHandle::spawn_with_timeout(db, config.request_timeout));
    let (stop_tx, mut stop_rx) = watch::channel(false);

    loop {
        let connection = tokio::select! {
            accepted = listener.accept() => accepted?.0,
            changed = stop_rx.changed() => {
                if changed.is_err() || *stop_rx.borrow() {
                    break;
                }
                continue;
            }
            // A dead event loop (panic) must end the listener too:
            // accepting connections whose every submit fails is worse
            // than stopping (#58 review).
            _ = handle.exited() => break,
        };
        let _ = connection.set_nodelay(true);
        let handle = handle.clone();
        let stop_tx = stop_tx.clone();
        tokio::spawn(async move {
            let (read_half, write_half) = connection.into_split();
            match serve_connection(&handle, BufReader::new(read_half), write_half, &stop_tx).await {
                Ok(true) => debug!("connection requested shutdown"),
                Ok(false) => {}
                Err(e) => debug!("connection closed with io error: {e}"),
            }
        });
    }

    if let Err(e) = handle.join().await {
        log::error!("genefold-vd-server event loop ended abnormally: {e}");
    }
    info!("genefold-vd-server stopped");
    Ok(())
}

/// One connection: line in (capped at [`MAX_LINE_BYTES`]), line out.
/// Returns `true` when the client asked for shutdown; the stop signal is
/// sent before the reply write, so an undeliverable reply can never
/// strand the accept loop. Generic over the stream halves so tests can
/// inject a failing writer.
pub async fn serve_connection<R, W>(
    handle: &ServerHandle,
    mut reader: R,
    mut write_half: W,
    stop_tx: &watch::Sender<bool>,
) -> std::io::Result<bool>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut line = String::new();

    loop {
        line.clear();
        // Capped read: a client that never sends '\n' must not grow the
        // buffer without bound (#58 review). A line of exactly the cap
        // still parses when its last byte is the newline; a short final
        // line at EOF is served as before.
        let read = (&mut reader)
            .take(MAX_LINE_BYTES)
            .read_line(&mut line)
            .await?;
        if read == 0 {
            return Ok(false); // client disconnected
        }
        if read as u64 == MAX_LINE_BYTES && !line.ends_with('\n') {
            let reply = json!({
                "ok": false,
                "error": format!("request line exceeds {MAX_LINE_BYTES} bytes"),
            });
            write_line(&mut write_half, &reply).await?;
            return Ok(false);
        }
        let request = line.trim();
        if request.is_empty() {
            continue;
        }

        let reply = match parse_request(request) {
            Err(e) => json!({"ok": false, "error": e}),
            Ok(parsed) => {
                let wants_shutdown = matches!(parsed, WireRequest::Shutdown);
                let Some(command) = parsed.to_command() else {
                    let reply = json!({
                        "ok": false,
                        "error": "batch cannot contain batch or shutdown requests",
                    });
                    write_line(&mut write_half, &reply).await?;
                    continue;
                };
                let response = match handle.try_submit(command) {
                    Ok(reply) => reply.await.unwrap_or_else(|_| {
                        DBResponse::Error("server dropped the response".into())
                    }),
                    Err(TrySubmitError::Busy) => DBResponse::Error("server busy".into()),
                    Err(TrySubmitError::Closed) => {
                        DBResponse::Error("server event loop terminated".into())
                    }
                };
                if wants_shutdown {
                    // Signal the accept loop BEFORE the reply write: a
                    // client that already hung up must not leave the
                    // listener running behind an exited dispatch loop
                    // (#58 review).
                    let _ = stop_tx.send(true);
                    write_line(&mut write_half, &encode_response(response)).await?;
                    return Ok(true);
                }
                write_line(&mut write_half, &encode_response(response)).await?;
                continue;
            }
        };
        write_line(&mut write_half, &reply).await?;
    }
}

struct LimitedBuffer {
    bytes: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl std::io::Write for LimitedBuffer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self.bytes.len().saturating_add(bytes.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::other("response exceeds line limit"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn encode_response_line(value: &Value) -> std::io::Result<Vec<u8>> {
    let value = versioned(value.clone());
    let mut buffer = LimitedBuffer {
        bytes: Vec::new(),
        limit: MAX_LINE_BYTES as usize - 1,
        exceeded: false,
    };
    if let Err(error) = serde_json::to_writer(&mut buffer, &value) {
        if !buffer.exceeded {
            return Err(std::io::Error::other(error));
        }
        buffer.bytes = versioned(json!({
            "ok": false,
            "error": "response too large; use streaming"
        }))
        .to_string()
        .into_bytes();
    }
    buffer.bytes.push(b'\n');
    Ok(buffer.bytes)
}

async fn write_line<W: AsyncWrite + Unpin>(writer: &mut W, value: &Value) -> std::io::Result<()> {
    let payload = encode_response_line(value)?;
    writer.write_all(&payload).await?;
    writer.flush().await
}

#[cfg(test)]
mod tests {
    use super::{MAX_LINE_BYTES, encode_response, encode_response_line};
    use genefold_vd::api::db::DBResponse;
    use serde_json::Value;
    use sprs::CsMat;

    #[test]
    fn oversized_matrix_response_returns_typed_error_line() {
        let nnz = 100_000;
        let matrix = CsMat::new((1, nnz), vec![0, nnz], (0..nnz).collect(), vec![1.25; nnz]);
        let value = encode_response(DBResponse::Adjacency(matrix));
        let line = encode_response_line(&value).expect("response encoding must succeed");

        assert!(line.len() <= MAX_LINE_BYTES as usize);
        let response: Value = serde_json::from_slice(&line[..line.len() - 1])
            .expect("the response line must be valid JSON");
        assert_eq!(response["ok"], false);
        assert_eq!(response["error"], "response too large; use streaming");
        assert_eq!(response["v"], 1);
    }
}
