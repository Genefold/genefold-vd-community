use std::sync::Arc;
use std::time::{Duration, Instant};

use log::{debug, error, info};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;

use crate::api::GeneFoldDB;
use crate::api::db::{DBCommand, DBResponse, WireRequest};
use crate::api::traits::Database;
use crate::cli::RunArgs;
use crate::cli::dispatch::AppError;
use crate::cli::query::format_results_plain;
use crate::cli::verify::open_db;
use crate::persistence::{LanceStorage, StorageError};

pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const COMMAND_QUEUE_CAPACITY: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrySubmitError {
    Busy,
    Closed,
}

pub async fn cmd_run(args: RunArgs) -> Result<Arc<GeneFoldDB<LanceStorage>>, AppError> {
    let start_time = Instant::now();

    info!("═══════════════════════════════════════════════════════");
    info!("  GeneFold Database Server");
    info!("═══════════════════════════════════════════════════════");
    info!("Mode: {:?}", args.mode);
    info!("Repository: {}", args.repo_dir);
    info!("───────────────────────────────────────────────────────");

    // Typed open (#35-5): missing DB -> rc 3, partial/corrupt -> rc 4.
    let db = open_db(&args.repo_dir, args.dataset.as_deref()).await?;

    let repository = &db.repository;
    info!("   Dataset: {}", repository.name_id);
    info!("   Dimensions: {} x {}", repository.nrows, repository.ncols);
    info!("   Files: {}", repository.files.len());

    // Create database instance
    let server = Arc::new(db);

    info!("✓  Database loaded");
    info!("═══════════════════════════════════════════════════════");

    // Enter event loop based on mode
    match args.mode.as_str() {
        "server" => {
            info!("Starting server event loop (in-process handle, #57-A)");
            let handle = ServerHandle::spawn(server.clone());
            info!("Server ready - press Ctrl+C to shutdown");
            tokio::select! {
                result = handle.join() => {
                    // A panicked loop ends `run` typed, not silently.
                    result.map_err(AppError::Run)?;
                }
                _ = tokio::signal::ctrl_c() => {
                    info!("Shutdown signal received");
                    // Cancelling the join future above is safe: the serve
                    // task belongs to the supervisor, never to join (#58).
                    handle.shutdown().await;
                }
            }
        }
        "interactive" => run_interactive_loop(&server, args)
            .await
            .map_err(AppError::Run)?,
        _ => {
            return Err(AppError::Run(crate::persistence::StorageError::Invalid(
                format!(
                    "Unknown mode: {}. Expected 'server' or 'interactive'",
                    args.mode
                ),
            )));
        }
    }

    let total_duration = start_time.elapsed();
    info!("═══════════════════════════════════════════════════════");
    info!(
        "✓  Shutdown complete ({:.2}s)",
        total_duration.as_secs_f64()
    );
    info!("═══════════════════════════════════════════════════════");

    Ok(server)
}

/// In-process client for the server event loop (#57-A). Each submitted
/// command carries a private reply channel, so every caller receives its
/// own response even with concurrent submitters (a shared response queue
/// can hand one caller another's reply). The loop lives as long as a
/// handle sender exists — the earlier stub dropped its sender at
/// creation, so the loop exited before serving anything. External clients
/// connect through the `genefold-vd-server` binary (server subpackage),
/// which rides this same handle.
pub struct ServerHandle {
    tx: mpsc::Sender<Envelope>,
    /// Supervisor task: the only consumer of the serve `JoinHandle`, so a
    /// cancelled `join` future can never detach the serve task. Std
    /// mutex: taken briefly, never held across an await.
    supervisor: std::sync::Mutex<Option<JoinHandle<()>>>,
    /// Exit state published by the supervisor. Liveness and `join` derive
    /// from the task itself, never from a flag set on the happy path: a
    /// serve panic is published (and logged) exactly like a clean exit
    /// (#58 review).
    exit_rx: watch::Receiver<ExitState>,
}

/// How the event loop ended; published by the supervisor when the serve
/// task terminates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExitState {
    Running,
    Clean,
    Panicked,
}

/// One command with the reply channel it must be answered on.
struct Envelope {
    command: DBCommand,
    reply: oneshot::Sender<DBResponse>,
}

impl ServerHandle {
    /// Spawn the event loop as a task and return its client handle.
    pub fn spawn(db: Arc<GeneFoldDB<LanceStorage>>) -> Self {
        Self::spawn_with_timeout(db, DEFAULT_REQUEST_TIMEOUT)
    }

    /// Spawn the event loop with a timeout for each command dispatch.
    pub fn spawn_with_timeout(
        db: Arc<GeneFoldDB<LanceStorage>>,
        request_timeout: Duration,
    ) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<Envelope>(COMMAND_QUEUE_CAPACITY);
        let (exit_tx, exit_rx) = watch::channel(ExitState::Running);

        let serve_task = tokio::spawn(serve(db, cmd_rx, request_timeout));
        let supervisor = tokio::spawn(async move {
            let state = match serve_task.await {
                Ok(()) => ExitState::Clean,
                Err(join_error) => {
                    error!("server event loop terminated by panic: {join_error}");
                    ExitState::Panicked
                }
            };
            let _ = exit_tx.send(state);
        });

        Self {
            tx: cmd_tx,
            supervisor: std::sync::Mutex::new(Some(supervisor)),
            exit_rx,
        }
    }

    /// Submit one command and await its own response.
    pub async fn submit(&self, cmd: DBCommand) -> Result<DBResponse, StorageError> {
        let reply_rx = self.enqueue(cmd).await?;
        reply_rx
            .await
            .map_err(|_| StorageError::Invalid("server dropped the response".into()))
    }

    /// Enqueue without waiting for capacity when the command queue is full.
    pub fn try_submit(
        &self,
        cmd: DBCommand,
    ) -> Result<oneshot::Receiver<DBResponse>, TrySubmitError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        match self.tx.try_send(Envelope {
            command: cmd,
            reply: reply_tx,
        }) {
            Ok(()) => Ok(reply_rx),
            Err(mpsc::error::TrySendError::Full(_)) => Err(TrySubmitError::Busy),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(TrySubmitError::Closed),
        }
    }

    async fn enqueue(&self, cmd: DBCommand) -> Result<oneshot::Receiver<DBResponse>, StorageError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Envelope {
                command: cmd,
                reply: reply_tx,
            })
            .await
            .map_err(|_| StorageError::Invalid("server event loop terminated".into()))?;
        Ok(reply_rx)
    }

    #[cfg(test)]
    pub(crate) async fn enqueue_for_test(
        &self,
        cmd: DBCommand,
    ) -> Result<oneshot::Receiver<DBResponse>, StorageError> {
        self.enqueue(cmd).await
    }

    /// True while the event loop task is running.
    pub fn is_alive(&self) -> bool {
        *self.exit_rx.borrow() == ExitState::Running
    }

    /// Ask the loop to stop and wait until it exits.
    pub async fn shutdown(&self) {
        let _ = self.submit(DBCommand::Shutdown).await;
        // A panic is already error-logged by the supervisor; shutdown
        // only waits for the loop to be gone.
        let _ = self.join().await;
    }

    /// Wait until the event loop has exited. Every concurrent caller
    /// waits for the same exit: the first awaits the supervisor task,
    /// the rest wait on the published exit state — so cancelling a
    /// `join` future never detaches the serve task (#58 review).
    /// Returns `Err` when the loop died by panic.
    pub async fn join(&self) -> Result<(), StorageError> {
        let supervisor = self
            .supervisor
            .lock()
            .expect("supervisor mutex poisoned")
            .take();
        if let Some(supervisor) = supervisor {
            // The supervisor cannot panic: it only awaits the serve task
            // and publishes the exit state.
            let _ = supervisor.await;
            return self.exit_result();
        }
        // A concurrent join holds (or held) the supervisor: wait for the
        // published terminal state instead of consuming the task handle.
        let mut rx = self.exit_rx.clone();
        while *rx.borrow() == ExitState::Running {
            if rx.changed().await.is_err() {
                return Err(StorageError::Invalid(
                    "server exit signal lost before the loop reported".into(),
                ));
            }
        }
        self.exit_result()
    }

    fn exit_result(&self) -> Result<(), StorageError> {
        match *self.exit_rx.borrow() {
            ExitState::Clean | ExitState::Running => Ok(()),
            ExitState::Panicked => Err(StorageError::Invalid("server event loop panicked".into())),
        }
    }

    /// Resolves once the event loop has ended (cleanly or by panic); the
    /// TCP front end watches this so a dead dispatch always ends the
    /// listener too.
    pub async fn exited(&self) {
        let mut rx = self.exit_rx.clone();
        while *rx.borrow() == ExitState::Running {
            if rx.changed().await.is_err() {
                return;
            }
        }
    }

    /// Test-only: submit a command and drop the reply receiver at once,
    /// simulating a client that hangs up mid-request.
    #[cfg(test)]
    pub(crate) async fn submit_and_hang_up(&self, cmd: DBCommand) {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Envelope {
                command: cmd,
                reply: reply_tx,
            })
            .await
            .expect("loop must accept the envelope");
        drop(reply_rx);
    }
}

async fn serve(
    db: Arc<GeneFoldDB<LanceStorage>>,
    mut rx: mpsc::Receiver<Envelope>,
    request_timeout: Duration,
) {
    while let Some(Envelope { command, reply }) = rx.recv().await {
        let start = Instant::now();
        debug!("Received command: {:?}", command);

        let wants_shutdown = matches!(command, DBCommand::Shutdown);
        let response = if wants_shutdown {
            info!("Received shutdown command");
            DBResponse::Ok
        } else {
            let response =
                match tokio::time::timeout(request_timeout, dispatch_command(&db, command)).await {
                    Ok(response) => response,
                    Err(_) => DBResponse::Error("request timed out".into()),
                };
            debug!("Command processed in {:.3}s", start.elapsed().as_secs_f64());
            response
        };

        // A dropped reply only means that one client hung up; the loop
        // keeps serving the rest and exits when every sender is gone
        // (rx.recv() -> None) or after Shutdown.
        if reply.send(response).is_err() {
            debug!("client hung up before the reply");
        }
        if wants_shutdown {
            break;
        }
    }
    info!("Server event loop terminated");
}

async fn dispatch_command(db: &Arc<GeneFoldDB<LanceStorage>>, cmd: DBCommand) -> DBResponse {
    match cmd {
        DBCommand::Batch(commands) => {
            let mut responses = Vec::with_capacity(commands.len());
            for command in commands {
                responses.push(dispatch_non_batch_command(db, command).await);
            }
            DBResponse::Batch(responses)
        }
        command => dispatch_non_batch_command(db, command).await,
    }
}

async fn dispatch_non_batch_command(
    db: &Arc<GeneFoldDB<LanceStorage>>,
    cmd: DBCommand,
) -> DBResponse {
    match cmd {
        DBCommand::LoadAdjacency => match db.adjacency().await {
            Ok(adj) => DBResponse::Adjacency(adj),
            Err(e) => DBResponse::Error(e.to_string()),
        },
        DBCommand::LoadLaplacian => match db.laplacian().await {
            Ok(lap) => DBResponse::Laplacian(lap),
            Err(e) => DBResponse::Error(e.to_string()),
        },
        DBCommand::LoadLambdas => match db.lambdas().await {
            Ok(lambdas) => DBResponse::Lambdas(lambdas),
            Err(e) => DBResponse::Error(e.to_string()),
        },
        DBCommand::GetMetadata => DBResponse::Metadata(Box::new(db.repository.clone())),
        DBCommand::Query(q, tau) => match db.query_eigen_scored(q, tau).await {
            Ok(results) => DBResponse::QueryResults(results),
            Err(e) => DBResponse::Error(e.to_string()),
        },
        DBCommand::Batch(_) => DBResponse::Error("nested batch requests are not supported".into()),
        DBCommand::Ping => DBResponse::Pong,
        DBCommand::Shutdown => DBResponse::Ok,
        #[cfg(test)]
        DBCommand::Panic => panic!("injected test panic: dispatch_command"),
        #[cfg(test)]
        DBCommand::Slow(duration, started) => {
            started.notify_one();
            tokio::time::sleep(duration).await;
            DBResponse::Ok
        }
        #[cfg(any(test, feature = "test-hooks"))]
        DBCommand::SlowUntil(started, release) => {
            started.notify_one();
            release.notified().await;
            DBResponse::Ok
        }
    }
}

/// Reply from one REPL command line: text to print and whether the loop
/// should exit.
pub struct ReplReply {
    pub output: String,
    pub exit: bool,
}

fn say(output: impl Into<String>) -> ReplReply {
    ReplReply {
        output: output.into(),
        exit: false,
    }
}

/// One REPL line -> reply. Pure dispatch (no stdin/print I/O) so the
/// commands are testable; the loop owns the terminal.
pub async fn execute_repl_command(db: &Arc<GeneFoldDB<LanceStorage>>, input: &str) -> ReplReply {
    let input = input.trim();
    let (command, rest) = match input.split_once(char::is_whitespace) {
        Some((command, rest)) => (command, rest.trim()),
        None => (input, ""),
    };

    let request = match command {
        "help" => return say(repl_help()),
        "info" => {
            return say(format!(
                "Database: {}\nDimensions: {} x {}\nPipeline: {:?}\nFiles: {}",
                db.repository.name_id,
                db.repository.nrows,
                db.repository.ncols,
                db.pipeline,
                db.repository.files.len()
            ));
        }
        "query" => match parse_repl_query(rest) {
            Ok(request) => request,
            Err(error) => return say(error),
        },
        "adjacency" => WireRequest::Adjacency,
        "laplacian" => WireRequest::Laplacian,
        "lambdas" => WireRequest::Lambdas,
        "metadata" => WireRequest::Metadata,
        "ping" => WireRequest::Ping,
        "files" => {
            let mut out = String::from("Files in database:");
            for (name, info) in &db.repository.files {
                out.push_str(&format!(
                    "\n  {} ({}) - {} x {}",
                    name, info.filetype, info.rows, info.cols
                ));
            }
            return say(out);
        }
        "stats" => {
            let total_size: u64 = db
                .repository
                .files
                .values()
                .filter_map(|f| f.size_bytes)
                .sum();
            return say(format!(
                "Database Statistics:\n  Items: {}\n  Features: {}\n  Total size: {} MB",
                db.repository.nrows,
                db.repository.ncols,
                total_size / 1_048_576
            ));
        }
        "exit" | "quit" => {
            return ReplReply {
                output: String::new(),
                exit: true,
            };
        }
        "" => return say(String::new()),
        _ => {
            return say(format!(
                "Unknown command: '{input}'. Type 'help' for available commands."
            ));
        }
    };

    let command = request
        .to_command()
        .expect("every REPL database request maps to a command");
    format_repl_response(dispatch_command(db, command).await)
}

fn repl_help() -> String {
    [
        "Available commands:",
        "  info                        - Show database metadata",
        "  adjacency                   - Load adjacency matrix",
        "  laplacian                   - Load Laplacian matrix",
        "  lambdas                     - Load eigenvalues",
        "  ping                        - Check server status",
        "  files                       - List all files in database",
        "  stats                       - Show database statistics",
        "  query <json-array> [tau]    - Scored top-k search (tau default 0.62)",
        "  exit                        - Exit interactive mode",
    ]
    .join("\n")
}

/// Parse REPL query arguments into the shared wire request type.
fn parse_repl_query(rest: &str) -> Result<WireRequest, String> {
    if rest.is_empty() {
        return Err("Error: usage: query <json-array> [tau]".into());
    }
    let (json_part, tau_part) = match rest.rfind(']') {
        Some(end) => (&rest[..=end], rest[end + 1..].trim()),
        None => (rest, ""),
    };
    let tau = match tau_part.parse::<f64>() {
        Ok(tau) if !tau_part.is_empty() => Some(tau),
        Err(_) if !tau_part.is_empty() => {
            return Err(format!("Error: invalid tau '{tau_part}'"));
        }
        _ => None,
    };
    let q: Vec<f64> = match serde_json::from_str(json_part) {
        Ok(q) => q,
        Err(e) => return Err(format!("Error: invalid query vector: {e}")),
    };
    Ok(WireRequest::Query { vector: q, tau })
}

fn format_repl_response(response: DBResponse) -> ReplReply {
    match response {
        DBResponse::Adjacency(matrix) => say(format!(
            "Adjacency matrix: {} x {}, nnz = {}",
            matrix.rows(),
            matrix.cols(),
            matrix.nnz()
        )),
        DBResponse::Laplacian(matrix) => say(format!(
            "Laplacian matrix: {} x {}, nnz = {}",
            matrix.rows(),
            matrix.cols(),
            matrix.nnz()
        )),
        DBResponse::Lambdas(lambdas) => {
            let mut out = format!("Loaded {} eigenvalues", lambdas.len());
            if lambdas.len() <= 10 {
                out.push_str(&format!("\nValues: {lambdas:?}"));
            } else {
                out.push_str(&format!("\nFirst 10: {:?}", &lambdas[..10]));
            }
            say(out)
        }
        DBResponse::QueryResults(results) if results.is_empty() => say("No results."),
        DBResponse::QueryResults(results) => say(format_results_plain(&results)),
        DBResponse::Batch(responses) => say(format!("Completed {} commands", responses.len())),
        DBResponse::Pong => say("pong"),
        DBResponse::Metadata(metadata) => match serde_json::to_string(&*metadata) {
            Ok(metadata) => say(metadata),
            Err(error) => say(format!("Error: metadata encode failed: {error}")),
        },
        DBResponse::Ok => say("ok"),
        DBResponse::Error(message) => say(format!("Error: {message}")),
    }
}

/// Interactive mode: REPL for database commands
async fn run_interactive_loop(
    db: &Arc<GeneFoldDB<LanceStorage>>,
    _args: RunArgs,
) -> Result<(), StorageError> {
    use std::io::{self, IsTerminal, Write};

    info!("Starting interactive mode");
    info!("Type 'help' for available commands, 'exit' to quit");

    loop {
        print!("genefold> ");
        io::stdout().flush().unwrap();

        let mut input = String::new();
        if io::stdin().read_line(&mut input).unwrap() == 0 {
            break; // EOF on stdin
        }
        if !io::stdin().is_terminal() {
            // Piped input carries no echoed newline: start replies on
            // their own line so output blocks match the CLI byte-for-byte.
            println!();
        }

        let start = Instant::now();
        let reply = execute_repl_command(db, input.trim()).await;
        if reply.exit {
            info!("Exiting...");
            break;
        }
        if !reply.output.is_empty() {
            println!("{}", reply.output.trim_end());
            io::stdout().flush().unwrap();
        }

        let duration = start.elapsed();
        if duration.as_millis() > 10 {
            info!("(completed in {:.3}s)", duration.as_secs_f64());
        }
    }

    Ok(())
}
