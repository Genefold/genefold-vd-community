mod wire;

pub use wire::{WireRequest, parse_request};

// Define command/response types for the database
#[derive(Debug, Clone)]
pub enum DBCommand {
    LoadAdjacency,
    LoadLaplacian,
    LoadLambdas,
    GetMetadata,
    /// Scored top-k query: (query vector, tau blend weight — see
    /// `crate::cli::query::DEFAULT_TAU` for the CLI default).
    Query(Vec<f64>, f64),
    Batch(Vec<DBCommand>),
    /// Liveness probe (#57): answered by the shared dispatch so wire and
    /// in-process clients validate against one code path.
    Ping,
    Shutdown,
    /// Test-only fault injection: the dispatch panics, so the handle's
    /// liveness/join behaviour under a dying loop is exercisable. Compiled
    /// out of every non-test build (the wire crate never sees it).
    #[cfg(test)]
    Panic,
    /// Test-only delayed dispatch for timeout and queue-progress coverage.
    #[cfg(test)]
    Slow(std::time::Duration, std::sync::Arc<tokio::sync::Notify>),
    /// Test-only dispatch gate for bounded-queue backpressure coverage.
    #[cfg(any(test, feature = "test-hooks"))]
    SlowUntil(
        std::sync::Arc<tokio::sync::Notify>,
        std::sync::Arc<tokio::sync::Notify>,
    ),
}

#[derive(Debug, Clone)]
pub enum DBResponse {
    Ok,
    Pong,
    Batch(Vec<DBResponse>),
    Adjacency(sprs::CsMat<f64>),
    Laplacian(sprs::CsMat<f64>),
    Lambdas(Vec<f64>),
    Metadata(Box<crate::persistence::ArrowSpaceMetadata>),
    QueryResults(Vec<(usize, f64)>),
    Error(String),
}
