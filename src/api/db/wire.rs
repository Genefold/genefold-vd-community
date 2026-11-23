use serde::Deserialize;

use crate::api::db::DBCommand;
use crate::cli::query::DEFAULT_TAU;

/// One database request shared by the wire and interactive transports.
#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "lowercase")]
pub enum WireRequest {
    Query { vector: Vec<f64>, tau: Option<f64> },
    Batch { requests: Vec<WireRequest> },
    Adjacency,
    Laplacian,
    Lambdas,
    Metadata,
    Ping,
    Shutdown,
}

impl WireRequest {
    /// Map each parsed request to the shared database command.
    pub fn to_command(&self) -> Option<DBCommand> {
        match self {
            Self::Query { vector, tau } => {
                Some(DBCommand::Query(vector.clone(), tau.unwrap_or(DEFAULT_TAU)))
            }
            Self::Batch { requests } => requests
                .iter()
                .map(|request| match request {
                    Self::Batch { .. } | Self::Shutdown => None,
                    _ => request.to_command(),
                })
                .collect::<Option<Vec<_>>>()
                .map(DBCommand::Batch),
            Self::Adjacency => Some(DBCommand::LoadAdjacency),
            Self::Laplacian => Some(DBCommand::LoadLaplacian),
            Self::Lambdas => Some(DBCommand::LoadLambdas),
            Self::Metadata => Some(DBCommand::GetMetadata),
            Self::Ping => Some(DBCommand::Ping),
            Self::Shutdown => Some(DBCommand::Shutdown),
        }
    }
}

/// Parse one JSON request line. Errors are client-facing and typed.
pub fn parse_request(line: &str) -> Result<WireRequest, String> {
    serde_json::from_str(line).map_err(|error| format!("invalid request: {error}"))
}
