use sprs::CsMat;

use crate::persistence::{StorageBackend, StorageError};

pub(crate) trait Database<B: StorageBackend> {
    /// Load the adjacency matrix from storage
    async fn adjacency(&self) -> Result<CsMat<f64>, StorageError>;
    /// Load the Laplacian matrix from storage
    async fn laplacian(&self) -> Result<CsMat<f64>, StorageError>;
    /// Load the lambdas vector (taumode) from storage
    async fn lambdas(&self) -> Result<Vec<f64>, StorageError>;
}
