use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::core::ArrowSpace;
use smartcore::linalg::basic::matrix::DenseMatrix;

use crate::persistence::lance::LanceStorage;

struct Adapter {
    arrowspace: ArrowSpace,
    storage: LanceStorage,
}

pub trait Adoption {
    fn new_from_vec(items: Vec<Vec<f64>>, builder: ArrowSpaceBuilder) -> Self;
    fn new_from_matrix(items: DenseMatrix<f64>, builder: ArrowSpaceBuilder) -> Self;
}

impl Adoption for Adapter {
    fn new_from_vec(items: Vec<Vec<f64>>, builder: ArrowSpaceBuilder) -> Self {}
    fn new_from_matrix(items: DenseMatrix<f64>, builder: ArrowSpaceBuilder) -> Self {}
}
