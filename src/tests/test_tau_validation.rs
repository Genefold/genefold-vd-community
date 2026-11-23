//! Tau is a convex blend weight: the API boundary accepts only finite
//! values in [0, 1]. Outside that interval the banded walk's score bound
//! is not an upper bound (the blend coefficients go negative), and the
//! scan's scores stop being similarities — both paths must answer with
//! the same typed error, at every surface (library, CLI, REPL, server).

use smartcore::linalg::basic::arrays::Array2;

use crate::persistence::StorageError;
use crate::tests::{set_up_with_cmd_build_vanilla, tmp_dir};

const REJECTED_TAUS: [f64; 5] = [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

fn is_tau_error(err: &StorageError) -> bool {
    matches!(err, StorageError::QueryError(msg) if msg.contains("tau must be finite and within [0, 1]"))
}

#[tokio::test(flavor = "multi_thread")]
async fn test_scan_query_rejects_tau_outside_unit_interval() {
    let tmp = tmp_dir("test_scan_rejects_tau");
    let (_lance, db, data) = set_up_with_cmd_build_vanilla("tau_scan", tmp.path()).await;
    let q: Vec<f64> = data.get_row(5).iterator(0).copied().collect();

    for tau in REJECTED_TAUS {
        let err = db
            .query_eigen_scored(q.clone(), tau)
            .await
            .expect_err("out-of-domain tau must be rejected");
        assert!(is_tau_error(&err), "tau {tau}: {err}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_banded_query_rejects_tau_outside_unit_interval() {
    let tmp = tmp_dir("test_banded_rejects_tau");
    let (_lance, db, data) = set_up_with_cmd_build_vanilla("tau_banded", tmp.path()).await;
    let q: Vec<f64> = data.get_row(5).iterator(0).copied().collect();

    for tau in REJECTED_TAUS {
        let err = db
            .query_eigen_scored_banded(q.clone(), tau)
            .await
            .expect_err("out-of-domain tau must be rejected (the bound is only an upper bound inside [0,1])");
        assert!(is_tau_error(&err), "tau {tau}: {err}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_tau_unit_interval_boundaries_stay_accepted() {
    let tmp = tmp_dir("test_tau_boundaries");
    let (_lance, db, data) = set_up_with_cmd_build_vanilla("tau_bounds", tmp.path()).await;
    let q: Vec<f64> = data.get_row(5).iterator(0).copied().collect();

    for tau in [0.0, 1.0] {
        let scan = db
            .query_eigen_scored(q.clone(), tau)
            .await
            .expect("tau 0 and 1 are valid convex endpoints");
        let banded = db
            .query_eigen_scored_banded(q.clone(), tau)
            .await
            .expect("banded accepts the same domain");
        assert_eq!(banded, scan, "tau {tau}: banded must match the scan");
    }
}
