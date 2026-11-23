pub mod dimensional;
pub mod visualisation;

use smartcore::linalg::basic::{arrays::Array, matrix::DenseMatrix};

#[derive(Debug, Default)]
pub struct MatrixDiagnosis {
    pub max_row_sum_error: f64,
    pub max_asymmetry: f64,
    pub is_symmetric: bool,
    pub edge_count: usize,
    pub row_sum_violations: Vec<(usize, f64)>,
    pub weak_diagonal_dominance: Vec<(usize, f64, f64)>,
}

/// Diagnostic function to verify Laplacian properties
pub fn diagnose_matrix(matrix: &DenseMatrix<f64>) -> MatrixDiagnosis {
    let mut diagnosis = MatrixDiagnosis::default();
    let (len_rows, len_cols) = matrix.shape();
    assert!(len_rows == len_cols, "Laplacians are square matrices");

    println!("=== MATRIX DIAGNOSIS ===");

    // Check 1: Row sums (should be ~0 for Laplacian)
    let mut max_row_sum: f64 = 0.0;
    for i in 0..len_rows {
        let row_sum: f64 = (0..len_rows).map(|j| matrix.get((i, j))).sum();
        max_row_sum = max_row_sum.max(row_sum.abs());
        if row_sum.abs() > 1e-10 {
            diagnosis.row_sum_violations.push((i, row_sum));
        }
    }
    diagnosis.max_row_sum_error = max_row_sum;
    println!("Max row sum error: {:.2e}", max_row_sum);

    // Check 2: Symmetry
    let mut max_asymmetry: f64 = 0.0;
    for i in 0..len_rows {
        for j in 0..len_rows {
            let asymmetry: f64 = (matrix.get((i, j)) - matrix.get((j, i))).abs();
            max_asymmetry = max_asymmetry.max(asymmetry);
        }
    }
    diagnosis.max_asymmetry = max_asymmetry;
    diagnosis.is_symmetric = max_asymmetry < 1e-10;
    println!("Max asymmetry: {:.2e}", max_asymmetry);

    // Check 3: Diagonal dominance (for stability)
    for i in 0..len_rows {
        let diagonal = *matrix.get((i, i));
        let off_diagonal_sum: f64 = (0..len_rows)
            .filter(|&j| j != i)
            .map(|j| matrix.get((i, j)).abs())
            .sum();

        if diagonal < off_diagonal_sum {
            diagnosis
                .weak_diagonal_dominance
                .push((i, diagonal, off_diagonal_sum));
        }
    }

    // Check 4: Connectivity (non-zero off-diagonals)
    let mut total_edges = 0;
    for i in 0..len_rows {
        for j in 0..len_rows {
            if i != j && matrix.get((i, j)).abs() > 1e-12 {
                total_edges += 1;
            }
        }
    }
    diagnosis.edge_count = total_edges / 2; // Undirected edges
    println!("Graph edges: {}", diagnosis.edge_count);

    println!("{}", diagnosis);
    diagnosis
}

use std::fmt;

impl fmt::Display for MatrixDiagnosis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== MATRIX DIAGNOSIS REPORT ===")?;

        // Overall health status
        let overall_health = if self.is_symmetric
            && self.max_row_sum_error < 1e-10
            && self.row_sum_violations.is_empty()
            && self.edge_count > 0
        {
            "✓ HEALTHY"
        } else {
            "⚠ ISSUES DETECTED"
        };

        writeln!(f, "Overall Status: {}", overall_health)?;
        writeln!(f)?;

        // Basic properties
        writeln!(f, "Basic Properties:")?;
        writeln!(
            f,
            "  • Symmetric: {} (max asymmetry: {:.2e})",
            if self.is_symmetric { "✓" } else { "✗" },
            self.max_asymmetry
        )?;

        writeln!(
            f,
            "  • Row sum error: {:.2e} {}",
            self.max_row_sum_error,
            if self.max_row_sum_error < 1e-10 {
                "✓"
            } else {
                "⚠"
            }
        )?;

        writeln!(
            f,
            "  • Graph connectivity: {} edges {}",
            self.edge_count,
            if self.edge_count > 0 {
                "✓"
            } else {
                "⚠ (disconnected)"
            }
        )?;

        // Row sum violations
        if !self.row_sum_violations.is_empty() {
            writeln!(f)?;
            writeln!(
                f,
                "Row Sum Violations ({} found):",
                self.row_sum_violations.len()
            )?;
            for (i, sum) in &self.row_sum_violations {
                writeln!(f, "  • Row {}: sum = {:.6e}", i, sum)?;
            }
        }

        // Diagonal dominance issues
        if !self.weak_diagonal_dominance.is_empty() {
            writeln!(f)?;
            writeln!(
                f,
                "Weak Diagonal Dominance ({} rows):",
                self.weak_diagonal_dominance.len()
            )?;
            for (i, diagonal, off_diag_sum) in &self.weak_diagonal_dominance {
                writeln!(
                    f,
                    "  • Row {}: diagonal = {:.6}, off-diagonal sum = {:.6}",
                    i, diagonal, off_diag_sum
                )?;
            }
        }

        // Recommendations
        writeln!(f)?;
        writeln!(f, "Recommendations:")?;

        if !self.is_symmetric {
            writeln!(f, "  • Fix matrix symmetry (Laplacian should be symmetric)")?;
        }

        if self.max_row_sum_error > 1e-10 {
            writeln!(f, "  • Fix row sums (Laplacian rows should sum to ~0)")?;
        }

        if self.edge_count == 0 {
            writeln!(f, "  • Increase connectivity (try larger eps or smaller k)")?;
        } else if self.edge_count < 10 {
            writeln!(f, "  • Consider increasing connectivity for stability")?;
        }

        if !self.weak_diagonal_dominance.is_empty() {
            writeln!(
                f,
                "  • Matrix may be poorly conditioned (weak diagonal dominance)"
            )?;
        }

        // Expected Rayleigh behavior
        writeln!(f)?;
        writeln!(f, "Expected Rayleigh Quotient Behavior:")?;
        if self.is_symmetric && self.max_row_sum_error < 1e-10 && self.edge_count > 0 {
            writeln!(f, "  • Constant vectors: should give quotient ≈ 0")?;
            writeln!(f, "  • All vectors: should give non-negative quotients")?;
        } else {
            writeln!(
                f,
                "  • ⚠ Matrix issues may cause negative Rayleigh quotients"
            )?;
            writeln!(
                f,
                "  • ⚠ Results may not follow standard Laplacian properties"
            )?;
        }

        Ok(())
    }
}

// Optional: Add a compact display variant
impl MatrixDiagnosis {
    /// Compact single-line diagnosis
    pub fn summary(&self) -> String {
        let issues = vec![
            if !self.is_symmetric {
                Some("asymmetric")
            } else {
                None
            },
            if self.max_row_sum_error > 1e-10 {
                Some("bad_row_sums")
            } else {
                None
            },
            if self.edge_count == 0 {
                Some("disconnected")
            } else {
                None
            },
            if !self.weak_diagonal_dominance.is_empty() {
                Some("weak_diagonal")
            } else {
                None
            },
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();

        if issues.is_empty() {
            format!("✓ Healthy matrix ({} edges)", self.edge_count)
        } else {
            format!(
                "⚠ Issues: {} ({} edges)",
                issues.join(", "),
                self.edge_count
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matrix_diagnosis_display() {
        let diagnosis = MatrixDiagnosis {
            max_row_sum_error: 1e-12,
            max_asymmetry: 5e-11,
            is_symmetric: true,
            edge_count: 8,
            row_sum_violations: vec![],
            weak_diagonal_dominance: vec![(2, 0.5, 0.8)],
        };

        println!("{}", diagnosis);
        println!("Summary: {}", diagnosis.summary());

        // Test problematic matrix
        let bad_diagnosis = MatrixDiagnosis {
            max_row_sum_error: 0.001,
            max_asymmetry: 0.1,
            is_symmetric: false,
            edge_count: 0,
            row_sum_violations: vec![(0, 0.001), (2, -0.0005)],
            weak_diagonal_dominance: vec![(1, 0.2, 0.9), (3, 0.1, 0.7)],
        };

        println!("\n{}", bad_diagnosis);
        println!("Summary: {}", bad_diagnosis.summary());
    }
}
