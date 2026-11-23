use smartcore::linalg::basic::arrays::Array;
use smartcore::linalg::basic::matrix::DenseMatrix;
use sprs::CsMat;
use std::fmt::Write;

pub fn dense_to_sparse(dense: &DenseMatrix<f64>) -> CsMat<f64> {
    let (rows, cols) = dense.shape();
    let mut triplets = sprs::TriMat::new((rows, cols));

    for i in 0..rows {
        for j in 0..cols {
            let value = *dense.get((i, j));
            if value.abs() > 1e-12 {
                triplets.add_triplet(i, j, value);
            }
        }
    }

    triplets.to_csr()
}

/// Pretty print a sparse CsMat as ASCII art for visual inspection
/// Optimized for sparse matrices - only shows non-zero entries in detail
pub fn pretty_print_ascii(matrix: &CsMat<f64>, title: Option<&str>) -> String {
    let (rows, cols) = matrix.shape();
    let mut output = String::new();

    if rows == 0 || cols == 0 {
        return format!("Empty Matrix ({}×{})", rows, cols);
    }

    if let Some(title) = title {
        writeln!(
            output,
            "┌─ {} ({}×{}, {} nnz) ─┐",
            title,
            rows,
            cols,
            matrix.nnz()
        )
        .unwrap();
    } else {
        writeln!(
            output,
            "┌─ Sparse Matrix ({}×{}, {} nnz) ─┐",
            rows,
            cols,
            matrix.nnz()
        )
        .unwrap();
    }

    if matrix.nnz() == 0 {
        writeln!(output, "│ All zeros │").unwrap();
    } else if matrix.nnz() > 100 {
        writeln!(output, "│ Matrix too sparse to display fully │").unwrap();
        writeln!(output, "│ Non-zero entries: {} │", matrix.nnz()).unwrap();
        writeln!(
            output,
            "│ Sparsity: {:.2}% │",
            (1.0 - matrix.nnz() as f64 / (rows * cols) as f64) * 100.0
        )
        .unwrap();
    } else {
        // Show non-zero entries
        writeln!(output, "│ Non-zero entries: │").unwrap();
        for (row_idx, row) in matrix.outer_iterator().enumerate() {
            for (col_idx, &value) in row.iter() {
                writeln!(
                    output,
                    "│ ({:>3},{:>3}): {:>8.4} │",
                    row_idx, col_idx, value
                )
                .unwrap();
            }
        }
    }

    writeln!(output, "└{}", "─".repeat(25)).unwrap();
    output
}

/// Compact ASCII visualization using block characters for sparse matrix density
/// Great for large sparse matrices - shows sparsity patterns visually
pub fn pretty_print_density(matrix: &CsMat<f64>) -> String {
    let (rows, cols) = matrix.shape();
    let mut output = String::new();

    if rows == 0 || cols == 0 {
        return "Empty Matrix".to_string();
    }

    writeln!(
        output,
        "Sparse Matrix Density Visualization ({}×{})",
        rows, cols
    )
    .unwrap();
    writeln!(
        output,
        "Non-zeros: {} ({:.2}% dense)",
        matrix.nnz(),
        matrix.nnz() as f64 / (rows * cols) as f64 * 100.0
    )
    .unwrap();
    writeln!(output, "Legend: · (zero) █ (non-zero)").unwrap();
    writeln!(output).unwrap();

    if rows > 50 || cols > 80 {
        writeln!(output, "Matrix too large for density visualization").unwrap();
        return output;
    }

    // Print column numbers
    write!(output, "   ").unwrap();
    for j in 0..cols {
        write!(output, "{}", j % 10).unwrap();
    }
    writeln!(output).unwrap();

    for i in 0..rows {
        write!(output, "{:2} ", i).unwrap();

        // Create a row bitmap for fast lookup
        let mut row_data = vec![false; cols];
        if let Some(row) = matrix.outer_view(i) {
            for (j, _) in row.iter() {
                row_data[j] = true;
            }
        }

        for d in row_data.iter() {
            let symbol = if *d { '█' } else { '·' };
            write!(output, "{}", symbol).unwrap();
        }
        writeln!(output, " {}", i).unwrap();
    }

    // Bottom column numbers
    write!(output, "   ").unwrap();
    for j in 0..cols {
        write!(output, "{}", j % 10).unwrap();
    }
    writeln!(output).unwrap();

    output
}

/// Debug-friendly sparse matrix display
/// Includes detailed information for development and debugging
pub fn pretty_print_debug(matrix: &CsMat<f64>) -> String {
    let (rows, cols) = matrix.shape();
    let mut output = String::new();

    writeln!(output, "CsMat Debug View").unwrap();
    writeln!(output, "Shape: {}×{}", rows, cols).unwrap();
    writeln!(output, "Storage: CSR").unwrap();
    writeln!(output, "Non-zeros: {}", matrix.nnz()).unwrap();
    writeln!(
        output,
        "Sparsity: {:.4}%",
        (1.0 - matrix.nnz() as f64 / (rows * cols) as f64) * 100.0
    )
    .unwrap();
    writeln!(output).unwrap();

    // Show structure information
    writeln!(
        output,
        "Row pointer array length: {}",
        matrix.indptr().len()
    )
    .unwrap();
    writeln!(output, "Column indices length: {}", matrix.indices().len()).unwrap();
    writeln!(output, "Values length: {}", matrix.data().len()).unwrap();
    writeln!(output).unwrap();

    // Show first few non-zero entries
    let show_entries = matrix.nnz().min(20);
    if show_entries > 0 {
        writeln!(output, "First {} non-zero entries:", show_entries).unwrap();
        let mut count = 0;
        'outer: for (row_idx, row) in matrix.outer_iterator().enumerate() {
            for (col_idx, &value) in row.iter() {
                if count >= show_entries {
                    break 'outer;
                }
                writeln!(output, "  ({}, {}): {:?}", row_idx, col_idx, value).unwrap();
                count += 1;
            }
        }
        if matrix.nnz() > show_entries {
            writeln!(
                output,
                "  ... ({} more entries)",
                matrix.nnz() - show_entries
            )
            .unwrap();
        }
    } else {
        writeln!(output, "Matrix is all zeros").unwrap();
    }

    // Show row distribution
    writeln!(output).unwrap();
    writeln!(output, "Non-zeros per row (first 10 rows):").unwrap();
    for (i, row) in matrix.outer_iterator().enumerate().take(10) {
        writeln!(output, "  Row {}: {} entries", i, row.nnz()).unwrap();
    }
    if rows > 10 {
        writeln!(output, "  ... ({} more rows)", rows - 10).unwrap();
    }

    output
}

/// Convenience function that prints directly to stdout
pub fn print_matrix(matrix: &CsMat<f64>, title: Option<&str>) {
    println!("{}", pretty_print_ascii(matrix, title));
}

/// Debug-only matrix printing for development
pub fn debug_print_matrix(matrix: &CsMat<f64>, message: &str) {
    println!("DEBUG [{}]:", message);
    println!("{}", pretty_print_debug(matrix));
}

/// Print sparsity pattern for large matrices
pub fn print_sparsity_pattern(matrix: &CsMat<f64>) {
    println!("{}", pretty_print_density(matrix));
}

/// Convenience function that prints directly to stdout
pub fn print_dense_matrix(matrix: &DenseMatrix<f64>, title: Option<&str>) {
    let matrix = &dense_to_sparse(matrix);
    println!("{}", pretty_print_ascii(matrix, title));
}
