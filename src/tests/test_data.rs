use smartcore::linalg::basic::arrays::Array;
use smartcore::linalg::basic::arrays::Array2;
use smartcore::linalg::basic::matrix::DenseMatrix;
use std::path::{Path, PathBuf};

use crate::persistence::LanceStorage;
use crate::persistence::StorageBackend;

/// Create test data and save as Lance file in columnar format
pub(crate) async fn create_lance_input(lance_input_path: PathBuf) -> (PathBuf, DenseMatrix<f64>) {
    let data = make_gaussian_cliques_multi(150, 0.3, 6, 65, 42);
    let matrix = DenseMatrix::<f64>::from_iterator(
        data.iter().flatten().copied(),
        data.len(),
        data[0].len(),
        1,
    );

    LanceStorage::save_dense_to_file(&matrix, &lance_input_path)
        .await
        .unwrap();

    (lance_input_path, matrix)
}

/// Create test data and save as Lance file in columnar format
pub(crate) async fn create_lance_input_high_dim(
    lance_input_path: PathBuf,
) -> (PathBuf, DenseMatrix<f64>) {
    let data = make_gaussian_cliques_multi(150, 0.3, 6, 180, 42);
    let matrix = DenseMatrix::<f64>::from_iterator(
        data.iter().flatten().copied(),
        data.len(),
        data[0].len(),
        1,
    );
    assert!(matrix.shape().1 == 180);

    LanceStorage::save_dense_to_file(&matrix, &lance_input_path)
        .await
        .unwrap();

    (lance_input_path, matrix)
}

/// Create test data and save as Parquet file in columnar format
pub(crate) async fn create_parquet_input(base: &Path, name: &str) -> (PathBuf, DenseMatrix<f64>) {
    let data = make_energy_test_dataset(50, 100, 42);
    let matrix = DenseMatrix::<f64>::from_iterator(data.iter().flatten().copied(), 50, 100, 0);

    let parquet_path = base.join(format!("{}_input.parquet", name));
    LanceStorage::save_dense_to_file(&matrix, &parquet_path)
        .await
        .unwrap();

    (parquet_path, matrix)
}

/// Generates well-structured dataset for energy search testing
///
/// Creates 5 Gaussian clusters in 100D space with controlled separation
pub fn make_energy_test_dataset(n_items: usize, n_features: usize, seed: u64) -> Vec<Vec<f64>> {
    use rand::{RngExt, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let n_clusters = 5;
    let items_per_cluster = n_items / n_clusters;

    let mut data = Vec::with_capacity(n_items);

    // Generate cluster centers with good separation
    let cluster_spacing = 10.0;
    for cluster_id in 0..n_clusters {
        // Cluster center: offset in first few dimensions
        let mut center = vec![0.0; n_features];
        center[0] = cluster_id as f64 * cluster_spacing;
        center[1] = (cluster_id % 2) as f64 * cluster_spacing;

        // Generate items around center
        for _ in 0..items_per_cluster {
            let mut item = vec![0.0; n_features];
            for j in 0..n_features {
                // Gaussian noise around center
                let noise: f64 = rng.random::<f64>() * 2.0 - 1.0; // [-1, 1]
                item[j] = center[j] + noise * 0.8;
            }
            data.push(item);
        }
    }

    // Add remaining items if n_items % n_clusters != 0
    let remaining = n_items % n_clusters;
    for _ in 0..remaining {
        data.push(
            (0..n_features)
                .map(|_| rng.random::<f64>() * 2.0 - 1.0)
                .collect(),
        );
    }

    data
}

/// Generate multiple Gaussian cliques with clear separation for motif detection.
///
/// # Parameters
/// - `n_points`: total number of points
/// - `noise`: intra-cluster Gaussian noise (lower = tighter clusters)
/// - `n_cliques`: number of distinct cliques/clusters
/// - `dims`: feature dimension
/// - `seed`: RNG seed
///
/// Returns a dataset with `n_cliques` well-separated clusters with distinct centroids.
/// At least 2/3 of clusters will have centroids that differ significantly across
/// multiple dimensions (not just x/y).
pub fn make_gaussian_cliques_multi(
    n_points: usize,
    noise: f64,
    n_cliques: usize,
    dims: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    use rand::SeedableRng;
    use rand::seq::SliceRandom;
    use rand_distr::{Distribution, Normal, Uniform};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut rows = Vec::with_capacity(n_points);

    // Add some outliers (5% of data) to make it realistic.
    let n_outliers = (n_points as f64 * 0.05).round() as usize;
    let n_cluster_points = n_points - n_outliers;

    // Distribute points evenly across cliques, with remainder in first clique.
    let base = n_cluster_points / n_cliques;
    let rem = n_cluster_points % n_cliques;

    // Generate clique centers with maximum separation across multiple dimensions
    let grid_size = (n_cliques as f64).sqrt().ceil() as usize;
    let spacing = 20.0; // large spacing between cliques

    // Determine how many dimensions to use for separation (at least 3, up to dims)
    let separation_dims = dims.clamp(2, 4);

    let mut clique_centers = Vec::new();
    for i in 0..n_cliques {
        let mut center = vec![0.0; dims];

        // Grid layout in first 2 dimensions
        let grid_x = (i % grid_size) as f64;
        let grid_y = (i / grid_size) as f64;
        center[0] = grid_x * spacing;
        if dims > 1 {
            center[1] = grid_y * spacing;
        }

        // For at least 2/3 of clusters, add distinct patterns in additional dimensions
        // This ensures centroids are truly different, not just in x/y
        if i < (n_cliques * 2 / 3).max(1) {
            // Spread clusters across multiple dimensions using different patterns
            for (d, slot) in center
                .iter_mut()
                .enumerate()
                .skip(2)
                .take(separation_dims - 2)
            {
                // Use different offset patterns based on cluster index
                // This creates distinct "signatures" in higher dimensions
                let pattern_offset = match d {
                    2 => (i % 3) as f64 * spacing * 0.8,       // Tertiary separation
                    3 => ((i / 3) % 3) as f64 * spacing * 0.6, // Quaternary separation
                    _ => ((i / 9) % 2) as f64 * spacing * 0.4, // Additional separation
                };
                *slot = pattern_offset;
            }

            // Add smaller random offsets to remaining dimensions for uniqueness
            let small_offset = Uniform::new(-spacing * 0.2, spacing * 0.2).unwrap();
            for slot in center.iter_mut().skip(separation_dims) {
                *slot = small_offset.sample(&mut rng);
            }
        } else {
            // Remaining 1/3 clusters: use smaller random offsets across all dims
            // These are "similar but distinct" clusters
            let medium_offset = Uniform::new(-spacing * 0.3, spacing * 0.3).unwrap();
            for slot in center.iter_mut().skip(2) {
                *slot = medium_offset.sample(&mut rng);
            }
        }

        clique_centers.push(center);
    }

    // Verify centroid distinctiveness (at least 2/3 should be very different)
    let min_distinct_distance = spacing * 0.5;
    let mut distinct_count = 0;
    for i in 0..n_cliques.min(n_cliques * 2 / 3) {
        let mut is_distinct = false;
        for j in (i + 1)..n_cliques {
            // Calculate Euclidean distance across all dimensions
            let dist: f64 = clique_centers[i]
                .iter()
                .zip(clique_centers[j].iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();

            if dist > min_distinct_distance {
                is_distinct = true;
                break;
            }
        }
        if is_distinct {
            distinct_count += 1;
        }
    }

    debug_assert!(
        distinct_count >= (n_cliques * 2 / 3).saturating_sub(1),
        "Expected at least 2/3 distinct centroids, got {}/{}",
        distinct_count,
        n_cliques
    );

    // Generate points for each clique.
    for (clique_idx, center) in clique_centers.iter().enumerate() {
        let n_for_clique = base + if clique_idx < rem { 1 } else { 0 };

        for _ in 0..n_for_clique {
            let mut point = Vec::with_capacity(dims);
            for &c in center {
                let normal = Normal::new(c, noise).unwrap();
                point.push(normal.sample(&mut rng));
            }
            rows.push(point);
        }
    }

    // Generate outliers uniformly across the space.
    let outlier_dist = Uniform::new(-10.0, (grid_size as f64) * spacing + 10.0).unwrap();
    for _ in 0..n_outliers {
        let mut point = Vec::with_capacity(dims);
        for _ in 0..dims {
            point.push(outlier_dist.sample(&mut rng));
        }
        rows.push(point);
    }

    // Ensure exact count.
    if rows.len() > n_points {
        rows.truncate(n_points);
    }
    while rows.len() < n_points {
        let mut point = Vec::with_capacity(dims);
        for _ in 0..dims {
            point.push(outlier_dist.sample(&mut rng));
        }
        rows.push(point);
    }

    rows.shuffle(&mut rng);
    rows
}

/// Generate a balanced, representative dataset for testing graph embeddings.
///
/// Creates a dataset with multiple well-defined clusters plus realistic noise:
/// - 70% points in tight clusters (good for motif/clique detection)
/// - 20% points in loose clusters (moderate connectivity)
/// - 10% outliers (sparse connectivity, edge cases)
///
/// This mimics real-world data where most points have clear structure,
/// some have ambiguous membership, and a few are noise.
///
/// # Parameters
/// - `n_points`: total number of points (suggested: 100-500 for tests)
/// - `n_clusters`: number of distinct clusters (suggested: 3-8)
/// - `dims`: feature dimension (suggested: 10-100)
/// - `seed`: RNG seed for reproducibility
///
/// # Returns
/// A shuffled dataset where:
/// - Points 0-69% belong to tight clusters (intra-cluster distance ~0.5)
/// - Points 70-89% belong to loose clusters (intra-cluster distance ~2.0)
/// - Points 90-100% are outliers (uniformly distributed)
///
/// # Example
/// ```
/// let data = make_representative_dataset(150, 5, 20, 42);
/// // 150 points, 5 clusters, 20 dimensions, seed=42
/// // Expected: ~105 tight cluster points, ~30 loose, ~15 outliers
/// ```
pub fn make_representative_dataset(
    n_points: usize,
    n_clusters: usize,
    dims: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    use rand::SeedableRng;
    use rand::seq::SliceRandom;
    use rand_distr::{Distribution, Normal, Uniform};

    assert!(
        n_points >= 10,
        "Need at least 10 points for representative dataset"
    );
    assert!(n_clusters >= 2, "Need at least 2 clusters");
    assert!(dims >= 2, "Need at least 2 dimensions");

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut rows = Vec::with_capacity(n_points);

    // Distribution: 70% tight, 20% loose, 10% outliers
    let n_tight = (n_points as f64 * 0.70) as usize;
    let n_loose = (n_points as f64 * 0.20) as usize;
    let n_outliers = n_points - n_tight - n_loose;

    // Generate cluster centers in a hypercube layout for good separation
    let spacing = 15.0; // space between cluster centers
    let grid_size = (n_clusters as f64).powf(1.0 / dims.min(3) as f64).ceil() as usize;

    let mut cluster_centers = Vec::with_capacity(n_clusters);
    for cluster_idx in 0..n_clusters {
        let mut center = vec![0.0; dims];

        // Distribute centers in first 3 dims (or fewer if dims < 3)
        for (d, slot) in center.iter_mut().enumerate().take(dims.min(3)) {
            let grid_pos = match d {
                0 => cluster_idx % grid_size,
                1 => (cluster_idx / grid_size) % grid_size,
                2 => cluster_idx / (grid_size * grid_size),
                _ => unreachable!(),
            };
            *slot = grid_pos as f64 * spacing;
        }

        // Add small random offset to remaining dims for variety
        let small_offset = Uniform::new(-2.0, 2.0).unwrap();
        for slot in center.iter_mut().skip(3) {
            *slot = small_offset.sample(&mut rng);
        }

        cluster_centers.push(center);
    }

    // Helper: generate point around a center with given noise
    let gen_cluster_point = |center: &[f64], noise: f64, rng: &mut rand::rngs::StdRng| {
        center
            .iter()
            .map(|&c| {
                let normal = Normal::new(c, noise).unwrap();
                normal.sample(rng)
            })
            .collect::<Vec<f64>>()
    };

    // 1. Generate TIGHT cluster points (70%)
    let tight_noise = 0.5; // very tight clusters
    let tight_per_cluster = n_tight / n_clusters;
    let tight_remainder = n_tight % n_clusters;

    for (cluster_idx, center) in cluster_centers.iter().enumerate() {
        let n_for_cluster = tight_per_cluster + if cluster_idx < tight_remainder { 1 } else { 0 };
        for _ in 0..n_for_cluster {
            rows.push(gen_cluster_point(center, tight_noise, &mut rng));
        }
    }

    // 2. Generate LOOSE cluster points (20%)
    let loose_noise = 2.0; // looser clusters (bridge between clusters)
    let loose_per_cluster = n_loose / n_clusters;
    let loose_remainder = n_loose % n_clusters;

    for (cluster_idx, center) in cluster_centers.iter().enumerate() {
        let n_for_cluster = loose_per_cluster + if cluster_idx < loose_remainder { 1 } else { 0 };
        for _ in 0..n_for_cluster {
            rows.push(gen_cluster_point(center, loose_noise, &mut rng));
        }
    }

    // 3. Generate OUTLIERS (10%)
    // Uniformly distributed across entire space
    let min_coord = -spacing * 0.5;
    let max_coord = grid_size as f64 * spacing + spacing * 0.5;
    let outlier_dist = Uniform::new(min_coord, max_coord).unwrap();

    for _ in 0..n_outliers {
        let point: Vec<f64> = (0..dims).map(|_| outlier_dist.sample(&mut rng)).collect();
        rows.push(point);
    }

    // Ensure exact count (handle rounding)
    while rows.len() < n_points {
        rows.push(gen_cluster_point(
            &cluster_centers[0],
            tight_noise,
            &mut rng,
        ));
    }
    if rows.len() > n_points {
        rows.truncate(n_points);
    }

    // Shuffle to mix point types
    rows.shuffle(&mut rng);

    rows
}

/// Generate a simple dataset for quick sanity checks.
///
/// Creates a minimal but valid dataset: 50 points, 3 clusters, 10 dimensions.
/// Useful for fast unit tests that just need "some data".
pub fn make_quick_test_dataset(seed: u64) -> Vec<Vec<f64>> {
    make_representative_dataset(50, 3, 10, seed)
}

/// Generate a medium-sized dataset for realistic testing.
///
/// Creates 200 points, 5 clusters, 20 dimensions - typical for integration tests.
pub fn make_standard_test_dataset(seed: u64) -> Vec<Vec<f64>> {
    make_representative_dataset(200, 5, 20, seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_representative_dataset_dimensions() {
        let data = make_representative_dataset(100, 4, 15, 42);
        assert_eq!(data.len(), 100);
        assert_eq!(data[0].len(), 15);

        // All points have correct dimension
        for point in &data {
            assert_eq!(point.len(), 15);
        }
    }

    #[test]
    fn test_representative_dataset_reproducibility() {
        let data1 = make_representative_dataset(100, 4, 15, 42);
        let data2 = make_representative_dataset(100, 4, 15, 42);

        // Same seed produces identical data
        assert_eq!(data1.len(), data2.len());
        for (p1, p2) in data1.iter().zip(data2.iter()) {
            for (v1, v2) in p1.iter().zip(p2.iter()) {
                assert!((v1 - v2).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_quick_standard_large_datasets() {
        let quick = make_quick_test_dataset(42);
        assert_eq!(quick.len(), 50);
        assert_eq!(quick[0].len(), 10);

        let standard = make_standard_test_dataset(42);
        assert_eq!(standard.len(), 200);
        assert_eq!(standard[0].len(), 20);
    }
}
