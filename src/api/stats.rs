use std::collections::HashMap;

use crate::{api::GeneFoldDB, persistence::StorageBackend};

pub trait GraphStatistics {
    /// Get cluster statistics
    fn cluster_stats(&self) -> serde_json::Value;

    /// Get all item indices in a specific cluster
    fn get_cluster_members(&self, cluster_id: usize) -> Vec<usize>;
}

impl<B: StorageBackend> GraphStatistics for GeneFoldDB<B> {
    /// Get cluster statistics
    fn cluster_stats(&self) -> serde_json::Value {
        if self.arrowspace.cluster_assignments.is_empty() {
            return serde_json::json!({"error": "no cluster assignments available"});
        }

        // Count items per cluster
        let mut cluster_counts: HashMap<usize, usize> = HashMap::new();
        let mut unassigned = 0;

        for assignment in &self.arrowspace.cluster_assignments {
            match assignment {
                Some(cluster_id) => *cluster_counts.entry(*cluster_id).or_insert(0) += 1,
                None => unassigned += 1,
            }
        }

        let sizes: Vec<usize> = cluster_counts.values().copied().collect();
        let avg_size = if !sizes.is_empty() {
            sizes.iter().sum::<usize>() as f64 / sizes.len() as f64
        } else {
            0.0
        };

        serde_json::json!({
            "n_clusters": self.arrowspace.n_clusters,
            "cluster_sizes": sizes,
            "unassigned_items": unassigned,
            "avg_cluster_size": avg_size,
            "total_items": self.repository.nrows,
        })
    }

    /// Get all item indices in a specific cluster
    fn get_cluster_members(&self, cluster_id: usize) -> Vec<usize> {
        self.arrowspace
            .cluster_assignments
            .iter()
            .enumerate()
            .filter(|(_, c)| **c == Some(cluster_id))
            .map(|(idx, _)| idx)
            .collect()
    }
}
