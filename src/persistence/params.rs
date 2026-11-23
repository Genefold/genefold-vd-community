//! Typed persistence structs for ArrowSpace configuration (#30, G4-structural).
//!
//! Replaces the `HashMap<String, ConfigValue>` blocks in
//! [`crate::persistence::ArrowSpaceMetadata`] with typed, serde-backed
//! structs:
//!
//! - [`BuilderConfig`] — builder hyperparameters, including the lambda-graph
//!   parameters ([`GraphParamsConfig`]) needed to rebuild the
//!   `GraphLaplacian` on the query path
//! - [`AspaceConfig`] — the reconstructed ArrowSpace configuration
//!   (lambda ranges, projection, synthesis, clustering)
//!
//! Each struct converts to/from the upstream `HashMap<String, ConfigValue>`
//! shape (`from_map`/`to_map`) so the arrowspace API keeps consuming maps at
//! its boundary while all genefold-vd logic reads typed fields. Legacy
//! metadata JSON written as raw maps still deserializes through the
//! `from_map` fallback in the custom serde adapters.

use std::collections::HashMap;

use arrowspace::builder::ConfigValue;
use arrowspace::graph::GraphParams;
use arrowspace::sampling::SamplerType;
use arrowspace::search::taumode::TauMode;
use serde::{Deserialize, Serialize};

use crate::persistence::{StorageError, StorageResult};

// ---- typed key accessors over the upstream map shape ----------------------

fn req_usize(map: &HashMap<String, ConfigValue>, key: &str) -> Result<usize, StorageError> {
    match map.get(key) {
        Some(ConfigValue::Usize(v)) => Ok(*v),
        Some(ConfigValue::OptionUsize(Some(v))) => Ok(*v),
        other => Err(StorageError::Invalid(format!(
            "config key '{key}' missing or not a usize (got {other:?})"
        ))),
    }
}

fn req_f64(map: &HashMap<String, ConfigValue>, key: &str) -> Result<f64, StorageError> {
    match map.get(key) {
        Some(ConfigValue::F64(v)) => Ok(*v),
        Some(ConfigValue::OptionF64(Some(v))) => Ok(*v),
        other => Err(StorageError::Invalid(format!(
            "config key '{key}' missing or not an f64 (got {other:?})"
        ))),
    }
}

fn req_bool(map: &HashMap<String, ConfigValue>, key: &str) -> Result<bool, StorageError> {
    match map.get(key) {
        Some(ConfigValue::Bool(v)) => Ok(*v),
        other => Err(StorageError::Invalid(format!(
            "config key '{key}' missing or not a bool (got {other:?})"
        ))),
    }
}

fn req_tau(map: &HashMap<String, ConfigValue>, key: &str) -> Result<TauMode, StorageError> {
    match map.get(key) {
        Some(ConfigValue::TauMode(v)) => Ok(*v),
        other => Err(StorageError::Invalid(format!(
            "config key '{key}' missing or not a TauMode (got {other:?})"
        ))),
    }
}

fn opt_usize(map: &HashMap<String, ConfigValue>, key: &str) -> Result<Option<usize>, StorageError> {
    match map.get(key) {
        None => Ok(None),
        Some(ConfigValue::Usize(v)) => Ok(Some(*v)),
        Some(ConfigValue::OptionUsize(v)) => Ok(*v),
        other => Err(StorageError::Invalid(format!(
            "config key '{key}' is not an optional usize (got {other:?})"
        ))),
    }
}

fn opt_f64(map: &HashMap<String, ConfigValue>, key: &str) -> Result<Option<f64>, StorageError> {
    match map.get(key) {
        None => Ok(None),
        Some(ConfigValue::F64(v)) => Ok(Some(*v)),
        Some(ConfigValue::OptionF64(v)) => Ok(*v),
        other => Err(StorageError::Invalid(format!(
            "config key '{key}' is not an optional f64 (got {other:?})"
        ))),
    }
}

fn opt_u64(map: &HashMap<String, ConfigValue>, key: &str) -> Result<Option<u64>, StorageError> {
    match map.get(key) {
        None => Ok(None),
        Some(ConfigValue::OptionU64(v)) => Ok(*v),
        other => Err(StorageError::Invalid(format!(
            "config key '{key}' is not an optional u64 (got {other:?})"
        ))),
    }
}

// ---- builder configuration -------------------------------------------------

/// Lambda-graph construction parameters: the persisted form of
/// [`arrowspace::graph::GraphParams`], read directly (typed) on the query
/// path instead of via `ConfigValue` accessors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphParamsConfig {
    pub eps: f64,
    pub k: usize,
    pub topk: usize,
    pub p: f64,
    pub sigma: Option<f64>,
    pub normalise: bool,
    pub sparsity_check: bool,
}

impl GraphParamsConfig {
    /// Rebuilds the upstream graph parameters.
    pub fn to_params(&self) -> GraphParams {
        GraphParams {
            eps: self.eps,
            k: self.k,
            topk: self.topk,
            p: self.p,
            sigma: self.sigma,
            normalise: self.normalise,
            sparsity_check: self.sparsity_check,
        }
    }

    /// Captures the upstream graph parameters.
    pub fn from_params(params: &GraphParams) -> Self {
        Self {
            eps: params.eps,
            k: params.k,
            topk: params.topk,
            p: params.p,
            sigma: params.sigma,
            normalise: params.normalise,
            sparsity_check: params.sparsity_check,
        }
    }
}

/// Typed form of the builder configuration persisted in
/// `ArrowSpaceMetadata::builder_config`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuilderConfig {
    pub nitems: usize,
    pub nfeatures: usize,
    pub prebuilt_spectral: bool,
    pub graph: GraphParamsConfig,
    pub synthesis: TauMode,
    pub sampling: Option<SamplerType>,
    pub cluster_max_clusters: Option<usize>,
    pub cluster_radius: f64,
    pub clustering_seed: Option<u64>,
    pub deterministic_clustering: bool,
    pub use_dims_reduction: bool,
    pub rp_eps: f64,
}

impl BuilderConfig {
    /// Parses the upstream `builder_config_typed()` map, rejecting missing or
    /// wrongly-typed keys with [`StorageError::Invalid`].
    pub fn from_map(map: &HashMap<String, ConfigValue>) -> StorageResult<Self> {
        Ok(Self {
            nitems: req_usize(map, "nitems")?,
            nfeatures: req_usize(map, "nfeatures")?,
            prebuilt_spectral: req_bool(map, "prebuilt_spectral")?,
            graph: GraphParamsConfig {
                eps: req_f64(map, "lambda_eps")?,
                k: req_usize(map, "lambda_k")?,
                topk: req_usize(map, "lambda_topk")?,
                p: req_f64(map, "lambda_p")?,
                sigma: opt_f64(map, "lambda_sigma")?,
                normalise: req_bool(map, "normalise")?,
                sparsity_check: req_bool(map, "sparsity_check")?,
            },
            synthesis: req_tau(map, "synthesis")?,
            sampling: match map.get("sampling") {
                Some(ConfigValue::OptionSamplerType(v)) => v.clone(),
                other => {
                    return Err(StorageError::Invalid(format!(
                        "config key 'sampling' missing or not a SamplerType (got {other:?})"
                    )));
                }
            },
            cluster_max_clusters: opt_usize(map, "cluster_max_clusters")?,
            cluster_radius: req_f64(map, "cluster_radius")?,
            clustering_seed: opt_u64(map, "clustering_seed")?,
            deterministic_clustering: req_bool(map, "deterministic_clustering")?,
            use_dims_reduction: req_bool(map, "use_dims_reduction")?,
            rp_eps: req_f64(map, "rp_eps")?,
        })
    }

    /// Emits the exact upstream `builder_config_typed()` key set (verified by
    /// test against the arrowspace builder output).
    pub fn to_map(&self) -> HashMap<String, ConfigValue> {
        let mut config = HashMap::new();
        config.insert("nitems".to_string(), ConfigValue::Usize(self.nitems));
        config.insert("nfeatures".to_string(), ConfigValue::Usize(self.nfeatures));
        config.insert(
            "prebuilt_spectral".to_string(),
            ConfigValue::Bool(self.prebuilt_spectral),
        );
        config.insert("lambda_eps".to_string(), ConfigValue::F64(self.graph.eps));
        config.insert("lambda_k".to_string(), ConfigValue::Usize(self.graph.k));
        config.insert(
            "lambda_topk".to_string(),
            ConfigValue::Usize(self.graph.topk),
        );
        config.insert("lambda_p".to_string(), ConfigValue::F64(self.graph.p));
        config.insert(
            "lambda_sigma".to_string(),
            ConfigValue::OptionF64(self.graph.sigma),
        );
        config.insert(
            "normalise".to_string(),
            ConfigValue::Bool(self.graph.normalise),
        );
        config.insert(
            "sparsity_check".to_string(),
            ConfigValue::Bool(self.graph.sparsity_check),
        );
        config.insert(
            "synthesis".to_string(),
            ConfigValue::TauMode(self.synthesis),
        );
        config.insert(
            "sampling".to_string(),
            ConfigValue::OptionSamplerType(self.sampling.clone()),
        );
        config.insert(
            "cluster_max_clusters".to_string(),
            ConfigValue::OptionUsize(self.cluster_max_clusters),
        );
        config.insert(
            "cluster_radius".to_string(),
            ConfigValue::F64(self.cluster_radius),
        );
        config.insert(
            "clustering_seed".to_string(),
            ConfigValue::OptionU64(self.clustering_seed),
        );
        config.insert(
            "deterministic_clustering".to_string(),
            ConfigValue::Bool(self.deterministic_clustering),
        );
        config.insert(
            "use_dims_reduction".to_string(),
            ConfigValue::Bool(self.use_dims_reduction),
        );
        config.insert("rp_eps".to_string(), ConfigValue::F64(self.rp_eps));
        config
    }

    /// Lambda-graph parameters for `GraphLaplacian` reconstruction (typed,
    /// replaces `graph_params_from_config`).
    pub fn graph_params(&self) -> GraphParams {
        self.graph.to_params()
    }
}

// ---- ArrowSpace configuration ----------------------------------------------

/// Projection metadata (JL reduction) for a reconstructed ArrowSpace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectionConfig {
    pub original_dim: usize,
    pub reduced_dim: usize,
    pub seed: u64,
}

/// Typed form of the ArrowSpace configuration persisted in
/// `ArrowSpaceMetadata::aspace_config`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AspaceConfig {
    pub nitems: usize,
    pub nfeatures: usize,
    pub min_lambdas: f64,
    pub max_lambdas: f64,
    pub range_lambdas: f64,
    /// `None` when the space was built without JL projection.
    pub projection: Option<ProjectionConfig>,
    pub extra_reduced_dim: bool,
    pub taumode: TauMode,
    pub n_clusters: usize,
    pub cluster_radius: f64,
}

impl AspaceConfig {
    /// Parses the upstream `arrowspace_config_typed()` map.
    pub fn from_map(map: &HashMap<String, ConfigValue>) -> StorageResult<Self> {
        let projection = match (
            opt_usize(map, "pj_mtx_original_dim")?,
            opt_usize(map, "pj_mtx_reduced_dim")?,
            opt_u64(map, "pj_mtx_seed")?,
        ) {
            (Some(original_dim), Some(reduced_dim), Some(seed)) => Some(ProjectionConfig {
                original_dim,
                reduced_dim,
                seed,
            }),
            _ => None,
        };
        Ok(Self {
            nitems: req_usize(map, "nitems")?,
            nfeatures: req_usize(map, "nfeatures")?,
            min_lambdas: req_f64(map, "min_lambdas")?,
            max_lambdas: req_f64(map, "max_lambdas")?,
            range_lambdas: req_f64(map, "range_lambdas")?,
            projection,
            extra_reduced_dim: req_bool(map, "extra_reduced_dim")?,
            taumode: req_tau(map, "taumode")?,
            n_clusters: req_usize(map, "n_clusters")?,
            cluster_radius: req_f64(map, "cluster_radius")?,
        })
    }

    /// Emits the exact upstream `arrowspace_config_typed()` key set (verified
    /// by test against the arrowspace output).
    pub fn to_map(&self) -> HashMap<String, ConfigValue> {
        let mut config = HashMap::new();
        config.insert("nitems".to_string(), ConfigValue::Usize(self.nitems));
        config.insert("nfeatures".to_string(), ConfigValue::Usize(self.nfeatures));
        config.insert(
            "min_lambdas".to_string(),
            ConfigValue::F64(self.min_lambdas),
        );
        config.insert(
            "max_lambdas".to_string(),
            ConfigValue::F64(self.max_lambdas),
        );
        config.insert(
            "range_lambdas".to_string(),
            ConfigValue::F64(self.range_lambdas),
        );
        let (original_dim, reduced_dim, seed) = match &self.projection {
            Some(p) => (
                ConfigValue::OptionUsize(Some(p.original_dim)),
                ConfigValue::OptionUsize(Some(p.reduced_dim)),
                ConfigValue::OptionU64(Some(p.seed)),
            ),
            None => (
                ConfigValue::OptionUsize(None),
                ConfigValue::OptionUsize(None),
                ConfigValue::OptionU64(None),
            ),
        };
        config.insert("pj_mtx_original_dim".to_string(), original_dim);
        config.insert("pj_mtx_reduced_dim".to_string(), reduced_dim);
        config.insert("pj_mtx_seed".to_string(), seed);
        config.insert(
            "extra_reduced_dim".to_string(),
            ConfigValue::Bool(self.extra_reduced_dim),
        );
        config.insert("taumode".to_string(), ConfigValue::TauMode(self.taumode));
        config.insert(
            "n_clusters".to_string(),
            ConfigValue::Usize(self.n_clusters),
        );
        config.insert(
            "cluster_radius".to_string(),
            ConfigValue::F64(self.cluster_radius),
        );
        config
    }
}

// ---- serde adapters (typed on disk, legacy-map fallback on read) -----------

pub(crate) mod builder_config_serde {
    //! Serializes [`BuilderConfig`] directly; deserializes typed JSON or the
    //! legacy `HashMap<String, ConfigValue>` form written by genefold-vd
    //! <= 0.28.0.

    use super::*;

    pub fn serialize<S: serde::Serializer>(
        config: &BuilderConfig,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        config.serialize(serializer)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BuilderConfig, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        serde_json::from_value::<BuilderConfig>(value.clone()).or_else(|_| {
            let map: HashMap<String, ConfigValue> =
                serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            BuilderConfig::from_map(&map).map_err(serde::de::Error::custom)
        })
    }
}

// ---- recompute strategy (#37) ----------------------------------------------

/// Build-time-persisted recompute strategy consulted by every later `append`
/// (#37). The gate decides when a full Laplacian/spectrum recompute fires;
/// the recompute machinery itself is unchanged (`rebuild_builder`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RecomputeStrategy {
    /// Recompute when pending rows reach this fraction of the committed count.
    Ratio(f64),
    /// Recompute when pending rows reach this absolute count.
    Count(usize),
    /// Never auto-recompute; only the explicit `--recompute` flag triggers.
    Manual,
}

impl Default for RecomputeStrategy {
    fn default() -> Self {
        RecomputeStrategy::Ratio(0.1)
    }
}

/// Pending-row count that trips the gate for `ratio` and `committed`.
/// Tolerates f64 noise so `0.1 * 150` counts as exactly 15, not 16.
pub fn recompute_threshold(ratio: f64, committed: usize) -> usize {
    let raw = ratio * committed as f64;
    if (raw - raw.round()).abs() < 1e-9 {
        raw.round() as usize
    } else {
        raw.ceil() as usize
    }
}

impl RecomputeStrategy {
    /// The pending-row count that trips this strategy's gate, if any.
    /// `Manual` has no automatic gate.
    pub fn threshold(self, committed: usize) -> Option<usize> {
        match self {
            RecomputeStrategy::Ratio(r) => Some(recompute_threshold(r, committed)),
            RecomputeStrategy::Count(c) => Some(c),
            RecomputeStrategy::Manual => None,
        }
    }

    /// Whether `pending` appended rows trip this strategy's gate.
    pub fn should_recompute(self, pending: usize, committed: usize) -> bool {
        match self.threshold(committed) {
            Some(t) => pending >= t,
            None => false,
        }
    }
}

impl std::str::FromStr for RecomputeStrategy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut parts = s.split_whitespace();
        let kind = parts
            .next()
            .ok_or_else(|| "empty recompute strategy".to_string())?;
        match kind {
            "ratio" => {
                let v = parts
                    .next()
                    .ok_or_else(|| "ratio needs a value, e.g. 'ratio 0.2'".to_string())?;
                let r: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid ratio value '{v}'"))?;
                if !(r.is_finite() && r >= 0.0) {
                    return Err(format!("ratio must be finite and >= 0, got {r}"));
                }
                Ok(RecomputeStrategy::Ratio(r))
            }
            "count" => {
                let v = parts
                    .next()
                    .ok_or_else(|| "count needs a value, e.g. 'count 100'".to_string())?;
                let c: usize = v
                    .parse()
                    .map_err(|_| format!("invalid count value '{v}'"))?;
                Ok(RecomputeStrategy::Count(c))
            }
            "manual" => Ok(RecomputeStrategy::Manual),
            other => Err(format!(
                "unknown recompute strategy '{other}' (expected 'ratio <f>', 'count <n>', or 'manual')"
            )),
        }
    }
}

impl std::fmt::Display for RecomputeStrategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RecomputeStrategy::Ratio(r) => write!(f, "ratio {r}"),
            RecomputeStrategy::Count(c) => write!(f, "count {c}"),
            RecomputeStrategy::Manual => write!(f, "manual"),
        }
    }
}

/// clap value parser: `--recompute-strategy ratio 0.2` / `count 100` / `manual`.
pub fn parse_recompute_strategy(s: &str) -> Result<RecomputeStrategy, String> {
    s.parse()
}

pub(crate) mod aspace_config_serde {
    //! Option-aware adapter mirroring [`builder_config_serde`].

    use super::*;

    pub fn serialize<S: serde::Serializer>(
        config: &Option<AspaceConfig>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match config {
            Some(config) => config.serialize(serializer),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<AspaceConfig>, D::Error> {
        let value = Option::<serde_json::Value>::deserialize(deserializer)?;
        let Some(value) = value else {
            return Ok(None);
        };
        serde_json::from_value::<AspaceConfig>(value.clone())
            .map(Some)
            .or_else(|_| {
                let map: HashMap<String, ConfigValue> =
                    serde_json::from_value(value).map_err(serde::de::Error::custom)?;
                AspaceConfig::from_map(&map)
                    .map(Some)
                    .map_err(serde::de::Error::custom)
            })
    }
}
