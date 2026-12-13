//! ganesh-backed minimization and sampling adapters for `laddu` objectives.
//!
//! [`FitProblem`] implements ganesh's cost, gradient, and log-density traits
//! for both `f32` and `f64`. The adapter leaves algorithm choice and callbacks
//! fully exposed while centralizing `laddu` parameter conversion, metadata, and
//! stochastic batching. Sampling interprets the objective as `-2 ln L`,
//! so the log density is minus one half of the objective.

pub use ganesh;

mod bounded;
pub use bounded::{
    BoundedSearchOptions, minimize_bounded, minimize_bounded_with_checkpoint,
    minimize_bounded_with_options,
};
mod least_squares;
pub use least_squares::LeastSquaresFitProblem;

use std::{
    collections::BTreeMap,
    iter::Sum,
    marker::PhantomData,
    ops::Add,
    sync::atomic::{AtomicU64, Ordering},
};

use ganesh::error::GaneshError;
use ganesh::traits::{
    BatchCandidate, BatchCostFunction, BatchScore, Bounds as GaneshBounds, CostFunction,
    DifferentiableLogDensity, Gradient, IdentityTransform, LogDensity, PeriodicTransform,
    ScaleTransform, Transform,
};
use ganesh::{LinearAlgebra, RealScalar, Vector};
use ganesh::{NalgebraProvider, core::MinimizationSummary};
use laddu_expr::parameters::{ParamLayout, Parameter};
use laddu_likelihood::{
    DataLikelihood, LikelihoodError, LikelihoodEvaluation, Objective, StochasticObjective,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised while adapting a `laddu` objective to ganesh.
#[derive(Debug, Error)]
pub enum FitError {
    /// The likelihood could not be evaluated or prepared.
    #[error(transparent)]
    Likelihood(#[from] LikelihoodError),
    /// The underlying ganesh optimizer or sampler failed.
    #[error(transparent)]
    Optimizer(#[from] GaneshError),
    /// Certified likelihood preparation failed.
    #[error(transparent)]
    LikelihoodBounds(#[from] laddu_likelihood::LikelihoodBoundsError),
    /// The certified minimizer failed while evaluating an enclosure.
    #[error(transparent)]
    CertifiedOptimizer(#[from] GaneshError<laddu_likelihood::LikelihoodBoundsError>),
    /// The run used all permitted calls to the likelihood.
    #[error("likelihood evaluation budget exhausted after {0} calls")]
    EvaluationLimit(usize),
    /// A backend scalar could not be represented as an `f64`.
    #[error("ganesh scalar value cannot be represented as f64")]
    ScalarConversion,
    /// A fitted parameter is invalid at the exported endpoint.
    #[error(transparent)]
    InvalidEndpoint(#[from] laddu_expr::parameters::FreeValueValidationError),
    /// The objective produced a nonfinite value at the fit endpoint.
    #[error("nonfinite objective at fit endpoint: {0}")]
    NonFiniteObjective(f64),
    /// A fit artifact could not be created or bound safely.
    #[error("fit artifact mismatch: {0}")]
    Artifact(String),
}

impl FitError {
    /// Whether the error describes an inadmissible evaluation point.
    pub fn is_objective_domain(&self) -> bool {
        match self {
            Self::Likelihood(
                LikelihoodError::NonPositiveIntensity { .. }
                | LikelihoodError::NonPositiveAcceptedIntegral(_),
            )
            | Self::NonFiniteObjective(_) => true,
            Self::Likelihood(LikelihoodError::Runtime(error)) => error.is_reduction_domain(),
            _ => false,
        }
    }
}

/// A result produced by a `laddu` fitting operation.
pub type FitResult<T> = Result<T, FitError>;

/// Terminal outcome of a deterministic fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitOutcome {
    /// The optimizer reported successful convergence.
    Converged,
    /// The optimizer stopped without reporting convergence.
    NotConverged,
}

/// Stable optimizer-independent evaluation counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitDiagnostics {
    function_evaluations: usize,
    gradient_evaluations: usize,
    hessian_evaluations: usize,
}

impl FitDiagnostics {
    /// Number of objective evaluations requested by the optimizer.
    pub const fn function_evaluations(&self) -> usize {
        self.function_evaluations
    }
    /// Number of gradient evaluations requested by the optimizer.
    pub const fn gradient_evaluations(&self) -> usize {
        self.gradient_evaluations
    }
    /// Number of Hessian evaluations requested by the optimizer.
    pub const fn hessian_evaluations(&self) -> usize {
        self.hessian_evaluations
    }
}

/// Information criteria and their inputs at a fit endpoint.
///
/// Addition combines independent datasets with disjoint free parameters.
/// Both scores are calculated from the combined inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InformationCriteria {
    data_objective: f64,
    n_free_parameters: usize,
    n_observations: usize,
}

impl InformationCriteria {
    /// Construct criteria from a finite data objective in `-2 ln L` units and its counts.
    /// Returns `None` for a nonfinite objective.
    pub fn new(
        data_objective: f64,
        n_free_parameters: usize,
        n_observations: usize,
    ) -> Option<Self> {
        data_objective.is_finite().then_some(Self {
            data_objective,
            n_free_parameters,
            n_observations,
        })
    }

    /// Data contribution at the fitted parameters in `-2 ln L` units, excluding penalties.
    pub const fn data_objective(&self) -> f64 {
        self.data_objective
    }

    /// Number of free parameters used by the criteria.
    pub const fn n_free_parameters(&self) -> usize {
        self.n_free_parameters
    }

    /// Number of observed event rows before weighting plus independent auxiliary measurements.
    pub const fn n_observations(&self) -> usize {
        self.n_observations
    }

    /// Data objective plus twice the free-parameter count, if there are observations.
    pub fn aic(&self) -> Option<f64> {
        (self.n_observations > 0)
            .then_some(self.data_objective + 2.0 * self.n_free_parameters as f64)
    }

    /// Data objective plus the free-parameter count times the log of the observation count.
    /// Returns `None` if there are no observations.
    pub fn bic(&self) -> Option<f64> {
        (self.n_observations > 0).then(|| {
            self.data_objective + self.n_free_parameters as f64 * (self.n_observations as f64).ln()
        })
    }

    /// Add inputs from an independent fit, returning `None` on numeric overflow.
    pub fn checked_add(self, other: Self) -> Option<Self> {
        Self::new(
            self.data_objective + other.data_objective,
            self.n_free_parameters
                .checked_add(other.n_free_parameters)?,
            self.n_observations.checked_add(other.n_observations)?,
        )
    }
}

impl Add for InformationCriteria {
    type Output = Self;

    /// Add inputs from an independent fit.
    ///
    /// # Panics
    /// Panics on numeric overflow. Use [`Self::checked_add`] to handle overflow.
    fn add(self, other: Self) -> Self {
        self.checked_add(other)
            .expect("combined information criteria inputs exceed their numeric range")
    }
}

impl Sum for InformationCriteria {
    fn sum<I: Iterator<Item = Self>>(criteria: I) -> Self {
        criteria.fold(
            Self {
                data_objective: 0.0,
                n_free_parameters: 0,
                n_observations: 0,
            },
            Add::add,
        )
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
struct StoredInformationCriteria {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    data_objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    n_observations: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    aic: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bic: Option<f64>,
}

impl StoredInformationCriteria {
    fn from_data_likelihood(data: DataLikelihood, free_parameters: usize) -> Option<Self> {
        let criteria = InformationCriteria::new(data.value, free_parameters, data.observations)?;
        Some(Self {
            data_objective: Some(data.value),
            n_observations: Some(data.observations),
            aic: criteria.aic(),
            bic: criteria.bic(),
        })
    }

    fn inputs(self, n_free_parameters: usize) -> Option<InformationCriteria> {
        InformationCriteria::new(
            self.data_objective?,
            n_free_parameters,
            self.n_observations?,
        )
    }

    fn aic(self, n_free_parameters: usize) -> Option<f64> {
        self.inputs(n_free_parameters)
            .map_or(self.aic, |criteria| criteria.aic())
    }

    fn bic(self, n_free_parameters: usize) -> Option<f64> {
        self.inputs(n_free_parameters)
            .map_or(self.bic, |criteria| criteria.bic())
    }
}

/// A deterministic minimization result owned by `laddu`.
#[derive(Clone)]
pub struct MinimizationResult {
    parameter_names: Vec<String>,
    values: Vec<f64>,
    objective: f64,
    information_criteria: Option<StoredInformationCriteria>,
    outcome: FitOutcome,
    terminal_message: String,
    covariance: Option<Vec<Vec<f64>>>,
    standard_errors: Option<Vec<f64>>,
    diagnostics: FitDiagnostics,
    raw_ganesh_summary: MinimizationSummary<f64, NalgebraProvider>,
    likelihood_fingerprint: Option<String>,
    strong_compatibility: bool,
}

impl MinimizationResult {
    /// Canonicalize and validate an endpoint against its fitted objective.
    ///
    /// # Errors
    /// Returns an error for an invalid endpoint.
    pub fn from_objective<O: Objective + ?Sized>(
        mut summary: MinimizationSummary<f64, NalgebraProvider>,
        objective: &O,
        parameter_names: &[String],
    ) -> FitResult<Self> {
        let values = canonical_endpoint(objective, &summary.x.to_vec())?;
        let (value, data) = objective.value_with_data_likelihood(&values)?;
        let value = finite_objective(value)?;
        let information_criteria = data
            .and_then(|data| StoredInformationCriteria::from_data_likelihood(data, values.len()));
        summary.x = Vector::from_vec(values);
        summary.fx = value;
        summary.evals.record_f();
        let mut result = Self::from_ganesh(summary, parameter_names);
        result.information_criteria = information_criteria;
        Ok(result)
    }

    /// Build a stable result from a Ganesh summary for a `-2 ln L` objective.
    ///
    /// Ganesh reports inverse-Hessian covariance. This facade multiplies it
    /// by two (and its errors by sqrt(2)) for the likelihood convention, while
    /// retaining the original dependency-specific summary unchanged. Use
    /// [`Self::from_objective`] to compute information criteria from a data likelihood.
    pub fn from_ganesh(
        summary: MinimizationSummary<f64, NalgebraProvider>,
        fallback_parameter_names: &[String],
    ) -> Self {
        let values = summary.x.to_vec();
        let parameter_names = summary
            .parameter_names
            .clone()
            .filter(|names| names.len() == values.len())
            .unwrap_or_else(|| fallback_parameter_names.to_vec());
        let standard_errors = summary
            .standard_errors()
            .filter(|errors| errors.len() == values.len())
            .map(|errors| {
                errors
                    .to_vec()
                    .into_iter()
                    .map(|value| std::f64::consts::SQRT_2 * value)
                    .collect::<Vec<_>>()
            })
            .filter(|errors| errors.iter().all(|value| value.is_finite()));
        let covariance = summary
            .covariance()
            .filter(|matrix| {
                standard_errors.is_some()
                    && matrix.rows() == values.len()
                    && matrix.cols() == values.len()
            })
            .map(|matrix| {
                (0..values.len())
                    .map(|row| {
                        (0..values.len())
                            .map(|column| 2.0 * matrix.get(row, column))
                            .collect()
                    })
                    .collect::<Vec<Vec<_>>>()
            })
            .filter(|matrix| matrix.iter().flatten().all(|value| value.is_finite()));
        let outcome = if summary.message.success() {
            FitOutcome::Converged
        } else {
            FitOutcome::NotConverged
        };
        let diagnostics = FitDiagnostics {
            function_evaluations: summary.evals.f(),
            gradient_evaluations: summary.evals.g(),
            hessian_evaluations: summary.evals.h(),
        };
        Self {
            parameter_names,
            values,
            objective: summary.fx,
            information_criteria: None,
            outcome,
            terminal_message: summary.message.to_string(),
            covariance,
            standard_errors,
            diagnostics,
            raw_ganesh_summary: summary,
            likelihood_fingerprint: None,
            strong_compatibility: false,
        }
    }

    /// Attach the versioned structural identity of the fitted likelihood.
    pub fn with_likelihood_fingerprint(mut self, fingerprint: impl Into<String>) -> Self {
        self.likelihood_fingerprint = Some(fingerprint.into());
        self
    }
    /// Record whether every objective component supplied a stable identity.
    pub const fn with_strong_compatibility(mut self, strong: bool) -> Self {
        self.strong_compatibility = strong;
        self
    }

    /// Create a dataset-free, inspectable artifact from this terminal result.
    ///
    /// # Errors
    /// Returns an error if the result has no likelihood fingerprint.
    pub fn artifact(&self) -> FitResult<FitArtifact> {
        let fingerprint = self
            .likelihood_fingerprint
            .clone()
            .ok_or_else(|| FitError::Artifact("result has no likelihood fingerprint".to_owned()))?;
        Ok(FitArtifact {
            artifact_kind: "laddu.fit".to_owned(),
            schema_version: 1,
            laddu_version: env!("CARGO_PKG_VERSION").to_owned(),
            fingerprint_version: 1,
            likelihood_fingerprint: fingerprint,
            parameter_names: self.parameter_names.clone(),
            values: self.values.clone(),
            objective: self.objective,
            information_criteria: self.information_criteria,
            outcome: self.outcome,
            terminal_message: self.terminal_message.clone(),
            diagnostics: self.diagnostics,
            covariance: self.covariance.clone(),
            standard_errors: self.standard_errors.clone(),
            ensemble: None,
            strong_compatibility: self.strong_compatibility,
        })
    }

    /// Parameter names in canonical free-parameter order.
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }
    /// Central free-parameter values in canonical order.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    /// Final objective value.
    pub const fn objective(&self) -> f64 {
        self.objective
    }
    /// Information criteria and their inputs, when the data likelihood is available.
    pub fn information_criteria(&self) -> Option<InformationCriteria> {
        self.information_criteria?.inputs(self.values.len())
    }
    /// Akaike information criterion at the fitted endpoint, when data likelihood is available.
    /// Adds twice the free-parameter count to the data objective.
    pub fn aic(&self) -> Option<f64> {
        self.information_criteria?.aic(self.values.len())
    }
    /// Bayesian information criterion using the observation count, when available.
    /// Adds the free-parameter count times the log of the observation count to the data objective.
    pub fn bic(&self) -> Option<f64> {
        self.information_criteria?.bic(self.values.len())
    }
    /// Terminal fit outcome.
    pub const fn outcome(&self) -> FitOutcome {
        self.outcome
    }
    /// Whether the optimizer reported successful convergence.
    pub const fn converged(&self) -> bool {
        matches!(self.outcome, FitOutcome::Converged)
    }
    /// Complete terminal status text.
    pub fn terminal_message(&self) -> &str {
        &self.terminal_message
    }
    /// Covariance matrix when the optimizer computed a finite matrix.
    pub fn covariance(&self) -> Option<&[Vec<f64>]> {
        self.covariance.as_deref()
    }
    /// Parameter standard errors when the optimizer computed finite values.
    pub fn standard_errors(&self) -> Option<&[f64]> {
        self.standard_errors.as_deref()
    }
    /// Stable optimizer-independent diagnostics.
    pub const fn diagnostics(&self) -> FitDiagnostics {
        self.diagnostics
    }
    /// Complete dependency-specific optimizer summary.
    pub const fn raw_ganesh_summary(&self) -> &MinimizationSummary<f64, NalgebraProvider> {
        &self.raw_ganesh_summary
    }
}

/// Dataset-free deterministic-fit artifact.
#[derive(Clone, Debug)]
pub struct FitArtifact {
    artifact_kind: String,
    schema_version: u32,
    laddu_version: String,
    fingerprint_version: u32,
    likelihood_fingerprint: String,
    parameter_names: Vec<String>,
    values: Vec<f64>,
    objective: f64,
    information_criteria: Option<StoredInformationCriteria>,
    outcome: FitOutcome,
    terminal_message: String,
    diagnostics: FitDiagnostics,
    covariance: Option<Vec<Vec<f64>>>,
    standard_errors: Option<Vec<f64>>,
    ensemble: Option<FitEnsembleArtifact>,
    strong_compatibility: bool,
}

impl FitArtifact {
    /// Stable artifact kind discriminator.
    pub fn artifact_kind(&self) -> &str {
        &self.artifact_kind
    }
    /// Artifact schema version.
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }
    /// Producing `laddu` crate version.
    pub fn laddu_version(&self) -> &str {
        &self.laddu_version
    }
    /// Structural fingerprint algorithm version.
    pub const fn fingerprint_version(&self) -> u32 {
        self.fingerprint_version
    }
    /// Dataset-free likelihood structure fingerprint.
    pub fn likelihood_fingerprint(&self) -> &str {
        &self.likelihood_fingerprint
    }
    /// Original canonical parameter names.
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }
    /// Central values in original canonical order.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    /// Final objective value.
    pub const fn objective(&self) -> f64 {
        self.objective
    }
    /// Stored information criteria and their inputs, when available.
    pub fn information_criteria(&self) -> Option<InformationCriteria> {
        self.information_criteria?.inputs(self.values.len())
    }
    /// Stored Akaike information criterion, when available.
    pub fn aic(&self) -> Option<f64> {
        self.information_criteria?.aic(self.values.len())
    }
    /// Stored Bayesian information criterion, when available.
    pub fn bic(&self) -> Option<f64> {
        self.information_criteria?.bic(self.values.len())
    }
    /// Preserved terminal outcome.
    pub const fn outcome(&self) -> FitOutcome {
        self.outcome
    }
    /// Preserved terminal status text.
    pub fn terminal_message(&self) -> &str {
        &self.terminal_message
    }
    /// Stable evaluation diagnostics.
    pub const fn diagnostics(&self) -> FitDiagnostics {
        self.diagnostics
    }
    /// Optional finite covariance matrix.
    pub fn covariance(&self) -> Option<&[Vec<f64>]> {
        self.covariance.as_deref()
    }
    /// Optional finite standard errors.
    pub fn standard_errors(&self) -> Option<&[f64]> {
        self.standard_errors.as_deref()
    }
    /// Ordered paired ensemble, when attached.
    pub const fn ensemble(&self) -> Option<&FitEnsembleArtifact> {
        self.ensemble.as_ref()
    }
    /// Whether strict structural binding is provable for all components.
    pub const fn strong_compatibility(&self) -> bool {
        self.strong_compatibility
    }
    /// Return a copy with ordered ensemble metadata and draws attached.
    ///
    /// # Errors
    /// Returns an error when ensemble parameter names differ from the fit.
    pub fn with_ensemble(mut self, ensemble: &laddu_likelihood::Ensemble) -> FitResult<Self> {
        if ensemble.parameter_names() != self.parameter_names {
            return Err(FitError::Artifact(
                "ensemble parameter schema differs from central fit".to_owned(),
            ));
        }
        self.ensemble = Some(FitEnsembleArtifact {
            source_id: ensemble.source_id(),
            parameter_names: ensemble.parameter_names().to_vec(),
            draws: ensemble.draws().to_vec(),
            draw_ids: ensemble.draw_ids().to_vec(),
            bootstrap_seed: ensemble.bootstrap_seed(),
            bootstrap_population: ensemble.bootstrap_population().cloned(),
            requires_external_datasets: ensemble.requires_external_replica_datasets(),
            failures: Vec::new(),
        });
        Ok(self)
    }
    /// Return a copy with structured failed-replica records attached.
    ///
    /// # Errors
    /// Returns an error for missing ensemble metadata or invalid replica indices.
    pub fn with_failed_replicas(mut self, failures: Vec<FailedReplica>) -> FitResult<Self> {
        let ensemble = self.ensemble.as_mut().ok_or_else(|| {
            FitError::Artifact("failed replicas require an attached ensemble".to_owned())
        })?;
        let mut indices = std::collections::HashSet::new();
        if let Some(duplicate) = failures
            .iter()
            .find(|failure| !indices.insert(failure.index))
        {
            return Err(FitError::Artifact(format!(
                "duplicate failed replica index {}",
                duplicate.index
            )));
        }
        let replica_count = ensemble
            .draws
            .len()
            .checked_add(failures.len())
            .ok_or_else(|| {
                FitError::Artifact("replica count overflows platform limits".to_owned())
            })?;
        if let Some(failure) = failures
            .iter()
            .find(|failure| failure.index >= replica_count)
        {
            return Err(FitError::Artifact(format!(
                "failed replica index {} is outside the reconstructed sequence",
                failure.index
            )));
        }
        let draw_ids: Vec<_> = (0..replica_count)
            .filter(|index| !indices.contains(index))
            .map(|index| index as u64)
            .collect();
        if (ensemble.bootstrap_seed.is_some()
            || ensemble
                .draw_ids
                .iter()
                .copied()
                .ne(0..ensemble.draws.len() as u64))
            && ensemble.draw_ids != draw_ids
        {
            return Err(FitError::Artifact(
                "failed replica indices disagree with the saved draw identifiers".into(),
            ));
        }
        ensemble.draw_ids = draw_ids;
        ensemble.failures = failures;
        Ok(self)
    }

    /// Bind after exact structure and unique-name schema validation.
    ///
    /// # Errors
    /// Returns an error when artifact and likelihood identities or parameters differ.
    pub fn bind(&self, likelihood: &laddu_likelihood::Likelihood) -> FitResult<BoundFitState> {
        if !self.strong_compatibility || !likelihood.artifact_compatibility_is_strong() {
            return Err(FitError::Artifact(
                "unidentified custom component prevents strong compatibility binding".to_owned(),
            ));
        }
        if self.artifact_kind != "laddu.fit"
            || self.schema_version != 1
            || self.fingerprint_version != 1
        {
            return Err(FitError::Artifact(
                "unsupported artifact kind or schema version".to_owned(),
            ));
        }
        let target_names = likelihood
            .params()
            .free_params()
            .iter()
            .map(|id| {
                likelihood
                    .params()
                    .name(*id)
                    .unwrap_or("<invalid>")
                    .to_owned()
            })
            .collect::<Vec<_>>();
        let mut artifact_names = std::collections::HashSet::new();
        if let Some(duplicate) = self
            .parameter_names
            .iter()
            .find(|name| !artifact_names.insert((*name).clone()))
        {
            return Err(FitError::Artifact(format!(
                "artifact parameter `{duplicate}` is duplicated"
            )));
        }
        let missing = target_names
            .iter()
            .filter(|name| !artifact_names.contains(*name))
            .cloned()
            .collect::<Vec<_>>();
        let added = self
            .parameter_names
            .iter()
            .filter(|name| !target_names.contains(name))
            .cloned()
            .collect::<Vec<_>>();
        if !missing.is_empty() || !added.is_empty() {
            return Err(FitError::Artifact(format!(
                "parameter schema differs; missing={missing:?}, added_or_renamed={added:?}"
            )));
        }
        if self.likelihood_fingerprint != likelihood.artifact_fingerprint_v1() {
            return Err(FitError::Artifact(
                "likelihood structural fingerprint differs".to_owned(),
            ));
        }
        let mut values = Vec::with_capacity(target_names.len());
        for name in &target_names {
            let matches = self
                .parameter_names
                .iter()
                .enumerate()
                .filter(|(_, candidate)| *candidate == name)
                .collect::<Vec<_>>();
            if matches.len() != 1 {
                return Err(FitError::Artifact(format!(
                    "parameter `{name}` is missing or duplicated"
                )));
            }
            values.push(self.values[matches[0].0]);
        }
        if target_names.len() != self.parameter_names.len() {
            return Err(FitError::Artifact(
                "artifact has added or renamed parameters".to_owned(),
            ));
        }
        Ok(BoundFitState {
            parameter_names: target_names,
            values,
            objective: self.objective,
            information_criteria: self.information_criteria,
            outcome: self.outcome,
            migration: Vec::new(),
        })
    }

    /// Bind with an explicit one-to-one artifact-name to target-name migration.
    ///
    /// # Errors
    /// Returns an error for incompatible identities or invalid parameter mapping.
    ///
    /// # Panics
    /// Panics only if validated target coverage becomes inconsistent internally.
    pub fn bind_with_parameter_map(
        &self,
        likelihood: &laddu_likelihood::Likelihood,
        mapping: &std::collections::HashMap<String, String>,
    ) -> FitResult<BoundFitState> {
        if !self.strong_compatibility || !likelihood.artifact_compatibility_is_strong() {
            return Err(FitError::Artifact(
                "unidentified custom component prevents migrated binding".to_owned(),
            ));
        }
        let target_names = likelihood
            .params()
            .free_params()
            .iter()
            .map(|id| {
                likelihood
                    .params()
                    .name(*id)
                    .unwrap_or("<invalid>")
                    .to_owned()
            })
            .collect::<Vec<_>>();
        if mapping.len() != self.parameter_names.len()
            || mapping
                .keys()
                .any(|name| !self.parameter_names.contains(name))
        {
            return Err(FitError::Artifact(
                "parameter migration must map every artifact name exactly once".to_owned(),
            ));
        }
        let targets = mapping
            .values()
            .cloned()
            .collect::<std::collections::HashSet<_>>();
        if targets.len() != mapping.len()
            || targets.len() != target_names.len()
            || targets.iter().any(|name| !target_names.contains(name))
        {
            return Err(FitError::Artifact(
                "parameter migration targets must be unique and cover the target schema".to_owned(),
            ));
        }
        let target_to_artifact = mapping
            .iter()
            .map(|(artifact, target)| (target.clone(), artifact.clone()))
            .collect::<std::collections::HashMap<_, _>>();
        if self.likelihood_fingerprint
            != likelihood.artifact_fingerprint_v1_with_parameter_map(&target_to_artifact)
        {
            return Err(FitError::Artifact(
                "likelihood structural fingerprint differs after parameter migration".to_owned(),
            ));
        }
        let mut values = Vec::with_capacity(target_names.len());
        for target in &target_names {
            let source = mapping
                .iter()
                .find_map(|(source, candidate)| (candidate == target).then_some(source))
                .expect("validated target coverage");
            let index = self
                .parameter_names
                .iter()
                .position(|name| name == source)
                .expect("validated source coverage");
            values.push(self.values[index]);
        }
        let mut migration = mapping
            .iter()
            .map(|(source, target)| (source.clone(), target.clone()))
            .collect::<Vec<_>>();
        migration.sort();
        Ok(BoundFitState {
            parameter_names: target_names,
            values,
            objective: self.objective,
            information_criteria: self.information_criteria,
            outcome: self.outcome,
            migration,
        })
    }
}

/// One failed replica retained without event data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailedReplica {
    /// Replica index in the requested sequence.
    pub index: usize,
    /// Deterministic reconstruction seed, when applicable.
    pub seed: Option<u64>,
    /// Structured failure message.
    pub message: String,
}

/// Ordered parameter draws and pairing identity stored in an artifact.
#[derive(Clone, Debug)]
pub struct FitEnsembleArtifact {
    source_id: u64,
    parameter_names: Vec<String>,
    draws: Vec<Vec<f64>>,
    draw_ids: Vec<u64>,
    bootstrap_seed: Option<u64>,
    bootstrap_population: Option<BTreeMap<String, u64>>,
    requires_external_datasets: bool,
    failures: Vec<FailedReplica>,
}
impl FitEnsembleArtifact {
    /// Correlation identity retained for paired arithmetic.
    pub const fn source_id(&self) -> u64 {
        self.source_id
    }
    /// Draw-column names.
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }
    /// Ordered successful parameter rows.
    pub fn draws(&self) -> &[Vec<f64>] {
        &self.draws
    }
    /// Stable ordered draw identifiers.
    pub fn draw_ids(&self) -> &[u64] {
        &self.draw_ids
    }
    /// Base deterministic bootstrap seed.
    pub const fn bootstrap_seed(&self) -> Option<u64> {
        self.bootstrap_seed
    }
    /// Whether arbitrary replica datasets must be supplied externally.
    pub const fn requires_external_datasets(&self) -> bool {
        self.requires_external_datasets
    }
    /// Failed replica records.
    pub fn failures(&self) -> &[FailedReplica] {
        &self.failures
    }
    /// Rebuild a parameter-only ensemble with the original source identity.
    ///
    /// # Errors
    /// Returns an error if saved draw metadata is invalid.
    pub fn to_parameter_ensemble(&self) -> FitResult<laddu_likelihood::Ensemble> {
        laddu_likelihood::Ensemble::with_source_id(
            self.parameter_names.clone(),
            self.draws.clone(),
            self.source_id,
        )
        .and_then(|ensemble| ensemble.with_draw_ids(self.draw_ids.clone()))
        .map_err(FitError::from)
    }
    /// Reconstruct deterministic bootstrap replicas against a compatible likelihood.
    ///
    /// # Errors
    /// Returns an error for incompatible replica metadata or likelihood state.
    pub fn to_ensemble_for(
        &self,
        likelihood: &std::sync::Arc<laddu_likelihood::Likelihood>,
    ) -> FitResult<laddu_likelihood::Ensemble> {
        if self.requires_external_datasets {
            return Err(FitError::Artifact(
                "ensemble requires caller-supplied external replica datasets".to_owned(),
            ));
        }
        let Some(seed) = self.bootstrap_seed else {
            return self.to_parameter_ensemble();
        };
        let population = self.bootstrap_population.as_ref().ok_or_else(|| {
            FitError::Artifact(
                "bootstrap population is missing, so only parameter draws can be restored".into(),
            )
        })?;
        self.to_parameter_ensemble()?
            .restore_bootstrap(likelihood, seed, population)
            .map_err(FitError::from)
    }
}

/// Fit values validated and reordered for one reconstructed likelihood.
#[derive(Clone, Debug)]
pub struct BoundFitState {
    parameter_names: Vec<String>,
    values: Vec<f64>,
    objective: f64,
    information_criteria: Option<StoredInformationCriteria>,
    outcome: FitOutcome,
    migration: Vec<(String, String)>,
}

/// Passive snapshot component registry that preserves shared fit-artifact identity.
#[derive(Clone, Debug, Default)]
pub struct AnalysisSnapshot {
    fits: std::collections::HashMap<String, std::sync::Arc<FitArtifact>>,
}
impl AnalysisSnapshot {
    /// Create an empty passive snapshot.
    pub fn new() -> Self {
        Self::default()
    }
    /// Insert one artifact object under a unique path.
    ///
    /// # Errors
    /// Returns an error for invalid or duplicate paths.
    pub fn insert_fit(
        &mut self,
        path: impl Into<String>,
        artifact: std::sync::Arc<FitArtifact>,
    ) -> FitResult<()> {
        let path = path.into();
        if path.is_empty() || path.contains("..") {
            return Err(FitError::Artifact(format!(
                "invalid snapshot object path `{path}`"
            )));
        }
        if self.fits.contains_key(&path) {
            return Err(FitError::Artifact(format!(
                "duplicate snapshot object path `{path}`"
            )));
        }
        self.fits.insert(path, artifact);
        Ok(())
    }
    /// Add another path referencing the exact same artifact object.
    ///
    /// # Errors
    /// Returns an error if the source path is absent or the alias is invalid.
    pub fn alias_fit(&mut self, path: impl Into<String>, existing: &str) -> FitResult<()> {
        let artifact = self.fits.get(existing).cloned().ok_or_else(|| {
            FitError::Artifact(format!("snapshot fit path `{existing}` is missing"))
        })?;
        self.insert_fit(path, artifact)
    }
    /// Resolve an embedded artifact without binding or evaluation.
    pub fn fit(&self, path: &str) -> Option<&std::sync::Arc<FitArtifact>> {
        self.fits.get(path)
    }

    /// Return sorted embedded fit paths.
    pub fn fit_paths(&self) -> Vec<&str> {
        let mut paths = self.fits.keys().map(String::as_str).collect::<Vec<_>>();
        paths.sort_unstable();
        paths
    }

    /// Save a passive snapshot with each shared artifact embedded once.
    ///
    /// # Errors
    /// Returns an error for artifact serialization or filesystem failure.
    ///
    /// # Panics
    /// Panics only if a path returned by this snapshot is absent from its map.
    pub fn save(&self, path: impl AsRef<std::path::Path>, overwrite: bool) -> FitResult<()> {
        use std::io::Write;
        let mut artifact_ids = std::collections::HashMap::<usize, usize>::new();
        let mut artifacts = Vec::<Vec<u8>>::new();
        let mut entries = Vec::new();
        for object_path in self.fit_paths() {
            let artifact = self.fits.get(object_path).expect("path came from map");
            let pointer = std::sync::Arc::as_ptr(artifact) as usize;
            let artifact_id = if let Some(id) = artifact_ids.get(&pointer) {
                *id
            } else {
                let id = artifacts.len();
                let temporary = unique_temporary_path("embedded-fit");
                artifact.save(&temporary, false)?;
                let bytes = std::fs::read(&temporary).map_err(|error| {
                    FitError::Artifact(format!("embedded artifact read failed: {error}"))
                });
                let _ = std::fs::remove_file(&temporary);
                artifacts.push(bytes?);
                artifact_ids.insert(pointer, id);
                id
            };
            entries.push(SnapshotEntry {
                path: object_path.to_owned(),
                artifact_id,
            });
        }
        let manifest = SnapshotManifest {
            kind: "laddu.analysis-snapshot".to_owned(),
            schema_version: 1,
            entries,
            artifacts: artifacts
                .iter()
                .map(|bytes| SnapshotArtifact {
                    byte_length: bytes.len(),
                    checksum: payload_checksum(bytes),
                })
                .collect(),
        };
        let manifest = serde_json::to_vec_pretty(&manifest).map_err(|error| {
            FitError::Artifact(format!("snapshot manifest serialization failed: {error}"))
        })?;
        let destination = path.as_ref();
        if destination.exists() && !overwrite {
            return Err(FitError::Artifact(format!(
                "snapshot already exists: {}",
                destination.display()
            )));
        }
        let temporary = unique_sibling_path(destination, "snapshot");
        let result = (|| -> FitResult<()> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)
                .map_err(|error| FitError::Artifact(format!("snapshot create failed: {error}")))?;
            file.write_all(b"LADDUSNAPSHOT\n")
                .and_then(|_| file.write_all(&(manifest.len() as u64).to_le_bytes()))
                .and_then(|_| file.write_all(&manifest))
                .map_err(|error| FitError::Artifact(format!("snapshot write failed: {error}")))?;
            for bytes in &artifacts {
                file.write_all(bytes).map_err(|error| {
                    FitError::Artifact(format!("embedded artifact write failed: {error}"))
                })?;
            }
            file.sync_all()
                .map_err(|error| FitError::Artifact(format!("snapshot sync failed: {error}")))?;
            publish_temporary(&temporary, destination, overwrite, "snapshot")
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        result
    }

    /// Load a passive snapshot and preserve aliases to shared artifact objects.
    ///
    /// # Errors
    /// Returns an error for invalid snapshot data or filesystem failure.
    ///
    /// # Panics
    /// Panics only if a checked fixed-width header has the wrong length internally.
    pub fn load(path: impl AsRef<std::path::Path>) -> FitResult<Self> {
        const MAX: usize = 256 * 1024 * 1024;
        let bytes = std::fs::read(path.as_ref())
            .map_err(|error| FitError::Artifact(format!("snapshot read failed: {error}")))?;
        if bytes.len() > MAX || !bytes.starts_with(b"LADDUSNAPSHOT\n") {
            return Err(FitError::Artifact(
                "invalid or oversized analysis snapshot".to_owned(),
            ));
        }
        let mut cursor = b"LADDUSNAPSHOT\n".len();
        let length_bytes: [u8; 8] = bytes
            .get(cursor..cursor + 8)
            .ok_or_else(|| FitError::Artifact("truncated snapshot header".to_owned()))?
            .try_into()
            .expect("checked length");
        cursor += 8;
        let manifest_length = usize::try_from(u64::from_le_bytes(length_bytes))
            .map_err(|_| FitError::Artifact("snapshot manifest is too large".to_owned()))?;
        let manifest_end = cursor
            .checked_add(manifest_length)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| FitError::Artifact("truncated snapshot manifest".to_owned()))?;
        let manifest: SnapshotManifest = serde_json::from_slice(&bytes[cursor..manifest_end])
            .map_err(|error| FitError::Artifact(format!("invalid snapshot manifest: {error}")))?;
        if manifest.kind != "laddu.analysis-snapshot" || manifest.schema_version != 1 {
            return Err(FitError::Artifact(
                "unsupported analysis snapshot schema".to_owned(),
            ));
        }
        cursor = manifest_end;
        let first_paths = manifest.entries.iter().fold(
            std::collections::HashMap::<usize, &str>::new(),
            |mut paths, entry| {
                paths.entry(entry.artifact_id).or_insert(&entry.path);
                paths
            },
        );
        let mut artifacts = Vec::with_capacity(manifest.artifacts.len());
        for (artifact_id, embedded) in manifest.artifacts.iter().enumerate() {
            let object_path = first_paths
                .get(&artifact_id)
                .copied()
                .unwrap_or("<unreferenced>");
            let end = cursor
                .checked_add(embedded.byte_length)
                .filter(|end| *end <= bytes.len())
                .ok_or_else(|| {
                    FitError::Artifact(format!(
                        "snapshot path `{object_path}` has a truncated embedded artifact"
                    ))
                })?;
            let archive = &bytes[cursor..end];
            cursor = end;
            if payload_checksum(archive) != embedded.checksum {
                return Err(FitError::Artifact(format!(
                    "snapshot path `{object_path}` embedded artifact checksum mismatch"
                )));
            }
            let temporary = unique_temporary_path("embedded-fit-load");
            std::fs::write(&temporary, archive).map_err(|error| {
                FitError::Artifact(format!("embedded artifact staging failed: {error}"))
            })?;
            let artifact = FitArtifact::load(&temporary);
            let _ = std::fs::remove_file(&temporary);
            artifacts.push(std::sync::Arc::new(artifact.map_err(|error| {
                FitError::Artifact(format!(
                    "snapshot path `{object_path}` embedded artifact: {error}"
                ))
            })?));
        }
        if cursor != bytes.len() {
            return Err(FitError::Artifact(
                "snapshot contains undeclared trailing bytes".to_owned(),
            ));
        }
        let mut snapshot = Self::new();
        for entry in manifest.entries {
            let artifact = artifacts.get(entry.artifact_id).cloned().ok_or_else(|| {
                FitError::Artifact(format!(
                    "snapshot path `{}` references a missing artifact",
                    entry.path
                ))
            })?;
            snapshot.insert_fit(entry.path, artifact)?;
        }
        Ok(snapshot)
    }
}

#[derive(Serialize, Deserialize)]
struct SnapshotManifest {
    kind: String,
    schema_version: u32,
    entries: Vec<SnapshotEntry>,
    artifacts: Vec<SnapshotArtifact>,
}
#[derive(Serialize, Deserialize)]
struct SnapshotEntry {
    path: String,
    artifact_id: usize,
}
#[derive(Serialize, Deserialize)]
struct SnapshotArtifact {
    byte_length: usize,
    checksum: String,
}

#[derive(Serialize, Deserialize)]
struct ArtifactManifest {
    artifact_kind: String,
    schema_version: u32,
    laddu_version: String,
    fingerprint_version: u32,
    likelihood_fingerprint: String,
    parameter_names: Vec<String>,
    objective: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    information_criteria: Option<StoredInformationCriteria>,
    outcome: String,
    terminal_message: String,
    diagnostics: [usize; 3],
    payloads: Vec<PayloadManifest>,
    ensemble: Option<EnsembleManifest>,
    #[serde(default)]
    strong_compatibility: bool,
}
#[derive(Serialize, Deserialize)]
struct EnsembleManifest {
    source_id: u64,
    parameter_names: Vec<String>,
    draw_ids: Vec<u64>,
    bootstrap_seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bootstrap_population: Option<BTreeMap<String, u64>>,
    requires_external_datasets: bool,
    failures: Vec<(usize, Option<u64>, String)>,
}
#[derive(Serialize, Deserialize)]
struct PayloadManifest {
    role: String,
    dtype: String,
    shape: Vec<usize>,
    byte_length: usize,
    checksum: String,
}

fn decode_artifact_manifest(bytes: &[u8]) -> FitResult<ArtifactManifest> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| FitError::Artifact(format!("malformed manifest: {error}")))?;
    let version = value
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| FitError::Artifact("manifest has no schema version".to_owned()))?;
    match version {
        1 => serde_json::from_value(value)
            .map_err(|error| FitError::Artifact(format!("malformed v1 manifest: {error}"))),
        _ => Err(FitError::Artifact(format!(
            "unsupported fit artifact schema version {version}"
        ))),
    }
}

fn payload_checksum(bytes: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    format!("{hash:016x}")
}
fn unique_temporary_path(label: &str) -> std::path::PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("laddu-{label}-{}-{nonce}", std::process::id()))
}
fn unique_sibling_path(path: &std::path::Path, label: &str) -> std::path::PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    path.with_extension(format!("laddu-{label}-{}-{nonce}", std::process::id()))
}
fn publish_temporary(
    temporary: &std::path::Path,
    destination: &std::path::Path,
    overwrite: bool,
    label: &str,
) -> FitResult<()> {
    if overwrite {
        std::fs::rename(temporary, destination)
            .map_err(|error| FitError::Artifact(format!("atomic {label} rename failed: {error}")))
    } else {
        std::fs::hard_link(temporary, destination).map_err(|error| {
            FitError::Artifact(format!("atomic {label} create failed: {error}"))
        })?;
        std::fs::remove_file(temporary).map_err(|error| {
            FitError::Artifact(format!("temporary {label} cleanup failed: {error}"))
        })
    }
}
fn encode_f64(values: impl IntoIterator<Item = f64>) -> Vec<u8> {
    values.into_iter().flat_map(f64::to_le_bytes).collect()
}
fn decode_f64(bytes: &[u8], role: &str) -> FitResult<Vec<f64>> {
    let (chunks, remainder) = bytes.as_chunks::<8>();
    if !remainder.is_empty() {
        return Err(FitError::Artifact(format!(
            "payload `{role}` has invalid byte length"
        )));
    }
    Ok(chunks.iter().copied().map(f64::from_le_bytes).collect())
}

impl FitArtifact {
    /// Save one passive manifest-plus-binary archive with an atomic rename.
    ///
    /// # Errors
    /// Returns an error for invalid artifact data or filesystem failure.
    pub fn save(&self, path: impl AsRef<std::path::Path>, overwrite: bool) -> FitResult<()> {
        use std::io::Write;
        let path = path.as_ref();
        if path.exists() && !overwrite {
            return Err(FitError::Artifact(format!(
                "artifact already exists: {}",
                path.display()
            )));
        }
        let mut payloads = Vec::<(PayloadManifest, Vec<u8>)>::new();
        let mut add = |role: &str, shape: Vec<usize>, bytes: Vec<u8>| {
            payloads.push((
                PayloadManifest {
                    role: role.to_owned(),
                    dtype: "<f8".to_owned(),
                    shape,
                    byte_length: bytes.len(),
                    checksum: payload_checksum(&bytes),
                },
                bytes,
            ))
        };
        add(
            "central_parameters",
            vec![self.values.len()],
            encode_f64(self.values.iter().copied()),
        );
        if let Some(covariance) = &self.covariance {
            add(
                "covariance",
                vec![covariance.len(), covariance.len()],
                encode_f64(covariance.iter().flatten().copied()),
            );
        }
        if let Some(errors) = &self.standard_errors {
            add(
                "standard_errors",
                vec![errors.len()],
                encode_f64(errors.iter().copied()),
            );
        }
        if let Some(ensemble) = &self.ensemble {
            add(
                "ensemble_draws",
                vec![ensemble.draws.len(), ensemble.parameter_names.len()],
                encode_f64(ensemble.draws.iter().flatten().copied()),
            );
        }
        let manifest = ArtifactManifest {
            artifact_kind: self.artifact_kind.clone(),
            schema_version: self.schema_version,
            laddu_version: self.laddu_version.clone(),
            fingerprint_version: self.fingerprint_version,
            likelihood_fingerprint: self.likelihood_fingerprint.clone(),
            parameter_names: self.parameter_names.clone(),
            objective: self.objective,
            information_criteria: self.information_criteria,
            outcome: match self.outcome {
                FitOutcome::Converged => "converged",
                FitOutcome::NotConverged => "not_converged",
            }
            .to_owned(),
            terminal_message: self.terminal_message.clone(),
            diagnostics: [
                self.diagnostics.function_evaluations,
                self.diagnostics.gradient_evaluations,
                self.diagnostics.hessian_evaluations,
            ],
            payloads: payloads
                .iter()
                .map(|(entry, _)| PayloadManifest {
                    role: entry.role.clone(),
                    dtype: entry.dtype.clone(),
                    shape: entry.shape.clone(),
                    byte_length: entry.byte_length,
                    checksum: entry.checksum.clone(),
                })
                .collect(),
            ensemble: self.ensemble.as_ref().map(|ensemble| EnsembleManifest {
                source_id: ensemble.source_id,
                parameter_names: ensemble.parameter_names.clone(),
                draw_ids: ensemble.draw_ids.clone(),
                bootstrap_seed: ensemble.bootstrap_seed,
                bootstrap_population: ensemble.bootstrap_population.clone(),
                requires_external_datasets: ensemble.requires_external_datasets,
                failures: ensemble
                    .failures
                    .iter()
                    .map(|failure| (failure.index, failure.seed, failure.message.clone()))
                    .collect(),
            }),
            strong_compatibility: self.strong_compatibility,
        };
        let manifest = serde_json::to_vec_pretty(&manifest).map_err(|error| {
            FitError::Artifact(format!("manifest serialization failed: {error}"))
        })?;
        static TEMPORARY_COUNTER: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let nonce = TEMPORARY_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let temporary = path.with_extension(format!("laddu-tmp-{}-{nonce}", std::process::id()));
        let result = (|| -> FitResult<()> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)
                .map_err(|error| {
                    FitError::Artifact(format!("temporary artifact creation failed: {error}"))
                })?;
            file.write_all(b"LADDUFIT\n")
                .and_then(|_| file.write_all(&(manifest.len() as u64).to_le_bytes()))
                .and_then(|_| file.write_all(&manifest))
                .map_err(|error| FitError::Artifact(format!("artifact write failed: {error}")))?;
            for (_, bytes) in &payloads {
                file.write_all(bytes).map_err(|error| {
                    FitError::Artifact(format!("artifact payload write failed: {error}"))
                })?;
            }
            file.sync_all()
                .map_err(|error| FitError::Artifact(format!("artifact sync failed: {error}")))?;
            if overwrite {
                std::fs::rename(&temporary, path).map_err(|error| {
                    FitError::Artifact(format!("atomic artifact rename failed: {error}"))
                })
            } else {
                std::fs::hard_link(&temporary, path).map_err(|error| {
                    FitError::Artifact(format!("atomic artifact create failed: {error}"))
                })?;
                std::fs::remove_file(&temporary).map_err(|error| {
                    FitError::Artifact(format!("temporary artifact cleanup failed: {error}"))
                })
            }
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        result
    }

    /// Load and validate a passive archive without constructing a likelihood.
    ///
    /// # Errors
    /// Returns an error for invalid archive contents or filesystem failure.
    ///
    /// # Panics
    /// Panics only if a checked fixed-width header has the wrong length internally.
    pub fn load(path: impl AsRef<std::path::Path>) -> FitResult<Self> {
        use std::io::Read;
        const MAX: u64 = 256 * 1024 * 1024;
        let mut file = std::fs::File::open(path.as_ref())
            .map_err(|error| FitError::Artifact(format!("artifact open failed: {error}")))?;
        let size = file
            .metadata()
            .map_err(|error| FitError::Artifact(error.to_string()))?
            .len();
        if size > MAX {
            return Err(FitError::Artifact(format!(
                "artifact size {size} exceeds supported maximum {MAX}"
            )));
        }
        let mut bytes = Vec::with_capacity(size as usize);
        file.read_to_end(&mut bytes)
            .map_err(|error| FitError::Artifact(format!("artifact read failed: {error}")))?;
        if bytes.len() < 17 || &bytes[..9] != b"LADDUFIT\n" {
            return Err(FitError::Artifact(
                "invalid or truncated artifact header".to_owned(),
            ));
        }
        let manifest_len =
            u64::from_le_bytes(bytes[9..17].try_into().expect("header length")) as usize;
        let manifest_end = 17usize
            .checked_add(manifest_len)
            .ok_or_else(|| FitError::Artifact("manifest length overflow".to_owned()))?;
        if manifest_end > bytes.len() {
            return Err(FitError::Artifact("truncated artifact manifest".to_owned()));
        }
        let manifest = decode_artifact_manifest(&bytes[17..manifest_end])?;
        if manifest.artifact_kind != "laddu.fit"
            || manifest.schema_version != 1
            || manifest.fingerprint_version != 1
        {
            return Err(FitError::Artifact(format!(
                "unsupported artifact kind/version: {}/{} (supported laddu.fit/1)",
                manifest.artifact_kind, manifest.schema_version
            )));
        }
        let mut cursor = manifest_end;
        let mut values = None;
        let mut covariance = None;
        let mut standard_errors = None;
        let mut ensemble_draws = None;
        let mut roles = std::collections::HashSet::new();
        let parameter_count = manifest.parameter_names.len();
        for entry in &manifest.payloads {
            if !roles.insert(&entry.role) {
                return Err(FitError::Artifact(format!(
                    "duplicate payload role `{}`",
                    entry.role
                )));
            }
            if entry.dtype != "<f8" {
                return Err(FitError::Artifact(format!(
                    "payload `{}` has unsupported dtype {}",
                    entry.role, entry.dtype
                )));
            }
            let elements = entry
                .shape
                .iter()
                .try_fold(1usize, |total, value| total.checked_mul(*value))
                .ok_or_else(|| {
                    FitError::Artifact(format!("payload `{}` shape overflows", entry.role))
                })?;
            if elements.checked_mul(8) != Some(entry.byte_length) {
                return Err(FitError::Artifact(format!(
                    "payload `{}` shape and byte length disagree",
                    entry.role
                )));
            }
            let shape_is_valid = match entry.role.as_str() {
                "central_parameters" | "standard_errors" => {
                    entry.shape.as_slice() == [parameter_count]
                }
                "covariance" => entry.shape.as_slice() == [parameter_count, parameter_count],
                "ensemble_draws" => {
                    let Some(metadata) = manifest.ensemble.as_ref() else {
                        return Err(FitError::Artifact(
                            "ensemble draw payload has no metadata".to_owned(),
                        ));
                    };
                    entry.shape.len() == 2
                        && entry.shape[1] > 0
                        && entry.shape[0] == metadata.draw_ids.len()
                        && entry.shape[1] == metadata.parameter_names.len()
                }
                _ => false,
            };
            if !shape_is_valid {
                return Err(FitError::Artifact(format!(
                    "payload `{}` has an invalid scientific shape {:?}",
                    entry.role, entry.shape
                )));
            }
            let end = cursor.checked_add(entry.byte_length).ok_or_else(|| {
                FitError::Artifact(format!("payload `{}` length overflows", entry.role))
            })?;
            if end > bytes.len() {
                return Err(FitError::Artifact(format!(
                    "payload `{}` is truncated",
                    entry.role
                )));
            }
            let payload = &bytes[cursor..end];
            cursor = end;
            if payload_checksum(payload) != entry.checksum {
                return Err(FitError::Artifact(format!(
                    "payload `{}` checksum mismatch",
                    entry.role
                )));
            }
            let decoded = decode_f64(payload, &entry.role)?;
            match entry.role.as_str() {
                "central_parameters" => values = Some(decoded),
                "covariance" => {
                    covariance = Some(
                        decoded
                            .chunks(entry.shape[1])
                            .map(<[f64]>::to_vec)
                            .collect(),
                    )
                }
                "standard_errors" => standard_errors = Some(decoded),
                "ensemble_draws" => ensemble_draws = Some((entry.shape.clone(), decoded)),
                _ => unreachable!("payload roles were validated above"),
            }
        }
        if cursor != bytes.len() {
            return Err(FitError::Artifact(
                "archive contains undeclared trailing bytes".to_owned(),
            ));
        }
        let values = values
            .ok_or_else(|| FitError::Artifact("missing central_parameters payload".to_owned()))?;
        if values.len() != manifest.parameter_names.len() {
            return Err(FitError::Artifact(
                "parameter names and values differ in length".to_owned(),
            ));
        }
        let mut names = std::collections::HashSet::new();
        if let Some(name) = manifest
            .parameter_names
            .iter()
            .find(|name| !names.insert((*name).clone()))
        {
            return Err(FitError::Artifact(format!(
                "duplicate parameter name `{name}`"
            )));
        }
        let ensemble = match manifest.ensemble {
            Some(metadata) => {
                let (shape, flat) = ensemble_draws.ok_or_else(|| {
                    FitError::Artifact("ensemble metadata has no draw payload".to_owned())
                })?;
                if shape.len() != 2
                    || shape[1] != metadata.parameter_names.len()
                    || shape[0] != metadata.draw_ids.len()
                {
                    return Err(FitError::Artifact(
                        "ensemble draw shape or identity count differs".to_owned(),
                    ));
                }
                if metadata.parameter_names != manifest.parameter_names {
                    return Err(FitError::Artifact(
                        "ensemble parameter schema differs from the artifact".to_owned(),
                    ));
                }
                let failed_ids = metadata
                    .failures
                    .iter()
                    .map(|(index, _, _)| *index as u64)
                    .collect::<std::collections::HashSet<_>>();
                let replica_count = metadata
                    .draw_ids
                    .len()
                    .checked_add(failed_ids.len())
                    .ok_or_else(|| FitError::Artifact("replica count overflows".to_owned()))?;
                let mut observed_ids = metadata.draw_ids.clone();
                observed_ids.extend(failed_ids.iter().copied());
                observed_ids.sort_unstable();
                if failed_ids.len() != metadata.failures.len()
                    || metadata.draw_ids.windows(2).any(|ids| ids[0] >= ids[1])
                    || observed_ids.windows(2).any(|ids| ids[0] == ids[1])
                    || (!failed_ids.is_empty()
                        && observed_ids
                            .iter()
                            .enumerate()
                            .any(|(index, id)| *id != index as u64))
                    || observed_ids.len() != replica_count
                {
                    return Err(FitError::Artifact(
                        "replica identifiers are missing, duplicated, or reordered".to_owned(),
                    ));
                }
                let draws = if shape[1] == 0 {
                    vec![Vec::new(); shape[0]]
                } else {
                    flat.chunks_exact(shape[1]).map(<[f64]>::to_vec).collect()
                };
                Some(FitEnsembleArtifact {
                    source_id: metadata.source_id,
                    parameter_names: metadata.parameter_names,
                    draws,
                    draw_ids: metadata.draw_ids,
                    bootstrap_seed: metadata.bootstrap_seed,
                    bootstrap_population: metadata.bootstrap_population,
                    requires_external_datasets: metadata.requires_external_datasets,
                    failures: metadata
                        .failures
                        .into_iter()
                        .map(|(index, seed, message)| FailedReplica {
                            index,
                            seed,
                            message,
                        })
                        .collect(),
                })
            }
            None if ensemble_draws.is_some() => {
                return Err(FitError::Artifact(
                    "ensemble draw payload has no metadata".to_owned(),
                ));
            }
            None => None,
        };
        Ok(Self {
            artifact_kind: manifest.artifact_kind,
            schema_version: manifest.schema_version,
            laddu_version: manifest.laddu_version,
            fingerprint_version: manifest.fingerprint_version,
            likelihood_fingerprint: manifest.likelihood_fingerprint,
            parameter_names: manifest.parameter_names,
            values,
            objective: manifest.objective,
            information_criteria: manifest.information_criteria,
            outcome: if manifest.outcome == "converged" {
                FitOutcome::Converged
            } else if manifest.outcome == "not_converged" {
                FitOutcome::NotConverged
            } else {
                return Err(FitError::Artifact(format!(
                    "unknown terminal outcome `{}`",
                    manifest.outcome
                )));
            },
            terminal_message: manifest.terminal_message,
            diagnostics: FitDiagnostics {
                function_evaluations: manifest.diagnostics[0],
                gradient_evaluations: manifest.diagnostics[1],
                hessian_evaluations: manifest.diagnostics[2],
            },
            covariance,
            standard_errors,
            ensemble,
            strong_compatibility: manifest.strong_compatibility,
        })
    }
}
impl BoundFitState {
    /// Target likelihood's canonical parameter names.
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }
    /// Values reordered for the target likelihood.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    /// Preserved objective value.
    pub const fn objective(&self) -> f64 {
        self.objective
    }
    /// Preserved information criteria and inputs from the original fit, when available.
    pub fn information_criteria(&self) -> Option<InformationCriteria> {
        self.information_criteria?.inputs(self.values.len())
    }
    /// Preserved Akaike information criterion from the original fit, when available.
    pub fn aic(&self) -> Option<f64> {
        self.information_criteria?.aic(self.values.len())
    }
    /// Preserved Bayesian information criterion from the original fit, when available.
    pub fn bic(&self) -> Option<f64> {
        self.information_criteria?.bic(self.values.len())
    }
    /// Preserved terminal outcome.
    pub const fn outcome(&self) -> FitOutcome {
        self.outcome
    }
    /// Explicit parameter migrations applied while binding.
    pub fn migration(&self) -> &[(String, String)] {
        &self.migration
    }
}

/// Scalar-generic ganesh view of a `laddu` objective.
#[derive(Clone, Copy, Debug)]
pub struct FitProblem<'a, O: ?Sized, T = f64, B = ganesh::NalgebraProvider> {
    objective: &'a O,
    _numeric: PhantomData<(T, B)>,
}

/// Canonicalize optimizer-produced periodic coordinates and evaluate the objective.
///
/// # Errors
/// Returns an error for malformed coordinates or an invalid objective.
pub fn validate_endpoint<O: Objective + ?Sized>(
    objective: &O,
    free: &[f64],
) -> FitResult<(Vec<f64>, f64)> {
    let values = canonical_endpoint(objective, free)?;
    let value = finite_objective(objective.value(&values)?)?;
    Ok((values, value))
}

fn canonical_endpoint<O: Objective + ?Sized>(objective: &O, free: &[f64]) -> FitResult<Vec<f64>> {
    let layout = objective.parameter_layout();
    let values = layout
        .wrap_periodic_free_values(free)
        .map_err(LikelihoodError::from)?;
    layout.validate_free_values_classified(&values)?;
    Ok(values)
}

fn finite_objective(value: f64) -> FitResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(FitError::NonFiniteObjective(value))
    }
}

/// Adam-oriented adapter that draws reproducible event batches.
///
/// ganesh asks for the value and gradient separately. This adapter caches the
/// paired stochastic evaluation so both requests see exactly the same rows.
/// A gradient consumes the cached pair, allowing a fresh batch even if the
/// next update leaves the parameter vector unchanged.
#[derive(Debug)]
pub struct StochasticFitProblem<'a, O: ?Sized, T = f64, B = ganesh::NalgebraProvider> {
    objective: &'a O,
    fraction: f64,
    next_seed: AtomicU64,
    cache: Mutex<Option<(Vec<f64>, LikelihoodEvaluation)>>,
    _numeric: PhantomData<(T, B)>,
}

impl<'a, O: StochasticObjective + ?Sized, T, B> StochasticFitProblem<'a, O, T, B> {
    /// Create a stochastic adapter that samples `fraction` of events per evaluation.
    ///
    /// `seed` initializes the deterministic sequence of batch seeds.
    ///
    /// # Errors
    ///
    /// Returns [`FitError`] when `fraction` is outside `(0, 1]`.
    pub fn new(objective: &'a O, fraction: f64, seed: u64) -> FitResult<Self> {
        if !(fraction > 0.0 && fraction <= 1.0) {
            return Err(LikelihoodError::InvalidBatchFraction(fraction).into());
        }
        Ok(Self {
            objective,
            fraction,
            next_seed: AtomicU64::new(seed),
            cache: Mutex::new(None),
            _numeric: PhantomData,
        })
    }

    /// Return the adapted stochastic objective.
    pub const fn objective(&self) -> &'a O {
        self.objective
    }

    /// Return free parameter names in optimizer-vector order.
    pub fn parameter_names(&self) -> Vec<String> {
        FitProblem::<O, T, B>::new(self.objective).parameter_names()
    }

    /// Convert user-facing `f64` values to the backend vector type.
    pub fn vector(&self, values: &[f64]) -> Vector<T, B>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        FitProblem::<O, T, B>::new(self.objective).vector(values)
    }

    /// Build the parameter transform for minimizers without native bounds.
    ///
    /// # Errors
    ///
    /// Returns [`FitError`] when parameter scaling or bound metadata cannot be
    /// represented by the optimizer transform.
    pub fn minimizer_transform(&self) -> FitResult<Box<dyn Transform<T, B>>>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        FitProblem::<O, T, B>::new(self.objective).minimizer_transform()
    }

    /// Build the parameter transform for minimizers that enforce native bounds.
    ///
    /// # Errors
    ///
    /// Returns [`FitError`] when parameter scaling or periodic metadata cannot
    /// be represented by the optimizer transform.
    pub fn native_transform(&self) -> FitResult<Box<dyn Transform<T, B>>>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        FitProblem::<O, T, B>::new(self.objective).native_transform()
    }

    /// Return native optimizer bounds in transformed coordinates.
    pub fn native_bounds(&self) -> Vec<(T, T)>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        FitProblem::<O, T, B>::new(self.objective).native_bounds()
    }

    fn external(&self, x: &Vector<T, B>) -> FitResult<Vec<f64>>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        (0..x.len())
            .map(|index| x.get(index).to_f64().ok_or(FitError::ScalarConversion))
            .collect()
    }

    fn evaluation(&self, x: &Vector<T, B>, consume: bool) -> FitResult<LikelihoodEvaluation>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        let external = self.external(x)?;
        let mut cache = self.cache.lock();
        if let Some((_, evaluation)) = cache.as_ref().filter(|(cached, _)| cached == &external) {
            let evaluation = evaluation.clone();
            if consume {
                *cache = None;
            }
            return Ok(evaluation);
        }
        let seed = self.next_seed.fetch_add(1, Ordering::Relaxed);
        let evaluation =
            self.objective
                .stochastic_value_gradient(&external, self.fraction, seed)?;
        *cache = if consume {
            None
        } else {
            Some((external, evaluation.clone()))
        };
        Ok(evaluation)
    }
}

impl<O, T, B> CostFunction<T, B, (), FitError> for StochasticFitProblem<'_, O, T, B>
where
    O: StochasticObjective + ?Sized,
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn evaluate(&self, x: &Vector<T, B>, _args: &()) -> FitResult<T> {
        Ok(T::literal(self.evaluation(x, false)?.value()))
    }
}

impl<O, T, B> Gradient<T, B, (), FitError> for StochasticFitProblem<'_, O, T, B>
where
    O: StochasticObjective + ?Sized,
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn gradient(&self, x: &Vector<T, B>, _args: &()) -> FitResult<Vector<T, B>> {
        Ok(Vector::from_vec(
            self.evaluation(x, true)?
                .gradient()
                .iter()
                .copied()
                .map(T::literal)
                .collect(),
        ))
    }

    fn evaluate_with_gradient(&self, x: &Vector<T, B>, _args: &()) -> FitResult<(T, Vector<T, B>)> {
        let evaluation = self.evaluation(x, true)?;
        Ok((
            T::literal(evaluation.value()),
            Vector::from_vec(
                evaluation
                    .gradient()
                    .iter()
                    .copied()
                    .map(T::literal)
                    .collect(),
            ),
        ))
    }
}

impl<'a, O: Objective + ?Sized, T, B> FitProblem<'a, O, T, B> {
    /// Adapt an objective to ganesh's scalar-generic optimization traits.
    pub const fn new(objective: &'a O) -> Self {
        Self {
            objective,
            _numeric: PhantomData,
        }
    }

    /// Return the adapted objective.
    pub const fn objective(&self) -> &'a O {
        self.objective
    }

    /// Convert user-facing f64 parameter values to this problem's ganesh scalar.
    pub fn vector(&self, values: &[f64]) -> Vector<T, B>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        Vector::from_vec(values.iter().copied().map(T::literal).collect())
    }

    /// Return free parameter names in optimizer-vector order.
    pub fn parameter_names(&self) -> Vec<String> {
        self.objective
            .parameter_layout()
            .free_parameters()
            .map(|parameter| parameter.name().to_owned())
            .collect()
    }

    /// Build the metadata transform for minimizers without native bounds.
    /// Scaling, periodic wrapping, and smooth bounds are applied automatically.
    ///
    /// # Errors
    ///
    /// Returns [`FitError`] when parameter scaling, bounds, or periodic
    /// metadata cannot form a valid transform.
    pub fn minimizer_transform(&self) -> FitResult<Box<dyn Transform<T, B>>>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        Ok(
            minimizer_transform(self.objective.parameter_layout(), true)?
                .unwrap_or_else(|| Box::new(IdentityTransform)),
        )
    }

    /// Build the metadata transform for algorithms with native bounds, such as
    /// L-BFGS-B. Bounds themselves are returned by [`Self::native_bounds`].
    ///
    /// # Errors
    ///
    /// Returns [`FitError`] when parameter scaling or periodic metadata cannot
    /// form a valid transform.
    pub fn native_transform(&self) -> FitResult<Box<dyn Transform<T, B>>>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        Ok(
            minimizer_transform(self.objective.parameter_layout(), false)?
                .unwrap_or_else(|| Box::new(IdentityTransform)),
        )
    }

    /// Native optimizer bounds in the coordinates produced by
    /// [`Self::native_transform`]. Periodic parameters are deliberately
    /// unbounded in optimizer space.
    pub fn native_bounds(&self) -> Vec<(T, T)>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        let layout = self.objective.parameter_layout();
        if let Ok(Some(scale)) = native_scale_transform::<T, B>(layout)
            && let Some(bounds) = scale.internal_bounds()
        {
            return bounds.to_vec();
        }
        // Preserve the infallible accessor for unscaled parameters and
        // invalid scale metadata. native_transform reports invalid metadata.
        layout
            .free_parameters()
            .map(|parameter| {
                let (lower, upper) = external_box_bounds::<f64>(parameter);
                let scale = parameter.scale().unwrap_or(1.0);
                (T::literal(lower / scale), T::literal(upper / scale))
            })
            .collect()
    }

    /// Build the only metadata transform that is posterior-safe without a
    /// Jacobian correction: linear scaling (whose Jacobian is constant).
    /// Bounds are enforced by [`LogDensity::log_density`] as support, and
    /// periodic values remain in their single canonical domain.
    ///
    /// # Errors
    ///
    /// Returns [`FitError`] when parameter scale metadata cannot form a valid
    /// linear transform.
    pub fn sampler_transform(&self) -> FitResult<Box<dyn Transform<T, B>>>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        Ok(match scale_transform(self.objective.parameter_layout())? {
            Some(scale) => Box::new(scale),
            None => Box::new(IdentityTransform),
        })
    }

    fn external(&self, x: &Vector<T, B>) -> FitResult<Vec<f64>>
    where
        T: RealScalar,
        B: LinearAlgebra<T>,
    {
        (0..x.len())
            .map(|index| x.get(index).to_f64().ok_or(FitError::ScalarConversion))
            .collect()
    }
}

impl<O, T, B> CostFunction<T, B, (), FitError> for FitProblem<'_, O, T, B>
where
    O: Objective + ?Sized,
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn evaluate(&self, x: &Vector<T, B>, _args: &()) -> FitResult<T> {
        Ok(T::literal(self.objective.value(&self.external(x)?)?))
    }

    fn is_recoverable_trial_error(&self, error: &FitError) -> bool {
        error.is_objective_domain()
    }
}

impl<O, T, B> Gradient<T, B, (), FitError> for FitProblem<'_, O, T, B>
where
    O: Objective + ?Sized,
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn gradient(&self, x: &Vector<T, B>, _args: &()) -> FitResult<Vector<T, B>> {
        let evaluation = self.objective.value_gradient(&self.external(x)?)?;
        Ok(Vector::from_vec(
            evaluation
                .gradient()
                .iter()
                .copied()
                .map(T::literal)
                .collect(),
        ))
    }

    fn evaluate_with_gradient(&self, x: &Vector<T, B>, _args: &()) -> FitResult<(T, Vector<T, B>)> {
        let evaluation = self.objective.value_gradient(&self.external(x)?)?;
        Ok((
            T::literal(evaluation.value()),
            Vector::from_vec(
                evaluation
                    .gradient()
                    .iter()
                    .copied()
                    .map(T::literal)
                    .collect(),
            ),
        ))
    }
}

impl<O, T, B> LogDensity<T, B, (), FitError> for FitProblem<'_, O, T, B>
where
    O: Objective + ?Sized,
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn log_density(&self, x: &Vector<T, B>, _args: &()) -> FitResult<T> {
        let external = self.external(x)?;
        if self
            .objective
            .parameter_layout()
            .validate_free_values(&external)
            .is_err()
        {
            return Ok(-T::infinity());
        }
        Ok(T::literal(-0.5 * self.objective.value(&external)?))
    }
}

impl<O, T, B> DifferentiableLogDensity<T, B, (), FitError> for FitProblem<'_, O, T, B>
where
    O: Objective + ?Sized,
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn log_density_with_gradient(&self, x: &Vector<T, B>, _: &()) -> FitResult<(T, Vector<T, B>)> {
        let external = self.external(x)?;
        if self
            .objective
            .parameter_layout()
            .validate_free_values(&external)
            .is_err()
        {
            return Ok((-T::infinity(), Vector::zeros(x.len())));
        }
        let evaluation = self.objective.value_gradient(&external)?;
        Ok((
            T::literal(-0.5 * evaluation.value()),
            Vector::from_vec(
                evaluation
                    .gradient()
                    .iter()
                    .map(|&gradient| T::literal(-0.5 * gradient))
                    .collect(),
            ),
        ))
    }
}

impl<O, T, B> BatchCostFunction<T, B, (), FitError> for FitProblem<'_, O, T, B>
where
    O: Objective + ?Sized,
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    fn evaluate_batch(
        &self,
        candidates: &[BatchCandidate<'_, T, B>],
        args: &(),
    ) -> FitResult<Vec<BatchScore<T>>> {
        candidates
            .iter()
            .map(|candidate| {
                let fx = match self.evaluate(candidate.x, args) {
                    Ok(value) => value,
                    Err(error) if error.is_objective_domain() => T::infinity(),
                    Err(error) => return Err(error),
                };
                Ok(BatchScore {
                    id: candidate.id,
                    fx,
                })
            })
            .collect()
    }
}

fn append_transform<T, B, X>(
    current: Option<Box<dyn Transform<T, B>>>,
    next: X,
) -> Option<Box<dyn Transform<T, B>>>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
    X: Transform<T, B> + 'static,
{
    Some(match current {
        Some(current) => Box::new(current.then(next)),
        None => Box::new(next),
    })
}

fn external_box_bounds<T: RealScalar>(parameter: &Parameter) -> (T, T) {
    if parameter.is_periodic() {
        (T::literal(f64::NEG_INFINITY), T::infinity())
    } else {
        (
            T::literal(parameter.bounds_spec().min.unwrap_or(f64::NEG_INFINITY)),
            T::literal(parameter.bounds_spec().max.unwrap_or(f64::INFINITY)),
        )
    }
}

fn scale_transform<T, B>(layout: &ParamLayout) -> FitResult<Option<ScaleTransform<T, B>>>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    let parameters = layout.free_parameters().collect::<Vec<_>>();
    if parameters
        .iter()
        .all(|parameter| parameter.scale().is_none())
    {
        return Ok(None);
    }
    let scales = parameters
        .into_iter()
        .map(|parameter| T::literal(parameter.scale().unwrap_or(1.0)));
    Ok(Some(ScaleTransform::from_parameter_scales(scales)?))
}

fn native_scale_transform<T, B>(layout: &ParamLayout) -> FitResult<Option<ScaleTransform<T, B>>>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    let Some(scale) = scale_transform(layout)? else {
        return Ok(None);
    };
    let bounds = layout.free_parameters().map(external_box_bounds::<T>);
    Ok(Some(scale.with_external_bounds(bounds)?))
}

fn minimizer_transform<T, B>(
    layout: &ParamLayout,
    include_bounds: bool,
) -> FitResult<Option<Box<dyn Transform<T, B>>>>
where
    T: RealScalar,
    B: LinearAlgebra<T>,
{
    let parameters = layout.free_parameters().collect::<Vec<_>>();
    let scale = if include_bounds {
        scale_transform(layout)?
    } else {
        native_scale_transform(layout)?
    };
    let mut transform = scale.map(|scale| Box::new(scale) as Box<dyn Transform<T, B>>);

    if parameters.iter().any(|parameter| parameter.is_periodic()) {
        let intervals = parameters.iter().map(|parameter| {
            parameter
                .periodic_bounds()
                .map(|(min, max)| (T::literal(min), T::literal(max)))
        });
        transform = append_transform(transform, PeriodicTransform::<T, B>::new(intervals)?);
    }

    if include_bounds
        && parameters.iter().any(|parameter| {
            !parameter.is_periodic()
                && (parameter.bounds_spec().min.is_some() || parameter.bounds_spec().max.is_some())
        })
    {
        let bounds = parameters.into_iter().map(external_box_bounds::<T>);
        transform = append_transform(transform, GaneshBounds::<T, B>::new(bounds)?);
    }
    Ok(transform)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ganesh::{
        algorithms::{
            gradient::{Adam, AdamConfig, ConjugateGradientConfig, LBFGSB, LBFGSBConfig},
            mcmc::{AIES, AIESConfig, AIESInit, ESS, ESSConfig, ESSInit},
        },
        core::{Callbacks, MaxSteps},
        traits::{Algorithm, SupportsParameterNames},
    };
    use laddu_expr::parameters::Parameter;
    use laddu_likelihood::{LikelihoodEvaluation, LikelihoodResult};
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn information_criteria_sum_inputs_before_calculating_scores() {
        let left = InformationCriteria::new(10.0, 2, 12).unwrap();
        let right = InformationCriteria::new(20.0, 3, 8).unwrap();
        let empty = InformationCriteria::new(0.0, 0, 0).unwrap();
        let combined: InformationCriteria = [left, right, empty].into_iter().sum();

        assert_eq!(combined, left + right);
        assert_eq!(combined.data_objective(), 30.0);
        assert_eq!(combined.n_free_parameters(), 5);
        assert_eq!(combined.n_observations(), 20);
        assert_eq!(combined.aic(), Some(40.0));
        assert_eq!(combined.bic(), Some(30.0 + 5.0 * 20.0_f64.ln()));
        assert_eq!(empty.bic(), None);

        let too_many_observations = InformationCriteria::new(1.0, 1, usize::MAX).unwrap();
        assert_eq!(combined.checked_add(too_many_observations), None);
    }

    #[derive(Debug)]
    struct Quadratic {
        layout: ParamLayout,
    }

    impl Objective for Quadratic {
        fn parameter_layout(&self) -> &ParamLayout {
            &self.layout
        }

        fn value(&self, parameters: &[f64]) -> LikelihoodResult<f64> {
            Ok(parameters.iter().map(|value| value * value).sum())
        }

        fn value_gradient(&self, parameters: &[f64]) -> LikelihoodResult<LikelihoodEvaluation> {
            let value = self.value(parameters)?;
            let gradient = parameters.iter().map(|value| 2.0 * value).collect();
            Ok(LikelihoodEvaluation::new(value, gradient))
        }
    }

    #[test]
    fn adapter_is_native_in_both_precisions() {
        let objective = Quadratic {
            layout: ParamLayout::new([Parameter::free("x").with_initial(2.0)]).unwrap(),
        };
        let f64_problem = FitProblem::<_, f64>::new(&objective);
        let f32_problem = FitProblem::<_, f32>::new(&objective);
        assert_eq!(
            f64_problem
                .evaluate(&f64_problem.vector(&[2.0]), &())
                .unwrap(),
            4.0
        );
        assert_eq!(
            f32_problem
                .evaluate(&f32_problem.vector(&[2.0]), &())
                .unwrap(),
            4.0
        );
    }

    #[test]
    fn log_density_is_minus_half_the_likelihood_objective() {
        let objective = Quadratic {
            layout: ParamLayout::new([Parameter::free("x").with_initial(2.0)]).unwrap(),
        };
        let f64_problem = FitProblem::<_, f64>::new(&objective);
        let f32_problem = FitProblem::<_, f32>::new(&objective);
        assert_eq!(
            f64_problem
                .log_density(&f64_problem.vector(&[2.0]), &())
                .unwrap(),
            -2.0
        );
        assert_eq!(
            f32_problem
                .log_density(&f32_problem.vector(&[2.0]), &())
                .unwrap(),
            -2.0
        );
    }

    #[test]
    fn ensemble_samplers_are_native_in_both_precisions() {
        let objective = Quadratic {
            layout: ParamLayout::new([Parameter::free("x").with_initial(0.0)]).unwrap(),
        };

        let f32_problem = FitProblem::<_, f32>::new(&objective);
        let f32_walkers = [-0.3_f32, -0.1, 0.1, 0.3]
            .into_iter()
            .map(|value| Vector::from_vec(vec![value]))
            .collect::<Vec<_>>();
        let aies_config = AIESConfig::<f32>::default()
            .with_parameter_names(f32_problem.parameter_names())
            .with_transform(f32_problem.sampler_transform().unwrap());
        let aies = AIES::<f32>::new(Some(7))
            .process(
                &f32_problem,
                &(),
                AIESInit::new(f32_walkers.clone()).unwrap(),
                aies_config,
                Callbacks::empty().with_terminator(MaxSteps(4)),
            )
            .unwrap();
        assert_eq!(aies.dimension, (4, 5, 1));

        let ess_config = ESSConfig::<f32>::default()
            .with_parameter_names(f32_problem.parameter_names())
            .with_transform(f32_problem.sampler_transform().unwrap());
        let ess = ESS::<f32>::new(Some(11))
            .process(
                &f32_problem,
                &(),
                ESSInit::new(f32_walkers).unwrap(),
                ess_config,
                Callbacks::empty().with_terminator(MaxSteps(4)),
            )
            .unwrap();
        assert_eq!(ess.dimension, (4, 5, 1));

        let f64_problem = FitProblem::<_, f64>::new(&objective);
        let f64_walkers = [-0.3_f64, -0.1, 0.1, 0.3]
            .into_iter()
            .map(|value| Vector::from_vec(vec![value]))
            .collect::<Vec<_>>();
        let aies_config = AIESConfig::<f64>::default()
            .with_parameter_names(f64_problem.parameter_names())
            .with_transform(f64_problem.sampler_transform().unwrap());
        let aies = AIES::<f64>::new(Some(13))
            .process(
                &f64_problem,
                &(),
                AIESInit::new(f64_walkers.clone()).unwrap(),
                aies_config,
                Callbacks::empty().with_terminator(MaxSteps(4)),
            )
            .unwrap();
        assert_eq!(aies.dimension, (4, 5, 1));

        let ess_config = ESSConfig::<f64>::default()
            .with_parameter_names(f64_problem.parameter_names())
            .with_transform(f64_problem.sampler_transform().unwrap());
        let ess = ESS::<f64>::new(Some(17))
            .process(
                &f64_problem,
                &(),
                ESSInit::new(f64_walkers).unwrap(),
                ess_config,
                Callbacks::empty().with_terminator(MaxSteps(4)),
            )
            .unwrap();
        assert_eq!(ess.dimension, (4, 5, 1));
    }

    #[test]
    fn native_scale_preserves_closed_bounds_for_endpoint_validation() {
        let bound = 1e-12_f64;
        let scale = 0.00197;
        let objective = Quadratic {
            layout: ParamLayout::new([
                Parameter::free("lower")
                    .with_initial(0.2)
                    .with_bounds(bound, None)
                    .with_scale(scale),
                Parameter::free("upper")
                    .with_initial(-0.2)
                    .with_bounds(None, -bound)
                    .with_scale(scale),
            ])
            .unwrap(),
        };
        let problem = FitProblem::<_, f64>::new(&objective);
        let bounds = problem.native_bounds();
        let internal = problem.vector(&[bounds[0].0, bounds[1].1]);
        let uncorrected = ScaleTransform::<f64>::from_parameter_scales([scale; 2])
            .unwrap()
            .to_external(&internal);
        assert_eq!(
            uncorrected.to_vec(),
            [bound.next_down(), (-bound).next_up()]
        );
        let external = problem.native_transform().unwrap().to_external(&internal);
        let names = problem.parameter_names();
        let summary = MinimizationSummary {
            x: external,
            ..MinimizationSummary::default()
        };
        let result = MinimizationResult::from_objective(summary, &objective, &names).unwrap();
        assert_eq!(result.values(), &[bound, -bound]);
        assert_eq!(
            result.objective(),
            objective.value(&[bound, -bound]).unwrap()
        );

        let summary = MinimizationSummary {
            x: uncorrected,
            ..MinimizationSummary::default()
        };
        assert!(matches!(
            MinimizationResult::from_objective(summary, &objective, &names),
            Err(FitError::InvalidEndpoint(_))
        ));
    }

    #[test]
    fn exported_endpoint_wraps_the_periodic_upper_seam() {
        use std::f64::consts::PI;
        let objective = Quadratic {
            layout: ParamLayout::new([Parameter::free("phase")
                .with_bounds(-PI, PI)
                .with_periodic()])
            .unwrap(),
        };
        let summary = MinimizationSummary {
            x: Vector::from_vec(vec![PI]),
            ..MinimizationSummary::default()
        };
        let result =
            MinimizationResult::from_objective(summary, &objective, &["phase".to_owned()]).unwrap();
        assert_eq!(result.values(), &[-PI]);
        assert_eq!(result.objective(), objective.value(&[-PI]).unwrap());
        assert!(
            objective
                .parameter_layout()
                .validate_free_values(&[PI])
                .is_err()
        );
    }

    #[test]
    fn lbfgsb_accepts_mixed_bounded_and_periodic_parameters() {
        let objective = Quadratic {
            layout: ParamLayout::new([
                Parameter::free("magnitude")
                    .with_initial(0.5)
                    .with_scale(0.25)
                    .with_bounds(0.0, 2.0),
                Parameter::free("phase")
                    .with_initial(0.0)
                    .with_bounds(-std::f64::consts::PI, std::f64::consts::PI)
                    .with_periodic(),
            ])
            .unwrap(),
        };
        let problem = FitProblem::<_, f64>::new(&objective);

        let config = LBFGSBConfig::<f64>::default()
            .with_parameter_names(problem.parameter_names())
            .with_transform(problem.native_transform().unwrap())
            .unwrap()
            .with_bounds(problem.native_bounds())
            .unwrap();
        let result = LBFGSB::<f64>::default()
            .process(
                &problem,
                &(),
                problem.vector(&[0.5, 0.0]),
                config,
                LBFGSB::<f64>::default_callbacks().with_terminator(MaxSteps(20)),
            )
            .unwrap();
        assert!((0.0..=2.0).contains(&result.x.get(0)));
        assert!(result.x.get(1).abs() <= std::f64::consts::PI);
    }

    #[test]
    fn typed_configuration_preserves_custom_line_searches() {
        use ganesh::algorithms::line_search::HagerZhangLineSearch;

        let objective = Quadratic {
            layout: ParamLayout::new([Parameter::free("x").with_initial(1.0)]).unwrap(),
        };
        let problem = FitProblem::<_, f64>::new(&objective);
        let _config = ConjugateGradientConfig::<f64>::default()
            .with_line_search(HagerZhangLineSearch::<f64>::default())
            .with_parameter_names(problem.parameter_names())
            .with_transform(problem.minimizer_transform().unwrap());
    }

    #[derive(Debug)]
    struct StochasticQuadratic {
        inner: Quadratic,
        calls: AtomicUsize,
        seeds: Mutex<Vec<u64>>,
        noisy: bool,
    }

    impl Objective for StochasticQuadratic {
        fn parameter_layout(&self) -> &ParamLayout {
            self.inner.parameter_layout()
        }

        fn value(&self, parameters: &[f64]) -> LikelihoodResult<f64> {
            self.inner.value(parameters)
        }

        fn value_gradient(&self, parameters: &[f64]) -> LikelihoodResult<LikelihoodEvaluation> {
            self.inner.value_gradient(parameters)
        }
    }

    impl StochasticObjective for StochasticQuadratic {
        fn stochastic_value_gradient(
            &self,
            parameters: &[f64],
            _fraction: f64,
            seed: u64,
        ) -> LikelihoodResult<LikelihoodEvaluation> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.seeds.lock().push(seed);
            let center = if self.noisy {
                if seed.is_multiple_of(2) { 0.25 } else { -0.25 }
            } else {
                0.0
            };
            Ok(LikelihoodEvaluation::new(
                parameters.iter().map(|x| (x - center).powi(2)).sum(),
                parameters.iter().map(|x| 2.0 * (x - center)).collect(),
            ))
        }
    }

    #[test]
    fn stochastic_adapter_pairs_value_and_gradient_on_one_batch() {
        let objective = StochasticQuadratic {
            inner: Quadratic {
                layout: ParamLayout::new([Parameter::free("x").with_initial(2.0)]).unwrap(),
            },
            calls: AtomicUsize::new(0),
            seeds: Mutex::new(Vec::new()),
            noisy: false,
        };
        let problem = StochasticFitProblem::<_, f64>::new(&objective, 0.5, 7).unwrap();
        let initial = problem.vector(&[2.0]);
        assert_eq!(problem.evaluate(&initial, &()).unwrap(), 4.0);
        assert_eq!(problem.gradient(&initial, &()).unwrap().get(0), 4.0);
        assert_eq!(objective.calls.load(Ordering::Relaxed), 1);
        // An unchanged point must still get a fresh batch on the next update.
        problem.gradient(&initial, &()).unwrap();
        assert_eq!(objective.calls.load(Ordering::Relaxed), 2);
        problem.evaluate_with_gradient(&initial, &()).unwrap();
        assert_eq!(objective.calls.load(Ordering::Relaxed), 3);

        let config = AdamConfig::<f64>::default()
            .with_parameter_names(problem.parameter_names())
            .with_transform(problem.minimizer_transform().unwrap());
        let result = Adam::<f64>::default()
            .process(
                &problem,
                &(),
                initial,
                config,
                Adam::<f64>::default_callbacks().with_terminator(MaxSteps(4)),
            )
            .unwrap();
        assert!(result.fx.is_finite());
    }

    #[test]
    fn adam_consumes_reproducible_noisy_gradients() {
        let run = || {
            let objective = StochasticQuadratic {
                inner: Quadratic {
                    layout: ParamLayout::new([Parameter::free("x").with_initial(2.0)]).unwrap(),
                },
                calls: AtomicUsize::new(0),
                seeds: Mutex::new(Vec::new()),
                noisy: true,
            };
            let problem = StochasticFitProblem::<_, f64>::new(&objective, 0.5, 7).unwrap();
            let result = Adam::<f64>::default()
                .process(
                    &problem,
                    &(),
                    problem.vector(&[2.0]),
                    AdamConfig::default().with_alpha(0.05).unwrap(),
                    Callbacks::empty().with_terminator(MaxSteps(200)),
                )
                .unwrap();
            let seeds = objective.seeds.lock().clone();
            assert!(seeds.len() > 200);
            assert!(seeds.windows(2).all(|pair| pair[1] == pair[0] + 1));
            assert!(result.x.get(0).abs() < 0.1);
            (result.x.to_vec(), seeds)
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn fit_adapter_reports_extended_likelihood_curvature() {
        #[derive(Debug)]
        struct RateFit(ParamLayout);

        impl Objective for RateFit {
            fn parameter_layout(&self) -> &ParamLayout {
                &self.0
            }

            fn value(&self, parameters: &[f64]) -> LikelihoodResult<f64> {
                let rate: f64 = parameters.iter().sum();
                Ok(2.0 * (rate - 4.0 * rate.ln()))
            }

            fn value_gradient(&self, parameters: &[f64]) -> LikelihoodResult<LikelihoodEvaluation> {
                let rate: f64 = parameters.iter().sum();
                let gradient = vec![2.0 * (1.0 - 4.0 / rate); parameters.len()];
                Ok(LikelihoodEvaluation::new(self.value(parameters)?, gradient))
            }
        }

        for names in [&["rate"][..], &["left", "right"][..]] {
            let layout = ParamLayout::new(names.iter().map(|&name| {
                Parameter::free(name)
                    .with_initial(1.0)
                    .with_bounds(Some(0.1), None)
            }))
            .unwrap();
            let objective = RateFit(layout);
            let problem = FitProblem::<_, f64>::new(&objective);
            let summary = LBFGSB::<f64>::default()
                .process_with_default_callbacks(
                    &problem,
                    &(),
                    vec![1.0; names.len()],
                    LBFGSBConfig::default()
                        .with_bounds(vec![(0.1, f64::INFINITY); names.len()])
                        .unwrap(),
                )
                .unwrap();
            let names = names
                .iter()
                .map(|name| (*name).to_owned())
                .collect::<Vec<_>>();
            let fit = MinimizationResult::from_objective(summary, &objective, &names).unwrap();
            let raw = fit.raw_ganesh_summary();
            assert!(fit.converged(), "{}", fit.terminal_message());
            assert!((fit.values().iter().sum::<f64>() - 4.0).abs() < 1e-5);
            assert_eq!(raw.uncertainty.rank(), Some(1));
            if names.len() == 1 {
                assert!((raw.covariance().unwrap().get(0, 0) - 2.0).abs() < 1e-4);
                assert!((fit.covariance().unwrap()[0][0] - 4.0).abs() < 1e-4);
                assert!((fit.standard_errors().unwrap()[0] - 2.0).abs() < 1e-5);
            } else {
                assert!(fit.covariance().is_none());
                assert!(fit.standard_errors().is_none());
                let ganesh::core::Uncertainty::RankDeficient {
                    unresolved_directions,
                    ..
                } = &raw.uncertainty
                else {
                    panic!("expected a rank-deficient fit")
                };
                assert_eq!(unresolved_directions.len(), 1);
                let null = &unresolved_directions[0];
                assert!((null.get(0) + null.get(1)).abs() < 1e-8);
            }
            println!(
                "{names:?}: values={:?}, rank={:?}, covariance={:?}, errors={:?}",
                fit.values(),
                raw.uncertainty.rank(),
                fit.covariance(),
                fit.standard_errors()
            );
        }
    }

    #[test]
    fn minimization_result_distinguishes_outcomes_and_optional_inference() {
        use ganesh::core::{EvalCounts, Matrix};
        use ganesh::traits::StatusMessage;

        let converged = MinimizationResult::from_ganesh(
            MinimizationSummary {
                bounds: None,
                parameter_names: Some(vec!["x".to_owned()]),
                message: StatusMessage::default().set_success_with_message("done"),
                x0: Vector::from_vec(vec![2.0]),
                x: Vector::from_vec(vec![1.0]),
                fx: 3.0,
                evals: EvalCounts::default(),
                uncertainty: ganesh::core::Uncertainty::Estimated {
                    covariance: Matrix::from_vec(1, 1, vec![0.25]),
                    standard_errors: Vector::from_vec(vec![0.5]),
                    eigenvalue_tolerance: 4.0 * f64::EPSILON,
                },
            },
            &[],
        );
        assert_eq!(converged.parameter_names(), ["x"]);
        assert_eq!(converged.values(), [1.0]);
        assert_eq!(converged.outcome(), FitOutcome::Converged);
        assert!(converged.converged());
        assert_eq!(converged.covariance(), Some(&[vec![0.5]][..]));
        assert_eq!(
            converged.standard_errors(),
            Some(&[0.5 * std::f64::consts::SQRT_2][..])
        );
        assert_eq!(
            converged
                .raw_ganesh_summary()
                .covariance()
                .unwrap()
                .get(0, 0),
            0.25
        );
        assert_eq!(converged.raw_ganesh_summary().fx, 3.0);

        let stopped = MinimizationResult::from_ganesh(
            MinimizationSummary {
                bounds: None,
                parameter_names: None,
                message: StatusMessage::default().set_custom("step limit"),
                x0: Vector::from_vec(vec![2.0]),
                x: Vector::from_vec(vec![1.5]),
                fx: 4.0,
                evals: EvalCounts::default(),
                uncertainty: ganesh::core::Uncertainty::NotRequested,
            },
            &["fallback".to_owned()],
        );
        assert_eq!(stopped.parameter_names(), ["fallback"]);
        assert_eq!(stopped.outcome(), FitOutcome::NotConverged);
        assert!(!stopped.converged());
        assert!(stopped.covariance().is_none());
        assert!(stopped.standard_errors().is_none());
    }
}
