use std::{
    collections::{HashMap, HashSet},
    fmt::Debug,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{LikelihoodError, LikelihoodResult};
use laddu_compile::{CompileError, CompiledModel, ReductionPlan};
use laddu_data::data::Dataset;
#[cfg(test)]
use laddu_expr::parameters::ParamError;
use laddu_expr::{
    Expr, ValueKind, event_scalar,
    parameters::{ParamId, ParamLayout, ParamRegistry, ParamValues},
};
#[cfg(test)]
use laddu_runtime::NormalizationMode;
use laddu_runtime::{
    Execution, PreparedDataset, PreparedModel, PreparedNormalization,
    PreparedNormalizationDiagnostics, RuntimeError,
};

mod bounded;
pub use bounded::{
    IntervalDerivativeOrder, LikelihoodBounds, LikelihoodBoundsError, LikelihoodDifferentialBounds,
    LikelihoodEnclosure, LikelihoodSearchBounds, LikelihoodSearchEnclosure,
};
mod residuals;
pub use residuals::{LikelihoodResiduals, ResidualEvaluation, ResidualTerm};

#[cfg(test)]
thread_local! {
    pub(crate) static TAGGED_PROJECTION_PREPARATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn rename_json_strings(value: &mut serde_json::Value, mapping: &HashMap<String, String>) {
    match value {
        serde_json::Value::String(text) => {
            if let Some(replacement) = mapping.get(text) {
                *text = replacement.clone();
            }
        }
        serde_json::Value::Array(values) => {
            for value in values {
                rename_json_strings(value, mapping);
            }
        }
        serde_json::Value::Object(values) => {
            for value in values.values_mut() {
                rename_json_strings(value, mapping);
            }
        }
        _ => {}
    }
}

fn model_artifact_identity(
    model: &CompiledModel,
    mapping: &HashMap<String, String>,
) -> Option<String> {
    let mut value = serde_json::to_value(model).ok()?;
    rename_json_strings(&mut value, mapping);
    serde_json::to_string(&value).ok()
}

/// Role of a prepared dataset within a likelihood term.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DatasetRole {
    /// Observed events entering the data contribution.
    Observed,
    /// Accepted Monte Carlo entering the normalization contribution.
    AcceptedMc,
}

/// Preparation diagnostics for one likelihood dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetDiagnostics {
    term: String,
    role: DatasetRole,
    stats: laddu_runtime::PreparedDatasetStats,
    precomputed_normalization: bool,
    normalization: Option<PreparedNormalizationDiagnostics>,
    source_traversals: u64,
}

impl DatasetDiagnostics {
    /// Returns the owning likelihood-term name.
    pub fn term(&self) -> &str {
        &self.term
    }

    /// Returns the dataset's role within the term.
    pub fn role(&self) -> DatasetRole {
        self.role
    }

    /// Returns the runtime preparation statistics.
    pub fn stats(&self) -> &laddu_runtime::PreparedDatasetStats {
        &self.stats
    }

    /// Returns whether accepted normalization uses compiler-native sufficient statistics.
    pub fn uses_precomputed_normalization(&self) -> bool {
        self.precomputed_normalization
    }

    /// Returns whether accepted normalization uses compiler-native statistics.
    ///
    /// This older name also returns `true` for linear and hybrid strategies.
    pub fn uses_quadratic_normalization(&self) -> bool {
        self.uses_precomputed_normalization()
    }

    /// Returns compiler-native normalization preparation diagnostics.
    pub fn normalization(&self) -> Option<&PreparedNormalizationDiagnostics> {
        self.normalization.as_ref()
    }

    /// Returns the number of source traversals opened through this dataset view.
    pub fn source_traversals(&self) -> u64 {
        self.source_traversals
    }
}

/// Snapshot of likelihood preparation and evaluation behavior.
#[derive(Clone, Debug, PartialEq)]
pub struct LikelihoodDiagnostics {
    datasets: Vec<DatasetDiagnostics>,
    objective_evaluations: u64,
    gradient_evaluations: u64,
    memory_decisions: Vec<laddu_runtime::MemoryDecision>,
}

impl LikelihoodDiagnostics {
    /// Returns prepared-dataset records in term and role order.
    pub fn datasets(&self) -> &[DatasetDiagnostics] {
        &self.datasets
    }

    /// Returns the number of value-only objective requests.
    pub fn objective_evaluations(&self) -> u64 {
        self.objective_evaluations
    }

    /// Returns the number of value-and-gradient objective requests.
    pub fn gradient_evaluations(&self) -> u64 {
        self.gradient_evaluations
    }

    /// Returns memory-planning decisions recorded by the execution.
    pub fn memory_decisions(&self) -> &[laddu_runtime::MemoryDecision] {
        &self.memory_decisions
    }
}

/// Stable, user-supplied name identifying a likelihood term.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LikelihoodName(String);

impl LikelihoodName {
    /// Creates a likelihood name.
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Returns the name as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A scalar likelihood value and its free-parameter gradient.
#[derive(Clone, Debug, PartialEq)]
pub struct LikelihoodEvaluation {
    value: f64,
    gradient: Vec<f64>,
}

impl LikelihoodEvaluation {
    /// Creates an evaluation from a value and gradient.
    pub fn new(value: f64, gradient: Vec<f64>) -> Self {
        Self { value, gradient }
    }

    /// Returns the objective value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Returns derivatives in free-parameter order.
    pub fn gradient(&self) -> &[f64] {
        &self.gradient
    }

    /// Consumes the evaluation and returns its value and gradient.
    pub fn into_parts(self) -> (f64, Vec<f64>) {
        (self.value, self.gradient)
    }
}

/// Backend-neutral differentiable objective over a stable free-parameter layout.
///
/// This object-safe interface is intended for downstream optimizers and
/// samplers. It deliberately does not prescribe parameter transforms,
/// minimization strategy, or result types.
pub trait Objective: Debug + Send + Sync {
    /// Returns the stable parameter layout used by objective vectors.
    fn parameter_layout(&self) -> &ParamLayout;
    /// Evaluates the objective at the supplied free-parameter vector.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the parameter vector is invalid or
    /// objective evaluation fails.
    fn value(&self, free_parameters: &[f64]) -> LikelihoodResult<f64>;
    /// Evaluates the objective and, when available, its data likelihood.
    ///
    /// # Errors
    /// Returns [`LikelihoodError`] when the objective cannot be evaluated.
    fn value_with_data_likelihood(
        &self,
        free_parameters: &[f64],
    ) -> LikelihoodResult<(f64, Option<DataLikelihood>)> {
        Ok((self.value(free_parameters)?, None))
    }
    /// Evaluates the objective and its gradient.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the parameter vector is invalid or
    /// objective or gradient evaluation fails.
    fn value_gradient(&self, free_parameters: &[f64]) -> LikelihoodResult<LikelihoodEvaluation>;
}

/// The observed-data contribution to a fit, for model comparison.
#[derive(Clone, Copy, Debug)]
pub struct DataLikelihood {
    /// The data likelihood in `-2 ln L` units, excluding regularization.
    pub value: f64,
    /// Observation count across contributing datasets and auxiliary measurements.
    pub observations: usize,
}

/// An objective that can provide an unbiased stochastic value and gradient.
///
/// The `seed` identifies one deterministic batch. Implementations must use the
/// same batch for the returned value and gradient.
pub trait StochasticObjective: Objective {
    /// Evaluates an unbiased stochastic objective and gradient on a deterministic batch.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the parameter vector or batch fraction
    /// is invalid, or stochastic evaluation fails.
    fn stochastic_value_gradient(
        &self,
        free_parameters: &[f64],
        fraction: f64,
        seed: u64,
    ) -> LikelihoodResult<LikelihoodEvaluation>;
}

/// A composable contribution to the `-2 ln L` objective.
///
/// Custom terms must return values and gradients in this convention. Built-in
/// regularizers use twice their negative-log weight to preserve relative strength.
pub trait LikelihoodTerm: Debug + Send + Sync {
    /// Returns the unique term name.
    fn name(&self) -> &str;

    /// Prepare an outward-rounded enclosure of this resolved term in global free-parameter order.
    ///
    /// # Errors
    /// Returns an error for terms without a certified enclosure or if preparation fails.
    fn prepare_bounds(&self) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        Err(LikelihoodBoundsError::UnsupportedTerm(
            self.name().to_owned(),
        ))
    }

    /// Optionally prepare repeated interval evaluation with rigorous derivative enclosures.
    ///
    /// # Errors
    /// Returns an error if the term cannot be prepared for interval evaluation.
    fn prepare_search_bounds(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        let bounds = self.prepare_bounds()?;
        Ok(Box::new(move |domain, _| {
            Ok(LikelihoodDifferentialBounds::value(bounds(domain)?))
        }))
    }

    /// Prepare a differentiable residual representation of this resolved term.
    ///
    /// # Errors
    /// Returns an error if this term lacks a residual formulation or cannot be prepared.
    fn prepare_residuals(&self, _execution: &Execution) -> LikelihoodResult<ResidualTerm<'_>> {
        Err(LikelihoodError::UnsupportedResidualTerm(
            self.name().to_owned(),
        ))
    }

    /// Stable built-in identity used by versioned fit-artifact binding.
    fn artifact_identity(&self) -> Option<String> {
        None
    }

    /// Stable identity after applying explicit target-name to artifact-name migration.
    fn artifact_identity_with_parameter_map(
        &self,
        _mapping: &HashMap<String, String>,
    ) -> Option<String> {
        self.artifact_identity()
    }

    /// Appends preparation diagnostics owned by this term.
    fn append_diagnostics(&self, _diagnostics: &mut Vec<DatasetDiagnostics>) {}

    /// Returns whether [`Self::bootstrap_clone`] preserves resolved preparation state.
    fn bootstrap_clone_is_prepared(&self) -> bool {
        false
    }

    /// Whether this term provides an explicit bootstrap namespace shared across models.
    ///
    /// Grouped terms use the original ensemble seed, independent of term order.
    fn bootstrap_uses_shared_seed(&self) -> bool {
        false
    }

    /// Clones this term while applying a deterministic Poisson bootstrap to
    /// its observed dataset.
    ///
    /// Terms without observed event data should return an ordinary clone.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the term cannot be cloned for a
    /// bootstrap replica.
    fn bootstrap_clone(&self, _seed: u64) -> LikelihoodResult<Box<dyn LikelihoodTerm>> {
        Err(LikelihoodError::Runtime(RuntimeError::InvalidShape {
            index: 0,
            message: format!("term `{}` does not support bootstrap cloning", self.name()),
        }))
    }

    /// Registers parameters required by this term.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameter definitions are invalid or
    /// conflict with previously registered definitions.
    fn register_params(&self, _registry: &mut ParamRegistry) -> LikelihoodResult<()> {
        Ok(())
    }

    /// Resolves the term against a global parameter layout and execution context.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when required parameters are missing or
    /// incompatible, or runtime preparation fails.
    fn resolve(
        &mut self,
        global_params: Arc<ParamLayout>,
        execution: &Execution,
    ) -> LikelihoodResult<()>;

    /// Evaluates this term's contribution in `-2 ln L` units.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters are incompatible or term
    /// evaluation fails.
    fn nll(&self, params: &ParamValues, execution: &Execution) -> LikelihoodResult<f64>;

    /// Adds this term's gradient to `gradient` and returns its objective contribution.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters or gradient length are
    /// incompatible, or value or derivative evaluation fails.
    fn nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        execution: &Execution,
    ) -> LikelihoodResult<f64> {
        let layout = params.layout();
        if gradient.len() != layout.n_free() {
            return Err(LikelihoodError::GradientLengthMismatch {
                expected: layout.n_free(),
                actual: gradient.len(),
            });
        }

        let value = self.nll(params, execution)?;
        for (free_index, id) in layout.free_params().iter().copied().enumerate() {
            let parameter = layout.spec(id)?;
            let free_id = layout
                .free_id(id)?
                .ok_or(LikelihoodError::ParameterLayoutMismatch)?;
            let center = params.get(id)?;
            let scale = center.abs().max(1.0);
            let base_step = f64::EPSILON.cbrt() * scale;
            let bounds = parameter.bounds_spec();
            let left_room = bounds
                .min
                .map_or(f64::INFINITY, |min| (center - min).max(0.0));
            let right_room = bounds
                .max
                .map_or(f64::INFINITY, |max| (max - center).max(0.0));

            let derivative = if left_room > 0.0 && right_room > 0.0 {
                let step = base_step.min(left_room).min(right_room);
                let mut plus = params.clone();
                let mut minus = params.clone();
                plus.set_free(free_id, center + step)?;
                minus.set_free(free_id, center - step)?;
                (self.nll(&plus, execution)? - self.nll(&minus, execution)?) / (2.0 * step)
            } else if right_room > 0.0 {
                let step = base_step.min(right_room);
                let mut plus = params.clone();
                plus.set_free(free_id, center + step)?;
                (self.nll(&plus, execution)? - value) / step
            } else if left_room > 0.0 {
                let step = base_step.min(left_room);
                let mut minus = params.clone();
                minus.set_free(free_id, center - step)?;
                (value - self.nll(&minus, execution)?) / step
            } else {
                0.0
            };
            gradient[free_index] += derivative;
        }
        Ok(value)
    }

    /// Evaluate a stochastic term contribution. Non-data terms remain exact by
    /// default; intensity terms override this to batch only observed events.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters, gradient length, or batch
    /// fraction are invalid, or evaluation fails.
    fn stochastic_nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        execution: &Execution,
        _fraction: f64,
        _seed: u64,
    ) -> LikelihoodResult<f64> {
        self.nll_with_gradient(params, gradient, execution)
    }

    /// Returns this term as an intensity term when supported.
    fn as_intensity(&self) -> Option<&NllTerm> {
        None
    }

    /// Returns the number of observations represented by the term, without applying event weights.
    /// `None` leaves the data contribution unspecified for model comparison.
    fn observation_count(&self) -> Option<usize> {
        Some(self.as_intensity()?.data().ok()?.stats().global_events())
    }

    /// Whether this contribution is excluded from the data likelihood.
    fn is_penalty(&self) -> bool {
        false
    }

    /// Reports whether this term determines an absolute expected event rate.
    ///
    /// Shape-only intensity terms leave their overall scale unconstrained.
    /// Extended intensity terms override this when their normalization is part
    /// of the objective.
    fn has_absolute_rate(&self) -> bool {
        false
    }

    /// Boxes this term for use in a heterogeneous [`Likelihood`].
    fn boxed(self) -> Box<dyn LikelihoodTerm>
    where
        Self: Sized + 'static,
    {
        Box::new(self)
    }
}

/// Accepted parameter representations for likelihood evaluation.
pub enum Parameters<'a> {
    /// Free values in the likelihood's parameter order.
    Slice(&'a [f64]),
    /// Fully resolved parameter values.
    ParamValues(&'a ParamValues),
}

impl<'a> From<&'a [f64]> for Parameters<'a> {
    fn from(val: &'a [f64]) -> Self {
        Self::Slice(val)
    }
}

impl<'a, const N: usize> From<&'a [f64; N]> for Parameters<'a> {
    fn from(val: &'a [f64; N]) -> Self {
        Self::Slice(val.as_slice())
    }
}

impl<'a> From<&'a Vec<f64>> for Parameters<'a> {
    fn from(value: &'a Vec<f64>) -> Self {
        Self::Slice(value.as_slice())
    }
}

impl<'a> From<&'a ParamValues> for Parameters<'a> {
    fn from(val: &'a ParamValues) -> Self {
        Self::ParamValues(val)
    }
}

/// A resolved collection of likelihood terms sharing one parameter layout.
#[derive(Debug)]
pub struct Likelihood {
    params: Arc<ParamLayout>,
    terms: Vec<Box<dyn LikelihoodTerm>>,
    execution: Execution,
    objective_evaluations: AtomicU64,
    gradient_evaluations: AtomicU64,
}

impl Likelihood {
    /// Construct a likelihood from terms of one concrete type.
    ///
    /// The terms are boxed internally, so the common case does not require a
    /// manual [`LikelihoodTerm::boxed`] call.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when term names or parameter definitions
    /// conflict, or a term cannot be resolved.
    pub fn new<T>(terms: impl IntoIterator<Item = T>) -> LikelihoodResult<Self>
    where
        T: LikelihoodTerm + 'static,
    {
        Self::with_execution(terms, &Execution::default())
    }

    /// Construct a likelihood containing heterogeneous, already boxed terms.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when term names or parameter definitions
    /// conflict, or a term cannot be resolved.
    pub fn new_boxed(
        terms: impl IntoIterator<Item = Box<dyn LikelihoodTerm>>,
    ) -> LikelihoodResult<Self> {
        Self::with_execution_boxed(terms, &Execution::default())
    }

    /// Constructs a likelihood with an explicit execution context.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when term names or parameter definitions
    /// conflict, or a term cannot be resolved for `execution`.
    pub fn with_execution<T>(
        terms: impl IntoIterator<Item = T>,
        execution: &Execution,
    ) -> LikelihoodResult<Self>
    where
        T: LikelihoodTerm + 'static,
    {
        Self::with_execution_boxed(
            terms
                .into_iter()
                .map(|term| Box::new(term) as Box<dyn LikelihoodTerm>),
            execution,
        )
    }

    /// Construct a heterogeneous likelihood using a borrowed execution setup.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when term names or parameter definitions
    /// conflict, or a term cannot be resolved for `execution`.
    pub fn with_execution_boxed(
        terms: impl IntoIterator<Item = Box<dyn LikelihoodTerm>>,
        execution: &Execution,
    ) -> LikelihoodResult<Self> {
        let mut terms: Vec<_> = terms.into_iter().collect();
        let mut names = HashSet::new();
        let mut registry = ParamRegistry::new();

        for term in &terms {
            if !names.insert(term.name().to_owned()) {
                return Err(LikelihoodError::DuplicateTermName(term.name().to_owned()));
            }
            term.register_params(&mut registry)?;
        }

        let params = Arc::new(registry.layout()?);
        for term in &mut terms {
            term.resolve(Arc::clone(&params), execution)?;
        }

        Ok(Self {
            params,
            terms,
            execution: execution.clone(),
            objective_evaluations: AtomicU64::new(0),
            gradient_evaluations: AtomicU64::new(0),
        })
    }

    /// Returns the global parameter layout.
    pub fn params(&self) -> &ParamLayout {
        &self.params
    }

    /// Return deterministic initial values in the order expected by [`Self::nll`].
    pub fn default_params(&self) -> Vec<f64> {
        self.params.initial_free_values()
    }

    /// Generate one value for each free parameter in objective-vector order.
    pub fn params_with(
        &self,
        value: impl FnMut(&laddu_expr::parameters::Parameter) -> f64,
    ) -> Vec<f64> {
        self.params.free_values_with(value)
    }

    /// Sample uniform initial ranges while preserving fixed and point-initialized parameters.
    pub fn sample_initial(&self, seed: u64) -> Vec<f64> {
        self.params.sample_initial(seed)
    }

    /// Rebuilds this likelihood with Poisson-bootstrapped observed datasets.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when a term cannot be bootstrap-cloned or
    /// the rebuilt likelihood cannot be prepared.
    pub fn bootstrap(&self, seed: u64) -> LikelihoodResult<Self> {
        let clones_are_prepared = self
            .terms
            .iter()
            .all(|term| term.bootstrap_clone_is_prepared());
        let terms = self
            .terms
            .iter()
            .enumerate()
            .map(|(index, term)| {
                let term_seed = if term.bootstrap_uses_shared_seed() {
                    seed
                } else {
                    seed.wrapping_add((index as u64).wrapping_mul(0x9E3779B97F4A7C15))
                };
                term.bootstrap_clone(term_seed)
            })
            .collect::<LikelihoodResult<Vec<_>>>()?;
        if clones_are_prepared {
            Ok(Self {
                params: Arc::clone(&self.params),
                terms,
                execution: self.execution.clone(),
                objective_evaluations: AtomicU64::new(0),
                gradient_evaluations: AtomicU64::new(0),
            })
        } else {
            Self::with_execution_boxed(terms, &self.execution)
        }
    }

    /// Returns the resolved likelihood terms.
    pub fn terms(&self) -> &[Box<dyn LikelihoodTerm>] {
        &self.terms
    }

    /// Returns the execution context used by the likelihood.
    pub fn execution(&self) -> &Execution {
        &self.execution
    }

    /// Version-one structural fingerprint excluding all event data.
    pub fn artifact_fingerprint_v1(&self) -> String {
        self.artifact_fingerprint_v1_with_parameter_map(&HashMap::new())
    }

    /// Version-one structural fingerprint after explicit parameter-name normalization.
    ///
    /// # Panics
    /// Panics if an internal parameter definition cannot be serialized as JSON.
    pub fn artifact_fingerprint_v1_with_parameter_map(
        &self,
        mapping: &HashMap<String, String>,
    ) -> String {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut feed = |text: &str| {
            for byte in text.as_bytes() {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
            hash ^= 0xff;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        };
        let mut terms = self
            .terms
            .iter()
            .map(|term| {
                term.artifact_identity_with_parameter_map(mapping)
                    .unwrap_or_else(|| format!("unidentified:{}", term.name()))
            })
            .collect::<Vec<_>>();
        terms.sort();
        for term in terms {
            feed(&term);
        }
        let mut parameters = self
            .params
            .specs()
            .iter()
            .map(|parameter| {
                let mut value = serde_json::to_value(parameter)
                    .expect("parameter definitions are JSON serializable");
                rename_json_strings(&mut value, mapping);
                serde_json::to_string(&value).expect("JSON value serialization cannot fail")
            })
            .collect::<Vec<_>>();
        parameters.sort();
        for parameter in parameters {
            feed(&parameter);
        }
        format!("{hash:016x}")
    }

    /// Whether every objective component supplied a stable artifact identity.
    pub fn artifact_compatibility_is_strong(&self) -> bool {
        self.terms
            .iter()
            .all(|term| term.artifact_identity().is_some())
    }

    /// Returns a snapshot of preparation and objective-evaluation diagnostics.
    pub fn diagnostics(&self) -> LikelihoodDiagnostics {
        let mut datasets = Vec::new();
        for term in &self.terms {
            term.append_diagnostics(&mut datasets);
        }
        LikelihoodDiagnostics {
            datasets,
            objective_evaluations: self.objective_evaluations.load(Ordering::Relaxed),
            gradient_evaluations: self.gradient_evaluations.load(Ordering::Relaxed),
            memory_decisions: self.execution.memory_decisions(),
        }
    }

    /// Evaluate the `-2 ln L` objective from free values in [`Self::params`] order.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters have the wrong layout or
    /// length, violate bounds, or a term cannot be evaluated.
    pub fn nll<'a>(&self, parameters: impl Into<Parameters<'a>>) -> LikelihoodResult<f64> {
        let params = match parameters.into() {
            Parameters::Slice(free) => &self.params.values(free)?,
            Parameters::ParamValues(param_values) => param_values,
        };
        self.nll_values(params)
    }

    fn nll_values(&self, params: &ParamValues) -> LikelihoodResult<f64> {
        self.sum_nll_terms(params, |_, _| {})
    }

    fn sum_nll_terms(
        &self,
        params: &ParamValues,
        mut visit: impl FnMut(&dyn LikelihoodTerm, f64),
    ) -> LikelihoodResult<f64> {
        self.objective_evaluations.fetch_add(1, Ordering::Relaxed);
        check_params(&self.params, params)?;
        self.terms.iter().try_fold(0.0, |sum, term| {
            let value = term.nll(params, &self.execution)?;
            visit(term.as_ref(), value);
            Ok(sum + value)
        })
    }

    /// Evaluates `-2 ln L` and its gradient from free or resolved parameter values.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters are invalid or a term's
    /// value or gradient cannot be evaluated.
    pub fn nll_with_gradient<'a>(
        &self,
        parameters: impl Into<Parameters<'a>>,
    ) -> LikelihoodResult<LikelihoodEvaluation> {
        let params = match parameters.into() {
            Parameters::Slice(free) => &self.params.values(free)?,
            Parameters::ParamValues(param_values) => param_values,
        };
        self.nll_with_gradient_values(params)
    }

    fn nll_with_gradient_values(
        &self,
        params: &ParamValues,
    ) -> LikelihoodResult<LikelihoodEvaluation> {
        self.gradient_evaluations.fetch_add(1, Ordering::Relaxed);
        check_params(&self.params, params)?;
        let mut gradient = vec![0.0; self.params.n_free()];
        let value = self.terms.iter().try_fold(0.0, |sum, term| {
            Ok::<_, LikelihoodError>(
                sum + term.nll_with_gradient(params, &mut gradient, &self.execution)?,
            )
        })?;
        Ok(LikelihoodEvaluation { value, gradient })
    }

    /// Evaluates an unbiased stochastic `-2 ln L` objective and gradient.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when `fraction` is outside `(0, 1]`,
    /// parameters are invalid, or stochastic term evaluation fails.
    pub fn stochastic_nll_with_gradient(
        &self,
        free_parameters: &[f64],
        fraction: f64,
        seed: u64,
    ) -> LikelihoodResult<LikelihoodEvaluation> {
        self.gradient_evaluations.fetch_add(1, Ordering::Relaxed);
        if !(fraction > 0.0 && fraction <= 1.0) {
            return Err(LikelihoodError::InvalidBatchFraction(fraction));
        }
        let params = self.params.values(free_parameters)?;
        let mut gradient = vec![0.0; self.params.n_free()];
        let value = self
            .terms
            .iter()
            .enumerate()
            .try_fold(0.0, |sum, (term_index, term)| {
                let term_seed =
                    seed.wrapping_add((term_index as u64).wrapping_mul(0x9E3779B97F4A7C15));
                Ok::<_, LikelihoodError>(
                    sum + term.stochastic_nll_with_gradient(
                        &params,
                        &mut gradient,
                        &self.execution,
                        fraction,
                        term_seed,
                    )?,
                )
            })?;
        Ok(LikelihoodEvaluation::new(value, gradient))
    }

    /// Prepares accepted and generated Monte Carlo integrals for an intensity term.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when `term_name` is missing or not an
    /// intensity term, or dataset preparation fails.
    pub fn intensity_integrals(
        &self,
        term_name: &str,
        generated_mc: &Dataset,
    ) -> LikelihoodResult<IntensityIntegrals> {
        let Some(term) = self.terms.iter().find(|term| term.name() == term_name) else {
            return Err(LikelihoodError::MissingTerm(term_name.to_owned()));
        };
        let has_absolute_rate = term.has_absolute_rate();
        let Some(term) = term.as_intensity() else {
            return Err(LikelihoodError::NotIntensityTerm(term_name.to_owned()));
        };
        term.intensity_integrals(generated_mc, &self.execution, has_absolute_rate)
    }

    pub(crate) fn intensity_has_absolute_rate(&self, term_name: &str) -> LikelihoodResult<bool> {
        let term = self
            .terms
            .iter()
            .find(|term| term.name() == term_name)
            .ok_or_else(|| LikelihoodError::MissingTerm(term_name.to_owned()))?;
        if term.as_intensity().is_none() {
            return Err(LikelihoodError::NotIntensityTerm(term_name.to_owned()));
        }
        Ok(term.has_absolute_rate())
    }

    pub(crate) fn intensity_accepted_integral(
        &self,
        term_name: &str,
        free: &[f64],
    ) -> LikelihoodResult<f64> {
        let term = self
            .terms
            .iter()
            .find(|term| term.name() == term_name)
            .ok_or_else(|| LikelihoodError::MissingTerm(term_name.to_owned()))?;
        let term = term
            .as_intensity()
            .ok_or_else(|| LikelihoodError::NotIntensityTerm(term_name.to_owned()))?;
        let global = self.params.values(free)?;
        let local = term.resolved_projection()?.project(&global)?;
        term.normalization_value(&local, &self.execution)
    }

    pub(crate) fn intensity_evaluator(
        &self,
        term_name: &str,
        tags: Option<&[String]>,
    ) -> LikelihoodResult<IntensityEvaluator> {
        let term = self
            .terms
            .iter()
            .find(|term| term.name() == term_name)
            .ok_or_else(|| LikelihoodError::MissingTerm(term_name.to_owned()))?;
        let term = term
            .as_intensity()
            .ok_or_else(|| LikelihoodError::NotIntensityTerm(term_name.to_owned()))?;
        let (plan, projection) = if let Some(tags) = tags {
            #[cfg(test)]
            TAGGED_PROJECTION_PREPARATIONS.with(|count| count.set(count.get() + 1));
            let model = term
                .model
                .project_tags(tags.iter().map(String::as_str))
                .map_err(|error| RuntimeError::InvalidShape {
                    index: 0,
                    message: error.to_string(),
                })?;
            let projection =
                ParamProjection::new(Arc::clone(&self.params), model.params(), term_name)?;
            (PreparedModel::prepare(&model, &self.execution)?, projection)
        } else {
            (term.plan()?.clone(), term.resolved_projection()?.clone())
        };
        Ok(IntensityEvaluator { plan, projection })
    }

    pub(crate) fn intensity_data_weight_sum(&self, term_name: &str) -> LikelihoodResult<f64> {
        let Some(term) = self.terms.iter().find(|term| term.name() == term_name) else {
            return Err(LikelihoodError::MissingTerm(term_name.to_owned()));
        };
        let Some(term) = term.as_intensity() else {
            return Err(LikelihoodError::NotIntensityTerm(term_name.to_owned()));
        };
        term.data_weight_sum()
    }

    /// Prepares tag-narrowed accepted and generated Monte Carlo integrals.
    ///
    /// The returned integrals contain only the coherent tagged intensity.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when `term_name` is missing or not an
    /// intensity term, graph projection fails, or dataset preparation fails.
    pub fn intensity_integrals_with_tags<'a>(
        &self,
        term_name: &str,
        generated_mc: &Dataset,
        tags: impl IntoIterator<Item = &'a str>,
    ) -> LikelihoodResult<IntensityIntegrals> {
        let Some(term) = self.terms.iter().find(|term| term.name() == term_name) else {
            return Err(LikelihoodError::MissingTerm(term_name.to_owned()));
        };
        let has_absolute_rate = term.has_absolute_rate();
        let Some(term) = term.as_intensity() else {
            return Err(LikelihoodError::NotIntensityTerm(term_name.to_owned()));
        };
        term.intensity_integrals_with_tags(generated_mc, tags, &self.execution, has_absolute_rate)
    }

    /// Returns the observed and accepted Monte Carlo sources for an intensity term.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when `term_name` is missing or is not an
    /// intensity term.
    pub fn intensity_datasets(&self, term_name: &str) -> LikelihoodResult<(&Dataset, &Dataset)> {
        let Some(term) = self.terms.iter().find(|term| term.name() == term_name) else {
            return Err(LikelihoodError::MissingTerm(term_name.to_owned()));
        };
        let Some(term) = term.as_intensity() else {
            return Err(LikelihoodError::NotIntensityTerm(term_name.to_owned()));
        };
        Ok((&term.data_source, &term.accepted_mc_source))
    }

    pub(crate) fn intensity_model_digest(&self, term_name: &str) -> LikelihoodResult<u64> {
        let Some(term) = self.terms.iter().find(|term| term.name() == term_name) else {
            return Err(LikelihoodError::MissingTerm(term_name.to_owned()));
        };
        let Some(term) = term.as_intensity() else {
            return Err(LikelihoodError::NotIntensityTerm(term_name.to_owned()));
        };
        Ok(term.model.optimized_digest())
    }

    pub(crate) fn intensity_model_has_tag(
        &self,
        term_name: &str,
        tag: &str,
    ) -> LikelihoodResult<bool> {
        let Some(term) = self.terms.iter().find(|term| term.name() == term_name) else {
            return Err(LikelihoodError::MissingTerm(term_name.to_owned()));
        };
        let Some(term) = term.as_intensity() else {
            return Err(LikelihoodError::NotIntensityTerm(term_name.to_owned()));
        };
        Ok(term.model.has_tag(tag))
    }

    /// Projects an intensity term onto selected model tags over generated Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when `term_name` is missing or not an
    /// intensity term, graph projection fails, or dataset preparation fails.
    pub fn projection<'a>(
        &self,
        term_name: &str,
        generated_mc: &Dataset,
        tags: impl IntoIterator<Item = &'a str>,
    ) -> LikelihoodResult<LikelihoodProjection> {
        let Some(term) = self.terms.iter().find(|term| term.name() == term_name) else {
            return Err(LikelihoodError::MissingTerm(term_name.to_owned()));
        };
        let Some(term) = term.as_intensity() else {
            return Err(LikelihoodError::NotIntensityTerm(term_name.to_owned()));
        };
        term.projection(generated_mc, tags, &self.execution)
    }
}

impl Objective for Likelihood {
    fn parameter_layout(&self) -> &ParamLayout {
        self.params()
    }

    fn value(&self, free_parameters: &[f64]) -> LikelihoodResult<f64> {
        self.nll(free_parameters)
    }

    fn value_with_data_likelihood(
        &self,
        free_parameters: &[f64],
    ) -> LikelihoodResult<(f64, Option<DataLikelihood>)> {
        let params = self.params.values(free_parameters)?;
        let mut data = Some(DataLikelihood {
            value: 0.0,
            observations: 0,
        });
        let mut has_data = false;
        let value = self.sum_nll_terms(&params, |term, value| {
            if !term.is_penalty() {
                has_data = true;
                data = data.and_then(|data| {
                    Some(DataLikelihood {
                        value: data.value + value,
                        observations: data.observations.checked_add(term.observation_count()?)?,
                    })
                });
            }
        })?;
        Ok((value, data.filter(|_| has_data)))
    }

    fn value_gradient(&self, free_parameters: &[f64]) -> LikelihoodResult<LikelihoodEvaluation> {
        self.nll_with_gradient(free_parameters)
    }
}

impl StochasticObjective for Likelihood {
    fn stochastic_value_gradient(
        &self,
        free_parameters: &[f64],
        fraction: f64,
        seed: u64,
    ) -> LikelihoodResult<LikelihoodEvaluation> {
        self.stochastic_nll_with_gradient(free_parameters, fraction, seed)
    }
}

#[derive(Clone)]
/// A shape-normalized unbinned `-2 ln L` term.
pub struct NllTerm {
    name: LikelihoodName,
    model: CompiledModel,
    local_params: Arc<ParamLayout>,
    data_source: Dataset,
    accepted_mc_source: Dataset,
    state: NllState,
}

#[derive(Clone)]
enum NllState {
    Unresolved,
    Prepared(Box<PreparedNll>),
}

#[derive(Clone)]
struct PreparedNll {
    plan: PreparedModel,
    projection: ParamProjection,
    data: PreparedDataset,
    normalization: NormalizationData,
    data_weight_sum: f64,
    execution: Execution,
}

#[derive(Clone)]
enum NormalizationData {
    PreparedDataset(Box<PreparedDataset>),
    CompilerNative(Arc<PreparedNormalization>),
}

impl std::fmt::Debug for NllTerm {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NllTerm")
            .field("name", &self.name)
            .field("prepared", &matches!(self.state, NllState::Prepared(_)))
            .finish_non_exhaustive()
    }
}

impl NllTerm {
    fn bootstrap_term(&self, seed: u64) -> LikelihoodResult<Self> {
        let mut data_source = self.data_source.clone().bootstrap(seed);
        if self.data_source.has_bootstrap_groups() {
            // A zero multiplicity is an absent observation. Remove it before
            // positive-intensity/log validation, as a physical resample would.
            data_source = data_source.filter(|event| event.weight() != 0.0);
        }
        let state = match &self.state {
            NllState::Unresolved => NllState::Unresolved,
            NllState::Prepared(prepared) => {
                let data = prepared
                    .plan
                    .prepare_dataset(&prepared.execution, &data_source)?;
                NllState::Prepared(Box::new(PreparedNll {
                    plan: prepared.plan.clone(),
                    projection: prepared.projection.clone(),
                    data_weight_sum: data.stats().sum_weights(),
                    data,
                    normalization: prepared.normalization.clone(),
                    execution: prepared.execution.clone(),
                }))
            }
        };
        Ok(Self {
            name: self.name.clone(),
            model: self.model.clone(),
            local_params: Arc::clone(&self.local_params),
            data_source,
            accepted_mc_source: self.accepted_mc_source.clone(),
            state,
        })
    }
    fn projection<'a>(
        &self,
        generated_mc: &Dataset,
        tags: impl IntoIterator<Item = &'a str>,
        execution: &Execution,
    ) -> LikelihoodResult<LikelihoodProjection> {
        #[cfg(test)]
        TAGGED_PROJECTION_PREPARATIONS.with(|count| count.set(count.get() + 1));
        let projected_model =
            self.model
                .project_tags(tags)
                .map_err(|error| RuntimeError::InvalidShape {
                    index: 0,
                    message: error.to_string(),
                })?;
        let projected_plan = PreparedModel::prepare(&projected_model, execution)?;
        let projected_normalization = PreparedNormalization::prepare(
            &projected_model,
            &projected_plan,
            &self.accepted_mc_source,
            execution,
        )?;
        let projected_params = ParamProjection::new(
            Arc::clone(&self.resolved_projection()?.global_layout),
            projected_model.params(),
            self.name(),
        )?;
        Ok(LikelihoodProjection {
            name: self.name.clone(),
            projected_accepted_mc: projected_plan
                .prepare_dataset(execution, &self.accepted_mc_source)?,
            projected_normalization,
            projected_generated_mc: projected_plan.prepare_dataset(execution, generated_mc)?,
            generated_mc_source: generated_mc.clone(),
            projected_plan,
            projected_params,
            execution: execution.clone(),
        })
    }

    /// Creates an unresolved intensity term from data and accepted Monte Carlo datasets.
    ///
    /// # Errors
    ///
    /// This constructor currently succeeds for all inputs. The result type is
    /// retained for compatibility with other fallible likelihood constructors.
    pub fn new(
        name: impl Into<String>,
        model: &CompiledModel,
        data: &Dataset,
        accepted_mc: &Dataset,
    ) -> LikelihoodResult<Self> {
        Ok(Self {
            name: LikelihoodName::new(name),
            model: model.clone(),
            local_params: Arc::new(model.params().clone()),
            data_source: data.clone(),
            accepted_mc_source: accepted_mc.clone(),
            state: NllState::Unresolved,
        })
    }

    /// Returns the prepared observed dataset.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError::UnresolvedTerm`] when this term has not been
    /// resolved as part of a [`Likelihood`].
    pub fn data(&self) -> LikelihoodResult<&PreparedDataset> {
        match &self.state {
            NllState::Prepared(prepared) => Ok(&prepared.data),
            NllState::Unresolved => Err(LikelihoodError::UnresolvedTerm(self.name().to_owned())),
        }
    }

    fn plan(&self) -> LikelihoodResult<&PreparedModel> {
        match &self.state {
            NllState::Prepared(prepared) => Ok(&prepared.plan),
            NllState::Unresolved => Err(LikelihoodError::UnresolvedTerm(self.name().to_owned())),
        }
    }

    /// Returns the prepared accepted Monte Carlo dataset.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError::UnresolvedTerm`] when this term has not been
    /// resolved as part of a [`Likelihood`].
    pub fn accepted_mc(&self) -> LikelihoodResult<&PreparedDataset> {
        match &self.state {
            NllState::Prepared(prepared) => match &prepared.normalization {
                NormalizationData::PreparedDataset(accepted_mc) => Ok(accepted_mc),
                NormalizationData::CompilerNative(_) => {
                    Err(LikelihoodError::UnresolvedTerm(self.name().to_owned()))
                }
            },
            NllState::Unresolved => Err(LikelihoodError::UnresolvedTerm(self.name().to_owned())),
        }
    }

    fn accepted_mc_for_analysis(&self, execution: &Execution) -> LikelihoodResult<PreparedDataset> {
        match &self.state {
            NllState::Prepared(prepared) => match &prepared.normalization {
                NormalizationData::PreparedDataset(accepted_mc) => Ok((**accepted_mc).clone()),
                NormalizationData::CompilerNative(_) => Ok(prepared
                    .plan
                    .prepare_dataset(execution, &self.accepted_mc_source)?),
            },
            NllState::Unresolved => Err(LikelihoodError::UnresolvedTerm(self.name().to_owned())),
        }
    }

    /// Returns the observed dataset's total event weight.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError::UnresolvedTerm`] when this term has not been
    /// resolved as part of a [`Likelihood`].
    pub fn data_weight_sum(&self) -> LikelihoodResult<f64> {
        match &self.state {
            NllState::Prepared(prepared) => Ok(prepared.data_weight_sum),
            NllState::Unresolved => Err(LikelihoodError::UnresolvedTerm(self.name().to_owned())),
        }
    }

    /// Returns the weighted log-intensity sum over observed data.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the term is unresolved, parameters are
    /// invalid, runtime evaluation fails, or an intensity is not positive.
    pub fn data_log_intensity_sum(&self, free: &[f64]) -> LikelihoodResult<f64> {
        let params = self.global_values(free)?;
        let local_params = self.local_values(&params)?;
        self.reduce(
            &local_params,
            self.data()?,
            ReductionPlan::weighted_log_positive_real(),
            "data",
        )
    }

    /// Returns the weighted intensity integral over accepted Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the term is unresolved, parameters are
    /// invalid, runtime evaluation fails, or an intensity is not positive.
    pub fn accepted_normalization(&self, free: &[f64]) -> LikelihoodResult<f64> {
        let params = self.global_values(free)?;
        let local_params = self.local_values(&params)?;
        self.normalization_value(&local_params, self.resolved_execution()?)
    }

    fn intensity_integrals(
        &self,
        generated_mc: &Dataset,
        execution: &Execution,
        has_absolute_rate: bool,
    ) -> LikelihoodResult<IntensityIntegrals> {
        let plan = self.plan()?.clone();
        let accepted_mc = self.accepted_mc_for_analysis(execution)?;
        let generated_mc_prepared = plan.prepare_dataset(execution, generated_mc)?;
        Ok(IntensityIntegrals {
            name: self.name.clone(),
            accepted_mc_source: self.accepted_mc_source.clone(),
            generated_mc_source: generated_mc.clone(),
            plan,
            projection: self.resolved_projection()?.clone(),
            accepted_mc,
            normalization: self.compiler_native_normalization()?,
            generated_mc: generated_mc_prepared,
            data_weight_sum: self.data_weight_sum()?,
            has_absolute_rate,
            execution: execution.clone(),
        })
    }

    fn intensity_integrals_with_tags<'a>(
        &self,
        generated_mc: &Dataset,
        tags: impl IntoIterator<Item = &'a str>,
        execution: &Execution,
        has_absolute_rate: bool,
    ) -> LikelihoodResult<IntensityIntegrals> {
        let projection = self.projection(generated_mc, tags, execution)?;
        Ok(IntensityIntegrals {
            name: projection.name,
            accepted_mc_source: self.accepted_mc_source.clone(),
            generated_mc_source: projection.generated_mc_source,
            plan: projection.projected_plan,
            projection: projection.projected_params,
            accepted_mc: projection.projected_accepted_mc,
            normalization: projection.projected_normalization,
            generated_mc: projection.projected_generated_mc,
            data_weight_sum: self.data_weight_sum()?,
            has_absolute_rate,
            execution: projection.execution,
        })
    }

    fn normalization_value(
        &self,
        params: &ParamValues,
        execution: &Execution,
    ) -> LikelihoodResult<f64> {
        match &self.state {
            NllState::Prepared(prepared) => {
                if let NormalizationData::CompilerNative(normalization) = &prepared.normalization {
                    return normalization
                        .value(params, execution)
                        .map_err(LikelihoodError::from);
                }
            }
            NllState::Unresolved => {
                return Err(LikelihoodError::UnresolvedTerm(self.name().to_owned()));
            }
        }
        self.plan()?
            .reduce(
                execution,
                params,
                self.accepted_mc()?,
                ReductionPlan::weighted_nonnegative_real(),
            )
            .map_err(|error| map_reduction_error("accepted MC", error))
    }

    fn normalization_with_gradient(
        &self,
        params: &ParamValues,
        execution: &Execution,
    ) -> LikelihoodResult<(f64, Vec<f64>)> {
        match &self.state {
            NllState::Prepared(prepared) => {
                if let NormalizationData::CompilerNative(normalization) = &prepared.normalization {
                    return normalization
                        .value_gradient(params, execution)
                        .map_err(LikelihoodError::from);
                }
            }
            NllState::Unresolved => {
                return Err(LikelihoodError::UnresolvedTerm(self.name().to_owned()));
            }
        }
        Ok(self
            .plan()?
            .reduce_with_gradient(
                execution,
                params,
                self.accepted_mc()?,
                ReductionPlan::weighted_nonnegative_real(),
            )
            .map_err(|error| map_reduction_error("accepted MC", error))?
            .into_parts())
    }

    fn reduce(
        &self,
        params: &ParamValues,
        dataset: &PreparedDataset,
        reduction: ReductionPlan,
        name: &'static str,
    ) -> LikelihoodResult<f64> {
        self.plan()?
            .reduce(self.resolved_execution()?, params, dataset, reduction)
            .map_err(|error| map_reduction_error(name, error))
    }

    fn stochastic_data_evaluation(
        &self,
        params: &ParamValues,
        execution: &Execution,
        fraction: f64,
        seed: u64,
    ) -> LikelihoodResult<(f64, Vec<f64>)> {
        let selected = self.data_source.clone().subsample(fraction, seed)?;
        let prepared = self.plan()?.prepare_dataset(execution, &selected)?;
        let evaluation = self
            .plan()?
            .reduce_with_gradient(
                execution,
                params,
                &prepared,
                ReductionPlan::weighted_log_positive_real(),
            )
            .map_err(|error| map_reduction_error("data batch", error))?;
        let (value, gradient) = evaluation.into_parts();
        Ok((
            value / fraction,
            gradient.into_iter().map(|value| value / fraction).collect(),
        ))
    }

    fn local_values(&self, params: &ParamValues) -> LikelihoodResult<ParamValues> {
        self.resolved_projection()?.project(params)
    }

    fn global_values(&self, free: &[f64]) -> LikelihoodResult<ParamValues> {
        Ok(self.resolved_projection()?.global_layout.values(free)?)
    }

    fn resolved_projection(&self) -> LikelihoodResult<&ParamProjection> {
        match &self.state {
            NllState::Prepared(prepared) => Ok(&prepared.projection),
            NllState::Unresolved => Err(LikelihoodError::UnresolvedTerm(self.name().to_owned())),
        }
    }

    fn resolved_execution(&self) -> LikelihoodResult<&Execution> {
        match &self.state {
            NllState::Prepared(prepared) => Ok(&prepared.execution),
            NllState::Unresolved => Err(LikelihoodError::UnresolvedTerm(self.name().to_owned())),
        }
    }

    fn compiler_native_normalization(
        &self,
    ) -> LikelihoodResult<Option<Arc<PreparedNormalization>>> {
        match &self.state {
            NllState::Prepared(prepared) => match &prepared.normalization {
                NormalizationData::CompilerNative(normalization) => {
                    Ok(Some(Arc::clone(normalization)))
                }
                NormalizationData::PreparedDataset(_) => Ok(None),
            },
            NllState::Unresolved => Err(LikelihoodError::UnresolvedTerm(self.name().to_owned())),
        }
    }
}

impl LikelihoodTerm for NllTerm {
    fn prepare_bounds(&self) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        self.prepare_intensity_bounds(false)
    }

    fn prepare_search_bounds(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        self.prepare_intensity_search(false)
    }

    fn name(&self) -> &str {
        self.name.as_str()
    }

    fn artifact_identity(&self) -> Option<String> {
        self.artifact_identity_with_parameter_map(&HashMap::new())
    }

    fn artifact_identity_with_parameter_map(
        &self,
        mapping: &HashMap<String, String>,
    ) -> Option<String> {
        Some(format!(
            "nll-v2:{}:{}",
            self.name(),
            model_artifact_identity(&self.model, mapping)?
        ))
    }

    fn append_diagnostics(&self, diagnostics: &mut Vec<DatasetDiagnostics>) {
        let NllState::Prepared(prepared) = &self.state else {
            return;
        };
        diagnostics.push(DatasetDiagnostics {
            term: self.name.as_str().to_owned(),
            role: DatasetRole::Observed,
            stats: *prepared.data.stats(),
            precomputed_normalization: false,
            normalization: None,
            source_traversals: self.data_source.source_traversals(),
        });
        match &prepared.normalization {
            NormalizationData::CompilerNative(normalization) => {
                diagnostics.push(DatasetDiagnostics {
                    term: self.name.as_str().to_owned(),
                    role: DatasetRole::AcceptedMc,
                    stats: *normalization.stats(),
                    precomputed_normalization: true,
                    normalization: Some(normalization.diagnostics()),
                    source_traversals: self.accepted_mc_source.source_traversals(),
                });
            }
            NormalizationData::PreparedDataset(accepted_mc) => {
                diagnostics.push(DatasetDiagnostics {
                    term: self.name.as_str().to_owned(),
                    role: DatasetRole::AcceptedMc,
                    stats: *accepted_mc.stats(),
                    precomputed_normalization: false,
                    normalization: Some(PreparedNormalizationDiagnostics::general(
                        self.model.normalization_diagnostics().clone(),
                    )),
                    source_traversals: self.accepted_mc_source.source_traversals(),
                });
            }
        }
    }

    fn bootstrap_uses_shared_seed(&self) -> bool {
        self.data_source.has_bootstrap_groups()
    }

    fn bootstrap_clone_is_prepared(&self) -> bool {
        matches!(self.state, NllState::Prepared(_))
    }

    fn bootstrap_clone(&self, seed: u64) -> LikelihoodResult<Box<dyn LikelihoodTerm>> {
        Ok(Box::new(self.bootstrap_term(seed)?))
    }

    fn register_params(&self, registry: &mut ParamRegistry) -> LikelihoodResult<()> {
        for spec in self.local_params.specs() {
            registry.register(spec.clone())?;
        }
        Ok(())
    }

    fn resolve(
        &mut self,
        global_params: Arc<ParamLayout>,
        execution: &Execution,
    ) -> LikelihoodResult<()> {
        let projection = ParamProjection::new(global_params, &self.local_params, self.name())?;
        let plan = PreparedModel::prepare(&self.model, execution)?;
        let data = plan.prepare_dataset(execution, &self.data_source)?;
        let normalization = PreparedNormalization::prepare(
            &self.model,
            &plan,
            &self.accepted_mc_source,
            execution,
        )?;
        let normalization = if let Some(normalization) = normalization {
            NormalizationData::CompilerNative(normalization)
        } else {
            NormalizationData::PreparedDataset(Box::new(
                plan.prepare_dataset(execution, &self.accepted_mc_source)?,
            ))
        };
        let data_weight_sum = data.stats().sum_weights();
        self.state = NllState::Prepared(Box::new(PreparedNll {
            plan,
            projection,
            data,
            normalization,
            data_weight_sum,
            execution: execution.clone(),
        }));
        Ok(())
    }

    fn nll(&self, params: &ParamValues, execution: &Execution) -> LikelihoodResult<f64> {
        let local_params = self.local_values(params)?;
        let normalization = positive_integral(
            "accepted MC",
            self.normalization_value(&local_params, execution)?,
        )?;
        let data_log_sum = self
            .plan()?
            .reduce(
                execution,
                &local_params,
                self.data()?,
                ReductionPlan::weighted_log_positive_real(),
            )
            .map_err(|error| map_reduction_error("data", error))?;
        Ok(2.0 * (self.data_weight_sum()? * normalization.ln() - data_log_sum))
    }

    fn nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        execution: &Execution,
    ) -> LikelihoodResult<f64> {
        let local_params = self.local_values(params)?;
        let (normalization, normalization_gradient) =
            self.normalization_with_gradient(&local_params, execution)?;
        let normalization = positive_integral("accepted MC", normalization)?;
        let data_evaluation = self
            .plan()?
            .reduce_with_gradient(
                execution,
                &local_params,
                self.data()?,
                ReductionPlan::weighted_log_positive_real(),
            )
            .map_err(|error| map_reduction_error("data", error))?;
        let (data_log_sum, data_log_gradient) = data_evaluation.into_parts();
        let data_weight_sum = self.data_weight_sum()?;
        let local_gradient = normalization_gradient
            .into_iter()
            .zip(data_log_gradient)
            .map(|(normalization_derivative, data_derivative)| {
                2.0 * (data_weight_sum * normalization_derivative / normalization - data_derivative)
            })
            .collect::<Vec<_>>();
        self.resolved_projection()?
            .scatter_gradient(&local_gradient, gradient)?;
        Ok(2.0 * (data_weight_sum * normalization.ln() - data_log_sum))
    }

    fn stochastic_nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        execution: &Execution,
        fraction: f64,
        seed: u64,
    ) -> LikelihoodResult<f64> {
        let local_params = self.local_values(params)?;
        let (normalization, normalization_gradient) =
            self.normalization_with_gradient(&local_params, execution)?;
        let normalization = positive_integral("accepted MC", normalization)?;
        let (data_log_sum, data_log_gradient) =
            self.stochastic_data_evaluation(&local_params, execution, fraction, seed)?;
        let data_weight_sum = self.data_weight_sum()?;
        let local_gradient = normalization_gradient
            .into_iter()
            .zip(data_log_gradient)
            .map(|(normalization_derivative, data_derivative)| {
                2.0 * (data_weight_sum * normalization_derivative / normalization - data_derivative)
            })
            .collect::<Vec<_>>();
        self.resolved_projection()?
            .scatter_gradient(&local_gradient, gradient)?;
        Ok(2.0 * (data_weight_sum * normalization.ln() - data_log_sum))
    }

    fn as_intensity(&self) -> Option<&NllTerm> {
        Some(self)
    }
}

/// An extended unbinned `-2 ln L` term.
///
/// Unlike [`NllTerm`], the normalization is the expected event yield rather
/// than a shape-only normalization raised to the observed weighted yield.
#[derive(Clone)]
pub struct ExtendedNllTerm {
    inner: NllTerm,
}

impl std::fmt::Debug for ExtendedNllTerm {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExtendedNllTerm")
            .field("name", &self.inner.name)
            .field("prepared", &self.inner.data().is_ok())
            .finish_non_exhaustive()
    }
}

impl ExtendedNllTerm {
    /// Creates an unresolved extended intensity term.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] if construction of the underlying intensity
    /// term fails.
    pub fn new(
        name: impl Into<String>,
        model: &CompiledModel,
        data: &Dataset,
        accepted_mc: &Dataset,
    ) -> LikelihoodResult<Self> {
        Ok(Self {
            inner: NllTerm::new(name, model, data, accepted_mc)?,
        })
    }

    /// Returns the prepared observed dataset.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError::UnresolvedTerm`] when this term has not been
    /// resolved.
    pub fn data(&self) -> LikelihoodResult<&PreparedDataset> {
        self.inner.data()
    }

    /// Returns the prepared accepted Monte Carlo dataset.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError::UnresolvedTerm`] when this term has not been
    /// resolved.
    pub fn accepted_mc(&self) -> LikelihoodResult<&PreparedDataset> {
        self.inner.accepted_mc()
    }

    /// Returns the observed dataset's total event weight.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError::UnresolvedTerm`] when this term has not been
    /// resolved.
    pub fn data_weight_sum(&self) -> LikelihoodResult<f64> {
        self.inner.data_weight_sum()
    }

    /// Returns the weighted log-intensity sum over observed data.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the term is unresolved, parameters are
    /// invalid, runtime evaluation fails, or an intensity is not positive.
    pub fn data_log_intensity_sum(&self, free: &[f64]) -> LikelihoodResult<f64> {
        self.inner.data_log_intensity_sum(free)
    }

    /// Returns the weighted intensity integral over accepted Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the term is unresolved, parameters are
    /// invalid, runtime evaluation fails, or an intensity is not positive.
    pub fn accepted_normalization(&self, free: &[f64]) -> LikelihoodResult<f64> {
        self.inner.accepted_normalization(free)
    }
}

impl LikelihoodTerm for ExtendedNllTerm {
    fn prepare_bounds(&self) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_intensity_bounds(true)
    }

    fn prepare_search_bounds(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_intensity_search(true)
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn artifact_identity(&self) -> Option<String> {
        Some(format!("extended-v2:{}", self.inner.artifact_identity()?))
    }

    fn artifact_identity_with_parameter_map(
        &self,
        mapping: &HashMap<String, String>,
    ) -> Option<String> {
        Some(format!(
            "extended-v2:{}",
            self.inner.artifact_identity_with_parameter_map(mapping)?
        ))
    }

    fn append_diagnostics(&self, diagnostics: &mut Vec<DatasetDiagnostics>) {
        self.inner.append_diagnostics(diagnostics);
    }

    fn bootstrap_uses_shared_seed(&self) -> bool {
        self.inner.bootstrap_uses_shared_seed()
    }

    fn bootstrap_clone_is_prepared(&self) -> bool {
        self.inner.bootstrap_clone_is_prepared()
    }

    fn bootstrap_clone(&self, seed: u64) -> LikelihoodResult<Box<dyn LikelihoodTerm>> {
        Ok(Box::new(Self {
            inner: self.inner.bootstrap_term(seed)?,
        }))
    }

    fn register_params(&self, registry: &mut ParamRegistry) -> LikelihoodResult<()> {
        self.inner.register_params(registry)
    }

    fn resolve(
        &mut self,
        global_params: Arc<ParamLayout>,
        execution: &Execution,
    ) -> LikelihoodResult<()> {
        self.inner.resolve(global_params, execution)
    }

    fn nll(&self, params: &ParamValues, execution: &Execution) -> LikelihoodResult<f64> {
        let local_params = self.inner.local_values(params)?;
        let normalization = positive_integral(
            "accepted MC",
            self.inner.normalization_value(&local_params, execution)?,
        )?;
        let data_log_sum = self
            .inner
            .plan()?
            .reduce(
                execution,
                &local_params,
                self.inner.data()?,
                ReductionPlan::weighted_log_positive_real(),
            )
            .map_err(|error| map_reduction_error("data", error))?;
        Ok(2.0 * (normalization - data_log_sum))
    }

    fn nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        execution: &Execution,
    ) -> LikelihoodResult<f64> {
        let local_params = self.inner.local_values(params)?;
        let (normalization, normalization_gradient) = self
            .inner
            .normalization_with_gradient(&local_params, execution)?;
        let normalization = positive_integral("accepted MC", normalization)?;
        let data_evaluation = self
            .inner
            .plan()?
            .reduce_with_gradient(
                execution,
                &local_params,
                self.inner.data()?,
                ReductionPlan::weighted_log_positive_real(),
            )
            .map_err(|error| map_reduction_error("data", error))?;
        let (data_log_sum, data_log_gradient) = data_evaluation.into_parts();
        let local_gradient = normalization_gradient
            .into_iter()
            .zip(data_log_gradient)
            .map(|(normalization_derivative, data_derivative)| {
                2.0 * (normalization_derivative - data_derivative)
            })
            .collect::<Vec<_>>();
        self.inner
            .resolved_projection()?
            .scatter_gradient(&local_gradient, gradient)?;
        Ok(2.0 * (normalization - data_log_sum))
    }

    fn stochastic_nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        execution: &Execution,
        fraction: f64,
        seed: u64,
    ) -> LikelihoodResult<f64> {
        let local_params = self.inner.local_values(params)?;
        let (normalization, normalization_gradient) = self
            .inner
            .normalization_with_gradient(&local_params, execution)?;
        let normalization = positive_integral("accepted MC", normalization)?;
        let (data_log_sum, data_log_gradient) =
            self.inner
                .stochastic_data_evaluation(&local_params, execution, fraction, seed)?;
        let local_gradient = normalization_gradient
            .into_iter()
            .zip(data_log_gradient)
            .map(|(normalization_derivative, data_derivative)| {
                2.0 * (normalization_derivative - data_derivative)
            })
            .collect::<Vec<_>>();
        self.inner
            .resolved_projection()?
            .scatter_gradient(&local_gradient, gradient)?;
        Ok(2.0 * (normalization - data_log_sum))
    }

    fn as_intensity(&self) -> Option<&NllTerm> {
        Some(&self.inner)
    }

    fn has_absolute_rate(&self) -> bool {
        true
    }
}

/// Quadratic regularization `2 * lambda * sum(parameter^2)` in `-2 ln L` units.
#[derive(Clone, Debug)]
pub struct RidgePenalty {
    inner: CpuParameterTerm,
}

impl RidgePenalty {
    /// Creates a ridge penalty with weight `lambda`.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the name or parameter list is empty or
    /// duplicated, or `lambda` is negative or non-finite.
    pub fn new(
        name: impl Into<String>,
        parameter_names: impl IntoIterator<Item = impl Into<String>>,
        lambda: f64,
    ) -> LikelihoodResult<Self> {
        Ok(Self {
            inner: CpuParameterTerm::new(
                name,
                parameter_names,
                ParameterTermKind::Ridge { lambda },
            )?,
        })
    }
}

impl LikelihoodTerm for RidgePenalty {
    fn prepare_residuals(&self, _execution: &Execution) -> LikelihoodResult<ResidualTerm<'_>> {
        Ok(self.inner.prepare_parameter_residuals())
    }

    fn prepare_bounds(&self) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_parameter_bounds()
    }

    fn prepare_search_bounds(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_parameter_search()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn is_penalty(&self) -> bool {
        true
    }

    fn artifact_identity(&self) -> Option<String> {
        self.artifact_identity_with_parameter_map(&HashMap::new())
    }

    fn artifact_identity_with_parameter_map(
        &self,
        mapping: &HashMap<String, String>,
    ) -> Option<String> {
        Some(self.inner.artifact_identity(mapping))
    }

    fn bootstrap_clone(&self, _seed: u64) -> LikelihoodResult<Box<dyn LikelihoodTerm>> {
        Ok(Box::new(self.clone()))
    }

    fn bootstrap_clone_is_prepared(&self) -> bool {
        self.inner.global_params.is_some()
    }

    fn resolve(
        &mut self,
        global_params: Arc<ParamLayout>,
        _execution: &Execution,
    ) -> LikelihoodResult<()> {
        self.inner.resolve(global_params)
    }

    fn nll(&self, params: &ParamValues, _execution: &Execution) -> LikelihoodResult<f64> {
        self.inner.nll(params)
    }

    fn nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        _execution: &Execution,
    ) -> LikelihoodResult<f64> {
        self.inner.nll_with_gradient(params, gradient)
    }
}

/// Absolute-value regularization `2 * lambda * sum(abs(parameter))` in `-2 ln L` units.
#[derive(Clone, Debug)]
pub struct LassoPenalty {
    inner: CpuParameterTerm,
}

impl LassoPenalty {
    /// Creates a lasso penalty with weight `lambda`.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when the name or parameter list is empty or
    /// duplicated, or `lambda` is negative or non-finite.
    pub fn new(
        name: impl Into<String>,
        parameter_names: impl IntoIterator<Item = impl Into<String>>,
        lambda: f64,
    ) -> LikelihoodResult<Self> {
        Ok(Self {
            inner: CpuParameterTerm::new(
                name,
                parameter_names,
                ParameterTermKind::Lasso { lambda },
            )?,
        })
    }
}

impl LikelihoodTerm for LassoPenalty {
    fn prepare_bounds(&self) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_parameter_bounds()
    }

    fn prepare_search_bounds(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_parameter_search()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn is_penalty(&self) -> bool {
        true
    }

    fn artifact_identity(&self) -> Option<String> {
        self.artifact_identity_with_parameter_map(&HashMap::new())
    }

    fn artifact_identity_with_parameter_map(
        &self,
        mapping: &HashMap<String, String>,
    ) -> Option<String> {
        Some(self.inner.artifact_identity(mapping))
    }

    fn bootstrap_clone(&self, _seed: u64) -> LikelihoodResult<Box<dyn LikelihoodTerm>> {
        Ok(Box::new(self.clone()))
    }

    fn bootstrap_clone_is_prepared(&self) -> bool {
        self.inner.global_params.is_some()
    }

    fn resolve(
        &mut self,
        global_params: Arc<ParamLayout>,
        _execution: &Execution,
    ) -> LikelihoodResult<()> {
        self.inner.resolve(global_params)
    }

    fn nll(&self, params: &ParamValues, _execution: &Execution) -> LikelihoodResult<f64> {
        self.inner.nll(params)
    }

    fn nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        _execution: &Execution,
    ) -> LikelihoodResult<f64> {
        self.inner.nll_with_gradient(params, gradient)
    }
}

/// A Gaussian prior on a named parameter already defined in the likelihood.
///
/// Its contribution is `((parameter - mean) / sigma)^2` in `-2 ln L` units.
/// The fixed normalization constant is omitted.
/// The contribution is excluded from the data objective used for AIC and BIC.
#[derive(Clone, Debug)]
pub struct GaussianPrior {
    inner: CpuParameterTerm,
}

impl GaussianPrior {
    /// Create a prior with a fixed mean and standard deviation.
    ///
    /// # Errors
    /// Returns [`LikelihoodError`] if the mean or sigma is nonfinite or sigma is nonpositive.
    pub fn new(
        name: impl Into<String>,
        parameter: impl Into<String>,
        mean: f64,
        sigma: f64,
    ) -> LikelihoodResult<Self> {
        Ok(Self {
            inner: CpuParameterTerm::new(
                name,
                [parameter],
                ParameterTermKind::GaussianPrior { mean, sigma },
            )?,
        })
    }
}

impl LikelihoodTerm for GaussianPrior {
    fn prepare_residuals(&self, _execution: &Execution) -> LikelihoodResult<ResidualTerm<'_>> {
        Ok(self.inner.prepare_parameter_residuals())
    }

    fn prepare_bounds(&self) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_parameter_bounds()
    }

    fn prepare_search_bounds(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_parameter_search()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn is_penalty(&self) -> bool {
        true
    }

    fn artifact_identity(&self) -> Option<String> {
        self.artifact_identity_with_parameter_map(&HashMap::new())
    }

    fn artifact_identity_with_parameter_map(
        &self,
        mapping: &HashMap<String, String>,
    ) -> Option<String> {
        Some(self.inner.artifact_identity(mapping))
    }

    fn bootstrap_clone(&self, _seed: u64) -> LikelihoodResult<Box<dyn LikelihoodTerm>> {
        Ok(Box::new(self.clone()))
    }

    fn bootstrap_clone_is_prepared(&self) -> bool {
        self.inner.global_params.is_some()
    }

    fn resolve(
        &mut self,
        global_params: Arc<ParamLayout>,
        _execution: &Execution,
    ) -> LikelihoodResult<()> {
        self.inner.resolve(global_params)
    }

    fn nll(&self, params: &ParamValues, _execution: &Execution) -> LikelihoodResult<f64> {
        self.inner.nll(params)
    }

    fn nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        _execution: &Execution,
    ) -> LikelihoodResult<f64> {
        self.inner.nll_with_gradient(params, gradient)
    }
}

/// An independent Gaussian auxiliary measurement of a named parameter.
///
/// Its data contribution is `((parameter - observed) / sigma)^2` in `-2 ln L`
/// units, with the fixed normalization constant omitted. It counts as one observation.
#[derive(Clone, Debug)]
pub struct GaussianLikelihoodTerm {
    inner: CpuParameterTerm,
}

impl GaussianLikelihoodTerm {
    /// Create a likelihood term for an observed value with a fixed standard deviation.
    /// The measured parameter must already be defined by another likelihood term.
    ///
    /// # Errors
    /// Returns [`LikelihoodError`] if the observation or sigma is nonfinite or sigma is nonpositive.
    pub fn new(
        name: impl Into<String>,
        parameter: impl Into<String>,
        observed: f64,
        sigma: f64,
    ) -> LikelihoodResult<Self> {
        Ok(Self {
            inner: CpuParameterTerm::new(
                name,
                [parameter],
                ParameterTermKind::GaussianLikelihood { observed, sigma },
            )?,
        })
    }
}

impl LikelihoodTerm for GaussianLikelihoodTerm {
    fn prepare_residuals(&self, _execution: &Execution) -> LikelihoodResult<ResidualTerm<'_>> {
        Ok(self.inner.prepare_parameter_residuals())
    }

    fn prepare_bounds(&self) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_parameter_bounds()
    }

    fn prepare_search_bounds(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        self.inner.prepare_parameter_search()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn observation_count(&self) -> Option<usize> {
        Some(1)
    }

    fn artifact_identity(&self) -> Option<String> {
        self.artifact_identity_with_parameter_map(&HashMap::new())
    }

    fn artifact_identity_with_parameter_map(
        &self,
        mapping: &HashMap<String, String>,
    ) -> Option<String> {
        Some(self.inner.artifact_identity(mapping))
    }

    fn bootstrap_clone(&self, _seed: u64) -> LikelihoodResult<Box<dyn LikelihoodTerm>> {
        Ok(Box::new(self.clone()))
    }

    fn bootstrap_clone_is_prepared(&self) -> bool {
        self.inner.global_params.is_some()
    }

    fn resolve(
        &mut self,
        global_params: Arc<ParamLayout>,
        _execution: &Execution,
    ) -> LikelihoodResult<()> {
        self.inner.resolve(global_params)
    }

    fn nll(&self, params: &ParamValues, _execution: &Execution) -> LikelihoodResult<f64> {
        self.inner.nll(params)
    }

    fn nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        _execution: &Execution,
    ) -> LikelihoodResult<f64> {
        self.inner.nll_with_gradient(params, gradient)
    }
}

/// A Gaussian likelihood for one real model prediction per observed bin.
///
/// The dataset supplies the model inputs, a measured value, and a fixed standard
/// deviation for each bin. The objective sums squared pulls and counts each bin
/// as one observation, assuming independent errors. The model supplies the bin
/// prediction, which may use bin centers or explicitly account for bin edges.
#[derive(Clone)]
pub struct GaussianNllTerm {
    name: LikelihoodName,
    pull: Expr,
    squared_pull: CompiledModel,
    data: Dataset,
    prepared: Option<Arc<PreparedGaussianNll>>,
}

struct PreparedGaussianNll {
    projection: ParamProjection,
    plan: PreparedModel,
    data: PreparedDataset,
}

impl Debug for GaussianNllTerm {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GaussianNllTerm")
            .field("name", &self.name)
            .field("prepared", &self.prepared.is_some())
            .finish_non_exhaustive()
    }
}

impl GaussianNllTerm {
    /// Construct a term using two scalar dataset columns for observations and errors.
    /// The dataset must use unit row weights. Errors are supplied by the sigma column.
    ///
    /// # Errors
    /// Returns [`LikelihoodError`] for an invalid prediction, missing columns, nonfinite
    /// observations, nonpositive or nonfinite errors, or nonunit row weights.
    pub fn new(
        name: impl Into<String>,
        model: &CompiledModel,
        data: &Dataset,
        observed: &str,
        sigma: &str,
    ) -> LikelihoodResult<Self> {
        let name = LikelihoodName::new(name);
        let invalid = |message: String| LikelihoodError::InvalidGaussianData {
            term: name.as_str().to_owned(),
            message,
        };
        if !model
            .facts()
            .get(model.graph().root())
            .is_some_and(|facts| facts.value_kind == ValueKind::Real)
        {
            return Err(invalid(
                "the model must predict a real scalar per bin".into(),
            ));
        }
        let schema = data.schema()?;
        let observed_index = schema
            .scalar_index(observed)
            .ok_or_else(|| invalid(format!("missing observation column `{observed}`")))?;
        let sigma_index = schema
            .scalar_index(sigma)
            .ok_or_else(|| invalid(format!("missing error column `{sigma}`")))?;
        let mut offset = 0;
        for batch in data.batches()? {
            let batch = batch?;
            for (row, (&value, &error)) in batch
                .scalar_column(observed_index)
                .iter()
                .zip(batch.scalar_column(sigma_index))
                .enumerate()
            {
                if !value.is_finite() || !error.is_finite() || error <= 0.0 {
                    return Err(invalid(format!(
                        "bin {} requires a finite observation and a positive finite sigma, got {value} and {error}",
                        offset + row,
                    )));
                }
                if batch.weights_at(row) != 1.0 {
                    return Err(invalid(format!(
                        "bin {} must have unit row weight",
                        offset + row
                    )));
                }
            }
            offset += batch.len();
        }
        let prediction =
            Expr::from_graph(model.source_graph().clone()).map_err(CompileError::from)?;
        let pull = (prediction - event_scalar(observed)) / event_scalar(sigma);
        Ok(Self {
            name,
            squared_pull: CompiledModel::from_expr(&pull.norm_sqr())?,
            pull,
            data: data.clone(),
            prepared: None,
        })
    }

    fn prepared(&self) -> LikelihoodResult<&PreparedGaussianNll> {
        self.prepared
            .as_deref()
            .ok_or_else(|| LikelihoodError::UnresolvedTerm(self.name().to_owned()))
    }
}

impl LikelihoodTerm for GaussianNllTerm {
    fn prepare_residuals(&self, execution: &Execution) -> LikelihoodResult<ResidualTerm<'_>> {
        self.prepare_gaussian_residuals(execution)
    }

    fn prepare_bounds(&self) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        self.prepare_gaussian_bounds()
    }

    fn prepare_search_bounds(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        self.prepare_gaussian_search()
    }

    fn name(&self) -> &str {
        self.name.as_str()
    }

    fn observation_count(&self) -> Option<usize> {
        Some(self.prepared.as_ref()?.data.stats().global_events())
    }

    fn artifact_identity(&self) -> Option<String> {
        self.artifact_identity_with_parameter_map(&HashMap::new())
    }

    fn artifact_identity_with_parameter_map(
        &self,
        mapping: &HashMap<String, String>,
    ) -> Option<String> {
        Some(format!(
            "gaussian-data-v1:{}:{}",
            self.name(),
            model_artifact_identity(&self.squared_pull, mapping)?
        ))
    }

    fn append_diagnostics(&self, diagnostics: &mut Vec<DatasetDiagnostics>) {
        if let Some(prepared) = &self.prepared {
            diagnostics.push(DatasetDiagnostics {
                term: self.name().to_owned(),
                role: DatasetRole::Observed,
                stats: *prepared.data.stats(),
                precomputed_normalization: false,
                normalization: None,
                source_traversals: self.data.source_traversals(),
            });
        }
    }

    fn bootstrap_clone(&self, _seed: u64) -> LikelihoodResult<Box<dyn LikelihoodTerm>> {
        Ok(Box::new(self.clone()))
    }

    fn bootstrap_clone_is_prepared(&self) -> bool {
        self.prepared.is_some()
    }

    fn register_params(&self, registry: &mut ParamRegistry) -> LikelihoodResult<()> {
        for spec in self.squared_pull.params().specs() {
            registry.register(spec.clone())?;
        }
        Ok(())
    }

    fn resolve(
        &mut self,
        global_params: Arc<ParamLayout>,
        execution: &Execution,
    ) -> LikelihoodResult<()> {
        let projection =
            ParamProjection::new(global_params, self.squared_pull.params(), self.name())?;
        let plan = PreparedModel::prepare(&self.squared_pull, execution)?;
        let data = plan.prepare_dataset(execution, &self.data)?;
        self.prepared = Some(Arc::new(PreparedGaussianNll {
            projection,
            plan,
            data,
        }));
        Ok(())
    }

    fn nll(&self, params: &ParamValues, execution: &Execution) -> LikelihoodResult<f64> {
        let prepared = self.prepared()?;
        let local = prepared.projection.project(params)?;
        Ok(prepared.plan.reduce(
            execution,
            &local,
            &prepared.data,
            ReductionPlan::weighted_nonnegative_real(),
        )?)
    }

    fn nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
        execution: &Execution,
    ) -> LikelihoodResult<f64> {
        let prepared = self.prepared()?;
        let local = prepared.projection.project(params)?;
        let (value, local_gradient) = prepared
            .plan
            .reduce_with_gradient(
                execution,
                &local,
                &prepared.data,
                ReductionPlan::weighted_nonnegative_real(),
            )?
            .into_parts();
        prepared
            .projection
            .scatter_gradient(&local_gradient, gradient)?;
        Ok(value)
    }
}

#[derive(Clone, Debug)]
struct CpuParameterTerm {
    name: LikelihoodName,
    parameter_names: Vec<String>,
    parameter_ids: Vec<ParamId>,
    global_params: Option<Arc<ParamLayout>>,
    kind: ParameterTermKind,
}

impl CpuParameterTerm {
    fn artifact_identity(&self, mapping: &HashMap<String, String>) -> String {
        let (kind, config) = match self.kind {
            ParameterTermKind::Ridge { lambda } => ("ridge-v2", lambda.to_bits().to_string()),
            ParameterTermKind::Lasso { lambda } => ("lasso-v2", lambda.to_bits().to_string()),
            ParameterTermKind::GaussianPrior { mean, sigma } => (
                "gaussian-prior-v1",
                format!("{}:{}", mean.to_bits(), sigma.to_bits()),
            ),
            ParameterTermKind::GaussianLikelihood { sigma, .. } => {
                // The observed value is excluded from the structural fingerprint.
                ("gaussian-auxiliary-v1", sigma.to_bits().to_string())
            }
        };
        let mut names = self
            .parameter_names
            .iter()
            .map(|name| mapping.get(name).unwrap_or(name).clone())
            .collect::<Vec<_>>();
        names.sort();
        format!("{kind}:{}:{config}:{}", self.name(), names.join("\u{1f}"))
    }

    fn new(
        name: impl Into<String>,
        parameter_names: impl IntoIterator<Item = impl Into<String>>,
        kind: ParameterTermKind,
    ) -> LikelihoodResult<Self> {
        let name = LikelihoodName::new(name);
        match kind {
            ParameterTermKind::Ridge { lambda } | ParameterTermKind::Lasso { lambda } => {
                if !lambda.is_finite() || lambda < 0.0 {
                    return Err(LikelihoodError::InvalidPenaltyWeight {
                        term: name.as_str().to_owned(),
                        lambda,
                    });
                }
            }
            ParameterTermKind::GaussianPrior {
                mean: center,
                sigma,
            }
            | ParameterTermKind::GaussianLikelihood {
                observed: center,
                sigma,
            } => {
                if !center.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                    return Err(LikelihoodError::InvalidGaussianConstraint {
                        term: name.as_str().to_owned(),
                        center,
                        sigma,
                    });
                }
            }
        }
        Ok(Self {
            name,
            parameter_names: parameter_names.into_iter().map(Into::into).collect(),
            parameter_ids: Vec::new(),
            global_params: None,
            kind,
        })
    }

    fn name(&self) -> &str {
        self.name.as_str()
    }

    fn resolve(&mut self, global_params: Arc<ParamLayout>) -> LikelihoodResult<()> {
        self.parameter_ids = self
            .parameter_names
            .iter()
            .map(|parameter| {
                global_params
                    .id(parameter)
                    .ok_or_else(|| LikelihoodError::MissingParameter {
                        term: self.name().to_owned(),
                        parameter: parameter.clone(),
                    })
            })
            .collect::<LikelihoodResult<_>>()?;
        self.global_params = Some(global_params);
        Ok(())
    }

    fn nll(&self, params: &ParamValues) -> LikelihoodResult<f64> {
        let global_params = self
            .global_params
            .as_ref()
            .ok_or(LikelihoodError::ParameterLayoutMismatch)?;
        check_params(global_params, params)?;
        let mut sum = 0.0;
        for id in &self.parameter_ids {
            let value = params.get(*id)?;
            sum += match self.kind {
                ParameterTermKind::Ridge { .. } => value * value,
                ParameterTermKind::Lasso { .. } => value.abs(),
                ParameterTermKind::GaussianPrior {
                    mean: center,
                    sigma,
                }
                | ParameterTermKind::GaussianLikelihood {
                    observed: center,
                    sigma,
                } => gaussian_pull(value, center, sigma).powi(2),
            };
        }
        Ok(self.kind.scale() * sum)
    }

    fn nll_with_gradient(
        &self,
        params: &ParamValues,
        gradient: &mut [f64],
    ) -> LikelihoodResult<f64> {
        let global_params = self
            .global_params
            .as_ref()
            .ok_or(LikelihoodError::ParameterLayoutMismatch)?;
        check_params(global_params, params)?;
        if gradient.len() != global_params.n_free() {
            return Err(LikelihoodError::GradientLengthMismatch {
                expected: global_params.n_free(),
                actual: gradient.len(),
            });
        }
        let mut sum = 0.0;
        let scale = self.kind.scale();
        for id in &self.parameter_ids {
            let value = params.get(*id)?;
            let (penalty, derivative) = match self.kind {
                ParameterTermKind::Ridge { .. } => (value * value, 2.0 * value),
                ParameterTermKind::Lasso { .. } => {
                    (value.abs(), if value == 0.0 { 0.0 } else { value.signum() })
                }
                ParameterTermKind::GaussianPrior {
                    mean: center,
                    sigma,
                }
                | ParameterTermKind::GaussianLikelihood {
                    observed: center,
                    sigma,
                } => {
                    let pull = gaussian_pull(value, center, sigma);
                    (pull.powi(2), 2.0 * (pull / sigma))
                }
            };
            sum += penalty;
            if let Some(free) = global_params.free_id(*id)? {
                gradient[free.index()] += scale * derivative;
            }
        }
        Ok(scale * sum)
    }
}

#[derive(Copy, Clone, Debug)]
enum ParameterTermKind {
    Ridge { lambda: f64 },
    Lasso { lambda: f64 },
    GaussianPrior { mean: f64, sigma: f64 },
    GaussianLikelihood { observed: f64, sigma: f64 },
}

impl ParameterTermKind {
    fn scale(self) -> f64 {
        match self {
            Self::Ridge { lambda } | Self::Lasso { lambda } => 2.0 * lambda,
            Self::GaussianPrior { .. } | Self::GaussianLikelihood { .. } => 1.0,
        }
    }
}

fn gaussian_pull(value: f64, center: f64, sigma: f64) -> f64 {
    let difference = value - center;
    if difference.is_finite() {
        difference / sigma
    } else {
        value / sigma - center / sigma
    }
}

pub(crate) struct IntensityEvaluator {
    pub(crate) plan: PreparedModel,
    projection: ParamProjection,
}

impl IntensityEvaluator {
    pub(crate) fn parameters(&self, draws: &[&[f64]]) -> LikelihoodResult<Vec<ParamValues>> {
        draws
            .iter()
            .map(|draw| {
                let global = self.projection.global_layout.values(draw)?;
                self.projection.project(&global)
            })
            .collect()
    }
}

/// Prepared accepted and generated Monte Carlo integrals for an intensity model.
#[derive(Clone)]
pub struct IntensityIntegrals {
    name: LikelihoodName,
    accepted_mc_source: Dataset,
    generated_mc_source: Dataset,
    plan: PreparedModel,
    projection: ParamProjection,
    accepted_mc: PreparedDataset,
    normalization: Option<Arc<PreparedNormalization>>,
    generated_mc: PreparedDataset,
    data_weight_sum: f64,
    has_absolute_rate: bool,
    execution: Execution,
}

impl std::fmt::Debug for IntensityIntegrals {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("IntensityIntegrals")
            .field("name", &self.name)
            .field("data_weight_sum", &self.data_weight_sum)
            .finish_non_exhaustive()
    }
}

/// A tag-projected intensity model evaluated over generated Monte Carlo.
#[derive(Clone)]
pub struct LikelihoodProjection {
    name: LikelihoodName,
    projected_plan: PreparedModel,
    projected_params: ParamProjection,
    projected_accepted_mc: PreparedDataset,
    projected_normalization: Option<Arc<PreparedNormalization>>,
    projected_generated_mc: PreparedDataset,
    generated_mc_source: Dataset,
    execution: Execution,
}

impl LikelihoodProjection {
    /// Returns the source likelihood term name.
    pub fn name(&self) -> &str {
        self.name.as_str()
    }

    /// Returns the projected intensity integral over accepted Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters are invalid, runtime
    /// evaluation fails, or an intensity is not positive.
    pub fn accepted_integral(&self, free: &[f64]) -> LikelihoodResult<f64> {
        if let Some(normalization) = &self.projected_normalization {
            let global = self.projected_params.global_layout.values(free)?;
            let local = self.projected_params.project(&global)?;
            return normalization
                .value(&local, &self.execution)
                .map_err(LikelihoodError::from);
        }
        self.projected_integral(free, &self.projected_accepted_mc, "accepted MC")
    }

    /// Returns the projected intensity integral over generated Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters are invalid, runtime
    /// evaluation fails, or an intensity is not positive.
    pub fn generated_integral(&self, free: &[f64]) -> LikelihoodResult<f64> {
        self.projected_integral(free, &self.projected_generated_mc, "generated MC")
    }

    /// Returns per-event projected weights over generated Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters or integrals are invalid,
    /// generated data cannot be read, or runtime evaluation fails.
    pub fn weights(&self, free: &[f64]) -> LikelihoodResult<Vec<f64>> {
        let intensities = self.intensities(free)?;
        let mut output = Vec::with_capacity(intensities.len());
        let mut offset = 0;
        for batch in self
            .generated_mc_source
            .batches()
            .map_err(|e| LikelihoodError::Runtime(RuntimeError::Data(e.to_string())))?
        {
            let batch =
                batch.map_err(|e| LikelihoodError::Runtime(RuntimeError::Data(e.to_string())))?;
            output.extend(
                (0..batch.len()).map(|row| batch.weights_at(row) * intensities[offset + row]),
            );
            offset += batch.len();
        }
        Ok(output)
    }

    /// Returns projected intensities over generated Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters are invalid, generated data
    /// cannot be read, or runtime evaluation fails.
    pub fn intensities(&self, free: &[f64]) -> LikelihoodResult<Vec<f64>> {
        let global = self.projected_params.global_layout.values(free)?;
        let local = self.projected_params.project(&global)?;
        let mut output = Vec::new();
        for batch in self
            .generated_mc_source
            .batches()
            .map_err(|e| LikelihoodError::Runtime(RuntimeError::Data(e.to_string())))?
        {
            let batch =
                batch.map_err(|e| LikelihoodError::Runtime(RuntimeError::Data(e.to_string())))?;
            output.extend(
                self.projected_plan
                    .evaluate_batch(&local, &batch)?
                    .into_iter()
                    .map(|value| value.re),
            );
        }
        Ok(output)
    }

    fn projected_integral(
        &self,
        free: &[f64],
        dataset: &PreparedDataset,
        name: &'static str,
    ) -> LikelihoodResult<f64> {
        let global = self.projected_params.global_layout.values(free)?;
        let local = self.projected_params.project(&global)?;
        self.projected_plan
            .reduce(
                &self.execution,
                &local,
                dataset,
                ReductionPlan::weighted_nonnegative_real(),
            )
            .map_err(|error| map_reduction_error(name, error))
    }
}

impl IntensityIntegrals {
    pub(crate) fn with_data_weight_sum(&self, data_weight_sum: f64) -> Self {
        let mut integrals = self.clone();
        integrals.data_weight_sum = data_weight_sum;
        integrals
    }

    /// Returns whether the source likelihood term determines an absolute rate.
    pub fn has_absolute_rate(&self) -> bool {
        self.has_absolute_rate
    }

    /// Returns retained prepared-dataset and normalization bytes.
    pub fn resident_bytes(&self) -> usize {
        self.accepted_mc
            .stats()
            .resident_bytes()
            .saturating_add(self.generated_mc.stats().resident_bytes())
            .saturating_add(
                self.normalization
                    .as_ref()
                    .map_or(0, |normalization| normalization.resident_bytes()),
            )
    }

    /// Returns the source likelihood term name.
    pub fn name(&self) -> &str {
        self.name.as_str()
    }

    /// Returns the prepared accepted Monte Carlo dataset.
    pub fn accepted_mc(&self) -> &PreparedDataset {
        &self.accepted_mc
    }

    /// Returns the prepared generated Monte Carlo dataset.
    pub fn generated_mc(&self) -> &PreparedDataset {
        &self.generated_mc
    }

    /// Returns the accepted Monte Carlo source dataset.
    pub fn accepted_mc_source(&self) -> &Dataset {
        &self.accepted_mc_source
    }

    /// Returns the generated Monte Carlo source dataset.
    pub fn generated_mc_source(&self) -> &Dataset {
        &self.generated_mc_source
    }

    /// Returns the observed dataset's total event weight.
    pub fn data_weight_sum(&self) -> f64 {
        self.data_weight_sum
    }

    /// Returns the intensity integral over accepted Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters are invalid, runtime
    /// evaluation fails, or an intensity is not positive.
    pub fn accepted_integral(&self, free: &[f64]) -> LikelihoodResult<f64> {
        let params = self.projection.global_layout.values(free)?;
        let local_params = self.projection.project(&params)?;
        if let Some(normalization) = &self.normalization {
            return normalization
                .value(&local_params, &self.execution)
                .map_err(LikelihoodError::from);
        }
        self.weighted_intensity_sum(&local_params, &self.accepted_mc, "accepted MC")
    }

    /// Returns the intensity integral over generated Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters are invalid, runtime
    /// evaluation fails, or an intensity is not positive.
    pub fn generated_integral(&self, free: &[f64]) -> LikelihoodResult<f64> {
        let params = self.projection.global_layout.values(free)?;
        let local_params = self.projection.project(&params)?;
        self.weighted_intensity_sum(&local_params, &self.generated_mc, "generated MC")
    }

    /// Returns selected intensities over accepted Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters or dataset evaluation fail.
    pub fn accepted_intensities(&self, free: &[f64]) -> LikelihoodResult<Vec<f64>> {
        self.intensities(free, &self.accepted_mc_source)
    }

    pub(crate) fn visit_accepted_raw_prepared_intensities_many<F>(
        &self,
        free: &[&[f64]],
        parameter_contexts: &[String],
        consume: F,
    ) -> LikelihoodResult<()>
    where
        F: FnMut(usize, usize, &[f64]) + Send,
    {
        self.visit_prepared_intensities_many(
            free,
            parameter_contexts,
            &self.accepted_mc,
            &self.accepted_mc_source,
            None,
            consume,
        )?;
        Ok(())
    }

    /// Returns selected intensities over generated Monte Carlo.
    ///
    /// # Errors
    ///
    /// Returns [`LikelihoodError`] when parameters or dataset evaluation fail.
    pub fn generated_intensities(&self, free: &[f64]) -> LikelihoodResult<Vec<f64>> {
        self.intensities(free, &self.generated_mc_source)
    }

    pub(crate) fn visit_generated_prepared_intensities_many<F>(
        &self,
        free: &[&[f64]],
        parameter_contexts: &[String],
        consume: F,
    ) -> LikelihoodResult<()>
    where
        F: FnMut(usize, usize, &[f64]) + Send,
    {
        self.visit_prepared_intensities_many(
            free,
            parameter_contexts,
            &self.generated_mc,
            &self.generated_mc_source,
            None,
            consume,
        )?;
        Ok(())
    }

    fn weighted_intensity_sum(
        &self,
        params: &ParamValues,
        dataset: &PreparedDataset,
        name: &'static str,
    ) -> LikelihoodResult<f64> {
        self.plan
            .reduce(
                &self.execution,
                params,
                dataset,
                ReductionPlan::weighted_nonnegative_real(),
            )
            .map_err(|error| map_reduction_error(name, error))
    }

    fn intensities(&self, free: &[f64], dataset: &Dataset) -> LikelihoodResult<Vec<f64>> {
        let global = self.projection.global_layout.values(free)?;
        let local = self.projection.project(&global)?;
        let mut output = Vec::new();
        for batch in dataset
            .batches()
            .map_err(|error| LikelihoodError::Runtime(RuntimeError::Data(error.to_string())))?
        {
            let batch = batch
                .map_err(|error| LikelihoodError::Runtime(RuntimeError::Data(error.to_string())))?;
            output.extend(
                self.plan
                    .evaluate_batch(&local, &batch)?
                    .into_iter()
                    .map(|value| value.re),
            );
        }
        Ok(output)
    }

    fn visit_prepared_intensities_many<F>(
        &self,
        free: &[&[f64]],
        parameter_contexts: &[String],
        dataset: &PreparedDataset,
        source: &Dataset,
        reduction: Option<ReductionPlan>,
        mut consume: F,
    ) -> LikelihoodResult<Vec<f64>>
    where
        F: FnMut(usize, usize, &[f64]) + Send,
    {
        let local = self.project_many(free)?;
        let parameter_sets = local
            .iter()
            .zip(parameter_contexts)
            .map(|(parameters, context)| (parameters, context.as_str()))
            .collect::<Vec<_>>();
        if parameter_sets.len() != local.len() {
            return Err(LikelihoodError::Runtime(RuntimeError::InvalidShape {
                index: 0,
                message: "parameter values and evaluation contexts have different lengths".into(),
            }));
        }
        self.plan
            .visit_prepared_many_parallel(
                &self.execution,
                &parameter_sets,
                dataset,
                source,
                reduction,
                |offset, parameter_index, values| {
                    let real = values.iter().map(|value| value.re).collect::<Vec<f64>>();
                    consume(offset, parameter_index, &real);
                    Ok(())
                },
            )
            .map_err(LikelihoodError::from)
    }

    fn project_many(&self, free: &[&[f64]]) -> LikelihoodResult<Vec<ParamValues>> {
        free.iter()
            .map(|free| {
                let global = self.projection.global_layout.values(free)?;
                self.projection.project(&global)
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
struct ParamProjection {
    global_layout: Arc<ParamLayout>,
    local_layout: Arc<ParamLayout>,
    global_ids: Vec<ParamId>,
    local_free_to_global_free: Vec<usize>,
}

impl ParamProjection {
    fn new(
        global_layout: Arc<ParamLayout>,
        local_layout: &ParamLayout,
        term: &str,
    ) -> LikelihoodResult<Self> {
        let global_ids = local_layout
            .specs()
            .iter()
            .map(|spec| {
                global_layout
                    .id(spec.name())
                    .ok_or_else(|| LikelihoodError::MissingParameter {
                        term: term.to_owned(),
                        parameter: spec.name().to_owned(),
                    })
            })
            .collect::<LikelihoodResult<_>>()?;
        let local_free_to_global_free = local_layout
            .free_params()
            .iter()
            .map(|local_id| {
                let name = local_layout.name(*local_id)?;
                let global_id =
                    global_layout
                        .id(name)
                        .ok_or_else(|| LikelihoodError::MissingParameter {
                            term: term.to_owned(),
                            parameter: name.to_owned(),
                        })?;
                global_layout
                    .free_id(global_id)?
                    .map(|id| id.index())
                    .ok_or(LikelihoodError::ParameterLayoutMismatch)
            })
            .collect::<LikelihoodResult<Vec<_>>>()?;
        Ok(Self {
            global_layout,
            local_layout: Arc::new(local_layout.clone()),
            global_ids,
            local_free_to_global_free,
        })
    }

    fn project(&self, params: &ParamValues) -> LikelihoodResult<ParamValues> {
        check_params(&self.global_layout, params)?;
        let free = self
            .local_layout
            .free_params()
            .iter()
            .map(|local_id| params.get(self.global_ids[local_id.index()]))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self.local_layout.values(&free)?)
    }

    fn scatter_gradient(&self, local: &[f64], global: &mut [f64]) -> LikelihoodResult<()> {
        if local.len() != self.local_free_to_global_free.len() {
            return Err(LikelihoodError::GradientLengthMismatch {
                expected: self.local_free_to_global_free.len(),
                actual: local.len(),
            });
        }
        if global.len() != self.global_layout.n_free() {
            return Err(LikelihoodError::GradientLengthMismatch {
                expected: self.global_layout.n_free(),
                actual: global.len(),
            });
        }
        for (derivative, target) in local.iter().zip(&self.local_free_to_global_free) {
            global[*target] += derivative;
        }
        Ok(())
    }
}

fn check_params(layout: &ParamLayout, params: &ParamValues) -> LikelihoodResult<()> {
    if params.layout().specs() == layout.specs() {
        Ok(())
    } else {
        Err(LikelihoodError::ParameterLayoutMismatch)
    }
}

pub(crate) fn map_reduction_error(
    dataset: &'static str,
    error: laddu_runtime::RuntimeError,
) -> LikelihoodError {
    match error {
        laddu_runtime::RuntimeError::Reduction(
            laddu_compile::ReductionError::NonPositiveValue { value, .. },
        ) => LikelihoodError::NonPositiveIntensity { dataset, value },
        error => error.into(),
    }
}

fn positive_integral(dataset: &'static str, value: f64) -> LikelihoodResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(LikelihoodError::NonPositiveIntensity { dataset, value })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use approx::assert_relative_eq;
    #[cfg(feature = "wgpu")]
    use laddu_compile::CompileOptions;
    use laddu_compile::CompiledModel;
    use laddu_data::{
        data::{CacheStorage, Dataset, EventBatch, OwnedEvent},
        schema::Schema,
    };
    use laddu_expr::{
        Expr, complex, event_scalar, matrix, parameter, parameters::Parameter, solve, vector,
    };
    #[cfg(feature = "wgpu")]
    use laddu_expr::{dot, matvec};
    use laddu_runtime::{CpuOptions, Device, ExecutionOptions, JitPolicy, Precision, ThreadPolicy};
    #[cfg(feature = "wgpu")]
    use laddu_runtime::{GpuBackend, GpuOptions, MemoryBudget, MemoryPlan};

    use super::*;

    fn weighted_dataset(values: &[(f64, f64)]) -> Dataset {
        let schema = Arc::new(Schema::new(std::iter::empty::<&str>(), ["x"], true).unwrap());
        let batch = EventBatch::from_events(
            schema,
            values
                .iter()
                .map(|(x, weight)| OwnedEvent::weighted(vec![], vec![*x], *weight)),
        )
        .unwrap();
        Dataset::from_batches(vec![batch]).unwrap()
    }

    fn weighted_dataset_batches(values: &[(f64, f64)], ends: &[usize]) -> Dataset {
        let schema = Arc::new(Schema::new(std::iter::empty::<&str>(), ["x"], true).unwrap());
        let mut start = 0;
        let batches = ends
            .iter()
            .map(|&end| {
                let batch = EventBatch::from_events(
                    Arc::clone(&schema),
                    values[start..end]
                        .iter()
                        .map(|(x, weight)| OwnedEvent::weighted(vec![], vec![*x], *weight)),
                )
                .unwrap();
                start = end;
                batch
            })
            .collect::<Vec<_>>();
        assert_eq!(start, values.len());
        Dataset::from_batches(batches)
            .unwrap()
            .chunked(values.len())
            .unwrap()
    }

    fn single_term_likelihood(
        name: &str,
        model: &CompiledModel,
        data: &Dataset,
        accepted_mc: &Dataset,
    ) -> Likelihood {
        Likelihood::new([NllTerm::new(name, model, data, accepted_mc).unwrap()]).unwrap()
    }

    fn single_term_likelihood_with_execution(
        name: &str,
        model: &CompiledModel,
        data: &Dataset,
        accepted_mc: &Dataset,
        execution: Execution,
    ) -> Likelihood {
        Likelihood::with_execution(
            [NllTerm::new(name, model, data, accepted_mc).unwrap()],
            &execution,
        )
        .unwrap()
    }

    fn cpu_execution(precision: Precision, threads: ThreadPolicy, jit: JitPolicy) -> Execution {
        Execution::local(ExecutionOptions {
            device: Device::Cpu(CpuOptions { threads, jit }),
            precision,
            ..ExecutionOptions::default()
        })
        .unwrap()
    }

    #[cfg(feature = "wgpu")]
    fn wgpu_execution(memory_budget: Option<usize>) -> Execution {
        Execution::local(ExecutionOptions {
            device: Device::Gpu(GpuOptions {
                backend: GpuBackend::Wgpu,
                ..GpuOptions::default()
            }),
            memory: MemoryPlan {
                host: MemoryBudget::Auto,
                device: memory_budget.map(|bytes| MemoryBudget::Bytes(bytes as u64)),
            },
            precision: Precision::F32,
            ..ExecutionOptions::default()
        })
        .unwrap()
    }

    fn assert_evaluation_close(
        actual: &LikelihoodEvaluation,
        expected: &LikelihoodEvaluation,
        epsilon: f64,
    ) {
        assert_relative_eq!(actual.value(), expected.value(), epsilon = epsilon);
        assert_eq!(actual.gradient().len(), expected.gradient().len());
        for (actual, expected) in actual.gradient().iter().zip(expected.gradient()) {
            assert_relative_eq!(actual, expected, epsilon = epsilon);
        }
    }

    fn finite_difference_nll(
        likelihood: &Likelihood,
        params: &[f64],
        free_parameter: usize,
    ) -> f64 {
        let center = params[free_parameter];
        let h = 1.0e-6;
        let mut plus = params.to_vec();
        let mut minus = params.to_vec();
        plus[free_parameter] = center + h;
        minus[free_parameter] = center - h;
        (likelihood.nll(&plus).unwrap() - likelihood.nll(&minus).unwrap()) / (2.0 * h)
    }

    #[test]
    fn nll_uses_data_and_accepted_mc_reductions() {
        let expr = event_scalar("x") * parameter!("scale", initial: 0.5);
        let model = CompiledModel::from_expr(&expr).unwrap();
        let data = weighted_dataset(&[(2.0, 1.0), (3.0, 1.0)]);
        let accepted_mc = weighted_dataset(&[(4.0, 1.0)]);
        let likelihood = single_term_likelihood("data", &model, &data, &accepted_mc);
        let params = likelihood.default_params();

        let expected = 2.0 * (2.0 * 2.0_f64.ln() - 1.0_f64.ln() - 1.5_f64.ln());
        assert_relative_eq!(likelihood.nll(&params).unwrap(), expected);
    }

    #[test]
    fn extended_nll_uses_expected_yield_and_has_an_analytic_gradient() {
        let expr = event_scalar("x") * parameter!("scale", initial: 0.5);
        let model = CompiledModel::from_expr(&expr).unwrap();
        let data = weighted_dataset(&[(2.0, 1.0), (3.0, 1.0)]);
        let accepted_mc = weighted_dataset(&[(4.0, 1.0)]);
        let likelihood =
            Likelihood::new([
                ExtendedNllTerm::new("extended", &model, &data, &accepted_mc).unwrap(),
            ])
            .unwrap();
        let params = likelihood.default_params();
        let evaluation = likelihood.nll_with_gradient(&params).unwrap();
        let expected = 2.0 * (2.0 - 1.0_f64.ln() - 1.5_f64.ln());

        assert_relative_eq!(evaluation.value(), expected);
        assert_relative_eq!(
            evaluation.gradient()[0],
            finite_difference_nll(&likelihood, &params, 0),
            epsilon = 1.0e-8
        );
    }

    #[test]
    fn likelihood_accepts_free_slices_and_generates_free_parameters() {
        let scale = laddu_expr::Expr::from(Parameter::free("scale").with_initial((0.25, 0.75)));
        let offset = laddu_expr::Expr::from(Parameter::fixed("offset", 1.0));
        let model = CompiledModel::from_expr(&(event_scalar("x") * scale + offset)).unwrap();
        let data = weighted_dataset(&[(1.0, 1.0), (2.0, 1.0)]);
        let accepted = weighted_dataset(&[(1.5, 1.0), (2.5, 1.0)]);
        let likelihood = single_term_likelihood("slice", &model, &data, &accepted);

        assert_eq!(likelihood.default_params(), vec![0.5]);
        assert_eq!(likelihood.sample_initial(0), vec![0.5513138035955086]);
        assert_eq!(
            likelihood.params_with(|parameter| parameter.name().len() as f64),
            vec![5.0]
        );
        assert!(likelihood.nll(&[0.5f64]).unwrap().is_finite());
        assert!(matches!(
            likelihood.nll(&[]),
            Err(LikelihoodError::Params(ParamError::FreeLengthMismatch {
                expected: 1,
                actual: 0
            }))
        ));
    }

    #[test]
    fn nll_gradient_matches_finite_difference() {
        let scale = laddu_expr::Expr::from(parameter!("scale", initial: 0.7));
        let expr = (event_scalar("x") + scale).powi(2);
        let model = CompiledModel::from_expr(&expr).unwrap();
        let data = weighted_dataset(&[(0.3, 1.0), (1.1, 2.0)]);
        let accepted_mc = weighted_dataset(&[(0.5, 1.5), (1.7, 0.8)]);
        let likelihood = single_term_likelihood("data", &model, &data, &accepted_mc);
        let params = likelihood.default_params();
        let evaluation = likelihood.nll_with_gradient(&params).unwrap();

        assert_relative_eq!(evaluation.value(), likelihood.nll(&params).unwrap());
        assert_relative_eq!(
            evaluation.gradient()[0],
            finite_difference_nll(&likelihood, &params, 0),
            epsilon = 1.0e-8
        );
    }

    #[test]
    fn full_fraction_stochastic_evaluation_matches_exact_likelihood() {
        let scale = laddu_expr::Expr::from(parameter!("scale", initial: 0.7));
        let model = CompiledModel::from_expr(&(event_scalar("x") + scale).powi(2)).unwrap();
        let data = weighted_dataset(&[(0.3, 1.0), (1.1, 2.0), (1.8, 0.5)]);
        let accepted_mc = weighted_dataset(&[(0.5, 1.5), (1.7, 0.8)]);
        let likelihood = single_term_likelihood("data", &model, &data, &accepted_mc);
        let params = likelihood.default_params();
        let exact = likelihood.nll_with_gradient(&params).unwrap();
        let stochastic = likelihood
            .stochastic_nll_with_gradient(&params, 1.0, 42)
            .unwrap();

        assert_evaluation_close(&stochastic, &exact, 1.0e-12);
        assert!(matches!(
            likelihood.stochastic_nll_with_gradient(&params, 0.0, 42),
            Err(LikelihoodError::InvalidBatchFraction(0.0))
        ));
    }

    #[test]
    fn likelihood_is_invariant_under_dataset_batching() {
        let x = event_scalar("x");
        let coupling = laddu_expr::Expr::from(parameter!("coupling", initial: 0.35));
        let matrix = matrix([
            [x.clone() + 2.0, complex(coupling.clone(), 0.15)],
            [complex(-0.2, coupling), 3.5.into()],
        ]);
        let amplitude = solve(matrix, vector([x.sin() + 1.0, complex(x.cos(), 0.5)])).component(1);
        let model = CompiledModel::from_expr(&(amplitude.norm_sqr() + 0.25)).unwrap();
        let values = [
            (0.15, 0.7),
            (0.35, 1.2),
            (0.65, 0.5),
            (0.95, 1.8),
            (1.25, 0.9),
            (1.55, 1.1),
            (1.85, 0.6),
        ];
        let one_batch = weighted_dataset_batches(&values, &[values.len()]);
        let two_batches = weighted_dataset_batches(&values, &[3, values.len()]);
        let uneven_batches = weighted_dataset_batches(&values, &[1, 2, 6, values.len()]);
        let streaming = weighted_dataset_batches(&values, &[2, 5, values.len()]).streaming();

        let reference = single_term_likelihood("reference", &model, &one_batch, &one_batch);
        let two = single_term_likelihood("two", &model, &two_batches, &two_batches);
        let uneven = single_term_likelihood("uneven", &model, &uneven_batches, &uneven_batches);
        let serial = single_term_likelihood_with_execution(
            "serial",
            &model,
            &streaming,
            &streaming,
            Execution::local(ExecutionOptions {
                device: Device::Cpu(CpuOptions {
                    threads: ThreadPolicy::Serial,
                    ..CpuOptions::default()
                }),
                ..ExecutionOptions::default()
            })
            .unwrap(),
        );
        let fixed = single_term_likelihood_with_execution(
            "fixed",
            &model,
            &two_batches,
            &streaming,
            Execution::local(ExecutionOptions {
                device: Device::Cpu(CpuOptions {
                    threads: ThreadPolicy::Fixed(2),
                    ..CpuOptions::default()
                }),
                ..ExecutionOptions::default()
            })
            .unwrap(),
        );
        let expected = reference
            .nll_with_gradient(&reference.default_params())
            .unwrap();

        for actual in [
            two.nll_with_gradient(&two.default_params()).unwrap(),
            uneven.nll_with_gradient(&uneven.default_params()).unwrap(),
            serial.nll_with_gradient(&serial.default_params()).unwrap(),
            fixed.nll_with_gradient(&fixed.default_params()).unwrap(),
        ] {
            assert_relative_eq!(actual.value(), expected.value(), epsilon = 1.0e-12);
            assert_eq!(actual.gradient().len(), expected.gradient().len());
            for (actual, expected) in actual.gradient().iter().zip(expected.gradient()) {
                assert_relative_eq!(actual, expected, epsilon = 1.0e-11);
            }
        }
        assert_eq!(
            reference.terms()[0]
                .as_intensity()
                .unwrap()
                .data()
                .unwrap()
                .stats()
                .storage(),
            CacheStorage::Resident
        );
        let streaming_stats = serial.terms()[0]
            .as_intensity()
            .unwrap()
            .data()
            .unwrap()
            .stats();
        assert_eq!(streaming_stats.storage(), CacheStorage::Streaming);
        assert_eq!(streaming_stats.resident_bytes(), 0);
        assert_eq!(streaming_stats.local_batches(), 1);
    }

    #[test]
    fn f32_cpu_likelihood_matches_across_resident_streaming_and_batches() {
        let x = event_scalar("x");
        let coupling = laddu_expr::Expr::from(parameter!("coupling", initial: 0.35));
        let matrix = matrix([
            [x.clone() + 2.0, complex(coupling.clone(), 0.15)],
            [complex(-0.2, coupling), 3.5.into()],
        ]);
        let amplitude = solve(matrix, vector([x.sin() + 1.0, complex(x.cos(), 0.5)])).component(1);
        let model = CompiledModel::from_expr(&(amplitude.norm_sqr() + 0.25)).unwrap();
        let values = [
            (0.15, 0.7),
            (0.35, 1.2),
            (0.65, 0.5),
            (0.95, 1.8),
            (1.25, 0.9),
            (1.55, 1.1),
            (1.85, 0.6),
        ];
        let one_batch = weighted_dataset_batches(&values, &[values.len()]);
        let two_batches = weighted_dataset_batches(&values, &[3, values.len()]);
        let streaming = weighted_dataset_batches(&values, &[2, 5, values.len()]).streaming();
        let interpreter = cpu_execution(Precision::F32, ThreadPolicy::Serial, JitPolicy::Disabled);
        let threaded = cpu_execution(Precision::F32, ThreadPolicy::Fixed(2), JitPolicy::Disabled);

        let reference = single_term_likelihood_with_execution(
            "reference",
            &model,
            &one_batch,
            &one_batch,
            interpreter.clone(),
        );
        let expected = reference
            .nll_with_gradient(&reference.default_params())
            .unwrap();

        let cases = [
            single_term_likelihood_with_execution(
                "resident",
                &model,
                &two_batches,
                &two_batches,
                interpreter.clone(),
            ),
            single_term_likelihood_with_execution(
                "streaming",
                &model,
                &streaming,
                &streaming,
                interpreter.clone(),
            ),
            single_term_likelihood_with_execution(
                "mixed",
                &model,
                &two_batches,
                &streaming,
                threaded,
            ),
        ];

        for likelihood in cases {
            let actual = likelihood
                .nll_with_gradient(&likelihood.default_params())
                .unwrap();
            assert_evaluation_close(&actual, &expected, 5.0e-5);
        }

        #[cfg(feature = "jit")]
        {
            let jit = cpu_execution(Precision::F32, ThreadPolicy::Fixed(2), JitPolicy::Enabled);
            for likelihood in [
                single_term_likelihood_with_execution(
                    "jit-resident",
                    &model,
                    &two_batches,
                    &two_batches,
                    jit.clone(),
                ),
                single_term_likelihood_with_execution(
                    "jit-streaming",
                    &model,
                    &streaming,
                    &streaming,
                    jit.clone(),
                ),
                single_term_likelihood_with_execution(
                    "jit-mixed",
                    &model,
                    &two_batches,
                    &streaming,
                    jit,
                ),
            ] {
                let actual = likelihood
                    .nll_with_gradient(&likelihood.default_params())
                    .unwrap();
                assert_evaluation_close(&actual, &expected, 5.0e-5);
            }
        }

        let streaming_likelihood = single_term_likelihood_with_execution(
            "streaming-stats",
            &model,
            &streaming,
            &streaming,
            interpreter,
        );
        let streaming_stats = streaming_likelihood.terms()[0]
            .as_intensity()
            .unwrap()
            .data()
            .unwrap()
            .stats();
        assert_eq!(streaming_stats.storage(), CacheStorage::Streaming);
        assert_eq!(streaming_stats.resident_bytes(), 0);
        assert_eq!(streaming_stats.local_batches(), 1);
    }

    #[test]
    fn likelihood_nll_uses_configured_f32_scalar_execution() {
        let dataset = weighted_dataset(&[(1.0, 1.0), (2.0, 1.0)]);
        let scale = laddu_expr::Expr::from(parameter!("scale", initial: 1.0));
        let model = CompiledModel::from_expr(&(event_scalar("x") + scale)).unwrap();
        let likelihood = single_term_likelihood_with_execution(
            "f32",
            &model,
            &dataset,
            &dataset,
            cpu_execution(Precision::F32, ThreadPolicy::Serial, JitPolicy::Auto),
        );

        let expected = 2.0 * (2.0 * 5.0_f64.ln() - 2.0_f32.ln() as f64 - 3.0_f32.ln() as f64);
        assert_eq!(
            likelihood.nll(&likelihood.default_params()).unwrap(),
            expected
        );
    }

    #[test]
    fn likelihood_domain_checks_follow_reduction_weights_and_totals() {
        let scale = laddu_expr::Expr::from(parameter!("scale", initial: 0.0));
        let model = CompiledModel::from_expr(&(event_scalar("x") + scale)).unwrap();
        let data = weighted_dataset(&[(0.0, 0.0), (2.0, -1.0), (3.0, 2.0)]);
        let accepted = weighted_dataset(&[(0.0, 1.0), (1.0, -1.0), (2.0, 1.0)]);
        let policies = [
            JitPolicy::Disabled,
            #[cfg(feature = "jit")]
            JitPolicy::Enabled,
        ];
        for jit in policies {
            let execution = cpu_execution(Precision::F64, ThreadPolicy::Serial, jit);
            let likelihood = single_term_likelihood_with_execution(
                "domain",
                &model,
                &data,
                &accepted,
                execution.clone(),
            );
            let expected = 2.0 * (2.0_f64.ln() - 2.0 * 3.0_f64.ln());
            assert_relative_eq!(likelihood.nll(&[0.0]).unwrap(), expected);
            let result = likelihood.nll_with_gradient(&[0.0]).unwrap();
            assert_relative_eq!(result.value(), expected);
            assert_relative_eq!(result.gradient()[0], 5.0 / 3.0);

            for weight in [-1.0, 1.0] {
                let invalid = weighted_dataset(&[(0.0, weight), (3.0, 2.0)]);
                let likelihood = single_term_likelihood_with_execution(
                    "data",
                    &model,
                    &invalid,
                    &accepted,
                    execution.clone(),
                );
                assert!(matches!(
                    likelihood.nll(&[0.0]),
                    Err(LikelihoodError::NonPositiveIntensity {
                        dataset: "data",
                        ..
                    })
                ));
                assert!(matches!(
                    likelihood.nll_with_gradient(&[0.0]),
                    Err(LikelihoodError::NonPositiveIntensity {
                        dataset: "data",
                        ..
                    })
                ));
            }
            for invalid in [
                weighted_dataset(&[(0.0, 1.0), (2.0, -1.0)]),
                weighted_dataset(&[(0.0, 1.0), (2.0, 0.0)]),
                weighted_dataset(&[(-1.0, 1.0), (2.0, 1.0)]),
            ] {
                let likelihood = single_term_likelihood_with_execution(
                    "mc",
                    &model,
                    &data,
                    &invalid,
                    execution.clone(),
                );
                assert!(matches!(
                    likelihood.nll(&[0.0]),
                    Err(LikelihoodError::NonPositiveIntensity {
                        dataset: "accepted MC",
                        ..
                    })
                ));
                assert!(matches!(
                    likelihood.nll_with_gradient(&[0.0]),
                    Err(LikelihoodError::NonPositiveIntensity {
                        dataset: "accepted MC",
                        ..
                    })
                ));
            }
        }
    }

    #[test]
    fn partial_bootstrap_preserves_original_draws_and_wrapped_seeds() {
        use crate::{BootstrapFitError, Ensemble};

        let scale = laddu_expr::Expr::from(parameter!("scale", initial: 0.0));
        let model = CompiledModel::from_expr(&(event_scalar("x") + scale)).unwrap();
        let dataset = weighted_dataset(&[(1.0, 1.0), (2.0, 1.0)]);
        let likelihood = Arc::new(single_term_likelihood(
            "bootstrap",
            &model,
            &dataset,
            &dataset,
        ));
        let fit = |_: &Arc<Likelihood>, index| {
            if index == 1 {
                Err("domain")
            } else {
                Ok(vec![index as f64])
            }
        };
        let partial =
            Ensemble::bootstrap_fit_partial(&likelihood, 3, u64::MAX, fit, |_| true).unwrap();
        let ensemble = partial.ensemble.unwrap();
        assert_eq!(ensemble.draw_ids(), &[0, 2]);
        assert_eq!(ensemble.draws(), &[vec![0.0], vec![2.0]]);
        assert_eq!(ensemble.replicas().len(), 2);
        assert_eq!(partial.failures[0].index, 1);
        assert_eq!(partial.failures[0].seed, 0);
        assert!(matches!(
            Ensemble::bootstrap_fit(&likelihood, 3, u64::MAX, fit),
            Err(BootstrapFitError::Fit {
                index: 1,
                seed: 0,
                source: "domain"
            })
        ));
        let all_failed =
            Ensemble::bootstrap_fit_partial(&likelihood, 3, 0, |_, _| Err("domain"), |_| true)
                .unwrap();
        assert!(all_failed.ensemble.is_none());
        assert_eq!(all_failed.failures.len(), 3);
    }

    #[cfg(feature = "mpi")]
    #[mpi_test::mpi_test(np = [2, 3, 4])]
    fn mpi_likelihood_matches_local_reference_without_multiplying_penalties() {
        use mpi::traits::Communicator;

        let universe = mpi::initialize().unwrap();
        let world = universe.world();
        let values = [(0.4, 1.5), (1.2, 0.75)];
        let resident = weighted_dataset_batches(&values, &[1, values.len()]);
        let streaming = weighted_dataset_batches(&values, &[1, values.len()]).streaming();
        let scale = laddu_expr::Expr::from(parameter!("scale", initial: 0.6));
        let model = CompiledModel::from_expr(&(event_scalar("x") + scale).powi(2)).unwrap();

        let reference = Likelihood::new_boxed([
            NllTerm::new("data", &model, &resident, &streaming)
                .unwrap()
                .boxed(),
            RidgePenalty::new("ridge", ["scale"], 0.3).unwrap().boxed(),
        ])
        .unwrap();
        let distributed = Likelihood::with_execution_boxed(
            [
                NllTerm::new("data", &model, &resident, &streaming)
                    .unwrap()
                    .boxed(),
                RidgePenalty::new("ridge", ["scale"], 0.3).unwrap().boxed(),
            ],
            &Execution::distributed(
                ExecutionOptions {
                    device: Device::Cpu(CpuOptions {
                        threads: ThreadPolicy::Serial,
                        ..CpuOptions::default()
                    }),
                    partitioning: laddu_data::io::Partitioning::Contiguous,
                    ..ExecutionOptions::default()
                },
                &world,
            )
            .unwrap(),
        )
        .unwrap();

        let expected = reference
            .nll_with_gradient(&reference.default_params())
            .unwrap();
        let actual = distributed
            .nll_with_gradient(&distributed.default_params())
            .unwrap();
        assert_relative_eq!(actual.value(), expected.value(), epsilon = 1.0e-12);
        assert_relative_eq!(
            actual.gradient()[0],
            expected.gradient()[0],
            epsilon = 1.0e-11
        );
        let expected_term = reference.terms()[0].as_intensity().unwrap();
        let actual_term = distributed.terms()[0].as_intensity().unwrap();
        assert_relative_eq!(
            actual_term
                .accepted_normalization(&distributed.default_params())
                .unwrap(),
            expected_term
                .accepted_normalization(&reference.default_params())
                .unwrap(),
            epsilon = 1.0e-12
        );
        assert_relative_eq!(
            actual_term
                .data_log_intensity_sum(&distributed.default_params())
                .unwrap(),
            expected_term
                .data_log_intensity_sum(&reference.default_params())
                .unwrap(),
            epsilon = 1.0e-12
        );

        let stats = distributed.terms()[0]
            .as_intensity()
            .unwrap()
            .data()
            .unwrap()
            .stats();
        assert_eq!(stats.global_events(), values.len());
        assert!(stats.local_events() <= 1 || world.size() <= 2);
    }

    #[cfg(all(feature = "mpi", feature = "wgpu"))]
    #[mpi_test::mpi_test(np = [2, 3])]
    fn mpi_wgpu_likelihood_matches_local_wgpu_reference_across_storage_modes() {
        use mpi::traits::Communicator;

        let universe = mpi::initialize().unwrap();
        let world = universe.world();
        let values = [
            (0.15, 0.7),
            (0.35, 1.2),
            (0.65, 0.5),
            (0.95, 1.8),
            (1.25, 0.9),
            (1.55, 1.1),
            (1.85, 0.6),
        ];
        let accepted_values = [
            (0.25, 0.5),
            (0.55, 1.0),
            (0.85, 1.5),
            (1.15, 0.75),
            (1.45, 1.25),
        ];
        let data = weighted_dataset_batches(&values, &[2, 5, values.len()]);
        let accepted = weighted_dataset_batches(&accepted_values, &[1, 3, accepted_values.len()]);
        let streaming_data = data.clone().streaming();
        let streaming_accepted = accepted.clone().streaming();
        let x = event_scalar("x");
        let scale = laddu_expr::Expr::from(parameter!("scale", initial: 0.5));
        let offset = laddu_expr::Expr::from(parameter!("offset", initial: 1.25));
        let model = CompiledModel::from_expr(&((x * scale + offset + 2.0).powi(2) + 0.1)).unwrap();

        let local = single_term_likelihood_with_execution(
            "local",
            &model,
            &data,
            &accepted,
            wgpu_execution(Some(256)),
        );
        let expected = local.nll_with_gradient(&local.default_params()).unwrap();

        let make_distributed = |name, data: &Dataset, accepted: &Dataset| {
            single_term_likelihood_with_execution(
                name,
                &model,
                data,
                accepted,
                Execution::distributed(
                    ExecutionOptions {
                        device: Device::Gpu(GpuOptions {
                            backend: GpuBackend::Wgpu,
                            ..GpuOptions::default()
                        }),
                        memory: MemoryPlan::host_device(
                            MemoryBudget::Auto,
                            MemoryBudget::Bytes(256),
                        ),
                        precision: Precision::F32,
                        partitioning: laddu_data::io::Partitioning::Contiguous,
                        ..ExecutionOptions::default()
                    },
                    &world,
                )
                .unwrap(),
            )
        };
        let resident = make_distributed("resident", &data, &accepted);
        let streaming = make_distributed("streaming", &streaming_data, &streaming_accepted);
        let mixed = make_distributed("mixed", &data, &streaming_accepted);

        for likelihood in [&resident, &streaming, &mixed] {
            let actual = likelihood
                .nll_with_gradient(&likelihood.default_params())
                .unwrap();
            assert_evaluation_close(&actual, &expected, 5.0e-4);
        }

        let stats = resident.terms()[0]
            .as_intensity()
            .unwrap()
            .data()
            .unwrap()
            .stats();
        assert_eq!(stats.global_events(), values.len());
        assert!(stats.local_events() <= values.len().div_ceil(world.size() as usize));
        assert_eq!(stats.storage(), CacheStorage::Resident);

        let streaming_stats = streaming.terms()[0]
            .as_intensity()
            .unwrap()
            .data()
            .unwrap()
            .stats();
        assert_eq!(streaming_stats.global_events(), values.len());
        assert_eq!(streaming_stats.storage(), CacheStorage::Streaming);
        assert_eq!(streaming_stats.resident_bytes(), 0);
    }

    #[cfg(feature = "mpi")]
    #[mpi_test::mpi_test(np = [2, 3])]
    fn mpi_likelihood_propagates_a_rank_local_error_without_deadlocking() {
        let universe = mpi::initialize().unwrap();
        let world = universe.world();
        let data = weighted_dataset_batches(&[(-1.0, 1.0), (2.0, 1.0)], &[2]);
        let accepted_mc = weighted_dataset_batches(&[(1.0, 1.0), (2.0, 1.0)], &[2]);
        let model = CompiledModel::from_expr(&event_scalar("x")).unwrap();
        let likelihood = Likelihood::with_execution(
            [NllTerm::new("data", &model, &data, &accepted_mc).unwrap()],
            &Execution::distributed(ExecutionOptions::default(), &world).unwrap(),
        )
        .unwrap();

        assert!(likelihood.nll(&likelihood.default_params()).is_err());
    }

    #[test]
    fn shared_parameters_are_merged_across_independent_models() {
        let model_a =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let model_b =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let data_a = weighted_dataset(&[(2.0, 1.0), (3.0, 1.0)]);
        let accepted_a = weighted_dataset(&[(4.0, 1.0)]);
        let data_b = weighted_dataset(&[(5.0, 2.0)]);
        let accepted_b = weighted_dataset(&[(6.0, 3.0)]);
        let likelihood = Likelihood::new([
            NllTerm::new("KsKs", &model_a, &data_a, &accepted_a).unwrap(),
            NllTerm::new("eta_pi", &model_b, &data_b, &accepted_b).unwrap(),
        ])
        .unwrap();

        assert_eq!(likelihood.params().len(), 1);
        assert_eq!(likelihood.params().specs()[0].name(), "scale");

        let params = likelihood.default_params();
        let term_a = 2.0 * (2.0 * 2.0_f64.ln() - 1.0_f64.ln() - 1.5_f64.ln());
        let term_b = 2.0 * (2.0 * 9.0_f64.ln() - 2.0 * 2.5_f64.ln());
        assert_relative_eq!(likelihood.nll(&params).unwrap(), term_a + term_b);
    }

    #[test]
    fn changing_shared_parameter_affects_all_terms() {
        let model_a =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let model_b =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let likelihood = Likelihood::new([
            NllTerm::new("a", &model_a, &data, &accepted).unwrap(),
            NllTerm::new("b", &model_b, &data, &accepted).unwrap(),
        ])
        .unwrap();
        let mut params = likelihood.default_params();
        params[0] = 1.0;

        let expected_term = 2.0 * (4.0_f64.ln() - 2.0_f64.ln());
        assert_relative_eq!(likelihood.nll(&params).unwrap(), 2.0 * expected_term);
    }

    #[test]
    fn shared_and_channel_specific_gradients_scatter_into_global_layout() {
        let shared = laddu_expr::Expr::from(parameter!("shared", initial: 0.4));
        let model_a = CompiledModel::from_expr(
            &(event_scalar("x") * shared.clone()
                + laddu_expr::Expr::from(parameter!("only_a", initial: 0.2))
                + 1.0),
        )
        .unwrap();
        let model_b = CompiledModel::from_expr(
            &(event_scalar("x") * shared
                + laddu_expr::Expr::from(parameter!("only_b", initial: -0.1))
                + 1.0),
        )
        .unwrap();
        let data = weighted_dataset(&[(0.5, 1.0), (1.2, 0.7)]);
        let accepted = weighted_dataset(&[(0.8, 1.3), (1.5, 0.9)]);
        let likelihood = Likelihood::new([
            NllTerm::new("a", &model_a, &data, &accepted).unwrap(),
            NllTerm::new("b", &model_b, &data, &accepted).unwrap(),
        ])
        .unwrap();
        let params = likelihood.default_params();
        let evaluation = likelihood.nll_with_gradient(&params).unwrap();

        for (parameter, derivative) in evaluation.gradient().iter().enumerate() {
            assert_relative_eq!(
                *derivative,
                finite_difference_nll(&likelihood, &params, parameter),
                epsilon = 1.0e-8
            );
        }
    }

    #[test]
    fn incompatible_shared_parameter_specs_are_rejected() {
        let model_a =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let model_b =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 1.0)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let err = Likelihood::new([
            NllTerm::new("a", &model_a, &data, &accepted).unwrap(),
            NllTerm::new("b", &model_b, &data, &accepted).unwrap(),
        ])
        .unwrap_err();

        assert!(matches!(
            err,
            LikelihoodError::Params(ParamError::ParameterConflict { ref name, .. })
                if name == "scale"
        ));
    }

    #[test]
    fn unique_channel_parameters_remain_separate() {
        let model_a =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale_ksks", initial: 0.5)))
                .unwrap();
        let model_b = CompiledModel::from_expr(
            &(event_scalar("x") * parameter!("scale_eta_pi", initial: 0.5)),
        )
        .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let likelihood = Likelihood::new([
            NllTerm::new("KsKs", &model_a, &data, &accepted).unwrap(),
            NllTerm::new("eta_pi", &model_b, &data, &accepted).unwrap(),
        ])
        .unwrap();

        assert_eq!(likelihood.params().len(), 2);
        assert!(likelihood.params().id("scale_ksks").is_some());
        assert!(likelihood.params().id("scale_eta_pi").is_some());
    }

    #[test]
    fn ridge_and_lasso_terms_add_penalties() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0), (3.0, 1.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let likelihood = Likelihood::new_boxed([
            NllTerm::new("data", &model, &data, &accepted)
                .unwrap()
                .boxed(),
            RidgePenalty::new("ridge", ["scale"], 2.0).unwrap().boxed(),
            LassoPenalty::new("lasso", ["scale"], 3.0).unwrap().boxed(),
        ])
        .unwrap();
        let params = likelihood.default_params();

        let nll = 2.0 * (2.0 * 2.0_f64.ln() - 1.0_f64.ln() - 1.5_f64.ln());
        let penalty = 2.0 * (2.0 * 0.5_f64.powi(2) + 3.0 * 0.5_f64.abs());
        let result = likelihood.nll_with_gradient(&params).unwrap();
        assert_relative_eq!(result.value(), nll + penalty);
        assert_relative_eq!(result.gradient()[0], 10.0);
    }

    #[test]
    fn penalty_terms_reject_missing_parameters() {
        let err =
            Likelihood::new([RidgePenalty::new("ridge", ["missing"], 1.0).unwrap()]).unwrap_err();

        assert!(matches!(
            err,
            LikelihoodError::MissingParameter { ref term, ref parameter }
                if term == "ridge" && parameter == "missing"
        ));
    }

    #[derive(Debug)]
    struct ConstantTerm {
        name: String,
        value: f64,
    }

    #[derive(Debug)]
    struct BoundedQuadraticTerm {
        parameter: Parameter,
        id: Option<ParamId>,
    }

    impl LikelihoodTerm for BoundedQuadraticTerm {
        fn name(&self) -> &str {
            "bounded-quadratic"
        }

        fn register_params(&self, registry: &mut ParamRegistry) -> LikelihoodResult<()> {
            registry.register(self.parameter.clone())?;
            Ok(())
        }

        fn resolve(
            &mut self,
            global_params: Arc<ParamLayout>,
            _execution: &Execution,
        ) -> LikelihoodResult<()> {
            self.id = global_params.id(self.parameter.name());
            Ok(())
        }

        fn nll(&self, params: &ParamValues, _execution: &Execution) -> LikelihoodResult<f64> {
            let value = params.get(self.id.ok_or(LikelihoodError::ParameterLayoutMismatch)?)?;
            Ok((value - 2.0).powi(2))
        }
    }

    impl LikelihoodTerm for ConstantTerm {
        fn name(&self) -> &str {
            &self.name
        }

        fn resolve(
            &mut self,
            _global_params: Arc<ParamLayout>,
            _execution: &Execution,
        ) -> LikelihoodResult<()> {
            Ok(())
        }

        fn nll(&self, _params: &ParamValues, _execution: &Execution) -> LikelihoodResult<f64> {
            Ok(self.value)
        }
    }

    #[test]
    fn custom_likelihood_term_can_be_user_defined() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let likelihood = Likelihood::new_boxed([
            NllTerm::new("data", &model, &data, &accepted)
                .unwrap()
                .boxed(),
            ConstantTerm {
                name: "constant".into(),
                value: 12.5,
            }
            .boxed(),
        ])
        .unwrap();
        let params = likelihood.default_params();

        let expected = 2.0 * (2.0_f64.ln() - 1.0_f64.ln()) + 12.5;
        assert_relative_eq!(likelihood.nll(&params).unwrap(), expected);
    }

    #[test]
    fn custom_term_gradient_uses_bounded_finite_difference_fallback() {
        let likelihood = Likelihood::new([BoundedQuadraticTerm {
            parameter: Parameter::free("x")
                .with_initial(0.0)
                .with_bounds(Some(0.0), None),
            id: None,
        }])
        .unwrap();
        let params = likelihood.default_params();
        let evaluation = likelihood.nll_with_gradient(&params).unwrap();

        assert_relative_eq!(evaluation.value(), 4.0);
        assert_relative_eq!(evaluation.gradient()[0], -4.0, epsilon = 1.0e-5);
    }

    #[test]
    fn intensity_integrals_use_named_intensity_term_and_global_params() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 2.0)))
                .unwrap();
        let data = weighted_dataset(&[(9.0, 4.0)]);
        let accepted_mc = weighted_dataset(&[(1.0, 2.0), (2.0, 3.0)]);
        let generated_mc = weighted_dataset(&[(4.0, 5.0), (5.0, 7.0)]);
        let likelihood = single_term_likelihood("KsKs", &model, &data, &accepted_mc);
        let params = likelihood.default_params();
        let integrals = likelihood
            .intensity_integrals("KsKs", &generated_mc)
            .unwrap();

        let accepted = 2.0 * 2.0 + 3.0 * 4.0;
        let generated = 5.0 * 8.0 + 7.0 * 10.0;
        assert_eq!(integrals.name(), "KsKs");
        assert_relative_eq!(integrals.accepted_integral(&params).unwrap(), accepted);
        assert_relative_eq!(integrals.generated_integral(&params).unwrap(), generated);
        assert_eq!(integrals.accepted_intensities(&params).unwrap().len(), 2);
        assert_eq!(integrals.generated_intensities(&params).unwrap().len(), 2);
    }

    #[test]
    fn bootstrap_rebuilds_likelihood_with_deterministic_poisson_data_weights() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 2.0)))
                .unwrap();
        let data = weighted_dataset(&[(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]);
        let accepted = weighted_dataset(&[(1.0, 1.0)]);
        let likelihood = single_term_likelihood("signal", &model, &data, &accepted);
        let first = likelihood.bootstrap(42).unwrap();
        let second = likelihood.bootstrap(42).unwrap();
        let first_sum = first
            .intensity_datasets("signal")
            .unwrap()
            .0
            .sum_weights()
            .unwrap();
        let second_sum = second
            .intensity_datasets("signal")
            .unwrap()
            .0
            .sum_weights()
            .unwrap();

        assert_eq!(first_sum, second_sum);
        assert_eq!(first.params().n_free(), likelihood.params().n_free());
    }

    #[test]
    fn unresolved_nll_accessors_report_unresolved_state() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 2.0)))
                .unwrap();
        let data = weighted_dataset(&[(1.0, 1.0)]);
        let term = NllTerm::new("signal", &model, &data, &data).unwrap();

        assert!(
            matches!(term.data(), Err(LikelihoodError::UnresolvedTerm(name)) if name == "signal")
        );
        assert!(
            matches!(term.accepted_mc(), Err(LikelihoodError::UnresolvedTerm(name)) if name == "signal")
        );
        assert!(
            matches!(term.data_weight_sum(), Err(LikelihoodError::UnresolvedTerm(name)) if name == "signal")
        );
    }

    #[test]
    fn failed_nll_resolution_does_not_leave_partial_preparation() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 2.0)))
                .unwrap();
        let data = weighted_dataset(&[(1.0, 1.0)]);
        let mut term = NllTerm::new("signal", &model, &data, &data).unwrap();
        let empty_layout = Arc::new(ParamRegistry::new().layout().unwrap());

        assert!(matches!(
            term.resolve(empty_layout, &Execution::default()),
            Err(LikelihoodError::MissingParameter { .. })
        ));
        assert!(
            matches!(term.data(), Err(LikelihoodError::UnresolvedTerm(name)) if name == "signal")
        );

        term.resolve(Arc::new(model.params().clone()), &Execution::default())
            .unwrap();
        assert!(term.data().is_ok());
        assert!(term.data_weight_sum().is_ok());
    }

    #[test]
    fn failed_nll_reresolution_preserves_prepared_state() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 2.0)))
                .unwrap();
        let data = weighted_dataset(&[(1.0, 1.0), (2.0, 2.0)]);
        let mut term = NllTerm::new("signal", &model, &data, &data).unwrap();
        let execution = Execution::default();
        term.resolve(Arc::new(model.params().clone()), &execution)
            .unwrap();
        let params = model.params().default_values();
        let value = term.nll(&params, &execution).unwrap();
        let stats = *term.data().unwrap().stats();
        let mut diagnostics = Vec::new();
        term.append_diagnostics(&mut diagnostics);

        assert!(matches!(
            term.resolve(Arc::new(ParamRegistry::new().layout().unwrap()), &execution),
            Err(LikelihoodError::MissingParameter { .. })
        ));
        assert_eq!(term.nll(&params, &execution).unwrap(), value);
        assert_eq!(*term.data().unwrap().stats(), stats);
        let mut after_diagnostics = Vec::new();
        term.append_diagnostics(&mut after_diagnostics);
        assert_eq!(after_diagnostics, diagnostics);
    }

    #[test]
    fn prepared_bootstrap_preserves_normalization_and_dataset_diagnostics() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 2.0)))
                .unwrap();
        let data = weighted_dataset(&[(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]);
        let accepted = weighted_dataset(&[(1.0, 1.0), (2.0, 2.0)]);
        let executions = [
            Execution::default(),
            Execution::local(ExecutionOptions {
                normalization: NormalizationMode::General,
                ..ExecutionOptions::default()
            })
            .unwrap(),
        ];

        for execution in executions {
            let likelihood = single_term_likelihood_with_execution(
                "signal", &model, &data, &accepted, execution,
            );
            let baseline = likelihood
                .diagnostics()
                .datasets()
                .iter()
                .find(|dataset| dataset.role() == DatasetRole::AcceptedMc)
                .unwrap()
                .clone();
            let first = likelihood.bootstrap(41).unwrap();
            let second = first.bootstrap(42).unwrap();

            for replica in [&first, &second] {
                let diagnostics = replica.diagnostics();
                let accepted_diagnostics = diagnostics
                    .datasets()
                    .iter()
                    .find(|dataset| dataset.role() == DatasetRole::AcceptedMc)
                    .unwrap();
                assert_eq!(accepted_diagnostics, &baseline);
                assert_eq!(
                    accepted_diagnostics.source_traversals(),
                    baseline.source_traversals()
                );
                let term = replica.terms()[0].as_intensity().unwrap();
                if baseline.uses_precomputed_normalization() {
                    assert!(term.accepted_mc().is_err());
                } else {
                    assert_eq!(term.accepted_mc().unwrap().stats(), baseline.stats());
                }
            }
        }
    }

    #[test]
    fn coherent_quadratic_normalization_matches_general_event_reduction() {
        let coefficient = complex(
            parameter!("coefficient_re", initial: 0.7),
            parameter!("coefficient_im", initial: -0.2),
        );
        let basis = complex(event_scalar("x"), 0.5);
        let model = CompiledModel::from_expr(&(coefficient * basis).norm_sqr()).unwrap();
        let sample = weighted_dataset(&[(0.5, 1.0), (1.5, 2.0), (2.5, 0.75)]);
        let likelihood = single_term_likelihood("quadratic", &model, &sample, &sample);
        let term = likelihood.terms()[0].as_intensity().unwrap();
        let free = vec![0.4, -0.6];
        let global = term.global_values(&free).unwrap();
        let local = term.local_values(&global).unwrap();

        let optimized = term
            .normalization_with_gradient(&local, likelihood.execution())
            .unwrap();
        let general_dataset = term
            .plan()
            .unwrap()
            .prepare_dataset(likelihood.execution(), &term.accepted_mc_source)
            .unwrap();
        let general = term
            .plan()
            .unwrap()
            .reduce_with_gradient(
                likelihood.execution(),
                &local,
                &general_dataset,
                ReductionPlan::weighted_positive_real(),
            )
            .unwrap()
            .into_parts();
        assert!((optimized.0 - general.0).abs() < 1.0e-12);
        for (optimized, general) in optimized.1.iter().zip(general.1) {
            assert!((*optimized - general).abs() < 1.0e-12);
        }
        assert!(
            likelihood
                .diagnostics()
                .datasets()
                .iter()
                .any(DatasetDiagnostics::uses_precomputed_normalization)
        );
    }

    #[test]
    fn packed_hermitian_normalization_matches_general_interference() {
        let first = complex(
            parameter!("first_re", initial: 0.7),
            parameter!("first_im", initial: -0.2),
        ) * complex(event_scalar("x"), 0.5);
        let second = complex(
            parameter!("second_re", initial: -0.3),
            parameter!("second_im", initial: 0.4),
        ) * complex(event_scalar("x").powi(2), -0.25);
        let model = CompiledModel::from_expr(&(first + second).norm_sqr()).unwrap();
        assert_eq!(
            model.normalization_diagnostics().strategy(),
            laddu_compile::NormalizationStrategy::Hermitian
        );
        assert_eq!(model.normalization_diagnostics().basis_count(), 3);
        let sample = weighted_dataset(&[(0.5, 1.0), (1.5, -0.2), (2.5, 0.75)]);
        let likelihood = single_term_likelihood("hermitian", &model, &sample, &sample);
        let term = likelihood.terms()[0].as_intensity().unwrap();
        let free = vec![0.4, -0.6, 0.2, 0.8];
        let global = term.global_values(&free).unwrap();
        let local = term.local_values(&global).unwrap();
        let optimized = term
            .normalization_with_gradient(&local, likelihood.execution())
            .unwrap();
        let general_dataset = term
            .plan()
            .unwrap()
            .prepare_dataset(likelihood.execution(), &term.accepted_mc_source)
            .unwrap();
        let general = term
            .plan()
            .unwrap()
            .reduce_with_gradient(
                likelihood.execution(),
                &local,
                &general_dataset,
                ReductionPlan::weighted_positive_real(),
            )
            .unwrap()
            .into_parts();
        assert_relative_eq!(optimized.0, general.0, epsilon = 1.0e-11);
        for (optimized, general) in optimized.1.iter().zip(general.1) {
            assert_relative_eq!(optimized, &general, epsilon = 1.0e-10);
        }
    }

    #[test]
    fn scaled_coherent_normalization_auto_uses_statistics() {
        let scale = Expr::from(parameter!("scale", initial: 0.7));
        let wave = complex(event_scalar("x"), 0.5)
            + Expr::from(parameter!("mix", initial: -0.2))
                * complex(event_scalar("x").powi(2), -0.25);
        let model = CompiledModel::from_expr(&(scale.powi(2) * wave.norm_sqr())).unwrap();
        assert_eq!(
            model.normalization_diagnostics().strategy(),
            laddu_compile::NormalizationStrategy::Hermitian
        );
        let sample = weighted_dataset(&[(0.5, 1.0), (1.5, 2.0), (2.5, 0.75)]);
        let likelihood = single_term_likelihood("scaled", &model, &sample, &sample);
        let diagnostics = likelihood.diagnostics();
        let accepted = diagnostics
            .datasets()
            .iter()
            .find(|dataset| dataset.role() == DatasetRole::AcceptedMc)
            .unwrap();
        assert!(accepted.uses_precomputed_normalization(), "{accepted:?}");
        assert_eq!(
            accepted.normalization().unwrap().strategy(),
            laddu_compile::NormalizationStrategy::Hermitian
        );
        let term = likelihood.terms()[0].as_intensity().unwrap();
        let general_dataset = term
            .plan()
            .unwrap()
            .prepare_dataset(likelihood.execution(), &term.accepted_mc_source)
            .unwrap();
        for scale in [-0.8, 0.0, 0.7] {
            let mut free = likelihood.default_params();
            let scale_id = likelihood.params().id("scale").unwrap();
            let scale_free_id = likelihood.params().free_id(scale_id).unwrap().unwrap();
            free[scale_free_id.index()] = scale;
            let global = term.global_values(&free).unwrap();
            let local = term.local_values(&global).unwrap();
            let optimized = term
                .normalization_with_gradient(&local, likelihood.execution())
                .unwrap();
            let general = term
                .plan()
                .unwrap()
                .reduce_with_gradient(
                    likelihood.execution(),
                    &local,
                    &general_dataset,
                    ReductionPlan::weighted_real(),
                )
                .unwrap()
                .into_parts();
            assert_relative_eq!(optimized.0, general.0, epsilon = 1.0e-11);
            for (optimized, general) in optimized.1.iter().zip(general.1) {
                assert_relative_eq!(optimized, &general, epsilon = 1.0e-10);
            }
        }
    }

    #[test]
    fn normalization_mode_general_forces_event_reduction() {
        let scale = parameter!("scale", initial: 0.7);
        let model = CompiledModel::from_expr(&(scale * event_scalar("x")).powi(2)).unwrap();
        let sample = weighted_dataset(&[(0.5, 1.0), (1.5, 2.0)]);
        let execution = Execution::local(ExecutionOptions {
            normalization: NormalizationMode::General,
            ..ExecutionOptions::default()
        })
        .unwrap();
        let likelihood =
            single_term_likelihood_with_execution("general", &model, &sample, &sample, execution);
        let diagnostics = likelihood.diagnostics();
        let accepted = diagnostics
            .datasets()
            .iter()
            .find(|dataset| dataset.role() == DatasetRole::AcceptedMc)
            .unwrap();
        assert!(!accepted.uses_precomputed_normalization());
        assert_eq!(
            accepted.normalization().unwrap().strategy(),
            laddu_compile::NormalizationStrategy::General
        );
    }

    #[test]
    fn verify_mode_checks_hybrid_values_and_gradients() {
        let scale = parameter!("scale", initial: 0.2);
        let mixed = (scale.clone() * event_scalar("x")).sin();
        let separable = scale * (event_scalar("x") + 2.0);
        let model = CompiledModel::from_expr(&(separable + mixed + 3.0)).unwrap();
        let sample = weighted_dataset(&[(0.2, 1.0), (0.8, -0.25), (1.4, 2.0)]);
        let execution = Execution::local(ExecutionOptions {
            normalization: NormalizationMode::Verify,
            ..ExecutionOptions::default()
        })
        .unwrap();
        let likelihood =
            single_term_likelihood_with_execution("hybrid", &model, &sample, &sample, execution);
        let evaluation = likelihood
            .nll_with_gradient(&likelihood.default_params())
            .unwrap();
        assert!(evaluation.value().is_finite());
        let diagnostics = likelihood.diagnostics();
        let normalization = diagnostics
            .datasets()
            .iter()
            .find_map(DatasetDiagnostics::normalization)
            .unwrap();
        assert_eq!(
            normalization.compiler().strategy(),
            laddu_compile::NormalizationStrategy::Hybrid
        );
        assert!(normalization.compiler().has_residual());
    }

    #[test]
    fn normalization_preparation_cache_reuses_dataset_statistics() {
        let scale = parameter!("scale", initial: 0.4);
        let model = CompiledModel::from_expr(&(scale * event_scalar("x")).powi(2)).unwrap();
        let first_data = weighted_dataset(&[(0.5, 1.0)]);
        let second_data = weighted_dataset(&[(0.7, 1.0)]);
        let accepted = weighted_dataset(&[(0.5, 1.0), (1.5, 2.0), (2.5, 0.75)]);
        let execution = Execution::default();
        let likelihood = Likelihood::with_execution(
            [
                NllTerm::new("first", &model, &first_data, &accepted).unwrap(),
                NllTerm::new("second", &model, &second_data, &accepted).unwrap(),
            ],
            &execution,
        )
        .unwrap();

        let diagnostics = likelihood.diagnostics();
        let accepted_diagnostics = diagnostics
            .datasets()
            .iter()
            .filter(|dataset| dataset.role() == DatasetRole::AcceptedMc)
            .collect::<Vec<_>>();
        assert_eq!(accepted_diagnostics.len(), 2);
        assert_eq!(accepted.source_traversals(), 1);
        assert!(accepted_diagnostics.iter().all(|dataset| {
            dataset
                .normalization()
                .is_some_and(PreparedNormalizationDiagnostics::cache_hit)
        }));
    }

    #[test]
    fn intensity_integrals_reject_non_intensity_terms() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(5.0, 1.0)]);
        let likelihood = Likelihood::new_boxed([
            NllTerm::new("data", &model, &data, &accepted)
                .unwrap()
                .boxed(),
            RidgePenalty::new("ridge", ["scale"], 1.0).unwrap().boxed(),
        ])
        .unwrap();
        let err = likelihood
            .intensity_integrals("ridge", &generated)
            .unwrap_err();

        assert!(matches!(err, LikelihoodError::NotIntensityTerm(ref name) if name == "ridge"));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn wgpu_scalar_likelihood_matches_cpu_across_storage_modes() {
        let x = event_scalar("x");
        let scale = laddu_expr::Expr::from(parameter!("scale", initial: 0.5));
        let offset = laddu_expr::Expr::from(parameter!("offset", initial: 1.25));
        let model = CompiledModel::from_expr(&(x * scale + offset + 2.0)).unwrap();
        let data = weighted_dataset_batches(
            &(0..70)
                .map(|index| (index as f64 * 0.01, 1.0 + index as f64 * 0.001))
                .collect::<Vec<_>>(),
            &[31, 70],
        );
        let accepted = weighted_dataset_batches(&[(0.25, 0.5), (0.75, 1.5), (1.25, 2.0)], &[1, 3]);
        let streaming_data = data.clone().streaming();
        let streaming_accepted = accepted.clone().streaming();
        let cpu = single_term_likelihood_with_execution(
            "scalar",
            &model,
            &data,
            &accepted,
            cpu_execution(Precision::F32, ThreadPolicy::Auto, JitPolicy::Disabled),
        );
        let params = cpu.default_params();
        let expected = cpu.nll_with_gradient(&params).unwrap();
        let (first, second) = {
            let gpu = single_term_likelihood_with_execution(
                "resident",
                &model,
                &data,
                &accepted,
                wgpu_execution(Some(256)),
            );
            (
                gpu.nll_with_gradient(&params).unwrap(),
                gpu.nll_with_gradient(&params).unwrap(),
            )
        };

        assert_evaluation_close(&first, &expected, 5.0e-4);
        assert_eq!(second, first);

        let streaming_gradient = {
            let streaming_gpu = single_term_likelihood_with_execution(
                "streaming",
                &model,
                &streaming_data,
                &streaming_accepted,
                wgpu_execution(Some(256)),
            );
            let streaming_gradient = streaming_gpu.nll_with_gradient(&params).unwrap();
            let streaming_term = streaming_gpu.terms()[0].as_intensity().unwrap();
            let streaming_data_stats = streaming_term.data().unwrap().stats();
            let streaming_accepted_stats = streaming_term.accepted_mc().unwrap().stats();
            assert_eq!(streaming_data_stats.storage(), CacheStorage::Streaming);
            assert_eq!(streaming_data_stats.resident_bytes(), 0);
            assert_eq!(streaming_data_stats.local_batches(), 2);
            assert_eq!(streaming_accepted_stats.storage(), CacheStorage::Streaming);
            assert_eq!(streaming_accepted_stats.resident_bytes(), 0);
            assert_eq!(streaming_accepted_stats.local_batches(), 2);
            streaming_gradient
        };

        assert_evaluation_close(&streaming_gradient, &expected, 5.0e-4);

        let mixed_gradient = {
            let mixed_gpu = single_term_likelihood_with_execution(
                "mixed",
                &model,
                &data,
                &streaming_accepted,
                wgpu_execution(Some(256)),
            );
            mixed_gpu.nll_with_gradient(&params).unwrap()
        };
        assert_evaluation_close(&mixed_gradient, &expected, 5.0e-4);
        assert_evaluation_close(&streaming_gradient, &first, 2.0e-5);
        assert_evaluation_close(&mixed_gradient, &first, 2.0e-5);

        let cpu_f64 = single_term_likelihood_with_execution(
            "scalar",
            &model,
            &data,
            &accepted,
            cpu_execution(Precision::F64, ThreadPolicy::Auto, JitPolicy::Disabled),
        );
        let expected_gradient = cpu_f64
            .nll_with_gradient(&cpu_f64.default_params())
            .unwrap();
        assert_evaluation_close(&first, &expected_gradient, 5.0e-4);
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "requires a WGPU-compatible hardware adapter"]
    fn wgpu_aggregate_likelihood_matches_cpu() {
        let expression = dot(
            matvec(
                matrix([[event_scalar("x"), event_scalar("x") + 1.0]]),
                vector([
                    parameter!("a", initial: 0.5),
                    parameter!("b", initial: 1.25),
                ]),
            ),
            vector([1.0]),
        )
        .norm_sqr();
        let model = CompiledModel::from_expr_with_options(
            &expression,
            &CompileOptions::without_optimizations(),
        )
        .unwrap();
        let data = weighted_dataset(&[(0.25, 0.5), (0.75, 1.5), (1.25, 2.0)]);
        let cpu = single_term_likelihood_with_execution(
            "aggregate",
            &model,
            &data,
            &data,
            Execution::local(ExecutionOptions {
                device: Device::Cpu(CpuOptions::default()),
                precision: Precision::F64,
                ..ExecutionOptions::default()
            })
            .unwrap(),
        );
        let gpu = single_term_likelihood_with_execution(
            "aggregate",
            &model,
            &data,
            &data,
            Execution::local(ExecutionOptions {
                device: Device::Gpu(GpuOptions {
                    backend: GpuBackend::Wgpu,
                    ..GpuOptions::default()
                }),
                memory: MemoryPlan::host_device(MemoryBudget::Auto, MemoryBudget::Bytes(256)),
                precision: Precision::F32,
                ..ExecutionOptions::default()
            })
            .unwrap(),
        );
        let params = cpu.default_params();

        assert_relative_eq!(
            gpu.nll(&params).unwrap(),
            cpu.nll(&params).unwrap(),
            epsilon = 2.0e-5
        );
    }

    #[test]
    fn tagged_projection_produces_partial_weights_and_integrals() {
        let x = event_scalar("x");
        let selected = (Expr::from(parameter!("a", initial: 2.0)) * x.clone()).tagged("selected");
        let removed = Expr::from(parameter!("b", initial: 1.0)).tagged("removed");
        let model = CompiledModel::from_expr(&(selected + removed).norm_sqr()).unwrap();
        let data = weighted_dataset(&[(1.0, 3.0)]);
        let accepted = weighted_dataset(&[(1.0, 1.0)]);
        let generated = weighted_dataset(&[(2.0, 1.0)]);
        let likelihood =
            Likelihood::new([NllTerm::new("waves", &model, &data, &accepted).unwrap()]).unwrap();
        let params = likelihood.default_params();
        let projection = likelihood
            .projection("waves", &generated, ["selected"])
            .unwrap();
        let integrals = likelihood
            .intensity_integrals_with_tags("waves", &generated, ["selected"])
            .unwrap();

        assert_relative_eq!(projection.generated_integral(&params).unwrap(), 16.0);
        assert_relative_eq!(projection.intensities(&params).unwrap()[0], 16.0);
        assert_relative_eq!(projection.weights(&params).unwrap()[0], 16.0);
        assert_relative_eq!(integrals.accepted_integral(&params).unwrap(), 4.0);
        assert_relative_eq!(integrals.generated_integral(&params).unwrap(), 16.0);
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "requires a WGPU-compatible hardware adapter"]
    fn explicit_wgpu_solve_likelihood_value_and_gradient_match_cpu() {
        let x = event_scalar("x");
        let s = x.clone() + 4.0;
        let masses = vector([1.0]);
        let couplings = matrix([[0.4], [0.35]]);
        let barriers = matrix([[1.0], [1.0]]);
        let k = laddu_amplitudes::k_matrix_with_background(
            &s,
            &masses,
            &couplings,
            &barriers,
            matrix([[x.clone() + 0.5, 0.25.into()], [0.1.into(), x + 1.0]]),
        )
        .unwrap();
        let p = laddu_amplitudes::p_vector_with_background(
            &s,
            &masses,
            vector([Expr::from(parameter!("scale", initial: 1.25))]),
            &couplings,
            &barriers,
            vector([0.0, 2.0]),
        )
        .unwrap();
        let amplitude = laddu_amplitudes::f_vector(
            s,
            masses,
            k,
            p,
            matrix([
                [complex(0.0, -0.2), 0.0.into()],
                [0.0.into(), complex(0.0, -0.1)],
            ]),
        )
        .unwrap()
        .component(0)
        .norm_sqr();
        let model = CompiledModel::from_expr(&amplitude).unwrap();
        let data = weighted_dataset(&[(0.5, 1.0), (1.0, 0.75), (1.5, 1.25)]);
        let accepted = weighted_dataset(&[(0.25, 0.5), (0.75, 1.0), (1.25, 1.5)]);
        let make = |device, precision| {
            single_term_likelihood_with_execution(
                "solve",
                &model,
                &data,
                &accepted,
                Execution::local(ExecutionOptions {
                    device,
                    precision,
                    ..ExecutionOptions::default()
                })
                .unwrap(),
            )
        };
        let cpu = make(Device::Cpu(CpuOptions::default()), Precision::F64);
        let gpu = make(
            Device::Gpu(GpuOptions {
                backend: GpuBackend::Wgpu,
                ..GpuOptions::default()
            }),
            Precision::F32,
        );
        let params = cpu.default_params();
        let expected = cpu.nll_with_gradient(&params).unwrap();
        let actual = gpu.nll_with_gradient(&params).unwrap();
        assert_relative_eq!(actual.value(), expected.value(), epsilon = 2.0e-4);
        assert_relative_eq!(
            actual.gradient()[0],
            expected.gradient()[0],
            epsilon = 5.0e-4
        );
    }
}
