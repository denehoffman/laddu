//! Estimates, physical units, and uncertainty propagation for fitted rates.

use std::{
    collections::BTreeMap,
    hash::{BuildHasher, RandomState},
    sync::{
        Arc, LazyLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

use auto_ops::impl_op_ex;
use laddu_expr::Expr;
use laddu_runtime::BinningAxis;

use crate::{Likelihood, LikelihoodError, LikelihoodResult, YieldHistogramView};

// Saved ensembles can meet in another process. Randomize the counter origin
// per process, including in children that inherit this state through fork.
static SOURCE_ORIGIN: LazyLock<RandomState> = LazyLock::new(RandomState::new);
static NEXT_SOURCE_ID: AtomicU64 = AtomicU64::new(1);
const GENERATED_SOURCE_NAMESPACE: u64 = 1 << 63;

/// Returns a process-local identifier for an independent uncertainty source.
/// Generated identifiers occupy the upper half of `u64`; caller-assigned IDs
/// should use the lower half, except when deliberately reusing a returned ID.
///
/// # Panics
/// Panics only after the process has allocated the entire generated ID space.
pub fn next_uncertainty_source_id() -> u64 {
    let sequence = NEXT_SOURCE_ID.fetch_add(1, Ordering::Relaxed);
    assert!(
        sequence < GENERATED_SOURCE_NAMESPACE,
        "uncertainty source IDs exhausted"
    );
    let origin = SOURCE_ORIGIN.hash_one(std::process::id());
    GENERATED_SOURCE_NAMESPACE | origin.wrapping_add(sequence)
}

fn invalid(message: impl Into<String>) -> LikelihoodError {
    LikelihoodError::InvalidCrossSection(message.into())
}

/// Named parameter draws with optional paired bootstrap likelihood replicas.
#[derive(Clone)]
pub struct Ensemble {
    parameter_names: Vec<String>,
    draws: Vec<Vec<f64>>,
    draw_ids: Vec<u64>,
    source_id: u64,
    replicas: Vec<Arc<Likelihood>>,
    replicas_share_event_rows: bool,
    bootstrap_seed: Option<u64>,
    bootstrap_population: Option<BTreeMap<String, u64>>,
    bootstrap_origin: Weak<Likelihood>,
}

/// Failure while constructing a paired bootstrap-fit ensemble.
#[derive(Debug, thiserror::Error)]
pub enum BootstrapFitError<E> {
    /// A likelihood replica or final ensemble could not be prepared.
    #[error(transparent)]
    Likelihood(#[from] LikelihoodError),
    /// The user-supplied fit operation failed for one replica.
    #[error("bootstrap fit {index} (resample seed {seed}) failed: {source}")]
    Fit {
        /// Zero-based bootstrap replica index.
        index: usize,
        /// Wrapped deterministic resample seed.
        seed: u64,
        /// Fit error returned by the supplied operation.
        #[source]
        source: E,
    },
}

/// One failed fit retained by a partial bootstrap.
#[derive(Debug)]
pub struct BootstrapReplicaFailure<E> {
    /// Original zero-based draw index.
    pub index: usize,
    /// Deterministic resample seed.
    pub seed: u64,
    /// Error returned by the fit callback.
    pub source: E,
}

/// Successful paired fits and individually recoverable failures.
#[derive(Debug)]
pub struct PartialBootstrapFit<E> {
    /// Paired draws and replicas, absent when every fit failed.
    pub ensemble: Option<Ensemble>,
    /// Failures in original draw order.
    pub failures: Vec<BootstrapReplicaFailure<E>>,
}

impl std::fmt::Debug for Ensemble {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Ensemble")
            .field("parameter_names", &self.parameter_names)
            .field("draws", &self.draws)
            .field("source_id", &self.source_id)
            .field("replicas", &self.replicas.len())
            .field("replicas_share_event_rows", &self.replicas_share_event_rows)
            .finish()
    }
}

impl Ensemble {
    /// Constructs an ensemble from rows of free-parameter values.
    ///
    /// # Errors
    /// Returns an error for empty, non-finite, or incorrectly sized draws.
    pub fn new(parameter_names: Vec<String>, draws: Vec<Vec<f64>>) -> LikelihoodResult<Self> {
        Self::with_source_id(parameter_names, draws, next_uncertainty_source_id())
    }

    /// Constructs an ensemble with an explicit correlation/provenance ID.
    ///
    /// # Errors
    /// Returns an error for empty, non-finite, or incorrectly sized draws.
    pub fn with_source_id(
        parameter_names: Vec<String>,
        draws: Vec<Vec<f64>>,
        source_id: u64,
    ) -> LikelihoodResult<Self> {
        if draws.is_empty() {
            return Err(invalid("an ensemble must contain at least one draw"));
        }
        if draws
            .iter()
            .any(|draw| draw.len() != parameter_names.len() || draw.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid(
                "every ensemble draw must be finite and match the parameter-name count",
            ));
        }
        Ok(Self {
            parameter_names,
            draw_ids: (0..draws.len() as u64).collect(),
            draws,
            source_id,
            replicas: Vec::new(),
            replicas_share_event_rows: false,
            bootstrap_seed: None,
            bootstrap_population: None,
            bootstrap_origin: Weak::new(),
        })
    }

    /// Constructs a paired bootstrap ensemble.
    ///
    /// # Errors
    /// Returns an error when draws are invalid or replica counts differ.
    pub fn with_replicas(
        parameter_names: Vec<String>,
        draws: Vec<Vec<f64>>,
        replicas: Vec<Arc<Likelihood>>,
    ) -> LikelihoodResult<Self> {
        Self::with_replicas_and_source_id(
            parameter_names,
            draws,
            replicas,
            next_uncertainty_source_id(),
        )
    }

    /// Constructs paired replicas while restoring an existing correlation identity.
    ///
    /// # Errors
    /// Returns an error when draw values or replica counts are invalid.
    pub fn with_replicas_and_source_id(
        parameter_names: Vec<String>,
        draws: Vec<Vec<f64>>,
        replicas: Vec<Arc<Likelihood>>,
        source_id: u64,
    ) -> LikelihoodResult<Self> {
        let mut ensemble = Self::with_source_id(parameter_names, draws, source_id)?;
        if replicas.len() != ensemble.draws.len() {
            return Err(invalid(
                "bootstrap replica count must match the parameter draw count",
            ));
        }
        ensemble.replicas = replicas;
        Ok(ensemble)
    }

    /// Flattens a `(walkers, steps, parameters)` chain after burn-in and thinning.
    ///
    /// # Errors
    /// Returns an error for invalid thinning, discard, or draw shapes.
    pub fn from_chain(
        parameter_names: Vec<String>,
        chain: &[Vec<Vec<f64>>],
        discard: usize,
        thin: usize,
    ) -> LikelihoodResult<Self> {
        if thin == 0 {
            return Err(invalid("MCMC thinning must be positive"));
        }
        if chain.is_empty()
            || chain
                .iter()
                .any(|walker| discard >= walker.len() || walker.is_empty())
        {
            return Err(invalid(
                "MCMC discard must leave at least one step in every walker",
            ));
        }
        let draws = chain
            .iter()
            .flat_map(|walker| {
                (discard..walker.len())
                    .step_by(thin)
                    .map(|step| walker[step].clone())
            })
            .collect();
        Self::new(parameter_names, draws)
    }

    /// Poisson-bootstraps a likelihood and fits every paired replica.
    ///
    /// The callback receives the prepared replica and its zero-based index.
    /// Its returned free-parameter vector is retained beside that exact
    /// likelihood, ensuring later cross-section evaluations use the matching
    /// resampled dataset.
    ///
    /// # Errors
    /// Returns an error when replica preparation, fitting, or validation fails.
    pub fn bootstrap_fit<E>(
        likelihood: &Arc<Likelihood>,
        samples: usize,
        seed: u64,
        fit: impl FnMut(&Arc<Likelihood>, usize) -> Result<Vec<f64>, E>,
    ) -> Result<Self, BootstrapFitError<E>> {
        Self::bootstrap_fit_partial(likelihood, samples, seed, fit, |_| false)?
            .ensemble
            .ok_or_else(|| BootstrapFitError::Likelihood(invalid("bootstrap produced no fits")))
    }

    /// Fit each replica, retaining failures selected by `recoverable`.
    ///
    /// # Errors
    /// Returns errors from preparation, validation, and any fit failure that
    /// the caller does not classify as recoverable.
    pub fn bootstrap_fit_partial<E>(
        likelihood: &Arc<Likelihood>,
        samples: usize,
        seed: u64,
        mut fit: impl FnMut(&Arc<Likelihood>, usize) -> Result<Vec<f64>, E>,
        mut recoverable: impl FnMut(&E) -> bool,
    ) -> Result<PartialBootstrapFit<E>, BootstrapFitError<E>> {
        if samples == 0 {
            return Err(BootstrapFitError::Likelihood(invalid(
                "bootstrap sample count must be positive",
            )));
        }
        let parameter_names = likelihood
            .params()
            .free_params()
            .iter()
            .map(|id| likelihood.params().name(*id).map(str::to_owned))
            .collect::<Result<Vec<_>, _>>()
            .map_err(LikelihoodError::from)?;
        let mut draws = Vec::with_capacity(samples);
        let mut replicas = Vec::with_capacity(samples);
        let mut draw_ids = Vec::with_capacity(samples);
        let mut failures = Vec::new();
        for index in 0..samples {
            let replica_seed = seed.wrapping_add(index as u64);
            let replica = Arc::new(likelihood.bootstrap(replica_seed)?);
            match fit(&replica, index) {
                Ok(draw) => {
                    draws.push(draw);
                    replicas.push(replica);
                    draw_ids.push(index as u64);
                }
                Err(source) if recoverable(&source) => failures.push(BootstrapReplicaFailure {
                    index,
                    seed: replica_seed,
                    source,
                }),
                Err(source) => {
                    return Err(BootstrapFitError::Fit {
                        index,
                        seed: replica_seed,
                        source,
                    });
                }
            }
        }
        let ensemble = if draws.is_empty() {
            None
        } else {
            let mut ensemble = Self::with_replicas(parameter_names, draws, replicas)?
                .with_bootstrap_metadata(draw_ids, seed)?;
            ensemble.bootstrap_population = Some(bootstrap_population(likelihood)?);
            ensemble.bootstrap_origin = Arc::downgrade(likelihood);
            Some(ensemble)
        };
        Ok(PartialBootstrapFit { ensemble, failures })
    }

    /// Store ordered draw identifiers, such as the original indices of successful fits.
    ///
    /// # Errors
    /// Returns an error for unordered, duplicate or missing IDs, or when attempting
    /// to relabel existing bootstrap replicas.
    pub fn with_draw_ids(mut self, draw_ids: Vec<u64>) -> LikelihoodResult<Self> {
        if draw_ids.len() != self.draws.len() || draw_ids.windows(2).any(|ids| ids[0] >= ids[1]) {
            return Err(invalid(
                "draw identifiers must be strictly increasing and match the draws",
            ));
        }
        if self.bootstrap_seed.is_some() && self.draw_ids != draw_ids {
            return Err(invalid(
                "cannot change the draw identifiers of paired bootstrap replicas",
            ));
        }
        self.draw_ids = draw_ids;
        Ok(self)
    }

    /// Attach provenance for deterministic bootstrap replicas.
    ///
    /// # Errors
    /// Returns an error when IDs are invalid, the paired likelihoods are absent, or the seed changes.
    pub fn with_bootstrap_metadata(self, draw_ids: Vec<u64>, seed: u64) -> LikelihoodResult<Self> {
        if self.bootstrap_seed.is_some_and(|original| original != seed) {
            return Err(invalid(
                "cannot change the seed of paired bootstrap replicas",
            ));
        }
        let mut ensemble = self.with_draw_ids(draw_ids)?;
        if ensemble.replicas.len() != ensemble.draws.len() {
            return Err(invalid(
                "bootstrap metadata requires paired likelihood replicas",
            ));
        }
        ensemble.bootstrap_seed = Some(seed);
        ensemble.replicas_share_event_rows = true;
        Ok(ensemble)
    }

    /// Internal metadata shared with the fit artifact writer.
    #[doc(hidden)]
    pub fn bootstrap_population(&self) -> Option<&BTreeMap<String, u64>> {
        self.bootstrap_population.as_ref()
    }

    pub(crate) fn check_population(&self, likelihood: &Likelihood) -> LikelihoodResult<()> {
        if let Some(expected) = &self.bootstrap_population
            && !std::ptr::eq(self.bootstrap_origin.as_ptr(), likelihood)
        {
            check_bootstrap_population(likelihood, expected)?;
        }
        Ok(())
    }

    /// Restore the saved population before reconstructing any successful draws.
    #[doc(hidden)]
    pub fn restore_bootstrap(
        mut self,
        likelihood: &Arc<Likelihood>,
        seed: u64,
        population: &BTreeMap<String, u64>,
    ) -> LikelihoodResult<Self> {
        check_bootstrap_population(likelihood, population)?;
        self.replicas = self
            .draw_ids
            .iter()
            .map(|id| likelihood.bootstrap(seed.wrapping_add(*id)).map(Arc::new))
            .collect::<LikelihoodResult<_>>()?;
        self.bootstrap_seed = Some(seed);
        self.replicas_share_event_rows = true;
        self.bootstrap_population = Some(population.clone());
        self.bootstrap_origin = Arc::downgrade(likelihood);
        Ok(self)
    }

    /// Ordered draw identifiers paired with the parameter rows.
    pub fn draw_ids(&self) -> &[u64] {
        &self.draw_ids
    }

    /// Parameter names in draw-column order.
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }

    /// Parameter draw rows.
    pub fn draws(&self) -> &[Vec<f64>] {
        &self.draws
    }

    /// Correlation/provenance identifier.
    pub fn source_id(&self) -> u64 {
        self.source_id
    }

    /// Paired bootstrap likelihood replicas, if present.
    pub fn replicas(&self) -> &[Arc<Likelihood>] {
        &self.replicas
    }

    /// Base seed for deterministic Poisson bootstrap replicas, when applicable.
    pub const fn bootstrap_seed(&self) -> Option<u64> {
        self.bootstrap_seed
    }

    /// Whether paired replicas depend on external arbitrary event datasets.
    pub fn requires_external_replica_datasets(&self) -> bool {
        !self.replicas.is_empty() && self.bootstrap_seed.is_none()
    }

    pub(crate) fn replicas_share_event_rows(&self) -> bool {
        self.replicas_share_event_rows
    }

    /// Number of draws.
    pub fn len(&self) -> usize {
        self.draws.len()
    }

    /// Whether no draws are present.
    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }
}

// Structural fit binding remains dataset-independent. Only replay needs the
// original ordered sample and each term's deterministic seed convention.
fn bootstrap_population(likelihood: &Likelihood) -> LikelihoodResult<BTreeMap<String, u64>> {
    let mut fields = BTreeMap::new();
    for (index, term) in likelihood.terms().iter().enumerate() {
        if term.as_intensity().is_none() {
            continue;
        }
        let (observed, accepted) = likelihood.intensity_datasets(term.name())?;
        if !term.bootstrap_uses_shared_seed() {
            fields.insert(
                format!("{} observed row seed offset", term.name()),
                index as u64,
            );
        }
        for (role, dataset) in [("observed", observed), ("accepted MC", accepted)] {
            let [groups, rows, weights] = dataset.bootstrap_fingerprint()?;
            if role == "observed" {
                fields.insert(format!("{} {role} grouping", term.name()), groups);
            }
            fields.insert(format!("{} {role} rows", term.name()), rows);
            fields.insert(format!("{} {role} weights", term.name()), weights);
        }
    }
    Ok(fields)
}

fn check_bootstrap_population(
    likelihood: &Likelihood,
    expected: &BTreeMap<String, u64>,
) -> LikelihoodResult<()> {
    let actual = bootstrap_population(likelihood)?;
    for (field, digest) in expected {
        if actual.get(field) != Some(digest) {
            return Err(invalid(format!("bootstrap replay mismatch in {field}")));
        }
    }
    if expected.len() != actual.len() {
        return Err(invalid("bootstrap replay term count differs"));
    }
    Ok(())
}

/// Dense, zero-based draws need no extra storage. Nonconsecutive successful
/// replica IDs stay attached even after projection and arithmetic.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct DrawOrder {
    sparse_ids: Option<Arc<[u64]>>,
    pub(crate) paired_bootstrap: bool,
}

impl DrawOrder {
    pub(crate) fn from_ensemble(ensemble: Option<&Ensemble>) -> Self {
        let Some(ensemble) = ensemble else {
            return Self::default();
        };
        let ids = ensemble.draw_ids();
        Self {
            sparse_ids: ids
                .iter()
                .copied()
                .ne(0..ids.len() as u64)
                .then(|| Arc::from(ids)),
            paired_bootstrap: !ensemble.replicas().is_empty(),
        }
    }
}

fn paired_draws<'a>(
    inputs: impl IntoIterator<Item = (usize, Option<u64>, &'a DrawOrder)>,
) -> LikelihoodResult<(usize, Option<u64>, DrawOrder)> {
    let mut inputs = inputs.into_iter().filter(|(count, _, _)| *count != 0);
    let Some((count, source, order)) = inputs.next() else {
        return Ok((0, None, DrawOrder::default()));
    };
    let mut result = order.clone();
    for (other_count, other_source, other_order) in inputs {
        if count != other_count {
            return Err(invalid("estimate draw counts do not match"));
        }
        if source.is_none() || source != other_source {
            return Err(invalid("estimate draw sources do not match"));
        }
        if order.sparse_ids != other_order.sparse_ids {
            return Err(invalid("estimate draw identifiers do not match"));
        }
        result.paired_bootstrap |= other_order.paired_bootstrap;
    }
    Ok((count, source, result))
}

/// A central scalar estimate with optional uncertainty draws.
///
/// Use `checked_add`, `checked_sub`, `checked_mul`, and `checked_div` when
/// combining estimates. Draws must share a source and ordered identifiers.
/// Arithmetic operators panic on mismatches. Checked methods return an error.
#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    central: f64,
    draws: Vec<f64>,
    source_id: Option<u64>,
    // Signed one-sigma changes, summed by common source before taking a norm.
    responses: BTreeMap<u64, f64>,
    // (component, source, MC weighting). A shared dataset alone does not
    // establish the covariance of two differently weighted integrals.
    components: BTreeMap<(ErrorComponent, u64, u64), f64>,
    order: DrawOrder,
}

/// A scalar marginal error and its complete selection diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarErrorView {
    error: f64,
    budget: ErrorBudget,
    included: Vec<ErrorComponent>,
    omitted: Vec<(ErrorComponent, &'static str)>,
    sources: Vec<(ErrorComponent, u64)>,
}

impl ScalarErrorView {
    /// Selected marginal standard error.
    pub fn error(&self) -> f64 {
        self.error
    }
    /// Exact requested budget.
    pub fn budget(&self) -> ErrorBudget {
        self.budget
    }
    /// Included variance sources.
    pub fn included(&self) -> &[ErrorComponent] {
        &self.included
    }
    /// Selected but unavailable sources with machine-readable reasons.
    pub fn omitted(&self) -> &[(ErrorComponent, &'static str)] {
        &self.omitted
    }
    /// Provenance of included sources.
    pub fn sources(&self) -> &[(ErrorComponent, u64)] {
        &self.sources
    }
}

impl Estimate {
    /// Add with explicit draw-pairing validation.
    ///
    /// # Errors
    /// Returns an error for mismatched draws or a nonfinite result.
    pub fn checked_add(&self, other: &Self) -> LikelihoodResult<Self> {
        self.checked_binary(other, |a, b| a + b, |_, _| (1.0, 1.0))
    }

    /// Subtract with explicit draw-pairing validation.
    ///
    /// # Errors
    /// Returns an error for mismatched draws or a nonfinite result.
    pub fn checked_sub(&self, other: &Self) -> LikelihoodResult<Self> {
        self.checked_binary(other, |a, b| a - b, |_, _| (1.0, -1.0))
    }

    /// Multiply with explicit draw-pairing validation.
    ///
    /// # Errors
    /// Returns an error for mismatched draws or a nonfinite result.
    pub fn checked_mul(&self, other: &Self) -> LikelihoodResult<Self> {
        self.checked_binary(other, |a, b| a * b, |a, b| (b, a))
    }

    /// Divide with explicit draw-pairing validation.
    ///
    /// # Errors
    /// Returns an error for mismatched draws or a nonfinite result.
    pub fn checked_div(&self, other: &Self) -> LikelihoodResult<Self> {
        self.checked_binary(other, |a, b| a / b, |a, b| (1.0 / b, -(a / b) / b))
    }

    fn checked_binary(
        &self,
        other: &Self,
        op: impl Fn(f64, f64) -> f64,
        derivatives: impl Fn(f64, f64) -> (f64, f64),
    ) -> LikelihoodResult<Self> {
        let result = self.try_binary(other, op, derivatives)?;
        if !result.central.is_finite()
            || result.draws.iter().any(|value| !value.is_finite())
            || result.components.values().any(|change| !change.is_finite())
            || result
                .standard_error()
                .is_some_and(|value| !value.is_finite())
        {
            return Err(invalid("estimate arithmetic produced a nonfinite value"));
        }
        Ok(result)
    }
    /// Constructs a central-only estimate.
    ///
    /// # Errors
    /// Returns an error when the central value is not finite.
    pub fn central(central: f64) -> LikelihoodResult<Self> {
        Self::with_source_id(central, Vec::new(), None)
    }

    /// Constructs an estimate with an independent uncertainty source.
    ///
    /// # Errors
    /// Returns an error when the central value or a draw is not finite.
    pub fn new(central: f64, draws: Vec<f64>) -> LikelihoodResult<Self> {
        let source_id = (!draws.is_empty()).then(next_uncertainty_source_id);
        Self::with_source_id(central, draws, source_id)
    }

    /// Constructs an estimate with an explicit correlation/provenance ID.
    ///
    /// # Errors
    /// Returns an error when the central value or a draw is not finite.
    pub fn with_source_id(
        central: f64,
        draws: Vec<f64>,
        source_id: Option<u64>,
    ) -> LikelihoodResult<Self> {
        if !central.is_finite() || draws.iter().any(|value| !value.is_finite()) {
            return Err(invalid("estimate central value and draws must be finite"));
        }
        Ok(Self::from_evaluation(central, draws, source_id))
    }

    fn from_evaluation(central: f64, draws: Vec<f64>, source_id: Option<u64>) -> Self {
        Self {
            central,
            draws,
            source_id,
            responses: BTreeMap::new(),
            components: BTreeMap::new(),
            order: DrawOrder::default(),
        }
    }

    /// Attach a known standard uncertainty without synthesizing draws.
    ///
    /// # Errors
    /// Returns an error for an invalid uncertainty or existing draws.
    pub fn with_standard_error(mut self, error: f64) -> LikelihoodResult<Self> {
        if !error.is_finite() || error < 0.0 || !self.draws.is_empty() {
            return Err(invalid(
                "standard error must be finite and nonnegative and cannot accompany draws",
            ));
        }
        let id = *self
            .source_id
            .get_or_insert_with(next_uncertainty_source_id);
        self.responses = BTreeMap::from([(id, error)]);
        Ok(self)
    }

    /// Known standard uncertainty, when supplied directly.
    pub fn standard_error(&self) -> Option<f64> {
        (!self.responses.is_empty()).then(|| self.responses.values().copied().fold(0.0, f64::hypot))
    }

    pub(crate) fn with_fill_variance(
        mut self,
        component: ErrorComponent,
        variance: f64,
        source_id: u64,
        weighting: u64,
    ) -> Self {
        let weighting = if component == ErrorComponent::DataFill {
            0
        } else {
            weighting
        };
        self.components
            .insert((component, source_id, weighting), variance.sqrt());
        self
    }

    fn add_components(&mut self, other: &Self, derivative: f64) {
        for (&key, response) in &other.components {
            *self.components.entry(key).or_default() += derivative * response;
        }
    }

    pub(crate) fn with_draw_order(mut self, order: &DrawOrder) -> Self {
        self.order = order.clone();
        self
    }

    fn pairing(&self) -> (usize, Option<u64>, &DrawOrder) {
        (self.draws.len(), self.source_id, &self.order)
    }

    pub(crate) fn divided_by_luminosity(&self, luminosity: &Luminosity) -> Self {
        let mut converted = self.clone();
        let scale = 1.0 / luminosity.value();
        converted.central *= scale;
        for draw in &mut converted.draws {
            *draw *= scale;
        }
        for response in converted.responses.values_mut() {
            *response *= scale;
        }
        for response in converted.components.values_mut() {
            *response *= scale;
        }
        if let (Some(relative), Some(source_id)) =
            (luminosity.relative_uncertainty(), luminosity.source_id())
        {
            converted.components.insert(
                (ErrorComponent::Luminosity, source_id, 0),
                -converted.central * relative,
            );
        }
        converted
    }

    /// Materialize a scalar marginal error without changing draws or covariance.
    ///
    /// # Errors
    /// Returns an error when selected fill statistics duplicate paired bootstrap variation.
    pub fn error_with_budget(&self, budget: ErrorBudget) -> LikelihoodResult<ScalarErrorView> {
        if budget.ensemble
            && self.order.paired_bootstrap
            && (budget.data_fill || budget.accepted_mc_fill || budget.generated_mc_fill)
        {
            return Err(invalid(
                "paired bootstrap draws already contain fill-statistical variation; disable fill statistics when selecting draw variation",
            ));
        }
        let mut variance = 0.0;
        let mut included = Vec::new();
        let mut omitted = Vec::new();
        let mut sources = Vec::new();
        for component in budget.selected() {
            if component == ErrorComponent::Ensemble {
                if self.draws.len() < 2 {
                    omitted.push((component, "fewer_than_two_draws"));
                } else {
                    variance += self.draw_std()?.powi(2);
                    included.push(component);
                    if let Some(source_id) = self.source_id {
                        sources.push((component, source_id));
                    }
                }
                continue;
            }
            let mut responses = BTreeMap::<u64, f64>::new();
            let mut unknown_covariance = false;
            for (&(kind, source, _), &response) in &self.components {
                if kind != component {
                    continue;
                }
                let previous = responses.entry(source).or_default();
                if *previous != 0.0 && response != 0.0 {
                    unknown_covariance = true;
                }
                *previous += response;
            }
            if component == ErrorComponent::BranchingExposure {
                for (&source, response) in &self.responses {
                    *responses.entry(source).or_default() += response;
                }
            }
            if unknown_covariance {
                omitted.push((component, "covariance_unavailable"));
                variance = f64::NAN;
            } else if responses.is_empty() {
                omitted.push((component, "unavailable"));
            } else {
                variance += responses.values().map(|r| r * r).sum::<f64>();
                included.push(component);
                sources.extend(responses.keys().map(|&id| (component, id)));
            }
        }
        let error = if variance.is_finite() && variance >= 0.0 {
            variance.sqrt()
        } else {
            f64::NAN
        };
        Ok(ScalarErrorView {
            error,
            budget,
            included,
            omitted,
            sources,
        })
    }

    /// Central estimate.
    pub fn value(&self) -> f64 {
        self.central
    }

    /// Uncertainty draws.
    pub fn draws(&self) -> &[f64] {
        &self.draws
    }

    /// Correlation/provenance identifier.
    pub fn source_id(&self) -> Option<u64> {
        self.source_id
    }

    /// Draw mean.
    ///
    /// # Errors
    /// Returns an error when there are no uncertainty draws.
    pub fn mean(&self) -> LikelihoodResult<f64> {
        if self.draws.is_empty() {
            return Err(invalid("estimate has no uncertainty draws"));
        }
        Ok(self.draws.iter().sum::<f64>() / self.draws.len() as f64)
    }

    /// Known standard error, or draw standard deviation using Bessel's correction.
    ///
    /// # Errors
    /// Returns an error when no known error and fewer than two draws are available.
    pub fn std(&self) -> LikelihoodResult<f64> {
        if let Some(error) = self.standard_error() {
            return Ok(error);
        }
        self.draw_std()
    }

    fn draw_std(&self) -> LikelihoodResult<f64> {
        if self.draws.len() < 2 {
            return Err(invalid("estimate needs at least two uncertainty draws"));
        }
        let mean = self.mean()?;
        Ok((self
            .draws
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (self.draws.len() - 1) as f64)
            .sqrt())
    }

    /// Linearly interpolated draw quantile.
    ///
    /// # Errors
    /// Returns an error for an invalid probability or absent draws.
    pub fn quantile(&self, probability: f64) -> LikelihoodResult<f64> {
        if !(0.0..=1.0).contains(&probability) {
            return Err(invalid("quantile probability must lie in [0, 1]"));
        }
        if self.draws.is_empty() {
            return Err(invalid("estimate has no uncertainty draws"));
        }
        let mut values = self.draws.clone();
        values.sort_by(f64::total_cmp);
        let position = probability * (values.len() - 1) as f64;
        let lower = position.floor() as usize;
        let upper = position.ceil() as usize;
        let fraction = position - lower as f64;
        Ok(values[lower] * (1.0 - fraction) + values[upper] * fraction)
    }

    /// Median draw.
    ///
    /// # Errors
    /// Returns an error when there are no uncertainty draws.
    pub fn median(&self) -> LikelihoodResult<f64> {
        self.quantile(0.5)
    }

    /// Equal-tailed uncertainty interval.
    ///
    /// # Errors
    /// Returns an error for an invalid level or absent draws.
    pub fn interval(&self, level: f64) -> LikelihoodResult<(f64, f64)> {
        if !(0.0 < level && level < 1.0) {
            return Err(invalid("interval level must lie in (0, 1)"));
        }
        let tail = (1.0 - level) * 0.5;
        Ok((self.quantile(tail)?, self.quantile(1.0 - tail)?))
    }

    fn binary(
        &self,
        other: &Self,
        op: impl Fn(f64, f64) -> f64,
        derivatives: impl Fn(f64, f64) -> (f64, f64),
    ) -> Self {
        self.try_binary(other, op, derivatives)
            .expect("incompatible estimate draws, use checked arithmetic for a recoverable error")
    }

    fn try_binary(
        &self,
        other: &Self,
        op: impl Fn(f64, f64) -> f64,
        derivatives: impl Fn(f64, f64) -> (f64, f64),
    ) -> LikelihoodResult<Self> {
        let (count, source_id, order) = paired_draws([self.pairing(), other.pairing()])?;
        let draws = (0..count)
            .map(|index| {
                let left = self.draws.get(index).copied().unwrap_or(self.central);
                let right = other.draws.get(index).copied().unwrap_or(other.central);
                op(left, right)
            })
            .collect();
        let mut result = Self::from_evaluation(op(self.central, other.central), draws, source_id);
        result.order = order;
        let (da, db) = derivatives(self.central, other.central);
        for (operand, derivative) in [(self, da), (other, db)] {
            for (&source, response) in &operand.responses {
                *result.responses.entry(source).or_default() += derivative * response;
            }
            result.add_components(operand, derivative);
        }
        if count == 0 {
            result.source_id = match result.responses.len() {
                0 => None,
                1 => result.responses.keys().next().copied(),
                _ => Some(next_uncertainty_source_id()),
            };
        }
        Ok(result)
    }
}

impl_op_ex!(+ |left: &Estimate, right: &Estimate| -> Estimate {
    left.binary(right, |a, b| a + b, |_, _| (1.0, 1.0))
});
impl_op_ex!(-|left: &Estimate, right: &Estimate| -> Estimate {
    left.binary(right, |a, b| a - b, |_, _| (1.0, -1.0))
});
impl_op_ex!(*|left: &Estimate, right: &Estimate| -> Estimate {
    left.binary(right, |a, b| a * b, |a, b| (b, a))
});
impl_op_ex!(/ |left: &Estimate, right: &Estimate| -> Estimate {
    left.binary(right, |a, b| a / b, |a, b| (1.0 / b, -(a / b) / b))
});

impl_op_ex!(+ |left: &Estimate, right: &f64| -> Estimate {
    left.binary(
        &Estimate::from_evaluation(*right, Vec::new(), None),
        |a, b| a + b,
        |_, _| (1.0, 1.0),
    )
});
impl_op_ex!(-|left: &Estimate, right: &f64| -> Estimate {
    left.binary(
        &Estimate::from_evaluation(*right, Vec::new(), None),
        |a, b| a - b,
        |_, _| (1.0, -1.0),
    )
});
impl_op_ex!(*|left: &Estimate, right: &f64| -> Estimate {
    left.binary(
        &Estimate::from_evaluation(*right, Vec::new(), None),
        |a, b| a * b,
        |a, b| (b, a),
    )
});
impl_op_ex!(/ |left: &Estimate, right: &f64| -> Estimate {
    left.binary(
        &Estimate::from_evaluation(*right, Vec::new(), None),
        |a, b| a / b,
        |a, b| (1.0 / b, -(a / b) / b),
    )
});

/// An expression and monotonically increasing bin edges.
#[derive(Clone, Debug)]
pub struct Axis {
    pub(crate) expression: Expr,
    pub(crate) binning: BinningAxis,
}

impl Axis {
    /// Constructs a differential axis.
    ///
    /// # Errors
    /// Returns an error unless edges are finite and strictly increasing.
    pub fn new(expression: Expr, edges: Vec<f64>) -> LikelihoodResult<Self> {
        let binning = BinningAxis::new(edges.iter().copied()).map_err(|_| {
            invalid("axis edges must contain at least two finite increasing values")
        })?;
        Ok(Self {
            expression,
            binning,
        })
    }

    /// Axis expression.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Bin edges.
    pub fn edges(&self) -> &[f64] {
        self.binning.edges()
    }

    /// Number of bins.
    pub fn bins(&self) -> usize {
        self.binning.bin_count()
    }
}

/// Central bin values with optional uncertainty draws.
#[derive(Clone, Debug, PartialEq)]
pub struct BinnedEstimate {
    central: Vec<f64>,
    draws: Vec<Vec<f64>>,
    source_id: Option<u64>,
    source_ids: Vec<u64>,
    axes: Option<Vec<Vec<f64>>>,
    unit: BinnedEstimateUnit,
    responses: BTreeMap<(ErrorComponent, u64), Vec<f64>>,
    variance_components: BTreeMap<ErrorComponent, Vec<f64>>,
    variance_source_ids: BTreeMap<ErrorComponent, u64>,
    omitted_components: BTreeMap<ErrorComponent, &'static str>,
    order: DrawOrder,
}

/// Independent sources that may contribute to a marginal error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ErrorComponent {
    /// Squared observed-event weights.
    DataFill,
    /// Squared accepted Monte Carlo contributions.
    AcceptedMcFill,
    /// Squared generated Monte Carlo contributions.
    GeneratedMcFill,
    /// Variation across paired parameter or bootstrap draws.
    Ensemble,
    /// Luminosity uncertainty, when supplied by a typed conversion.
    Luminosity,
    /// Branching or exposure-factor uncertainty.
    BranchingExposure,
}

/// Requested sources for marginal histogram errors. Fill statistics are on by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErrorBudget {
    /// Include observed-event fill statistics.
    pub data_fill: bool,
    /// Include accepted Monte Carlo fill statistics.
    pub accepted_mc_fill: bool,
    /// Include generated Monte Carlo fill statistics.
    pub generated_mc_fill: bool,
    /// Include ensemble variation.
    pub ensemble: bool,
    /// Include luminosity variation.
    pub luminosity: bool,
    /// Include branching or exposure-factor variation.
    pub branching_exposure: bool,
}

impl Default for ErrorBudget {
    fn default() -> Self {
        Self {
            data_fill: true,
            accepted_mc_fill: true,
            generated_mc_fill: true,
            ensemble: false,
            luminosity: false,
            branching_exposure: false,
        }
    }
}

impl ErrorBudget {
    fn selected(self) -> impl Iterator<Item = ErrorComponent> {
        [
            (self.data_fill, ErrorComponent::DataFill),
            (self.accepted_mc_fill, ErrorComponent::AcceptedMcFill),
            (self.generated_mc_fill, ErrorComponent::GeneratedMcFill),
            (self.ensemble, ErrorComponent::Ensemble),
            (self.luminosity, ErrorComponent::Luminosity),
            (self.branching_exposure, ErrorComponent::BranchingExposure),
        ]
        .into_iter()
        .filter_map(|(enabled, component)| enabled.then_some(component))
    }
}

/// Physical interpretation of binned values.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinnedEstimateUnit {
    /// Dimensionless ratio or factor.
    Unitless,
    /// Weighted event yield.
    Yield,
    /// Cross section normalized by exposure.
    CrossSection,
}

/// Supported area prefixes for cross-section results and reciprocal luminosity.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AreaUnit {
    /// Barn.
    Barn,
    /// Millibarn.
    Millibarn,
    /// Microbarn.
    Microbarn,
    /// Nanobarn.
    Nanobarn,
    /// Picobarn.
    Picobarn,
    /// Femtobarn.
    Femtobarn,
}

impl AreaUnit {
    fn barns(self) -> f64 {
        match self {
            Self::Barn => 1.0,
            Self::Millibarn => 1.0e-3,
            Self::Microbarn => 1.0e-6,
            Self::Nanobarn => 1.0e-9,
            Self::Picobarn => 1.0e-12,
            Self::Femtobarn => 1.0e-15,
        }
    }
}

/// Positive integrated luminosity in inverse area units.
#[derive(Clone, Debug, PartialEq)]
pub struct Luminosity {
    value: f64,
    unit: AreaUnit,
    relative_uncertainty: Option<f64>,
    source_id: Option<u64>,
}

impl Luminosity {
    /// Construct a finite, positive integrated luminosity.
    ///
    /// # Errors
    /// Returns an error for a nonfinite or nonpositive value.
    pub fn new(value: f64, unit: AreaUnit) -> LikelihoodResult<Self> {
        if !value.is_finite() || value <= 0.0 {
            return Err(invalid("luminosity must be finite and positive"));
        }
        Ok(Self {
            value,
            unit,
            relative_uncertainty: None,
            source_id: None,
        })
    }

    /// Attach an independent relative standard uncertainty.
    ///
    /// # Errors
    /// Returns an error for a nonfinite or negative uncertainty.
    pub fn with_relative_uncertainty(
        mut self,
        uncertainty: f64,
        source_id: u64,
    ) -> LikelihoodResult<Self> {
        if !uncertainty.is_finite() || uncertainty < 0.0 {
            return Err(invalid(
                "luminosity relative uncertainty must be finite and nonnegative",
            ));
        }
        self.relative_uncertainty = Some(uncertainty);
        self.source_id = Some(source_id);
        Ok(self)
    }

    /// Numeric luminosity in the stored reciprocal area unit.
    pub fn value(&self) -> f64 {
        self.value
    }
    /// Area prefix reciprocal to the luminosity unit.
    pub fn unit(&self) -> AreaUnit {
        self.unit
    }
    /// Relative standard uncertainty, if supplied.
    pub fn relative_uncertainty(&self) -> Option<f64> {
        self.relative_uncertainty
    }
    /// Correlation identity of luminosity uncertainty.
    pub fn source_id(&self) -> Option<u64> {
        self.source_id
    }

    /// Convert the same luminosity to another reciprocal area prefix.
    ///
    /// # Errors
    /// Returns an error if the converted value is not finite and positive.
    pub fn to_unit(&self, unit: AreaUnit) -> LikelihoodResult<Self> {
        let mut converted = self.clone();
        converted.value = self.value * unit.barns() / self.unit.barns();
        if !converted.value.is_finite() || converted.value <= 0.0 {
            return Err(invalid(
                "luminosity unit conversion produced a nonfinite or nonpositive value",
            ));
        }
        converted.unit = unit;
        Ok(converted)
    }
}

pub(crate) fn validate_factor(factor: &Estimate) -> LikelihoodResult<()> {
    if factor.central <= 0.0 || factor.draws.iter().any(|value| *value <= 0.0) {
        return Err(invalid(
            "exposure factors must be positive in the central value and every draw",
        ));
    }
    Ok(())
}

pub(crate) fn validate_factor_covariance(
    factors: &[&Estimate],
    covariance: &[Vec<f64>],
) -> LikelihoodResult<()> {
    let n = factors.len();
    if covariance.len() != n || covariance.iter().any(|row| row.len() != n) {
        return Err(invalid(
            "factor covariance must have one row and column per member",
        ));
    }
    if factors
        .iter()
        .any(|factor| factor.standard_error().is_some() || !factor.draws.is_empty())
    {
        return Err(invalid(
            "factor covariance cannot accompany factor errors or draws",
        ));
    }
    let scale = covariance
        .iter()
        .flat_map(|row| row.iter())
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    let tolerance = scale.max(f64::MIN_POSITIVE) * 1e-12;
    for (i, row) in covariance.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            if !value.is_finite() || (*value - covariance[j][i]).abs() > tolerance {
                return Err(invalid("factor covariance must be finite and symmetric"));
            }
        }
    }
    // Cholesky with a zero-pivot tolerance accepts positive semidefinite matrices.
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let residual =
                covariance[i][j] - (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
            if i == j {
                if residual < -tolerance {
                    return Err(invalid("factor covariance must be positive semidefinite"));
                }
                lower[i][j] = residual.max(0.0).sqrt();
            } else if lower[j][j] > tolerance.sqrt() {
                lower[i][j] = residual / lower[j][j];
            } else if residual.abs() > tolerance {
                return Err(invalid("factor covariance must be positive semidefinite"));
            }
        }
    }
    Ok(())
}

fn factor_variance(derivatives: &[f64], matrix: &[Vec<f64>]) -> f64 {
    derivatives
        .iter()
        .enumerate()
        .map(|(i, di)| {
            derivatives
                .iter()
                .enumerate()
                .map(|(j, dj)| di * matrix[i][j] * dj)
                .sum::<f64>()
        })
        .sum()
}

// Signed changes of the common exposure sum L_i B_i, shared by totals and bins.
fn exposure_responses<T>(
    members: &[(&T, &Luminosity, &Estimate)],
    covariance: Option<&[Vec<f64>]>,
    factor_source_id: Option<u64>,
) -> BTreeMap<(ErrorComponent, u64), f64> {
    let mut responses = BTreeMap::<(ErrorComponent, u64), f64>::new();
    for (_, luminosity, factor) in members {
        if let (Some(relative), Some(source)) =
            (luminosity.relative_uncertainty(), luminosity.source_id())
        {
            *responses
                .entry((ErrorComponent::Luminosity, source))
                .or_default() += factor.central * luminosity.value() * relative;
        }
        for (&source, response) in &factor.responses {
            *responses
                .entry((ErrorComponent::BranchingExposure, source))
                .or_default() += luminosity.value() * response;
        }
    }
    if let (Some(matrix), Some(source)) = (covariance, factor_source_id) {
        let derivatives = members
            .iter()
            .map(|(_, l, _)| l.value())
            .collect::<Vec<_>>();
        responses.insert(
            (ErrorComponent::BranchingExposure, source),
            factor_variance(&derivatives, matrix).max(0.0).sqrt(),
        );
    }
    responses
}

pub(crate) fn pool_fitted_scalar(
    members: &[(&Estimate, &Luminosity, &Estimate)],
    covariance: Option<&[Vec<f64>]>,
    factor_source_id: Option<u64>,
) -> LikelihoodResult<Estimate> {
    if let Some(matrix) = covariance {
        validate_factor_covariance(
            &members.iter().map(|(_, _, f)| *f).collect::<Vec<_>>(),
            matrix,
        )?;
    }
    let exposure = members
        .iter()
        .map(|(_, luminosity, factor)| luminosity.value() * factor.value())
        .sum::<f64>();
    if !exposure.is_finite() || exposure <= 0.0 {
        return Err(invalid(
            "total effective exposure must be finite and positive",
        ));
    }
    let (draw_count, source_id, order) = paired_draws(
        members
            .iter()
            .flat_map(|(value, _, factor)| [value.pairing(), factor.pairing()]),
    )?;
    let numerator = members
        .iter()
        .map(|(generated, _, _)| generated.central)
        .sum::<f64>();
    let central = numerator / exposure;
    let draws = (0..draw_count)
        .map(|draw| {
            let draw_exposure = members
                .iter()
                .map(|(_, luminosity, factor)| {
                    luminosity.value() * factor.draws.get(draw).copied().unwrap_or(factor.central)
                })
                .sum::<f64>();
            if !draw_exposure.is_finite() || draw_exposure <= 0.0 {
                return Err(invalid(
                    "effective exposure must be positive for every draw",
                ));
            }
            Ok(members
                .iter()
                .map(|(generated, _, _)| {
                    generated
                        .draws
                        .get(draw)
                        .copied()
                        .unwrap_or(generated.central)
                })
                .sum::<f64>()
                / draw_exposure)
        })
        .collect::<LikelihoodResult<Vec<_>>>()?;
    let mut result = Estimate::from_evaluation(central, draws, source_id);
    result.order = order;
    for (generated, _, _) in members {
        result.add_components(generated, 1.0 / exposure);
    }
    for ((kind, source), change) in exposure_responses(members, covariance, factor_source_id) {
        result
            .components
            .insert((kind, source, 0), -central * change / exposure);
    }
    Ok(result)
}

pub(crate) fn pool_fitted_binned(
    members: &[(&BinnedEstimate, &Luminosity, &Estimate)],
    covariance: Option<&[Vec<f64>]>,
    factor_source_id: Option<u64>,
) -> LikelihoodResult<BinnedEstimate> {
    if let Some(matrix) = covariance {
        validate_factor_covariance(
            &members.iter().map(|(_, _, f)| *f).collect::<Vec<_>>(),
            matrix,
        )?;
    }
    let Some((first, _, _)) = members.first() else {
        return Err(invalid("at least one period is required"));
    };
    if members
        .iter()
        .any(|(estimate, _, _)| estimate.axes != first.axes || estimate.unit != first.unit)
    {
        return Err(invalid(
            "combined projections must share geometry and units",
        ));
    }
    let exposure = members
        .iter()
        .map(|(_, luminosity, factor)| luminosity.value() * factor.central)
        .sum::<f64>();
    if !exposure.is_finite() || exposure <= 0.0 {
        return Err(invalid(
            "total effective exposure must be finite and positive",
        ));
    }
    let (draw_count, source_id, order) = paired_draws(
        members
            .iter()
            .flat_map(|(value, _, factor)| [value.pairing(), factor.pairing()]),
    )?;
    let mut result = (*first).clone();
    let numerators = (0..first.central.len())
        .map(|bin| {
            members
                .iter()
                .map(|(estimate, luminosity, _)| estimate.central[bin] * luminosity.value())
                .sum::<f64>()
        })
        .collect::<Vec<_>>();
    result.central = numerators.iter().map(|value| value / exposure).collect();
    result.draws = (0..draw_count)
        .map(|draw| {
            let draw_exposure = members
                .iter()
                .map(|(_, luminosity, factor)| {
                    luminosity.value() * factor.draws.get(draw).copied().unwrap_or(factor.central)
                })
                .sum::<f64>();
            if !draw_exposure.is_finite() || draw_exposure <= 0.0 {
                return Err(invalid(
                    "effective exposure must be positive for every draw",
                ));
            }
            Ok((0..first.central.len())
                .map(|bin| {
                    members
                        .iter()
                        .map(|(estimate, luminosity, _)| {
                            luminosity.value()
                                * estimate.draws.get(draw).unwrap_or(&estimate.central)[bin]
                        })
                        .sum::<f64>()
                        / draw_exposure
                })
                .collect::<Vec<_>>())
        })
        .collect::<LikelihoodResult<Vec<_>>>()?;
    result.responses.clear();
    result.variance_components.clear();
    result.variance_source_ids.clear();
    result.order = order;
    result.source_ids = members
        .iter()
        .flat_map(|(estimate, _, _)| estimate.source_ids.iter().copied())
        .collect();
    result.source_id = source_id;
    for (estimate, luminosity, _) in members {
        let coefficient = luminosity.value() / exposure;
        for (&component, variances) in &estimate.variance_components {
            let output = result
                .variance_components
                .entry(component)
                .or_insert_with(|| vec![0.0; first.central.len()]);
            for (sum, variance) in output.iter_mut().zip(variances) {
                *sum += coefficient.powi(2) * variance;
            }
            if let Some(&source) = estimate.variance_source_ids.get(&component) {
                result
                    .variance_source_ids
                    .entry(component)
                    .or_insert(source);
            }
        }
    }
    // The numerator is a sum of unnormalized yields. Its luminosities cancel.
    for ((kind, source), change) in exposure_responses(members, covariance, factor_source_id) {
        result.responses.insert(
            (kind, source),
            result
                .central
                .iter()
                .map(|value| -value * change / exposure)
                .collect(),
        );
    }
    Ok(result)
}

impl BinnedEstimate {
    pub(crate) fn projected(
        central: Vec<f64>,
        draws: Vec<Vec<f64>>,
        source_id: Option<u64>,
        axes: Vec<Vec<f64>>,
        unit: BinnedEstimateUnit,
    ) -> Self {
        Self {
            central,
            draws,
            source_id,
            source_ids: source_id.into_iter().collect(),
            axes: Some(axes),
            unit,
            responses: BTreeMap::new(),
            variance_components: BTreeMap::new(),
            variance_source_ids: BTreeMap::new(),
            omitted_components: BTreeMap::new(),
            order: DrawOrder::default(),
        }
    }

    pub(crate) fn with_variance(mut self, component: ErrorComponent, variances: Vec<f64>) -> Self {
        self.variance_components.insert(component, variances);
        self
    }

    pub(crate) fn with_variance_source(
        mut self,
        component: ErrorComponent,
        source_id: u64,
    ) -> Self {
        self.variance_source_ids.insert(component, source_id);
        self
    }

    pub(crate) fn with_draw_order(mut self, order: &DrawOrder) -> Self {
        self.order = order.clone();
        self
    }

    fn pairing(&self) -> (usize, Option<u64>, &DrawOrder) {
        (self.draws.len(), self.source_id, &self.order)
    }

    pub(crate) fn divided_by_luminosity_and_measure(
        &self,
        luminosity: &Luminosity,
        measure: &[f64],
    ) -> LikelihoodResult<Self> {
        if measure.len() != self.central.len()
            || measure
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(invalid(
                "bin measures must be finite, positive, and match the yield shape",
            ));
        }
        let scale = measure
            .iter()
            .map(|value| 1.0 / (luminosity.value() * value))
            .collect::<Vec<_>>();
        if scale
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(invalid(
                "luminosity and bin measure produce a nonfinite cross-section scale",
            ));
        }
        let mut result = self.clone();
        result.unit = BinnedEstimateUnit::CrossSection;
        for (value, factor) in result.central.iter_mut().zip(&scale) {
            *value *= factor;
        }
        for draw in &mut result.draws {
            for (value, factor) in draw.iter_mut().zip(&scale) {
                *value *= factor;
            }
        }
        for variances in result.variance_components.values_mut() {
            for (variance, factor) in variances.iter_mut().zip(&scale) {
                *variance *= factor * factor;
            }
        }
        if let (Some(relative), Some(source_id)) =
            (luminosity.relative_uncertainty(), luminosity.source_id())
        {
            let changes = result
                .central
                .iter()
                .map(|value| -value * relative)
                .collect();
            result
                .responses
                .insert((ErrorComponent::Luminosity, source_id), changes);
        }
        Ok(result)
    }

    /// Physical interpretation of these values.
    pub fn unit(&self) -> BinnedEstimateUnit {
        self.unit
    }

    /// Correlation source for the ensemble draws, if any.
    pub fn source_id(&self) -> Option<u64> {
        self.source_id
    }

    /// Original uncertainty source IDs contributing to these draws.
    pub fn source_ids(&self) -> &[u64] {
        &self.source_ids
    }

    /// Ordered axes, when this estimate came from a yield projection.
    pub fn axes(&self) -> Option<&[Vec<f64>]> {
        self.axes.as_deref()
    }

    /// Add another estimate with compatible geometry and uncertainty draws.
    ///
    /// # Errors
    /// Returns an error for incompatible geometry, units, or draws.
    pub fn checked_add(&self, other: &Self) -> LikelihoodResult<Self> {
        self.checked_binary(
            other,
            self.same_unit(other)?,
            |left, right| left + right,
            |_, _| (1.0, 1.0),
        )
    }

    /// Subtract another estimate with compatible geometry and uncertainty draws.
    ///
    /// # Errors
    /// Returns an error for incompatible geometry, units, or draws.
    pub fn checked_sub(&self, other: &Self) -> LikelihoodResult<Self> {
        self.checked_binary(
            other,
            self.same_unit(other)?,
            |left, right| left - right,
            |_, _| (1.0, -1.0),
        )
    }

    /// Multiply by another estimate with compatible geometry and uncertainty draws.
    ///
    /// # Errors
    /// Returns an error for incompatible geometry, draws, or units.
    pub fn checked_mul(&self, other: &Self) -> LikelihoodResult<Self> {
        let unit = match (self.unit, other.unit) {
            (BinnedEstimateUnit::Unitless, unit) | (unit, BinnedEstimateUnit::Unitless) => unit,
            _ => return Err(invalid("multiplication requires a dimensionless operand")),
        };
        self.checked_binary(
            other,
            unit,
            |left, right| left * right,
            |left, right| (right, left),
        )
    }

    /// Divide by another estimate with compatible geometry and uncertainty draws.
    ///
    /// # Errors
    /// Returns an error for incompatible geometry, draws, or units.
    pub fn checked_div(&self, other: &Self) -> LikelihoodResult<Self> {
        let unit = if self.unit == other.unit {
            BinnedEstimateUnit::Unitless
        } else if other.unit == BinnedEstimateUnit::Unitless {
            self.unit
        } else {
            return Err(invalid("binned estimate division has incompatible units"));
        };
        self.checked_binary(
            other,
            unit,
            |left, right| left / right,
            |left, right| (1.0 / right, -(left / right) / right),
        )
    }

    fn same_unit(&self, other: &Self) -> LikelihoodResult<BinnedEstimateUnit> {
        if self.unit != other.unit {
            return Err(invalid("binned estimate units do not match"));
        }
        Ok(self.unit)
    }

    fn checked_binary(
        &self,
        other: &Self,
        unit: BinnedEstimateUnit,
        op: impl Fn(f64, f64) -> f64,
        derivatives: impl Fn(f64, f64) -> (f64, f64),
    ) -> LikelihoodResult<Self> {
        if self.central.len() != other.central.len() || self.axes != other.axes {
            return Err(invalid("binned estimate geometry does not match"));
        }
        let (count, source_id, order) = paired_draws([self.pairing(), other.pairing()])?;
        let draws = (0..count)
            .map(|index| {
                let left = self.draws.get(index).unwrap_or(&self.central);
                let right = other.draws.get(index).unwrap_or(&other.central);
                left.iter().zip(right).map(|(&a, &b)| op(a, b)).collect()
            })
            .collect();
        let mut responses = BTreeMap::new();
        for (operand, left) in [(self, true), (other, false)] {
            for (&key, values) in &operand.responses {
                let changes = responses
                    .entry(key)
                    .or_insert_with(|| vec![0.0; self.central.len()]);
                for (bin, change) in changes.iter_mut().enumerate() {
                    let (da, db) = derivatives(self.central[bin], other.central[bin]);
                    *change += values[bin] * if left { da } else { db };
                }
            }
        }
        let mut variance_components = BTreeMap::new();
        let mut variance_source_ids = BTreeMap::new();
        let mut omitted_components = self.omitted_components.clone();
        omitted_components.extend(
            other
                .omitted_components
                .iter()
                .map(|(&key, &reason)| (key, reason)),
        );
        for component in self
            .variance_components
            .keys()
            .chain(other.variance_components.keys())
        {
            if variance_components.contains_key(component)
                || omitted_components.contains_key(component)
            {
                continue;
            }
            let left = self.variance_components.get(component);
            let right = other.variance_components.get(component);
            if left.is_some() && right.is_some() {
                omitted_components.insert(*component, "covariance_unavailable");
                continue;
            }
            let variances = self
                .central
                .iter()
                .zip(&other.central)
                .enumerate()
                .map(|(bin, (&a, &b))| {
                    let (da, db) = derivatives(a, b);
                    left.map_or(0.0, |values| da * da * values[bin])
                        + right.map_or(0.0, |values| db * db * values[bin])
                })
                .collect();
            variance_components.insert(*component, variances);
            if let Some(source_id) = self
                .variance_source_ids
                .get(component)
                .or_else(|| other.variance_source_ids.get(component))
            {
                variance_source_ids.insert(*component, *source_id);
            }
        }
        Ok(Self {
            central: self
                .central
                .iter()
                .zip(&other.central)
                .map(|(&a, &b)| op(a, b))
                .collect(),
            draws,
            source_id,
            source_ids: {
                let mut sources = self.source_ids.clone();
                for source in &other.source_ids {
                    if !sources.contains(source) {
                        sources.push(*source);
                    }
                }
                sources
            },
            axes: self.axes.clone(),
            unit,
            responses,
            variance_components,
            variance_source_ids,
            omitted_components,
            order,
        })
    }

    /// Materializes marginal errors from the requested independent sources.
    /// Full draws and covariance remain on the estimate.
    ///
    /// # Errors
    /// Returns an error for missing axes or incompatible error sources.
    pub fn histogram_with_budget(
        &self,
        budget: ErrorBudget,
    ) -> LikelihoodResult<YieldHistogramView> {
        if budget.ensemble
            && self.order.paired_bootstrap
            && (budget.data_fill || budget.accepted_mc_fill || budget.generated_mc_fill)
        {
            return Err(invalid(
                "paired bootstrap draws already contain fill-statistical variation; disable fill statistics when selecting draw variation",
            ));
        }
        let axes = self
            .axes
            .clone()
            .ok_or_else(|| invalid("binned estimate has no histogram axes"))?;
        let shape = axes.iter().map(|axis| axis.len() - 1).collect();
        let mut variance = vec![0.0; self.central.len()];
        let mut included = Vec::new();
        let mut omitted = Vec::new();
        for component in budget.selected() {
            if component == ErrorComponent::Ensemble {
                if self.draws.len() < 2 {
                    omitted.push((component, "fewer_than_two_draws"));
                } else {
                    let covariance = self.covariance()?;
                    for (bin, row) in covariance.iter().enumerate() {
                        variance[bin] += row[bin];
                    }
                    included.push(component);
                }
            } else if self.responses.keys().any(|&(kind, _)| kind == component) {
                for (&(kind, _), values) in &self.responses {
                    if kind == component {
                        for (total, change) in variance.iter_mut().zip(values) {
                            *total += change * change;
                        }
                    }
                }
                included.push(component);
            } else if let Some(&reason) = self.omitted_components.get(&component) {
                omitted.push((component, reason));
            } else if let Some(values) = self.variance_components.get(&component) {
                for (total, value) in variance.iter_mut().zip(values) {
                    *total += value;
                }
                included.push(component);
            } else {
                omitted.push((component, "unavailable"));
            }
        }
        let unresolved_covariance = omitted
            .iter()
            .any(|(_, reason)| *reason == "covariance_unavailable");
        let errors = variance
            .iter()
            .zip(&self.central)
            .map(|(&value, &central)| {
                if !unresolved_covariance
                    && central.is_finite()
                    && value.is_finite()
                    && value >= 0.0
                {
                    value.sqrt()
                } else {
                    f64::NAN
                }
            })
            .collect();
        let mut sources = included
            .iter()
            .filter_map(|component| {
                if *component == ErrorComponent::Ensemble {
                    self.source_id.map(|id| (*component, id))
                } else {
                    self.variance_source_ids
                        .get(component)
                        .map(|id| (*component, *id))
                }
            })
            .collect::<Vec<_>>();
        sources.extend(
            self.responses
                .keys()
                .filter(|(kind, _)| included.contains(kind))
                .copied(),
        );
        Ok(YieldHistogramView {
            axes,
            shape,
            values: self.central.clone(),
            errors,
            budget,
            included,
            omitted,
            sources,
        })
    }

    /// Central flattened bin values.
    pub fn values(&self) -> &[f64] {
        &self.central
    }

    /// Flattened bin values for every uncertainty draw.
    pub fn draws(&self) -> &[Vec<f64>] {
        &self.draws
    }

    /// Equal-tailed interval for every bin.
    ///
    /// # Errors
    /// Returns an error for an invalid level or absent draws.
    pub fn interval(&self, level: f64) -> LikelihoodResult<(Vec<f64>, Vec<f64>)> {
        if self.draws.is_empty() {
            return Err(invalid("binned estimate has no uncertainty draws"));
        }
        let mut lower = Vec::with_capacity(self.central.len());
        let mut upper = Vec::with_capacity(self.central.len());
        for bin in 0..self.central.len() {
            let estimate = Estimate::from_evaluation(
                self.central[bin],
                self.draws.iter().map(|draw| draw[bin]).collect(),
                None,
            );
            let interval = estimate.interval(level)?;
            lower.push(interval.0);
            upper.push(interval.1);
        }
        Ok((lower, upper))
    }

    /// Sample covariance matrix between flattened bins.
    ///
    /// # Errors
    /// Returns an error when fewer than two draws are available.
    pub fn covariance(&self) -> LikelihoodResult<Vec<Vec<f64>>> {
        if self.draws.len() < 2 {
            return Err(invalid(
                "binned estimate needs at least two uncertainty draws",
            ));
        }
        let count = self.draws.len() as f64;
        let means: Vec<_> = (0..self.central.len())
            .map(|bin| self.draws.iter().map(|draw| draw[bin]).sum::<f64>() / count)
            .collect();
        Ok((0..self.central.len())
            .map(|left| {
                (0..self.central.len())
                    .map(|right| {
                        self.draws
                            .iter()
                            .map(|draw| (draw[left] - means[left]) * (draw[right] - means[right]))
                            .sum::<f64>()
                            / (count - 1.0)
                    })
                    .collect()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_draw_counts_do_not_imply_matching_replicas() {
        let first = Ensemble::with_source_id(vec![], vec![vec![], vec![]], 7)
            .unwrap()
            .with_draw_ids(vec![0, 2])
            .unwrap();
        let other = first.clone().with_draw_ids(vec![1, 2]).unwrap();
        let estimate = |ensemble: &Ensemble| {
            Estimate::with_source_id(1.0, vec![1.0, 2.0], Some(ensemble.source_id()))
                .unwrap()
                .with_draw_order(&DrawOrder::from_ensemble(Some(ensemble)))
        };
        let left = estimate(&first);
        let right = estimate(&other);
        assert!(
            left.checked_add(&right)
                .unwrap_err()
                .to_string()
                .contains("identifiers")
        );
        assert_eq!(
            (&left + 1.0).checked_sub(&left).unwrap().draws(),
            &[1.0, 1.0]
        );
        let luminosity = Luminosity::new(1.0, AreaUnit::Nanobarn).unwrap();
        assert!(pool_fitted_scalar(&[(&left, &luminosity, &right)], None, None).is_err());
    }

    #[test]
    fn common_luminosity_cancels_in_ratios() {
        let luminosity = Luminosity::new(2.0, AreaUnit::Nanobarn)
            .unwrap()
            .with_relative_uncertainty(0.1, 13)
            .unwrap();
        let rate = |value| {
            Estimate::central(value)
                .unwrap()
                .divided_by_luminosity(&luminosity)
        };
        let budget = ErrorBudget {
            luminosity: true,
            ..ErrorBudget::default()
        };
        let ratio = rate(4.0).checked_div(&rate(8.0)).unwrap();
        assert_eq!(ratio.error_with_budget(budget).unwrap().error(), 0.0);
        let counts = BinnedEstimate::projected(
            vec![4.0, 8.0],
            vec![],
            None,
            vec![vec![0.0, 1.0, 2.0]],
            BinnedEstimateUnit::Yield,
        );
        let bins = counts
            .divided_by_luminosity_and_measure(&luminosity, &[1.0, 1.0])
            .unwrap();
        let ratio = bins.checked_div(&bins).unwrap();
        assert_eq!(
            ratio.histogram_with_budget(budget).unwrap().errors(),
            &[0.0, 0.0]
        );
    }
}
