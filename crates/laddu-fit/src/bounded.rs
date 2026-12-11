use ganesh::{
    algorithms::global::{
        CertifiedCheckpoint, CertifiedConfig, CertifiedMinimizer, CertifiedSecondOrder,
        CertifiedStatus, EnclosureObjective, Interval,
    },
    core::Callbacks,
    error::GaneshError,
    traits::{Algorithm, CheckpointableAlgorithm},
};
use laddu_likelihood::{
    IntervalDerivativeOrder, Likelihood, LikelihoodBoundsError, LikelihoodSearchBounds,
};

use crate::FitResult;

/// Optional settings for a certified likelihood fit.
#[derive(Clone, Copy, Debug, Default)]
pub struct BoundedSearchOptions<'a> {
    /// Candidate point in likelihood free-parameter order, verified before searching.
    pub initial: Option<&'a [f64]>,
    /// Tighten objective bounds with verified interval derivatives.
    pub taylor_bounds: bool,
}

struct SearchObjective<'a>(LikelihoodSearchBounds<'a>);

impl EnclosureObjective<(), LikelihoodBoundsError> for SearchObjective<'_> {
    fn enclose(&self, domain: &[Interval], _: &()) -> Result<Interval, LikelihoodBoundsError> {
        match self.0.bounds(domain, false) {
            Err(error) if error.is_unresolved() => Ok(Interval::ENTIRE),
            result => result.map(|(value, _)| value),
        }
    }

    fn enclose_with_gradient(
        &self,
        domain: &[Interval],
        _: &(),
    ) -> Result<(Interval, Option<Vec<Interval>>), LikelihoodBoundsError> {
        match self.0.bounds(domain, true) {
            Err(error) if error.is_unresolved() => Ok((Interval::ENTIRE, None)),
            result => result,
        }
    }

    fn enclose_with_hessian(
        &self,
        domain: &[Interval],
        _: &(),
    ) -> Result<CertifiedSecondOrder, LikelihoodBoundsError> {
        match self
            .0
            .differential_bounds(domain, IntervalDerivativeOrder::Hessian)
        {
            Ok(bounds) => Ok(CertifiedSecondOrder {
                value: bounds.value,
                gradient: bounds.gradient,
                hessian: bounds.hessian,
            }),
            Err(err) if err.is_unresolved() => Ok(CertifiedSecondOrder {
                value: Interval::ENTIRE,
                gradient: None,
                hessian: None,
            }),
            Err(err) => Err(err),
        }
    }
}

/// Bound the global minimum of a likelihood over a finite box.
///
/// Bounds are in free-parameter order and must lie within the declared
/// support. Omit them to use the full declared box. A periodic parameter
/// uses the closure of its canonical range. The enclosure budget counts
/// both boxes and singleton evaluations.
///
/// # Errors
/// Returns an error for invalid search bounds, unsupported likelihood terms,
/// or evaluation failures. Inconclusive interval evaluations are treated as
/// unbounded boxes so the search can subdivide them.
pub fn minimize_bounded(
    likelihood: &Likelihood,
    bounds: Option<&[(f64, f64)]>,
    absolute_tolerance: f64,
    max_evaluations: usize,
) -> FitResult<CertifiedStatus> {
    minimize_bounded_with_options(
        likelihood,
        bounds,
        absolute_tolerance,
        max_evaluations,
        BoundedSearchOptions::default(),
    )
}

/// Bound the likelihood with an optional initial point and Taylor enclosures.
///
/// # Errors
/// Returns an error for invalid settings, unsupported likelihood terms, or
/// evaluation failures other than an unresolved interval domain.
pub fn minimize_bounded_with_options(
    likelihood: &Likelihood,
    bounds: Option<&[(f64, f64)]>,
    absolute_tolerance: f64,
    max_evaluations: usize,
    options: BoundedSearchOptions<'_>,
) -> FitResult<CertifiedStatus> {
    Ok(minimize_bounded_with_checkpoint(
        likelihood,
        bounds,
        absolute_tolerance,
        max_evaluations,
        options,
        None,
    )?
    .0)
}

/// Run or resume a certified likelihood search and retain its frontier.
///
/// A checkpoint must come from the same likelihood and search box. A supplied
/// initial point is verified first, and the evaluation budget applies to the
/// new run. The returned counters include prior work.
///
/// # Errors
/// Returns an error for incompatible bounds, seed, checkpoint or likelihood.
pub fn minimize_bounded_with_checkpoint(
    likelihood: &Likelihood,
    bounds: Option<&[(f64, f64)]>,
    absolute_tolerance: f64,
    max_evaluations: usize,
    options: BoundedSearchOptions<'_>,
    checkpoint: Option<&CertifiedCheckpoint>,
) -> FitResult<(CertifiedStatus, CertifiedCheckpoint)> {
    let mut config = config_from_bounds(likelihood, bounds, absolute_tolerance, max_evaluations)?
        .with_taylor_bounds(options.taylor_bounds);
    let updated_checkpoint;
    let checkpoint = match (checkpoint, options.initial) {
        (Some(checkpoint), Some(point)) => {
            updated_checkpoint = checkpoint.clone().with_seed_point(point)?;
            Some(&updated_checkpoint)
        }
        (None, Some(point)) => {
            config = config.with_seed_point(point)?;
            None
        }
        _ => checkpoint,
    };
    if options.taylor_bounds {
        run(
            SearchObjective(likelihood.prepare_search_bounds()?),
            config,
            checkpoint,
        )
    } else {
        let prepared = likelihood.prepare_bounds()?;
        let objective = |domain: &[Interval], _: &()| match prepared.bounds(domain) {
            Err(error) if error.is_unresolved() => Ok(Interval::ENTIRE),
            result => result,
        };
        run(objective, config, checkpoint)
    }
}

fn run(
    objective: impl EnclosureObjective<(), LikelihoodBoundsError>,
    config: CertifiedConfig,
    checkpoint: Option<&CertifiedCheckpoint>,
) -> FitResult<(CertifiedStatus, CertifiedCheckpoint)> {
    let mut search = CertifiedMinimizer::default();
    let result = if let Some(checkpoint) = checkpoint {
        search
            .process_from_checkpoint(&objective, &(), (), config, checkpoint, Callbacks::empty())
            .map_err(|error| match error {
                GaneshError::Evaluation(inner) => inner,
                GaneshError::ConfigError(message) => GaneshError::ConfigError(message),
                GaneshError::NumericalError(message) => GaneshError::NumericalError(message),
                GaneshError::RankDeficientLinearModel { rank, columns } => {
                    GaneshError::RankDeficientLinearModel { rank, columns }
                }
                GaneshError::FiniteDifference(error) => GaneshError::FiniteDifference(error),
                GaneshError::EvaluationLimit { limit } => GaneshError::EvaluationLimit { limit },
                GaneshError::SampleOutput(error) => GaneshError::SampleOutput(error),
                GaneshError::CheckpointIo(error) => GaneshError::CheckpointIo(error),
            })?
    } else {
        search.process(&objective, &(), (), config, Callbacks::empty())?
    };
    Ok((result, search.save_checkpoint()?))
}

fn config_from_bounds(
    likelihood: &Likelihood,
    bounds: Option<&[(f64, f64)]>,
    absolute_tolerance: f64,
    max_evaluations: usize,
) -> FitResult<CertifiedConfig> {
    let layout = likelihood.params();
    let defaults;
    let bounds = match bounds {
        Some(bounds) => bounds,
        None => {
            defaults = layout
                .free_parameters()
                .map(|parameter| {
                    let support = parameter.bounds_spec();
                    (
                        support.min.unwrap_or(f64::NEG_INFINITY),
                        support.max.unwrap_or(f64::INFINITY),
                    )
                })
                .collect::<Vec<_>>();
            &defaults
        }
    };
    if bounds.len() != layout.n_free() {
        return Err(LikelihoodBoundsError::Input(format!(
            "expected {} free-parameter bounds, got {}",
            layout.n_free(),
            bounds.len()
        ))
        .into());
    }
    for (parameter, &(lower, upper)) in layout.free_parameters().zip(bounds) {
        let support = parameter.bounds_spec();
        if !lower.is_finite()
            || !upper.is_finite()
            || lower > upper
            || support.min.is_some_and(|min| lower < min)
            || support.max.is_some_and(|max| upper > max)
        {
            return Err(LikelihoodBoundsError::Input(format!(
                "parameter `{}` needs finite ordered bounds within its declared support",
                parameter.name()
            ))
            .into());
        }
    }

    Ok(CertifiedConfig::new(bounds, absolute_tolerance)?.with_max_evaluations(max_evaluations))
}
