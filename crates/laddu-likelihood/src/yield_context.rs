//! Immutable scalar yield evaluation and rate-closure diagnostics.

use std::{
    hash::{DefaultHasher, Hasher},
    sync::Arc,
};

use laddu_data::data::Dataset;

use crate::{
    Ensemble, ErrorComponent, Estimate, IntensityIntegrals, Likelihood, LikelihoodError,
    LikelihoodResult,
};

// Used only for comparing contributions within this process.
fn mc_weighting(model: u64, parameters: &[f64]) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write_u64(model);
    for value in parameters {
        hasher.write_u64(value.to_bits());
    }
    hasher.finish()
}

fn fitted_fill_variance(
    integrals: &IntensityIntegrals,
    parameters: &[f64],
    generated: bool,
) -> LikelihoodResult<f64> {
    let source = if generated {
        integrals.generated_mc_source()
    } else {
        integrals.accepted_mc_source()
    };
    let weights = crate::yield_projection::dataset_weights(source)?;
    let mut variance = 0.0;
    let parameter_sets = [parameters];
    let contexts = ["scalar yield error budget".to_owned()];
    let mut accumulate = |offset: usize, _: usize, intensities: &[f64]| {
        for (row, intensity) in intensities.iter().enumerate() {
            let contribution = weights[offset + row] * intensity;
            variance += contribution * contribution;
        }
    };
    if generated {
        integrals.visit_generated_prepared_intensities_many(
            &parameter_sets,
            &contexts,
            &mut accumulate,
        )?;
    } else {
        integrals.visit_accepted_raw_prepared_intensities_many(
            &parameter_sets,
            &contexts,
            &mut accumulate,
        )?;
    }
    Ok(variance)
}

const DEFAULT_ABSOLUTE_CLOSURE_TOLERANCE: f64 = 1.0e-9;
const DEFAULT_RELATIVE_CLOSURE_TOLERANCE: f64 = 1.0e-9;

/// Status of an absolute-rate closure comparison.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RateClosureStatus {
    /// Both closure comparisons are within the configured tolerance.
    Closed,
    /// At least one comparison is outside the configured tolerance.
    Failed,
    /// The likelihood term does not define an absolute fitted rate.
    NotApplicable,
}

/// Inspectable comparison of selected and fitted scalar yields.
#[derive(Clone, Debug, PartialEq)]
pub struct RateClosure {
    observed_selected: Estimate,
    accepted_fitted: Option<Estimate>,
    generated_fitted: Option<Estimate>,
    accepted_residual: Option<f64>,
    accepted_relative_residual: Option<f64>,
    accepted_residual_draws: Vec<f64>,
    absolute_tolerance: f64,
    relative_tolerance: f64,
    status: RateClosureStatus,
    reason: Option<String>,
}

impl RateClosure {
    /// Returns the effective observed selected yield.
    pub fn selected_yield(&self) -> &Estimate {
        &self.observed_selected
    }

    /// Returns the accepted fitted yield, when available.
    pub fn accepted_fitted_yield(&self) -> Option<&Estimate> {
        self.accepted_fitted.as_ref()
    }

    /// Returns the generated fitted yield, when available.
    pub fn generated_fitted_yield(&self) -> Option<&Estimate> {
        self.generated_fitted.as_ref()
    }

    /// Returns the central accepted-minus-selected residual.
    pub fn accepted_residual(&self) -> Option<f64> {
        self.accepted_residual
    }

    /// Returns the central absolute accepted-minus-selected residual.
    pub fn accepted_absolute_residual(&self) -> Option<f64> {
        self.accepted_residual.map(f64::abs)
    }

    /// Returns the central relative accepted-yield residual.
    pub fn accepted_relative_residual(&self) -> Option<f64> {
        self.accepted_relative_residual
    }

    /// Returns accepted-minus-selected residuals in ensemble draw order.
    pub fn accepted_residual_draws(&self) -> &[f64] {
        &self.accepted_residual_draws
    }

    /// Returns the absolute tolerance used by the closure comparison.
    pub fn absolute_tolerance(&self) -> f64 {
        self.absolute_tolerance
    }

    /// Returns the relative tolerance scale used by the closure comparison.
    pub fn relative_tolerance(&self) -> f64 {
        self.relative_tolerance
    }

    /// Returns the closure status.
    pub fn status(&self) -> RateClosureStatus {
        self.status
    }

    /// Returns why closure was not applicable, if a reason was recorded.
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Returns whether the central values satisfy rate closure.
    pub fn is_closed(&self) -> bool {
        self.status == RateClosureStatus::Closed
    }
}

/// Immutable scalar yield evaluation context for one intensity likelihood term.
#[derive(Clone)]
pub struct Yield {
    likelihood: Arc<Likelihood>,
    term_name: String,
    observed_data: Dataset,
    accepted_mc: Dataset,
    generated_mc: Dataset,
    parameters: Vec<f64>,
    ensemble: Option<Ensemble>,
    has_absolute_rate: bool,
    // Projection construction initializes these from the shared MC passes before
    // returning the context. Public constructors always return initialized scalars.
    scalars: Option<YieldScalars>,
}

#[derive(Clone, Debug)]
struct YieldScalars {
    selected: Estimate,
    rate: RateScalars,
}

#[derive(Clone, Debug)]
enum RateScalars {
    Absolute {
        accepted: Box<Estimate>,
        generated: Box<Estimate>,
    },
    ShapeOnly,
}

impl std::fmt::Debug for Yield {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Yield")
            .field("term_name", &self.term_name)
            .field("parameters", &self.parameters)
            .field("ensemble", &self.ensemble)
            .finish_non_exhaustive()
    }
}

impl Yield {
    /// Constructs a scalar yield context with optional paired uncertainty draws.
    ///
    /// Native bootstrap replicas share the central Monte Carlo preparation.
    /// Other replicas are prepared and evaluated one at a time. These temporary
    /// integral caches expire before construction returns; the context retains
    /// scalar estimates and its source likelihoods and datasets.
    ///
    /// # Errors
    /// Returns an error when parameters, ensemble provenance, or integral
    /// preparation is invalid.
    pub fn with_ensemble(
        likelihood: Arc<Likelihood>,
        term_name: impl Into<String>,
        generated_mc: Dataset,
        parameters: Vec<f64>,
        ensemble: Option<Ensemble>,
    ) -> LikelihoodResult<Self> {
        likelihood.params().validate_free_values(&parameters)?;
        let term_name = term_name.into();
        validate_ensemble(&likelihood, &term_name, ensemble.as_ref())?;
        let (observed_data, accepted_mc) = likelihood.intensity_datasets(&term_name)?;
        let observed_data = observed_data.clone();
        let accepted_mc = accepted_mc.clone();
        let integrals = likelihood.intensity_integrals(&term_name, &generated_mc)?;
        let has_absolute_rate = integrals.has_absolute_rate();
        let selected_variance = observed_data.stats()?.sum_squared_weights();
        let accepted_variance = fitted_fill_variance(&integrals, &parameters, false)?;
        let generated_variance = fitted_fill_variance(&integrals, &parameters, true)?;
        let [selected, accepted, generated] = fitted_yield_values(&integrals, &parameters)?;
        let mut selected_draws = Vec::new();
        let mut accepted_draws = Vec::new();
        let mut generated_draws = Vec::new();
        if let Some(ensemble) = &ensemble {
            for (index, parameters) in ensemble.draws().iter().enumerate() {
                let replica_integral = if let Some(replica) = ensemble.replicas().get(index) {
                    if ensemble.replicas_share_event_rows() {
                        let data_weight_sum = replica.intensity_data_weight_sum(&term_name)?;
                        integrals.with_data_weight_sum(data_weight_sum)
                    } else {
                        replica.intensity_integrals(&term_name, &generated_mc)?
                    }
                } else {
                    integrals.clone()
                };
                if replica_integral.has_absolute_rate() != has_absolute_rate {
                    return Err(LikelihoodError::InvalidCrossSection(
                        "ensemble replica rate semantics do not match the likelihood".to_owned(),
                    ));
                }
                let [selected, accepted, generated] =
                    fitted_yield_values(&replica_integral, parameters)?;
                selected_draws.push(selected);
                accepted_draws.push(accepted);
                generated_draws.push(generated);
                // Drop this replica's preparation before constructing the next.
            }
        }
        let source_id = ensemble.as_ref().map(Ensemble::source_id);
        let order = crate::measurement::DrawOrder::from_ensemble(ensemble.as_ref());
        let weighting = mc_weighting(likelihood.intensity_model_digest(&term_name)?, &parameters);
        let selected = Estimate::with_source_id(selected, selected_draws, source_id)?
            .with_fill_variance(
                ErrorComponent::DataFill,
                selected_variance,
                observed_data.identity(),
                weighting,
            )
            .with_draw_order(&order);
        let accepted_integral = Estimate::with_source_id(accepted, accepted_draws, source_id)?
            .with_fill_variance(
                ErrorComponent::AcceptedMcFill,
                accepted_variance,
                accepted_mc.identity(),
                weighting,
            )
            .with_draw_order(&order);
        let generated_integral = Estimate::with_source_id(generated, generated_draws, source_id)?
            .with_fill_variance(
                ErrorComponent::GeneratedMcFill,
                generated_variance,
                generated_mc.identity(),
                weighting,
            )
            .with_draw_order(&order);
        let scalars = YieldScalars {
            selected,
            rate: if has_absolute_rate {
                RateScalars::Absolute {
                    accepted: Box::new(accepted_integral),
                    generated: Box::new(generated_integral),
                }
            } else {
                RateScalars::ShapeOnly
            },
        };
        Ok(Self {
            likelihood,
            term_name,
            observed_data,
            accepted_mc,
            generated_mc,
            parameters,
            ensemble,
            has_absolute_rate,
            scalars: Some(scalars),
        })
    }

    /// Returns the source likelihood.
    pub fn likelihood(&self) -> &Arc<Likelihood> {
        &self.likelihood
    }

    fn scalars(&self) -> &YieldScalars {
        self.scalars
            .as_ref()
            .expect("public yield contexts have scalar estimates")
    }

    pub(crate) fn with_projections(
        likelihood: Arc<Likelihood>,
        term_name: String,
        generated_mc: Dataset,
        parameters: Vec<f64>,
        ensemble: Option<Ensemble>,
        projections: &[crate::Projection],
        components: &std::collections::HashMap<String, laddu_expr::TagSelection>,
    ) -> LikelihoodResult<(Self, crate::YieldProjectionSet)> {
        likelihood.params().validate_free_values(&parameters)?;
        validate_ensemble(&likelihood, &term_name, ensemble.as_ref())?;
        let has_absolute_rate = likelihood.intensity_has_absolute_rate(&term_name)?;
        if !has_absolute_rate {
            return Err(LikelihoodError::AbsoluteRateUnavailable(
                "cross sections require an extended intensity likelihood".to_owned(),
            ));
        }
        // Distributed reductions retain the established scalar path.
        if likelihood.execution().is_distributed() {
            let context =
                Self::with_ensemble(likelihood, term_name, generated_mc, parameters, ensemble)?;
            let projected = context.projection_set_with_components(projections, components)?;
            return Ok((context, projected));
        }
        let (data, accepted) = likelihood.intensity_datasets(&term_name)?;
        let mut context = Self {
            observed_data: data.clone(),
            accepted_mc: accepted.clone(),
            likelihood,
            term_name,
            generated_mc,
            parameters,
            ensemble,
            has_absolute_rate,
            scalars: None,
        };
        let (total, projected) = context.projection_set_with_totals(projections, components)?;
        let scalar_values = std::iter::once((&context.likelihood, context.parameters.as_slice()))
            .chain(context.ensemble.iter().flat_map(|ensemble| {
                ensemble.draws().iter().enumerate().map(|(index, values)| {
                    (
                        ensemble
                            .replicas()
                            .get(index)
                            .unwrap_or(&context.likelihood),
                        values.as_slice(),
                    )
                })
            }))
            .map(|(likelihood, values)| {
                let selected = finite(
                    "selected yield",
                    likelihood.intensity_data_weight_sum(&context.term_name)?,
                )?;
                let accepted = positive_accepted(
                    likelihood.intensity_accepted_integral(&context.term_name, values)?,
                    likelihood
                        .intensity_datasets(&context.term_name)?
                        .1
                        .stats()?
                        .events()
                        > 0,
                )?;
                Ok((selected, accepted))
            })
            .collect::<LikelihoodResult<Vec<_>>>()?;
        let (selected_values, accepted_values): (Vec<_>, Vec<_>) =
            scalar_values.into_iter().unzip();
        let selected_variance = context.observed_data.stats()?.sum_squared_weights();
        let source_id = context.ensemble.as_ref().map(Ensemble::source_id);
        let has_generated_support = context.generated_mc.stats()?.events() > 0;
        positive_generated(total.generated()[0], has_generated_support)?;
        for values in total.generated_draws() {
            positive_generated(values[0], has_generated_support)?;
        }
        let weighting = mc_weighting(
            context
                .likelihood
                .intensity_model_digest(&context.term_name)?,
            &context.parameters,
        );
        let (selected, accepted, generated) = total.scalar_estimates(
            source_id,
            weighting,
            &selected_values,
            selected_variance,
            &accepted_values,
        )?;
        context.scalars = Some(YieldScalars {
            selected,
            rate: RateScalars::Absolute {
                accepted: Box::new(accepted),
                generated: Box::new(generated),
            },
        });
        Ok((context, projected))
    }

    /// Returns the selected intensity-term name.
    pub fn term_name(&self) -> &str {
        &self.term_name
    }

    /// Returns the generated Monte Carlo source dataset.
    pub fn generated_mc(&self) -> &Dataset {
        &self.generated_mc
    }

    /// Returns the observed source dataset owned by the selected intensity term.
    pub fn observed_data(&self) -> &Dataset {
        &self.observed_data
    }

    /// Returns the accepted Monte Carlo source dataset owned by the selected term.
    pub fn accepted_mc(&self) -> &Dataset {
        &self.accepted_mc
    }

    /// Returns the central fitted free-parameter values.
    pub fn parameters(&self) -> &[f64] {
        &self.parameters
    }

    /// Returns the optional paired uncertainty ensemble.
    pub fn ensemble(&self) -> Option<&Ensemble> {
        self.ensemble.as_ref()
    }

    /// Returns whether the selected term determines an absolute fitted rate.
    pub fn has_absolute_rate(&self) -> bool {
        self.has_absolute_rate
    }

    /// Returns the effective observed selected yield, D.
    pub fn selected_yield(&self) -> &Estimate {
        &self.scalars().selected
    }

    /// Returns the accepted fitted yield, A.
    ///
    /// # Errors
    /// Returns an error when absolute rate is unavailable, accepted support is
    /// non-positive, or a paired draw cannot be evaluated.
    pub fn accepted_fitted_yield(&self) -> LikelihoodResult<Estimate> {
        match &self.scalars().rate {
            RateScalars::Absolute { accepted, .. } => Ok((**accepted).clone()),
            RateScalars::ShapeOnly => Err(LikelihoodError::AbsoluteRateUnavailable(format!(
                "{} (accepted fitted yield)",
                self.term_name
            ))),
        }
    }

    /// Returns the generated fitted yield, G.
    ///
    /// # Errors
    /// Returns an error when absolute rate is unavailable, generated support is
    /// non-positive, or a paired draw cannot be evaluated.
    pub fn generated_fitted_yield(&self) -> LikelihoodResult<Estimate> {
        match &self.scalars().rate {
            RateScalars::Absolute { generated, .. } => Ok((**generated).clone()),
            RateScalars::ShapeOnly => Err(LikelihoodError::AbsoluteRateUnavailable(format!(
                "{} (generated fitted yield)",
                self.term_name
            ))),
        }
    }

    /// Compare the accepted fitted yield with the observed yield.
    pub fn rate_closure(&self) -> RateClosure {
        let observed_selected = self.scalars().selected.clone();
        let (accepted_fitted, generated_fitted) = match &self.scalars().rate {
            RateScalars::ShapeOnly => {
                return RateClosure {
                    observed_selected,
                    accepted_fitted: None,
                    generated_fitted: None,
                    accepted_residual: None,
                    accepted_relative_residual: None,
                    accepted_residual_draws: Vec::new(),
                    absolute_tolerance: DEFAULT_ABSOLUTE_CLOSURE_TOLERANCE,
                    relative_tolerance: DEFAULT_RELATIVE_CLOSURE_TOLERANCE,
                    status: RateClosureStatus::NotApplicable,
                    reason: Some("likelihood term does not determine an absolute rate".to_owned()),
                };
            }
            RateScalars::Absolute {
                accepted,
                generated,
            } => ((**accepted).clone(), (**generated).clone()),
        };
        let accepted_residual = accepted_fitted.value() - observed_selected.value();
        let accepted_relative_residual =
            relative_residual(accepted_residual, observed_selected.value());
        let accepted_residual_draws = accepted_fitted
            .draws()
            .iter()
            .zip(observed_selected.draws())
            .map(|(accepted, observed)| accepted - observed)
            .collect::<Vec<_>>();
        let status = if within_tolerance(accepted_residual, observed_selected.value()) {
            RateClosureStatus::Closed
        } else {
            RateClosureStatus::Failed
        };
        let reason = (status == RateClosureStatus::Failed)
            .then(|| "closure residual exceeds the configured tolerance".to_owned());
        RateClosure {
            observed_selected,
            accepted_fitted: Some(accepted_fitted),
            generated_fitted: Some(generated_fitted),
            accepted_residual: Some(accepted_residual),
            accepted_relative_residual,
            accepted_residual_draws,
            absolute_tolerance: DEFAULT_ABSOLUTE_CLOSURE_TOLERANCE,
            relative_tolerance: DEFAULT_RELATIVE_CLOSURE_TOLERANCE,
            status,
            reason,
        }
    }
}

fn validate_ensemble(
    likelihood: &Likelihood,
    term_name: &str,
    ensemble: Option<&Ensemble>,
) -> LikelihoodResult<()> {
    let model_digest = likelihood.intensity_model_digest(term_name)?;
    let has_absolute_rate = likelihood.intensity_has_absolute_rate(term_name)?;
    if let Some(ensemble) = ensemble {
        ensemble.check_population(likelihood)?;
        let names = likelihood
            .params()
            .free_params()
            .iter()
            .map(|id| likelihood.params().name(*id).map(str::to_owned))
            .collect::<Result<Vec<_>, _>>()?;
        if names != ensemble.parameter_names() {
            return Err(LikelihoodError::InvalidCrossSection(
                "ensemble parameter names do not match the likelihood".to_owned(),
            ));
        }
        for values in ensemble.draws() {
            likelihood.params().validate_free_values(values)?;
        }
        for replica in ensemble.replicas() {
            if replica.intensity_model_digest(term_name)? != model_digest {
                return Err(LikelihoodError::InvalidCrossSection(
                    "ensemble replica model does not match the likelihood".to_owned(),
                ));
            }
            let replica_names = replica
                .params()
                .free_params()
                .iter()
                .map(|id| replica.params().name(*id).map(str::to_owned))
                .collect::<Result<Vec<_>, _>>()?;
            if replica_names != names {
                return Err(LikelihoodError::InvalidCrossSection(
                    "ensemble replica parameter names do not match the likelihood".to_owned(),
                ));
            }
            for values in ensemble.draws() {
                replica.params().validate_free_values(values)?;
            }
            if replica.intensity_has_absolute_rate(term_name)? != has_absolute_rate {
                return Err(LikelihoodError::InvalidCrossSection(
                    "ensemble replica rate semantics do not match the likelihood".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

fn fitted_yield_values(
    integrals: &IntensityIntegrals,
    parameters: &[f64],
) -> LikelihoodResult<[f64; 3]> {
    Ok([
        finite("selected yield", integrals.data_weight_sum())?,
        positive_accepted(
            integrals.accepted_integral(parameters)?,
            integrals.accepted_mc_source().stats()?.events() > 0,
        )?,
        positive_generated(
            integrals.generated_integral(parameters)?,
            integrals.generated_mc_source().stats()?.events() > 0,
        )?,
    ])
}

fn finite(quantity: &'static str, value: f64) -> LikelihoodResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(LikelihoodError::NonFiniteYield { quantity, value })
    }
}

fn positive_accepted(value: f64, has_support: bool) -> LikelihoodResult<f64> {
    positive_accepted_named("accepted fitted yield", value, has_support)
}

fn positive_accepted_named(
    quantity: &'static str,
    value: f64,
    has_support: bool,
) -> LikelihoodResult<f64> {
    finite(quantity, value)?;
    if value > 0.0 {
        Ok(value)
    } else if !has_support {
        Err(LikelihoodError::MissingAcceptedSupport)
    } else if value == 0.0 {
        Err(LikelihoodError::ZeroAcceptedIntegral)
    } else {
        Err(LikelihoodError::NonPositiveAcceptedIntegral(value))
    }
}

fn positive_generated(value: f64, has_support: bool) -> LikelihoodResult<f64> {
    positive_generated_named("generated fitted yield", value, has_support)
}

fn positive_generated_named(
    quantity: &'static str,
    value: f64,
    has_support: bool,
) -> LikelihoodResult<f64> {
    finite(quantity, value)?;
    if value > 0.0 {
        Ok(value)
    } else if !has_support {
        Err(LikelihoodError::MissingGeneratedSupport)
    } else if value == 0.0 {
        Err(LikelihoodError::ZeroGeneratedIntegral)
    } else {
        Err(LikelihoodError::NonPositiveGeneratedIntegral(value))
    }
}

fn within_tolerance(residual: f64, reference: f64) -> bool {
    residual.abs()
        <= DEFAULT_ABSOLUTE_CLOSURE_TOLERANCE + DEFAULT_RELATIVE_CLOSURE_TOLERANCE * reference.abs()
}

fn relative_residual(residual: f64, reference: f64) -> Option<f64> {
    (reference != 0.0).then(|| residual.abs() / reference.abs())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use approx::assert_relative_eq;
    use laddu_compile::CompiledModel;
    use laddu_data::{
        data::{EventBatch, OwnedEvent},
        schema::Schema,
    };
    use laddu_expr::{event_scalar, parameter};
    use laddu_runtime::Execution;
    #[cfg(feature = "jit")]
    use laddu_runtime::{CpuOptions, Device, ExecutionOptions, JitPolicy, Precision, ThreadPolicy};

    use super::*;
    use crate::{ExtendedNllTerm, Likelihood, NllTerm};
    use laddu_data::data::Dataset;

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

    #[test]
    fn scalar_yield_reports_rate_closure_without_rescaling() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.75)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0), (3.0, 2.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let likelihood = Arc::new(
            Likelihood::new([ExtendedNllTerm::new("signal", &model, &data, &accepted).unwrap()])
                .unwrap(),
        );
        let yield_context =
            Yield::with_ensemble(likelihood, "signal", generated, vec![0.75], None).unwrap();

        let closure = yield_context.rate_closure();
        assert_eq!(closure.status(), RateClosureStatus::Closed);
        assert!(closure.is_closed());
        assert_relative_eq!(closure.selected_yield().value(), 3.0);
        assert_relative_eq!(closure.accepted_fitted_yield().unwrap().value(), 3.0);
        assert_relative_eq!(closure.generated_fitted_yield().unwrap().value(), 4.5);
        assert_relative_eq!(closure.accepted_residual().unwrap(), 0.0);
    }

    #[test]
    fn scalar_yield_keeps_closure_failure_visible() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.25)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0), (3.0, 2.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let likelihood = Arc::new(
            Likelihood::new([ExtendedNllTerm::new("signal", &model, &data, &accepted).unwrap()])
                .unwrap(),
        );
        let closure = Yield::with_ensemble(likelihood, "signal", generated, vec![0.25], None)
            .unwrap()
            .rate_closure();

        assert_eq!(closure.status(), RateClosureStatus::Failed);
        assert!(!closure.is_closed());
        assert!(closure.reason().unwrap().contains("exceeds"));
        assert_relative_eq!(closure.accepted_residual().unwrap(), -2.0);
        assert_relative_eq!(closure.accepted_absolute_residual().unwrap(), 2.0);
        assert_relative_eq!(closure.accepted_relative_residual().unwrap(), 2.0 / 3.0);
    }

    #[test]
    fn shape_only_yield_keeps_scale_free_quantities_and_marks_rate_unavailable() {
        let model = CompiledModel::from_expr(&event_scalar("x")).unwrap();
        let data = weighted_dataset(&[(2.0, 1.0), (3.0, 2.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let likelihood = Arc::new(
            Likelihood::new([NllTerm::new("shape", &model, &data, &accepted).unwrap()]).unwrap(),
        );
        let yield_context =
            Yield::with_ensemble(likelihood, "shape", generated, vec![], None).unwrap();

        assert!(matches!(
            yield_context.accepted_fitted_yield(),
            Err(LikelihoodError::AbsoluteRateUnavailable(_))
        ));
        assert!(matches!(
            yield_context.generated_fitted_yield(),
            Err(LikelihoodError::AbsoluteRateUnavailable(_))
        ));
        let closure = yield_context.rate_closure();
        assert_eq!(closure.status(), RateClosureStatus::NotApplicable);
        assert!(closure.reason().unwrap().contains("absolute rate"));
    }

    #[test]
    fn scalar_yield_preserves_draw_order_and_provenance() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.25)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0), (3.0, 2.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let likelihood = Arc::new(
            Likelihood::new([ExtendedNllTerm::new("signal", &model, &data, &accepted).unwrap()])
                .unwrap(),
        );
        let ensemble =
            Ensemble::with_source_id(vec!["scale".to_owned()], vec![vec![0.5], vec![0.75]], 88)
                .unwrap();
        let yield_context =
            Yield::with_ensemble(likelihood, "signal", generated, vec![0.25], Some(ensemble))
                .unwrap();

        let accepted = yield_context.accepted_fitted_yield().unwrap();
        assert_eq!(accepted.source_id(), Some(88));
        assert_eq!(accepted.draws(), &[2.0, 3.0]);
        assert_eq!(yield_context.selected_yield().draws(), &[3.0, 3.0]);
    }

    #[test]
    fn paired_replica_draws_use_their_matching_observed_dataset() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let central = Arc::new(
            Likelihood::new([ExtendedNllTerm::new(
                "signal",
                &model,
                &weighted_dataset(&[(2.0, 1.0)]),
                &accepted,
            )
            .unwrap()])
            .unwrap(),
        );
        let replica = Arc::new(
            Likelihood::new([ExtendedNllTerm::new(
                "signal",
                &model,
                &weighted_dataset(&[(2.0, 2.0), (3.0, 3.0)]),
                &accepted,
            )
            .unwrap()])
            .unwrap(),
        );
        let ensemble =
            Ensemble::with_replicas(vec!["scale".to_owned()], vec![vec![0.5]], vec![replica])
                .unwrap();
        let yield_context =
            Yield::with_ensemble(central, "signal", generated, vec![0.5], Some(ensemble)).unwrap();

        assert_eq!(yield_context.selected_yield().draws(), &[5.0]);
        assert_eq!(
            yield_context.accepted_fitted_yield().unwrap().draws(),
            &[2.0]
        );
    }

    #[test]
    fn arbitrary_replica_yields_bound_temporary_preparation_and_release_it() {
        let peak_growth = |samples| {
            let execution = Execution::default();
            let model =
                CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                    .unwrap();
            let make_likelihood = |x, weight| {
                Arc::new(
                    Likelihood::with_execution(
                        [ExtendedNllTerm::new(
                            "signal",
                            &model,
                            &weighted_dataset(&[(2.0, weight)]),
                            &weighted_dataset(&[(x, 1.0)]),
                        )
                        .unwrap()],
                        &execution,
                    )
                    .unwrap(),
                )
            };
            let central = make_likelihood(4.0, 1.0);
            let central_reserved = execution.memory_pool_reports()[0].reserved_bytes;
            let replicas = (0..samples)
                .map(|index| make_likelihood(4.0 + index as f64, 2.0 + index as f64))
                .collect();
            let ensemble = Ensemble::with_replicas_and_source_id(
                vec!["scale".to_owned()],
                vec![vec![0.5]; samples],
                replicas,
                88,
            )
            .unwrap();
            let generated = weighted_dataset(&vec![(6.0, 1.0); 4096]);
            let before = execution.memory_pool_reports()[0].reserved_bytes;
            let context = Yield::with_ensemble(
                central.clone(),
                "signal",
                generated,
                vec![0.5],
                Some(ensemble),
            )
            .unwrap();
            assert_eq!(
                context.selected_yield().draws(),
                &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0][..samples]
            );
            let accepted = context.accepted_fitted_yield().unwrap();
            assert_eq!(accepted.source_id(), Some(88));
            assert_eq!(
                accepted.draws(),
                &[2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5][..samples]
            );
            assert_eq!(
                context.generated_fitted_yield().unwrap().draws(),
                &vec![12288.0; samples]
            );
            // Construction retains estimates and replica inputs, not integral caches.
            assert_eq!(execution.memory_pool_reports()[0].reserved_bytes, before);
            let peak = execution.memory_pool_reports()[0].high_water_bytes - before;
            drop(context);
            // The context owned the replica likelihoods; their leases also expire.
            assert_eq!(
                execution.memory_pool_reports()[0].reserved_bytes,
                central_reserved
            );
            peak
        };
        let one_replica = peak_growth(1);
        assert!(peak_growth(8) <= 2 * one_replica);
    }

    #[test]
    fn native_bootstrap_yield_retains_one_mc_preparation_for_any_replica_count() {
        let retained_growth = |samples| {
            let execution = Execution::default();
            let model = CompiledModel::from_expr(&(event_scalar("x") + 1.0)).unwrap();
            let data = weighted_dataset(&[(0.25, 1.0), (1.25, 2.0)]);
            let accepted = weighted_dataset(&[(0.25, 1.0), (1.25, 1.0)]);
            let generated = weighted_dataset(&[(0.25, 1.0), (1.25, 1.0), (1.75, 1.0)]);
            let likelihood = Arc::new(
                Likelihood::with_execution(
                    [NllTerm::new("signal", &model, &data, &accepted).unwrap()],
                    &execution,
                )
                .unwrap(),
            );
            let ensemble = Ensemble::bootstrap_fit(&likelihood, samples, 42, |replica, _| {
                Ok::<_, std::convert::Infallible>(replica.default_params())
            })
            .unwrap();
            let before = execution.memory_pool_reports()[0].reserved_bytes;

            let yield_context = Yield::with_ensemble(
                likelihood.clone(),
                "signal",
                generated,
                likelihood.default_params(),
                Some(ensemble),
            )
            .unwrap();
            assert_eq!(yield_context.selected_yield().draws().len(), samples);

            execution.memory_pool_reports()[0].reserved_bytes - before
        };

        assert_eq!(retained_growth(8), retained_growth(1));
    }

    #[test]
    fn paired_replicas_must_preserve_absolute_rate_semantics() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let central = Arc::new(
            Likelihood::new([ExtendedNllTerm::new("signal", &model, &data, &accepted).unwrap()])
                .unwrap(),
        );
        let replica = Arc::new(
            Likelihood::new([NllTerm::new("signal", &model, &data, &accepted).unwrap()]).unwrap(),
        );
        let ensemble =
            Ensemble::with_replicas(vec!["scale".to_owned()], vec![vec![0.5]], vec![replica])
                .unwrap();

        let error = Yield::with_ensemble(central, "signal", generated, vec![0.5], Some(ensemble))
            .unwrap_err();
        assert!(error.to_string().contains("rate semantics"));
    }

    #[test]
    fn paired_replicas_must_use_the_same_model_semantics() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let different_model = CompiledModel::from_expr(
            &((event_scalar("x") + 1.0) * parameter!("scale", initial: 0.5)),
        )
        .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let central = Arc::new(
            Likelihood::new([ExtendedNllTerm::new("signal", &model, &data, &accepted).unwrap()])
                .unwrap(),
        );
        let replica = Arc::new(
            Likelihood::new([
                ExtendedNllTerm::new("signal", &different_model, &data, &accepted).unwrap(),
            ])
            .unwrap(),
        );
        let ensemble =
            Ensemble::with_replicas(vec!["scale".to_owned()], vec![vec![0.5]], vec![replica])
                .unwrap();

        let error = Yield::with_ensemble(central, "signal", generated, vec![0.5], Some(ensemble))
            .unwrap_err();
        assert!(error.to_string().contains("replica model"));
    }

    #[test]
    fn invalid_integral_support_is_reported_structurally() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0)]);
        let accepted_zero = weighted_dataset(&[(4.0, 0.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let accepted_likelihood = Arc::new(
            Likelihood::new([
                ExtendedNllTerm::new("signal", &model, &data, &accepted_zero).unwrap(),
            ])
            .unwrap(),
        );
        assert!(matches!(
            Yield::with_ensemble(
                accepted_likelihood,
                "signal",
                generated.clone(),
                vec![0.5],
                None
            ),
            Err(LikelihoodError::ZeroAcceptedIntegral)
        ));

        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated_zero = weighted_dataset(&[(6.0, 0.0)]);
        let generated_likelihood = Arc::new(
            Likelihood::new([ExtendedNllTerm::new("signal", &model, &data, &accepted).unwrap()])
                .unwrap(),
        );
        assert!(matches!(
            Yield::with_ensemble(
                generated_likelihood,
                "signal",
                generated_zero,
                vec![0.5],
                None
            ),
            Err(LikelihoodError::ZeroGeneratedIntegral)
        ));

        let accepted_negative = weighted_dataset(&[(4.0, -1.0)]);
        let negative_likelihood = Arc::new(
            Likelihood::new([
                ExtendedNllTerm::new("signal", &model, &data, &accepted_negative).unwrap(),
            ])
            .unwrap(),
        );
        assert!(matches!(
            Yield::with_ensemble(
                negative_likelihood,
                "signal",
                generated.clone(),
                vec![0.5],
                None
            ),
            Err(LikelihoodError::NonPositiveAcceptedIntegral(value)) if value < 0.0
        ));

        let empty_accepted = weighted_dataset(&[]);
        let empty_likelihood = Arc::new(
            Likelihood::new([
                ExtendedNllTerm::new("signal", &model, &data, &empty_accepted).unwrap(),
            ])
            .unwrap(),
        );
        assert!(matches!(
            Yield::with_ensemble(empty_likelihood, "signal", generated, vec![0.5], None),
            Err(LikelihoodError::MissingAcceptedSupport)
        ));
    }

    #[test]
    fn zero_selected_yield_is_valid_when_acceptance_support_is_positive() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.5)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 0.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let likelihood = Arc::new(
            Likelihood::new([ExtendedNllTerm::new("signal", &model, &data, &accepted).unwrap()])
                .unwrap(),
        );
        let yield_context =
            Yield::with_ensemble(likelihood, "signal", generated, vec![0.5], None).unwrap();

        assert_eq!(yield_context.selected_yield().value(), 0.0);
        assert_eq!(
            yield_context.rate_closure().accepted_relative_residual(),
            None
        );
    }

    #[test]
    fn relative_residual_uses_the_actual_reference_scale() {
        assert_relative_eq!(relative_residual(-0.2, 0.3).unwrap(), 2.0 / 3.0);
        assert_eq!(relative_residual(0.0, 0.0), None);
    }

    #[test]
    fn scalar_yields_match_across_memory_policies_and_chunking() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.25)))
                .unwrap();
        let source_data = weighted_dataset(&[(2.0, 1.0), (3.0, 2.0)]);
        let source_accepted = weighted_dataset(&[(4.0, 1.0)]);
        let source_generated = weighted_dataset(&[(6.0, 1.0)]);
        let mut values = Vec::new();
        let mut projections = Vec::new();
        let comparable = |values: &[f64]| {
            values
                .iter()
                .map(|value| value.is_finite().then_some(*value))
                .collect::<Vec<_>>()
        };

        for (data, accepted, generated) in [
            (
                source_data.clone().resident(),
                source_accepted.clone().resident(),
                source_generated.clone().resident(),
            ),
            (
                source_data.clone().streaming(),
                source_accepted.clone().streaming(),
                source_generated.clone().streaming(),
            ),
            (
                source_data.chunked(1).unwrap(),
                source_accepted.chunked(1).unwrap(),
                source_generated.chunked(1).unwrap(),
            ),
        ] {
            let likelihood = Arc::new(
                Likelihood::new(
                    [ExtendedNllTerm::new("signal", &model, &data, &accepted).unwrap()],
                )
                .unwrap(),
            );
            let result =
                Yield::with_ensemble(likelihood, "signal", generated, vec![0.25], None).unwrap();
            let projection = result
                .projection(&[crate::Axis::new(event_scalar("x"), vec![0.0, 5.0, 10.0]).unwrap()])
                .unwrap();
            projections.push((
                projection.shape().to_vec(),
                projection.selected().to_vec(),
                comparable(projection.accepted()),
                comparable(projection.generated()),
                projection.validity().to_vec(),
            ));
            values.push((
                result.selected_yield().value(),
                result.accepted_fitted_yield().unwrap().value(),
                result.generated_fitted_yield().unwrap().value(),
            ));
        }

        assert!(values.windows(2).all(|pair| pair[0] == pair[1]));
        assert!(projections.windows(2).all(|pair| pair[0] == pair[1]));
    }

    #[cfg(feature = "jit")]
    #[test]
    fn scalar_yields_match_cpu_interpreter_and_jit_backends() {
        let model =
            CompiledModel::from_expr(&(event_scalar("x") * parameter!("scale", initial: 0.25)))
                .unwrap();
        let data = weighted_dataset(&[(2.0, 1.0), (3.0, 2.0)]);
        let accepted = weighted_dataset(&[(4.0, 1.0)]);
        let generated = weighted_dataset(&[(6.0, 1.0)]);
        let execution = |jit| {
            laddu_runtime::Execution::local(ExecutionOptions {
                device: Device::Cpu(CpuOptions {
                    threads: ThreadPolicy::Serial,
                    jit,
                }),
                precision: Precision::F64,
                ..ExecutionOptions::default()
            })
            .unwrap()
        };
        let mut values = Vec::new();

        for backend in [JitPolicy::Disabled, JitPolicy::Enabled] {
            let likelihood = Arc::new(
                Likelihood::with_execution(
                    [ExtendedNllTerm::new("signal", &model, &data, &accepted).unwrap()],
                    &execution(backend),
                )
                .unwrap(),
            );
            let result =
                Yield::with_ensemble(likelihood, "signal", generated.clone(), vec![0.25], None)
                    .unwrap();
            values.push((
                result.selected_yield().value(),
                result.accepted_fitted_yield().unwrap().value(),
                result.generated_fitted_yield().unwrap().value(),
            ));
        }

        assert_eq!(values[0], values[1]);
    }
}
