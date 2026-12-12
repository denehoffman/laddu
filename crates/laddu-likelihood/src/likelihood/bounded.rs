use std::sync::Arc;

use laddu_expr::parameters::{ParamError, ParamState};
use laddu_runtime::{IntervalError, IntervalModel, interval::PreparedIntervalDataset};
use maryada::{EnclosureOps, Interval, IntervalOps};
use thiserror::Error;

use super::{
    CpuParameterTerm, Dataset, GaussianNllTerm, Likelihood, LikelihoodError, NllTerm,
    ParamProjection, ParameterTermKind,
};

/// A prepared enclosure of a likelihood term in global free-parameter order.
pub type LikelihoodEnclosure<'a> =
    Box<dyn Fn(&[Interval]) -> Result<Interval, LikelihoodBoundsError> + Send + Sync + 'a>;

/// How many derivative orders an interval callback should attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntervalDerivativeOrder {
    /// Enclose the objective alone.
    Value,
    /// Attempt to enclose the gradient too.
    Gradient,
    /// Attempt to enclose both the gradient and the Hessian.
    Hessian,
}

/// Enclosures of the objective and the derivative orders that could be verified.
pub struct LikelihoodDifferentialBounds {
    /// Natural objective enclosure.
    pub value: Interval,
    /// Partial derivatives in free-parameter order.
    pub gradient: Option<Vec<Interval>>,
    /// Hessian's upper triangle in row-major free-parameter order.
    pub hessian: Option<Vec<Interval>>,
}

impl LikelihoodDifferentialBounds {
    /// Create an enclosure of the objective alone.
    pub fn value(value: Interval) -> Self {
        Self {
            value,
            gradient: None,
            hessian: None,
        }
    }
}

/// A natural objective enclosure and, when verified, interval derivatives.
/// A gradient or Hessian also certifies the corresponding differentiability on
/// a neighborhood of the box in its varying coordinates.
pub type LikelihoodSearchEnclosure<'a> = Box<
    dyn Fn(
            &[Interval],
            IntervalDerivativeOrder,
        ) -> Result<LikelihoodDifferentialBounds, LikelihoodBoundsError>
        + Send
        + Sync
        + 'a,
>;

/// Reusable interval objective for certified search with optional derivative bounds.
pub struct LikelihoodSearchBounds<'a> {
    dimension: usize,
    terms: Vec<LikelihoodSearchEnclosure<'a>>,
}

/// Errors in preparing or bounding a likelihood.
#[derive(Debug, Error)]
pub enum LikelihoodBoundsError {
    /// A likelihood term does not provide interval evaluation.
    #[error("likelihood term `{0}` does not support interval evaluation")]
    UnsupportedTerm(String),
    /// The supplied parameter box or likelihood is incompatible with interval evaluation.
    #[error("invalid likelihood bounds input: {0}")]
    Input(String),
    /// The likelihood's domain could not be established everywhere in the box.
    #[error("could not enclose the likelihood: {0}")]
    Unresolved(&'static str),
    /// A model interval evaluation failed.
    #[error(transparent)]
    Model(#[from] IntervalError),
    /// The underlying likelihood failed.
    #[error(transparent)]
    Likelihood(#[from] LikelihoodError),
}

impl From<ParamError> for LikelihoodBoundsError {
    fn from(error: ParamError) -> Self {
        LikelihoodError::from(error).into()
    }
}

impl LikelihoodBoundsError {
    /// Whether subdividing the box can resolve the failure.
    pub fn is_unresolved(&self) -> bool {
        matches!(
            self,
            Self::Unresolved(_)
                | Self::Model(IntervalError::Unresolved { .. })
                | Self::Model(IntervalError::MatrixVerification(
                    laddu_runtime::interval::MatrixVerificationError {
                        outcome: laddu_runtime::interval::MatrixVerificationOutcome::Inconclusive,
                        ..
                    }
                ))
        )
    }
}

/// A reusable outward-rounded evaluator of the mathematical likelihood.
pub struct LikelihoodBounds<'a> {
    dimension: usize,
    terms: Vec<LikelihoodEnclosure<'a>>,
}

impl Likelihood {
    /// Prepare interval evaluation using the source models and local dataset rows.
    ///
    /// # Errors
    /// Returns an error for distributed likelihoods or unsupported terms.
    pub fn prepare_bounds(&self) -> Result<LikelihoodBounds<'_>, LikelihoodBoundsError> {
        if self.execution.is_distributed() {
            return Err(LikelihoodBoundsError::Input(
                "interval evaluation requires local execution".into(),
            ));
        }
        Ok(LikelihoodBounds {
            dimension: self.params.n_free(),
            terms: self
                .terms
                .iter()
                .map(|term| term.prepare_bounds())
                .collect::<Result<_, _>>()?,
        })
    }

    /// Prepare interval search facilities for this local likelihood.
    ///
    /// # Errors
    /// Returns an error if the likelihood is distributed or an enclosure cannot be prepared.
    pub fn prepare_search_bounds(
        &self,
    ) -> Result<LikelihoodSearchBounds<'_>, LikelihoodBoundsError> {
        if self.execution.is_distributed() {
            return Err(LikelihoodBoundsError::Input(
                "interval evaluation requires local execution".into(),
            ));
        }
        Ok(LikelihoodSearchBounds {
            dimension: self.params.n_free(),
            terms: self
                .terms
                .iter()
                .map(|term| term.prepare_search_bounds())
                .collect::<Result<_, _>>()?,
        })
    }
}

impl LikelihoodSearchBounds<'_> {
    /// Bound the mathematical likelihood and optionally its free-parameter derivatives.
    ///
    /// # Errors
    /// Returns an error for invalid inputs or an unresolved likelihood value.
    pub fn bounds(
        &self,
        domain: &[Interval],
        want_gradient: bool,
    ) -> Result<(Interval, Option<Vec<Interval>>), LikelihoodBoundsError> {
        let order = if want_gradient {
            IntervalDerivativeOrder::Gradient
        } else {
            IntervalDerivativeOrder::Value
        };
        self.differential_bounds(domain, order)
            .map(|bounds| (bounds.value, bounds.gradient))
    }

    /// Bound the likelihood and the requested differential orders when their domains can be verified.
    ///
    /// # Errors
    /// Returns an error for invalid inputs or an unresolved likelihood value.
    pub fn differential_bounds(
        &self,
        domain: &[Interval],
        order: IntervalDerivativeOrder,
    ) -> Result<LikelihoodDifferentialBounds, LikelihoodBoundsError> {
        if domain.len() != self.dimension || domain.iter().any(|bound| bound.is_empty()) {
            return Err(LikelihoodBoundsError::Input(format!(
                "expected {} nonempty intervals in free-parameter order",
                self.dimension
            )));
        }
        let mut result = LikelihoodDifferentialBounds {
            value: Interval::ZERO,
            gradient: (order != IntervalDerivativeOrder::Value)
                .then(|| vec![Interval::ZERO; self.dimension]),
            hessian: (order == IntervalDerivativeOrder::Hessian)
                .then(|| vec![Interval::ZERO; packed_len(self.dimension)]),
        };
        for term in &self.terms {
            let order = available_order(result.gradient.is_some(), result.hessian.is_some());
            let term = term(domain, order)?;
            result.value += term.value;
            accumulate_derivatives(&mut result.gradient, term.gradient)?;
            accumulate_derivatives(&mut result.hessian, term.hessian)?;
        }
        if result.gradient.is_none() {
            result.hessian = None;
        }
        Ok(result)
    }
}

fn accumulate_derivatives(
    sum: &mut Option<Vec<Interval>>,
    term: Option<Vec<Interval>>,
) -> Result<(), LikelihoodBoundsError> {
    if let Some(total) = sum {
        if let Some(derivatives) = term {
            if derivatives.len() != total.len() {
                return Err(LikelihoodBoundsError::Input(
                    "term interval derivative dimension does not match the likelihood".into(),
                ));
            }
            for (value, derivative) in total.iter_mut().zip(derivatives) {
                *value += derivative;
            }
        } else {
            *sum = None;
        }
    }
    Ok(())
}

fn available_order(gradient: bool, hessian: bool) -> IntervalDerivativeOrder {
    if hessian && gradient {
        IntervalDerivativeOrder::Hessian
    } else if gradient {
        IntervalDerivativeOrder::Gradient
    } else {
        IntervalDerivativeOrder::Value
    }
}

impl LikelihoodBounds<'_> {
    /// Enclose the mathematical `-2 ln L` objective, including all terms.
    ///
    /// # Errors
    /// Returns an error for invalid interval inputs or unresolved domains.
    pub fn bounds(&self, parameter_box: &[Interval]) -> Result<Interval, LikelihoodBoundsError> {
        if parameter_box.len() != self.dimension
            || parameter_box.iter().any(|bound| bound.is_empty())
        {
            return Err(LikelihoodBoundsError::Input(format!(
                "expected {} nonempty intervals in free-parameter order",
                self.dimension
            )));
        }
        self.terms
            .iter()
            .try_fold(Interval::ZERO, |sum, term| Ok(sum + term(parameter_box)?))
    }
}

fn project(projection: &ParamProjection, domain: &[Interval]) -> Vec<Interval> {
    projection
        .local_free_to_global_free
        .iter()
        .map(|&index| domain[index])
        .collect()
}

fn scatter(projection: &ParamProjection, dimension: usize, local: Vec<Interval>) -> Vec<Interval> {
    let mut global = vec![Interval::ZERO; dimension];
    for (&index, value) in projection.local_free_to_global_free.iter().zip(local) {
        global[index] += value;
    }
    global
}

fn packed_len(dimension: usize) -> usize {
    dimension * (dimension + 1) / 2
}

fn upper_pairs(dimension: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..dimension).flat_map(move |i| (i..dimension).map(move |j| (i, j)))
}

fn scatter_hessian(
    projection: &ParamProjection,
    dimension: usize,
    local: Vec<Interval>,
) -> Vec<Interval> {
    let mut global = vec![Interval::ZERO; packed_len(dimension)];
    let map = &projection.local_free_to_global_free;
    for ((i, j), value) in upper_pairs(map.len()).zip(local) {
        let (a, b) = (map[i].min(map[j]), map[i].max(map[j]));
        let slot = a * dimension - a * (a + 1) / 2 + b;
        global[slot] += if a == b && i != j { value * 2.0 } else { value };
    }
    global
}

fn log_hessian(
    value: Interval,
    gradient: &[Interval],
    hessian: Vec<Interval>,
) -> impl Iterator<Item = Interval> + use<> {
    let scaled = gradient.iter().map(|&d| d / value).collect::<Vec<_>>();
    upper_pairs(scaled.len())
        .zip(hessian)
        .map(move |((i, j), h)| {
            let outer = if i == j {
                scaled[i].sqr()
            } else {
                scaled[i] * scaled[j]
            };
            h / value - outer
        })
}

struct IntervalSum {
    value: Interval,
    weights: Interval,
    gradient: Option<Vec<Interval>>,
    hessian: Option<Vec<Interval>>,
}

fn reduce_prepared(
    dataset: &PreparedIntervalDataset,
    domain: &[Interval],
    order: IntervalDerivativeOrder,
    log: bool,
) -> Result<IntervalSum, LikelihoodBoundsError> {
    let mut result = IntervalSum {
        value: Interval::ZERO,
        weights: Interval::ZERO,
        gradient: (order != IntervalDerivativeOrder::Value)
            .then(|| vec![Interval::ZERO; domain.len()]),
        hessian: (order == IntervalDerivativeOrder::Hessian)
            .then(|| vec![Interval::ZERO; packed_len(domain.len())]),
    };
    let rows = match order {
        IntervalDerivativeOrder::Hessian => dataset.bounds_with_hessian(domain)?,
        _ => dataset.bounds(domain, order == IntervalDerivativeOrder::Gradient)?,
    };
    for row in rows {
        let value = row.value.re;
        let real = if log {
            if value.inf() <= 0.0 {
                return Err(LikelihoodBoundsError::Unresolved(
                    "an observed intensity may be nonpositive",
                ));
            }
            value.log()
        } else {
            if value.inf() < 0.0 {
                return Err(LikelihoodBoundsError::Unresolved(
                    "a nonnegative model value could not be verified",
                ));
            }
            value
        };
        if !row.weight.is_finite() {
            return Err(LikelihoodBoundsError::Input(
                "event weights must be finite".into(),
            ));
        }
        let weight = Interval::from(row.weight);
        result.value += weight * real;
        result.weights += weight;
        if let Some(sum) = &mut result.hessian {
            if let Some((gradient, hessian)) = row.real_gradient.as_ref().zip(row.real_hessian) {
                if log {
                    for (total, derivative) in
                        sum.iter_mut().zip(log_hessian(value, gradient, hessian))
                    {
                        *total += weight * derivative;
                    }
                } else {
                    for (total, derivative) in sum.iter_mut().zip(hessian) {
                        *total += weight * derivative;
                    }
                }
            } else {
                result.hessian = None;
            }
        }
        if let Some(sum) = &mut result.gradient {
            if let Some(derivatives) = row.real_gradient {
                let multiplier = if log { weight / value } else { weight };
                for (total, derivative) in sum.iter_mut().zip(derivatives) {
                    *total += multiplier * derivative;
                }
            } else {
                result.gradient = None;
            }
        }
    }
    Ok(result)
}

fn reduce(
    model: &IntervalModel,
    dataset: &Dataset,
    domain: &[Interval],
    log: bool,
) -> Result<(Interval, Interval), LikelihoodBoundsError> {
    let mut total = Interval::ZERO;
    let mut weight_sum = Interval::ZERO;
    for batch in dataset.batches().map_err(LikelihoodError::from)? {
        let batch = batch.map_err(LikelihoodError::from)?;
        for (row, value) in model.bounds_batch(domain, &batch)?.into_iter().enumerate() {
            let real = value.re;
            let real = if log {
                if real.inf() <= 0.0 {
                    return Err(LikelihoodBoundsError::Unresolved(
                        "an observed intensity may be nonpositive",
                    ));
                }
                real.log()
            } else {
                if real.inf() < 0.0 {
                    return Err(LikelihoodBoundsError::Unresolved(
                        "a nonnegative model value could not be verified",
                    ));
                }
                real
            };
            let weight = batch.weights_at(row);
            if !weight.is_finite() {
                return Err(LikelihoodBoundsError::Input(
                    "event weights must be finite".into(),
                ));
            }
            total += Interval::from(weight) * real;
            weight_sum += weight;
        }
    }
    Ok((total, weight_sum))
}

impl NllTerm {
    pub(super) fn prepare_intensity_search(
        &self,
        extended: bool,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        let projection = self.resolved_projection()?;
        let model = Arc::new(IntervalModel::prepare(&self.model)?);
        let data = PreparedIntervalDataset::prepare(Arc::clone(&model), &self.data_source)?;
        let mc = PreparedIntervalDataset::prepare(model, &self.accepted_mc_source)?;
        Ok(Box::new(move |domain, order| {
            let local = project(projection, domain);
            let normalization = reduce_prepared(&mc, &local, order, false)?;
            if normalization.value.inf() <= 0.0 {
                return Err(LikelihoodBoundsError::Unresolved(
                    "the accepted-MC integral may be nonpositive",
                ));
            }
            let data = reduce_prepared(
                &data,
                &local,
                available_order(
                    normalization.gradient.is_some(),
                    normalization.hessian.is_some(),
                ),
                true,
            )?;
            let (rate, rate_factor) = if extended {
                (normalization.value, Interval::ONE)
            } else {
                (
                    data.weights * normalization.value.log(),
                    if order != IntervalDerivativeOrder::Value {
                        data.weights / normalization.value
                    } else {
                        Interval::ZERO
                    },
                )
            };
            let hessian = normalization.hessian.zip(data.hessian).and_then(
                |(normalization_hessian, data_hessian)| {
                    let total = if extended {
                        normalization_hessian
                            .into_iter()
                            .zip(data_hessian)
                            .map(|(mc, data)| (mc - data) * 2.0)
                            .collect()
                    } else {
                        log_hessian(
                            normalization.value,
                            normalization.gradient.as_ref()?,
                            normalization_hessian,
                        )
                        .zip(data_hessian)
                        .map(|(mc, d)| (data.weights * mc - d) * 2.0)
                        .collect()
                    };
                    Some(scatter_hessian(projection, domain.len(), total))
                },
            );
            let gradient =
                normalization
                    .gradient
                    .zip(data.gradient)
                    .map(|(normalization, data)| {
                        scatter(
                            projection,
                            domain.len(),
                            normalization
                                .into_iter()
                                .zip(data)
                                .map(|(mc, data)| (rate_factor * mc - data) * 2.0)
                                .collect(),
                        )
                    });
            Ok(LikelihoodDifferentialBounds {
                value: (rate - data.value) * 2.0,
                gradient,
                hessian,
            })
        }))
    }

    pub(super) fn prepare_intensity_bounds(
        &self,
        extended: bool,
    ) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        let projection = self.resolved_projection()?;
        let model = IntervalModel::prepare(&self.model)?;
        Ok(Box::new(move |domain| {
            let local = project(projection, domain);
            let (normalization, _) = reduce(&model, &self.accepted_mc_source, &local, false)?;
            if normalization.inf() <= 0.0 {
                return Err(LikelihoodBoundsError::Unresolved(
                    "the accepted-MC integral may be nonpositive",
                ));
            }
            let (data, data_weight) = reduce(&model, &self.data_source, &local, true)?;
            let rate = if extended {
                normalization
            } else {
                data_weight * normalization.log()
            };
            Ok((rate - data) * 2.0)
        }))
    }
}

impl GaussianNllTerm {
    pub(super) fn prepare_gaussian_search(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        let projection = &self.prepared()?.projection;
        let model = Arc::new(IntervalModel::prepare(&self.squared_pull)?);
        let data = PreparedIntervalDataset::prepare(model, &self.data)?;
        Ok(Box::new(move |domain, order| {
            let sum = reduce_prepared(&data, &project(projection, domain), order, false)?;
            Ok(LikelihoodDifferentialBounds {
                value: sum.value,
                gradient: sum
                    .gradient
                    .map(|gradient| scatter(projection, domain.len(), gradient)),
                hessian: sum
                    .hessian
                    .map(|hessian| scatter_hessian(projection, domain.len(), hessian)),
            })
        }))
    }

    pub(super) fn prepare_gaussian_bounds(
        &self,
    ) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        let projection = &self.prepared()?.projection;
        let model = IntervalModel::prepare(&self.squared_pull)?;
        Ok(Box::new(move |domain| {
            Ok(reduce(&model, &self.data, &project(projection, domain), false)?.0)
        }))
    }
}

impl CpuParameterTerm {
    pub(super) fn prepare_parameter_bounds(
        &self,
    ) -> Result<LikelihoodEnclosure<'_>, LikelihoodBoundsError> {
        let prepared = self.prepare_parameter_search()?;
        Ok(Box::new(move |domain| {
            Ok(prepared(domain, IntervalDerivativeOrder::Value)?.value)
        }))
    }

    pub(super) fn prepare_parameter_search(
        &self,
    ) -> Result<LikelihoodSearchEnclosure<'_>, LikelihoodBoundsError> {
        let layout = self
            .global_params
            .as_ref()
            .ok_or(LikelihoodError::ParameterLayoutMismatch)?;
        let parameters = self
            .parameter_ids
            .iter()
            .map(|&id| {
                Ok(match *layout.spec(id)?.state() {
                    ParamState::Fixed(value) => (Some(Interval::from(value)), 0),
                    ParamState::Free => (
                        None,
                        layout
                            .free_id(id)?
                            .ok_or(LikelihoodError::ParameterLayoutMismatch)?
                            .index(),
                    ),
                })
            })
            .collect::<Result<Vec<_>, LikelihoodBoundsError>>()?;
        Ok(Box::new(move |domain, order| {
            let values = parameters
                .iter()
                .map(|&(fixed, index)| fixed.unwrap_or_else(|| domain[index]));
            let value = match self.kind {
                ParameterTermKind::Ridge { lambda } => {
                    values.fold(Interval::ZERO, |sum, value| sum + value.sqr()) * lambda * 2.0
                }
                ParameterTermKind::Lasso { lambda } => {
                    values.fold(Interval::ZERO, |sum, value| sum + value.abs()) * lambda * 2.0
                }
                ParameterTermKind::GaussianPrior {
                    mean: center,
                    sigma,
                }
                | ParameterTermKind::GaussianLikelihood {
                    observed: center,
                    sigma,
                } => values.fold(Interval::ZERO, |sum, value| {
                    sum + ((value - center) / sigma).sqr()
                }),
            };
            let mut hessian = (order == IntervalDerivativeOrder::Hessian)
                .then(|| vec![Interval::ZERO; packed_len(domain.len())]);
            let gradient = if order != IntervalDerivativeOrder::Value {
                let mut gradient = vec![Interval::ZERO; domain.len()];
                for &(fixed, index) in &parameters {
                    if fixed.is_some() {
                        continue;
                    }
                    let x = domain[index];
                    let derivative = match self.kind {
                        ParameterTermKind::Ridge { lambda } => x * lambda * 4.0,
                        ParameterTermKind::Lasso { lambda } => {
                            if lambda == 0.0 {
                                Interval::ZERO
                            } else if x.inf() > 0.0 {
                                Interval::from(lambda) * 2.0
                            } else if x.sup() < 0.0 {
                                Interval::from(lambda) * -2.0
                            } else {
                                return Ok(LikelihoodDifferentialBounds::value(value));
                            }
                        }
                        ParameterTermKind::GaussianPrior {
                            mean: center,
                            sigma,
                        }
                        | ParameterTermKind::GaussianLikelihood {
                            observed: center,
                            sigma,
                        } => ((x - center) / sigma) / sigma * 2.0,
                    };
                    gradient[index] += derivative;
                    if let Some(hessian) = &mut hessian {
                        let diagonal = index * domain.len() - index * (index + 1) / 2 + index;
                        hessian[diagonal] += match self.kind {
                            ParameterTermKind::Ridge { lambda } => Interval::from(lambda) * 4.0,
                            ParameterTermKind::Lasso { .. } => Interval::ZERO,
                            ParameterTermKind::GaussianPrior { sigma, .. }
                            | ParameterTermKind::GaussianLikelihood { sigma, .. } => {
                                (Interval::from(2.0) / sigma) / sigma
                            }
                        };
                    }
                }
                Some(gradient)
            } else {
                None
            };
            Ok(LikelihoodDifferentialBounds {
                value,
                gradient,
                hessian,
            })
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use laddu_compile::CompiledModel;
    use laddu_data::{data::EventBatchBuilder, schema::Schema};
    use laddu_expr::{event_scalar, parameter};

    use super::*;
    use crate::{GaussianPrior, LikelihoodTerm};

    fn events(rows: &[(f64, f64)]) -> Dataset {
        let mut builder = EventBatchBuilder::new(Arc::new(
            Schema::new(std::iter::empty::<&str>(), ["event"], true).unwrap(),
        ));
        for &(event, weight) in rows {
            builder.push_weighted([], [event], weight).unwrap();
        }
        Dataset::from_batch(builder.finish().unwrap())
    }

    #[test]
    fn search_encloses_weighted_normalization_and_a_prior_gradient() {
        let model = CompiledModel::from_expr(
            &(event_scalar("event") * parameter!("x", initial: 1.0) + 2.0),
        )
        .unwrap();
        let data = events(&[(1.0, 2.0)]);
        let mc = events(&[(2.0, 0.5), (0.5, 2.0)]);
        let likelihood = Likelihood::new_boxed([
            NllTerm::new("nll", &model, &data, &mc).unwrap().boxed(),
            GaussianPrior::new("constraint", "x", 1.0, 2.0)
                .unwrap()
                .boxed(),
        ])
        .unwrap();
        let natural = likelihood.prepare_bounds().unwrap();
        let prepared = likelihood.prepare_search_bounds().unwrap();
        let box_ = [Interval::new(0.75, 1.25)];
        let (value, gradient) = prepared.bounds(&box_, true).unwrap();
        assert_eq!(value, natural.bounds(&box_).unwrap());
        let gradient = gradient.unwrap()[0];
        for x in [0.75, 1.0, 1.25] {
            let expected = 8.0 / (5.0 + 2.0 * x) - 4.0 / (2.0 + x) + 0.5 * (x - 1.0);
            assert!(gradient.inf() <= expected && expected <= gradient.sup());
            let d = prepared
                .bounds(&[Interval::from(x)], true)
                .unwrap()
                .1
                .unwrap()[0];
            assert!(d.inf() - 1e-14 <= expected && expected <= d.sup() + 1e-14);
            assert!(d.wid() < 1e-12);
            let hessian = prepared
                .differential_bounds(&[Interval::from(x)], IntervalDerivativeOrder::Hessian)
                .unwrap()
                .hessian
                .unwrap()[0];
            let expected = -16.0 / (5.0 + 2.0 * x).powi(2) + 4.0 / (2.0 + x).powi(2) + 0.5;
            assert!(hessian.inf() - 1e-14 <= expected && expected <= hessian.sup() + 1e-14);
            assert!(hessian.wid() < 1e-12);
        }
    }
}
