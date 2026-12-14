"""Static contracts checked by `just check-python-types` against the installed stubs."""

from typing import assert_type

import laddu as ld
import numpy as np
from numpy.typing import NDArray


def fit_results(
    likelihood: ld.Likelihood,
    config: ld.ganesh.LBFGSBConfig | ld.BoundedFitConfig,
    *,
    partial: bool,
    return_fits: bool,
) -> None:
    assert_type(likelihood.fit(), ld.FitResult)
    assert_type(likelihood.fit(initial=[0.2], config=None), ld.FitResult)
    assert_type(likelihood.fit(config=ld.ganesh.LBFGSBConfig()), ld.FitResult)
    assert_type(likelihood.fit(config=ld.ganesh.CMAESConfig(), parallel=True), ld.FitResult)
    assert_type(likelihood.fit(config=ld.BoundedFitConfig(), max_evaluations=8), ld.BoundedFitResult)
    assert_type(likelihood.fit(config=ld.ganesh.LevenbergMarquardtConfig()), ld.LeastSquaresResult)
    assert_type(likelihood.fit(config=config), ld.FitResult | ld.BoundedFitResult)
    assert_type(likelihood.fit_restarts(3), list[ld.FitResult])

    assert_type(likelihood.bootstrap_fit(3), ld.Ensemble)
    assert_type(likelihood.bootstrap_fit(3, return_fits=True), tuple[ld.Ensemble, list[ld.FitResult]])
    assert_type(likelihood.bootstrap_fit(3, partial=True), ld.BootstrapFitResult)
    assert_type(likelihood.bootstrap_fit(3, partial=True, return_fits=True), ld.BootstrapFitResult)
    assert_type(
        likelihood.bootstrap_fit(3, return_fits=return_fits), ld.Ensemble | tuple[ld.Ensemble, list[ld.FitResult]]
    )
    assert_type(
        likelihood.bootstrap_fit(3, partial=partial, return_fits=return_fits),
        ld.Ensemble | tuple[ld.Ensemble, list[ld.FitResult]] | ld.BootstrapFitResult,
    )


def sampler_inputs(likelihood: ld.Likelihood, aies: ld.ganesh.AIESInit, ess: ld.ganesh.ESSInit) -> None:
    assert_type(likelihood.sample(), ld.ganesh.MCMCSummary)
    assert_type(likelihood.sample(aies, config=ld.ganesh.AIESConfig()), ld.ganesh.MCMCSummary)
    assert_type(likelihood.sample(ess, config=ld.ganesh.ESSConfig()), ld.ganesh.MCMCSummary)
    assert_type(likelihood.sample([0.1], config=ld.ganesh.HMCConfig()), ld.ganesh.MCMCSummary)


def model_values(
    model: ld.Model, data: ld.Dataset, fit: ld.FitResult, draws: ld.Ensemble, expr: ld.Expr, *, real: bool
) -> None:
    assert_type(model.evaluate(), complex)
    assert_type(model.evaluate(None, parameters={'x': 1.0}, real=True), float)
    assert_type(model.evaluate(parameters=draws), NDArray[np.complex128])
    assert_type(model.evaluate(data, parameters=draws, real=True), NDArray[np.float64])
    assert_type(model.evaluate(data, real=real), NDArray[np.float64] | NDArray[np.complex128])
    assert_type(model.value_and_gradient(), tuple[complex, NDArray[np.complex128]])
    assert_type(model.value_and_gradient(data, real=True), tuple[NDArray[np.float64], NDArray[np.float64]])
    assert_type(model.evaluate_with_uncertainty(fit=fit), tuple[float, float])
    assert_type(model.evaluate_with_uncertainty(data, fit=fit), tuple[NDArray[np.float64], NDArray[np.float64]])
    assert_type(model.evaluate_bounded(), tuple[tuple[float, float], tuple[float, float]])
    assert_type(model.evaluate_bounded(real=True), tuple[float, float])
    assert_type(model.evaluate_bounded(data), NDArray[np.float64])
    assert_type(data.schema, ld.io.Schema)
    assert_type(ld.io.Schema(), ld.Schema)
    assert_type(expr == 0.0, ld.Predicate)
    assert_type(expr != 0.0, ld.Predicate)
    assert_type(data.weights(), NDArray[np.float64])
    assert_type(data.evaluate(expr), NDArray[np.complex128])
    assert_type(data.evaluate({'mass': expr}, real=True), dict[str, NDArray[np.float64]])


def projections(section: ld.CrossSection, axis: ld.Axis, projection: ld.LikelihoodProjection) -> None:
    assert_type(projection.weights([0.1]), NDArray[np.float64])
    assert_type(section.project(axis), ld.CrossSectionProjection)
    assert_type(section.project([axis, axis]), ld.CrossSectionProjection)
    assert_type(section.project({'one': axis, 'two': [axis, axis]}), dict[str, ld.CrossSectionProjection])
