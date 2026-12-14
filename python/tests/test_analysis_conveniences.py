# ruff: noqa: S101, PLR2004

import laddu as ld
import numpy as np
import pytest


def regression():
    # A nonzero mean x induces a known, nonzero slope/intercept covariance.
    x = np.linspace(-0.5, 1.5, 13)
    data = ld.Dataset.from_arrays(scalars={'x': x, 'observed': 1 + 2 * x, 'sigma': np.full_like(x, 0.4)})
    offset = ld.parameter('offset', initial=0.2)
    slope = ld.parameter('slope', initial=0.1)
    model = ld.Model(offset + slope * ld.scalar('x'))
    target = ld.Likelihood([ld.GaussianNLL(model, data=data)])
    return x, data, offset, slope, target


def test_optional_columns_and_nonuniform_bin_coordinates() -> None:
    assert len(ld.Dataset.from_arrays()) == 0
    assert len(ld.Dataset.from_arrays(weights=[0.7, 0.8])) == 2
    assert len(ld.Dataset.from_arrays(columns={'run': np.array([1, 2], dtype=np.uint32)})) == 2
    assert len(ld.Dataset.from_arrays(p4s={'beam': np.ones((3, 4))})) == 3
    data = ld.Dataset.from_arrays(scalars={'x': np.array([-0.4, 0.8, 2.1])})
    expr = ld.scalar('x')
    edges = [-1.0, 0.0, 2.0, 2.5]
    h = data.histogram(expr, bin_edges=edges)
    axis = ld.Axis(expr, edges=edges)
    for centers, widths in [(h.bin_centers, h.bin_widths), (axis.centers, axis.widths)]:
        np.testing.assert_array_equal(centers, [-0.5, 1.0, 2.25])
        np.testing.assert_array_equal(widths, [1.0, 2.0, 0.5])


def test_fit_selections_and_covariance_propagation() -> None:
    x, data, offset, slope, target = regression()
    fit = target.fit()
    assert isinstance(fit, ld.FitResult)
    assert fit.converged
    pair = ['slope', 'offset']
    design = np.column_stack([x, np.ones_like(x)])
    cov = 0.4**2 * np.linalg.inv(design.T @ design)
    std = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(fit.values_for(pair), [2.0, 1.0])
    np.testing.assert_allclose(fit.covariance_for(pair), cov)
    np.testing.assert_allclose(fit.covariance_for(['slope']), cov[:1, :1])
    np.testing.assert_allclose(fit.correlation_for(pair), cov / np.outer(std, std))
    np.testing.assert_allclose(fit.correlation, fit.correlation_for(fit.parameter_names))
    errors = fit.named_errors
    assert errors is not None
    np.testing.assert_allclose([errors[k] for k in pair], std)
    for select in [fit.values_for, fit.covariance_for, fit.correlation_for]:
        with pytest.raises(KeyError, match='absent'):
            select(['absent'])

    model = ld.Model(slope * ld.scalar('x') + offset)
    values, errors = model.evaluate_with_uncertainty(data, fit=fit)
    np.testing.assert_allclose(values, 1 + 2 * x, atol=1e-7)
    np.testing.assert_allclose(errors, np.sqrt(np.sum((design @ cov) * design, axis=1)))
    product, sigma = ld.Model(slope * offset).evaluate_with_uncertainty(fit=fit)
    assert isinstance(product, float)
    assert isinstance(sigma, float)
    assert product == pytest.approx(2.0)
    assert sigma**2 == pytest.approx([1, 2] @ cov @ [1, 2])
    _, sigma = ld.Model(slope.exp()).evaluate_with_uncertainty(fit=fit)
    assert sigma == pytest.approx(np.exp(2.0) * std[0])
    _, zero = ld.Model(ld.scalar('x')).evaluate_with_uncertainty(data, fit=fit)
    np.testing.assert_array_equal(zero, np.zeros_like(x))
    with pytest.raises(ValueError, match='real scalar'):
        ld.Model(offset + 1j * slope).evaluate_with_uncertainty(fit=fit)
    with pytest.raises(KeyError, match='absent'):
        ld.Model(ld.parameter('absent')).evaluate_with_uncertainty(fit=fit)


def test_missing_covariance_is_explicit() -> None:
    _, _, _, slope, target = regression()
    fit = target.fit(config=ld.ganesh.LBFGSBConfig(error_mode='skip'))
    assert isinstance(fit, ld.FitResult)
    assert fit.converged
    assert fit.named_errors is None
    assert fit.correlation is None
    for select in [fit.covariance_for, fit.correlation_for]:
        with pytest.raises(ValueError, match='covariance'):
            select(['slope'])
    with pytest.raises(ValueError, match='covariance'):
        ld.Model(slope).evaluate_with_uncertainty(fit=fit)


@pytest.mark.parametrize('backend', ['cpu', 'jit'])
def test_named_ensemble_uses_one_stream_pass_and_preserves_axes(backend: str) -> None:
    traversals = []

    def batches(**_plan):
        traversals.append(True)
        for x in [[0.0, 1.0], [2.0]]:
            yield {'p4s': {}, 'scalars': {'x': np.array(x)}}

    data = ld.Dataset.from_batches(batches, schema={'p4s': [], 'scalars': ['x']}, cache='streaming')
    traversals.clear()
    offset = ld.parameter('offset')
    slope = ld.parameter('slope')
    model = ld.Model(offset + 1j * slope * ld.scalar('x'))
    draws = ld.Ensemble.from_arrays([[3.0, 9.0, 1.0], [5.0, 8.0, 2.0]], parameter_names=['slope', 'extra', 'offset'])
    execution = ld.Execution(backend)
    expected = np.array([[1.0, 1 + 3j, 1 + 6j], [2.0, 2 + 5j, 2 + 10j]])
    np.testing.assert_array_equal(model.evaluate(data, parameters=draws, execution=execution), expected)
    assert len(traversals) == 1
    np.testing.assert_array_equal(model.evaluate(data, parameters=draws, real=True, execution=execution), expected.real)
    assert len(traversals) == 2
    np.testing.assert_array_equal(ld.Model(offset + 1j * slope).evaluate(parameters=draws), [1 + 3j, 2 + 5j])
    np.testing.assert_array_equal(ld.Model(slope).evaluate(parameters=draws, real=True), [3.0, 5.0])
    single = ld.Ensemble.from_arrays([[1.0, 3.0]], parameter_names=['offset', 'slope'])
    for n in (0, 1):
        events = ld.Dataset.from_arrays(scalars={'x': np.arange(n, dtype=float)})
        values = model.evaluate(events, parameters=single, execution=execution)
        assert np.shape(values) == (1, n)


def test_ensemble_checks_names_and_support_before_reading_data() -> None:
    def batches(**_plan):
        message = 'invalid draws must not read the dataset'
        raise AssertionError(message)

    data = ld.Dataset.from_batches(batches, schema={'p4s': [], 'scalars': ['x']}, cache='streaming')
    model = ld.Model(ld.parameter('p', initial=0.5, bounds=(0.0, 1.0)) * ld.scalar('x'))
    with pytest.raises(KeyError, match='p'):
        model.evaluate(data, parameters=ld.Ensemble.from_arrays([[1.0]], parameter_names=['q']))
    with pytest.raises(ValueError, match='ambiguous'):
        model.evaluate(data, parameters=ld.Ensemble.from_arrays([[1.0, 1.0]], parameter_names=['p', 'p']))
    with pytest.raises(ld.LadduError, match='draw 1'):
        model.evaluate(data, parameters=ld.Ensemble.from_arrays([[0.7], [1.1]], parameter_names=['p']))


def test_profile_matches_exact_regression_and_reuses_each_side() -> None:
    x, _, _, _, target = regression()
    grid = np.array([2.4, 1.6, 2.2, 1.8, 2.2])
    scan = target.profile('slope', grid=grid)
    assert isinstance(scan, ld.ProfileResult)
    assert scan.parameter == 'slope'
    assert scan.reference.converged
    assert scan.converged.all()
    assert not scan.failures
    np.testing.assert_array_equal(scan.grid, grid)
    np.testing.assert_array_equal(scan.parameter_values['slope'], grid)
    np.testing.assert_allclose(scan.parameter_values['offset'], 1 + (2 - grid) * x.mean(), atol=1e-7)
    np.testing.assert_allclose(scan.delta_objective, (2 - grid) ** 2 * np.sum((x - x.mean()) ** 2) / 0.4**2)
    fits = scan.fits
    for i, expected in enumerate([0.9, 1.1, 1.0, 1.0, 0.9]):
        fit = fits[i]
        assert fit is not None
        assert list(fit.parameter_names) == ['offset']
        np.testing.assert_allclose(fit.raw.x0, [expected], atol=1e-7)
        assert scan.delta_objective[i] == pytest.approx(fit.objective - scan.reference.objective)


def test_profile_keeps_a_stationary_nuisance_coordinate() -> None:
    x = np.array([-1.0, 1.0])
    data = ld.Dataset.from_arrays(scalars={'x': x, 'observed': 1 + 2 * x, 'sigma': np.full_like(x, 0.4)})
    model = ld.Model(ld.parameter('offset') + ld.parameter('slope') * ld.scalar('x'))
    target = ld.Likelihood([ld.GaussianNLL(model, data=data)])
    scan = target.profile('slope', [1.8, 2.0, 2.2])
    assert not scan.failures
    np.testing.assert_allclose(scan.parameter_values['offset'], 1.0)
    np.testing.assert_allclose(scan.delta_objective, [0.5, 0.0, 0.5], atol=1e-10)


def test_profile_preserves_overrides_and_reports_per_point_failures() -> None:
    _, data, offset, _, target = regression()
    fit = target.fit(bounds={'slope': (1.5, 2.5), 'offset': (0.95, 1.05)})
    assert isinstance(fit, ld.FitResult)
    scan = target.profile('slope', [1.4, 1.5, 2.0, 2.5, 2.6], fit=fit)
    np.testing.assert_array_equal(scan.converged, [False, True, True, True, False])
    assert set(scan.failures) == {0, 4}
    assert scan.fits[0] is None
    assert np.isnan(scan.delta_objective[0])
    np.testing.assert_allclose(scan.parameter_values['offset'], [np.nan, 1.05, 1.0, 0.95, np.nan])
    stopped = target.profile('slope', [1.5], fit=fit, terminators=[ld.ganesh.MaxSteps(0)])
    assert 0 in stopped.failures
    assert stopped.fits[0] is not None
    assert np.isnan(stopped.delta_objective[0])
    assert np.isnan(stopped.parameter_values['offset'][0])
    single = ld.Likelihood([ld.GaussianNLL(ld.Model(offset), data=data)])
    # No nuisance coordinates remain. Each point takes just one evaluation.
    direct = single.profile('offset', [1.0, 2.0, 3.0])
    np.testing.assert_allclose(direct.delta_objective, [81.25, 0.0, 81.25], atol=1e-9)
    with pytest.raises(ValueError, match='reference'):
        single.profile('offset', [2.0], fit=fit)
    with pytest.raises(ValueError, match='free parameter'):
        target.profile('unknown', [0.0], fit=fit)
    for grid in ([], [np.inf], [np.nan]):
        with pytest.raises(ValueError, match='grid'):
            target.profile('slope', grid, fit=fit)


def test_named_traces_and_diagnostics_use_the_retained_draws() -> None:
    _, _, _, _, target = regression()
    config = ld.ganesh.HMCConfig(
        step_size=0.02, leapfrog_steps=4, sampling_plan=ld.ganesh.SamplingPlan(warmup=64, draws=125, stride=2)
    )
    result = target.sample([1.0, 2.0], config=config, seed=295)
    names = result.parameter_names
    assert names is not None
    np.testing.assert_equal(result.trace('slope'), result.chain[:, :, names.index('slope')])
    proposed, accepted = result.proposal_counts[0]
    assert proposed == 189
    assert result.mean_acceptance_rate == pytest.approx(accepted / proposed)
    np.testing.assert_allclose(result.acceptance_rates, [accepted / proposed])
    diag = result.diagnostics(discard=10, thin=3)
    kept = result.chain[0, 10::3]
    np.testing.assert_allclose(diag.ess * diag.autocorrelation_times, len(kept))
    assert diag.r_hat.shape == (2,)
    draws = ld.Ensemble.from_mcmc(result, discard=10, thin=3)
    np.testing.assert_array_equal(draws.draws, kept)
    with pytest.raises(KeyError, match='unknown'):
        result.trace('unknown')
    with pytest.raises(ValueError, match='thin'):
        result.diagnostics(thin=0)
    with pytest.raises(ValueError, match='discard'):
        result.diagnostics(discard=result.dimension[1])


def test_slice_sampler_acceptance_weights_walkers_by_proposal_count() -> None:
    _, _, _, _, target = regression()
    walkers = target.walker_positions([1.0, 2.0], 12, scale=0.05, seed=87)
    result = target.sample(
        ld.ganesh.ESSInit(walkers),
        config=ld.ganesh.ESSConfig(sampling_plan=ld.ganesh.SamplingPlan(warmup=90, draws=150, stride=2)),
        seed=34,
    )
    proposed, accepted = np.asarray(result.proposal_counts).T
    assert np.ptp(proposed) > 0
    np.testing.assert_allclose(result.acceptance_rates, accepted / proposed)
    assert result.mean_acceptance_rate == pytest.approx(accepted.sum() / proposed.sum())
    traces = result.trace('slope')
    assert traces.shape == (12, 75)
    ensemble = ld.Ensemble.from_mcmc(result, discard=0)
    np.testing.assert_array_equal(ensemble.draws[:, ensemble.parameter_names.index('slope')], traces.ravel())


def test_independent_diagnostics_for_an_ensemble_statistic() -> None:
    signs = np.stack([np.ones(100), np.zeros(100)])
    stats = ld.ganesh.independent_chain_diagnostics(signs)
    assert stats.r_hat == np.inf
    assert stats.ess_bulk is None
    assert stats.mcse_mean is None
    slopes = np.random.default_rng(543).normal(size=(4, 500))
    stats = ld.ganesh.independent_chain_diagnostics(slopes)
    assert stats.rank_r_hat is not None
    assert stats.folded_r_hat is not None
    assert stats.r_hat == max(stats.rank_r_hat, stats.folded_r_hat)
    assert stats.ess_bulk is not None
    assert stats.ess_bulk > 0
    assert stats.ess_tail is not None
    assert stats.ess_tail > 0
    assert stats.mcse_mean is not None
    assert stats.mcse_mean > 0
