# ruff: noqa: S101, PLR2004
"""Public coverage for the ganesh solver and budget adapters."""

import math

import laddu as ld
import numpy as np
import pytest


def gaussian_target(*, bounds=None, observed=2.0, square=False):
    x = ld.parameter('x', initial=0.5, bounds=bounds)
    model = ld.Model(x**2 if square else x)
    data = ld.Dataset.from_arrays(p4s={}, scalars={'observed': [observed], 'error': [1.0]})
    return ld.Likelihood([ld.GaussianNLL(model, data=data, observed='observed', sigma='error')])


@pytest.mark.parametrize('taylor_bounds', [False, True])
def test_bounded_fit_certifies_a_nonconvex_global_minimum(taylor_bounds):
    target = gaussian_target(bounds=(-2.0, 2.0), observed=1.0, square=True)
    fit = target.fit(config=ld.BoundedFitConfig(absolute_tolerance=1e-8, taylor_bounds=taylor_bounds))
    assert isinstance(fit, ld.BoundedFitResult)
    assert fit.converged, fit.stop_reason
    assert fit.minimum is not None
    assert fit.gap is not None
    assert fit.parameters is not None
    assert fit.sample_gap is not None
    assert fit.minimum[0] <= 0.0 <= fit.minimum[1]
    assert fit.gap <= 1e-8
    assert abs(fit.parameters['x']) == pytest.approx(1.0)
    assert fit.sample_objective == (0.0, 0.0)
    assert fit.sample_gap >= fit.gap


def test_bounded_fit_verifies_the_initial_point_within_the_effective_box():
    target = gaussian_target(bounds=(-2.0, 2.0), observed=1.0, square=True)
    config = ld.BoundedFitConfig(bounds={'x': (-1.5, 1.5)}, taylor_bounds=True)
    partial = target.fit(initial={'x': -1.0}, config=config, max_evaluations=1)
    assert isinstance(partial, ld.BoundedFitResult)
    assert partial.stop_reason == 'evaluation_limit'
    assert partial.parameters == {'x': -1.0}
    assert partial.sample_objective == (0.0, 0.0)
    assert partial.sample_gap is not None
    assert math.isinf(partial.sample_gap)
    assert (partial.box_evaluations, partial.singleton_evaluations) == (0, 1)
    with pytest.raises(ld.LadduError, match='inside the search box'):
        target.fit(initial=[1.75], config=config)


def test_bounded_extended_fit_keeps_certificate_on_budget_stop():
    rate = ld.parameter('rate', initial=2.0, bounds=(0.5, 3.0))
    model = ld.Model(rate * ld.scalar('one'))
    data = ld.Dataset.from_arrays(p4s={}, scalars={'one': [1.0, 1.0]}, weights=[1.0, 1.0])
    accepted = ld.Dataset.from_arrays(p4s={}, scalars={'one': [1.0]}, weights=[1.0])
    target = ld.Likelihood([ld.ExtendedNLL(model, data=data, accepted_mc=accepted)])
    optimum = 2.0 * (2.0 - 2.0 * math.log(2.0))

    partial = target.fit(config=ld.BoundedFitConfig(), max_evaluations=2)
    assert isinstance(partial, ld.BoundedFitResult)
    assert partial.minimum is not None
    assert partial.gap is not None
    assert partial.stop_reason == 'evaluation_limit'
    assert partial.box_evaluations + partial.singleton_evaluations == 2
    assert partial.minimum[0] <= optimum <= partial.minimum[1]
    assert partial.gap > 0.0

    fit = target.fit(config=ld.BoundedFitConfig(bounds={'rate': (1.0, 2.5)}, absolute_tolerance=0.01))
    assert isinstance(fit, ld.BoundedFitResult)
    assert fit.minimum is not None
    assert fit.sample_objective is not None
    assert fit.parameters is not None
    assert fit.converged, fit.stop_reason
    assert fit.minimum[0] <= optimum <= fit.minimum[1]
    assert fit.sample_objective[0] <= target.value(fit.parameters) + 1e-12
    assert fit.sample_objective[1] >= target.value(fit.parameters) - 1e-12

    with pytest.raises(ld.LadduError, match='within its declared support'):
        target.fit(config=ld.BoundedFitConfig(bounds=[(0.1, 2.0)]))


def test_bounded_shape_fit_encloses_weighted_accepted_normalization_at_singleton():
    rate = ld.parameter('rate', initial=1.25)
    model = ld.Model(rate * ld.scalar('efficiency'))
    data = ld.Dataset.from_arrays(p4s={}, scalars={'efficiency': [2.0, 3.0]}, weights=[0.75, -0.25])
    accepted = ld.Dataset.from_arrays(p4s={}, scalars={'efficiency': [4.0, 5.0]}, weights=[2.0, 1.0])
    target = ld.Likelihood([ld.NLL(model, data=data, accepted_mc=accepted)])
    point = 1.25
    expected = 2.0 * (0.5 * math.log(13.0 * point) - 0.75 * math.log(2.0 * point) + 0.25 * math.log(3.0 * point))
    with pytest.raises(ld.LadduError, match='finite ordered bounds'):
        target.fit(config=ld.BoundedFitConfig())
    fit = target.fit(config=ld.BoundedFitConfig(bounds={'rate': (point, point)}))
    assert isinstance(fit, ld.BoundedFitResult)
    assert fit.minimum is not None
    assert fit.converged
    assert fit.minimum[0] <= expected <= fit.minimum[1]
    assert fit.parameters == {'rate': point}


def test_bounded_fit_does_not_certify_a_point_with_an_undefined_objective():
    x = ld.parameter('x', bounds=(-1.0, 1.0))
    model = ld.Model(x**2 * ld.scalar('one'))
    data = ld.Dataset.from_arrays(p4s={}, scalars={'one': [1.0]})
    target = ld.Likelihood([ld.ExtendedNLL(model, data=data, accepted_mc=data)])
    fit = target.fit(config=ld.BoundedFitConfig(), max_evaluations=2)
    assert isinstance(fit, ld.BoundedFitResult)
    assert fit.stop_reason == 'evaluation_limit'
    assert fit.parameters is None
    assert fit.sample_objective is None
    assert fit.gap is not None
    assert math.isinf(fit.gap)


@pytest.mark.parametrize(
    'config',
    [
        None,
        ld.ganesh.ProjectedGradientConfig(),
        ld.ganesh.LevenbergMarquardtConfig(),
        ld.ganesh.ConjugateGradientConfig(),
        ld.BoundedFitConfig(absolute_tolerance=1e-4),
    ],
)
def test_call_bounds_apply_to_each_fit_family(config):
    target = gaussian_target(bounds=(-2.0, 2.0), observed=0.75)
    result = target.fit(config=config, bounds={'x': (-0.5, 0.25)})
    parameters = result.named_parameters if isinstance(result, ld.FitResult) else result.parameters
    assert parameters is not None
    assert parameters['x'] == pytest.approx(0.25, abs=1e-3)
    default_fit = target.fit()
    assert isinstance(default_fit, ld.FitResult)
    assert default_fit.named_parameters['x'] == pytest.approx(0.75)


def test_strict_bounds_keep_omitted_support_and_validate_initial():
    x = ld.parameter('x', initial=0.0, bounds=(-2.0, 2.0))
    y = ld.parameter('y', initial=0.5, bounds=(0.0, 1.0))
    model = ld.Model(x * ld.scalar('a') + y * ld.scalar('b'))
    data = ld.Dataset.from_arrays(
        p4s={}, scalars={'a': [1.0, 0.0], 'b': [0.0, 1.0], 'observed': [1.0, 2.0], 'error': [1.0, 1.0]}
    )
    target = ld.Likelihood([ld.GaussianNLL(model, data=data, observed='observed', sigma='error')])
    fit = target.fit(bounds={'x': (0.25, 0.25)})
    assert isinstance(fit, ld.FitResult)
    assert fit.named_parameters == pytest.approx({'x': 0.25, 'y': 1.0})
    with pytest.raises(ValueError, match='inside the effective fit bounds'):
        target.fit(initial={'x': 0.0, 'y': 0.5}, bounds={'x': (0.25, 0.35)})
    with pytest.raises(ld.LadduError, match='declared support'):
        target.fit(bounds={'y': (-0.1, 1.0)})


def test_certified_fit_can_resume_with_a_verified_better_seed():
    target = gaussian_target(bounds=(-2.0, 2.0), observed=1.0, square=True)
    job = target.fit(
        bounds={'x': (0.0, 1.5)},
        config=ld.BoundedFitConfig(taylor_bounds=True),
        max_evaluations=4,
    )
    assert isinstance(job, ld.BoundedFitResult)
    assert job.minimum is not None
    config = ld.BoundedFitConfig(resume=job)
    resumed = target.fit(config=config, initial={'x': 1.0}, max_evaluations=1)
    assert isinstance(resumed, ld.BoundedFitResult)
    assert resumed.minimum is not None
    assert resumed.box_evaluations == job.box_evaluations
    assert resumed.singleton_evaluations == job.singleton_evaluations + 1
    assert resumed.parameters == {'x': 1.0}
    assert resumed.sample_objective == (0.0, 0.0)
    assert resumed.minimum[0] == job.minimum[0]
    assert resumed.minimum[1] < job.minimum[1]
    later = target.fit(config=ld.BoundedFitConfig(resume=resumed), max_evaluations=10_000)
    assert isinstance(later, ld.BoundedFitResult)
    assert later.gap is not None
    assert later.converged
    assert later.gap <= 1e-6
    assert later.box_evaluations >= resumed.box_evaluations
    with pytest.raises(ld.LadduError, match='bounds differ'):
        target.fit(config=config, bounds={'x': (-1.0, 1.0)})
    with pytest.raises(ValueError, match='original likelihood'):
        gaussian_target(bounds=(-2.0, 2.0), observed=1.0, square=True).fit(config=config)
    with pytest.raises(TypeError, match='resume'):
        target.fit(resume=job)


def test_certified_resume_inherits_tolerance_with_an_optional_override():
    target = gaussian_target(bounds=(-2.0, 2.0), observed=1.0, square=True)
    proof = target.fit(config=ld.BoundedFitConfig(absolute_tolerance=1.25))
    assert isinstance(proof, ld.BoundedFitResult)
    assert proof.gap is not None
    assert proof.converged
    assert 1e-6 < proof.gap <= 1.25

    inherited = target.fit(config=ld.BoundedFitConfig(resume=proof), max_evaluations=0)
    assert isinstance(inherited, ld.BoundedFitResult)
    assert inherited.converged
    assert inherited.minimum == proof.minimum

    tightened = target.fit(config=ld.BoundedFitConfig(resume=proof, absolute_tolerance=1e-6), max_evaluations=0)
    assert isinstance(tightened, ld.BoundedFitResult)
    assert tightened.stop_reason == 'evaluation_limit'
    assert tightened.minimum == proof.minimum


def test_certified_boxes_can_be_passed_to_local_fits():
    target = gaussian_target(bounds=(-2.0, 2.0), observed=1.0, square=True)
    config = ld.BoundedFitConfig(bounds={'x': (-2.0, 0.0)}, taylor_bounds=True)
    proof = target.fit(config=config, bounds={'x': (0.0, 2.0)}, max_evaluations=6)
    assert isinstance(proof, ld.BoundedFitResult)
    assert proof.viable_boxes
    for box in proof.viable_boxes:
        lower, upper = box['x']
        assert 0.0 <= lower <= upper <= 2.0
        candidate = target.fit(bounds=box)
        assert isinstance(candidate, ld.FitResult)
        assert lower <= candidate.named_parameters['x'] <= upper
    assert any(lo <= 1.0 <= hi for lo, hi in (box['x'] for box in proof.viable_boxes))
    ld.ganesh.CertifiedConfig(bounds=[(-2.0, 2.0)], taylor_bounds=True, initial=[1.0], max_evaluations=20)
    with pytest.raises(ld.ganesh.GaneshConfigError):
        ld.ganesh.CertifiedConfig(bounds=[(2.0, -2.0)])


@pytest.mark.parametrize('parallel', [False, True])
def test_restarts_respect_call_bounds(parallel):
    target = gaussian_target(bounds=(-2.0, 2.0), observed=1.0)
    fits = target.fit_restarts(3, bounds={'x': (-0.5, 0.25)}, parallel=parallel, seed=3)
    assert [fit.named_parameters['x'] for fit in fits] == pytest.approx([0.25] * 3)


def test_projected_gradient_reaches_box_boundary():
    result = gaussian_target(bounds=(0.0, 1.0)).fit(config=ld.ganesh.ProjectedGradientConfig(step_size=0.5))
    assert isinstance(result, ld.FitResult)
    assert result.converged, result.terminal_message
    assert result.values == pytest.approx([1.0])


@pytest.mark.parametrize(
    ('config', 'kwargs'),
    [
        (ld.ganesh.HMCConfig, {'leapfrog_steps': 0}),
        (ld.ganesh.ProjectedGradientConfig, {'gradient_tolerance': 0.0}),
        (ld.ganesh.LevenbergMarquardtConfig, {'initial_damping': 0.0}),
        (ld.ganesh.LevenbergMarquardtConfig, {'cost_tolerance': float('nan')}),
    ],
)
def test_ganesh_configs_validate_options_at_construction(config, kwargs):
    with pytest.raises(ld.ganesh.GaneshConfigError):
        config(**kwargs)


def test_dense_least_squares_uses_signed_residuals_and_their_jacobian():
    slope = ld.parameter('slope', initial=0.0)
    offset = ld.parameter('offset', initial=0.0)
    model = ld.Model(slope * ld.scalar('center') + offset)
    data = ld.Dataset.from_arrays(
        p4s={}, scalars={'center': [0.0, 1.0, 2.0], 'observed': [1.0, 3.0, 5.0], 'error': [1.0, 2.0, 1.0]}
    )
    target = ld.Likelihood(
        [
            ld.GaussianNLL(model, data=data, observed='observed', sigma='error'),
            ld.GaussianPrior('slope', mean=2.0, sigma=1.0),
        ]
    )
    result = target.fit(
        config=ld.ganesh.LevenbergMarquardtConfig(
            observation_weights=[1.0, 0.5, 1.0, 1.0], huber_delta=1.0, initial_damping=0.01, step_tolerance=1e-9
        ),
        terminators=[ld.ganesh.MaxSteps(100)],
    )
    assert isinstance(result, ld.LeastSquaresResult)
    assert result.converged, result.stop_reason
    assert result.parameters == pytest.approx({'slope': 2.0, 'offset': 1.0})
    assert result.residuals == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-8)
    assert result.jacobian_rank == 2


@pytest.mark.parametrize('config', [ld.ganesh.CMAESConfig, ld.ganesh.DifferentialEvolutionConfig])
def test_batched_optimizer_dispatch(config):
    result = gaussian_target(bounds=(-3.0, 3.0)).fit(
        config=config(), parallel=True, terminators=[ld.ganesh.MaxSteps(5)], seed=19
    )
    assert isinstance(result, ld.FitResult)
    assert np.isfinite(result.objective)
    assert result.parameter_names == ['x']


def test_hmc_sampling_and_parallel_restarts():
    target = gaussian_target()
    hmc = target.sample(config=ld.ganesh.HMCConfig(sampling_plan=ld.ganesh.SamplingPlan(3, 10, stride=2)), seed=7)
    assert len(hmc.retained_steps) == 5
    assert np.isfinite(hmc.chain).all()
    serial = target.fit_restarts(3, seed=9)
    parallel = target.fit_restarts(3, parallel=True, seed=9)
    for first, second in zip(serial, parallel, strict=True):
        np.testing.assert_allclose(first.values, second.values)


def test_hmc_targets_the_minus_two_log_likelihood_convention():
    target = gaussian_target()
    chain = target.sample(
        config=ld.ganesh.HMCConfig(step_size=0.19, leapfrog_steps=8, sampling_plan=ld.ganesh.SamplingPlan(100, 1500)),
        seed=17,
    )
    draws = chain.chain[0, :, 0]
    assert np.mean(draws) == pytest.approx(2.0, abs=0.1)
    assert np.var(draws) == pytest.approx(1.0, abs=0.15)


def test_parallel_ensemble_respects_sampling_plan():
    target = gaussian_target()
    initial = ld.ganesh.AIESInit([[-1.0], [0.0], [1.0], [2.0]])
    config = ld.ganesh.AIESConfig(sampling_plan=ld.ganesh.SamplingPlan(2, 6, stride=2))
    chain = target.sample(initial, config=config, parallel=True, seed=11)
    assert chain.warmup_sweeps == 2
    assert chain.draw_sweeps == 6
    assert chain.retained_steps == [3, 5, 7]


def test_solver_dispatch_rejects_incompatible_arguments():
    target = gaussian_target(bounds=(-3.0, 3.0))
    walkers = ld.ganesh.AIESInit([[-1.0], [0.0], [1.0], [2.0]])
    with pytest.raises(TypeError, match='parallel fit requires'):
        target.fit(config=ld.ganesh.LBFGSBConfig(), parallel=True)
    with pytest.raises(TypeError, match='batch_fraction requires AdamConfig'):
        target.fit(config=ld.ganesh.LBFGSBConfig(), batch_fraction=0.5)
    with pytest.raises(TypeError, match='certified fitting does not accept parallel'):
        target.fit(config=ld.BoundedFitConfig(), parallel=True)
    with pytest.raises(TypeError, match='does not support parallel fitting'):
        target.fit(config=ld.ganesh.LevenbergMarquardtConfig(), parallel=True)
    with pytest.raises(TypeError, match='AIESConfig is required'):
        target.sample(walkers, config=ld.ganesh.HMCConfig(sampling_plan=ld.ganesh.SamplingPlan(0, 8)))
    with pytest.raises(TypeError, match='parallel sampling requires'):
        target.sample([0.5], config=ld.ganesh.HMCConfig(sampling_plan=ld.ganesh.SamplingPlan(0, 8)), parallel=True)


@pytest.mark.parametrize('term', [ld.NLL, ld.ExtendedNLL])
def test_least_squares_rejects_mixed_likelihoods_with_eventwise_log_terms(term):
    model = ld.Model(ld.parameter('rate', initial=2.0, bounds=(0.25, 5.0)))
    data = ld.Dataset.from_arrays(p4s={}, scalars={'observed': [1.0], 'error': [1.0]})
    target = ld.Likelihood(
        [
            ld.GaussianNLL(model, data=data, observed='observed', sigma='error'),
            term(model, data=data, accepted_mc=data, name='eventwise'),
        ]
    )
    assert target.fit().converged
    with pytest.raises(ld.LadduError, match='`eventwise` does not support least-squares residuals'):
        target.fit(config=ld.ganesh.LevenbergMarquardtConfig())


def test_least_squares_fit_uses_the_evaluation_budget():
    result = gaussian_target(observed=5.0, square=True).fit(
        config=ld.ganesh.LevenbergMarquardtConfig(), max_evaluations=2
    )
    assert result.stop_reason == 'evaluation_limit'


def test_local_fit_exposes_the_evaluation_budget_stop():
    result = gaussian_target(observed=5.0, square=True).fit(max_evaluations=2)
    assert isinstance(result, ld.FitResult)
    assert result.stop_reason == 'evaluation_limit'
    assert np.isfinite(result.objective)
