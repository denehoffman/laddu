# ruff: noqa: S101
"""The public objective is -2 log L; statistical inference keeps its scale."""

from pathlib import Path

import laddu as ld
import numpy as np
import pytest


def target(kind, *, penalties=False):
    a = ld.parameter('a', initial=0.7)
    model = ld.Model((ld.scalar('x') + a).norm_sqr())
    data = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.3, 1.1]}, weights=[1.0, 2.0])
    accepted = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.5, 1.7]}, weights=[1.5, 0.8])
    terms = [getattr(ld, kind)(model, data=data, accepted_mc=accepted, name='signal')]
    if penalties:
        terms.extend([ld.RidgePenalty(['a'], lambda_=2.0), ld.LassoPenalty(['a'], lambda_=3.0)])
    return ld.Likelihood(terms)


@pytest.mark.parametrize('kind', ['NLL', 'ExtendedNLL'])
@pytest.mark.parametrize('penalties', [False, True])
def test_values_and_gradients_use_minus_two_log_likelihood(kind, penalties):
    likelihood = target(kind, penalties=penalties)
    normalization = 1.5 * 1.2**2 + 0.8 * 2.4**2
    normalization_gradient = 2.0 * (1.5 * 1.2 + 0.8 * 2.4)
    log_sum = 2.0 * np.log(1.8**2)
    log_gradient = 2.0 * (1.0 + 2.0 / 1.8)
    if kind == 'NLL':
        expected = 2.0 * (3.0 * np.log(normalization) - log_sum)
        expected_gradient = 2.0 * (3.0 * normalization_gradient / normalization - log_gradient)
    else:
        expected = 2.0 * (normalization - log_sum)
        expected_gradient = 2.0 * (normalization_gradient - log_gradient)
    if penalties:
        expected += 2.0 * (2.0 * 0.7**2 + 3.0 * 0.7)
        expected_gradient += 2.0 * (4.0 * 0.7 + 3.0)
    value, gradient = likelihood.value_and_gradient([0.7])
    assert value == pytest.approx(expected)
    assert likelihood.value([0.7]) == pytest.approx(expected)
    assert likelihood.nll([0.7]) == pytest.approx(expected)
    np.testing.assert_allclose(gradient, [expected_gradient])
    stochastic = likelihood.fit(
        initial=[0.7],
        batch_fraction=1.0,
        default_callbacks=False,
        terminators=[ld.ganesh.MaxSteps(1)],
    )
    assert isinstance(stochastic, ld.FitResult)
    assert stochastic.objective == pytest.approx(likelihood.value(stochastic.values))


def poisson_rate_target(
    *constraints: ld.GaussianPrior | ld.GaussianLikelihoodTerm | ld.GaussianNLL,
) -> ld.Likelihood:
    data = ld.Dataset.from_arrays(p4s={}, scalars={}, weights=[1.0] * 25)
    accepted = ld.Dataset.from_arrays(p4s={}, scalars={}, weights=[1.0])
    model = ld.Model(ld.parameter('rate', initial=20.0, bounds=(0.0, None)))
    return ld.Likelihood([ld.ExtendedNLL(model, data=data, accepted_mc=accepted, name='rate'), *constraints])


def fit_local(likelihood: ld.Likelihood) -> ld.FitResult:
    result = likelihood.fit()
    assert isinstance(result, ld.FitResult)
    return result


def test_gaussian_prior_and_auxiliary_measurement_have_distinct_information_criteria():
    mean, sigma = 15.0, 2.0
    bare = poisson_rate_target()
    prior_term = ld.GaussianPrior('rate', mean=mean, sigma=sigma)
    auxiliary_term = ld.GaussianLikelihoodTerm('rate', observed=mean, sigma=sigma)
    prior = poisson_rate_target(prior_term)
    auxiliary = poisson_rate_target(auxiliary_term)
    mixed = poisson_rate_target(prior_term, auxiliary_term)

    point = [20.0]
    event_value, event_gradient = bare.value_and_gradient(point)
    pull = (point[0] - mean) / sigma
    gaussian = pull**2
    for target in [prior, auxiliary]:
        value, gradient = target.value_and_gradient(point)
        assert value == pytest.approx(event_value + gaussian)
        assert target.value(point) == pytest.approx(value)
        np.testing.assert_allclose(gradient, [event_gradient[0] + 2 * pull / sigma])
        assert target.bootstrap(seed=41).value(point) == pytest.approx(bare.bootstrap(seed=41).value(point) + gaussian)

    assert mixed.value(point) == pytest.approx(event_value + 2 * gaussian)

    prior_fit = fit_local(prior)
    auxiliary_fit = fit_local(auxiliary)
    assert prior_fit.converged
    assert auxiliary_fit.converged
    np.testing.assert_allclose(prior_fit.values, auxiliary_fit.values)
    assert prior_fit.objective == pytest.approx(auxiliary_fit.objective)

    prior_criteria = prior_fit.information_criteria
    auxiliary_criteria = auxiliary_fit.information_criteria
    bare_criteria = fit_local(bare).information_criteria
    assert prior_criteria is not None
    assert auxiliary_criteria is not None
    assert bare_criteria is not None
    assert prior_criteria.n_free_parameters == auxiliary_criteria.n_free_parameters == 1
    assert prior_criteria.n_observations == bare_criteria.n_observations
    assert auxiliary_criteria.n_observations == prior_criteria.n_observations + 1
    assert prior_criteria.data_objective == pytest.approx(bare.value(prior_fit.values))
    assert auxiliary_criteria.data_objective == pytest.approx(auxiliary_fit.objective)
    assert auxiliary_fit.aic == pytest.approx(auxiliary_fit.objective + 2)
    assert auxiliary_fit.bic == pytest.approx(auxiliary_fit.objective + np.log(auxiliary_criteria.n_observations))

    mixed_fit = fit_local(mixed)
    mixed_criteria = mixed_fit.information_criteria
    assert mixed_criteria is not None
    assert mixed_criteria.data_objective == pytest.approx(auxiliary.value(mixed_fit.values))
    assert mixed_criteria.n_observations == auxiliary_criteria.n_observations

    artifact = auxiliary_fit.artifact()
    prior_with_same_name = poisson_rate_target(
        ld.GaussianPrior('rate', mean=mean, sigma=sigma, name='gaussian_likelihood')
    )
    with pytest.raises(ld.LadduError, match='fingerprint'):
        artifact.bind(prior_with_same_name)
    shifted = poisson_rate_target(ld.GaussianLikelihoodTerm('rate', observed=mean + 1, sigma=sigma))
    np.testing.assert_allclose(artifact.bind(shifted).values, auxiliary_fit.values)


@pytest.mark.parametrize('slope_name', ['slope', 'rate'])
def test_joint_eventwise_and_binned_gaussian_fit(slope_name: str):
    slope = ld.parameter(slope_name, initial=20.0, bounds=(0.0, None))
    offset = ld.parameter('offset', initial=0.0)
    model = ld.Model(slope * ld.scalar('center') + offset)
    centers = np.array([0.0, 1.0, 2.0])
    observed = np.array([2.0, 17.0, 29.0])
    sigma = np.array([0.5, 1.0, 2.0])
    bins = ld.Dataset.from_arrays(p4s={}, scalars={'center': centers, 'height': observed, 'error': sigma})
    term = ld.GaussianNLL(model, data=bins, observed='height', sigma='error')
    event_only = poisson_rate_target()
    joint = poisson_rate_target(term)
    binned_only = ld.Likelihood([term])

    initial = {'rate': 20.0, slope_name: 20.0, 'offset': 0.0}
    pulls = (20.0 * centers - observed) / sigma
    binned_value = float(np.dot(pulls, pulls))
    event_value, event_gradient = event_only.value_and_gradient([20.0])
    value, gradient = joint.value_and_gradient(initial)
    assert value == pytest.approx(event_value + binned_value)
    assert joint.value(initial) == pytest.approx(value)
    expected = {'rate': event_gradient[0], 'offset': float(np.sum(2.0 * pulls / sigma))}
    expected[slope_name] = expected.get(slope_name, 0.0) + float(np.sum(2.0 * pulls * centers / sigma))
    np.testing.assert_allclose(gradient, [expected[name] for name in joint.parameter_names])
    assert joint.bootstrap(seed=41).value(initial) == pytest.approx(
        event_only.bootstrap(seed=41).value([20.0]) + binned_value
    )

    fit = fit_local(joint)
    assert fit.converged
    assert set(fit.parameter_names) == set(initial)
    criteria = fit.information_criteria
    assert criteria is not None
    assert criteria.n_free_parameters == len(initial)
    assert criteria.n_observations == 25 + len(centers)
    expected_objective = event_only.value({'rate': fit.named_parameters['rate']}) + binned_only.value(
        {name: fit.named_parameters[name] for name in [slope_name, 'offset']}
    )
    assert criteria.data_objective == pytest.approx(expected_objective)
    assert fit.aic == pytest.approx(expected_objective + 2 * len(initial))
    assert fit.bic == pytest.approx(expected_objective + len(initial) * np.log(criteria.n_observations))
    np.testing.assert_allclose(fit.artifact().bind(joint).values, fit.values)


@pytest.mark.parametrize(
    ('sigma', 'weight', 'message'), [(0.0, 1.0, 'positive finite sigma'), (1.0, 2.0, 'unit row weight')]
)
def test_gaussian_nll_validates_bin_data(sigma: float, weight: float, message: str):
    bins = ld.Dataset.from_arrays(
        p4s={}, scalars={'center': [1.0], 'observed': [2.0], 'sigma': [sigma]}, weights=[weight]
    )
    with pytest.raises(ld.LadduError, match=message):
        ld.GaussianNLL(ld.Model(ld.scalar('center')), data=bins)


@pytest.mark.parametrize(('center', 'sigma'), [(np.nan, 1.0), (0.0, 0.0), (0.0, -1.0), (0.0, np.inf)])
def test_gaussian_terms_require_finite_centers_and_positive_finite_sigma(center: float, sigma: float):
    with pytest.raises(ld.LadduError, match='finite Gaussian center and positive finite sigma'):
        ld.GaussianPrior('rate', mean=center, sigma=sigma)
    with pytest.raises(ld.LadduError, match='finite Gaussian center and positive finite sigma'):
        ld.GaussianLikelihoodTerm('rate', observed=center, sigma=sigma)


def test_gaussian_term_requires_a_parameter_defined_in_the_likelihood():
    with pytest.raises(ld.LadduError, match='references unknown parameter missing'):
        poisson_rate_target(ld.GaussianLikelihoodTerm('missing', observed=1.0, sigma=0.1))


def test_poisson_rate_fit_keeps_physical_covariance():
    likelihood = poisson_rate_target()
    fit = likelihood.fit(terminators=[ld.ganesh.MaxSteps(100)])
    assert isinstance(fit, ld.FitResult)
    np.testing.assert_allclose(fit.values, [25.0], rtol=1e-4)
    assert fit.objective == pytest.approx(likelihood.value(fit.values))
    # Q(rate) = 2(rate - N log(rate)); Var(rate) = 2 / Q'' = N.
    assert fit.covariance is not None
    assert fit.standard_errors is not None
    np.testing.assert_allclose(fit.covariance, [[25.0]], rtol=1e-3)
    np.testing.assert_allclose(fit.standard_errors, [5.0], rtol=1e-3)
    raw_covariance = fit.raw.covariance
    assert raw_covariance is not None
    np.testing.assert_allclose(fit.covariance, 2.0 * raw_covariance)


@pytest.mark.parametrize('sampler', ['AIES', 'ESS'])
def test_sampling_preserves_the_poisson_rate_posterior(sampler):
    likelihood = poisson_rate_target()
    init = getattr(ld.ganesh, sampler + 'Init')([[18.0], [22.0], [28.0], [32.0]])
    config = getattr(ld.ganesh, sampler + 'Config')(sampling_plan=ld.ganesh.SamplingPlan(warmup=600, draws=3000))
    draws = np.concatenate(
        [likelihood.sample(init, config=config, seed=seed).chain[:, :, 0].ravel() for seed in (1729, 1733)]
    )
    # Flat rate prior: rate | N ~ Gamma(N + 1, 1), with mean and variance 26.
    assert np.mean(draws) == pytest.approx(26.0, abs=0.8)
    assert np.var(draws) == pytest.approx(26.0, abs=4.0)


def test_legacy_fit_artifact_cannot_bind_across_objective_conventions():
    artifact = ld.FitArtifact.load(Path(__file__).parent / 'fixtures' / 'fit_artifact_v1.laddu')
    # This fixture has the former -log L identity and is still readable.
    from test_fit_result import likelihood  # noqa: PLC0415 -- reuse the exact fixture model

    with pytest.raises(ld.LadduError, match='fingerprint'):
        artifact.bind(likelihood())
