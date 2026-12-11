# ruff: noqa: S101
import laddu as ld
import numpy as np
import pytest


@pytest.mark.parametrize('names', [('rate',), ('left', 'right')])
def test_extended_fit_curvature(names: tuple[str, ...]) -> None:
    parameters = [ld.parameter(name, initial=1.0, bounds=(0.1, None)) for name in names]
    rate = parameters[0] if len(parameters) == 1 else parameters[0] + parameters[1]
    data = ld.Dataset.from_arrays(p4s={}, scalars={'one': [1.0] * 4}, weights=[1.0] * 4)
    accepted = ld.Dataset.from_arrays(p4s={}, scalars={'one': [1.0]}, weights=[1.0])
    term = ld.ExtendedNLL(ld.Model(rate * ld.scalar('one')), data=data, accepted_mc=accepted)
    fit = ld.Likelihood([term]).fit(terminators=[ld.ganesh.MaxSteps(100)])
    assert isinstance(fit, ld.FitResult)
    raw = fit.raw

    assert fit.converged, fit.terminal_message
    assert fit.parameter_names == list(names)
    np.testing.assert_allclose(raw.x, fit.values, rtol=0, atol=1e-12)
    assert fit.values.sum() == pytest.approx(4.0, abs=1e-5)
    assert fit.objective == pytest.approx(2 * (4 - 4 * np.log(4)))
    assert raw.uncertainty_rank == 1
    assert raw.uncertainty_eigenvalue_tolerance is not None
    assert raw.uncertainty_eigenvalue_tolerance > 0
    if len(names) == 1:
        assert raw.covariance is not None
        assert fit.covariance is not None
        assert fit.standard_errors is not None
        np.testing.assert_allclose(raw.covariance, [[2.0]], atol=1e-4)
        np.testing.assert_allclose(fit.covariance, [[4.0]], atol=1e-4)
        np.testing.assert_allclose(fit.standard_errors, [2.0], atol=1e-5)
        assert raw.unresolved_directions is None
        assert raw.uncertainty_failure is None
    else:
        assert fit.covariance is None
        assert fit.standard_errors is None
        assert raw.covariance is None
        assert raw.unresolved_directions is not None
        assert raw.unresolved_directions.shape == (1, 2)
        direction = raw.unresolved_directions[0]
        assert direction.sum() == pytest.approx(0.0, abs=1e-8)
        assert np.linalg.norm(direction) == pytest.approx(1.0)
        assert raw.uncertainty_failure == 'rank-deficient final Hessian'
