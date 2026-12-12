# ruff: noqa: S101
import math

import laddu as ld
import numpy as np
import pytest


def photon_density() -> ld.Expr:
    linear = ld.scalar('linear')
    circular = ld.scalar('circular')
    phi = ld.scalar('phi')
    return (
        (0.5 * ld.matrix([[1 + circular, -linear * ld.cis(-2 * phi)], [-linear * ld.cis(2 * phi), 1 - circular]]))
        .named('photon density')
        .verify(ld.MatrixChecks(psd=True, trace=1))
    )


def test_photon_density_over_full_phase() -> None:
    rho = photon_density()
    a = ld.vector([1, 0.5j])
    norm_squared = 1 + 0.5**2
    for intensity in (rho.quadratic_form(a), a.vdot(rho @ a)):
        model = ld.Model.from_json(ld.Model(intensity).to_json())
        for linear, circular in [((0, 1), 0), ((0.25, 0.75), (-0.5, 0.5))]:
            lo, hi = model.evaluate_bounded(
                event_bounds={'scalars': {'linear': linear, 'circular': circular, 'phi': (0, math.pi)}}, real=True
            )
            assert lo >= 0
            assert hi <= norm_squared
        for helicity, result in [(1, 1), (-1, 0.25)]:
            assert model.evaluate_bounded(
                event_bounds={'scalars': {'linear': 0, 'circular': helicity, 'phi': (0, math.pi)}}, real=True
            ) == (result, result)
        with pytest.raises(ld.MatrixVerificationError) as exc:
            model.evaluate_bounded(event_bounds={'scalars': {'linear': 1, 'circular': 0.5, 'phi': (0, math.pi)}})
        assert (exc.value.property, exc.value.outcome, exc.value.matrix) == ('psd', 'violated', 'photon density')


def test_large_unitary_hermitian_and_trace() -> None:
    t = ld.parameter('theta', bounds=(-8, 8))
    c, s = t.cos(), t.sin()
    u = ld.matrix([[c, -s, 0], [s, c, 0], [0, 0, ld.cis(t)]], verify=ld.MatrixChecks(unitary=True))
    assert ld.Model(u[0, 0]).evaluate_bounded(real=True) == (-1, 1)
    dense = ld.matrix([[1, 0.75, 0.75j], [0.75, 1, 0.75j], [-0.75j, -0.75j, 1]])
    checked = dense.verify(ld.MatrixChecks(pd=True, trace=3))
    assert ld.Model(checked.quadratic_form(ld.vector([1, 1j, 0]))).evaluate_bounded(real=True) == (2, 2)
    b = ld.matrix([[1, 1j, t]])
    gram = (b.H @ b).verify(ld.MatrixChecks(psd=True))
    assert ld.Model(gram.quadratic_form(ld.vector([1, 2, 3]))).evaluate_bounded(real=True)[0] >= 0
    z = ld.matrix([[1j, 1], [0, 2]], verify=ld.MatrixChecks(trace=2 + 1j))
    assert ld.Model(z[0, 1]).evaluate_bounded(real=True) == (1, 1)


@pytest.mark.parametrize(
    ('checks', 'rows', 'prop'),
    [
        (ld.MatrixChecks(trace=1), [[1, 0], [0, 1]], 'trace'),
        (ld.MatrixChecks(hermitian=True), [[1, 1j], [1j, 1]], 'hermitian'),
        (ld.MatrixChecks(unitary=True), [[1, 0], [0, math.nextafter(1.0, 2.0)]], 'unitary'),
        (ld.MatrixChecks(pd=True), [[1, 0], [0, 0]], 'pd'),
    ],
)
def test_proven_violations_survive_scalar_selection(
    checks: ld.MatrixChecks, rows: list[list[complex]], prop: str
) -> None:
    matrix = ld.matrix(rows, verify=checks).named('checked')
    model = ld.Model(matrix[0, 0])
    assert model.evaluate() == 1
    with pytest.raises(ld.MatrixVerificationError) as exc:
        model.evaluate_bounded()
    assert (exc.value.property, exc.value.outcome, exc.value.matrix, exc.value.row) == (
        prop,
        'violated',
        'checked',
        None,
    )


def test_inconclusive_and_dataset_row() -> None:
    x = ld.scalar('x')
    dense = ld.matrix([[1, x], [x, x**2]], verify=ld.MatrixChecks(pd=True))
    with pytest.raises(ld.MatrixVerificationError) as exc:
        ld.Model(dense[0, 0]).evaluate_bounded(event_bounds={'scalars': {'x': (0.6, 0.8)}})
    assert exc.value.outcome == 'inconclusive'
    rho = ld.matrix([[x]], verify=ld.MatrixChecks(psd=True))
    model = ld.Model(rho[0, 0])
    data = ld.Dataset.from_arrays(p4s={}, scalars={'x': np.array([1.0, -1.0])})
    with pytest.raises(ld.MatrixVerificationError) as exc:
        model.evaluate_bounded(data)
    assert (exc.value.property, exc.value.row, exc.value.outcome) == ('psd', 1, 'violated')


def test_matrix_shape_and_edits() -> None:
    with pytest.raises(ld.LadduError, match='square matrix'):
        ld.matrix([[1, 2]], verify=ld.MatrixChecks(psd=True))
    with pytest.raises(ValueError, match='finite'):
        ld.MatrixChecks(trace=math.inf)
    matrix = ld.matrix([[1]], verify=ld.MatrixChecks(psd=True))
    edited = matrix.set((0, 0), -1)
    assert ld.Model(edited[0, 0]).evaluate_bounded(real=True) == (-1, -1)
    with pytest.raises(ld.MatrixVerificationError):
        ld.Model(edited.verify(ld.MatrixChecks(psd=True))[0, 0]).evaluate_bounded()


def test_overrides_and_source_domain() -> None:
    x = ld.parameter('x', bounds=(0, 2))
    a = ld.matrix([[x]], verify=ld.MatrixChecks(psd=True)).named('parameter matrix')
    model = ld.Model(a[0, 0])
    assert model.evaluate_bounded(real=True) == (0, 2)
    with pytest.raises(ld.MatrixVerificationError, match='violated'):
        model.evaluate_bounded(parameters={'x': -1})
    with pytest.raises(ld.MatrixVerificationError, match='inconclusive'):
        model.evaluate_bounded(parameters={'x': (-1, 1)})
    singular = (ld.matrix([[1, 0], [0, x / x]])).verify(ld.MatrixChecks(unitary=True))
    with pytest.raises(ld.IntervalDomainError, match='denominator'):
        ld.Model(singular[0, 0]).evaluate_bounded()
