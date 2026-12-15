"""Boolean selections on amplitude terms, including factored products."""

# ruff: noqa: S101, PLR2004
from __future__ import annotations

from typing import Any

import laddu as ld
import numpy as np
import pytest

D0, D2, F, G = (ld.Tag(name) for name in ('D0', 'D2', 'F', 'G'))


def test_tag_values_and_operators() -> None:
    assert ld.Tag('D0') == D0
    assert F.name == 'F'
    assert {D0: 'wave'}[ld.Tag.from_json(D0.to_json())] == 'wave'
    q = (D0 & F) | (D2 & ~G)
    restored = ld.TagSelection.from_json(q.to_json())
    assert {q: 'diagonal'}[restored] == 'diagonal'
    assert restored.names == ['D0', 'D2', 'F', 'G']
    assert F & D0 == D0 & F
    assert D0 | (F & G) == (G & F) | D0
    assert repr(q).count('Tag(') == 4
    with pytest.raises(ValueError, match='nonempty'):
        ld.Tag('   ')
    for item in (F, q):
        with pytest.raises(TypeError, match='combine tags'):
            bool(item)
    invalid: Any = q
    with pytest.raises(TypeError):
        ld.Expr(1).tagged(invalid)


def test_inherited_tags_and_background() -> None:
    r = ld.Tag('resonant')
    resonant = (ld.Expr(2j).tagged(F) + ld.Expr(3).tagged(G)).tagged(r)
    amplitude = (ld.Expr(4) * (resonant + 5)).tagged(D2)
    model = ld.Model(amplitude.norm_sqr())
    for query, value in (
        (D2, 4 * (8 + 2j)),
        (D2 & F, 8j),
        (D2 & ~F, 32),
        (D2 & r & ~F, 12),
        (~r, 20),
        (D2 & ~D2, 0),
        (F & G, 0),
        (F | ~F, 4 * (8 + 2j)),
    ):
        np.testing.assert_allclose(ld.Model(amplitude.project(query)).evaluate(), value)
        np.testing.assert_allclose(model.projection(query).evaluate(), abs(value) ** 2)
    background = ld.Model(ld.Expr(2).tagged(F) + 7)
    assert background.projection(tags=['F']).evaluate() == 2
    assert ld.Model((ld.Expr(2).tagged(F) + 7).project(tags=F)).evaluate() == 2
    assert background.projection(~F).evaluate() == 7
    assert background.projection([]).evaluate() == 0
    for bad in (['missing'], ~ld.Tag('missing'), F | ld.Tag('missing')):
        with pytest.raises(ld.LadduError, match=r'unknown projection tag.*missing'):
            model.projection(bad)


def test_all_subsets_agree_before_and_after_distribution() -> None:
    y0, y2 = ld.scalar('y0'), ld.scalar('y2')
    f, g = ld.Expr(2 + 1j).tagged(F), ld.Expr(-3j).tagged(G)
    shared = f + g
    factored = (y0.tagged(D0) + y2.tagged(D2)) * shared
    nested = (y0 * shared).tagged(D0) + (y2 * shared).tagged(D2)
    expanded = (y0 * f).tagged(D0) + (y0 * g).tagged(D0) + (y2 * f).tagged(D2) + (y2 * g).tagged(D2)
    a = np.array([1.0, 0.5, -1.0])
    b = np.array([0.25, -0.5, 3.0])
    data = ld.Dataset.from_arrays(p4s={}, scalars={'y0': a, 'y2': b})
    labels = (D0 & F, D0 & G, D2 & F, D2 & G)
    amplitudes = (a * (2 + 1j), a * -3j, b * (2 + 1j), b * -3j)
    for amplitude in (factored, nested, expanded):
        model = ld.Model(amplitude.norm_sqr())
        for mask in range(16):
            query = F & ~F
            expected = np.zeros_like(a, dtype=complex)
            for i, label in enumerate(labels):
                if mask & (1 << i):
                    query = query | label
                    expected += amplitudes[i]
            np.testing.assert_allclose(model.projection(query).evaluate(data), np.abs(expected) ** 2)
        for query in (D2 | F, [D2.name, F.name], D2 | F | (D2 & F)):
            # D2 & F is selected twice but must contribute exactly once.
            expected = amplitudes[0] + amplitudes[2] + amplitudes[3]
            np.testing.assert_allclose(model.projection(query).evaluate(data), np.abs(expected) ** 2)


def test_chaining_and_round_trips_keep_the_original_tag_vocabulary() -> None:
    f = ld.parameter('mass', initial=2).tagged(F)
    g = ld.parameter('width', initial=3).tagged(G)
    shared = f + g
    model = ld.Model(((2 * shared).tagged(D0) + (3 * shared).tagged(D2)).norm_sqr())
    projected = ld.Model.from_json(model.projection(D2).to_json())
    assert projected.projection(D0).evaluate() == 0
    assert projected.projection(F).parameter_names == ['mass']
    assert projected.projection(F).evaluate() == model.projection(D2 & F).evaluate() == 36
    assert projected.projection(~F).evaluate() == 81
    assert ld.Model(ld.Expr.from_json(shared.project(F).to_json()).project(G)).evaluate() == 0
    with pytest.raises(ld.LadduError, match='missing'):
        projected.projection(ld.Tag('missing'))


def test_same_node_multiple_tags_shared_occurrences_and_coherence() -> None:
    x = ld.Expr(3j).tagged(F).tagged(F).tagged(D2)
    assert ld.Model(x + x).projection(D2 & F).evaluate() == 6j
    a, b = ld.Expr(2).tagged(F), ld.Expr(-2).tagged(G)
    coherent = ld.Model((a + b).norm_sqr())
    assert coherent.projection(F | G).evaluate() == 0
    assert coherent.projection(F).evaluate() == 4
    independent = ld.Model(3 * (a.norm_sqr() + b.norm_sqr()))
    assert independent.projection(F | G).evaluate() == 24
    assert independent.projection(F).evaluate() == 12


def test_weighted_coherent_intensities_preserve_interference_in_either_order() -> None:
    amplitude = ld.Expr(1).tagged(F) + ld.Expr(2).tagged(G)
    intensity = amplitude.norm_sqr()
    weights = ld.Expr(3).tagged(D0) + ld.Expr(4).tagged(D2)
    for expr in (weights * intensity, intensity * weights):
        # The D0 weight applies to both amplitudes. D2 applies to F alone.
        assert ld.Model(expr).projection(D0 | F).evaluate() == 3 * 9 + 4
    product = intensity * weights.norm_sqr()
    assert ld.Model(product).projection(D0 & F).evaluate() == 9
    with pytest.raises(ld.LadduError, match='two coherent intensities'):
        product.project(D0 | F)


def test_linear_operations_and_non_linear_boundaries() -> None:
    a, b = ld.Expr(2 + 3j).tagged(F), ld.Expr(1j).tagged(G)
    z = (a - b).conj()
    assert ld.Model(z.real + z.imag).projection(F).evaluate() == -1
    assert ld.Model(z / 2).projection(G).evaluate() == 0.5j
    for expr in ((a + b).exp(), (a + b).csqrt(), (a + b).clog(), (a + b) ** 2):
        with pytest.raises(ld.LadduError, match='cannot separate'):
            expr.project(F)
        assert ld.Model(expr.tagged(D0)).projection(D0).evaluate() == ld.Model(expr).evaluate()
    with pytest.raises(ld.LadduError, match='denominator'):
        ld.Model(1 / (a + b)).projection(F)
    assert ld.Model((1 / ld.Expr(2)).tagged(F)).projection(F).evaluate() == 0.5


def test_tensor_products_and_linear_solve() -> None:
    a = ld.matrix([[1, 0], [0, 2]]).tagged(D0)
    b = ld.matrix([[3, 0], [0, 4]]).tagged(D2)
    x = ld.vector([1, 2]).tagged(F)
    y = ld.vector([3, 4]).tagged(G)
    diagonal = (D0 & F) | (D2 & G)
    v = ((a + b) @ (x + y)).project(diagonal)
    np.testing.assert_allclose([ld.Model(v[i]).evaluate() for i in range(2)], [10, 20])
    scalar = ld.Expr(3).tagged(D2)
    assert ld.Model((x * scalar)[0]).projection(D2 & F).evaluate() == 3
    assert ld.Model((a * scalar)[0, 0]).projection(D2 & D0).evaluate() == 3
    matrix = ld.matrix([[2, 0], [0, 4]])
    result = ld.solve(matrix, x + y).project(G)
    np.testing.assert_allclose([ld.Model(result[i]).evaluate() for i in range(2)], [1.5, 1])
    with pytest.raises(ld.LadduError, match='solve matrix'):
        ld.solve(a + b, x).project(D0)
    assert (x + y).project(F & G).shape == (2,)
