"""Symbolic linear algebra through model compilation and evaluation."""

import laddu as ld
import numpy as np
import pytest


def assert_expression(expression: ld.Expr, expected: object) -> None:
    array = np.asarray(expected)
    np.testing.assert_equal(expression.shape, array.shape)
    if array.ndim == 0:
        actual = [ld.Model(expression).evaluate()]
    else:
        actual = [
            ld.Model(expression[index[0] if array.ndim == 1 else index]).evaluate() for index in np.ndindex(array.shape)
        ]
    np.testing.assert_allclose(actual, array.ravel(), rtol=1e-12, atol=1e-12)


def test_rearrange_and_index_matrix() -> None:
    entries = np.array([[1 + 2j, 2 - 3j, 3], [4, 5j, 6]])
    matrix = ld.matrix(entries.tolist())
    assert_expression(matrix.T, entries.T)
    assert_expression(matrix.transpose(), entries.T)
    assert_expression(matrix.H, entries.conj().T)
    assert_expression(matrix.dagger(), entries.conj().T)
    assert_expression(matrix[-1, -2], entries[-1, -2])
    assert_expression(matrix[0, :], entries[0, :])
    assert_expression(matrix[:, -1], entries[:, -1])
    assert_expression(matrix.row(-1), entries[-1, :])
    assert_expression(matrix.col(0), entries[:, 0])
    assert_expression(matrix.diagonal(), entries.diagonal())
    assert_expression(matrix.trace(), entries.trace())
    assert_expression(matrix.flatten(), entries.ravel())
    assert_expression(matrix.reshape((3, 2)), entries.reshape(3, 2))
    assert_expression(matrix.reshape(6).reshape((2, 3)), entries)
    assert_expression(ld.vector([2j]).reshape(()), 2j)
    assert_expression(matrix.triu(), np.triu(entries))
    assert_expression(matrix.tril(), np.tril(entries))


def test_vector_products_and_norms() -> None:
    values = np.array([1 - 2j, 3, -2j])
    others = np.array([1j, 2, 3 + 1j])
    v = ld.vector(values.tolist())
    w = ld.vector(others.tolist())
    assert_expression(v.T, values)
    assert_expression(v.H, values.conj())
    assert_expression(v[-1], values[-1])
    assert_expression(v[0].real, values[0].real)
    assert_expression(v[0].imag, values[0].imag)
    assert_expression(v.outer(w), np.outer(values, others))
    assert_expression(v.vdot(w), np.vdot(values, others))
    assert_expression(v @ w, np.dot(values, others))
    assert_expression(v.cross(w), np.cross(values, others))
    assert_expression(v.norm_sqr(), np.linalg.norm(values) ** 2)
    assert_expression(v.norm(), np.linalg.norm(values))
    assert_expression(v.normalize(), values / np.linalg.norm(values))
    assert_expression(v.projector(), np.outer(values, values.conj()))
    assert_expression(v.kron(w), np.kron(values, others))


def test_matrix_products_and_powers() -> None:
    left = np.array([[2, 1 - 2j], [3j, 4]])
    right = np.array([[1j, 3], [-1, 2]])
    values = np.array([1j, 2 - 1j])
    a = ld.matrix(left.tolist())
    b = ld.matrix(right.tolist())
    v = ld.vector(values.tolist())
    assert_expression(a @ b, left @ right)
    assert_expression(a @ v, left @ values)
    assert_expression(a.quadratic_form(v), np.vdot(values, left @ values))
    assert_expression(a.hermitian_part(), (left + left.conj().T) / 2)
    assert_expression(a.norm(), np.linalg.norm(left))
    assert_expression(a.normalize(), left / np.linalg.norm(left))
    assert_expression(a.commutator(b), left @ right - right @ left)
    assert_expression(a.anticommutator(b), left @ right + right @ left)
    assert_expression(a.kron(b), np.kron(left, right))
    assert_expression(a.kron(v), np.kron(left, values))
    for power in (-2, -1, 0, 1, 3, 4):
        assert_expression(a.matrix_power(power), np.linalg.matrix_power(left, power))


def test_partial_trace_keeps_subsystem_order() -> None:
    left = np.array([[1, 2j], [3, 4]])
    right = np.array([[2, 3, 1], [0, 4j, 0], [3, 4, 5]])
    a = ld.matrix(left.tolist())
    b = ld.matrix(right.tolist())
    product = a.kron(b)
    assert_expression(product.partial_trace((2, 3), 1), left * right.trace())
    assert_expression(product.partial_trace((2, 3), [0]), right * left.trace())
    assert_expression(product.partial_trace((2, 3), [1, 0]), [[left.trace() * right.trace()]])
    assert_expression(product.partial_trace((2, 3), []), np.kron(left, right))

    # Trace out the middle factor from a non-separable matrix.
    entries = np.arange(144).reshape(12, 12)
    mixed = ld.matrix(entries.tolist())
    expected = np.trace(entries.reshape(2, 3, 2, 2, 3, 2), axis1=1, axis2=4)
    assert_expression(mixed.partial_trace((2, 3, 2), 1), expected.reshape(4, 4))


def test_symbolic_constructors() -> None:
    v = ld.vector([1j, 2])
    w = ld.vector([3, 4j])
    eye = ld.eye(2)
    zero = ld.zeros((2, 2))
    assert_expression(eye, np.eye(2))
    assert_expression(ld.zeros(3), np.zeros(3))
    assert_expression(ld.ones((2, 3)), np.ones((2, 3)))
    assert_expression(ld.ones(()), 1)
    assert_expression(ld.diag(v), np.diag([1j, 2]))
    assert_expression(ld.stack([1j, 2]), [1j, 2])
    assert_expression(ld.stack([v, w]), [[1j, 2], [3, 4j]])
    assert_expression(ld.stack([v, w], axis=-1), [[1j, 3], [2, 4j]])
    assert_expression(ld.concatenate([v, w]), [1j, 2, 3, 4j])
    assert_expression(ld.concatenate([eye, zero]), np.concatenate([np.eye(2), np.zeros((2, 2))]))
    assert_expression(
        ld.concatenate([eye, ld.ones((2, 1))], axis=1),
        [[1, 0, 1], [0, 1, 1]],
    )
    assert_expression(
        ld.block([[eye, zero], [zero, eye]]),
        np.eye(4),
    )
    assert_expression(ld.block([[1, v], [w, 2]]), [[1, 1j, 2], [3, 4j, 2]])


def test_linear_algebra_preserves_gradients_and_serialization() -> None:
    x = ld.parameter('x', initial=2)
    matrix = ld.diag(ld.stack([x, 3]))
    v = ld.stack([x + 1j, 2])
    expr = matrix.H.quadratic_form(v)
    reconstructed = ld.Expr.from_json(expr.to_json())
    value, gradient = ld.Model(reconstructed).value_and_gradient()
    np.testing.assert_allclose(value, 22)
    np.testing.assert_allclose(gradient, [13])

    value, gradient = ld.Model(matrix.matrix_power(-2)[0, 0]).value_and_gradient()
    np.testing.assert_allclose(value, 0.25)
    np.testing.assert_allclose(gradient, [-0.25])


def test_replace_expression_items() -> None:
    original = ld.zeros((2, 3)).tagged('matrix')
    changed = original.set((-1, 1), ld.Expr(4))
    changed = changed.set((0, slice(None)), ld.vector([1, 2, 3]))
    changed = changed.set((slice(None), -1), [5j, 6])
    assert_expression(original, np.zeros((2, 3)))
    assert_expression(changed, [[1, 2, 5j], [0, 4, 6]])
    assert_expression(changed.project(['other']), np.zeros((2, 3)))

    vector = ld.vector([1, 2, 3])
    assert_expression(vector.set(-2, 4), [1, 4, 3])
    assert_expression(vector, [1, 2, 3])


def test_set_preserves_earlier_expressions_and_gradients() -> None:
    x = ld.parameter('x', initial=3)
    original = (ld.eye(2) @ ld.matrix([[1, 2, 3], [4, 5, 6]])) * 2
    earlier = original.set((0, 1), 4j).set((-1, ...), ld.vector([7, 8, 9]))
    result = earlier.set((..., -1), [x, 1]).set((1, 0), earlier[0, 1])

    assert_expression(original, [[2, 4, 6], [8, 10, 12]])
    assert_expression(earlier, [[2, 4j, 6], [7, 8, 9]])
    assert_expression(result, [[2, 4j, 3], [4j, 8, 1]])
    assert_expression(result[-1, ...], [4j, 8, 1])
    assert_expression(result[..., -1], [3, 1])
    value, gradient = ld.Model(result[0, 2]).value_and_gradient()
    np.testing.assert_allclose(value, 3)
    np.testing.assert_allclose(gradient, [1])


def test_set_rejects_invalid_indices_and_shapes() -> None:
    matrix = ld.eye(2)
    with pytest.raises(IndexError):
        matrix.set((2, ...), [1, 2])
    with pytest.raises(ValueError, match='slice step cannot be zero'):
        matrix.set(np.s_[:, ::0], 1)
    with pytest.raises(ld.LadduError, match=r'vector\[2\]'):
        matrix.set((0, ...), ld.ones(3))
    with pytest.raises(ld.LadduError, match='expected scalar'):
        matrix.set((0, 0), ld.ones(2))
    assert_expression(matrix, np.eye(2))


def test_numpy_style_matrix_indexing() -> None:
    expected = np.arange(20).reshape(4, 5)
    matrix = ld.matrix(expected.tolist())
    for index in (1, np.s_[1:3], np.s_[::-2, 1::2], np.s_[1, -2::-2], np.s_[:3:2, -1]):
        assert_expression(matrix[index], expected[index])
    assert_expression(matrix[1, -1, ...], expected[1, -1, ...])
    assert_expression(matrix[..., 1:2], expected[..., 1:2])
    assert_expression(matrix[2:1, :], expected[2:1, :])
    empty = matrix[:, :0]
    assert_expression(empty.H, expected[:, :0].T)
    np.testing.assert_equal(ld.Expr.from_json((empty + 1).to_json()).shape, (4, 0))


def test_numpy_style_vector_indexing_and_set() -> None:
    expected = np.arange(5)
    vector = ld.vector(expected.tolist())
    for index in (np.s_[1:3], np.s_[::-2], np.s_[10:], (slice(2, -1),), ...):
        assert_expression(vector[index], expected[index])
    changed = vector.set(np.s_[::-2], [6, 7, 8])
    expected[::-2] = [6, 7, 8]
    assert_expression(changed, expected)
    changed = changed.set(np.s_[1:3], 9)
    expected[1:3] = 9
    assert_expression(changed.set(np.s_[7:], 100), expected)


def test_numpy_style_matrix_set() -> None:
    original = np.arange(20).reshape(4, 5)
    expected = original.copy()
    matrix = ld.matrix(original.tolist())
    index = np.s_[::-2, 1::2]
    values = [[10, 11], [12, 13]]
    changed = matrix.set(index, values)
    expected[index] = values
    assert_expression(changed, expected)
    changed = changed.set(np.s_[1:3, :2], changed[np.s_[:2, :2]])
    expected[1:3, :2] = expected[:2, :2].copy()
    changed = changed.set(np.s_[:2, 2:4], np.full((2, 2), 20))
    expected[:2, 2:4] = 20
    changed = changed.set(np.s_[::2, -1], 25)
    expected[::2, -1] = 25
    assert_expression(changed, expected)
    assert_expression(matrix, original)

    with pytest.raises(ld.LadduError, match='expected matrix'):
        matrix.set(np.s_[::2, 1::2], ld.ones((2, 1)))
    with pytest.raises(ld.LadduError, match='expected matrix'):
        matrix.set(np.s_[:0, :], np.empty((0, 2)))
    with pytest.raises(ValueError, match='must have rank 1'):
        matrix.set(np.s_[:, 0], np.empty((4, 1)))
    with pytest.raises(IndexError, match='only one ellipsis'):
        matrix.set((..., ...), 0)


def test_invalid_indices_and_shapes() -> None:
    a = ld.ones((2, 3))
    v = ld.ones(2)
    with pytest.raises(IndexError):
        _ = a[2, :]
    with pytest.raises(IndexError, match='too many indices'):
        _ = a[:, 1:, 0]
    with pytest.raises(IndexError):
        _ = v[-3]
    with pytest.raises(ld.LadduError, match='cannot reshape'):
        a.reshape((2, 2))
    with pytest.raises(ld.LadduError, match='square matrix'):
        a.matrix_power(0)
    with pytest.raises(ld.LadduError, match='length 3'):
        v.cross(v)
    with pytest.raises(ld.LadduError, match='same shape'):
        ld.stack([v, ld.ones(3)])
    with pytest.raises(ld.LadduError, match='join axis'):
        ld.concatenate([ld.eye(2), a])
    with pytest.raises(ld.LadduError, match='multiply to 4'):
        ld.eye(4).partial_trace((2, 3), 1)
    with pytest.raises(ld.LadduError, match='repeated'):
        ld.eye(4).partial_trace((2, 2), [1, 1])
    with pytest.raises(ld.LadduError, match='out of bounds'):
        ld.eye(4).partial_trace((2, 2), 2)
