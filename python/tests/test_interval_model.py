# ruff: noqa: PT027, S101

import math
import unittest
from types import MappingProxyType

import laddu as ld
import numpy as np


class IntervalModelTests(unittest.TestCase):
    def test_evaluate_bounded_is_the_only_entry_point(self) -> None:
        assert hasattr(ld.Model, 'evaluate_bounded')
        assert not hasattr(ld.Model, 'bounds')
        assert not hasattr(ld.Model, 'prepare_bounds')
        assert not hasattr(ld, 'IntervalModel')

    def test_declared_named_ordered_and_fixed_parameters(self) -> None:
        x = ld.parameter('x', bounds=(1.0, 2.0), initial=1.5)
        phi = ld.parameter('phi', bounds=(-2.0, 2.0), periodic=True)
        offset = ld.parameter('offset', fixed=3.0)
        model = ld.Model(ld.complex(x + offset, phi))
        assert model.evaluate_bounded() == ((4.0, 5.0), (-2.0, 2.0))

        assert model.evaluate_bounded(parameters=MappingProxyType({'x': 1.5})) == ((4.5, 4.5), (-2.0, 2.0))
        assert model.evaluate_bounded(parameters=[[1.0, 1.25], 2.0]) == ((4.0, 4.25), (2.0, 2.0))
        assert model.evaluate_bounded(parameters={'x': (-1.0, 3.0)}) == ((2.0, 6.0), (-2.0, 2.0))
        assert model.evaluate_bounded() == ((4.0, 5.0), (-2.0, 2.0))

        for parameters in ({'offset': 4.0}, {'unknown': 0.0}, {'x': (2.0, 1.0)}, {'x': math.inf}):
            with self.subTest(parameters=parameters), self.assertRaises(ld.LadduError):
                model.evaluate_bounded(parameters=parameters)

    def test_omitted_limits_are_unbounded(self) -> None:
        model = ld.Model(ld.parameter('x'))
        assert model.evaluate_bounded(real=True) == (-math.inf, math.inf)
        assert model.evaluate_bounded(parameters={'x': (None, 0.0)}, real=True) == (-math.inf, 0.0)
        assert model.evaluate_bounded(parameters={'x': (-4.0, 1.0)}, real=True) == (-4.0, 1.0)
        one_sided = ld.Model(ld.parameter('x', bounds=(0.0, None)))
        assert one_sided.evaluate_bounded(real=True) == (0.0, math.inf)
        bounded_image = ld.Model(ld.parameter('x').sin())
        assert bounded_image.evaluate_bounded(real=True) == (-1.0, 1.0)
        with self.assertRaisesRegex(ld.IntervalDomainError, 'Div.*denominator'):
            ld.Model(1.0 / ld.parameter('x')).evaluate_bounded()

    def test_edited_and_deserialized_models_use_their_own_parameters(self) -> None:
        model = ld.Model(ld.parameter('x').tagged('term'))
        assert model.evaluate_bounded(parameters={'x': 1.0}, real=True) == (1.0, 1.0)
        edited = model.with_parameters({'x': ld.ParameterUpdate(fixed=3.0)})
        assert edited.evaluate_bounded(real=True) == (3.0, 3.0)
        assert ld.Model.from_json(edited.to_json()).evaluate_bounded(real=True) == (3.0, 3.0)
        assert model.projection(['term']).evaluate_bounded(parameters={'x': 2.0}, real=True) == (2.0, 2.0)
        assert model.evaluate_bounded(real=True) == (-math.inf, math.inf)

    def test_event_boxes_and_fixed_rows(self) -> None:
        x = ld.scalar('x')
        scale = ld.parameter('scale', bounds=(1.0, 2.0), initial=1.5)
        model = ld.Model(ld.complex(scale * x, x - 1.0))
        assert model.evaluate_bounded(event_bounds={'scalars': {'x': (2.0, 3.0)}}) == ((2.0, 6.0), (1.0, 2.0))

        dataset = ld.Dataset.from_arrays(p4s={}, scalars={'x': np.array([3.0, 1.0, 2.0])})
        np.testing.assert_equal(model.evaluate_bounded(dataset, real=True), [[3.0, 6.0], [1.0, 2.0], [2.0, 4.0]])
        np.testing.assert_equal(
            model.evaluate_bounded(dataset, parameters={'scale': 3.0}, real=True), [[9.0, 9.0], [3.0, 3.0], [6.0, 6.0]]
        )
        single = ld.Dataset.from_arrays(p4s={}, scalars={'x': np.array([2.0])})
        np.testing.assert_equal(model.evaluate_bounded(single), [[[2.0, 4.0], [1.0, 1.0]]])
        empty = ld.Dataset.from_arrays(p4s={}, scalars={'x': np.empty(0)})
        assert model.evaluate_bounded(empty).shape == (0, 2, 2)
        assert model.evaluate_bounded(empty, real=True).shape == (0, 2)

        with self.assertRaisesRegex(ld.LadduError, 'either dataset or event_bounds'):
            model.evaluate_bounded(dataset, event_bounds={'scalars': {'x': 1.0}})
        with self.assertRaisesRegex(ld.LadduError, 'missing event input'):
            model.evaluate_bounded(ld.Dataset.from_arrays(p4s={}, scalars={'y': np.array([1.0])}))

    def test_domain_error_includes_the_operation_and_row(self) -> None:
        model = ld.Model(1.0 / ld.scalar('x'))
        dataset = ld.Dataset.from_arrays(p4s={}, scalars={'x': np.array([1.0, 0.0])})
        with self.assertRaisesRegex(ld.IntervalDomainError, r'Div.*row 1.*denominator'):
            model.evaluate_bounded(dataset)
        with self.assertRaisesRegex(ld.IntervalDomainError, 'Div.*denominator'):
            model.evaluate_bounded(event_bounds={'scalars': {'x': (-1.0, 1.0)}})

    def test_real_and_complex_square_roots_have_distinct_domains(self) -> None:
        x = ld.scalar('x')
        real = ld.Model(x.sqrt())
        complex_root = ld.Model(x.csqrt())
        dataset = ld.Dataset.from_arrays(p4s={}, scalars={'x': [-4.0, 0.0, 4.0]})
        np.testing.assert_equal(real.evaluate(dataset, real=True), [np.nan, 0.0, 2.0])
        np.testing.assert_equal(complex_root.evaluate(dataset), [2j, 0j, 2 + 0j])
        assert real.evaluate_bounded(event_bounds={'scalars': {'x': (0.0, 4.0)}}) == ((0.0, 2.0), (0.0, 0.0))
        with self.assertRaisesRegex(ld.IntervalDomainError, 'Sqrt.*negative'):
            ld.Model(x.sqrt() ** 2).evaluate_bounded(event_bounds={'scalars': {'x': (-4.0, 4.0)}})
        with self.assertRaisesRegex(ld.LadduError, 'sqrt.*input must be real'):
            ld.Model(ld.complex(x, 1.0).sqrt()).evaluate(dataset)

        serialized = complex_root.to_json()
        assert '"ComplexSqrt"' in serialized
        np.testing.assert_equal(ld.Model.from_json(serialized).evaluate(dataset), [2j, 0j, 2 + 0j])

    def test_real_and_complex_logarithms_have_distinct_domains(self) -> None:
        x = ld.scalar('x')
        real = ld.Model(x.log())
        complex_log = ld.Model(x.clog())
        dataset = ld.Dataset.from_arrays(p4s={}, scalars={'x': [-2.0, 0.0, 2.0]})
        np.testing.assert_allclose(real.evaluate(dataset, real=True), [np.nan, -np.inf, math.log(2.0)])
        value = math.log(2.0) + math.pi * 1j
        negative = ld.Dataset.from_arrays(p4s={}, scalars={'x': [-2.0]})
        np.testing.assert_allclose(complex_log.evaluate(negative), [value])
        serialized = complex_log.to_json()
        assert '"ComplexLog"' in serialized
        loaded = ld.Model.from_json(serialized)
        assert loaded.evaluate_bounded(event_bounds={'scalars': {'x': -2.0}})[1][1] >= math.pi

        lo, hi = real.evaluate_bounded(event_bounds={'scalars': {'x': (1.0, 2.0)}}, real=True)
        assert lo <= 0.0 <= math.log(2.0) <= hi
        with self.assertRaisesRegex(ld.IntervalDomainError, 'Log.*nonpositive'):
            ld.Model(x.log() - x.log()).evaluate_bounded(event_bounds={'scalars': {'x': (-2.0, 2.0)}})
        with self.assertRaisesRegex(ld.IntervalDomainError, 'Clog.*zero'):
            complex_log.evaluate_bounded(event_bounds={'scalars': {'x': (-2.0, 2.0)}})
        with self.assertRaisesRegex(ld.LadduError, 'log.*input must be real'):
            ld.Model(ld.complex(x, 1.0).log()).evaluate(dataset)

    def test_acos_rejects_values_outside_the_real_domain(self) -> None:
        model = ld.Model(ld.scalar('x').acos())
        dataset = ld.Dataset.from_arrays(p4s={}, scalars={'x': [-1.1, -1.0, 0.0, 1.0, 1.1]})
        np.testing.assert_allclose(model.evaluate(dataset, real=True), [np.nan, math.pi, math.pi / 2.0, 0.0, np.nan])

    def test_named_four_momentum_components(self) -> None:
        beam = ld.Vec4.event('beam')
        model = ld.Model(beam.e - beam.pz)
        assert model.evaluate_bounded(event_bounds={'p4': {'beam': {'e': (4.0, 5.0), 'pz': 3.0}}}, real=True) == (
            1.0,
            2.0,
        )
        dataset = ld.Dataset.from_arrays(p4s={'beam': np.array([[5.0, 0.0, 0.0, 3.0]])}, scalars={})
        np.testing.assert_equal(model.evaluate_bounded(dataset, real=True), [[2.0, 2.0]])

    def test_rectangular_gram_matrices_keep_squared_norm_bounds(self) -> None:
        x = ld.parameter('x', bounds=(-2.0, 2.0))
        b = ld.matrix([[x, 1j, 1], [1 - 2j, x, -1]])
        for rho, right, a in (
            (b.H @ b, b, ld.vector([1j, x, 1])),
            (b @ b.H, b.H, ld.vector([x, 1j])),
        ):
            reference = ld.Model((right @ a).norm_sqr()).evaluate_bounded()
            for expression in (rho.quadratic_form(a), a.vdot(rho @ a)):
                model = ld.Model.from_json(ld.Model(expression).to_json())
                np.testing.assert_allclose(model.evaluate_bounded(), reference)
                assert model.evaluate_bounded(real=True)[0] >= 0

    def test_weighted_projectors_keep_signed_weights_and_domains(self) -> None:
        x = ld.parameter('x', bounds=(-2.0, 2.0))
        u = ld.vector([1, 1j])
        v = ld.vector([1j, 2])
        a = ld.vector([x, 1j])
        weight = ld.parameter('w', bounds=(-1.0, 1.0))
        rho = weight * u.projector() + v.projector() * 0.25
        model = ld.Model(rho.quadratic_form(a))
        reference = ld.Model(weight * u.vdot(a).norm_sqr() + 0.25 * v.vdot(a).norm_sqr())
        assert model.evaluate_bounded() == reference.evaluate_bounded()
        assert model.evaluate_bounded(real=True)[0] < 0
        assert model.evaluate_bounded(parameters={'w': 0}, real=True)[0] >= 0
        singular = ld.vector([1 / x, 1]).projector()
        with self.assertRaisesRegex(ld.IntervalDomainError, 'Div.*denominator'):
            ld.Model((weight * singular).quadratic_form(a)).evaluate_bounded(parameters={'w': 0})

    def test_extract_common_complex_factors_including_zero_and_multiplicity(self) -> None:
        g = ld.complex(ld.scalar('x'), ld.scalar('y'))
        a, b = ld.scalar('a'), ld.scalar('b')
        box = {'scalars': {'x': (-1, 1), 'y': (-1, 1), 'a': (1, 2), 'b': (1, 2)}}
        # |g|² ranges up to 2 and |a-b|² up to 1. Both upper endpoints are attainable.
        for f, upper in [(g * a - g * b, 2), (g * g * a - g * b * g, 4)]:
            assert ld.Model(f.norm_sqr()).evaluate_bounded(event_bounds=box, real=True) == (0.0, upper)
        # A shared reciprocal must still be evaluated on the source domain.
        with self.assertRaisesRegex(ld.IntervalDomainError, 'Div.*denominator'):
            ld.Model((a / g - b / g).norm_sqr()).evaluate_bounded(event_bounds=box)

    def test_move_complex_scale_inside_overlap_to_resolve_a_rotation(self) -> None:
        x, y = ld.scalar('x'), ld.scalar('y')
        g = ld.complex(1, ld.scalar('z'))
        u = ld.vector([1 - 1j, 1 + 1j])
        a = ld.vector([x, y])
        box = {'scalars': {'x': (-1, 1), 'y': (-1, 1), 'z': 1}}
        # g times the overlap is 2ix + 2y. Enclosing the overlap first gives
        # [0,16]. Moving g inside attains the exact [0,8] on this box.
        for f in (g.norm_sqr() * u.projector().quadratic_form(a), u.vdot(g * a).norm_sqr()):
            assert ld.Model(f).evaluate_bounded(event_bounds=box, real=True) == (0.0, 8.0)

    def test_normalized_overlap_conjugates_and_checks_the_divisor(self) -> None:
        x = ld.parameter('x', bounds=(-1.0, 1.0))
        a = ld.vector([1j, 3])
        column = ld.vector([2, 1j]) / ld.complex(x, 1.0)
        overlap = ld.Model(column.vdot(a))
        for point in (-1.0, 0.0, 1.0):
            value = -1j / (point - 1j)
            np.testing.assert_allclose(overlap.evaluate(parameters=[point]), value)
            (re_lo, re_hi), (im_lo, im_hi) = overlap.evaluate_bounded(parameters=[point])
            assert re_lo <= value.real <= re_hi
            assert im_lo <= value.imag <= im_hi
        singular = ld.vector([2, 1j]) / x
        with self.assertRaisesRegex(ld.IntervalDomainError, 'Div.*denominator'):
            ld.Model(singular.projector().quadratic_form(a)).evaluate_bounded()

    def test_modified_adjoint_and_mixed_vectors_are_not_gram_forms(self) -> None:
        b = ld.matrix([[1, 0], [0, 1j]])
        a = ld.vector([0, 1])
        edited = b.H.set((1, 1), 1j)
        assert ld.Model((b @ edited).quadratic_form(a)).evaluate_bounded(real=True) == (-1.0, -1.0)
        opposite = ld.vector([0, -1])
        assert ld.Model(opposite.vdot(a.projector() @ a)).evaluate_bounded(real=True) == (-1.0, -1.0)

    def test_k_matrix_intensity_encloses_closed_form(self) -> None:
        s = ld.scalar('s')
        masses = ld.vector([2.0])
        couplings = barriers = ld.matrix([[1.0]])
        k = ld.k_matrix(s, pole_masses=masses, couplings=couplings, barriers=barriers)
        p = ld.p_vector(s, pole_masses=masses, production=ld.vector([1.0]), couplings=couplings, barriers=barriers)
        amplitude = ld.f_vector(s, pole_masses=masses, k=k, p=p, phase_space=ld.matrix([[-1j]]))[0]
        model = ld.Model(amplitude.norm_sqr())
        lo, hi = model.evaluate_bounded(event_bounds={'scalars': {'s': (1.0, 2.0)}}, real=True)
        assert 0.0 < lo <= 1.0 / 10.0 <= 1.0 / 5.0 <= hi < 1.0

    def test_pole_space_models_with_backgrounds_enclose_the_bare_pole(self) -> None:
        pole_mass = 1.25
        pole_squared = pole_mass**2
        mass_squared = np.linspace(pole_squared - 0.001, pole_squared + 0.001, 17)
        dataset = ld.Dataset.from_arrays(p4s={}, scalars={'s': mass_squared})
        g = np.array([0.3, 0.18])
        c = np.diag([-0.4j, -0.6j])
        beta = 1.0 + 0.15j
        k_background = np.array([[0.11, 0.03], [0.03, 0.08]])
        p_background = np.array([0.02 + 0.035j, -0.01 + 0.011j])
        s = ld.scalar('s')
        masses = ld.vector([pole_mass])
        couplings = ld.matrix(g[:, None].tolist())
        barriers = ld.matrix([[1.0], [1.0]])
        phase_space = ld.matrix(c.tolist())
        for use_k in (False, True):
            for use_p in (False, True):
                with self.subTest(k_background=use_k, p_background=use_p):
                    k = ld.k_matrix(
                        s,
                        pole_masses=masses,
                        couplings=couplings,
                        barriers=barriers,
                        background=ld.matrix(k_background.tolist()) if use_k else None,
                    )
                    p = ld.p_vector(
                        s,
                        pole_masses=masses,
                        production=ld.vector([beta]),
                        couplings=couplings,
                        barriers=barriers,
                        background=ld.vector(p_background.tolist()) if use_p else None,
                    )
                    amplitude = ld.f_vector(s, pole_masses=masses, k=k, p=p, phase_space=phase_space)[0]
                    model = ld.Model(amplitude.norm_sqr())
                    channel_system = np.eye(2) + (k_background @ c if use_k else 0.0)
                    dressed_g = np.linalg.solve(channel_system, g)
                    dressed_p = np.linalg.solve(channel_system, p_background) if use_p else np.zeros(2)
                    u = (beta - g @ c @ dressed_p) / (pole_squared - mass_squared + g @ c @ dressed_g)
                    expected = abs(dressed_p[0] + dressed_g[0] * u) ** 2
                    np.testing.assert_allclose(model.evaluate(dataset, real=True), expected)
                    lo, hi = model.evaluate_bounded(
                        event_bounds={'scalars': {'s': (mass_squared[0], mass_squared[-1])}}, real=True
                    )
                    assert 0.0 < lo <= expected.min() <= expected.max() <= hi < math.inf

    def test_pole_space_reports_an_undressed_pole(self) -> None:
        s = ld.scalar('s')
        masses = ld.vector([1.25])
        couplings = barriers = ld.matrix([[1.0]])
        k = ld.k_matrix(s, pole_masses=masses, couplings=couplings, barriers=barriers)
        p = ld.p_vector(s, pole_masses=masses, production=ld.vector([1.0]), couplings=couplings, barriers=barriers)
        amplitude = ld.f_vector(s, pole_masses=masses, k=k, p=p, phase_space=ld.matrix([[0.0]]))[0]
        with self.assertRaisesRegex(ld.IntervalDomainError, 'Solve'):
            ld.Model(amplitude.norm_sqr()).evaluate_bounded(event_bounds={'scalars': {'s': 1.25**2}}, real=True)
