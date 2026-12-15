# ruff: noqa: PT027, S101

import unittest
import warnings
from itertools import product
from typing import Any, cast

import laddu as ld
import numpy as np


class ModelEvaluationTests(unittest.TestCase):
    def test_tensor_barrier_through_threshold(self) -> None:
        momentum = np.array([-0.1, 0.0, 0.1])
        data = ld.Dataset.from_arrays(p4s={}, scalars={'q': momentum})
        q = ld.scalar('q')
        q_r = ld.parameter('q_r', initial=0.25)
        tensor = ld.blatt_weisskopf_custom(q, l=1, kind=ld.BarrierKind.TENSOR, q_r=q_r)
        full = ld.blatt_weisskopf_custom(q, l=1, kind=ld.BarrierKind.FULL, q_r=q_r)
        execution = ld.Execution(backend='cpu', precision='f64')
        values, gradients = ld.Model(tensor).value_and_gradient(data, execution=execution)
        expected = np.sqrt(2 / (0.25**2 + momentum**2))
        np.testing.assert_allclose(values, expected)
        np.testing.assert_allclose(gradients[:, 0], -0.25 * expected / (0.25**2 + momentum**2))
        np.testing.assert_allclose(ld.Model(full).evaluate(data, execution=execution), momentum * expected)

    def test_k_matrix_matches_physical_sheet_across_channel_threshold(self) -> None:
        daughter = np.array([0.13957, 0.49368])
        threshold = 2.0 * daughter[1]
        pole = 1.08
        beta = 0.20 + 0.19j
        g = np.array([0.42, -0.09])
        s_values = np.array([0.96, 0.98, threshold - 1e-5, threshold, threshold + 1e-5, 1.05, 1.23]) ** 2
        data = ld.Dataset.from_arrays(p4s={}, scalars={'s': s_values})
        s = ld.scalar('s')
        poles = ld.vector([pole])
        daughters = ld.vector(daughter.tolist())
        couplings = ld.matrix(g[:, None].tolist())
        barriers = ld.blatt_weisskopf_barriers(
            s,
            channel_mass_1=daughters,
            channel_mass_2=daughters,
            pole_masses=poles,
            l=1,
        )
        c0, c1 = [ld.chew_mandelstam(s, mass1=m, mass2=m) for m in daughter.tolist()]
        phase_space = ld.matrix([[c0, 0.0], [0.0, c1]])
        production = ld.vector([ld.cparameter('beta', initial=beta)])
        k = ld.k_matrix(s, pole_masses=poles, couplings=couplings, barriers=barriers)
        p = ld.p_vector(s, pole_masses=poles, production=production, couplings=couplings, barriers=barriers)
        amplitude = ld.f_vector(s, pole_masses=poles, k=k, p=p, phase_space=phase_space)

        threshold_squared = (2.0 * daughter) ** 2
        chi = 1.0 - threshold_squared / s_values[:, None]
        r = np.sqrt(abs(chi))
        c = np.where(
            chi >= 0.0, r * (np.log((1.0 + r) / (1.0 - r)) / np.pi - 1j), r * (1.0 - 2.0 * np.arctan(r) / np.pi)
        )
        z = (s_values[:, None] - threshold_squared) / (4.0 * 0.1973**2)
        z_pole = (pole**2 - threshold_squared) / (4.0 * 0.1973**2)
        dressed_g = g * np.sqrt((2.0 * z / (1.0 + z)).astype(complex)) / np.sqrt(2.0 * z_pole / (1.0 + z_pole))
        expected = dressed_g[:, 0] * beta / (pole**2 - s_values + np.sum(dressed_g**2 * c, axis=1))

        execution = ld.Execution(backend='cpu', precision='f64')
        model = ld.Model(amplitude[0])
        for built in (model, ld.Model.from_json(model.to_json())):
            np.testing.assert_allclose(built.evaluate(data, execution=execution), expected, atol=1e-12)
        np.testing.assert_allclose(ld.Model(c1).evaluate(data, execution=execution), c[:, 1], atol=1e-12)

    def test_numpy_complex_inputs_retain_both_components(self) -> None:
        expected = 1.25 - 0.75j
        for scalar in (np.complex64, np.complex128):
            with self.subTest(scalar=scalar), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                z = cast('Any', scalar(expected))
                for expr in (
                    ld.Expr(z),
                    ld.vector([z])[0],
                    ld.matrix([[z]])[0, 0],
                    ld.cparameter('beta', initial=z),
                    ld.cparameter('beta', fixed=z),
                    ld.cparameter('beta', coordinates='polar', initial=z),
                ):
                    np.testing.assert_allclose(ld.Model(expr).evaluate(), expected, atol=1e-14)
                assert not caught

        for real in (2.0, np.float32(2.0), np.float64(2.0)):
            np.testing.assert_allclose(ld.Model(ld.Expr(cast('Any', real)).sqrt()).evaluate(), np.sqrt(2.0))

    def test_f_vector_projects_tagged_production_through_named_inputs(self) -> None:
        s = ld.scalar('s')
        masses = ld.vector([1.25])
        g = ld.matrix([[0.3]])
        barriers = ld.matrix([[1.0]])
        c = ld.matrix([[-0.4j]])
        data = ld.Dataset.from_arrays(p4s={}, scalars={'s': np.array([1.25**2, 2.0])})
        beta = ld.vector([ld.parameter('beta', initial=0.8)]).tagged('coefficient')
        for background, production_background in product((None, ld.matrix([[0.2]])), (None, ld.vector([0.1]))):
            k = ld.k_matrix(s, pole_masses=masses, couplings=g, barriers=barriers, background=background)
            p = ld.p_vector(
                s, pole_masses=masses, production=beta, couplings=g, barriers=barriers, background=production_background
            )
            reference = ld.Model(ld.f_vector(s, pole_masses=masses, k=k, p=p, phase_space=c)[0])
            expr = ld.f_vector(
                s, pole_masses=masses, k=k.named('scattering'), p=p.tagged('source').named('production'), phase_space=c
            )[0]
            model = ld.Model(expr)
            expected, gradient = reference.value_and_gradient(data)
            assert np.isfinite(expected).all()
            np.testing.assert_allclose(ld.Model(expr.project(['source'])).evaluate(data), expected)
            # A coefficient projection keeps the complete rescattering system
            # and excludes the separate production background.
            source = ld.p_vector(s, pole_masses=masses, production=beta, couplings=g, barriers=barriers)
            pole = ld.f_vector(s, pole_masses=masses, k=k, p=source, phase_space=c)[0]
            expected_pole, grad_pole = ld.Model(pole).value_and_gradient(data)
            np.testing.assert_allclose(ld.Model(expr.project(['coefficient'])).evaluate(data), expected_pole)
            for built in (model, ld.Model.from_json(model.to_json())):
                selected = built.projection(['source'])
                values, derivatives = selected.value_and_gradient(data)
                np.testing.assert_allclose(values, expected)
                np.testing.assert_allclose(derivatives, gradient)
                np.testing.assert_allclose(built.projection([]).evaluate(data), 0.0, atol=1e-14)
                coefficient = ld.Tag('coefficient')
                combination = ld.Tag('source') & coefficient
                for selector in (coefficient, combination):
                    values, derivatives = built.projection(selector).value_and_gradient(data)
                    np.testing.assert_allclose(values, expected_pole)
                    np.testing.assert_allclose(derivatives, grad_pole)
                remainder = built.projection(ld.Tag('source') & ~coefficient)
                np.testing.assert_allclose(remainder.evaluate(data), expected - expected_pole, atol=1e-14)

            with self.assertRaisesRegex(ld.LadduError, 'tagged K matrix'):
                ld.f_vector(s, pole_masses=masses, k=k.tagged('K'), p=p, phase_space=c)

    def test_f_vector_requires_matching_pole_factors(self) -> None:
        s = ld.scalar('s')
        poles = ld.vector([1.25])
        couplings = ld.matrix([[0.3]])
        barriers = ld.matrix([[1.0]])
        phase_space = ld.matrix([[-0.4j]])
        k = ld.k_matrix(s, pole_masses=poles, couplings=couplings, barriers=barriers)
        p = ld.p_vector(
            s, pole_masses=poles, production=ld.vector([1.0]), couplings=couplings, barriers=ld.matrix([[2.0]])
        )

        with self.assertRaisesRegex(ld.LadduError, 'matching couplings and barriers'):
            ld.f_vector(s, pole_masses=poles, k=k, p=p, phase_space=phase_space)
        with self.assertRaisesRegex(ld.LadduError, 'build k with k_matrix'):
            ld.f_vector(s, pole_masses=poles, k=ld.matrix([[1.0]]), p=p, phase_space=phase_space)
        with self.assertRaisesRegex(ld.LadduError, 'pole_masses must match'):
            ld.f_vector(s, pole_masses=ld.vector([1.5]), k=k, p=p, phase_space=phase_space)

    def test_exact_extraction_is_opt_in_at_each_compile_point(self) -> None:
        expression = ld.parameter('x').tagged('term') + 0.0
        greedy = ld.Model(expression)
        assert greedy.optimization_diagnostics['execution_exact'] is False
        assert greedy.optimization_diagnostics['execution_fallback'] == 'exact solver disabled'
        assert greedy.optimization_diagnostics['normalization_exact'] is False

        exact = ld.Model(expression, exact_solver_seconds=1.0)
        assert exact.optimization_diagnostics['execution_exact'] is True
        assert exact.optimization_diagnostics['normalization_exact'] is True
        assert exact.projection(['term']).optimization_diagnostics['execution_exact'] is False
        assert exact.projection(['term'], exact_solver_seconds=1.0).optimization_diagnostics['execution_exact'] is True
        assert exact.with_parameters({}).optimization_diagnostics['execution_exact'] is False
        assert exact.with_parameters({}, exact_solver_seconds=1.0).optimization_diagnostics['execution_exact'] is True
        assert ld.Model.from_json(exact.to_json()).optimization_diagnostics['execution_exact'] is False
        assert (
            ld.Model.from_json(exact.to_json(), exact_solver_seconds=1.0).optimization_diagnostics['execution_exact']
            is True
        )

    def test_exact_solver_timeout_must_be_finite_and_nonnegative(self) -> None:
        expression = ld.parameter('x')
        for timeout in (-1.0, float('inf'), float('nan')):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(ValueError, 'exact_solver_seconds'):
                ld.Model(expression, exact_solver_seconds=timeout)

    def test_cartesian_complex_parameter_shorthand(self) -> None:
        beta = ld.cparameter('beta', initial=1.0 + 2.0j)
        model = ld.Model(beta)

        assert model.parameter_names == ['beta real', 'beta imag']
        assert model.default_parameters == [1.0, 2.0]
        np.testing.assert_allclose(model.evaluate(), 1.0 + 2.0j, rtol=0, atol=1e-12)

    def test_complex_parameter_component_metadata(self) -> None:
        real_scale = 0.5
        imaginary_scale = 0.25
        beta = ld.cparameter(
            'beta',
            initial=((-1.0, 1.0), (-2.0, 2.0)),
            suffixes=(' re', ' im'),
            bounds=((-3.0, 3.0), (-4.0, 4.0)),
            scale=(real_scale, imaginary_scale),
            unit='arb',
            latex=(r'\operatorname{Re}\beta', r'\operatorname{Im}\beta'),
            description='complex coefficient',
        )
        model = ld.Model(beta)

        assert model.parameter_names == ['beta re', 'beta im']
        re = model.parameter_specs['beta re']
        im = model.parameter_specs['beta im']
        assert re.initial == (-1.0, 1.0)
        assert im.initial == (-2.0, 2.0)
        assert re.bounds == (-3.0, 3.0)
        assert im.bounds == (-4.0, 4.0)
        assert re.scale == real_scale
        assert im.scale == imaginary_scale
        assert re.unit == im.unit == 'arb'
        assert re.latex == r'\operatorname{Re}\beta'
        assert im.latex == r'\operatorname{Im}\beta'
        assert re.description == im.description == 'complex coefficient'

    def test_complex_parameter_broadcasts_metadata_and_allows_one_fixed_component(self) -> None:
        scale = 0.5
        beta = ld.cparameter(
            'beta',
            initial=(1.0, 2.0),
            bounds=(-3.0, 3.0),
            fixed=(None, 2.0),
            scale=scale,
        )
        model = ld.Model(beta)

        assert model.parameter_names == ['beta real']
        assert model.fixed_parameters == {'beta imag': 2.0}
        for spec in model.parameter_specs.values():
            assert spec.bounds == (-3.0, 3.0)
            assert spec.scale == scale
        np.testing.assert_allclose(model.evaluate(), 1.0 + 2.0j, rtol=0, atol=1e-12)

    def test_polar_complex_parameter_shorthand(self) -> None:
        beta = ld.cparameter(
            'beta',
            initial=1.0 + 2.0j,
            coordinates='polar',
            bounds=((0.0, None), (-np.pi, np.pi)),
            periodic=(False, True),
        )
        model = ld.Model(beta)

        assert model.parameter_names == ['beta magnitude', 'beta phase']
        np.testing.assert_allclose(
            model.default_parameters,
            [np.sqrt(5.0), np.arctan2(2.0, 1.0)],
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(model.evaluate(), 1.0 + 2.0j, rtol=0, atol=1e-12)
        assert model.parameter_specs['beta magnitude'].periodic is False
        assert model.parameter_specs['beta phase'].periodic is True

    def test_complex_parameter_rejects_invalid_coordinates(self) -> None:
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            ld.cparameter('beta', coordinates='spherical')  # ty: ignore[invalid-argument-type]

    def test_parameter_only_complex_value(self) -> None:
        z = ld.complex(ld.parameter('x', initial=2.0), ld.parameter('y', initial=3.0))
        model = ld.Model(z * z + 1.0)

        value = model.evaluate()

        assert isinstance(value, complex)
        np.testing.assert_allclose(value, -4.0 + 12.0j, rtol=0, atol=1e-12)

    def test_vector_conjugation_in_polarized_intensity(self) -> None:
        amplitudes = ld.vector([1.0 + 2.0j, 3.0 - 1.0j])
        polarization = 0.4
        angle = 0.2
        rho = 0.5 * ld.matrix(
            [
                [1.0, -polarization * ld.cis(-2.0 * angle)],
                [-polarization * ld.cis(2.0 * angle), 1.0],
            ]
        )
        model = ld.Model(amplitudes.conj() @ (rho @ amplitudes))
        expected_rho = 0.5 * np.array(
            [
                [1.0, -polarization * np.exp(-2.0j * angle)],
                [-polarization * np.exp(2.0j * angle), 1.0],
            ]
        )
        expected = np.vdot(np.array([1.0 + 2.0j, 3.0 - 1.0j]), expected_rho @ np.array([1.0 + 2.0j, 3.0 - 1.0j]))
        np.testing.assert_allclose(model.evaluate(), expected, rtol=0, atol=1e-12)

    def test_matrix_conjugation_is_elementwise(self) -> None:
        matrix = ld.matrix([[1.0 + 2.0j, 3.0 - 4.0j], [1.0j, 2.0]])
        selected_row = ld.vector([1.0, 0.0])
        column = ld.vector([1.0, 1.0])
        model = ld.Model(selected_row @ (matrix.conj() @ column))

        np.testing.assert_allclose(model.evaluate(), 4.0 + 2.0j, rtol=0, atol=1e-12)

    def test_parameter_only_complex_gradient(self) -> None:
        z = ld.complex(ld.parameter('x', initial=2.0), ld.parameter('y', initial=3.0))
        model = ld.Model(z * z + 1.0)

        value, gradient = model.value_and_gradient()

        assert isinstance(value, complex)
        assert isinstance(gradient, np.ndarray)
        assert gradient.shape == (2,)
        assert model.parameter_names == ['x', 'y']
        np.testing.assert_allclose(value, -4.0 + 12.0j, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gradient, [4.0 + 6.0j, -6.0 + 4.0j], rtol=0, atol=1e-12)

    def test_explicit_none_and_real_output(self) -> None:
        z = ld.complex(ld.parameter('x', initial=2.0), ld.parameter('y', initial=3.0))
        model = ld.Model(z * z + 1.0)

        value = model.evaluate(None, real=True)
        gradient_value, gradient = model.value_and_gradient(None, real=True)

        assert isinstance(value, float)
        assert isinstance(gradient_value, float)
        assert gradient.dtype == np.float64
        assert gradient.shape == (2,)
        np.testing.assert_allclose([value, gradient_value], [-4.0, -4.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(gradient, [4.0, -6.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(model.evaluate(None), -4.0 + 12.0j, rtol=0, atol=1e-12)

    def test_constant_has_an_empty_gradient(self) -> None:
        model = ld.Model(ld.complex(2.0, 3.0) * ld.complex(2.0, 3.0) + 1.0)

        for real in (False, True):
            with self.subTest(real=real):
                value, gradient = model.value_and_gradient(real=real)
                assert isinstance(value, float if real else complex)
                assert gradient.shape == (0,)
                assert gradient.dtype == (np.float64 if real else np.complex128)
                np.testing.assert_allclose(value, -4.0 if real else -4.0 + 12.0j, rtol=0, atol=1e-12)

    def test_non_scalar_results_are_rejected(self) -> None:
        x = ld.parameter('x', initial=2.0)
        for expression in (ld.vector([x, 3.0]), ld.matrix([[x, 0.0], [0.0, 3.0]])):
            model = ld.Model(expression)
            for evaluate in (model.evaluate, model.value_and_gradient):
                with (
                    self.subTest(shape=expression.shape, method=evaluate.__name__),
                    self.assertRaisesRegex(ld.LadduError, 'scalar'),
                ):
                    evaluate()

    def test_event_inputs_require_a_dataset(self) -> None:
        channel = ld.Channel('test', edges=[ld.Edge('p', p4='p')], vertices=[])
        scale = ld.parameter('scale', initial=2.0)
        cases = (
            (ld.scalar('mass') * scale, 'mass'),
            (channel.s('p') * scale, 'p'),
        )
        for expression, name in cases:
            model = ld.Model(expression)
            for evaluate in (model.evaluate, model.value_and_gradient):
                with (
                    self.subTest(input=name, method=evaluate.__name__),
                    self.assertRaisesRegex(ld.LadduError, f'requires event input .*{name}.*provide a dataset'),
                ):
                    evaluate()

    def test_parameter_defaults_overrides_and_fixed_values(self) -> None:
        x = ld.parameter('x', initial=2.0)
        y = ld.parameter('y', initial=3.0)
        offset = ld.parameter('offset', fixed=5.0)
        model = ld.Model(x * x + ld.complex(offset, y))
        assert model.parameter_names == ['x', 'y']

        cases = (
            (None, 9.0 + 3.0j, [4.0, 1.0j]),
            ({'y': 4.0}, 9.0 + 4.0j, [4.0, 1.0j]),
            ({'y': 4.0, 'x': 3.0}, 14.0 + 4.0j, [6.0, 1.0j]),
            ([3.0, 4.0], 14.0 + 4.0j, [6.0, 1.0j]),
            ((3.0, 4.0), 14.0 + 4.0j, [6.0, 1.0j]),
            (np.array([3.0, 4.0], dtype=np.float32), 14.0 + 4.0j, [6.0, 1.0j]),
            (np.array([3.0, 4.0], dtype=np.float64), 14.0 + 4.0j, [6.0, 1.0j]),
        )
        for parameters, expected, expected_gradient in cases:
            with self.subTest(parameters=parameters):
                value, gradient = model.value_and_gradient(parameters=parameters)
                np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12)
                np.testing.assert_allclose(gradient, expected_gradient, rtol=0, atol=1e-12)
                np.testing.assert_allclose(model.evaluate(parameters=parameters), expected, rtol=0, atol=1e-12)

        fixed = model.with_parameters({'x': ld.ParameterUpdate(fixed=3.0)})
        assert fixed.parameter_names == ['y']
        value, gradient = fixed.value_and_gradient()
        np.testing.assert_allclose(value, 14.0 + 3.0j, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gradient, [1.0j], rtol=0, atol=1e-12)

        freed = fixed.with_parameters({'x': ld.ParameterUpdate(fixed=None)})
        assert freed.parameter_names == ['x', 'y']
        value, gradient = freed.value_and_gradient(parameters={'x': 2.0})
        np.testing.assert_allclose(value, 9.0 + 3.0j, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gradient, [4.0, 1.0j], rtol=0, atol=1e-12)

    def test_parameter_metadata_snapshot_is_complete_and_detached(self) -> None:
        initial = 2.0
        scale = 2.0
        folded_value = 5.0
        x = ld.parameter(
            'x',
            initial=initial,
            bounds=(0.0, 4.0),
            periodic=True,
            scale=scale,
            unit='GeV',
            latex=r'\\mu',
            description='mass',
        )
        y = ld.parameter('y', initial=(1.0, 3.0))
        folded = ld.parameter('folded', fixed=folded_value)
        model = ld.Model(x + y + folded)

        specs = model.parameter_specs
        assert set(specs) == {'folded', 'x', 'y'}
        x_spec = specs['x']
        assert x_spec.name == 'x'
        assert x_spec.fixed is None
        assert x_spec.initial == initial
        assert x_spec.bounds == (0.0, 4.0)
        assert x_spec.periodic is True
        assert x_spec.scale == scale
        assert x_spec.unit == 'GeV'
        assert x_spec.latex == r'\\mu'
        assert x_spec.description == 'mass'
        assert specs['y'].initial == (1.0, 3.0)
        assert specs['y'].bounds is None
        assert specs['folded'].fixed == folded_value
        assert model.fixed_parameters == {'folded': folded_value}

        specs.pop('x')
        specs['new'] = x_spec
        fixed_parameters = model.fixed_parameters
        fixed_parameters['folded'] = 99.0
        assert set(model.parameter_specs) == {'folded', 'x', 'y'}
        assert model.fixed_parameters == {'folded': folded_value}
        with self.assertRaises(AttributeError):
            x_spec.scale = 3.0  # ty: ignore[invalid-assignment]

    def test_batched_parameter_updates_change_values_and_gradient_layout(self) -> None:
        x_fixed = 3.0
        y_fixed = 5.0
        x_initial = 2.0
        x = ld.parameter('x', initial=x_initial)
        y = ld.parameter('y', initial=3.0)
        model = ld.Model(x * x + y)

        updated = model.with_parameters(
            {
                'x': ld.ParameterUpdate(fixed=x_fixed),
                'y': ld.ParameterUpdate(initial=4.0),
            }
        )
        assert updated.parameter_names == ['y']
        assert updated.fixed_parameters == {'x': x_fixed}
        value, gradient = updated.value_and_gradient()
        np.testing.assert_allclose(value, 13.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gradient, [1.0], rtol=0, atol=1e-12)

        freed = updated.with_parameters(
            {
                'x': ld.ParameterUpdate(fixed=None),
                'y': ld.ParameterUpdate(fixed=y_fixed),
            }
        )
        assert freed.parameter_names == ['x']
        assert freed.fixed_parameters == {'y': y_fixed}
        assert freed.parameter_specs['x'].initial == x_fixed
        value, gradient = freed.value_and_gradient()
        np.testing.assert_allclose(value, 14.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gradient, [6.0], rtol=0, atol=1e-12)

        overridden = model.with_parameters(
            {
                'x': ld.ParameterUpdate(fixed=x_fixed, initial=1.0),
            }
        )
        assert overridden.parameter_specs['x'].fixed == x_fixed
        assert overridden.parameter_specs['x'].initial == 1.0
        still_fixed = overridden.with_parameters({'x': ld.ParameterUpdate(initial=x_initial)})
        assert still_fixed.parameter_specs['x'].fixed == x_fixed
        assert still_fixed.parameter_specs['x'].initial == x_initial

    def test_parameter_update_none_has_distinct_reset_and_preserve_semantics(self) -> None:
        initial = 2.0
        scale = 2.0
        fixed_value = 3.0
        x = ld.parameter(
            'x',
            initial=initial,
            bounds=(0.0, 4.0),
            periodic=True,
            scale=scale,
            unit='GeV',
            latex=r'\\mu',
            description='mass',
        )
        model = ld.Model(x)

        preserved = model.with_parameters({'x': ld.ParameterUpdate()})
        assert preserved.parameter_specs['x'].initial == initial
        assert preserved.parameter_specs['x'].bounds == (0.0, 4.0)
        assert preserved.parameter_specs['x'].scale == scale

        cleared = model.with_parameters(
            {
                'x': ld.ParameterUpdate(
                    bounds=None,
                    periodic=False,
                    scale=None,
                    unit=None,
                    latex=None,
                    description=None,
                )
            }
        )
        cleared_spec = cleared.parameter_specs['x']
        assert cleared_spec.bounds is None
        assert cleared_spec.periodic is False
        assert cleared_spec.scale is None
        assert cleared_spec.unit is None
        assert cleared_spec.latex is None
        assert cleared_spec.description is None

        reset = model.with_parameters({'x': ld.ParameterUpdate(initial=None)})
        assert reset.parameter_specs['x'].initial is None
        assert reset.default_parameters == [0.0]

        fixed = model.with_parameters({'x': ld.ParameterUpdate(fixed=fixed_value)})
        freed = fixed.with_parameters({'x': ld.ParameterUpdate(fixed=None)})
        assert freed.parameter_specs['x'].fixed is None
        assert freed.parameter_specs['x'].initial == fixed_value

    def test_parameter_update_constructor_rejects_unknown_types_and_bad_values(self) -> None:
        parameter_update = cast('Any', ld.ParameterUpdate)
        with self.assertRaises(TypeError):
            parameter_update(unknown=1.0)
        for kwargs in (
            {'fixed': 'bad'},
            {'initial': 'bad'},
            {'periodic': None},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                parameter_update(**kwargs)

        with self.assertRaises(ValueError):
            parameter_update(bounds=(0.0, 1.0, 2.0))

        invalid_updates = (
            {'fixed': float('nan')},
            {'fixed': float('inf')},
            {'initial': float('nan')},
            {'initial': float('inf')},
            {'initial': (2.0, 1.0)},
            {'bounds': (2.0, 1.0)},
            {'bounds': (float('nan'), 1.0)},
            {'scale': 0.0},
            {'scale': float('inf')},
        )
        for kwargs in invalid_updates:
            with self.subTest(kwargs=kwargs), self.assertRaises(ld.LadduError):
                parameter_update(**kwargs)

    def test_parameter_update_validation_is_atomic_for_unknown_and_conflicting_inputs(self) -> None:
        x = ld.parameter('x', initial=2.0)
        y = ld.parameter('y', initial=3.0)
        model = ld.Model(x + y)
        before = model.parameter_specs

        with self.assertRaises(ld.LadduError):
            model.with_parameters(
                {
                    'x': ld.ParameterUpdate(fixed=4.0),
                    'missing': ld.ParameterUpdate(fixed=1.0),
                }
            )
        assert model.parameter_specs['x'].fixed is before['x'].fixed
        assert model.parameter_specs['x'].initial == before['x'].initial
        assert model.parameter_specs['y'].fixed is before['y'].fixed

        with self.assertRaises(ld.LadduError):
            model.with_parameters(
                {
                    'x': ld.ParameterUpdate(bounds=(0.0, 1.0)),
                    'y': ld.ParameterUpdate(fixed=7.0),
                }
            )
        assert model.parameter_specs['x'].bounds == before['x'].bounds
        assert model.parameter_specs['y'].fixed is before['y'].fixed

        with self.assertRaises(ld.LadduError):
            model.with_parameters(
                {
                    'x': ld.ParameterUpdate(
                        fixed=1.0,
                        initial=10.0,
                        bounds=(0.0, 2.0),
                    )
                }
            )
        assert model.parameter_specs['x'].fixed is before['x'].fixed
        assert model.parameter_specs['x'].initial == before['x'].initial

        for updates in ({'x': 1.0}, {1: ld.ParameterUpdate()}):
            with self.subTest(updates=updates), self.assertRaises(TypeError):
                model.with_parameters(cast('Any', updates))

    def test_repeated_names_update_every_occurrence(self) -> None:
        model = ld.Model(ld.parameter('shared', initial=2.0) + ld.parameter('shared', initial=2.0))
        fixed = model.with_parameters({'shared': ld.ParameterUpdate(fixed=3.0)})

        assert fixed.parameter_names == []
        assert fixed.fixed_parameters == {'shared': 3.0}
        np.testing.assert_allclose(fixed.evaluate(), 6.0, rtol=0, atol=1e-12)

    def test_optimized_away_parameter_can_be_freed_again(self) -> None:
        vanishing = ld.parameter('vanishing', initial=4.0)
        visible = ld.parameter('visible', initial=2.0)
        model = ld.Model(vanishing * visible)
        assert model.parameter_names == ['vanishing', 'visible']

        fixed = model.with_parameters({'vanishing': ld.ParameterUpdate(fixed=0.0)})
        assert fixed.parameter_names == ['visible']
        assert fixed.parameter_specs['vanishing'].fixed == 0.0
        np.testing.assert_allclose(fixed.evaluate(parameters={'visible': 3.0}), 0.0, rtol=0, atol=1e-12)

        freed = fixed.with_parameters({'vanishing': ld.ParameterUpdate(fixed=None)})
        assert freed.parameter_names == ['vanishing', 'visible']
        value, gradient = freed.value_and_gradient(parameters={'vanishing': 4.0, 'visible': 2.0})
        np.testing.assert_allclose(value, 8.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gradient, [2.0, 4.0], rtol=0, atol=1e-12)

    def test_matrix_elements_and_solve_components(self) -> None:
        x = ld.parameter('x', initial=2.0)
        matrix = ld.matrix([[x, 0.0], [0.0, 3.0]])
        rhs = ld.vector([ld.complex(4.0, 2.0), 9.0])
        cases = (
            (matrix.at(0, 0), 2.0, [1.0]),
            ((matrix @ rhs)[0], 8.0 + 4.0j, [4.0 + 2.0j]),
            (ld.solve(matrix, rhs)[0], 2.0 + 1.0j, [-1.0 - 0.5j]),
        )
        for expression, expected, expected_gradient in cases:
            with self.subTest(expression=str(expression)):
                model = ld.Model(expression)
                value, gradient = model.value_and_gradient()
                np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12)
                np.testing.assert_allclose(gradient, expected_gradient, rtol=0, atol=1e-12)
                np.testing.assert_allclose(model.evaluate(), expected, rtol=0, atol=1e-12)

    def test_complex_gradient_matches_finite_differences(self) -> None:
        z = ld.complex(ld.parameter('x', initial=1.0), ld.parameter('y', initial=2.0))
        model = ld.Model(z * z * z)
        parameters = np.array(model.default_parameters)
        value, gradient = model.value_and_gradient(parameters=parameters)
        np.testing.assert_allclose(value, -11.0 - 2.0j, rtol=0, atol=1e-12)
        np.testing.assert_allclose(gradient, [-9.0 + 12.0j, -12.0 - 9.0j], rtol=0, atol=1e-12)

        step = 1e-6
        numerical = []
        for direction in np.eye(len(parameters)):
            plus = model.evaluate(parameters=parameters + step * direction)
            minus = model.evaluate(parameters=parameters - step * direction)
            numerical.append((plus - minus) / (2.0 * step))
        np.testing.assert_allclose(gradient, numerical, rtol=0, atol=1e-8)

    def test_dataset_evaluation_keeps_event_dimensions(self) -> None:
        z = ld.complex(ld.parameter('x', initial=2.0), ld.parameter('y', initial=3.0))
        model = ld.Model(z * z + 1.0)
        for size in (1, 3):
            dataset = ld.Dataset.from_arrays(p4s={}, scalars={}, weights=np.ones(size))
            for real in (False, True):
                with self.subTest(size=size, real=real):
                    value, gradient = model.value_and_gradient(real=real)
                    values, gradients = model.value_and_gradient(dataset, real=real)
                    evaluated = model.evaluate(dataset=dataset, real=real)
                    assert isinstance(values, np.ndarray)
                    assert isinstance(evaluated, np.ndarray)
                    assert values.shape == (size,)
                    assert evaluated.shape == (size,)
                    assert gradients.shape == (size, 2)
                    np.testing.assert_allclose(values, np.full(size, value), rtol=0, atol=1e-12)
                    np.testing.assert_allclose(evaluated, values, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(gradients, np.tile(gradient, (size, 1)), rtol=0, atol=1e-12)

        event_model = ld.Model(ld.scalar('mass') * ld.parameter('scale', initial=2.0))
        dataset = ld.Dataset.from_arrays(p4s={}, scalars={'mass': np.array([1.0, 2.0, 4.0])})
        values, gradients = event_model.value_and_gradient(dataset, parameters={'scale': 3.0}, real=True)
        np.testing.assert_allclose(values, [3.0, 6.0, 12.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(gradients, [[1.0], [2.0], [4.0]], rtol=0, atol=1e-12)

    def test_invalid_parameters_match_dataset_validation(self) -> None:
        x = ld.parameter('x', initial=2.0)
        model = ld.Model(x * x)
        dataset = ld.Dataset.from_arrays(p4s={}, scalars={}, weights=np.ones(1))
        cases = (
            (object(), TypeError),
            ({'x': 'invalid'}, TypeError),
            ([], ld.LadduError),
            ([1.0, 2.0], ld.LadduError),
        )
        for parameters, error in cases:
            for events in (None, dataset):
                for evaluate in (model.evaluate, model.value_and_gradient):
                    with (
                        self.subTest(parameters=parameters, dataset=events is not None, method=evaluate.__name__),
                        self.assertRaises(error),
                    ):
                        evaluate(events, parameters=parameters)  # ty: ignore[no-matching-overload]

    def test_cpu_precision_and_differentiation_settings(self) -> None:
        # 1 + 2**-24 rounds to 1 in f32; f64 retains the increment.
        x = ld.parameter('x', initial=1.0000000596046448)
        model = ld.Model(x * x)
        cases = (
            ('f32', 1.0, 2.0),
            ('f64', 1.000000119209293, 2.0000001192092896),
        )
        for precision, expected, expected_gradient in cases:
            for autodiff in ('auto', 'forward', 'reverse'):
                with self.subTest(precision=precision, autodiff=autodiff):
                    execution = ld.Execution('cpu', precision=precision, autodiff=autodiff, threads=1)
                    value, gradient = model.value_and_gradient(execution=execution, real=True)
                    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-15)
                    np.testing.assert_allclose(gradient, [expected_gradient], rtol=0, atol=1e-15)
                    np.testing.assert_allclose(model.evaluate(execution=execution), expected, rtol=0, atol=1e-15)

    @unittest.skipUnless(ld.capabilities()['jit'], 'JIT support is not compiled into this installation')
    def test_explicit_jit_complex_evaluation(self) -> None:
        z = ld.complex(ld.parameter('x', initial=1.0), ld.parameter('y', initial=2.0))
        model = ld.Model(z * z * z)
        for autodiff in ('forward', 'reverse'):
            with self.subTest(autodiff=autodiff):
                execution = ld.Execution('jit', precision='f64', autodiff=autodiff)
                value, gradient = model.value_and_gradient(execution=execution)
                np.testing.assert_allclose(value, -11.0 - 2.0j, rtol=0, atol=1e-12)
                np.testing.assert_allclose(gradient, [-9.0 + 12.0j, -12.0 - 9.0j], rtol=0, atol=1e-12)
                np.testing.assert_allclose(model.evaluate(execution=execution), value, rtol=0, atol=1e-12)

    def test_unavailable_gpu_request_does_not_fall_back(self) -> None:
        # Execution opens the adapter eagerly, so this exercises configuration
        # rejection on machines with or without GPU hardware.
        with self.assertRaisesRegex(ld.LadduError, 'GPU|WGPU|adapter'):
            ld.Execution('gpu', precision='f32', device='__laddu_test_missing_adapter__')

    def test_dataset_free_gpu_evaluation_is_rejected(self) -> None:
        if not ld.capabilities()['gpu'] or not ld.gpu.devices():
            self.skipTest('no GPU adapter available to construct a GPU execution')
        execution = ld.Execution('gpu', precision='f32')
        x = ld.parameter('x', initial=2.0)
        model = ld.Model(x * x)
        for evaluate in (model.evaluate, model.value_and_gradient):
            with (
                self.subTest(method=evaluate.__name__),
                self.assertRaisesRegex(ld.LadduError, 'without a dataset.*GPU'),
            ):
                evaluate(execution=execution)


if __name__ == '__main__':
    unittest.main()
