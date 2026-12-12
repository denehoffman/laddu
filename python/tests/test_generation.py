# ruff: noqa: PT027, S101, PLR2004

import math
import unittest

import laddu as ld
import numpy as np
import pytest

DECAY_DIMENSIONS = 2
N_EVENTS = 16


def decay_channel() -> ld.Channel:
    return ld.Channel(
        'proven envelope decay',
        edges=[
            ld.Edge(
                'parent',
                p4='parent',
                particle=ld.Particle(mass=2.0),
                initial_momentum=ld.InitialMomentum.p4([2.0, 0.0, 0.0, 0.0]),
            ),
            ld.Edge('a', p4='a', particle=ld.Particle(mass=0.2), output=True),
            ld.Edge('b', p4='b', particle=ld.Particle(mass=0.4), output=True),
        ],
        vertices=[
            ld.Vertex(
                'decay',
                incoming=['parent'],
                outgoing=['a', 'b'],
                generation=ld.VertexProposal.isotropic(),
            ),
        ],
    )


def decay_generator() -> ld.Generator:
    return ld.Generator(decay_channel())


def check_dense_photoproduction(channel: ld.Channel, helicities: ld.Expr, factored: ld.Model) -> None:
    linear = ld.scalar('beam_polarization')
    phi = ld.scalar('polarization_angle')
    circular = ld.scalar('beam_circular_polarization')
    checks = ld.MatrixChecks(psd=True, trace=1)
    for p_c, maximum_linear in [(0.0, 1.0), (circular, 0.75)]:
        scalars = {
            'beam_polarization': ld.ScalarSource.uniform(0.25, maximum_linear),
            'polarization_angle': ld.ScalarSource.uniform(0, math.pi),
        }
        if maximum_linear < 1.0:
            scalars['beam_circular_polarization'] = ld.ScalarSource.uniform(-0.5, 0.5)
        generator = ld.Generator(channel, scalars=scalars)
        rho = (
            0.5
            * ld.matrix(
                [
                    [1 + p_c, -linear * ld.cis(-2 * phi)],
                    [-linear * ld.cis(2 * phi), 1 - p_c],
                ]
            )
        ).verify(checks)
        model = ld.Model(rho.quadratic_form(helicities))
        proof = generator.model_envelope(model, max_box_evaluations=2_049)
        assert math.isfinite(proof.maximum_weight)
        assert proof.maximum_weight > 0
        assert proof.continuous_dimensions == len(scalars) + 5
        events, report = generator.unweighted(4, model=model, proven_envelope=True, max_proposals=30_000, seed=61)
        assert len(events) == 4
        assert report.proven_weight_interval == proof.weight_interval
        if maximum_linear == 1.0:
            np.testing.assert_allclose(model.evaluate(events), factored.evaluate(events), atol=1e-13)
        else:
            # The circular term adds P_C (|A_+|² - |A_-|²)/2.
            correction = ld.Model(0.5 * circular * (helicities[0].norm_sqr() - helicities[1].norm_sqr()))
            np.testing.assert_allclose(
                model.evaluate(events), factored.evaluate(events) + correction.evaluate(events), atol=1e-13
            )


def test_channel_exposes_vertex_and_edge_definitions_after_round_trip() -> None:
    channel = ld.Channel(
        'scattering',
        edges=[
            ld.Edge(
                'a',
                p4='p_a',
                particle=ld.particles.PROTON,
                output=False,
                mass_proposal=ld.MassProposal(0.9, high=1.0),
                initial_momentum=ld.InitialMomentum.p4([2.0, 0.0, 0.0, 0.0]),
            ),
            ld.Edge('b', p4='p_b'),
            ld.Edge('c', p4='p_c'),
            ld.Edge('d', p4='p_d'),
        ],
        vertices=[
            ld.Vertex(
                'prod',
                incoming=['b', 'a'],
                outgoing=['d', 'c'],
                generation=ld.VertexProposal.t_exchange(incoming='a', outgoing='c'),
            ),
        ],
    )

    for candidate in (channel, ld.Channel.from_json(channel.to_json())):
        prod = candidate.vertex('prod')
        assert prod.incoming == ['b', 'a']
        assert prod.outgoing == ['d', 'c']
        assert isinstance(prod.generation, ld.VertexProposal)
        assert isinstance(prod.s(), ld.Expr)

        edge = candidate.edge('a')
        assert edge.name == 'a'
        assert edge.p4 == 'p_a'
        assert edge.particle is not None
        assert edge.particle.ids == ld.particles.PROTON.ids
        assert edge.output is False
        assert isinstance(edge.mass_proposal, ld.MassProposal)
        assert isinstance(edge.initial_momentum, ld.InitialMomentum)
        assert candidate.edge('b').mass_proposal is None
        assert candidate.edge('b').initial_momentum is None

        rebuilt = ld.Channel(
            candidate.name,
            edges=[candidate.edge(name) for name in candidate.edge_names],
            vertices=[
                ld.Vertex(
                    prod.name,
                    incoming=prod.incoming,
                    outgoing=prod.outgoing,
                    generation=prod.generation,
                ),
            ],
        )
        assert rebuilt.to_json() == candidate.to_json()

        with pytest.raises(ld.LadduError, match='unknown edge'):
            candidate.edge('missing')


@pytest.mark.parametrize('method', ['weighted', 'unweighted'])
def test_generated_indices_are_contiguous_output_ordinals(method) -> None:
    generator = decay_generator()
    options = {'max_weight': generator.phase_space_envelope().maximum_weight * 2} if method == 'unweighted' else {}
    original, baseline = getattr(generator, method)(16, seed=17, **options)
    indexed, report = getattr(generator, method)(
        16, seed=17, index_column='id', index_dtype=np.uint16, index_start=100, **options
    )
    np.testing.assert_array_equal(indexed.column('id'), np.arange(100, 116, dtype=np.uint16))
    assert indexed.column('id').dtype == np.dtype('uint16')
    np.testing.assert_array_equal(indexed.weights(), original.weights())
    assert baseline.proposals == report.proposals
    if method == 'unweighted':
        assert report.proposals > report.produced
    for left, right in zip(original.batches(), indexed.batches(), strict=True):
        for name in original.p4_names():
            np.testing.assert_array_equal(left.p4s[name], right.p4s[name])


@pytest.mark.parametrize('dtype', ['u8', 'uint16', np.uint32, np.dtype('u8')])
def test_generated_index_dtype_descriptors(dtype) -> None:
    data, _ = decay_generator().weighted(4, index_column='id', index_dtype=dtype, index_start=20)
    assert data.column('id').tolist() == [20, 21, 22, 23]
    expected = 'uint8' if isinstance(dtype, str) and dtype == 'u8' else np.dtype(dtype).name
    assert data.schema.columns == {'id': expected}


@pytest.mark.parametrize(
    'options',
    [
        {'index_column': 'id', 'index_dtype': 'i64'},
        {'index_column': 'id', 'index_dtype': 'u8', 'index_start': 250},
        {'index_column': 'id', 'index_start': 2**64 - 1},
        {'index_column': 'id', 'index_start': -1},
        {'index_start': 7},
        {'index_column': 'a_e'},
    ],
)
def test_generated_index_validation(options) -> None:
    with pytest.raises((ld.LadduError, ValueError, OverflowError)):
        decay_generator().weighted(16, **options)


def test_generated_indices_after_envelope_growth_and_across_chunks() -> None:
    generator = decay_generator()
    dataset, report = generator.unweighted(
        64,
        max_weight=1e-12,
        grow_envelope=True,
        seed=17,
        index_column='id',
        index_dtype='u64',
        index_start=2**63,
        memory='64KiB',
    )
    assert report.envelope is not None
    assert report.envelope > 1e-12
    np.testing.assert_array_equal(dataset.column('id'), np.arange(64, dtype=np.uint64) + 2**63)
    weighted, report = generator.weighted(300, memory='64KiB', index_column='id', index_start=500)
    assert report.chunk_events < 300
    np.testing.assert_array_equal(weighted.column('id'), np.arange(500, 800, dtype=np.uint64))


@pytest.mark.parametrize('seed', [3, 5, 17])
def test_indices_preserve_adaptive_sampling_under_a_tight_budget(seed) -> None:
    generator = ld.Generator(decay_channel(), scalars={'v': ld.ScalarSource.uniform(0.001, 1.0)})
    model = ld.Model(ld.scalar('v'))

    def generate(index_column: str | None = None, index_start: int = 0):
        return generator.unweighted(
            20,
            model=model,
            max_weight=1e-12,
            grow_envelope=True,
            seed=seed,
            memory='8KiB',
            index_column=index_column,
            index_start=index_start,
        )

    baseline, original_report = generate()
    indexed, indexed_report = generate('id', 100)
    np.testing.assert_array_equal(indexed.column('v'), baseline.column('v'))
    assert indexed_report.chunk_events == original_report.chunk_events
    assert indexed_report.estimated_peak_bytes <= 8 * 1024
    assert indexed_report.envelope == original_report.envelope
    assert indexed_report.proposals == original_report.proposals
    for left, right in zip(baseline.batches(), indexed.batches(), strict=True):
        for name in baseline.p4_names():
            np.testing.assert_array_equal(left.p4s[name], right.p4s[name])
    np.testing.assert_array_equal(indexed.column('id'), np.arange(100, 120, dtype=np.uint64))


@pytest.mark.parametrize('format_name', ['parquet', 'root', 'custom'])
def test_generated_ids_align_after_roundtrip_views_and_mapping_evaluation(format_name, tmp_path) -> None:
    generator = ld.Generator(decay_channel(), scalars={'v': ld.ScalarSource.uniform(0.001, 1.0)})
    data, _ = generator.weighted(20, seed=17, index_column='id', index_start=2**63)
    path = tmp_path / ('generated.' + format_name)
    if format_name == 'custom':
        schema = data.schema

        def writer(path, batches, **_kwargs):
            batches = list(batches)
            arrays = {name: np.concatenate([batch.p4s[name] for batch in batches]) for name in schema.p4s}
            arrays.update({name: np.concatenate([batch.scalars[name] for batch in batches]) for name in schema.scalars})
            arrays.update({name: np.concatenate([batch.columns[name] for batch in batches]) for name in schema.columns})
            with path.open('wb') as file:
                np.savez(
                    file, allow_pickle=False, **arrays, weights=np.concatenate([batch.weights for batch in batches])
                )

        def reader(path, **_kwargs):
            with np.load(path, allow_pickle=False) as arrays:
                yield ld.io.EventBatch(
                    p4s={name: arrays[name] for name in schema.p4s},
                    scalars={name: arrays[name] for name in schema.scalars},
                    columns={name: arrays[name] for name in schema.columns},
                    weights=arrays['weights'],
                )

        fmt = ld.io.FormatSpec(
            name='generated-numpy',
            describe=lambda *_args, **_kwargs: ld.io.SourceInfo(schema),
            read_batches=reader,
            write_batches=writer,
        )
        fmt.write(data, path, chunk_size=3)
        restored = fmt.read(path, cache='streaming')
    else:
        sink = ld.ParquetSink(path) if format_name == 'parquet' else ld.RootSink(path)
        data.write_to(sink, chunk_size=3)
        restored = (ld.read_parquet if format_name == 'parquet' else ld.read_root)(path, cache='streaming')

    rows = np.flatnonzero(data.column('v') > 0.5)
    view = restored.select(ld.scalar('v') > 0.5)
    expected = data.column('v')[rows]
    values = view.evaluate({'v': ld.scalar('v'), 'squared': ld.scalar('v') * ld.scalar('v')}, real=True)
    np.testing.assert_array_equal(view.column('id'), data.column('id')[rows])
    assert view.column('id').dtype == np.dtype('uint64')
    np.testing.assert_array_equal(view.weights(), np.asarray(data.weights())[rows])
    np.testing.assert_array_equal(values['v'], expected)
    np.testing.assert_array_equal(values['squared'], expected**2)


class ProvenEnvelopeTests(unittest.TestCase):
    def test_scalar_sources_are_exported_and_accepted(self) -> None:
        source = ld.ScalarSource.uniform(0.2, 0.3)
        assert source.to_json() == '{"kind":"uniform","min":0.2,"max":0.3}'
        restored = ld.ScalarSource.from_json(source.to_json())
        generator = ld.Generator(decay_channel(), scalars={'polarization': restored})
        dataset, _ = generator.weighted(1, seed=17)
        value = dataset.evaluate(ld.scalar('polarization'), real=True)[0]
        assert 0.2 <= value < 0.3

    def test_report_and_model_less_unweighting(self) -> None:
        generator = decay_generator()
        proven = generator.phase_space_envelope()

        assert proven.weight_interval[0] == 0.0
        assert proven.maximum_weight == proven.weight_interval[1]
        assert proven.continuous_dimensions == DECAY_DIMENSIONS
        assert proven.piecewise_regions == 1
        assert proven.subdivisions == 0

        dataset, report = generator.unweighted(
            N_EVENTS,
            proven_envelope=True,
            max_proposals=100,
            seed=17,
        )
        assert len(dataset) == N_EVENTS
        assert report.proven_weight_interval == proven.weight_interval
        assert report.proven_continuous_dimensions == DECAY_DIMENSIONS
        assert report.proven_piecewise_regions == 1
        assert report.proven_subdivisions == 0
        assert report.maximum_weight <= proven.maximum_weight

    def test_proven_envelope_uses_a_fixed_model(self) -> None:
        generator = decay_generator()
        scale = ld.parameter('scale', initial=1.0)
        model = ld.Model(1.0 + scale * ld.Vec4.event('a').pz ** 2)
        certificate = generator.model_envelope(model, parameters={'scale': 2.0})
        dataset, report = generator.unweighted(
            N_EVENTS,
            model=model,
            parameters={'scale': 2.0},
            proven_envelope=True,
            max_proposals=1_000,
            seed=17,
        )
        assert len(dataset) == N_EVENTS
        assert report.proven_weight_interval == certificate.weight_interval
        assert report.envelope == certificate.maximum_weight
        assert report.maximum_weight <= certificate.maximum_weight
        assert generator.model_envelope(model, parameters={'scale': 1.0}).maximum_weight < certificate.maximum_weight

    def test_proven_polarized_kmatrix_generation_across_a_pole_and_threshold(self) -> None:
        channel = ld.Channel(
            'gamma p -> (K+ K-) p',
            edges=[
                ld.Edge(
                    'gamma',
                    p4='gamma',
                    particle=ld.particles.PHOTON,
                    initial_momentum=ld.InitialMomentum.p4([2.3, 0.0, 0.0, 2.3]),
                ),
                ld.Edge(
                    'target',
                    p4='target',
                    particle=ld.particles.PROTON,
                    initial_momentum=ld.InitialMomentum.momentum([0.0, 0.0, 0.0]),
                ),
                ld.Edge('X', p4='X', mass_proposal=ld.MassProposal(1.17, high=1.215)),
                ld.Edge('recoil', p4='recoil', particle=ld.particles.PROTON),
                ld.Edge('k_plus', p4='k_plus', particle=ld.particles.K_PLUS),
                ld.Edge('k_minus', p4='k_minus', particle=ld.particles.K_MINUS),
            ],
            vertices=[
                ld.Vertex(
                    'production',
                    incoming=['gamma', 'target'],
                    outgoing=['X', 'recoil'],
                    generation=ld.VertexProposal.t_exchange(
                        incoming='gamma', outgoing='X', slope=4.0, uniform_fraction=0.2
                    ),
                ),
                ld.Vertex('decay', incoming=['X'], outgoing=['k_plus', 'k_minus']),
            ],
        )
        generator = ld.Generator(
            channel,
            scalars={
                'beam_polarization': ld.ScalarSource.uniform(0.25, 0.6),
                'polarization_angle': ld.ScalarSource.uniform(0.0, math.pi),
            },
        )

        s = channel.s('X')
        pole_mass = 1.19
        second_channel_masses = (0.585, 0.61)
        pole_masses = ld.vector([pole_mass])
        couplings = ld.matrix([[0.30], [0.18]])
        barriers = ld.matrix([[1.0], [1.0]])
        cm_kaons = ld.chew_mandelstam(s, mass1=ld.particles.K_PLUS.mass, mass2=ld.particles.K_MINUS.mass)
        cm_second = ld.chew_mandelstam(s, mass1=second_channel_masses[0], mass2=second_channel_masses[1])
        phase_space = ld.matrix([[cm_kaons, 0.0], [0.0, cm_second]])
        k = ld.k_matrix(s, pole_masses=pole_masses, couplings=couplings, barriers=barriers)
        p = ld.p_vector(
            s, pole_masses=pole_masses, production=ld.vector([1.0 + 0.15j]), couplings=couplings, barriers=barriers
        )
        line_shape = ld.f_vector(s, pole_masses=pole_masses, k=k, p=p, phase_space=phase_space)[0]

        production = channel.vertex('production')
        decay = channel.vertex('decay')
        beam_axis = production.vec3('gamma')
        helicity_axis = production.vec3('X')
        production_normal = beam_axis.cross(helicity_axis)
        theta_p = production.theta('X', z_axis=beam_axis)
        phi_p = production.phi('X', z_axis=beam_axis, y_hint=ld.Vec3.y())
        theta_h = decay.theta('k_plus', z_axis=helicity_axis)
        phi_h = decay.phi('k_plus', z_axis=helicity_axis, y_hint=production_normal)

        # Fix the target and recoil helicities at +1/2 and the X helicity at +1.
        # In the production wave, m' = lambda_gamma - 1/2 and m = 1 - 1/2.
        j_production = ld.J(1.5)
        production_plus = ld.WignerD(j_production, ld.M(0.5), ld.M(0.5)).D(alpha=phi_p, beta=theta_p).conj()
        production_minus = ld.WignerD(j_production, ld.M(-1.5), ld.M(0.5)).D(alpha=phi_p, beta=theta_p).conj()
        decay_wave = ld.WignerD(ld.J(1), ld.M(1), ld.M(0)).D(alpha=phi_h, beta=theta_h).conj()

        # Express the beam density matrix in its linear-polarization basis.
        # Its two eigenvalues are (1 + P)/2 and (1 - P)/2.
        polarization = ld.scalar('beam_polarization')
        phase = ld.cis(ld.scalar('polarization_angle'))
        helicities = (line_shape * decay_wave) * ld.vector([production_plus, production_minus])
        parallel = ld.vector([phase.conj(), -phase]) / math.sqrt(2.0)
        perpendicular = ld.vector([phase.conj(), phase]) / math.sqrt(2.0)
        w_parallel = (1.0 + polarization) / 2.0
        w_perpendicular = (1.0 - polarization) / 2.0
        rho = w_parallel * parallel.projector() + w_perpendicular * perpendicular.projector()
        common_intensity = line_shape.norm_sqr() * decay_wave.norm_sqr()
        model = ld.Model(rho.quadratic_form(helicities))
        # Independent scalar expression for the same intensity and rejection ceiling.
        plus = phase * production_plus
        minus = phase.conj() * production_minus
        explicit = ld.Model(
            common_intensity
            * (
                w_parallel * ((plus - minus) / math.sqrt(2.0)).norm_sqr()
                + w_perpendicular * ((plus + minus) / math.sqrt(2.0)).norm_sqr()
            )
        )

        envelope = generator.model_envelope(model)
        assert envelope.continuous_dimensions == 7
        np.testing.assert_allclose(
            envelope.weight_interval, generator.model_envelope(explicit).weight_interval, rtol=1e-12, atol=0
        )
        events, report = generator.unweighted(
            N_EVENTS, model=model, proven_envelope=True, max_proposals=20_000, seed=61
        )
        np.testing.assert_allclose(model.evaluate(events), explicit.evaluate(events), atol=1e-13)
        mass = np.sqrt(np.asarray(ld.Model(s).evaluate(events, real=True)))
        assert len(events) == N_EVENTS
        assert mass.min() < pole_mass < sum(second_channel_masses) < mass.max()
        assert report.proven_weight_interval == envelope.weight_interval
        check_dense_photoproduction(channel, helicities, explicit)

    def test_failed_matrix_verification_reaches_the_generator(self) -> None:
        rho = ld.matrix([[-1]], verify=ld.MatrixChecks(psd=True)).named('invalid density')
        model = ld.Model(rho[0, 0].norm_sqr())
        with self.assertRaises(ld.MatrixVerificationError) as error:
            decay_generator().model_envelope(model, max_box_evaluations=1)
        assert error.exception.property == 'psd'
        assert error.exception.outcome == 'violated'
        assert error.exception.matrix == 'invalid density'

    def test_proof_budgets_count_box_evaluations(self) -> None:
        generator = decay_generator()
        model = ld.Model(2.0 + ld.Vec4.event('a').px)
        for budget, expected in [(1, 1), (2, 1), (3, 3), (4, 3), (5, 5)]:
            proof = generator.model_envelope(model, max_box_evaluations=budget)
            assert proof.box_evaluations == expected
            assert generator.phase_space_envelope(max_box_evaluations=budget).box_evaluations <= budget
        _, report = generator.unweighted(1, model=model, proven_envelope=True, max_box_evaluations=5)
        assert report.proven_box_evaluations == 5
        _, phase_report = generator.unweighted(1, proven_envelope=True, max_box_evaluations=1)
        assert phase_report.proven_box_evaluations == 1
        with self.assertRaisesRegex(ld.LadduError, 'must be positive'):
            generator.model_envelope(model, max_box_evaluations=0)
        with self.assertRaisesRegex(ValueError, 'requires a proven envelope'):
            generator.unweighted(1, model=model, max_box_evaluations=5)

    def test_model_envelope_reports_missing_event_input(self) -> None:
        generator = decay_generator()
        with self.assertRaisesRegex(ld.LadduError, 'requires scalar column `missing`'):
            generator.model_envelope(ld.Model(ld.scalar('missing')))

    def test_scattering_model_envelopes_with_and_across_kmatrix_poles(self) -> None:
        channel = ld.Channel(
            'scattering with a generated mass',
            edges=[
                ld.Edge(
                    'beam',
                    p4='beam',
                    particle=ld.particles.PHOTON,
                    initial_momentum=ld.InitialMomentum.p4([8.5, 0.0, 0.0, 8.5]),
                ),
                ld.Edge(
                    'target',
                    p4='target',
                    particle=ld.particles.PROTON,
                    initial_momentum=ld.InitialMomentum.momentum([0.0, 0.0, 0.0]),
                ),
                ld.Edge('X', p4='X', output=True, mass_proposal=ld.MassProposal(1.16, high=1.23)),
                ld.Edge('recoil', p4='recoil', particle=ld.particles.PROTON, output=True),
            ],
            vertices=[
                ld.Vertex(
                    'production',
                    incoming=['beam', 'target'],
                    outgoing=['X', 'recoil'],
                    generation=ld.VertexProposal.t_exchange(incoming='beam', outgoing='X', uniform_fraction=0.2),
                )
            ],
        )
        s = ld.Vec4.event('X').m2()
        poles = ld.vector([1.08])
        couplings = ld.matrix([[0.30], [0.18]])
        barriers = ld.matrix([[1.0], [1.0]])
        phase_space = ld.matrix([[-0.4j, 0.0], [0.0, -0.6j]])
        production = ld.vector([1.0 + 0.15j])
        k = ld.amplitudes.k_matrix(s, pole_masses=poles, couplings=couplings, barriers=barriers)
        p = ld.amplitudes.p_vector(s, pole_masses=poles, production=production, couplings=couplings, barriers=barriers)
        f = ld.amplitudes.f_vector(s, pole_masses=poles, k=k, p=p, phase_space=phase_space)
        model = ld.Model(1.0 + f[0].norm_sqr())
        generator = ld.Generator(channel)
        certificate = generator.model_envelope(model)
        events, report = generator.unweighted(
            N_EVENTS, model=model, proven_envelope=True, max_proposals=10_000, seed=17
        )
        assert len(events) == N_EVENTS
        assert report.envelope == certificate.maximum_weight
        assert report.maximum_weight <= certificate.maximum_weight

        pole_mass = 1.20
        poles = ld.vector([pole_mass])
        k = ld.amplitudes.k_matrix(
            s,
            pole_masses=poles,
            couplings=couplings,
            barriers=barriers,
            background=ld.matrix([[0.11, 0.03], [0.03, 0.08]]),
        )
        p = ld.amplitudes.p_vector(
            s,
            pole_masses=poles,
            production=production,
            couplings=couplings,
            barriers=barriers,
            background=ld.vector([0.02 + 0.035j, -0.01 + 0.011j]),
        )
        f = ld.amplitudes.f_vector(s, pole_masses=poles, k=k, p=p, phase_space=phase_space)
        model = ld.Model(1.0 + f[0].norm_sqr())
        events, report = generator.unweighted(
            N_EVENTS, model=model, proven_envelope=True, max_proposals=10_000, seed=17
        )
        assert len(events) == N_EVENTS
        mass_squared = ld.Model(s).evaluate(events, real=True)
        assert isinstance(mass_squared, np.ndarray)
        assert mass_squared.min() < pole_mass**2 < mass_squared.max()
        assert report.envelope is not None
        assert report.maximum_weight <= report.envelope


if __name__ == '__main__':
    unittest.main()
