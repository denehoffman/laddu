# ruff: noqa: S101

import json
from pathlib import Path

import laddu as ld
import numpy as np
import pytest

ENSEMBLE_SOURCE_ID = 4242


def likelihood() -> ld.Likelihood:
    def dataset(values: list[float]) -> ld.Dataset:
        return ld.Dataset.from_arrays(p4s={}, scalars={'x': values}, weights=[1.0] * len(values))

    x = ld.scalar('x')
    model = ld.Model((ld.parameter('a', initial=0.5) * x + 1.0).norm_sqr())
    return ld.Likelihood(
        [
            ld.NLL(
                model,
                data=dataset([0.2, 0.4, 0.8]),
                accepted_mc=dataset([0.1, 0.3, 0.5, 0.9]),
                name='signal',
            )
        ]
    )


def test_fit_result_exposes_stable_converged_fields_and_raw_summary() -> None:
    fit = likelihood().fit(terminators=[ld.ganesh.MaxSteps(100)])

    assert isinstance(fit, ld.FitResult)
    assert fit.parameter_names == ['a']
    assert list(fit.named_parameters) == ['a']
    np.testing.assert_allclose(fit.values, [fit.named_parameters['a']])
    assert np.isfinite(fit.objective)
    assert fit.aic == pytest.approx(fit.objective + 2)
    assert fit.bic == pytest.approx(fit.objective + np.log(3))
    assert fit.outcome == 'converged'
    assert fit.converged
    assert 'Success' in fit.terminal_message
    assert fit.covariance is not None
    assert fit.standard_errors is not None
    assert fit.diagnostics['function_evaluations'] > 0
    assert isinstance(fit.raw, ld.ganesh.MinimizationSummary)
    np.testing.assert_allclose(fit.raw.x, fit.values)


def test_information_criteria_use_data_terms_and_count_shared_free_parameters_once() -> None:
    def dataset(values: list[float], weights: list[float]) -> ld.Dataset:
        return ld.Dataset.from_arrays(p4s={}, scalars={'x': values}, weights=weights)

    x = ld.scalar('x')
    a = ld.parameter('a', initial=0.5, bounds=(0.1, 2.0))
    offset = ld.parameter('offset', fixed=1.0)
    model = ld.Model((a * x + offset).norm_sqr())
    accepted_mc = dataset([0.1, 0.3, 0.5, 0.9], [0.5] * 4)
    shape = ld.NLL(model, data=dataset([0.2, 0.4, 0.8], [2.0, 3.0, 4.0]), accepted_mc=accepted_mc, name='shape')
    extended = ld.ExtendedNLL(model, data=dataset([0.25, 0.75], [4.0, 0.5]), accepted_mc=accepted_mc, name='rate')
    data_only = ld.Likelihood([shape, extended])
    regularized = ld.Likelihood(
        [shape, extended, ld.RidgePenalty(['a'], lambda_=2.0), ld.LassoPenalty(['a'], lambda_=1.0)]
    )

    fit = regularized.fit()
    assert isinstance(fit, ld.FitResult)
    data_objective = data_only.value(fit.values)
    criteria = fit.information_criteria
    n_observations = 5

    assert fit.parameter_names == ['a']
    assert fit.objective > data_objective
    assert criteria is not None
    assert criteria.data_objective == pytest.approx(data_objective)
    assert criteria.n_free_parameters == 1
    assert criteria.n_observations == n_observations
    assert fit.aic == criteria.aic == pytest.approx(data_objective + 2)
    assert fit.bic == criteria.bic == pytest.approx(data_objective + np.log(n_observations))


def test_information_criteria_sum_independent_bin_fits_like_a_joint_fit() -> None:
    def term(name: str, events: list[float]) -> ld.ExtendedNLL:
        x = ld.scalar('x')
        scale = ld.parameter(name, initial=1.0, bounds=(0.1, None))
        data = ld.Dataset.from_arrays(p4s={}, scalars={'x': np.array(events)}, weights=np.ones(len(events)))
        accepted = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.2, 0.4]}, weights=[1.0, 1.0])
        return ld.ExtendedNLL(ld.Model(scale * x), data=data, accepted_mc=accepted, name=name)

    left = term('left', [0.2, 0.3, 0.4])
    right = term('right', [0.5, 0.7])
    empty = term('empty', [])
    fits = [ld.Likelihood(terms).fit() for terms in ([left], [right], [empty], [left, right, empty])]
    criteria = []
    for fit in fits:
        assert isinstance(fit, ld.FitResult)
        criteria.append(fit.information_criteria)
    left_fit, right_fit, empty_fit, joint = criteria

    assert left_fit is not None
    assert right_fit is not None
    assert empty_fit is not None
    assert joint is not None
    assert empty_fit.n_observations == 0
    assert empty_fit.bic is None
    bin_criteria = [left_fit, right_fit, empty_fit]
    combined = sum(bin_criteria)
    assert isinstance(combined, ld.InformationCriteria)
    assert combined.n_free_parameters == joint.n_free_parameters == len(bin_criteria)
    assert combined.n_observations == joint.n_observations == left_fit.n_observations + right_fit.n_observations
    assert combined.data_objective == pytest.approx(joint.data_objective)
    assert joint.aic is not None
    assert joint.bic is not None
    assert combined.aic == pytest.approx(joint.aic)
    assert combined.bic == pytest.approx(joint.bic)
    assert left_fit.bic is not None
    assert right_fit.bic is not None
    assert (left_fit + right_fit).bic != pytest.approx(left_fit.bic + right_fit.bic)


def test_fit_result_distinguishes_terminal_nonconvergence() -> None:
    fit = likelihood().fit(terminators=[ld.ganesh.MaxSteps(1)])
    assert isinstance(fit, ld.FitResult)

    assert fit.outcome == 'not_converged'
    assert not fit.converged
    assert 'Maximum number of steps' in fit.terminal_message


def test_fit_result_marks_uncomputed_inference_metadata_absent() -> None:
    fit = likelihood().fit(
        config=ld.ganesh.NelderMeadConfig(),
        terminators=[ld.ganesh.MaxSteps(100)],
    )

    assert isinstance(fit, ld.FitResult)
    assert fit.covariance is None
    assert fit.standard_errors is None


def test_fit_artifact_is_inspectable_and_binds_strictly() -> None:
    target = likelihood()
    fit = target.fit(terminators=[ld.ganesh.MaxSteps(100)])
    assert isinstance(fit, ld.FitResult)
    artifact = fit.artifact()

    assert artifact.artifact_kind == 'laddu.fit'
    assert artifact.schema_version == 1
    assert artifact.fingerprint_version == 1
    assert artifact.parameter_names == ['a']
    assert artifact.outcome == fit.outcome
    assert artifact.aic == fit.aic
    assert artifact.bic == fit.bic
    assert not hasattr(artifact, 'data')
    assert not hasattr(artifact, 'accepted_mc')
    bound = artifact.bind(target)
    assert bound.parameter_names == target.parameter_names
    np.testing.assert_allclose(bound.values, fit.values)
    assert bound.outcome == fit.outcome

    x = ld.scalar('x')
    changed = ld.Likelihood(
        [
            ld.NLL(
                ld.Model((ld.parameter('renamed', initial=0.5) * x + 1.0).norm_sqr()),
                data=ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.2]}, weights=[1.0]),
                accepted_mc=ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.1]}, weights=[1.0]),
                name='signal',
            )
        ]
    )
    with np.testing.assert_raises_regex(ld.LadduError, 'parameter schema'):
        artifact.bind(changed)

    structurally_changed = ld.Likelihood(
        [
            ld.NLL(
                ld.Model((ld.parameter('a', initial=0.5) * x + 2.0).norm_sqr()),
                data=ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.2]}, weights=[1.0]),
                accepted_mc=ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.1]}, weights=[1.0]),
                name='signal',
            )
        ]
    )
    with np.testing.assert_raises_regex(ld.LadduError, 'fingerprint'):
        artifact.bind(structurally_changed)


def test_fit_artifact_binds_order_changes_by_name() -> None:
    data = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.2, 0.8]}, weights=[1.0, 1.0])
    x = ld.scalar('x')
    first = ld.NLL(
        ld.Model((ld.parameter('a', initial=0.5) * x + 1.0).norm_sqr()),
        data=data,
        accepted_mc=data,
        name='first',
    )
    second = ld.NLL(
        ld.Model((ld.parameter('b', initial=0.25) * x + 1.0).norm_sqr()),
        data=data,
        accepted_mc=data,
        name='second',
    )
    original = ld.Likelihood([first, second])
    reordered = ld.Likelihood([second, first])
    fit = original.fit(terminators=[ld.ganesh.MaxSteps(1)])
    assert isinstance(fit, ld.FitResult)

    bound = fit.artifact().bind(reordered)

    assert bound.parameter_names == ['b', 'a']
    expected = dict(zip(fit.parameter_names, fit.values, strict=True))
    np.testing.assert_allclose(bound.values, [expected['b'], expected['a']])
    assert bound.outcome == 'not_converged'


def test_fit_artifact_archive_round_trip_and_rejects_corruption(tmp_path: Path) -> None:
    target = likelihood()
    fit = target.fit(terminators=[ld.ganesh.MaxSteps(100)])
    assert isinstance(fit, ld.FitResult)
    artifact = fit.artifact()
    path = tmp_path / 'fit.laddu'

    artifact.save(path)
    restored = ld.FitArtifact.load(path)

    assert restored.artifact_kind == artifact.artifact_kind
    assert restored.parameter_names == artifact.parameter_names
    np.testing.assert_allclose(restored.values, artifact.values)
    assert restored.covariance is not None
    assert artifact.covariance is not None
    np.testing.assert_allclose(restored.covariance, artifact.covariance)
    assert restored.diagnostics == artifact.diagnostics
    assert restored.aic == artifact.aic
    assert restored.bic == artifact.bic
    criteria = restored.information_criteria
    original_criteria = artifact.information_criteria
    assert criteria is not None
    assert original_criteria is not None
    assert criteria.data_objective == pytest.approx(original_criteria.data_objective)
    assert criteria.n_free_parameters == original_criteria.n_free_parameters == 1
    assert criteria.n_observations == original_criteria.n_observations
    bound = restored.bind(target)
    np.testing.assert_allclose(bound.values, artifact.values)
    assert bound.aic == restored.aic
    assert bound.bic == restored.bic
    bound_criteria = bound.information_criteria
    assert bound_criteria is not None
    assert bound_criteria.data_objective == criteria.data_objective
    assert bound_criteria.n_free_parameters == criteria.n_free_parameters
    assert bound_criteria.n_observations == criteria.n_observations
    with pytest.raises(ld.LadduError, match='already exists'):
        artifact.save(path)
    artifact.save(path, overwrite=True)

    damaged = bytearray(path.read_bytes())
    damaged[-1] ^= 0xFF
    path.write_bytes(damaged)
    with pytest.raises(ld.LadduError, match='checksum'):
        ld.FitArtifact.load(path)

    path.write_bytes(b'LADDUFIT\n')
    with pytest.raises(ld.LadduError, match='truncated'):
        ld.FitArtifact.load(path)


def test_fit_artifact_rejects_malformed_covariance_shape(tmp_path: Path) -> None:
    fit = likelihood().fit(terminators=[ld.ganesh.MaxSteps(100)])
    assert isinstance(fit, ld.FitResult)
    artifact = fit.artifact()
    path = tmp_path / 'malformed-shape.laddu'
    artifact.save(path)
    archive = path.read_bytes()
    header = len(b'LADDUFIT\n')
    manifest_length = int.from_bytes(archive[header : header + 8], 'little')
    start = header + 8
    manifest = json.loads(archive[start : start + manifest_length])
    next(entry for entry in manifest['payloads'] if entry['role'] == 'covariance')['shape'] = []
    encoded = json.dumps(manifest).encode()
    path.write_bytes(b'LADDUFIT\n' + len(encoded).to_bytes(8, 'little') + encoded + archive[start + manifest_length :])
    with pytest.raises(ld.LadduError, match='shape'):
        ld.FitArtifact.load(path)


def test_committed_v1_fit_artifact_fixture_remains_readable() -> None:
    artifact = ld.FitArtifact.load(Path(__file__).parent / 'fixtures' / 'fit_artifact_v1.laddu')
    assert artifact.schema_version == 1
    assert artifact.parameter_names == ['a']
    assert np.isfinite(artifact.objective)
    assert artifact.aic is None
    assert artifact.bic is None
    assert artifact.information_criteria is None


def test_fit_artifact_round_trips_parameter_ensemble_identity(tmp_path: Path) -> None:
    fit = likelihood().fit(terminators=[ld.ganesh.MaxSteps(100)])
    assert isinstance(fit, ld.FitResult)
    artifact = fit.artifact()
    ensemble = ld.Ensemble.from_arrays([[0.1], [0.2]], parameter_names=['a'], source_id=ENSEMBLE_SOURCE_ID)
    artifact = artifact.with_ensemble(ensemble)
    path = tmp_path / 'ensemble.laddu'

    artifact.save(path)
    restored = ld.FitArtifact.load(path)

    assert restored.ensemble is not None
    assert restored.ensemble.source_id == ENSEMBLE_SOURCE_ID
    assert restored.ensemble.draw_ids == [0, 1]
    assert restored.ensemble.draws == [[0.1], [0.2]]
    assert restored.ensemble.bootstrap_seed is None
    assert not restored.ensemble.requires_external_datasets
    rebuilt = restored.ensemble.to_ensemble()
    assert rebuilt.source_id == ensemble.source_id
    np.testing.assert_allclose(rebuilt.draws, ensemble.draws)


def test_artifact_reconstructs_yields_without_refitting(tmp_path: Path) -> None:
    target = likelihood()
    fit = target.fit(terminators=[ld.ganesh.MaxSteps(100)])
    assert isinstance(fit, ld.FitResult)
    generated = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.1, 0.3, 0.5, 0.9]}, weights=[1.0] * 4)
    ensemble = ld.Ensemble.from_arrays(
        [[float(fit.values[0])], [float(fit.values[0]) + 0.01]],
        parameter_names=['a'],
        source_id=73,
    )
    original = target.yield_context('signal', generated_mc=generated, parameters=fit.values, ensemble=ensemble)
    path = tmp_path / 'reconstruct.laddu'
    fit.artifact().with_ensemble(ensemble).save(path)

    reconstructed = ld.FitArtifact.load(path).yield_context(target, 'signal', generated_mc=generated)

    assert reconstructed.selected_yield().central == original.selected_yield().central
    assert reconstructed.selected_yield().draws.tolist() == pytest.approx(original.selected_yield().draws.tolist())
    assert reconstructed.rate_closure().status == original.rate_closure().status


def test_explicit_parameter_migration_and_snapshot_identity(tmp_path: Path) -> None:
    source = likelihood()
    fit = source.fit(terminators=[ld.ganesh.MaxSteps(1)])
    assert isinstance(fit, ld.FitResult)
    artifact = fit.artifact()
    data = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.2, 0.4]}, weights=[1.0, 1.0])
    x = ld.scalar('x')
    renamed = ld.Likelihood(
        [
            ld.NLL(
                ld.Model((ld.parameter('renamed', initial=0.5) * x + 1.0).norm_sqr()),
                data=data,
                accepted_mc=data,
                name='signal',
            )
        ]
    )
    bound = artifact.bind_with_parameter_map(renamed, {'a': 'renamed'})
    assert bound.parameter_names == ['renamed']
    assert bound.migration == [('a', 'renamed')]

    structurally_changed = ld.Likelihood(
        [
            ld.NLL(
                ld.Model((ld.parameter('renamed', initial=0.5) * x + 2.0).norm_sqr()),
                data=data,
                accepted_mc=data,
                name='signal',
            )
        ]
    )
    with pytest.raises(ld.LadduError, match='fingerprint'):
        artifact.bind_with_parameter_map(structurally_changed, {'a': 'renamed'})

    snapshot = ld.AnalysisSnapshot()
    snapshot.add_fit('fits/main', artifact)
    snapshot.alias_fit('fits/reference', 'fits/main')
    assert snapshot.fit('fits/main') is snapshot.fit('fits/reference')
    with pytest.raises(ld.LadduError, match='duplicate'):
        snapshot.add_fit('fits/main', artifact)
    assert snapshot.fit('fits/main') is snapshot.fit('fits/reference')

    path = tmp_path / 'analysis.laddu'
    snapshot.save(path)
    restored = ld.AnalysisSnapshot.load(path)
    assert restored.fit('fits/main') is restored.fit('fits/reference')
    np.testing.assert_allclose(restored.fit('fits/main').values, artifact.values)
    np.testing.assert_allclose(restored.fit('fits/main').bind(source).values, artifact.values)
    generated = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.1, 0.3, 0.5]}, weights=[1.0] * 3)
    embedded_yield = restored.fit('fits/main').yield_context(source, 'signal', generated_mc=generated)
    standalone_yield = artifact.yield_context(source, 'signal', generated_mc=generated)
    assert embedded_yield.selected_yield().central == standalone_yield.selected_yield().central
    damaged = bytearray(path.read_bytes())
    damaged[-1] ^= 0xFF
    path.write_bytes(damaged)
    with pytest.raises(ld.LadduError, match=r'fits/main.*checksum'):
        ld.AnalysisSnapshot.load(path)


def test_failed_replica_ids_preserve_gaps(tmp_path: Path) -> None:
    fit = likelihood().fit(terminators=[ld.ganesh.MaxSteps(1)])
    assert isinstance(fit, ld.FitResult)
    artifact = fit.artifact()
    ensemble = ld.Ensemble.from_arrays([[0.1], [0.3]], parameter_names=['a'], source_id=12)
    artifact = artifact.with_ensemble(ensemble).with_failed_replicas([(1, 7, 'failed')])
    attached = artifact.ensemble
    assert attached is not None
    assert attached.draw_ids == [0, 2]
    path = tmp_path / 'failed-replica.laddu'
    artifact.save(path)
    restored = ld.FitArtifact.load(path)
    restored_ensemble = restored.ensemble
    assert restored_ensemble is not None
    assert restored_ensemble.draw_ids == [0, 2]


def test_partial_bootstrap_retains_all_failed_draw_ids() -> None:
    target = likelihood()
    result = target.bootstrap_fit(
        3,
        seed=(1 << 64) - 1,
        partial=True,
        default_callbacks=False,
        terminators=[ld.ganesh.MaxSteps(1)],
    )

    assert isinstance(result, ld.BootstrapFitResult)
    assert result.ensemble is None
    assert not result.successes
    assert [(draw, seed) for draw, seed, _ in result.failures] == [(0, (1 << 64) - 1), (1, 0), (2, 1)]
    assert all('Maximum number of steps' in str(error) for _, _, error in result.failures)


def test_strict_bootstrap_error_identifies_draw_and_preserves_cause() -> None:
    dataset = ld.Dataset.from_arrays(p4s={}, scalars={'x': [1.0]}, weights=[1.0])
    model = ld.Model(ld.parameter('a', initial=0.0).norm_sqr() * ld.scalar('x'))
    target = ld.Likelihood([ld.NLL(model, data=dataset, accepted_mc=dataset, name='signal')])

    seed = 17
    with pytest.raises(ld.BootstrapFitError, match=f'resample seed {seed}') as exc:
        target.bootstrap_fit(3, seed=seed)
    assert exc.value.draw_id == 0
    assert exc.value.seed == seed
    assert isinstance(exc.value.__cause__, ld.FitDomainError)


def test_sparse_bootstrap_ensemble_round_trips_original_ids(tmp_path: Path) -> None:
    def dataset(values: list[float]) -> ld.Dataset:
        return ld.Dataset.from_arrays(p4s={}, scalars={'x': values}, weights=[1.0] * len(values))

    model = ld.Model(ld.scalar('x') + ld.parameter('a', initial=0.0, bounds=(0.0, 3.0)))
    target = ld.Likelihood(
        [ld.NLL(model, data=dataset([0.0, 1.0, 2.0]), accepted_mc=dataset([1.0, 2.0]), name='signal')]
    )
    config = ld.ganesh.LBFGSBConfig(error_mode='skip')
    result = target.bootstrap_fit(12, seed=17, partial=True, config=config)
    assert result.ensemble is not None
    assert result.ensemble.draw_ids == [1, 3, 4]
    assert [draw for draw, _, _ in result.successes] == result.ensemble.draw_ids
    for draw, seed, fit in result.successes:
        assert seed == 17 + draw
        assert target.bootstrap(seed=seed).value(fit.values) == pytest.approx(fit.objective)

    fit = target.fit(initial=[1.0], config=config)
    assert isinstance(fit, ld.FitResult)
    artifact = fit.artifact().with_ensemble(result.ensemble)
    path = tmp_path / 'sparse.laddu'
    artifact.save(path)
    saved = ld.FitArtifact.load(path)
    assert saved.ensemble is not None
    assert saved.ensemble.to_ensemble().draw_ids == [1, 3, 4]

    artifact.with_failed_replicas([(draw, seed, str(error)) for draw, seed, error in result.failures]).save(
        path, overwrite=True
    )
    saved = ld.FitArtifact.load(path)
    assert saved.ensemble is not None
    assert saved.ensemble.draw_ids == [1, 3, 4]
    assert [draw for draw, _, _ in saved.ensemble.failures] == [0, 2, 5, 6, 7, 8, 9, 10, 11]


def test_periodic_fit_endpoint_round_trips_to_projection() -> None:
    phase = ld.parameter('phase', initial=-np.pi, bounds=(-np.pi, np.pi), periodic=True)
    data = ld.Dataset.from_arrays(p4s={}, scalars={'x': [1.0, 2.0]}, weights=[1.0, 1.0])
    model = ld.Model(1.0 + (phase.cos() + 1.0) * ld.scalar('x'))
    target = ld.Likelihood([ld.NLL(model, data=data, accepted_mc=data, name='signal')])

    with pytest.raises(ld.LadduError):
        target.fit(initial=[np.pi])
    fit = target.fit(config=ld.ganesh.LBFGSBConfig(error_mode='skip'))
    assert isinstance(fit, ld.FitResult)
    assert fit.converged
    np.testing.assert_array_equal(fit.values, [-np.pi])
    values = fit.artifact().bind(target).values
    integrals = target.intensity_integrals('signal', generated_mc=data)
    assert integrals.accepted_integral(values) == pytest.approx(2.0)
    assert integrals.generated_integral(values) == pytest.approx(2.0)
