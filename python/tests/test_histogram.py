# ruff: noqa: S101

import unittest

import laddu as ld
import numpy as np
import pytest

EXPECTED_OVERFLOW = 2.0
EXPECTED_JOINT_OUT_OF_RANGE_COUNT = 2
EXPECTED_JOINT_OUT_OF_RANGE_WEIGHT = 3.5


class HistogramTests(unittest.TestCase):
    def test_arithmetic_reports_only_honest_uncertainties(self) -> None:
        left = ld.Histogram.from_values([0.25], bins=1, limits=(0.0, 1.0), weights=[2.0])
        right = ld.Histogram.from_values([0.25], bins=1, limits=(0.0, 1.0), weights=[3.0])

        conservative = left + right
        assert conservative.counts == [5.0]
        assert conservative.uncertainty_status == 'unavailable_covariance'
        assert conservative.reported_errors is None

        correlated = left + left
        assert correlated.counts == [4.0]
        assert correlated.uncertainty_status == 'unavailable_covariance'
        assert correlated.reported_errors is None

        asserted = left.add(right, independent=True)
        assert asserted.reported_errors == [13.0**0.5]
        assert (left.scaled(-2.0)).counts == [-4.0]

        joint_left = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.25]}, weights=[2.0]).joint_histogram(
            [ld.scalar('x')], bin_edges=[[0.0, 1.0]]
        )
        joint_correlated = joint_left - joint_left
        assert joint_correlated.uncertainty_status == 'unavailable_covariance'
        assert joint_correlated.reported_errors is None

        incompatible = ld.Histogram.from_values([0.25], bins=1, limits=(0.0, 2.0))
        with pytest.raises(ld.LadduError, match='identical bin edges'):
            _ = left + incompatible

    def test_joint_histogram_exposes_row_major_shape_and_diagnostics(self) -> None:
        dataset = ld.Dataset.from_arrays(
            p4s={},
            scalars={
                'x': np.array([0.0, 1.0, 0.0, np.nan]),
                'y': np.array([10.0, 10.0, 20.0, 10.0]),
            },
            weights=np.array([1.0, -2.0, 3.0, 4.0]),
        )

        histogram = dataset.joint_histogram(
            [ld.scalar('x'), ld.scalar('y')],
            bin_edges=[[0.0, 1.0, 2.0], [0.0, 15.0, 25.0]],
        )

        assert histogram.shape == [2, 2]
        np.testing.assert_array_equal(histogram.values, [[1.0, 3.0], [-2.0, 0.0]])
        np.testing.assert_array_equal(histogram.errors, [[1.0, 3.0], [2.0, 0.0]])
        np.testing.assert_array_equal(
            histogram.squared_weight_constituents,
            [[1.0, 9.0], [4.0, 0.0]],
        )
        assert histogram.diagnostics.nonfinite_count == 1
        assert histogram.diagnostics.out_of_range_count == 0

    def test_dataset_histogram_evaluates_observable_and_weight_expressions(self) -> None:
        dataset = ld.Dataset.from_arrays(
            p4s={},
            scalars={'x': [-1.0, 0.0, 1.0, 2.0]},
            weights=[0.5, 1.0, 1.5, 2.0],
        )

        weighted = dataset.histogram(
            ld.scalar('x'),
            bin_edges=[-2.0, 0.0, 2.0],
            weight=ld.scalar('x') + 2.0,
        )
        custom_only = dataset.histogram(
            ld.scalar('x'),
            bin_edges=[-2.0, 0.0, 2.0],
            event_weights=False,
            weight=ld.scalar('x') + 2.0,
        )

        assert weighted.counts == [0.5, 6.5]
        assert weighted.squared_weight_constituents() == ([0.25, 24.25], 0.0, 64.0)
        assert custom_only.counts == [1.0, 5.0]
        assert custom_only.squared_weight_constituents() == ([1.0, 13.0], 0.0, 16.0)

    def test_dataset_histogram_accepts_polar_cosines_in_lab_and_rest_frames(self) -> None:
        dataset = ld.Dataset.from_arrays(
            p4s={
                'a': np.array([[2.0, 1.0, 0.0, 1.0], [2.0, 1.0, 0.0, -1.0]]),
                'parent': np.array([[4.0, 0.0, 0.0, 1.0], [4.0, 0.0, 0.0, 1.0]]),
            },
            scalars={},
        )
        channel = ld.Channel(
            'decay',
            edges=[ld.Edge('parent', p4='parent'), ld.Edge('a', p4='a'), ld.Edge('b')],
            vertices=[ld.Vertex('decay', incoming=['parent'], outgoing=['a', 'b'])],
        )
        lab = ld.Vec3.event('a').costheta()
        rest = channel.vertex('decay').costheta('a', z_axis=ld.Vec3.z(), y_hint=ld.Vec3.y())
        for angle in [lab, rest]:
            assert dataset.histogram(angle, bin_edges=[-1.0, 0.0, 1.0]).counts == [1.0, 1.0]

    def test_real_kinematic_magnitude_and_energy_keep_complex_mass_available(self) -> None:
        dataset = ld.Dataset.from_arrays(p4s={'a': np.array([[1.0, 3.0, 0.0, 0.0]])}, scalars={})
        p4 = ld.Vec4.event('a')
        momentum = ld.Vec3.event('a')
        assert dataset.histogram(momentum.mag(), bin_edges=[0.0, 4.0]).counts == [1.0]
        assert dataset.histogram(momentum.with_mass(4.0).e, bin_edges=[4.0, 6.0]).counts == [1.0]
        np.testing.assert_allclose(dataset.evaluate(p4.mass()), [np.sqrt(8.0) * 1j])
        np.testing.assert_allclose(ld.Model(ld.Vec3(ld.complex(0.0, 2.0), 0.0, 0.0).mag()).evaluate(), 2j)

    def test_dataset_histogram_accepts_real_logarithms(self) -> None:
        dataset = ld.Dataset.from_arrays(p4s={}, scalars={'x': [1.0, 2.0]})
        histogram = dataset.histogram(ld.scalar('x').log(), bin_edges=[-0.5, 0.5, 1.0])
        assert histogram.counts == [1.0, 1.0]

    def test_dataset_histogram_matches_streaming_batches_and_selected_views(self) -> None:
        def batches(**_plan: int | None):
            yield {
                'p4s': {},
                'scalars': {'x': np.array([-1.0, 0.0])},
                'weights': np.array([0.5, 1.0]),
            }
            yield {
                'p4s': {},
                'scalars': {'x': np.array([1.0, 2.0])},
                'weights': np.array([1.5, 2.0]),
            }

        streamed = ld.Dataset.from_batches(
            batches,
            schema={'p4s': [], 'scalars': ['x'], 'weights': True},
            cache='streaming',
        )
        selected = streamed.select(ld.scalar('x') >= 0.0)
        histogram = selected.histogram(ld.scalar('x'), bin_edges=[0.0, 1.0, 2.0])

        assert histogram.counts == [1.0, 1.5]
        assert histogram.overflow == EXPECTED_OVERFLOW
        assert histogram.squared_weight_constituents() == ([1.0, 2.25], 0.0, 4.0)

        joint = selected.joint_histogram(
            [ld.scalar('x'), ld.scalar('x') + 1.0],
            bin_edges=[[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
        )
        assert joint.shape == [2, 2]
        np.testing.assert_array_equal(joint.values, [[0.0, 1.0], [0.0, 0.0]])
        assert joint.diagnostics.out_of_range_count == EXPECTED_JOINT_OUT_OF_RANGE_COUNT
        assert joint.diagnostics.out_of_range_weight == EXPECTED_JOINT_OUT_OF_RANGE_WEIGHT

        resident = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.0, 1.0, 2.0]}, weights=[1.0, 1.5, 2.0])
        resident_joint = resident.joint_histogram(
            [ld.scalar('x'), ld.scalar('x') + 1.0],
            bin_edges=[[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
        )
        assert resident_joint.to_json() == joint.to_json()

    def test_joint_histogram_merge_is_atomic_and_roundtrips(self) -> None:
        left_data = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.0]}, weights=[2.0])
        right_data = ld.Dataset.from_arrays(p4s={}, scalars={'x': [1.0]}, weights=[-3.0])
        left = left_data.joint_histogram([ld.scalar('x')], bin_edges=[[0.0, 1.0, 2.0]])
        right = right_data.joint_histogram([ld.scalar('x')], bin_edges=[[0.0, 1.0, 2.0]])

        left.merge(right)
        np.testing.assert_array_equal(left.values, [2.0, -3.0])
        np.testing.assert_array_equal(left.squared_weight_constituents, [4.0, 9.0])
        assert ld.JointHistogram.from_json(left.to_json()).to_json() == left.to_json()

        incompatible = right_data.joint_histogram([ld.scalar('x')], bin_edges=[[0.0, 2.0]])
        before = left.to_json()
        with pytest.raises(ld.LadduError, match='identical ordered axes'):
            left.merge(incompatible)
        assert left.to_json() == before

    def test_dataset_histogram_rejects_invalid_edges_values_and_weights(self) -> None:
        dataset = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.0]}, weights=[1.0])
        with pytest.raises(ld.LadduError, match='strictly increasing'):
            dataset.histogram(ld.scalar('x'), bin_edges=[0.0, 0.0])

        nonfinite = ld.Dataset.from_arrays(p4s={}, scalars={'x': [np.nan]}, weights=[1.0])
        with pytest.raises(ld.LadduError, match='expected finite'):
            nonfinite.histogram(ld.scalar('x'), bin_edges=[0.0, 1.0])

        invalid_weight = ld.Dataset.from_arrays(p4s={}, scalars={'x': [0.0], 'w': [np.nan]}, weights=[1.0])
        with pytest.raises(ld.LadduError, match='expected finite'):
            invalid_weight.histogram(
                ld.scalar('x'),
                bin_edges=[-1.0, 1.0],
                weight=ld.scalar('w'),
            )

    def test_disjoint_weighted_histograms_merge_empirical_uncertainties(self) -> None:
        left = ld.Histogram.from_values([-0.1, 0.25], bins=2, limits=(0.0, 1.0), weights=[-2.0, 3.0])
        right = ld.Histogram.from_values([0.25, 0.75, 1.0], bins=2, limits=(0.0, 1.0), weights=[-4.0, 5.0, 6.0])

        left.merge(right)

        sumw2, underflow_sumw2, overflow_sumw2 = left.squared_weight_constituents()
        assert left.counts == [-1.0, 5.0]
        assert sumw2 == [25.0, 25.0]
        assert left.errors == [5.0, 5.0]
        expected_flow = (-2.0, 4.0, 6.0, 36.0)
        assert (left.underflow, underflow_sumw2, left.overflow, overflow_sumw2) == expected_flow

    def test_incompatible_merge_is_atomic(self) -> None:
        histogram = ld.Histogram.from_values([0.25], bins=2, limits=(0.0, 1.0))
        before = histogram.to_json()
        incompatible = ld.Histogram([0.0, 0.0], bin_edges=[0.0, 0.25, 1.0])

        with pytest.raises(ld.LadduError, match='identical bin edges'):
            histogram.merge(incompatible)

        assert histogram.to_json() == before

        empirical = ld.Histogram.from_values([], bins=2, limits=(0.0, 1.0))
        manual = ld.Histogram([0.0, 0.0], bin_edges=[0.0, 0.5, 1.0])
        with pytest.raises(ld.LadduError, match='fill and uncertainty policies'):
            empirical.merge(manual)


if __name__ == '__main__':
    unittest.main()
