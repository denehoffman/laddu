# ruff: noqa: PT027, S101

import unittest
from fractions import Fraction
from typing import assert_type

import laddu as ld

PION_MASS = 0.1349768


def test_builtin_particles_are_typed_particle_instances() -> None:
    electron = assert_type(ld.particles.ELECTRON, ld.Particle)
    positron = assert_type(ld.particles.POSITRON, ld.Particle)
    assert isinstance(electron, ld.Particle)
    assert electron.parity == ld.Parity.POSITIVE
    assert positron.parity == ld.Parity.NEGATIVE


class ParticleConstructionTests(unittest.TestCase):
    def test_constructor_applies_related_properties_as_one_validated_update(self) -> None:
        particle = ld.Particle(
            'pi0',
            species='pi0',
            self_conjugate=True,
            spin=0,
            c_parity=ld.Parity.POSITIVE,
            statistics=ld.Statistics.BOSON,
            mass=PION_MASS,
            ids={'pdg': 111},
        )

        assert particle.species == 'pi0'
        assert particle.antiparticle_species == 'pi0'
        assert particle.self_conjugate is True
        assert particle.charge == 0
        assert particle.statistics == ld.Statistics.BOSON
        assert particle.mass == PION_MASS
        assert particle.ids == {'pdg': 111}

    def test_constructor_rejects_inconsistent_invariants(self) -> None:
        with self.assertRaises(ld.LadduError):
            ld.Particle(self_conjugate=True, charge=1)

        with self.assertRaises(ld.LadduError):
            ld.Particle(spin=0, statistics=ld.Statistics.FERMION)

    def test_constructor_rejects_invalid_mass(self) -> None:
        for mass in (-1.0, float('inf'), float('nan')):
            with (
                self.subTest(mass=mass),
                self.assertRaisesRegex(
                    ValueError,
                    'particle mass must be finite and non-negative',
                ),
            ):
                ld.Particle(mass=mass)


class QuantumNumberTests(unittest.TestCase):
    def test_projections_are_ascending_properties(self) -> None:
        assert [m.doubled for m in ld.J(1.5).projections] == [-3, -1, 1, 3]
        assert [m.doubled for m in ld.S(0.5).projections] == [-1, 1]
        assert [m.doubled for m in ld.L(1).projections] == [-2, 0, 2]

    def test_equal_quantum_numbers_and_numbers_have_equal_hashes(self) -> None:
        for value, number in (
            (ld.J(1), 1),
            (ld.S(1.5), Fraction(3, 2)),
            (ld.L(1), 1.0),
            (ld.M(-0.5), Fraction(-1, 2)),
            (ld.M(-1), -1),
        ):
            with self.subTest(value=value, number=number):
                assert value == number
                assert hash(value) == hash(number)
                lookup: dict[object, str] = {value: 'found'}
                assert lookup[number] == 'found'
        couplings: dict[tuple[ld.L, ld.S | ld.J], str] = {(ld.L(1), ld.S(1)): 'found'}
        assert couplings[(ld.L(1), ld.J(1))] == 'found'

    def test_rule_presets_are_shared_immutable_values(self) -> None:
        angular = assert_type(ld.RuleSet.ANGULAR, ld.RuleSet)
        strong = assert_type(ld.RuleSet.STRONG, ld.RuleSet)
        assert ld.RuleSet.ANGULAR is angular
        assert angular.enabled_rules == []
        assert angular.enforce('parity').enabled_rules == ['Parity']
        assert angular.enabled_rules == []
        assert strong.enabled_rules == ld.RuleSet.strong().enabled_rules
        assert ld.RuleSet.ELECTROMAGNETIC.enabled_rules == ld.RuleSet.electromagnetic().enabled_rules
        assert ld.RuleSet.WEAK.enabled_rules == ld.RuleSet.weak().enabled_rules

    def test_partial_wave_search_infers_an_orbital_range(self) -> None:
        selector = ld.SelectionRules(ld.RuleSet.ANGULAR)
        daughter = ld.Particle(spin=0)
        parent = ld.Particle(spin=8)
        waves = selector.allowed_partial_waves(parent, a=daughter, b=daughter)
        assert len(waves) == 1
        assert waves[0].wave.l == ld.L(8)
        assert not ld.SelectionRules.angular(max_l=2).allowed_partial_waves(parent, a=daughter, b=daughter)
        assert not selector.allowed_partial_waves(ld.Particle(spin=0.5), a=daughter, b=daughter)
        assert not selector.allowed_partial_waves(ld.Particle(), a=daughter, b=daughter)
        assert ld.RuleSet.ANGULAR.evaluate(parent, a=daughter, b=daughter, l=8, s=0).is_allowed

    def test_orbital_cap_accepts_l_float_and_fraction(self) -> None:
        parent = ld.Particle(spin=2)
        daughter = ld.Particle(spin=0)
        for max_l in (ld.L(1), 1.0, Fraction(1, 1)):
            with self.subTest(max_l=max_l):
                selectors = (
                    ld.SelectionRules(ld.RuleSet.ANGULAR, max_l=max_l),
                    ld.SelectionRules.angular(max_l=max_l),
                    ld.SelectionRules.strong(max_l=max_l),
                    ld.SelectionRules.electromagnetic(max_l=max_l),
                    ld.SelectionRules.weak(max_l=max_l),
                )
                for selector in selectors:
                    assert not selector.allowed_partial_waves(parent, a=daughter, b=daughter)


if __name__ == '__main__':
    unittest.main()
