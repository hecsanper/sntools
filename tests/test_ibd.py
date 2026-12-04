import unittest
from math import sqrt

import numpy as np

from sntools.interaction_channels import ibd

from ._crosssectiontest import assert_rate, integrate_rate


def assert_event_conservation(test, event):
    e_nu = event.incoming_particles[0][1]
    proton_energy = event.incoming_particles[1][1]
    lepton, neutron = event.outgoing_particles
    test.assertAlmostEqual(e_nu + proton_energy, lepton[1] + neutron[1], places=8)
    momenta = []
    for particle, mass in ((lepton, ibd.mE), (neutron, ibd.mN)):
        direction = np.asarray(particle[2:])
        test.assertAlmostEqual(np.linalg.norm(direction), 1)
        energy = particle[1]
        momenta.append(sqrt((energy - mass) * (energy + mass)) * direction)
    np.testing.assert_allclose(momenta[0] + momenta[1], [0, 0, e_nu], rtol=0, atol=1e-8)


class IBDTest(unittest.TestCase):
    def setUp(self):
        self.channel = ibd.Channel("eb")

    def test_threshold_from_invariant_mass(self):
        # At threshold the final particles are at rest in the CM frame.
        mass_sum = ibd.mN + ibd.mE
        mass_difference = mass_sum - ibd.mP
        expected = mass_difference * (mass_sum + ibd.mP) / (2 * ibd.mP)
        self.assertAlmostEqual(self.channel.bounds_eNu[0], expected)
        self.assertEqual(self.channel.dSigma_dE(expected - 0.001, ibd.mE), 0)

    def test_energy_support_and_angular_integral(self):
        for e_nu in (3, 20, 50):
            with self.subTest(e_nu=e_nu):
                lo, hi = self.channel.bounds_eE(e_nu)
                self.assertAlmostEqual(lo, self.channel.get_eE(e_nu, -1), places=8)
                self.assertAlmostEqual(hi, self.channel.get_eE(e_nu, 1), places=8)
                self.assertEqual(self.channel.dSigma_dE(e_nu, lo - 0.01), 0)
                self.assertEqual(self.channel.dSigma_dE(e_nu, hi + 0.01), 0)
                energy_rate = integrate_rate(lambda e_e: self.channel.dSigma_dE(e_nu, e_e), lo, hi)
                angle_rate = integrate_rate(
                    lambda cos_t: self.channel.dSigma_dCosT(e_nu, cos_t), -1, 1
                )
                self.assertGreater(energy_rate, 0)
                assert_rate(self, angle_rate, energy_rate, rtol=1e-6)

    def test_event_conservation(self):
        for e_nu in (3, 20, 50):
            with self.subTest(e_nu=e_nu):
                event = self.channel.generate_event(e_nu, 0.8, 0, 0.6)
                assert_event_conservation(self, event)
