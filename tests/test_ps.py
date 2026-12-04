import unittest
from math import pi

from sntools.interaction_channels import ps

from ._crosssectiontest import assert_rate, integrate_rate


class ProtonScatteringTest(unittest.TestCase):
    def test_integrated_recoil_polynomial(self):
        # Integrate the Beacom, Farr & Vogel recoil spectrum analytically
        # (arXiv:hep-ph/0205220), with this channel's constant couplings.
        mass, vector, axial = ps.mP, ps.cV, ps.cA_0
        for e_nu in (5, 25, 60):
            endpoint = 2 * e_nu**2 / (mass + 2 * e_nu)
            z_max = endpoint / e_nu
            for flavor, sign in (("e", 1), ("x", 1), ("eb", -1), ("xb", -1)):
                with self.subTest(e_nu=e_nu, flavor=flavor):
                    channel = ps.Channel(flavor)
                    left, right = vector + sign * axial, vector - sign * axial
                    expected = ps.gF**2 * mass * endpoint / (2 * pi) * (
                        left**2 + right**2 * (1 - z_max + z_max**2 / 3)
                        - left * right * mass * endpoint / (2 * e_nu**2)
                    )
                    lo, hi = channel.bounds_eE(e_nu)
                    self.assertAlmostEqual(lo, mass)
                    self.assertAlmostEqual(hi - mass, endpoint)
                    actual = integrate_rate(lambda e_p: channel.dSigma_dE(e_nu, e_p), lo, hi)
                    assert_rate(self, actual, expected, rtol=1e-6)
                    self.assertEqual(channel.dSigma_dE(e_nu, lo - endpoint / 2), 0)
                    self.assertEqual(channel.dSigma_dE(e_nu, hi + endpoint / 2), 0)

    def test_leading_order_recoil_and_angular_jacobian(self):
        channel = ps.Channel("e")
        self.assertEqual(channel.dSigma_dE(0, ps.mP), 0)
        for e_nu in (5, 25, 60):
            with self.subTest(e_nu=e_nu):
                mass = ps.mP
                ratio = e_nu / mass
                self.assertEqual(channel.dSigma_dCosT(e_nu, -0.5), 0)
                for cosine in (0.25, 0.65):
                    exact = 2 * mass * (ratio * cosine)**2 / (
                        (1 + ratio)**2 - (ratio * cosine)**2
                    )
                    recoil = channel.get_eE(e_nu, cosine) - mass
                    # Dropping recoil terms in the denominator overestimates T
                    # by at most (1 + E_nu/m_p)^2 - 1 in relative terms.
                    self.assertGreaterEqual(recoil, exact)
                    assert_rate(self, recoil, exact, rtol=2 * ratio + ratio**2)
                # Compare areas strictly within the range where the approximate
                # angle-to-energy map lies inside the exact recoil support.
                lo, hi = 0.25, 0.65
                energy_rate = integrate_rate(
                    lambda e_p: channel.dSigma_dE(e_nu, e_p),
                    channel.get_eE(e_nu, lo), channel.get_eE(e_nu, hi),
                )
                angle_rate = integrate_rate(
                    lambda cos_t: channel.dSigma_dCosT(e_nu, cos_t), lo, hi
                )
                self.assertGreater(energy_rate, 0)
                assert_rate(self, angle_rate, energy_rate, rtol=1e-6)
