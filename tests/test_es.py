import unittest
from math import sqrt

from sntools.interaction_channels import es

from ._crosssectiontest import CM2_TO_MEV2, assert_rate, integrate_rate


class ElectronScatteringTest(unittest.TestCase):
    def test_published_total_rates(self):
        # Bahcall et al., arXiv:astro-ph/9502003, Table VII, in 10^-46 cm^2.
        # Their zero recoil cutoff differs from the channel's by about 1 keV.
        # Allow 1% for the cutoff, table rounding and radiative approximations.
        for e_nu, rates in ((20, (1820, 316)), (50, (4590, 790))):
            for flavor, rate in zip(("e", "x"), rates):
                with self.subTest(e_nu=e_nu, flavor=flavor):
                    channel = es.Channel(flavor)
                    actual = integrate_rate(
                        lambda e_e: channel.dSigma_dE(e_nu, e_e),
                        *channel.bounds_eE(e_nu),
                    )
                    assert_rate(self, actual, rate * 1e-46 * CM2_TO_MEV2, rtol=0.01)

    def test_recoil_angle_and_jacobian(self):
        e_nu = 20
        mass = es.mE
        for flavor in ("e", "eb", "x", "xb"):
            channel = es.Channel(flavor)
            with self.subTest(flavor=flavor):
                lower, upper = channel.bounds_eE(e_nu)
                self.assertAlmostEqual(upper - mass, 2 * e_nu**2 / (mass + 2 * e_nu))
                self.assertAlmostEqual(channel.get_eE(e_nu, 1), upper)
                self.assertEqual(channel.dSigma_dE(e_nu, (mass + lower) / 2), 0)
                self.assertEqual(channel.dSigma_dE(channel.bounds_eNu[0] / 2, lower), 0)
                self.assertEqual(channel.dSigma_dCosT(e_nu, -0.5), 0)
                for cosine in (0.4, 0.8):
                    energy = channel.get_eE(e_nu, cosine)
                    recoil = energy - mass
                    momentum = sqrt(recoil * (recoil + 2 * mass))
                    # The outgoing neutrino is massless: (k - p_recoil)^2 = 0
                    # with p_recoil the electron's change in four-momentum.
                    self.assertAlmostEqual(momentum * cosine, recoil * (1 + mass / e_nu))
                    # Integrate over a bin to check the Jacobian without differentiating
                    # the production energy mapping.
                    high_cosine = cosine + 0.05
                    energy_rate = integrate_rate(
                        lambda e_e: channel.dSigma_dE(e_nu, e_e),
                        energy, channel.get_eE(e_nu, high_cosine),
                    )
                    angle_rate = integrate_rate(
                        lambda cos_t: channel.dSigma_dCosT(e_nu, cos_t), cosine, high_cosine
                    )
                    self.assertGreater(energy_rate, 0)
                    assert_rate(self, angle_rate, energy_rate, rtol=1e-5)
