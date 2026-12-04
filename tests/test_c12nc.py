import unittest

from sntools.interaction_channels import c12nc

from ._crosssectiontest import CM2_TO_MEV2, assert_isotropic, assert_line, assert_rate


class CarbonNeutralCurrentTest(unittest.TestCase):
    def test_gamma_line_and_rate(self):
        # Donnelly & Peccei, Phys. Rept. 50 (1979) 1, Eq. 4.53.
        # The channel uses the KARMEN normalization beta*kappa = 1.11.
        line_energy = 15.11
        excess = 10
        expected = 1.08e-38 * (1.11 * excess / 939)**2 * CM2_TO_MEV2
        for flavor in ("e", "eb", "x", "xb"):
            with self.subTest(flavor=flavor):
                channel = c12nc.Channel(flavor)
                self.assertAlmostEqual(channel.bounds_eNu[0], line_energy)
                self.assertEqual(channel.total_sigma(line_energy - 0.01), 0)
                self.assertEqual(channel.dSigma_dE(line_energy - 0.01, line_energy), 0)
                self.assertEqual(channel.total_sigma(line_energy), 0)
                for scale in (1, 2):
                    e_nu = line_energy + scale * excess
                    self.assertAlmostEqual(channel.get_eE(e_nu, -0.5), line_energy)
                    assert_rate(self, channel.total_sigma(e_nu), scale**2 * expected, rtol=1e-6)
                    assert_line(
                        self, channel, e_nu, line_energy, c12nc.epsilon, scale**2 * expected
                    )
                assert_isotropic(self, channel, line_energy + excess)
