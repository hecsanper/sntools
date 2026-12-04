import unittest
from unittest.mock import patch

from sntools.interaction_channels import cherenkov_threshold, o16e, o16eb

from ._crosssectiontest import CM2_TO_MEV2, assert_line, assert_rate, integrate_rate

# Group energies (MeV) from Table 4 and group rates (10^-41 cm^2)
# from Table 3 of https://arxiv.org/abs/1809.08398.
OXYGEN_CHANNELS = (
    (o16e, "e", (15.21, 22.47, 25.51, 29.35), (
        (50, (1.70, 2.70, 0.330, 1.36)),
        (60, (3.82, 6.78, 1.11, 3.92)),
    )),
    (o16eb, "eb", (11.23, 18.50, 21.54, 25.38), (
        (50, (1.09, 1.32, 0.745, 0.755)),
        (60, (2.03, 2.75, 1.68, 1.76)),
    )),
)


class OxygenChargedCurrentTest(unittest.TestCase):
    def test_group_areas_against_shell_model(self):
        # Eq. 4 is a fit to Table 3. At these energies the published
        # coefficients differ from the table by up to about 13%.
        for module, flavor, excitation, rows in OXYGEN_CHANNELS:
            channel = module.Channel(flavor)
            for e_nu, rates in rows:
                for group, (loss, rate) in enumerate(zip(excitation, rates), 1):
                    with self.subTest(flavor=flavor, e_nu=e_nu, group=group):
                        center = e_nu - loss
                        self.assertAlmostEqual(channel.get_eE(e_nu, level=group), center)
                        assert_line(
                            self, channel, e_nu, center, module.epsilon,
                            rate * 1e-41 * CM2_TO_MEV2, rtol=0.15,
                        )
                area = integrate_rate(
                    lambda e_e: channel.dSigma_dE(e_nu, e_e),
                    *channel.bounds_eE(e_nu),
                    points=channel._opts(e_nu)["points"],
                )
                assert_rate(self, channel.total_sigma(e_nu), area, rtol=1e-6)

    def test_group_thresholds_and_sampling(self):
        for module, flavor, excitation, _ in OXYGEN_CHANNELS:
            channel = module.Channel(flavor)
            self.assertAlmostEqual(channel.bounds_eNu[0], excitation[0] + cherenkov_threshold)
            for group, loss in enumerate(excitation, 1):
                with self.subTest(flavor=flavor, group=group):
                    threshold = loss + cherenkov_threshold
                    below, above = threshold - 0.01, threshold + 0.01
                    self.assertEqual(channel.dSigma_dE(below, below - loss), 0)
                    self.assertIsNone(channel.get_eE(below, level=group))
                    self.assertGreater(channel.dSigma_dE(above, above - loss), 0)
                    # Propose the newly allowed group and force acceptance.
                    with patch.object(module.random, "choice", side_effect=lambda rows: rows[-1]):
                        with patch.object(module.random, "random", side_effect=[0]):
                            self.assertAlmostEqual(channel.get_eE(above), above - loss)

    def test_angular_weight(self):
        for module, flavor, excitation, _ in OXYGEN_CHANNELS:
            channel = module.Channel(flavor)
            # Eq. B7 of arXiv:hep-ph/0307050 approaches a slope of -1/3
            # when the fourth-power energy term vanishes.
            origin = 15 if flavor == "e" else excitation[0]
            e_nu = 50
            x = ((e_nu - origin) / 25)**4
            slope = (1 + x) / (3 + x)
            with self.subTest(flavor=flavor):
                for cosine in (-0.75, 0, 0.75):
                    self.assertAlmostEqual(channel.dSigma_dCosT(e_nu, cosine), 1 - slope * cosine)
                for cosine in (-1.01, 1.01):
                    self.assertEqual(channel.dSigma_dCosT(e_nu, cosine), 0)
