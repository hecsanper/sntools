import unittest

from sntools.interaction_channels import c12e, c12eb, emass_threshold

from ._crosssectiontest import CM2_TO_MEV2, assert_isotropic, assert_line, assert_rate

# Table V of https://arxiv.org/abs/nucl-th/9903022, in 10^-42 cm^2.
ELECTRON_RATES = ((20, 0.285), (30, 5.65), (50, 59.9), (70, 247), (100, 979))
POSITRON_RATES = ((20, 0.800), (50, 41.4), (70, 130), (100, 386))

# Reaction energy offsets from arXiv:nucl-th/0001050 and arXiv:1507.05613.
CARBON_CHANNELS = (
    (c12e, "e", 17.338, ELECTRON_RATES),
    (c12eb, "eb", 14.39, POSITRON_RATES),
)


class CarbonChargedCurrentTest(unittest.TestCase):
    def test_published_totals_and_line_areas(self):
        for module, flavor, threshold, rows in CARBON_CHANNELS:
            channel = module.Channel(flavor)
            for e_nu, sigma in rows:
                with self.subTest(flavor=flavor, e_nu=e_nu):
                    expected = sigma * 1e-42 * CM2_TO_MEV2
                    center = e_nu - threshold + emass_threshold
                    self.assertAlmostEqual(channel.get_eE(e_nu), center)
                    assert_rate(self, channel.total_sigma(e_nu), expected, rtol=1e-6)
                    assert_line(self, channel, e_nu, center, module.epsilon, expected)

    def test_threshold_interpolation_and_isotropy(self):
        for module, flavor, threshold, rows in CARBON_CHANNELS:
            with self.subTest(flavor=flavor):
                channel = module.Channel(flavor)
                self.assertAlmostEqual(channel.bounds_eNu[0], threshold)
                self.assertEqual(channel.total_sigma(threshold - 0.01), 0)
                self.assertEqual(
                    channel.dSigma_dE(threshold - 0.01, emass_threshold - 0.01), 0
                )
                self.assertEqual(channel.total_sigma(threshold), 0)
                # The shape-preserving interpolant must rise between threshold
                # and the first positive table knot.
                first_knot = rows[0][0]
                midpoint = (threshold + first_knot) / 2
                self.assertGreater(channel.total_sigma(midpoint), 0)
                self.assertLess(channel.total_sigma(midpoint), channel.total_sigma(first_knot))
                assert_isotropic(self, channel, first_knot)
