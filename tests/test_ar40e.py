import unittest
from importlib.resources import files
from unittest.mock import patch

import numpy as np

from sntools.interaction_channels import ar40e, emass_threshold

from ._crosssectiontest import CM2_TO_MEV2, assert_isotropic, assert_rate, integrate_rate


class ArgonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = files("sntools.interaction_channels.data")
        cls.rates = np.loadtxt(data.joinpath("ar40e_marley_xsec.txt"))
        table = np.loadtxt(data.joinpath("ar40e_marley_cdf.dat"))
        cls.incident_energies = table[1:, 0]
        cls.invisible_edges = table[0, 1:]
        cls.cdf = table[1:, 1:]

    def setUp(self):
        self.channel = ar40e.Channel("e")

    def test_tabulated_total_rates(self):
        energies, rates = self.rates.T
        for energy in (5, 20, 85):
            index = np.searchsorted(energies, energy)
            e_nu, rate = energies[index], rates[index]
            with self.subTest(e_nu=e_nu):
                self.assertGreater(rate, 0)
                assert_rate(self, self.channel.total_sigma(e_nu), rate * 1e-42 * CM2_TO_MEV2,
                            rtol=1e-6)
        below = self.channel.bounds_eNu[0] - 0.01
        self.assertEqual(self.channel.total_sigma(below), 0)
        self.assertEqual(self.channel.dSigma_dE(below, emass_threshold), 0)

    def test_reconstructed_bin_probabilities(self):
        index = np.searchsorted(self.incident_energies, 40)
        left, right = self.incident_energies[index:index + 2]
        for e_nu, cdf in (
            (left, self.cdf[index]),
            ((left + right) / 2, (self.cdf[index] + self.cdf[index + 1]) / 2),
        ):
            out_lo, out_hi = self.channel.bounds_eE(e_nu)
            outgoing_edges = emass_threshold + e_nu - self.invisible_edges
            probabilities = np.diff(cdf)
            accepted = (outgoing_edges[1:] >= out_lo) & (outgoing_edges[:-1] <= out_hi)
            # Check the three largest bins fully contained within the kinematic cuts.
            indices = np.flatnonzero(accepted)
            largest = indices[np.argsort(probabilities[indices])[-3:]]
            self.assertEqual(len(largest), 3)
            for i in largest:
                with self.subTest(e_nu=e_nu, invisible_bin=i):
                    self.assertGreater(probabilities[i], 0)
                    measured = integrate_rate(
                        lambda e_e: self.channel.dSigma_dE(e_nu, e_e),
                        outgoing_edges[i + 1], outgoing_edges[i],
                    )
                    expected = probabilities[i] * self.channel.total_sigma(e_nu)
                    # Integrating the spline derivative over a bin recovers the
                    # CDF increment to numerical precision.
                    assert_rate(self, measured, expected, rtol=1e-6)
            self.assertEqual(self.channel.dSigma_dE(e_nu, out_lo - 0.01), 0)
            self.assertEqual(self.channel.dSigma_dE(e_nu, out_hi + 0.01), 0)

    def test_inverse_cdf_samples(self):
        e_nu = 40
        lo, hi = self.channel.bounds_eE(e_nu)
        outgoing_edges = emass_threshold + e_nu - self.invisible_edges
        points = sorted(outgoing_edges[(lo < outgoing_edges) & (outgoing_edges < hi)])
        spectrum = lambda e_e: self.channel.dSigma_dE(e_nu, e_e)
        accepted_rate = integrate_rate(spectrum, lo, hi, points=points)
        self.assertGreater(accepted_rate, 0)
        for quantile in (0.25, 0.5, 0.9):
            with self.subTest(invisible_quantile=quantile):
                with patch.object(ar40e.random, "uniform",
                                  side_effect=lambda a, b: a + quantile * (b - a)):
                    energy = self.channel.get_eE(e_nu)
                self.assertGreater(energy, lo)
                self.assertLess(energy, hi)
                # Larger invisible energies correspond to smaller outgoing energies.
                # Bracket the expected probability within the 1 keV solver tolerance.
                below, above = max(lo, energy - 0.001), min(hi, energy + 0.001)
                for bound, assert_order in (
                    (below, self.assertGreaterEqual), (above, self.assertLessEqual)
                ):
                    tail = integrate_rate(spectrum, bound, hi,
                                          points=[point for point in points if point > bound])
                    assert_order(tail / accepted_rate, quantile)
        assert_isotropic(self, self.channel, e_nu)
