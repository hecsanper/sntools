import unittest

from sntools.interaction_channels import anti_ibd, ibd

from ._crosssectiontest import assert_rate
from .test_ibd import assert_event_conservation


class AntiIBDTest(unittest.TestCase):
    def test_charge_conjugate_rates(self):
        matter, antimatter = ibd.Channel("eb"), anti_ibd.Channel("e")
        self.assertEqual(antimatter.bounds_eNu, matter.bounds_eNu)
        for e_nu in (3, 20, 50):
            with self.subTest(e_nu=e_nu):
                self.assertEqual(antimatter.bounds_eE(e_nu), matter.bounds_eE(e_nu))
                for cosine in (-0.75, 0, 0.75):
                    energy = matter.get_eE(e_nu, cosine)
                    self.assertAlmostEqual(antimatter.get_eE(e_nu, cosine), energy)
                    assert_rate(
                        self, antimatter.dSigma_dE(e_nu, energy),
                        matter.dSigma_dE(e_nu, energy), rtol=1e-6,
                    )
                    assert_rate(
                        self, antimatter.dSigma_dCosT(e_nu, cosine),
                        matter.dSigma_dCosT(e_nu, cosine), rtol=1e-6,
                    )
                assert_rate(self, antimatter.total_sigma(e_nu), matter.total_sigma(e_nu), rtol=1e-6)

    def test_charge_conjugate_event(self):
        event = anti_ibd.Channel("e").generate_event(20, 0.8, 0, 0.6)
        self.assertEqual([particle[0] for particle in event.incoming_particles], [12, -2212])
        self.assertEqual([particle[0] for particle in event.outgoing_particles], [11, -2112])
        assert_event_conservation(self, event)
