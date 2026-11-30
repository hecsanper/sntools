import unittest

from sntools.interaction_channels import c12e
from ._crosssectiontest import CrossSectionTest


class C12ETest(CrossSectionTest):
    c = c12e.Channel('e')  # ensure we can access interaction channel module as self.c

    cm2_to_MeVm2 = (5.067731E10)**2
    deriv_factor = 1.0 / (2.0 * c12e.epsilon)
    conv_factor = deriv_factor * cm2_to_MeVm2

    # iterable with tuples (eNu, eE, dSigma_dE(eNu, eE))
    test_dSigma_dE_values = (
        (20, 20-c12e.e_thr, 0.285e-42 * conv_factor),
        (30, 30-c12e.e_thr, 5.65e-42 * conv_factor),
        (50, 50-c12e.e_thr, 59.9e-42 * conv_factor),
        (70, 70-c12e.e_thr, 247e-42 * conv_factor),
        (100, 100-c12e.e_thr, 979e-42 * conv_factor),
    )

    # iterable with tuples (eNu, eE, dSigma_dE(eNu, eE))
    test_dSigma_dE_edgecases_values = (
        (17.337, 0, 0),  # eNu too small
        (25, 7.6609, 0),  # eE too small
        (25, 7.6631, 0),  # eE too large
    )

    # iterable with tuples (eNu, cosT, dSigma_dE(eNu, cosT))
    test_dSigma_dCosT_values = (
        (20, -0.99, 0.5),
        (20, 0.00, 0.5),
        (20, 0.99, 0.5),
        (50, -0.50, 0.5),
        (50, 0.00, 0.5),
        (50, 0.50, 0.5),
    )

    # iterable with tuples (eNu, cosT, get_eE(eNu, cosT))
    test_get_eE_values = (
        (20, -0.99, 2.662),
        (20, 0.00, 2.662),
        (20, 0.99, 2.662),
        # testing higher energies is more complicated, since there are multiple possible return values
    )

    # iterable with tuples (eNu, bounds_eE(eNu)[0], bounds_eE(eNu)[1])
    test_bounds_eE_values = (
        (20, 2.661, 2.663),
        (50, 32.661, 32.663),
    )

    # value of bounds_eNu[0]
    test_bounds_eNu_minvalue = 18.108


# ensure that unittest doesn't run tests in the base class, via https://stackoverflow.com/a/22836015
del CrossSectionTest

if __name__ == "__main__":
    unittest.main()
