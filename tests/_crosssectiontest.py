"""Shared numerical checks for channel tests."""

from math import isclose

from scipy.integrate import quad

# 1 cm in natural units, from hbar*c = 197.3269804 MeV fm.
CM2_TO_MEV2 = (1e13 / 197.3269804)**2


def integrate_rate(function, lo, hi, *, points=None):
    """Integrate a small cross section with a relative error target."""
    limit = 50 if points is None else len(points) + 50
    return quad(function, lo, hi, points=points, epsabs=0, epsrel=1e-6, limit=limit)[0]


def assert_rate(test, actual, expected, *, rtol):
    test.assertTrue(
        isclose(actual, expected, rel_tol=rtol),
        f"rate {actual:.8g} differs from {expected:.8g} by more than {rtol:.2%}",
    )


def assert_line(test, channel, e_nu, center, half_width, expected, *, rtol=1e-6):
    """Check the area and support of an isolated rectangular energy line."""
    spectrum = lambda energy: channel.dSigma_dE(e_nu, energy)
    area = integrate_rate(spectrum, center - half_width, center + half_width)
    assert_rate(test, area, expected, rtol=rtol)
    for sign in (-1, 1):
        inside = center + sign * half_width / 2
        outside = center + sign * 2 * half_width
        assert_rate(test, spectrum(inside), expected / (2 * half_width), rtol=rtol)
        test.assertEqual(spectrum(outside), 0)


def assert_isotropic(test, channel, e_nu):
    for cosine in (-1, -0.5, 0, 0.5, 1):
        test.assertAlmostEqual(channel.dSigma_dCosT(e_nu, cosine), 0.5)
    for cosine in (-1.01, 1.01):
        test.assertEqual(channel.dSigma_dCosT(e_nu, cosine), 0)
