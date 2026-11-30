"""Implementation of anti-nu_e + 16O -> X + e+

Based on arXiv:1807.02367 (calculations) and arXiv:1809.08398 (fit).

That paper only gives the total cross section sigma(eNu), not the differential
c.s. dSigma/dE (eNu, eE), but since we assume eE = eNu - eG MeV, we can write
the differential c.s. as sigma(eNu) * delta(eNu - eG - eE).
However, numpy doesn't implement a delta distribution and numpy's (numerical)
integration doesn't play nice with sympy's (symbolic) DiracDelta, see:
https://stackoverflow.com/questions/36755487/diracdelta-not-giving-correct-result#36755974
Instead, below we implement an approximation to DiracDelta: a function that's
2*epsilon wide and 1/(2*epsilon) high, so that the integral is 1.
"""

import numpy as np
from math import log10
import random

from sntools.event import Event
from sntools.interaction_channels import BaseChannel, cherenkov_threshold

epsilon = 0.001  # for approximating DiracDelta distribution below

# Excitation energy and parameters a, b and c (Table 4 of arXiv:1809.08398)
fit_parameters = {1: [11.23, -40.656, 4.528, 0.887],
                  2: [18.50, -40.026, 4.117, 0.895],
                  3: [21.54, -40.060, 3.743, 0.565],
                  4: [25.38, -39.862, 3.636, 0.846]}

# List of neutrino flavors ("e", "eb", "x", "xb") that interact in this channel.
possible_flavors = ["eb"]


class Channel(BaseChannel):
    def generate_event(self, eNu, dirx, diry, dirz):
        """Return an event with the appropriate incoming/outgoing particles.

        Input:
            eNu: neutrino energy
            dirx, diry, dirz: direction of outgoing particle (normalized to 1)
        """
        eE = self.get_eE(eNu, dirz)

        evt = Event(-1008016)
        evt.incoming_particles.append((-12, eNu, 0, 0, 1))  # incoming neutrino
        evt.incoming_particles.append((8016, 14900, 0, 0, 1))  # oxygen nucleus at rest
        evt.outgoing_particles.append((-11, eE, dirx, diry, dirz))  # outgoing positron
        return evt

    # List with minimum & maximum energy of incoming neutrino.
    bounds_eNu = [fit_parameters[1][0] + cherenkov_threshold, BaseChannel.E_NU_MAX]

    def bounds_eE(self, eNu, *args):
        """Return kinematic bounds for integration over eE.

        Input:
            eNu:  neutrino energy (in MeV)
            args: [ignore this]
        Output:
            list with minimum & maximum allowed energy of outgoing (detected) particle
        """
        # smallest eE is at largest (allowed) excitation energy
        eMin = None
        for g in range(1, 5):
            if eNu >= fit_parameters[g][0] + cherenkov_threshold:
                eMin = eNu - fit_parameters[g][0] - epsilon
        if eMin is None:
            raise ValueError(f"eNu={eNu} is below threshold for all excitation levels")

        # largest eE is at smallest excitation energy
        eMax = eNu - fit_parameters[1][0] + epsilon

        return [eMin, eMax]

    def get_eE(self, eNu, cosT=0, level=None):
        """Return energy (in MeV) of outgoing (detected) particle.

        Input:
            eNu:  neutrino energy (in MeV)
            cosT: cosine of the angle between neutrino and outgoing (detected) particle
            level: excitation level (1, 2, 3 or 4) of the nucleus or None (default).
                If None, the level is chosen randomly with probability proportional to the partial cross-section.
        """
        # find allowed excitation energies
        allowed = []
        for g in range(1, 5):
            if eNu >= fit_parameters[g][0] + cherenkov_threshold:
                eE = eNu - fit_parameters[g][0]
                if g == level:
                    return eE
                sigma = self.partial_dSigma_dE(eNu, eE, g)
                allowed.append([eE, sigma])
        if level is not None:
            if level not in [1, 2, 3, 4]:
                raise ValueError(f"Invalid level={level}. Must be 1, 2, 3 or 4.")
            else:
                return None  # level was specified but not allowed for this eNu.
        #If allowed is empty, raise an error.
        if not allowed:
            raise ValueError(f"eNu={eNu} is below threshold for all excitation levels")
        # choose from allowed eE with probability proportional to partial cross-section
        sigma_max = max([sigma for _, sigma in allowed])
        while True:
            eE, sigma = random.choice(allowed)
            if sigma > sigma_max * random.random():
                break
        return eE

    def dSigma_dE(self, eNu, eE):
        """Return differential cross section in MeV^-3.

        Inputs:
            eNu: neutrino energy
            eE:  energy of outgoing (detected) particle
        """
        sigma = 0
        for g in range(1, 5):
            sigma += self.partial_dSigma_dE(eNu, eE, g)

        sigma *= (5.067731E10)**2  # convert cm^2 to MeV^-2: http://www.wolframalpha.com/input/?i=cm%2F(hbar+*+c)+in+MeV%5E(-1)
        return sigma / (2 * epsilon)  # Ensure that integration over eE yields sigma

    def partial_dSigma_dE(self, eNu, eE, g):  # eq. (4) of arXiv:1809.08398
        eG, a, b, c = fit_parameters[g]
        
        if eNu < eG + cherenkov_threshold:
            return np.zeros_like(eE, dtype=float)
        
        sigma = self.partial_total_sigma(eNu, g)
        zero_mask = abs(eNu - eE - eG) > epsilon
        return np.where(zero_mask, 0.0, sigma)
    
    def partial_total_sigma(self, eNu, g):  # eq. (4) of arXiv:1809.08398
        """Return partial total cross section in cm^2 for a given excitation energy."""
        eG, a, b, c = fit_parameters[g]

        if eNu < eG + cherenkov_threshold:
            return 0.0

        d = log10(eNu**0.25 - eG**0.25)
        log_sigma = a + b * d + c * d**2
        return 10**log_sigma
    
    def total_sigma(self, eNu):
        """Return total cross section in MeV^-2.

        Input:
            eNu: neutrino energy (in MeV)
        """
        sigma = 0
        for g in range(1, 5):
            sigma += self.partial_total_sigma(eNu, g)

        sigma *= (5.067731E10)**2  # convert cm^2 to MeV^-2: http://www.wolframalpha.com/input/?i=cm%2F(hbar+*+c)+in+MeV%5E(-1)
        return sigma

    def dSigma_dCosT(self, eNu, cosT):
        """Return dimensionless differential cross section as a function of the emission angle of the outgoing (detected) particle.

        Input:
            eNu:  neutrino energy (MeV)
            cosT: cosine of the angle between neutrino and outgoing (detected) particle
        """
        # Plots in PRD 36,2283 show this behaves roughly similar to the analogous
        # nu_e reaction, so we use the same approximation. (hep-ph/0307050, eq. B7)
        zero_mask = abs(cosT) > 1
        x = ((eNu - 11.23) / 25)**4
        return np.where(zero_mask, 0, 1 - cosT * (1 + x) / (3 + x))

    def _bounds_eNu(self, eE):
        """Min/max neutrino energy that can produce a given positron energy."""
        return (eE + fit_parameters[1][0] - epsilon, eE + fit_parameters[4][0] + epsilon)

    def _opts(self, eNu, *args):
        """Options for numerical integration with `scipy.nquad`."""
        # values of eE where dSigma_dE(eNu, eE) has a discontinuity, to increase accuracy
        p = []
        for g in range(1, 5):
            if eNu >= fit_parameters[g][0] + cherenkov_threshold:
                p.append(eNu - fit_parameters[g][0] - epsilon)
                p.append(eNu - fit_parameters[g][0] + epsilon)

        return {'points': p}
