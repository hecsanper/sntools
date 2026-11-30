"""Implementation of nu_e + 12C -> X + e-

Based on arXiv:nucl-th/9903022, Table V. Cross sections are interpolated from
the tabulated values. Furthermore, we ignore excited states of the final
nucleus, so that the observed energy is eE = eNu - e_thr.

To determine the the differential cross section dSigma/dE (eNu, eE) from the
total cross section, we approximate a DiracDelta function with one that is
2*epsilon wide and 1/(2*epsilon) high, so that the integral is 1.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator

from sntools.event import Event
from sntools.interaction_channels import BaseChannel, emass_threshold

e_thr = 17.338  # energy threshold of this reaction (arXiv:nucl-th/0001050, p. 7)
epsilon = 0.001  # for approximating DiracDelta distribution below

#Table V from arXiv:nucl-th/9903022, plus extra entry for e_thr
#E_nu in MeV, sigma in cm^2.
_Enu_arr_interp = np.array([
    e_thr,  20.0,  30.0,  40.0,  50.0,  60.0,  70.0,  80.0,  90.0, 100.0,
    110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0, 200.0,
    210.0, 220.0, 230.0, 240.0, 250.0, 260.0, 270.0, 280.0, 290.0, 300.0])
_sigma_arr_interp = 1e-42*np.array([
    0.000, 0.285,  5.65,  22.3,  59.9, 131.0, 247.0, 421.0, 663.0, 979.0,
    1370., 1850., 2410., 3060., 3790., 4610., 5510., 6490., 7540., 8660.,
    9840.,1.11e4,1.23e4,1.36e4,1.50e4,1.63e4,1.76e4,1.90e4,2.03e4,2.16e4])

_sigma_interp = PchipInterpolator(_Enu_arr_interp, _sigma_arr_interp, extrapolate=False)

# List of neutrino flavors ("e", "eb", "x", "xb") that interact in this channel.
possible_flavors = ["e"]


class Channel(BaseChannel):
    def generate_event(self, eNu, dirx, diry, dirz):
        """Return an event with the appropriate incoming/outgoing particles.

        Input:
            eNu: neutrino energy
            dirx, diry, dirz: direction of outgoing particle (normalized to 1)
        """
        eE = self.get_eE(eNu, dirz)
        evt = Event(1006012)
        evt.incoming_particles.append([12, eNu, 0, 0, 1])  # incoming nu_e
        evt.incoming_particles.append((6012, 11178, 0, 0, 1))  # carbon nucleus at rest
        evt.outgoing_particles.append([11, eE, dirx, diry, dirz])  # outgoing electron
        return evt

    # List with minimum & maximum energy of incoming neutrino.
    bounds_eNu = [e_thr, BaseChannel.E_NU_MAX]

    def bounds_eE(self, eNu, *args):
        """Return kinematic bounds for integration over eE.

        Input:
            eNu:  neutrino energy (in MeV)
            args: [ignore this]
        Output:
            list with minimum & maximum allowed energy of outgoing (detected) particle
        """
        return [self.get_eE(eNu) - epsilon, self.get_eE(eNu) + epsilon]

    def get_eE(self, eNu, cosT=0):
        """Return energy (in MeV) of outgoing (detected) particle.

        Input:
            eNu:  neutrino energy (in MeV)
            cosT: cosine of the angle between neutrino and outgoing (detected) particle
        """
        return eNu - e_thr + emass_threshold #E_kin_e + m_e

    def dSigma_dE(self, eNu, eE):
        """Return differential cross section in MeV^-3.

        Inputs:
            eNu: neutrino energy
            eE:  energy of outgoing (detected) particle
        """
        zero_mask = (abs(self.get_eE(eNu) - eE) > epsilon) | (eNu < e_thr)
        
        # Polynomial fit: use tabulated cross sections instead.
        # a1, a2, a3 = 10.164, -0.4666, 0.0546
        # sigma = 3.439e-44 * (a1 * (eNu - e_thr) + a2 * (eNu - e_thr)**2 + a3 * (eNu - e_thr)**3)

        sigma = _sigma_interp(eNu)
        sigma *= (5.067731E10)**2  # convert cm^2 to MeV^-2: http://www.wolframalpha.com/input/?i=cm%2F(hbar+*+c)+in+MeV%5E(-1)
        # Ensure that integration over eE yields sigma
        return np.where(zero_mask, 0, sigma / (2 * epsilon))
    
    def total_sigma(self, eNu):
        """Return total cross section in MeV^-2.

        Input:
            eNu: neutrino energy (in MeV)
        """
        # Polynomial fit: use tabulated cross sections instead.
        # a1, a2, a3 = 10.164, -0.4666, 0.0546
        # sigma = 3.439e-44 * (a1 * (eNu - e_thr) + a2 * (eNu - e_thr)**2 + a3 * (eNu - e_thr)**3)

        sigma = _sigma_interp(eNu)
        sigma *= (5.067731E10)**2  # convert cm^2 to MeV^-2: http://www.wolframalpha.com/input/?i=cm%2F(hbar+*+c)+in+MeV%5E(-1)
        return np.where(eNu < e_thr, 0, sigma)

    def dSigma_dCosT(self, eNu, cosT):
        """Return differential cross section in MeV^-2 as a function of the emission angle of the outgoing (detected) particle.

        Input:
            eNu:  neutrino energy (MeV)
            cosT: cosine of the angle between neutrino and outgoing (detected) particle
        """
        # Small values of cosT are preferred, see arXiv:hep-ex/0105068 (fig. 12,14).
        # However, energy dependence is unclear, so we use a constant value for now.
        if abs(cosT) > 1:
            return 0
        return 0.5
    isotropic = True # The channel is approximated as isotropic.

    def _bounds_eNu(self, eE):
        """Min/max neutrino energy that can produce a given electron energy."""
        return (eE + e_thr - emass_threshold - epsilon, eE + e_thr - emass_threshold + epsilon)
