"""Appendix E.5: exact propagation of the (1, 2) covariance entry."""

import math

import numpy as np
from numba import njit


GAPS = np.array([0., .001, .01, .05, .2])
H12 = .4
THEORY = np.where(GAPS == 0, H12 / 8, 0.)
HORIZON = 2_000_000_000


@njit(cache=True)
def advance(start, stop, state):
    # Appendix E.5: propagate only V_n(1, 2; delta) using the complex
    # recursion. Eq. (11) gives the theoretical limit for each gap.
    sigmas = 2. + GAPS
    real = state.real.copy()
    imag = state.imag.copy()
    for t in range(start, stop):
        eta = .20 / math.sqrt(t + 100.)
        gamma = .13 * (t + 100.) ** (-.40)
        a = eta * gamma
        for j in range(len(GAPS)):
            product_real = (1 - 4 * a) * (1 - sigmas[j] ** 2 * a) + 2 * sigmas[j] * eta**2
            product_imag = -GAPS[j] * eta * (1 + 2 * sigmas[j] * a)
            innovation = H12 * (eta**2 + 2 * sigmas[j] * a**2)
            next_real = product_real * real[j] - product_imag * imag[j] + innovation
            imag[j] = product_real * imag[j] + product_imag * real[j]
            real[j] = next_real
    return real + 1j * imag


def covariance_curve(checkpoints):
    # Appendix E.5 compares C_n = V_n / (eta_n / gamma_n) with its limit.
    state = np.zeros(len(GAPS), dtype=complex)
    previous = 0
    for n in checkpoints:
        state = advance(previous, int(n), state)
        kappa = (.20 / .13) * (n + 100.) ** (-.10)
        yield state / kappa
        previous = n
