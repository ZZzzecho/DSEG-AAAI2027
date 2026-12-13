"""Appendix E.6: confidence intervals from the update-step oracle residuals."""

import numpy as np
from numba import njit, prange
from scipy.stats import norm


PARAMETERS = dict(rho=.4, eta0=.25, gamma0=.35, alpha=.5, beta=.25, n0=100.)
SEED = 20261026
PATHS = 5000
CHECKPOINTS = [1000, 10000, 100000]


@njit(cache=True, parallel=True)
def simulate(npaths, times, seed, rho, eta0, gamma0, alpha, beta, n0):
    sigmas = np.array([2., 2., 4.])
    xstar = np.array([1., -.5, .25])
    ystar = np.array([-.5, 1., -.25])
    cx = -sigmas * ystar
    cy = sigmas * xstar
    etas = eta0 * (np.arange(times[-1]) + n0)**(-alpha)
    gammas = gamma0 * (np.arange(times[-1]) + n0)**(-beta)
    common = np.sqrt(rho / 2.)
    local = np.sqrt((1. - rho) / 2.)
    out = np.empty((npaths, len(times), 2))
    for m in prange(npaths):
        np.random.seed(seed + m * 104729)
        x = np.zeros(3)
        y = np.zeros(3)
        sums = np.zeros((2, 2))
        sumsq = np.zeros(2)
        residual_x = np.empty(2)
        residual_y = np.empty(2)
        cross12 = 0.0
        idx = 0
        for k in range(times[-1]):
            eta, gamma = etas[k], gammas[k]
            # Each oracle call uses eight independent Rademacher signs.
            bits = np.random.randint(0, 65536)
            e0x = 2. * ((bits >> 0) & 1) - 1.
            e0y = 2. * ((bits >> 4) & 1) - 1.
            u0x = 2. * ((bits >> 8) & 1) - 1.
            u0y = 2. * ((bits >> 12) & 1) - 1.
            for j in range(3):
                nex = common * e0x + local * (2. * ((bits >> (j+1)) & 1) - 1.)
                ney = common * e0y + local * (2. * ((bits >> (j+5)) & 1) - 1.)
                nux = common * u0x + local * (2. * ((bits >> (j+9)) & 1) - 1.)
                nuy = common * u0y + local * (2. * ((bits >> (j+13)) & 1) - 1.)
                # Eqs. (2a)–(2b) applied to the affine problem in Appendix E.6.
                xhalf = x[j] - gamma * (sigmas[j] * y[j] + cx[j] + nex)
                yhalf = y[j] - gamma * (-sigmas[j] * x[j] + cy[j] + ney)
                update_x = sigmas[j] * yhalf + cx[j] + nux
                update_y = -sigmas[j] * xhalf + cy[j] + nuy
                x[j] -= eta * update_x
                y[j] -= eta * update_y
                if j < 2:
                    # Subtract the known linear part of the update oracle.
                    residual_x[j] = update_x - sigmas[j] * yhalf
                    residual_y[j] = update_y + sigmas[j] * xhalf
                    sums[0, j] += residual_x[j]
                    sums[1, j] += residual_y[j]
                    sumsq[j] += residual_x[j]**2 + residual_y[j]**2
            cross12 += residual_x[0] * residual_x[1] + residual_y[0] * residual_y[1]
            if k + 1 == times[idx]:
                # Appendix E.6: center the update-oracle residuals and use
                # divisor n to estimate the noise covariance on this path.
                n = float(k + 1)
                h11 = sumsq[0] / n - (sums[0, 0] / n)**2 - (sums[1, 0] / n)**2
                h22 = sumsq[1] / n - (sums[0, 1] / n)**2 - (sums[1, 1] / n)**2
                h12 = cross12 / n - sums[0, 0] * sums[0, 1] / n**2 - sums[1, 0] * sums[1, 1] / n**2
                out[m, idx, 0] = ((x[0] + x[1]) - (xstar[0] + xstar[1])) / np.sqrt(2.)
                out[m, idx, 1] = (h11 + h22 + 2. * h12) / 32.
                idx += 1
    return out


def coverage_table(paths, checkpoints):
    # Appendix E.6, Table 1: compare plug-in and limiting-covariance intervals
    # for the same saddle-point contrast on the same trajectories.
    values = simulate(paths, np.asarray(checkpoints, dtype=np.int64), SEED, **PARAMETERS)
    quantile = norm.ppf(.975)
    true_variance = (1. + PARAMETERS["rho"]) / 16.
    rows = []
    for i, n in enumerate(checkpoints):
        kappa = (.25 / .35) * (n + 100.)**(-.25)
        error = abs(values[:, i, 0])
        plugin = quantile * np.sqrt(kappa * values[:, i, 1])
        benchmark = quantile * np.sqrt(kappa * true_variance)
        rows.append(dict(n=n, plugin=float(np.mean(error <= plugin)),
                         true_limiting_covariance=float(np.mean(error <= benchmark))))
    return rows
