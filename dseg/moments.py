"""DSEG in the positive singular-vector basis."""

import numpy as np
from scipy.stats import norm


def steps(n, config):
    offset_n = np.asarray(n, dtype=float) + config["offset"]
    return (config["eta0"] * offset_n ** (-config["alpha"]),
            config["gamma0"] * offset_n ** (-config["beta"]))


def real_covariance(c, p):
    # Appendix A.2 gives the real covariance in the order [Re(z), Im(z)]
    # from the complex covariance c and pseudo-covariance p.
    return 0.5 * np.block([[(c + p).real, (p - c).imag],
                           [(p + c).imag, (c - p).real]])


def noise_moments(config):
    sigmas = np.asarray(config["sigmas"])
    d = len(sigmas)
    kind = config["noise"]
    if kind == "gaussian_custom":
        if config["dimensions"] == [4, 4]:
            h = np.array([[2.4, .96 + .64j, .25 - .10j],
                          [.96 - .64j, 1.6, .20 + .12j],
                          [.25 + .10j, .20 - .12j, 1.44]])
        else:
            variances = 2 * sigmas**2 * np.array([.24, .16, .10, .06])
            phase = np.exp(1j * np.array([0., .55, -.65, 1.10]))
            h = np.sqrt(variances[:, None] * variances[None, :]) * (
                .9 * np.eye(d) + .1 * np.outer(phase, phase.conj()))
        return h, np.zeros_like(h)

    if kind == "gaussian_full":
        q = np.eye(d)
        cosine, sine = np.cos(np.pi / 4), np.sin(np.pi / 4)
        q[:2, :2] = [[cosine, -sine], [sine, cosine]]
        sigma = np.block([[.75 * np.eye(d) + .25 * np.ones((d, d)), .1 * q],
                          [.1 * q.T, .5 * np.eye(d)]])
    elif kind == "scalar_rademacher":
        sigma = np.diag([2., 1.])
    else:
        rho = config["rho"]
        h = (1 - rho) * np.eye(d) + rho * np.ones((d, d))
        return h, np.zeros_like(h)
    # Appendix A.2: convert the real oracle covariance blocks to H and J.
    xx, yy, xy = sigma[:d, :d], sigma[d:, d:], sigma[:d, d:]
    return xx + yy + 1j * (xy.T - xy), xx - yy + 1j * (xy + xy.T)


def limiting_covariance(config):
    # Theorem 5.1, Eqs. (11)–(12): only pairs with equal singular values
    # contribute to the limiting covariance. The limiting pseudo-covariance is zero.
    sigmas = np.asarray(config["sigmas"])
    h, _ = noise_moments(config)
    same = sigmas[:, None] == sigmas[None, :]
    c = np.where(same, h / (sigmas[:, None] ** 2 + sigmas[None, :] ** 2), 0.)
    return c, real_covariance(c, np.zeros_like(c))


def tail_products(multipliers):
    """Return the full product and the product strictly after each step."""
    reverse = np.cumprod(multipliers[::-1], axis=0)[::-1]
    return reverse[0], np.concatenate([reverse[1:], np.ones_like(reverse[:1])])


def exact_moments(config, checkpoints):
    """Propagate the finite-time moments from Appendix E.3 in blocks."""
    sigmas = np.asarray(config["sigmas"])
    h, j = noise_moments(config)
    d = len(sigmas)
    initial = np.asarray(config["initial"])
    mean = initial[:d] + 1j * initial[d:]
    covariance = np.zeros((d, d), dtype=complex)
    pseudo = covariance.copy()
    start = 0
    for n in checkpoints:
        while start < n:
            stop = min(start + 8192, n)
            eta, gamma = steps(np.arange(start, stop), config)
            a = eta * gamma
            # The complex form of Eq. (9), or Eq. (5) in the scalar case.
            diagonal = 1 - a[:, None] * sigmas * sigmas + 1j * eta[:, None] * sigmas
            first = diagonal[:, :, None]
            second = diagonal[:, None, :]
            update = eta[:, None, None] ** 2
            exploration = a[:, None, None] ** 2 * sigmas[None, :, None] * sigmas[None, None, :]
            # Appendix E.3: covariance uses conjugate products; pseudo-covariance
            # uses ordinary products. The exploration term has opposite signs.
            product, weights = tail_products(first * second.conj())
            covariance = product * covariance + np.sum(weights * (update + exploration) * h, axis=0)
            if np.any(j):
                product, weights = tail_products(first * second)
                pseudo = product * pseudo + np.sum(weights * (update - exploration) * j, axis=0)
            mean = np.prod(diagonal, axis=0) * mean
            start = stop
        eta, gamma = steps(n, config)
        kappa = eta / gamma
        yield mean / np.sqrt(kappa), covariance / kappa, pseudo / kappa


def trajectories(config, checkpoints, replications):
    """Simulate the DSEG paths in Appendices E.1 and E.2."""
    sigmas = np.asarray(config["sigmas"])
    d = len(sigmas)
    initial = np.asarray(config["initial"])
    z = np.broadcast_to(initial[:d] + 1j * initial[d:], (replications, d)).copy()
    rng = np.random.default_rng(np.random.SeedSequence(config["seed"]))
    common, individual = np.sqrt(config["rho"]), np.sqrt(1 - config["rho"])
    scales = (np.sqrt(2.), 1.) if config["noise"] == "scalar_rademacher" else (1 / np.sqrt(2.),) * 2
    block = max(1, min(64, int(384 * 1024**2 / (replications * d * 8 * 24))))
    start = 0
    for n in checkpoints:
        while start < n:
            stop = min(start + block, n)
            eta, gamma = steps(np.arange(start, stop), config)
            a = eta * gamma
            diagonal = 1 - a[:, None] * sigmas * sigmas + 1j * eta[:, None] * sigmas
            total, weights = tail_products(diagonal)
            bits = rng.integers(0, 2, size=(replications, stop - start, 4, d + 1), dtype=np.int8)

            def rademacher_noise(index):
                part = bits[:, :, index, :]
                return scales[index % 2] * (
                    common * (2 * part[:, :, :1] - 1) + individual * (2 * part[:, :, 1:] - 1))

            # Independent exploration and update draws follow Eqs. (2a)–(2b).
            # Appendix E.2 defines the correlated oracle noise.
            explore = rademacher_noise(0) + 1j * rademacher_noise(1)
            update = rademacher_noise(2) + 1j * rademacher_noise(3)
            innovation = -eta[None, :, None] * update - 1j * a[None, :, None] * sigmas * explore
            z = total * z + np.einsum("rtd,td->rd", innovation, weights, optimize=False)
            start = stop
        eta, gamma = steps(n, config)
        normalized = z / np.sqrt(eta / gamma)
        yield np.c_[normalized.real, normalized.imag]


def terminal_samples(mean, covariance, replications, seed, factor, reference_factor=None):
    """Sample the finite-time Gaussian law used in Appendices E.3 and E.4."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    if reference_factor is not None:
        # Preserve the recorded Gaussian orientation while using the recomputed covariance.
        reference = np.asarray(reference_factor)
        orientation = np.linalg.solve(np.linalg.cholesky(reference @ reference.T), reference)
        root = np.linalg.cholesky(covariance) @ orientation
    elif factor == "cholesky":
        root = np.linalg.cholesky(covariance)
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        root = eigenvectors * np.sqrt(eigenvalues)
    return rng.standard_normal((replications, len(covariance))) @ root.T + np.r_[mean.real, mean.imag]


def empirical_moments(samples):
    # Appendix E uses sample centering and divisor R - 1 for both estimates.
    x, y = np.hsplit(samples, 2)
    z = x + 1j * y
    centered = z - z.mean(axis=0)
    divisor = len(samples) - 1
    return centered.T @ centered.conj() / divisor, centered.T @ centered / divisor


def whiten(samples, covariance):
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return samples @ ((eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T)


def ks_distance(samples):
    ordered = np.sort(samples)
    cdf = norm.cdf(ordered)
    n = len(ordered)
    return float(max(np.max(np.arange(1, n + 1) / n - cdf),
                     np.max(cdf - np.arange(n) / n)))
