"""Figures 1–6 in the supplementary material."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm
from scipy.stats import norm

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "pdf.fonttype": 42})
COLOR_SCALE = SymLogNorm(linthresh=.4, linscale=.35, vmin=-9.664, vmax=9.664)


def save(fig, path):
    fig.savefig(path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def labels(d):
    return [rf"$x_{i+1}$" for i in range(d)] + [rf"$y_{i+1}$" for i in range(d)]


def heat(ax, matrix, title, ticks, unsigned_max=None):
    displayed = matrix * 100
    if unsigned_max is None:
        image = ax.imshow(displayed, cmap="RdBu_r", norm=COLOR_SCALE)
    else:
        image = ax.imshow(displayed, cmap="Blues", vmin=0, vmax=100 * unsigned_max)
    ax.set_title(title)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_yticks(range(len(ticks)), ticks)
    ax.tick_params(length=0)
    for (i, j), value in np.ndenumerate(displayed):
        rgb = image.cmap(image.norm(value))[:3]
        color = "white" if np.dot(rgb, [.2126, .7152, .0722]) < .52 else "black"
        label = "0" if value == 0 else f"{value:.2f}".replace("-0.00", "0.00")
        ax.text(j, i, label, ha="center", va="center", color=color, fontsize=7)
    return image


def qq(ax, samples, oracle=None):
    probabilities = np.linspace(.005, .995, 151)
    quantiles = norm.ppf(probabilities)
    ax.plot(quantiles, np.quantile(samples, probabilities), ".", ms=3, label="Last iterate")
    if oracle is not None:
        ax.plot(quantiles, np.quantile(oracle, probabilities), ".", ms=3, label="Oracle noise")
        ax.legend(fontsize=8)
    ax.plot(quantiles, quantiles, "k--", lw=.7)
    ax.set(xlabel="Gaussian quantile", ylabel="Sample quantile")


def scalar(path, checkpoints, terminal, projection, exact, empirical):
    fig, (scatter, quantile, convergence) = plt.subplots(
        1, 3, figsize=(7.5, 2.5), layout="constrained", width_ratios=[1, 1, 1.35])
    scatter.scatter(*terminal[:2000].T, s=2, alpha=.3)
    scatter.set(xlabel="Normalized x", ylabel="Normalized y", title="(a) Terminal samples")
    qq(quantile, projection)
    quantile.set_title("(b) Diagonal QQ")

    def diagnostics(matrices):
        x, y = matrices[:, 0, 0], matrices[:, 1, 1]
        return [abs((x + y) / 2 - .75), abs(x - y), abs(matrices[:, 0, 1])]
    names = ["Mean variance error", "Variance difference", "Cross-covariance"]
    for name, line, points in zip(names, diagnostics(exact), diagnostics(empirical)):
        plot, = convergence.semilogx(checkpoints, line, label=name)
        convergence.semilogx(checkpoints, points, "o", ms=3, color=plot.get_color())
    convergence.set(xlabel="Iteration n", ylabel="Absolute error", title="(c) Covariance convergence")
    convergence.legend(fontsize=7)
    convergence.grid(alpha=.2)
    save(fig, path)


def bilinear(path, theory, empirical, projection):
    fig, (theory_ax, empirical_ax, quantile) = plt.subplots(
        1, 3, figsize=(7.4, 2.5), layout="constrained", width_ratios=[1, 1, 1.7])
    ticks = [str(i) for i in range(1, 4)]
    maximum = max(abs(theory).max(), abs(empirical).max())
    heat(theory_ax, abs(theory), "(a) Theory", ticks, maximum)
    heat(empirical_ax, abs(empirical), "(b) Empirical", ticks, maximum)
    rng = np.random.default_rng(np.random.SeedSequence([20261117, 1903]))
    signs = 2 * rng.integers(0, 2, size=(len(projection), 2)) - 1
    qq(quantile, projection, signs @ np.sqrt([.4, .6]))
    quantile.set_title("(c) QQ plot")
    save(fig, path)


def four_dimensional(path, theory, covariances, checkpoints, errors, horizons, row=False):
    fig, axes = plt.subplots(1 if row else 2, 4 if row else 2,
                             figsize=(12.8, 3.0) if row else (7.0, 6.5), layout="constrained")
    ax = list(axes.flat)
    image = heat(ax[0], theory, "(a) Theory", labels(4))
    for i, (n, covariance) in enumerate(zip(horizons, covariances), 1):
        horizon = rf"$n=10^{{{int(np.log10(n))}}}$" if n in (10**6, 10**8) else f"n={n}"
        heat(ax[i], covariance, f"({chr(97+i)}) Empirical ({horizon})", labels(4))
    mask = np.asarray(checkpoints) >= (1000 if horizons[0] == 10**6 else checkpoints[0])
    ax[3].loglog(np.asarray(checkpoints)[mask], 100 * np.asarray(errors)[mask], color="#286b91")
    for n in horizons:
        error = 100 * errors[checkpoints.index(n)]
        ax[3].plot(n, error, "o", color="#a54a24", ms=4)
        ax[3].annotate(f"{error:.2f}%", (n, error), xytext=(3 if n == horizons[0] else -4, 8),
                       ha="left" if n == horizons[0] else "right", textcoords="offset points", fontsize=8)
    ax[3].set(xlabel="Iteration n", ylabel="Relative error (%)", title="(d) Convergence")
    ax[3].grid(alpha=.2)
    fig.colorbar(image, ax=ax, orientation="horizontal", shrink=.75, aspect=40,
                 ticks=[-8, -4, -1, 0, 1, 4, 8], format="%g",
                 label=r"Covariance entries $\times 10^2$")
    save(fig, path)


def covariance_pairs(path, first, second, marginal=False):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0), layout="constrained")
    names = ["Repeated spectrum", "Distinct spectrum"] if marginal else ["Rank-deficient square", "Rectangular"]
    for i, (title, matrices) in enumerate(zip(names, (first, second))):
        size = len(matrices[0])
        ticks = labels(size)[:size] if marginal else labels(size // 2)
        for j, description in enumerate(("theory", "empirical")):
            image = heat(axes[i, j], matrices[j], f"{title}: {description}", ticks)
    label = r"$\operatorname{Re}(C)/2$ $\times 10^2$" if marginal else r"Covariance entries $\times 10^2$"
    fig.colorbar(image, ax=axes, orientation="horizontal", shrink=.75, aspect=40,
                 ticks=[-8, -4, -1, 0, 1, 4, 8], format="%g", label=label)
    save(fig, path)


def gap(path, checkpoints, gaps, values):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    for j, delta in enumerate(gaps):
        label = rf"$\delta={delta:g}$"
        axes[0].loglog(checkpoints, values[:, j], label=label)
        axes[1].loglog(checkpoints, values[:, j] / values[:, 0], label=label)
    axes[0].axhline(.05, ls=":", color="black", lw=1)
    axes[0].set(xlabel="Iteration n", ylabel=r"$|C_n(1,2;\delta)|$", title="(a) Cross-covariance")
    axes[1].set(xlabel="Iteration n", ylabel=r"$|C_n(1,2;\delta)|/|C_n(1,2;0)|$", title="(b) Relative to zero gap")
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    save(fig, path)
