# Last-Iterate Central Limit Theorems for Stochastic Extragradient with Variable Stepsize Scaling in Bilinear Saddle-Point Optimization

**[Read the full paper (arXiv:2612.18494)](https://arxiv.org/abs/2612.18494)**

The paper establishes last-iterate central limit theorems for stochastic extragradient with variable stepsize scaling in unconstrained bilinear saddle-point problems and characterizes the block structure of the asymptotic covariance.

This repository reproduces the covariance values used in the main paper and the numerical experiments in Sections E.1–E.6 of the supplementary material (Figures 1–6 and Table 1). The main paper's two-panel figure shows the theoretical and empirical x-marginal blocks at $n = 10^8$. The script generates the full covariance panels.

## Installation

Use Python 3.13 and install the dependencies in a virtual environment.

```bash
python -m pip install -r requirements.txt
```

## Computing environment

The code runs on a CPU. The environment used to verify the quick reproduction
of Sections E.1–E.6 was Windows 11 (64-bit, build 26300), an AMD Ryzen 7 7735U
CPU (16 logical processors), and 15.31 GiB of physical memory reported by the OS.
The verification used Python 3.13.12, NumPy 2.4.6, SciPy 1.18.1, Numba 0.68.1,
and Matplotlib 3.11.2 with the Agg backend. The E.6 run used four Numba threads.

## Running the experiments

```bash
# Run every experiment with small horizons and sample sizes.
python run_experiments.py --quick

# Run the paper configurations for individual sections.
python run_experiments.py --section E3 E4
python run_experiments.py --section E5
python run_experiments.py --section E6

# Run all paper configurations.
python run_experiments.py
```

The default output directories are `outputs/quick/` and `outputs/full/`. Use `--output PATH` to choose another directory. Each section writes a metrics JSON file and its corresponding figure or table. Full E.1 and E.2 runs simulate billions of trajectory updates. E.3 propagates moments through $10^8$ iterations for the four-dimensional example, and E.5 propagates a covariance entry through $2\times10^9$ iterations for five gaps. Run these sections separately if needed. The quick configuration is a smoke test with smaller horizons and sample sizes.

## Experiment index

| Section | Setting | Horizon and sample count | Output |
| --- | --- | --- | --- |
| E.1 | Scalar DSEG with anisotropic Rademacher noise and initial state $(1,0)$ | 20,000 independent trajectories through $10^5$ | `figure_1_scalar.pdf` |
| E.2 | $B=\mathrm{diag}(2,2,4)$, correlated Rademacher noise with $\rho=0.4$, and nonzero initial state | 8,000 independent trajectories through $3\times10^5$ | `figure_2_bilinear.pdf` |
| E.3 | Invertible four-dimensional matrix with a rotated repeated singular-value block and Gaussian noise | 200,000 independent Gaussian terminal draws at each of $10^6$ and $10^8$, plus the deterministic relative-error curve | `figure_3_complete_covariance.pdf`, `main_covariance.pdf`, `covariance_error_curve.csv` |
| E.3 | Dimension eight with repeated or distinct singular values and proper equicorrelated Gaussian noise | 100,000 independent Gaussian terminal draws per setting at $6\times10^6$ | `figure_4_dimension_eight.pdf` |
| E.4 | Rank-deficient square and rectangular matrices with proper Gaussian noise in the positive singular-vector basis | 50,000 and 100,000 independent projected Gaussian terminal draws at $10^6$, respectively | `figure_5_projected_covariance.pdf`, `geometry_square.npz`, `geometry_rectangular.npz` |
| E.5 | Singular-value gaps $`\delta\in\{0,0.001,0.01,0.05,0.2\}`$ | Deterministic cross-covariance recursion through $2\times10^9$, with $H_{12}=0.4$ | `figure_6_small_gaps.pdf`, `small_gap_curve.csv` |
| E.6 | 95% confidence intervals for a saddle-point contrast in an affine bilinear problem with known $B$ | 5,000 independent trajectories, evaluated at $10^3,10^4,10^5$ | `table_1_coverage.csv` |

## Implementation

The DSEG exploration and update steps are Eqs. (2a)–(2b). Eqs. (5) and (9)
give the recursions used for the scalar and bilinear cases, respectively, after
the bilinear reduction is written in complex coordinates. Eqs. (11)–(12) give
the limiting covariance used for comparison. Corollary 5.1 gives the projected
limit evaluated in E.4.

- [`experiments.json`](experiments.json) gives the spectra, initial states in the singular-vector basis, stepsize parameters at full precision, sample sizes, and random seeds for E.1–E.4. Stepsizes have the form $\eta_t=c_\eta(t+100)^{-1/2}$ and $\gamma_t=c_\gamma(t+100)^{-1/4}$ in these experiments.
- [`dseg/moments.py`](dseg/moments.py) implements the finite-time mean, covariance, and pseudo-covariance recursions. E.1 and E.2 generate separate extrapolation and update noise at every iteration of each trajectory. E.3 and E.4 use independent draws from the finite-time Gaussian terminal law. Empirical covariance and pseudo-covariance use sample centering and divisor $R-1$.
- [`dseg/gap.py`](dseg/gap.py) computes the normalized complex cross-covariance from the deterministic recursion using $\eta_t=0.20(t+100)^{-1/2}$ and $\gamma_t=0.13(t+100)^{-0.40}$. The limiting magnitude is 0.05 at zero gap and zero for each positive gap.
- [`dseg/coverage.py`](dseg/coverage.py) simulates the affine bilinear problem. Each plug-in interval estimates its directional variance from that trajectory's own update-oracle residuals, using divisor $n$. The benchmark uses the true limiting covariance. Both columns report empirical coverage at the same nominal level.
- [`reference_results.json`](reference_results.json) records selected full-run values for comparison. Small rounding differences can occur across numerical libraries and platforms. For E.4, the configuration records the orientation of the Gaussian factor used in the figures. Each run applies that orientation to the covariance it has just computed.

The heatmaps display entries multiplied by 100. Figure 4 displays the average of the two real marginal blocks, $\mathrm{Re}(C)/2$. Covariance errors are relative Frobenius norms for the full real covariance unless otherwise indicated.

## License

The reproduction code in this repository is licensed under the [MIT License](LICENSE).
