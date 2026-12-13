"""Run the experiments and regenerate the supplementary figures and table."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from numba import get_num_threads, set_num_threads

from dseg import coverage, figures, gap, moments


CONFIGS = json.loads(Path(__file__).with_name("experiments.json").read_text(encoding="utf-8"))


def csv_table(out, rows):
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def relative_error(covariance, limit):
    return float(np.linalg.norm(covariance - limit) / np.linalg.norm(limit))


def gaussian(name, quick):
    config = CONFIGS[name]
    checkpoints = config["checkpoints"]
    replications = 512 if quick else config["replications"]
    endpoints = {checkpoints[-1]: (config.get("seed"), config["factor"])}
    if name == "four_dimensional":
        endpoints = {int(n): (seed, "cholesky" if int(n) == 10**6 else "eigh")
                     for n, seed in config["terminal_seeds"].items()}
    if quick:
        checkpoints = [100, 300, 1000] if name == "four_dimensional" else [1000]
        endpoints = {n: endpoint for n, endpoint in zip(checkpoints[-len(endpoints):], endpoints.values())}
    theory_complex, theory = moments.limiting_covariance(config)
    finite_errors, draws = [], {}
    for n, (mean, c, p) in zip(checkpoints, moments.exact_moments(config, checkpoints)):
        omega = moments.real_covariance(c, p)
        finite_errors.append(relative_error(omega, theory))
        if n in endpoints:
            seed, factor = endpoints[n]
            reference = config.get("terminal_factor") if not quick else None
            sample = moments.terminal_samples(mean, omega, replications, seed, factor, reference)
            estimate, pseudo = moments.empirical_moments(sample)
            empirical = moments.real_covariance(estimate, pseudo)
            draws[n] = (estimate, empirical)
    metrics = [dict(n=n, replications=replications, exact_relative_error=finite_errors[checkpoints.index(n)],
                    empirical_relative_error=relative_error(estimate, theory))
               for n, (_, estimate) in draws.items()]
    return theory_complex, theory, draws, checkpoints, finite_errors, metrics


def path_experiment(name, output, quick):
    # Appendices E.1 and E.2: assess Gaussianity using standardized
    # projections as well as comparing covariances.
    config = CONFIGS[name]
    checkpoints = config["checkpoints"]
    if quick:
        checkpoints = [100, 300, 1000]
    replications = 512 if quick else config["replications"]
    theory_complex, theory = moments.limiting_covariance(config)
    empirical = []
    for terminal in moments.trajectories(config, checkpoints, replications):
        complex_estimate, pseudo = moments.empirical_moments(terminal)
        empirical.append(moments.real_covariance(complex_estimate, pseudo))
    whitened = moments.whiten(terminal, theory)
    projection = whitened @ (np.ones(whitened.shape[1]) / np.sqrt(whitened.shape[1]))
    metrics = dict(n=checkpoints[-1], trajectories=replications, diagonal_ks=moments.ks_distance(projection),
                   empirical_real_covariance=empirical[-1].tolist())
    if name == "scalar":
        exact = [moments.real_covariance(c, p) for _, c, p in moments.exact_moments(config, checkpoints)]
        figures.scalar(output / "figure_1_scalar.pdf", checkpoints, terminal, projection,
                       np.asarray(exact), np.asarray(empirical))
    else:
        rng = np.random.default_rng(8675309)
        directions = rng.standard_normal((32, whitened.shape[1]))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        distances = [moments.ks_distance(whitened @ direction) for direction in directions]
        metrics.update(mean_random_direction_ks=float(np.mean(distances)), max_random_direction_ks=max(distances),
                       repeated_entry_magnitude=float(abs(complex_estimate[0, 1])),
                       distinct_entry_mean_magnitude=float(abs(complex_estimate[:2, 2]).mean()))
        figures.bilinear(output / "figure_2_bilinear.pdf", theory_complex, complex_estimate, projection)
    return metrics


def invertible(output, quick):
    _, theory, draws, checkpoints, finite_errors, metrics = gaussian("four_dimensional", quick)
    horizons = list(draws)
    covariances = [draws[n][1] for n in horizons]
    figures.four_dimensional(output / "figure_3_complete_covariance.pdf", theory, covariances,
                             checkpoints, finite_errors, horizons)
    figures.four_dimensional(output / "main_covariance.pdf", theory, covariances,
                             checkpoints, finite_errors, horizons, row=True)
    csv_table(output / "covariance_error_curve.csv", [
        dict(n=n, exact_relative_error=error) for n, error in zip(checkpoints, finite_errors)])
    cases = []
    for name in ("repeated_eight", "distinct_eight"):
        c, _, draws, _, _, eight_metrics = gaussian(name, quick)
        estimate = next(iter(draws.values()))[0]
        theory_marginal, estimate_marginal = c.real / 2, estimate.real / 2
        eight_metrics[0]["zero_entry_mean_magnitude"] = float(abs(estimate_marginal[c == 0]).mean())
        metrics.extend(eight_metrics)
        cases.append((theory_marginal, estimate_marginal))
    figures.covariance_pairs(output / "figure_4_dimension_eight.pdf", *cases, marginal=True)
    return dict(four_dimensional=metrics[:2], repeated_eight=metrics[2], distinct_eight=metrics[3])


def orthogonal(dimension, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((dimension, dimension)))
    return q * np.where(np.diag(r) < 0, -1., 1.)


def projected(output, quick):
    # Corollary 5.1 and Appendix E.4: the projected CLT uses the
    # components associated with positive singular values.
    cases, summary = [], {}
    for name in ("square", "rectangular"):
        _, theory, draws, _, _, metrics = gaussian(name, quick)
        estimate, empirical = next(iter(draws.values()))
        config = CONFIGS[name]
        p, q = [orthogonal(d, seed) for d, seed in zip(config["dimensions"], config["orthogonal_seeds"])]
        sigmas = np.asarray(config["sigmas"])
        r = len(sigmas)
        initial = np.asarray(config["initial"])
        matrix = (p[:, :r] * sigmas) @ q[:, :r].T
        np.savez_compressed(output / f"geometry_{name}.npz", B=matrix, P=p, Q=q,
                            x0=p[:, :r] @ initial[:r], y0=q[:, :r] @ initial[r:])
        metrics[0]["distinct_entry_mean_magnitude"] = float(
            abs(estimate[sigmas[:, None] != sigmas[None, :]]).mean())
        if name == "square":
            metrics[0]["repeated_entry_magnitude"] = float(abs(estimate[0, 1]))
        summary[name] = metrics[0]
        cases.append((theory, empirical))
    figures.covariance_pairs(output / "figure_5_projected_covariance.pdf", *cases)
    return summary


def small_gap(output, quick):
    end = 10_000 if quick else gap.HORIZON
    checkpoints = np.geomspace(1000, end, 101).astype(int).tolist()
    checkpoints = sorted(set(checkpoints + [end] + ([] if quick else [10**8])))
    curve = np.asarray(list(gap.covariance_curve(checkpoints)))
    magnitude = abs(curve)
    figures.gap(output / "figure_6_small_gaps.pdf", checkpoints, gap.GAPS, magnitude)
    csv_table(output / "small_gap_curve.csv", [
        dict(n=n, delta=delta, covariance_real=value.real, covariance_imag=value.imag,
             covariance_abs=abs(value), limiting_magnitude=gap.THEORY[j])
        for n, row in zip(checkpoints, curve)
        for j, (delta, value) in enumerate(zip(gap.GAPS, row))])
    return dict(n=end, gaps=gap.GAPS.tolist(), terminal_magnitudes=magnitude[-1].tolist())


def confidence_intervals(output, quick):
    paths = 512 if quick else coverage.PATHS
    checkpoints = [100, 300, 1000] if quick else coverage.CHECKPOINTS
    rows = coverage.coverage_table(paths, checkpoints)
    csv_table(output / "table_1_coverage.csv", rows)
    return dict(trajectories=paths, nominal_coverage=.95, coverage=rows)


def main():
    commands = {
        "E1": lambda out, quick: path_experiment("scalar", out, quick),
        "E2": lambda out, quick: path_experiment("bilinear", out, quick),
        "E3": invertible,
        "E4": projected,
        "E5": small_gap,
        "E6": confidence_intervals,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", nargs="+", choices=list(commands), default=list(commands))
    parser.add_argument("--quick", action="store_true", help="Run smaller examples for all selected sections.")
    parser.add_argument("--threads", type=int, default=4, help="Numba threads for the coverage experiment.")
    parser.add_argument("--output", type=Path, help="Output directory.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    set_num_threads(min(args.threads, get_num_threads()))
    output = args.output or Path("outputs/quick" if args.quick else "outputs/full")
    output.mkdir(parents=True, exist_ok=True)
    for section in dict.fromkeys(args.section):
        print(f"Running Appendix {section}", flush=True)
        metrics = commands[section](output, args.quick)
        path = output / f"{section}_metrics.json"
        path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(path, flush=True)


if __name__ == "__main__":
    main()
