#!/usr/bin/env python3
"""Implementation examples for Chapter 1 of Rigollet's HDS notes (ch01.html): confidence intervals for a mean
from a sub-Gaussian tail bound, from Hoeffding's inequality and from the exact Gaussian quantile, and the
median-of-means estimator of Problem 1.8.

    .venv/bin/python books/rigollet-hds/code/ch01_examples.py

The self-test at the bottom runs every example and checks it against a hand calculation or against the
numbers written by checks/ch01_subgauss.py.
"""
import json
from pathlib import Path

# [region: intervals]
import math

import numpy as np
from scipy import stats


def subg_interval(x, sigma, delta):
    """Interval (1.1): mean +- sigma sqrt(2 log(2/delta) / n), valid when the X_i are subG(sigma^2) around mu.
    Lemma 1.3 on the average (a subG(sigma^2/n) variable) and a union bound over the two tails."""
    n = len(x)
    h = sigma * math.sqrt(2 * math.log(2 / delta) / n)
    return x.mean() - h, x.mean() + h


def gaussian_interval(x, sigma, delta):
    """The exact interval for N(mu, sigma^2) data with known sigma: the (1 - delta/2) quantile of N(0, 1)."""
    n = len(x)
    h = sigma * stats.norm.ppf(1 - delta / 2) / math.sqrt(n)
    return x.mean() - h, x.mean() + h


def hoeffding_interval(x, a, b, delta):
    """Theorem 1.9 for X_i in [a, b]: P(|X-bar - mu| > t) <= 2 exp(-2 n t^2 / (b - a)^2).
    The same as (1.1) with sigma = (b - a)/2, the variance proxy from Hoeffding's lemma."""
    n = len(x)
    h = (b - a) * math.sqrt(math.log(2 / delta) / (2 * n))
    return x.mean() - h, x.mean() + h
# [end]


# [region: mom]
def median_of_means(x, G):
    """Problem 1.8: split x (length n = G k) into G consecutive groups of k, average each, return the median.
    With G = 8 log(1/delta) groups, P(mu_hat - mu > 4 sigma sqrt(2 log(1/delta)/n)) <= delta when var X_i <= sigma^2."""
    n = len(x)
    k = n // G
    means = x[: G * k].reshape(G, k).mean(axis=1)     # (G,) group averages
    return float(np.median(means))
# [end]


def main():
    rng = np.random.default_rng(20261210)
    data = json.loads((Path(__file__).resolve().parent.parent / "data" / "ch01-subgauss.json").read_text())

    # (1.1) is wider than the exact interval by the factor sqrt(2 log(2/delta)) / z_{1 - delta/2}.
    x = rng.standard_normal(10)
    lo, hi = subg_interval(x, 1.0, 0.05)
    glo, ghi = gaussian_interval(x, 1.0, 0.05)
    ratio = (hi - lo) / (ghi - glo)
    pick = data["fig12"]["pick"]["0.05"]
    assert abs(ratio - pick["eq11"] / pick["exact"]) < 1e-12
    print(f"(1.1) over exact width at delta = 0.05: {ratio:.4f}")

    # Coverage over 200,000 repetitions: (1.1) covers more often than 1 - delta, as the check computed.
    reps, n = 200_000, 10
    X = rng.standard_normal((reps, n))
    h = math.sqrt(2 * math.log(40) / n)
    cov = float(np.mean(np.abs(X.mean(1)) <= h))
    se = math.sqrt(cov * (1 - cov) / reps)
    assert abs(cov - pick["cover11"]) < 5 * se
    print(f"coverage of (1.1), delta = 0.05, n = 10: {cov:.4f} (exact {pick['cover11']:.4f})")

    # Hoeffding for Bernoulli(0.1) data in [0, 1]: valid, and wider than the variance would allow.
    B = (rng.uniform(size=(reps, 100)) < 0.1).astype(float)
    hh = math.sqrt(math.log(2 / 0.05) / 200)
    covh = float(np.mean(np.abs(B.mean(1) - 0.1) <= hh))
    assert covh >= 0.95
    lo, hi = hoeffding_interval(B[0], 0.0, 1.0, 0.05)
    assert abs((hi - lo) / 2 - hh) < 1e-15
    print(f"Hoeffding half-width for n = 100 in [0, 1]: {hh:.4f}; coverage {covh:.5f}; "
          f"a Gaussian interval with the true sd 0.3 would use {1.96 * 0.3 / 10:.4f}")

    # Median of means on t_3 data, G = 40 groups of 25, delta = e^-5: the check's threshold is never crossed.
    p = data["prob"]["p18"]
    est = np.array([median_of_means(rng.standard_t(3, 1000), 40) for _ in range(5000)])
    over = float(np.mean(est > p["thr"]))
    assert over <= p["delta"]
    # median_of_means with G = 1 is the sample mean; with G = n it is the sample median
    y = rng.standard_normal(12)
    assert abs(median_of_means(y, 1) - y.mean()) < 1e-15 and abs(median_of_means(y, 12) - np.median(y)) < 1e-15
    print(f"median of means, 5000 samples of n = 1000 t_3 draws: fraction above {p['thr']:.4f} = {over:.4f} (delta = {p['delta']:.4f})")
    print("self-test passed")


if __name__ == "__main__":
    main()
