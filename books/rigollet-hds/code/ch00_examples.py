#!/usr/bin/env python3
"""Implementation examples for the Introduction page (ch00.html): empirical risk minimisation
with a constraint and with a penalty. Run it to execute the self-test:

    .venv/bin/python books/rigollet-hds/code/ch00_examples.py
"""
import numpy as np


# [region: erm]
def cos_features(x, K):
    """Design matrix of shape (n, K+1): phi_0 = 1, phi_k(x) = sqrt(2) cos(k pi x), orthonormal on U[0, 1]."""
    B = np.sqrt(2) * np.cos(np.pi * np.outer(x, np.arange(K + 1)))
    B[:, 0] = 1.0
    return B


def erm_constrained(x, y, K):
    """min over g in span(phi_0..phi_K) of R_n(g) = mean (y_i - g(x_i))^2: a least squares problem."""
    Phi = cos_features(x, K)                      # (n, K+1)
    coef, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    return coef                                   # g(t) = cos_features(t, K) @ coef


def erm_penalized(x, y, K, lam):
    """min over all coefficients of R_n(g) + lam * sum_k (k pi)^2 c_k^2: a roughness penalty
    (the squared L2 norm of g' for this basis). Closed form of a ridge problem."""
    Phi = cos_features(x, K)
    w = (np.pi * np.arange(K + 1)) ** 2           # penalty weight per coefficient; the constant is free
    n = len(y)
    return np.linalg.solve(Phi.T @ Phi / n + lam * np.diag(w), Phi.T @ y / n)


def empirical_risk(coef, x, y, K):
    return float(np.mean((y - cos_features(x, K) @ coef) ** 2))
# [end]


def main():
    rng = np.random.default_rng(20261210)
    n = 50
    x = rng.uniform(0, 1, n)
    y = np.sin(3 * np.pi * x) + 0.4 * rng.standard_normal(n)
    eps = np.finfo(float).eps

    c7 = erm_constrained(x, y, 6)
    Phi = cos_features(x, 6)
    grad = Phi.T @ (y - Phi @ c7)                 # normal equations: residual orthogonal to the class
    tol = 200 * eps * (np.linalg.norm(Phi) ** 2 * np.linalg.norm(c7) + np.linalg.norm(Phi) * np.linalg.norm(y))
    assert np.abs(grad).max() < tol, grad

    # A bigger class can only lower the empirical risk; with n coefficients it interpolates.
    risks = {K: empirical_risk(erm_constrained(x, y, K), x, y, K) for K in (2, 6, 20, 49)}
    assert risks[2] >= risks[6] >= risks[20] >= risks[49] - 1e-12
    assert risks[49] < 1e-6, risks[49]

    # The penalty with lam -> 0 recovers the constrained fit on the same class.
    cp = erm_penalized(x, y, 6, 1e-12)
    assert np.abs(cp - c7).max() < 1e-6 * np.abs(c7).max()

    # A penalty on 30 cosines gives a smooth fit with empirical risk between the two extremes.
    # lam is the best of six values on this sample, scored against the true f (a statistician cannot do that).
    t = np.linspace(0, 1, 20001)
    dist = lambda K, c: float(np.mean((cos_features(t, K) @ c - np.sin(3 * np.pi * t)) ** 2))
    sweep = {l: dist(30, erm_penalized(x, y, 30, l)) for l in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)}
    lam = min(sweep, key=sweep.get)
    assert lam == 1e-3, sweep
    c30 = erm_penalized(x, y, 30, lam)
    r30 = empirical_risk(c30, x, y, 30)
    est = {name: dist(K, c)
           for name, K, c in (("constrained K=6", 6, c7), ("penalized K=30", 30, c30),
                              ("K=49 interpolant", 49, erm_constrained(x, y, 49)))}
    for K, r in risks.items():
        print(f"constrained ERM, K = {K:2d}: empirical risk {r:.4f}")
    print(f"penalized ERM, K = 30, lambda = {lam}: empirical risk {r30:.4f}")
    print("penalty sweep, ||ghat - f||^2 by lambda: " + ", ".join(f"{l:g}: {v:.4f}" for l, v in sweep.items()))
    print(f"condition number of the design: {np.linalg.cond(cos_features(x, 49)):.1e} with 50 cosines, {np.linalg.cond(cos_features(x, 6)):.1f} with seven")
    for k, v in est.items():
        print(f"||ghat - f||^2 ({k}): {v:.4g}")
    assert est["constrained K=6"] < est["K=49 interpolant"] and est["penalized K=30"] < est["K=49 interpolant"]
    print("self-test passed")


if __name__ == "__main__":
    main()
