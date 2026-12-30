#!/usr/bin/env python3
"""Implementation examples for the Chapter 2 page (ch02.html): least squares, thresholding, the Lasso by
coordinate descent with the notes' penalty 2 tau, and the BIC estimator by exhaustive search.
Run it to execute the self-test (its output is saved as data/ch02-examples-2026-12-10.txt):

    .venv/bin/python books/rigollet-hds/code/ch02_examples.py
"""
import itertools
import math

import numpy as np


# [region: ls]
def least_squares(X, Y):
    """theta_ls = (X^T X)^+ X^T Y (Proposition 2.1), computed by an SVD-based solver.
    X: (n, d) fixed design, Y: (n,). Works when rank(X) < d: lstsq returns the minimum-norm solution,
    which is the pseudoinverse formula. Never form inv(X.T @ X): it squares the condition number."""
    theta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    mu_hat = X @ theta                 # projection of Y onto the column span of X
    return theta, mu_hat


def mse(X, theta_hat, theta_star):
    """MSE(X theta_hat) = |X (theta_hat - theta*)|_2^2 / n, the in-sample error of (2.3)."""
    r = X @ (theta_hat - theta_star)
    return float(r @ r) / X.shape[0]
# [end]


# [region: threshold]
def hard_threshold(y, tau):
    """theta_hrd: keep y_j when |y_j| > 2 tau, else 0 (Definition 2.10; threshold 2 tau)."""
    return y * (np.abs(y) > 2 * tau)


def soft_threshold(y, tau):
    """theta_sft = (1 - 2 tau / |y_j|)_+ y_j: shrink every coordinate towards 0 by 2 tau."""
    return np.sign(y) * np.maximum(np.abs(y) - 2 * tau, 0.0)


def universal_tau(sigma, n, d, delta):
    """tau of (2.11): 2 tau = 2 sigma sqrt(2 log(2d/delta) / n), so that max_j |xi_j| <= tau w.p. 1 - delta."""
    return sigma * math.sqrt(2 * math.log(2 * d / delta) / n)
# [end]


# [region: lasso]
def lasso_cd(X, Y, tau, iters=10000, tol=1e-12):
    """theta_L = argmin (1/n)|Y - X theta|_2^2 + 2 tau |theta|_1 by cyclic coordinate descent (glmnet's method).
    X: (n, d), Y: (n,). Each coordinate update is a soft thresholding at tau of a partial correlation."""
    n, d = X.shape
    theta = np.zeros(d)
    resid = Y.astype(float).copy()            # Y - X theta, kept up to date
    col_sq = (X ** 2).sum(axis=0) / n         # |X_j|^2 / n (equal to 1 for normalised columns)
    for _ in range(iters):
        biggest = 0.0
        for j in range(d):
            z = X[:, j] @ resid / n + col_sq[j] * theta[j]
            new = np.sign(z) * max(abs(z) - tau, 0.0) / col_sq[j]
            if new != theta[j]:
                resid -= X[:, j] * (new - theta[j])
                biggest = max(biggest, abs(new - theta[j]))
                theta[j] = new
        if biggest < tol:
            break
    return theta


def lasso_sklearn(X, Y, tau):
    """The same estimator from scikit-learn, whose objective is (1/(2n))|y - Xw|^2 + alpha |w|_1:
    multiply by 2 and it is the notes' objective with alpha = tau."""
    from sklearn.linear_model import Lasso
    return Lasso(alpha=tau, fit_intercept=False, tol=1e-12, max_iter=100000).fit(X, Y).coef_
# [end]


# [region: bic]
def bic_exhaustive(X, Y, tau):
    """theta_bic = argmin (1/n)|Y - X theta|^2 + tau^2 |theta|_0 (Definition 2.12) by trying every support.
    Cost: sum_k C(d,k) least squares fits, about 2^d of them, so only small d (here d <= 16) is feasible."""
    n, d = X.shape
    best_val, best_S = float(Y @ Y) / n, ()             # the empty model
    for k in range(1, d + 1):
        for S in itertools.combinations(range(d), k):
            XS = X[:, S]
            coef, *_ = np.linalg.lstsq(XS, Y, rcond=None)
            r = Y - XS @ coef
            val = float(r @ r) / n + tau ** 2 * k
            if val < best_val:
                best_val, best_S = val, S
    theta = np.zeros(d)
    if best_S:
        theta[list(best_S)] = np.linalg.lstsq(X[:, best_S], Y, rcond=None)[0]
    return theta, best_S
# [end]


def main():
    rng = np.random.default_rng(20261210)
    n, d, sigma = 60, 10, 1.0
    X = rng.standard_normal((n, d))
    X *= math.sqrt(n) / np.linalg.norm(X, axis=0)       # |X_j|_2 = sqrt(n)
    theta_star = np.zeros(d)
    theta_star[:3] = [2.0, -1.5, 1.0]
    Y = X @ theta_star + sigma * rng.standard_normal(n)

    # least squares: normal equations hold to rounding, and the error is the projection of the noise
    th, mu_hat = least_squares(X, Y)
    ne = np.abs(X.T @ (Y - mu_hat)).max()
    assert ne < 200 * np.finfo(float).eps * np.abs(X).max() * np.abs(Y).sum(), ne
    eps = Y - X @ theta_star
    U = np.linalg.svd(X, full_matrices=False)[0]
    proj = float(np.sum((U.T @ eps) ** 2)) / n
    assert abs(mse(X, th, theta_star) - proj) < 1e-10 * proj
    print(f"least squares: |X^T (Y - mu_hat)|_inf = {ne:.1e}; MSE = |P eps|^2 / n = {proj:.4f} (expected sigma^2 d/n = {sigma**2*d/n:.4f})")

    # rank-deficient design: lstsq gives the pseudoinverse (minimum-norm) solution
    Xr = np.c_[X[:, :3], X[:, 0] - X[:, 1]]
    t_l, _ = least_squares(Xr, Y)
    t_p = np.linalg.pinv(Xr.T @ Xr) @ Xr.T @ Y
    assert np.abs(t_l - t_p).max() < 1e-8 * np.abs(t_p).max()
    print(f"rank-deficient design: lstsq vs (X^T X)^+ X^T Y max diff {np.abs(t_l - t_p).max():.1e}")

    # thresholding on the sequence model y = theta* + xi, xi ~ N(0, sigma^2/n)
    dd = 500
    tau = universal_tau(sigma, n, dd, 0.05)
    ts = np.zeros(dd); ts[:10] = 5 * tau
    y = ts + sigma / math.sqrt(n) * rng.standard_normal(dd)
    eh = float(np.sum((hard_threshold(y, tau) - ts) ** 2))
    es = float(np.sum((soft_threshold(y, tau) - ts) ** 2))
    print(f"sequence model d = {dd}, tau = {tau:.4f}: |hrd - theta*|^2 = {eh:.4f}, |sft - theta*|^2 = {es:.4f}, "
          f"|y - theta*|^2 = {float(np.sum((y - ts) ** 2)):.4f}; bound 16 k tau^2 = {16 * 10 * tau ** 2:.3f}")
    assert eh <= 16 * 10 * tau ** 2 and es <= 16 * 10 * tau ** 2

    # Lasso: coordinate descent equals scikit-learn with alpha = tau; doubling alpha would not
    tl = sigma * math.sqrt(2 * math.log(2 * d) / n)
    a = lasso_cd(X, Y, tl)
    b = lasso_sklearn(X, Y, tl)
    c = lasso_sklearn(X, Y, 2 * tl)
    assert np.abs(a - b).max() < 1e-6, np.abs(a - b).max()
    assert np.abs(a - c).max() > 1e-2                    # the wrong scaling is visibly different
    print(f"Lasso, tau = {tl:.4f}: coordinate descent vs scikit-learn alpha = tau, max diff {np.abs(a - b).max():.1e}; "
          f"with alpha = 2 tau it differs by {np.abs(a - c).max():.3f}; support {np.nonzero(a)[0].tolist()}, MSE {mse(X, a, theta_star):.4f}")

    # BIC by exhaustive search (d = 10: 1024 supports) finds the true support at tau^2 of order log(ed)/n
    tb = math.sqrt(2 * sigma ** 2 * math.log(math.e * d) / n)
    tbic, S = bic_exhaustive(X, Y, tb)
    assert set(S) == {0, 1, 2}
    print(f"BIC, tau^2 = 2 sigma^2 log(ed)/n = {tb**2:.4f}: support {list(S)}, MSE {mse(X, tbic, theta_star):.4f} "
          f"(oracle sigma^2 k/n = {3 * sigma ** 2 / n:.4f})")
    print("self-test passed")


if __name__ == "__main__":
    main()
