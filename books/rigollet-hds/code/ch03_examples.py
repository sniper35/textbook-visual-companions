#!/usr/bin/env python3
"""Implementation examples for the Chapter 3 page (ch03.html): least squares over a dictionary, the
projection estimator on the trigonometric basis, BIC and Lasso as thresholding under ORT, and Maurey's
sparsifier. Run it to execute the self-test:

    .venv/bin/python books/rigollet-hds/code/ch03_examples.py
"""
import itertools
import math

import numpy as np
from sklearn.linear_model import Lasso


# [region: dictionary]
def fit_dictionary(Phi, Y):
    """Least squares over a dictionary, (3.2).
    Phi[i, j] = phi_j(X_i), shape (n, M). Returns theta (M,) and the fitted
    vector Phi @ theta (n,), the projection of Y onto the column span.
    lstsq goes through an SVD, so a rank-deficient Phi is fine."""
    theta, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    return theta, Phi @ theta


def mse(f_vec, g_vec):
    """MSE(g) = |f - g|_2^2 / n on the design points.
    The chapter's risk, measured against f, not theta*."""
    return float(np.mean((f_vec - g_vec) ** 2))
# [end]


# [region: projection]
def trig_coefficients(Y):
    """(1/n) Phi^T Y for the regular design X_i = (i-1)/n and phi_1..phi_{n-1} of Example 3.8
    (phi_1 = 1, phi_2k = sqrt2 cos 2 pi k x, phi_2k+1 = sqrt2 sin 2 pi k x), by one real FFT.
    Lemma 3.13 says Phi^T Phi = n I here, so these ARE the least squares coefficients."""
    n = Y.shape[-1]
    F = np.fft.rfft(Y, axis=-1)                    # F[k] = sum_s Y_s exp(-2 pi i k s / n)
    out = np.empty(Y.shape[:-1] + (n - 1,))
    out[..., 0] = F[..., 0].real / n
    ne, no = len(range(1, n - 1, 2)), len(range(2, n - 1, 2))
    out[..., 1::2] = math.sqrt(2) * F[..., 1:1 + ne].real / n       # cosine coefficients
    out[..., 2::2] = -math.sqrt(2) * F[..., 1:1 + no].imag / n      # sine coefficients
    return out


def projection_estimator(Y, beta):
    """Theorem 3.15: keep the first M = ceil(n^(1/(2 beta + 1))) coefficients. Needs beta."""
    n = Y.shape[-1]
    M = math.ceil(n ** (1 / (2 * beta + 1)) - 1e-9)    # the shift keeps exact powers exact: (2^20)^(1/5) = 16
    theta = trig_coefficients(Y)
    theta[M:] = 0.0
    return theta, M
# [end]


# [region: threshold]
def bic_ort(y, tau):
    """BIC (3.3) under ORT: min_theta |y - theta|^2 + tau^2 |theta|_0 splits by coordinate,
    keep y_j iff y_j^2 > tau^2. Hard thresholding at tau."""
    return y * (np.abs(y) > tau)


def lasso_ort(y, tau):
    """Lasso (3.4) under ORT: min_theta |y - theta|^2 + 2 tau |theta|_1 splits by coordinate,
    soft thresholding at tau: shrink every kept coefficient by tau."""
    return np.sign(y) * np.maximum(np.abs(y) - tau, 0.0)


def adaptive_estimator(Y, sigma, kind="hard"):
    """Corollary 3.16 in practice: threshold all n - 1 coefficients, no beta needed.
    tau = sigma sqrt(2 log n / n) is the universal level; the notes' (3.5), (3.6) are larger."""
    n = Y.shape[-1]
    y = trig_coefficients(Y)
    tau = sigma * math.sqrt(2 * math.log(n) / n)
    return bic_ort(y, tau) if kind == "hard" else lasso_ort(y, tau)
# [end]


# [region: maurey]
def maurey_sparsify(theta, Phi, k, rng):
    """Theorem 3.6 as an algorithm: keep the k largest |theta_j|, then replace the tail by the average
    of k atoms R sign(theta_j) phi_j drawn with probability |theta_j| / R (and 0 with the rest),
    R = |theta|_1. The result has at most 2k nonzeros and E|phi_theta - phi_new|^2 / n <= D^2 R^2 / k."""
    R = np.abs(theta).sum()
    order = np.argsort(-np.abs(theta))
    head = np.zeros_like(theta); head[order[:k]] = theta[order[:k]]
    tail = theta - head
    p = np.append(np.abs(tail) / R, 1 - np.abs(tail).sum() / R)   # last entry: U = 0
    picks = rng.choice(theta.size + 1, size=k, p=p)
    new = head.copy()
    for j in picks:
        if j < theta.size:
            new[j] += R * np.sign(tail[j]) / k
    return new
# [end]


def main():
    eps = np.finfo(float).eps
    rng = np.random.default_rng(20261210)

    # 1. FFT coefficients equal (1/n) Phi^T Y, and Phi^T Phi = n I (Lemma 3.13), at n = 64.
    n = 64
    x = np.arange(n) / n
    Phi = np.empty((n, n - 1)); Phi[:, 0] = 1
    for j in range(2, n):
        k = j // 2
        Phi[:, j - 1] = math.sqrt(2) * (np.cos(2 * np.pi * k * x) if j % 2 == 0 else np.sin(2 * np.pi * k * x))
    Y = np.sin(2 * np.pi * x) + 0.3 * np.abs(x - 0.3) + 0.5 * rng.standard_normal(n)
    gap = np.abs(trig_coefficients(Y) - Phi.T @ Y / n).max()
    assert gap < 200 * eps * np.abs(Y).sum() / math.sqrt(n), gap
    orth = np.abs(Phi.T @ Phi / n - np.eye(n - 1)).max()
    assert orth < 200 * eps * n, orth
    th_ls, fit = fit_dictionary(Phi, Y)
    assert np.abs(th_ls - trig_coefficients(Y)).max() < 1e-10
    print(f"FFT coefficients vs (1/n) Phi^T Y: max gap {gap:.1e}; max |Phi^T Phi / n - I| = {orth:.1e}")

    # 2. Under ORT the Lasso is soft thresholding: scikit-learn with alpha = tau on the same design.
    #    scikit-learn minimises (1/2n)|Y - Phi w|^2 + alpha |w|_1, twice that is the notes' (3.4) with tau = alpha.
    tau = 0.5 * math.sqrt(2 * math.log(n) / n)
    sk = Lasso(alpha=tau, fit_intercept=False, tol=1e-14, max_iter=100000).fit(Phi, Y).coef_
    ours = lasso_ort(trig_coefficients(Y), tau)
    assert np.abs(sk - ours).max() < 1e-8, np.abs(sk - ours).max()
    print(f"Lasso (scikit-learn, alpha = tau = {tau:.4f}) vs soft thresholding: max gap {np.abs(sk - ours).max():.1e}, "
          f"{np.count_nonzero(ours)} nonzero coefficients")

    # 3. Under ORT the BIC is hard thresholding: brute force over all supports at n = 8, M = 7.
    n8 = 8
    x8 = np.arange(n8) / n8
    P8 = np.empty((n8, n8 - 1)); P8[:, 0] = 1
    for j in range(2, n8):
        k = j // 2
        P8[:, j - 1] = math.sqrt(2) * (np.cos(2 * np.pi * k * x8) if j % 2 == 0 else np.sin(2 * np.pi * k * x8))
    Y8 = rng.standard_normal(n8)
    t8 = 0.25
    best, best_val = None, np.inf
    for size in range(0, n8):
        for S in itertools.combinations(range(n8 - 1), size):
            th = np.zeros(n8 - 1)
            if S:
                th[list(S)] = np.linalg.lstsq(P8[:, S], Y8, rcond=None)[0]
            val = np.mean((Y8 - P8 @ th) ** 2) + t8 ** 2 * size
            if val < best_val - 1e-12:
                best, best_val = th, val
    hb = bic_ort(trig_coefficients(Y8), t8)
    assert np.abs(best - hb).max() < 1e-10 and 1 <= np.count_nonzero(hb) <= 5, hb
    print(f"BIC by brute force over {2 ** (n8 - 1)} supports equals hard thresholding at tau = {t8}: support {np.nonzero(hb)[0] + 1}")

    # 4. Maurey's sparsifier: at most 2k nonzeros; the Monte Carlo mean error matches the exact expectation
    #    (R |tail|_1 - |phi_tail|^2/n) / k, below R^2 / k, for a Rademacher dictionary (D = 1).
    nM, M = 100, 200
    PhiM = rng.choice([-1.0, 1.0], size=(nM, M))
    theta = rng.standard_normal(M) * np.arange(1, M + 1) ** -1.5
    theta /= np.abs(theta).sum()
    k = 6
    errs, sizes = [], []
    for _ in range(4000):
        new = maurey_sparsify(theta, PhiM, k, rng)
        errs.append(np.mean((PhiM @ (theta - new)) ** 2)); sizes.append(np.count_nonzero(new))
    order = np.argsort(-np.abs(theta)); tail = theta.copy(); tail[order[:k]] = 0
    exact = (np.abs(tail).sum() - np.mean((PhiM @ tail) ** 2)) / k
    se = np.std(errs) / math.sqrt(len(errs))
    assert max(sizes) <= 2 * k and abs(np.mean(errs) - exact) < 5 * se and exact <= 1 / k
    print(f"Maurey, k = {k}: mean error {np.mean(errs):.5f} +- {se:.5f}, exact {exact:.5f}, bound R^2/k = {1 / k:.4f}, "
          f"largest support {max(sizes)}")

    # 5. Adaptive against projection on a smooth f at n = 4096 (one seeded sample).
    n4 = 4096
    x4 = np.arange(n4) / n4
    f4 = np.exp(np.sin(2 * np.pi * x4)) + 0.2 * np.cos(2 * np.pi * 9 * x4)
    Y4 = f4 + 0.5 * rng.standard_normal(n4)
    true = trig_coefficients(f4)
    for name, est in (("projection, beta = 1", projection_estimator(Y4, 1)[0]),
                      ("hard thresholding", adaptive_estimator(Y4, 0.5, "hard")),
                      ("soft thresholding", adaptive_estimator(Y4, 0.5, "soft"))):
        print(f"{name}: |theta_hat - theta|^2 = {np.sum((est - true) ** 2):.2e}")
    assert np.sum((adaptive_estimator(Y4, 0.5, "hard") - true) ** 2) < np.sum((projection_estimator(Y4, 1)[0] - true) ** 2)
    print("self-test passed")


if __name__ == "__main__":
    main()
