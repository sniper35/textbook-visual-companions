#!/usr/bin/env python3
"""Implementation examples for the Chapter 4 page (ch04.html): singular value thresholding, the
rank-penalised and nuclear-norm estimators of multivariate regression, PCA with its angle, and
sparse PCA by exhaustive search and by its convex relaxation. Run it to execute the self-test:

    .venv/bin/python books/rigollet-hds/code/ch04_examples.py
"""
import itertools
import math

import cvxpy as cp
import numpy as np


# [region: svt]
def svt(y, thresh):
    """Definition 4.1: keep the singular triples of y (d x T) whose singular value exceeds thresh = 2 tau."""
    U, lam, Vt = np.linalg.svd(y, full_matrices=False)    # lam sorted, largest first
    keep = lam > thresh
    return (U[:, keep] * lam[keep]) @ Vt[keep]


def rank_penalized(X, Y, tau):
    """Theorem 4.4's estimator: argmin (1/n)|Y - X Theta|_F^2 + 2 tau^2 rank(Theta), computed as on book p. 90.
    Returns X Theta_hat (n x T) and one Theta_hat (d x T) that produces it."""
    n = X.shape[0]
    Phi, sX, _ = np.linalg.svd(X, full_matrices=False)
    Phi = Phi[:, sX > sX[0] * 1e-12]                       # orthonormal basis of the column span of X
    Ybar = Phi @ (Phi.T @ Y)                               # projection of Y onto that span
    U, lam, Vt = np.linalg.svd(Ybar, full_matrices=False)
    # criterion for rank k: |Y - Ybar|^2/n + sum_{j>k} lam_j^2/n + 2 tau^2 k, so keep j iff lam_j^2/n > 2 tau^2
    k = int(np.sum(lam ** 2 / n > 2 * tau ** 2))
    fit = (U[:, :k] * lam[:k]) @ Vt[:k]                    # truncated SVD of Ybar (Eckart-Young)
    Theta = np.linalg.lstsq(X, fit, rcond=None)[0]         # optional: a Theta with X Theta = fit
    return fit, Theta
# [end]


# [region: nuc]
def nuclear_penalized(X, Y, tau):
    """Remark 4.5: argmin (1/n)|Y - X Theta|_F^2 + tau ||Theta||_1 (nuclear norm), a convex program."""
    n, d = X.shape
    Theta = cp.Variable((d, Y.shape[1]))
    obj = cp.sum_squares(Y - X @ Theta) / n + tau * cp.normNuc(Theta)
    cp.Problem(cp.Minimize(obj)).solve(solver=cp.SCS, eps=1e-9, max_iters=100000)
    return Theta.value
# [end]


# [region: pca]
def empirical_cov(X):
    """Sigma_hat = (1/n) sum X_i X_i^T for rows X_i (the notes' model has mean zero, so no centring)."""
    return X.T @ X / X.shape[0]


def top_eigvec(S):
    w, V = np.linalg.eigh(S)                               # ascending eigenvalues of a symmetric matrix
    return V[:, -1], w[-1]


def sin_angle(u, v):
    """sin of the principal angle between span(u) and span(v), unit vectors: sign-free, as in Theorem 4.8."""
    c = min(1.0, abs(float(u @ v)))
    return math.sqrt(1.0 - c * c)
# [end]


# [region: spca]
def sparse_top_eigvec(S, k):
    """A k-sparse leading eigenvector: the best top eigenvector over all k x k principal submatrices.
    Exact, and exponential: C(d, k) eigenproblems. Fine for d = 100, k = 3 (161,700 of them)."""
    d = S.shape[0]
    idx = np.array(list(itertools.combinations(range(d), k)))
    sub = S[idx[:, :, None], idx[:, None, :]]              # (C(d,k), k, k)
    top = np.linalg.eigvalsh(sub)[:, -1]
    j = int(np.argmax(top))
    w, V = np.linalg.eigh(sub[j])
    u = np.zeros(d)
    u[idx[j]] = V[:, -1]
    return u, top[j]                                       # top[j] = lambda^k_max(S)


def sparse_pca_sdp(S, lam):
    """Convex relaxation (d'Aspremont et al. 2007): max <S, Z> - lam sum|Z_ij| over Z PSD with trace 1."""
    d = S.shape[0]
    Z = cp.Variable((d, d), PSD=True)
    obj = cp.trace(S @ Z) - lam * cp.sum(cp.abs(Z))
    cp.Problem(cp.Maximize(obj), [cp.trace(Z) == 1]).solve(solver=cp.SCS, eps=1e-7, max_iters=50000)
    return top_eigvec((Z.value + Z.value.T) / 2)[0]
# [end]


# [region: soft]
def svt_soft(y, thresh):
    """Soft thresholding of the singular values: the proximal map of thresh * nuclear norm."""
    U, lam, Vt = np.linalg.svd(y, full_matrices=False)
    return (U * np.maximum(lam - thresh, 0.0)) @ Vt


def problem_4_3(X, Y, tau):
    """Closed form of argmin (1/n)|Y - X Theta|_F^2 + tau ||X Theta||_1: soft-threshold P_X Y at n tau / 2."""
    n = X.shape[0]
    Phi, sX, _ = np.linalg.svd(X, full_matrices=False)
    Phi = Phi[:, sX > sX[0] * 1e-12]
    return svt_soft(Phi @ (Phi.T @ Y), n * tau / 2)        # this is X Theta_hat
# [end]


def orth(rng, m, k):
    return np.linalg.qr(rng.standard_normal((m, k)))[0]


def main():
    eps = np.finfo(float).eps
    rng = np.random.default_rng(20261210)

    # svt on a matrix with known singular values: keeps exactly those above the threshold
    lam = np.array([5.0, 3.0, 1.0, 0.5])
    U, V = orth(rng, 6, 4), orth(rng, 5, 4)
    A = U @ np.diag(lam) @ V.T
    B = svt(A, 2.0)
    want = U[:, :2] @ np.diag(lam[:2]) @ V[:, :2].T
    assert np.abs(B - want).max() < 200 * eps * lam[0]
    print(f"svt keeps 2 of singular values {lam.tolist()} at threshold 2: max error {np.abs(B - want).max():.1e}")

    # rank_penalized: equals the best of the truncated SVDs of Ybar scored by the criterion, and beats raw least squares
    n, d, T = 100, 30, 20
    X = rng.standard_normal((n, d))
    Th = orth(rng, d, 3) @ np.diag([3.0, 2.2, 1.8]) @ orth(rng, T, 3).T
    Y = X @ Th + rng.standard_normal((n, T))
    tau = 1.1 * (math.sqrt(d) + math.sqrt(T)) / math.sqrt(n)
    fit, Theta = rank_penalized(X, Y, tau)
    crit = lambda Z: np.linalg.norm(Y - Z) ** 2 / n + 2 * tau ** 2 * np.linalg.matrix_rank(Z, tol=1e-8)
    P = X @ np.linalg.pinv(X)
    u, s, vt = np.linalg.svd(P @ Y, full_matrices=False)
    brute = min(crit((u[:, :k] * s[:k]) @ vt[:k]) for k in range(T + 1))
    assert abs(crit(fit) - brute) < 1e-9 * brute
    assert np.abs(X @ Theta - fit).max() < 1e-8 * np.abs(fit).max()
    e_rk = np.linalg.norm(fit - X @ Th) ** 2 / n
    e_ls = np.linalg.norm(P @ Y - X @ Th) ** 2 / n
    assert np.linalg.matrix_rank(fit, tol=1e-8) == 3 and e_rk < e_ls / 3
    print(f"rank_penalized: rank 3 chosen, (1/n)|X Theta_hat - X Theta*|^2 = {e_rk:.4f}, least squares {e_ls:.4f}")

    # nuclear_penalized: under ORT (X^T X = n I) the minimiser is soft thresholding of y = X^T Y / n at tau / 2
    n2, d2, T2 = 40, 8, 6
    X2 = math.sqrt(n2) * orth(rng, n2, d2)
    Y2 = X2 @ (orth(rng, d2, 2) @ np.diag([2.0, 1.2]) @ orth(rng, T2, 2).T) + 0.5 * rng.standard_normal((n2, T2))
    tau2 = 0.4
    Tn = nuclear_penalized(X2, Y2, tau2)
    closed = svt_soft(X2.T @ Y2 / n2, tau2 / 2)
    gap = np.abs(Tn - closed).max()
    assert gap < 1e-5, gap                                  # SCS tolerance 1e-9 on the residuals
    print(f"nuclear_penalized under ORT matches soft thresholding of X^T Y / n at tau/2: max gap {gap:.1e}")

    # pca: spiked model, the angle obeys Davis-Kahan sin <= (2/theta)||Sigma_hat - Sigma||_op
    d3, theta = 50, 3.0
    v = orth(rng, d3, 1)[:, 0]
    Sig = theta * np.outer(v, v) + np.eye(d3)
    Xs = rng.standard_normal((2000, d3)) @ np.linalg.cholesky(Sig).T
    S = empirical_cov(Xs)
    vh, lh = top_eigvec(S)
    sn, bound = sin_angle(vh, v), 2 / theta * np.linalg.norm(S - Sig, 2)
    assert sn <= bound and abs(lh - (1 + theta)) < 0.3
    print(f"pca: n = 2000, d = 50, theta = 3: sin angle {sn:.4f} <= Davis-Kahan {bound:.4f}; top eigenvalue {lh:.3f} (1 + theta = 4)")

    # spca: exhaustive search and the SDP relaxation both find a planted 3-sparse spike with n < d
    d4, k4, n4 = 30, 3, 20
    supp = np.array([4, 11, 25])
    v4 = np.zeros(d4)
    v4[supp] = 1 / math.sqrt(3)
    Sig4 = 4.0 * np.outer(v4, v4) + np.eye(d4)
    X4 = rng.standard_normal((n4, d4)) @ np.linalg.cholesky(Sig4).T
    S4 = empirical_cov(X4)
    u_ex, lk = sparse_top_eigvec(S4, k4)
    u_sdp = sparse_pca_sdp(S4, 0.5)
    u_pca = top_eigvec(S4)[0]
    got = sorted(np.argsort(-np.abs(u_ex))[:3].tolist())
    got_sdp = sorted(np.argsort(-np.abs(u_sdp))[:3].tolist())
    assert got == supp.tolist() and got_sdp == supp.tolist(), (got, got_sdp)
    assert abs(u_ex @ S4 @ u_ex - lk) < 1e3 * eps * lk
    print(f"spca: n = {n4} < d = {d4}; exhaustive support {got}, SDP support {got_sdp}; sin angle: "
          f"exhaustive {sin_angle(u_ex, v4):.3f}, SDP {sin_angle(u_sdp / np.linalg.norm(u_sdp), v4):.3f}, plain PCA {sin_angle(u_pca, v4):.3f}")

    # problem_4_3: closed form equals the convex program solved by cvxpy
    n5, d5, T5 = 30, 8, 6
    X5 = rng.standard_normal((n5, d5))
    Y5 = X5 @ (orth(rng, d5, 2) @ np.diag([1.5, 1.0]) @ orth(rng, T5, 2).T) + 0.5 * rng.standard_normal((n5, T5))
    Tv = cp.Variable((d5, T5))
    cp.Problem(cp.Minimize(cp.sum_squares(Y5 - X5 @ Tv) / n5 + 0.2 * cp.normNuc(X5 @ Tv))).solve(solver=cp.SCS, eps=1e-9)
    gap5 = np.abs(X5 @ Tv.value - problem_4_3(X5, Y5, 0.2)).max()
    assert gap5 < 1e-6, gap5
    print(f"problem_4_3 closed form vs cvxpy: max gap {gap5:.1e}")
    print("self-test passed")


if __name__ == "__main__":
    main()
