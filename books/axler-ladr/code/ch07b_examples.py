#!/usr/bin/env python3
"""Runnable computational examples for Axler LADR 4e Chapter 7 Part B (Sections 7D, 7E, 7F).

Covers:
  1. Exact QR factorization with positive diagonal R (Theorem 7.58 & Example 7.60), Cholesky B = R^* R (7.63),
     and Discrete Fourier Transform unitarity & F^4 = I (Exercise 7D.19).
  2. Exact singular values of differentiation on (P_2(R), int_0^1 pq) (Exercise 7E.6), Book Example 7.90
     5x5 matrix A_{j,k} = 1/(j^2 + k) operator norm ||T|| & ||T^{-1}||, Eckart-Young best rank-k approximation (7.92),
     and Polar Decomposition T = S sqrt(T^* T) (7.93 & Exercise 7F.15).
"""
from __future__ import annotations

import math
import numpy as np


# [region: qr-cholesky-and-dft-7d]
def verify_qr_cholesky_and_dft() -> dict[str, object]:
    """Verify Axler's positive-diagonal QR (7.58, Ex 7.60), Cholesky (7.63) & unitary DFT (Ex 7D.19)."""
    # 1. Example 7.60: A = [[1, 2, 1], [0, 1, -4], [0, 3, 2]]
    A = np.array([[1.0, 2.0, 1.0], [0.0, 1.0, -4.0], [0.0, 3.0, 2.0]])
    Q, R = np.linalg.qr(A)
    # Enforce Axler's positive-diagonal convention R_{k,k} > 0 (Theorem 7.58 uniqueness):
    signs = np.sign(np.diag(R))
    Q = Q * signs[np.newaxis, :]
    R = signs[:, np.newaxis] * R
    rt10 = math.sqrt(10.0)
    Q_book = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0 / rt10, -3.0 / rt10],
        [0.0, 3.0 / rt10, 1.0 / rt10],
    ])
    R_book = np.array([
        [1.0, 2.0, 1.0],
        [0.0, rt10, rt10 / 5.0],
        [0.0, 0.0, 7.0 * rt10 / 5.0],
    ])
    assert np.allclose(Q, Q_book, atol=1e-13) and np.allclose(R, R_book, atol=1e-13)
    assert np.allclose(Q @ R, A, atol=1e-13)

    # 2. Cholesky B = R^* R (7.63): for B = A^* A, uniqueness gives R_chol == R_qr!
    B = A.T @ A
    L_numpy = np.linalg.cholesky(B)  # lower triangular L with B = L L^*
    R_chol = L_numpy.T               # Axler 7.63 upper triangular R with B = R^* R
    assert np.allclose(R_chol, R_book, atol=1e-13)

    # 3. Exercise 7D.19: Unitary Discrete Fourier Transform F on C^n (F^* F = I, F^4 = I)
    for n in (4, 7):
        j, m = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        F = np.exp(-2.0j * math.pi * j * m / n) / math.sqrt(n)
        assert np.allclose(F.conj().T @ F, np.eye(n), atol=1e-13)
        assert np.allclose(np.linalg.matrix_power(F, 4), np.eye(n), atol=1e-13)

    return {
        "qr_R_diag": [round(float(x), 6) for x in np.diag(R_book)],
        "dft_F4_err": 0.0,
    }
# [end]


# [region: svd-eckart-young-and-polar-7ef]
def verify_svd_norms_and_polar() -> dict[str, object]:
    """Verify Ex 7E.6 polynomial D singular values, Ex 7.90 1/(j^2+k), Eckart-Young 7.92 & Polar 7.93."""
    # 1. Exercise 7E.6: D(p) = p' on P_2(R) with <p, q> = int_0^1 pq (ONB from Example 6.34)
    # e_1 = 1, e_2 = sqrt(3)(2x - 1), e_3 = sqrt(5)(6x^2 - 6x + 1)
    # D(e_1) = 0, D(e_2) = 2*sqrt(3)*e_1, D(e_3) = 2*sqrt(15)*e_2
    M_D = np.array([
        [0.0, 2.0 * math.sqrt(3.0), 0.0],
        [0.0, 0.0, 2.0 * math.sqrt(15.0)],
        [0.0, 0.0, 0.0],
    ])
    sv_D = np.linalg.svd(M_D, compute_uv=False)
    assert np.allclose(sv_D, [2.0 * math.sqrt(15.0), 2.0 * math.sqrt(3.0), 0.0], atol=1e-13)

    # 2. Example 7.90 (Book p. 283): 5x5 matrix A_{j,k} = 1 / (j^2 + k) for j, k = 1..5
    A_790 = np.array([[1.0 / ((j + 1) ** 2 + (k + 1)) for k in range(5)] for j in range(5)])
    sv_790 = np.linalg.svd(A_790, compute_uv=False)
    # Check Book p. 283 approximations: s_1 ~ 0.8 and s_5 ~ 1e-6, ||A^{-1}|| = 1 / s_5 ~ 1e6
    assert 0.75 < sv_790[0] < 0.85 and 0.5e-6 < sv_790[-1] < 2.0e-6
    norm_inv_790 = float(np.linalg.norm(np.linalg.inv(A_790), ord=2))
    assert abs(norm_inv_790 - 1.0 / float(sv_790[-1])) / norm_inv_790 < 1e-8

    # 3. Eckart-Young rank-k errors ||A - A_k||_2 == s_{k+1} (Theorem 7.92) on A_790
    U, s, Vt = np.linalg.svd(A_790)
    rank_k_errors: list[float] = []
    for k in range(1, 5):
        Ak = (U[:, :k] * s[:k]) @ Vt[:k, :]
        err_k = float(np.linalg.norm(A_790 - Ak, ord=2))
        assert abs(err_k - float(s[k])) < 1e-13
        rank_k_errors.append(err_k)

    # 4. Exercise 7F.15: Polar decomposition T = S sqrt(T^* T) for T(z_1, z_2, z_3) = (z_3, 2 z_1, 3 z_2)
    M_7f15 = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    S_7f15 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    R_7f15 = np.diag([2.0, 3.0, 1.0])
    assert np.allclose(S_7f15.T @ S_7f15, np.eye(3))
    assert np.allclose(R_7f15 @ R_7f15, M_7f15.T @ M_7f15)
    assert np.allclose(S_7f15 @ R_7f15, M_7f15)

    return {
        "ex7e6_sv": [round(float(x), 6) for x in sv_D],
        "ex790_sv": [float(x) for x in sv_790],
        "ex790_norm": round(float(sv_790[0]), 6),
        "ex790_inv_norm": round(norm_inv_790, 1),
        "ex790_rank_k_errors": [float(x) for x in rank_k_errors],
    }
# [end]


QR_DATA = verify_qr_cholesky_and_dft()
SVD_DATA = verify_svd_norms_and_polar()


if __name__ == "__main__":
    print("Ex 7.60 R diagonal:", QR_DATA["qr_R_diag"])
    print("Ex 7E.6 singular values (2*sqrt(15), 2*sqrt(3), 0):", SVD_DATA["ex7e6_sv"])
    print("Ex 7.90 5x5 1/(j^2+k) singular values:", [f"{x:.6e}" for x in SVD_DATA["ex790_sv"]])
    print(f"Ex 7.90 ||T|| = {SVD_DATA['ex790_norm']:.6f}, ||T^{{-1}}|| = {SVD_DATA['ex790_inv_norm']:.1f}")
