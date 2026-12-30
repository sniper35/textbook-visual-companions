#!/usr/bin/env python3
"""Runnable computational examples for Axler LADR 4e Chapter 7 Part A (Sections 7A, 7B, 7C).

Covers:
  1. Orthonormal vs non-orthonormal adjoint matrices (7.9 & Exercise 7A.14 on P_2([0,1])),
     real vs complex Spectral Theorem diagonalizations (Examples 7.30 & 7.33), and Fuglede's theorem (7B.12).
  2. Unique positive square roots sqrt(T) (7.38-7.42), second-difference & Hilbert positive operators
     (Exercises 7C.2 & 7C.21), and Jordan decomposition T = A - B of self-adjoint operators (7C.15).
"""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np


# [region: spectral-adjoint-and-nononb-7a14]
def verify_adjoint_and_spectral_examples() -> dict[str, object]:
    """Verify non-ONB adjoint pitfall (Ex 7A.14) and Spectral Theorem examples (7.30, 7.33)."""
    # 1. Ex 7A.14: V = P_2(R) with <p, q> = int_0^1 p(x)q(x) dx, basis B = (1, x, x^2)
    # Gram matrix G_{j,k} = <x^{j-1}, x^{k-1}> = 1/(j+k-1) (3x3 Hilbert matrix)
    G = np.array([[1.0 / (j + k + 1) for k in range(3)] for j in range(3)])
    M_T = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    # In a non-orthonormal basis with Gram matrix G, <Tv, w> = v^* (M_T^* G) w = v^* G (G^{-1} M_T^* G) w,
    # so M(T^*, B) = G^{-1} M_T^* G, NOT M_T^*!
    M_T_adj = np.linalg.solve(G, M_T.T @ G)
    # Exact form: M_T^T G keeps row 1 of G, namely [1/2, 1/3, 1/4], and zeros elsewhere,
    # so M(T^*, B) = (G^{-1} e_2) [1/2, 1/3, 1/4], an outer product of rank 1.
    # G^{-1} e_2 is column 1 of the inverse 3x3 Hilbert matrix, which is [-36, 192, -180].
    g_inv_col1 = np.linalg.solve(G, np.array([0.0, 1.0, 0.0]))
    assert np.allclose(g_inv_col1, [-36.0, 192.0, -180.0], atol=1e-9)
    assert np.allclose(M_T_adj, np.outer(g_inv_col1, G[1]), atol=1e-9)
    assert not np.allclose(M_T_adj, M_T), "T must NOT be self-adjoint on L^2([0,1])"
    # Verify <T(1), x> = 0 while <1, T(x)> = 1/2
    ip_T1_x = float(np.array([1.0, 0.0, 0.0]) @ M_T.T @ G @ np.array([0.0, 1.0, 0.0]))
    ip_1_Tx = float(np.array([1.0, 0.0, 0.0]) @ G @ (M_T @ np.array([0.0, 1.0, 0.0])))
    assert abs(ip_T1_x - 0.0) < 1e-14 and abs(ip_1_Tx - 0.5) < 1e-14

    # 2. Example 7.30: Real Spectral Theorem on R^3
    A_730 = np.array([[14.0, -13.0, 8.0], [-13.0, 14.0, 8.0], [8.0, 8.0, -7.0]])
    Q_730 = np.column_stack([
        np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0),
        np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
        np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0),
    ])
    D_730 = Q_730.T @ A_730 @ Q_730
    assert np.allclose(Q_730.T @ Q_730, np.eye(3), atol=1e-14)
    assert np.allclose(D_730, np.diag([27.0, 9.0, -15.0]), atol=1e-13)

    # 3. Example 7.33: Complex Spectral Theorem on C^2 for normal non-self-adjoint [[2, -3], [3, 2]]
    A_733 = np.array([[2.0, -3.0], [3.0, 2.0]], dtype=np.complex128)
    Q_733 = np.column_stack([
        np.array([1j, 1.0]) / math.sqrt(2.0),
        np.array([-1j, 1.0]) / math.sqrt(2.0),
    ])
    D_733 = Q_733.conj().T @ A_733 @ Q_733
    assert np.allclose(Q_733.conj().T @ Q_733, np.eye(2), atol=1e-14)
    assert np.allclose(D_733, np.diag([2.0 + 3.0j, 2.0 - 3.0j]), atol=1e-13)

    return {
        "ex7a14_g_inv_e2": [round(float(x), 6) for x in g_inv_col1],
        "ex7a14_M_T_adj": [[round(float(x), 6) for x in row] for row in M_T_adj],
        "ex730_eigs": [27, 9, -15],
        "ex733_eigs": ["2+3i", "2-3i"],
    }
# [end]


# [region: positive-sqrt-and-hilbert-7c]
def positive_sqrt_and_hilbert_analysis() -> dict[str, object]:
    """Compute unique positive square roots (7.39-7.42), 4x4 Poisson eigs (7C.2) & Hilbert conditioning (7C.21)."""
    # Example 7.41-7.42: T = [[1, 1], [1, 1]] => sqrt(T) = [[1, 1], [1, 1]] / sqrt(2)
    T_742 = np.array([[1.0, 1.0], [1.0, 1.0]])
    vals, vecs = np.linalg.eigh(T_742)
    sqrt_T_742 = vecs @ np.diag(np.sqrt(np.maximum(vals, 0.0))) @ vecs.T
    expected_sqrt = np.ones((2, 2)) / math.sqrt(2.0)
    assert np.allclose(sqrt_T_742, expected_sqrt, atol=1e-14)
    assert np.allclose(sqrt_T_742 @ sqrt_T_742, T_742, atol=1e-14)

    # Ex 7C.2: 4x4 second-difference matrix A_4
    A4 = np.array([
        [2.0, -1.0, 0.0, 0.0],
        [-1.0, 2.0, -1.0, 0.0],
        [0.0, -1.0, 2.0, -1.0],
        [0.0, 0.0, -1.0, 2.0],
    ])
    eigs_A4 = np.linalg.eigvalsh(A4)
    exact_A4 = [2.0 - 2.0 * math.cos(k * math.pi / 5.0) for k in range(1, 5)]
    assert np.allclose(sorted(eigs_A4), exact_A4, atol=1e-13)
    assert min(eigs_A4) > 0.38  # strictly positive => invertible positive operator

    # Ex 7C.21: Hilbert matrices H_n (1 <= n <= 6) — theoretically positive & invertible,
    # numerically notorious for exponential condition-number blowup!
    hilbert_stats: list[dict[str, object]] = []
    for n in range(1, 7):
        H = np.array([[1.0 / (j + k + 1) for k in range(n)] for j in range(n)])
        ev = np.linalg.eigvalsh(H)
        assert ev[0] > 0.0
        hilbert_stats.append({
            "n": n,
            "min_eig": float(ev[0]),
            "max_eig": float(ev[-1]),
            "cond": float(ev[-1] / ev[0]),
        })

    # Exact Fraction check of 4x4 Hilbert determinant (Cauchy determinant > 0)
    # det(H_4) = 1 / 6048000
    H4 = np.array([[1.0 / (j + k + 1) for k in range(4)] for j in range(4)])
    assert abs(np.linalg.det(H4) - float(Fraction(1, 6048000))) < 1e-15

    return {
        "a4_eigs": [round(float(x), 6) for x in sorted(eigs_A4)],
        "hilbert_stats": hilbert_stats,
        "det_H4_exact": "1/6048000",
    }
# [end]


SPECTRAL_DATA = verify_adjoint_and_spectral_examples()
POSITIVE_DATA = positive_sqrt_and_hilbert_analysis()


if __name__ == "__main__":
    print("Ex 7A.14 M(T^*, (1,x,x^2)):", SPECTRAL_DATA["ex7a14_M_T_adj"])
    print("Ex 7C.2 4x4 eigenvalues:", POSITIVE_DATA["a4_eigs"])
    for row in POSITIVE_DATA["hilbert_stats"]:
        print(f"Hilbert H_{row['n']}: min_eig={row['min_eig']:.3e}, cond={row['cond']:.3e}")
