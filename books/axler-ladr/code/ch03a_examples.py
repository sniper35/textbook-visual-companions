#!/usr/bin/env python3
"""Runnable computational examples for Axler LADR 4e Chapter 3 Part A (Sections 3A-3C).
Implements exact rational null-space / range basis extraction verifying the Fundamental
Theorem of Linear Maps (3.21), 1-based vs 0-based M(T) construction (3.31, 3.43),
and exact column-row factorization A = C @ R proving column rank == row rank (3.56-3.57).
"""
from __future__ import annotations

from fractions import Fraction
import numpy as np


# [region: null-range-fundamental-theorem]
def rref_q(mat_in: list[list[int | Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """Exact rational RREF over Q returning (rref_matrix, pivot_col_indices)."""
    mat = [[Fraction(x) for x in row] for row in mat_in]
    m, n = len(mat), len(mat[0])
    pivots: list[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = next((i for i in range(r, m) if mat[i][c] != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        mat[r] = [v / pv for v in mat[r]]
        for i in range(m):
            if i != r and mat[i][c] != 0:
                fac = mat[i][c]
                mat[i] = [mat[i][j] - fac * mat[r][j] for j in range(n)]
        pivots.append(c)
        r += 1
    return mat, pivots


def null_and_range_bases_q(
    mat_in: list[list[int | Fraction]],
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Exact bases of null T (in F^n) and range T (in F^m) for T(x) = A x."""
    m, n = len(mat_in), len(mat_in[0])
    rref, pivs = rref_q(mat_in)
    piv_set = set(pivs)
    free_cols = [c for c in range(n) if c not in piv_set]
    null_basis: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * n
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivs):
            vec[pc] = -rref[row_idx][fc]
        null_basis.append(vec)
    range_basis = [[Fraction(mat_in[i][pc]) for i in range(m)] for pc in pivs]
    return null_basis, range_basis


# Verify Theorem 3.21 (dim V = dim null T + dim range T) on a 3x5 map T : F^5 -> F^3
A_map = [[1, 3, 2, 0, 4], [2, 6, 5, 1, 9], [3, 9, 7, 1, 13]]
null_b, range_b = null_and_range_bases_q(A_map)
assert len(null_b) == 3 and len(range_b) == 2
assert len(null_b) + len(range_b) == 5
# [end]


# [region: matrix-of-map-and-cr-factorization]
def column_row_factorization_356(
    mat_in: list[list[int | Fraction]],
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Axler Theorem 3.56 exact factorization A = C R (C is m-by-c, R is c-by-n)."""
    rref, pivs = rref_q(mat_in)
    c = len(pivs)
    assert c >= 1, "Theorem 3.56 assumes column rank c >= 1"
    m = len(mat_in)
    C = [[Fraction(mat_in[i][pc]) for pc in pivs] for i in range(m)]
    R = [rref[row_idx][:] for row_idx in range(c)]
    return C, R


def matmul_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact rational matrix product (3.41): (AB)_{j,k} = sum_r A_{j,r} B_{r,k}."""
    m, inner, p = len(A), len(A[0]), len(B[0])
    return [
        [sum((A[j][r] * B[r][k] for r in range(inner)), Fraction(0)) for k in range(p)]
        for j in range(m)
    ]


# Verify A = C R and column rank == row rank == 2 on A_map (3x5, rank 2)
C_fac, R_fac = column_row_factorization_356(A_map)
assert len(C_fac) == 3 and len(C_fac[0]) == 2 and len(R_fac) == 2 and len(R_fac[0]) == 5
assert matmul_q(C_fac, R_fac) == [[Fraction(x) for x in row] for row in A_map]

# Verify M(D) on P_3(R) -> P_2(R) (Example 3.33) vs float64 matmul
M_D = np.array([[0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3]], dtype=float)
p_coeffs = np.array([5.0, -2.0, 4.0, 1.0])  # 5 - 2x + 4x^2 + x^3
assert np.allclose(M_D @ p_coeffs, np.array([-2.0, 8.0, 3.0]))  # -2 + 8x + 3x^2
# [end]


if __name__ == "__main__":
    print("ch03a_examples: dim null T =", len(null_b), "+ dim range T =", len(range_b), "== dim F^5 = 5")
    print("ch03a_examples: A = C R exact match, C shape = 3x2, R shape = 2x5")
