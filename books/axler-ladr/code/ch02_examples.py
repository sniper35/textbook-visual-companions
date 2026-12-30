#!/usr/bin/env python3
"""Runnable computational examples for Axler LADR 4e Chapter 2 (Sections 2A-2C).
Compares exact rational Gaussian elimination against float64 SVD rank tolerance,
and implements Axler's left-to-right spanning reduction (2.30) and basis extension (2.32).
"""
from __future__ import annotations

from fractions import Fraction
import numpy as np


# [region: span-and-independence]
def exact_rank_q(cols: list[list[int | Fraction]]) -> int:
    """Exact rank of column vectors over Q (zero floating-point rounding)."""
    if not cols:
        return 0
    m, k = len(cols[0]), len(cols)
    mat = [[Fraction(cols[j][i]) for j in range(k)] for i in range(m)]
    r = 0
    for c in range(k):
        piv = next((i for i in range(r, m) if mat[i][c] != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        mat[r] = [x / pv for x in mat[r]]
        for i in range(m):
            if i != r and mat[i][c] != 0:
                f = mat[i][c]
                mat[i] = [mat[i][j] - f * mat[r][j] for j in range(k)]
        r += 1
    return r


def in_span_q(vectors: list[list[int | Fraction]], target: list[int | Fraction]) -> bool:
    """v in span(v_1, ..., v_m) iff rank(v_1, ..., v_m, v) == rank(v_1, ..., v_m)."""
    r0 = exact_rank_q(vectors)
    return exact_rank_q(vectors + [target]) == r0


# Near-dependent list in R^3 where v_3 = v_1 + v_2 + (0, 0, 1e-15)
eps = Fraction(1, 10**15)
v1 = [Fraction(1), Fraction(2), Fraction(3)]
v2 = [Fraction(4), Fraction(5), Fraction(6)]
v3 = [v1[i] + v2[i] + (eps if i == 2 else Fraction(0)) for i in range(3)]
A_f64 = np.array([[float(c[i]) for c in (v1, v2, v3)] for i in range(3)])
assert exact_rank_q([v1, v2, v3]) == 3
assert int(np.linalg.matrix_rank(A_f64)) == 2
# [end]


# [region: basis-reduction-and-extension]
def reduce_spanning_to_basis_230(vectors: list[list[int | Fraction]]) -> list[int]:
    """Axler Theorem 2.30 left-to-right scan returning kept 0-based indices.
    Step 1 drops v_1 iff v_1 == 0; Step j drops v_j iff v_j in span(kept so far).
    """
    kept_indices: list[int] = []
    kept_vecs: list[list[int | Fraction]] = []
    for j, vj in enumerate(vectors):
        if all(Fraction(x) == 0 for x in vj):
            continue
        if not in_span_q(kept_vecs, vj):
            kept_indices.append(j)
            kept_vecs.append(vj)
    return kept_indices


def extend_independent_to_basis_232(
    indep: list[list[int | Fraction]], n: int
) -> list[list[Fraction]]:
    """Axler Theorem 2.32: append standard basis e_1..e_n and reduce via 2.30."""
    assert exact_rank_q(indep) == len(indep), "input list must be linearly independent"
    std = [[Fraction(1 if i == j else 0) for i in range(n)] for j in range(n)]
    combined = [[Fraction(x) for x in v] for v in indep] + std
    idx = reduce_spanning_to_basis_230(combined)
    return [combined[k] for k in idx]


# Example 2.28 / 2.31 reduction in F^2: (1,2), (3,6), (4,7), (5,9) -> keeps indices [0, 2]
ex231 = [[1, 2], [3, 6], [4, 7], [5, 9]]
assert reduce_spanning_to_basis_230(ex231) == [0, 2]

# Exercise 2B.3 extension in R^5: U = {(3x_2, x_2, 7x_4, x_4, x_5)} -> basis of U + e_1, e_3 -> rank 5
u_basis = [[3, 1, 0, 0, 0], [0, 0, 7, 1, 0], [0, 0, 0, 0, 1]]
full_b = extend_independent_to_basis_232(u_basis, 5)
assert len(full_b) == 5 and exact_rank_q(full_b) == 5
# [end]


if __name__ == "__main__":
    print("ch02_examples: exact rank =", exact_rank_q([v1, v2, v3]), "vs float64 SVD rank =", int(np.linalg.matrix_rank(A_f64)))
    print("ch02_examples: Ex 2.31 kept indices =", reduce_spanning_to_basis_230(ex231))
    print("ch02_examples: Ex 2B.3 extended basis length =", len(full_b))
