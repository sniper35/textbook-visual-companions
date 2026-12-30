#!/usr/bin/env python3
"""Runnable computational examples for Axler LADR 4e Chapter 5 Part A (Sections 5A-5B).
Implements Horner operator-polynomial evaluation p(T), exact rational minimal-polynomial
extraction (5.22-5.25), a vectorized Monte Carlo re-measurement of Book p. 145's 4-by-4
random integer matrix claims (> 99.8% in [-10, 10] and > 99.999% in [-100, 100]), and
numerical verification of Example 5.26 / 5.28's quintic companion operator 3 - 6z + z^5.
"""
from __future__ import annotations

from fractions import Fraction
import numpy as np


# [region: horner-operator-poly-and-krylov-525]
def eval_operator_poly(coeffs_asc: list[float | complex], A: np.ndarray) -> np.ndarray:
    """Evaluate p(A) = a_0 I + a_1 A + ... + a_m A^m via matrix Horner recurrence."""
    n = A.shape[0]
    eye = np.eye(n, dtype=A.dtype)
    acc = coeffs_asc[-1] * eye
    for a in reversed(coeffs_asc[:-1]):
        acc = acc @ A + a * eye
    return acc


def measure_krylov_525_success_rate(bound: int, trials: int, seed: int) -> float:
    """Re-measure Book p. 145: fraction of 4x4 integer matrices in [-bound, bound]
    where [e_1, A e_1, A^2 e_1, A^3 e_1] is nonsingular so 5.25 uniquely yields minpoly(A).
    """
    rng = np.random.default_rng(seed)
    mats = rng.integers(-bound, bound + 1, size=(trials, 4, 4)).astype(np.float64)
    e1 = np.zeros((trials, 4, 1), dtype=np.float64)
    e1[:, 0, 0] = 1.0
    v1 = mats @ e1
    v2 = mats @ v1
    v3 = mats @ v2
    krylov = np.concatenate([e1, v1, v2, v3], axis=2)
    dets = np.linalg.det(krylov)
    # Integer 4x4 Krylov matrix is nonsingular over Q iff |det| >= 0.5 in float64
    return float(np.mean(np.abs(dets) >= 0.5))


rate_10 = measure_krylov_525_success_rate(bound=10, trials=100_000, seed=2026051)
rate_100 = measure_krylov_525_success_rate(bound=100, trials=200_000, seed=2026052)
assert rate_10 > 0.998
assert rate_100 > 0.99998
# [end]


# [region: exact-minpoly-and-example-528]
def rref_q(mat_in: list[list[int | Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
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


def exact_minpoly_q(A_in: list[list[int | Fraction]]) -> list[Fraction]:
    """Exact monic minimal polynomial [c_0, ..., c_{m-1}, 1] over Q (Section 5B, p. 145)."""
    n = len(A_in)
    A = np.array([[Fraction(x) for x in row] for row in A_in], dtype=object)
    powers = [np.array([[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)], dtype=object)]
    for m in range(1, n + 1):
        powers.append(powers[-1] @ A)
        # Solve c_0 I + ... + c_{m-1} A^{m-1} = -A^m as n^2 equations in m unknowns
        cols = [powers[k].reshape(-1) for k in range(m)] + [(-powers[m]).reshape(-1)]
        aug = [[cols[c][r] for c in range(m + 1)] for r in range(n * n)]
        rref, pivs = rref_q(aug)
        if m not in pivs and len(pivs) == m:
            coeffs = [rref[idx][m] for idx in range(m)] + [Fraction(1)]
            return coeffs
    raise RuntimeError("Degree exceeded dim V")


# Examples 5.26 & 5.28: 5x5 companion operator with minimal polynomial 3 - 6z + z^5
M_526 = [
    [0, 0, 0, 0, -3],
    [1, 0, 0, 0, 6],
    [0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0],
]
mp_526 = exact_minpoly_q(M_526)
assert mp_526 == [Fraction(3), Fraction(-6), Fraction(0), Fraction(0), Fraction(0), Fraction(1)]
assert np.allclose(eval_operator_poly([3.0, -6.0, 0.0, 0.0, 0.0, 1.0], np.array(M_526, dtype=float)), 0.0)
eigs_528 = np.linalg.eigvals(np.array(M_526, dtype=float))
real_sorted = sorted(float(z.real) for z in eigs_528 if abs(z.imag) < 1e-9)
assert np.allclose(np.round(real_sorted, 2), [-1.67, 0.51, 1.40])
# [end]


if __name__ == "__main__":
    print(f"Book p. 145 Krylov 5.25 success rates: [-10,10] = {rate_10*100:.4f}%, [-100,100] = {rate_100*100:.5f}%")
    print("Ex 5.28 eigenvalues:", [f"{z.real:.4f}{z.imag:+.4f}j" for z in sorted(eigs_528, key=lambda w: (abs(w.imag) > 1e-9, w.real, -w.imag))])
