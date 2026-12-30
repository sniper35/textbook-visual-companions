#!/usr/bin/env python3
"""Runnable symbolic & numerical examples for Axler LADR 4e Chapter 9 Part A (Sections 9A-9B)."""
from __future__ import annotations

import itertools
import numpy as np


# [region: bilinear-congruence-and-quadratic-forms-9a]
def bilinear_and_quadratic_demo() -> dict[str, object]:
    """Verify Book Example 9.8 congruence A = C^t B C, Theorem 9.17 sym/alt split, and 9.22-9.23."""
    # Example 9.8: beta(p, q) = p(2) * q'(3) on P_2(R)
    # Basis e = (1, x - 2, (x - 3)^2), Basis f = (1, x, x^2)
    A = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    B = np.array([[0.0, 1.0, 6.0], [0.0, 2.0, 12.0], [0.0, 4.0, 24.0]])
    C = np.array([[1.0, -2.0, 9.0], [0.0, 1.0, -6.0], [0.0, 0.0, 1.0]])
    assert np.allclose(A, C.T @ B @ C, atol=1e-12)
    # Contrast operator similarity C^{-1} B C != A:
    assert not np.allclose(A, np.linalg.inv(C) @ B @ C)

    # Example 9.19 & 9.22: q(x1, x2, x3) = x1^2 - 4 x1 x2 + 8 x1 x3 - 3 x3^2
    M_beta = np.array([[1.0, -4.0, 8.0], [0.0, 0.0, 0.0], [0.0, 0.0, -3.0]])
    M_sym = 0.5 * (M_beta + M_beta.T)
    M_alt = 0.5 * (M_beta - M_beta.T)
    assert np.allclose(M_sym, np.array([[1.0, -2.0, 4.0], [-2.0, 0.0, 0.0], [4.0, 0.0, -3.0]]))
    # Theorem 9.13 & 9.23(b): ONB diagonalization of symmetric bilinear / quadratic form on R^3
    eigs, Q = np.linalg.eigh(M_sym)
    assert np.allclose(Q.T @ M_sym @ Q, np.diag(eigs), atol=1e-12)
    # Verify q_alt(x) == 0 for arbitrary vectors
    x = np.array([2.5, -1.3, 4.1])
    assert abs(float(x @ M_alt @ x)) < 1e-14
    assert abs(float(x @ M_beta @ x) - float(x @ M_sym @ x)) < 1e-13

    return {
        "ex908_congruence_err": round(float(np.linalg.norm(A - C.T @ B @ C)), 14),
        "ex922_sym_eigs": [round(float(v), 6) for v in sorted(eigs, reverse=True)],
        "ex922_sym_matrix": M_sym.tolist(),
    }
# [end]


# [region: alternating-multilinear-and-permutations-9b]
def permutation_sign(perm: tuple[int, ...]) -> int:
    """Definition 9.32: sign(j_1, ..., j_m) = (-1)^N where N counts inversions k < l appearing after l."""
    m = len(perm)
    pos = {val: idx for idx, val in enumerate(perm)}
    inversions = 0
    for k in range(1, m + 1):
        for ell in range(k + 1, m + 1):
            if pos[k] > pos[ell]:
                inversions += 1
    return -1 if (inversions % 2) else 1


def alternating_multilinear_demo() -> dict[str, object]:
    """Verify Example 9.33 signs, Theorem 9.36-9.38 alternating n-linear uniqueness, and Ex 9B.2."""
    assert permutation_sign((1, 2, 3, 4)) == 1
    assert permutation_sign((2, 1, 3, 4)) == -1
    for m in range(2, 7):
        cyc = tuple(list(range(2, m + 1)) + [1])
        assert permutation_sign(cyc) == ((-1) ** (m - 1))

    # Theorem 9.36 & 9.38 on R^3: unique alternating 3-linear form with alpha(e1, e2, e3) = 1
    B = np.array([[2.0, -1.0, 3.0], [1.0, 4.0, -2.0], [-3.0, 2.0, 5.0]])
    leibniz_val = 0.0
    for perm in itertools.permutations([1, 2, 3]):
        sgn = permutation_sign(perm)
        leibniz_val += sgn * B[perm[0] - 1, 0] * B[perm[1] - 1, 1] * B[perm[2] - 1, 2]
    assert abs(leibniz_val - float(np.linalg.det(B))) < 1e-12

    # Dependent list check (9.28): v3 = 2*v1 - v2 => alpha(v1, v2, v3) == 0
    B_dep = np.column_stack([B[:, 0], B[:, 1], 2.0 * B[:, 0] - B[:, 1]])
    dep_val = sum(
        permutation_sign(p) * B_dep[p[0] - 1, 0] * B_dep[p[1] - 1, 1] * B_dep[p[2] - 1, 2]
        for p in itertools.permutations([1, 2, 3])
    )
    assert abs(dep_val) < 1e-12

    return {
        "sample_3x3_leibniz": round(leibniz_val, 6),
        "dep_3x3_leibniz": round(dep_val, 12),
        "perm4_even_count": sum(1 for p in itertools.permutations([1, 2, 3, 4]) if permutation_sign(p) == 1),
        "perm4_odd_count": sum(1 for p in itertools.permutations([1, 2, 3, 4]) if permutation_sign(p) == -1),
    }
# [end]


BILIN_DATA = bilinear_and_quadratic_demo()
ALT_DATA = alternating_multilinear_demo()

if __name__ == "__main__":
    print("BILIN_DATA:", BILIN_DATA)
    print("ALT_DATA:", ALT_DATA)
