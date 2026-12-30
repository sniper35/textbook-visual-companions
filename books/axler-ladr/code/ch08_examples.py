#!/usr/bin/env python3
"""Runnable symbolic & numerical examples for Axler LADR 4e Chapter 8 (Sections 8A-8D)."""
from __future__ import annotations

from fractions import Fraction
import numpy as np


# [region: generalized-eigenspaces-and-cayley-hamilton-8ab]
def generalized_eigenspace_and_block_demo() -> dict[str, object]:
    """Verify Examples 8.6/8.10/8.21, 8.15(b), and 8.24/8.27/8.38 plus Cayley-Hamilton (8.29)."""
    # Example 8.15(b): nontrivial 3x3 nilpotent matrix with M^2 != 0 and M^3 == 0
    M_nil = np.array([[-3, 9, 0], [-7, 9, 6], [4, 0, -6]], dtype=float)
    assert not np.allclose(M_nil @ M_nil, 0.0)
    assert np.allclose(M_nil @ M_nil @ M_nil, 0.0)

    # Example 8.24 / 8.38: T(z1, z2, z3) = (6 z1 + 3 z2 + 4 z3, 6 z2 + 2 z3, 7 z3)
    A = np.array([[6.0, 3.0, 4.0], [0.0, 6.0, 2.0], [0.0, 0.0, 7.0]])
    # Basis of generalized eigenvectors: v1=(1,0,0), v2=(0,1,0) in G(6,T); v3=(10,2,1) in G(7,T)
    P = np.column_stack([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [10.0, 2.0, 1.0]])
    A_blk = np.linalg.inv(P) @ A @ P
    expected_blk = np.array([[6.0, 3.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 7.0]])
    assert np.allclose(A_blk, expected_blk, atol=1e-12)

    # Cayley-Hamilton (8.29): q(z) = (z - 6)^2 (z - 7) => q(A) == 0, whereas (A - 6I)(A - 7I) != 0
    I3 = np.eye(3)
    q_A = (A - 6.0 * I3) @ (A - 6.0 * I3) @ (A - 7.0 * I3)
    p_deg2 = (A - 6.0 * I3) @ (A - 7.0 * I3)
    assert np.allclose(q_A, 0.0, atol=1e-12)
    assert not np.allclose(p_deg2, 0.0)

    return {
        "ex815b_norm_M2": round(float(np.linalg.norm(M_nil @ M_nil, ord="fro")), 4),
        "ex815b_norm_M3": round(float(np.linalg.norm(M_nil @ M_nil @ M_nil, ord="fro")), 12),
        "ex838_block_matrix": A_blk.tolist(),
        "cayley_hamilton_norm": round(float(np.linalg.norm(q_A, ord="fro")), 14),
    }
# [end]


# [region: operator-sqrt-jordan-and-trace-8cd]
def nilpotent_sqrt_jordan_and_trace_demo() -> dict[str, object]:
    """Verify Theorem 8.39 / Ex 8C.2 exact sqrt(I + T), Ex 8C.5 Jordan basis, and Ex 8.53 / 8D.7 traces."""
    # Exact binomial Taylor coefficients for sqrt(1 + x) up to x^4: 1 + 1/2 x - 1/8 x^2 + 1/16 x^3 - 5/128 x^4
    c = [Fraction(1, 1), Fraction(1, 2), Fraction(-1, 8), Fraction(1, 16), Fraction(-5, 128)]
    # Ex 8C.2: T(x1,x2,x3,x4,x5) = (2 x2, 3 x3, -x4, 4 x5, 0) on F^5 => T^5 = 0
    T5 = np.zeros((5, 5), dtype=object)
    for r in range(5):
        for col in range(5):
            T5[r, col] = Fraction(0, 1)
    T5[0, 1] = Fraction(2, 1)
    T5[1, 2] = Fraction(3, 1)
    T5[2, 3] = Fraction(-1, 1)
    T5[3, 4] = Fraction(4, 1)

    I5 = np.eye(5, dtype=object)
    for r in range(5):
        for col in range(5):
            I5[r, col] = Fraction(1 if r == col else 0, 1)

    R = I5.copy()
    Tk = I5.copy()
    for k in range(1, 5):
        Tk = Tk @ T5
        R = R + c[k] * Tk
    assert np.array_equal(Tk @ T5, np.zeros_like(T5))  # T^5 == 0
    assert np.array_equal(R @ R, I5 + T5)

    # Ex 8C.5: T(w, z) = (-w - z, 9w + 5z) => M(T) = [[-1, -1], [9, 5]], double eig lam = 2
    # Take v2 = (0, 1) (or (1, 0)): with v2 = (1, 0), (T - 2I)(1, 0) = (-3, 9), so Jordan basis v1 = (-3, 9), v2 = (1, 0)
    M_8c5 = np.array([[-1.0, -1.0], [9.0, 5.0]])
    J_basis = np.column_stack([[-3.0, 9.0], [1.0, 0.0]])
    J_8c5 = np.linalg.inv(J_basis) @ M_8c5 @ J_basis
    assert np.allclose(J_8c5, np.array([[2.0, 1.0], [0.0, 2.0]]), atol=1e-12)

    # Example 8.53 & Exercise 8D.7 trace checks
    M_853 = np.array([[3.0, -1.0, -2.0], [3.0, 2.0, -3.0], [1.0, 2.0, 0.0]])
    eigs_853 = np.linalg.eigvals(M_853)
    assert abs(float(np.trace(M_853)) - 5.0) < 1e-12
    assert abs(complex(np.sum(eigs_853)) - 5.0) < 1e-12

    M_8d7 = np.array([[51.0, -12.0, -21.0], [60.0, -40.0, -28.0], [57.0, -68.0, 1.0]])
    lam3_8d7 = float(np.trace(M_8d7)) - (-48.0 + 24.0)
    assert abs(lam3_8d7 - 36.0) < 1e-12
    assert np.allclose(sorted(np.linalg.eigvals(M_8d7).real), [-48.0, 24.0, 36.0], atol=1e-10)

    return {
        "ex8c2_row0_sqrt": [str(x) for x in R[0]],
        "ex8c5_jordan": J_8c5.tolist(),
        "ex853_trace": 5,
        "ex8d7_third_eig": int(round(lam3_8d7)),
    }
# [end]


GEIG_DATA = generalized_eigenspace_and_block_demo()
JORDAN_TRACE_DATA = nilpotent_sqrt_jordan_and_trace_demo()

if __name__ == "__main__":
    print("GEIG_DATA:", GEIG_DATA)
    print("JORDAN_TRACE_DATA:", JORDAN_TRACE_DATA)
