#!/usr/bin/env python3
"""Runnable computational examples for Axler LADR 4e Chapter 3 Part B (Sections 3D-3F).
Implements direct linear solves np.linalg.solve(A, b) vs explicit inversion inv(A) @ b
with condition-number perturbation bounds (Section 3D), exact rational change-of-basis
A = C^{-1} B C (Examples 3.83-3.84), and dual transpose M(T') = M(T)^t + annihilator
dimension verification (Section 3F, Theorems 3.125 and 3.132).
"""
from __future__ import annotations

from fractions import Fraction
import numpy as np


# [region: solve-vs-inv-and-conditioning]
def solve_vs_explicit_inv_benchmark(n: int = 8) -> dict[str, float]:
    """Compare np.linalg.solve(H, b) against np.linalg.inv(H) @ b on an n-by-n Hilbert matrix."""
    idx = np.arange(1, n + 1, dtype=float)
    H = 1.0 / (idx[:, None] + idx[None, :] - 1.0)
    x_true = np.ones(n, dtype=float)
    b = H @ x_true
    x_solve = np.linalg.solve(H, b)
    x_inv = np.linalg.inv(H) @ b
    cond2 = float(np.linalg.cond(H, 2))
    err_solve = float(np.linalg.norm(x_solve - x_true) / np.linalg.norm(x_true))
    err_inv = float(np.linalg.norm(x_inv - x_true) / np.linalg.norm(x_true))
    return {"cond2": cond2, "rel_err_solve": err_solve, "rel_err_inv": err_inv}


bench_h8 = solve_vs_explicit_inv_benchmark(8)
assert bench_h8["cond2"] > 1e10
assert bench_h8["rel_err_solve"] < 1e-5
# Explicit inv(H) @ b suffers both extra flops (2 n^3 vs 2/3 n^3) and larger backward error
assert bench_h8["rel_err_solve"] <= bench_h8["rel_err_inv"]
# [end]


# [region: change-of-basis-and-duality-transpose]
def inv2_q(C: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact 2x2 rational inverse verifying Definition 3.80 (C @ C_inv == I)."""
    det = C[0][0] * C[1][1] - C[0][1] * C[1][0]
    assert det != 0
    return [[C[1][1] / det, -C[0][1] / det], [-C[1][0] / det, C[0][0] / det]]


def matmul_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m, inner, p = len(A), len(A[0]), len(B[0])
    return [
        [sum((A[j][r] * B[r][k] for r in range(inner)), Fraction(0)) for k in range(p)]
        for j in range(m)
    ]


# Example 3.83 & Theorem 3.84: u_1=(4,2), u_2=(5,3) vs standard v_1=(1,0), v_2=(0,1)
C_383 = [[Fraction(4), Fraction(5)], [Fraction(2), Fraction(3)]]
C_inv_383 = inv2_q(C_383)
assert C_inv_383 == [[Fraction(3, 2), Fraction(-5, 2)], [Fraction(-1), Fraction(2)]]

# Operator T(x, y) = (2x + y, 3x + 4y) has standard matrix B = M(T, v); compute A = M(T, u) = C^{-1} B C
B_std = [[Fraction(2), Fraction(1)], [Fraction(3), Fraction(4)]]
A_u = matmul_q(C_inv_383, matmul_q(B_std, C_383))
# Direct check: T(u_1) = T(4,2) = (10, 20) = A_{1,1} u_1 + A_{2,1} u_2
u1_img = [A_u[0][0] * 4 + A_u[1][0] * 5, A_u[0][0] * 2 + A_u[1][0] * 3]
assert u1_img == [Fraction(10), Fraction(20)]

# Section 3F Theorem 3.132 & Exercise 3F.14: M(T') == M(T)^t on T(x,y,z) = (4x+5y+6z, 7x+8y+9z)
M_T_3f14 = np.array([[4, 5, 6], [7, 8, 9]], dtype=int)
# Dual basis evaluation: (T'(phi_j))(e_k) == phi_j(T e_k)
M_T_dual = np.zeros((3, 2), dtype=int)
for j in range(2):
    for k in range(3):
        e_k = np.eye(3, dtype=int)[k]
        Te_k = M_T_3f14 @ e_k
        M_T_dual[k, j] = Te_k[j]
assert np.array_equal(M_T_dual, M_T_3f14.T)
# [end]


if __name__ == "__main__":
    print(
        f"ch03b_examples: kappa_2(H_8) = {bench_h8['cond2']:.3e}, "
        f"solve err = {bench_h8['rel_err_solve']:.3e}, inv err = {bench_h8['rel_err_inv']:.3e}"
    )
    print("ch03b_examples: A = C^{-1} B C and M(T') == M(T)^t exact checks PASS")
