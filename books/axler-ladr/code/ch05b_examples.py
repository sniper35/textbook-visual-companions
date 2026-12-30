#!/usr/bin/env python3
"""Runnable computational examples for Axler LADR 4e Chapter 5 Part B (Sections 5C-5E).
Verifies Example 5.43's complex upper-triangular basis, Example 5.59's exact T^100 via
diagonalization, Exercise 5D.21's closed-form Fibonacci / golden-ratio formula, Exercise
5D.15(d)'s root-free gcd(p, p') = 1 diagonalizability test, Gershgorin disks (5.67), and
an exact count of all 674,609 commuting 2x2 integer matrix pairs in [-5, 5] (Book p. 175).
"""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np


# [region: upper-tri-diag-power-and-fibonacci]
# Example 5.43: 4x4 real matrix not upper-triangularizable over R, upper-triangularized over C
A_543 = np.array(
    [[0, -1, 0, 0], [1, 0, 0, 0], [2, 0, 3, 0], [0, 0, 1, 3]], dtype=np.complex128
)
C_543 = np.column_stack(
    [
        [4 - 3j, -3 - 4j, -3 + 1j, 1],
        [4 + 3j, -3 + 4j, -3 - 1j, 1],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ]
).astype(np.complex128)
U_543 = np.linalg.solve(C_543, A_543 @ C_543)
assert np.allclose(
    U_543,
    np.array([[1j, 0, 0, 0], [0, -1j, 0, 0], [0, 0, 3, 1], [0, 0, 0, 3]]),
)


# Example 5.59: exact T^100(0, 0, 1) via eigenbasis (1,0,0), (1,3,0), (1,6,6)
def mat_mul_int(X: list[list[int]], Y: list[list[int]]) -> list[list[int]]:
    n = len(X)
    return [[sum(X[i][k] * Y[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def mat_pow_int(A: list[list[int]], exp: int) -> list[list[int]]:
    n = len(A)
    res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = A
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul_int(res, base)
        base = mat_mul_int(base, base)
        e >>= 1
    return res


M_559 = [[2, 1, 0], [0, 5, 3], [0, 0, 8]]
M_559_100 = mat_pow_int(M_559, 100)
col3_100 = [M_559_100[0][2], M_559_100[1][2], M_559_100[2][2]]
diag_formula_559 = [
    (2**100 - 2 * (5**100) + 8**100) // 6,
    8**100 - 5**100,
    8**100,
]
assert col3_100 == diag_formula_559

# Exercise 5D.21: Fibonacci diagonalization T(x, y) = (y, x + y) and closest-integer golden ratio
phi = (1.0 + math.sqrt(5.0)) / 2.0
psi = (1.0 - math.sqrt(5.0)) / 2.0
fib = [0, 1]
for _ in range(2, 36):
    fib.append(fib[-2] + fib[-1])
for n_idx, fn in enumerate(fib):
    assert round((phi**n_idx - psi**n_idx) / math.sqrt(5.0)) == fn
    assert round((phi**n_idx) / math.sqrt(5.0)) == fn
# [end]


# [region: gershgorin-gcd-and-commuting-2x2-count]
def poly_trim_q(p: list[Fraction]) -> list[Fraction]:
    q = list(p)
    while len(q) > 1 and q[-1] == 0:
        q.pop()
    return q


def poly_mod_q(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    r = poly_trim_q(a)
    b = poly_trim_q(b)
    db = len(b) - 1
    assert b[-1] != 0
    while len(r) - 1 >= db and not (len(r) == 1 and r[0] == 0):
        lead = r[-1] / b[-1]
        shift = len(r) - 1 - db
        for k in range(db + 1):
            r[shift + k] -= lead * b[k]
        r = poly_trim_q(r)
    return r


def poly_gcd_monic_q(p: list[int | Fraction], q: list[int | Fraction]) -> list[Fraction]:
    """Exact monic gcd(p, q) over Q via Euclidean algorithm (Exercise 5D.15d)."""
    a = poly_trim_q([Fraction(x) for x in p])
    b = poly_trim_q([Fraction(x) for x in q])
    while not (len(b) == 1 and b[0] == 0):
        a, b = b, poly_mod_q(a, b)
    lead = a[-1]
    return [c / lead for c in a]


def is_squarefree_over_c(minpoly_asc: list[int | Fraction]) -> bool:
    """Test diagonalizability over C without rootfinding via gcd(p, p') == 1 (Ex 5D.15d)."""
    p = [Fraction(x) for x in minpoly_asc]
    dp = [k * p[k] for k in range(1, len(p))]
    return poly_gcd_monic_q(p, dp) == [Fraction(1)]


# Ex 5.60: 3 - 6z + z^5 is diagonalizable over C (gcd = 1); Ex 5.61: (z-6)^2(z-7) is NOT (gcd = z - 6)
assert is_squarefree_over_c([3, -6, 0, 0, 0, 1]) is True
p_561 = [-252, 120, -19, 1]  # (z - 6)^2 (z - 7) = z^3 - 19z^2 + 120z - 252
assert poly_gcd_monic_q(p_561, [120, -38, 3]) == [Fraction(-6), Fraction(1)]


def count_commuting_2x2_pairs(bound: int = 5) -> tuple[int, int]:
    """Exact count of ordered pairs (A, B) of 2x2 integer matrices in [-bound, bound]
    such that AB = BA (re-measuring Book p. 175's 674,609 / 214,358,881 for bound = 5).
    """
    side = 2 * bound + 1
    total_single = side**4
    total_pairs = total_single**2
    commuting = 0
    rng_vals = range(-bound, bound + 1)
    for a in rng_vals:
        for d in rng_vals:
            ad = a - d
            for b in rng_vals:
                for c in rng_vals:
                    if ad == 0 and b == 0 and c == 0:
                        commuting += total_single
                        continue
                    g = math.gcd(abs(ad), math.gcd(abs(b), abs(c)))
                    u, v, t = ad // g, b // g, c // g
                    # (x - w, y, z) = k * (u, v, t) with |y| <= bound, |z| <= bound, |x - w| <= 2*bound
                    k_max = 2 * bound
                    if u != 0:
                        k_max = min(k_max, (2 * bound) // abs(u))
                    if v != 0:
                        k_max = min(k_max, bound // abs(v))
                    if t != 0:
                        k_max = min(k_max, bound // abs(t))
                    for k in range(-k_max, k_max + 1):
                        commuting += side - abs(k * u)
    return commuting, total_pairs


comm_5, total_5 = count_commuting_2x2_pairs(5)
assert (comm_5, total_5) == (674_609, 214_358_881)
# [end]


if __name__ == "__main__":
    print(f"Book p. 175 commuting 2x2 pairs in [-5, 5]: {comm_5:,} / {total_5:,} ({comm_5 / total_5 * 100:.4f}%)")
    print(f"Ex 5.59 T^100(0,0,1)_1 digits: {len(str(col3_100[0]))} digits; F_30 = {fib[30]}")
