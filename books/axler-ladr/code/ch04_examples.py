#!/usr/bin/env python3
"""Runnable computational examples for Axler LADR 4e Chapter 4 (Polynomials).
Implements Horner evaluation, Axler's linear-algebra polynomial division algorithm
(Theorem 4.9 via the degree-graded basis 4.10 in P_n(F)), companion-matrix zeros
re-measuring the Book p. 126 quintic x^5 - 5x^4 - 6x^3 + 17x^2 + 4x - 7, and
Wilkinson root-conditioning sensitivity.
"""
from __future__ import annotations

from fractions import Fraction
import numpy as np
from numpy.polynomial import Polynomial


# [region: horner-and-linear-algebra-division]
def horner_eval(coeffs_asc: list[complex | float | Fraction], z: complex | float | Fraction):
    """Evaluate p(z) = a_0 + a_1 z + ... + a_m z^m in m fused multiply-adds."""
    acc = coeffs_asc[-1]
    for a in reversed(coeffs_asc[:-1]):
        acc = acc * z + a
    return acc


def poly_divmod_409_q(
    p_asc: list[int | Fraction], s_asc: list[int | Fraction]
) -> tuple[list[Fraction], list[Fraction]]:
    """Polynomial division p = s q + r (deg r < deg s) solving Axler's basis 4.10 system."""
    p = [Fraction(c) for c in p_asc]
    s = [Fraction(c) for c in s_asc]
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    while len(s) > 1 and s[-1] == 0:
        s.pop()
    assert not (len(s) == 1 and s[0] == 0), "Divisor s must be nonzero"
    n, m = len(p) - 1, len(s) - 1
    if n < m or (len(p) == 1 and p[0] == 0):
        return [Fraction(0)], p
    # Basis 4.10 of P_n(F): 1, z, ..., z^{m-1}, s, z s, ..., z^{n-m} s (upper-triangular in deg)
    q = [Fraction(0)] * (n - m + 1)
    rem = p[:]
    for k in range(n - m, -1, -1):
        q[k] = rem[m + k] / s[m]
        for j in range(m + 1):
            rem[k + j] -= q[k] * s[j]
    r = rem[:m] if m > 0 else [Fraction(0)]
    while len(r) > 1 and r[-1] == 0:
        r.pop()
    return q, r


# Exact check of p = s q + r and Horner evaluation at z = 3
p_ex = [Fraction(-7), Fraction(4), Fraction(17), Fraction(-6), Fraction(-5), Fraction(1)]
s_ex = [Fraction(2), Fraction(-3), Fraction(1)]  # z^2 - 3z + 2
q_ex, r_ex = poly_divmod_409_q(p_ex, s_ex)
assert horner_eval(p_ex, Fraction(3)) == horner_eval(s_ex, Fraction(3)) * horner_eval(
    q_ex, Fraction(3)
) + horner_eval(r_ex, Fraction(3))
# [end]


# [region: quintic-roots-and-wilkinson-sensitivity]
# Book p. 126 quintic: p(x) = -7 + 4x + 17x^2 - 6x^3 - 5x^4 + x^5
quintic_p126 = Polynomial([-7.0, 4.0, 17.0, -6.0, -5.0, 1.0])
zeros_p126 = np.sort(quintic_p126.roots().real)
expected_p126 = np.array([-1.87, -0.74, 0.62, 1.47, 5.51])
assert np.allclose(np.round(zeros_p126, 2), expected_p126)

# Degree-12 Wilkinson-style polynomial prod_{k=1}^{12} (x - k): tiny perturbation on x^{11}
w12 = Polynomial.fromroots(np.arange(1.0, 13.0))
w12_pert_coeffs = w12.coef.copy()
w12_pert_coeffs[11] += 1e-7
max_root_shift = float(np.max(np.abs(np.sort(Polynomial(w12_pert_coeffs).roots()) - np.arange(1.0, 13.0))))
assert max_root_shift > 1e-2  # > 10^5 amplification of a 1e-7 coefficient change
# [end]


if __name__ == "__main__":
    print("Book p. 126 quintic zeros:", np.round(zeros_p126, 6).tolist())
    print(f"Degree-12 root shift from 1e-7 coeff perturbation: {max_root_shift:.4f}")
