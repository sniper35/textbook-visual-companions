#!/usr/bin/env python3
"""Executable Chapter 6 Part B examples for Axler LADR 4e (Section 6C: Orthogonal Complements, Minimization & Pseudoinverse)."""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np


# [region: exact-sine-l2-projection-663-and-ex6c18]
def exact_sine_p5_on_minus_pi_pi() -> dict[str, object]:
    """Derive & verify exact Q(pi) coefficients of P_U(sin x) in P_5(R) on [-pi, pi] (Example 6.63 & Exercise 6C.18).

    Exact symbolic solution in Q(pi):
      c_1 =  105 * (pi^4 - 153 pi^2 + 1485) / (8 pi^6)   ≈  0.9878621356
      c_3 = -315 * (pi^4 - 125 pi^2 + 1155) / (4 pi^8)   ≈ -0.1552714106
      c_5 =  693 * (pi^4 - 105 pi^2 +  945) / (8 pi^10)  ≈  0.0056431180
    """
    pi = math.pi
    c1 = 105.0 * (pi**4 - 153.0 * pi**2 + 1485.0) / (8.0 * pi**6)
    c3 = -315.0 * (pi**4 - 125.0 * pi**2 + 1155.0) / (4.0 * pi**8)
    c5 = 693.0 * (pi**4 - 105.0 * pi**2 + 945.0) / (8.0 * pi**10)

    grid = np.linspace(-pi, pi, 20001)
    h = float(grid[1] - grid[0])
    simpson = lambda y: float((h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2])))
    u_vals = c1 * grid + c3 * grid**3 + c5 * grid**5
    taylor_vals = grid - (grid**3) / 6.0 + (grid**5) / 120.0
    max_orth_err = max(abs(simpson((np.sin(grid) - u_vals) * (grid**k))) for k in range(6))
    assert max_orth_err < 1e-9

    l2_err_proj = math.sqrt(simpson((np.sin(grid) - u_vals) ** 2))
    l2_err_taylor = math.sqrt(simpson((np.sin(grid) - taylor_vals) ** 2))
    err_x3_proj = abs(math.sin(3.0) - (c1 * 3.0 + c3 * 27.0 + c5 * 243.0))
    err_x3_taylor = abs(math.sin(3.0) - (3.0 - 27.0 / 6.0 + 243.0 / 120.0))
    assert round(c1, 6) == 0.987862
    assert round(c3, 6) == -0.155271
    assert round(c5, 8) == 0.00564312

    return {
        "c1": c1,
        "c3": c3,
        "c5": c5,
        "l2_err_proj": l2_err_proj,
        "l2_err_taylor": l2_err_taylor,
        "err_x3_proj": err_x3_proj,
        "err_x3_taylor": err_x3_taylor,
        "ratio_x3": err_x3_taylor / err_x3_proj,
    }
# [end]


# [region: pseudoinverse-and-constrained-minimization]
def verify_pseudoinverses_671_and_6c21() -> dict[str, object]:
    """Verify Axler Example 6.71 (F^4 -> F^3), Exercise 6C.17, and Exercise 6C.21 (F^3 -> F^2)."""
    # Example 6.71: T(a, b, c, d) = (a + b + c, 2c + d, 0)
    A_671 = np.array([[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 2.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    A_671_dag_exact = (1.0 / 11.0) * np.array(
        [[5.0, -2.0, 0.0], [5.0, -2.0, 0.0], [1.0, 4.0, 0.0], [-2.0, 3.0, 0.0]]
    )
    assert np.allclose(np.linalg.pinv(A_671), A_671_dag_exact, atol=1e-14)
    assert np.allclose(A_671 @ A_671_dag_exact, np.diag([1.0, 1.0, 0.0]), atol=1e-14)

    # Exercise 6C.21: T(a, b, c) = (a + b + c, 2b + 3c), null T = span((1, -3, 2)) (||n||^2 = 14)
    A_21 = np.array([[1.0, 1.0, 1.0], [0.0, 2.0, 3.0]])
    pinv_21 = np.linalg.pinv(A_21)
    num14 = np.rint(14.0 * pinv_21).astype(int)
    assert np.allclose(pinv_21, num14 / 14.0, atol=1e-14)
    # Check P_{(null T)^perp} = I_3 - n n^T / 14 matches T^dagger T (6.69c):
    n_vec = np.array([[1.0], [-3.0], [2.0]])
    P_null_perp = np.eye(3) - (n_vec @ n_vec.T) / 14.0
    assert np.allclose(pinv_21 @ A_21, P_null_perp, atol=1e-14)
    assert np.allclose(A_21 @ pinv_21, np.eye(2), atol=1e-14)

    # Exercise 6C.15: U = span((1, 1, 0, 0), (1, 1, 1, 2)) in R^4, minimize ||u - (1, 2, 3, 4)||
    e1_15 = np.array([1.0, 1.0, 0.0, 0.0]) / math.sqrt(2.0)
    e2_15 = np.array([0.0, 0.0, 1.0, 2.0]) / math.sqrt(5.0)
    v_15 = np.array([1.0, 2.0, 3.0, 4.0])
    u_15 = np.dot(v_15, e1_15) * e1_15 + np.dot(v_15, e2_15) * e2_15
    assert np.allclose(u_15, np.array([1.5, 1.5, 2.2, 4.4]))

    # Exercise 6C.17: minimize int_0^1 |2 + 3x - p(x)|^2 dx over U = span(x^2, x^3)
    a17 = Fraction(1260) * (Fraction(1, 7) * Fraction(17, 12) - Fraction(1, 6) * Fraction(11, 10))
    b17 = Fraction(1260) * (-Fraction(1, 6) * Fraction(17, 12) + Fraction(1, 5) * Fraction(11, 10))
    assert Fraction(2, 3) + Fraction(3, 4) - a17 * Fraction(1, 5) - b17 * Fraction(1, 6) == 0
    assert Fraction(2, 4) + Fraction(3, 5) - a17 * Fraction(1, 6) - b17 * Fraction(1, 7) == 0

    return {
        "pinv_6c21_num14": num14.tolist(),
        "ex6c15_u": u_15.tolist(),
        "ex6c17_a": str(a17),
        "ex6c17_b": str(b17),
    }
# [end]


SINE_P5 = exact_sine_p5_on_minus_pi_pi()
PINV_DATA = verify_pseudoinverses_671_and_6c21()

if __name__ == "__main__":
    print("SINE_P5:", SINE_P5)
    print("PINV_DATA:", PINV_DATA)
