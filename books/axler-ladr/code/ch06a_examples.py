#!/usr/bin/env python3
"""Executable Chapter 6 Part A examples for Axler LADR 4e (Sections 6A-6B & Exercises 6A-6B)."""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np


# [region: gram-schmidt-and-classical-vs-modified-stability]
def exact_poly_inner_product(p: list[Fraction], q: list[Fraction], a: int, b: int) -> Fraction:
    """Exact rational integral int_a^b p(x) q(x) dx for polynomials in monomial basis 1, x, x^2, ..."""
    prod = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, pi in enumerate(p):
        for j, qj in enumerate(q):
            prod[i + j] += pi * qj
    total = Fraction(0)
    fa, fb = Fraction(a), Fraction(b)
    for deg, coeff in enumerate(prod):
        total += coeff * (fb ** (deg + 1) - fa ** (deg + 1)) / (deg + 1)
    return total


def exact_unnormalized_gram_schmidt_poly(n_deg: int, a: int, b: int) -> list[tuple[list[Fraction], Fraction]]:
    """Exact rational unnormalized Gram-Schmidt f_k and ||f_k||^2 on 1, x, ..., x^n over [a, b]."""
    fs: list[list[Fraction]] = []
    norm_sqs: list[Fraction] = []
    for k in range(n_deg + 1):
        vk = [Fraction(1 if i == k else 0) for i in range(n_deg + 1)]
        fk = list(vk)
        for j, fj in enumerate(fs):
            c = exact_poly_inner_product(vk, fj, a, b) / norm_sqs[j]
            for i in range(n_deg + 1):
                fk[i] -= c * fj[i]
        nsq = exact_poly_inner_product(fk, fk, a, b)
        fs.append(fk)
        norm_sqs.append(nsq)
    return list(zip(fs, norm_sqs))


def cgs_vs_mgs_orthogonality_loss(eps: float = 1e-8) -> tuple[float, float]:
    """Compare classical Gram-Schmidt (6.32) vs modified Gram-Schmidt on nearly collinear vectors in R^3."""
    V = np.array([[1.0, 1.0, 1.0], [eps, 0.0, 0.0], [0.0, eps, 0.0]], dtype=float)
    # Classical Gram-Schmidt (subtracts projections against original v_k)
    Q_cgs = np.zeros_like(V)
    for k in range(3):
        vk = V[:, k].copy()
        fk = vk.copy()
        for j in range(k):
            fk -= np.dot(vk, Q_cgs[:, j]) * Q_cgs[:, j]
        Q_cgs[:, k] = fk / np.linalg.norm(fk)
    # Modified Gram-Schmidt (updates working residual fk sequentially)
    Q_mgs = np.zeros_like(V)
    for k in range(3):
        fk = V[:, k].copy()
        for j in range(k):
            fk -= np.dot(fk, Q_mgs[:, j]) * Q_mgs[:, j]
        Q_mgs[:, k] = fk / np.linalg.norm(fk)
    err_cgs = float(np.max(np.abs(Q_cgs.T @ Q_cgs - np.eye(3))))
    err_mgs = float(np.max(np.abs(Q_mgs.T @ Q_mgs - np.eye(3))))
    return err_cgs, err_mgs
# [end]


# [region: riesz-polynomial-representers-and-schur]
def simpson(y: np.ndarray, x: np.ndarray) -> float:
    """Fourth-order composite Simpson rule on odd-length uniform grid."""
    h = float(x[1] - x[0])
    return float((h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2])))


def riesz_cos_pi_on_minus1_1() -> tuple[np.ndarray, np.ndarray, float, float]:
    """Verify Axler Example 6.44 Riesz representers q_2 in P_2(R) and q_5 in P_5(R) for phi(p) = int_{-1}^1 p(t)cos(pi t)dt."""
    t = np.linspace(-1.0, 1.0, 2001)
    pi = math.pi
    q2 = (15.0 / (2.0 * pi**2)) * (1.0 - 3.0 * t**2)
    q5 = (105.0 / (8.0 * pi**4)) * (
        (27.0 - 2.0 * pi**2) + (24.0 * pi**2 - 270.0) * t**2 + (315.0 - 30.0 * pi**2) * t**4
    )
    max_err_p2 = max(abs(simpson(t**k * (np.cos(pi * t) - q2), t)) for k in range(3))
    max_err_p5 = max(abs(simpson(t**k * (np.cos(pi * t) - q5), t)) for k in range(6))
    return q2, q5, float(max_err_p2), float(max_err_p5)


def riesz_exercises_6b11_6b12() -> dict[str, object]:
    """Exact Riesz representers in P_2(R) on [0, 1] for Ex 6B.11 (p(1/2)) and Ex 6B.12 (int_0^1 p(x)cos(pi x)dx)."""
    q11 = [Fraction(-3, 2), Fraction(15, 1), Fraction(-15, 1)]
    for k in range(3):
        pk = [Fraction(1 if i == k else 0) for i in range(3)]
        lhs = Fraction(1, 2) ** k
        rhs = exact_poly_inner_product(pk, q11, 0, 1)
        assert lhs == rhs, f"Mismatch at deg {k}: {lhs} != {rhs}"

    x = np.linspace(0.0, 1.0, 2001)
    q12_vals = (12.0 / (math.pi**2)) * (1.0 - 2.0 * x)
    max_err_12 = max(abs(simpson(x**k * (np.cos(math.pi * x) - q12_vals), x)) for k in range(3))
    assert max_err_12 < 1e-13
    return {"q11_coeffs": [str(c) for c in q11], "max_err_12": float(max_err_12)}
# [end]


# Exact checks run on import / main
gs_leg = exact_unnormalized_gram_schmidt_poly(2, -1, 1)
assert gs_leg[0] == ([Fraction(1), Fraction(0), Fraction(0)], Fraction(2))
assert gs_leg[1] == ([Fraction(0), Fraction(1), Fraction(0)], Fraction(2, 3))
assert gs_leg[2] == ([Fraction(-1, 3), Fraction(0), Fraction(1)], Fraction(8, 45))

gs_01 = exact_unnormalized_gram_schmidt_poly(2, 0, 1)
assert gs_01[0] == ([Fraction(1), Fraction(0), Fraction(0)], Fraction(1))
assert gs_01[1] == ([Fraction(-1, 2), Fraction(1), Fraction(0)], Fraction(1, 12))
assert gs_01[2] == ([Fraction(1, 6), Fraction(-1), Fraction(1)], Fraction(1, 180))

CGS_ERR, MGS_ERR = cgs_vs_mgs_orthogonality_loss(1e-8)
_, _, RIESZ_P2_ERR, RIESZ_P5_ERR = riesz_cos_pi_on_minus1_1()
RIESZ_EX = riesz_exercises_6b11_6b12()

if __name__ == "__main__":
    print(f"CGS loss={CGS_ERR:.3e} vs MGS loss={MGS_ERR:.3e}")
    print(f"Riesz Example 6.44 errors: P2={RIESZ_P2_ERR:.3e}, P5={RIESZ_P5_ERR:.3e}")
    print("Ex 6B.11 & 6B.12:", RIESZ_EX)
