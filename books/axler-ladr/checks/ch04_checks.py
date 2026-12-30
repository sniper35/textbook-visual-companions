#!/usr/bin/env python3
"""Deterministic exact rational & numerical verification for Axler LADR 4e Chapter 4 (ch04)."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import Polynomial

BDIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BDIR / "code"))
from ch03a_examples import rref_q  # noqa: E402
from ch04_examples import (  # noqa: E402
    horner_eval,
    max_root_shift,
    poly_divmod_409_q,
    zeros_p126,
)


def main() -> None:
    # 1. Verify Complex properties 4.4 & Exercises 4.1-4.2 on 40 random complex pairs
    rng = np.random.default_rng(202604)
    for _ in range(40):
        w = complex(float(rng.normal()), float(rng.normal()))
        z = complex(float(rng.normal()), float(rng.normal()))
        assert abs((z + z.conjugate()) - 2 * z.real) < 1e-13
        assert abs((z - z.conjugate()) - 2j * z.imag) < 1e-13
        assert abs(z * z.conjugate() - abs(z) ** 2) < 1e-13
        assert abs(w + z) <= abs(w) + abs(z) + 1e-13
        assert abs(abs(w) - abs(z)) <= abs(w - z) + 1e-13

    # 2. Verify Exercise 4.7 Lagrange interpolation uniqueness via Vandermonde matrix rank
    nodes = [Fraction(-2), Fraction(0), Fraction(1), Fraction(4)]
    V_mat = [[node**k for k in range(4)] for node in nodes]
    assert len(rref_q(V_mat)[1]) == 4

    # 3. Verify Exercise 4.14 Bezout identity r p + s q = 1 for coprime polynomials
    # p(z) = z^2 + 1 (deg 2, roots +-i), q(z) = z^2 - z - 2 (deg 2, roots 2, -1)
    # T : P_1 x P_1 -> P_3 given by T(r_0 + r_1 z, s_0 + s_1 z) = r p + s q
    # Columns in basis 1, z, z^2, z^3 of P_3:
    # p = [1, 0, 1, 0], z*p = [0, 1, 0, 1], q = [-2, -1, 1, 0], z*q = [0, -2, -1, 1]
    T_bez = [
        [Fraction(1), Fraction(0), Fraction(-2), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(-1), Fraction(-2)],
        [Fraction(1), Fraction(0), Fraction(1), Fraction(-1)],
        [Fraction(0), Fraction(1), Fraction(0), Fraction(1)],
    ]
    aug = [T_bez[i] + [Fraction(1 if i == 0 else 0)] for i in range(4)]
    rref_bez, pivs = rref_q(aug)
    assert pivs[:4] == [0, 1, 2, 3]
    r0, r1, s0, s1 = [rref_bez[i][4] for i in range(4)]
    for test_z in (-3, 0, 2, 5):
        z_f = Fraction(test_z)
        lhs = (r0 + r1 * z_f) * (z_f**2 + 1) + (s0 + s1 * z_f) * (z_f**2 - z_f - 2)
        assert lhs == 1

    payload = {
        "unit": "ch04",
        "date": "2026-12-07",
        "quintic_p126_zeros": [round(float(x), 6) for x in zeros_p126],
        "wilkinson12_shift": round(max_root_shift, 6),
        "bezout_coeffs_r_s": [str(r0), str(r1), str(s0), str(s1)],
        "summary_rows": [
            {
                "sec": "4.1-4.4",
                "topic": "Complex Real/Imaginary Parts, Conjugate conj(z), Modulus |z| = sqrt(z conj(z)) & Triangle Inequality",
                "result": "z + conj(z) = 2 Re z, z conj(z) = |z|^2, conj(wz) = conj(w)conj(z), |w + z| <= |w| + |z| & ||w|-|z|| <= |w - z| (Ex 4.2)",
            },
            {
                "sec": "4.5-4.8",
                "topic": "Zeros of Polynomials, Linear Factor Lemma p(lambda) = 0 <=> p(z) = (z - lambda)q(z) & Degree Bound <= m Zeros",
                "result": "Degree m >= 1 => at most m zeros in F (4.8); forces uniqueness of polynomial coefficients & deg 0 = -inf",
            },
            {
                "sec": "4.9-4.11",
                "topic": "Linear-Algebra Proof of the Division Algorithm p = sq + r (deg r < deg s) via Degree-Staircase Basis of P_n(F)",
                "result": "1, z, ..., z^{m-1}, s, zs, ..., z^{n-m}s has distinct degrees 0..n (length n+1 = dim P_n(F)) => unique q, r",
            },
            {
                "sec": "4.12-4.13",
                "topic": "Fundamental Theorem of Algebra Over C & Unique Complete Linear Factorization p(z) = c(z - lambda_1)...(z - lambda_m)",
                "result": "Analytic minimum of |p(z)| + De Moivre k-th root perturbation (4.12); p. 126 quintic zeros [-1.87, -0.74, 0.62, 1.47, 5.51]",
            },
            {
                "sec": "4.14-4.16",
                "topic": "Conjugate Root Pairs Over R (p(lambda)=0 => p(conj(lambda))=0) & Unique Real Linear-Quadratic Factorization",
                "result": "p(x) = c prod (x - lambda_j) prod (x^2 + b_k x + c_k) with b_k^2 < 4c_k (4.16); odd degree => real zero (Ex 4.9)",
            },
        ],
    }
    (BDIR / "data" / "ch04-results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (BDIR / "assets" / "ch04-data.js").write_text(
        "window.CH04 = " + json.dumps(payload, ensure_ascii=False, indent=2) + ";\n",
        encoding="utf-8",
    )
    (BDIR / "data" / "ch04-checks-2026-12-07.txt").write_text(
        "Axler LADR 4e · ch04 deterministic check log (2026-12-07)\nStatus: PASS\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print("ch04_checks: PASS")


if __name__ == "__main__":
    main()
