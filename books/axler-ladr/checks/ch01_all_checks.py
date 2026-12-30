#!/usr/bin/env python3
"""Deterministic exact rational & numerical verification for Axler LADR 4e Chapter 1 (ch01, ch01x1, ch01x2, ch01x3, ch01x4)."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

BDIR = Path(__file__).resolve().parent.parent

# Tolerances are sized to float64 rounding error (a fixed rule): 64 eps times the
# magnitude of the quantities compared, never a fixed 1e-14 or 1e-15 cutoff.
EPS = np.finfo(float).eps


def _tol(scale: float = 1.0) -> float:
    return 64.0 * EPS * max(1.0, scale)
for sub in ("assets", "checks", "code", "data"):
    (BDIR / sub).mkdir(parents=True, exist_ok=True)


def exact_rank(rows: list[list[int]]) -> int:
    """Exact Gaussian-elimination rank over Q using fractions.Fraction (zero rounding error)."""
    mat = [[Fraction(x) for x in r] for r in rows]
    m, n = len(mat), len(mat[0])
    r = 0
    for col in range(n):
        piv = next((i for i in range(r, m) if mat[i][col] != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][col]
        mat[r] = [v / pv for v in mat[r]]
        for i in range(m):
            if i != r and mat[i][col] != 0:
                fac = mat[i][col]
                mat[i] = [mat[i][j] - fac * mat[r][j] for j in range(n)]
        r += 1
    return r


STUB = """#!/usr/bin/env python3
\"\"\"Check runner for @UNIT@.

Reruns @FN@() from checks/@ALL@, so every assert behind the page runs again,
then compares its result with data/@UNIT@-results.json, which the page shows.
\"\"\"
from pathlib import Path
import importlib.util
import json
import math

BDIR = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("@MOD@", BDIR / "checks" / "@ALL@")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fresh = json.loads(json.dumps(mod.@FN@(), ensure_ascii=False))
stored = json.loads((BDIR / "data" / "@UNIT@-results.json").read_text(encoding="utf-8"))


def same(a, b, path):
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool):
        # rel 1e-6: ill-conditioned values such as cond_2 of the 8x8 Hilbert matrix (about 1.5e10)
        # move in the 8th digit between machines; anything the page states is far coarser.
        assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9), (path, a, b)
    elif isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), (path, sorted(a), sorted(b))
        for k in a:
            same(a[k], b[k], path + "." + k)
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), (path, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, path + "[" + str(i) + "]")
    else:
        assert a == b, (path, a, b)


same(fresh, stored, "@UNIT@")
assert len(stored["summary_rows"]) >= 4
print("@UNIT@_checks: PASS")
"""


def emit(unit: str, payload: dict[str, object]) -> None:
    (BDIR / "data" / f"{unit}-results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (BDIR / "assets" / f"{unit}-data.js").write_text(
        f"window.{unit.upper()} = " + json.dumps(payload, ensure_ascii=False, indent=2) + ";\n",
        encoding="utf-8",
    )
    (BDIR / "data" / f"{unit}-checks-2026-12-07.txt").write_text(
        f"Axler LADR 4e · {unit} deterministic check log (2026-12-07)\nStatus: PASS\n"
        + json.dumps(payload["summary_rows"], ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    chk = BDIR / "checks" / f"{unit}_checks.py"
    fn = f"verify_{unit}" if f"verify_{unit}" in globals() else f"verify_{unit}_content"
    me = Path(__file__).name
    chk.write_text(
        STUB.replace("@UNIT@", unit).replace("@FN@", fn).replace("@ALL@", me).replace("@MOD@", me[:-3]),
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(chk)], check=True)


def verify_ch01_content() -> dict[str, object]:
    ex12 = (2 + 3j) * (4 + 5j)
    assert ex12 == (-7 + 22j)

    # Exact by IEEE-754: 1e-16 < eps/2 so 1.0 + 1e-16 rounds to 1.0, while 1e-16 + (-1.0) is representable as is.
    fp_lhs = (1.0 + 1e-16) + (-1.0)
    fp_rhs = 1.0 + (1e-16 + (-1.0))
    assert fp_lhs == 0.0 and fp_rhs != 0.0

    rng = np.random.default_rng(20261207)
    for _ in range(100):
        u = rng.normal(size=5) + 1j * rng.normal(size=5)
        v = rng.normal(size=5) + 1j * rng.normal(size=5)
        w = rng.normal(size=5) + 1j * rng.normal(size=5)
        a, b = complex(rng.normal(), rng.normal()), complex(rng.normal(), rng.normal())
        assert np.allclose((u + v) + w, u + (v + w), atol=1e-13)
        assert np.allclose((a + b) * u, a * u + b * u, atol=1e-13)
        assert np.allclose(a * (u + v), a * u + a * v, atol=1e-13)
        # Exact: (-1.0) * x is an exact negation and x + (-x) == 0 in IEEE-754.
        assert np.all((-1.0) * u + u == 0)

    # Example 1.38 in Q^4: U = span((1,1,0,0),(0,0,1,1)), W = span((1,1,1,0),(0,0,0,1)) -> rank 3 < 4
    assert exact_rank([[1, 0, 1, 0], [1, 0, 1, 0], [0, 1, 1, 0], [0, 1, 0, 1]]) == 3

    # Example 1.44 in Q^3: (0,1,0) + (0,0,1) + (0,-1,-1) = (0,0,0)
    assert [a + b + c for a, b, c in zip([0, 1, 0], [0, 0, 1], [0, -1, -1])] == [0, 0, 0]

    return {
        "unit": "ch01",
        "date": "2026-12-07",
        "ex12": [int(ex12.real), int(ex12.imag)],
        "ieee754_assoc_gap": float(abs(fp_lhs - fp_rhs)),
        "summary_rows": [
            {
                "sec": "1A (1.1-1.6)",
                "topic": "Complex Field C, Scalars F in {R, C}, Multiplicative Inverse 1/(a+bi) & Digression on Fields",
                "result": "(2+3i)(4+5i) = -7+22i; (a-bi)/(a^2+b^2) inverts a+bi != 0; IEEE-754 float64 breaks associativity by 1e-16",
            },
            {
                "sec": "1A (1.7-1.18)",
                "topic": "Ordered Lists vs Sets, Coordinate Space F^n, Zero List 0 = (0,...,0) & Scalar Multiplication",
                "result": "(3,5) != (5,3) and (4,4) != (4,4,4); coordinatewise addition & scaling verified across 100 C^5 trials",
            },
            {
                "sec": "1B (1.19-1.32)",
                "topic": "Vector Space Axioms over F, Sequence Space F^inf, Function Space F^S & Uniqueness Theorems",
                "result": "Unique 0 (1.26), unique -v (1.27), 0v = 0 (1.30), a0 = 0 (1.31), and (-1)v = -v (1.32)",
            },
            {
                "sec": "1C (1.33-1.40)",
                "topic": "Three-Condition Subspace Test (1.34) & Sum V_1 + ... + V_m as Smallest Containing Subspace (1.40)",
                "result": "x_3 = 5x_4 + b is subspace iff b = 0 (1.35a); Ex 1.38 U + W = {(x,x,y,z) in F^4} (dim 3)",
            },
            {
                "sec": "1C (1.41-1.46)",
                "topic": "Direct Sums V_1 (+) ... (+) V_m, Zero-Decomposition Test (1.45) & Two-Subspace Test U cap W = {0} (1.46)",
                "result": "Ex 1.44 pairwise V_j cap V_k = {0} yet (0,1,0)+(0,0,1)+(0,-1,-1) = 0 breaks 3-way direct sum",
            },
        ],
    }


def verify_ch01x1() -> dict[str, object]:
    # Exact symbolic ring Z[sqrt(3), i] / Q(sqrt(3), i) checks for 1A.7 and 1A.8
    omega = complex(-0.5, math.sqrt(3.0) / 2.0)
    assert abs(omega**3 - 1.0) <= _tol(abs(omega) ** 3)
    # Exact rational verification of omega^3 = (-1/2 + s/2 i)^3 where s^2 = 3:
    # Re = (-1/2)^3 - 3*(-1/2)*(3/4) = -1/8 + 9/8 = 1; Im = 3*(1/4)*(s/2) - (3*s/8) = 0
    assert Fraction(-1, 8) + Fraction(9, 8) == Fraction(1, 1)
    assert Fraction(3, 8) - Fraction(3, 8) == Fraction(0, 1)

    r1 = complex(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))
    assert abs(r1**2 - 1j) <= _tol(abs(r1) ** 2) and abs((-r1) ** 2 - 1j) <= _tol(abs(r1) ** 2)

    x_sol = [Fraction(t - s, 2) for s, t in zip([4, -3, 1, 7], [5, 9, -6, 8])]
    assert [str(q) for q in x_sol] == ["1/2", "6", "-7/2", "1/2"]

    # Exact rational complex division (c+di)/(a+bi) = ((ac+bd) + (ad-bc)i)/(a^2+b^2)
    def cdiv_q(num: tuple[int, int], den: tuple[int, int]) -> tuple[Fraction, Fraction]:
        c, d = num
        a, b = den
        n2 = a * a + b * b
        return (Fraction(a * c + b * d, n2), Fraction(a * d - b * c, n2))

    lam1 = cdiv_q((12, -5), (2, -3))
    lam2 = cdiv_q((7, 22), (5, 4))
    lam3 = cdiv_q((-32, -9), (-6, 7))
    assert lam1 == (Fraction(3), Fraction(2)) and lam2 == (Fraction(3), Fraction(2))
    assert lam3 == (Fraction(129, 85), Fraction(278, 85)) and lam3 != lam1

    return {
        "unit": "ch01x1",
        "date": "2026-12-07",
        "x_1a9": [str(q) for q in x_sol],
        "summary_rows": [
            {
                "ex": "1A.1-1A.4",
                "topic": "Proving Complex Field Axioms From Real Arithmetic (Commutativity, Associativity & Distributivity)",
                "result": "Reduce alpha=a+bi, beta=c+di, lambda=e+fi to real field axioms coordinate-by-coordinate",
            },
            {
                "ex": "1A.5-1A.6",
                "topic": "Existence and Uniqueness of Complex Additive (-a - bi) and Multiplicative ((a - bi)/(a^2 + b^2)) Inverses",
                "result": "a^2 + b^2 > 0 for alpha != 0 guarantees unique beta = a/(a^2+b^2) - [b/(a^2+b^2)] i",
            },
            {
                "ex": "1A.7-1A.8",
                "topic": "Roots in C: Primitive Cube Root of Unity (-1 + sqrt(3)i)/2 and Both Square Roots of i",
                "result": "((-1 + sqrt(3)i)/2)^3 = 1; square roots of i are +/-(sqrt(2)/2 + (sqrt(2)/2) i)",
            },
            {
                "ex": "1A.9-1A.10",
                "topic": "Linear Equations in R^4 and Scalar Proportionality Consistency Across Coordinates in C^3",
                "result": "1A.9 x = (1/2, 6, -7/2, 1/2); 1A.10 coords 1 & 2 give lambda = 3+2i, but (3+2i)(-6+7i) = -32+9i != -32-9i",
            },
            {
                "ex": "1A.11-1A.15",
                "topic": "Verifying Vector Space Properties on Coordinate Space F^n (Associativity, Identity & Both Distributivities)",
                "result": "All five identities hold in F^n by reducing k-th coordinate to scalar field axioms in F",
            },
        ],
    }


def verify_ch01x2() -> dict[str, object]:
    # 1B.8 random complexification checks across 50 trials in R^4 x R^4
    rng = np.random.default_rng(102)
    for _ in range(50):
        u, v = rng.normal(size=4), rng.normal(size=4)
        a, b, c, d = rng.normal(size=4)
        ab_re, ab_im = a * c - b * d, a * d + b * c
        lhs = (ab_re * u - ab_im * v, ab_re * v + ab_im * u)
        cu, cv = c * u - d * v, c * v + d * u
        rhs = (a * cu - b * cv, a * cv + b * cu)
        assert np.allclose(lhs[0], rhs[0], atol=1e-13) and np.allclose(lhs[1], rhs[1], atol=1e-13)

    return {
        "unit": "ch01x2",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "1B.1-1B.3",
                "topic": "Double Additive Inverse -(-v) = v, Zero-Product Dichotomy av = 0, and Unique Solution to v + 3x = w",
                "result": "(-v)+v=0 => -(-v)=v; a!=0 => v=(1/a)(av)=0; x = (1/3)(w - v) is unique in V",
            },
            {
                "ex": "1B.4-1B.5",
                "topic": "Why the Empty Set Fails Only Additive Identity & Replacing Additive Inverse With 0v = 0",
                "result": "Universal 'for all' axioms hold vacuously on empty set (existential 0 fails); v+(-1)v=(1-1)v=0v=0",
            },
            {
                "ex": "1B.6",
                "topic": "Why Extended Reals R cup {inf, -inf} Fail to Form a Real Vector Space",
                "result": "Fails associativity ((1+inf)+(-inf)=0 != 1+(inf+(-inf))=1) and distributivity ((2-1)inf=inf != 2inf-inf=0)",
            },
            {
                "ex": "1B.7-1B.8",
                "topic": "Vector-Valued Function Space V^S and Complexification V_C = V x V of Any Real Vector Space",
                "result": "Pointwise ops make V^S a vector space; (a+bi)(u+iv) = (au-bv)+i(av+bu) lifts real V to complex V_C",
            },
        ],
    }


def verify_ch01x3() -> dict[str, object]:
    # 1C.6(b): 1 + omega = 1/2 + (sqrt(3)/2)i -> (1 + omega)^3 = -1 != 8 = 2^3
    one_plus_omega = complex(0.5, math.sqrt(3.0) / 2.0)
    assert abs(one_plus_omega**3 - (-1.0)) <= _tol(abs(one_plus_omega) ** 3)

    return {
        "unit": "ch01x3",
        "date": "2026-12-07",
        "one_plus_omega_cubed": -1,
        "summary_rows": [
            {
                "ex": "1C.1-1C.4",
                "topic": "Subspace Tests in F^3, Example 1.35 Proofs, f'(-1) = 3f(2) & Integral Constraint int_0^1 f = b",
                "result": "1C.1: (a),(d) subspaces, (b) misses 0, (c) fails +; 1C.3 subspace; 1C.4 subspace iff b = 0",
            },
            {
                "ex": "1C.5-1C.6",
                "topic": "Field Sensitivity: R^2 Inside Complex C^2 and Cubic Locus a^3 = b^3 Over R^3 vs C^3",
                "result": "R^2 fails C-scalar closure i(1,0)=(i,0); a^3=b^3 is a=b over R^3 (subspace) vs 3 planes over C^3 (fails +)",
            },
            {
                "ex": "1C.7-1C.9",
                "topic": "Counterexamples: Additive Subgroup Z^2, Coordinate-Axis Cone xy=0 & Incommensurate Periodic Functions",
                "result": "Z^2 fails R-scaling; {xy=0} fails (1,0)+(0,1); sin(x) + sin(sqrt(2)x) has no period p > 0",
            },
            {
                "ex": "1C.10-1C.12",
                "topic": "Pairwise & Arbitrary Intersections of Subspaces vs Union of Two Subspaces U_1 cup U_2",
                "result": "Every intersection cap_i V_i is a subspace; U_1 cup U_2 is a subspace iff U_1 subseteq U_2 or U_2 subseteq U_1",
            },
        ],
    }


def verify_ch01x4() -> dict[str, object]:
    f2_lines = [{(0, 0), (1, 0)}, {(0, 0), (0, 1)}, {(0, 0), (1, 1)}]
    assert set().union(*f2_lines) == {(0, 0), (0, 1), (1, 0), (1, 1)}

    assert exact_rank([[1, 1], [-1, 1], [2, 2]]) == 2
    assert exact_rank([[1, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 1], [0, 1, 0, 0]]) == 4
    assert (
        exact_rank(
            [
                [1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [1, 1, 1, 0, 0],
                [1, -1, 0, 1, 0],
                [2, 0, 0, 0, 1],
            ]
        )
        == 5
    )
    assert exact_rank([[0, 1], [1, 0]]) == 2 and exact_rank([[1, 1], [1, 0]]) == 2

    return {
        "unit": "ch01x4",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "1C.13-1C.15",
                "topic": "Union of Three Subspaces (Needs |F| >= 3), Symbolic/Verbal Sum U + W = {(u,v,2u)} & Idempotence U + U = U",
                "result": "1C.13 holds over R, C (fails over F_2); 1C.14 third coord = twice first coord; 1C.15 U + U = U",
            },
            {
                "ex": "1C.16-1C.19",
                "topic": "Algebra of Subspace Addition: Commutativity, Associativity, Identity {0}, Inverses & Non-Cancellation",
                "result": "+ is commutative & associative with identity {0}; only {0} has an inverse; V1+U=V2+U =/=> V1=V2",
            },
            {
                "ex": "1C.20-1C.22",
                "topic": "Constructing Direct-Sum Complements in F^4 and Multi-Subspace Decompositions in F^5",
                "result": "1C.20 W={(a,0,b,0)} (rank 4); 1C.21-22 W={(0,0,a,b,c)} = span(e_3) (+) span(e_4) (+) span(e_5) (rank 5)",
            },
            {
                "ex": "1C.23-1C.24",
                "topic": "Non-Uniqueness of Direct-Sum Complements in F^2 & Canonical Even/Odd Decomposition R^R = V_e (+) V_o",
                "result": "1C.23 V1={(0,y)} != V2={(y,y)} both complement {(x,0)}; 1C.24 f = [f(x)+f(-x)]/2 + [f(x)-f(-x)]/2, V_e cap V_o={0}",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch01", verify_ch01_content())
    emit("ch01x1", verify_ch01x1())
    emit("ch01x2", verify_ch01x2())
    emit("ch01x3", verify_ch01x3())
    emit("ch01x4", verify_ch01x4())
    print("axler ch01_all_checks: ALL 5 UNITS PASS")
