#!/usr/bin/env python3
"""Deterministic exact & numerical verification for Axler LADR 4e Chapter 6 Part A (ch06a, ch06x1..ch06x5)."""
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
sys.path.insert(0, str(BDIR / "code"))
from ch06a_examples import (  # noqa: E402
    CGS_ERR,
    MGS_ERR,
    RIESZ_EX,
    RIESZ_P2_ERR,
    RIESZ_P5_ERR,
    exact_poly_inner_product,
    exact_unnormalized_gram_schmidt_poly,
)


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


def verify_ch06a() -> dict[str, object]:
    # Verify Cauchy-Schwarz (6.14), Triangle Inequality (6.17), Parallelogram Equality (6.21) on 100 random complex vectors
    rng = np.random.default_rng(2026061)
    for _ in range(100):
        u = rng.normal(size=6) + 1j * rng.normal(size=6)
        v = rng.normal(size=6) + 1j * rng.normal(size=6)
        ip = np.vdot(v, u)  # Axler <u, v> = sum u_k conj(v_k) = np.vdot(v, u)
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        assert abs(ip) <= nu * nv + 1e-12
        assert np.linalg.norm(u + v) <= nu + nv + 1e-12
        lhs = np.linalg.norm(u + v) ** 2 + np.linalg.norm(u - v) ** 2
        rhs = 2.0 * (nu**2 + nv**2)
        assert abs(lhs - rhs) < 1e-10

    # Verify Example 6.29 & 6.31 Hadamard orthonormal basis of F^4
    E4 = 0.5 * np.array(
        [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [-1, 1, -1, 1]], dtype=float
    )  # rows are e_1..e_4
    assert np.allclose(E4 @ E4.T, np.eye(4))
    vec = np.array([1.0, 2.0, 4.0, 7.0])
    coeffs = E4 @ vec
    assert np.allclose(coeffs, np.array([7.0, -4.0, 1.0, 2.0]))
    assert np.allclose(coeffs @ E4, vec)

    assert RIESZ_P2_ERR < 1e-11 and RIESZ_P5_ERR < 1e-11
    assert CGS_ERR > 0.5 and MGS_ERR < 1e-7

    return {
        "unit": "ch06a",
        "date": "2026-12-07",
        "cgs_loss": CGS_ERR,
        "mgs_loss": MGS_ERR,
        "riesz_p2_err": RIESZ_P2_ERR,
        "riesz_p5_err": RIESZ_P5_ERR,
        "summary_rows": [
            {
                "sec": "6A (6.1-6.12)",
                "topic": "Inner Products <u, v> (First-Slot Linear, Conjugate-Symmetric), Induced Norm ||v|| = sqrt(<v,v>), Orthogonality & Pythagorean Theorem (6.12)",
                "result": "<u, lambda v> = conj(lambda)<u, v> (6.6e); ||lambda v|| = |lambda| ||v|| (6.9b); <u, v> = 0 => ||u + v||^2 = ||u||^2 + ||v||^2 (6.12)",
            },
            {
                "sec": "6A (6.13-6.21)",
                "topic": "Orthogonal Decomposition u = (<u,v>/||v||^2)v + w (6.13), Cauchy-Schwarz |<u,v>| <= ||u|| ||v|| (6.14), Triangle Inequality (6.17) & Parallelogram Equality (6.21)",
                "result": "CS equality <=> linearly dependent; triangle equality <=> <u,v> = ||u|| ||v|| (nonneg multiple); ||u+v||^2 + ||u-v||^2 = 2(||u||^2 + ||v||^2)",
            },
            {
                "sec": "6B (6.22-6.31)",
                "topic": "Orthonormal Lists, Norm Identity ||sum a_k e_k||^2 = sum |a_k|^2 (6.24), Linear Independence (6.25), Bessel's Inequality (6.26) & Parseval Expansion (6.30)",
                "result": "On orthonormal basis e_1..e_n: v = sum <v, e_k> e_k, ||v||^2 = sum |<v, e_k>|^2, <u, v> = sum <u, e_k> conj(<v, e_k>) (Ex 6.31: 7,-4,1,2)",
            },
            {
                "sec": "6B (6.32-6.38)",
                "topic": "Gram-Schmidt Procedure (6.32), Legendre Basis of P_2(R) (6.34), Orthonormal Basis Existence/Extension (6.35-6.36) & Schur's Theorem (6.37-6.38)",
                "result": "Preserves prefix spans span(v_1..v_k) = span(e_1..e_k); turns 5.44/5.47 upper-triangular bases into orthonormal bases (Schur's theorem over C)",
            },
            {
                "sec": "6B (6.39-6.45)",
                "topic": "Linear Functionals V' = L(V, F) & Riesz Representation Theorem phi(u) = <u, v> With v = sum conj(phi(e_k)) e_k (6.42-6.43)",
                "result": "Ex 6.44: int_{-1}^1 p(t)cos(pi t)dt represented in P_2(R) by q(x) = 15/(2 pi^2) * (1 - 3x^2) (verified to < 10^{-11})",
            },
        ],
    }


def verify_ch06x1() -> dict[str, object]:
    # Ex 6A.8: max of a + b + c + 4x + 9y on a^2 + b^2 + c^2 + x^2 + y^2 <= 1 is sqrt(1+1+1+16+81) = sqrt(100) = 10!
    assert math.isclose(math.sqrt(1 + 1 + 1 + 16 + 81), 10.0)
    # Ex 6A.11: (1, 2) = u + v with u = c(1, 3) and <v, (1, 3)> = 0: c = <(1,2),(1,3)>/||(1,3)||^2 = 7/10!
    u11 = np.array([0.7, 2.1])
    v11 = np.array([0.3, -0.1])
    assert np.allclose(u11 + v11, np.array([1.0, 2.0])) and abs(np.dot(v11, np.array([1.0, 3.0]))) <= _tol(float(np.dot(np.abs(v11), [1.0, 3.0])))

    return {
        "unit": "ch06x1",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "6A.1-6A.4",
                "topic": "Double Inner-Product Sum ||sum v_j||^2 >= 0, Pullback <Su, Sv> Inner Product <=> S Injective, Failed Inner Products & Contraction T - sqrt(2)I Injective",
                "result": "6A.1 true (= ||v_1+...+v_m||^2 >= 0); 6A.2 def <=> null S = {0}; 6A.3a fails additivity, 6A.3b fails definiteness at (0,1,0); 6A.4 ||Tv|| <= ||v|| < sqrt(2)||v||",
            },
            {
                "ex": "6A.5-6A.7",
                "topic": "Real Rhombus Diagonals <u+v, u-v> = ||u||^2 - ||v||^2, Variational Orthogonality <u, v> = 0 <=> ||u|| <= ||u + av||, and Symmetric Norm Equality",
                "result": "6A.5 ||u||=||v|| => u+v perp u-v; 6A.6 test a = -<u,v>/||v||^2 from 6.13; 6A.7 (a^2-b^2)(||u||^2 - ||v||^2) = 0",
            },
            {
                "ex": "6A.8-6A.10",
                "topic": "Cauchy-Schwarz Bound a + b + c + 4x + 9y <= 10, Unit-Sphere Rigidity <u, v> = 1 => u = v, and Unit-Ball Inequality sqrt(1-||u||^2)sqrt(1-||v||^2) <= 1 - |<u,v>|",
                "result": "6A.8 ||(1,1,1,4,9)|| = sqrt(100) = 10; 6A.9 ||u - v||^2 = 1 + 1 - 2 = 0; 6A.10 square & apply (||u||^2 - ||v||^2)^2 >= 0 + CS",
            },
            {
                "ex": "6A.11-6A.12",
                "topic": "Explicit Orthogonal Decomposition of (1, 2) Along (1, 3) in R^2, and Cauchy-Schwarz Proof of (a+b+c+d)(1/a+1/b+1/c+1/d) >= 16",
                "result": "6A.11 u = (7/10, 21/10), v = (3/10, -1/10); 6A.12 apply CS to (sqrt(a)..sqrt(d)) & (1/sqrt(a)..1/sqrt(d)), equality <=> a = b = c = d",
            },
        ],
    }


def verify_ch06x2() -> dict[str, object]:
    # Ex 6A.21: ||u|| = 3, ||u+v|| = 4, ||u-v|| = 6 => 16 + 36 = 2(9 + ||v||^2) => 52 = 18 + 2||v||^2 => ||v|| = sqrt(17)
    v_norm_sq = (4**2 + 6**2) / 2 - 3**2
    assert v_norm_sq == 17
    # Ex 6A.23: check random vectors ||v_k|| <= 1 in C^4 have at least one sign assignment <= sqrt(m)
    rng = np.random.default_rng(2026062)
    vecs = rng.normal(size=(5, 4))
    vecs = vecs / np.maximum(1.0, np.linalg.norm(vecs, axis=1, keepdims=True))
    min_norm_sq = min(
        np.linalg.norm(sum(s * vecs[k] for k, s in enumerate(signs))) ** 2
        for mask in range(32)
        for signs in [[1 if (mask >> k) & 1 else -1 for k in range(5)]]
    )
    assert min_norm_sq <= 5.0 + 1e-12

    return {
        "unit": "ch06x2",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "6A.13-6A.16",
                "topic": "Quadratic-Arithmetic Mean Inequality, Closest Unit Vector v/||v||, Planar Cosine Law <u,v> = ||u|| ||v|| cos theta & Well-Definedness of Angles in R^n",
                "result": "6A.13 CS with (1,..,1); 6A.14 Re<v,u> <= ||v|| with eq iff u=v/||v||; 6A.15 Law of Cosines; 6A.16 CS keeps quotient in [-1, 1] for arccos",
            },
            {
                "ex": "6A.17-6A.19",
                "topic": "Weighted Sum CS (sum a_k b_k)^2 <= (sum k a_k^2)(sum b_k^2/k), Improper Integral CS (int_1^inf f)^2 <= int_1^inf x^2 f^2 & Frobenius Eigenvalue Bound",
                "result": "6A.17 (sqrt(k)a_k)*(b_k/sqrt(k)); 6A.18b equality (finite) <=> f(x) = c/x^2 (c >= 0); 6A.19 push inner product via basis => |lambda|^2 <= sum |A_{j,k}|^2",
            },
            {
                "ex": "6A.20-6A.22",
                "topic": "Reverse Triangle Inequality | ||u|| - ||v|| | <= ||u - v||, Parallelogram Solve ||v|| = sqrt(17), and Product Bound ||u+v|| ||u-v|| <= ||u||^2 + ||v||^2",
                "result": "6A.20 apply 6.17 to (u-v)+v & (v-u)+u; 6A.21 (4^2+6^2)/2 - 3^2 = 17 => sqrt(17); 6A.22 AM-GM + parallelogram 6.21",
            },
            {
                "ex": "6A.23-6A.24",
                "topic": "Probabilistic/Averaging Sign Selection ||a_1 v_1 + ... + a_m v_m|| <= sqrt(m) (a_k in {+-1}), and Proof That max{|x|, |y|} Comes From No Inner Product",
                "result": "6A.23 average over 2^m signs equals sum ||v_k||^2 <= m; 6A.24 u=(1,0), v=(0,1) give 1^2+1^2 = 2 != 2(1^2+1^2) = 4 (violates 6.21)",
            },
        ],
    }


def verify_ch06x3() -> dict[str, object]:
    # Verify real & complex polarization (6A.26-27) and midpoint identity (6A.31) numerically
    rng = np.random.default_rng(2026063)
    u = rng.normal(size=5) + 1j * rng.normal(size=5)
    v = rng.normal(size=5) + 1j * rng.normal(size=5)
    w = rng.normal(size=5) + 1j * rng.normal(size=5)
    ip_true = np.vdot(v, u)
    ip_pol = (
        np.linalg.norm(u + v) ** 2
        - np.linalg.norm(u - v) ** 2
        + 1j * np.linalg.norm(u + 1j * v) ** 2
        - 1j * np.linalg.norm(u - 1j * v) ** 2
    ) / 4.0
    assert abs(ip_true - ip_pol) < 1e-12
    lhs_31 = np.linalg.norm(w - 0.5 * (u + v)) ** 2
    rhs_31 = 0.5 * (np.linalg.norm(w - u) ** 2 + np.linalg.norm(w - v) ** 2) - 0.25 * np.linalg.norm(u - v) ** 2
    assert abs(lhs_31 - rhs_31) < 1e-12

    # Ex 6A.35: Verify T(r) = Delta((1 - ||x||^2) r) is invertible on P_2(R^2) (dim 6: 1, x, y, x^2, xy, y^2)!
    # Monomials of deg <= 2 in (x, y):
    mons = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    idx = {m: k for k, m in enumerate(mons)}
    M_T = np.zeros((6, 6), dtype=float)
    for col, (a, b) in enumerate(mons):
        # (1 - x^2 - y^2) x^a y^b = x^a y^b - x^{a+2} y^b - x^a y^{b+2}
        terms = [(1.0, a, b), (-1.0, a + 2, b), (-1.0, a, b + 2)]
        for c, i, j in terms:
            if i >= 2 and (i - 2, j) in idx:
                M_T[idx[(i - 2, j)], col] += c * i * (i - 1)
            if j >= 2 and (i, j - 2) in idx:
                M_T[idx[(i, j - 2)], col] += c * j * (j - 1)
    assert np.linalg.matrix_rank(M_T) == 6

    return {
        "unit": "ch06x3",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "6A.25-6A.28",
                "topic": "l^p Norm on R^2 Is Inner-Product iff p = 2, Real & Complex Polarization Identities, and Jordan-von Neumann Parallelogram Characterization of Inner-Product Norms",
                "result": "6A.25 2^{2/p}+2^{2/p}=4 => p=2; 6A.26-27 recover <u,v> from norms; 6A.28 prove additivity -> Q-homogeneity -> continuity -> R/C-homogeneity",
            },
            {
                "ex": "6A.29-6A.30",
                "topic": "Direct-Product Inner Product on V_1 x ... x V_m and Canonical Complexification Inner Product <u+iv, w+ix>_C on V_C",
                "result": "6A.29 componentwise sum satisfies all 5 axioms; 6A.30 <u,w>+<v,x>+i(<v,w>-<u,x>) extends <u,v> with ||u+iv||_C^2 = ||u||^2 + ||v||^2",
            },
            {
                "ex": "6A.31-6A.34",
                "topic": "Midpoint Identity, Uniqueness of Closest Point in Midpoint-Convex Sets, Derivative Product Rule & Sphere Tangents, and Apollonius's Triangle Median Identity",
                "result": "6A.31-32 ||u-u'||^2 <= 0 => unique closest point; 6A.33 ||f(t)||=c => <f'(t),f(t)>=0; 6A.34 a^2 + b^2 = (1/2)c^2 + 2d^2",
            },
            {
                "ex": "6A.35",
                "topic": "Harmonic Polynomial Extension of Arbitrary Polynomial Boundary Data on the Unit Sphere ||x|| = 1 in R^n",
                "result": "T(r) = Delta((1 - ||x||^2)r) maps P_m(R^n) -> P_m(R^n) injectively (max principle on ||x||=1) => surjective (3.65) => p = q + (1-||x||^2)r harmonic",
            },
        ],
    }


def verify_ch06x4() -> dict[str, object]:
    # Ex 6B.7: Gram-Schmidt on (1,0,0), (1,1,1), (1,1,2)
    v1, v2, v3 = np.array([1.0, 0, 0]), np.array([1.0, 1, 1]), np.array([1.0, 1, 2])
    e1 = v1 / np.linalg.norm(v1)
    f2 = v2 - np.dot(v2, e1) * e1
    e2 = f2 / np.linalg.norm(f2)
    f3 = v3 - np.dot(v3, e1) * e1 - np.dot(v3, e2) * e2
    e3 = f3 / np.linalg.norm(f3)
    assert np.allclose(e1, [1, 0, 0])
    assert np.allclose(e2, [0, 1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert np.allclose(e3, [0, -1 / math.sqrt(2), 1 / math.sqrt(2)])

    # Ex 6B.8(b): matrix of D on e_1=1, e_2=sqrt(12)(x-1/2), e_3=sqrt(180)(x^2-x+1/6)
    # D(e_1) = 0
    # D(e_2) = sqrt(12) = 2*sqrt(3) * e_1
    # D(e_3) = sqrt(180)*(2x - 1) = 2*sqrt(180)*(x - 1/2) = (2*sqrt(180)/sqrt(12)) e_2 = 2*sqrt(15) * e_2!
    assert math.isclose(2 * math.sqrt(180) / math.sqrt(12), 2 * math.sqrt(15))
    assert RIESZ_EX["q11_coeffs"] == ["-3/2", "15", "-15"]

    return {
        "unit": "ch06x4",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "6B.1-6B.5",
                "topic": "Isometric Coordinate Converse to 6.24, Classification of Orthonormal Bases of R^2, Bessel Equality <=> Span, Trigonometric Orthonormal List & Fourier Bessel Bound",
                "result": "6B.1 test e_k & e_j+e_k, e_j+i e_k; 6B.2 rotations & reflections; 6B.3 ||w||^2 = 0 <=> v in span; 6B.4-5 a_0^2/2 + sum_{k=1}^inf (a_k^2+b_k^2) <= int f^2",
            },
            {
                "ex": "6B.6-6B.7",
                "topic": "Sharp Orthonormal Perturbation Threshold ||e_k - v_k|| < 1/sqrt(n) for Basis Stability, and Upper-Triangular Orthonormal Basis for (1,0,0), (1,1,1), (1,1,2)",
                "result": "6B.6a CS gives ||sum a_k(e_k-v_k)|| < ||sum a_k e_k||; 6B.6b v_k = e_k - (1/n)sum e_j hits 1/sqrt(n); 6B.7 (1,0,0), (0,1,1)/sqrt(2), (0,-1,1)/sqrt(2)",
            },
            {
                "ex": "6B.8-6B.10",
                "topic": "Shifted Legendre Orthonormal Basis of P_2(R) on [0, 1] + Upper-Triangular Differentiation Matrix, Positivity <v_k, e_k> > 0 & Uniqueness of Gram-Schmidt",
                "result": "6B.8 1, sqrt(12)(x-1/2), sqrt(180)(x^2-x+1/6) gives M(D) = [[0, 2*sqrt(3), 0], [0, 0, 2*sqrt(15)], [0, 0, 0]]; 6B.9-10 <v_k, e_k> = ||f_k|| > 0 fixes sign",
            },
            {
                "ex": "6B.11-6B.12",
                "topic": "Explicit Riesz Representers in P_2(R) on [0, 1] for Point Evaluation p(1/2) and Cosine Moment int_0^1 p(x) cos(pi x) dx",
                "result": "6B.11 q(x) = -3/2 + 15x - 15x^2; 6B.12 q(x) = (12 / pi^2)(1 - 2x) (quadratic term vanishes by symmetry about x = 1/2)",
            },
        ],
    }


def verify_ch06x5() -> dict[str, object]:
    # Ex 6B.17: Check contraction with sole eigenvalue 1 must be I: if T = [[1, a], [0, 1]] on C^2,
    # ||T(0, 1)||^2 = |a|^2 + 1 <= 1 => a = 0!
    for a in [0.1, -0.5, 1j]:
        M = np.array([[1.0, a], [0.0, 1.0]], dtype=complex)
        assert np.linalg.norm(M @ np.array([0.0, 1.0])) > 1.0

    # Ex 6B.21: Check nilpotent/sub-unit upper-triangular matrix power decay ||T^m|| -> 0
    T21 = np.array([[0.7, 10.0, -5.0], [0.0, -0.8, 8.0], [0.0, 0.0, 0.5j]], dtype=complex)
    norms = [np.linalg.norm(np.linalg.matrix_power(T21, m), ord=2) for m in (1, 10, 40, 80)]
    assert norms[-1] < 1e-4

    return {
        "unit": "ch06x5",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "6B.13-6B.16",
                "topic": "Gram-Schmidt Dependence Test (f_k = 0), Exactly 2^m Real Flag-Preserving Orthonormal Lists, Same-Orthogonality => Proportional Inner Products & Norm Equivalence",
                "result": "6B.13 dep <=> f_k = 0; 6B.14 +-e_k at each step => 2^m; 6B.15 <u,v>_1 = c<u,v>_2 (c = ||e_1||_1^2/||e_1||_2^2); 6B.16 c = sqrt(sum ||e_k||_1^2)",
            },
            {
                "ex": "6B.17-6B.19",
                "topic": "Complex Contraction ||Tv|| <= ||v|| With Sole Eigenvalue 1 Equals I, Simultaneous <u_k, v> = 1 Vector, and Biorthogonal Basis <v_j, u_k> = delta_{j,k}",
                "result": "6B.17 Schur upper-tri M(T) has diag 1s, ||Te_k||^2 = sum_{j<k}|A_{j,k}|^2 + 1 <= 1 => A = I; 6B.18-19 apply Riesz 6.42 to dual functionals phi_k",
            },
            {
                "ex": "6B.20-6B.21",
                "topic": "Simultaneous Schur Theorem for Arbitrary Commuting Families Over C, and Power Decay ||T^m v|| <= eps ||v|| When All Eigenvalues Satisfy |lambda| < 1",
                "result": "6B.20 apply Gram-Schmidt 6.32 to simultaneous upper-tri basis of Ex 5E.9(b); 6B.21 Schur basis + upper-tri entry bound O(m^{n-1} r^m) -> 0",
            },
            {
                "ex": "6B.22-6B.23",
                "topic": "Infinite-Dimensional Failure of Riesz Representation for phi(f) = f(0) on C[-1, 1], and Metric Completeness of Finite-Dim V + Closedness of Finite-Dim Subspaces",
                "result": "6B.22 test f_m(x) = max(0, 1 - m|x|) or f(x) = x^2 g(x) => g(x)=0 for x!=0 => g=0 contradiction; 6B.23 Parseval isometry V ~= F^n",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch06a", verify_ch06a())
    emit("ch06x1", verify_ch06x1())
    emit("ch06x2", verify_ch06x2())
    emit("ch06x3", verify_ch06x3())
    emit("ch06x4", verify_ch06x4())
    emit("ch06x5", verify_ch06x5())
    print("axler ch06a_all_checks: ALL 6 UNITS PASS")
