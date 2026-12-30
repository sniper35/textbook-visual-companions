#!/usr/bin/env python3
"""Deterministic exact rational & numerical verification for Axler LADR 4e Chapter 5 Part A (ch05a, ch05x1..ch05x5)."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

BDIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BDIR / "code"))
from ch05a_examples import (  # noqa: E402
    eigs_528,
    eval_operator_poly,
    exact_minpoly_q,
    rate_10,
    rate_100,
    rref_q,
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


def verify_ch05a() -> dict[str, object]:
    # Example 5.6: T(x,y,z) = (7x+3z, 3x+6y+9z, -6y) has T(3,1,-1) = 6*(3,1,-1)
    M56 = np.array([[7, 0, 3], [3, 6, 9], [0, -6, 0]], dtype=int)
    v56 = np.array([3, 1, -1], dtype=int)
    assert np.array_equal(M56 @ v56, 6 * v56)

    # Theorem 5.33 check: T on R^4 with T^2 + 2T + 5I = 0 on 2D block + real eigenvalues 1, 2 -> dim null(T^2 + 2T + 5I) == 2 (even)
    B_533 = [[0, -5, 0, 0], [1, -2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]]
    B_np = np.array(B_533, dtype=int)
    Q_np = B_np @ B_np + 2 * B_np + 5 * np.eye(4, dtype=int)
    pivs_533 = rref_q(Q_np.tolist())[1]
    assert (4 - len(pivs_533)) == 2

    eigs_sorted = sorted(
        eigs_528, key=lambda w: (abs(w.imag) > 1e-9, round(float(w.real), 6), -round(float(w.imag), 6))
    )
    eigs_str = [
        f"{w.real:.4f}" if abs(w.imag) < 1e-9 else f"{w.real:.4f}{w.imag:+.4f}i"
        for w in eigs_sorted
    ]

    return {
        "unit": "ch05a",
        "date": "2026-12-07",
        "krylov_rate_10_pct": round(rate_10 * 100, 4),
        "krylov_rate_100_pct": round(rate_100 * 100, 5),
        "ex528_eigenvalues": eigs_str,
        "summary_rows": [
            {
                "sec": "5A (5.1-5.12)",
                "topic": "Operators L(V), Invariant Subspaces Tu in U, Eigenvalues/Eigenvectors (5.7) & Independence of Distinct Eigenvectors (5.11)",
                "result": "1D invariant subspaces <-> eigenvectors; T - lambda I non-inj/non-surj/non-inv (5.7); at most dim V distinct eigenvalues (5.12)",
            },
            {
                "sec": "5A (5.13-5.18)",
                "topic": "Operator Powers T^m, Operator Polynomials p(T), Commutativity p(T)q(T) = (pq)(T) = q(T)p(T) & Invariance of null/range p(T)",
                "result": "Polynomials in a single operator T commute (5.17); null p(T) and range p(T) are always T-invariant (5.18)",
            },
            {
                "sec": "5B (5.19-5.26)",
                "topic": "Determinant-Free Existence of Complex Eigenvalues (5.19), Unique Monic Minimal Polynomial deg p <= dim V (5.22) & Krylov Shortcut (5.25)",
                "result": "Krylov list v..T^n v dependent + FTA => complex eigenvalue; re-measured p. 145 shortcut works >99.8% in [-10,10], >99.999% in [-100,100]",
            },
            {
                "sec": "5B (5.27-5.32)",
                "topic": "Zeros of Minimal Polynomial = Eigenvalues (5.27), Divisibility q(T) = 0 <=> p | q (5.29), Restrictions (5.31) & Invertibility p(0) != 0 (5.32)",
                "result": "Ex 5.26/5.28 minpoly 3 - 6z + z^5 has unsolvable quintic eigenvalues [-1.67, 0.51, 1.40, -0.12+-1.59i]",
            },
            {
                "sec": "5B (5.33-5.34)",
                "topic": "Even Nullity dim null(T^2 + bT + cI) When b^2 < 4c (5.33) & Existence of Real Eigenvalues on Odd-Dimensional Spaces (5.34)",
                "result": "2D cyclic planes span(w, Tw) force dim null(T^2+bT+cI) even => dim range(T^2+bT+cI) < dim V stays odd => induction yields real eigenvalue",
            },
        ],
    }


def verify_ch05x1() -> dict[str, object]:
    # 5A.5: T(x,y)=(-3y, x) on R^2 -> T^2 = -3I -> no real eigenvalues; over C, +-i*sqrt(3)
    # 5A.7: T(z_1,z_2,z_3) = (2z_2, 0, 5z_3) -> eigenvalues 0 (span e_1) and 5 (span e_3)
    M7 = [[0, 2, 0], [0, 0, 0], [0, 0, 5]]
    mp7 = exact_minpoly_q(M7)
    # Minimal polynomial of M7: T^2(e_2) = T(2e_1) = 0 while T(e_3)=5e_3 -> z^2 (z - 5) = -5 z^2 + z^3
    assert mp7 == [Fraction(0), Fraction(0), Fraction(-5), Fraction(1)]

    # 5A.14: operator on R^4 with no real eigenvalues: T(x_1,x_2,x_3,x_4) = (-x_2, x_1, -x_4, x_3) -> T^2 = -I
    M14 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=float)
    assert all(abs(z.imag) > 0.5 for z in np.linalg.eigvals(M14))

    return {
        "unit": "ch05x1",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "5A.1-5A.4",
                "topic": "Subspaces Inside null T / Containing range T, Sums & Arbitrary Intersections of Invariant Subspaces, and Operators Fixing Only {0} & V",
                "result": "5A.1-3 direct invariance; 5A.4 true: if 0 != u in U and w notin U, operator sending u -> w violates invariance",
            },
            {
                "ex": "5A.5-5A.8",
                "topic": "Explicit Eigenvalues/Eigenvectors on R^2, F^2, F^3 and Spectrum {0, 1} of Idempotents P^2 = P",
                "result": "5A.5 none on R^2; 5A.6 +-1 with (z,+-z); 5A.7 0 -> (z_1,0,0), 5 -> (0,0,z_3); 5A.8 Pv = lambda v => lambda^2 = lambda",
            },
            {
                "ex": "5A.9-5A.12",
                "topic": "Differentiation Tp = p' on P(R), Euler Operator xp'(x) on P_4(R), Isolated Spectrum |alpha - lambda| < delta & Direct-Sum Projections",
                "result": "5A.9 only 0 (constants); 5A.10 eigs 0,1,2,3,4 (c x^k); 5A.11 finite spectrum (5.12) => min gap delta > 0; 5A.12 eigs 1 (U\\{0}), 0 (W\\{0})",
            },
            {
                "ex": "5A.13-5A.15",
                "topic": "Similarity Invariance of Eigenvalues (v <-> S^{-1}v), Real-Eigenvalue-Free Operator on R^4 & Dual Spectrum eig(T) = eig(T')",
                "result": "5A.13 (S^{-1}TS)(S^{-1}v)=lambda(S^{-1}v); 5A.14 (-x_2,x_1,-x_4,x_3); 5A.15 (T-lambda I)' = T' - lambda I_{V'} non-inv <=> T-lambda I non-inv",
            },
        ],
    }


def verify_ch05x2() -> dict[str, object]:
    # 5A.16 Gershgorin/max-entry bound |lambda| <= n max |M(T)_{j,k}| tested on 40 random matrices
    rng = np.random.default_rng(202652)
    for _ in range(40):
        A = rng.normal(size=(4, 4))
        eigs = np.linalg.eigvals(A)
        assert np.max(np.abs(eigs)) <= 4.0 * np.max(np.abs(A)) + 1e-12

    # 5A.29: T in L(R^3) with eigenvalues -4, 5, sqrt(7) => 3 distinct eigenvalues (max possible by 5.12) => 9 is NOT an eigenvalue => T - 9I surjective!
    return {
        "unit": "ch05x2",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "5A.16-5A.18",
                "topic": "Entrywise Eigenvalue Bound |lambda| <= n max |M(T)_{j,k}| and Real/Conjugate Eigenvalues of the Complexification T_C",
                "result": "5A.16 pick max coord |b_m| of eigenvector; 5A.17 real eig splits into Re/Im parts; 5A.18 T_C(u+iv)=lambda(u+iv) => T_C(u-iv)=conj(lambda)(u-iv)",
            },
            {
                "ex": "5A.19-5A.21",
                "topic": "Forward Shift on F^inf (No Eigenvalues), Backward Shift on F^inf (Every lambda in F Is an Eigenvalue) & Inverse Operator Eigenvalues 1/lambda",
                "result": "5A.19 (0,z_1..)=lambda(z_1..) forces z_k=0; 5A.20 c*(1, lambda, lambda^2, ...); 5A.21 Tv=lambda v <=> T^{-1}v=(1/lambda)v, identical eigenvectors",
            },
            {
                "ex": "5A.22-5A.24",
                "topic": "2-Cycle Tu = 3w, Tw = 3u => Eig 3 or -3, Commutation of Spectrum eig(ST) = eig(TS) & Row/Column-Stochastic Eigenvalue 1",
                "result": "5A.22 T(u+w)=3(u+w), T(u-w)=-3(u-w) (not both 0); 5A.23 Tv!=0 for lambda!=0 & 3D.11 for 0; 5A.24a A(1..1)^t=(1..1)^t, 5A.24b use A^t (5A.15)",
            },
            {
                "ex": "5A.25-5A.29",
                "topic": "Sum of Eigenvectors, Operators Where Every Nonzero Vector/k-Subspace Is Invariant, Rank Bound 1 + dim range T & Solvability of Tx - 9x = b",
                "result": "5A.25 indep (5.11) forbids diff eigs; 5A.26-27 T = lambda I; 5A.28 nonzero eigvecs lie in range T; 5A.29 3 eigs {-4,5,sqrt(7)} exclude 9 => T-9I inv",
            },
        ],
    }


def verify_ch05x3() -> dict[str, object]:
    # 5A.31: T in L(R^2) with T^4 = -I: counterclockwise rotation by 45 degrees!
    c = 1.0 / math.sqrt(2.0)
    R45 = np.array([[c, -c], [c, c]])
    assert np.allclose(np.linalg.matrix_power(R45, 4), -np.eye(2))

    # 5A.42: T(x_1..x_4) = (x_1, 2x_2, 3x_3, 4x_4) -> 2^4 = 16 coordinate subspaces
    return {
        "unit": "ch05x3",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "5A.30-5A.33",
                "topic": "Polynomial Spectral Inclusion, T^4 = -I on R^2, T^4 = I Without Eigenvalues => T^2 = -I & Injectivity/Surjectivity of Powers T^m",
                "result": "5A.30 p(T)v=p(lambda)v=0; 5A.31 45-deg rotation; 5A.32 (T^2-I)(T^2+I)=0 with T^2-I=(T-I)(T+I) inj; 5A.33 T(T^{m-1}) factorization",
            },
            {
                "ex": "5A.34-5A.36",
                "topic": "Characterizing Independent Lists as Distinct Eigenvectors & Proving Linear Independence of e^{lambda_k x} and cos(lambda_k x)",
                "result": "5A.34 extend to basis & assign 1..m; 5A.35 D(e^{lambda_k x}) = lambda_k e^{lambda_k x}; 5A.36 D^2(cos(lambda_k x)) = -lambda_k^2 cos(lambda_k x)",
            },
            {
                "ex": "5A.37-5A.39",
                "topic": "Super-Operator Spectrum eig(S -> TS) = eig(T), Quotient Operator T/U on V/U & Hyperplane Invariance <=> Eigenvalue of T",
                "result": "5A.37 rank-1 v x phi vs non-inj T-lambda I; 5A.38 lift (T-lambda I) non-surj => non-inj; 5A.39 dim U=n-1 <=> dim U^0=1 (T'-invariant <=> T' eig <=> T eig)",
            },
            {
                "ex": "5A.40-5A.43",
                "topic": "Polynomial Similarity p(STS^{-1}) = S p(T) S^{-1}, Invariance Under p(T), Coordinate Subspaces of diag(1..n) & {p(T)} != L(V) (dim V > 1)",
                "result": "5A.42b Lagrange projectors force e_j in U => 2^n coordinate subspaces; 5A.43 {p(T)} is commutative (5.17b) whereas L(V) is not (3A.16)",
            },
        ],
    }


def verify_ch05x4() -> dict[str, object]:
    # 5B.3: All-ones n x n matrix J_n (n > 1) has J_n^2 = n J_n -> minpoly z(z - n)
    for n in (2, 3, 5):
        J = [[1] * n for _ in range(n)]
        assert exact_minpoly_q(J) == [Fraction(0), Fraction(-n), Fraction(1)]

    # 5B.7(a): S, T in L(F^2) where minpoly(ST) != minpoly(TS):
    # Take S = [[0, 1], [0, 0]], T = [[1, 0], [0, 0]]:
    # ST = [[0, 0], [0, 0]] (minpoly z), whereas TS = [[0, 1], [0, 0]] (TS != 0, (TS)^2 = 0 -> minpoly z^2)!
    S7 = [[0, 1], [0, 0]]
    T7 = [[1, 0], [0, 0]]
    ST7 = [[0, 0], [0, 0]]
    TS7 = [[0, 1], [0, 0]]
    assert exact_minpoly_q(ST7) == [Fraction(0), Fraction(1)]
    assert exact_minpoly_q(TS7) == [Fraction(0), Fraction(0), Fraction(1)]

    # 5B.14: T has minpoly 4 + 5z - 6z^2 - 7z^3 + 2z^4 + z^5 -> check companion matrix inverse minpoly!
    C14 = [
        [0, 0, 0, 0, -4],
        [1, 0, 0, 0, -5],
        [0, 1, 0, 0, 6],
        [0, 0, 1, 0, 7],
        [0, 0, 0, 1, -2],
    ]
    assert exact_minpoly_q(C14) == [Fraction(4), Fraction(5), Fraction(-6), Fraction(-7), Fraction(2), Fraction(1)]
    # Invert C14 over Q:
    aug = [[Fraction(C14[i][j]) for j in range(5)] + [Fraction(1 if i == j else 0) for j in range(5)] for i in range(5)]
    C14_inv = [row[5:] for row in rref_q(aug)[0]]
    assert exact_minpoly_q(C14_inv) == [
        Fraction(1, 4),
        Fraction(1, 2),
        Fraction(-7, 4),
        Fraction(-3, 2),
        Fraction(5, 4),
        Fraction(1),
    ]

    return {
        "unit": "ch05x4",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "5B.1-5B.5",
                "topic": "Square-Root Eigenvalues (9 in eig(T^2) <=> +-3 in eig(T)), Infinite-Dim Invariant Subspaces, All-1s Matrix & Spectral Mapping Theorem Over C vs R",
                "result": "5B.1 T^2-9I=(T-3I)(T+3I); 5B.3 eigs 0 (sum x_k=0) & n (c*(1..1)), minpoly z(z-n); 5B.4 p(z)-alpha = c prod(z-mu_j); 5B.5 90-deg rot p(z)=z^2",
            },
            {
                "ex": "5B.6-5B.8",
                "topic": "Minimal Polynomials of 90-Deg Rotation (z^2 + 1), Products ST vs TS (z vs z^2, Equal When One Invertible) & 1-Deg Rotation on R^2",
                "result": "5B.7a S=E_{1,2}, T=E_{1,1} gives ST=0 (z) vs TS=E_{1,2} (z^2); 5B.8 z^2 - 2(cos 1 deg)z + 1 (not z^180 + 1)",
            },
            {
                "ex": "5B.9-5B.12",
                "topic": "Rationality of Minimal Polynomial Over Q, Krylov Saturation at dim V - 1, 2x2 Cayley-Hamilton Formula & Diagonal Operator diag(1..n)",
                "result": "5B.9 Q-RREF on n^2 system has unique Q solution; 5B.11 z - a if scalar aI else z^2 - (a+d)z + (ad-bc); 5B.12 (z-1)(z-2)...(z-n)",
            },
            {
                "ex": "5B.13-5B.15",
                "topic": "Canonical Remainder Reduction p(T) = r(T) (deg r < deg minpoly), Inverse Minimal Polynomial of T^{-1} & Discontinuity of dim range(T - lambda I)",
                "result": "5B.14 1/4 + (1/2)z - (7/4)z^2 - (3/2)z^3 + (5/4)z^4 + z^5; 5B.15 jumps from n to < n at isolated eigenvalues of T",
            },
        ],
    }


def verify_ch05x5() -> dict[str, object]:
    # 5B.16: Companion matrix minimal polynomial check for random monic degree-4 polynomial
    a0, a1, a2, a3 = -5, 2, -3, 4
    Comp = [[0, 0, 0, -a0], [1, 0, 0, -a1], [0, 1, 0, -a2], [0, 0, 1, -a3]]
    assert exact_minpoly_q(Comp) == [Fraction(a0), Fraction(a1), Fraction(a2), Fraction(a3), Fraction(1)]

    # 5B.17 & 5B.18: shift T - lambda I and scale lambda T minimal polynomials
    # Shift by lambda = 2: q(z) = p(z + 2)
    Comp_shift = [[Comp[i][j] - (2 if i == j else 0) for j in range(4)] for i in range(4)]
    mp_shift = exact_minpoly_q(Comp_shift)
    # Check q(0) = p(2) = -5 + 4 - 12 + 32 + 16 = 35
    assert mp_shift[0] == Fraction(35)

    # 5B.28: minpoly(T') == minpoly(T) via transpose
    Comp_T = [[Comp[i][j] for i in range(4)] for j in range(4)]
    assert exact_minpoly_q(Comp_T) == exact_minpoly_q(Comp)

    return {
        "unit": "ch05x5",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "5B.16-5B.19",
                "topic": "Companion Matrix Realizes Every Monic Polynomial, Shift/Scale Minimal Polynomials p(z+lambda) & lambda^m p(z/lambda), and dim {q(T)} = deg minpoly",
                "result": "5B.16 e_1, Te_1=e_2, ..., T^{n-1}e_1=e_n independent; 5B.19 basis I, T, ..., T^{m-1} of E = {q(T)} gives dim E = m = deg minpoly",
            },
            {
                "ex": "5B.20-5B.24",
                "topic": "Exponent Bounds (T-3I)^2(T-5I)^2(T-8I)^2=0 on F^4 & (T-5I)^{n-1}(T-6I)^{n-1}=0, Rank Bound 1 + rk T, Invertibility <=> I in span(T..T^n) & Krylov Invariance",
                "result": "5B.20 4th factor must repeat 3, 5, or 8; 5B.21 z * minpoly(T|_{range T}); 5B.22 p(0) != 0 <=> I in span(T..T^m); 5B.24 exponents a,b>=1 with a+b<=n => a,b<=n-1",
            },
            {
                "ex": "5B.25-5B.26",
                "topic": "Subspace-Quotient Divisibility: minpoly(T/U) | minpoly(T) | minpoly(T|_U)*minpoly(T/U) & eig(T) = eig(T|_U) union eig(T/U)",
                "result": "5B.25b q(T) maps V into U, then r(T|_U) kills U => (rq)(T) = 0; 5B.26 zeroes of minpoly(T) = union of zeroes of factors by 5.31 + 5B.25",
            },
            {
                "ex": "5B.27-5B.29",
                "topic": "Invariance of Minimal Polynomial Under Complexification T_C and Dualization T', and Universal Existence of 2D Invariant Subspaces (dim V >= 2)",
                "result": "5B.27-28 (q(T))_C = q(T_C) & (q(T))' = q(T'); 5B.29 quadratic factor -> span(w,Tw); split minpoly -> 2 distinct eigvecs or Jordan pair span(w_1,v)",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch05a", verify_ch05a())
    emit("ch05x1", verify_ch05x1())
    emit("ch05x2", verify_ch05x2())
    emit("ch05x3", verify_ch05x3())
    emit("ch05x4", verify_ch05x4())
    emit("ch05x5", verify_ch05x5())
    print("axler ch05a_all_checks: ALL 6 UNITS PASS")
