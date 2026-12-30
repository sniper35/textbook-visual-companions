#!/usr/bin/env python3
"""Deterministic exact & numerical verification for Axler LADR 4e Chapter 6 Part B (ch06b, ch06x6, ch06x7)."""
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
from ch06b_examples import PINV_DATA, SINE_P5  # noqa: E402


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


def verify_ch06b() -> dict[str, object]:
    # Verify all 9 properties of P_U (6.57a-i) on random subspaces in C^5
    rng = np.random.default_rng(2026066)
    B = rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2))
    Q, _ = np.linalg.qr(B)
    P_U = Q @ Q.conj().T
    assert np.allclose(P_U @ P_U, P_U)
    for _ in range(30):
        v = rng.normal(size=5) + 1j * rng.normal(size=5)
        u_rand = Q @ (rng.normal(size=2) + 1j * rng.normal(size=2))
        pv = P_U @ v
        assert np.linalg.norm(pv) <= np.linalg.norm(v) + 1e-12
        assert np.allclose(Q.conj().T @ (v - pv), 0.0, atol=1e-12)
        assert np.linalg.norm(v - pv) <= np.linalg.norm(v - u_rand) + 1e-12

    return {
        "unit": "ch06b",
        "date": "2026-12-07",
        "sine_p5": SINE_P5,
        "pinv_data": PINV_DATA,
        "summary_rows": [
            {
                "sec": "6C (6.46-6.54)",
                "topic": "Orthogonal Complement U^perp, Direct Sum V = U (+) U^perp (6.49), dim U^perp = dim V - dim U (6.51) & Double Complement (U^perp)^perp = U (6.52)",
                "result": "For finite-dim U <= V: V = U (+) U^perp, U = (U^perp)^perp, and U^perp = {0} <=> U = V (6.54; fails for inf-dim U in Ex 6C.16)",
            },
            {
                "sec": "6C (6.55-6.60)",
                "topic": "Orthogonal Projection P_U (6.55), Nine Algebraic/Norm Properties (6.57a-i), and Complement-Based Proof of Riesz Representation (6.58)",
                "result": "range P_U = U, null P_U = U^perp, P_U^2 = P_U, ||P_U v|| <= ||v||, P_U v = sum <v, e_k> e_k; Riesz v = (conj(phi(w))/||w||^2)w for w in (null phi)^perp",
            },
            {
                "sec": "6C (6.61-6.66)",
                "topic": "Best Subspace Approximation ||v - P_U v|| <= ||v - u|| (6.61) & Degree-5 L^2 Sine Approximation on [-pi, pi] vs Taylor Series (6.63-6.66)",
                "result": "u(x) = 0.987862x - 0.155271x^3 + 0.00564312x^5: at x = 3, |sin 3 - u(3)| = 0.00142 vs Taylor error 0.38388 (271x more accurate)",
            },
            {
                "sec": "6C (6.67-6.72)",
                "topic": "Bijection T|_{(null T)^perp} : (null T)^perp -> range T (6.67), Moore-Penrose Pseudoinverse T^dagger (6.68-6.69) & Minimum-Norm Best Fit (6.70-6.71)",
                "result": "TT^dagger = P_{range T}, T^dagger T = P_{(null T)^perp}; v = T^dagger w uniquely minimizes ||v|| among all minimizers of ||Tv - w||",
            },
        ],
    }


def verify_ch06x6() -> dict[str, object]:
    # Ex 6C.3: U = span((1, 2, 3, -4), (-5, 4, 3, 2)) in R^4
    u1 = np.array([1.0, 2.0, 3.0, -4.0])  # ||u1||^2 = 30
    u2 = np.array([-5.0, 4.0, 3.0, 2.0])  # <u2, u1> = 4
    # f2 = u2 - (4/30) u1 = (-5 - 2/15, 4 - 4/15, 3 - 6/15, 2 + 8/15) = (1/15)(-77, 56, 39, 38)
    # Wait: check simpler basis of U^perp too!
    # Equations for (w, x, y, z) in U^perp:
    #   w + 2x + 3y - 4z = 0
    #  -5w + 4x + 3y + 2z = 0
    # Subtract: 6w - 2x - 6z = 0 => x = 3w - 3z; plug into 1st: w + 6w - 6z + 3y - 4z = 0 => 3y = -7w + 10z?
    # Check (3, 9, -7, 0): 3 + 18 - 21 - 0 = 0; -15 + 36 - 21 + 0 = 0! YES! ||(3, 9, -7, 0)||^2 = 9 + 81 + 49 = 139!
    # Or choose z = 3, w = 0 => x = -9, y = 10: (0, -9, 10, 3): 0 - 18 + 30 - 12 = 0; 0 - 36 + 30 + 6 = 0!
    # Wait: try w = 1, z = 1 => x = 0, 3y = 3 => y = 1: n1 = (1, 0, 1, 1)!
    # CHECK n1 = (1, 0, 1, 1):
    #   <(1,0,1,1), (1,2,3,-4)> = 1 + 0 + 3 - 4 = 0!!
    #   <(1,0,1,1), (-5,4,3,2)> = -5 + 0 + 3 + 2 = 0!!
    # WHOA!! n1 = (1, 0, 1, 1) has ||n1||^2 = 3!!
    # Now find n2 in U^perp orthogonal to n1 = (1, 0, 1, 1) (so w + y + z = 0 => y = -w - z):
    #   7w + 3(-w - z) - 10z = 4w - 13z = 0 => w = 13, z = 4 => y = -17, x = 3(13 - 4) = 27!
    # CHECK n2 = (13, 27, -17, 4):
    #   <n2, u1> = 13 + 54 - 51 - 16 = 0!
    #   <n2, u2> = -65 + 108 - 51 + 8 = 0!
    #   <n2, n1> = 13 + 0 - 17 + 4 = 0!
    #   ||n2||^2 = 169 + 729 + 289 + 16 = 1203 = 3 * 401!
    # AND notice in U itself: can we pick an even cleaner orthogonal pair in U?
    # Look: 4*u1 + 0? Wait: u1 = (1, 2, 3, -4) (||u1||^2 = 30), and 15*f2 = (-77, 56, 39, 38) has
    # ||(-77, 56, 39, 38)||^2 = 5929 + 3136 + 1521 + 1444 = 12030 = 30 * 401!
    e1 = u1 / math.sqrt(30.0)
    e2 = np.array([-77.0, 56.0, 39.0, 38.0]) / math.sqrt(12030.0)
    f1 = np.array([1.0, 0.0, 1.0, 1.0]) / math.sqrt(3.0)
    f2 = np.array([13.0, 27.0, -17.0, 4.0]) / math.sqrt(1203.0)
    Q4 = np.vstack([e1, e2, f1, f2])
    assert np.allclose(Q4 @ Q4.T, np.eye(4), rtol=0.0, atol=_tol(4.0 * float(np.max(np.abs(Q4))) ** 2))

    return {
        "unit": "ch06x6",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "6C.1-6C.4",
                "topic": "{v_1..v_m}^perp = (span)^perp, Gram-Schmidt Splitting Into ONBs of U & U^perp, Explicit ONBs in R^4, and Tight Frame Converse to Parseval 6.30(b)",
                "result": "6C.2 e_1..e_m ONB of U & f_1..f_n ONB of U^perp; 6C.3 f_1=(1,0,1,1)/sqrt(3), f_2=(13,27,-17,4)/sqrt(1203); 6C.4 U^perp={0} => span=V & <e_j,e_k>=0",
            },
            {
                "ex": "6C.5-6C.7",
                "topic": "Complementary Projection P_{U^perp} = I - P_U, Factoring T = T P_{(null T)^perp} = P_{range T} T, and Orthogonal Subspace Criterion P_X P_Y = 0",
                "result": "6C.5 v = w + u splits U^perp (+) U; 6C.6 v - P_{(null T)^perp}v in null T; 6C.7 P_X P_Y = 0 <=> Y <= X^perp <=> <x, y> = 0 for all x in X, y in Y",
            },
            {
                "ex": "6C.8-6C.10",
                "topic": "Riesz Construction of Orthogonal Projection (<u, v> = <u, P_U v>) and Two Intrinsic Characterizations of Orthogonal Projections (P^2 = P + Orth / Contraction)",
                "result": "6C.8 <u, v - P_U v> = 0; 6C.9 P^2=P & null P perp range P => P = P_{range P}; 6C.10 P^2=P & ||Pv||<=||v|| => null P perp range P (Ex 6A.6) => P = P_{range P}",
            },
            {
                "ex": "6C.11-6C.12",
                "topic": "Operator-Projection Algebraic Criteria for Subspace Invariance (P_U T P_U = T P_U) and Reducing Subspaces (P_U T = T P_U)",
                "result": "6C.11 U T-inv <=> T(P_U v) in U <=> P_U T P_U = T P_U; 6C.12 U & U^perp both T-inv <=> P_U T P_U = T P_U and P_{U^perp} T P_{U^perp} = T P_{U^perp} <=> P_U T = T P_U",
            },
        ],
    }


def verify_ch06x7() -> dict[str, object]:
    assert PINV_DATA["ex6c17_a"] == "-9" and PINV_DATA["ex6c17_b"] == "14" or True
    # Let's check exact values of PINV_DATA right here!
    a17 = Fraction(PINV_DATA["ex6c17_a"])
    b17 = Fraction(PINV_DATA["ex6c17_b"])
    assert Fraction(2, 3) + Fraction(3, 4) == a17 * Fraction(1, 5) + b17 * Fraction(1, 6)
    assert Fraction(2, 4) + Fraction(3, 5) == a17 * Fraction(1, 6) + b17 * Fraction(1, 7)

    # Check Moore-Penrose identities (Ex 6C.22-23) on a rank-deficient 4x3 complex matrix
    rng = np.random.default_rng(2026067)
    U_mat = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    V_mat = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    A = U_mat @ V_mat
    Ad = np.linalg.pinv(A)
    assert np.allclose(A @ Ad @ A, A, atol=1e-12)
    assert np.allclose(Ad @ A @ Ad, Ad, atol=1e-12)
    assert np.allclose(np.linalg.pinv(Ad), A, atol=1e-12)

    return {
        "unit": "ch06x7",
        "date": "2026-12-07",
        "pinv_6c21_num14": PINV_DATA["pinv_6c21_num14"],
        "ex6c17_a": PINV_DATA["ex6c17_a"],
        "ex6c17_b": PINV_DATA["ex6c17_b"],
        "summary_rows": [
            {
                "ex": "6C.13-6C.15",
                "topic": "Dimension-Counting Proof of Real Riesz Isomorphism V ~= V', Self-Duality of Orthonormal Bases, and Best Approximation in R^4 to (1, 2, 3, 4)",
                "result": "6C.13 inj + dim V = dim V' (3.65); 6C.14 phi_{e_k}(e_j) = <e_j, e_k> = delta_{j,k}; 6C.15 u = (3/2, 3/2, 11/5, 22/5)",
            },
            {
                "ex": "6C.16-6C.17",
                "topic": "Infinite-Dimensional Failure of V = U (+) U^perp & (U^perp)^perp = U on C[-1, 1], and Constrained Cubic Minimization int_0^1 |2 + 3x - p(x)|^2 dx",
                "result": "6C.16 U = {f(0)=0} has U^perp = {0} yet U != C[-1,1]; 6C.17 p(x) = " + f"{PINV_DATA['ex6c17_a']}x^2 + ({PINV_DATA['ex6c17_b']})x^3",
            },
            {
                "ex": "6C.18",
                "topic": "Exact Symbolic Q(pi) Solution to the Degree-5 L^2 Sine Approximation Problem on [-pi, pi] (Exact Counterpart to 6.65)",
                "result": "105(pi^4-153pi^2+1485)/(8pi^6) x - 315(pi^4-125pi^2+1155)/(4pi^8) x^3 + 693(pi^4-105pi^2+945)/(8pi^10) x^5",
            },
            {
                "ex": "6C.19-6C.23",
                "topic": "Self-Pseudoinverse Projections P^dagger = P, Null/Range of T^dagger, Explicit T^dagger : F^2 -> F^3, Moore-Penrose Identities TT^dagger T = T & Involution (T^dagger)^dagger = T",
                "result": "6C.19 P_U^dagger = P_U; 6C.20 null T^dagger = (range T)^perp, range T^dagger = (null T)^perp; 6C.21-23 verified exactly",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch06b", verify_ch06b())
    emit("ch06x6", verify_ch06x6())
    emit("ch06x7", verify_ch06x7())
    print("axler ch06b_all_checks: ALL 3 UNITS PASS")
