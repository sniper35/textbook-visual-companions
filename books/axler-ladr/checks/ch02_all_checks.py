#!/usr/bin/env python3
"""Deterministic exact rational & numerical verification for Axler LADR 4e Chapter 2 (ch02, ch02x1..ch02x5)."""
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
from ch02_examples import (  # noqa: E402
    exact_rank_q,
    extend_independent_to_basis_232,
    in_span_q,
    reduce_spanning_to_basis_230,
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


def verify_ch02_content() -> dict[str, object]:
    # Ex 2.3/2.5: (17,-4,2) = 6(2,1,-3) + 5(1,-2,4), whereas (17,-4,5) not in span
    assert in_span_q([[2, 1, -3], [1, -2, 4]], [17, -4, 2]) is True
    assert in_span_q([[2, 1, -3], [1, -2, 4]], [17, -4, 5]) is False

    # Ex 2.18: 2(2,3,1) + 3(1,-1,2) - (7,3,8) = (0,0,0); dependent iff c == 8
    assert exact_rank_q([[2, 3, 1], [1, -1, 2], [7, 3, 8]]) == 2
    assert exact_rank_q([[2, 3, 1], [1, -1, 2], [7, 3, 9]]) == 3

    # Ex 2.21: smallest k in Linear Dependence Lemma for (1,2,3),(6,5,4),(15,16,17),(8,9,7) is k = 3
    vecs221 = [[1, 2, 3], [6, 5, 4], [15, 16, 17], [8, 9, 7]]
    assert exact_rank_q(vecs221[:1]) == 1
    assert exact_rank_q(vecs221[:2]) == 2
    assert in_span_q(vecs221[:2], vecs221[2]) is True  # 3*(1,2,3) + 2*(6,5,4) = (15,16,17)

    # Ex 2.30 & 2.32: (1,2),(3,6),(4,7),(5,9) -> [0,2]; (2,3,4),(9,6,8) + e_1,e_2,e_3 -> (2,3,4),(9,6,8),(0,1,0)
    assert reduce_spanning_to_basis_230([[1, 2], [3, 6], [4, 7], [5, 9]]) == [0, 2]
    ext232 = extend_independent_to_basis_232([[2, 3, 4], [9, 6, 8]], 3)
    assert ext232[2] == [Fraction(0), Fraction(1), Fraction(0)]

    # 2.43 Grassmann dimension of a sum across 50 random subspace pairs in Q^6
    rng = np.random.default_rng(202602)
    for _ in range(50):
        a = rng.integers(-3, 4, size=(6, 3)).tolist()
        b = rng.integers(-3, 4, size=(6, 4)).tolist()
        cols_a = [[a[i][j] for i in range(6)] for j in range(3)]
        cols_b = [[b[i][j] for i in range(6)] for j in range(4)]
        du = exact_rank_q(cols_a)
        dw = exact_rank_q(cols_b)
        duw = exact_rank_q(cols_a + cols_b)
        dcap = du + dw - duw
        assert 0 <= dcap <= min(du, dw)

    return {
        "unit": "ch02",
        "date": "2026-12-07",
        "ex221_smallest_k": 3,
        "summary_rows": [
            {
                "sec": "2A (2.1-2.14)",
                "topic": "Linear Combinations, Span (span(()) = {0}), Smallest Subspace (2.6), P_m(F) & Infinite-Dimensional P(F)",
                "result": "Ex 2.3 (17,-4,2)=6(2,1,-3)+5(1,-2,4) in span, (17,-4,5) not; deg 0 = -inf; P(F) infinite-dimensional (2.14)",
            },
            {
                "sec": "2A (2.15-2.25)",
                "topic": "Linear Independence, Linear Dependence Lemma (2.19), Length Bound m <= n (2.22) & Finite-Dim Subspaces (2.25)",
                "result": "Ex 2.21 smallest k = 3 via (15,16,17) = 3(1,2,3)+2(6,5,4); every indep list length <= every spanning list length",
            },
            {
                "sec": "2B (2.26-2.33)",
                "topic": "Bases, Unique Representation (2.28), Spanning Reduction (2.30), Basis Extension (2.32) & V = U (+) W (2.33)",
                "result": "(1,2),(3,6),(4,7),(5,9) reduces to (1,2),(4,7); (2,3,4),(9,6,8) extends via e_2=(0,1,0); every U has complement W",
            },
            {
                "sec": "2C (2.34-2.42)",
                "topic": "Basis-Length Invariance (2.34), dim V (2.35), Right-Length Shortcuts (2.38, 2.42) & dim U = dim V => U = V (2.39)",
                "result": "dim F^n = n, dim P_m(F) = m+1; dim_R(C) = 2 vs dim_C(C) = 1; Ex 2.41 {p in P_3(R): p'(5)=0} has dim 3",
            },
            {
                "sec": "2C (2.43)",
                "topic": "Dimension of a Sum of Two Subspaces & Finite-Set Cardinality Analogy Table (Book pp. 47-48)",
                "result": "dim(V_1 + V_2) = dim V_1 + dim V_2 - dim(V_1 cap V_2); direct sum <=> dim(V_1+...+V_m) = sum dim V_k",
            },
        ],
    }


def verify_ch02x1() -> dict[str, object]:
    # 2A.1: 4 distinct vectors spanning {x+y+z=0}
    v2a1 = [[1, -1, 0], [1, 0, -1], [0, 1, -1], [2, -1, -1]]
    assert len({tuple(v) for v in v2a1}) == 4
    assert all(sum(v) == 0 for v in v2a1) and exact_rank_q(v2a1) == 2

    # 2A.5: (3,1,4), (2,-3,5), (5,9,t) dependent iff t = 2: 3*(3,1,4) - 2*(2,-3,5) = (5, 9, 2)
    assert exact_rank_q([[3, 1, 4], [2, -3, 5], [5, 9, 2]]) == 2
    assert exact_rank_q([[3, 1, 4], [2, -3, 5], [5, 9, 3]]) == 3

    # 2A.6: (2,3,1), (1,-1,2), (7,3,c) dependent iff c = 8: 2*(2,3,1) + 3*(1,-1,2) = (7, 3, 8)
    assert exact_rank_q([[2, 3, 1], [1, -1, 2], [7, 3, 8]]) == 2

    # 2A.7: 1+i, 1-i over R (as R^2: (1,1),(1,-1) rank 2) vs over C ((1-i) = (-i)*(1+i))
    assert exact_rank_q([[1, 1], [1, -1]]) == 2
    assert (-1j) * (1 + 1j) == (1 - 1j)

    # 2A.2 & 2A.8: difference matrix [[1,0,0,0],[-1,1,0,0],[0,-1,1,0],[0,0,-1,1]] has rank 4
    assert exact_rank_q([[1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1], [0, 0, 0, 1]]) == 4

    return {
        "unit": "ch02x1",
        "date": "2026-12-07",
        "t_2a5": 2,
        "c_2a6": 8,
        "summary_rows": [
            {
                "ex": "2A.1-2A.3",
                "topic": "Four-Vector Spanning List for {x+y+z=0}, Consecutive Differences v_1-v_2..v_4 & Prefix Sums w_k = v_1+...+v_k",
                "result": "2A.1 (1,-1,0),(1,0,-1),(0,1,-1),(2,-1,-1); 2A.2 true (back-addition recovers v_3,v_2,v_1); 2A.3 v_k = w_k - w_{k-1}",
            },
            {
                "ex": "2A.4",
                "topic": "Characterizing Linear Independence for Lists of Length One and Lists of Length Two",
                "result": "Length 1 indep <=> v != 0 (0v=0 vs 1*0=0); Length 2 indep <=> neither vector is a scalar multiple of the other",
            },
            {
                "ex": "2A.5-2A.6",
                "topic": "Parameter Thresholds for Linear Dependence in R^3 and F^3",
                "result": "2A.5 unique t = 2 via (5,9,2) = 3(3,1,4) - 2(2,-3,5); 2A.6 dependent iff c = 8 via (7,3,8) = 2(2,3,1) + 3(1,-1,2)",
            },
            {
                "ex": "2A.7",
                "topic": "Field Sensitivity of Linear Independence: 1 + i, 1 - i in C Over R vs Over C",
                "result": "Independent over R (a+b=0, a-b=0 => a=b=0), but dependent over C since 1*(1-i) + i*(1+i) = 0",
            },
            {
                "ex": "2A.8-2A.10",
                "topic": "Preserving Linear Independence Under Differences, Elementary Operation 5v_1 - 4v_2, and Nonzero Scaling lambda != 0",
                "result": "2A.8 true (a_1=0 -> a_2=0 -> a_3=0 -> a_4=0); 2A.9 true (5a_1 = 0 => a_1 = 0); 2A.10 true (divide by lambda != 0)",
            },
        ],
    }


def verify_ch02x2() -> dict[str, object]:
    # 2A.14 prefix-sum lower-triangular matrix in Q^5 has rank 5
    m = 5
    cols = [[1 if j <= i else 0 for i in range(m)] for j in range(m)]
    assert exact_rank_q(cols) == m

    # 2A.20 check for m = 4: (z-2), (z-2)^2, (z-2)^3, (z-2)^4 span all p in P_4(F) with p(2) = 0 -> dim 4 < 5
    # Coordinate columns in basis 1, z, z^2, z^3, z^4:
    p_cols = [
        [-2, 1, 0, 0, 0],
        [4, -4, 1, 0, 0],
        [-8, 12, -6, 1, 0],
        [16, -32, 24, -8, 1],
    ]
    assert exact_rank_q(p_cols) == 4

    return {
        "unit": "ch02x2",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "2A.11-2A.14",
                "topic": "Termwise Sum Counterexample, Affine Shift v_k + w, Adjoining One Vector w, and Prefix-Sum Independence",
                "result": "2A.11 false (w_k = -v_k gives 0..0); 2A.12 sum a_k != 0 => w in span; 2A.13 indep <=> w notin span; 2A.14 iff holds",
            },
            {
                "ex": "2A.15-2A.16",
                "topic": "Zero-Computation Bounds in P_4(F) via Theorem 2.22 (Length 5 Standard List 1, z, z^2, z^3, z^4)",
                "result": "2A.15 1..z^4 (len 5) spans P_4(F) => no len-6 indep list; 2A.16 1..z^4 (len 5) is indep => no len-4 spanning list",
            },
            {
                "ex": "2A.17-2A.19",
                "topic": "Infinite-Dimensional Characterization & Proofs That F^inf and C([0, 1]) Are Infinite-Dimensional",
                "result": "2A.17 inf-dim <=> infinite indep sequence v_1,v_2,...; 2A.18 e_k in F^inf; 2A.19 monomials 1, x, x^2, ... on [0,1]",
            },
            {
                "ex": "2A.20",
                "topic": "Dependence of m + 1 Polynomials p_0, ..., p_m in P_m(F) Vanishing at z = 2",
                "result": "Every p in P_m(F) with p(2)=0 lies in span(z-2, (z-2)^2, ..., (z-2)^m) (length m), so m+1 > m is dependent by 2.22",
            },
        ],
    }


def verify_ch02x3() -> dict[str, object]:
    # 2B.3 in R^5: U = {x_1 = 3x_2, x_3 = 7x_4}
    b_2b3 = [[3, 1, 0, 0, 0], [0, 0, 7, 1, 0], [0, 0, 0, 0, 1]]
    ext_2b3 = extend_independent_to_basis_232(b_2b3, 5)
    assert len(ext_2b3) == 5 and exact_rank_q(ext_2b3) == 5

    # 2B.4 in C^5: U = {6z_1 = z_2, z_3 + 2z_4 + 3z_5 = 0}
    b_2b4 = [[1, 6, 0, 0, 0], [0, 0, -2, 1, 0], [0, 0, -3, 0, 1]]
    ext_2b4 = extend_independent_to_basis_232(b_2b4, 5)
    assert len(ext_2b4) == 5 and exact_rank_q(ext_2b4) == 5

    # 2B.6 counterexample in P_3(F): 1, z, z^3 + z^2, z^3 (degrees 0, 1, 3, 3 — none has degree 2!)
    assert exact_rank_q([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]) == 4

    # 2B.7: v_1+v_2, v_2+v_3, v_3+v_4, v_4 has rank 4
    assert exact_rank_q([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1]]) == 4

    # 2B.8 counterexample in F^4: U = span(e_1, e_2, e_3 + e_4) has dim 3, contains e_1, e_2, excludes e_3, e_4
    u_2b8 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]]
    assert exact_rank_q(u_2b8) == 3
    assert not in_span_q(u_2b8, [0, 0, 1, 0]) and not in_span_q(u_2b8, [0, 0, 0, 1])

    return {
        "unit": "ch02x3",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "2B.1-2B.2",
                "topic": "Vector Spaces With a Unique Basis ({0} Only Over F in {R, C}) & Complete Verification of Example 2.27(a)-(g)",
                "result": "{0} has unique basis (); any V != {0} over R or C replaces v_1 by 2v_1 != v_1 to get a distinct basis",
            },
            {
                "ex": "2B.3-2B.4",
                "topic": "Subspace Bases, Basis Extensions & Direct-Sum Complements W in R^5 and C^5",
                "result": "2B.3 (3,1,0,0,0),(0,0,7,1,0),(0,0,0,0,1) + e_1,e_3; 2B.4 (1,6,0,0,0),(0,0,-2,1,0),(0,0,-3,0,1) + e_1,e_3",
            },
            {
                "ex": "2B.5-2B.6",
                "topic": "Basis Chosen From U cup W When V = U + W & Counterexample to Missing-Degree-2 Claim in P_3(F)",
                "result": "2B.5 reduce concatenated bases of U and W via 2.30; 2B.6 false: 1, z, z^3 + z^2, z^3 has no deg-2 term yet is a basis",
            },
            {
                "ex": "2B.7-2B.9",
                "topic": "Adjacent Sums v_1+v_2..v_4, Counterexample to Basis-Intersection Trap (2B.8) & Prefix-Sum Basis Equivalence",
                "result": "2B.7 true; 2B.8 false: U = span(e_1, e_2, e_3+e_4) excludes e_3, e_4 yet dim U = 3 > 2; 2B.9 iff via 2A.3 & 2A.14",
            },
            {
                "ex": "2B.10-2B.11",
                "topic": "Concatenating Bases Across V = U (+) W & Preserving Real Bases Under Complexification V_C",
                "result": "2B.10 unique decomposition V = U (+) W proves indep & span; 2B.11 u+iv = sum (a_k + i b_k) v_k uniquely",
            },
        ],
    }


def verify_ch02x4() -> dict[str, object]:
    # Verify all five P_4 subspace exercises 2C.3-2C.7 in monomial coordinates (1, z, z^2, z^3, z^4)
    # 2C.3: p(6)=0 -> (z-6), (z-6)^2, (z-6)^3, (z-6)^4 + 1
    b_2c3 = [
        [-6, 1, 0, 0, 0],
        [36, -12, 1, 0, 0],
        [-216, 108, -18, 1, 0],
        [1296, -864, 216, -24, 1],
    ]
    assert all(sum(c[j] * (6**j) for j in range(5)) == 0 for c in b_2c3)
    assert exact_rank_q(b_2c3) == 4 and exact_rank_q(b_2c3 + [[1, 0, 0, 0, 0]]) == 5

    # 2C.4: p''(6)=0 -> 1, z-6, (z-6)^3, (z-6)^4 + (z-6)^2
    b_2c4 = [[1, 0, 0, 0, 0], [-6, 1, 0, 0, 0], b_2c3[2], b_2c3[3]]
    assert exact_rank_q(b_2c4) == 4 and exact_rank_q(b_2c4 + [b_2c3[1]]) == 5

    # 2C.5: p(2)=p(5) -> 1, (z-2)(z-5), z(z-2)(z-5), z^2(z-2)(z-5) + z
    # (z-2)(z-5) = 10 - 7z + z^2
    b_2c5 = [
        [1, 0, 0, 0, 0],
        [10, -7, 1, 0, 0],
        [0, 10, -7, 1, 0],
        [0, 0, 10, -7, 1],
    ]
    for c in b_2c5:
        assert sum(c[j] * (2**j) for j in range(5)) == sum(c[j] * (5**j) for j in range(5))
    assert exact_rank_q(b_2c5) == 4 and exact_rank_q(b_2c5 + [[0, 1, 0, 0, 0]]) == 5

    # 2C.6: p(2)=p(5)=p(6) -> 1, (z-2)(z-5)(z-6), z(z-2)(z-5)(z-6) [dim 3] + z, z^2 [dim 2]
    # (z-2)(z-5)(z-6) = (10 - 7z + z^2)(z - 6) = -60 + 52z - 13z^2 + z^3
    b_2c6 = [
        [1, 0, 0, 0, 0],
        [-60, 52, -13, 1, 0],
        [0, -60, 52, -13, 1],
    ]
    for c in b_2c6:
        vals = {sum(c[j] * (r**j) for j in range(5)) for r in (2, 5, 6)}
        assert len(vals) == 1
    assert exact_rank_q(b_2c6) == 3
    assert exact_rank_q(b_2c6 + [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]]) == 5

    # 2C.7: int_{-1}^1 p = 0 -> x, x^3, x^2 - 1/3, x^4 - 1/5 + 1
    b_2c7 = [
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(-1, 3), Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(-1, 5), Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
    ]
    for c in b_2c7:
        integral = sum(c[j] * Fraction(1 - (-1) ** (j + 1), j + 1) for j in range(5))
        assert integral == 0
    assert exact_rank_q(b_2c7) == 4 and exact_rank_q(b_2c7 + [[Fraction(1), 0, 0, 0, 0]]) == 5

    # 2C.10 Bernstein basis x^k (1-x)^{m-k} for m = 1..6
    for m in range(1, 7):
        bern = []
        for k in range(m + 1):
            col = [0] * (m + 1)
            for j in range(m - k + 1):
                col[k + j] = ((-1) ** j) * math.comb(m - k, j)
            bern.append(col)
        assert exact_rank_q(bern) == m + 1

    return {
        "unit": "ch02x4",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "2C.1-2C.2",
                "topic": "Complete Geometric Classification of Subspaces of R^2 (Dims 0, 1, 2) and R^3 (Dims 0, 1, 2, 3)",
                "result": "dim 0 -> {0}; dim 1 -> lines span(v) through 0; dim 2 in R^3 -> planes span(u,w) through 0; full dim -> R^n (2.39)",
            },
            {
                "ex": "2C.3-2C.5",
                "topic": "Hyperplane Subspaces of P_4(F) (dim 4): p(6) = 0, p''(6) = 0, and Equal-Value Constraint p(2) = p(5)",
                "result": "2C.3 (z-6)^1..4 (+) span(1); 2C.4 1,z-6,(z-6)^3..4 (+) span((z-6)^2); 2C.5 1,z^0..2(z-2)(z-5) (+) span(z)",
            },
            {
                "ex": "2C.6-2C.7",
                "topic": "Codimension-2 Constraint p(2) = p(5) = p(6) (dim 3) and Zero-Integral Subspace int_{-1}^1 p = 0 (dim 4)",
                "result": "2C.6 1, (z-2)(z-5)(z-6), z(z-2)(z-5)(z-6) (+) span(z, z^2); 2C.7 x, x^3, x^2-1/3, x^4-1/5 (+) span(1)",
            },
            {
                "ex": "2C.8-2C.10",
                "topic": "Rank Bound dim span(v_1+w..v_m+w) >= m - 1, Graded-Degree Polynomial Bases & Bernstein Basis x^k(1-x)^{m-k}",
                "result": "2C.8 differences v_2-v_1..v_m-v_1 are m-1 indep vectors in span; 2C.9-10 length m+1 = dim P_m(F) + indep => basis (2.38)",
            },
        ],
    }


def verify_ch02x5() -> dict[str, object]:
    # 2C.19 counterexample: V = Q^2, three distinct lines V_1 = span(1,0), V_2 = span(0,1), V_3 = span(1,1)
    v1, v2, v3 = [[1, 0]], [[0, 1]], [[1, 1]]
    lhs_2c19 = exact_rank_q(v1 + v2 + v3)
    rhs_2c19 = 1 + 1 + 1 - 0 - 0 - 0 + 0
    assert lhs_2c19 == 2 and rhs_2c19 == 3 and lhs_2c19 != rhs_2c19

    # 2C.20 exact symmetric 3-subspace formula verified across 60 random triples of subspaces in Q^7
    rng = np.random.default_rng(202625)

    def inter_dim(a: list[list[int]], b: list[list[int]]) -> int:
        return exact_rank_q(a) + exact_rank_q(b) - exact_rank_q(a + b)

    for _ in range(60):
        s1 = [[int(x) for x in col] for col in rng.integers(-2, 3, size=(3, 7))]
        s2 = [[int(x) for x in col] for col in rng.integers(-2, 3, size=(3, 7))]
        s3 = [[int(x) for x in col] for col in rng.integers(-2, 3, size=(3, 7))]
        lhs = exact_rank_q(s1 + s2 + s3)
        d_sum = exact_rank_q(s1) + exact_rank_q(s2) + exact_rank_q(s3)
        p_cap = inter_dim(s1, s2) + inter_dim(s1, s3) + inter_dim(s2, s3)
        t_cap = inter_dim(s1 + s2, s3) + inter_dim(s1 + s3, s2) + inter_dim(s2 + s3, s1)
        assert 3 * lhs == 3 * d_sum - p_cap - t_cap

    return {
        "unit": "ch02x5",
        "date": "2026-12-07",
        "ex2c19_gap": [lhs_2c19, rhs_2c19],
        "summary_rows": [
            {
                "ex": "2C.11-2C.13",
                "topic": "Intersection & Direct-Sum Applications of Grassmann's Sum Formula 2.43 in C^6, R^8, and R^9",
                "result": "2C.11 dim(U cap W) >= 4+4-6 = 2; 2C.12 dim(U cap W) = 3+5-8 = 0 => R^8 = U (+) W; 2C.13 dim(U cap W) >= 5+5-9 = 1",
            },
            {
                "ex": "2C.14-2C.15",
                "topic": "Triple-Subspace Intersection Bounds: Three 7-Dim Subspaces in Dim 10 & General Sum > 2 dim V",
                "result": "Iterating 2.43 gives dim(V_1 cap V_2 cap V_3) >= dim V_1 + dim V_2 + dim V_3 - 2 dim V (>= 1 in 2C.14 and > 0 in 2C.15)",
            },
            {
                "ex": "2C.16-2C.18",
                "topic": "Cutting Out U as Intersection of n - m Hyperplanes, Subadditivity of Dimension & 1-Dim Direct Decomposition",
                "result": "2C.16 intersect n-m hyperplanes omitting each complement basis vector; 2C.17 dim(sum V_k) <= sum dim V_k; 2C.18 V = (+) span(v_k)",
            },
            {
                "ex": "2C.19-2C.20",
                "topic": "Failure of Naive 3-Way Inclusion-Exclusion vs Exact 1/3-Averaged Three-Subspace Dimension Identity",
                "result": "2C.19 false: 3 lines in F^2 give LHS = 2 != 3 = RHS; 2C.20 averaging 2.43 over all 3 pairings proves exact 1/3 identity",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch02", verify_ch02_content())
    emit("ch02x1", verify_ch02x1())
    emit("ch02x2", verify_ch02x2())
    emit("ch02x3", verify_ch02x3())
    emit("ch02x4", verify_ch02x4())
    emit("ch02x5", verify_ch02x5())
    print("axler ch02_all_checks: ALL 6 UNITS PASS")
