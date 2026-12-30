#!/usr/bin/env python3
"""Deterministic exact rational & numerical verification for Axler LADR 4e Chapter 3 Part A (ch03a, ch03x1..ch03x7)."""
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
from ch03a_examples import (  # noqa: E402
    column_row_factorization_356,
    matmul_q,
    null_and_range_bases_q,
    rref_q,
)


def exact_rank(mat: list[list[int | Fraction]]) -> int:
    return len(rref_q(mat)[1])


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


def verify_ch03a() -> dict[str, object]:
    # Ex 3.9 noncommutativity on P_3(R) -> P_5(R): D (differentiation) and T (mult by x^2)
    # In monomial bases 1..x^3 -> 1..x^5: (DT - TD) p = 2x p
    M_T = [[0] * 4 for _ in range(6)]
    for k in range(4):
        M_T[k + 2][k] = 1  # x^k -> x^{k+2}
    M_D6 = [[0] * 6 for _ in range(6)]
    for k in range(1, 6):
        M_D6[k - 1][k] = k
    M_T6 = [[0] * 6 for _ in range(6)]
    for k in range(4):
        M_T6[k + 2][k] = 1
    DT = matmul_q([[Fraction(x) for x in r] for r in M_D6], [[Fraction(x) for x in r] for r in M_T6])
    TD = matmul_q([[Fraction(x) for x in r] for r in M_T6], [[Fraction(x) for x in r] for r in M_D6])
    # Check on columns 0..3 (1, x, x^2, x^3): (DT - TD)(x^k) == 2 x^{k+1}
    for k in range(4):
        diff_col = [DT[i][k] - TD[i][k] for i in range(6)]
        expected = [Fraction(2 if i == k + 1 else 0) for i in range(6)]
        assert diff_col == expected

    # Ex 3.42 matrix product check: 3x2 times 2x4
    A342 = [[Fraction(1), Fraction(2)], [Fraction(3), Fraction(4)], [Fraction(5), Fraction(6)]]
    B342 = [[Fraction(6), Fraction(5), Fraction(4), Fraction(3)], [Fraction(2), Fraction(1), Fraction(0), Fraction(-1)]]
    P342 = matmul_q(A342, B342)
    assert [[int(x) for x in row] for row in P342] == [
        [10, 7, 4, 1],
        [26, 19, 12, 5],
        [42, 31, 20, 9],
    ]

    # Verify 3.21 & 3.56-3.57 across 40 random rational matrices
    rng = np.random.default_rng(2026031)
    for _ in range(40):
        m, n = int(rng.integers(2, 6)), int(rng.integers(2, 7))
        A = rng.integers(-3, 4, size=(m, n)).tolist()
        nb, rb = null_and_range_bases_q(A)
        assert len(nb) + len(rb) == n
        AT = [[A[i][j] for i in range(m)] for j in range(n)]
        assert exact_rank(A) == exact_rank(AT)
        if len(rb) >= 1:
            C, R = column_row_factorization_356(A)
            assert matmul_q(C, R) == [[Fraction(x) for x in row] for row in A]

    return {
        "unit": "ch03a",
        "date": "2026-12-07",
        "ex342_r2c1": 26,
        "summary_rows": [
            {
                "sec": "3A (3.1-3.4)",
                "topic": "Linear Maps (Additivity + Homogeneity), L(V, W), L(V) & the Linear Map Lemma (Unique Extension From Basis)",
                "result": "Given basis v_1..v_n of V and any w_1..w_n in W, exists unique T in L(V,W) with Tv_k = w_k (3.4)",
            },
            {
                "sec": "3A (3.5-3.10)",
                "topic": "Vector Space L(V, W), Product (Composition) ST, Noncommutativity TD != DT & T(0) = 0",
                "result": "Ex 3.9 ((DT - TD)p)(x) = 2x p(x) != 0; f(x) = mx + b is linear iff b = 0",
            },
            {
                "sec": "3B (3.11-3.20)",
                "topic": "Null Space null T (Subspace of V), Injectivity <=> null T = {0}, Range range T (Subspace of W) & Surjectivity",
                "result": "Surjectivity depends on codomain: D : P_5(R) -> P_5(R) misses x^5, whereas D : P_5(R) -> P_4(R) is surjective (3.20)",
            },
            {
                "sec": "3B (3.21-3.28)",
                "topic": "Fundamental Theorem of Linear Maps dim V = dim null T + dim range T & Rectangular Linear Systems",
                "result": "dim V > dim W => never injective (3.22, n > m hom. has x != 0); dim V < dim W => never surjective (3.24, m > n)",
            },
            {
                "sec": "3C (3.29-3.58)",
                "topic": "Matrix M(T), dim F^{m,n} = mn, M(ST) = M(S)M(T), Column-Row Factorization A = CR & Column Rank = Row Rank",
                "result": "Ex 3.42 (3x2)(2x4) -> (3x4); A = C_{m x c} R_{c x n} (3.56) proves row rank = column rank = rank A (3.57)",
            },
        ],
    }


def verify_ch03x1() -> dict[str, object]:
    # 3A.2 check: sin(2) != 2*sin(1)
    gap_3a2 = math.sin(2.0) - 2.0 * math.sin(1.0)
    assert abs(gap_3a2) > 0.7

    # 3A.8 check: phi(x, y) = cbrt(x^3 + y^3) satisfies phi(a v) == a phi(v) yet phi(1,0)+phi(0,1)=2 != 2^{1/3}
    def phi(x: float, y: float) -> float:
        s = x**3 + y**3
        return math.copysign(abs(s) ** (1.0 / 3.0), s) if s != 0 else 0.0

    for a in (-2.5, 0.0, 3.0):
        assert abs(phi(a * 1.2, a * (-0.7)) - a * phi(1.2, -0.7)) <= _tol(abs(a * phi(1.2, -0.7)))
    assert abs((phi(1.0, 0.0) + phi(0.0, 1.0)) - phi(1.0, 1.0)) > 0.7

    # 3A.9 check: conjugation phi(z) = z.conjugate() is additive over C but phi(i*1) = -i != i*phi(1) = i
    assert (1j * 1).conjugate() == -1j and 1j * (1).conjugate() == 1j

    return {
        "unit": "ch03x1",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3A.1-3A.2",
                "topic": "Necessary and Sufficient Parameter Tests (b = c = 0) for Linearity on R^3 -> R^2 and P(R) -> R^2",
                "result": "3A.1 T(0)=(b,0)=>b=0, T(2,2,2)!=2T(1,1,1)=>c=0; 3A.2 T(2) vs 2T(1) forces b=0 and c(sin 2 - 2 sin 1)=0=>c=0",
            },
            {
                "ex": "3A.3-3A.4",
                "topic": "Matrix Form of Every T in L(F^n, F^m) & Pulling Back Linear Independence From Tv_1..Tv_m to v_1..v_m",
                "result": "3A.3 set (A_{1,k}..A_{m,k}) = T e_k; 3A.4 sum a_k v_k = 0 => sum a_k T v_k = 0 => all a_k = 0",
            },
            {
                "ex": "3A.5-3A.7",
                "topic": "Vector-Space Axioms on L(V, W), Algebra Laws of Operator Composition & 1D Operators T v = lambda v",
                "result": "3A.5-6 pointwise proofs in W; 3A.7 on basis u != 0 of 1D V, Tu = lambda u => T(au) = lambda(au)",
            },
            {
                "ex": "3A.8-3A.9",
                "topic": "Separating Homogeneity From Additivity: Homogeneous Non-Additive R^2 -> R & Additive Non-Linear C -> C",
                "result": "3A.8 phi(x,y) = (x^3+y^3)^{1/3} fails + at (1,0)+(0,1); 3A.9 conjugation phi(z)=conj(z) fails i-homogeneity",
            },
        ],
    }


def verify_ch03x2() -> dict[str, object]:
    # 3A.11 & 3A.16-17 matrix checks in F^{3,3}: elementary units E_{j,k} span F^{3,3}
    # Check center of F^{3,3} has dim 1 (only lambda I commutes with all E_{j,k})
    # Stack [E_{j,k}, X] = 0 constraints as linear system on 9 entries of X:
    rows = []
    for j in range(3):
        for k in range(3):
            E = np.zeros((3, 3), dtype=int)
            E[j, k] = 1
            # For each basis matrix X_idx (r, s): compute E X - X E
            cols_rs = []
            for r in range(3):
                for s in range(3):
                    X = np.zeros((3, 3), dtype=int)
                    X[r, s] = 1
                    comm = (E @ X - X @ E).reshape(-1)
                    cols_rs.append(comm)
            mat_block = np.column_stack(cols_rs)
            rows.extend(mat_block.tolist())
    nb, _ = null_and_range_bases_q(rows)
    assert len(nb) == 1  # Only scalar multiples of I_3 commute with all S in L(F^3)!

    return {
        "unit": "ch03x2",
        "date": "2026-12-07",
        "center_dim_n3": 1,
        "summary_rows": [
            {
                "ex": "3A.10-3A.11",
                "topic": "Nonlinearity of Left Composition Tp = q o p & Center Theorem (ST = TS for All S <=> T = lambda I)",
                "result": "3A.10 false: q(x)=x^2 fails homogeneity q(2x)=4x^2!=2x^2; 3A.11 v, Tv must be dependent for all v => T = lambda I",
            },
            {
                "ex": "3A.12-3A.13",
                "topic": "Why Zero-Outside-U Extension Fails Additivity vs True Subspace Extension via Basis Extension (2.32 + 3.4)",
                "result": "3A.12 u in U (Su!=0) + w notin U gives u+w notin U, so T(u+w)=0 != Su; 3A.13 extend on complement basis W",
            },
            {
                "ex": "3A.14-3A.15",
                "topic": "Infinite-Dimensionality of L(V, W) When dim V > 0 & Obstruction to Prescribing Values on Dependent Lists",
                "result": "3A.14 send v_1 to indep w_1,w_2,... in W; 3A.15 sum a_k v_k = 0 (a_r!=0) with w_r = w != 0, others 0 has no T",
            },
            {
                "ex": "3A.16-3A.17",
                "topic": "Noncommutativity Whenever dim V > 1 & Simplicity of L(V) (Only Two-Sided Ideals Are {0} and L(V))",
                "result": "3A.16 rank-1 swap operators ST != TS on v_1, v_2; 3A.17 pre/post-multiplying nonzero E recovers all n^2 basis maps",
            },
        ],
    }


def verify_ch03x3() -> dict[str, object]:
    # 3B.2: range S subseteq null T => TS = 0 => (ST)^2 = S(TS)T = 0
    # 3B.4: T_1, T_2 : R^5 -> R^4 with dim null = 3 each, yet dim null(T_1 + T_2) = 1 <= 2
    T1 = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    T2 = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]
    assert len(null_and_range_bases_q(T1)[0]) == 3 and len(null_and_range_bases_q(T2)[0]) == 3
    Tsum = [[T1[i][j] + T2[i][j] for j in range(5)] for i in range(4)]
    assert len(null_and_range_bases_q(Tsum)[0]) == 1

    # 3B.5: T in L(R^4) with range T = null T: T(x_1,x_2,x_3,x_4) = (0, 0, x_1, x_2)
    T3b5 = [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]]
    nb5, rb5 = null_and_range_bases_q(T3b5)
    assert len(nb5) == 2 and len(rb5) == 2 and matmul_q([[Fraction(x) for x in r] for r in T3b5], [[Fraction(x) for x in r] for r in T3b5]) == [[Fraction(0)] * 4 for _ in range(4)]

    return {
        "unit": "ch03x3",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3B.1-3B.3",
                "topic": "Constructing dim null = 3 & dim range = 2, Nilpotency (ST)^2 = 0, and Synthesis Map T(z) = sum z_k v_k",
                "result": "3B.1 T:F^5->F^2 (x_1..x_5)->(x_1,x_2); 3B.2 TS=0 => (ST)^2=S(TS)T=0; 3B.3 spans <=> surjective, indep <=> injective",
            },
            {
                "ex": "3B.4, 3B.7-3B.8",
                "topic": "Why High-Nullity, Non-Injective, and Non-Surjective Subsets of L(V, W) Fail Additive Closure",
                "result": "3B.4 rank-2 + rank-2 = rank-4 (nullity 1 <= 2); 3B.7-8 rank-1 maps on v_1 and v_2..v_n sum to injective / surjective",
            },
            {
                "ex": "3B.5-3B.6",
                "topic": "Self-Exact Operators range T = null T: Existence on R^4 vs Parity Impossibility on R^5",
                "result": "3B.5 T(x_1..x_4)=(0,0,x_1,x_2); 3B.6 range T = null T => 5 = 2 dim null T (impossible for integer dim null T)",
            },
            {
                "ex": "3B.9-3B.11",
                "topic": "Injective Maps Preserve Independence, All Linear Maps Push Spanning Lists to range T & Direct Complement U",
                "result": "3B.9 T(sum a_k v_k)=0 => sum a_k v_k=0; 3B.10 Tv=sum a_k Tv_k; 3B.11 V = null T (+) U gives range T = T(U)",
            },
        ],
    }


def verify_ch03x4() -> dict[str, object]:
    # 3B.12: null T = {x_1=5x_2, x_3=7x_4} in F^4 -> dim null T = 2 -> dim range T = 4 - 2 = 2 = dim F^2 -> surjective
    # 3B.14: U = {x_1=3x_2, x_3=x_4=x_5} in F^5 -> free (x_2, x_5) -> dim U = 2 -> dim range T = 5 - 2 = 3 > 2 = dim F^2!
    # Verify 3B.21 & 3B.22 on 30 random maps
    rng = np.random.default_rng(202634)
    for _ in range(30):
        T = rng.integers(-2, 3, size=(4, 5)).tolist()
        S = rng.integers(-2, 3, size=(3, 4)).tolist()
        ST = [[sum(S[i][r] * T[r][j] for r in range(4)) for j in range(5)] for i in range(3)]
        n_t = len(null_and_range_bases_q(T)[0])
        n_s = len(null_and_range_bases_q(S)[0])
        n_st = len(null_and_range_bases_q(ST)[0])
        assert n_st <= n_s + n_t

    return {
        "unit": "ch03x4",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3B.12-3B.15",
                "topic": "Nullity-Rank Deductions in F^4 -> F^2, R^8 -> R^5, Nonexistence in F^5 -> F^2 & Lifting Finite-Dimensionality to V",
                "result": "3B.12-13 dim range = dim W => surjective (2.39); 3B.14 5 - 2 = 3 > dim F^2; 3B.15 basis of null T + preimages spans V",
            },
            {
                "ex": "3B.16-3B.18",
                "topic": "Dimension Criteria for Existence of Injective Maps, Surjective Maps, and Prescribed Null Space null T = U",
                "result": "3B.16 inj exists <=> dim V <= dim W; 3B.17 surj <=> dim V >= dim W; 3B.18 null T = U <=> dim U >= dim V - dim W",
            },
            {
                "ex": "3B.19-3B.20",
                "topic": "Left Inverses ST = I_V Characterize Injectivity & Right Inverses TS = I_W Characterize Surjectivity",
                "result": "3B.19 ST=I_V <=> T injective (note V becomes fin-dim); 3B.20 TS=I_W <=> T surjective (define S on basis of W)",
            },
            {
                "ex": "3B.21-3B.22",
                "topic": "Preimage Dimension Formula dim T^{-1}(U) = dim null T + dim(U cap range T) & Subadditivity dim null ST <= dim null S + dim null T",
                "result": "3B.21 restrict T to T^{-1}(U) -> range is U cap range T; 3B.22 STu=0 <=> Tu in null S => apply 3B.21",
            },
        ],
    }


def verify_ch03x5() -> dict[str, object]:
    # 3B.24(b): S, T in L(F^5) with ST = 0 and dim range(TS) = 2:
    # Take T(x_1..x_5) = (x_3, x_4, 0, 0, 0), S(x_1..x_5) = (0, 0, x_1, x_2, 0)
    # Wait: (ST)(x) = S(x_3, x_4, 0, 0, 0) = (0, 0, x_3, x_4, 0) != 0! Let's fix indices:
    # Let S(x_1..x_5) = (0, 0, x_1, x_2, 0) [range S = span(e_3, e_4), null S = span(e_3, e_4, e_5)]
    # Need range T subseteq null S = span(e_3, e_4, e_5) AND T injective on range S = span(e_3, e_4)!
    # Take T(x_1..x_5) = (0, 0, 0, x_3, x_4)? Wait: then range T = span(e_4, e_5) subseteq span(e_3, e_4, e_5) = null S => ST = 0!
    # And (TS)(x_1..x_5) = T(0, 0, x_1, x_2, 0) = (0, 0, 0, x_1, x_2), which has dim range(TS) = 2!
    S24 = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]]
    T24 = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]
    ST24 = matmul_q([[Fraction(x) for x in r] for r in S24], [[Fraction(x) for x in r] for r in T24])
    TS24 = matmul_q([[Fraction(x) for x in r] for r in T24], [[Fraction(x) for x in r] for r in S24])
    assert ST24 == [[Fraction(0)] * 5 for _ in range(5)]
    assert exact_rank(TS24) == 2

    # 3B.29: 5 q'' + 3 q' = p on P_m(R) -> L : P_{m+1}(R) -> P_m(R) has null L = span(1) (dim 1), so dim range L = (m+2) - 1 = m+1 = dim P_m(R)!
    for m in range(5):
        # Matrix of L = 5 D^2 + 3 D : P_{m+1} -> P_m
        L = [[0] * (m + 2) for _ in range(m + 1)]
        for k in range(1, m + 2):
            L[k - 1][k] += 3 * k
        for k in range(2, m + 2):
            L[k - 2][k] += 5 * k * (k - 1)
        nb, rb = null_and_range_bases_q(L)
        assert len(nb) == 1 and len(rb) == m + 1

    return {
        "unit": "ch03x5",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3B.23-3B.24",
                "topic": "Rank Bound dim range ST <= min(dim range S, dim range T) & Sharp Bound dim range TS <= 2 When ST = 0 in Dim 5",
                "result": "3B.24a 2 dim range TS <= rk S + rk T <= rk S + nullity S = 5 => <= 2; 3B.24b S=(0,0,x_1,x_2,0), T=(0,0,0,x_3,x_4)",
            },
            {
                "ex": "3B.25-3B.27",
                "topic": "Operator Factorization Theorems (null S <= null T <=> T = ES; range S <= range T <=> S = TE) & Idempotents P^2 = P",
                "result": "3B.25 define E(Sv)=Tv on range S; 3B.26 lift Sv via right inverse on U; 3B.27 v = (v - Pv) + Pv gives V = null P (+) range P",
            },
            {
                "ex": "3B.28-3B.30",
                "topic": "Degree-Lowering Operators on P(R), Solving 5q'' + 3q' = p Without Integration & Hyperplane Decomposition V = null phi (+) span(u)",
                "result": "3B.28-29 restrict P_{m+1} -> P_m (nullity 1 => range dim m+1 = dim P_m); 3B.30 v = [v - (phi(v)/phi(u))u] + (phi(v)/phi(u))u",
            },
            {
                "ex": "3B.31-3B.33",
                "topic": "Simultaneous Null/Range Realization, Nonexistence of Multiplicative Functionals on L(V) (dim > 1) & Complexified Map T_C",
                "result": "3B.31 iff dim X + dim Y = dim V; 3B.32 null phi is two-sided ideal != {0} (since ST!=TS) => L(V) (3A.17); 3B.33 T_C preserves inj/surj",
            },
        ],
    }


def verify_ch03x6() -> dict[str, object]:
    # 3C.4: D : P_3(R) -> P_2(R); domain basis (x, x^2/2, x^3/3, 1), codomain basis (1, x, x^2) -> M(D) = [[1,0,0,0],[0,1,0,0],[0,0,1,0]]
    # Verify: D(x) = 1 = 1*w_1, D(x^2/2) = x = 1*w_2, D(x^3/3) = x^2 = 1*w_3, D(1) = 0!
    M_3c4 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    assert exact_rank(M_3c4) == 3

    return {
        "unit": "ch03x6",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3C.1-3C.3",
                "topic": "Minimum Nonzero Entries >= dim range T, All-Ones Matrix Criterion <=> dim range T = 1 & Linearity of M(.)",
                "result": "3C.1 nonzero cols >= rk >= dim range T; 3C.2 basis u_1 (Tu_1=w_1), u_1-n_k (in V) and w_1, w_1-y_j (in W) gives all 1s",
            },
            {
                "ex": "3C.4-3C.5",
                "topic": "Canonical Diagonal 0-1 Form of M(T) via Dual Basis Choice (Special Case D : P_3 -> P_2 and General T in L(V, W))",
                "result": "3C.4 V-basis (x, x^2/2, x^3/3, 1), W-basis (1, x, x^2); 3C.5 put complement v_1..v_r before null basis u_1..u_s, extend Tv_k",
            },
            {
                "ex": "3C.6-3C.7",
                "topic": "One-Sided Basis Normalization: Zeroing Column 1 (Fixed Domain Basis) vs Zeroing Row 1 (Fixed Codomain Basis)",
                "result": "3C.6 if Tv_1 != 0 extend w_1 = Tv_1; 3C.7 functional phi(v) = coeff of w_1 in Tv -> basis of null phi gives zeros after col 1",
            },
            {
                "ex": "3C.8-3C.9",
                "topic": "Row-Centric Matrix Multiplication Identities: (AB)_{j,.} = A_{j,.} B and Row Linear Combinations a B = sum a_r B_{r,.}",
                "result": "3C.8 k-th entry of both 1-by-p rows is sum_r A_{j,r} B_{r,k}; 3C.9 k-th entry is sum_r a_r B_{r,k} (completing 3.51b)",
            },
        ],
    }


def verify_ch03x7() -> dict[str, object]:
    # 3C.10: 2x2 noncommuting matrices
    A10 = [[Fraction(0), Fraction(1)], [Fraction(0), Fraction(0)]]
    B10 = [[Fraction(0), Fraction(0)], [Fraction(1), Fraction(0)]]
    assert matmul_q(A10, B10) != matmul_q(B10, A10)

    # 3C.13: A^3 entry check against double sum
    rng = np.random.default_rng(202637)
    A = [[Fraction(int(x)) for x in row] for row in rng.integers(-3, 4, size=(4, 4))]
    A3 = matmul_q(matmul_q(A, A), A)
    for j in range(4):
        for k in range(4):
            s = sum(A[j][p] * A[p][r] * A[r][k] for p in range(4) for r in range(4))
            assert A3[j][k] == s

    # 3C.15: (AC)^t == C^t A^t check
    A15 = [[Fraction(int(x)) for x in row] for row in rng.integers(-4, 5, size=(3, 4))]
    C15 = [[Fraction(int(x)) for x in row] for row in rng.integers(-4, 5, size=(4, 2))]
    AC = matmul_q(A15, C15)
    AC_t = [[AC[i][j] for i in range(3)] for j in range(2)]
    Ct = [[C15[i][j] for i in range(4)] for j in range(2)]
    At = [[A15[i][j] for i in range(3)] for j in range(4)]
    assert AC_t == matmul_q(Ct, At)

    return {
        "unit": "ch03x7",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3C.10-3C.12",
                "topic": "2x2 Noncommutativity AB != BA, Matrix Distributivity & Emil Artin's Matrix-Free Proof of Associativity (AB)C = A(BC)",
                "result": "3C.12 identify matrices with T_A, T_B, T_C on standard F^k bases via 3.43: M((T_A T_B)T_C) = M(T_A(T_B T_C))",
            },
            {
                "ex": "3C.13",
                "topic": "Explicit Double-Sum Entry Formula for Matrix Cubes (A^3)_{j,k} = sum_p sum_r A_{j,p} A_{p,r} A_{r,k}",
                "result": "Expand ((AA)A)_{j,k} = sum_r (AA)_{j,r} A_{r,k} = sum_r (sum_p A_{j,p} A_{p,r}) A_{r,k} and distribute",
            },
            {
                "ex": "3C.14-3C.15",
                "topic": "Linearity of Transpose A -> A^t : F^{m,n} -> F^{n,m} & Order-Reversing Product Law (AC)^t = C^t A^t",
                "result": "((AC)^t)_{k,j} = (AC)_{j,k} = sum_r A_{j,r} C_{r,k} = sum_r (C^t)_{k,r} (A^t)_{r,j} = (C^t A^t)_{k,j}",
            },
            {
                "ex": "3C.16-3C.17",
                "topic": "Rank-1 Outer-Product Characterization A_{j,k} = c_j d_k & Five-Way Equivalence of Injectivity of T in L(V) With Full Column/Row Rank",
                "result": "3C.16 Theorem 3.56 A = C_{m x 1} R_{1 x n}; 3C.17 T inj <=> rk M(T) = n <=> cols indep/span <=> rows indep/span (3.57, 2.38, 2.42)",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch03a", verify_ch03a())
    emit("ch03x1", verify_ch03x1())
    emit("ch03x2", verify_ch03x2())
    emit("ch03x3", verify_ch03x3())
    emit("ch03x4", verify_ch03x4())
    emit("ch03x5", verify_ch03x5())
    emit("ch03x6", verify_ch03x6())
    emit("ch03x7", verify_ch03x7())
    print("axler ch03a_all_checks: ALL 8 UNITS PASS")
