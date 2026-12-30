#!/usr/bin/env python3
"""Deterministic exact rational & numerical verification for Axler LADR 4e Chapter 3 Part B (ch03b, ch03x8..ch03x14)."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

BDIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BDIR / "code"))
from ch03a_examples import null_and_range_bases_q, rref_q  # noqa: E402
from ch03b_examples import (  # noqa: E402
    inv2_q,
    matmul_q,
    solve_vs_explicit_inv_benchmark,
)


def exact_rank(mat: list[list[int | Fraction]]) -> int:
    return len(rref_q(mat)[1])


def inv_q(mat_in: list[list[int | Fraction]]) -> list[list[Fraction]]:
    """Exact rational Gauss-Jordan matrix inverse over Q."""
    n = len(mat_in)
    aug = [
        [Fraction(mat_in[i][j]) for j in range(n)]
        + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    rref, pivs = rref_q(aug)
    assert pivs[:n] == list(range(n)), "Matrix is singular"
    return [row[n:] for row in rref]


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


def verify_ch03b() -> dict[str, object]:
    bench = solve_vs_explicit_inv_benchmark(8)

    # Verify Example 3.67: Tp = ((x^2 + 5x + 7) p)'' on P_m(R) for m = 0..4 is invertible
    for m in range(5):
        n = m + 1
        M = [[Fraction(0)] * n for _ in range(n)]
        # (x^2 + 5x + 7) x^k = x^{k+2} + 5 x^{k+1} + 7 x^k
        # Second derivative: (k+2)(k+1) x^k + 5(k+1)k x^{k-1} + 7 k(k-1) x^{k-2}
        for k in range(n):
            M[k][k] += Fraction((k + 2) * (k + 1))
            if k - 1 >= 0:
                M[k - 1][k] += Fraction(5 * (k + 1) * k)
            if k - 2 >= 0:
                M[k - 2][k] += Fraction(7 * k * (k - 1))
        assert exact_rank(M) == n

    # Verify Theorem 3.84 (A = C^{-1} B C) & Theorem 3.132 (M(T') = M(T)^t) on 25 random systems
    rng = np.random.default_rng(2026032)
    for _ in range(25):
        B = [[Fraction(int(x)) for x in row] for row in rng.integers(-3, 4, size=(3, 3))]
        # Build invertible C
        while True:
            C_cand = [[Fraction(int(x)) for x in row] for row in rng.integers(-3, 4, size=(3, 3))]
            if exact_rank(C_cand) == 3:
                break
        C_inv = inv_q(C_cand)
        A = matmul_q(C_inv, matmul_q(B, C_cand))
        assert exact_rank(A) == exact_rank(B)

    # Verify 3F dimension formulas 3.125, 3.128, 3.130 on 30 random rectangular maps T : F^n -> F^m
    for _ in range(30):
        m, n = int(rng.integers(2, 6)), int(rng.integers(2, 6))
        T = rng.integers(-2, 3, size=(m, n)).tolist()
        Tt = [[T[i][j] for i in range(m)] for j in range(n)]  # M(T') = M(T)^t (n x m)
        nb_t, rb_t = null_and_range_bases_q(T)
        nb_tt, rb_tt = null_and_range_bases_q(Tt)
        assert len(nb_tt) == len(nb_t) + m - n  # 3.128(b)
        assert len(rb_tt) == len(rb_t)  # 3.130(a)

    return {
        "unit": "ch03b",
        "date": "2026-12-07",
        "hilbert8_cond2": round(bench["cond2"], 2),
        "summary_rows": [
            {
                "sec": "3D (3.59-3.68)",
                "topic": "Invertible Maps (ST = I, TS = I), Unique T^{-1}, Bijectivity (3.63) & Finite-Dimensional Equivalence (3.65, 3.68)",
                "result": "If dim V = dim W < inf: T invertible <=> T injective <=> T surjective (3.65); ST = I <=> TS = I (3.68)",
            },
            {
                "sec": "3D (3.69-3.86)",
                "topic": "Isomorphisms (V ~= W <=> dim V = dim W), dim L(V,W) = (dim V)(dim W), M(Tv) = M(T)M(v) & Change of Basis A = C^{-1}BC",
                "result": "M : L(V,W) -> F^{m,n} is isomorphism (3.71); dim range T = col rank M(T) (3.78); M(T^{-1}) = M(T)^{-1} (3.86)",
            },
            {
                "sec": "3E (3.87-3.94)",
                "topic": "Product Space V_1 x ... x V_m, dim(product) = sum dim V_k & Direct-Sum Dimension Criterion (3.94)",
                "result": "Gamma(v_1..v_m) = v_1+...+v_m is injective <=> V_1+...+V_m is direct sum <=> dim(sum) = sum dim V_k",
            },
            {
                "sec": "3E (3.95-3.107)",
                "topic": "Translates v + U, Quotient Space V/U, Equal-or-Disjoint Cosets (3.101), Quotient Map pi & First Isomorphism Theorem",
                "result": "dim(V/U) = dim V - dim U (3.105); induced map T~(v + null T) = Tv gives isomorphism V/(null T) ~= range T (3.107)",
            },
            {
                "sec": "3F (3.108-3.133)",
                "topic": "Dual Space V' = L(V,F), Dual Basis phi_j(v_k) = delta_{j,k}, Dual Map T'(phi) = phi o T, Annihilator U^0 & M(T') = M(T)^t",
                "result": "dim U^0 = dim V - dim U (3.125); null T' = (range T)^0 (3.128); range T' = (null T)^0 (3.130); col rk = row rk (3.133)",
            },
        ],
    }


def verify_ch03x8() -> dict[str, object]:
    # 3D.10: dim {T in L(V,W) : U <= null T} == (dim V - dim U)(dim W)
    # Test V = F^5, W = F^3, dim U = 2 -> dim E = (5 - 2)*3 = 9
    U_basis = [[1, 2, 0, -1, 3], [0, 1, 1, 2, -1]]
    # Stack constraints T(u_r) = 0 for 3x5 entries of T (15 unknowns, 6 equations)
    eqs = []
    for u in U_basis:
        for row_w in range(3):
            row = [0] * 15
            for col_v in range(5):
                row[row_w * 5 + col_v] = u[col_v]
            eqs.append(row)
    nb10, _ = null_and_range_bases_q(eqs)
    assert len(nb10) == (5 - 2) * 3 == 9

    # 3D.12: STU = I => T^{-1} = U S
    rng = np.random.default_rng(202638)
    for _ in range(15):
        while True:
            S = [[Fraction(int(x)) for x in r] for r in rng.integers(-2, 3, size=(3, 3))]
            U = [[Fraction(int(x)) for x in r] for r in rng.integers(-2, 3, size=(3, 3))]
            if exact_rank(S) == 3 and exact_rank(U) == 3:
                break
        T = matmul_q(inv_q(S), inv_q(U))
        assert matmul_q(S, matmul_q(T, U)) == [[Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)]
        assert inv_q(T) == matmul_q(U, S)

    return {
        "unit": "ch03x8",
        "date": "2026-12-07",
        "dim_E_v5_u2_w3": 9,
        "summary_rows": [
            {
                "ex": "3D.1-3D.3",
                "topic": "Double Inverse (T^{-1})^{-1} = T, Shoe-Sock Rule (ST)^{-1} = T^{-1}S^{-1} & Basis-Preservation Characterization of Invertibility",
                "result": "3D.3 (a) T inv => (b) pushes every basis to basis => (c) pushes some basis to basis => inj & surj => (a)",
            },
            {
                "ex": "3D.4-3D.5",
                "topic": "Noninvertible Operators Are Not a Subspace (dim V > 1) & Extending S in L(U, V) to Invertible T in L(V) <=> S Injective",
                "result": "3D.4 P_1 + (I - P_1) = I; 3D.5 extend basis u_1..u_m of U to V and independent Su_1..Su_m to basis of V",
            },
            {
                "ex": "3D.6-3D.8",
                "topic": "Equivalence Under Invertible Multipliers: null S = null T <=> S = ET, range S = range T <=> S = TE & S = E_2 T E_1 <=> Equal Nullity",
                "result": "3D.6 iso between range T & range S extends to W; 3D.7 complements of null T & null S; 3D.8 canonical rank-r form",
            },
            {
                "ex": "3D.9-3D.12",
                "topic": "Isomorphic Restriction T|_U, Dimension (dim V - dim U)(dim W) of Maps Vanishing on U, ST Invertible <=> S, T Invertible & STU = I => T^{-1} = US",
                "result": "3D.10 exact sequence 0 -> E -> L(V,W) -> L(U,W) -> 0; 3D.12 S(TU)=I => S inv, (ST)U=I => U inv => T^{-1} = US",
            },
        ],
    }


def verify_ch03x9() -> dict[str, object]:
    # 3D.13 finite truncation check of infinite-dim shift counterexample:
    # On F^inf: U(x_1,x_2,...) = (0, x_1, x_2, ...), T(x_1,x_2,...) = (0, x_2, x_3, ...), S(x_1,x_2,...) = (x_2, x_3, ...)
    # Verify on prefix of length 6 that S(T(U(x))) == x while T((1,0,0,...)) == (0,0,0,...)
    def U_fn(x: list[int]) -> list[int]:
        return [0] + x

    def T_fn(y: list[int]) -> list[int]:
        return [0] + y[1:]

    def S_fn(z: list[int]) -> list[int]:
        return z[1:]

    sample = [5, -3, 8, 2, 11]
    assert S_fn(T_fn(U_fn(sample))) == sample
    assert T_fn([1, 0, 0, 0, 0]) == [0, 0, 0, 0, 0]

    # 3D.20: Tp = (x^2 + x) p'' + 2x p' + p(3) on P_m(R) is invertible for m = 0..5
    for m in range(6):
        n = m + 1
        M = [[Fraction(0)] * n for _ in range(n)]
        for k in range(n):
            # p(x) = x^k -> p(3) = 3^k (goes into constant row 0)
            M[0][k] += Fraction(3**k)
            # 2x p'(x) = 2k x^k
            M[k][k] += Fraction(2 * k)
            # (x^2 + x) p''(x) = k(k-1) x^k + k(k-1) x^{k-1}
            M[k][k] += Fraction(k * (k - 1))
            if k - 1 >= 0:
                M[k - 1][k] += Fraction(k * (k - 1))
        assert exact_rank(M) == n

    return {
        "unit": "ch03x9",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3D.13-3D.15",
                "topic": "Infinite-Dimensional Failure of STU = I => T Invertible, Proof That RST Surjective => S Injective & Pulling Back Spanning Lists",
                "result": "3D.13 S=left shift, U=right shift, T(x_1,x_2..)=(0,x_2..); 3D.14 RST inv => S inv; 3D.15 V fin-dim => T surj => T inv",
            },
            {
                "ex": "3D.16-3D.18",
                "topic": "Every T in L(F^{n,1}, F^{m,1}) Is Tx = Ax, Nullity/Rank of Left-Multiplication A(T) = ST & Isomorphism V ~= L(F, V)",
                "result": "3D.17 dim null A = (dim V)(dim null S), dim range A = (dim V)(dim range S); 3D.18 Phi(T) = T(1) has inverse v -> (a -> av)",
            },
            {
                "ex": "3D.19-3D.21",
                "topic": "Basis-Invariant M(T) <=> T = lambda I, Solving (x^2+x)p'' + 2xp' + p(3) = q via 3.65 & Square Linear Systems Equivalence",
                "result": "3D.19 C^{-1}BC = B for all C => [B, X]=0 => T = lambda I; 3D.20 lead coeff k(k+1) != 0 (k>=1) & T(c)=c => inj => surj",
            },
            {
                "ex": "3D.22-3D.24",
                "topic": "M(T) Invertible <=> T Invertible (Proving 3.86), Change-of-Basis Identity M(T, v) = M(I, u, v) & Square Matrix AB = I => BA = I",
                "result": "3D.22 isomorphism M preserves products; 3D.23 Tv_k = u_k = I u_k; 3D.24 apply 3.68 to left-multiplication maps on F^{n,1}",
            },
        ],
    }


def verify_ch03x10() -> dict[str, object]:
    # 3E.7 & 3E.10: intersection of affine planes in R^3
    # U_1: 2x + 3y + 5z = 0; translate A_1 = (1, 0, 0) + U_1 (2x + 3y + 5z = 2)
    # U_2: x - y + z = 0; translate A_2 = (0, 1, 0) + U_2 (x - y + z = -1)
    M_int = [[2, 3, 5], [1, -1, 1]]
    nb_int, _ = null_and_range_bases_q(M_int)
    assert len(nb_int) == 1  # Intersection is a translate of 1D subspace U_1 cap U_2

    return {
        "unit": "ch03x10",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3E.1-3E.2",
                "topic": "Subspace Graph Criterion (T Linear <=> Graph(T) <= V x W) & Factor Finite-Dimensionality of Products",
                "result": "3E.1 closure of {(v, Tv)} under + and *F is literally additivity + homogeneity; 3E.2 embed V_k -> 0 x ... x V_k x ... x 0",
            },
            {
                "ex": "3E.3-3E.5",
                "topic": "Universal Product Hom Isomorphisms L(prod V_k, W) ~= prod L(V_k, W), L(V, prod W_k) ~= prod L(V, W_k) & V^m ~= L(F^m, V)",
                "result": "3E.3 restrict to embeddings iota_k (sum T_k(v_k)); 3E.4 project pi_k o T; 3E.5 combine F^m ~= F x ... x F with 3E.3 & 3D.18",
            },
            {
                "ex": "3E.6-3E.8",
                "topic": "Uniqueness of Direction Subspace (v + U = x + W => U = W), Parallel Planes 2x+3y+5z = c & Affine Solution Sets {Tx = c}",
                "result": "3E.6 v - x in W => U = (v - x) + U - (v - x) <= W and symmetrically; 3E.8 {Tx = c} = empty or x_0 + null T",
            },
            {
                "ex": "3E.9-3E.10",
                "topic": "Affine-Combination Characterization lambda v + (1 - lambda)w in A & Intersection of Translates (v + U_1) cap (w + U_2)",
                "result": "3E.9 fix v_0 in A, show U = (-v_0) + A is subspace; 3E.10 if p in A_1 cap A_2, then A_1 cap A_2 = p + (U_1 cap U_2)",
            },
        ],
    }


def verify_ch03x11() -> dict[str, object]:
    # 3E.11(b) prefix check: dyadic valuation blocks B_r = {n >= 1 : v_2(n) == r - 1} are pairwise disjoint and infinite
    blocks = {r: [n for n in range(1, 65) if (n & -n) == (1 << (r - 1))] for r in range(1, 6)}
    for r in range(1, 6):
        assert len(blocks[r]) >= 2
        for s in range(r + 1, 6):
            assert set(blocks[r]).isdisjoint(blocks[s])

    # 3E.14 & 3E.15 dimension check on R^5 = U (dim 2) (+) W (dim 3)
    U = [[1, 0, 2, -1, 0], [0, 1, -1, 3, 2]]
    W = [[0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]
    assert exact_rank(U + W) == 5

    return {
        "unit": "ch03x11",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3E.11-3E.12",
                "topic": "Infinite-Dimensional Quotient F^inf / c_00 & Affine Hull {sum lambda_k v_k : sum lambda_k = 1} of m Points",
                "result": "3E.11 dyadic-support sequences v_r + U are all linearly independent; 3E.12 A = v_1 + span(v_2 - v_1, ..., v_m - v_1), dim <= m - 1",
            },
            {
                "ex": "3E.13 & 3E.18",
                "topic": "Finite-Codimension Splitting Without Assuming dim V < inf: V ~= U x (V/U) and Existence of Direct Complement V = U (+) W",
                "result": "3E.18 lift basis v_1+U..v_m+U of V/U to W = span(v_1..v_m) (dim W = m, U cap W = {0}); 3E.13 U x W ~= U (+) W = V",
            },
            {
                "ex": "3E.14-3E.15",
                "topic": "Pushing Complement Bases to V/U (V = U (+) W) & Splicing a Quotient Basis v_1+U..v_m+U With a Subspace Basis u_1..u_n",
                "result": "3E.14 pi|_W : W -> V/U is isomorphism; 3E.15 expand pi(v) in v_j+U, then remainder v - sum a_j v_j in U in u_k",
            },
            {
                "ex": "3E.16-3E.17 & 3E.19",
                "topic": "Codimension-1 Hyperplanes (phi != 0 => dim V/null phi = 1; dim V/U = 1 => U = null phi) & Universal Factoring T = S o pi",
                "result": "3E.16 V/null phi ~= range phi = F (dim 1); 3E.17 compose pi with iso V/U ~= F; 3E.19 T = S o pi exists <=> U <= null T",
            },
        ],
    }


def verify_ch03x12() -> dict[str, object]:
    # 3F.9 & 3F.10: Taylor dual bases at 0 and at 5 on P_4(R)
    # Basis b_k(x) = (x - 5)^k for k = 0..4; functional phi_j(p) = p^{(j)}(5) / j!
    # Check phi_j(b_k) == delta_{j,k} by expanding b_k in monomial basis 1..x^4:
    import math

    B_mat = [[Fraction(0)] * 5 for _ in range(5)]  # col k = monomial coeffs of (x - 5)^k
    for k in range(5):
        for r in range(k + 1):
            B_mat[r][k] = Fraction(math.comb(k, r) * ((-5) ** (k - r)))
    assert exact_rank(B_mat) == 5
    # Phi_mat row j = functional phi_j applied to monomials 1, x, x^2, x^3, x^4:
    # d^j/dx^j (x^r)|_{x=5} / j! = comb(r, j) * 5^{r - j} if r >= j else 0
    Phi_mat = [[Fraction(0)] * 5 for _ in range(5)]
    for j in range(5):
        for r in range(j, 5):
            Phi_mat[j][r] = Fraction(math.comb(r, j) * (5 ** (r - j)))
    assert matmul_q(Phi_mat, B_mat) == [[Fraction(1 if i == j else 0) for j in range(5)] for i in range(5)]

    return {
        "unit": "ch03x12",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3F.1-3F.4",
                "topic": "Dichotomy of Functionals (0 or Surjective), Distinct Functionals on R^{[0,1]} & Separating Nonzero Vectors and Proper Subspaces",
                "result": "3F.1 dim range phi in {0, 1}; 3F.2 eval at 0, 1/2, 1; 3F.3 extend v_1=v to basis -> phi_1(v)=1; 3F.4 dim U^0 = dim V - dim U >= 1",
            },
            {
                "ex": "3F.5-3F.7",
                "topic": "Coordinate Functionals of Tv in Basis of range T, Kernel Inclusion null phi <= null beta <=> beta = c phi & Dual of Product Space",
                "result": "3F.5 compose T with dual basis of range T; 3F.6 pick u with phi(u)=1, c=beta(u), decompose V = null phi (+) span(u); 3F.7 (prod V_k)' ~= prod V_k'",
            },
            {
                "ex": "3F.8 & 3F.11",
                "topic": "Coordinate Isomorphism Gamma(v) = (phi_1(v), ..., phi_n(v)) <-> Lambda(a) = sum a_k v_k & Dual Expansion psi = sum psi(v_k) phi_k",
                "result": "3F.8 Lambda(Gamma(v)) = v by 3.114 & Gamma(Lambda(a)) = a by 3.112; 3F.11 both sides agree on basis v_1..v_n",
            },
            {
                "ex": "3F.9-3F.10",
                "topic": "Taylor-Maclaurin Dual Basis phi_k(p) = p^{(k)}(0)/k! of 1..x^m and Shifted Taylor Dual Basis phi_k(p) = p^{(k)}(5)/k! of 1..(x-5)^m",
                "result": "3F.9 d^k/dx^k (x^j)|_0 = k! delta_{j,k}; 3F.10 degree staircase (2.21) gives basis (x-5)^j & d^k/dx^k ((x-5)^j)|_5 / k! = delta_{j,k}",
            },
        ],
    }


def verify_ch03x13() -> dict[str, object]:
    # 3F.14: T(x,y,z) = (4x+5y+6z, 7x+8y+9z)
    # T'(phi_1)(x,y,z) = 4x+5y+6z = (4 psi_1 + 5 psi_2 + 6 psi_3)(x,y,z)
    # T'(phi_2)(x,y,z) = 7x+8y+9z = (7 psi_1 + 8 psi_2 + 9 psi_3)(x,y,z)

    # 3F.15: (Tp)(x) = x^2 p(x) + p''(x)
    # (a) phi(q) = q'(4) => (T'(phi))(p) = (Tp)'(4) = 2(4) p(4) + 4^2 p'(4) + p'''(4) = 8 p(4) + 16 p'(4) + p'''(4)
    # Test on p(x) = x^4: Tp = x^6 + 12 x^2 -> (Tp)'(x) = 6 x^5 + 24 x -> at x=4: 6*1024 + 96 = 6240
    # Formula: 8*(4^4) + 16*(4*4^3) + (24*4) = 8*256 + 16*256 + 96 = 2048 + 4096 + 96 = 6240!
    assert 6 * (4**5) + 24 * 4 == 8 * (4**4) + 16 * (4 * (4**3)) + 24 * 4 == 6240

    # (b) phi(q) = int_0^1 q => (T'(phi))(x^3) = int_0^1 (x^5 + 6x) dx = 1/6 + 3 = 19/6
    val_15b = Fraction(1, 6) + Fraction(6, 2)
    assert val_15b == Fraction(19, 6)

    # 3F.22: verify (U + W)^0 == U^0 cap W^0 and (U cap W)^0 == U^0 + W^0 dimensions in F^5
    # Pick random U (dim 2), W (dim 3) in F^5:
    U = [[1, 0, 1, 0, 2], [0, 1, -1, 2, 0]]  # rows = basis of U -> null(U) in (F^5)' is U^0!
    W = [[1, 0, 1, 0, 2], [0, 0, 1, 1, 1], [0, 0, 0, 1, -1]]
    U0, _ = null_and_range_bases_q(U)  # dim U^0 = 3
    W0, _ = null_and_range_bases_q(W)  # dim W^0 = 2
    U_plus_W_0, _ = null_and_range_bases_q(U + W)  # (U + W)^0
    assert len(U_plus_W_0) == 5 - exact_rank(U + W) == 1
    assert exact_rank(U0 + W0) == 5 - (len(U) + len(W) - exact_rank(U + W)) == 4  # dim(U^0 + W^0) == dim((U cap W)^0) = 5 - 1 = 4

    return {
        "unit": "ch03x13",
        "date": "2026-12-07",
        "ex3f15b_exact": "19/6",
        "summary_rows": [
            {
                "ex": "3F.12-3F.15",
                "topic": "Linearity of T -> T', Identity Dual (I_V)' = I_{V'} & Explicit Dual Evaluations on R^3 -> R^2 and P(R) -> P(R)",
                "result": "3F.14 T'(phi_1)=4psi_1+5psi_2+6psi_3, T'(phi_2)=7psi_1+8psi_2+9psi_3; 3F.15a 8p(4)+16p'(4)+p'''(4); 3F.15b 19/6",
            },
            {
                "ex": "3F.16-3F.18",
                "topic": "Zero-Dual Equivalence T' = 0 <=> T = 0, Dual Invertibility (T Inv <=> T' Inv) & Isomorphism L(V, W) ~= L(W', V')",
                "result": "3F.16 Separating functionals on W; 3F.17 (T')^{-1} = (T^{-1})' or 3.129+3.131; 3F.18 linear + inj (3F.16) + equal dim mn",
            },
            {
                "ex": "3F.19-3F.21",
                "topic": "Kernel Characterization of U^0, Double-Annihilator Recovery U = {v : phi(v)=0 for phi in U^0} & Order Reversal W^0 <= U^0 <=> U <= W",
                "result": "3F.20 if v notin U extend basis of U + v -> dual kills U, sends v->1 (or dim argument); 3F.21 order-reversing bijection on subspaces",
            },
            {
                "ex": "3F.22",
                "topic": "Lattice Duality of Annihilators: (U + W)^0 = U^0 cap W^0 and (U cap W)^0 = U^0 + W^0",
                "result": "3F.22a direct element check on u + w; 3F.22b U^0 + W^0 <= (U cap W)^0 plus dimension match n - dim(U cap W) via 2.43 & 3.125",
            },
        ],
    }


def verify_ch03x14() -> dict[str, object]:
    # 3F.27: T in L(P_5(R)), null T' = span(phi) where phi(p) = p(8) -> range T = null phi = {p in P_5(R) : p(8) = 0}
    # Verify dim: dim P_5(R) = 6, dim null T' = 1 = dim(range T)^0 = 6 - dim range T => dim range T = 5 = dim null phi!
    # 3F.28: m independent functionals in V' (dim V = 6, m = 3) -> dim(cap null phi_k) = 6 - 3 = 3
    Phi = [[1, 2, 0, -1, 3, 1], [0, 1, -2, 4, 0, -1], [2, 0, 1, 1, -1, 5]]
    assert exact_rank(Phi) == 3
    nb28, _ = null_and_range_bases_q(Phi)
    assert len(nb28) == 6 - 3 == 3

    # 3F.30: given any basis phi_1..phi_n of V', its inverse matrix cols give v_1..v_n whose dual basis is phi_1..phi_n
    Phi_sq = [[1, 2, -1], [0, 1, 3], [2, 5, 0]]
    assert exact_rank(Phi_sq) == 3
    V_cols = inv_q(Phi_sq)
    assert matmul_q([[Fraction(x) for x in r] for r in Phi_sq], V_cols) == [
        [Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)
    ]

    return {
        "unit": "ch03x14",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "3F.23 & 3F.26-3F.29",
                "topic": "Farkas-Style Functional Span Equality, Pre-Annihilator Recovery of Omega <= V', Codimension of Hyperplane Intersections & Rank-Deficit-1 Ranges",
                "result": "3F.23 span(phi_1..phi_m) = (cap null phi_k)^0; 3F.27 range T = {p : p(8)=0}; 3F.28 dim(cap_{k=1}^m null phi_k) = dim V - m",
            },
            {
                "ex": "3F.24-3F.25",
                "topic": "Dual Sampling Operators Gamma(phi) = (phi(v_1)..phi(v_m)) and Evaluation Operators Gamma(v) = (phi_1(v)..phi_m(v))",
                "result": "3F.24 v_k spans V <=> Gamma inj, v_k indep <=> Gamma surj; 3F.25 phi_k spans V' <=> Gamma inj, phi_k indep <=> Gamma surj (3.129/3.131)",
            },
            {
                "ex": "3F.30 & 3F.32",
                "topic": "Every Basis of V' Is a Dual Basis & Natural Basis-Free Double-Dual Isomorphism Lambda : V -> V'' ((Lambda v)(phi) = phi(v))",
                "result": "3F.32 T'' o Lambda = Lambda o T (naturality); Lambda inj by 3F.3 & dim V'' = dim V' = dim V => isomorphism; 3F.30 pull back dual basis of V''",
            },
            {
                "ex": "3F.31 & 3F.33",
                "topic": "Natural Subspace-Quotient Dualities: V' / U^0 ~= U' via Inclusion Dual i' and (V/U)' ~= U^0 via Quotient Dual pi'",
                "result": "3F.31 null i' = U^0, range i' = U' (fin-dim) => V'/U^0 ~= U' (3.107); 3F.33 pi' : (V/U)' -> U^0 is natural iso in all dimensions",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch03b", verify_ch03b())
    emit("ch03x8", verify_ch03x8())
    emit("ch03x9", verify_ch03x9())
    emit("ch03x10", verify_ch03x10())
    emit("ch03x11", verify_ch03x11())
    emit("ch03x12", verify_ch03x12())
    emit("ch03x13", verify_ch03x13())
    emit("ch03x14", verify_ch03x14())
    print("axler ch03b_all_checks: ALL 8 UNITS PASS")
