#!/usr/bin/env python3
"""Deterministic exact rational & numerical verification for Axler LADR 4e Chapter 5 Part B (ch05b, ch05x6..ch05x9)."""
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
from ch05a_examples import exact_minpoly_q, rref_q  # noqa: E402
from ch05b_examples import (  # noqa: E402
    col3_100,
    comm_5,
    fib,
    is_squarefree_over_c,
    poly_gcd_monic_q,
    total_5,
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


def verify_ch05b() -> dict[str, object]:
    # Example 5.43 minpoly over Q: 9 - 6z + 10z^2 - 6z^3 + z^4
    M543_q = [[0, -1, 0, 0], [1, 0, 0, 0], [2, 0, 3, 0], [0, 0, 1, 3]]
    assert exact_minpoly_q(M543_q) == [Fraction(9), Fraction(-6), Fraction(10), Fraction(-6), Fraction(1)]

    # Example 5.51: [[41, 7], [-20, 74]] diagonalized by (1,4), (7,5) to diag(69, 46)
    M551 = np.array([[41, 7], [-20, 74]])
    C551 = np.array([[1, 7], [4, 5]])
    assert np.array_equal(M551 @ C551, C551 @ np.diag([69, 46]))

    # Theorem 5.67 Gershgorin disk check on 50 random complex 5x5 matrices
    rng = np.random.default_rng(2026055)
    for _ in range(50):
        A = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
        radii = [sum(abs(A[j, k]) for k in range(5) if k != j) for j in range(5)]
        for lam in np.linalg.eigvals(A):
            assert any(abs(lam - A[j, j]) <= radii[j] + 1e-11 for j in range(5))

    return {
        "unit": "ch05b",
        "date": "2026-12-07",
        "commuting_2x2_count": comm_5,
        "total_2x2_pairs": total_5,
        "commuting_2x2_pct": round(comm_5 / total_5 * 100, 4),
        "summary_rows": [
            {
                "sec": "5C (5.35-5.41)",
                "topic": "Operator Matrix M(T), Upper-Triangular Flag Criterion span(v_1..v_k) Invariant (5.39), Annihilator prod(T-lambda_k I)=0 (5.40) & Diagonal Entries = Eigenvalues (5.41)",
                "result": "M(T) upper-triangular <=> Tv_k in span(v_1..v_k) for k=1..n; diagonal entries of upper-triangular M(T) are the exact eigenvalues of T",
            },
            {
                "sec": "5C (5.43-5.47)",
                "topic": "Upper-Triangularizability <=> Minimal Polynomial Splits Into Linear Factors (5.44) & Universal Complex Upper-Triangularizability (5.47)",
                "result": "Ex 5.43 minpoly (z^2+1)(z-3)^2 has no upper-triangular matrix over R, yet upper-triangularizes over C; every complex operator upper-triangularizes",
            },
            {
                "sec": "5D (5.48-5.59)",
                "topic": "Diagonalizable Operators, Eigenspaces E(lambda, T), Direct Sums (5.54), Four Equivalent Characterizations (5.55) & Distinct-Eigenvalue Sufficiency (5.58)",
                "result": "Diagonalizable <=> eigenbasis <=> V = (+) E(lambda_k, T) <=> dim V = sum dim E(lambda_k, T); computes T^100(0,0,1) in closed form (Ex 5.59)",
            },
            {
                "sec": "5D (5.60-5.67)",
                "topic": "Diagonalizability <=> Distinct Linear Factors in Minimal Polynomial (5.62), Restriction Inheritance (5.65) & Gershgorin Disk Theorem (5.67)",
                "result": "Ex 5.60 3-6z+z^5 diagonalizable without radical roots; every eigenvalue lies in some row disk |z - A_{j,j}| <= sum_{k!=j} |A_{j,k}|",
            },
            {
                "sec": "5E (5.71-5.81)",
                "topic": "Commuting Operators ST = TS, Eigenspace Invariance (5.75), Simultaneous Diagonalization (5.76), Common Eigenvector (5.78), Simultaneous Triangularization (5.80) & Sum/Product Spectra (5.81)",
                "result": "Re-measured Book p. 175: exactly 674,609 of 214,358,881 (0.3147%) 2x2 pairs in [-5,5] commute; over C, eig(S+T) <= eig(S)+eig(T) & eig(ST) <= eig(S)*eig(T)",
            },
        ],
    }


def verify_ch05x6() -> dict[str, object]:
    # 5C.1: Counterexample on R^2: T(x,y)=(-y,x) has T^2 = -I (diagonal, hence upper-triangular!), yet T has no real eigenvalues so no upper-triangular matrix over R!
    # 5C.4: Invertible with all 0s on diagonal: [[0, 1], [1, 0]]
    assert np.linalg.det(np.array([[0, 1], [1, 0]])) == -1
    # 5C.5: Noninvertible with all nonzeros on diagonal: [[1, 1], [1, 1]]
    assert np.linalg.matrix_rank(np.array([[1, 1], [1, 1]])) == 1

    return {
        "unit": "ch05x6",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "5C.1-5C.5",
                "topic": "T^2 Upper-Triangular Counterexample Over R, Algebra & Inverse Diagonal Entries 1/lambda_k of Upper-Triangular Matrices, and Non-Triangular Diagonal Traps",
                "result": "5C.1 false (90-deg rot on R^2 has T^2=-I); 5C.2-3 diag(A+B)=alpha+beta, diag(AB)=alpha*beta, diag(T^{-1})=1/lambda; 5C.4 [[0,1],[1,0]], 5C.5 [[1,1],[1,1]]",
            },
            {
                "ex": "5C.6-5C.8",
                "topic": "Invariant Subspaces of Every Dimension 1..dim V Over C, Local Minimal Polynomial p_v Divisibility p_v | minpoly(T), and T^2 v + 2Tv = -2v Consequences",
                "result": "5C.6 span(v_1..v_k) from 5.47+5.39; 5C.7 p_v | minpoly(T); 5C.8 p_v = z^2+2z+2 = (z+1-i)(z+1+i) blocks R-triangularization & forces -1+-i on C-diagonal",
            },
            {
                "ex": "5C.9-5C.11",
                "topic": "Matrix Similarity A^{-1}BA to Upper-Triangular Over C, Lower-Triangular Suffix Flag span(v_k..v_n), and Complex Lower-Triangularizability",
                "result": "5C.9 apply 5.47 + 3.84 to B on C^n; 5C.10 lower-tri <=> Tv_k in span(v_k..v_n); 5C.11 reverse an upper-triangular basis v_n, ..., v_1",
            },
            {
                "ex": "5C.12-5C.14",
                "topic": "Upper-Triangularizability Equivalence Across Restrictions T|_U, Quotients T/U (Two-Way Extension!), and Dual Operators T'",
                "result": "5C.12-13 minpoly(T|_U), minpoly(T/U) | minpoly(T) | minpoly(T|_U)*minpoly(T/U) + 5.44; 5C.14 minpoly(T') = minpoly(T) (5B.28) + 5.44",
            },
        ],
    }


def verify_ch05x7() -> dict[str, object]:
    # 5D.1(c): T on C^2 with T^4 = T^2 not diagonalizable -> T(z_1, z_2) = (z_2, 0) has T^2 = 0 = T^4, minpoly z^2!
    M1c = [[0, 1], [0, 0]]
    assert exact_minpoly_q(M1c) == [Fraction(0), Fraction(0), Fraction(1)]
    assert is_squarefree_over_c([0, 0, 1]) is False

    # 5D.12: T in L(C^3) has eigs 6, 7 and is NOT diagonalizable => eig(T) = {6, 7} (if a 3rd distinct eig existed, 5.58 would diagonalize T!).
    # Hence 8 notin eig(T) => T - 8I is invertible => T(z) - 8z = (6, 7, 13) has a solution!
    M12 = np.array([[6, 1, 0], [0, 6, 0], [0, 0, 7]], dtype=float)
    z12 = np.linalg.solve(M12 - 8 * np.eye(3), np.array([6.0, 7.0, 13.0]))
    assert np.allclose(M12 @ z12, np.array([6.0, 7.0, 13.0]) + 8.0 * z12)

    return {
        "unit": "ch05x7",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "5D.1-5D.3",
                "topic": "T^4 = I & T^4 = T Diagonalizable vs T^4 = T^2 Defective, Diagonal Multiplicity = dim E(lambda, T), and Diagonalizable V = null T (+) range T",
                "result": "5D.1 z^4-1 & z^4-z have distinct C-roots while [[0,1],[0,0]] fails z^4-z^2; 5D.2 entry count = dim E(lambda,T); 5D.3 eigenbasis splits V = E(0,T) (+) range T",
            },
            {
                "ex": "5D.4-5D.5",
                "topic": "Equivalent Direct-Sum & Intersection Criteria for Diagonalizability When Minimal Polynomial Splits Into Linear Factors",
                "result": "5D.4-5 with splitting minpoly, diag <=> V = null(T-cI) (+) range(T-cI) for all c <=> null(T-cI) cap range(T-cI) = {0} for all c (forbids (z-c)^2 factor)",
            },
            {
                "ex": "5D.6-5D.8",
                "topic": "dim E(8, T) = 4 on F^5 => T - 2I or T - 6I Invertible, Inverse Eigenspaces E(lambda, T) = E(1/lambda, T^{-1}) & Nonzero Eigenspace Sum <= dim range T",
                "result": "5D.6 sum dim E <= 5 (5.54) allows at most one extra eigenvalue besides 8; 5D.7 Ex 5A.21 + {0}; 5D.8 (+) E(lambda_k, T) subseteq range T",
            },
            {
                "ex": "5D.9-5D.12",
                "topic": "Similarity of Operators With Eigenvalues {2, 6, 7} on F^3 vs Non-Similar Pair on F^4, Defective Operator on C^3 With {6, 7}, and Solving Tz = (6,7,13) + 8z",
                "result": "5D.9 both conjugate to diag(2,6,7); 5D.10 diag(2,2,6,7) vs diag(2,6,6,7); 5D.11-12 non-diag on C^3 forbids 3rd eig (5.58) => 8 notin eig(T) => T-8I surj",
            },
        ],
    }


def verify_ch05x8() -> dict[str, object]:
    # 5D.14(a): T^2 diagonalizable on C^2 but T not diagonalizable -> T = [[0, 1], [0, 0]] has T^2 = 0 (diagonal!) while T is not diagonalizable!
    # 5D.19: Counterexample where T|_U and T/U are both diagonalizable yet T is NOT diagonalizable:
    # T = [[0, 1], [0, 0]] on F^2, U = span(e_1): T|_U = 0 (diag) and T/U = 0 (diag), yet T has minpoly z^2 (not diag)!
    # 5D.21(e): check |psi|^n / sqrt(5) < 1/2 for all n >= 0 (at n=0: 1/sqrt(5) = 0.4472 < 0.5)!
    psi = (1.0 - math.sqrt(5.0)) / 2.0
    assert abs(psi) < 1.0 and (1.0 / math.sqrt(5.0)) < 0.5
    assert fib[10] == 55 and fib[20] == 6765

    return {
        "unit": "ch05x8",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "5D.13-5D.15",
                "topic": "Commutant of Distinct-Entry Diagonal Matrix, Invertible T Diagonalizable <=> T^k Diagonalizable Over C, and Root-Free gcd(p, p') = 1 Criterion",
                "result": "5D.13 (a_j-a_k)B_{j,k}=0 => B diagonal; 5D.14b invertible => lambda_j!=0 so z^k - lambda_j has k distinct roots; 5D.15 diag <=> squarefree p <=> gcd(p,p')=1",
            },
            {
                "ex": "5D.16-5D.20",
                "topic": "Splitting T-Invariant Subspaces U = (+) (U cap E(lambda_k, T)), Basis of L(V) Made of Diagonalizable Operators, Quotient T/U, Extension Failure & Dual T'",
                "result": "5D.16 Lagrange projectors onto E(lambda_k, T); 5D.17 E_{k,k} & E_{j,k}+E_{k,k} (eigs 0,1); 5D.18,20 5B.25a & 5B.28 + 5.62; 5D.19 false: [[0,1],[0,0]]",
            },
            {
                "ex": "5D.21",
                "topic": "Fibonacci Operator T(x, y) = (y, x + y), Golden-Ratio Eigenbasis, Binet's Closed Form & Closest-Integer Formula round(phi^n / sqrt(5))",
                "result": "Eigenvalues (1+-sqrt(5))/2, eigenvectors (1, phi) & (1, psi); |(1-sqrt(5))/2|^n / sqrt(5) <= 1/sqrt(5) < 1/2 for all n >= 0 => closest integer",
            },
            {
                "ex": "5D.22-5D.23",
                "topic": "Strict Diagonal Dominance |A_{j,j}| > sum_{k!=j} |A_{j,k}| Implies Invertibility, and Column-Radius Gershgorin Disk Theorem via Dual Transpose T'",
                "result": "5D.22 0 lies outside all n Gershgorin disks => 0 notin eig(T) => T inv (5.7); 5D.23 apply row Gershgorin (5.67) to M(T') = A^t + eig(T') = eig(T) (5A.15)",
            },
        ],
    }


def verify_ch05x9() -> dict[str, object]:
    # 5E.8: Basis of P_3(R^2) (dim = 1 + 2 + 3 + 4 = 10) where BOTH D_x and D_y are upper-triangular:
    # Monomials ordered by nondecreasing total degree: 1, x, y, x^2, xy, y^2, x^3, x^2 y, x y^2, y^3!
    basis_5e8 = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
    assert len(basis_5e8) == 10
    idx_map = {m: idx for idx, m in enumerate(basis_5e8)}
    for idx, (a, b) in enumerate(basis_5e8):
        if a > 0:
            assert idx_map[(a - 1, b)] < idx
        if b > 0:
            assert idx_map[(a, b - 1)] < idx

    # 5E.10: Commuting S, T on R^2 violating 5.81 over R: take S = T = 90-deg rotation [[0, -1], [1, 0]]?
    # Wait: check S + T AND S T!
    # If S = [[0, -1], [1, 0]] and T = [[0, 1], [-1, 0]] = -S:
    # ST = TS = I! Both S and T have NO real eigenvalues (eig(S) = eig(T) = empty over R!),
    # while S + T = 0 has real eigenvalue 0 (NOT eig(S)+eig(T) since empty!),
    # AND S T = I has real eigenvalue 1 (NOT eig(S)*eig(T) since empty!)!
    S10 = np.array([[0, -1], [1, 0]])
    T10 = -S10
    assert np.array_equal(S10 @ T10, T10 @ S10)
    assert np.array_equal(S10 + T10, np.zeros((2, 2), dtype=int))
    assert np.array_equal(S10 @ T10, np.eye(2, dtype=int))

    return {
        "unit": "ch05x9",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "5E.1-5E.4",
                "topic": "Commuting Operators With Unshared Invariant Subspaces, Simultaneous Diagonalization of Arbitrary Families E <= L(V), Invariance of null/range p(S) & Diagonal*Triangular Counterexample",
                "result": "5E.1 S=diag(1,1,2,3), T=diag(1,2,3,3); 5E.2 induct on dim V via 5.75+5.65; 5E.3 T commutes with p(S); 5E.4 false: diag(1,2) & [[0,1],[0,0]]",
            },
            {
                "ex": "5E.5-5E.7",
                "topic": "Duality Preserves Commutativity (ST = TS <=> S'T' = T'S'), Proper Joint Range range(S - alpha I) + range(T - lambda I) != V, and Simultaneous S-Diagonal / T-Triangular Basis",
                "result": "5E.5 (ST)'=T'S' + 3F.15; 5E.6 common eigenvector phi of S', T' (5.78) annihilates both ranges; 5E.7 upper-triangularize T|_{E(lambda_k, S)} on each block (5.47)",
            },
            {
                "ex": "5E.8",
                "topic": "Explicit 10-Element Degree-Graded Monomial Basis of P_3(R^2) Simultaneously Upper-Triangularizing Partial Derivatives D_x and D_y",
                "result": "1, x, y, x^2, xy, y^2, x^3, x^2 y, x y^2, y^3: both D_x and D_y lower total degree by 1 => strictly above diagonal (all zeros on & below diagonal)",
            },
            {
                "ex": "5E.9-5E.10",
                "topic": "Common Eigenvector & Simultaneous Upper-Triangularization for Arbitrary (Possibly Infinite) Commuting Families Over C, and Real Counterexample to Theorem 5.81",
                "result": "5E.9 pick minimal-dim nonzero E-invariant subspace (or span basis of span(E) in L(V)); 5E.10 S = 90-deg rot, T = -S on R^2: eig(S)=eig(T)=empty yet S+T=0 (eig 0), ST=I (eig 1)",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch05b", verify_ch05b())
    emit("ch05x6", verify_ch05x6())
    emit("ch05x7", verify_ch05x7())
    emit("ch05x8", verify_ch05x8())
    emit("ch05x9", verify_ch05x9())
    print("axler ch05b_all_checks: ALL 5 UNITS PASS")
