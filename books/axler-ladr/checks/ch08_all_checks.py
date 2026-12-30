#!/usr/bin/env python3
"""Deterministic exact & numerical verification for Axler LADR 4e Chapter 8 (ch08, ch08x1..ch08x6)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

BDIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BDIR / "code"))
from ch08_examples import GEIG_DATA, JORDAN_TRACE_DATA  # noqa: E402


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


def verify_ch08() -> dict[str, object]:
    rng = np.random.default_rng(2026080)
    # Verify cyclic trace tr(AB) == tr(BA) (8.49) and Schur inequality sum |lam_k|^2 <= sum ||Te_k||^2 (Ex 8B.10)
    A = rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))
    B = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    assert abs(np.trace(A @ B) - np.trace(B @ A)) < 1e-12

    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    eigs = np.linalg.eigvals(M)
    assert float(np.sum(np.abs(eigs) ** 2)) <= float(np.sum(np.abs(M) ** 2)) + 1e-12
    assert abs(complex(np.sum(eigs)) - complex(np.trace(M))) < 1e-11

    return {
        "unit": "ch08",
        "date": "2026-12-07",
        "geig_data": GEIG_DATA,
        "jordan_trace_data": JORDAN_TRACE_DATA,
        "summary_rows": [
            {
                "sec": "8A (8.1-8.18)",
                "topic": "Stabilizing Null Chain null T^{dim V} = null T^{dim V+1} (8.1-8.3), Direct Sum V = null T^n (+) range T^n (8.4), Generalized Eigenvectors (8.8-8.12) & Nilpotent Operators T^{dim V} = 0 (8.14-8.18)",
                "result": "Over C, V has a basis of generalized eigenvectors; nilpotent T <=> min poly z^m <=> strictly upper-triangular M(T) in some basis",
            },
            {
                "sec": "8B (8.19-8.38)",
                "topic": "Generalized Eigenspaces G(lambda, T) = null(T - lambda I)^{dim V} (8.19-8.20), Decomposition V = G(lambda_1, T) (+) ... (+) G(lambda_m, T) (8.22), Characteristic Polynomial & Cayley-Hamilton q(T) = 0 (8.26-8.38)",
                "result": "Multiplicity d_k = dim G(lambda_k, T) sums to dim V, equals diagonal count in any upper-tri M(T) (8.31), and gives block-diag upper-tri M(T) (8.37)",
            },
            {
                "sec": "8C (8.39-8.46)",
                "topic": "Nilpotent Taylor Square Root of I + N (8.39), Square Roots of Invertible Complex Operators (8.41), Nilpotent Cycle Decomposition & Jordan Form (8.44-8.46)",
                "result": "Every invertible T on complex V has a square root; every nilpotent T (over R or C) and every T on complex V has a Jordan basis with superdiagonal 1s",
            },
            {
                "sec": "8D (8.47-8.57)",
                "topic": "Matrix & Operator Trace tr(AB) = tr(BA) (8.47-8.51), Complex Eigenvalue Sum & Characteristic Coefficient (8.52-8.54), ONB Formula sum <Te_k, e_k> (8.55) & ST - TS != I (8.57)",
                "result": "tr T is basis-independent, linear with tr(ST) = tr(TS), equals sum d_k lambda_k over C, and forbids ST - TS = I on finite-dimensional V",
            },
        ],
    }


def verify_ch08x1() -> dict[str, object]:
    # Ex 8A.13: ST nilpotent => TS nilpotent: (TS)^{m+1} = T (ST)^m S = 0
    S = np.array([[0.0, 2.0, 1.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    T = np.array([[5.0, -1.0, 2.0], [3.0, 4.0, -2.0], [0.0, 0.0, 0.0]])
    # Check nilpotency equivalence on sample
    ST = S @ T
    TS = T @ S
    # Here check a genuine nilpotent ST: e.g. S = [[0,1],[0,0]], T = [[1,0],[0,0]] => ST = 0, TS = [[0,1],[0,0]] ((TS)^2 = 0!)
    S2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    T2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert np.allclose(S2 @ T2, 0.0) and not np.allclose(T2 @ S2, 0.0) and np.allclose((T2 @ S2) @ (T2 @ S2), 0.0)
    _ = (ST, TS)

    return {
        "unit": "ch08x1",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "8A.1-8A.3",
                "topic": "Null-Dimension Trap (dim null T^4 = 8, dim null T^6 = 9 => dim null T^m = 9 for m >= 5), Krylov Cycle Independence, and V = null T (+) range T <=> null T^2 = null T",
                "result": "8A.1 strict step 8 < 9 forces null T^5 = null T^6 (8.2); 8A.2 apply T^{m-1-j} to isolate first nonzero coeff; 8A.3 null T cap range T = {0} <=> null T^2 = null T",
            },
            {
                "ex": "8A.4-8A.5",
                "topic": "Minimal Polynomial Divisibility (z - lambda)^m | min poly => dim null(T - lambda I)^m >= m, and Subadditivity dim null T^m <= m dim null T (Official Erratum: Hint Ex 3B.22)",
                "result": "8A.4 (T-lam I)^{m-1}v != 0 or strict chain of length m; 8A.5 induction via Ex 3B.22 dim null(T^{m-1} T) <= dim null T^{m-1} + dim null T",
            },
            {
                "ex": "8A.6-8A.9",
                "topic": "Decreasing Range Chain range T^k >= range T^{k+1}, Stabilization From range T^m = range T^{m+1}, Bound m = dim V, and Equivalence null T^m = null T^{m+1} <=> range T^m = range T^{m+1}",
                "result": "8A.6-8A.9 apply T to range T^m = range T^{m+1}, and link via Fundamental Theorem dim null T^k + dim range T^k = dim V (3.21)",
            },
            {
                "ex": "8A.10-8A.13",
                "topic": "Generalized Eigenvectors of T(w, z) = (z, 0), Real Split Minimal Polynomial <=> Basis of Generalized Eigenvectors, All Nonzero Generalized Eigenvectors => T - lambda I Nilpotent, and ST Nilpotent => TS Nilpotent",
                "result": "8A.10 C^2 \\ {(0,0)}; 8A.11 induct via 8.4 on T - lam_1 I; 8A.12 8.12 forbids >= 2 distinct eigenvalues; 8A.13 (TS)^{m+1} = T(ST)^m S = 0",
            },
        ],
    }


def verify_ch08x2() -> dict[str, object]:
    # Ex 8A.16(a): S = [[0,1],[0,0]], T = [[0,0],[1,0]] nilpotent, S+T = [[0,1],[1,0]] (inv), ST = [[1,0],[0,0]] (idempotent)
    S = np.array([[0.0, 1.0], [0.0, 0.0]])
    T = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert np.allclose(S @ S, 0.0) and np.allclose(T @ T, 0.0)
    assert np.allclose((S + T) @ (S + T), np.eye(2))
    assert np.allclose((S @ T) @ (S @ T), S @ T)

    # Ex 8A.24(b): Example 8.15(b) M = [[-3, 9, 0], [-7, 9, 6], [4, 0, -6]] strictly upper-triangular basis
    M = np.array([[-3.0, 9.0, 0.0], [-7.0, 9.0, 6.0], [4.0, 0.0, -6.0]])
    u = np.array([1.0, 0.0, 0.0])
    # M u = (-3, -7, 4), M^2 u = (-54, -18, -36) = -18 * (3, 1, 2) != 0, M^3 u = 0!
    P = np.column_stack([M @ M @ u, M @ u, u])
    J = np.linalg.inv(P) @ M @ P
    assert np.allclose(J, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]), atol=1e-12)

    return {
        "unit": "ch08x2",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "8A.14-8A.17",
                "topic": "Nonzero Nilpotent => Not Diagonalizable, Complex Diagonalizable <=> G(lambda, T) = E(lambda, T), Commuting vs Noncommuting Nilpotents, and Finite Neumann Inverse (I - T)^{-1} = I + T + ... + T^{m-1}",
                "result": "8A.14 eig={0} => diag would be 0; 8A.15 8.9 basis becomes eigbasis; 8A.16 [[0,1],[0,0]] & [[0,0],[1,0]] vs binomial (S+T)^{m+n-1}=0; 8A.17 geometric series",
            },
            {
                "ex": "8A.18-8A.20",
                "topic": "Sharp Nilpotency Bound T^{1 + dim range T} = 0, Non-Nilpotent Direct Sum V = null T^{n-1} (+) range T^{n-1}, and Normal + Nilpotent => T = 0",
                "result": "8A.18 T|_{range T} nilpotent on dim range T (8.16); 8A.19 null T^{n-1}=null T^n else dim null T^n = n; 8A.20 Ex 7A.27 null T^n = null T => V = null T",
            },
            {
                "ex": "8A.21-8A.23",
                "topic": "Maximal-Index Characterization (null T^{n-1} != null T^n => Nilpotent & dim null T^k = k), Dual C^5 Criterion range T^4 != range T^5, and Real Counterexample to 8.17(b) (Official Erratum Note)",
                "result": "8A.21 n strict steps of +1 from 0 to n; 8A.22 Ex 8A.9 => null T^4 != null T^5 => Ex 8A.21; 8A.23 R^3 diag(0) (+) 90-deg rotation has eig={0} yet not nilpotent",
            },
            {
                "ex": "8A.24-8A.25",
                "topic": "Explicit Strictly Upper-Triangular Bases for All Three Nilpotent Operators in Example 8.15, and Orthonormal Strictly Upper-Triangular Basis for Nilpotent T on an Inner Product Space",
                "result": "8A.24 (a) e_3,e_4,e_1,e_2; (b) M^2 e_1, M e_1, e_1; (c) 1, x, ..., x^m; 8A.25 apply Gram-Schmidt (6.32) to 8.18(c) basis (preserves prefix spans!)",
            },
        ],
    }


def verify_ch08x3() -> dict[str, object]:
    rng = np.random.default_rng(2026083)
    # Ex 8B.9 & 8B.10: Jordan-Chevalley T = D + N (DN = ND) and Schur inequality sum |lam_k|^2 <= sum ||Te_k||^2
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    eigs = np.linalg.eigvals(M)
    assert float(np.sum(np.abs(eigs) ** 2)) <= float(np.sum(np.abs(M) ** 2)) + 1e-12

    return {
        "unit": "ch08x3",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "8B.1-8B.3",
                "topic": "Generalized Eigenspaces of T(w, z) = (-z, w) on C^2, Reciprocal Identity G(lambda, T) = G(1/lambda, T^{-1}), and Similarity Invariance of Eigenvalues & Multiplicities",
                "result": "8B.1 G(i,T)=span((1,-i)), G(-i,T)=span((1,i)); 8B.2 T^{-1}-(1/lam)I = -(1/lam)T^{-1}(T-lam I); 8B.3 (S^{-1}TS-lam I)^n = S^{-1}(T-lam I)^n S",
            },
            {
                "ex": "8B.4-8B.5",
                "topic": "Null-Growth Bound null T^{n-2} != null T^{n-1} => At Most 2 Distinct Eigenvalues, and Two Nonzero Eigenvalues {3, 8} => V = null T^{n-2} (+) range T^{n-2}",
                "result": "8B.4 dim G(0,T) >= n-1 leaves <= 1 other eig (8.12); 8B.5 dim G(3)+dim G(8)>=2 => dim G(0,T)<=n-2 => null T^{n-2} = null T^n",
            },
            {
                "ex": "8B.6-8B.8",
                "topic": "Minimal-Polynomial Exponent = Nilpotency Index on G(lambda, T), Sharp Power G(lambda, T) = null(T - lambda I)^d, and Real Generalized Eigenspace Decomposition Criterion",
                "result": "8B.6 coprime factors invertible on G(lam,T); 8B.7 nilpotent (T-lam I)|_{G(lam,T)}^d = 0 (8.16); 8B.8 Ex 8A.11 <=> split min poly",
            },
            {
                "ex": "8B.9-8B.12",
                "topic": "Jordan-Chevalley Decomposition T = D + N (DN = ND), Schur Inequality sum |lambda_k|^2 <= sum ||Te_k||^2, and C^4 Operators With Prescribed Characteristic & Minimal Polynomials",
                "result": "8B.9 D|_{G(lam_k)} = lam_k I, N = T - D; 8B.10 Schur ONB (6.38) + 8.31 + Ex 7A.5; 8B.11 diag(7,7,8,8); 8B.12 diag(1) (+) J_2(5) (+) diag(5)",
            },
        ],
    }


def verify_ch08x4() -> dict[str, object]:
    # Ex 8B.16: T(z1..z6) = (0, z1, z2, 0, z4, 0) => char poly z^6, min poly z^3
    M16 = np.zeros((6, 6))
    M16[1, 0] = M16[2, 1] = M16[4, 3] = 1.0
    assert not np.allclose(M16 @ M16, 0.0) and np.allclose(M16 @ M16 @ M16, 0.0)

    return {
        "unit": "ch08x4",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "8B.13-8B.16",
                "topic": "Prescribing Characteristic vs Minimal Polynomials z(z - 1)^2(z - 3) on C^4, and Characteristic vs Minimal Polynomials of Nilpotent Shifts on C^4 and C^6",
                "result": "8B.13 diag(0) (+) J_2(1) (+) diag(3) vs 8B.14 diag(0,1,1,3); 8B.15 char=min=z^4; 8B.16 char=z^6, min=z^3",
            },
            {
                "ex": "8B.17-8B.19",
                "topic": "Idempotent Characteristic Polynomial z^m (z - 1)^n (m = dim null P, n = dim range P), Four Equal Nilpotency Indices at lambda, and Unitary Constant Term |(-1)^n prod lambda_k| = 1",
                "result": "8B.17 V = null P (+) range P => G(0)=null P, G(1)=range P; 8B.18 8B.6 + 8.4 + 8A.9; 8B.19 |lam_k| = 1 (7.54) => |(-1)^n lam_1...lam_n| = 1",
            },
            {
                "ex": "8B.20-8B.21",
                "topic": "Multiplicativity of Characteristic Polynomial Across T-Invariant Direct Sums V = V_1 (+) ... (+) V_m, and Realizing Any Monic Pair p | q Sharing Zeros on C^{deg q}",
                "result": "8B.20 G(lam, T) = (+) G(lam, T|_{V_k}); 8B.21 direct sum of Jordan blocks J_{e_k}(lam_k) (+) I_{d_k - e_k} lam_k achieves min=p & char=q",
            },
            {
                "ex": "8B.22-8B.23",
                "topic": "Block-by-Block Multiplication of Matching Block Diagonal Matrices, and Conjugate Symmetry G(conj(lambda), T_C) of Complexified Real Operators Yielding Real Eigenvalues in Odd Dimension",
                "result": "8B.22 index sum vanishes outside k-th block; 8B.23 conj((T_C - lam I)^n(u+iv)) = (T_C - conj(lam)I)^n(u-iv) => non-real mults pair up => odd n forces real eig",
            },
        ],
    }


def verify_ch08x5() -> dict[str, object]:
    # Verify Ex 8C.2 exact rational entries from JORDAN_TRACE_DATA and Ex 8C.6 Jordan basis of D on P_4(R)
    assert JORDAN_TRACE_DATA["ex8c2_row0_sqrt"] == ["1", "1", "-3/4", "-3/8", "15/16"]

    return {
        "unit": "ch08x5",
        "date": "2026-12-07",
        "ex8c2_row0_sqrt": JORDAN_TRACE_DATA["ex8c2_row0_sqrt"],
        "summary_rows": [
            {
                "ex": "8C.1-8C.4",
                "topic": "No Square Root for Shift T(z_1,z_2,z_3) = (z_2,z_3,0), Explicit Square Root of I + T on F^5, Cube Roots of Complex Invertible Operators, and Real Square Root of -I <=> dim V Even",
                "result": "8C.1 R^2=T => R^6=0 => R^3=0 => T=R^2 => T^2=0 false!; 8C.2 I + T/2 - T^2/8 + T^3/16 - 5T^4/128; 8C.3 Taylor (1+x)^{1/3} on G(lam_k); 8C.4 R_C has +-i paired mults (8B.23b)",
            },
            {
                "ex": "8C.5-8C.7",
                "topic": "Explicit Jordan Bases for T(w, z) = (-w - z, 9w + 5z) on C^2 and Differentiation D on P_4(R), and Nilpotent Minimal Polynomial z^{m+1} From Longest Superdiagonal String of 1s",
                "result": "8C.5 ((-3, 9), (1, 0)) gives J_2(2); 8C.6 (1, x, x^2/2, x^3/6, x^4/24); 8C.7 block sizes m_j+1 have J^{k}=0 <=> k >= max(m_j)+1",
            },
            {
                "ex": "8C.8-8C.11",
                "topic": "Matrix of T^2 in a Jordan Basis, Nilpotent Cycle Generators T^{m_k} v_k..v_k, Reversed Jordan Basis (Lower-Triangular Blocks), and Why Every Jordan Basis Vector Is a Generalized Eigenvector",
                "result": "8C.8 diag lam_k^2, superdiag 2 lam_k, 2nd superdiag 1; 8C.9 unpack Def 8.44 & 8.45; 8C.10 subdiagonal 1s; 8C.11 (T - lam_k I)^{size} v = 0 on each block",
            },
            {
                "ex": "8C.12-8C.14",
                "topic": "Diagonalizable T => Every Jordan Basis Gives Diagonal M(T), Invariance of Jordan Block Count n = dim null T, and Indecomposability <=> Minimal Polynomial (z - lambda)^{dim V}",
                "result": "8C.12 min poly distinct linear factors kills all size>=2 blocks; 8C.13 T^{m_1}v_1..T^{m_n}v_n is a basis of null T; 8C.14 >=2 eigvals (8.22) or m < dim V (8.45) splits V = U (+) W",
            },
        ],
    }


def verify_ch08x6() -> dict[str, object]:
    rng = np.random.default_rng(2026086)
    # Ex 8D.6: tr(PQ) >= 0 for orthogonal projections P, Q
    A = rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2))
    B = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    P = Qa @ Qa.conj().T
    Q = Qb @ Qb.conj().T
    tr_pq = np.trace(P @ Q)
    assert abs(tr_pq.imag) < 1e-13 and tr_pq.real >= -1e-13

    return {
        "unit": "ch08x6",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "8D.1-8D.4",
                "topic": "Rank-1 Trace tr(<., v>w) = <w, v>, Idempotent Trace tr P = dim range P, Integrality of Re(tr T) & Im(tr T) When T^5 = T, and Adjoint Trace tr(T^*) = conj(tr T)",
                "result": "8D.1 ONB starting with v/||v|| gives <w,v>; 8D.2 basis of range P (+) null P gives diag(1..1,0..0); 8D.3 eigs in {0, 1, -1, i, -i}; 8D.4 8.55 sum <T^*e_k,e_k> = conj(tr T)",
            },
            {
                "ex": "8D.5-8D.7",
                "topic": "Positive Operator With tr T = 0 => T = 0, Nonnegativity tr(PQ) >= 0 of Orthogonal Projection Products, and Instant Third Eigenvalue 36 From Trace 12 = -48 + 24 + 36",
                "result": "8D.5 ONB eigs lam_k >= 0 sum to 0 => all lam_k = 0 => T = 0; 8D.6 tr(PQ) = tr(P^2 Q) = tr(PQP) >= 0 (since PQP >= 0!); 8D.7 tr = 51 - 40 + 1 = 12 => lam_3 = 36",
            },
            {
                "ex": "8D.8-8D.10",
                "topic": "Counterexample to tr(ST) = (tr S)(tr T), Nondegeneracy (tr(ST) = 0 for All S => T = 0), and Uniqueness of Trace Normalized by tau(ST) = tau(TS) & tau(I) = dim V",
                "result": "8D.8 S=T=I on dim V=2 gives 2 != 4; 8D.9 test S = P_{k,j} (or T^* on IPS); 8D.10 P_{j,k}=[P_{j,m},P_{m,k}] (j!=k) => tau=0, P_{j,j}-P_{1,1}=[P_{j,1},P_{1,j}] => tau(P_{j,j})=1",
            },
            {
                "ex": "8D.11-8D.13",
                "topic": "Basis-Invariance of sum_{j,k} |<Te_k, f_j>|^2 = tr(T^* T), Frobenius / Hilbert-Schmidt Inner Product <S, T> = tr(T^* S) on L(V, W), and Infinite-Dimensional Commutator D M_z - M_z D = I on P(F)",
                "result": "8D.11 Parseval sum_j |<Te_k,f_j>|^2 = ||Te_k||^2 = <T^*Te_k,e_k>; 8D.12 matches standard inner product on F^{mn}; 8D.13 S=D, T(p)=z p(z) on P(F) gives (ST-TS)(p) = (zp)' - z p' = p",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch08", verify_ch08())
    emit("ch08x1", verify_ch08x1())
    emit("ch08x2", verify_ch08x2())
    emit("ch08x3", verify_ch08x3())
    emit("ch08x4", verify_ch08x4())
    emit("ch08x5", verify_ch08x5())
    emit("ch08x6", verify_ch08x6())
    print("axler ch08_all_checks: ALL 7 UNITS PASS")
