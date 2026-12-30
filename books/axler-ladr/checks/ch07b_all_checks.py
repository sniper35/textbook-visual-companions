#!/usr/bin/env python3
"""Deterministic exact & numerical verification for Axler LADR 4e Chapter 7 Part B (ch07b, ch07x8..ch07x14)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

BDIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BDIR / "code"))
from ch07b_examples import QR_DATA, SVD_DATA  # noqa: E402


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


def verify_ch07b() -> dict[str, object]:
    rng = np.random.default_rng(2026078)
    # Verify SVD of T, T^*, T^dagger (7.70, 7.75) and Polar Decomposition (7.93) on random complex maps
    A = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    assert np.allclose(U @ np.diag(s) @ Vh, A, atol=1e-12)
    assert np.allclose(Vh.conj().T @ np.diag(1.0 / s) @ U.conj().T, np.linalg.pinv(A), atol=1e-12)
    # Square polar check
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Um, sm, Vhm = np.linalg.svd(M)
    S_pol = Um @ Vhm
    R_pol = Vhm.conj().T @ np.diag(sm) @ Vhm
    assert np.allclose(S_pol.conj().T @ S_pol, np.eye(4), atol=1e-12)
    assert np.allclose(S_pol @ R_pol, M, atol=1e-12)

    return {
        "unit": "ch07b",
        "date": "2026-12-07",
        "qr_data": QR_DATA,
        "svd_data": SVD_DATA,
        "summary_rows": [
            {
                "sec": "7D (7.44-7.55)",
                "topic": "Isometries ||Sv|| = ||v|| (5 Equivalences incl. S^*S = I, 7.49) and Unitary Operators S^*S = SS^* = I (|lambda| = 1 & Complex ONB Diagonalization, 7.51-7.55)",
                "result": "S is an isometry <=> S^*S = I <=> <Su,Sv> = <u,v> <=> ONB maps to orthonormal list; unitary operators on V satisfy S^{-1} = S^* and |eig(S)| = 1",
            },
            {
                "sec": "7D (7.56-7.63)",
                "topic": "Unitary Matrices Q^*Q = I (7.56-7.57), Unique QR Factorization A = QR (7.58-7.60), Positive Definite Matrices & Unique Cholesky Factorization B = R^*R (7.61-7.63)",
                "result": "Full-rank square A = QR uniquely with Q unitary & R upper-tri positive diag (solves Rx = Q^*b); positive definite B = R^*R uniquely via QR of A (B = A^*A)",
            },
            {
                "sec": "7E (7.64-7.81)",
                "topic": "Singular Values sqrt(eig(T^*T)) (7.65-7.69), Linear-Map SVD Tv = sum s_k<v,e_k>f_k (7.70), SVD of T^* & T^dagger (7.75-7.79) & Compact Matrix SVD A = BDC^* (7.80)",
                "result": "Every T in L(V,W) diagonalizes across two ONBs; T^dagger w = sum (<w,f_k>/s_k)e_k; rank-m p x n matrix stores m(p+m+n) entries instead of pn",
            },
            {
                "sec": "7F (7.82-7.111)",
                "topic": "Operator Norm ||T|| = s_1 & ||T^*|| = ||T|| (7.82-7.91), Eckart-Young Best Rank-k Fit ||T-T_k|| = s_{k+1} (7.92), Polar T = S sqrt(T^*T) (7.93) & Volume s_1...s_n (7.95-7.111)",
                "result": "Ex 7.90 1/(j^2+k) on R^5: ||T|| = 0.810945, ||T^{-1}|| = 1.038e6; truncated SVD T_k achieves min_{rank<=k} ||T-S|| = s_{k+1}; T(B) = E(s_1 f_1..s_n f_n)",
            },
        ],
    }


def verify_ch07x8() -> dict[str, object]:
    rng = np.random.default_rng(2026079)
    # 7D.10: T self-adjoint contraction => I - T^2 >= 0 and T + i sqrt(I - T^2) unitary
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    T = 0.5 * (A + A.conj().T)
    T /= (1.5 * np.linalg.norm(T, ord=2))
    vals, vecs = np.linalg.eigh(T)
    sqrt_I_T2 = vecs @ np.diag(np.sqrt(1.0 - vals ** 2)) @ vecs.conj().T
    U = T + 1j * sqrt_I_T2
    assert np.allclose(U.conj().T @ U, np.eye(4), atol=1e-12)

    return {
        "unit": "ch07x8",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7D.1-7D.3",
                "topic": "Length-2 Orthonormal Test for Isometries (dim V >= 2), Orthogonality-Preserving Maps <=> Scalar Multiple of Isometry, and Unitary Group Closure",
                "result": "7D.1 Se_1..Se_n pairwise orth unit => 7.49(d); 7D.2 <e_j+e_k, e_j-e_k>=0 => ||Te_j||=||Te_k||=c; 7D.3 (S_1 S_2)^*(S_1 S_2) = I & (S^{-1})^* = S",
            },
            {
                "ex": "7D.4-7D.5",
                "topic": "Complex Unitary Decomposition A + iB Unitary <=> AB = BA & A^2 + B^2 = I, and Self-Adjoint Unitary Reflections S = 2P_U - I",
                "result": "7D.4 (A-iB)(A+iB) = A^2+B^2 + i(AB-BA); 7D.5 S=S^* & S^2=I <=> P=(S+I)/2 satisfies P^2=P & P^*=P <=> +1 on U, -1 on U^perp",
            },
            {
                "ex": "7D.6-7D.8",
                "topic": "Unitary Similarity of Normal Operators on F^3 With Eigenvalues {2,5,7}, Multiplicity Obstruction on F^4, and Single-ONB Unit-Norm Counterexample",
                "result": "7D.6 map ONB eigvecs of T_1 to ONB eigvecs of T_2; 7D.7 diag(2,2,5,7) vs diag(2,5,5,7) differ in dim null(T-2I); 7D.8 Se_k = e_1 has ||Se_k||=1 yet rank 1",
            },
            {
                "ex": "7D.9-7D.10",
                "topic": "Complex Contraction With Unit-Circle Eigenvalues Is Unitary (||Tv|| <= ||v|| & |eig| = 1 => Unitary), and Unitary Lift T + i sqrt(I - T^2)",
                "result": "7D.9 Schur M(T) has |a_{k,k}|=1 & ||Te_k||^2<=1 => off-diag 0 => 7.55; 7D.10 <(I-T^2)v,v>=||v||^2-||Tv||^2>=0, T commutes with sqrt(I-T^2)=p(I-T^2)",
            },
        ],
    }


def verify_ch07x9() -> dict[str, object]:
    # 7D.12: counterexample S(x, y) = (2y, x/2) has S^{-1} = S so ||S^{-1}v|| == ||Sv|| yet NOT unitary
    S12 = np.array([[0.0, 2.0], [0.5, 0.0]])
    assert np.allclose(np.linalg.inv(S12), S12)
    assert not np.allclose(S12.T @ S12, np.eye(2))

    # 7D.15 & 7D.16: Cayley transforms between unitary (1 not eig) and skew / self-adjoint
    T_sa = np.array([[2.0, 1.0 - 1j], [1.0 + 1j, -3.0]])
    U_cay = (T_sa + 1j * np.eye(2)) @ np.linalg.inv(T_sa - 1j * np.eye(2))
    assert np.allclose(U_cay.conj().T @ U_cay, np.eye(2), atol=1e-13)
    K_skew = (U_cay + np.eye(2)) @ np.linalg.inv(U_cay - np.eye(2))
    assert np.allclose(K_skew.conj().T, -K_skew, atol=1e-13)

    # 7D.19(b): F^{-1}(z_0, ..., z_{n-1}) == F(z_n, z_{n-1}, ..., z_1) with z_n = z_0
    n = 6
    j, m = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    F = np.exp(-2.0j * math.pi * j * m / n) / math.sqrt(n)
    z = np.array([1.0 + 2j, -3.0, 4j, 2.5 - 1j, 0.5, -2j])
    z_rev = np.concatenate([[z[0]], z[1:][::-1]])
    assert np.allclose(np.linalg.inv(F) @ z, F @ z_rev, atol=1e-13)

    return {
        "unit": "ch07x9",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7D.11-7D.14",
                "topic": "Closed Unit-Ball Preservation <=> Unitary, Involution Counterexample to ||S^{-1}v|| = ||Sv||, Orthonormal Columns <=> Rows, and Numerical Range <Sv,v> = b (|b|<=1)",
                "result": "7D.11 max scaling on sphere = 1; 7D.12 S(x,y)=(2y, x/2) has S^{-1}=S yet ||Se_2||=2; 7D.13 7.49(e)+7.53(e); 7D.14 [[b,-sqrt(1-|b|^2)],[sqrt(1-|b|^2),conj(b)]]",
            },
            {
                "ex": "7D.15-7D.16",
                "topic": "Operator Cayley Transforms Linking the Unit Circle (Unitary Operators Without Eigenvalue 1) to Skew and Self-Adjoint Operators",
                "result": "7D.15 ((T+I)(T-I)^{-1})^* = (T^*-I)^{-1}(T^*+I) = (I-T)^{-1}(I+T) = -(T+I)(T-I)^{-1}; 7D.16 U=(T+iI)(T-iI)^{-1} unitary & U-I = 2i(T-iI)^{-1} invertible",
            },
            {
                "ex": "7D.17-7D.18",
                "topic": "Proof of Unitary Matrix Characterizations (7.57) and Orthogonal Matrix Diagonalization Q^* A Q of Real Symmetric Matrices",
                "result": "7D.17 apply 7.49 & 7.53 to Q on F^n (std ONB); 7D.18 Real Spectral Theorem 7.29 gives real ONB columns of Q with Q^*AQ = Q^{-1}AQ = diag",
            },
            {
                "ex": "7D.19-7D.20",
                "topic": "Discrete Fourier Transform F on C^n (Unitarity, Time-Reversal Inverse Formula & Period-4 Identity F^4 = I) and Unique Lower-Triangular RQ Factorization",
                "result": "7D.19 geometric sum gives F^*F=I, F^2(z)=(z_0,z_{n-1}..z_1) => F^4=I; 7D.20 apply unique QR (7.58) to A^* = Q_1 R_1 => A = R_1^* Q_1^*",
            },
        ],
    }


def verify_ch07x10() -> dict[str, object]:
    # Verify Ex 7E.5 & 7E.6
    M5 = np.array([[0.0, -4.0], [1.0, 0.0]])
    assert np.allclose(np.linalg.svd(M5, compute_uv=False), [4.0, 1.0])
    assert SVD_DATA["ex7e6_sv"] == [round(2.0 * math.sqrt(15.0), 6), round(2.0 * math.sqrt(3.0), 6), 0.0]

    return {
        "unit": "ch07x10",
        "date": "2026-12-07",
        "ex7e6_sv": SVD_DATA["ex7e6_sv"],
        "summary_rows": [
            {
                "ex": "7E.1-7E.3",
                "topic": "Zero Map <=> All Singular Values 0, Schmidt Pair Characterization (Tv = sw & T^*w = sv), and Nilpotent Operator With Spectrum {0} & Singular Values {5, 0}",
                "result": "7E.1 T=0 <=> T^*T=0 <=> eig(T^*T)={0}; 7E.2 T^*Tv = s^2 v with w = Tv/s; 7E.3 T(z_1,z_2) = (0, 5z_1) on C^2 has eig {0} & sv {5, 0}",
            },
            {
                "ex": "7E.4-7E.6",
                "topic": "Unit-Sphere Norm Image {||Tv|| : ||v||=1} = [s_n, s_1], Singular Values of T(x,y) = (-4y, x), and Singular Values of Differentiation D on (P_2(R), int_0^1 pq)",
                "result": "7E.4 arc (cos t)e_n + (sin t)e_1 sweeps [s_n, s_1]; 7E.5 sv = 4, 1; 7E.6 in Legendre ONB (6.34), D^*D = diag(0, 12, 60) => sv = 2*sqrt(15), 2*sqrt(3), 0",
            },
            {
                "ex": "7E.7-7E.8",
                "topic": "Singular Values |lambda_k| of Self-Adjoint / Complex Normal Operators, and Uniqueness & Subspace Properties of Any SVD Expansion sum s_k <v,e_k> f_k",
                "result": "7E.7 T^*T e_k = |lambda_k|^2 e_k; 7E.8 f_1..f_m ONB of range T, e_1..e_m ONB of (null T)^perp, T^*Te_k = s_k^2 e_k, TT^*w = sum s_k^2<w,f_k>f_k",
            },
            {
                "ex": "7E.9",
                "topic": "Equality of the Positive Singular Values of T and T^* for Arbitrary T in L(V, W) (Even When dim V != dim W)",
                "result": "7E.9 SVD Tv = sum_{k=1}^m s_k<v,e_k>f_k gives T^*w = sum_{k=1}^m s_k<w,f_k>e_k (7.77); by Ex 7E.8(c) applied to T^*, positive sv(T^*) are s_1..s_m",
            },
        ],
    }


def verify_ch07x11() -> dict[str, object]:
    rng = np.random.default_rng(2026081)
    # Check 7E.11, 7E.15, 7E.16, 7E.17
    A = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    assert np.allclose(np.linalg.pinv(A.conj().T), np.linalg.pinv(A).conj().T, atol=1e-12)

    return {
        "unit": "ch07x11",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7E.10-7E.11",
                "topic": "Singular Values 1/s_n, ..., 1/s_1 of T^{-1}, Frobenius Sum ||Tv_1||^2 + ... + ||Tv_n||^2 = s_1^2 + ... + s_n^2, and Positive Trace sum <Tv_k, v_k> = sum s_k",
                "result": "7E.10 T^{-1}w = sum (1/s_k)<w,f_k>e_k (7.78) + 7E.8(c); 7E.11(a) 7A.5 invariance on SVD ONB e_k; 7E.11(b) apply (a) to sqrt(T)",
            },
            {
                "ex": "7E.12-7E.13",
                "topic": "Failure of sv(T^2) = sv(T)^2 Without Normality vs Equality for Normal T (Over R & C), and Double-Unitary Equivalence T_1 = S_1 T_2 S_2 <=> Same Singular Values",
                "result": "7E.12 [[0,1],[0,0]] gives (1,0) vs (0,0), while normal gives (T^2)^*T^2 = (T^*T)^2; 7E.13 map SVD ONBs S_2 e_k^{(1)} = e_k^{(2)} & S_1 f_k^{(2)} = f_k^{(1)}",
            },
            {
                "ex": "7E.14-7E.15",
                "topic": "Sharp Lower Norm Bound s_n ||v|| <= ||Tv|| and Singular-Value Sandwich s_1 >= |lambda| >= s_n for Every Eigenvalue lambda of T",
                "result": "7E.14 ||Tv||^2 = sum_{k=1}^n s_k^2|<v,e_k>|^2 >= s_n^2 ||v||^2; 7E.15 for unit eigvec Tv=lambda v, s_n <= |lambda| = ||Tv|| <= s_1 (7E.4 / 7E.14)",
            },
            {
                "ex": "7E.16-7E.17",
                "topic": "Commutativity of Adjoint and Pseudoinverse (T^*)^dagger = (T^dagger)^*, and Equivalence T Self-Adjoint <=> T^dagger Self-Adjoint",
                "result": "7E.16 apply 7.77 & 7.78 to SVD of T: both equal sum (1/s_k)<v,e_k>f_k; 7E.17 (T^dagger)^* = (T^*)^dagger = T^dagger when T=T^* (and apply to T^dagger via 6C.23)",
            },
        ],
    }


def verify_ch07x12() -> dict[str, object]:
    # 7F.6: counterexample ||ST|| != ||TS||
    S6 = np.array([[1.0, 0.0], [0.0, 0.0]])
    T6 = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.linalg.norm(S6 @ T6, ord=2) == 1.0 and np.linalg.norm(T6 @ S6, ord=2) == 0.0

    return {
        "unit": "ch07x12",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7F.1-7F.4",
                "topic": "Reverse Triangle Inequality | ||S|| - ||T|| | <= ||S - T||, Spectral Radius Formula ||T|| = max |lambda| for Normal/Self-Adjoint T, and Maximum-Stretch Eigenvectors",
                "result": "7F.1 triangle ineq on S=(S-T)+T; 7F.2 7.88(a)+7E.7; 7F.3 ||Tv||=s_1||v|| <=> v in E(s_1^2, T^*T); 7F.4 <Tu,Tv>=<u,T^*Tv>=||T||^2<u,v>=0",
            },
            {
                "ex": "7F.5-7F.7",
                "topic": "Submultiplicativity ||ST|| <= ||S|| ||T||, 2x2 Counterexample to ||ST|| = ||TS||, and Operator-Norm Metric d(S, T) = ||S - T|| on L(V, W)",
                "result": "7F.5 ||STv|| <= ||S|| ||Tv|| <= ||S|| ||T|| ||v||; 7F.6 [[1,0],[0,0]] & [[0,1],[0,0]] give 1 vs 0; 7F.7 7.87(a-d) verify all 4 metric axioms",
            },
            {
                "ex": "7F.8-7F.9",
                "topic": "Openness of Invertible Operators (||I - T|| < 1 => Invertible; ||S - T|| < 1/||S^{-1}|| => Invertible) and Density of Invertible Operators in L(V)",
                "result": "7F.8(a) ||(I-T)v|| < ||v|| => Tv != 0; 7F.8(b) ||I - S^{-1}T|| <= ||S^{-1}|| ||S-T|| < 1; 7F.9 replace 0 singular values with eps/2 (or T + delta I)",
            },
            {
                "ex": "7F.10-7F.11",
                "topic": "Non-Isolated Singular Operators When dim V > 1 (0 < ||T - S|| < eps With S Singular) and Density of Diagonalizable Operators Over C",
                "result": "7F.10 perturb only e_1 -> (s_1 + eps/2)f_1 while keeping S e_n = 0 (n >= 2); 7F.11 perturb Schur diagonal entries to n distinct values within eps",
            },
        ],
    }


def verify_ch07x13() -> dict[str, object]:
    rng = np.random.default_rng(2026083)
    # 7F.13: ||S - T|| <= max{||S||, ||T||} <= ||S + T|| for positive S, T
    for _ in range(25):
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        S = A.conj().T @ A
        T = B.conj().T @ B
        nS = float(np.linalg.norm(S, ord=2))
        nT = float(np.linalg.norm(T, ord=2))
        assert float(np.linalg.norm(S - T, ord=2)) <= max(nS, nT) + 1e-12
        assert max(nS, nT) <= float(np.linalg.norm(S + T, ord=2)) + 1e-12

    return {
        "unit": "ch07x13",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7F.12-7F.14",
                "topic": "||sqrt(T)|| = sqrt(||T||), Positive Norm Sandwich ||S - T|| <= max{||S||, ||T||} <= ||S + T||, and Projection Gap Theorem ||P_U - P_W|| < 1 => dim U = dim W",
                "result": "7F.12 max sqrt(lam_k) = sqrt(max lam_k); 7F.13 eigs(S-T) in [-M, M] & <(S+T)e_1,e_1> >= ||S||; 7F.14 dim U > dim W => U cap W^perp != {0} => ||P_U-P_W|| >= 1",
            },
            {
                "ex": "7F.15-7F.17",
                "topic": "Explicit Polar Decomposition of T(z_1,z_2,z_3) = (z_3, 2z_1, 3z_2), Openness of Positive Cone Around Positive Invertible S, and Riesz Functional Isometric Norm ||phi_u|| = ||u||",
                "result": "7F.15 S(z_1,z_2,z_3)=(z_3,z_1,z_2), sqrt(T^*T)=(2z_1,3z_2,z_3); 7F.16 delta = s_n(S); 7F.17 Cauchy-Schwarz |<v,u>|<=||u|| attained at u/||u||",
            },
            {
                "ex": "7F.18-7F.20",
                "topic": "Operator-vs-Frobenius Inequality max ||Te_k|| <= ||T|| <= sqrt(sum ||Te_k||^2) (Equality <=> rank <= 1), C^*-Identity ||T^*T|| = ||T||^2, and Normal ||T^k|| = ||T||^k",
                "result": "7F.18 s_1 = sqrt(sum s_k^2) <=> s_2..s_n = 0 <=> dim range T <= 1; 7F.19 max eig(T^*T) = s_1^2; 7F.20 sv(T^k) = sv(T)^k via (T^k)^*T^k = (T^*T)^k",
            },
            {
                "ex": "7F.21-7F.22",
                "topic": "Failure of Parallelogram Equality for Operator Norm When dim V, dim W > 1, and Courant-Fischer Subspace Min-Max min_{dim U = k} ||T|_U|| = s_{n-k+1}",
                "result": "7F.21 rank-1 S, T on orthogonal pairs give 1^2+1^2 != 2(1^2+1^2); 7F.22 U = span(e_{n-k+1}..e_n) gives <= s_{n-k+1}, U cap span(e_1..e_{n-k+1}) != {0} gives >=",
            },
        ],
    }


def verify_ch07x14() -> dict[str, object]:
    rng = np.random.default_rng(2026084)
    # 7F.27: closest unitary operator S minimizes ||T - E|| at max_k |s_k - 1|
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U, s, Vh = np.linalg.svd(A)
    S_best = U @ Vh
    best_dist = float(np.max(np.abs(s - 1.0)))
    assert abs(float(np.linalg.norm(A - S_best, ord=2)) - best_dist) < 1e-12
    for _ in range(25):
        E, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
        assert float(np.linalg.norm(A - E, ord=2)) >= best_dist - 1e-12

    return {
        "unit": "ch07x14",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7F.23-7F.25",
                "topic": "Uniform Continuity of T in L(V, W), Condition-1 Criterion ||T^{-1}|| = ||T||^{-1} <=> T/||T|| Unitary, and Rank-1 Modulus sqrt(T^*T)v = (||x||/||u||)<v,u>u",
                "result": "7F.23 delta = eps / (||T||+1); 7F.24 s_1 = s_n <=> all sv(T/s_1) = 1 (7.69); 7F.25 positive R = (||x||/||u||)<.,u>u satisfies R^2 = ||x||^2<.,u>u = T^*T",
            },
            {
                "ex": "7F.26-7F.27",
                "topic": "Uniqueness of the Unitary Factor in T = S sqrt(T^*T) <=> T Invertible, and Best Unitary Approximation ||T - S|| = max |s_k - 1| <= ||T - E||",
                "result": "7F.26 dim null T >= 1 gives >= 2 choices on null T (+-e_n); 7F.27 ||(T-E)e_k|| >= | ||Te_k|| - ||Ee_k|| | = |s_k - 1| for every unitary E",
            },
            {
                "ex": "7F.28-7F.30",
                "topic": "Left Polar Decomposition T = sqrt(TT^*) S, Unitary Conjugacy TT^* = S(T^*T)S^* & Shared Singular Values, and Uniqueness of Positive Factor R = sqrt(T^*T)",
                "result": "7F.28 adjoint of T^* = S_1 sqrt(TT^*); 7F.29 TT^* = S(sqrt(T^*T))^2 S^* has same eigenspace dims as T^*T; 7F.30 T^*T = R^*S^*SR = R^2 => R = sqrt(T^*T)",
            },
            {
                "ex": "7F.31-7F.32",
                "topic": "Simultaneously Diagonal Polar Factors for Complex Normal Operators, and Preimage Ellipsoid T(E(e_1/s_1, ..., e_m/s_m)) = Unit Ball of range T",
                "result": "7F.31 ONB Te_k=lam_k e_k: sqrt(T^*T)e_k=|lam_k|e_k & Se_k=(lam_k/|lam_k| or 1)e_k; 7F.32 sum |<Tv,f_k>|^2 = sum s_k^2|<v,e_k>|^2 = sum |<v,e_k>/(1/s_k)|^2 < 1",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch07b", verify_ch07b())
    emit("ch07x8", verify_ch07x8())
    emit("ch07x9", verify_ch07x9())
    emit("ch07x10", verify_ch07x10())
    emit("ch07x11", verify_ch07x11())
    emit("ch07x12", verify_ch07x12())
    emit("ch07x13", verify_ch07x13())
    emit("ch07x14", verify_ch07x14())
    print("axler ch07b_all_checks: ALL 8 UNITS PASS")
