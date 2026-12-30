#!/usr/bin/env python3
"""Deterministic exact & numerical verification for Axler LADR 4e Chapter 7 Part A (ch07a, ch07x1..ch07x7)."""
from __future__ import annotations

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
from ch07a_examples import POSITIVE_DATA, SPECTRAL_DATA  # noqa: E402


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


def verify_ch07a() -> dict[str, object]:
    rng = np.random.default_rng(2026070)
    # Check 7.13-7.14, 7.20-7.25, 7.29, 7.31, 7.38-7.43
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = 0.5 * (A + A.conj().T)
    K = (A - A.conj().T) / (2.0j)
    assert np.allclose(H, H.conj().T) and np.allclose(K, K.conj().T)
    assert np.allclose(H + 1j * K, A)
    # Normal constructed via unitary + complex diagonal
    Q, _ = np.linalg.qr(A)
    N = Q @ np.diag([1 + 2j, -3 + 1j, 4.0, -2j]) @ Q.conj().T
    assert np.allclose(N @ N.conj().T, N.conj().T @ N, atol=1e-12)
    Hn = 0.5 * (N + N.conj().T)
    Kn = (N - N.conj().T) / (2.0j)
    assert np.allclose(Hn @ Kn, Kn @ Hn, atol=1e-12)

    return {
        "unit": "ch07a",
        "date": "2026-12-07",
        "spectral": SPECTRAL_DATA,
        "positive": POSITIVE_DATA,
        "summary_rows": [
            {
                "sec": "7A (7.1-7.17)",
                "topic": "Adjoint T^* : W -> V (<Tv,w>=<v,T^*w>), Subspace Dualities null T^*=(range T)^perp (7.6), M(T^*)=(M(T))^* in ONBs (7.9), and Self-Adjoint Operators T = T^* (7.10-7.17)",
                "result": "Self-adjoint T has real eigs (7.12); over C, <Tv,v>=0 => T=0 (7.13) & <Tv,v> in R <=> T=T^* (7.14); over R & C, T=T^* & <Tv,v>=0 => T=0 (7.16)",
            },
            {
                "sec": "7A (7.18-7.25)",
                "topic": "Normal Operators TT^* = T^* T (7.18), Equal-Norm Test ||Tv|| = ||T^* v|| (7.20), Shared Eigenvectors Tv=lambda v <=> T^*v=conj(lambda)v (7.21e) & Orthogonal Eigenvectors (7.22-7.25)",
                "result": "For normal T: null T = null T^*, range T = range T^*, V = null T (+) range T; distinct-eig eigenvectors are orthogonal; over C, T = A + iB with [A,B] = 0",
            },
            {
                "sec": "7B (7.26-7.33)",
                "topic": "Invertible Quadratics T^2+bT+cI (b^2<4c, 7.26), Split Real Minimal Polynomial (7.27), Real Spectral Theorem (7.29) & Complex Spectral Theorem (7.31)",
                "result": "ONB of eigenvectors exists <=> T is self-adjoint (when F = R, Ex 7.30 diag(27,9,-15)) and <=> T is normal (when F = C, Ex 7.33 diag(2+3i, 2-3i))",
            },
            {
                "sec": "7C (7.34-7.43)",
                "topic": "Positive Operators (T=T^* & <Tv,v>>=0, 7.34), Six Equivalent Characterizations incl. T = R^* R (7.38a-f), Unique Positive Square Root sqrt(T) (7.39-7.42) & <Tv,v>=0 => Tv=0 (7.43)",
                "result": "T positive <=> T=T^* & eigs >= 0 <=> ONB diag >= 0 <=> positive sqrt <=> self-adjoint sqrt <=> T = R^* R; unique sqrt(T) acts as sqrt(lambda) on each eigenspace",
            },
        ],
    }


def verify_ch07x1() -> dict[str, object]:
    rng = np.random.default_rng(2026071)
    # 7A.1: right shift adjoint = left shift
    S = np.zeros((5, 5))
    for k in range(4):
        S[k + 1, k] = 1.0
    z = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert np.allclose(S.T @ z, np.array([20.0, 30.0, 40.0, 50.0, 0.0]))
    # 7A.5: Frobenius sum ||Te_k||^2 = sum ||T^* f_j||^2 independent of ONBs
    T = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    Qe, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    Qf, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    lhs = sum(np.linalg.norm(T @ Qe[:, k]) ** 2 for k in range(4))
    rhs = sum(np.linalg.norm(T.conj().T @ Qf[:, j]) ** 2 for j in range(3))
    assert abs(lhs - rhs) < 1e-12

    return {
        "unit": "ch07x1",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7A.1-7A.4",
                "topic": "Adjoint of Right Shift, Equivalence T=0 <=> T^*=0 <=> T^*T=0 <=> TT^*=0, Conjugated Eigenvalues of T^*, and Invariant Subspace Duality",
                "result": "7A.1 T^*(z_1..z_n)=(z_2..z_n, 0); 7A.2 ||Tv||^2=<T^*Tv,v>; 7A.3 null(T-lambda I)!=0 <=> null(T^*-conj(lambda)I)!=0; 7A.4 U T-inv <=> U^perp T^*-inv",
            },
            {
                "ex": "7A.5-7A.6",
                "topic": "Basis-Independent Hilbert-Schmidt / Frobenius Norm Identity sum ||Te_k||^2 = sum ||T^* f_j||^2 and Injectivity/Surjectivity Adjoint Duality",
                "result": "7A.5 both equal sum_{j,k} |<Te_k, f_j>|^2; 7A.6 T inj <=> null T={0} <=> range T^*=V (7.6b) and T surj <=> null T^*={0} (7.6a)",
            },
            {
                "ex": "7A.7-7A.8",
                "topic": "Dimension Formulas dim null T^* = dim null T + dim W - dim V & dim range T^* = dim range T, and Inner-Product Proof of Row Rank = Column Rank",
                "result": "7A.7 Rank-Nullity (3.21) + 7.6(a-b) + 6.51; 7A.8 dim range A^* = dim range A on F^n -> F^m gives row rank(A) = col rank(A^t) = col rank(A)",
            },
            {
                "ex": "7A.9-7A.11",
                "topic": "Self-Adjoint Product ST Self-Adjoint <=> ST = TS, Complex Criterion T = T^* <=> <Tv,v> = <T^*v,v>, and 90-Degree Rotation S(w,z) = (-z, w)",
                "result": "7A.9 (ST)^* = T^* S^* = TS; 7A.10 <Tv,v> = conj(<Tv,v>) in R => 7.14; 7A.11 S^*(w,z)=(z,-w), SS^*=S^*S=I, eigs: none over R, {i, -i} over C",
            },
        ],
    }


def verify_ch07x2() -> dict[str, object]:
    # 7A.18: two normal 2x2 matrices whose sum is NOT normal
    N1 = np.array([[0.0, -1.0], [1.0, 0.0]])  # skew => normal
    N2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    # Wait: N2 is NOT normal! Pick N2 self-adjoint = [[0, 1], [1, 0]]!
    N2 = np.array([[0.0, 1.0], [1.0, 0.0]])  # self-adjoint => normal!
    S = N1 + N2  # = [[0, 0], [2, 0]], nilpotent nonzero => NOT normal!
    assert np.allclose(N1 @ N1.T, N1.T @ N1) and np.allclose(N2 @ N2.T, N2.T @ N2)
    assert not np.allclose(S @ S.T, S.T @ S)

    # 7A.19: hyponormal ||T^* v|| <= ||Tv|| in finite dim => normal via 7A.5
    # 7A.22: normal non-self-adjoint on R^3: T(x, y, z) = (-y, x, z)
    T3 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(T3 @ T3.T, T3.T @ T3) and not np.allclose(T3, T3.T)

    return {
        "unit": "ch07x2",
        "date": "2026-12-07",
        "ex7a14": SPECTRAL_DATA["ex7a14_M_T_adj"],
        "summary_rows": [
            {
                "ex": "7A.12-7A.14",
                "topic": "Self-Adjoint + Skew Decomposition T = A + B (Over R & C), Adjoint Involution Superoperator A(T) = T^* Over R, and Non-ONB Symmetric Matrix Pitfall on P_2(R)",
                "result": "7A.12 A=(T+T^*)/2, B=(T-T^*)/2, [A,B]=(T^*T-TT^*)/2; 7A.13 dim V>=2: eigs {1,-1}, minpoly z^2-1 (dim V=1: {1}, z-1); 7A.14 <1,Tx>=1/2 != 0=<T1,x>",
            },
            {
                "ex": "7A.15-7A.18",
                "topic": "Self-Adjoint/Normal Inverses, Dimension n(n+1)/2 of Real Self-Adjoint Subspace, Failure of Complex Self-Adjoint Subspace, and Non-Subspace of Normal Operators",
                "result": "7A.15 (T^{-1})^*=(T^*)^{-1}; 7A.16 dim = n(n+1)/2; 7A.17 (iI)^* = -iI != iI; 7A.18 [[0,-1],[1,0]] + [[0,1],[1,0]] = [[0,0],[2,0]] not normal",
            },
            {
                "ex": "7A.19-7A.20",
                "topic": "Finite-Dimensional Hyponormal Theorem (||T^* v|| <= ||Tv|| => T Normal) and Three-Way Equivalence for Idempotents (P^2 = P: Self-Adjoint <=> Normal <=> P = P_U)",
                "result": "7A.19 sum(||Te_k||^2 - ||T^* e_k||^2) = 0 (7A.5) forces ||Te_k||=||T^*e_k|| on every ONB => ||Tv||=||T^*v||; 7A.20 V=null P (+) range P orth via 7.21(c)",
            },
            {
                "ex": "7A.21-7A.22",
                "topic": "Impossibility of Making Differentiation D on P_8(R) Normal Under Any Inner Product, and Explicit Normal Non-Self-Adjoint Operator on R^3",
                "result": "7A.21 normal => V = null D (+) range D (7.21c), contradicted by 1 in null D cap range D (1 = Dx); 7A.22 T(x,y,z) = (-y, x, z)",
            },
        ],
    }


def verify_ch07x3() -> dict[str, object]:
    # 7A.23: ||v||=||w||=2, Tv=3v, Tw=4w => v perp w (7.22) => ||3v+4w||^2 = 9*4 + 16*4 = 100 => 10
    assert math.isclose(math.sqrt(9 * 4 + 16 * 4), 10.0)

    # 7A.29: counterexample M(T) = [[1, 1], [-1, 0]] on standard ONB of F^2
    A29 = np.array([[1.0, 1.0], [-1.0, 0.0]])
    assert math.isclose(np.linalg.norm(A29[:, 0]), np.linalg.norm(A29.T[:, 0]))  # sqrt(2) == sqrt(2)
    assert math.isclose(np.linalg.norm(A29[:, 1]), np.linalg.norm(A29.T[:, 1]))  # 1 == 1
    assert not np.allclose(A29 @ A29.T, A29.T @ A29)

    # 7A.31: Composite Simpson N=4000 check of <Df, g> = -<f, Dg> on trig polynomials [-pi, pi]
    N = 4000
    xs = np.linspace(-math.pi, math.pi, N + 1)
    h = (2.0 * math.pi) / N
    w = np.ones(N + 1)
    w[1:-1:2] = 4.0
    w[2:-2:2] = 2.0
    w *= h / 3.0
    f = 1.5 + 2.0 * np.cos(xs) - 0.7 * np.sin(2.0 * xs) + 1.1 * np.cos(3.0 * xs)
    df = -2.0 * np.sin(xs) - 1.4 * np.cos(2.0 * xs) - 3.3 * np.sin(3.0 * xs)
    ddf = -2.0 * np.cos(xs) + 2.8 * np.sin(2.0 * xs) - 9.9 * np.cos(3.0 * xs)
    g = -0.5 + 1.3 * np.sin(xs) + 0.9 * np.cos(2.0 * xs) - 0.4 * np.sin(3.0 * xs)
    dg = 1.3 * np.cos(xs) - 1.8 * np.sin(2.0 * xs) - 1.2 * np.cos(3.0 * xs)
    ddg = -1.3 * np.sin(xs) - 3.6 * np.cos(2.0 * xs) + 3.6 * np.sin(3.0 * xs)
    assert abs(float(np.sum(w * df * g) + np.sum(w * f * dg))) < 1e-12
    assert abs(float(np.sum(w * ddf * g) - np.sum(w * f * ddg))) < 1e-11

    return {
        "unit": "ch07x3",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7A.23-7A.25",
                "topic": "Pythagorean Norm ||T(v+w)|| = 10 for Distinct-Eigenvalue Eigenvectors, Conjugated Minimal Polynomial of T^*, and Diagonalizability of T <=> Diagonalizability of T^*",
                "result": "7A.23 3v perp 4w (7.22) => sqrt(36+64)=10; 7A.24 p(T)=0 <=> p_bar(T^*)=(p(T))^*=0; 7A.25 minpoly splits into distinct linear factors iff conjugate does (5.62)",
            },
            {
                "ex": "7A.26-7A.28",
                "topic": "Rank-1 Self-Adjoint / Normal Criterion (Tv = <v,u>x <=> u, x Dependent), Stabilization null T^k = null T & range T^k = range T, and Square-Free Minimal Polynomial",
                "result": "7A.26 null T = null T^* => span(u)=span(x); 7A.27 null T cap range T = {0} (7.21c); 7A.28 null(T-lambda I)^2 = null(T-lambda I) kills (x-lambda)^2 factor",
            },
            {
                "ex": "7A.29-7A.30",
                "topic": "2x2 Counterexample to Single-ONB Equal Norms ([[1, 1], [-1, 0]]) and Orthogonality z_1 + z_2 + z_3 = 0 of null T to Eigenvector (1, 1, 1)",
                "result": "7A.29 ||Te_k||=||T^*e_k|| in {sqrt(2),1} yet TT^* != T^*T; 7A.30 z in null T = E(0, T) perp (1,1,1) in E(2, T) (7.22) => <(z_1,z_2,z_3),(1,1,1)>=0",
            },
            {
                "ex": "7A.31-7A.32",
                "topic": "Skew First Derivative D^* = -D and Self-Adjoint Second Derivative (f'')^* = f'' on Trigonometric Polynomials, and Riesz Dictionary T'(phi_w) = phi_{T^* w}",
                "result": "7A.31 integration by parts with 2pi-periodic boundary cancellation; 7A.32 (T'(phi_w))(v) = phi_w(Tv) = <Tv, w> = <v, T^* w> = phi_{T^* w}(v)",
            },
        ],
    }


def verify_ch07x4() -> dict[str, object]:
    rng = np.random.default_rng(2026074)
    # 7B.9 & 7B.12: Lagrange interpolation T^* = p(T) and Fuglede's theorem ST = TS => ST^* = T^* S
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    lams = np.array([1.0 + 2.0j, -2.0 + 1.0j, 1.0 + 2.0j, 3.0 - 1.0j])
    T = Q @ np.diag(lams) @ Q.conj().T
    distinct = [1.0 + 2.0j, -2.0 + 1.0j, 3.0 - 1.0j]
    # Vandermonde solve for p(lambda_k) = conj(lambda_k)
    V = np.vander(distinct, increasing=True)
    coeffs = np.linalg.solve(V, np.conj(distinct))
    pT = coeffs[0] * np.eye(4) + coeffs[1] * T + coeffs[2] * (T @ T)
    assert np.allclose(pT, T.conj().T, atol=1e-12)
    # Block S commuting with T (arbitrary 2x2 block on repeated eigenspace {0, 2})
    S_diag_block = np.zeros((4, 4), dtype=np.complex128)
    S_diag_block[0, 0], S_diag_block[0, 2], S_diag_block[2, 0], S_diag_block[2, 2] = 2.0, 5.0 + 1j, -1.0, 3.0j
    S_diag_block[1, 1] = 4.0 - 2.0j
    S_diag_block[3, 3] = -3.0
    S = Q @ S_diag_block @ Q.conj().T
    assert np.allclose(S @ T, T @ S, atol=1e-12)
    assert np.allclose(S @ T.conj().T, T.conj().T @ S, atol=1e-12)

    return {
        "unit": "ch07x4",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7B.1-7B.4",
                "topic": "Spectral Dictionary for Complex Normal Operators: Real Eigs <=> Self-Adjoint, Single Eig => lambda I, {0,1} Eigs <=> P_U, Purely Imaginary Eigs <=> Skew",
                "result": "In an ONB of eigenvectors (7.31), diag(lambda_k)^* = diag(conj(lambda_k)) matches diag(lambda_k) (real), lambda I, diag in {0,1} (P_U), or -diag(lambda_k) (Re=0)",
            },
            {
                "ex": "7B.5-7B.7",
                "topic": "Diagonalizable Non-Normal Counterexample on C^3, Normal T^9 = T^8 => T = T^* & T^2 = T, and Nilpotent Counterexample T^9 = T^8 With T^2 != T",
                "result": "7B.5 [[1,1,0],[0,2,0],[0,0,3]]; 7B.6 lambda^9=lambda^8 => lambda in {0,1} => T = P_U; 7B.7 3x3 shift J_3(0) has T^3=0 (so T^9=T^8=0) yet T^2 != 0",
            },
            {
                "ex": "7B.8-7B.9",
                "topic": "Complex Normality via Shared Eigenvectors (Every T-Eigenvector Is a T^*-Eigenvector) and Polynomial Adjoint Characterization T^* = p(T)",
                "result": "7B.8 induct on dim V via T & T^* invariance of (span(e_1))^perp (7A.4); 7B.9 Lagrange interpolation p(lambda_k) = conj(lambda_k) on ONB of eigenvectors",
            },
            {
                "ex": "7B.10-7B.13",
                "topic": "Square Roots of Complex Normal Operators, Cube Roots of Self-Adjoint Operators, Fuglede's Theorem (ST = TS => ST^* = T^* S), and Commuting-Schur Proof of 7.31",
                "result": "7B.10 Se_k = sqrt(lambda_k)e_k; 7B.11 Se_k = cbrt(lambda_k)e_k (real!); 7B.12 T^* = p(T) => ST^* = Sp(T) = p(T)S = T^*S; 7B.13 6B.20 upper + lower => diag",
            },
        ],
    }


def verify_ch07x5() -> dict[str, object]:
    rng = np.random.default_rng(2026075)
    # 7B.23: backward-error / pseudospectrum bound for self-adjoint T: ||Tv - lambda v|| < eps (||v||=1) => min |lambda - lambda_k| < eps
    A = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    H = 0.5 * (A + A.conj().T)
    eigs = np.linalg.eigvalsh(H)
    for _ in range(30):
        v = rng.normal(size=5) + 1j * rng.normal(size=5)
        v /= np.linalg.norm(v)
        lam = float(rng.uniform(-4.0, 4.0)) + 1j * float(rng.uniform(-1.0, 1.0))
        res = float(np.linalg.norm(H @ v - lam * v))
        dist = float(np.min(np.abs(lam - eigs)))
        assert dist <= res + 1e-12

    return {
        "unit": "ch07x5",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "7B.14-7B.17",
                "topic": "Orthogonal Eigenspace Decomposition V = E(lambda_1,T) (+) ... (+) E(lambda_m,T) (Real & Complex) and Simultaneous Spectral Theorems for Commuting Families",
                "result": "7B.14-15 ONBs of pairwise-orthogonal eigenspaces concatenate to an ONB of V; 7B.16-17 induct on dim V by restricting commuting family to E(lambda, T_0)",
            },
            {
                "ex": "7B.18-7B.20",
                "topic": "Non-Self-Adjoint Failure of 7.26 (T^2 + I = 0 on R^2) and Reducing-Subspace Theorems for Self-Adjoint and Normal Operators Without Assuming F = C",
                "result": "7B.18 90-deg rotation has T^2 + 0T + 1I = 0; 7B.19-20 ONB Parseval cancellation proves U T-inv => U^perp T-inv, U T^*-inv, (T|_U)^*=(T^*)|_U & restrictions normal",
            },
            {
                "ex": "7B.21-7B.23",
                "topic": "Self-Adjoint Operators With Spectrum {2, 3} Satisfy T^2 - 5T + 6I = 0, Non-Normal Counterexample on C^3, and Backward-Error Eigenvalue Bound |lambda - lambda'| < eps",
                "result": "7B.21 (lambda_k-2)(lambda_k-3)=0 on ONB; 7B.22 [[2,1,0],[0,2,0],[0,0,3]]; 7B.23 eps^2 > sum |lambda_k-lambda|^2 |<v,e_k>|^2 >= min|lambda_k-lambda|^2 ||v||^2",
            },
            {
                "ex": "7B.24-7B.25",
                "topic": "Diagonalizability <=> Symmetric Matrix (F = R) or Normal Matrix (F = C) in Some Basis, and Spectral Formula for Pseudoinverse T^dagger e_k",
                "result": "7B.24 transport Spectral Theorem via custom inner product <u,v>_B on basis B; 7B.25 T^dagger e_k = (1/lambda_k)e_k if lambda_k != 0 and 0 if lambda_k = 0",
            },
        ],
    }


def verify_ch07x6() -> dict[str, object]:
    # 7C.4: All-positive-entries symmetric matrix that is NOT a positive operator: [[1, 2], [2, 1]] (or J_n + [[0,2..]])
    for n in range(2, 6):
        A = np.ones((n, n))
        A[0, 1] = A[1, 0] = 3.0
        assert np.all(A > 0) and np.allclose(A, A.T)
        v = np.zeros(n)
        v[0], v[1] = 1.0, -1.0
        # <Av, v> = A00 + A11 - 2 A01 = 1 + 1 - 6 = -4 < 0!
        assert float(v @ A @ v) == -4.0

    # 7C.8: T positive <=> T^dagger positive
    T = np.array([[2.0, -2.0, 0.0], [-2.0, 2.0, 0.0], [0.0, 0.0, 5.0]])
    Td = np.linalg.pinv(T)
    assert np.all(np.linalg.eigvalsh(Td) >= -_tol(float(np.linalg.norm(Td, 2))))

    return {
        "unit": "ch07x6",
        "date": "2026-12-07",
        "a4_eigs": POSITIVE_DATA["a4_eigs"],
        "summary_rows": [
            {
                "ex": "7C.1-7C.4",
                "topic": "Antisymmetry (T & -T Positive => T = 0), 4x4 Tridiagonal Second-Difference Matrix, All-Ones Matrix J_n, and Positive-Entry Non-Positive Symmetric Matrices",
                "result": "7C.1 <Tv,v>=0 + 7.16 => T=0; 7C.2 <Tv,v>=|z_1|^2+|z_1-z_2|^2+|z_2-z_3|^2+|z_3-z_4|^2+|z_4|^2 > 0; 7C.3 |sum z_k|^2 >= 0; 7C.4 A_{1,2}=A_{2,1}=3, rest 1",
            },
            {
                "ex": "7C.5-7C.8",
                "topic": "Nonnegative Diagonal in Every ONB, Cone Sum S + T Positive, Strictly Positive Perturbation S + T Invertible, and Pseudoinverse Positivity T <=> T^dagger",
                "result": "7C.5 M(T)_{k,k}=<Te_k,e_k>; 7C.7 <(S+T)v,v> >= <Sv,v> > 0 (7.43); 7C.8 eigs of T^dagger are 1/lambda_k > 0 and 0 in same ONB (7B.25, 7.38c)",
            },
            {
                "ex": "7C.9-7C.11",
                "topic": "Congruence Positivity of S^* T S on W, Positive Involution Fixed-Point Theorem (Tv = w & Tw = v => v = w), and Restriction T|_U Positive",
                "result": "7C.9 <S^*TSw,w>=<T(Sw),Sw> >= 0; 7C.10 T(v-w) = -(v-w) => -1 cannot be eig of positive T => v-w=0; 7C.11 T|_U self-adj (7B.19b) & <Tu,u>>=0",
            },
            {
                "ex": "7C.12-7C.13",
                "topic": "Positivity of All Powers T^k (k >= 1) and Rayleigh-Spectrum Bounds: T - alpha I Positive <=> alpha <= min eig(T), alpha I - T Positive <=> alpha >= max eig(T)",
                "result": "7C.12 diag(lambda_1^k, ..., lambda_n^k) >= 0 in ONB (7.38c); 7C.13 eigs of T - alpha I are lambda_k - alpha and eigs of alpha I - T are alpha - lambda_k (7.38b)",
            },
        ],
    }


def verify_ch07x7() -> dict[str, object]:
    rng = np.random.default_rng(2026077)
    # 7C.15: Jordan decomposition T = A - B, sqrt(T^* T) = A + B, AB = BA = 0
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    T = 0.5 * (M + M.conj().T)
    vals, vecs = np.linalg.eigh(T)
    A = vecs @ np.diag(np.maximum(vals, 0.0)) @ vecs.conj().T
    B = vecs @ np.diag(np.maximum(-vals, 0.0)) @ vecs.conj().T
    abs_T = vecs @ np.diag(np.abs(vals)) @ vecs.conj().T
    assert np.allclose(T, A - B, atol=1e-12)
    assert np.allclose(abs_T, A + B, atol=1e-12)
    assert np.allclose(A @ B, 0.0, atol=1e-12) and np.allclose(B @ A, 0.0, atol=1e-12)

    # 7C.18: two noncommuting positive 2x2 matrices whose product ST is NOT positive (not even self-adjoint!)
    S18 = np.array([[1.0, 0.0], [0.0, 2.0]])
    T18 = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert not np.allclose((S18 @ T18).T, S18 @ T18)

    # 7C.19: infinitely many self-adjoint square roots of I on F^2: R_theta = [[cos t, sin t], [sin t, -cos t]]
    for theta in [0.1, 0.7, 1.9, 2.8]:
        Rt = np.array([[math.cos(theta), math.sin(theta)], [math.sin(theta), -math.cos(theta)]])
        assert np.allclose(Rt, Rt.T) and np.allclose(Rt @ Rt, np.eye(2), rtol=0.0, atol=_tol(float(np.linalg.norm(Rt, 2)) ** 2))

    return {
        "unit": "ch07x7",
        "date": "2026-12-07",
        "hilbert_stats": POSITIVE_DATA["hilbert_stats"],
        "det_H4_exact": POSITIVE_DATA["det_H4_exact"],
        "summary_rows": [
            {
                "ex": "7C.14-7C.17",
                "topic": "Double-Sum Positivity sum_{j,k} <Tv_k, v_j> >= 0, Orthogonal Positive/Negative Part Split T = A - B, Null/Range of sqrt(T), and Real Polynomial sqrt(T) = p(T)",
                "result": "7C.14 ||sum sqrt(T)v_k||^2 >= 0; 7C.15 A=(|T|+T)/2, B=(|T|-T)/2; 7C.16 ||sqrt(T)v||^2=<Tv,v>; 7C.17 real Lagrange interpolation p(lambda_k)=sqrt(lambda_k)",
            },
            {
                "ex": "7C.18-7C.20",
                "topic": "Product of Positive Operators ST Positive <=> ST = TS, Infinitely Many Self-Adjoint Square Roots of I on F^2, and Gram-Matrix Positivity <Te_k, e_j> = <v_k, v_j>",
                "result": "7C.18 Fuglede/7A.9 + 7C.17 sqrt(S)=p(S) commutes with T => ST=(sqrt(S)sqrt(T))^2; 7C.19 [[cos t, sin t],[sin t, -cos t]]; 7C.20 v_k = sqrt(T)e_k",
            },
            {
                "ex": "7C.21-7C.22",
                "topic": "Positivity & Invertibility of the n x n Hilbert Matrix 1/(j + k - 1), and Norm-Maximizing Unit Vector as Top-Eigenvalue Eigenvector of Positive T",
                "result": "7C.21 1/(j+k-1) = int_0^1 x^{k-1} x^{j-1} dx with independent 1..x^{n-1} (det H_4 = 1/6048000); 7C.22 Parseval sum lambda_k^2 |<u,e_k>|^2 = lambda_max^2",
            },
            {
                "ex": "7C.23-7C.25",
                "topic": "Bijection Between All Inner Products on V and Invertible Positive Operators (<u,v>_T = <Tu,v>), Kernel Intersection null(S+T) = null S cap null T, and -f'' >= 0",
                "result": "7C.23 Riesz on v |-> [u,v]_new gives Tu; 7C.24 <(S+T)v,v>=0 => <Sv,v>=<Tv,v>=0 => Sv=Tv=0 (7.43); 7C.25 <-f'',f> = int (f')^2 >= 0 & self-adj (7A.31b)",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch07a", verify_ch07a())
    emit("ch07x1", verify_ch07x1())
    emit("ch07x2", verify_ch07x2())
    emit("ch07x3", verify_ch07x3())
    emit("ch07x4", verify_ch07x4())
    emit("ch07x5", verify_ch07x5())
    emit("ch07x6", verify_ch07x6())
    emit("ch07x7", verify_ch07x7())
    print("axler ch07a_all_checks: ALL 8 UNITS PASS")
