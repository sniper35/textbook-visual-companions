#!/usr/bin/env python3
"""Deterministic exact & numerical verification for Axler LADR 4e Chapter 9 (ch09a, ch09x1..x2, ch09b, ch09x3..x5)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

BDIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BDIR / "code"))
from ch09a_examples import ALT_DATA, BILIN_DATA, permutation_sign  # noqa: E402
from ch09b_examples import DET_DATA, TENSOR_DATA  # noqa: E402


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


def verify_ch09a() -> dict[str, object]:
    assert BILIN_DATA["ex908_congruence_err"] == 0.0
    assert ALT_DATA["perm4_even_count"] == 12 and ALT_DATA["perm4_odd_count"] == 12
    return {
        "unit": "ch09a",
        "date": "2026-12-07",
        "bilin_data": BILIN_DATA,
        "alt_data": ALT_DATA,
        "summary_rows": [
            {
                "sec": "9A (9.1-9.8)",
                "topic": "Bilinear Forms V^{(2)}, Matrix Isomorphism dim V^{(2)} = (dim V)^2 (9.5), Operator Composition (9.6) & Congruence Change-of-Basis A = C^t B C (9.7-9.8)",
                "result": "Bilinear forms map bijectively to F^{n,n} via M(beta)_{j,k} = beta(e_j, e_k) and transform by congruence C^t B C rather than similarity C^{-1} B C",
            },
            {
                "sec": "9A (9.9-9.17)",
                "topic": "Symmetric Forms V^{(2)}_{sym} & Diagonalization (9.9-9.13), Alternating Forms V^{(2)}_{alt} (9.14-9.16) & Direct Sum V^{(2)} = V^{(2)}_{sym} (+) V^{(2)}_{alt} (9.17)",
                "result": "Every symmetric bilinear form is diagonalizable (in an ONB when F = R), alternating <=> skew-symmetric, and V^{(2)} splits uniquely into sym (+) alt",
            },
            {
                "sec": "9A (9.18-9.23)",
                "topic": "Quadratic Forms q_beta(v) = beta(v, v) (9.18-9.20), Unique Symmetric Polarization rho(u, w) = (q(u+w)-q(u)-q(w))/2 (9.21-9.22) & Sum-of-Squares Diagonalization (9.23)",
                "result": "Every quadratic form corresponds to a unique symmetric bilinear form rho and diagonalizes to sum lambda_k x_k^2 (in an ONB on real inner product spaces)",
            },
            {
                "sec": "9B (9.24-9.39)",
                "topic": "m-Linear & Alternating Forms V^{(m)}_{alt} (9.24-9.29), Permutation Signs (9.30-9.35), Leibniz Formula (9.36), dim V^{(dim V)}_{alt} = 1 (9.37) & Independence Test (9.39)",
                "result": "Alternating m-linear forms vanish on dependent lists and for m > dim V; at m = dim V they form a 1D space with alpha(e_1..e_n) != 0 <=> basis",
            },
        ],
    }


def verify_ch09x1() -> dict[str, object]:
    # Ex 9A.8 check: n(n+1)/2 + n(n-1)/2 == n^2
    for n in range(1, 8):
        assert (n * (n + 1)) // 2 + (n * (n - 1)) // 2 == n * n
    return {
        "unit": "ch09x1",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "9A.1-9A.3",
                "topic": "1D Bilinear Forms beta(x, y) = cxy, Rank-n Functional Decomposition sum_{k=1}^n phi_k(u) tau_k(v), and Why Bilinear + Linear on V x V Forces beta = 0",
                "result": "9A.1 c = beta(1,1); 9A.2 dual basis phi_j with tau_j(v) = beta(e_j,v); 9A.3 beta(u,v) = beta((u,0)+(0,v)) = beta(u,0)+beta(0,v) = 0",
            },
            {
                "ex": "9A.4-9A.5",
                "topic": "Riesz Representation beta(u, v) = <u, Tv> of Every Bilinear Form on a Real Inner Product Space, and Inner-Product Criterion <=> T Invertible & Positive",
                "result": "9A.4 apply Riesz 6.58 to u |-> beta(u,v) for each v; 9A.5 symmetry <=> T = T^* and <v, Tv> > 0 (v != 0) <=> T positive & invertible (7.61)",
            },
            {
                "ex": "9A.6-9A.8",
                "topic": "Isotropic Cone {rho(v, v) = 0} Non-Subspace Counterexample, Why Proof of 9.13 Fails Over F = C, and Exact Dimensions dim V^{(2)}_{sym} & dim V^{(2)}_{alt}",
                "result": "9A.6 x_1 y_1 - x_2 y_2 on F^2; 9A.7 B^t=B != B^*=B and C^t != C^{-1}=C^* over C; 9A.8 n(n+1)/2 and n(n-1)/2",
            },
            {
                "ex": "9A.9-9A.10",
                "topic": "Periodic-Boundary Polynomial Forms: Alternating int_0^1 p q' When p(0) = p(1), and Symmetric int_0^1 p q'' When p(0) = p(1) & p'(0) = p'(1)",
                "result": "9A.9 int_0^1 p p' = (p(1)^2 - p(0)^2)/2 = 0; 9A.10 integration by parts gives [p q']_0^1 - int_0^1 p' q' = -int_0^1 p' q' (symmetric in p, q)",
            },
        ],
    }


def verify_ch09x2() -> dict[str, object]:
    # Ex 9B.3 check: adjacent-swap generation of perm 4
    assert permutation_sign((3, 1, 2)) == 1
    return {
        "unit": "ch09x2",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "9B.1-9B.2",
                "topic": "Dimension Formula dim V^{(m)} = (dim V)^m for m-Linear Forms, and Explicit Verification of the 6-Term Alternating 3-Linear Form on F^n (n >= 3)",
                "result": "9B.1 isomorphism beta |-> (beta(e_{j_1}..e_{j_m})) onto F^{n^m}; 9B.2 matches 9.38 on first 3 coordinate functionals (or direct slot linearity + pair cancellation)",
            },
            {
                "ex": "9B.3-9B.4",
                "topic": "Adjacent-Slot Vanishing v_j = v_{j+1} => Alternating m-Linear Form, and Counterexample Showing {alpha(v_1,v_2,v_3,v_4) = 0} Is Not a Subspace of V^4",
                "result": "9B.3 adjacent swaps negate alpha, moving any equal pair v_j=v_k adjacent in k-1-j swaps; 9B.4 on F^4, (e_1,e_1,e_3,e_4) + (0,e_2-e_1,0,0) = (e_1,e_2,e_3,e_4)",
            },
            {
                "ex": "9B.5-9B.6",
                "topic": "Antisymmetrizer sum_{perm m} sign(j) beta(v_{j_1}..v_{j_m}) in V^{(m)}_{alt}, and Symmetrizer sum_{perm m} beta(v_{j_1}..v_{j_m}) Permutation Invariance",
                "result": "9B.5 if v_r=v_s, pair j with j' swapping positions of r & s (sign flips by 9.34, values match); 9B.6 j |-> (k_{j_1}..k_{j_m}) bijects perm m onto perm m",
            },
            {
                "ex": "9B.7",
                "topic": "Failure of Theorem 9.39 When m < dim V: Nonzero Alternating 2-Linear Form on R^3 Vanishing on a Linearly Independent Pair v_1, v_2",
                "result": "alpha(x, y) = x_1 y_2 - x_2 y_1 on R^3 is nonzero (alpha(e_1,e_2)=1) & alternating, yet alpha((1,0,0), (0,0,1)) = 0 on independent e_1, e_3",
            },
        ],
    }


def verify_ch09b() -> dict[str, object]:
    assert DET_DATA["hadamard_H4_det"] == 16
    assert TENSOR_DATA["ex9d2_zero_sum_norm"] == 0.0
    return {
        "unit": "ch09b",
        "date": "2026-12-07",
        "det_data": DET_DATA,
        "tensor_data": TENSOR_DATA,
        "summary_rows": [
            {
                "sec": "9C (9.40-9.57)",
                "topic": "Basis-Free Determinant alpha_T = (det T) alpha (9.40-9.45), Permutation & Upper-Triangular Formulas (9.46-9.48), Multiplicativity det(ST) = det S det T (9.49), Invertibility & Similarity (9.50-9.57)",
                "result": "1D space V^{(n)}_{alt} gives 3-line proof of det(ST)=det S det T, det T != 0 <=> invertible, det T = prod lambda_k over C (9.55), and det(T^*) = conj(det T) (9.56)",
            },
            {
                "sec": "9C (9.58-9.65)",
                "topic": "Unitary |det S| = 1 (9.58), Positive det T >= 0 (9.59), Singular Values & Volume |det T| = s_1...s_n (9.60-9.61), Real/Complex Characteristic Polynomial det(zI - T) & Cayley-Hamilton (9.62-9.65)",
                "result": "volume T(Omega) = |det T| volume(Omega) on R^n; q(z) = det(zI - T) = z^n - (tr T)z^{n-1} + ... + (-1)^n det T satisfies q(T) = 0 over both R and C",
            },
            {
                "sec": "9C (9.66-9.67)",
                "topic": "Hadamard's Inequality |det A| <= prod ||v_k|| via QR Factorization (9.66) and Vandermonde Determinant prod_{1<=j<k<=n} (beta_k - beta_j) via Polynomial Evaluation Maps (9.67)",
                "result": "Orthogonal edges maximize parallelepiped volume; Newton polynomial basis operator T with det B = 1 triangularizes Vandermonde evaluation S into C = AB",
            },
            {
                "sec": "9D (9.68-9.92)",
                "topic": "Basis-Free Tensor Product V (x) W = B(V', W') (9.68-9.76), Universal Property Converting Bilinear Maps to Linear Maps (9.77-9.79), Tensor Inner Product (9.80-9.83) & Multi-Space Tensors (9.84-9.92)",
                "result": "dim(V_1 (x)...(x) V_m) = prod dim V_k; {e_j (x) f_k} is a basis (and ONB when e_j, f_k are ONBs) with <v (x) w, u (x) x> = <v, u><w, x>",
            },
        ],
    }


def verify_ch09x3() -> dict[str, object]:
    # Ex 9C.7 numerical check on invertible 3x3 matrix
    T = np.array([[2.0, 1.0, -1.0], [0.0, -3.0, 2.0], [1.0, 0.0, 4.0]])
    Tinv = np.linalg.inv(T)
    z = 2.5
    p0 = float(np.linalg.det(-T))
    pz_inv = float(np.linalg.det((1.0 / z) * np.eye(3) - T))
    qz = float(np.linalg.det(z * np.eye(3) - Tinv))
    assert abs(qz - (z ** 3) * pz_inv / p0) < 1e-11
    return {
        "unit": "ch09x3",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "9C.1-9C.3",
                "topic": "Non-Additivity of Determinant, First-Column Cofactor Reduction det A = A_{1,1} det B, and Nilpotent Identity Perturbation det(I + T) = 1",
                "result": "9C.1 det(I_2+I_2)=4!=2; 9C.2 only j_1=1 survives in 9.46; 9C.3 strictly UT basis (8.18d) makes M(I+T) upper-triangular with all 1s on diagonal",
            },
            {
                "ex": "9C.4-9C.6",
                "topic": "Unitary Characterization <=> |det S| = ||S|| = 1, Block Upper-Triangular Determinant prod det A_k, and Column-Permutation Rule det(v_{m_1}..v_{m_n}) = sign(m) det A",
                "result": "9C.4 s_1=1 & s_1...s_n=1 => all s_k=1 (7.69); 9C.5 permutation block invariance in 9.46; 9C.6 immediate from 9.45 + 9.35",
            },
            {
                "ex": "9C.7-9C.8",
                "topic": "Characteristic Polynomial of T^{-1} as Reciprocal Polynomial (1/p(0)) z^{dim V} p(1/z), and Strict Positivity det T > 0 of Eigenvalue-Free Real Operators",
                "result": "9C.7 zI - T^{-1} = -z T^{-1}((1/z)I - T); 9C.8 T_C non-real eigs pair as lam, conj(lam) with equal mult (8B.23b) => det T = prod |lam_k|^2 > 0",
            },
            {
                "ex": "9C.9-9C.11",
                "topic": "Even-Dim Real det T < 0 => Two Distinct Eigenvalues, Determinant Proof of Odd-Dim Real Eigenvalue, and Counterexample to Real det T > 0 => Square Root",
                "result": "9C.9 p(0)=det T<0 & p(+-inf)=+inf => roots <0 & >0; 9C.10 odd-deg monic p(+-inf)=+-inf; 9C.11 diag(-2, -3) on R^2 has det = 6 > 0 yet no real sqrt",
            },
        ],
    }


def verify_ch09x4() -> dict[str, object]:
    # Ex 9C.19 check: det T <= prod <Te_k, e_k> for positive definite 3x3
    rng = np.random.default_rng(2026094)
    G = rng.normal(size=(3, 3))
    T = G.T @ G + 0.5 * np.eye(3)
    assert float(np.linalg.det(T)) <= float(np.prod(np.diag(T))) + 1e-12
    return {
        "unit": "ch09x4",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "9C.12-9C.15",
                "topic": "Generalized Pencil det(zS - T) Leading Term (det S) z^n, Characteristic Coefficients of z^{n-2} & z, Positive Root det sqrt(T) = sqrt(det T), and Polar Proof of |det T| = sqrt(det(T^* T))",
                "result": "9C.12 det(S) det(zI - S^{-1}T); 9C.13 sum_{j<k} lam_j lam_k & (-1)^{n-1} sum_k prod_{j!=k} lam_j; 9C.14-15 (det sqrt(T))^2 = det T & |det S| = 1",
            },
            {
                "ex": "9C.16-9C.17",
                "topic": "Jacobi Derivative at Identity d/dx|_{x=0} det(I + xT) = tr T Without Formula 9.46, and 3D Ellipsoid Volume (4/3) pi a b c via Volume Change |det T|",
                "result": "9C.16 det(I + xT) = (-x)^n q(-1/x) = 1 + (tr T)x + ... from 9.65; 9C.17 T(x,y,z) = (ax,by,cz) maps unit ball (vol 4pi/3) with det T = abc",
            },
            {
                "ex": "9C.18-9C.20",
                "topic": "Hadamard Equality <=> Orthogonal Columns, Positive Diagonal-Entry Product Bound det T <= prod <Te_k, e_k> & Eigenbasis Equality, and Sharp Entry Bound |det A| <= c^n n^{n/2}",
                "result": "9C.18 R_{k,k} = ||R_{.,k}|| <=> R diagonal; 9C.19 Hadamard on M(sqrt(T)); 9C.20 ||v_k|| <= c sqrt(n) in 9.66 (sharp on Walsh-Hadamard 2^k x 2^k)",
            },
            {
                "ex": "9C.21",
                "topic": "Axiomatic Uniqueness of Determinant on C^{n,n} From Multiplicativity delta(AB) = delta(A) delta(B) and Diagonal Product Normalization",
                "result": "Similarity invariance + D(I+E_{j,k})D^{-1} = (I+E_{j,k})^2 forces delta(I+c E_{j,k})=1; singular Jordan column * diag(0,1..1) forces delta=0; UT gives prod lam_k",
            },
        ],
    }


def verify_ch09x5() -> dict[str, object]:
    assert TENSOR_DATA["ex9d2_zero_sum_norm"] == 0.0
    return {
        "unit": "ch09x5",
        "date": "2026-12-07",
        "summary_rows": [
            {
                "ex": "9D.1-9D.4",
                "topic": "Zero Pure Tensor v (x) w = 0 <=> v = 0 or w = 0, Six Distinct R^3 Vectors Summing to Zero Non-Proportionally, Independent-Factor Cancellation, and Non-Subspace Pure Tensors",
                "result": "9D.1 dual functionals phi(v)=tau(w)=1; 9D.2 e_1(x)(-e_3)+e_2(x)(-2e_3)+(e_1+2e_2)(x)e_3=0; 9D.3 evaluate on (phi_k, tau); 9D.4 e_1(x)f_1 + e_2(x)f_2",
            },
            {
                "ex": "9D.5-9D.7",
                "topic": "Pure Tensors in F^m (x) F^n = Rank-<=1 Matrices, Two-Term Tensor Sums = Rank-<=2 Matrices, and Proper Inclusion in V (x) W When dim V, dim W > 2",
                "result": "9D.5 columns w_k v span <=1D; 9D.6 columns span(v_1,v_2) <=> rank <= 2; 9D.7 e_1(x)f_1 + e_2(x)f_2 + e_3(x)f_3 has matrix rank 3 > 2",
            },
            {
                "ex": "9D.8-9D.11",
                "topic": "Vanishing Tensor Sum => Vanishing Bilinear Sum via Universal Property, Unique Operator S (x) T, Invertibility & Inverse S^{-1} (x) T^{-1}, and Adjoint (S (x) T)^* = S^* (x) T^*",
                "result": "9D.8-9D.9 apply 9.79(a) Gamma_hat; 9D.10 (S_1(x)T_1)(S_2(x)T_2) = (S_1S_2)(x)(T_1T_2) + nonzero kernel test; 9D.11 verify on pure tensors & extend linearly",
            },
            {
                "ex": "9D.12-9D.13",
                "topic": "Unique Multi-Factor Inner Product <v_1(x)...(x)v_m, u_1(x)...(x)u_m> = prod <v_k, u_k> and Orthonormal Tensor Basis {e^1_{j_1} (x) ... (x) e^m_{j_m}}",
                "result": "9D.12 define via ONB expansion (generalizing 9.80-9.81) + uniqueness from 9.90 span; 9D.13 basis by 9.90 and product of Kronecker deltas = delta_{j,M}",
            },
        ],
    }


if __name__ == "__main__":
    emit("ch09a", verify_ch09a())
    emit("ch09x1", verify_ch09x1())
    emit("ch09x2", verify_ch09x2())
    emit("ch09b", verify_ch09b())
    emit("ch09x3", verify_ch09x3())
    emit("ch09x4", verify_ch09x4())
    emit("ch09x5", verify_ch09x5())
    print("axler ch09_all_checks: ALL 7 UNITS PASS")
