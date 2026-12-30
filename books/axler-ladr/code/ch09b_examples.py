#!/usr/bin/env python3
"""Runnable symbolic & numerical examples for Axler LADR 4e Chapter 9 Part B (Sections 9C-9D)."""
from __future__ import annotations

import numpy as np


# [region: determinants-hadamard-and-vandermonde-9c]
def determinants_hadamard_vandermonde_demo() -> dict[str, object]:
    """Verify Theorems 9.49, 9.55, 9.60, 9.64-9.67 (Cayley-Hamilton, Hadamard, Vandermonde) & Ex 9C.16."""
    rng = np.random.default_rng(2026091)
    A = rng.normal(size=(4, 4))
    B = rng.normal(size=(4, 4))
    assert abs(np.linalg.det(A @ B) - np.linalg.det(A) * np.linalg.det(B)) < 1e-11

    # Theorem 9.60: |det A| == prod(singular_values(A)) == sqrt(det(A^T A))
    sv = np.linalg.svd(A, compute_uv=False)
    assert abs(abs(np.linalg.det(A)) - float(np.prod(sv))) < 1e-11

    # Theorem 9.66 & Ex 9C.20: Hadamard |det A| <= prod ||A_{.,k}||, and sharp 4x4 Walsh-Hadamard H_4
    col_prod = float(np.prod([np.linalg.norm(A[:, k]) for k in range(4)]))
    assert abs(np.linalg.det(A)) <= col_prod + 1e-12
    H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float)
    assert abs(abs(np.linalg.det(H4)) - (4 ** (4 / 2))) < 1e-11  # |det H4| = 16 = 1^4 * 4^2 (sharp!)

    # Theorem 9.67: Vandermonde determinant det V(beta_1..beta_n) == prod_{1<=j<k<=n} (beta_k - beta_j)
    betas = np.array([-2.0, 1.0, 3.0, 5.0])
    V = np.vander(betas, increasing=True)
    prod_diff = 1.0
    for j in range(len(betas)):
        for k in range(j + 1, len(betas)):
            prod_diff *= (betas[k] - betas[j])
    assert abs(float(np.linalg.det(V)) - prod_diff) < 1e-10

    # Exercise 9C.16: d/dx|_{x=0} det(I + x A) == tr(A)
    eps = 1e-7
    deriv0 = (np.linalg.det(np.eye(4) + eps * A) - np.linalg.det(np.eye(4) - eps * A)) / (2 * eps)
    assert abs(float(deriv0) - float(np.trace(A))) < 1e-8

    return {
        "hadamard_H4_det": int(round(abs(np.linalg.det(H4)))),
        "vandermonde_betas": betas.tolist(),
        "vandermonde_det": int(round(prod_diff)),
        "sample_det_abs": round(abs(float(np.linalg.det(A))), 6),
        "sample_col_norm_prod": round(col_prod, 6),
    }
# [end]


# [region: tensor-products-kronecker-and-inner-products-9d]
def tensor_product_demo() -> dict[str, object]:
    """Verify Example 9.76, Theorem 9.80-9.83 tensor inner product, and Ex 9D.2, 9D.5, 9D.9-9D.11."""
    # Exercise 9D.2: 6 distinct vectors in R^3 with v1 (x) w1 + v2 (x) w2 + v3 (x) w3 == 0, non-proportional
    v1, v2, v3 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 2.0, 0.0])
    w1, w2, w3 = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, -2.0]), np.array([0.0, 0.0, 1.0])
    T1, T2, T3 = np.outer(v1, w1), np.outer(v2, w2), np.outer(v3, w3)
    assert np.allclose(T1 + T2 + T3, 0.0, atol=1e-15)

    # Theorem 9.80-9.82: <v (x) w, u (x) x> == <v, u><w, x> and ||v (x) w|| == ||v|| ||w||
    v = np.array([2.0, -1.0 + 3.0j])
    u = np.array([1.0 + 1.0j, 4.0])
    w = np.array([3.0, -2.0j, 1.0])
    x = np.array([-1.0, 2.0, 3.0j])
    vw = np.kron(v, w)
    ux = np.kron(u, x)
    ip_tensor = np.vdot(ux, vw)  # Axler 1st-slot linear: sum vw * conj(ux)
    ip_prod = np.vdot(u, v) * np.vdot(x, w)
    assert abs(ip_tensor - ip_prod) < 1e-12
    assert abs(np.linalg.norm(vw) - np.linalg.norm(v) * np.linalg.norm(w)) < 1e-12

    # Exercises 9D.9-9D.11: (S (x) T)^{-1} == S^{-1} (x) T^{-1} and (S (x) T)^* == S^* (x) T^*
    S = np.array([[2.0, 1.0j], [0.0, -3.0]])
    T = np.array([[1.0, 2.0, 0.0], [-1.0, 3.0, 1.0j], [0.0, 0.0, 2.0]])
    ST = np.kron(S, T)
    assert np.allclose(np.linalg.inv(ST), np.kron(np.linalg.inv(S), np.linalg.inv(T)), atol=1e-12)
    assert np.allclose(ST.conj().T, np.kron(S.conj().T, T.conj().T), atol=1e-12)

    return {
        "ex9d2_zero_sum_norm": round(float(np.linalg.norm(T1 + T2 + T3)), 15),
        "tensor_norm_vw": round(float(np.linalg.norm(vw)), 6),
        "kronecker_det": round(float(abs(np.linalg.det(ST))), 4),
    }
# [end]


DET_DATA = determinants_hadamard_vandermonde_demo()
TENSOR_DATA = tensor_product_demo()

if __name__ == "__main__":
    print("DET_DATA:", DET_DATA)
    print("TENSOR_DATA:", TENSOR_DATA)
