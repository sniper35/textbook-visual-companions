window.CH09B = {
  "unit": "ch09b",
  "date": "2026-12-07",
  "det_data": {
    "hadamard_H4_det": 16,
    "vandermonde_betas": [
      -2.0,
      1.0,
      3.0,
      5.0
    ],
    "vandermonde_det": 1680,
    "sample_det_abs": 8.357502,
    "sample_col_norm_prod": 18.067093
  },
  "tensor_data": {
    "ex9d2_zero_sum_norm": 0.0,
    "tensor_norm_vw": 14.0,
    "kronecker_det": 21600.0
  },
  "summary_rows": [
    {
      "sec": "9C (9.40-9.57)",
      "topic": "Basis-Free Determinant alpha_T = (det T) alpha (9.40-9.45), Permutation & Upper-Triangular Formulas (9.46-9.48), Multiplicativity det(ST) = det S det T (9.49), Invertibility & Similarity (9.50-9.57)",
      "result": "1D space V^{(n)}_{alt} gives 3-line proof of det(ST)=det S det T, det T != 0 <=> invertible, det T = prod lambda_k over C (9.55), and det(T^*) = conj(det T) (9.56)"
    },
    {
      "sec": "9C (9.58-9.65)",
      "topic": "Unitary |det S| = 1 (9.58), Positive det T >= 0 (9.59), Singular Values & Volume |det T| = s_1...s_n (9.60-9.61), Real/Complex Characteristic Polynomial det(zI - T) & Cayley-Hamilton (9.62-9.65)",
      "result": "volume T(Omega) = |det T| volume(Omega) on R^n; q(z) = det(zI - T) = z^n - (tr T)z^{n-1} + ... + (-1)^n det T satisfies q(T) = 0 over both R and C"
    },
    {
      "sec": "9C (9.66-9.67)",
      "topic": "Hadamard's Inequality |det A| <= prod ||v_k|| via QR Factorization (9.66) and Vandermonde Determinant prod_{1<=j<k<=n} (beta_k - beta_j) via Polynomial Evaluation Maps (9.67)",
      "result": "Orthogonal edges maximize parallelepiped volume; Newton polynomial basis operator T with det B = 1 triangularizes Vandermonde evaluation S into C = AB"
    },
    {
      "sec": "9D (9.68-9.92)",
      "topic": "Basis-Free Tensor Product V (x) W = B(V', W') (9.68-9.76), Universal Property Converting Bilinear Maps to Linear Maps (9.77-9.79), Tensor Inner Product (9.80-9.83) & Multi-Space Tensors (9.84-9.92)",
      "result": "dim(V_1 (x)...(x) V_m) = prod dim V_k; {e_j (x) f_k} is a basis (and ONB when e_j, f_k are ONBs) with <v (x) w, u (x) x> = <v, u><w, x>"
    }
  ]
};
