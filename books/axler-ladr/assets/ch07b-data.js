window.CH07B = {
  "unit": "ch07b",
  "date": "2026-12-07",
  "qr_data": {
    "qr_R_diag": [
      1.0,
      3.162278,
      4.427189
    ],
    "dft_F4_err": 0.0
  },
  "svd_data": {
    "ex7e6_sv": [
      7.745967,
      3.464102,
      0.0
    ],
    "ex790_sv": [
      0.8109454050725504,
      0.08144853095290398,
      0.004276733433108535,
      0.00010630448259202597,
      9.636744709611765e-07
    ],
    "ex790_norm": 0.810945,
    "ex790_inv_norm": 1037694.8,
    "ex790_rank_k_errors": [
      0.08144853095290401,
      0.004276733433108548,
      0.00010630448259202543,
      9.636744709675186e-07
    ]
  },
  "summary_rows": [
    {
      "sec": "7D (7.44-7.55)",
      "topic": "Isometries ||Sv|| = ||v|| (5 Equivalences incl. S^*S = I, 7.49) and Unitary Operators S^*S = SS^* = I (|lambda| = 1 & Complex ONB Diagonalization, 7.51-7.55)",
      "result": "S is an isometry <=> S^*S = I <=> <Su,Sv> = <u,v> <=> ONB maps to orthonormal list; unitary operators on V satisfy S^{-1} = S^* and |eig(S)| = 1"
    },
    {
      "sec": "7D (7.56-7.63)",
      "topic": "Unitary Matrices Q^*Q = I (7.56-7.57), Unique QR Factorization A = QR (7.58-7.60), Positive Definite Matrices & Unique Cholesky Factorization B = R^*R (7.61-7.63)",
      "result": "Full-rank square A = QR uniquely with Q unitary & R upper-tri positive diag (solves Rx = Q^*b); positive definite B = R^*R uniquely via QR of A (B = A^*A)"
    },
    {
      "sec": "7E (7.64-7.81)",
      "topic": "Singular Values sqrt(eig(T^*T)) (7.65-7.69), Linear-Map SVD Tv = sum s_k<v,e_k>f_k (7.70), SVD of T^* & T^dagger (7.75-7.79) & Compact Matrix SVD A = BDC^* (7.80)",
      "result": "Every T in L(V,W) diagonalizes across two ONBs; T^dagger w = sum (<w,f_k>/s_k)e_k; rank-m p x n matrix stores m(p+m+n) entries instead of pn"
    },
    {
      "sec": "7F (7.82-7.111)",
      "topic": "Operator Norm ||T|| = s_1 & ||T^*|| = ||T|| (7.82-7.91), Eckart-Young Best Rank-k Fit ||T-T_k|| = s_{k+1} (7.92), Polar T = S sqrt(T^*T) (7.93) & Volume s_1...s_n (7.95-7.111)",
      "result": "Ex 7.90 1/(j^2+k) on R^5: ||T|| = 0.810945, ||T^{-1}|| = 1.038e6; truncated SVD T_k achieves min_{rank<=k} ||T-S|| = s_{k+1}; T(B) = E(s_1 f_1..s_n f_n)"
    }
  ]
};
