window.CH07X11 = {
  "unit": "ch07x11",
  "date": "2026-12-07",
  "summary_rows": [
    {
      "ex": "7E.10-7E.11",
      "topic": "Singular Values 1/s_n, ..., 1/s_1 of T^{-1}, Frobenius Sum ||Tv_1||^2 + ... + ||Tv_n||^2 = s_1^2 + ... + s_n^2, and Positive Trace sum <Tv_k, v_k> = sum s_k",
      "result": "7E.10 T^{-1}w = sum (1/s_k)<w,f_k>e_k (7.78) + 7E.8(c); 7E.11(a) 7A.5 invariance on SVD ONB e_k; 7E.11(b) apply (a) to sqrt(T)"
    },
    {
      "ex": "7E.12-7E.13",
      "topic": "Failure of sv(T^2) = sv(T)^2 Without Normality vs Equality for Normal T (Over R & C), and Double-Unitary Equivalence T_1 = S_1 T_2 S_2 <=> Same Singular Values",
      "result": "7E.12 [[0,1],[0,0]] gives (1,0) vs (0,0), while normal gives (T^2)^*T^2 = (T^*T)^2; 7E.13 map SVD ONBs S_2 e_k^{(1)} = e_k^{(2)} & S_1 f_k^{(2)} = f_k^{(1)}"
    },
    {
      "ex": "7E.14-7E.15",
      "topic": "Sharp Lower Norm Bound s_n ||v|| <= ||Tv|| and Singular-Value Sandwich s_1 >= |lambda| >= s_n for Every Eigenvalue lambda of T",
      "result": "7E.14 ||Tv||^2 = sum_{k=1}^n s_k^2|<v,e_k>|^2 >= s_n^2 ||v||^2; 7E.15 for unit eigvec Tv=lambda v, s_n <= |lambda| = ||Tv|| <= s_1 (7E.4 / 7E.14)"
    },
    {
      "ex": "7E.16-7E.17",
      "topic": "Commutativity of Adjoint and Pseudoinverse (T^*)^dagger = (T^dagger)^*, and Equivalence T Self-Adjoint <=> T^dagger Self-Adjoint",
      "result": "7E.16 apply 7.77 & 7.78 to SVD of T: both equal sum (1/s_k)<v,e_k>f_k; 7E.17 (T^dagger)^* = (T^*)^dagger = T^dagger when T=T^* (and apply to T^dagger via 6C.23)"
    }
  ]
};
