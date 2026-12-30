window.CH03X7 = {
  "unit": "ch03x7",
  "date": "2026-12-07",
  "summary_rows": [
    {
      "ex": "3C.10-3C.12",
      "topic": "2x2 Noncommutativity AB != BA, Matrix Distributivity & Emil Artin's Matrix-Free Proof of Associativity (AB)C = A(BC)",
      "result": "3C.12 identify matrices with T_A, T_B, T_C on standard F^k bases via 3.43: M((T_A T_B)T_C) = M(T_A(T_B T_C))"
    },
    {
      "ex": "3C.13",
      "topic": "Explicit Double-Sum Entry Formula for Matrix Cubes (A^3)_{j,k} = sum_p sum_r A_{j,p} A_{p,r} A_{r,k}",
      "result": "Expand ((AA)A)_{j,k} = sum_r (AA)_{j,r} A_{r,k} = sum_r (sum_p A_{j,p} A_{p,r}) A_{r,k} and distribute"
    },
    {
      "ex": "3C.14-3C.15",
      "topic": "Linearity of Transpose A -> A^t : F^{m,n} -> F^{n,m} & Order-Reversing Product Law (AC)^t = C^t A^t",
      "result": "((AC)^t)_{k,j} = (AC)_{j,k} = sum_r A_{j,r} C_{r,k} = sum_r (C^t)_{k,r} (A^t)_{r,j} = (C^t A^t)_{k,j}"
    },
    {
      "ex": "3C.16-3C.17",
      "topic": "Rank-1 Outer-Product Characterization A_{j,k} = c_j d_k & Five-Way Equivalence of Injectivity of T in L(V) With Full Column/Row Rank",
      "result": "3C.16 Theorem 3.56 A = C_{m x 1} R_{1 x n}; 3C.17 T inj <=> rk M(T) = n <=> cols indep/span <=> rows indep/span (3.57, 2.38, 2.42)"
    }
  ]
};
