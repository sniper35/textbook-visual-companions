window.CH05B = {
  "unit": "ch05b",
  "date": "2026-12-07",
  "commuting_2x2_count": 674609,
  "total_2x2_pairs": 214358881,
  "commuting_2x2_pct": 0.3147,
  "summary_rows": [
    {
      "sec": "5C (5.35-5.41)",
      "topic": "Operator Matrix M(T), Upper-Triangular Flag Criterion span(v_1..v_k) Invariant (5.39), Annihilator prod(T-lambda_k I)=0 (5.40) & Diagonal Entries = Eigenvalues (5.41)",
      "result": "M(T) upper-triangular <=> Tv_k in span(v_1..v_k) for k=1..n; diagonal entries of upper-triangular M(T) are the exact eigenvalues of T"
    },
    {
      "sec": "5C (5.43-5.47)",
      "topic": "Upper-Triangularizability <=> Minimal Polynomial Splits Into Linear Factors (5.44) & Universal Complex Upper-Triangularizability (5.47)",
      "result": "Ex 5.43 minpoly (z^2+1)(z-3)^2 has no upper-triangular matrix over R, yet upper-triangularizes over C; every complex operator upper-triangularizes"
    },
    {
      "sec": "5D (5.48-5.59)",
      "topic": "Diagonalizable Operators, Eigenspaces E(lambda, T), Direct Sums (5.54), Four Equivalent Characterizations (5.55) & Distinct-Eigenvalue Sufficiency (5.58)",
      "result": "Diagonalizable <=> eigenbasis <=> V = (+) E(lambda_k, T) <=> dim V = sum dim E(lambda_k, T); computes T^100(0,0,1) in closed form (Ex 5.59)"
    },
    {
      "sec": "5D (5.60-5.67)",
      "topic": "Diagonalizability <=> Distinct Linear Factors in Minimal Polynomial (5.62), Restriction Inheritance (5.65) & Gershgorin Disk Theorem (5.67)",
      "result": "Ex 5.60 3-6z+z^5 diagonalizable without radical roots; every eigenvalue lies in some row disk |z - A_{j,j}| <= sum_{k!=j} |A_{j,k}|"
    },
    {
      "sec": "5E (5.71-5.81)",
      "topic": "Commuting Operators ST = TS, Eigenspace Invariance (5.75), Simultaneous Diagonalization (5.76), Common Eigenvector (5.78), Simultaneous Triangularization (5.80) & Sum/Product Spectra (5.81)",
      "result": "Re-measured Book p. 175: exactly 674,609 of 214,358,881 (0.3147%) 2x2 pairs in [-5,5] commute; over C, eig(S+T) <= eig(S)+eig(T) & eig(ST) <= eig(S)*eig(T)"
    }
  ]
};
