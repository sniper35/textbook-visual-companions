window.CH08X1 = {
  "unit": "ch08x1",
  "date": "2026-12-07",
  "summary_rows": [
    {
      "ex": "8A.1-8A.3",
      "topic": "Null-Dimension Trap (dim null T^4 = 8, dim null T^6 = 9 => dim null T^m = 9 for m >= 5), Krylov Cycle Independence, and V = null T (+) range T <=> null T^2 = null T",
      "result": "8A.1 strict step 8 < 9 forces null T^5 = null T^6 (8.2); 8A.2 apply T^{m-1-j} to isolate first nonzero coeff; 8A.3 null T cap range T = {0} <=> null T^2 = null T"
    },
    {
      "ex": "8A.4-8A.5",
      "topic": "Minimal Polynomial Divisibility (z - lambda)^m | min poly => dim null(T - lambda I)^m >= m, and Subadditivity dim null T^m <= m dim null T (Official Erratum: Hint Ex 3B.22)",
      "result": "8A.4 (T-lam I)^{m-1}v != 0 or strict chain of length m; 8A.5 induction via Ex 3B.22 dim null(T^{m-1} T) <= dim null T^{m-1} + dim null T"
    },
    {
      "ex": "8A.6-8A.9",
      "topic": "Decreasing Range Chain range T^k >= range T^{k+1}, Stabilization From range T^m = range T^{m+1}, Bound m = dim V, and Equivalence null T^m = null T^{m+1} <=> range T^m = range T^{m+1}",
      "result": "8A.6-8A.9 apply T to range T^m = range T^{m+1}, and link via Fundamental Theorem dim null T^k + dim range T^k = dim V (3.21)"
    },
    {
      "ex": "8A.10-8A.13",
      "topic": "Generalized Eigenvectors of T(w, z) = (z, 0), Real Split Minimal Polynomial <=> Basis of Generalized Eigenvectors, All Nonzero Generalized Eigenvectors => T - lambda I Nilpotent, and ST Nilpotent => TS Nilpotent",
      "result": "8A.10 C^2 \\ {(0,0)}; 8A.11 induct via 8.4 on T - lam_1 I; 8A.12 8.12 forbids >= 2 distinct eigenvalues; 8A.13 (TS)^{m+1} = T(ST)^m S = 0"
    }
  ]
};
