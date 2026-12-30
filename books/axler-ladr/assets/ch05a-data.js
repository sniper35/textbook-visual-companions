window.CH05A = {
  "unit": "ch05a",
  "date": "2026-12-07",
  "krylov_rate_10_pct": 99.833,
  "krylov_rate_100_pct": 100.0,
  "ex528_eigenvalues": [
    "-1.6709",
    "0.5055",
    "1.4016",
    "-0.1181+1.5875i",
    "-0.1181-1.5875i"
  ],
  "summary_rows": [
    {
      "sec": "5A (5.1-5.12)",
      "topic": "Operators L(V), Invariant Subspaces Tu in U, Eigenvalues/Eigenvectors (5.7) & Independence of Distinct Eigenvectors (5.11)",
      "result": "1D invariant subspaces <-> eigenvectors; T - lambda I non-inj/non-surj/non-inv (5.7); at most dim V distinct eigenvalues (5.12)"
    },
    {
      "sec": "5A (5.13-5.18)",
      "topic": "Operator Powers T^m, Operator Polynomials p(T), Commutativity p(T)q(T) = (pq)(T) = q(T)p(T) & Invariance of null/range p(T)",
      "result": "Polynomials in a single operator T commute (5.17); null p(T) and range p(T) are always T-invariant (5.18)"
    },
    {
      "sec": "5B (5.19-5.26)",
      "topic": "Determinant-Free Existence of Complex Eigenvalues (5.19), Unique Monic Minimal Polynomial deg p <= dim V (5.22) & Krylov Shortcut (5.25)",
      "result": "Krylov list v..T^n v dependent + FTA => complex eigenvalue; re-measured p. 145 shortcut works >99.8% in [-10,10], >99.999% in [-100,100]"
    },
    {
      "sec": "5B (5.27-5.32)",
      "topic": "Zeros of Minimal Polynomial = Eigenvalues (5.27), Divisibility q(T) = 0 <=> p | q (5.29), Restrictions (5.31) & Invertibility p(0) != 0 (5.32)",
      "result": "Ex 5.26/5.28 minpoly 3 - 6z + z^5 has unsolvable quintic eigenvalues [-1.67, 0.51, 1.40, -0.12+-1.59i]"
    },
    {
      "sec": "5B (5.33-5.34)",
      "topic": "Even Nullity dim null(T^2 + bT + cI) When b^2 < 4c (5.33) & Existence of Real Eigenvalues on Odd-Dimensional Spaces (5.34)",
      "result": "2D cyclic planes span(w, Tw) force dim null(T^2+bT+cI) even => dim range(T^2+bT+cI) < dim V stays odd => induction yields real eigenvalue"
    }
  ]
};
