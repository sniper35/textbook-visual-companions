window.CH06X5 = {
  "unit": "ch06x5",
  "date": "2026-12-07",
  "summary_rows": [
    {
      "ex": "6B.13-6B.16",
      "topic": "Gram-Schmidt Dependence Test (f_k = 0), Exactly 2^m Real Flag-Preserving Orthonormal Lists, Same-Orthogonality => Proportional Inner Products & Norm Equivalence",
      "result": "6B.13 dep <=> f_k = 0; 6B.14 +-e_k at each step => 2^m; 6B.15 <u,v>_1 = c<u,v>_2 (c = ||e_1||_1^2/||e_1||_2^2); 6B.16 c = sqrt(sum ||e_k||_1^2)"
    },
    {
      "ex": "6B.17-6B.19",
      "topic": "Complex Contraction ||Tv|| <= ||v|| With Sole Eigenvalue 1 Equals I, Simultaneous <u_k, v> = 1 Vector, and Biorthogonal Basis <v_j, u_k> = delta_{j,k}",
      "result": "6B.17 Schur upper-tri M(T) has diag 1s, ||Te_k||^2 = sum_{j<k}|A_{j,k}|^2 + 1 <= 1 => A = I; 6B.18-19 apply Riesz 6.42 to dual functionals phi_k"
    },
    {
      "ex": "6B.20-6B.21",
      "topic": "Simultaneous Schur Theorem for Arbitrary Commuting Families Over C, and Power Decay ||T^m v|| <= eps ||v|| When All Eigenvalues Satisfy |lambda| < 1",
      "result": "6B.20 apply Gram-Schmidt 6.32 to simultaneous upper-tri basis of Ex 5E.9(b); 6B.21 Schur basis + upper-tri entry bound O(m^{n-1} r^m) -> 0"
    },
    {
      "ex": "6B.22-6B.23",
      "topic": "Infinite-Dimensional Failure of Riesz Representation for phi(f) = f(0) on C[-1, 1], and Metric Completeness of Finite-Dim V + Closedness of Finite-Dim Subspaces",
      "result": "6B.22 test f_m(x) = max(0, 1 - m|x|) or f(x) = x^2 g(x) => g(x)=0 for x!=0 => g=0 contradiction; 6B.23 Parseval isometry V ~= F^n"
    }
  ]
};
