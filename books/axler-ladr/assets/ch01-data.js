window.CH01 = {
  "unit": "ch01",
  "date": "2026-12-07",
  "ex12": [
    -7,
    22
  ],
  "ieee754_assoc_gap": 1.1102230246251565e-16,
  "summary_rows": [
    {
      "sec": "1A (1.1-1.6)",
      "topic": "Complex Field C, Scalars F in {R, C}, Multiplicative Inverse 1/(a+bi) & Digression on Fields",
      "result": "(2+3i)(4+5i) = -7+22i; (a-bi)/(a^2+b^2) inverts a+bi != 0; IEEE-754 float64 breaks associativity by 1e-16"
    },
    {
      "sec": "1A (1.7-1.18)",
      "topic": "Ordered Lists vs Sets, Coordinate Space F^n, Zero List 0 = (0,...,0) & Scalar Multiplication",
      "result": "(3,5) != (5,3) and (4,4) != (4,4,4); coordinatewise addition & scaling verified across 100 C^5 trials"
    },
    {
      "sec": "1B (1.19-1.32)",
      "topic": "Vector Space Axioms over F, Sequence Space F^inf, Function Space F^S & Uniqueness Theorems",
      "result": "Unique 0 (1.26), unique -v (1.27), 0v = 0 (1.30), a0 = 0 (1.31), and (-1)v = -v (1.32)"
    },
    {
      "sec": "1C (1.33-1.40)",
      "topic": "Three-Condition Subspace Test (1.34) & Sum V_1 + ... + V_m as Smallest Containing Subspace (1.40)",
      "result": "x_3 = 5x_4 + b is subspace iff b = 0 (1.35a); Ex 1.38 U + W = {(x,x,y,z) in F^4} (dim 3)"
    },
    {
      "sec": "1C (1.41-1.46)",
      "topic": "Direct Sums V_1 (+) ... (+) V_m, Zero-Decomposition Test (1.45) & Two-Subspace Test U cap W = {0} (1.46)",
      "result": "Ex 1.44 pairwise V_j cap V_k = {0} yet (0,1,0)+(0,0,1)+(0,-1,-1) = 0 breaks 3-way direct sum"
    }
  ]
};
