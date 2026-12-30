window.CH07X12 = {
  "unit": "ch07x12",
  "date": "2026-12-07",
  "summary_rows": [
    {
      "ex": "7F.1-7F.4",
      "topic": "Reverse Triangle Inequality | ||S|| - ||T|| | <= ||S - T||, Spectral Radius Formula ||T|| = max |lambda| for Normal/Self-Adjoint T, and Maximum-Stretch Eigenvectors",
      "result": "7F.1 triangle ineq on S=(S-T)+T; 7F.2 7.88(a)+7E.7; 7F.3 ||Tv||=s_1||v|| <=> v in E(s_1^2, T^*T); 7F.4 <Tu,Tv>=<u,T^*Tv>=||T||^2<u,v>=0"
    },
    {
      "ex": "7F.5-7F.7",
      "topic": "Submultiplicativity ||ST|| <= ||S|| ||T||, 2x2 Counterexample to ||ST|| = ||TS||, and Operator-Norm Metric d(S, T) = ||S - T|| on L(V, W)",
      "result": "7F.5 ||STv|| <= ||S|| ||Tv|| <= ||S|| ||T|| ||v||; 7F.6 [[1,0],[0,0]] & [[0,1],[0,0]] give 1 vs 0; 7F.7 7.87(a-d) verify all 4 metric axioms"
    },
    {
      "ex": "7F.8-7F.9",
      "topic": "Openness of Invertible Operators (||I - T|| < 1 => Invertible; ||S - T|| < 1/||S^{-1}|| => Invertible) and Density of Invertible Operators in L(V)",
      "result": "7F.8(a) ||(I-T)v|| < ||v|| => Tv != 0; 7F.8(b) ||I - S^{-1}T|| <= ||S^{-1}|| ||S-T|| < 1; 7F.9 replace 0 singular values with eps/2 (or T + delta I)"
    },
    {
      "ex": "7F.10-7F.11",
      "topic": "Non-Isolated Singular Operators When dim V > 1 (0 < ||T - S|| < eps With S Singular) and Density of Diagonalizable Operators Over C",
      "result": "7F.10 perturb only e_1 -> (s_1 + eps/2)f_1 while keeping S e_n = 0 (n >= 2); 7F.11 perturb Schur diagonal entries to n distinct values within eps"
    }
  ]
};
