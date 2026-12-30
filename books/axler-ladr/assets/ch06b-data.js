window.CH06B = {
  "unit": "ch06b",
  "date": "2026-12-07",
  "sine_p5": {
    "c1": 0.9878621355746754,
    "c3": -0.1552714106334283,
    "c5": 0.005643117976346823,
    "l2_err_proj": 0.01077816492222062,
    "l2_err_taylor": 0.3445313423232148,
    "err_x3_proj": 0.0014159798138730084,
    "err_x3_taylor": 0.38387999194013267,
    "ratio_x3": 271.10555403338594
  },
  "pinv_data": {
    "pinv_6c21_num14": [
      [
        13,
        -5
      ],
      [
        3,
        1
      ],
      [
        -2,
        4
      ]
    ],
    "ex6c15_u": [
      1.4999999999999998,
      1.4999999999999998,
      2.1999999999999997,
      4.3999999999999995
    ],
    "ex6c17_a": "24",
    "ex6c17_b": "-203/10"
  },
  "summary_rows": [
    {
      "sec": "6C (6.46-6.54)",
      "topic": "Orthogonal Complement U^perp, Direct Sum V = U (+) U^perp (6.49), dim U^perp = dim V - dim U (6.51) & Double Complement (U^perp)^perp = U (6.52)",
      "result": "For finite-dim U <= V: V = U (+) U^perp, U = (U^perp)^perp, and U^perp = {0} <=> U = V (6.54; fails for inf-dim U in Ex 6C.16)"
    },
    {
      "sec": "6C (6.55-6.60)",
      "topic": "Orthogonal Projection P_U (6.55), Nine Algebraic/Norm Properties (6.57a-i), and Complement-Based Proof of Riesz Representation (6.58)",
      "result": "range P_U = U, null P_U = U^perp, P_U^2 = P_U, ||P_U v|| <= ||v||, P_U v = sum <v, e_k> e_k; Riesz v = (conj(phi(w))/||w||^2)w for w in (null phi)^perp"
    },
    {
      "sec": "6C (6.61-6.66)",
      "topic": "Best Subspace Approximation ||v - P_U v|| <= ||v - u|| (6.61) & Degree-5 L^2 Sine Approximation on [-pi, pi] vs Taylor Series (6.63-6.66)",
      "result": "u(x) = 0.987862x - 0.155271x^3 + 0.00564312x^5: at x = 3, |sin 3 - u(3)| = 0.00142 vs Taylor error 0.38388 (271x more accurate)"
    },
    {
      "sec": "6C (6.67-6.72)",
      "topic": "Bijection T|_{(null T)^perp} : (null T)^perp -> range T (6.67), Moore-Penrose Pseudoinverse T^dagger (6.68-6.69) & Minimum-Norm Best Fit (6.70-6.71)",
      "result": "TT^dagger = P_{range T}, T^dagger T = P_{(null T)^perp}; v = T^dagger w uniquely minimizes ||v|| among all minimizers of ||Tv - w||"
    }
  ]
};
