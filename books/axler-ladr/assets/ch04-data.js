window.CH04 = {
  "unit": "ch04",
  "date": "2026-12-07",
  "quintic_p126_zeros": [
    -1.872782,
    -0.737226,
    0.624418,
    1.472889,
    5.512702
  ],
  "wilkinson12_shift": 0.013826,
  "bezout_coeffs_r_s": [
    "2/5",
    "-1/10",
    "-3/10",
    "1/10"
  ],
  "summary_rows": [
    {
      "sec": "4.1-4.4",
      "topic": "Complex Real/Imaginary Parts, Conjugate conj(z), Modulus |z| = sqrt(z conj(z)) & Triangle Inequality",
      "result": "z + conj(z) = 2 Re z, z conj(z) = |z|^2, conj(wz) = conj(w)conj(z), |w + z| <= |w| + |z| & ||w|-|z|| <= |w - z| (Ex 4.2)"
    },
    {
      "sec": "4.5-4.8",
      "topic": "Zeros of Polynomials, Linear Factor Lemma p(lambda) = 0 <=> p(z) = (z - lambda)q(z) & Degree Bound <= m Zeros",
      "result": "Degree m >= 1 => at most m zeros in F (4.8); forces uniqueness of polynomial coefficients & deg 0 = -inf"
    },
    {
      "sec": "4.9-4.11",
      "topic": "Linear-Algebra Proof of the Division Algorithm p = sq + r (deg r < deg s) via Degree-Staircase Basis of P_n(F)",
      "result": "1, z, ..., z^{m-1}, s, zs, ..., z^{n-m}s has distinct degrees 0..n (length n+1 = dim P_n(F)) => unique q, r"
    },
    {
      "sec": "4.12-4.13",
      "topic": "Fundamental Theorem of Algebra Over C & Unique Complete Linear Factorization p(z) = c(z - lambda_1)...(z - lambda_m)",
      "result": "Analytic minimum of |p(z)| + De Moivre k-th root perturbation (4.12); p. 126 quintic zeros [-1.87, -0.74, 0.62, 1.47, 5.51]"
    },
    {
      "sec": "4.14-4.16",
      "topic": "Conjugate Root Pairs Over R (p(lambda)=0 => p(conj(lambda))=0) & Unique Real Linear-Quadratic Factorization",
      "result": "p(x) = c prod (x - lambda_j) prod (x^2 + b_k x + c_k) with b_k^2 < 4c_k (4.16); odd degree => real zero (Ex 4.9)"
    }
  ]
};
