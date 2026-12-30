window.CH06A = {
  "unit": "ch06a",
  "date": "2026-12-07",
  "cgs_loss": 0.7071067811865475,
  "mgs_loss": 7.071067811865477e-09,
  "riesz_p2_err": 1.2659745844227182e-12,
  "riesz_p5_err": 2.7732080983463235e-12,
  "summary_rows": [
    {
      "sec": "6A (6.1-6.12)",
      "topic": "Inner Products <u, v> (First-Slot Linear, Conjugate-Symmetric), Induced Norm ||v|| = sqrt(<v,v>), Orthogonality & Pythagorean Theorem (6.12)",
      "result": "<u, lambda v> = conj(lambda)<u, v> (6.6e); ||lambda v|| = |lambda| ||v|| (6.9b); <u, v> = 0 => ||u + v||^2 = ||u||^2 + ||v||^2 (6.12)"
    },
    {
      "sec": "6A (6.13-6.21)",
      "topic": "Orthogonal Decomposition u = (<u,v>/||v||^2)v + w (6.13), Cauchy-Schwarz |<u,v>| <= ||u|| ||v|| (6.14), Triangle Inequality (6.17) & Parallelogram Equality (6.21)",
      "result": "CS equality <=> linearly dependent; triangle equality <=> <u,v> = ||u|| ||v|| (nonneg multiple); ||u+v||^2 + ||u-v||^2 = 2(||u||^2 + ||v||^2)"
    },
    {
      "sec": "6B (6.22-6.31)",
      "topic": "Orthonormal Lists, Norm Identity ||sum a_k e_k||^2 = sum |a_k|^2 (6.24), Linear Independence (6.25), Bessel's Inequality (6.26) & Parseval Expansion (6.30)",
      "result": "On orthonormal basis e_1..e_n: v = sum <v, e_k> e_k, ||v||^2 = sum |<v, e_k>|^2, <u, v> = sum <u, e_k> conj(<v, e_k>) (Ex 6.31: 7,-4,1,2)"
    },
    {
      "sec": "6B (6.32-6.38)",
      "topic": "Gram-Schmidt Procedure (6.32), Legendre Basis of P_2(R) (6.34), Orthonormal Basis Existence/Extension (6.35-6.36) & Schur's Theorem (6.37-6.38)",
      "result": "Preserves prefix spans span(v_1..v_k) = span(e_1..e_k); turns 5.44/5.47 upper-triangular bases into orthonormal bases (Schur's theorem over C)"
    },
    {
      "sec": "6B (6.39-6.45)",
      "topic": "Linear Functionals V' = L(V, F) & Riesz Representation Theorem phi(u) = <u, v> With v = sum conj(phi(e_k)) e_k (6.42-6.43)",
      "result": "Ex 6.44: int_{-1}^1 p(t)cos(pi t)dt represented in P_2(R) by q(x) = 15/(2 pi^2) * (1 - 3x^2) (verified to < 10^{-11})"
    }
  ]
};
