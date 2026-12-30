window.CH06X2 = {
  "unit": "ch06x2",
  "date": "2026-12-07",
  "summary_rows": [
    {
      "ex": "6A.13-6A.16",
      "topic": "Quadratic-Arithmetic Mean Inequality, Closest Unit Vector v/||v||, Planar Cosine Law <u,v> = ||u|| ||v|| cos theta & Well-Definedness of Angles in R^n",
      "result": "6A.13 CS with (1,..,1); 6A.14 Re<v,u> <= ||v|| with eq iff u=v/||v||; 6A.15 Law of Cosines; 6A.16 CS keeps quotient in [-1, 1] for arccos"
    },
    {
      "ex": "6A.17-6A.19",
      "topic": "Weighted Sum CS (sum a_k b_k)^2 <= (sum k a_k^2)(sum b_k^2/k), Improper Integral CS (int_1^inf f)^2 <= int_1^inf x^2 f^2 & Frobenius Eigenvalue Bound",
      "result": "6A.17 (sqrt(k)a_k)*(b_k/sqrt(k)); 6A.18b equality (finite) <=> f(x) = c/x^2 (c >= 0); 6A.19 push inner product via basis => |lambda|^2 <= sum |A_{j,k}|^2"
    },
    {
      "ex": "6A.20-6A.22",
      "topic": "Reverse Triangle Inequality | ||u|| - ||v|| | <= ||u - v||, Parallelogram Solve ||v|| = sqrt(17), and Product Bound ||u+v|| ||u-v|| <= ||u||^2 + ||v||^2",
      "result": "6A.20 apply 6.17 to (u-v)+v & (v-u)+u; 6A.21 (4^2+6^2)/2 - 3^2 = 17 => sqrt(17); 6A.22 AM-GM + parallelogram 6.21"
    },
    {
      "ex": "6A.23-6A.24",
      "topic": "Probabilistic/Averaging Sign Selection ||a_1 v_1 + ... + a_m v_m|| <= sqrt(m) (a_k in {+-1}), and Proof That max{|x|, |y|} Comes From No Inner Product",
      "result": "6A.23 average over 2^m signs equals sum ||v_k||^2 <= m; 6A.24 u=(1,0), v=(0,1) give 1^2+1^2 = 2 != 2(1^2+1^2) = 4 (violates 6.21)"
    }
  ]
};
