window.CH07X13 = {
  "unit": "ch07x13",
  "date": "2026-12-07",
  "summary_rows": [
    {
      "ex": "7F.12-7F.14",
      "topic": "||sqrt(T)|| = sqrt(||T||), Positive Norm Sandwich ||S - T|| <= max{||S||, ||T||} <= ||S + T||, and Projection Gap Theorem ||P_U - P_W|| < 1 => dim U = dim W",
      "result": "7F.12 max sqrt(lam_k) = sqrt(max lam_k); 7F.13 eigs(S-T) in [-M, M] & <(S+T)e_1,e_1> >= ||S||; 7F.14 dim U > dim W => U cap W^perp != {0} => ||P_U-P_W|| >= 1"
    },
    {
      "ex": "7F.15-7F.17",
      "topic": "Explicit Polar Decomposition of T(z_1,z_2,z_3) = (z_3, 2z_1, 3z_2), Openness of Positive Cone Around Positive Invertible S, and Riesz Functional Isometric Norm ||phi_u|| = ||u||",
      "result": "7F.15 S(z_1,z_2,z_3)=(z_3,z_1,z_2), sqrt(T^*T)=(2z_1,3z_2,z_3); 7F.16 delta = s_n(S); 7F.17 Cauchy-Schwarz |<v,u>|<=||u|| attained at u/||u||"
    },
    {
      "ex": "7F.18-7F.20",
      "topic": "Operator-vs-Frobenius Inequality max ||Te_k|| <= ||T|| <= sqrt(sum ||Te_k||^2) (Equality <=> rank <= 1), C^*-Identity ||T^*T|| = ||T||^2, and Normal ||T^k|| = ||T||^k",
      "result": "7F.18 s_1 = sqrt(sum s_k^2) <=> s_2..s_n = 0 <=> dim range T <= 1; 7F.19 max eig(T^*T) = s_1^2; 7F.20 sv(T^k) = sv(T)^k via (T^k)^*T^k = (T^*T)^k"
    },
    {
      "ex": "7F.21-7F.22",
      "topic": "Failure of Parallelogram Equality for Operator Norm When dim V, dim W > 1, and Courant-Fischer Subspace Min-Max min_{dim U = k} ||T|_U|| = s_{n-k+1}",
      "result": "7F.21 rank-1 S, T on orthogonal pairs give 1^2+1^2 != 2(1^2+1^2); 7F.22 U = span(e_{n-k+1}..e_n) gives <= s_{n-k+1}, U cap span(e_1..e_{n-k+1}) != {0} gives >="
    }
  ]
};
