window.CH07X10 = {
  "unit": "ch07x10",
  "date": "2026-12-07",
  "ex7e6_sv": [
    7.745967,
    3.464102,
    0.0
  ],
  "summary_rows": [
    {
      "ex": "7E.1-7E.3",
      "topic": "Zero Map <=> All Singular Values 0, Schmidt Pair Characterization (Tv = sw & T^*w = sv), and Nilpotent Operator With Spectrum {0} & Singular Values {5, 0}",
      "result": "7E.1 T=0 <=> T^*T=0 <=> eig(T^*T)={0}; 7E.2 T^*Tv = s^2 v with w = Tv/s; 7E.3 T(z_1,z_2) = (0, 5z_1) on C^2 has eig {0} & sv {5, 0}"
    },
    {
      "ex": "7E.4-7E.6",
      "topic": "Unit-Sphere Norm Image {||Tv|| : ||v||=1} = [s_n, s_1], Singular Values of T(x,y) = (-4y, x), and Singular Values of Differentiation D on (P_2(R), int_0^1 pq)",
      "result": "7E.4 arc (cos t)e_n + (sin t)e_1 sweeps [s_n, s_1]; 7E.5 sv = 4, 1; 7E.6 in Legendre ONB (6.34), D^*D = diag(0, 12, 60) => sv = 2*sqrt(15), 2*sqrt(3), 0"
    },
    {
      "ex": "7E.7-7E.8",
      "topic": "Singular Values |lambda_k| of Self-Adjoint / Complex Normal Operators, and Uniqueness & Subspace Properties of Any SVD Expansion sum s_k <v,e_k> f_k",
      "result": "7E.7 T^*T e_k = |lambda_k|^2 e_k; 7E.8 f_1..f_m ONB of range T, e_1..e_m ONB of (null T)^perp, T^*Te_k = s_k^2 e_k, TT^*w = sum s_k^2<w,f_k>f_k"
    },
    {
      "ex": "7E.9",
      "topic": "Equality of the Positive Singular Values of T and T^* for Arbitrary T in L(V, W) (Even When dim V != dim W)",
      "result": "7E.9 SVD Tv = sum_{k=1}^m s_k<v,e_k>f_k gives T^*w = sum_{k=1}^m s_k<w,f_k>e_k (7.77); by Ex 7E.8(c) applied to T^*, positive sv(T^*) are s_1..s_m"
    }
  ]
};
