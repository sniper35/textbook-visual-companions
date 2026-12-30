window.CH07X6 = {
  "unit": "ch07x6",
  "date": "2026-12-07",
  "a4_eigs": [
    0.381966,
    1.381966,
    2.618034,
    3.618034
  ],
  "summary_rows": [
    {
      "ex": "7C.1-7C.4",
      "topic": "Antisymmetry (T & -T Positive => T = 0), 4x4 Tridiagonal Second-Difference Matrix, All-Ones Matrix J_n, and Positive-Entry Non-Positive Symmetric Matrices",
      "result": "7C.1 <Tv,v>=0 + 7.16 => T=0; 7C.2 <Tv,v>=|z_1|^2+|z_1-z_2|^2+|z_2-z_3|^2+|z_3-z_4|^2+|z_4|^2 > 0; 7C.3 |sum z_k|^2 >= 0; 7C.4 A_{1,2}=A_{2,1}=3, rest 1"
    },
    {
      "ex": "7C.5-7C.8",
      "topic": "Nonnegative Diagonal in Every ONB, Cone Sum S + T Positive, Strictly Positive Perturbation S + T Invertible, and Pseudoinverse Positivity T <=> T^dagger",
      "result": "7C.5 M(T)_{k,k}=<Te_k,e_k>; 7C.7 <(S+T)v,v> >= <Sv,v> > 0 (7.43); 7C.8 eigs of T^dagger are 1/lambda_k > 0 and 0 in same ONB (7B.25, 7.38c)"
    },
    {
      "ex": "7C.9-7C.11",
      "topic": "Congruence Positivity of S^* T S on W, Positive Involution Fixed-Point Theorem (Tv = w & Tw = v => v = w), and Restriction T|_U Positive",
      "result": "7C.9 <S^*TSw,w>=<T(Sw),Sw> >= 0; 7C.10 T(v-w) = -(v-w) => -1 cannot be eig of positive T => v-w=0; 7C.11 T|_U self-adj (7B.19b) & <Tu,u>>=0"
    },
    {
      "ex": "7C.12-7C.13",
      "topic": "Positivity of All Powers T^k (k >= 1) and Rayleigh-Spectrum Bounds: T - alpha I Positive <=> alpha <= min eig(T), alpha I - T Positive <=> alpha >= max eig(T)",
      "result": "7C.12 diag(lambda_1^k, ..., lambda_n^k) >= 0 in ONB (7.38c); 7C.13 eigs of T - alpha I are lambda_k - alpha and eigs of alpha I - T are alpha - lambda_k (7.38b)"
    }
  ]
};
