window.CH07X7 = {
  "unit": "ch07x7",
  "date": "2026-12-07",
  "hilbert_stats": [
    {
      "n": 1,
      "min_eig": 1.0,
      "max_eig": 1.0,
      "cond": 1.0
    },
    {
      "n": 2,
      "min_eig": 0.0657414540893351,
      "max_eig": 1.2675918792439982,
      "cond": 19.281470067903978
    },
    {
      "n": 3,
      "min_eig": 0.0026873403557735433,
      "max_eig": 1.4083189271236538,
      "cond": 524.056777586058
    },
    {
      "n": 4,
      "min_eig": 9.670230402258926e-05,
      "max_eig": 1.5002142800592426,
      "cond": 15513.738738932205
    },
    {
      "n": 5,
      "min_eig": 3.2879287721806786e-06,
      "max_eig": 1.5670506910982307,
      "cond": 476607.2502412829
    },
    {
      "n": 6,
      "min_eig": 1.0827994844022631e-07,
      "max_eig": 1.6188998589243386,
      "cond": 14951058.642385839
    }
  ],
  "det_H4_exact": "1/6048000",
  "summary_rows": [
    {
      "ex": "7C.14-7C.17",
      "topic": "Double-Sum Positivity sum_{j,k} <Tv_k, v_j> >= 0, Orthogonal Positive/Negative Part Split T = A - B, Null/Range of sqrt(T), and Real Polynomial sqrt(T) = p(T)",
      "result": "7C.14 ||sum sqrt(T)v_k||^2 >= 0; 7C.15 A=(|T|+T)/2, B=(|T|-T)/2; 7C.16 ||sqrt(T)v||^2=<Tv,v>; 7C.17 real Lagrange interpolation p(lambda_k)=sqrt(lambda_k)"
    },
    {
      "ex": "7C.18-7C.20",
      "topic": "Product of Positive Operators ST Positive <=> ST = TS, Infinitely Many Self-Adjoint Square Roots of I on F^2, and Gram-Matrix Positivity <Te_k, e_j> = <v_k, v_j>",
      "result": "7C.18 Fuglede/7A.9 + 7C.17 sqrt(S)=p(S) commutes with T => ST=(sqrt(S)sqrt(T))^2; 7C.19 [[cos t, sin t],[sin t, -cos t]]; 7C.20 v_k = sqrt(T)e_k"
    },
    {
      "ex": "7C.21-7C.22",
      "topic": "Positivity & Invertibility of the n x n Hilbert Matrix 1/(j + k - 1), and Norm-Maximizing Unit Vector as Top-Eigenvalue Eigenvector of Positive T",
      "result": "7C.21 1/(j+k-1) = int_0^1 x^{k-1} x^{j-1} dx with independent 1..x^{n-1} (det H_4 = 1/6048000); 7C.22 Parseval sum lambda_k^2 |<u,e_k>|^2 = lambda_max^2"
    },
    {
      "ex": "7C.23-7C.25",
      "topic": "Bijection Between All Inner Products on V and Invertible Positive Operators (<u,v>_T = <Tu,v>), Kernel Intersection null(S+T) = null S cap null T, and -f'' >= 0",
      "result": "7C.23 Riesz on v |-> [u,v]_new gives Tu; 7C.24 <(S+T)v,v>=0 => <Sv,v>=<Tv,v>=0 => Sv=Tv=0 (7.43); 7C.25 <-f'',f> = int (f')^2 >= 0 & self-adj (7A.31b)"
    }
  ]
};
