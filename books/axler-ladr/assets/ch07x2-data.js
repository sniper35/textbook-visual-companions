window.CH07X2 = {
  "unit": "ch07x2",
  "date": "2026-12-07",
  "ex7a14": [
    [
      -18.0,
      -12.0,
      -9.0
    ],
    [
      96.0,
      64.0,
      48.0
    ],
    [
      -90.0,
      -60.0,
      -45.0
    ]
  ],
  "summary_rows": [
    {
      "ex": "7A.12-7A.14",
      "topic": "Self-Adjoint + Skew Decomposition T = A + B (Over R & C), Adjoint Involution Superoperator A(T) = T^* Over R, and Non-ONB Symmetric Matrix Pitfall on P_2(R)",
      "result": "7A.12 A=(T+T^*)/2, B=(T-T^*)/2, [A,B]=(T^*T-TT^*)/2; 7A.13 dim V>=2: eigs {1,-1}, minpoly z^2-1 (dim V=1: {1}, z-1); 7A.14 <1,Tx>=1/2 != 0=<T1,x>"
    },
    {
      "ex": "7A.15-7A.18",
      "topic": "Self-Adjoint/Normal Inverses, Dimension n(n+1)/2 of Real Self-Adjoint Subspace, Failure of Complex Self-Adjoint Subspace, and Non-Subspace of Normal Operators",
      "result": "7A.15 (T^{-1})^*=(T^*)^{-1}; 7A.16 dim = n(n+1)/2; 7A.17 (iI)^* = -iI != iI; 7A.18 [[0,-1],[1,0]] + [[0,1],[1,0]] = [[0,0],[2,0]] not normal"
    },
    {
      "ex": "7A.19-7A.20",
      "topic": "Finite-Dimensional Hyponormal Theorem (||T^* v|| <= ||Tv|| => T Normal) and Three-Way Equivalence for Idempotents (P^2 = P: Self-Adjoint <=> Normal <=> P = P_U)",
      "result": "7A.19 sum(||Te_k||^2 - ||T^* e_k||^2) = 0 (7A.5) forces ||Te_k||=||T^*e_k|| on every ONB => ||Tv||=||T^*v||; 7A.20 V=null P (+) range P orth via 7.21(c)"
    },
    {
      "ex": "7A.21-7A.22",
      "topic": "Impossibility of Making Differentiation D on P_8(R) Normal Under Any Inner Product, and Explicit Normal Non-Self-Adjoint Operator on R^3",
      "result": "7A.21 normal => V = null D (+) range D (7.21c), contradicted by 1 in null D cap range D (1 = Dx); 7A.22 T(x,y,z) = (-y, x, z)"
    }
  ]
};
