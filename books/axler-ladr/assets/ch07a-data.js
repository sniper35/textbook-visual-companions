window.CH07A = {
  "unit": "ch07a",
  "date": "2026-12-07",
  "spectral": {
    "ex7a14_g_inv_e2": [
      -36.0,
      192.0,
      -180.0
    ],
    "ex7a14_M_T_adj": [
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
    "ex730_eigs": [
      27,
      9,
      -15
    ],
    "ex733_eigs": [
      "2+3i",
      "2-3i"
    ]
  },
  "positive": {
    "a4_eigs": [
      0.381966,
      1.381966,
      2.618034,
      3.618034
    ],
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
    "det_H4_exact": "1/6048000"
  },
  "summary_rows": [
    {
      "sec": "7A (7.1-7.17)",
      "topic": "Adjoint T^* : W -> V (<Tv,w>=<v,T^*w>), Subspace Dualities null T^*=(range T)^perp (7.6), M(T^*)=(M(T))^* in ONBs (7.9), and Self-Adjoint Operators T = T^* (7.10-7.17)",
      "result": "Self-adjoint T has real eigs (7.12); over C, <Tv,v>=0 => T=0 (7.13) & <Tv,v> in R <=> T=T^* (7.14); over R & C, T=T^* & <Tv,v>=0 => T=0 (7.16)"
    },
    {
      "sec": "7A (7.18-7.25)",
      "topic": "Normal Operators TT^* = T^* T (7.18), Equal-Norm Test ||Tv|| = ||T^* v|| (7.20), Shared Eigenvectors Tv=lambda v <=> T^*v=conj(lambda)v (7.21e) & Orthogonal Eigenvectors (7.22-7.25)",
      "result": "For normal T: null T = null T^*, range T = range T^*, V = null T (+) range T; distinct-eig eigenvectors are orthogonal; over C, T = A + iB with [A,B] = 0"
    },
    {
      "sec": "7B (7.26-7.33)",
      "topic": "Invertible Quadratics T^2+bT+cI (b^2<4c, 7.26), Split Real Minimal Polynomial (7.27), Real Spectral Theorem (7.29) & Complex Spectral Theorem (7.31)",
      "result": "ONB of eigenvectors exists <=> T is self-adjoint (when F = R, Ex 7.30 diag(27,9,-15)) and <=> T is normal (when F = C, Ex 7.33 diag(2+3i, 2-3i))"
    },
    {
      "sec": "7C (7.34-7.43)",
      "topic": "Positive Operators (T=T^* & <Tv,v>>=0, 7.34), Six Equivalent Characterizations incl. T = R^* R (7.38a-f), Unique Positive Square Root sqrt(T) (7.39-7.42) & <Tv,v>=0 => Tv=0 (7.43)",
      "result": "T positive <=> T=T^* & eigs >= 0 <=> ONB diag >= 0 <=> positive sqrt <=> self-adjoint sqrt <=> T = R^* R; unique sqrt(T) acts as sqrt(lambda) on each eigenspace"
    }
  ]
};
