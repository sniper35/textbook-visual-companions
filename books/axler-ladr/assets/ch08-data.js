window.CH08 = {
  "unit": "ch08",
  "date": "2026-12-07",
  "geig_data": {
    "ex815b_norm_M2": 116.6533,
    "ex815b_norm_M3": 0.0,
    "ex838_block_matrix": [
      [
        6.0,
        3.0,
        0.0
      ],
      [
        0.0,
        6.0,
        0.0
      ],
      [
        0.0,
        0.0,
        7.0
      ]
    ],
    "cayley_hamilton_norm": 0.0
  },
  "jordan_trace_data": {
    "ex8c2_row0_sqrt": [
      "1",
      "1",
      "-3/4",
      "-3/8",
      "15/16"
    ],
    "ex8c5_jordan": [
      [
        2.0,
        1.0
      ],
      [
        -4.440892098500626e-16,
        1.9999999999999998
      ]
    ],
    "ex853_trace": 5,
    "ex8d7_third_eig": 36
  },
  "summary_rows": [
    {
      "sec": "8A (8.1-8.18)",
      "topic": "Stabilizing Null Chain null T^{dim V} = null T^{dim V+1} (8.1-8.3), Direct Sum V = null T^n (+) range T^n (8.4), Generalized Eigenvectors (8.8-8.12) & Nilpotent Operators T^{dim V} = 0 (8.14-8.18)",
      "result": "Over C, V has a basis of generalized eigenvectors; nilpotent T <=> min poly z^m <=> strictly upper-triangular M(T) in some basis"
    },
    {
      "sec": "8B (8.19-8.38)",
      "topic": "Generalized Eigenspaces G(lambda, T) = null(T - lambda I)^{dim V} (8.19-8.20), Decomposition V = G(lambda_1, T) (+) ... (+) G(lambda_m, T) (8.22), Characteristic Polynomial & Cayley-Hamilton q(T) = 0 (8.26-8.38)",
      "result": "Multiplicity d_k = dim G(lambda_k, T) sums to dim V, equals diagonal count in any upper-tri M(T) (8.31), and gives block-diag upper-tri M(T) (8.37)"
    },
    {
      "sec": "8C (8.39-8.46)",
      "topic": "Nilpotent Taylor Square Root of I + N (8.39), Square Roots of Invertible Complex Operators (8.41), Nilpotent Cycle Decomposition & Jordan Form (8.44-8.46)",
      "result": "Every invertible T on complex V has a square root; every nilpotent T (over R or C) and every T on complex V has a Jordan basis with superdiagonal 1s"
    },
    {
      "sec": "8D (8.47-8.57)",
      "topic": "Matrix & Operator Trace tr(AB) = tr(BA) (8.47-8.51), Complex Eigenvalue Sum & Characteristic Coefficient (8.52-8.54), ONB Formula sum <Te_k, e_k> (8.55) & ST - TS != I (8.57)",
      "result": "tr T is basis-independent, linear with tr(ST) = tr(TS), equals sum d_k lambda_k over C, and forbids ST - TS = I on finite-dimensional V"
    }
  ]
};
