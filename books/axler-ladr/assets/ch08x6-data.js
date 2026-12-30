window.CH08X6 = {
  "unit": "ch08x6",
  "date": "2026-12-07",
  "summary_rows": [
    {
      "ex": "8D.1-8D.4",
      "topic": "Rank-1 Trace tr(<., v>w) = <w, v>, Idempotent Trace tr P = dim range P, Integrality of Re(tr T) & Im(tr T) When T^5 = T, and Adjoint Trace tr(T^*) = conj(tr T)",
      "result": "8D.1 ONB starting with v/||v|| gives <w,v>; 8D.2 basis of range P (+) null P gives diag(1..1,0..0); 8D.3 eigs in {0, 1, -1, i, -i}; 8D.4 8.55 sum <T^*e_k,e_k> = conj(tr T)"
    },
    {
      "ex": "8D.5-8D.7",
      "topic": "Positive Operator With tr T = 0 => T = 0, Nonnegativity tr(PQ) >= 0 of Orthogonal Projection Products, and Instant Third Eigenvalue 36 From Trace 12 = -48 + 24 + 36",
      "result": "8D.5 ONB eigs lam_k >= 0 sum to 0 => all lam_k = 0 => T = 0; 8D.6 tr(PQ) = tr(P^2 Q) = tr(PQP) >= 0 (since PQP >= 0!); 8D.7 tr = 51 - 40 + 1 = 12 => lam_3 = 36"
    },
    {
      "ex": "8D.8-8D.10",
      "topic": "Counterexample to tr(ST) = (tr S)(tr T), Nondegeneracy (tr(ST) = 0 for All S => T = 0), and Uniqueness of Trace Normalized by tau(ST) = tau(TS) & tau(I) = dim V",
      "result": "8D.8 S=T=I on dim V=2 gives 2 != 4; 8D.9 test S = P_{k,j} (or T^* on IPS); 8D.10 P_{j,k}=[P_{j,m},P_{m,k}] (j!=k) => tau=0, P_{j,j}-P_{1,1}=[P_{j,1},P_{1,j}] => tau(P_{j,j})=1"
    },
    {
      "ex": "8D.11-8D.13",
      "topic": "Basis-Invariance of sum_{j,k} |<Te_k, f_j>|^2 = tr(T^* T), Frobenius / Hilbert-Schmidt Inner Product <S, T> = tr(T^* S) on L(V, W), and Infinite-Dimensional Commutator D M_z - M_z D = I on P(F)",
      "result": "8D.11 Parseval sum_j |<Te_k,f_j>|^2 = ||Te_k||^2 = <T^*Te_k,e_k>; 8D.12 matches standard inner product on F^{mn}; 8D.13 S=D, T(p)=z p(z) on P(F) gives (ST-TS)(p) = (zp)' - z p' = p"
    }
  ]
};
