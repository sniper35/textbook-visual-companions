/* Axler, Linear Algebra Done Right 4e, ch07a - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07A || {};
  const tb = document.getElementById('ch07a-summary-tbody');
  if (tb && Array.isArray(D.summary_rows)) {
    const fields = ["sec", "topic", "result"];
    D.summary_rows.forEach(row => {
      const tr = document.createElement('tr');
      fields.forEach((f, idx) => {
        const td = document.createElement('td');
        if (idx === 0) {
          const b = document.createElement('b');
          b.textContent = String(row[f]);
          td.appendChild(b);
        } else {
          td.textContent = String(row[f]);
        }
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
  }
  (function () {
    const fig = document.getElementById('w-adjoint-nononb-pitfall-79-7a14');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "basis", "label": "Select Basis & Inner Product on P_2(R) for T(a x^2 + b x + c) = b x", "kind": "select", "val": "monomial_l2", "options": [["monomial_l2", "Ex 7A.14: Monomial Basis (1, x, x^2) Under L^2[0,1] (<p,q> = int_0^1 pq) -> M(T)^t ≠ M(T^*)"], ["legendre_l2", "Shifted Legendre ONB (e_1, e_2, e_3) Under L^2[0,1] -> M(T^*) = M(T)^t Reveals Asymmetry"], ["monomial_coeff", "Monomial Basis (1, x, x^2) Under Coefficient Dot Product -> Orthonormal, So T is Self-Adjoint"]]}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { const views = {
  monomial_l2: [
    'Basis B = (1, x, x^2) is not orthonormal in L^2[0,1]: Gram matrix G_{j,k} = 1/(j+k-1) has <1, x> = 1/2 ≠ 0.',
    'M(T, B) = [[0,0,0],[0,1,0],[0,0,0]] equals its transpose, yet <T(1), x> = <0, x> = 0 ≠ <1, T(x)> = <1, x> = 1/2.',
    'True Adjoint Matrix M(T^*, B) = G^{-1} M(T,B)^t G = [[-18,-12,-9],[96,64,48],[-90,-60,-45]] ≠ M(T, B) (no contradiction to 7.9).' 
  ],
  legendre_l2: [
    'Orthonormalizing (1, x, x^2) on [0,1] via GS gives e_1 = 1, e_2 = sqrt(3)(2x - 1), e_3 = sqrt(5)(6x^2 - 6x + 1).',
    'In this ONB, M(T) = [[0, 1/(2*sqrt(3)), -sqrt(5)/2], [0, 1, -3*sqrt(5/3)], [0, 0, 0]] is visibly non-symmetric.',
    'Theorem 7.9 Now Applies Exactly: M(T^*) = M(T)^t ≠ M(T), confirming T ≠ T^* on L^2[0,1].'
  ],
  monomial_coeff: [
    'If instead we equip P_2(R) with <a_0+a_1 x+a_2 x^2, b_0+b_1 x+b_2 x^2> = a_0 b_0 + a_1 b_1 + a_2 b_2:',
    'Now B = (1, x, x^2) is an orthonormal basis, so Theorem 7.9 applies directly to M(T, B) = diag(0, 1, 0).',
    'Here M(T^*) = diag(0, 1, 0)^t = M(T), and T = P_{span(x)} is self-adjoint under the coefficient inner product.'
  ]
};
return views[s.basis]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
  (function () {
    const fig = document.getElementById('w-normal-vs-nonnormal-norm-eig-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "op", "label": "Select 2x2 Operator T on F^2", "kind": "select", "val": "ex719", "options": [["ex719", "Example 7.19 & 7.33: [[2, -3], [3, 2]] (Normal, Not Self-Adjoint)"], ["ex7a29", "Exercise 7A.29 Trap: [[1, 1], [-1, 0]] (||Te_k|| = ||T^* e_k|| on Standard ONB, Yet not Normal)"], ["selfadj", "Self-Adjoint [[2, 3], [3, 7]] (Example 7.11 With c = 3)"], ["shear", "Non-Normal Shear [[1, 2], [0, 3]] (Distinct Real Eigs With Non-Orthogonal Eigenvectors)"]]}, {"key": "theta", "label": "Test Unit Vector Angle theta (deg) for v = (cos theta, sin theta)", "kind": "range", "min": 0, "max": 180, "step": 15, "val": 45}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { const mats = {
  ex719: [[2, -3], [3, 2]],
  ex7a29: [[1, 1], [-1, 0]],
  selfadj: [[2, 3], [3, 7]],
  shear: [[1, 2], [0, 3]]
};
const A = mats[s.op];
const rad = s.theta * Math.PI / 180;
const v = [Math.cos(rad), Math.sin(rad)];
const tv = [A[0][0]*v[0] + A[0][1]*v[1], A[1][0]*v[0] + A[1][1]*v[1]];
const tsv = [A[0][0]*v[0] + A[1][0]*v[1], A[0][1]*v[0] + A[1][1]*v[1]];
const n1 = Math.hypot(tv[0], tv[1]), n2 = Math.hypot(tsv[0], tsv[1]);
const comm = Math.abs((A[0][0]*A[0][0]+A[0][1]*A[0][1]) - (A[0][0]*A[0][0]+A[1][0]*A[1][0])) + Math.abs((A[0][0]*A[1][0]+A[0][1]*A[1][1]) - (A[0][0]*A[0][1]+A[1][0]*A[1][1]));
const notes = {
  ex719: 'TT^* = T^*T = 13 I: ||Tv|| === ||T^*v|| = sqrt(13) for all unit v; C^2 ONB eigvecs (i,1)/rt2, (-i,1)/rt2.',
  ex7a29: 'At theta=0 (e_1) & theta=90 (e_2), ||Te_k|| === ||T^*e_k|| (sqrt(2) and 1), yet at theta=45 ||Tv|| ≠ ||T^*v|| (counterexample to 7A.29).',
  selfadj: 'T = T^*: real eigenvalues (9+-sqrt(61))/2 with orthogonal real eigenvectors (7.22, 7.29).',
  shear: 'Non-normal: eigvecs (1,0) (lam=1) and (1,1) (lam=3) have <(1,0),(1,1)> = 1 ≠ 0, confirming 7.22 needs normality.'
};
return [
  'M(T) = [[' + A[0].join(', ') + '], [' + A[1].join(', ') + ']] | Test v = (' + v[0].toFixed(3) + ', ' + v[1].toFixed(3) + ') at theta = ' + s.theta + ' deg.',
  'Theorem 7.20 Norm Comparison: ||Tv|| = ' + n1.toFixed(5) + '  vs  ||T^* v|| = ' + n2.toFixed(5) + ' (|diff| = ' + Math.abs(n1 - n2).toExponential(2) + ').',
  notes[s.op]
]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
  (function () {
    const fig = document.getElementById('w-real-and-complex-spectral-diagonalizer-730-733');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Spectral Theorem Benchmark", "kind": "select", "val": "ex730", "options": [["ex730", "Example 7.30 (Real Spectral Theorem 7.29 on R^3): [[14,-13,8],[-13,14,8],[8,8,-7]]"], ["ex733", "Example 7.33 (Complex Spectral Theorem 7.31 on C^2): [[2,-3],[3,2]] -> diag(2+3i, 2-3i)"], ["lem726", "Lemma 7.26 & Ex 7B.18: T^2 + bT + cI With b = 2, c = 2 (b^2 = 4 < 4c = 8)"]]}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { const cases = {
  ex730: [
    'Real Self-Adjoint A = [[14,-13,8],[-13,14,8],[8,8,-7]] on R^3: A = A^t.',
    'Orthonormal Eigenvector Basis Q: e_1 = (1,-1,0)/sqrt(2),  e_2 = (1,1,1)/sqrt(3),  e_3 = (1,1,-2)/sqrt(6).',
    'Diagonalization Q^t A Q = diag(27, 9, -15), and V = E(27,T) (+) E(9,T) (+) E(-15,T) is an orthogonal direct sum (Ex 7B.14).'
  ],
  ex733: [
    'Normal A = [[2,-3],[3,2]] on C^2: A A^* = A^* A = 13 I (no real eigenvalues: minpoly z^2 - 4z + 13 has b^2 - 4c = -36 < 0).',
    'Complex Orthonormal Eigenvector Basis Q: e_1 = (i, 1)/sqrt(2) (lam_1 = 2 + 3i),  e_2 = (-i, 1)/sqrt(2) (lam_2 = 2 - 3i).',
    'Diagonalization Q^* A Q = diag(2 + 3i, 2 - 3i), and A^* = Q diag(2 - 3i, 2 + 3i) Q^* = 4I - A (Ex 7B.9 polynomial p(z) = 4 - z).'
  ],
  lem726: [
    'Lemma 7.26 on Ex 7.30 Self-Adjoint T (eigs 27, 9, -15) with b = 2, c = 2 (b^2 = 4 < 4c = 8):',
    'Eigenvalues of T^2 + 2T + 2I are 27^2+54+2 = 785,  9^2+18+2 = 101,  (-15)^2-30+2 = 197: all strictly >= c - b^2/4 = 1 > 0 (invertible & positive).',
    'Ex 7B.18 Counterexample Without T = T^*: 90-deg rotation S on R^2 with b = 0, c = 1 (0 < 4) gives S^2 + I = 0 (not invertible).'
  ]
};
return cases[s.ex]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
  (function () {
    const fig = document.getElementById('w-positive-square-root-2x2-explorer-741');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Entry a in T = [[a, b], [b, d]] (Ex 7.42 Uses a=1, b=1, d=1; Ex 7.35a Uses a=2, b=-1, d=1)", "kind": "range", "min": -1, "max": 4, "step": 1, "val": 1}, {"key": "b", "label": "Off-Diagonal b", "kind": "range", "min": -2, "max": 2, "step": 1, "val": 1}, {"key": "d", "label": "Entry d", "kind": "range", "min": -1, "max": 4, "step": 1, "val": 1}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { const a = s.a, b = s.b, d = s.d;
const tr = a + d, disc = Math.hypot(a - d, 2 * b);
const l1 = 0.5 * (tr + disc), l2 = 0.5 * (tr - disc);
const pos = l2 >= -1e-12;
// Eigenvector for l1:
let ux = 1, uy = 0;
if (Math.abs(b) > 1e-12) {
  ux = b; uy = l1 - a;
} else if (d > a) {
  ux = 0; uy = 1;
}
const un = Math.hypot(ux, uy);
ux /= un; uy /= un;
const vx = -uy, vy = ux;
if (pos) {
  const s1 = Math.sqrt(Math.max(l1, 0)), s2 = Math.sqrt(Math.max(l2, 0));
  const r00 = s1*ux*ux + s2*vx*vx, r01 = s1*ux*uy + s2*vx*vy, r11 = s1*uy*uy + s2*vy*vy;
  return [
    'Self-Adjoint T = [[' + a + ', ' + b + '], [' + b + ', ' + d + ']] | Eigenvalues: lam_1 = ' + l1.toFixed(4) + ',  lam_2 = ' + l2.toFixed(4) + ' (Both >= 0 => positive by 7.38b).',
    'Unique Positive Square Root sqrt(T) (7.39): [[' + r00.toFixed(4) + ', ' + r01.toFixed(4) + '], [' + r01.toFixed(4) + ', ' + r11.toFixed(4) + ']] with eigs ' + s1.toFixed(4) + ', ' + s2.toFixed(4) + '.',
    'Invertibility: ' + (l2 > 1e-12 ? 'lam_2 > 0 => T and sqrt(T) are strictly positive & invertible.' : 'lam_2 = 0 => null(sqrt(T)) = null T ≠ {0} (Ex 7C.16 & 7.43).')
  ];
}
const a1 = Math.max(l1, 0), a2 = Math.max(l2, 0), b1 = Math.max(-l1, 0), b2 = Math.max(-l2, 0);
return [
  'Self-Adjoint T = [[' + a + ', ' + b + '], [' + b + ', ' + d + ']] | Eigenvalues: lam_1 = ' + l1.toFixed(4) + ',  lam_2 = ' + l2.toFixed(4) + ' (lam_2 < 0 => not positive).',
  'Ex 7C.4 Note: Even when all entries > 0 (e.g. a=1, b=2, d=1 => lam_2 = -1), <T(1,-1),(1,-1)> < 0 makes T non-positive.',
  'Ex 7C.15 Jordan Split T = A - B: Positive A has eigs (' + a1.toFixed(3) + ', ' + a2.toFixed(3) + '), Positive B has eigs (' + b1.toFixed(3) + ', ' + b2.toFixed(3) + '), AB = BA = 0.'
]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
  (function () {
    const fig = document.getElementById('w-hilbert-positivity-vs-conditioning-7c21');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Hilbert Matrix Dimension n (1 <= n <= 6)", "kind": "range", "min": 1, "max": 6, "step": 1, "val": 4}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { const rows = (D.positive && D.positive.hilbert_stats) || [];
const r = rows[s.n - 1] || { n: s.n, min_eig: 9.67e-5, max_eig: 1.5002, cond: 15514 };
return [
  'n = ' + r.n + ' Hilbert Matrix H_{j,k} = 1/(j+k-1) = int_0^1 x^{k-1} x^{j-1} dx (Gram matrix of 1, x, .., x^{' + (r.n - 1) + '} in L^2[0,1]).',
  'Measured Spectrum: lam_max = ' + r.max_eig.toFixed(6) + ',  lam_min = ' + r.min_eig.toExponential(3) + ' > 0 (strictly positive & invertible for every n).',
  'Condition Number lam_max / lam_min = ' + r.cond.toExponential(3) + ': grows ~ O((1 + sqrt(2))^{4n} / sqrt(n)), motivating orthogonal Legendre bases over monomials.'
]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
})();
