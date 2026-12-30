/* Axler, Linear Algebra Done Right 4e, ch07x4 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X4 || {};
  const tb = document.getElementById('ch07x4-summary-tbody');
  if (tb && Array.isArray(D.summary_rows)) {
    const fields = ["ex", "topic", "result"];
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
    const fig = document.getElementById('w-7b1-7b6-complex-normal-spectrum-classifier');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "preset", "label": "Select Complex Eigenvalue Pair (lam_1, lam_2) on ONB of C^2", "kind": "select", "val": "proj", "options": [["proj", "Ex 7B.3 & 7B.6: lam_1 = 1, lam_2 = 0 -> T^9 = T^8 => Orthogonal Projection P_U (Self-Adjoint & Idempotent)"], ["selfadj", "Ex 7B.1: lam_1 = 3, lam_2 = -2 (Both Real) -> Self-Adjoint (T = T^*)"], ["skew", "Ex 7B.4: lam_1 = 3i, lam_2 = -2i (Purely Imaginary) -> Skew (T^* = -T)"], ["scalar", "Ex 7B.2: lam_1 = 2 + i, lam_2 = 2 + i (Single Eigenvalue) -> Scalar Multiple (2 + i)I"], ["general", "General Normal: lam_1 = 2 + 3i, lam_2 = 1 - i -> Normal, Neither Self-Adjoint Nor Skew"]]}];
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
      const lines = (function(s, D) { const data = {
  proj: [
    'Eigenvalues: {1, 0} subseteq {0, 1} (satisfies lam^9 = lam^8).',
    'Ex 7B.1 & 7B.4: All eigs real => T = T^* (self-adjoint); not purely imaginary => not skew.',
    'Ex 7B.3 & 7B.6: Eigs in {0, 1} <=> T = P_U (with U = E(1, T)), satisfying T = T^* and T^2 = T.'
  ],
  selfadj: [
    'Eigenvalues: {3, -2} subseteq R.',
    'Ex 7B.1: conj(3) = 3 and conj(-2) = -2 => M(T^*) = diag(3, -2) = M(T) => T is self-adjoint.',
    'Ex 7B.11 Cube Root: S = Q diag(3^{1/3}, -2^{1/3}) Q^* = Q diag(1.4422, -1.2599) Q^* satisfies S^3 = T.'
  ],
  skew: [
    'Eigenvalues: {3i, -2i} subseteq iR (real parts equal 0).',
    'Ex 7B.4: conj(3i) = -3i and conj(-2i) = 2i => M(T^*) = diag(-3i, 2i) = -M(T) => T is skew (T^* = -T).',
    'Not self-adjoint (eigs not real) and not a projection.'
  ],
  scalar: [
    'Single Eigenvalue: eig(T) = {2 + i}.',
    'Ex 7B.2: In an ONB of eigenvectors e_1, .., e_n, every basis vector has Te_k = (2 + i)e_k => T = (2 + i)I.',
    'Contrast non-normal J = [[2+i, 1], [0, 2+i]]: also has single eigenvalue 2+i, yet J ≠ (2+i)I.'
  ],
  general: [
    'Eigenvalues: {2 + 3i, 1 - i} (neither all real nor all purely imaginary).',
    'M(T^*) = diag(2 - 3i, 1 + i) commutes with M(T) = diag(2 + 3i, 1 - i), so T is normal.',
    'Ex 7B.9 Polynomial Adjoint: T^* = p(T) with degree-1 line p(z) = ((2+4i)/(1+4i)).. interpolating conj(lam_k).' 
  ]
};
return data[s.preset]; })(state, D);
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
    const fig = document.getElementById('w-7b9-7b12-lagrange-adjoint-and-fuglede-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b", "label": "Imaginary Part b in Eigenvalues lam = 2 +- b*i of Real-Entry Normal Matrix [[2, -b], [b, 2]]", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const b = s.b;
// T = [[2, -b], [b, 2]] has eigs 2 + b*i and 2 - b*i.
// Notice conj(2 + b*i) = 2 - b*i = 4 - (2 + b*i), and conj(2 - b*i) = 2 + b*i = 4 - (2 - b*i).
// So p(z) = 4 - z satisfies p(T) = 4I - T = [[2, b], [-b, 2]] = T^* EXACTLY.
// What matrices S commute with T = 2I + b*J (where J = [[0,-1],[1,0]])? Exactly S = [[alpha, -beta], [beta, alpha]].
return [
  'Normal T = [[2, ' + (-b) + '], [' + b + ', 2]] on C^2: distinct eigenvalues mu_1 = 2 + ' + b + 'i,  mu_2 = 2 - ' + b + 'i.',
  'Ex 7B.9 Lagrange Polynomial p(z) Interpolating p(2 +- ' + b + 'i) = 2 -+ ' + b + 'i: p(z) = 4 - z => p(T) = 4I - T = [[2, ' + b + '], [' + (-b) + ', 2]] === T^*.',
  'Ex 7B.12 Fuglede Verification: Any S commuting with T satisfies S T^* = S(4I - T) = 4S - ST = 4S - TS = (4I - T)S = T^* S.'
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
    const fig = document.getElementById('w-7b10-7b11-spectral-roots-calculator');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "l1", "label": "First Real Eigenvalue lam_1 of Self-Adjoint T (Negative Allowed)", "kind": "range", "min": -27, "max": 27, "step": 9, "val": 27}, {"key": "l2", "label": "Second Real Eigenvalue lam_2 of Self-Adjoint T (Ex 7.30 Uses 27, 9, -15)", "kind": "range", "min": -27, "max": 27, "step": 6, "val": -15}];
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
      const lines = (function(s, D) { const l1 = s.l1, l2 = s.l2;
const c1 = Math.cbrt(l1), c2 = Math.cbrt(l2);
const s1_str = l1 >= 0 ? Math.sqrt(l1).toFixed(4) : (Math.sqrt(-l1).toFixed(4) + 'i');
const s2_str = l2 >= 0 ? Math.sqrt(l2).toFixed(4) : (Math.sqrt(-l2).toFixed(4) + 'i');
const hasRealSqrt = (l1 >= 0 && l2 >= 0);
return [
  'Self-Adjoint T = Q diag(' + l1 + ', ' + l2 + ') Q^* in Orthonormal Eigenvector Basis Q.',
  'Ex 7B.11 Real Self-Adjoint Cube Root (Works Over both R and C): S_cbrt = Q diag(' + c1.toFixed(4) + ', ' + c2.toFixed(4) + ') Q^* satisfies S_cbrt^3 === T.',
  'Ex 7B.10 Complex Normal Square Root: S_sqrt = Q diag(' + s1_str + ', ' + s2_str + ') Q^* satisfies S_sqrt^2 === T over C (' + (hasRealSqrt ? 'also real positive over R' : 'requires F = C since a negative eigenvalue lacks a 1D real square root') + ').'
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
