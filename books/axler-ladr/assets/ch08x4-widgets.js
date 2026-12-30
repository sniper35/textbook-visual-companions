/* Axler, Linear Algebra Done Right 4e, ch08x4 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH08X4 || {};
  const tb = document.getElementById('ch08x4-summary-tbody');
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
    const fig = document.getElementById('w-8b13-8b16-8b21-char-min-realization-builder');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "d1", "label": "Char-Poly Multiplicity d_1 of lambda_1 = 1 (1 <= d_1 <= 4)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 2}, {"key": "e1", "label": "Min-Poly Exponent e_1 of lambda_1 = 1 (Clamped to 1 <= e_1 <= d_1)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 2}, {"key": "preset", "label": "Or Inspect Section 8B Exercise Preset", "kind": "select", "val": "custom", "options": [["custom", "Interactive Sliders on C^{d_1 + 2}: q(z) = z (z - 1)^{d_1} (z - 3), p(z) = z (z - 1)^{e_1} (z - 3)"], ["ex16", "Exercise 8B.16 Shift on C^6: T(z_1, .., z_6) = (0, z_1, z_2, 0, z_4, 0) -> q = z^6, p = z^3"]]}];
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
      const lines = (function(s, D) { if (s.preset === 'ex16') {
  return [
    'Ex 8B.16 Shift T(z_1, .., z_6) = (0, z_1, z_2, 0, z_4, 0) on C^6: Jordan cycles have sizes (3, 2, 1) at lambda = 0.',
    'Characteristic Polynomial (8.26): q(z) = z^6  |  Minimal Polynomial (8B.6): p(z) = z^3 (since T^2 e_1 = e_3 ≠ 0 and T^3 = 0).',
    'Note Ex 8B.21 Canonical Realization of (p = z^3, q = z^6) uses J_3(0) (+) 0_3 (sizes (3, 1, 1, 1)), which also has min = z^3 and char = z^6.'
  ];
}
const d1 = s.d1;
const e1 = Math.min(s.e1, d1);
const n = 1 + d1 + 1;
const blk1 = 'J_' + e1 + '(1)' + (d1 > e1 ? ' (+) I_' + (d1 - e1) : '');
return [
  'Target Pair on C^' + n + ': Characteristic q(z) = z (z - 1)^' + d1 + ' (z - 3)  |  Minimal p(z) = z (z - 1)^' + e1 + ' (z - 3) (note p | q & same zeros {0, 1, 3}).',
  'Ex 8B.21 Block Operator: M(T) = diag([0], ' + blk1 + ', [3])  (' + (d1 === 2 && e1 === 2 ? 'matches Ex 8B.13' : (d1 === 2 && e1 === 1 ? 'matches Ex 8B.14' : 'general 8B.21 construction')) + ').',
  'Diagonalizable Check (5.62 & Ex 8A.15): ' + (e1 === 1 ? 'Yes (all min-poly exponents = 1, M(T) is diagonal).' : 'No (e_1 = ' + e1 + ' >= 2 gives non-zero nilpotent shift on G(1, T)).')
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
    const fig = document.getElementById('w-8b18-four-equal-local-indices-inspector');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "e", "label": "Largest Jordan Block Size e at Eigenvalue lambda on V = G(lambda, T) (+) W (dim W = 3)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { // Suppose G(lam, T) = J_e(lam) (+) J_1(lam) (dim G = e + 1) and W has dim 3 (T - lam I invertible on W)
const e = s.e;
const dimG = e + 1, dimW = 3, n = dimG + dimW;
const nulls = [], ranges = [];
for (let k = 0; k <= 5; k++) {
  const nk = (k === 0 ? 0 : Math.min(k, e) + 1);
  nulls.push(nk);
  ranges.push(n - nk);
}
return [
  'Model T on C^' + n + ': G(lambda, T) = J_' + e + '(lambda) (+) [lambda] (mult = ' + dimG + ') plus invertible 3D complement W.',
  'k = 0.5 dim null(T - lambda I)^k:  [' + nulls.join(', ') + ']  -> first k >= 1 with null^k = null^{k+1} is m = ' + e + '.',
  'k = 0.5 dim range(T - lambda I)^k: [' + ranges.join(', ') + ']  -> all four Ex 8B.18 indices (a), (b), (c), (d) equal ' + e + '.'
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
    const fig = document.getElementById('w-8b23-real-complexification-pairing-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "dim_mode", "label": "Select Real Operator T in L(R^n)", "kind": "select", "val": "odd5", "options": [["odd5", "Odd dim_R V = 5: Real 2x2 Defective Rotation Block (mult(i)=2, mult(-i)=2) (+) [lambda_real]"], ["even4", "Even dim_R V = 4: Double 90-Deg Rotation Block (mult(i)=2, mult(-i)=2, Zero Real Eigenvalues)"], ["odd3", "Odd dim_R V = 3: Book Ex 8.53 Real Matrix [[3,-1,-2],[3,2,-3],[1,2,0]] (Eigs 2+3i, 2-3i, 1)"]]}];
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
      const lines = (function(s, D) { const info = {
  odd5: [
    'dim_R V = 5 (odd): suppose T_C has non-real generalized eigenspace G(i, T_C) of multiplicity d = 2.',
    'Ex 8B.23(a)-(b) Conjugate Symmetry: u + iv in G(i, T_C) <=> u - iv in G(-i, T_C), forcing mult(-i, T_C) = 2 as well (paired sum = 4, even).',
    'Ex 8B.23(c)-(d): Remaining multiplicity 5 - 4 = 1 must belong to a real eigenvalue lambda in R (since non-real eigenvalues only come in even-sum pairs).'
  ],
  even4: [
    'dim_R V = 4 (even): T(x_1,x_2,x_3,x_4) = (-x_2, x_1 - x_4, -x_4, x_3) has T_C generalized eigenspaces G(i, T_C) and G(-i, T_C) each of dim 2.',
    'Paired multiplicity sum = 2 + 2 = 4 = dim V_C, leaving 0 real eigenvalues: showing odd dimension in Ex 8B.23(c)-(d) is essential.',
    'Notice (T_C - i I)^2 = 0 on G(i, T_C) corresponds to real minimal polynomial (z^2 + 1)^2.'
  ],
  odd3: [
    'Book Ex 8.53 Real Matrix M = [[3,-1,-2],[3,2,-3],[1,2,0]] on R^3 (odd dim = 3):',
    'Complexified M_C has conjugate pair 2 + 3i (mult 1) and 2 - 3i (mult 1) by Ex 8B.23(b), consuming 2 of the 3 dimensions.',
    'The 3rd eigenvalue must be real: lambda_3 = tr M - ((2+3i) + (2-3i)) = 5 - 4 = 1 in R (real eigenvector (1, 1, 1)).'
  ]
};
return info[s.dim_mode]; })(state, D);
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
