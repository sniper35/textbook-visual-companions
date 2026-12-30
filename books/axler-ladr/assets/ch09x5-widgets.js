/* Axler, Linear Algebra Done Right 4e, ch09x5 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH09X5 || {};
  const tb = document.getElementById('ch09x5-summary-tbody');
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
    const fig = document.getElementById('w-9d2-9d3-tensor-dependence-and-zero-sum-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c", "label": "Third-Coordinate Offset delta in v_3 = (1, 2, delta) Alongside v_1 = (1, 0, 0), v_2 = (0, 1, 0) in R^3 (delta = 0 Is Ex 9D.2)", "kind": "range", "min": 0, "max": 3, "step": 1, "val": 0}];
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
      const lines = (function(s, D) { // With w_1 = (0,0,-1), w_2 = (0,0,-2), w_3 = (0,0,1), T1+T2+T3 has col 3 equal to -v_1 - 2 v_2 + v_3 = (0, 0, delta).
const d = s.c;
return [
  'Six Distinct R^3 Vectors: v_1=(1,0,0), v_2=(0,1,0), v_3=(1,2,' + d + '),  w_1=(0,0,-1), w_2=(0,0,-2), w_3=(0,0,1).',
  d === 0 ? 'Ex 9D.2 (delta = 0, v_3 = v_1 + 2 v_2): v_1(x)w_1 + v_2(x)w_2 + v_3(x)w_3 = 0_3x3 identically, while T_1, T_2, T_3 have non-proportional coordinates (-1,0), (0,-2), (1,2).' : 'Ex 9D.3 (delta = ' + d + ' ≠ 0 => v_1, v_2, v_3 linearly independent): sum v_k(x)w_k = [[0,0,0],[0,0,0],[0,0,' + d + ']] ≠ 0: no nonzero (w_1, w_2, w_3) can make sum = 0.',
  'Ex 9D.8 Universal Property Check (at delta = 0): for any bilinear Gamma : R^3 x R^3 -> U (e.g. dot product or cross product), Gamma(v_1,w_1) + Gamma(v_2,w_2) + Gamma(v_3,w_3) = 0.'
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
    const fig = document.getElementById('w-9d4-9d7-matrix-rank-tensor-decomposition-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "preset", "label": "Select 3x3 Matrix / Tensor in F^3 (x) F^3", "kind": "select", "val": "rk1", "options": [["rk1", "Ex 9D.5 Pure Tensor v (x) w: v = (1, -2, 3), w = (2, 0, -1) -> Rank 1"], ["rk2", "Ex 9D.4 & 9D.6 Two-Term Sum e_1(x)f_1 + e_2(x)f_2 -> Rank 2 (Not Pure Tensor)"], ["rk3", "Ex 9D.7 Three-Term Sum I_3 = e_1(x)f_1 + e_2(x)f_2 + e_3(x)f_3 -> Rank 3 (Not in 2-Term Set)"]]}];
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
      const lines = (function(s, D) { const rows = {
  rk1: [
    'Outer-Product Matrix (9.76): A = [[2, 0, -1], [-4, 0, 2], [6, 0, -3]] = (1, -2, 3) (x) (2, 0, -1).',
    'Ex 9D.5 Characterization: col-space = span((1, -2, 3)) has dimension 1 <= 1  <=>  belongs to {v (x) w : v in F^3, w in F^3}.',
    'Ex 9D.1 Check: since v ≠ 0 and w ≠ 0, v (x) w ≠ 0 (||v (x) w||_F = ||v|| ||w|| = sqrt(14)*sqrt(5) = sqrt(70)).'
  ],
  rk2: [
    'Matrix A = [[1, 0, 0], [0, 1, 0], [0, 0, 0]] <-> T = e_1 (x) f_1 + e_2 (x) f_2 in F^3 (x) F^3.',
    'Ex 9D.4 & 9D.5: rank(A) = 2 > 1, so T cannot equal v (x) w: proving {v (x) w} is not closed under addition (not a subspace).',
    'Ex 9D.6: rank(A) = 2 <= 2  <=>  T belongs to {v_1 (x) w_1 + v_2 (x) w_2}.'
  ],
  rk3: [
    'Matrix A = I_3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]] <-> T = e_1 (x) f_1 + e_2 (x) f_2 + e_3 (x) f_3 in F^3 (x) F^3.',
    'Ex 9D.7 Proof: any v_1 (x) w_1 + v_2 (x) w_2 corresponds to a matrix whose columns lie in span(v_1, v_2) of rank <= 2.',
    'Because rank(I_3) = 3 > 2, T is not in {v_1 (x) w_1 + v_2 (x) w_2}: proving proper inclusion whenever dim V > 2 and dim W > 2.'
  ]
};
return rows[s.preset]; })(state, D);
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
    const fig = document.getElementById('w-9d9-9d13-multiqubit-tensor-operator-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "d", "label": "Single-Factor Dimension d = dim V_k (d = 2 Models Quantum Qubits C^2)", "kind": "range", "min": 2, "max": 4, "step": 1, "val": 2}, {"key": "m", "label": "Number of Tensor Factors m in V_1 (x) .. (x) V_m (2 <= m <= 6)", "kind": "range", "min": 2, "max": 6, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const d = s.d, m = s.m;
const dimCart = m * d;
const dimTens = Math.pow(d, m);
// Suppose ||v_k|| = sqrt(k + 1) for k = 1.m
let prodNorm = 1;
const fStr = [];
for (let k = 1; k <= m; k++) { const nk = Math.sqrt(k + 1); prodNorm *= nk; fStr.push('rt(' + (k+1) + ')'); }
return [
  'm = ' + m + ' Spaces of Dimension d = ' + d + ': Cartesian dim(V^' + m + ') = ' + dimCart + '  vs  Tensor dim(V^{(x)' + m + '}) = ' + d + '^' + m + ' = ' + dimTens + ' (9.89).',
  'Ex 9D.12-13 Multi-Factor Inner Product & ONB: tensoring ONBs of size ' + d + ' produces an ONB of ' + dimTens + ' pure tensors; for ||v_k|| = [' + fStr.join(', ') + '], ||v_1(x)..(x)v_' + m + '|| = ' + prodNorm.toFixed(4) + '.',
  'Ex 9D.9-11 Operator Algebra: unitary S_k in L(V_k) give (S_1(x)..(x)S_' + m + ')^* = S_1^*(x)..(x)S_' + m + '^* = S_1^{-1}(x)..(x)S_' + m + '^{-1} = (S_1(x)..(x)S_' + m + ')^{-1} (unitary on ' + dimTens + 'D space).' 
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
