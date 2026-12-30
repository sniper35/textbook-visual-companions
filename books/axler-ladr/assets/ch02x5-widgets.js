/* Axler, Linear Algebra Done Right 4e, ch02x5 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH02X5 || {};
  const tb = document.getElementById('ch02x5-summary-tbody');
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
    const fig = document.getElementById('w-2c11-2c15-multi-intersection-calc');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "preset", "label": "Load Book Exercise Preset", "kind": "select", "val": "2c14", "options": [["2c11", "2C.11: Two 4D Subspaces in C^6 -> dim(U cap W) >= 2"], ["2c12", "2C.12: dim U = 3, dim W = 5, U + W = R^8 -> R^8 = U (+) W"], ["2c13", "2C.13: Two 5D Subspaces in R^9 -> dim(U cap W) >= 1"], ["2c14", "2C.14: Three 7D Subspaces in Dim 10 -> dim(V_1 cap V_2 cap V_3) >= 1"]]}];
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
      const lines = (function(s, D) { const p = {
  '2c11': [
    'Ambient Space: C^6 (dim = 6), dim U = 4, dim W = 4.',
    'Grassmann Lower Bound: dim(U cap W) = 4 + 4 - dim(U + W) >= 8 - 6 = 2.',
    'Conclusion: Any basis of U cap W has >= 2 vectors; its first two vectors are independent, so neither is a scalar multiple of the other.'
  ],
  '2c12': [
    'Ambient Space: R^8 (dim = 8), dim U = 3, dim W = 5, and hypothesis U + W = R^8 => dim(U + W) = 8.',
    'Grassmann Exact Evaluation: dim(U cap W) = 3 + 5 - 8 = 0 => U cap W = {0}.',
    'Conclusion: Combining U + W = R^8 with U cap W = {0} proves R^8 = U (+) W by Theorem 1.46.'
  ],
  '2c13': [
    'Ambient Space: R^9 (dim = 9), dim U = 5, dim W = 5.',
    'Grassmann Lower Bound: dim(U cap W) = 5 + 5 - dim(U + W) >= 10 - 9 = 1.',
    'Conclusion: Because dim {0} = 0 < 1, U cap W ≠ {0}.'
  ],
  '2c14': [
    'Ambient Space: dim V = 10, dim V_1 = dim V_2 = dim V_3 = 7.',
    'Step 1: dim(V_1 cap V_2) >= 7 + 7 - 10 = 4. Step 2: dim((V_1 cap V_2) cap V_3) >= 4 + 7 - 10 = 1.',
    'General 2C.15 Threshold: sum dim V_k - 2 dim V = 21 - 20 = 1 > 0 => V_1 cap V_2 cap V_3 ≠ {0}.'
  ]
};
return p[s.preset]; })(state, D);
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
    const fig = document.getElementById('w-2c16-2c18-hyperplane-and-1d-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Ambient Dimension n = dim V", "kind": "range", "min": 2, "max": 6, "step": 1, "val": 5}, {"key": "m", "label": "Subspace Dimension m = dim U (Clamped to m < n)", "kind": "range", "min": 0, "max": 5, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const n = s.n, m = Math.min(s.m, n - 1), k = n - m;
const u_str = m === 0 ? '(empty basis of {0})' : 'u_1.u_' + m;
const h_list = [];
for (let j = 1; j <= k; j++) h_list.push('H_' + j + ' (omits w_' + j + ')');
return [
  '2C.16 Setup: dim V = ' + n + ', dim U = ' + m + ' < ' + n + ' -> codimension n - m = ' + k + ' hyperplanes of dimension ' + (n - 1) + '.',
  'Extended Basis of V (2.32): ' + u_str + ', w_1.w_' + k + ' -> Build ' + h_list.join(', ') + '.',
  'Exact Cut: v in H_1 cap .. cap H_' + k + ' forces all complement coords b_1 = .. = b_' + k + ' = 0 => cap H_j === U | 2C.18: V = span(b_1) (+) .. (+) span(b_' + n + ').'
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
    const fig = document.getElementById('w-2c19-2c20-three-subspace-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "config", "label": "Three-Subspace Configuration (V_1, V_2, V_3)", "kind": "select", "val": "three_lines", "options": [["three_lines", "2C.19 Counterexample in F^2: Three Distinct Lines Through 0"], ["ex144", "Ch 1 Example 1.44 in F^3: Plane {(x,y,0)}, Line {(0,0,z)}, Line {(0,y,y)}"], ["axes_f3", "Direct Sum in F^3: Coordinate Axes span(e_1), span(e_2), span(e_3)"], ["coord_planes", "Three Coordinate Planes in F^3: xy-plane, xz-plane, yz-plane"]]}];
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
      const lines = (function(s, D) { const cfg = {
  three_lines: { true_d: 2, d: [1,1,1], p: [0,0,0], t: [1,1,1], note: 'Naive formula predicts 3 - 0 + 0 = 3 ≠ 2; exact 2C.20 formula gives 3 - 0/3 - (1+1+1)/3 = 2.' },
  ex144: { true_d: 3, d: [2,1,1], p: [0,0,0], t: [1,1,1], note: 'Naive formula predicts 4 - 0 + 0 = 4 ≠ 3; exact 2C.20 formula gives 4 - 0/3 - (1+1+1)/3 = 3.' },
  axes_f3: { true_d: 3, d: [1,1,1], p: [0,0,0], t: [0,0,0], note: 'Direct sum V_1 (+) V_2 (+) V_3: both formulas agree at 3 - 0 - 0 = 3.' },
  coord_planes: { true_d: 3, d: [2,2,2], p: [1,1,1], t: [2,2,2], note: 'Here triple cap = {0} (dim 0): naive agrees 6 - 3 + 0 = 3, and 2C.20 gives 6 - 3/3 - 6/3 = 6 - 1 - 2 = 3.' }
}[s.config];
const dsum = cfg.d[0] + cfg.d[1] + cfg.d[2];
const psum = cfg.p[0] + cfg.p[1] + cfg.p[2];
const tsum = cfg.t[0] + cfg.t[1] + cfg.t[2];
const exact20 = dsum - psum / 3 - tsum / 3;
return [
  'True dim(V_1 + V_2 + V_3) = ' + cfg.true_d + ' | Single dims = [' + cfg.d.join(',') + '], Pairwise caps = [' + cfg.p.join(',') + '], ((V_i+V_j) cap V_k) = [' + cfg.t.join(',') + '].',
  '2C.20 Exact 1/3 Evaluation: ' + dsum + ' - (' + psum + ')/3 - (' + tsum + ')/3 = ' + exact20 + ' (matches true dimension ' + cfg.true_d + ').',
  cfg.note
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
