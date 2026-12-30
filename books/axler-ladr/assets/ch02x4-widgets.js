/* Axler, Linear Algebra Done Right 4e, ch02x4 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH02X4 || {};
  const tb = document.getElementById('ch02x4-summary-tbody');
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
    const fig = document.getElementById('w-2c3-2c7-p4-complement-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select P_4 Subspace Exercise", "kind": "select", "val": "2c6", "options": [["2c3", "2C.3: U = {p in P_4(F) : p(6) = 0} (dim 4) (+) W = span(1)"], ["2c4", "2C.4: U = {p in P_4(R) : p''(6) = 0} (dim 4) (+) W = span((x-6)^2)"], ["2c5", "2C.5: U = {p in P_4(F) : p(2) = p(5)} (dim 4) (+) W = span(z)"], ["2c6", "2C.6: U = {p in P_4(F) : p(2) = p(5) = p(6)} (dim 3) (+) W = span(z, z^2)"], ["2c7", "2C.7: U = {p in P_4(R) : int_{-1}^1 p = 0} (dim 4) (+) W = span(1)"]]}];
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
  '2c3': [
    '(a) Basis of U (length 4): z - 6, (z - 6)^2, (z - 6)^3, (z - 6)^4.',
    '(b) Extended Basis of P_4(F) (length 5): z - 6, (z - 6)^2, (z - 6)^3, (z - 6)^4, 1.',
    '(c) Complement W = span(1): unique split p(z) = [p(z) - p(6)] + p(6).'
  ],
  '2c4': [
    '(a) Basis of U (length 4): 1, x - 6, (x - 6)^3, (x - 6)^4 (2nd derivatives at 6 all equal 0).',
    '(b) Extended Basis of P_4(R) (length 5): 1, x - 6, (x - 6)^3, (x - 6)^4, (x - 6)^2.',
    '(c) Complement W = span((x - 6)^2): unique split p(x) = [p(x) - (p\'\'(6)/2)(x-6)^2] + (p\'\'(6)/2)(x-6)^2.'
  ],
  '2c5': [
    '(a) Basis of U (length 4): 1, (z - 2)(z - 5), z(z - 2)(z - 5), z^2(z - 2)(z - 5) (distinct degrees 0, 2, 3, 4).',
    '(b) Extended Basis of P_4(F) (length 5): adjoin z (since z|_2 = 2 ≠ 5 = z|_5).',
    '(c) Complement W = span(z): unique split p(z) = [p(z) - ((p(5)-p(2))/3)*z] + ((p(5)-p(2))/3)*z.'
  ],
  '2c6': [
    '(a) Basis of U (length 3): 1, (z - 2)(z - 5)(z - 6), z(z - 2)(z - 5)(z - 6) (dim U = 3 < dim U_{2C.5} = 4).',
    '(b) Extended Basis of P_4(F) (length 5): adjoin z, z^2 (Lagrange quadratic through 2, 5, 6 has unique z, z^2 part).',
    '(c) Complement W = span(z, z^2) (dim W = 2): U cap W = {0} since az + bz^2 = c at z = 2, 5, 6 => 3 roots of deg <= 2 => a=b=c=0.'
  ],
  '2c7': [
    '(a) Basis of U (length 4): x, x^3, x^2 - 1/3, x^4 - 1/5 (each integrates to 0 over [-1, 1]; degrees 1, 3, 2, 4).',
    '(b) Extended Basis of P_4(R) (length 5): x, x^3, x^2 - 1/3, x^4 - 1/5, 1.',
    '(c) Complement W = span(1): unique split p(x) = [p(x) - (1/2) int_{-1}^1 p] + (1/2) int_{-1}^1 p.'
  ]
};
return info[s.ex]; })(state, D);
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
    const fig = document.getElementById('w-2c8-shift-dimension-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "m", "label": "Independent List Length m (Standard e_1.e_m in F^{m+1})", "kind": "range", "min": 2, "max": 7, "step": 1, "val": 4}, {"key": "w_mode", "label": "Choice of Shift Vector w", "kind": "select", "val": "crit", "options": [["out", "w = e_{m+1} Outside span(v_1.v_m) -> Rank = m"], ["in_gen", "w = v_1 + v_2 (sum c_k = +2 ≠ -1) -> Rank = m"], ["crit", "Critical Hyperplane w = -v_1 (sum c_k = -1) -> Sharp Minimum Rank = m - 1"]]}];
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
      const lines = (function(s, D) { const m = s.m;
const r = (s.w_mode === 'crit') ? (m - 1) : m;
return [
  'Pairwise Differences Inside Span: (v_2+w)-(v_1+w) = v_2-v_1, .., (v_' + m + '+w)-(v_1+w) = v_' + m + '-v_1 (' + (m - 1) + ' independent vectors).',
  'Guaranteed Lower Bound (2C.8): dim span(v_1 + w, .., v_' + m + ' + w) >= ' + (m - 1) + ' for every w in V.',
  'Measured Dimension for Selected w: dim = ' + r + (s.w_mode === 'crit' ? ' (attains sharp lower bound m - 1 = ' + (m - 1) + ' because v_1 + (-v_1) = 0).' : ' (full dimension m = ' + m + ' because sum c_k ≠ -1).')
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
    const fig = document.getElementById('w-2c9-2c10-bernstein-basis-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "m", "label": "Degree m of P_m(F)", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 3}, {"key": "x_pct", "label": "Sample Evaluation Point x in [0, 1] (%)", "kind": "range", "min": 0, "max": 100, "step": 25, "val": 25}];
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
      const lines = (function(s, D) { const m = s.m, x = s.x_pct / 100;
function comb(n, k) { let r = 1; for (let i = 1; i <= k; i++) r = (r * (n - i + 1)) / i; return r; }
const vals = [], bvals = [];
let sum_b = 0;
for (let k = 0; k <= m; k++) {
  const pk = Math.pow(x, k) * Math.pow(1 - x, m - k);
  const bk = comb(m, k) * pk;
  vals.push('p_' + k + '=' + pk.toFixed(4));
  bvals.push(comb(m, k) + '*p_' + k); 
  sum_b += bk;
}
return [
  '2C.10 List in P_' + m + '(F) (length ' + (m + 1) + ' = dim P_' + m + '(F)): p_k(x) = x^k (1 - x)^(' + m + ' - k) for k = 0.' + m + '.',
  'Values at x = ' + x.toFixed(2) + ': ' + vals.join(', ') + ' (lowest power of p_k is x^k => independent => basis by 2.38).',
  'Weierstrass / Bezier Connection: Binomial-weighted sum ' + bvals.join(' + ') + ' = (x + (1-x))^' + m + ' = ' + sum_b.toFixed(4) + ' (partition of unity).'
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
