/* Axler, Linear Algebra Done Right 4e, ch01x4 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH01X4 || {};
  const tb = document.getElementById('ch01x4-summary-tbody');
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
    const fig = document.getElementById('w-1c13-three-lines-f2-vs-f');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "field", "label": "Base Scalar Field F for Plane F^2", "kind": "select", "val": "f2", "options": [["f2", "Finite Field F_2 = {0, 1} (1 + 1 = 0): 3 Lines Cover All of F_2^2"], ["f3", "Finite Field F_3 = {0, 1, 2} (1 + 1 = 2 ≠ 0): 3 Lines Miss Vectors"], ["rc", "Axler Fields F in {R, C}: u + w and 2u + w Pigeonhole Proof"]]}];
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
      const lines = (function(s, D) { const m = {
  f2: [
    'Over F_2 = {0, 1}, F_2^2 has only 4 vectors: {(0,0), (1,0), (0,1), (1,1)}.',
    'Define 3 proper 1D subspaces: U_1 = {(0,0),(1,0)}, U_2 = {(0,0),(0,1)}, U_3 = {(0,0),(1,1)}.',
    'Union U_1 U U_2 U U_3 === F_2^2 (a subspace), even though no U_j contains the other two (because 2u + w = 0 + w = w collapses).' 
  ],
  f3: [
    'Over F_3 = {0, 1, 2} (where 1 + 1 = 2 ≠ 0), F_3^2 has 9 vectors while each 1D line has 3 vectors.',
    'Three lines sharing (0,0) cover at most 1 + 3*(3 - 1) = 7 < 9 vectors -> union cannot equal F_3^2.',
    'Specifically, for u = (1,0) in U_1 and w = (0,1) in U_2, u + w = (1,1) and 2u + w = (2,1) lie on different lines through 0.'
  ],
  rc: [
    'Over F in {R, C} (where 1 + 1 = 2 ≠ 0): pick irredundant u in U_1 \\ (U_2 U U_3) and w in U_2 \\ (U_1 U U_3).',
    'Both u + w and 2u + w must belong to U_1 U U_2 U U_3, yet neither can lie in U_1 (else w in U_1) nor in U_2 (else 2u in U_2 => u in U_2).',
    'Thus both u + w and 2u + w lie in U_3 -> difference (2u + w) - (u + w) = u lies in U_3 (contradiction).' 
  ]
};
return m[s.field]; })(state, D);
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
    const fig = document.getElementById('w-1c20-1c22-complement-solver');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "space", "label": "Select Direct-Sum Decomposition", "kind": "select", "val": "1c22", "options": [["1c20", "1C.20 (F^4): U = {(x, x, y, y)} (+) W = {(a, 0, b, 0)}"], ["1c22", "1C.21 & 1C.22 (F^5): U = {(x, y, x+y, x-y, 2x)} (+) W_1 (+) W_2 (+) W_3"]]}, {"key": "z1", "label": "Target Coord z_1", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 3}, {"key": "z2", "label": "Target Coord z_2", "kind": "range", "min": -4, "max": 4, "step": 1, "val": -1}];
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
      const lines = (function(s, D) { if (s.space === '1c20') {
  const z = [s.z1, s.z2, 5, -2];
  const u = [z[1], z[1], z[3], z[3]];
  const w = [z[0] - z[1], 0, z[2] - z[3], 0];
  return [
    'Target Vector z in F^4: (' + z.join(', ') + ').',
    'Unique Component u in U = {(x,x,y,y)}: (' + u.join(', ') + ') (fixing x = z_2 = ' + z[1] + ', y = z_4 = ' + z[3] + ').',
    'Unique Component w in W = {(a,0,b,0)}: (' + w.join(', ') + ') -> u + w = (' + z.join(', ') + ') and U cap W = {0}.'
  ];
}
const x = s.z1, y = s.z2;
const z5 = [x, y, 4, 1, -3];
const u5 = [x, y, x + y, x - y, 2 * x];
const a = z5[2] - (x + y), b = z5[3] - (x - y), c = z5[4] - 2 * x;
return [
  'Target Vector z in F^5: (' + z5.join(', ') + ') -> Unique u in U: (' + u5.join(', ') + ').',
  '1C.21 Complement w in W = {(0,0,a,b,c)}: (0, 0, ' + a + ', ' + b + ', ' + c + ').',
  '1C.22 4-Way Direct Split: u + (' + [0,0,a,0,0].join(',') + ') + (' + [0,0,0,b,0].join(',') + ') + (' + [0,0,0,0,c].join(',') + ') = z.'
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
    const fig = document.getElementById('w-1c23-1c24-complement-even-odd-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "fn", "label": "1C.24 Sample Function f in R^R (or 1C.23 F^2 Slope)", "kind": "select", "val": "exp", "options": [["exp", "1C.24: f(x) = e^x -> cosh(x) (even) + sinh(x) (odd)"], ["poly", "1C.24: f(x) = (x + 2)^3 = x^3 + 6x^2 + 12x + 8"], ["f2_comp", "1C.23: Family of Distinct Complements V_m = {(m*y, y)} to U = {(x, 0)} in F^2"]]}];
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
      const lines = (function(s, D) { const d = {
  exp: [
    'Function f(x) = e^x in R^R.',
    'Unique Even Part f_e(x) = (e^x + e^-x)/2 = cosh(x) in V_e | Unique Odd Part f_o(x) = (e^x - e^-x)/2 = sinh(x) in V_o.',
    'Sum Check: cosh(x) + sinh(x) = e^x, and V_e cap V_o = {0} proves uniqueness across all of R^R.'
  ],
  poly: [
    'Function f(x) = (x + 2)^3 = x^3 + 6x^2 + 12x + 8 in R^R.',
    'f_e(x) = [f(x) + f(-x)]/2 = 6x^2 + 8 in V_e (even powers only) | f_o(x) = [f(x) - f(-x)]/2 = x^3 + 12x in V_o (odd powers only).',
    'Sum Check: (6x^2 + 8) + (x^3 + 12x) = (x + 2)^3 (unique decomposition in V_e (+) V_o).'
  ],
  f2_comp: [
    'Fix U = {(x, 0) : x in F} in F^2. For any scalar slope parameter m in F, define V_m = {(m*y, y) : y in F}.',
    'Every (a, b) in F^2 decomposes as (m*b, b) + (a - m*b, 0) in V_m + U, and V_m cap U = {(0,0)} -> F^2 = V_m (+) U.',
    'Choosing m = 0 gives V_1 = {(0, y)} and m = 1 gives V_2 = {(y, y)} ≠ V_1 -> refutes V_1 = V_2 in 1C.23.'
  ]
};
return d[s.fn]; })(state, D);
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
