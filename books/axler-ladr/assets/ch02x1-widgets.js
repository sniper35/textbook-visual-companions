/* Axler, Linear Algebra Done Right 4e, ch02x1 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH02X1 || {};
  const tb = document.getElementById('ch02x1-summary-tbody');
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
    const fig = document.getElementById('w-2a1-2a3-span-invariance-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Span Transformation", "kind": "select", "val": "2a3", "options": [["2a1", "2A.1: Express (x, y, -x-y) Using 4 Distinct Zero-Sum Vectors"], ["2a2", "2A.2: Recover a_1 v_1 + a_2 v_2 + a_3 v_3 + a_4 v_4 From Differences"], ["2a3", "2A.3: Recover sum a_k v_k From Prefix Sums w_k = v_1 + .. + v_k"]]}, {"key": "c1", "label": "Scalar a_1 (or x)", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 3}, {"key": "c2", "label": "Scalar a_2 (or y)", "kind": "range", "min": -4, "max": 4, "step": 1, "val": -2}];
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
      const lines = (function(s, D) { const a1 = s.c1, a2 = s.c2;
if (s.ex === '2a1') {
  const z = -a1 - a2;
  return [
    'Four Distinct Vectors in U = {x+y+z=0}: u_1=(1,-1,0), u_2=(1,0,-1), u_3=(0,1,-1), u_4=(2,-1,-1).',
    'Target Vector in U: (' + a1 + ', ' + a2 + ', ' + z + ') (sum = ' + (a1 + a2 + z) + ' === 0).',
    'Explicit Expansion: 0*u_1 + (' + a1 + ')*u_2 + (' + a2 + ')*u_3 + 0*u_4 = (' + a1 + ', ' + a2 + ', ' + z + ').'
  ];
}
if (s.ex === '2a2') {
  const b1 = a1, b2 = a1 + a2, b3 = a1 + a2 + 1, b4 = a1 + a2 + 1 - 2;
  return [
    'Target in V (with a_3=1, a_4=-2): ' + a1 + '*v_1 + (' + a2 + ')*v_2 + 1*v_3 + (-2)*v_4.',
    'Substitute v_1 = u_1+u_2+u_3+u_4, v_2 = u_2+u_3+u_4, v_3 = u_3+u_4, v_4 = u_4 (where u_k = v_k - v_{k+1}):',
    'Equals ' + b1 + '*(v_1-v_2) + (' + b2 + ')*(v_2-v_3) + (' + b3 + ')*(v_3-v_4) + (' + b4 + ')*v_4 (exact match).'
  ];
}
return [
  'Forward Inclusion (span(w) <= span(v)): Each w_k = v_1 + .. + v_k is a 0/1 combination of v_1.v_m.',
  'Reverse Inclusion (span(v) <= span(w)): v_1 = w_1 and v_k = w_k - w_{k-1} for all k = 2.m.',
  'Sample m=3 Conversion (' + a1 + '*v_1 + (' + a2 + ')*v_2 + 1*v_3): (' + (a1 - a2) + ')*w_1 + (' + (a2 - 1) + ')*w_2 + 1*w_3.'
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
    const fig = document.getElementById('w-2a5-2a6-parameter-dependence');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "prob", "label": "Exercise", "kind": "select", "val": "2a5", "options": [["2a5", "2A.5: (3, 1, 4), (2, -3, 5), (5, 9, t) in R^3 (Threshold t = 2)"], ["2a6", "2A.6: (2, 3, 1), (1, -1, 2), (7, 3, c) in F^3 (Threshold c = 8)"]]}, {"key": "val", "label": "Parameter Value (t or c)", "kind": "range", "min": -2, "max": 10, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const v = s.val;
if (s.prob === '2a5') {
  const dep = (v === 2);
  return [
    '2A.5 Elimination on Slots 1-2: 3a + 2b = 5 and a - 3b = 9 => 11a = 33 => a = 3, b = -2.',
    'Slot 3 Balance: 3*(4) + (-2)*(5) = 12 - 10 = 2 vs t = ' + v + ' (gap = ' + (v - 2) + ').',
    dep ? 't = 2: not linearly independent: 3*(3,1,4) - 2*(2,-3,5) - 1*(5,9,2) = (0,0,0).' : 't = ' + v + ': linearly independent (only t = 2 produces dependence).'
  ];
}
const dep = (v === 8);
return [
  '2A.6 Elimination on Slots 1-2: 2a + b = 7 and 3a - b = 3 => 5a = 10 => a = 2, b = 3.',
  'Slot 3 Balance: 2*(1) + 3*(2) = 8 vs c = ' + v + ' (gap = ' + (v - 8) + ').',
  dep ? 'c = 8: linearly dependent: 2*(2,3,1) + 3*(1,-1,2) - 1*(7,3,8) = (0,0,0).' : 'c = ' + v + ': linearly independent: proves dependence holds iff c = 8.'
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
    const fig = document.getElementById('w-2a7-2a10-field-and-ops-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "item", "label": "Select Exercise & Edge Case", "kind": "select", "val": "2a7", "options": [["2a7", "2A.7: 1 + i, 1 - i in C Over R (Independent) vs Over C (Dependent)"], ["2a8", "2A.8: Consecutive Differences v_1-v_2, v_2-v_3, v_3-v_4, v_4"], ["2a9", "2A.9: Elementary Replacement 5v_1 - 4v_2, v_2, .., v_m"], ["2a10", "2A.10: Uniform Nonzero Scaling lambda*v_1.lambda*v_m (and lambda=0 failure)"]]}];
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
      const lines = (function(s, D) { const tbl = {
  '2a7': [
    '(a) Over F = R: a, b in R with a(1+i) + b(1-i) = (a+b) + (a-b)i = 0 => a+b = 0 and a-b = 0 => a = b = 0 (independent).',
    '(b) Over F = C: complex scalars allow i*(1 + i) + 1*(1 - i) = (-1 + i) + (1 - i) = 0 with (i, 1) ≠ (0, 0) (dependent).',
    'Why (a)\'s proof breaks in (b): when a=i, b=1, (a+b) = 1+i is not real, so (a+b) + (a-b)i = 0 no longer forces a+b = 0.'
  ],
  '2a8': [
    'Regroup sum = 0: a_1 v_1 + (a_2 - a_1)v_2 + (a_3 - a_2)v_3 + (a_4 - a_3)v_4 = 0.',
    'Since v_1, v_2, v_3, v_4 is independent: a_1 = 0, a_2 - a_1 = 0, a_3 - a_2 = 0, a_4 - a_3 = 0.',
    'Forward substitution forces a_1 = 0 -> a_2 = 0 -> a_3 = 0 -> a_4 = 0 (linearly independent).'
  ],
  '2a9': [
    'Edge case m = 1: list is 5v_1; since v_1 ≠ 0 and 5 ≠ 0 in R or C, a_1*(5v_1) = (5a_1)v_1 = 0 => 5a_1 = 0 => a_1 = 0.',
    'General m >= 2: (5a_1)v_1 + (a_2 - 4a_1)v_2 + a_3 v_3 + .. + a_m v_m = 0.',
    'Independence gives 5a_1 = 0 => a_1 = 0 => a_2 = 4a_1 = 0, and a_3 = .. = a_m = 0 (true).'
  ],
  '2a10': [
    'Given lambda ≠ 0 (m >= 0; empty list () is independent vacuously): sum a_k (lambda v_k) = sum (a_k lambda) v_k = 0.',
    'Independence of v_1.v_m forces a_k * lambda = 0 for each k; multiply by 1/lambda in F => a_k = 0 (true).',
    'Why hypothesis lambda ≠ 0 is essential: if lambda = 0 and m >= 1, 0*v_1 = 0 produces dependent list containing 0.'
  ]
};
return tbl[s.item]; })(state, D);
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
