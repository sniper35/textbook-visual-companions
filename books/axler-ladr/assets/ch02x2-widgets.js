/* Axler, Linear Algebra Done Right 4e, ch02x2 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH02X2 || {};
  const tb = document.getElementById('ch02x2-summary-tbody');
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
    const fig = document.getElementById('w-2a11-2a13-shift-and-adjoin-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "scenario", "label": "Select List Construction in R^3 (Starting From Independent e_1=(1,0,0), e_2=(0,1,0))", "kind": "select", "val": "2a12_dep", "options": [["2a11", "2A.11 Counterexample: Add Independent w_1 = -e_1, w_2 = -e_2 Termwise"], ["2a12_dep", "2A.12 Dependent Shift: w = (-1/2, -1/2, 0) in span(e_1, e_2)"], ["2a12_ind", "2A.12 Independent Shift: w = (1, 1, 0) in span(e_1, e_2) Yet e_1+w, e_2+w Indep"], ["2a13", "2A.13 Adjoining w = (1, 2, 3) Outside span(e_1, e_2)"]]}];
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
      const lines = (function(s, D) { const sc = {
  '2a11': [
    'Lists: v_1=(1,0,0), v_2=(0,1,0) [indep] and w_1=(-1,0,0), w_2=(0,-1,0) [indep by 2A.10].',
    'Termwise sum: v_1+w_1 = (0,0,0), v_2+w_2 = (0,0,0) -> linearly dependent (refutes 2A.11).',
    'Even without zeros (m >= 2): w_1 = v_2, w_2 = v_1 gives identical pair (v_1+v_2, v_1+v_2) -> dependent.'
  ],
  '2a12_dep': [
    'Shift w = (-1/2, -1/2, 0): e_1 + w = (1/2, -1/2, 0) and e_2 + w = (-1/2, 1/2, 0).',
    'Dependence relation: 1*(e_1 + w) + 1*(e_2 + w) = (0, 0, 0) with scalar sum S = a_1 + a_2 = 2 ≠ 0.',
    '2A.12 Formula Check: w = -(1/2)*e_1 - (1/2)*e_2 = (-1/2, -1/2, 0) lies in span(e_1, e_2).'
  ],
  '2a12_ind': [
    'Important Converse Warning on 2A.12: w = (1, 1, 0) lies in span(e_1, e_2), yet e_1+w=(2,1,0), e_2+w=(1,2,0) is independent.',
    'Why? Exact converse of 2A.12 is: e_1+w.e_m+w dependent <=> w = sum c_k v_k with sum c_k === -1.',
    'Here w = 1*e_1 + 1*e_2 has sum c_k = +2 ≠ -1, so 1 + sum c_k = 3 ≠ 0 preserves independence.'
  ],
  '2a13': [
    'Base list: e_1=(1,0,0), e_2=(0,1,0) with span = {(x, y, 0)}. Vector w = (1, 2, 3) has 3rd slot 3 ≠ 0 -> w not in span.',
    'By 2A.13 (iff), the extended list e_1, e_2, w = (1,0,0), (0,1,0), (1,2,3) is linearly independent.',
    'This single equivalence powers greedy subspace termination (2.25) and infinite-dim sequence building (2A.17).'
  ]
};
return sc[s.scenario]; })(state, D);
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
    const fig = document.getElementById('w-2a15-2a20-polynomial-bound-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "m", "label": "Maximum Polynomial Degree m in P_m(F)", "kind": "range", "min": 1, "max": 8, "step": 1, "val": 4}];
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
return [
  'Ambient P_' + m + '(F): Standard list 1, z, .., z^' + m + ' has length ' + (m + 1) + ' (both spans by 2.12 and is independent by 2.16b).',
  '2A.15 & 2A.16 Generalization (Theorem 2.22): No list of length ' + (m + 2) + ' is independent in P_' + m + '(F), and no list of length ' + m + ' spans P_' + m + '(F).',
  '2A.20 Root Subspace U = {p in P_' + m + '(F) : p(2) = 0} = span(z-2, .., (z-2)^' + m + ') (length ' + m + ') => any ' + (m + 1) + ' polynomials p_0.p_' + m + ' in U are dependent.'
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
    const fig = document.getElementById('w-2a17-2a19-infinite-dim-witness');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "space", "label": "Infinite-Dimensional Vector Space V", "kind": "select", "val": "c01", "options": [["pf", "Example 2.14: Polynomial Space P(F) Over R or C"], ["finf", "Exercise 2A.18: Infinite Sequence Space F^inf"], ["c01", "Exercise 2A.19: Continuous Real Functions C([0, 1])"]]}, {"key": "m", "label": "Prefix Length m Tested for Linear Independence", "kind": "range", "min": 1, "max": 7, "step": 1, "val": 5}];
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
if (s.space === 'pf') {
  return [
    'Witness Sequence (2A.17): v_1 = 1, v_2 = z, .., v_' + m + ' = z^' + (m - 1) + ' in P(F).',
    'Prefix Independence at m = ' + m + ': a_0 + a_1 z + .. + a_' + (m - 1) + ' z^' + (m - 1) + ' = 0 on F => a_0 = .. = a_' + (m - 1) + ' = 0 (2.16b).',
    '2A.17 Conclusion: Any spanning list of length n fails Theorem 2.22 at m = n + 1 -> P(F) is infinite-dimensional.'
  ];
}
if (s.space === 'finf') {
  return [
    'Witness Sequence (2A.18): e_k = (0, .., 0, 1, 0, ..) with 1 in slot k (tested up to k = ' + m + ').',
    'Prefix Combination: a_1 e_1 + .. + a_' + m + ' e_' + m + ' = (a_1, .., a_' + m + ', 0, 0, ..) = (0, 0, ..).',
    'Matching the first ' + m + ' sequence coordinates forces a_1 = .. = a_' + m + ' = 0 for every m >= 1 -> F^inf is infinite-dimensional.'
  ];
}
return [
  'Witness Sequence (2A.19): f_1(x) = 1, f_2(x) = x, .., f_' + m + '(x) = x^' + (m - 1) + ' in C([0, 1]).',
  'Prefix Test: Suppose g(x) = a_0 + a_1 x + .. + a_' + (m - 1) + ' x^' + (m - 1) + ' === 0 for all x in [0, 1].',
  'k-th derivative on (0, 1) evaluated as x -> 0+ gives k. * a_k = 0 for k = 0.' + (m - 1) + ' => all a_k = 0 -> C([0,1]) is infinite-dimensional.'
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
