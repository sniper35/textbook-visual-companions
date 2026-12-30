/* Axler, Linear Algebra Done Right 4e, ch08x1 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH08X1 || {};
  const tb = document.getElementById('ch08x1-summary-tbody');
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
    const fig = document.getElementById('w-8a1-8a5-8a9-null-range-chain-analyzer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "prof", "label": "Select Valid Operator Nullity Profile (dim V = n)", "kind": "select", "val": "ex8a1", "options": [["ex8a1", "Exercise 8A.1 Scenario (n = 12): dim null T^4 = 8, dim null T^6 = 9 -> Forced Freeze at m = 5"], ["j321", "Blocks J_3(0) (+) J_2(0) (+) J_1(0) on F^6: Concave Increments (+3, +2, +1, +0)"], ["split1", "Exercise 8A.3 Diagonalizable Projection (n = 5, rank 3): Stabilizes at m = 1 (V = null T (+) range T)"]]}];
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
      const lines = (function(s, D) { const profiles = {
  ex8a1: { n: 12, nulls: [0, 3, 5, 7, 8, 9, 9, 9], note: 'Ex 8A.1: Jump from k=4 (8) to k=6 (9) forbids dim null T^5 = 8 (which would freeze at 8 by 8.2), forcing dim null T^m = 9 for all m >= 5.' },
  j321: { n: 6, nulls: [0, 3, 5, 6, 6, 6, 6, 6], note: 'Ex 8A.5 Check: dim null T^1 = 3, so bound m * dim null T = (3, 6, 9, ..) bounds actual (3, 5, 6, 6, ..).' },
  split1: { n: 5, nulls: [0, 2, 2, 2, 2, 2, 2, 2], note: 'Ex 8A.3 & 8A.9: null T^1 = null T^2 (dim 2) <=> range T^1 = range T^2 (dim 3) <=> V = null T (+) range T.' }
};
const p = profiles[s.prof];
const ranges = p.nulls.map(x => p.n - x);
const subOK = p.nulls.every((v, m) => v <= m * p.nulls[1]);
return [
  'k = 0.7 Nullity Chain dim null T^k:  [' + p.nulls.join(', ') + ']  (Ex 8A.5 Subadditivity <= m * ' + p.nulls[1] + ': ' + (subOK ? 'verified' : 'fails') + ').',
  'k = 0.7 Range Chain  dim range T^k: [' + ranges.join(', ') + ']  (Ex 8A.9: freezes at exact same step m where null chain freezes).',
  p.note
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
    const fig = document.getElementById('w-8a2-8a4-krylov-cycle-and-minpoly-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "m", "label": "Factor Exponent m in (z - lambda)^m | min poly (1 <= m <= 4)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 3}, {"key": "extra", "label": "Additional Size-1 Jordan Copies of lambda (0 <= extra <= 3)", "kind": "range", "min": 0, "max": 3, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const m = s.m, ex = s.extra;
const dimNullM = m + ex;
const chain = [];
for (let k = 0; k <= m; k++) chain.push('k=' + k + ':' + (k === 0 ? 0 : k + ex));
return [
  'Operator T = J_' + m + '(lambda) (+) lambda I_' + ex + ' on F^' + (m + ex) + ': Minimal Polynomial is (z - lambda)^' + m + '.',
  'Ex 8A.2 Krylov Cycle: choosing cyclic v with (T - lambda I)^' + (m - 1) + ' v ≠ 0 = (T - lambda I)^' + m + ' v gives ' + m + ' linearly independent vectors.',
  'Ex 8A.4 Nullity Profile dim null(T - lambda I)^k -> [' + chain.join(', ') + '], confirming dim null(T - lambda I)^' + m + ' = ' + dimNullM + ' >= ' + m + '.'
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
    const fig = document.getElementById('w-8a13-st-vs-ts-nilpotency-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case_id", "label": "Select Pair S, T in L(F^n)", "kind": "select", "val": "gap2", "options": [["gap2", "2x2 Example: S = [[0,1],[0,0]], T = [[1,0],[0,0]] -> ST = 0 (m = 1), TS = [[0,1],[0,0]] \u2260 0, (TS)^2 = 0"], ["gap3", "3x3 Shift Pair: (ST)^2 = 0 (m = 2) while (TS)^2 \u2260 0 and (TS)^3 = T(ST)^2 S = 0"]]}];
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
      const lines = (function(s, D) { if (s.case_id === 'gap2') {
  return [
    'S = [[0, 1], [0, 0]],  T = [[1, 0], [0, 0]]: product ST = [[0, 0], [0, 0]] = 0 vanishes at power m = 1.',
    'Reverse product TS = [[0, 1], [0, 0]] ≠ 0 at power 1, showing nilpotency index of TS can strictly exceed m by 1.',
    'Ex 8A.13 Identity at Power m + 1 = 2: (TS)^2 = T (ST)^1 S = T (0) S = [[0, 0], [0, 0]] = 0 (and dim V = 2 agrees with 8.16).'
  ];
}
return [
  '3x3 Example S = [[0,1,0],[0,0,1],[0,0,0]] (left shift), T = diag(1, 1, 0): ST = [[0,1,0],[0,0,0],[0,0,0]] has ST ≠ 0, (ST)^2 = 0 (m = 2).',
  'Reverse product TS = [[0,1,0],[0,0,1],[0,0,0]] has (TS)^2 = [[0,0,1],[0,0,0],[0,0,0]] ≠ 0.',
  'Ex 8A.13 Identity at Power m + 1 = 3: (TS)^3 = T (ST)^2 S = T (0) S = 0: achieving the sharp +1 exponent shift m -> m + 1.'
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
