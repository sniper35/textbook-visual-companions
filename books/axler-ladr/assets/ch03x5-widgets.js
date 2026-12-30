/* Axler, Linear Algebra Done Right 4e, ch03x5 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X5 || {};
  const tb = document.getElementById('ch03x5-summary-tbody');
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
    const fig = document.getElementById('w-3b24-nilpotent-rank-optimizer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Ambient Dimension n = dim V (Book 3B.24 Has n = 5)", "kind": "range", "min": 2, "max": 10, "step": 1, "val": 5}, {"key": "r_s", "label": "Chosen Rank r_S = dim range S (Clamped <= n)", "kind": "range", "min": 0, "max": 10, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const n = s.n, rs = Math.min(s.r_s, n);
const max_rt = n - rs;
const max_rts_here = Math.min(rs, max_rt);
const global_max = Math.floor(n / 2);
return [
  'Constraint ST = 0 <=> range T <= null S: Since dim null S = ' + n + ' - ' + rs + ' = ' + max_rt + ', we have dim range T <= ' + max_rt + '.',
  'By 3B.23 at r_S = ' + rs + ': dim range(TS) <= min(dim range T, dim range S) <= min(' + max_rt + ', ' + rs + ') = ' + max_rts_here + '.',
  'Global Sharp Maximum Over All S, T With ST = 0 on dim V = ' + n + ': floor(' + n + ' / 2) = ' + global_max + (n === 5 ? ' (proves 3B.24 sharp bound dim range TS <= 2 at n = 5).' : '.')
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
    const fig = document.getElementById('w-3b27-3b30-projection-hyperplane-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mode", "label": "Select Decomposition Formula", "kind": "select", "val": "proj27", "options": [["proj27", "3B.27 Idempotent P^2 = P on R^2: P(x, y) = (x + 2y, 0)"], ["hyp30", "3B.30 Hyperplane Split on R^3: phi(x,y,z) = x + 2y + 3z, u = (1, 1, 0)"]]}, {"key": "x", "label": "Test Vector Coordinate x", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 3}, {"key": "y", "label": "Test Vector Coordinate y", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const x = s.x, y = s.y;
if (s.mode === 'proj27') {
  const px = x + 2 * y;
  return [
    'Idempotent Check: P(P(x, y)) = P(' + px + ', 0) = (' + px + ' + 0, 0) === P(x, y) -> P^2 === P.',
    'Unique Split of v = (' + x + ', ' + y + '): v - Pv = (' + (-2 * y) + ', ' + y + ') in null P = {(-2t, t)},  Pv = (' + px + ', 0) in range P = {(s, 0)}.',
    'Sum Check: (' + (-2 * y) + ', ' + y + ') + (' + px + ', 0) = (' + x + ', ' + y + '), and null P cap range P = {(0, 0)}.'
  ];
}
const z = 1;
const pv = x + 2 * y + 3 * z, pu = 3;
const a = pv / pu;
const n0 = [x - a, y - a, z];
return [
  'Test Vector v = (' + x + ', ' + y + ', 1) | phi(v) = ' + pv + ', u = (1, 1, 0) not in null phi since phi(u) = 3 ≠ 0.',
  'Unique Scalar a = phi(v)/phi(u) = ' + pv + '/3 -> Span(u) part is a*u = (' + a.toFixed(3) + ', ' + a.toFixed(3) + ', 0).',
  'Null-phi part v - a*u = (' + n0[0].toFixed(3) + ', ' + n0[1].toFixed(3) + ', 1.000) [check phi(v - a*u) = 0.000] -> R^3 = null phi (+) span(u).'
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
    const fig = document.getElementById('w-3b29-polynomial-ode-solver');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c0", "label": "RHS Constant Term p_0", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 3}, {"key": "c1", "label": "RHS Linear Term p_1 * x", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 6}, {"key": "c2", "label": "RHS Quadratic Term p_2 * x^2", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 9}];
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
      const lines = (function(s, D) { const p0 = s.c0, p1 = s.c1, p2 = s.c2;
const q3 = p2 / 9;
const q2 = (p1 - 30 * q3) / 6;
const q1 = (p0 - 10 * q2) / 3;
return [
  'Target p(x) = ' + p0 + ' + (' + p1 + ')x + (' + p2 + ')x^2 in P_2(R) (dim 3).',
  'Restrict L(q) = 5q\'\' + 3q\' to P_3(R) -> P_2(R) (dim 4 -> dim 3): null L = span(1) (dim 1) => dim range L = 4 - 1 = 3 = dim P_2(R) (surjective).',
  'Particular Solution q(x) (with q(0)=0): (' + q1.toFixed(4) + ')x + (' + q2.toFixed(4) + ')x^2 + (' + q3.toFixed(4) + ')x^3 (general solution adds + C).'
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
