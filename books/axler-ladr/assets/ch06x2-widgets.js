/* Axler, Linear Algebra Done Right 4e, ch06x2 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH06X2 || {};
  const tb = document.getElementById('ch06x2-summary-tbody');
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
    const fig = document.getElementById('w-6a14-6a16-unit-sphere-angle-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "vx", "label": "Vector v = (v_1, 4) in R^2: Choose v_1", "kind": "range", "min": -3, "max": 6, "step": 1, "val": 3}, {"key": "deg", "label": "Candidate Unit Vector u = (cos phi, sin phi): Angle phi (deg)", "kind": "range", "min": 0, "max": 180, "step": 5, "val": 55}];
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
      const lines = (function(s, D) { const vx = s.vx, vy = 4, nv = Math.sqrt(vx * vx + vy * vy);
const ux = Math.cos(s.deg * Math.PI / 180), uy = Math.sin(s.deg * Math.PI / 180);
const optx = vx / nv, opty = vy / nv;
const d_opt = Math.abs(nv - 1);
const d_u = Math.sqrt((vx - ux) * (vx - ux) + (vy - uy) * (vy - uy));
const cos_th = Math.max(-1, Math.min(1, (vx * ux + vy * uy) / nv));
const th_deg = Math.acos(cos_th) * 180 / Math.PI;
return [
  'Target v = (' + vx + ', 4) with ||v|| = ' + nv.toFixed(4) + ' => unique closest unit vector v/||v|| = (' + optx.toFixed(4) + ', ' + opty.toFixed(4) + ').',
  'Ex 6A.14 Distance Check: min distance ||v - v/||v|||| = |' + nv.toFixed(4) + ' - 1| = ' + d_opt.toFixed(4) + ' <= ||v - u|| = ' + d_u.toFixed(4) + '.',
  'Ex 6A.15-16 Angle Check: <v, u>/(||v|| ||u||) = ' + cos_th.toFixed(4) + ' in [-1, 1] (by CS 6.14) => theta = ' + th_deg.toFixed(2) + ' deg.'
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
    const fig = document.getElementById('w-6a18-improper-integral-cs-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "p", "label": "Decay Exponent p in f(x) = x^{-p} on [1, inf) (Equality at p = 2)", "kind": "range", "min": 1.6, "max": 4.0, "step": 0.2, "val": 2.0}];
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
      const lines = (function(s, D) { const p = s.p;
const i1 = 1 / (p - 1);
const lhs = i1 * i1;
const rhs = 1 / (2 * p - 3);
const eq = Math.abs(p - 2.0) < 1e-12;
return [
  'Test Function f(x) = x^{-' + p.toFixed(1) + '} on [1, inf): int_1^inf f(x) dx = 1/(' + p.toFixed(1) + ' - 1) = ' + i1.toFixed(4) + '.',
  'LHS (int_1^inf f)^2 = ' + lhs.toFixed(4) + '  <=  RHS int_1^inf x^2 f(x)^2 dx = 1/(2*' + p.toFixed(1) + ' - 3) = ' + rhs.toFixed(4) + '.',
  'Ex 6A.18(b) Equality Test: ' + (eq ? 'Equality (1.0000 === 1.0000) because f(x) = c / x^2 matches 1/x weight in CS.' : 'Strict gap RHS - LHS = ' + (rhs - lhs).toFixed(4) + ' > 0 (since (p-2)^2 / ((p-1)^2(2p-3)) > 0 for p ≠ 2).')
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
    const fig = document.getElementById('w-6a23-sign-balancing-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "cfg", "label": "Select 4 Unit Vectors v_1, .., v_4 in R^2", "kind": "select", "val": "aligned", "options": [["aligned", "Worst-Case Collinear: v_1 = v_2 = v_3 = v_4 = (1, 0) -> min norm 0 <= 2"], ["orth", "Orthogonal Pair Repeated: (1,0), (0,1), (1,0), (0,1) -> min norm 0 <= 2"], ["fan", "4-Ray Fan: 0 deg, 37 deg, 79 deg, 131 deg -> average ||sum||^2 === 4"]]}];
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
      const lines = (function(s, D) { const sets = {
  aligned: [[1,0],[1,0],[1,0],[1,0]],
  orth: [[1,0],[0,1],[1,0],[0,1]],
  fan: [0, 37, 79, 131].map(d => [Math.cos(d*Math.PI/180), Math.sin(d*Math.PI/180)])
};
const V = sets[s.cfg];
let totSq = 0, bestN = 999, bestS = '';
for (let mask = 0; mask < 16; mask++) {
  let sx = 0, sy = 0;
  const sg = [];
  for (let k = 0; k < 4; k++) {
    const a = ((mask >> k) & 1) ? 1 : -1;
    sg.push(a > 0 ? '+1' : '-1');
    sx += a * V[k][0]; sy += a * V[k][1];
  }
  const nsq = sx*sx + sy*sy;
  totSq += nsq;
  if (Math.sqrt(nsq) < bestN) { bestN = Math.sqrt(nsq); bestS = '(' + sg.join(', ') + ')'; }
}
return [
  '4 Unit Vectors (m = 4, bound sqrt(m) = 2.0000): Exact average of ||sum a_k v_k||^2 over all 2^4 = 16 sign tuples = ' + (totSq / 16).toFixed(4) + '.',
  'Notice average ||sum a_k v_k||^2 always equals sum ||v_k||^2 = 4.0000 regardless of angles between vectors.',
  'Best Sign Tuple Found: a = ' + bestS + ' achieves ||a_1 v_1 + .. + a_4 v_4|| = ' + bestN.toFixed(4) + ' <= sqrt(4) = 2.0000.'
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
