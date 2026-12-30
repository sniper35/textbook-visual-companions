/* Axler, Linear Algebra Done Right 4e, ch06x5 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH06X5 || {};
  const tb = document.getElementById('ch06x5-summary-tbody');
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
    const fig = document.getElementById('w-6b17-6b21-schur-contraction-power-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "lam", "label": "Diagonal Eigenvalue r in Upper-Triangular A = [[r, 2], [0, r]] (r = 1 Tests Ex 6B.17; r < 1 Tests Ex 6B.21)", "kind": "select", "val": "0.75", "options": [["1.0", "r = 1.0 (Ex 6B.17): A = [[1, 2], [0, 1]] -> ||Ae_2|| = sqrt(5) > 1 (not a contraction.)"], ["0.75", "r = 0.75 (Ex 6B.21): Transient Growth Then Geometric Decay ||A^m|| -> 0"], ["0.5", "r = 0.50 (Ex 6B.21): Rapid Decay ||A^m|| -> 0"]]}, {"key": "m", "label": "Power Exponent m in A^m", "kind": "range", "min": 1, "max": 40, "step": 1, "val": 20}];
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
      const lines = (function(s, D) { const r = Number(s.lam), m = s.m;
if (Math.abs(r - 1.0) < 1e-12) {
  const am12 = 2 * m;
  const n_e2 = Math.sqrt(am12 * am12 + 1);
  return [
    'Ex 6B.17 Test: A = [[1, 2], [0, 1]] has sole eigenvalue 1 and off-diagonal entry c = 2 ≠ 0.',
    'At m = 1: ||A e_2|| = ||(2, 1)|| = sqrt(2^2 + 1^2) = ' + Math.sqrt(5).toFixed(4) + ' > 1 = ||e_2|| (any c ≠ 0 breaks ||Tv|| <= ||v||).',
    'At m = ' + m + ': A^' + m + ' = [[1, ' + am12 + '], [0, 1]], ||A^' + m + ' e_2|| = ' + n_e2.toFixed(4) + ' (proves why contraction + eig {1} forces A = I).'
  ];
}
const rm = Math.pow(r, m);
const off = 2 * m * Math.pow(r, m - 1);
const frob = Math.sqrt(2 * rm * rm + off * off);
return [
  'Ex 6B.21 Upper-Triangular Schur Matrix A = [[' + r + ', 2], [0, ' + r + ']] (all eigenvalues |lambda| = ' + r + ' < 1):',
  'Exact m-th Power A^' + m + ' = [[' + rm.toExponential(3) + ', ' + off.toExponential(3) + '], [0, ' + rm.toExponential(3) + ']].',
  'Operator Bound ||A^' + m + ' v|| / ||v|| <= ||A^' + m + '||_F = ' + frob.toExponential(4) + ' (decays as O(m * ' + r + '^m) -> 0 as m -> inf).'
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
    const fig = document.getElementById('w-6b18-6b19-biorthogonal-riesz-solver');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "shear", "label": "Oblique Angle Parameter s in Basis v_1 = (1, 0), v_2 = (s, 1) of R^2", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const sh = s.shear;
// Matrix V with columns v_1=(1,0), v_2=(sh,1); we want <v_j, u_k> = delta_{j,k}, so U = V^{-T}: u_1 = (1, -sh), u_2 = (0, 1)
const u1 = [1, -sh], u2 = [0, 1];
const v_ones = [u1[0] + u2[0], u1[1] + u2[1]];
return [
  'Given Basis: v_1 = (1, 0),  v_2 = (' + sh + ', 1)  (non-orthogonal whenever s ≠ 0).',
  'Ex 6B.19 Biorthogonal Riesz Basis (<v_j, u_k> = delta_{j,k}): u_1 = (1, ' + (-sh) + '),  u_2 = (0, 1).',
  'Ex 6B.18 Vector With <v_1, v> = <v_2, v> = 1: v = u_1 + u_2 = (' + v_ones[0] + ', ' + v_ones[1] + ') (check: <v_1,v> = 1, <v_2,v> = ' + (sh*v_ones[0] + v_ones[1]) + ').'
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
    const fig = document.getElementById('w-6b22-dirac-spike-riesz-failure');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "m", "label": "Tent Spike Sharpness m in f_m(x) = max(0, 1 - m|x|) on [-1, 1]", "kind": "range", "min": 2, "max": 200, "step": 2, "val": 50}];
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
const norm_fm = Math.sqrt(2 / (3 * m));
const min_g_norm = 1 / norm_fm;
return [
  'Tent Function f_' + m + '(x) = max(0, 1 - ' + m + '|x|) in C[-1, 1]: point evaluation phi(f_' + m + ') = f_' + m + '(0) = 1.0000.',
  'L^2 Norm ||f_' + m + '|| = sqrt(int_{-1/m}^{1/m} (1 - m|x|)^2 dx) = sqrt(2 / (3*' + m + ')) = ' + norm_fm.toFixed(5) + ' -> 0 as m -> inf.',
  'Why No g in C[-1, 1] Can Exist: CS 1 = |<f_' + m + ', g>| <= ||f_' + m + '|| ||g|| would force ||g|| >= ' + min_g_norm.toFixed(2) + ' -> +inf.'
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
