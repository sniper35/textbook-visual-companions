/* Axler, Linear Algebra Done Right 4e, ch05x5 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05X5 || {};
  const tb = document.getElementById('ch05x5-summary-tbody');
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
    const fig = document.getElementById('w-5b16-5b19-companion-and-subalgebra-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a0", "label": "Constant a_0 in p(z) = a_0 + a_1 z + a_2 z^2 + z^3", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 2}, {"key": "a1", "label": "Coeff a_1", "kind": "range", "min": -4, "max": 4, "step": 1, "val": -3}, {"key": "lam", "label": "Shift / Scale Parameter lambda (a_2 fixed at 0)", "kind": "range", "min": 1, "max": 3, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const a0 = s.a0, a1 = s.a1, c = s.lam;
const sh0 = a0 + a1*c + c*c*c, sh1 = a1 + 3*c*c, sh2 = 3*c;
const sc0 = c*c*c*a0, sc1 = c*c*a1;
return [
  'Ex 5B.16 Companion Matrix A = [[0, 0, ' + (-a0) + '], [1, 0, ' + (-a1) + '], [0, 1, 0]] => minpoly(T) = ' + a0 + ' + (' + a1 + ')z + z^3 | Ex 5B.19: dim {q(T)} = 3 (basis I, T, T^2).',
  'Ex 5B.17 Shift minpoly(T - ' + c + 'I) = p(z + ' + c + ') = ' + sh0 + ' + (' + sh1 + ')z + (' + sh2 + ')z^2 + z^3.',
  'Ex 5B.18 Scale minpoly(' + c + 'T) = ' + c + '^3 * p(z/' + c + ') = ' + sc0 + ' + (' + sc1 + ')z + z^3.'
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
    const fig = document.getElementById('w-5b20-5b21-5b24-exponent-rank-bounds');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Ambient Dimension n = dim V", "kind": "range", "min": 3, "max": 10, "step": 1, "val": 6}, {"key": "r", "label": "Operator Rank r = dim range T (capped at n)", "kind": "range", "min": 0, "max": 10, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const n = s.n, r = Math.min(s.r, n);
const cap_522 = n, cap_5b21 = 1 + r, best = Math.min(cap_522, cap_5b21);
return [
  'Dimension n = ' + n + ', Rank r = dim range T = ' + r + ': Theorem 5.22 bounds deg minpoly <= ' + cap_522 + ', while Ex 5B.21 bounds deg minpoly <= 1 + r = ' + cap_5b21 + '.',
  'Effective Upper Bound: deg minpoly(T) <= ' + best + (cap_5b21 < cap_522 ? ' (Ex 5B.21 strictly beats Theorem 5.22 by ' + (cap_522 - cap_5b21) + ').' : ' (Theorem 5.22 binds when rank >= n - 1).'),
  'Ex 5B.24 Two-Eigenvalue Law on C^' + n + ' (eig(T) = {5, 6}): j >= 1 and k >= 1 with j + k <= ' + n + ' => j, k <= ' + (n - 1) + ', so (T - 5I)^' + (n - 1) + ' (T - 6I)^' + (n - 1) + ' === 0.'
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
    const fig = document.getElementById('w-5b25-5b29-quotient-and-2d-invariant-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select 3D Operator & Invariant Subspace U", "kind": "select", "val": "split", "options": [["split", "Diagonalizable T = diag(2, 2, 5) on F^3 with U = span(e_1)"], ["jordan", "Single Jordan Block on F^3 (Te_1=2e_1, Te_2=e_1+2e_2, Te_3=e_2+2e_3), U = span(e_1)"], ["realrot", "Real R^3 Block T(x, y, z) = (3x, -z, y) (Ex 5B.29 Case A vs Case B)"]]}];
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
  split: [
    'T = diag(2, 2, 5), U = span(e_1): p_1 = minpoly(T|_U) = z - 2, p_2 = minpoly(T/U) = (z - 2)(z - 5), p = minpoly(T) = (z - 2)(z - 5).',
    'Ex 5B.25 Check: p_1 | p and p_2 | p, while p = (z-2)(z-5) strictly divides p_1 * p_2 = (z-2)^2(z-5).',
    'Ex 5B.26 & 5B.29: eig(T) = {2} U {2, 5} = {2, 5}; 2D invariant subspaces include span(e_1, e_2) and span(e_1, e_3).'
  ],
  jordan: [
    '3x3 Jordan Block at 2, U = span(e_1): p_1 = minpoly(T|_U) = z - 2, p_2 = minpoly(T/U) = (z - 2)^2.',
    'Ex 5B.25 Check: Here p = minpoly(T) = (z - 2)^3 equals p_1 * p_2 = (z - 2)(z - 2)^2 (upper bound in 5B.25b is tight).',
    'Ex 5B.29 Case B Lift: eigenvector e_2 + U of T/U lifts to unique 2D T-invariant subspace W = span(e_1, e_2).'
  ],
  realrot: [
    'Real Operator T(x, y, z) = (3x, -z, y) on R^3: minpoly(T) = (z - 3)(z^2 + 1) has irreducible quadratic factor z^2 + 1 (b^2 < 4c).',
    'Notice why naively picking U = span(e_1) stalls: T/U on 2D R^3/U has minpoly z^2 + 1 and zero 1D invariant subspaces over R.',
    'Ex 5B.29 Case A succeeds cleanly: w = (T - 3I)(0, 1, 0) = (0, -3, 1) ≠ 0 gives 2D T-invariant plane W = span(w, Tw) = span(e_2, e_3).'
  ]
};
return d[s.ex]; })(state, D);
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
