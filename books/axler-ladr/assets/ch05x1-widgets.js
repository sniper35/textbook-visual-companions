/* Axler, Linear Algebra Done Right 4e, ch05x1 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05X1 || {};
  const tb = document.getElementById('ch05x1-summary-tbody');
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
    const fig = document.getElementById('w-5a5-5a7-coordinate-spectrum-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Exercise Operator", "kind": "select", "val": "5a7", "options": [["5a5", "5A.5: T(x, y) = (-3y, x) on R^2"], ["5a6", "5A.6: T(w, z) = (z, w) on F^2"], ["5a7", "5A.7: T(z_1, z_2, z_3) = (2z_2, 0, 5z_3) on F^3"], ["5a14", "5A.14: T(x_1, x_2, x_3, x_4) = (-x_2, x_1, -x_4, x_3) on R^4"]]}];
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
  '5a5': [
    'System (-3y, x) = (lambda x, lambda y) => x = lambda y and -3y = lambda^2 y.',
    'If y = 0 then x = 0 (zero vector excluded); if y ≠ 0 then lambda^2 = -3 (no solution in R).',
    'Verified Answer: T has no eigenvalues in R.'
  ],
  '5a6': [
    'System (z, w) = (lambda w, lambda z) => z = lambda w and (1 - lambda^2)w = 0 (over F = R or C).',
    'Verified Eigenvalues: lambda = 1 and lambda = -1.',
    'Verified Eigenvectors: {(w, w) : w in F, w ≠ 0} for lambda = 1, and {(w, -w) : w in F, w ≠ 0} for lambda = -1.'
  ],
  '5a7': [
    'System (2z_2, 0, 5z_3) = (lambda z_1, lambda z_2, lambda z_3) on F^3 (defective 2x2 Jordan block + 1x1 block [5]).',
    'Verified Eigenvalues: lambda = 0 and lambda = 5 (only two independent eigenvectors in 3D space F^3).',
    'Verified Eigenvectors: {(z_1, 0, 0) : z_1 ≠ 0} for lambda = 0, and {(0, 0, z_3) : z_3 ≠ 0} for lambda = 5.'
  ],
  '5a14': [
    'Block Operator T(x_1, x_2, x_3, x_4) = (-x_2, x_1, -x_4, x_3) on even-dimensional R^4 satisfies T^2 = -I.',
    'Any Tv = lambda v (v ≠ 0) forces -v = T^2 v = lambda^2 v => (lambda^2 + 1)v = 0, impossible for lambda in R.',
    'Note: While T has no 1D invariant subspaces over R, span(e_1, e_2) and span(e_3, e_4) are 2D T-invariant subspaces (Ex 5B.29).'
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
  (function () {
    const fig = document.getElementById('w-5a10-euler-operator-p4-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "deg", "label": "Test Monomial Power k in p(x) = c * x^k (c = 3)", "kind": "range", "min": 0, "max": 4, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const k = s.deg;
return [
  'Input Nonzero Monomial p(x) = 3 x^' + k + ' in P_4(R):',
  'Ex 5A.9 Differentiation Dp = p\': ' + (k === 0 ? 'D(3) = 0 = 0 * (3) -> eigenvector for unique eigenvalue lambda = 0.' : 'D(3x^' + k + ') = ' + (3*k) + 'x^' + (k-1) + ' (degree drops ' + k + ' -> ' + (k-1) + ', not a scalar multiple of 3x^' + k + ').'),
  'Ex 5A.10 Euler Operator (Tp)(x) = x p\'(x): T(3x^' + k + ') = x * (' + (3*k) + 'x^' + Math.max(0, k-1) + ') = ' + k + ' * (3x^' + k + ') -> eigenvector for eigenvalue lambda = ' + k + '.'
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
    const fig = document.getElementById('w-5a11-5a15-punctured-disk-dual-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "alpha", "label": "Probe Center alpha in R (for T with Spectrum {-2, 1, 5})", "kind": "range", "min": -4, "max": 7, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const a = s.alpha, eigs = [-2, 1, 5];
const others = eigs.filter(e => e < a || e > a);
const delta = Math.min.apply(null, others.map(e => Math.abs(a - e)));
const is_eig = eigs.indexOf(a) >= 0;
return [
  'Spectrum eig(T) === eig(T\') = {-2, 1, 5} (Ex 5A.15) | Probe Center alpha = ' + a + ' (' + (is_eig ? 'Is an eigenvalue of T, so T - ' + a + 'I is singular' : 'Not an eigenvalue of T') + ').',
  'Ex 5A.11 Isolation Radius: distances from alpha = ' + a + ' to other eigenvalues {' + others.join(', ') + '} give delta = min |alpha - mu| = ' + delta + ' > 0.',
  'Guarantee: For every lambda satisfying 0 < |' + a + ' - lambda| < ' + delta + ', lambda notin {-2, 1, 5}, so both T - lambda I and T\' - lambda I_{V\'} are invertible.'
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
