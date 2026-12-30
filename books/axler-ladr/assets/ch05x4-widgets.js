/* Axler, Linear Algebra Done Right 4e, ch05x4 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05X4 || {};
  const tb = document.getElementById('ch05x4-summary-tbody');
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
    const fig = document.getElementById('w-5b4-5b5-spectral-mapping-c-vs-r');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "fld", "label": "Select Base Field F for T(w, z) = (-z, w) and p(z) = z^2 + 3", "kind": "select", "val": "C", "options": [["C", "5B.4 Over F = C: FTA Guarantees eig(p(T)) === {p(lambda) : lambda in eig(T)}"], ["R", "5B.5 Over F = R: Nonreal Zeros Hide eig(T) While p(T) Acquires Real Eigenvalues"]]}];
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
      const lines = (function(s, D) { if (s.fld === 'C') {
  return [
    'Over F = C: T(w, z) = (-z, w) has eig(T) = {i, -i} (Ex 5.9b).',
    'Apply p(z) = z^2 + 3: p(T) = T^2 + 3I = -I + 3I = 2I, so eig(p(T)) = {2}.',
    'Spectral Mapping Check (5B.4): {p(i), p(-i)} = {i^2 + 3, (-i)^2 + 3} = {2} === eig(p(T)).'
  ];
}
return [
  'Over F = R: T(x, y) = (-y, x) has eig(T) = empty (zero real eigenvalues), so {p(lambda) : lambda in eig(T)} = empty.',
  'Yet p(T) = T^2 + 3I = -I + 3I = 2I on R^2 has real eigenvalue alpha = 2 (every nonzero v in R^2 is an eigenvector).',
  'Root Cause: p(z) - 2 = z^2 + 1 has no real linear factors over R, blocking Step 2 of Exercise 5B.4.'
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
    const fig = document.getElementById('w-5b7-5b11-2x2-minpoly-and-st-ts-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Entry a", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 0}, {"key": "c", "label": "Entry c (top-right)", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 1}, {"key": "b", "label": "Entry b (bottom-left)", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 0}, {"key": "d", "label": "Entry d", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 0}];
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
      const lines = (function(s, D) { const a = s.a, c = s.c, b = s.b, d = s.d;
const tr = a + d, det = a * d - b * c;
const is_scalar = (b === 0 && c === 0 && a === d);
return [
  'Matrix A = [[' + a + ', ' + c + '], [' + b + ', ' + d + ']] | trace = a + d = ' + tr + ', det = ad - bc = ' + det + '.',
  'Ex 5B.11(a) Identity: A^2 - (' + tr + ')A + (' + det + ')I_2 === [[0, 0], [0, 0]].',
  'Ex 5B.11(b) Exact Minimal Polynomial: ' + (is_scalar ? 'z - (' + a + ')  [deg 1: scalar matrix aI]' : 'z^2 - (' + tr + ')z + (' + det + ')  [deg 2: non-scalar; default a=d=b=0,c=1 is TS in Ex 5B.7a with minpoly z^2]') + '.'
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
    const fig = document.getElementById('w-5b14-reciprocal-minpoly-calculator');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c0", "label": "Nonzero Constant Term c_0 in p(z) = c_0 + 5z - 6z^2 - 7z^3 + 2z^4 + z^5 (Ex 5B.14 uses c_0 = 4)", "kind": "select", "val": "4", "options": [["4", "c_0 = 4 (Book Exercise 5B.14 Exact Problem)"], ["2", "c_0 = 2 (Halved Constant Term)"], ["-1", "c_0 = -1 (Unit Negative Constant Term)"]]}];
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
      const lines = (function(s, D) { const c0 = Number(s.c0);
const inv_coeffs = [1, 2, -7, -6, 5].map(v => (v / c0).toFixed(2));
return [
  'minpoly(T) = ' + c0 + ' + 5z - 6z^2 - 7z^3 + 2z^4 + z^5 | p(0) = ' + c0 + ' ≠ 0 => T is invertible (Theorem 5.32).',
  'Formula: minpoly(T^{-1}) = (1 / c_0) * z^5 * p(1 / z) = (1/' + c0 + ') + (2/' + c0 + ')z + (-7/' + c0 + ')z^2 + (-6/' + c0 + ')z^3 + (5/' + c0 + ')z^4 + z^5.',
  'Decimal Check: ' + inv_coeffs[0] + ' + (' + inv_coeffs[1] + ')z + (' + inv_coeffs[2] + ')z^2 + (' + inv_coeffs[3] + ')z^3 + (' + inv_coeffs[4] + ')z^4 + z^5 (for c_0=4: 1/4 + 1/2 z - 7/4 z^2 - 3/2 z^3 + 5/4 z^4 + z^5).'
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
