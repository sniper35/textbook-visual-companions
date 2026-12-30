/* Axler, Linear Algebra Done Right 4e, ch05x7 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05X7 || {};
  const tb = document.getElementById('ch05x7-summary-tbody');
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
    const fig = document.getElementById('w-5d1-quartic-polynomial-diag-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "eq", "label": "Select Operator Identity on Finite-Dimensional Complex Space V", "kind": "select", "val": "t4_i", "options": [["t4_i", "5D.1(a): T^4 = I  (Annihilator z^4 - 1)"], ["t4_t", "5D.1(b): T^4 = T  (Annihilator z^4 - z)"], ["t4_t2", "5D.1(c): T^4 = T^2  (Annihilator z^4 - z^2 \u2014 Defective Allowed.)"]]}];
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
      const lines = (function(s, D) { const info = {
  t4_i: [
    'Identity T^4 - I = 0 => minpoly(T) divides q(z) = z^4 - 1 = (z - 1)(z + 1)(z - i)(z + i) (Theorem 5.29).',
    'All 4 complex zeros {1, -1, i, -i} are pairwise distinct.',
    'Verdict (Theorem 5.62): Every monic divisor of q(z) has distinct linear factors => T is guaranteed diagonalizable over C.'
  ],
  t4_t: [
    'Identity T^4 - T = 0 => minpoly(T) divides q(z) = z^4 - z = z(z - 1)(z - (-1 + i*sqrt(3))/2)(z - (-1 - i*sqrt(3))/2).',
    'All 4 complex zeros {0, 1, omega, omega^2} are pairwise distinct.',
    'Verdict (Theorem 5.62): T is guaranteed diagonalizable over C.'
  ],
  t4_t2: [
    'Identity T^4 - T^2 = 0 => q(z) = z^4 - z^2 = z^2(z - 1)(z + 1) contains repeated factor z^2.',
    'Counterexample on C^2: T(z_1, z_2) = (z_2, 0) satisfies T^2 = 0 => T^4 = 0 = T^2.',
    'Verdict: minpoly(T) = z^2 has repeated zero 0 => T is not diagonalizable (5.62).'
  ]
};
return info[s.eq]; })(state, D);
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
    const fig = document.getElementById('w-5d3-5d5-null-range-intersection-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "op", "label": "Select 3x3 Operator T on C^3 and Probe lambda = 6", "kind": "select", "val": "diag", "options": [["diag", "Diagonalizable T = diag(6, 6, 7): minpoly = (z - 6)(z - 7)"], ["def", "Defective T (Ex 5D.11) = [[6, 1, 0], [0, 6, 0], [0, 0, 7]]: minpoly = (z - 6)^2(z - 7)"]]}];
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
      const lines = (function(s, D) { if (s.op === 'diag') {
  return [
    'At lambda = 6: T - 6I = diag(0, 0, 1) | null(T - 6I) = span(e_1, e_2) (dim 2), range(T - 6I) = span(e_3) (dim 1).',
    'Intersection: null(T - 6I) cap range(T - 6I) = {0} => C^3 = null(T - 6I) (+) range(T - 6I) (and similarly at lambda = 7 and all other lambda).',
    'Ex 5D.5 Match: Holds for every lambda in C <=> T is diagonalizable.'
  ];
}
return [
  'At lambda = 6: T - 6I = [[0, 1, 0], [0, 0, 0], [0, 0, 1]] | null(T - 6I) = span(e_1) (dim 1), range(T - 6I) = span(e_1, e_3) (dim 2).',
  'Overlap Trap: e_1 = (T - 6I)e_2 lies in both null(T - 6I) and range(T - 6I), so null cap range = span(e_1) ≠ {0}.',
  'Ex 5D.4-5D.5 Match: null(T - 6I) + range(T - 6I) = span(e_1, e_3) ≠ C^3 => T is not diagonalizable.'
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
    const fig = document.getElementById('w-5d9-5d12-similarity-and-defective-c3');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "alpha", "label": "Superdiagonal Shear alpha ≠ 0 in T = [[6, alpha, 0], [0, 6, 0], [0, 0, 7]]", "kind": "select", "val": "1", "options": [["1", "alpha = 1 (Standard Jordan Shear)"], ["2", "alpha = 2 (Scaled Shear)"], ["-4", "alpha = -4 (Negative Shear)"]]}];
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
      const lines = (function(s, D) { const a = Number(s.alpha);
const z3 = 13 / (7 - 8);
const z2 = 7 / (6 - 8);
const z1 = (6 - a * z2) / (6 - 8);
return [
  'Non-Diagonalizable Operator T = [[6, ' + a + ', 0], [0, 6, 0], [0, 0, 7]] on C^3: eig(T) = {6, 7}, minpoly = (z - 6)^2(z - 7).',
  'Why 8 notin eig(T) (Ex 5D.12): A 3rd distinct eigenvalue would force T to be diagonalizable on C^3 (Theorem 5.58).',
  'Unique Solution to (T - 8I)z = (6, 7, 13): (z_1, z_2, z_3) = (' + z1.toFixed(2) + ', ' + z2.toFixed(2) + ', ' + z3.toFixed(2) + ') -> Tz = (' + (6+8*z1).toFixed(1) + ', ' + (7+8*z2).toFixed(1) + ', ' + (13+8*z3).toFixed(1) + ').'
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
