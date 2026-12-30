/* Axler, Linear Algebra Done Right 4e, ch03x2 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X2 || {};
  const tb = document.getElementById('ch03x2-summary-tbody');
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
    const fig = document.getElementById('w-3a11-3a16-center-commutator-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "op", "label": "Candidate Operator T in L(F^2) (Standard Basis e_1, e_2)", "kind": "select", "val": "diag_diff", "options": [["scalar", "Scalar Multiple T = 3*I: T(x, y) = (3x, 3y) [In Center]"], ["diag_diff", "Distinct Diagonal T(x, y) = (2x, 5y) [Fails Against Swap S]"], ["shear", "Shear Operator T(x, y) = (x + y, y) [Fails Against Projection S]"]]}];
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
  scalar: [
    'Candidate T(x, y) = (3x, 3y) = 3*I: For every S in L(F^2), (ST)(v) = S(3v) = 3(Sv) = (TS)(v).',
    'Commutator ST - TS === 0 identically across all S in L(F^2).',
    'Verifies the (=>) direction of Exercise 3A.11.'
  ],
  diag_diff: [
    'Candidate T(x, y) = (2x, 5y): Note v = (1, 1) and Tv = (2, 5) are linearly independent in F^2.',
    'Following 3A.11\'s proof, define S(x, y) = (y, x) (or S(1,1)=(0,0), S(2,5)=(1,1)):',
    'At e_1 = (1, 0): (ST)(1, 0) = S(2, 0) = (0, 2) ≠ (0, 5) = T(0, 1) = (TS)(1, 0) -> T is not in center.'
  ],
  shear: [
    'Candidate T(x, y) = (x + y, y): Note e_2 = (0, 1) and T(e_2) = (1, 1) are linearly independent.',
    'Test against projection S(x, y) = (x, 0): (ST)(0, 1) = S(1, 1) = (1, 0).',
    'Whereas (TS)(0, 1) = T(0, 0) = (0, 0) ≠ (1, 0) -> ST ≠ TS (refutes centrality).'
  ]
};
return d[s.op]; })(state, D);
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
    const fig = document.getElementById('w-3a12-3a13-extension-comparator');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "x", "label": "x-Coordinate of Test Sum (u=(2,0) in U={(t,0)}, w=(0,y) Outside U)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 2}, {"key": "y", "label": "Nonzero y-Coordinate of w = (0, y) notin U", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 3}];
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
return [
  'Setup in V = R^2, U = {(t, 0)} (x-axis), S(t, 0) = 5t in R: u = (' + x + ', 0) in U (Su = ' + (5*x) + '), w = (0, ' + y + ') not in U.',
  '3A.12 Broken Piecewise Rule (Tv = 0 if v notin U): u + w = (' + x + ', ' + y + ') notin U => T_bad(u + w) = 0 ≠ ' + (5*x) + ' = T_bad(u) + T_bad(w).',
  '3A.13 True Linear Extension (T_good(e_1) = S(e_1) = 5, T_good(e_2) = 0): T_good(' + x + ', ' + y + ') = ' + (5*x) + ' === T_good(u) + T_good(w).'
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
    const fig = document.getElementById('w-3a17-ideal-generator-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "j", "label": "Target Output Basis Index j in {1, 2, 3}", "kind": "range", "min": 1, "max": 3, "step": 1, "val": 2}, {"key": "k", "label": "Target Input Basis Index k in {1, 2, 3}", "kind": "range", "min": 1, "max": 3, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const j = s.j, k = s.k;
return [
  'Given any nonzero E in ideal E_cal <= L(F^3): pick u with w = Eu ≠ 0 (say u = e_1, w = Eu = (2, -1, 4) ≠ 0).',
  'Right Multiplier A_' + k + ' (3.4): sends e_' + k + ' -> u and other e_i -> 0 | Left Multiplier B_' + j + ' (2.32 + 3.4): sends w -> e_' + j + ' and complement basis -> 0.',
  'Sandwich B_' + j + ' * E * A_' + k + ' in E_cal sends e_' + k + ' -> u -> w -> e_' + j + ' and all other e_i -> 0 (recovers matrix unit E_{' + j + ',' + k + '}; all 9 units span L(F^3)).'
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
