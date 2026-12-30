/* Axler, Linear Algebra Done Right 4e, ch03x10 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X10 || {};
  const tb = document.getElementById('ch03x10-summary-tbody');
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
    const fig = document.getElementById('w-3e1-graph-subspace-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "fn", "label": "Select Function T : R -> R", "kind": "select", "val": "lin", "options": [["lin", "Linear: T(x) = 3x (Graph = line {(x, 3x)} through (0, 0))"], ["aff", "Affine: T(x) = 3x + 2 (Graph = shifted line {(x, 3x + 2)})"], ["quad", "Quadratic: T(x) = x^2 (Graph = parabola {(x, x^2)} through (0, 0))"]]}];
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
      const lines = (function(s, D) { const m = {
  lin: [
    'Graph G = {(x, 3x) : x in R} <= R x R: Contains (0, 0) since T(0) = 0.',
    'Additive closure: (x, 3x) + (y, 3y) = (x+y, 3(x+y)) in G | Scalar closure: c(x, 3x) = (cx, 3(cx)) in G.',
    'Verdict (3E.1): G is a subspace of R x R <=> T is a linear map.'
  ],
  aff: [
    'Graph G = {(x, 3x + 2) : x in R} <= R x R: fails zero test: (0, T(0)) = (0, 2) ≠ (0, 0).',
    'Also fails sum closure: (1, 5) + (2, 8) = (3, 13) not in G since T(3) = 11 ≠ 13.',
    'Note (Section 3E connection): G is a translate (0, 2) + {(x, 3x)}, not a subspace.'
  ],
  quad: [
    'Graph G = {(x, x^2) : x in R} <= R x R: Passes (0, 0) in G, but fails both + and *R closure.',
    'Test (1, 1) in G scaled by c = 2: 2*(1, 1) = (2, 2) not in G because T(2) = 4 ≠ 2.',
    'Verdict (3E.1): G is not a subspace of R x R <=> T(x) = x^2 is not linear.'
  ]
};
return m[s.fn]; })(state, D);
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
    const fig = document.getElementById('w-3e7-3e8-parallel-plane-coset-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c", "label": "Right-Hand Constant c in 2x + 3y + 5z = c", "kind": "range", "min": -10, "max": 10, "step": 2, "val": 6}];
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
      const lines = (function(s, D) { const c = s.c;
const p0 = (c / 2).toFixed(1);
return [
  'Linear functional T(x, y, z) = 2x + 3y + 5z : R^3 -> R | Direction Subspace U = null T = {2x + 3y + 5z = 0} (dim U = 2).',
  'Particular solution x_0 = (' + p0 + ', 0, 0) satisfies T(x_0) = 2*(' + p0 + ') + 0 + 0 = ' + c + '.',
  'By 3E.7 & 3E.8: Solution plane {2x + 3y + 5z = ' + c + '} === (' + p0 + ', 0, 0) + U = (' + p0 + ', 0, 0) + span((-3, 2, 0), (-5, 0, 2)).'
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
    const fig = document.getElementById('w-3e9-3e10-affine-comb-intersect');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "lam", "label": "Affine Weight lambda (note weights lambda and 1 - lambda sum to 1)", "kind": "range", "min": -2, "max": 3, "step": 0.5, "val": 0.5}];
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
      const lines = (function(s, D) { const lam = s.lam;
const vx = 17, vy = 20;
const wx = 10, wy = 6;
const px = lam * vx + (1 - lam) * wx;
const py = lam * vy + (1 - lam) * wy;
return [
  'Translate A = (17, 20) + {(x, 2x)} = {(x, y) in R^2 : 2x - y = 14} | Pick v = (17, 20) in A and w = (10, 6) in A.',
  'Affine Combination p = ' + lam + '*v + ' + (1 - lam) + '*w = (' + px.toFixed(2) + ', ' + py.toFixed(2) + ') -> Check 2*x - y = ' + (2*px - py).toFixed(2) + ' === 14 (stays in A).',
  'Contrast plain sum v + w = (27, 26): 2*(27) - 26 = 28 ≠ 14 (leaves A because weights 1 + 1 = 2 ≠ 1, Exercise 3E.9).'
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
