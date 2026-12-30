/* Axler, Linear Algebra Done Right 4e, ch06x3 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH06X3 || {};
  const tb = document.getElementById('ch06x3-summary-tbody');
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
    const fig = document.getElementById('w-6a26-6a28-polarization-inspector');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "field", "label": "Select Scalar Field & Vector Pair in F^2", "kind": "select", "val": "complex", "options": [["real", "Real Space R^2 (6A.26): u = (3, -1), v = (2, 5) -> 2 Norm Queries"], ["complex", "Complex Space C^2 (6A.27): u = (1 + 2i, 3), v = (2 - i, i) -> 4 Norm Queries"]]}];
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
      const lines = (function(s, D) { if (s.field === 'real') {
  const n_plus = 10 + 16, n_minus = 1 + 36;
  return [
    'Real Vectors u = (3, -1), v = (2, 5): u + v = (5, 4) (||u+v||^2 = 41),  u - v = (1, -6) (||u-v||^2 = 37).',
    'Ex 6A.26 Real Polarization: (||u+v||^2 - ||u-v||^2) / 4 = (41 - 37) / 4 = 1.0000.',
    'Direct Inner Product Check: <u, v> = 3*2 + (-1)*5 = 6 - 5 = 1.0000 (exact match).'
  ];
}
// u = (1+2i, 3), v = (2-i, i): <u, v> = (1+2i)(2+i) + 3(-i) = (2 + i + 4i - 2) - 3i = 2i!
// u+v = (3+i, 3+i) => ||u+v||^2 = 10 + 10 = 20; u-v = (-1+3i, 3-i) => ||u-v||^2 = 10 + 10 = 20
// u+iv = (1+2i + 2i+1, 3 + i^2) = (2+4i, 2) => ||u+iv||^2 = 20 + 4 = 24
// u-iv = (1+2i - (2i+1), 3 - (-1)) = (0, 4) => ||u-iv||^2 = 16
return [
  'Complex Vectors u = (1+2i, 3), v = (2-i, i): ||u+v||^2 = 20, ||u-v||^2 = 20, ||u+iv||^2 = 24, ||u-iv||^2 = 16.',
  'Ex 6A.27 Complex Polarization: ((20 - 20) + (24 - 16)i) / 4 = (0 + 8i) / 4 = 2i.',
  'Direct Axler Inner Product (conjugate 2nd slot.): (1+2i)*conj(2-i) + 3*conj(i) = (1+2i)(2+i) - 3i = 5i - 3i = 2i.'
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
    const fig = document.getElementById('w-6a31-6a34-apollonius-midpoint-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ux", "label": "Vertex u = (u_1, 3) (Opposite Vertex at Origin 0, Base Vertex v = (4, 0)): Choose u_1", "kind": "range", "min": -2, "max": 6, "step": 1, "val": 0}];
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
      const lines = (function(s, D) { const ux = s.ux, uy = 3, vx = 4, vy = 0;
const a2 = ux*ux + uy*uy, b2 = vx*vx + vy*vy;
const c2 = (ux - vx)*(ux - vx) + (uy - vy)*(uy - vy);
const mx = 0.5*(ux + vx), my = 0.5*(uy + vy);
const d2 = mx*mx + my*my;
return [
  'Triangle Vertices 0, u = (' + ux + ', 3), v = (4, 0): a^2 = ||u||^2 = ' + a2 + ', b^2 = ||v||^2 = ' + b2 + ', base c^2 = ||u - v||^2 = ' + c2 + '.',
  'Base Midpoint m = (u + v)/2 = (' + mx.toFixed(1) + ', ' + my.toFixed(1) + ') => median squared d^2 = ||m||^2 = ' + d2.toFixed(2) + ' (d = ' + Math.sqrt(d2).toFixed(4) + ').',
  'Ex 6A.34 Apollonius Check: LHS a^2 + b^2 = ' + (a2 + b2).toFixed(2) + ' === RHS (1/2)c^2 + 2d^2 = ' + (0.5 * c2 + 2 * d2).toFixed(2) + '.'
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
    const fig = document.getElementById('w-6a35-harmonic-polynomial-solver');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "poly", "label": "Select Boundary Polynomial q(x) on R^n", "kind": "select", "val": "x2_r2", "options": [["x2_r2", "q(x_1, x_2) = x_1^2 on R^2 (n = 2, deg 2)"], ["r4_rn", "q(x) = x_1^4 on R^3 (n = 3, deg 4)"], ["x1x2_rn", "q(x) = x_1 x_2 + x_3 on R^3 (Already Harmonic -> r = 0)"]]}];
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
  x2_r2: [
    'Given q(x_1, x_2) = x_1^2 on R^2: Delta q = 2 ≠ 0 (not harmonic). Space V = P_0(R^2) = constants.',
    'Operator T(c) = Delta((1 - x_1^2 - x_2^2) c) = -4c => solve -4c = -Delta q = -2 => r = 1/2.',
    'Harmonic Solution: p(x_1, x_2) = x_1^2 + (1/2)(1 - x_1^2 - x_2^2) = (1 + x_1^2 - x_2^2)/2 (Delta p = 0, and p = x_1^2 on x_1^2+x_2^2=1).'
  ],
  r4_rn: [
    'Given q(x_1, x_2, x_3) = x_1^4 on R^3: Delta q = 12 x_1^2 in V = P_2(R^3).',
    'Invert T(r) = Delta((1 - ||x||^2)r) = -12 x_1^2 on P_2(R^3): r(x) = (6/7) x_1^2 + 3/35.',
    'Harmonic Solution: p(x) = x_1^4 + (1 - ||x||^2)((6/7)x_1^2 + 3/35) satisfies Delta p === 0 everywhere and p === x_1^4 on ||x|| = 1.'
  ],
  x1x2_rn: [
    'Given q(x_1, x_2, x_3) = x_1 x_2 + x_3 on R^3: Delta q = 0 + 0 + 0 = 0 (already harmonic).',
    'Since T is injective on V (null T = {0}), unique solution to T(r) = -Delta q = 0 is r = 0.',
    'Harmonic Solution: p(x) = q(x) = x_1 x_2 + x_3 (unique harmonic extension by the sphere maximum principle).'
  ]
};
return info[s.poly]; })(state, D);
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
