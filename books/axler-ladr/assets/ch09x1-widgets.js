/* Axler, Linear Algebra Done Right 4e, ch09x1 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH09X1 || {};
  const tb = document.getElementById('ch09x1-summary-tbody');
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
    const fig = document.getElementById('w-9a4-9a5-riesz-operator-inner-product-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "t11", "label": "Diagonal Entry T_{1,1}", "kind": "range", "min": -2, "max": 5, "step": 1, "val": 3}, {"key": "t12", "label": "Upper-Right T_{1,2}", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 1}, {"key": "t21", "label": "Lower-Left T_{2,1} (Symmetry Requires T_{2,1} = T_{1,2})", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { // Fix T_{2,2} = 2
const a = s.t11, b = s.t12, c = s.t21, d = 2;
const isSym = (b === c);
const tr = a + d, det = a * d - b * c;
const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
const l1 = 0.5 * (tr + disc), l2 = 0.5 * (tr - disc);
const isIP = isSym && (a > 0) && (det > 0);
return [
  'Ex 9A.4 Unique Riesz Operator on R^2: beta(u, v) = <u, Tv> with M(T) = [[ ' + a + ', ' + b + ' ], [ ' + c + ', ' + d + ' ]].',
  'Ex 9A.5 Test 1 (Self-Adjointness T = T^* <=> Symmetry of beta): ' + (isSym ? 'Pass (T_{1,2} = T_{2,1} = ' + b + ').' : 'Fail (T_{1,2} = ' + b + ' ≠ ' + c + ' = T_{2,1}, so beta((1,0),(0,1)) ≠ beta((0,1),(1,0))).'),
  'Ex 9A.5 Test 2 (Invertible Positive T <=> Inner Product): ' + (isSym ? 'Eigenvalues of self-adjoint T are (' + l2.toFixed(3) + ', ' + l1.toFixed(3) + ') -> ' : '') + (isIP ? 'Valid inner product on R^2.' : 'Not an inner product.')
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
    const fig = document.getElementById('w-9a6-isotropic-cone-non-subspace-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c", "label": "Second-Coordinate Weight c in rho(x, y) = x_1 y_1 - c x_2 y_2 (c > 0 Gives Two Crossing Null Lines)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const rt = Math.sqrt(s.c);
// u = (rt, 1), w = (rt, -1) both have rho(u,u) = c - c = 0, rho(w,w) = c - c = 0
// u + w = (2*rt, 0) has rho(u+w, u+w) = 4*c ≠ 0!
return [
  'Symmetric Form rho((x_1, x_2), (y_1, y_2)) = x_1 y_1 - ' + s.c + ' x_2 y_2: null set Z = {x_1^2 - ' + s.c + ' x_2^2 = 0} = union of lines x_1 = +-sqrt(' + s.c + ') x_2.',
  'Pick u = (' + rt.toFixed(3) + ', 1) in Z (rho(u,u) = 0) and w = (' + rt.toFixed(3) + ', -1) in Z (rho(w,w) = 0).',
  'Sum u + w = (' + (2*rt).toFixed(3) + ', 0) gives rho(u + w, u + w) = 2 rho(u, w) = ' + (4 * s.c) + ' ≠ 0  =>  Z is not a subspace of R^2.'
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
    const fig = document.getElementById('w-9a9-9a10-periodic-integral-forms-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Periodic Polynomial Test Pair on [0, 1]", "kind": "select", "val": "ex9a9", "options": [["ex9a9", "Ex 9A.9 (p(0)=p(1)): p(x) = x(1-x), q(x) = x^2(1-x) -> Verify alpha(p,q) = -alpha(q,p) & alpha(p,p) = 0"], ["ex9a10", "Ex 9A.10 (p(0)=p(1) & p'(0)=p'(1)): p(x) = x^2(1-x)^2, q(x) = x^3(1-x)^2(2-x).. Clean deg-4 vs deg-5 pair"]]}];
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
      const lines = (function(s, D) { if (s.ex === 'ex9a9') {
  // p(x) = x - x^2 (p(0)=p(1)=0), q(x) = x^2 - x^3 (q(0)=q(1)=0), q'(x) = 2x - 3x^2
  // int_0^1 (x - x^2)(2x - 3x^2) dx = int_0^1 (2x^2 - 5x^3 + 3x^4) dx = 2/3 - 5/4 + 3/5 = (40 - 75 + 36)/60 = 1/60!
  // int_0^1 q p' = int_0^1 (x^2 - x^3)(1 - 2x) dx = int_0^1 (x^2 - 3x^3 + 2x^4) dx = 1/3 - 3/4 + 2/5 = (20 - 45 + 24)/60 = -1/60!
  return [
    'Ex 9A.9 Test in V = {p(0) = p(1)}: p(x) = x(1 - x) (p(0)=p(1)=0),  q(x) = x^2(1 - x) (q(0)=q(1)=0).',
    'Exact Integrals: alpha(p, q) = int_0^1 p q\' = +1/60,  alpha(q, p) = int_0^1 q p\' = -1/60 = -alpha(p, q),  and alpha(p, p) = [(1/2)p^2]_0^1 = 0.',
    'Without p(0) = p(1) (e.g. r(x) = x), int_0^1 r r\' = 1/2 ≠ 0: showing the boundary condition p(0) = p(1) is essential.'
  ];
}
// p(x) = x^2(1-x)^2 (p(0)=p(1)=0, p'(0)=p'(1)=0); q(x) = x^2(1-x)^2(2x - 1): q(0)=q(1)=0, and near 0 q(x) = -x^2 + O(x^3) -> q'(0)=0, near 1 u=1-x: u^2(1-2u) -> q'(1)=0!
// Notice p is even around 1/2, q is odd around 1/2 => int_0^1 p' q' = 0; or take q(x) = 1 + x^2(1-x)^2: rho(p, 1) = 0 = rho(1, p).
// Better nontrivial nonzero pair: p(x) = x^2(1-x)^2, q(x) = x^3(1-x)^3 (both vanish to order >=2 at 0 and 1.):
// p'(x) = 2x - 6x^2 + 4x^3, q'(x) = 3x^2 - 12x^3 + 9x^4 -> int_0^1 p' q' = int_0^1 (6x^3 - 42x^4 + 102x^5 - 102x^6 + 36x^7) dx = 6/4 - 42/5 + 102/6 - 102/7 + 36/8 = 3/2 - 42/5 + 17 - 102/7 + 9/2 = 23 - 8.4 - 102/7 = 14.6 - 14.5714286 = 1/35 > 0!
return [
  'Ex 9A.10 Test in V = {p(0)=p(1), p\'(0)=p\'(1)}: p(x) = x^2(1 - x)^2 and q(x) = x^3(1 - x)^3 (both satisfy f(0)=f(1)=0 and f\'(0)=f\'(1)=0).',
  'Exact Integrals: rho(p, q) = int_0^1 p q\'\' = -1/35  and  rho(q, p) = int_0^1 q p\'\' = -1/35 === rho(p, q).',
  'Mechanism: integration by parts gives [p q\']_0^1 - int_0^1 p\' q\' = (p(1)q\'(1) - p(0)q\'(0)) - int_0^1 p\' q\' = 0 - 1/35 = -1/35 (symmetric & negative semidefinite).'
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
