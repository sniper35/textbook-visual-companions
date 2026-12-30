/* Axler, Linear Algebra Done Right 4e, ch03x11 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X11 || {};
  const tb = document.getElementById('ch03x11-summary-tbody');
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
    const fig = document.getElementById('w-3e11-dyadic-blocks-finf-quotient');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "r", "label": "Select Independent Coset Generator v^(r) + U (Block r)", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const r = s.r;
const p2 = Math.pow(2, r - 1);
const idxs = [];
for (let j = 1; j <= 6; j++) idxs.push(p2 * (2 * j - 1));
const seq = [];
for (let n = 1; n <= 16; n++) {
  const hit = ((n & (-n)) === p2) ? 1 : 0;
  seq.push(hit);
}
return [
  'Block B_' + r + ' = {2^' + (r - 1) + ' * (2j - 1) : j >= 1} = {' + idxs.join(', ') + ', ..} (infinitely many indices, disjoint from all B_s with s ≠ ' + r + ').',
  'First 16 entries of v^(' + r + ') in F^inf: (' + seq.join(', ') + ', ..).',
  'Why sum_{k=1}^m a_k (v^(k) + U) = 0 + U forces all a_k = 0: sum a_k v^(k) equals a_' + r + ' on all infinitely many slots of B_' + r + ', so finite support forces a_' + r + ' = 0.'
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
    const fig = document.getElementById('w-3e14-3e15-basis-splicing-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "x1", "label": "Target Vector Coordinate x_1 (in R^4)", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 2}, {"key": "x3", "label": "Target Vector Coordinate x_3 (with x_2=1, x_4=-1)", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const x1 = s.x1, x2 = 1, x3 = s.x3, x4 = -1;
const a1 = x3, a2 = x4;
const r1 = x1 - a1, r2 = x2 - 2*a2;
return [
  'Subspace U = span(u_1=(1,0,0,0), u_2=(0,1,0,0)) <= R^4 | Quotient basis of R^4/U: v_1+U = (1,0,1,0)+U, v_2+U = (0,2,0,1)+U.',
  'Step 1 (Expand x + U in R^4/U): (' + x1 + ',' + x2 + ',' + x3 + ',' + x4 + ') + U = ' + a1 + '*(v_1 + U) + (' + a2 + ')*(v_2 + U).',
  'Step 2 (Remainder in U, 3E.15): x - ' + a1 + '*v_1 - (' + a2 + ')*v_2 = (' + r1 + ', ' + r2 + ', 0, 0) = ' + r1 + '*u_1 + ' + r2 + '*u_2 -> Unique spliced expansion.'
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
    const fig = document.getElementById('w-3e16-3e19-hyperplane-factor-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case_id", "label": "Select Subspace U <= R^3 for T(x, y, z) = (x - y, 2x - 2y)", "kind": "select", "val": "sub_null", "options": [["sub_null", "Case A: U = {(t, t, 0)} <= null T = {(x, x, z)} [Factors cleanly]"], ["eq_null", "Case B: U = null T = {(x, x, z)} (dim R^3/U = 1, 3E.16) [Factors as iso S = T~]"], ["not_sub", "Case C: U = {(x, 0, 0)} not <= null T [Factorization impossible]"]]}];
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
      const lines = (function(s, D) { const c = {
  sub_null: [
    'Here null T = {(x, x, z)} (dim 2) and U = {(t, t, 0)} (dim 1) satisfies U <= null T (strictly smaller).',
    'By Exercise 3E.19: S((x,y,z) + U) = (x - y, 2x - 2y) is well-defined on 2D quotient R^3/U with T = S o pi.',
    'Note S is not injective here (null S = (null T)/U has dim 1) because U ≠ null T.'
  ],
  eq_null: [
    'Here U = null T = {(x, x, z)} (hyperplane of codimension dim(R^3/U) = 1, matching functional phi(x,y,z) = x - y in 3E.16-17).',
    'By 3E.19 & Theorem 3.107: S = T~ : R^3/(null T) -> range T = span((1, 2)) is an isomorphism.',
    'Every coset (x, y, z) + null T is uniquely indexed by the single scalar x - y.'
  ],
  not_sub: [
    'Here u = (1, 0, 0) lies in U, so (1, 0, 0) + U === (0, 0, 0) + U in R^3/U.',
    'Yet T(1, 0, 0) = (1, 2) ≠ (0, 0) = T(0, 0, 0) -> no function S on R^3/U can satisfy S(v + U) = Tv.',
    'Confirms Exercise 3E.19 necessity: T = S o pi requires U <= null T.'
  ]
};
return c[s.case_id]; })(state, D);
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
