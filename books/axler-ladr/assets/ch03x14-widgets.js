/* Axler, Linear Algebra Done Right 4e, ch03x14 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X14 || {};
  const tb = document.getElementById('ch03x14-summary-tbody');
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
    const fig = document.getElementById('w-3f23-3f28-hyperplane-intersection');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Ambient Dimension n = dim V", "kind": "range", "min": 2, "max": 8, "step": 1, "val": 6}, {"key": "m", "label": "Number of Independent Functionals m (<= n)", "kind": "range", "min": 1, "max": 8, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const n = s.n, m = Math.min(s.m, n);
const dim_cap = n - m;
return [
  'Evaluation Map Gamma : V (dim ' + n + ') -> F^' + m + ', Gamma(v) = (phi_1(v), .., phi_' + m + '(v)) | Since phi_1.phi_' + m + ' are independent, Gamma is surjective (3F.25b).',
  'Exercise 3F.28 Formula: dim((null phi_1) cap .. cap (null phi_' + m + ')) = dim(null Gamma) = ' + n + ' - ' + m + ' = ' + dim_cap + ' (each independent linear constraint cuts dim by 1).',
  'Exercise 3F.23 Dual Check: ((null phi_1) cap .. cap (null phi_' + m + '))^0 = span(phi_1.phi_' + m + ') has dim = ' + n + ' - ' + dim_cap + ' = ' + m + ' (matches 3.125).'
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
    const fig = document.getElementById('w-3f27-3f29-dual-rank-deficit-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Evaluation Node a in phi(p) = p(a) Generating null T' = span(phi) on P_5(R)", "kind": "range", "min": -4, "max": 8, "step": 2, "val": 8}];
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
      const lines = (function(s, D) { const a = s.a;
const factor = a >= 0 ? '(x - ' + a + ')' : '(x + ' + (-a) + ')';
return [
  'Space V = W = P_5(R) (dim 6), functional phi(p) = p(' + a + ') ≠ 0 -> null T\' = span(phi) has dim 1.',
  'By 3.128(a) & 3F.23: (range T)^0 = null T\' = span(phi) = (null phi)^0  =>  range T === null phi (by 3F.21b).',
  'Exact Range (3F.27 at a=8): range T = {p in P_5(R) : p(' + a + ') = 0} = {' + factor + '*q(x) : q in P_4(R)} (dim range T = 5, basis ' + factor + ', x' + factor + ', .., x^4' + factor + ').'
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
    const fig = document.getElementById('w-3f31-3f33-natural-duality-triad');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "iso", "label": "Select Canonical Natural Isomorphism", "kind": "select", "val": "3f32", "options": [["3f32", "3F.32 Double Dual: Lambda : V -> V'', (Lambda v)(phi) = phi(v)"], ["3f31", "3F.31 Subspace Dual: i'~ : V' / U^0 -> U', i'~(phi + U^0) = phi|_U"], ["3f33", "3F.33 Quotient Dual: pi' : (V / U)' -> U^0, pi'(tau) = tau o pi"]]}];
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
  '3f32': [
    'Map: Lambda : V -> V\'\' defined without any basis by (Lambda v)(phi) = phi(v) for all v in V, phi in V\'.',
    'Naturality Square (3F.32b): T\'\' o Lambda === Lambda o T for every T in L(V) (unlike basis-dependent V ~= V\').',
    'Dimension Hypothesis: Lambda is always linear; when dim V < inf, 3F.3 gives injectivity and dim V\'\' = dim V gives surjectivity.'
  ],
  '3f31': [
    'Map: Inclusion i : U -> V dualizes to restriction i\' : V\' -> U\' with null i\' = U^0.',
    'First Isomorphism Theorem 3.107 induces basis-free i\'~ : V\' / U^0 -> range i\'.',
    'Dimension Hypothesis: When dim V < inf, range i\' = U\' (every functional on U extends to V), giving V\' / U^0 ~= U\'.'
  ],
  '3f33': [
    'Map: Quotient map pi : V -> V/U dualizes to pullback pi\' : (V/U)\' -> V\', pi\'(tau) = tau o pi.',
    'Surjectivity of pi makes pi\' injective; universal quotient factoring (3E.19) makes range pi\' === U^0.',
    'Dimension Hypothesis: Holds in all dimensions (even infinite-dimensional V and U) with zero basis choices.'
  ]
};
return d[s.iso]; })(state, D);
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
