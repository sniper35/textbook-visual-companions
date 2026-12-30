/* Axler, Linear Algebra Done Right 4e, ch06x7 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH06X7 || {};
  const tb = document.getElementById('ch06x7-summary-tbody');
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
    const fig = document.getElementById('w-6c18-exact-pi-sine-inspector');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "term", "label": "Inspect Exact Symbolic Coefficient of Best L^2 Polynomial p(x) = c_1 x + c_3 x^3 + c_5 x^5", "kind": "select", "val": "c1", "options": [["c1", "Linear Term c_1 x: 105(pi^4 - 153 pi^2 + 1485) / (8 pi^6) \u2248 0.98786214"], ["c3", "Cubic Term c_3 x^3: -315(pi^4 - 125 pi^2 + 1155) / (4 pi^8) \u2248 -0.15527141"], ["c5", "Quintic Term c_5 x^5: 693(pi^4 - 105 pi^2 + 945) / (8 pi^{10}) \u2248 0.00564312"]]}];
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
      const lines = (function(s, D) { const pi = Math.PI;
const c1 = 105 * (Math.pow(pi,4) - 153*pi*pi + 1485) / (8 * Math.pow(pi,6));
const c3 = -315 * (Math.pow(pi,4) - 125*pi*pi + 1155) / (4 * Math.pow(pi,8));
const c5 = 693 * (Math.pow(pi,4) - 105*pi*pi + 945) / (8 * Math.pow(pi,10));
const map = {
  c1: [
    'Exact Symbolic Coefficient c_1: 105 * (pi^4 - 153*pi^2 + 1485) / (8 * pi^6).',
    '10-Digit Value: c_1 = ' + c1.toFixed(10) + ' (matches Axler 6.65 printed 0.987862; contrast Taylor 1.000000).',
    'Origin: Sums x-contributions from scaled Legendre polynomials e_2(x), e_4(x), and e_6(x) on [-pi, pi].'
  ],
  c3: [
    'Exact Symbolic Coefficient c_3: -315 * (pi^4 - 125*pi^2 + 1155) / (4 * pi^8).',
    '10-Digit Value: c_3 = ' + c3.toFixed(10) + ' (matches Axler 6.65 printed -0.155271; contrast Taylor -1/6 = -0.166667).',
    'Origin: Sums x^3-contributions from scaled Legendre polynomials e_4(x) and e_6(x) on [-pi, pi].'
  ],
  c5: [
    'Exact Symbolic Coefficient c_5: 693 * (pi^4 - 105*pi^2 + 945) / (8 * pi^{10}).',
    '10-Digit Value: c_5 = ' + c5.toFixed(10) + ' (matches Axler 6.65 printed 0.00564312; contrast Taylor 1/120 = 0.00833333).',
    'Origin: Pure leading x^5-contribution from e_6(x) = sqrt(11/(2pi)) * (63(x/pi)^5 - 70(x/pi)^3 + 15(x/pi)) / 8.'
  ]
};
return map[s.term]; })(state, D);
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
    const fig = document.getElementById('w-6c21-pseudoinverse-f3-f2-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "x", "label": "Codomain Input x in (x, y) in R^2", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 2}, {"key": "y", "label": "Codomain Input y in (x, y) in R^2", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 3}];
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
const a = (13*x - 5*y)/14, b = (3*x + y)/14, c = (-2*x + 4*y)/14;
const t1 = a + b + c, t2 = 2*b + 3*c;
const dot_null = a - 3*b + 2*c;
return [
  'Ex 6C.21(a) Output: v* = T^dagger(' + x + ', ' + y + ') = (' + a.toFixed(4) + ', ' + b.toFixed(4) + ', ' + c.toFixed(4) + ') = (1/14)(' + (13*x-5*y) + ', ' + (3*x+y) + ', ' + (-2*x+4*y) + ').',
  'Ex 6C.21(b) Check T(T^dagger(x, y)) === P_{range T}(x, y) = (x, y): T(v*) = (' + t1.toFixed(4) + ', ' + t2.toFixed(4) + ').',
  'Ex 6C.21(c) Orthogonality to null T = span((1, -3, 2)): <v*, (1, -3, 2)> = ' + dot_null.toExponential(2) + ' (so v* lies in (null T)^perp with min norm ' + Math.sqrt(a*a+b*b+c*c).toFixed(4) + ').'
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
    const fig = document.getElementById('w-6c22-6c23-moore-penrose-verifier');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "prop", "label": "Select Moore-Penrose Structural Property", "kind": "select", "val": "subspaces", "options": [["subspaces", "Exercise 6C.20: Subspace Swap null(T^dagger) = (range T)^perp & range(T^dagger) = (null T)^perp"], ["penrose", "Exercise 6C.22: Reflexive Generalized Inverse Laws T T^dagger T = T & T^dagger T T^dagger = T^dagger"], ["invol", "Exercise 6C.23: Involution Symmetry (T^dagger)^dagger = T (When Both V and W Are Finite-Dim)"]]}];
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
  subspaces: [
    'Domain Split of T: V = null T (+) (null T)^perp   <--->   Codomain Split of T^dagger: V = (range T^dagger)^perp (+) range T^dagger.',
    'Codomain Split of T: W = range T (+) (range T)^perp   <--->   Domain Split of T^dagger: W = (null T^dagger)^perp (+) null T^dagger.',
    'Exact Match (6C.20): null(T^dagger) = (range T)^perp  and  range(T^dagger) = (null T)^perp.'
  ],
  penrose: [
    'Proof of T T^dagger T = T (2 lines): By 6.69(c), T^dagger T = P_{(null T)^perp}; by Ex 6C.6, T P_{(null T)^perp} = T.',
    'Proof of T^dagger T T^dagger = T^dagger (2 lines): (T^dagger T)T^dagger = P_{(null T)^perp} T^dagger = T^dagger because range(T^dagger) = (null T)^perp.',
    'Together with (TT^dagger)^* = TT^dagger and (T^dagger T)^* = T^dagger T (Chapter 7), these 4 equations uniquely define Penrose\'s 1955 inverse.'
  ],
  invol: [
    'Why 6C.23 Needs W Finite-Dimensional Too: Definition 6.68 requires the domain of the map being inverted (here W = domain of T^dagger) to be finite-dim.',
    'Also (null T^dagger)^perp = ((range T)^perp)^perp = range T uses Theorem 6.52 on finite-dim range T <= W.',
    'Then (T^dagger)^dagger = (T^dagger|_{range T})^{-1} P = T|_{(null T)^perp} P_{(null T)^perp} = T.'
  ]
};
return d[s.prop]; })(state, D);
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
