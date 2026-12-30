/* Axler, Linear Algebra Done Right 4e, ch03x1 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X1 || {};
  const tb = document.getElementById('ch03x1-summary-tbody');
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
    const fig = document.getElementById('w-3a1-3a2-nonlinearity-detector');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "prob", "label": "Exercise Function T", "kind": "select", "val": "3a1", "options": [["3a1", "3A.1: T(x,y,z) = (2x - 4y + 3z + b, 6x + c*x*y*z) on R^3 -> R^2"], ["3a2", "3A.2: Tp = (3p(4) + 5p'(6) + b*p(1)p(2), int_{-1}^2 x^3 p + c*sin p(0))"]]}, {"key": "b", "label": "Parameter b", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 0}, {"key": "c", "label": "Parameter c", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const b = s.b, c = s.c;
if (s.prob === '3a1') {
  return [
    'Probe 1 (Zero Test 3.10): T(0,0,0) = (' + b + ', 0) -> ' + (b === 0 ? 'Passes T(0)=0.' : 'Fails T(0)=0 since b = ' + b + ' ≠ 0.'),
    'Probe 2 (Homogeneity at v=(1,1,1), lambda=2): T(2,2,2) = (' + (2 + b) + ', ' + (12 + 8*c) + ') vs 2*T(1,1,1) = (' + (2 + 2*b) + ', ' + (12 + 2*c) + ').',
    (b === 0 && c === 0) ? 'Verdict at b = 0, c = 0: valid linear map in L(R^3, R^2).' : 'Verdict: not linear: residual T(2v) - 2Tv = (' + (-b) + ', ' + (6*c) + ') ≠ (0, 0).'
  ];
}
const gap2 = c * (Math.sin(2) - 2 * Math.sin(1));
return [
  'Probe (Homogeneity on constant polynomial p(x) = 1 with lambda = 2):',
  'Slot 1: T(2)_1 = 6 + 4b = ' + (6 + 4*b) + ' vs 2*T(1)_1 = 6 + 2b = ' + (6 + 2*b) + ' (gap = ' + (2*b) + ').',
  (b === 0 && c === 0) ? 'Verdict at b = 0, c = 0: valid linear map in L(P(R), R^2).' : 'Slot 2 gap: c*(sin 2 - 2 sin 1) = ' + gap2.toFixed(4) + ' -> not linear unless b = 0 and c = 0.'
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
    const fig = document.getElementById('w-3a3-3a7-basis-action-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "item", "label": "Select Proof Walkthrough", "kind": "select", "val": "3a3", "options": [["3a3", "3A.3: Reconstruct Any T in L(F^n, F^m) From Columns A_{.,k} = T(e_k)"], ["3a4", "3A.4: Why Tv_1, .., Tv_m Independent Forces v_1, .., v_m Independent (Even If T Not Injective)"], ["3a7", "3A.7: Why Every T in L(V) With dim V = 1 Satisfies Tv = lambda * v"]]}];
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
  '3a3': [
    'Step 1: Evaluate T on standard basis e_1, .., e_n of F^n to define scalars (A_{1,k}, .., A_{m,k}) = T(e_k) in F^m.',
    'Step 2: Write arbitrary x = (x_1, .., x_n) = x_1 e_1 + .. + x_n e_n and apply linearity: Tx = sum_{k=1}^n x_k T(e_k).',
    'Step 3: Coordinate j of Tx is A_{j,1} x_1 + .. + A_{j,n} x_n: proving every linear map F^n -> F^m has matrix form.'
  ],
  '3a4': [
    'Suppose a_1 v_1 + .. + a_m v_m = 0 in V. Apply T and use T(0) = 0 (3.10): T(a_1 v_1 + .. + a_m v_m) = 0 in W.',
    'Expand by additivity & homogeneity: a_1(Tv_1) + .. + a_m(Tv_m) = 0 in W.',
    'Since Tv_1, .., Tv_m is linearly independent in W, a_1 = .. = a_m = 0 -> v_1, .., v_m is linearly independent in V.'
  ],
  '3a7': [
    'Pick a basis u (length 1, u ≠ 0) of 1-dimensional V. Because Tu lies in V = span(u), Tu = lambda * u for some lambda in F.',
    'Take any v in V; write v = a * u (a in F). Then Tv = T(a u) = a(Tu) = a(lambda u) = (a lambda)u = lambda(a u) = lambda v.',
    'Thus T is multiplication by scalar lambda on all of V.'
  ]
};
return d[s.item]; })(state, D);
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
    const fig = document.getElementById('w-3a8-3a9-axiom-splitter');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Counterexample", "kind": "select", "val": "3a8", "options": [["3a8", "3A.8 (R^2 -> R): phi(x, y) = (x^3 + y^3)^(1/3) [Homogeneous, Fails +]"], ["3a9", "3A.9 (C -> C over C): phi(z) = conj(z) [Additive, Fails C-Homogeneity]"]]}, {"key": "a", "label": "Test Scalar Parameter a", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 2}];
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
function cbrt(z) { return z < 0 ? -Math.pow(-z, 1/3) : Math.pow(z, 1/3); }
if (s.ex === '3a8') {
  const v1 = 1, v2 = 2;
  const lhs = cbrt(Math.pow(a*v1, 3) + Math.pow(a*v2, 3));
  const rhs = a * cbrt(1 + 8);
  return [
    'Homogeneity Test at v=(1, 2) & scalar a=' + a + ': phi(av) = ' + lhs.toFixed(5) + ' === a*phi(v) = ' + rhs.toFixed(5) + ' (Passes for all a in R).',
    'Additivity Test at u=(1, 0), w=(0, 1): phi(u + w) = phi(1, 1) = 2^(1/3) = ' + cbrt(2).toFixed(5) + '.',
    'Whereas phi(u) + phi(w) = 1 + 1 = 2.00000 ≠ ' + cbrt(2).toFixed(5) + ' -> fails additivity, not linear.'
  ];
}
return [
  'Additivity on C: conj((x_1 + i y_1) + (x_2 + i y_2)) = (x_1+x_2) - i(y_1+y_2) === conj(w) + conj(z) (passes for all w, z in C).',
  'Real Homogeneity holds (conj(a*z) = a*conj(z) for a in R), but Complex Homogeneity at lambda = ' + a + '*i, z = 1:',
  'phi((' + a + 'i)*1) = -(' + a + ')i   vs   (' + a + 'i)*phi(1) = +(' + a + ')i -> ' + (a === 0 ? 'agrees trivially at 0; move slider a ≠ 0 to see sign flip.' : 'Mismatch (-' + a + 'i ≠ +' + a + 'i) -> not C-linear.')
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
