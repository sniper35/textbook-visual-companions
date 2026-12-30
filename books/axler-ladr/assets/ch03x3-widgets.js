/* Axler, Linear Algebra Done Right 4e, ch03x3 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X3 || {};
  const tb = document.getElementById('ch03x3-summary-tbody');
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
    const fig = document.getElementById('w-3b3-synthesis-map-dictionary');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "list_kind", "label": "List v_1, .., v_m in V = R^2 (Defining T(z_1, .., z_m) = sum z_k v_k)", "kind": "select", "val": "basis", "options": [["indep_only", "m = 1: v_1 = (1, 2) [Independent Only, Not Spanning R^2]"], ["span_only", "m = 3: (1, 0), (0, 1), (1, 1) [Spans R^2, Not Independent]"], ["basis", "m = 2: (1, 2), (3, 5) [Basis of R^2: Both Independent & Spanning]"], ["neither", "m = 2: (1, 2), (2, 4) [Neither Independent Nor Spanning R^2]"]]}];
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
  indep_only: [
    'Synthesis Map T : R^1 -> R^2 given by T(z_1) = z_1 * (1, 2).',
    '(a) Spanning Test: range T = span((1, 2)) ≠ R^2 -> T is not surjective.',
    '(b) Independence Test: null T = {z_1 : z_1*(1,2)=(0,0)} = {0} -> T is injective.'
  ],
  span_only: [
    'Synthesis Map T : R^3 -> R^2 given by T(z_1, z_2, z_3) = z_1(1,0) + z_2(0,1) + z_3(1,1).',
    '(a) Spanning Test: range T = span((1,0),(0,1),(1,1)) = R^2 -> T is surjective.',
    '(b) Independence Test: null T = span((1, 1, -1)) ≠ {0} -> T is not injective.'
  ],
  basis: [
    'Synthesis Map T : R^2 -> R^2 given by T(z_1, z_2) = z_1(1,2) + z_2(3,5).',
    '(a) Spanning <=> Surjective: range T = R^2 (yes) | (b) Independent <=> Injective: null T = {0} (yes).',
    'Bonus Synthesis: v_1, .., v_m is a basis of V iff T : F^m -> V is both injective and surjective (invertible, Section 3D).'
  ],
  neither: [
    'Synthesis Map T : R^2 -> R^2 given by T(z_1, z_2) = z_1(1,2) + z_2(2,4).',
    '(a) range T = span((1, 2)) (dim 1 < 2) -> not surjective.',
    '(b) null T = span((2, -1)) (dim 1 > 0) -> not injective.'
  ]
};
return c[s.list_kind]; })(state, D);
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
    const fig = document.getElementById('w-3b4-3b8-sum-break-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "prob", "label": "Select Non-Subspace Set of Linear Maps", "kind": "select", "val": "3b4", "options": [["3b4", "3B.4: {T in L(R^5, R^4) : dim null T > 2}"], ["3b7", "3B.7: {T in L(V, W) : T not injective} (2 <= dim V <= dim W)"], ["3b8", "3B.8: {T in L(V, W) : T not surjective} (dim V >= dim W >= 2)"]]}];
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
      const lines = (function(s, D) { const p = {
  '3b4': [
    'Note first: 0 map has dim null 0 = 5 > 2 (so 0 lies in the set; you must refute additive closure).',
    'Pick T_1(x_1, .., x_5) = (x_1, x_2, 0, 0) [dim null T_1 = 3 > 2] and T_2(x_1, .., x_5) = (0, 0, x_3, x_4) [dim null T_2 = 3 > 2].',
    'Sum (T_1 + T_2)(x_1, .., x_5) = (x_1, x_2, x_3, x_4) has null = {(0,0,0,0,x_5)} -> dim null(T_1+T_2) = 1 <= 2 (leaves set).'
  ],
  '3b7': [
    'With bases v_1, .., v_n of V (n >= 2) and w_1, .., w_m of W (m >= n): 0 map is in the set (null 0 = V ≠ {0}).',
    'Define T_1: v_1 -> w_1, v_2, .., v_n -> 0 (kills v_2 ≠ 0, not injective); T_2: v_1 -> 0, v_k -> w_k for k = 2, .., n (kills v_1 ≠ 0, not injective).',
    'Sum T_1 + T_2 maps every v_k -> w_k (k = 1, .., n), so sum c_k w_k = 0 => all c_k = 0 -> null(T_1+T_2) = {0} (injective, leaves set).'
  ],
  '3b8': [
    'With bases v_1, .., v_n of V (n >= m >= 2) and w_1, .., w_m of W: 0 map is in the set (range 0 = {0} ≠ W).',
    'Define T_1: v_1 -> w_1, others -> 0 (misses w_2, not surjective); T_2: v_k -> w_k for k = 2, .., m, others -> 0 (misses w_1, not surjective).',
    'Sum T_1 + T_2 has range = span(w_1, .., w_m) = W -> surjective (leaves set, not a subspace).'
  ]
};
return p[s.prob]; })(state, D);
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
    const fig = document.getElementById('w-3b5-3b6-self-exact-parity-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Ambient Dimension n = dim V", "kind": "range", "min": 1, "max": 8, "step": 1, "val": 5}];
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
      const lines = (function(s, D) { const n = s.n;
if (n % 2 === 1) {
  return [
    'Dimension n = ' + n + ' (Odd): Suppose T in L(F^' + n + ') satisfied range T = null T.',
    'Then dim range T = dim null T = k (an integer), so Theorem 3.21 gives ' + n + ' = dim null T + dim range T = 2k.',
    'Impossible: 2k is always even whereas ' + n + ' is odd (generalizes Exercise 3B.6 at n = 5).'
  ];
}
const k = n / 2;
return [
  'Dimension n = ' + n + ' (Even, n = 2 * ' + k + '): Operator T in L(F^' + n + ') with range T = null T exists (dim null = dim range = ' + k + ').',
  'Explicit Construction (generalizing 3B.5 at n = 4): T(x_1, .., x_' + n + ') = (0, .., 0, x_1, .., x_' + k + ') (' + k + ' leading zeros).',
  'Check: null T = {(0.0, a_1.a_' + k + ')} === range T, and T^2 = 0.'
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
