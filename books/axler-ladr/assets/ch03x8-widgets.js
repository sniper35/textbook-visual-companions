/* Axler, Linear Algebra Done Right 4e, ch03x8 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X8 || {};
  const tb = document.getElementById('ch03x8-summary-tbody');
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
    const fig = document.getElementById('w-3d6-3d8-equivalence-classifier');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "rel", "label": "Select Multiplier Action on T in L(V, W)", "kind": "select", "val": "left", "options": [["left", "3D.6 Left Action S = E T (E in L(W) Invertible)"], ["right", "3D.7 Right Action S = T E (E in L(V) Invertible)"], ["both", "3D.8 Two-Sided Action S = E_2 T E_1 (E_1 in L(V), E_2 in L(W) Invertible)"]]}];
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
  left: [
    'Left Multiplication S = E T (row operations on M(T)): Post-composes outputs in W by isomorphism E.',
    'Exact Invariant (3D.6): null S === null T (identical subspace of V), while range S = E(range T) can move inside W.',
    'Key Proof Step: E_0(Tv) = Sv is well-defined & injective on range T <= W (fin-dim), then 3D.5 extends E_0 to invertible E in L(W).'
  ],
  right: [
    'Right Multiplication S = T E (column operations on M(T)): Pre-composes inputs in V by isomorphism E.',
    'Exact Invariant (3D.7): range S === range T (identical subspace of W), while null S = E^{-1}(null T) can move inside V.',
    'Key Proof Step: Match a basis of null S to a basis of null T (same length n - r) and match preimages of a basis of range S = range T.'
  ],
  both: [
    'Two-Sided Multiplication S = E_2 T E_1 (simultaneous domain & codomain basis changes):',
    'Exact Invariant (3D.8): dim null S === dim null T (equivalently dim range S === dim range T by 3.21).',
    'Connects to Exercise 3C.5: every rank-r map reduces to the unique diagonal 0-1 canonical matrix I_r (+) 0.'
  ]
};
return info[s.rel]; })(state, D);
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
    const fig = document.getElementById('w-3d10-annihilating-maps-dim');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "dim V", "kind": "range", "min": 1, "max": 8, "step": 1, "val": 5}, {"key": "k", "label": "dim U (subspace U <= V, capped at dim V)", "kind": "range", "min": 0, "max": 8, "step": 1, "val": 2}, {"key": "m", "label": "dim W", "kind": "range", "min": 1, "max": 6, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const n = s.n, k = Math.min(s.k, n), m = s.m;
const dim_lvw = n * m, dim_luw = k * m, dim_e = (n - k) * m;
return [
  'Restriction Map Phi : L(V, W) -> L(U, W), Phi(T) = T|_U | dim L(V, W) = ' + n + '*' + m + ' = ' + dim_lvw + ', dim L(U, W) = ' + k + '*' + m + ' = ' + dim_luw + '.',
  'Surjectivity of Phi (by Exercise 3A.13): range Phi = L(U, W) -> dim range Phi = ' + dim_luw + '.',
  'Formula (3D.10b): dim E = dim null Phi = ' + dim_lvw + ' - ' + dim_luw + ' = (dim V - dim U)(dim W) = (' + n + ' - ' + k + ')*' + m + ' = ' + dim_e + ' (= dim L(V/U, W)).'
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
    const fig = document.getElementById('w-3d12-three-factor-stu-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Upper-Triangular Shear Parameter a in S = [[1, a], [0, 1]]", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 2}, {"key": "b", "label": "Lower-Triangular Shear Parameter b in U = [[1, 0], [b, 1]]", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const a = s.a, b = s.b;
const t11 = 1 + a*b, t12 = -a, t21 = -b, t22 = 1;
const us11 = 1, us12 = a, us21 = b, us22 = 1 + a*b;
const su11 = 1 + a*b, su12 = a, su21 = b, su22 = 1;
return [
  'Choose S = [[1, ' + a + '], [0, 1]] and U = [[1, 0], [' + b + ', 1]]; set T = S^{-1} U^{-1} = [[' + t11 + ', ' + t12 + '], [' + t21 + ', ' + t22 + ']] so S T U = I.',
  'True Inverse T^{-1} = U S = [[' + us11 + ', ' + us12 + '], [' + us21 + ', ' + us22 + ']] -> check T * (U S) === [[1, 0], [0, 1]].',
  'Contrast wrong order S U = [[' + su11 + ', ' + su12 + '], [' + su21 + ', ' + su22 + ']]: ' + ((a === 0 || b === 0) ? 'coincides only when a=0 or b=0.' : 'S U ≠ U S = T^{-1} because S and U do not commute.')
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
