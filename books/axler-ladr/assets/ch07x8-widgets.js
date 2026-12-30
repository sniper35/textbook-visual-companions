/* Axler, Linear Algebra Done Right 4e, ch07x8 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X8 || {};
  const tb = document.getElementById('ch07x8-summary-tbody');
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
    const fig = document.getElementById('w-7d2-7d8-orthogonality-preserver-vs-unit-cols');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mode", "label": "Select 2x2 Matrix Test Case on R^2", "kind": "select", "val": "trap7d8", "options": [["trap7d8", "Ex 7D.8 Counterexample: M(S) = [[1, 3/5], [0, 4/5]] (Both Columns Unit-Norm, Yet not Unitary)"], ["conf7d2", "Ex 7D.2 Conformal Map: M(T) = [[3, -4], [4, 3]] = 5 * Q (Preserves Orthogonality => 5 * Isometry)"], ["aniso", "Anisotropic Scaling: M(T) = [[2, 0], [0, 1]] (Fails Orthogonality on e_1 + e_2 vs e_1 - e_2)"]]}];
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
      const lines = (function(s, D) { const cases = {
  trap7d8: [
    'M(S) = [[1, 0.6], [0, 0.8]]: ||Se_1|| = ||(1, 0)|| = 1.0000 and ||Se_2|| = ||(0.6, 0.8)|| = 1.0000.',
    'Yet <Se_1, Se_2> = 0.6 ≠ 0, and ||S(e_1 + e_2)|| = ||(1.6, 0.8)|| = 1.7889 ≠ sqrt(2) = ||e_1 + e_2||.',
    'Refutes Ex 7D.8: preserving unit norm on one orthonormal basis does not make S unitary (need orthogonality <Se_j, Se_k> = 0 too, 7.49d).' 
  ],
  conf7d2: [
    'M(T) = [[3, -4], [4, 3]]: <Te_1, Te_2> = 12 - 12 = 0 and <T(e_1+e_2), T(e_1-e_2)> = <(-1,7),(7,1)> = 0.',
    'Equal Column Norms: ||Te_1|| = ||Te_2|| = c = 5 > 0, and T = 5 * [[0.6, -0.8], [0.8, 0.6]] = 5 * S with S unitary.',
    'Confirms Ex 7D.2: every nonzero orthogonality-preserving linear map is a scalar multiple c * S of an isometry.'
  ],
  aniso: [
    'M(T) = [[2, 0], [0, 1]]: preserves <e_1, e_2> = 0 (<Te_1, Te_2> = 0), yet fails on <e_1 + e_2, e_1 - e_2> = 0.',
    'Evaluate: <T(1, 1), T(1, -1)> = <(2, 1), (2, -1)> = 4 - 1 = 3 ≠ 0 (= ||Te_1||^2 - ||Te_2||^2).',
    'Shows why testing <e_j + e_k, e_j - e_k> = 0 in Ex 7D.2 forces ||Te_j|| === ||Te_k||.'
  ]
};
return cases[s.mode]; })(state, D);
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
    const fig = document.getElementById('w-7d5-householder-reflection-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "alpha", "label": "Mirror Subspace Line U Angle alpha (deg) in R^2", "kind": "range", "min": 0, "max": 150, "step": 15, "val": 30}];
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
      const lines = (function(s, D) { const a = s.alpha * Math.PI / 180;
const ux = Math.cos(a), uy = Math.sin(a);
// P_U = [[ux^2, ux*uy], [ux*uy, uy^2]], S = 2 P_U - I = [[cos 2a, sin 2a], [sin 2a, -cos 2a]]
const c2 = Math.cos(2 * a), s2 = Math.sin(2 * a);
return [
  'Subspace U = span((' + ux.toFixed(3) + ', ' + uy.toFixed(3) + ')),  U^perp = span((' + (-uy).toFixed(3) + ', ' + ux.toFixed(3) + ')).',
  'Orthogonal Projection P_U = [[' + (ux*ux).toFixed(3) + ', ' + (ux*uy).toFixed(3) + '], [' + (ux*uy).toFixed(3) + ', ' + (uy*uy).toFixed(3) + ']]  =>  S = 2P_U - I = [[' + c2.toFixed(3) + ', ' + s2.toFixed(3) + '], [' + s2.toFixed(3) + ', ' + (-c2).toFixed(3) + ']].',
  'Ex 7D.5 Verification: S^* = S (self-adjoint), S^* S = I (unitary), Su = +u on U, and Sw = -w on U^perp.'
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
    const fig = document.getElementById('w-7d9-7d10-contraction-and-unitary-lift-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "t1", "label": "Eigenvalue t_1 in [-1, 1] of Self-Adjoint Contraction T", "kind": "range", "min": -1.0, "max": 1.0, "step": 0.2, "val": 0.6}, {"key": "t2", "label": "Eigenvalue t_2 in [-1, 1] of Self-Adjoint Contraction T", "kind": "range", "min": -1.0, "max": 1.0, "step": 0.2, "val": -0.8}];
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
      const lines = (function(s, D) { const t1 = s.t1, t2 = s.t2;
const r1 = Math.sqrt(Math.max(1 - t1*t1, 0)), r2 = Math.sqrt(Math.max(1 - t2*t2, 0));
const m1 = Math.hypot(t1, r1), m2 = Math.hypot(t2, r2);
return [
  'Self-Adjoint Contraction T = diag(' + t1.toFixed(2) + ', ' + t2.toFixed(2) + ') (||Tv|| <= ||v||): Ex 7D.10(a) I - T^2 = diag(' + (1-t1*t1).toFixed(2) + ', ' + (1-t2*t2).toFixed(2) + ') >= 0.',
  'Unique Positive Square Root sqrt(I - T^2) = diag(' + r1.toFixed(4) + ', ' + r2.toFixed(4) + ')  =>  U = T + i sqrt(I - T^2) = diag(' + t1.toFixed(2) + '+' + r1.toFixed(2) + 'i, ' + t2.toFixed(2) + '+' + r2.toFixed(2) + 'i).',
  'Ex 7D.10(b) Unitarity Check: |t_1 + i r_1| = ' + m1.toFixed(4) + ',  |t_2 + i r_2| = ' + m2.toFixed(4) + ' => U^* U = I (maps [-1, 1] onto upper unit semicircle).' 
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
