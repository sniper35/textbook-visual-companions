/* Axler, Linear Algebra Done Right 4e, ch05x9 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05X9 || {};
  const tb = document.getElementById('ch05x9-summary-tbody');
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
    const fig = document.getElementById('w-5e1-5e7-commuting-eigenspace-refiner');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case_id", "label": "Select Commuting Pair (S, T) on C^4", "kind": "select", "val": "ex5e1", "options": [["ex5e1", "5E.1 Two Diagonal Operators: S = diag(1, 1, 2, 3) & T = diag(1, 2, 3, 3)"], ["ex5e7", "5E.7 S Diagonalizable + T Defective: S = diag(4, 4, 9, 9) & T = Jordan(2) (+) Jordan(5)"]]}];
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
      const lines = (function(s, D) { if (s.case_id === 'ex5e1') {
  return [
    'S = diag(1, 1, 2, 3) has 2D eigenspace E(1, S) = span(e_1, e_2) | T = diag(1, 2, 3, 3) has 2D eigenspace E(3, T) = span(e_3, e_4).',
    'Lemma 5.75 guarantees T preserves full E(1, S), not arbitrary lines inside E(1, S): U = span(e_1 + e_2) is S-invariant, yet T(e_1 + e_2) = e_1 + 2e_2 notin U.',
    'Symmetrically, W = span(e_3 + e_4) is T-invariant (Tw = 3w), yet S(e_3 + e_4) = 2e_3 + 3e_4 notin W.'
  ];
}
return [
  'S = diag(4, 4, 9, 9) (diagonalizable) commutes with block-Jordan T = [[2, 1, 0, 0], [0, 2, 0, 0], [0, 0, 5, 1], [0, 0, 0, 5]].',
  'Ex 5E.7 Recipe: E(4, S) = span(e_1, e_2) and E(9, S) = span(e_3, e_4) are T-invariant (5.75).',
  'Upper-triangularizing T|_{E(4, S)} and T|_{E(9, S)} separately (5.47) keeps M(S) = diag(4, 4, 9, 9) diagonal while M(T) is upper-triangular.'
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
    const fig = document.getElementById('w-5e8-bivariate-p3-monomial-matrix-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "idx", "label": "Inspect Basis Element k in (1, x, y, x^2, xy, y^2, x^3, x^2 y, x y^2, y^3)", "kind": "range", "min": 1, "max": 10, "step": 1, "val": 8}];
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
      const lines = (function(s, D) { const mons = [
  [0, 0, '1'], [1, 0, 'x'], [0, 1, 'y'],
  [2, 0, 'x^2'], [1, 1, 'xy'], [0, 2, 'y^2'],
  [3, 0, 'x^3'], [2, 1, 'x^2 y'], [1, 2, 'x y^2'], [0, 3, 'y^3']
];
const k = s.idx - 1;
const j = mons[k][0], r = mons[k][1], lbl = mons[k][2];
function findSlot(a, b) {
  for (let i = 0; i < mons.length; i++) if (mons[i][0] === a && mons[i][1] === b) return (i + 1) + ' (' + mons[i][2] + ')';
  return 'none';
}
const dx = j === 0 ? '0' : j + ' * ' + mons.filter(m => m[0]===j-1 && m[1]===r)[0][2] + '  [basis slot ' + findSlot(j-1, r) + ' < ' + s.idx + ']';
const dy = r === 0 ? '0' : r + ' * ' + mons.filter(m => m[0]===j && m[1]===r-1)[0][2] + '  [basis slot ' + findSlot(j, r-1) + ' < ' + s.idx + ']';
return [
  'Basis Vector v_' + s.idx + ' = ' + lbl + ' (total degree ' + (j + r) + ') in 10-dimensional P_3(R^2):',
  'D_x(v_' + s.idx + ') = ' + dx + '  ->  column ' + s.idx + ' of M(D_x) is nonzero only strictly above row ' + s.idx + '.',
  'D_y(v_' + s.idx + ') = ' + dy + '  ->  column ' + s.idx + ' of M(D_y) is nonzero only strictly above row ' + s.idx + '.'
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
    const fig = document.getElementById('w-5e9-5e10-infinite-family-and-real-581');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "theta", "label": "Rotation Angle theta (degrees) for S = Rot(theta) and T = Rot(-theta) on R^2 vs C^2", "kind": "select", "val": "90", "options": [["90", "theta = 90 deg (Ex 5E.10: S(x,y) = (-y,x), T = -S => S+T = 0, ST = I)"], ["60", "theta = 60 deg (S + T = I has real eig 1, ST = I has real eig 1)"], ["45", "theta = 45 deg (S + T = sqrt(2) I has real eig sqrt(2), ST = I has real eig 1)"]]}];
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
      const lines = (function(s, D) { const deg = Number(s.theta), rad = deg * Math.PI / 180;
const sum_eig = (2 * Math.cos(rad)).toFixed(4);
return [
  'Commuting Rotations on R^2: S = Rot(+' + deg + ' deg) and T = Rot(-' + deg + ' deg) = S^{-1} satisfy ST = TS = I.',
  'Over F = R (Ex 5E.10): eig_R(S) = empty and eig_R(T) = empty, yet S + T = (' + sum_eig + ')I has real eig ' + sum_eig + ' and ST = I has real eig 1.',
  'Over F = C (Theorem 5.81): Common eigenvectors (1, -i) and (1, i) give paired complex eigenvalues e^{+-i*' + deg + ' deg}, where e^{i*theta} + e^{-i*theta} = ' + sum_eig + ' and e^{i*theta}*e^{-i*theta} = 1.'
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
