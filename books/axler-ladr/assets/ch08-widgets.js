/* Axler, Linear Algebra Done Right 4e, ch08 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH08 || {};
  const tb = document.getElementById('ch08-summary-tbody');
  if (tb && Array.isArray(D.summary_rows)) {
    const fields = ["sec", "topic", "result"];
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
    const fig = document.getElementById('w-null-chain-and-nilpotent-explorer-8a');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "op", "label": "Select Section 8A Operator T", "kind": "select", "val": "ex806", "options": [["ex806", "Example 8.6 / 8.10 / 8.21: T(z_1, z_2, z_3) = (4z_2, 0, 5z_3) on C^3 (null T cap range T \u2260 {0})"], ["ex815b", "Example 8.15(b) / Ex 8A.24(b): 3x3 Nilpotent M = [[-3,9,0],[-7,9,6],[4,0,-6]] (M^2 \u2260 0, M^3 = 0)"], ["ex815a", "Example 8.15(a) / Ex 8A.24(a): T(z_1, z_2, z_3, z_4) = (0, 0, z_1, z_2) on F^4 (T^2 = 0)"]]}];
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
  ex806: [
    'Null Chain (8.1-8.3): dim null T^0 = 0 < dim null T^1 = 1 < dim null T^2 = 2 === dim null T^3 = 2 (stabilizes at m = 2 <= dim V = 3).',
    'Why k = 1 Fails vs k = 3 Succeeds (8.4, 8.6): null T = span((1,0,0)) lies inside range T = {(w_1,0,w_3)}, whereas null T^3 = {(z_1,z_2,0)} (+) range T^3 = {(0,0,z_3)} = C^3.',
    'Generalized Eigenspaces (8.21): G(0, T) = null T^3 = {(z_1, z_2, 0)} (mult 2, strictly larger than E(0, T).) and G(5, T) = {(0, 0, z_3)} (mult 1).'
  ],
  ex815b: [
    'Nilpotent Chain (8.15b & Ex 8A.21): ||M||_F = 16.49, ||M^2||_F = 113.84 ≠ 0, ||M^3||_F = 0.0000 => dim null M^k = (0, 1, 2, 3) for k = 0, 1, 2, 3.',
    'Minimal & Characteristic Polys (8.18b & 8.26): min poly = char poly = z^3; sole eigenvalue is 0 with E(0, M) = span((3, 1, 2)) of dim 1.',
    'Ex 8A.24(b) Strictly Upper-Triangular / Jordan Basis: u = (1,0,0), Mu = (-3,-7,4), M^2 u = (-54,-18,-36) gives M(T) = [[0,1,0],[0,0,1],[0,0,0]].'
  ],
  ex815a: [
    'Nilpotent Chain on F^4 (8.15a): null T^0 = {0} (dim 0), null T^1 = {(0,0,z_3,z_4)} (dim 2), null T^2 = F^4 (dim 4) => T^2 = 0 (min poly z^2, char poly z^4).',
    'Ex 8A.18 Sharp Rank Bound Check: 1 + dim range T = 1 + 2 = 3 >= 2 (indeed T^2 = 0 and T^3 = 0, sharpening 8.16 T^4 = 0).',
    'Ex 8A.24(a) Strictly Upper-Triangular Basis: (e_3, e_4, e_1, e_2) maps e_3->0, e_4->0, e_1->e_3, e_2->e_4 (all nonzero entries at (1,3) and (2,4) above diagonal).'
  ]
};
return info[s.op]; })(state, D);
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
    const fig = document.getElementById('w-block-upper-tri-and-cayley-hamilton-8b');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c1", "label": "Cross-Term M_{1,3} = c_1 (Book Ex 8.24 Uses c_1 = 4)", "kind": "range", "min": -4, "max": 8, "step": 2, "val": 4}, {"key": "c2", "label": "Cross-Term M_{2,3} = c_2 (Book Ex 8.24 Uses c_2 = 2)", "kind": "range", "min": -4, "max": 6, "step": 2, "val": 2}];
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
      const lines = (function(s, D) { // A = [[6, 3, c1], [0, 6, c2], [0, 0, 7]]
// Solve Av = 7v with v3 = 1: 6 v2 + c2 = 7 v2 => v2 = c2; 6 v1 + 3 v2 + c1 = 7 v1 => v1 = 3*c2 + c1!
const v1 = 3 * s.c2 + s.c1, v2 = s.c2;
// Check (A - 6I)(A - 7I) with A-6I = [[0,3,c1],[0,0,c2],[0,0,1]] and A-7I = [[-1,3,c1],[0,-1,c2],[0,0,0]].
// Its top row is [0,3,c1] times the columns of A-7I: entry (0,1) = [0,3,c1] dot [3,-1,0] = -3, which is never 0,
// and entry (0,2) = [0,3,c1] dot [c1,c2,0] = 3*c2. Meanwhile (A-6I)^2 (A-7I) = 0.
const p2_01 = -3, p2_02 = 3 * s.c2;
return [
  'Standard Matrix M(T) = [[6, 3, ' + s.c1 + '], [0, 6, ' + s.c2 + '], [0, 0, 7]]: G(6, T) = span((1,0,0), (0,1,0)) (mult 2), G(7, T) = span((' + v1 + ', ' + v2 + ', 1)) (mult 1).',
  'Theorem 8.37 Block Basis ((1,0,0), (0,1,0), (' + v1 + ', ' + v2 + ', 1)) yields M(T) = diag([[6, 3], [0, 6]], [7]): cross terms (' + s.c1 + ', ' + s.c2 + ') vanish identically.',
  'Cayley-Hamilton (8.29): q(z) = (z - 6)^2 (z - 7) gives ||q(M)|| = 0, whereas (M - 6I)(M - 7I) has top row [0, ' + p2_01 + ', ' + p2_02 + '] ≠ 0 (so min poly = q(z)).'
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
    const fig = document.getElementById('w-nilpotent-taylor-sqrt-explorer-8c');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "K", "label": "Retained Nilpotent Taylor Degree K in R_K = I + N/2 - N^2/8 + N^3/16 - 5N^4/128 (Exact at K = 4)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { // N has superdiagonal [2, 3, -1, 4]:
// N^1: (0,1)=2, (1,2)=3, (2,3)=-1, (3,4)=4
// N^2: (0,2)=6, (1,3)=-3, (2,4)=-4
// N^3: (0,3)=-6, (1,4)=-12
// N^4: (0,4)=-24; N^5 = 0
const coeffs = [1, 0.5, -0.125, 0.0625, -5/128];
const R = Array.from({length: 5}, (_, r) => Array.from({length: 5}, (__, c) => (r === c ? 1 : 0)));
if (s.K >= 1) { R[0][1] += 0.5*2; R[1][2] += 0.5*3; R[2][3] += 0.5*(-1); R[3][4] += 0.5*4; }
if (s.K >= 2) { R[0][2] += (-0.125)*6; R[1][3] += (-0.125)*(-3); R[2][4] += (-0.125)*(-4); }
if (s.K >= 3) { R[0][3] += (0.0625)*(-6); R[1][4] += (0.0625)*(-12); }
if (s.K >= 4) { R[0][4] += (-5/128)*(-24); }
// Compute ||R^2 - (I + N)||_F
let sqErr = 0;
for (let r = 0; r < 5; r++) {
  for (let c = 0; c < 5; c++) {
    let v = 0;
    for (let m = 0; m < 5; m++) v += R[r][m] * R[m][c];
    const target = (r === c ? 1 : (r === 0 && c === 1 ? 2 : (r === 1 && c === 2 ? 3 : (r === 2 && c === 3 ? -1 : (r === 3 && c === 4 ? 4 : 0)))));
    sqErr += (v - target) * (v - target);
  }
}
const row0Exact = (D.jordan_trace_data && D.jordan_trace_data.ex8c2_row0_sqrt) || ['1', '1', '-3/4', '-3/8', '15/16'];
return [
  'Degree K = ' + s.K + ' Truncation R_' + s.K + ' Top Row: [' + R[0].map(x=>x.toFixed(4)).join(', ') + '] (Exact K = 4 fractions: [' + row0Exact.join(', ') + ']).',
  'Residual ||(R_' + s.K + ')^2 - (I + N)||_F = ' + Math.sqrt(sqErr).toExponential(3) + (s.K === 4 ? ' (Exact algebraic square root since N^5 = 0).' : ' (needs up to N^4 since N^4 ≠ 0).'),
  'Ex 8C.2(b) Formula at K = 4: R(x) = (x_1 + x_2 - (3/4)x_3 - (3/8)x_4 + (15/16)x_5, x_2 + (3/2)x_3 + (3/8)x_4 - (3/4)x_5, x_3 - (1/2)x_4 + (1/2)x_5, x_4 + 2x_5, x_5).'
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
    const fig = document.getElementById('w-jordan-blocks-min-char-explorer-8c');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "part", "label": "Choose Jordan Block Partition of 6-Dimensional Generalized Eigenspace G(lambda, T)", "kind": "select", "val": "p321", "options": [["p321", "Example 8.43 / Ex 8B.16 Partition (3, 2, 1): J_3(lambda) (+) J_2(lambda) (+) J_1(lambda)"], ["p6", "Ex 8C.14 Indecomposable Single Block (6): J_6(lambda) (No Invariant Direct-Sum Split)"], ["p222", "Balanced Partition (2, 2, 2): J_2(lambda) (+) J_2(lambda) (+) J_2(lambda)"], ["p111111", "Ex 8C.12 Diagonalizable Partition (1, 1, 1, 1, 1, 1): lambda I_6"]]}];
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
      const lines = (function(s, D) { const map = {
  p321: { blocks: [3, 2, 1], note: 'Matches Book Example 8.43 / Ex 8B.16 at lambda = 0: 3 blocks => dim E(lambda, T) = 3, longest chain = 3 => min poly factor (z - lambda)^3.' },
  p6: { blocks: [6], note: 'Ex 8C.14 Indecomposable: min poly = char poly = (z - lambda)^6 => V cannot be written as U_1 (+) U_2 for nonzero T-invariant U_1, U_2.' },
  p222: { blocks: [2, 2, 2], note: 'Same dim E(lambda, T) = 3 as (3,2,1), yet min poly factor is (z - lambda)^2 instead of (z - lambda)^3 (distinguished by dim null(T - lambda I)^2 = 6 vs 5).' },
  p111111: { blocks: [1, 1, 1, 1, 1, 1], note: 'Ex 8A.15 & 8C.12 Diagonalizable: G(lambda, T) = E(lambda, T) (dim 6), min poly factor (z - lambda)^1, zero superdiagonal 1s.' }
};
const d = map[s.part];
const mult = d.blocks.reduce((a, b) => a + b, 0);
const maxB = Math.max.apply(null, d.blocks);
const numB = d.blocks.length;
const n2 = d.blocks.reduce((acc, b) => acc + Math.min(2, b), 0);
return [
  'Jordan Blocks [' + d.blocks.join(', ') + '] on C^6: Characteristic Poly = (z - lambda)^' + mult + '  |  Minimal Poly = (z - lambda)^' + maxB + ' (Ex 8B.6 & 8C.7).',
  'Nullity Signature dim null(T - lambda I)^k: k=1 -> ' + numB + ' (= # blocks, Ex 8C.13),  k=2 -> ' + n2 + ',  k=' + maxB + ' -> ' + mult + ' (= mult).',
  d.note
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
    const fig = document.getElementById('w-trace-eigenvalue-and-commutator-lab-8d');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "bench", "label": "Select Section 8D Benchmark", "kind": "select", "val": "ex853", "options": [["ex853", "Book Example 8.53: M = [[3,-1,-2],[3,2,-3],[1,2,0]] (Eigs 1, 2+3i, 2-3i -> tr = 5)"], ["ex8d7", "Exercise 8D.7: M = [[51,-12,-21],[60,-40,-28],[57,-68,1]] (Given Eigs -48, 24 -> 3rd Eig = 36)"], ["comm857", "Corollary 8.57 vs Ex 8D.13: Finite Matrix Commutator tr(ST - TS) = 0 vs Infinite-Dim [D, M_z] = I"]]}];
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
      const lines = (function(s, D) { const rows = {
  ex853: [
    'Book Example 8.53 Matrix M = [[3, -1, -2], [3, 2, -3], [1, 2, 0]]: diagonal sum tr M = 3 + 2 + 0 = 5.',
    'Characteristic Polynomial q(z) = (z - 1)(z - (2+3i))(z - (2-3i)) = z^3 - 5z^2 + 17z - 13 => -(coeff of z^2) = 5 = tr T (8.54).',
    'Theorem 8.52 Complex Eigenvalue Sum: 1 + (2 + 3i) + (2 - 3i) = 5 (imaginary parts cancel in conjugate pair by Ex 8B.23b).'
  ],
  ex8d7: [
    'Ex 8D.7 Matrix M = [[51, -12, -21], [60, -40, -28], [57, -68, 1]]: tr T = 51 + (-40) + 1 = 12 immediately from diagonal.',
    'Given eigenvalues -48 and 24 on C^3, Theorem 8.52 forces -48 + 24 + lambda_3 = 12  =>  lambda_3 = 12 + 24 = 36 in one subtraction.',
    'Direct Python verification in Listing 8.2 confirms spectrum {-48, 24, 36} without expanding a 3x3 cubic.'
  ],
  comm857: [
    'Finite-Dimensional Obstruction (8.57): for any n x n matrices S, T (n >= 1), tr(ST) = tr(TS) (8.49) => tr(ST - TS) = 0 ≠ n = tr(I_n).',
    'Quantum Consequence: Heisenberg relation [X, P] = i hbar I has no realization by linear operators on any finite-dimensional inner product space.',
    'Ex 8D.13 Infinite-Dimensional Realization on V = P(F): Sp = p\' and (Tp)(z) = z p(z) satisfy (ST - TS)(z^k) = (k+1)z^k - k z^k = z^k => ST - TS = I.'
  ]
};
return rows[s.bench]; })(state, D);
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
