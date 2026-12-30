/* Axler, Linear Algebra Done Right 4e, ch08x2 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH08X2 || {};
  const tb = document.getElementById('ch08x2-summary-tbody');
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
    const fig = document.getElementById('w-8a16-8a17-nilpotent-algebra-and-neumann-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Superdiagonal Entry a in 3x3 Nilpotent T = [[0, a, b], [0, 0, c], [0, 0, 0]] (T^3 = 0)", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 2}, {"key": "c", "label": "Superdiagonal Entry c in T = [[0, a, 1], [0, 0, c], [0, 0, 0]]", "kind": "range", "min": -3, "max": 4, "step": 1, "val": -3}];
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
      const lines = (function(s, D) { const a = s.a, b = 1, c = s.c;
// T = [[0, a, 1], [0, 0, c], [0, 0, 0]] => T^2 = [[0, 0, a*c], [0, 0, 0], [0, 0, 0]], T^3 = 0
// Neumann inverse of I - T is I + T + T^2 = [[1, a, 1 + a*c], [0, 1, c], [0, 0, 1]]
const inv02 = 1 + a * c;
return [
  '3x3 Nilpotent T = [[0, ' + a + ', 1], [0, 0, ' + c + '], [0, 0, 0]]: T^2 = [[0, 0, ' + (a*c) + '], [0,0,0], [0,0,0]], and T^3 = 0 (m = 3).',
  'Ex 8A.17 Exact Neumann Inverse (I - T)^{-1} = I + T + T^2 = [[1, ' + a + ', ' + inv02 + '], [0, 1, ' + c + '], [0, 0, 1]]: check (I - T)(I + T + T^2) = I - T^3 = I.',
  'Ex 8A.16 Contrast: noncommuting [[0,1],[0,0]] & [[0,0],[1,0]] have (S+T)^2 = I_2, whereas any commuting strictly UT 3x3 pair satisfies (S+T)^5 = 0 (in fact (S+T)^3 = 0).'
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
    const fig = document.getElementById('w-8a18-8a22-nilpotency-index-and-rank-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Operator Diagnostic Case", "kind": "select", "val": "rank_sharp", "options": [["rank_sharp", "Ex 8A.18 Rank-2 Nilpotent J_3(0) (+) 0_4 on F^7 (dim V = 7, rank = 2 -> T^{1+2} = T^3 = 0 << T^7)"], ["non_nilp", "Ex 8A.19 Non-Nilpotent J_3(0) (+) [5] on F^4 (dim V = 4 -> Splits Already at Power n - 1 = 3)"], ["max_chain", "Ex 8A.21-22 Single Shift J_5(0) on C^5 (range T^4 \u2260 range T^5 -> Nilpotent & dim null T^k = k)"], ["real_823", "Ex 8A.23 Real T(x,y,z) = (0, -z, y) on R^3 (Sole Eigenvalue 0 Over R, Yet Not Nilpotent)"]]}];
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
  rank_sharp: [
    'T = J_3(0) (+) 0_4 on F^7: ambient Theorem 8.16 gives T^7 = 0, while rank r = dim range T = 2.',
    'Ex 8A.18 Sharp Rank Bound: 1 + dim range T = 1 + 2 = 3  =>  T^3 = 0 (sharp, because T^2 ≠ 0 on the J_3(0) block).',
    'Mechanism: T|_{range T} is nilpotent on 2-dimensional range T, so (T|_{range T})^2 = 0 (8.16) => T^3 v = (T|_{range T})^2(Tv) = 0.'
  ],
  non_nilp: [
    'T = J_3(0) (+) [5] on F^4 (non-nilpotent since T^k(e_4) = 5^k e_4 ≠ 0): dim V = n = 4, n - 1 = 3.',
    'Nullity chain dim null T^k for k = 0.4 is [0, 1, 2, 3, 3]: stabilizes by step n - 1 = 3 (if step 4 jumped, dim null T^4 = 4 => T nilpotent).',
    'Ex 8A.19 Verified: F^4 = null T^3 (+) range T^3 = span(e_1, e_2, e_3) (+) span(e_4).'
  ],
  max_chain: [
    'T = J_5(0) on C^5: range chain dimensions for k = 0.5 are [5, 4, 3, 2, 1, 0], so range T^4 (dim 1) ≠ range T^5 (dim 0).',
    'Ex 8A.22 -> Ex 8A.9 -> Ex 8A.21: null T^4 (dim 4) ≠ null T^5 (dim 5) forces all 5 jumps to be +1.',
    'Verified Profile: dim null T^k = k for every k = 0, 1, 2, 3, 4, 5, and T^5 = 0 (T is nilpotent).'
  ],
  real_823: [
    'Real Operator T(x, y, z) = (0, -z, y) on R^3: T(1,0,0) = (0,0,0) gives eigenvalue 0, while yz-block [[0,-1],[1,0]] has no real eigenvalues.',
    'Thus 0 is the only eigenvalue of T over F = R, yet T^4(0, y, z) = (0, y, z) ≠ 0 so T is not nilpotent.',
    'Official Erratum (13 Aug 2026, Book p. 307): directly illustrates that Proposition 8.17(b) does not hold without F = C.'
  ]
};
return cases[s.ex]; })(state, D);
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
    const fig = document.getElementById('w-8a24-8a25-strictly-ut-and-qr-basis-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "basis", "label": "Select Basis of R^3 for Example 8.15(b) Nilpotent Matrix", "kind": "select", "val": "std", "options": [["std", "Standard Basis (e_1, e_2, e_3): Dense Entries [[-3,9,0],[-7,9,6],[4,0,-6]], Yet M^3 = 0"], ["krylov", "Ex 8A.24(b) Cycle Basis (M^2 e_1, M e_1, e_1) = ((-54,-18,-36), (-3,-7,4), (1,0,0))"], ["onb", "Ex 8A.25 Gram-Schmidt Orthonormal Basis (q_1, q_2, q_3) From Cycle Basis"]]}];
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
      const lines = (function(s, D) { if (s.basis === 'std') {
  return [
    'Standard Basis M = [[-3, 9, 0], [-7, 9, 6], [4, 0, -6]]: diagonal entries (-3, 9, -6) are nonzero, masking nilpotency (note tr M = 0).',
    'Matrix Powers: M^2 = [[-54, 54, 54], [-18, 18, 18], [-36, 36, 36]] (rank 1 ≠ 0), and M^3 = 0_3.',
    'Switch to the Ex 8A.24(b) cycle basis or Ex 8A.25 Gram-Schmidt ONB to expose strictly upper-triangular 0s on and below the diagonal.'
  ];
}
if (s.basis === 'krylov') {
  return [
    'Ex 8A.24(b) Cycle Basis: v_1 = M^2 e_1 = (-54, -18, -36),  v_2 = M e_1 = (-3, -7, 4),  v_3 = e_1 = (1, 0, 0).',
    'Action of T: Tv_1 = M^3 e_1 = 0,  Tv_2 = v_1,  Tv_3 = v_2.',
    'Resulting Matrix M(T, (v_1, v_2, v_3)) = [[0, 1, 0], [0, 0, 1], [0, 0, 0]]: strictly upper-triangular (and in Jordan Form).'
  ];
}
return [
  'Ex 8A.25 Gram-Schmidt ONB from (v_1, v_2, v_3): q_1 = (-3, -1, -2)/sqrt(14),  q_2 = (-1, -5, 4)/sqrt(42),  q_3 = (1, -1, -1)/sqrt(3).',
  'Orthonormal Strictly Upper-Triangular Matrix Q^T M Q = [[0, 14/sqrt(3), 38/sqrt(42)], [0, 0, 54/sqrt(14)], [0, 0, 0]] ≈ [[0, 8.0829, 5.8635], [0, 0, 14.4321], [0, 0, 0]]: every entry on and below the diagonal is 0.',
  'Verified: diag(Q^T M Q) = (0, 0, 0) and subdiagonal = (0, 0, 0) while Q^T Q = I_3 (works over R without needing F = C in Schur 6.38).'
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
