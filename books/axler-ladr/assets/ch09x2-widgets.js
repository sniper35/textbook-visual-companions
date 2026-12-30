/* Axler, Linear Algebra Done Right 4e, ch09x2 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH09X2 || {};
  const tb = document.getElementById('ch09x2-summary-tbody');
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
    const fig = document.getElementById('w-9b3-adjacent-swap-bubble-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "j", "label": "Left Equal Slot j in 6-Slot Form alpha(v_1, .., v_6) (1 <= j <= 4)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 1}, {"key": "k", "label": "Right Equal Slot k (Clamped to max(j + 1, k) <= 6)", "kind": "range", "min": 2, "max": 6, "step": 1, "val": 5}];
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
      const lines = (function(s, D) { const j = s.j, k = Math.max(s.j + 1, s.k);
const slots = ['v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6'];
slots[j - 1] = 'u';
slots[k - 1] = 'u';
const swaps = [];
const cur = slots.slice();
for (let pos = j - 1; pos < k - 2; pos++) {
  swaps.push('swap(' + (pos + 1) + ',' + (pos + 2) + ')');
  const t = cur[pos]; cur[pos] = cur[pos + 1]; cur[pos + 1] = t;
}
const d = k - 1 - j;
const sgn = (d % 2 === 0 ? '+1' : '-1');
return [
  'Initial 6-Tuple With v_' + j + ' = v_' + k + ' = u:  (' + slots.join(', ') + ')  (distance k - j = ' + (k - j) + ').',
  'Ex 9B.3 Adjacent Swap Chain (' + d + ' swaps): ' + (d === 0 ? 'already adjacent (0 swaps)' : swaps.join(' -> ')) + '  =>  (' + cur.join(', ') + ').',
  'Result: alpha(initial) = (' + sgn + ') * alpha(' + cur.join(', ') + ') = (' + sgn + ') * 0 = 0 (since adjacent slots ' + (k - 1) + ' and ' + k + ' both equal u).' 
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
    const fig = document.getElementById('w-9b5-9b6-antisymmetrizer-vs-symmetrizer-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "dup", "label": "Select Input Triple (v_1, v_2, v_3) in (R^3)^3", "kind": "select", "val": "indep", "options": [["indep", "Distinct Vectors v_1 = (2, 1, 0), v_2 = (1, 3, 1), v_3 = (0, 2, 4)"], ["equal13", "Repeated Vectors v_1 = v_3 = (2, 1, 3), v_2 = (1, 4, 2) (Tests Ex 9B.5 Pair Cancellation)"], ["perm231", "Permuted Order (v_2, v_3, v_1) of First Case (Tests Ex 9B.6 Invariance vs 9.35 Sign)"]]}];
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
  indep: [[2,1,0], [1,3,1], [0,2,4]],
  equal13: [[2,1,3], [1,4,2], [2,1,3]],
  perm231: [[1,3,1], [0,2,4], [2,1,0]]
};
const V = cases[s.dup];
const perms = [[[0,1,2], 1], [[1,0,2], -1], [[2,1,0], -1], [[0,2,1], -1], [[2,0,1], 1], [[1,2,0], 1]];
let anti = 0, sym = 0;
perms.forEach(([p, sg]) => {
  const val = V[p[0]][0] * V[p[1]][1] * V[p[2]][2];
  anti += sg * val;
  sym += val;
});
return [
  'Monomial Seed beta(u, w, z) = u_1 w_2 z_3 on v_1=(' + V[0].join(',') + '), v_2=(' + V[1].join(',') + '), v_3=(' + V[2].join(',') + ').',
  'Ex 9B.5 Antisymmetrizer alpha_alt = sum_{perm 3} sign(j) beta(v_{j_1}, v_{j_2}, v_{j_3}) = ' + anti + (s.dup === 'equal13' ? ' === 0 (3 opposite-sign pairs cancel identically).' : ' (reproduces Ex 9B.2 alternating 3-form).'),
  'Ex 9B.6 Symmetrizer alpha_sym = sum_{perm 3} beta(v_{j_1}, v_{j_2}, v_{j_3}) = ' + sym + (s.dup === 'perm231' ? ' === 30 (unchanged from (v_1, v_2, v_3) under (2,3,1) permutation).' : ' (permanent of [v_1 v_2 v_3], invariant under all 6 permutations).')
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
    const fig = document.getElementById('w-9b4-9b7-non-subspace-and-subtop-trap-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "z2", "label": "Ex 9B.7 z-Component t in v_2 = (0, s, t) Alongside v_1 = (1, 0, 0) on R^3 (s = 0 Makes alpha(v_1, v_2) = 0)", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 3}, {"key": "y2", "label": "Ex 9B.7 y-Component s in v_2 = (0, s, t)", "kind": "range", "min": 0, "max": 3, "step": 1, "val": 0}];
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
      const lines = (function(s, D) { // alpha(x, y) = x1 y2 - x2 y1 on R^3; v1 = (1, 0, 0), v2 = (0, s.y2, s.z2)
const val = 1 * s.y2 - 0 * 0;
return [
  'Ex 9B.7 on R^3 (dim V = 3 > m = 2): nonzero alpha(x, y) = x_1 y_2 - x_2 y_1 (note alpha(e_1, e_2) = 1 ≠ 0).',
  'Vectors v_1 = (1, 0, 0) and v_2 = (0, ' + s.y2 + ', ' + s.z2 + ') are linearly independent for every t = ' + s.z2 + ' ≠ 0, yet alpha(v_1, v_2) = ' + val + (val === 0 ? ' === 0 (Theorem 9.39 converse fails for m < dim V).' : ' ≠ 0.'),
  'Ex 9B.4 Reminder on V^4: U = (e_1, 0, e_3, e_4) and W = (0, e_2, 0, 0) both give det = 0, while U + W = (e_1, e_2, e_3, e_4) gives det = 1 ≠ 0.'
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
