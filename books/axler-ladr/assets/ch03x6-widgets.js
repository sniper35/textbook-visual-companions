/* Axler, Linear Algebra Done Right 4e, ch03x6 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X6 || {};
  const tb = document.getElementById('ch03x6-summary-tbody');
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
    const fig = document.getElementById('w-3c2-3c5-basis-sculptor-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "target_form", "label": "Select Basis-Adaptation Construction", "kind": "select", "val": "ex3c2", "options": [["ex3c4", "3C.4 Differentiation D : P_3(R) -> P_2(R) Into 3x4 [I_3 | 0]"], ["ex3c5", "3C.5 General Rank-r Canonical Form: 3C.1 Lower Bound r Nonzeros Attained"], ["ex3c2", "3C.2 Rank-1 Map T(x, y) = (2x + 4y, 3x + 6y) on R^2 Into 2x2 All-1s [[1,1],[1,1]]"]]}];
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
      const lines = (function(s, D) { const f = {
  ex3c4: [
    'Standard Bases (1,x,x^2,x^3) & (1,x,x^2) [Ex 3.33]: M(D) = [[0,1,0,0],[0,0,2,0],[0,0,0,3]] (3 nonzeros = dim range D).',
    '3C.4 Adapted Bases: V-basis (x, x^2/2, x^3/3, 1) [complement first, null D = span(1) last]; W-basis (1, x, x^2).',
    'Resulting M(D) = [[1,0,0,0],[0,1,0,0],[0,0,1,0]] (attains 3C.1 minimum of 3 nonzero entries with pure 1s).'
  ],
  ex3c5: [
    'Given any T in L(V, W) with dim V = n, dim W = m, r = dim range T: pick basis u_1, .., u_{n-r} of null T, extend by v_1, .., v_r.',
    'Set B_V = (v_1, .., v_r, u_1, .., u_{n-r}); extend independent Tv_1, .., Tv_r (3.21) to B_W = (Tv_1, .., Tv_r, w_{r+1}, .., w_m).',
    'M(T, B_V, B_W) has 1s at (1,1).(r,r) and 0 everywhere else -> proves 3C.1 bound #nonzeros >= r is sharp for all T.'
  ],
  ex3c2: [
    'Given rank-1 T(x, y) = (2x + 4y, 3x + 6y): range T = span(y) with y = (2, 3) = T(1, 0); null T = span((-2, 1)).',
    '3C.2 V-basis: v_1 = (1, 0), v_2 = v_1 + (-2, 1) = (-1, 1) -> both map to Tv_1 = Tv_2 = (2, 3) = y.',
    '3C.2 W-basis: extend y=(2,3) by x_2=(0,1); set w_1 = y - x_2 = (2, 2), w_2 = (0, 1) -> w_1 + w_2 = (2, 3), so M(T) = [[1, 1], [1, 1]].'
  ]
};
return f[s.target_form]; })(state, D);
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
    const fig = document.getElementById('w-3c6-3c7-one-sided-normalizer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "side", "label": "Which Basis Is Fixed by the Problem?", "kind": "select", "val": "row3c7", "options": [["col3c6", "3C.6: V-Basis Fixed (e_1, e_2 of R^2) -> Adapt W-Basis of R^2 for T(x,y)=(3x+5y, 4x+7y)"], ["row3c7", "3C.7: W-Basis Fixed (e_1, e_2 of R^2) -> Adapt V-Basis of R^2 for T(x,y)=(2x+6y, x+5y)"]]}];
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
      const lines = (function(s, D) { if (s.side === 'col3c6') {
  return [
    'Standard M(T) = [[3, 5], [4, 7]]. Here V-basis e_1=(1,0), e_2=(0,1) is locked.',
    '3C.6 Recipe: Inspect Te_1 = (3, 4) ≠ (0, 0). Set w_1 = Te_1 = (3, 4) and extend to W-basis with w_2 = (0, 1).',
    'Check New M(T): Te_1 = 1*w_1 + 0*w_2 -> Col 1 is [1, 0]^t; Te_2 = (5,7) = (5/3)*w_1 + (1/3)*w_2 -> M(T) = [[1, 5/3], [0, 1/3]].'
  ];
}
return [
  'Standard M(T) = [[2, 6], [1, 5]]. Here W-basis e_1=(1,0), e_2=(0,1) is locked.',
  '3C.7 Recipe: Row-1 functional is phi(x, y) = 2x + 6y ≠ 0. Pick v_1 = (1/2, 0) [phi(v_1) = 1] and null-phi basis v_2 = (-3, 1) [phi(v_2) = 0].',
  'Check New M(T): Tv_1 = (1, 1/2) and Tv_2 = (0, 2) -> M(T) = [[1, 0], [1/2, 2]] (Row 1 cleared to [1, 0]).'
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
    const fig = document.getElementById('w-3c8-3c9-row-combination-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a1", "label": "Row Weight a_1 = A_{j,1}", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 3}, {"key": "a2", "label": "Row Weight a_2 = A_{j,2}", "kind": "range", "min": -4, "max": 4, "step": 1, "val": -2}];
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
      const lines = (function(s, D) { const a1 = s.a1, a2 = s.a2;
const b1 = [6, 5, 4, 3], b2 = [2, 1, 0, -1];
const out = b1.map((v, idx) => a1 * v + a2 * b2[idx]);
return [
  'Fixed 2x4 Matrix B (from Ex 3.42): Row B_{1,.} = [6, 5, 4, 3], Row B_{2,.} = [2, 1, 0, -1].',
  '1x2 Row Vector a = A_{j,.} = [' + a1 + ', ' + a2 + '].',
  '3C.8 & 3C.9 Identity: a * B = (' + a1 + ')*B_{1,.} + (' + a2 + ')*B_{2,.} = [' + out.join(', ') + '] (matches Definition 3.41 entry-by-entry).'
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
