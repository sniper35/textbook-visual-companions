/* Axler, Linear Algebra Done Right 4e, ch03x4 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X4 || {};
  const tb = document.getElementById('ch03x4-summary-tbody');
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
    const fig = document.getElementById('w-3b16-3b18-map-existence-oracle');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "dv", "label": "Domain dim V", "kind": "range", "min": 1, "max": 8, "step": 1, "val": 5}, {"key": "dw", "label": "Codomain dim W", "kind": "range", "min": 1, "max": 8, "step": 1, "val": 2}, {"key": "du", "label": "Target Kernel dim U (Clamped <= dim V)", "kind": "range", "min": 0, "max": 8, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const n = s.dv, m = s.dw, r = Math.min(s.du, n);
const inj_ok = (n <= m), surj_ok = (n >= m), ker_ok = (r >= n - m);
return [
  'Dimensions: dim V = ' + n + ', dim W = ' + m + ', prescribed dim U = ' + r + ' (required rank n - r = ' + (n - r) + ').',
  '3B.16 Injective T in L(V, W) exists? ' + (inj_ok ? 'Yes (dim V <= dim W).' : 'No (dim V > dim W forces dim null T >= ' + (n - m) + ').') + ' | 3B.17 Surjective exists? ' + (surj_ok ? 'Yes (dim V >= dim W).' : 'No (dim V < dim W).'),
  '3B.18 Map with null T = U exists? ' + (ker_ok ? 'Yes (dim U = ' + r + ' >= dim V - dim W = ' + (n - m) + ((n - r === m) ? ', and every such T is automatically surjective as in 3B.12-13).' : ').') : 'No: would force dim range T = ' + (n - r) + ' > dim W = ' + m + ' (impossible, as in 3B.14 at 5, 2, 2).')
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
    const fig = document.getElementById('w-3b19-3b20-one-sided-inverse-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "dir", "label": "Select One-Sided Inverse Scenario", "kind": "select", "val": "left319", "options": [["left319", "3B.19 Left Inverse: Injective T : R^2 -> R^3, T(x, y) = (x, y, x + y)"], ["right320", "3B.20 Right Inverse: Surjective T : R^3 -> R^2, T(x, y, z) = (x + z, y)"]]}, {"key": "param", "label": "Free Parameter alpha in Non-Unique One-Sided Inverse S_alpha", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const a = s.param;
if (s.dir === 'left319') {
  return [
    'Injective T(x, y) = (x, y, x + y): range T has basis Te_1=(1,0,1), Te_2=(0,1,1); extend by e_3=(0,0,1) to R^3.',
    'Family of Left Inverses S_a : R^3 -> R^2 (sending Te_1->e_1, Te_2->e_2, e_3->(a, 0)): S_a(y_1, y_2, y_3) = (y_1 + ' + a + '*(y_3 - y_1 - y_2), y_2).',
    'Check ST = I_{R^2}: S_a(T(x, y)) = S_a(x, y, x + y) = (x + ' + a + '*0, y) = (x, y) identically (note TS_a ≠ I_{R^3}).'
  ];
}
return [
  'Surjective T(x, y, z) = (x + z, y): lift basis e_1, e_2 of R^2 to preimages v_1 = (1 - ' + a + ', 0, ' + a + '), v_2 = (0, 1, 0) in R^3.',
  'Family of Right Inverses S_a : R^2 -> R^3: S_a(w_1, w_2) = ((1 - ' + a + ')*w_1, w_2, ' + a + '*w_1).',
  'Check TS = I_{R^2}: T(S_a(w_1, w_2)) = ((1 - ' + a + ')*w_1 + ' + a + '*w_1, w_2) = (w_1, w_2) identically (note S_a T ≠ I_{R^3}).'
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
    const fig = document.getElementById('w-3b21-3b22-preimage-nullity-calc');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "overlap", "label": "Alignment Between range T and null S Inside V = F^4", "kind": "select", "val": "partial", "options": [["disjoint", "Zero Overlap (null S cap range T = {0}) -> dim null(ST) = dim null T"], ["partial", "Partial Overlap (dim(null S cap range T) = 1) -> Strict Inequality"], ["contained", "Full Containment (null S <= range T) -> Sharp Equality dim null S + dim null T"]]}];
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
  disjoint: [
    'Example in F^4 (dim null T = 2, dim range T = 2, dim null S = 2): range T = span(e_1, e_2), null S = span(e_3, e_4).',
    '3B.21 Exact Formula: dim null(ST) = dim null T + dim(null S cap range T) = 2 + 0 = 2.',
    '3B.22 Bound Check: 2 <= 2 + 2 = 4 (strict inequality because S is injective on range T).'
  ],
  partial: [
    'Example in F^4: dim null T = 1 (dim range T = 3 = span(e_1,e_2,e_3)), null S = span(e_3, e_4) (dim null S = 2).',
    'Overlap: (null S) cap (range T) = span(e_3) has dimension 1 -> 3B.21 gives dim null(ST) = 1 + 1 = 2.',
    '3B.22 Bound Check: dim null(ST) = 2 < 2 + 1 = 3 = dim null S + dim null T.'
  ],
  contained: [
    'Example in F^4: dim null T = 1 (range T = span(e_1,e_2,e_3)), null S = span(e_1, e_2) <= range T (dim null S = 2).',
    'Overlap: (null S) cap (range T) = null S has full dimension 2 -> 3B.21 gives dim null(ST) = 1 + 2 = 3.',
    '3B.22 Sharp Equality Attained: dim null(ST) = 3 === 2 + 1 = dim null S + dim null T.'
  ]
};
return c[s.overlap]; })(state, D);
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
