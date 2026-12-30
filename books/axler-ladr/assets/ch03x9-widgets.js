/* Axler, Linear Algebra Done Right 4e, ch03x9 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X9 || {};
  const tb = document.getElementById('ch03x9-summary-tbody');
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
    const fig = document.getElementById('w-3d13-3d14-shift-vs-findim');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "x1", "label": "Sequence Entry x_1", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 4}, {"key": "x2", "label": "Sequence Entry x_2", "kind": "range", "min": -5, "max": 5, "step": 1, "val": -2}, {"key": "x3", "label": "Sequence Entry x_3", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 7}];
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
      const lines = (function(s, D) { const x1 = s.x1, x2 = s.x2, x3 = s.x3;
return [
  'Input x = (' + x1 + ', ' + x2 + ', ' + x3 + ', ..) in F^inf | Step 1 Right Shift U(x) = (0, ' + x1 + ', ' + x2 + ', ' + x3 + ', ..).',
  'Step 2 Slot-1 Killer T(U(x)) = (0, ' + x1 + ', ' + x2 + ', ' + x3 + ', ..) | Step 3 Left Shift S(T(U(x))) = (' + x1 + ', ' + x2 + ', ' + x3 + ', ..) === x (STU === I).',
  'Yet T directly on x gives T(' + x1 + ', ' + x2 + ', ' + x3 + ', ..) = (0, ' + x2 + ', ' + x3 + ', ..): kills e_1=(1,0,0,..) -> T not injective, not surjective, not invertible.'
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
    const fig = document.getElementById('w-3d17-left-mult-superoperator');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Space Dimension n = dim V (so dim L(V) = n^2)", "kind": "range", "min": 1, "max": 7, "step": 1, "val": 4}, {"key": "ns", "label": "Nullity of S: k = dim null S (capped at n)", "kind": "range", "min": 0, "max": 7, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const n = s.n, k = Math.min(s.ns, n), r = n - k;
const null_a = n * k, rk_a = n * r;
return [
  'Operator S in L(V) with dim V = ' + n + ', dim null S = ' + k + ', dim range S = ' + r + ' | Super-space L(V) has dim L(V) = ' + (n * n) + '.',
  '3D.17(a): null A = {T in L(V) : ST = 0} = {T : range T <= null S} ~= L(V, null S) -> dim null A = ' + n + ' * ' + k + ' = ' + null_a + '.',
  '3D.17(b): dim range A = dim L(V) - dim null A = ' + (n * n) + ' - ' + null_a + ' = ' + n + ' * ' + r + ' = ' + rk_a + ' === (dim V)(dim range S).'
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
    const fig = document.getElementById('w-3d20-3d21-ode-and-square-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "k", "label": "Test Monomial Power k in p(x) = x^k (for 3D.20)", "kind": "range", "min": 0, "max": 6, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const k = s.k;
if (k === 0) {
  return [
    'Monomial p(x) = 1 (k = 0): p\'(x) = 0, p\'\'(x) = 0, p(3) = 1 -> (Tp)(x) = 1 ≠ 0.',
    'Confirms constant polynomials cannot lie in null T unless c = 0.',
    'Together with k >= 1 lead coefficient k(k+1) > 0, null T = {0} on P_m(R) -> surjective by Theorem 3.65.'
  ];
}
const lead = k * (k - 1) + 2 * k;
const sub = k * (k - 1);
const c0 = Math.pow(3, k);
return [
  'Monomial p(x) = x^' + k + ' (k = ' + k + ' >= 1): (x^2+x)p\'\' = ' + sub + '*x^' + k + ' + ' + sub + '*x^' + (k - 1) + ', 2xp\' = ' + (2*k) + '*x^' + k + ', p(3) = ' + c0 + '.',
  'Total Image (Tp)(x) = ' + lead + '*x^' + k + (sub > 0 ? ' + ' + sub + '*x^' + (k - 1) : '') + ' + ' + c0 + ' (stays inside P_m(R) whenever m >= ' + k + ').',
  'Leading degree-' + k + ' coefficient is k(k-1) + 2k = k(k+1) = ' + lead + ' > 0 -> impossible for Tp = 0 when deg p = ' + k + '.'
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
