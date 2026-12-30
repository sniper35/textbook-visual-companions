/* Axler, Linear Algebra Done Right 4e, ch03x13 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X13 || {};
  const tb = document.getElementById('ch03x13-summary-tbody');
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
    const fig = document.getElementById('w-3f14-3f15-dual-operator-eval');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "k", "label": "Test Monomial Power k in p(x) = x^k on (Tp)(x) = x^2 p(x) + p''(x) (3F.15)", "kind": "range", "min": 0, "max": 5, "step": 1, "val": 3}];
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
const p4 = Math.pow(4, k);
const dp4 = k === 0 ? 0 : k * Math.pow(4, k - 1);
const d3p4 = k < 3 ? 0 : k * (k - 1) * (k - 2) * Math.pow(4, k - 3);
const val_a = 8 * p4 + 16 * dp4 + d3p4;
const int_num1 = 1 / (k + 3);
const int_num2 = k < 2 ? 0 : k * (k - 1) / (k - 1);
const total_b = int_num1 + int_num2;
return [
  'Test Monomial p(x) = x^' + k + ' -> (Tp)(x) = x^' + (k + 2) + (k >= 2 ? ' + ' + (k*(k-1)) + '*x^' + (k - 2) : '') + '.',
  '3F.15(a) Dual of phi(q) = q\'(4): (T\'(phi))(x^' + k + ') = 8*p(4) + 16*p\'(4) + p\'\'\'(4) = 8*(' + p4 + ') + 16*(' + dp4 + ') + ' + d3p4 + ' = ' + val_a + '.',
  '3F.15(b) Dual of phi(q) = int_0^1 q: (T\'(phi))(x^' + k + ') = 1/' + (k + 3) + (k >= 2 ? ' + ' + k : '') + ' = ' + total_b.toFixed(6) + (k === 3 ? ' (exact 19/6 at k = 3).' : '.')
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
    const fig = document.getElementById('w-3f20-3f21-subspace-recovery-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "dimu", "label": "dim U (where U = span(e_1, .., e_k) <= R^4)", "kind": "range", "min": 0, "max": 4, "step": 1, "val": 1}, {"key": "dimw", "label": "dim W (where W = span(e_1, .., e_r) <= R^4)", "kind": "range", "min": 0, "max": 4, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const k = s.dimu, r = s.dimw;
const u_str = k === 0 ? '{0}' : 'span(e_1.' + 'e_' + k + ')';
const w_str = r === 0 ? '{0}' : 'span(e_1.' + 'e_' + r + ')';
const u0_str = k === 4 ? '{0}' : 'span(phi_' + (k + 1) + '.phi_4)';
const w0_str = r === 4 ? '{0}' : 'span(phi_' + (r + 1) + '.phi_4)';
return [
  'Primal Subspaces in R^4: U = ' + u_str + ' (dim ' + k + '),  W = ' + w_str + ' (dim ' + r + ')  ->  U <= W? ' + (k <= r ? 'Yes' : 'No') + '.',
  'Annihilators in (R^4)\': U^0 = ' + u0_str + ' (dim ' + (4 - k) + '),  W^0 = ' + w0_str + ' (dim ' + (4 - r) + ')  ->  W^0 <= U^0? ' + (k <= r ? 'Yes' : 'No') + '.',
  'Confirms 3F.20 & 3F.21: Common zero set of U^0 recovers U exactly, and W^0 <= U^0 <=> U <= W (W^0 = U^0 <=> U = W).'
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
    const fig = document.getElementById('w-3f22-annihilator-lattice-dim');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Ambient Dimension n = dim V", "kind": "range", "min": 3, "max": 8, "step": 1, "val": 5}, {"key": "du", "label": "dim U (<= n)", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 2}, {"key": "dw", "label": "dim W (<= n, assuming dim(U cap W) = 1)", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const n = s.n, du = Math.min(s.du, n), dw = Math.min(s.dw, n);
const cap_min = Math.max(0, du + dw - n);
const d_cap = Math.min(Math.max(1, cap_min), Math.min(du, dw));
const d_sum = du + dw - d_cap;
const du0 = n - du, dw0 = n - dw;
const d_u0_cap_w0 = n - d_sum;
const d_u0_plus_w0 = du0 + dw0 - d_u0_cap_w0;
return [
  'Primal Lattice in V (dim ' + n + '): dim U = ' + du + ', dim W = ' + dw + ', dim(U cap W) = ' + d_cap + ', dim(U + W) = ' + d_sum + ' (Grassmann 2.43).',
  '3F.22(a) (U + W)^0 = U^0 cap W^0: dim((U + W)^0) = ' + n + ' - ' + d_sum + ' = ' + d_u0_cap_w0 + ' === dim(U^0 cap W^0).',
  '3F.22(b) (U cap W)^0 = U^0 + W^0: dim(U^0 + W^0) = ' + du0 + ' + ' + dw0 + ' - ' + d_u0_cap_w0 + ' = ' + d_u0_plus_w0 + ' === ' + n + ' - ' + d_cap + ' = dim((U cap W)^0).'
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
