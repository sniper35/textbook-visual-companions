/* Axler, Linear Algebra Done Right 4e, ch08x3 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH08X3 || {};
  const tb = document.getElementById('ch08x3-summary-tbody');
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
    const fig = document.getElementById('w-8b2-8b7-generalized-eigenspace-power-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "cfg", "label": "Select Operator Configuration on C^6", "kind": "select", "val": "c1", "options": [["c1", "T = J_2(4) (+) J_2(4) (+) [9] (+) [9] on C^6: mult(4) = 4, min-poly exponent e = 2 < d = 4 < n = 6"], ["c2", "T = J_4(2) (+) J_1(5) (+) J_1(7) on C^6: mult(2) = 4, min-poly exponent e = 4 = d < n = 6"], ["c3", "T = diag(3, 3, 3, 3, 8, 8) on C^6: Diagonalizable -> e = 1 < d = 4 < n = 6"]]}];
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
      const lines = (function(s, D) { const data = {
  c1: { lam: 4, n: 6, d: 4, e: 2, chain: [0, 2, 4, 4, 4, 4, 4] },
  c2: { lam: 2, n: 6, d: 4, e: 4, chain: [0, 1, 2, 3, 4, 4, 4] },
  c3: { lam: 3, n: 6, d: 4, e: 1, chain: [0, 4, 4, 4, 4, 4, 4] }
};
const x = data[s.cfg];
return [
  'Eigenvalue lambda = ' + x.lam + ' on C^' + x.n + ': dim null(T - ' + x.lam + 'I)^k for k = 0.6 is [' + x.chain.join(', ') + '].',
  'Ex 8B.6 & 8B.7 Power Hierarchy: Minimal-poly exponent e = ' + x.e + ' <= Multiplicity d = ' + x.d + ' <= dim V = ' + x.n + '; G(' + x.lam + ', T) stabilizes at k = e = ' + x.e + ' and already equals null(T - ' + x.lam + 'I)^' + x.d + '.',
  'Ex 8B.2 Inverse Invariance: since ' + x.lam + ' ≠ 0 and T is invertible, G(' + x.lam + ', T) === G(1/' + x.lam + ', T^{-1}) with identical dimension ' + x.d + ' and nilpotency index ' + x.e + '.'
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
    const fig = document.getElementById('w-8b9-jordan-chevalley-d-plus-n-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "sh", "label": "Within-Block Nilpotent Coupling s in M_{1,2} (s = 0 Makes T Already Diagonalizable)", "kind": "range", "min": 0, "max": 5, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { // A = [[6, sh, 4], [0, 6, 2], [0, 0, 7]]
// G(6) = span((1,0,0), (0,1,0)), G(7) = span((2*sh + 4, 2, 1))
// On standard basis: e1 in G(6) -> De1 = 6 e1; e2 in G(6) -> De2 = 6 e2;
// v3 = (2*sh + 4) e1 + 2 e2 + e3 in G(7) => e3 = v3 - (2*sh+4)e1 - 2e2 => De3 = 7 v3 - 6(2*sh+4)e1 - 12 e2 = (2*sh+4)e1 + 2 e2 + 7 e3!
// Hence D = [[6, 0, 2*sh + 4], [0, 6, 2], [0, 0, 7]] and N = A - D = [[0, sh, -2*sh], [0, 0, 0], [0, 0, 0]].
const sh = s.sh;
const d02 = 2 * sh + 4;
const n01 = sh, n02 = -2 * sh;
// Check DN and ND: DN row 0 = [6,0,d02] * [[0,sh,-2sh],[0,0,0],[0,0,0]] = [0, 6*sh, -12*sh]
// ND row 0 = [0,sh,-2sh] * [[6,0,d02],[0,6,2],[0,0,7]] = [0, 6*sh, 2*sh - 14*sh] = [0, 6*sh, -12*sh]. Exact match.
return [
  'Input Matrix M(T) = [[6, ' + sh + ', 4], [0, 6, 2], [0, 0, 7]]: G(6, T) = span(e_1, e_2),  G(7, T) = span((' + d02 + ', 2, 1)).',
  'Ex 8B.9 Diagonalizable Part M(D) = [[6, 0, ' + d02 + '], [0, 6, 2], [0, 0, 7]]  |  Nilpotent Part M(N) = [[0, ' + n01 + ', ' + n02 + '], [0, 0, 0], [0, 0, 0]] (N^2 = 0).',
  'Commutativity Check: M(D)M(N) = [[0, ' + (6*sh) + ', ' + (-12*sh) + '], [0,0,0], [0,0,0]] === M(N)M(D) (notice simply taking diag(M) would fail to commute when M_{1,3}, M_{2,3} ≠ 0).'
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
    const fig = document.getElementById('w-8b10-schur-inequality-departure-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "alpha", "label": "Off-Diagonal Non-Normality Parameter alpha in M(T) = [[3, alpha], [0, -2i]] on C^2", "kind": "range", "min": 0, "max": 6, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const a = s.alpha;
const eigSq = 9 + 4; // |3|^2 + |-2i|^2 = 13
const frobSq = 9 + (a * a + 4); // ||Te_1||^2 = 9, ||Te_2||^2 = alpha^2 + 4
const gap = frobSq - eigSq;
return [
  'Eigenvalues of M(T) = [[3, ' + a + '], [0, -2i]] on C^2: lambda_1 = 3, lambda_2 = -2i  =>  |lambda_1|^2 + |lambda_2|^2 = 9 + 4 = ' + eigSq + '.',
  'Frobenius / Column-Norm Sum ||Te_1||^2 + ||Te_2||^2 = 9 + (' + (a*a) + ' + 4) = ' + frobSq + ' (invariant across all ONBs of C^2 by Ex 7A.5).',
  'Ex 8B.10 Schur Gap: sum ||Te_k||^2 - sum |lambda_k|^2 = ' + gap + ' = |alpha|^2 >= 0 (equality 0 holds iff alpha = 0, i.e., iff T is normal).'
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
