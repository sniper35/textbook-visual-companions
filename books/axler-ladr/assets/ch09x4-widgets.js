/* Axler, Linear Algebra Done Right 4e, ch09x4 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH09X4 || {};
  const tb = document.getElementById('ch09x4-summary-tbody');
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
    const fig = document.getElementById('w-9c16-jacobi-trace-derivative-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "logh", "label": "Step Size Exponent k in h = 10^{-k} for Secant Slope (g(h) - 1) / h", "kind": "range", "min": 1, "max": 6, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { // Sample 3x3 T with eigs 2, -3, 5 => tr T = 4, c_2 = 2(-3)+2(5)+(-3)(5) = -6+10-15 = -11, det T = -30
// g(x) = det(I + xT) = (1 + 2x)(1 - 3x)(1 + 5x) = 1 + 4x - 11x^2 - 30x^3
const h = Math.pow(10, -s.logh);
const gh = (1 + 2*h) * (1 - 3*h) * (1 + 5*h);
const slope = (gh - 1) / h;
const err = Math.abs(slope - 4);
return [
  'Sample 3D Operator T (eigenvalues 2, -3, 5): tr T = 4,  sum_{j<k} lam_j lam_k = -11 (Ex 9C.13a),  det T = -30.',
  'Ex 9C.16 Identity via 9.65: g(x) = det(I + xT) = (-x)^3 q(-1/x) = 1 + 4x - 11x^2 - 30x^3  =>  exact derivative g\'(0) = 4 = tr T.',
  'Finite-Difference Check at h = 10^{-' + s.logh + '}: (det(I + hT) - 1) / h = ' + slope.toFixed(8) + '  (|error| = ' + err.toExponential(2) + ' ~ |-11 h|).' 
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
    const fig = document.getElementById('w-9c17-9c19-ellipsoid-and-positive-diag-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "deg", "label": "Ex 9C.19 ONB Rotation Angle theta (deg) Relative to Eigenbasis of Positive T = diag(5, 1) on R^2", "kind": "range", "min": 0, "max": 90, "step": 15, "val": 30}, {"key": "c_ax", "label": "Ex 9C.17 Semi-Axis c of Ellipsoid x^2/2^2 + y^2/3^2 + z^2/c^2 < 1 in R^3", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const r = s.deg * Math.PI / 180;
const c = Math.cos(r), sn = Math.sin(r);
// e1 = (c, sn), e2 = (-sn, c), T = diag(5, 1)
const d1 = 5 * c * c + 1 * sn * sn;
const d2 = 5 * sn * sn + 1 * c * c;
const prodD = d1 * d2;
const vol = (4 / 3) * Math.PI * 2 * 3 * s.c_ax;
return [
  'Ex 9C.19 Positive T = diag(5, 1) (det T = 5.0000): at ONB angle ' + s.deg + ' deg, <Te_1,e_1> = ' + d1.toFixed(3) + ', <Te_2,e_2> = ' + d2.toFixed(3) + '.',
  'Bound Check: det T = 5.0000 <= <Te_1,e_1><Te_2,e_2> = ' + prodD.toFixed(4) + ' (' + (s.deg === 0 || s.deg === 90 ? 'Equality: e_1, e_2 are eigenvectors of T (9C.19b).' : 'Strict inequality: rotated e_k are not eigenvectors).'),
  'Ex 9C.17 3D Ellipsoid (a=2, b=3, c=' + s.c_ax + '): T(u,v,w)=(2u,3v,' + s.c_ax + 'w) maps unit ball (vol 4pi/3) to volume (4/3)*pi*' + (2*3*s.c_ax) + ' = ' + vol.toFixed(4) + '.'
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
    const fig = document.getElementById('w-9c20-hadamard-nn2-vs-factorial-comparator');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Matrix Size n (With |A_{j,k}| <= 1; Power-of-2 Sizes n = 2, 4, 8, 16, 32, 64 Achieve Hadamard Bound Sharply)", "kind": "range", "min": 4, "max": 100, "step": 4, "val": 100}];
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
      const lines = (function(s, D) { const n = s.n;
const logHad = 0.5 * n * Math.log10(n);
let logFact = 0;
for (let k = 2; k <= n; k++) logFact += Math.log10(k);
const gap = logFact - logHad;
const isPow2 = ((n & (n - 1)) === 0);
return [
  'Size n = ' + n + ' (|A_{j,k}| <= 1): Naive 9.46 Bound n! = 10^(' + logFact.toFixed(2) + ')  vs  Ex 9C.20 Hadamard Bound n^{n/2} = 10^(' + logHad.toFixed(2) + ').',
  'Improvement Factor: Hadamard bound is smaller by 10^(' + gap.toFixed(2) + ') (' + (n === 100 ? 'matches Book p. 369: 10^{100} vs ~10^{158}, 58 orders of magnitude tighter' : gap.toFixed(1) + ' orders of magnitude tighter') + ').',
  isPow2 ? 'n = ' + n + ' is a power of 2: Sylvester-Walsh matrix H_' + n + ' achieves |det H_' + n + '| = ' + n + '^{' + (n/2) + '} with exact equality.' : 'Nearest power-of-2 Walsh-Hadamard constructions achieve the n^{n/2} scaling exponent sharply.'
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
