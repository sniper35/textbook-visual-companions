/* Axler, Linear Algebra Done Right 4e, ch07x9 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X9 || {};
  const tb = document.getElementById('ch07x9-summary-tbody');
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
    const fig = document.getElementById('w-7d12-7d14-involution-trap-and-unitary-range-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c", "label": "Scale c > 0 in Involution S(x, y) = (c y, x / c) (Ex 7D.12 Uses c = 2; Unitary Only at c = 1)", "kind": "range", "min": 0.5, "max": 3.0, "step": 0.5, "val": 2.0}, {"key": "b", "label": "Target Inner Product b in [-1, 1] for Ex 7D.14 (<Sv, v> = b With ||v|| = 1)", "kind": "range", "min": -1.0, "max": 1.0, "step": 0.25, "val": 0.5}];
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
      const lines = (function(s, D) { const c = s.c, b = s.b;
const r = Math.sqrt(Math.max(1 - b * b, 0));
const isU = Math.abs(c - 1.0) < 1e-12;
return [
  'Ex 7D.12 Operator S(x, y) = (' + c.toFixed(1) + ' y, x / ' + c.toFixed(1) + '): S^2(x, y) = (x, y) => S^{-1} === S => ||S^{-1} v|| === ||Sv|| for every v in F^2.',
  'Unit Test at e_2 = (0, 1): ||Se_2|| = ' + c.toFixed(2) + ' (' + (isU ? 'c = 1 => S is unitary' : 'c ≠ 1 => S is not unitary, refuting Ex 7D.12') + ').',
  'Ex 7D.14 Unitary Block Achieving <Se_1, e_1> = ' + b.toFixed(2) + ' (|b| <= 1): M(S) = [[' + b.toFixed(2) + ', ' + (-r).toFixed(3) + '], [' + r.toFixed(3) + ', ' + b.toFixed(2) + ']] (cols unit & orth).' 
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
    const fig = document.getElementById('w-7d15-7d16-cayley-circle-line-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "lam", "label": "Real Eigenvalue lam of Self-Adjoint T in U = (T + iI)(T - iI)^{-1}", "kind": "range", "min": -5.0, "max": 5.0, "step": 0.5, "val": 1.0}];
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
      const lines = (function(s, D) { const l = s.lam;
// u = (l + i) / (l - i) = ((l^2 - 1) + 2 l i) / (l^2 + 1)
const denom = l * l + 1;
const re = (l * l - 1) / denom, im = (2 * l) / denom;
const mod = Math.hypot(re, im);
// Inverse Cayley: i (u + 1) / (u - 1) recovers l!
return [
  'Self-Adjoint Eigenvalue lam = ' + l.toFixed(2) + ' in R  <->  Unitary Cayley Eigenvalue mu = (lam + i)/(lam - i) = ' + re.toFixed(4) + ' + (' + im.toFixed(4) + ')i.',
  'Ex 7D.16 Verification: |mu| = ' + mod.toFixed(6) + ' === 1 (lies on unit circle), and Re(mu) = (lam^2 - 1)/(lam^2 + 1) < 1 (never hits mu = 1).',
  'Ex 7D.15 Inverse Cayley Check: i * (mu + 1) / (mu - 1) recovers real eigenvalue ' + l.toFixed(4) + ' (skew K = (U+I)(U-I)^{-1} has purely imaginary eig ' + (-l).toFixed(2) + 'i).' 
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
    const fig = document.getElementById('w-7d19-discrete-fourier-transform-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "z1", "label": "Signal Sample z_1 in z = (4, z_1, 0, -2)", "kind": "range", "min": -4, "max": 6, "step": 2, "val": 2}];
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
      const lines = (function(s, D) { // 4-point unitary DFT: F_{j,m} = (1/2) (-i)^{jm}
// z = [4, z1, 0, -2]
const z = [4, s.z1, 0, -2];
// F z: j=0: (4+z1-2)/2; j=1: (4 + 2i - i*z1)/2 = 2 + i*(1 - z1/2); j=2: (4 - z1 + 2)/2; j=3: 2 - i*(1 - z1/2)
const f0 = (z[0] + z[1] + z[2] + z[3]) / 2;
const f1_re = (z[0] - z[2]) / 2, f1_im = (-z[1] + z[3]) / 2;
const f2 = (z[0] - z[1] + z[2] - z[3]) / 2;
const nz2 = z.reduce((a,x)=>a+x*x, 0);
const nfz2 = f0*f0 + 2*(f1_re*f1_re + f1_im*f1_im) + f2*f2;
return [
  'Input z = (' + z.join(', ') + ') with ||z||^2 = ' + nz2.toFixed(2) + '  |  4-Point Unitary DFT F(z) = (' + f0.toFixed(1) + ', ' + f1_re.toFixed(1) + (f1_im>=0?'+':'') + f1_im.toFixed(1) + 'i, ' + f2.toFixed(1) + ', ' + f1_re.toFixed(1) + (-f1_im>=0?'+':'') + (-f1_im).toFixed(1) + 'i).',
  'Ex 7D.19(a) Parseval / Unitarity Check: ||F(z)||^2 = ' + nfz2.toFixed(2) + ' === ||z||^2 = ' + nz2.toFixed(2) + '.',
  'Ex 7D.19(b)-(c) Orbit: F^2(z) = (' + [z[0], z[3], z[2], z[1]].join(', ') + ') = R(z),  F^3(z) = F(R(z)) = F^{-1}(z),  and  F^4(z) = R^2(z) = (' + z.join(', ') + ') === z.'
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
