/* Axler, Linear Algebra Done Right 4e, ch07x3 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X3 || {};
  const tb = document.getElementById('ch07x3-summary-tbody');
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
    const fig = document.getElementById('w-7a26-rank1-normality-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ang", "label": "Angle of x = (cos theta, sin theta) Relative to u = (1, 0) (deg)", "kind": "range", "min": 0, "max": 180, "step": 30, "val": 60}];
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
      const lines = (function(s, D) { const rad = s.ang * Math.PI / 180;
const u = [1, 0], x = [Math.cos(rad), Math.sin(rad)];
// M(T) = x u^T = [[x0, 0], [x1, 0]], M(T^*) = u x^T = [[x0, x1], [0, 0]]
// TT^* = [[x0^2, x0*x1], [x0*x1, x1^2]], T^*T = [[x0^2+x1^2, 0], [0, 0]] = [[1, 0], [0, 0]]
const dep = Math.abs(x[1]) < 1e-12;
return [
  'u = (1, 0),  x = (' + x[0].toFixed(3) + ', ' + x[1].toFixed(3) + ') at theta = ' + s.ang + ' deg | M(T) = [[' + x[0].toFixed(3) + ', 0], [' + x[1].toFixed(3) + ', 0]], M(T^*) = [[' + x[0].toFixed(3) + ', ' + x[1].toFixed(3) + '], [0, 0]].',
  'Compare M(T T^*) = [[' + (x[0]*x[0]).toFixed(3) + ', ' + (x[0]*x[1]).toFixed(3) + '], [' + (x[0]*x[1]).toFixed(3) + ', ' + (x[1]*x[1]).toFixed(3) + ']]  vs  M(T^* T) = [[1.000, 0.000], [0.000, 0.000]].',
  'Ex 7A.26 Verdict: ' + (dep ? 'theta in {0, 180} => u, x linearly dependent => T = T^* (self-adjoint & normal).' : 'u, x linearly independent => null T = span(e_2) ≠ null T^* = span((' + (-x[1]).toFixed(2) + ', ' + x[0].toFixed(2) + ')) => neither self-adjoint nor normal.')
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
    const fig = document.getElementById('w-7a29-single-onb-counterexample-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "deg", "label": "Unit Vector Angle deg in v = (cos deg, sin deg) (0 = e_1, 90 = e_2, 45 = (e_1+e_2)/sqrt(2))", "kind": "range", "min": 0, "max": 180, "step": 15, "val": 45}];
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
// Tv = (c + sn, -c), T^* v = (c - sn, c)
const nT = Math.hypot(c + sn, -c);
const nTs = Math.hypot(c - sn, c);
const eq = Math.abs(nT - nTs) < 1e-12;
return [
  'M(T) = [[1, 1], [-1, 0]],  M(T^*) = [[1, -1], [1, 0]] | Unit vector v = (' + c.toFixed(3) + ', ' + sn.toFixed(3) + ') at ' + s.deg + ' deg.',
  'Norms: ||Tv|| = sqrt(2 cos^2 + sin^2 + 2 cos sin) = ' + nT.toFixed(5) + '  vs  ||T^* v|| = sqrt(2 cos^2 + sin^2 - 2 cos sin) = ' + nTs.toFixed(5) + '.',
  eq ? 'At deg in {0, 90, 180} (cos*sin = 0, i.e. standard ONB directions +-e_1, +-e_2), ||Tv|| === ||T^* v||.' : 'Off the standard axes (cos*sin ≠ 0), ||Tv|| ≠ ||T^* v||, refuting the claim in Ex 7A.29.'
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
    const fig = document.getElementById('w-7a31-fourier-derivative-adjoint-verifier');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "k", "label": "Harmonic Frequency k in Basis Pair (cos kx, sin kx) on [-pi, pi]", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const k = s.k, pi = Math.PI;
// On 2D subspace span(cos kx / sqrt(pi), sin kx / sqrt(pi)) (ONB.), D(cos kx) = -k sin kx, D(sin kx) = k cos kx
// So M(D) = [[0, k], [-k, 0]] (skew, normal, not self-adjoint.) and M(D^2) = [[-k^2, 0], [0, -k^2]] (self-adjoint.)
const ip_Dcos_sin = -k * pi; // int_{-pi}^pi (-k sin kx)(sin kx) = -k pi
const ip_cos_Dsin = k * pi;  // int_{-pi}^pi (cos kx)(k cos kx) = k pi
const ip_Tcos_cos = -k * k * pi;
return [
  'Mode k = ' + k + ' ONB block e_c = cos(' + k + 'x)/sqrt(pi),  e_s = sin(' + k + 'x)/sqrt(pi): M(D) = [[0, ' + k + '], [' + (-k) + ', 0]],  M(T) = M(D^2) = diag(' + (-k*k) + ', ' + (-k*k) + ').',
  'Ex 7A.31(a) Check: <D(cos ' + k + 'x), sin ' + k + 'x> = ' + ip_Dcos_sin.toFixed(4) + ' === -<cos ' + k + 'x, D(sin ' + k + 'x)> = ' + (-ip_cos_Dsin).toFixed(4) + ' (D^* = -D, normal, not self-adjoint).',
  'Ex 7A.31(b) & 7C.25 Preview: <T(cos ' + k + 'x), cos ' + k + 'x> = ' + ip_Tcos_cos.toFixed(4) + ' (T^* = T self-adjoint, and -T has eigenvalue +k^2 = ' + (k*k) + ' > 0, so -T is positive).'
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
