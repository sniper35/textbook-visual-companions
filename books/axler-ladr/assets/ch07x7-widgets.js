/* Axler, Linear Algebra Done Right 4e, ch07x7 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X7 || {};
  const tb = document.getElementById('ch07x7-summary-tbody');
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
    const fig = document.getElementById('w-7c15-7c19-jordan-split-and-reflection-roots');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "theta", "label": "Angle theta (deg) in Self-Adjoint Reflection R_theta = [[cos t, sin t], [sin t, -cos t]]", "kind": "range", "min": 0, "max": 180, "step": 30, "val": 60}];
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
      const lines = (function(s, D) { const r = s.theta * Math.PI / 180;
const c = Math.cos(r), sn = Math.sin(r);
// R_theta = [[c, sn], [sn, -c]] has eigs +1 (eigvec (cos(t/2), sin(t/2))) and -1 (eigvec (-sin(t/2), cos(t/2))).
const c2 = Math.cos(r / 2), s2 = Math.sin(r / 2);
// Positive part A = P_{E(1)} = [[c2^2, c2*s2], [c2*s2, s2^2]], Negative part B = P_{E(-1)} = [[s2^2, -c2*s2], [-c2*s2, c2^2]]
return [
  'Ex 7C.19 Self-Adjoint Root of I at theta = ' + s.theta + ' deg: R_theta = [[' + c.toFixed(3) + ', ' + sn.toFixed(3) + '], [' + sn.toFixed(3) + ', ' + (-c).toFixed(3) + ']] satisfies R_theta^* = R_theta and R_theta^2 === I.',
  'Ex 7C.15 Positive & Negative Parts of R_theta: A = [[' + (c2*c2).toFixed(3) + ', ' + (c2*s2).toFixed(3) + '], [' + (c2*s2).toFixed(3) + ', ' + (s2*s2).toFixed(3) + ']],  B = [[' + (s2*s2).toFixed(3) + ', ' + (-c2*s2).toFixed(3) + '], [' + (-c2*s2).toFixed(3) + ', ' + (c2*c2).toFixed(3) + ']].',
  'Check Ex 7C.15 Identities: A - B = R_theta,  A + B = I = sqrt(R_theta^* R_theta),  and  A B = B A = [[0, 0], [0, 0]].'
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
    const fig = document.getElementById('w-7c18-positive-product-commutativity-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b", "label": "Off-Diagonal b in Positive T = [[2, b], [b, 2]] (Commutes With S = diag(1, 4) Only at b = 0)", "kind": "range", "min": -2.0, "max": 2.0, "step": 0.5, "val": 1.0}];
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
      const lines = (function(s, D) { const b = s.b;
// S = [[1, 0], [0, 4]] (positive), T = [[2, b], [b, 2]] (eigs 2+b >= 0 and 2-b >= 0 for |b| <= 2, positive.)
// Product ST = [[2, b], [4b, 8]], whereas (ST)^* = TS = [[2, 4b], [b, 8]].
const comm = Math.abs(b) < 1e-12;
return [
  'Positive S = [[1, 0], [0, 4]] (eigs 1, 4)  and  Positive T = [[2, ' + b.toFixed(1) + '], [' + b.toFixed(1) + ', 2]] (eigs ' + (2+b).toFixed(1) + ', ' + (2-b).toFixed(1) + ' >= 0).',
  'Product ST = [[2, ' + b.toFixed(1) + '], [' + (4*b).toFixed(1) + ', 8]]  vs  (ST)^* = TS = [[2, ' + (4*b).toFixed(1) + '], [' + b.toFixed(1) + ', 8]].',
  comm ? 'b = 0 => ST = TS = diag(2, 8): ST is self-adjoint with nonnegative eigenvalues (positive, confirming Ex 7C.18).' : 'b ≠ 0 => ST ≠ TS: ST is not even self-adjoint, hence not a positive operator (even though its eigenvalues are real positive).' 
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
    const fig = document.getElementById('w-7c22-7c23-rayleigh-norm-and-metric-ellipsoid-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "deg", "label": "Unit Vector Angle deg in v = (cos deg, sin deg) for Positive Invertible T = [[5, 3], [3, 5]] (Eigs 8 at 45 deg, 2 at 135 deg)", "kind": "range", "min": 0, "max": 180, "step": 15, "val": 45}];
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
const v = [Math.cos(r), Math.sin(r)];
const tv = [5*v[0] + 3*v[1], 3*v[0] + 5*v[1]];
const n_tv = Math.hypot(tv[0], tv[1]);
const ip_T = tv[0]*v[0] + tv[1]*v[1];
const atMax = Math.abs(n_tv - 8.0) < 1e-12;
return [
  'Positive Invertible T = [[5, 3], [3, 5]] (eigs lam_1 = 8 on (1,1)/rt2, lam_2 = 2 on (-1,1)/rt2) | Unit v = (' + v[0].toFixed(3) + ', ' + v[1].toFixed(3) + ') at ' + s.deg + ' deg.',
  'Ex 7C.22 Output Norm: ||Tv|| = ' + n_tv.toFixed(4) + ' <= 8.0000  |  Ex 7C.23 T-Norm: ||v||_T = sqrt(<Tv, v>) = sqrt(' + ip_T.toFixed(4) + ') = ' + Math.sqrt(ip_T).toFixed(4) + '.',
  atMax ? 'Ex 7C.22 Maximizer Reached (deg = 45): ||Tv|| = 8 = lam_max, and v = (1, 1)/sqrt(2) is an eigenvector of T for lam_max = 8.' : 'Strictly below max 8.0000 because v has a nonzero component along E(2, T).' 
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
