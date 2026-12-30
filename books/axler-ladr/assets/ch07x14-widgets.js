/* Axler, Linear Algebra Done Right 4e, ch07x14 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X14 || {};
  const tb = document.getElementById('ch07x14-summary-tbody');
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
    const fig = document.getElementById('w-7f24-7f27-procrustes-closest-unitary-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "s1", "label": "Largest Singular Value s_1 of T = diag(s_1, s_2) (> 0)", "kind": "range", "min": 1, "max": 6, "step": 0.5, "val": 3.5}, {"key": "s2", "label": "Smallest Singular Value s_2 of T = diag(s_1, s_2) (> 0)", "kind": "range", "min": 0.5, "max": 4, "step": 0.5, "val": 0.5}, {"key": "deg", "label": "Candidate Unitary Rotation Angle theta (deg) in E(theta) (theta = 0 Is Polar Unitary Factor S = I)", "kind": "range", "min": -90, "max": 90, "step": 10, "val": 30}];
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
      const lines = (function(s, D) { const hi = Math.max(s.s1, s.s2), lo = Math.min(s.s1, s.s2);
const best = Math.max(Math.abs(hi - 1), Math.abs(lo - 1));
const r = s.deg * Math.PI / 180;
const c = Math.cos(r), sn = Math.sin(r);
// T - E = [[hi - c, sn], [-sn, lo - c]]; compute ||T - E|| via 2x2 SVD
const a = hi - c, b = sn, cc = -sn, d = lo - c;
const m00 = a*a + cc*cc, m01 = a*b + cc*d, m11 = b*b + d*d;
const tr = m00 + m11, det = m00*m11 - m01*m01;
const nTE = Math.sqrt(0.5 * (tr + Math.sqrt(Math.max(0, tr*tr - 4*det))));
return [
  'Ex 7F.24 Condition Check: ||T|| = ' + hi.toFixed(2) + ', ||T^{-1}|| = ' + (1/lo).toFixed(4) + '  =>  ||T^{-1}|| = ||T||^{-1} holds ' + (Math.abs(hi - lo) < 1e-12 ? 'Yes (T/||T|| = I is unitary).' : 'No (s_1 ≠ s_2).'),
  'Ex 7F.27(a) Polar Unitary S = I Distance: ||T - S|| = max(|' + hi.toFixed(2) + ' - 1|, |' + lo.toFixed(2) + ' - 1|) = ' + best.toFixed(4) + '.',
  'Ex 7F.27(b) Candidate E(' + s.deg + ' deg): ||T - E(' + s.deg + ' deg)|| = ' + nTE.toFixed(4) + ' >= ' + best.toFixed(4) + ' = ||T - S||.'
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
    const fig = document.getElementById('w-7f26-7f30-polar-uniqueness-and-conjugacy-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mode", "label": "Select Operator T in L(F^2)", "kind": "select", "val": "sing", "options": [["sing", "Singular Rank-1 Shift T(z_1, z_2) = (0, 5 z_1) (Non-Unique Unitary Factor S_theta)"], ["inv", "Invertible Shear-Scale T = [[3, 4], [0, 5]] (Unique Unitary Factor S = T R^{-1})"]]}];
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
      const lines = (function(s, D) { if (s.mode === 'sing') {
  return [
    'M(T) = [[0, 0], [5, 0]] (singular, rank 1): Ex 7F.30 unique positive factor is R = sqrt(T^* T) = diag(5, 0).',
    'Ex 7F.26 non-uniqueness of S: for every phase |alpha| = 1, unitary S_alpha = [[0, alpha], [1, 0]] satisfies S_alpha R = [[0, 0], [5, 0]] = T.',
    'Ex 7F.28-29 Left Polar & Conjugacy: sqrt(T T^*) = diag(0, 5) = S_1 R S_1^*, confirming sv(T) = (5, 0) = sv(T^*).'
  ];
}
return [
  'M(T) = [[3, 4], [0, 5]] (invertible, det = 15 ≠ 0): T^* T = [[9, 12], [12, 41]] is positive definite and invertible.',
  'Ex 7F.30 + 7F.26: Positive R = sqrt(T^* T) is unique and unitary S = T R^{-1} is unique because null R = null T = {0}.',
  'Ex 7F.28-29: Left polar decomposition is T = (S R S^*) S = sqrt(T T^*) S, with T T^* = [[25, 20], [20, 25]] unitarily similar to T^* T.'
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
    const fig = document.getElementById('w-7f32-ellipsoid-to-unit-ball-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "s1", "label": "Singular Value s_1 (> 0) -> Preimage Semi-Axis 1/s_1", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 4}, {"key": "s2", "label": "Singular Value s_2 (> 0) -> Preimage Semi-Axis 1/s_2", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 2}, {"key": "r_in", "label": "Normalized Ellipsoid Radius rho in (0, 1) at Angle 35 deg", "kind": "range", "min": 0.2, "max": 0.9, "step": 0.1, "val": 0.7}];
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
      const lines = (function(s, D) { const hi = Math.max(s.s1, s.s2), lo = Math.min(s.s1, s.s2);
const th = 35 * Math.PI / 180;
const u1 = s.r_in * Math.cos(th) / hi;
const u2 = s.r_in * Math.sin(th) / lo;
const ell_lhs = (u1 * hi) * (u1 * hi) + (u2 * lo) * (u2 * lo);
const tu1 = hi * u1, tu2 = lo * u2;
const n_tu = Math.hypot(tu1, tu2);
return [
  'Forward SVD Image (7.101): T(Unit Ball) = E(' + hi + ' f_1, ' + lo + ' f_2) (semi-axes s_1 = ' + hi + ', s_2 = ' + lo + ').',
  'Ex 7F.32 Reciprocal Preimage Ellipsoid E(e_1/' + hi + ', e_2/' + lo + ') has semi-axes 1/s_1 = ' + (1/hi).toFixed(4) + ' and 1/s_2 = ' + (1/lo).toFixed(4) + '.',
  'Sample u = (' + u1.toFixed(4) + ', ' + u2.toFixed(4) + ') in E (ellipsoid LHS = ' + ell_lhs.toFixed(4) + ' < 1) maps to Tu = (' + tu1.toFixed(4) + ', ' + tu2.toFixed(4) + ') with ||Tu|| = ' + n_tu.toFixed(4) + ' = rho < 1.'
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
