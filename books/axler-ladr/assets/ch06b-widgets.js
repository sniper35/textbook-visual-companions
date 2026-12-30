/* Axler, Linear Algebra Done Right 4e, ch06b - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH06B || {};
  const tb = document.getElementById('ch06b-summary-tbody');
  if (tb && Array.isArray(D.summary_rows)) {
    const fields = ["sec", "topic", "result"];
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
    const fig = document.getElementById('w-r4-orthogonal-projection-complement-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "v2", "label": "Second Coordinate v_2 in Target v = (1, v_2, 3, 4) (Ex 6C.15 Uses v_2 = 2)", "kind": "range", "min": -2, "max": 6, "step": 1, "val": 2}, {"key": "v4", "label": "Fourth Coordinate v_4 in Target v = (1, v_2, 3, v_4) (Ex 6C.15 Uses v_4 = 4)", "kind": "range", "min": 0, "max": 8, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const v = [1, s.v2, 3, s.v4];
// ONB of U = span((1,1,0,0), (1,1,1,2)): e_1 = (1,1,0,0)/sqrt(2), e_2 = (0,0,1,2)/sqrt(5)
const c1 = (v[0] + v[1]) / 2;
const c2 = (v[2] + 2 * v[3]) / 5;
const pu = [c1, c1, c2, 2 * c2];
const w = [v[0] - pu[0], v[1] - pu[1], v[2] - pu[2], v[3] - pu[3]];
const nv2 = v.reduce((a,x)=>a+x*x, 0), npu2 = pu.reduce((a,x)=>a+x*x, 0), nw2 = w.reduce((a,x)=>a+x*x, 0);
return [
  'Target v = (' + v.join(', ') + ') | ONB of U: e_1 = (1,1,0,0)/sqrt(2),  e_2 = (0,0,1,2)/sqrt(5).',
  'Closest Vector P_U v (6.57i, 6.61): (' + pu.map(x=>x.toFixed(2)).join(', ') + ') | Residual w = v - P_U v in U^perp: (' + w.map(x=>x.toFixed(2)).join(', ') + ').',
  'Pythagoras & Min Distance: ||v||^2 = ' + nv2.toFixed(2) + ' === ||P_U v||^2 + ||w||^2 = ' + npu2.toFixed(2) + ' + ' + nw2.toFixed(2) + ' (min dist ||v - u|| = ' + Math.sqrt(nw2).toFixed(4) + ').'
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
    const fig = document.getElementById('w-sine-l2-vs-taylor-comparator-663-666');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "x", "label": "Evaluation Point x in [0, 3.14] (Book p. 219 Highlights x = 3.00)", "kind": "range", "min": 0, "max": 3.1, "step": 0.1, "val": 3.0}];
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
      const lines = (function(s, D) { const x = s.x, pi = Math.PI;
const c1 = 105 * (Math.pow(pi,4) - 153*pi*pi + 1485) / (8 * Math.pow(pi,6));
const c3 = -315 * (Math.pow(pi,4) - 125*pi*pi + 1155) / (4 * Math.pow(pi,8));
const c5 = 693 * (Math.pow(pi,4) - 105*pi*pi + 945) / (8 * Math.pow(pi,10));
const sx = Math.sin(x);
const ux = c1 * x + c3 * Math.pow(x, 3) + c5 * Math.pow(x, 5);
const px = x - Math.pow(x, 3) / 6 + Math.pow(x, 5) / 120;
const eu = Math.abs(sx - ux), ep = Math.abs(sx - px);
const ratio = eu > 1e-12 ? (ep / eu).toFixed(1) + 'x' : 'Taylor exact at 0';
return [
  'At x = ' + x.toFixed(2) + ': Exact sin(x) = ' + sx.toFixed(6) + '.',
  'L^2 Projection u(x) (6.65): ' + ux.toFixed(6) + ' (|error| = ' + eu.toFixed(6) + ')  |  Degree-5 Taylor p(x) (6.66): ' + px.toFixed(6) + ' (|error| = ' + ep.toFixed(6) + ').',
  'Comparison: ' + (ep > eu ? 'L^2 projection is ' + ratio + ' more accurate at x = ' + x.toFixed(2) + ' (global L^2 error 0.0108 vs Taylor 0.3445).' : 'Near x = 0, Taylor osculates locally while u(x) trades tiny 1e-3 interior ripple for uniform [-pi, pi] accuracy.')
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
    const fig = document.getElementById('w-constrained-polynomial-fit-ex6c17');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "da", "label": "Perturb Quadratic Coefficient a = 24 + da in p(x) = a x^2 + b x^3 (Optimum da = 0)", "kind": "range", "min": -3, "max": 3, "step": 0.5, "val": 0}, {"key": "db", "label": "Perturb Cubic Coefficient b = -20.3 + db (Optimum db = 0)", "kind": "range", "min": -3, "max": 3, "step": 0.5, "val": 0}];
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
      const lines = (function(s, D) { const a = 24 + s.da, b = -20.3 + s.db;
// int_0^1 (2 + 3x - a x^2 - b x^3)^2 dx:
function errSq(aa, bb) {
  // int (4 + 12x + (9-4a)x^2 + (-4b-6a)x^3 + (a^2-6b)x^4 + 2ab x^5 + b^2 x^6) dx
  return 4 + 6 + (9 - 4*aa)/3 + (-4*bb - 6*aa)/4 + (aa*aa - 6*bb)/5 + (2*aa*bb)/6 + (bb*bb)/7;
}
const e_opt = errSq(24, -20.3), e_cur = errSq(a, b);
const diff = s.da*s.da/5 + 2*s.da*s.db/6 + s.db*s.db/7;
return [
  'Subspace U = span(x^2, x^3) <= C[0, 1]: Unique Optimal P_U(2 + 3x) = 24 x^2 - (203/10) x^3 (min int |err|^2 = ' + e_opt.toFixed(6) + ').',
  'Candidate p(x) = ' + a.toFixed(1) + ' x^2 + (' + b.toFixed(1) + ') x^3: int_0^1 |2 + 3x - p(x)|^2 dx = ' + e_cur.toFixed(6) + '.',
  'Pythagorean Identity (6.62): ||v - p||^2 = ||v - P_U v||^2 + ||P_U v - p||^2 = ' + e_opt.toFixed(6) + ' + ' + diff.toFixed(6) + '.'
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
    const fig = document.getElementById('w-pseudoinverse-4d-3d-solver-671');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "x", "label": "Target w_1 = x", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 2}, {"key": "y", "label": "Target w_2 = y", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 3}, {"key": "z", "label": "Unreachable Target Component w_3 = z in (range T)^perp", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const x = s.x, y = s.y, z = s.z;
const a = (5*x - 2*y)/11, b = a, c = (x + 4*y)/11, d = (-2*x + 3*y)/11;
const vstar = [a, b, c, d];
const nv = Math.sqrt(a*a + b*b + c*c + d*d);
// Compare with another least-squares solution v_alt = v* + (-1, 1, 0, 0) in v* + null T:
const valt = [a - 1, b + 1, c, d];
const nalt = Math.sqrt(valt.reduce((acc, q) => acc + q*q, 0));
return [
  'Target w = (' + x + ', ' + y + ', ' + z + ') => P_{range T}w = (' + x + ', ' + y + ', 0), irreducible residual ||T(T^dagger w) - w|| = |z| = ' + Math.abs(z).toFixed(4) + '.',
  'Unique Minimum-Norm Best Fit v* = T^dagger w = (' + vstar.map(q=>q.toFixed(3)).join(', ') + ') in (null T)^perp with ||v*|| = ' + nv.toFixed(4) + '.',
  'Theorem 6.70(b) Check: Adding n_1 = (-1,1,0,0) in null T gives same residual |z| = ' + Math.abs(z) + ', yet strictly larger norm ||v* + n_1|| = ' + nalt.toFixed(4) + ' > ' + nv.toFixed(4) + '.'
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
    const fig = document.getElementById('w-moore-penrose-subspace-router');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "regime", "label": "Select Linear Map Regime T in L(V, W)", "kind": "select", "val": "general", "options": [["general", "General Rank-Deficient (Ex 6.71, F^4 -> F^3): Neither Injective Nor Surjective"], ["surj", "Surjective / Underdetermined (Ex 6C.21, F^3 -> F^2): Minimum-Norm Exact Right Inverse"], ["inj", "Injective / Overdetermined (Tall Full-Rank): Unique Least-Squares Left Inverse"], ["proj", "Orthogonal Projection P = P_U (Ex 6C.19): Self-Pseudoinverse P^dagger = P"]]}];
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
      const lines = (function(s, D) { const info = {
  general: [
    'General T in L(V, W): V = null T (+) (null T)^perp and W = range T (+) (range T)^perp.',
    'Identities (6.69 & 6C.20-23): T T^dagger = P_{range T},  T^dagger T = P_{(null T)^perp},  T T^dagger T = T,  T^dagger T T^dagger = T^dagger,  (T^dagger)^dagger = T.',
    'Subspaces of T^dagger (6C.20): null(T^dagger) = (range T)^perp  and  range(T^dagger) = (null T)^perp.'
  ],
  surj: [
    'Surjective T (range T = W, e.g. Ex 6C.21 T(a,b,c)=(a+b+c, 2b+3c)): P_{range T} = I_W.',
    'Right-Inverse Identity (6.69b): T T^dagger = I_W (so Tv = w is solved exactly with 0 residual for every w in W).',
    'Domain Projection (6.69c & 6.70b): T^dagger T = P_{(null T)^perp} picks the unique minimum-norm solution v* = T^dagger w.'
  ],
  inj: [
    'Injective T (null T = {0}, so (null T)^perp = V): P_{(null T)^perp} = I_V.',
    'Left-Inverse Identity (6.69c): T^dagger T = I_V (unique least-squares minimizer since T^dagger w + {0} is a singleton).',
    'Codomain Projection (6.69b & 6.70a): T(T^dagger w) = P_{range T}w is the unique closest vector in range T to w.'
  ],
  proj: [
    'Orthogonal Projection P = P_U (Ex 6C.19): range P = U and null P = U^perp => (null P)^perp = (U^perp)^perp = U (6.52).',
    'Restriction P|_{(null P)^perp} = P|_U : U -> U is the identity map I_U, so (P|_U)^{-1} = I_U.',
    'Definition 6.68 Gives: P^dagger v = I_U (P_{range P} v) = P_U v = P v => P^dagger = P.'
  ]
};
return info[s.regime]; })(state, D);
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
