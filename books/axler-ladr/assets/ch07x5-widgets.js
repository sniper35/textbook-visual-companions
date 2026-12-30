/* Axler, Linear Algebra Done Right 4e, ch07x5 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X5 || {};
  const tb = document.getElementById('ch07x5-summary-tbody');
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
    const fig = document.getElementById('w-7b16-7b17-simultaneous-spectral-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c", "label": "Coupling c in Second Operator S(c) = [[2, 1, c], [1, 2, c], [c, c, 5]] (While T = diag(1, 1, 4) in Rotated Basis; Commutes at c = 0)", "kind": "range", "min": -2, "max": 2, "step": 1, "val": 0}];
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
      const lines = (function(s, D) { // Let T = [[1, 0, 0], [0, 1, 0], [0, 0, 4]]: E(1, T) = span(e_1, e_2) (2D!), E(4, T) = span(e_3) (1D).
// S(c) = [[2, 1, c], [1, 2, c], [c, c, 5]] is ALWAYS self-adjoint.
// ST - TS has entries (1-4)*c = -3c in (0,2),(1,2) and +3c in (2,0),(2,1).
const c = s.c;
const comm = (c === 0);
return [
  'T = diag(1, 1, 4) has 2D eigenspace E(1, T) = span(e_1, e_2) and 1D eigenspace E(4, T) = span(e_3) | S = [[2, 1, ' + c + '], [1, 2, ' + c + '], [' + c + ', ' + c + ', 5]].',
  'Commutator ST - TS = [[0, 0, ' + (3*c) + '], [0, 0, ' + (3*c) + '], [' + (-3*c) + ', ' + (-3*c) + ', 0]] => ' + (comm ? 'ST === TS (E(1, T) and E(4, T) are S-invariant).' : 'ST ≠ TS (S mixes E(1, T) with E(4, T)).'),
  comm ? 'Ex 7B.17 Inductive Step: Diagonalizing S|_{E(1,T)} = [[2,1],[1,2]] gives (1,1,0)/rt2, (1,-1,0)/rt2; appending (0,0,1) diagonalizes T to diag(1,1,4) and S to diag(3,1,5).' : 'Because ST ≠ TS, no single basis (let alone ONB) can diagonalize both S and T simultaneously.'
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
    const fig = document.getElementById('w-7b23-selfadjoint-vs-nonnormal-pseudospectrum');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "M", "label": "Off-Diagonal Shear M in Non-Normal [[2, M], [0, 3]] vs Self-Adjoint [[2, 0], [0, 3]] (Tested at lambda = 1.0)", "kind": "range", "min": 0, "max": 10, "step": 2, "val": 6}];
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
      const lines = (function(s, D) { // True eigenvalues of A_M = [[2, M], [0, 3]] are {2, 3} for EVERY M! At lambda = 1, min |lambda - lambda'| = |1 - 2| = 1.0!
// Pick unit test vector v = (-M, 1) / sqrt(M^2 + 1)? Check (A_M - I) (-M, 1) = (1*(-M) + M*1, 2*1) = (0, 2) => ||(A_M - I)v|| = 2 / sqrt(M^2 + 1).
const m = s.M;
const res_nonnorm = 2 / Math.sqrt(m * m + 1);
// For self-adjoint [[2, 0], [0, 3]] (M = 0), min_{||v||=1} ||(T - 1*I)v|| = min(|2-1|, |3-1|) = 1.0000 ALWAYS.
return [
  'True Spectrum for Both Matrices: eig = {2, 3}; at test shift lam = 1.0, true distance to spectrum is min |1 - lam\'| = 1.0000.',
  'Self-Adjoint T = diag(2, 3) (Ex 7B.23): min_{||v||=1} ||Tv - 1*v|| = 1.0000 => ||Tv - lam v|| < eps always guarantees |lam - lam\'| < eps.',
  m === 0 ? 'Increase M > 0 to see non-normal breakdown of Ex 7B.23.' : 'Non-Normal A = [[2, ' + m + '], [0, 3]] at unit v = (' + (-m/Math.sqrt(m*m+1)).toFixed(3) + ', ' + (1/Math.sqrt(m*m+1)).toFixed(3) + '): ||Av - 1*v|| = ' + res_nonnorm.toFixed(4) + ' << 1.0000 (7B.23 fails without normality).'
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
    const fig = document.getElementById('w-7b25-spectral-pseudoinverse-calculator');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "l1", "label": "Eigenvalue lam_1 on e_1 = (1, 1)/sqrt(2)", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 2}, {"key": "l2", "label": "Eigenvalue lam_2 on e_2 = (1, -1)/sqrt(2) (Set 0 for Rank-Deficient Case)", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 0}];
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
      const lines = (function(s, D) { const l1 = s.l1, l2 = s.l2;
const p1 = l1 === 0 ? 0 : 1 / l1;
const p2 = l2 === 0 ? 0 : 1 / l2;
// M(T) = 0.5 * [[l1+l2, l1-l2], [l1-l2, l1+l2]]
const t00 = 0.5*(l1+l2), t01 = 0.5*(l1-l2);
const d00 = 0.5*(p1+p2), d01 = 0.5*(p1-p2);
const pos = (l1 >= 0 && l2 >= 0);
return [
  'ONB e_1 = (1,1)/rt2, e_2 = (1,-1)/rt2 | M(T) = [[' + t00.toFixed(2) + ', ' + t01.toFixed(2) + '], [' + t01.toFixed(2) + ', ' + t00.toFixed(2) + ']] with eigs (' + l1 + ', ' + l2 + ').',
  'Ex 7B.25 Spectral Rule: T^dagger has eigenvalues (' + p1.toFixed(3) + ', ' + p2.toFixed(3) + ') => M(T^dagger) = [[' + d00.toFixed(3) + ', ' + d01.toFixed(3) + '], [' + d01.toFixed(3) + ', ' + d00.toFixed(3) + ']].',
  'Ex 7C.8 Connection: T is positive (eigs >= 0: ' + pos + ') <=> T^dagger is positive (eigs >= 0: ' + (p1 >= 0 && p2 >= 0) + ').'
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
