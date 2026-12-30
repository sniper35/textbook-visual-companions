/* Axler, Linear Algebra Done Right 4e, ch08x6 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH08X6 || {};
  const tb = document.getElementById('ch08x6-summary-tbody');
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
    const fig = document.getElementById('w-8d1-8d6-rank1-and-projection-trace-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "deg", "label": "Angle theta (deg) Between Line U = span((1,0)) and Line W = span((cos theta, sin theta)) in R^2", "kind": "range", "min": 0, "max": 180, "step": 15, "val": 60}];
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
// P = [[1, 0], [0, 0]], Q = [[c^2, c*sn], [c*sn, sn^2]]
// PQ = [[c^2, c*sn], [0, 0]] => tr(PQ) = c^2 >= 0. PQP = [[c^2, 0], [0, 0]] >= 0
const trPQ = c * c;
return [
  'Ex 8D.2 Idempotent Traces: tr(P_U) = dim U = 1,  tr(P_W) = dim W = 1 (Q = [[ ' + (c*c).toFixed(3) + ', ' + (c*sn).toFixed(3) + ' ], [ ' + (c*sn).toFixed(3) + ', ' + (sn*sn).toFixed(3) + ' ]]).',
  'Ex 8D.6 Product PQ = [[ ' + (c*c).toFixed(4) + ', ' + (c*sn).toFixed(4) + ' ], [ 0, 0 ]] (note PQ is not self-adjoint when sin(2*theta) ≠ 0, yet tr(PQ) = cos^2(' + s.deg + ' deg) = ' + trPQ.toFixed(4) + ' >= 0).',
  'Symmetrization Trick: tr(PQ) = tr(P^2 Q) = tr(PQP) where PQP = diag(' + trPQ.toFixed(4) + ', 0) is positive (also matches Ex 8D.1 rank-1 trace <Qu_1, u_1> = cos^2 theta).' 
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
    const fig = document.getElementById('w-8d9-8d10-matrix-unit-commutator-uniqueness');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Diagonal Entry a in Zero-Trace 2x2 Matrix M = [[a, b], [c, -a]]", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 3}, {"key": "b", "label": "Off-Diagonal Entry b = M_{1,2}", "kind": "range", "min": -4, "max": 4, "step": 1, "val": -2}, {"key": "c", "label": "Off-Diagonal Entry c = M_{2,1}", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 5}];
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
      const lines = (function(s, D) { // M = [[d11, b], [c, d22]] = (tr M / 2) I_2 + [[a, b], [c, -a]]
// In Ex 8D.10: E12 = [E11, E12], E21 = [E22, E21] = -[E11, E21], and E11 - E22 = [E12, E21].
// So [[a, b], [c, -a]] = a [E12, E21] + b [E11, E12] + c [E22, E21].
const a = s.a, b = s.b, c = s.c;
return [
  'Zero-Trace Component M_0 = [[ ' + a + ', ' + b + ' ], [ ' + c + ', ' + (-a) + ' ]]  (tr M_0 = ' + a + ' + (' + (-a) + ') = 0).',
  'Ex 8D.10 Commutator Decomposition: M_0 = ' + a + ' [E_{1,2}, E_{2,1}] + (' + b + ') [E_{1,1}, E_{1,2}] + (' + c + ') [E_{2,2}, E_{2,1}].',
  'Because tau([X, Y]) = tau(XY) - tau(YX) = 0 and tau(I_n) = n, every linear functional with tau(ST)=tau(TS) & tau(I)=n satisfies tau(M_0) = 0 and tau(M) === tr M.'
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
    const fig = document.getElementById('w-8d11-8d12-frobenius-inner-product-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ang1", "label": "Domain ONB Rotation Angle alpha (deg) on V = R^2", "kind": "range", "min": 0, "max": 180, "step": 30, "val": 60}, {"key": "ang2", "label": "Codomain ONB Rotation Angle beta (deg) on W = R^2", "kind": "range", "min": 0, "max": 180, "step": 30, "val": 120}];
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
      const lines = (function(s, D) { const S = [[2, -1], [3, 4]], T = [[1, 5], [-2, 3]];
const rot = deg => { const r = deg*Math.PI/180; return [[Math.cos(r), -Math.sin(r)], [Math.sin(r), Math.cos(r)]]; };
const mul = (A, B) => [[A[0][0]*B[0][0]+A[0][1]*B[1][0], A[0][0]*B[0][1]+A[0][1]*B[1][1]], [A[1][0]*B[0][0]+A[1][1]*B[1][0], A[1][0]*B[0][1]+A[1][1]*B[1][1]]];
const trp = A => [[A[0][0], A[1][0]], [A[0][1], A[1][1]]];
const P = rot(s.ang1), Q = rot(s.ang2);
const Sp = mul(trp(Q), mul(S, P)), Tp = mul(trp(Q), mul(T, P));
const ipStd = S[0][0]*T[0][0] + S[0][1]*T[0][1] + S[1][0]*T[1][0] + S[1][1]*T[1][1];
const ipRot = Sp[0][0]*Tp[0][0] + Sp[0][1]*Tp[0][1] + Sp[1][0]*Tp[1][0] + Sp[1][1]*Tp[1][1];
const nS2 = Sp[0][0]*Sp[0][0] + Sp[0][1]*Sp[0][1] + Sp[1][0]*Sp[1][0] + Sp[1][1]*Sp[1][1];
return [
  'Standard ONBs: M(S) = [[2, -1], [3, 4]], M(T) = [[1, 5], [-2, 3]]  =>  <S, T> = tr(T^* S) = 2(1) + (-1)(5) + 3(-2) + 4(3) = ' + ipStd + '.',
  'Rotated ONBs (alpha = ' + s.ang1 + ' deg, beta = ' + s.ang2 + ' deg): M\'(S) = [[' + Sp[0].map(v=>v.toFixed(2)).join(', ') + '], [' + Sp[1].map(v=>v.toFixed(2)).join(', ') + ']].',
  'Ex 8D.11-12 Invariance Check: sum M\'(S)_{j,k} M\'(T)_{j,k} = ' + ipRot.toFixed(6) + ' === ' + ipStd + ', and sum |<Se_k, f_j>|^2 = ' + nS2.toFixed(6) + ' === tr(S^* S) = 30.'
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
