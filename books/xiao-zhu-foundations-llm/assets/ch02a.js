/* Xiao & Zhu, Foundations of LLMs, Sections 2.1-2.2 — scenes. Interactive and measured figures are in ch02a-widgets.js.
 * Colour key: x BLUE, y GREEN, model TEAL, frozen model MAROON_A, hidden PURPLE_A, Q and alpha PINK,
 * K and V ORANGE, reward GOLD, loss / mask RED, current position YELLOW. */
(function () {
  'use strict';
  const { Scene, C, bar, axes, drawRich } = Companion;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const COL = { x: C.BLUE, y: C.GREEN, th: C.TEAL, ref: C.MAROON_A, h: C.PURPLE_A, q: C.PINK, kv: C.ORANGE, r: C.GOLD, loss: C.RED, cur: C.YELLOW };
  const sum = a => a.reduce((p, v) => p + v, 0);

  // A box of several lines of text (canvas text does not wrap). Lines are [text, colour?].
  function block(s, o) {
    return s.custom((ctx, p) => {
      ctx.beginPath(); ctx.roundRect(o.x, o.y, o.w, o.h, 7);
      if (o.fill) { ctx.globalAlpha *= p.fill; ctx.fillStyle = o.fill; ctx.fill(); ctx.globalAlpha /= p.fill; }
      ctx.setLineDash(o.dash || []); ctx.strokeStyle = p.stroke; ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]);
      const lh = o.lh || 19;
      o.lines.forEach((l, i) => {
        const [t, col] = Array.isArray(l) ? l : [l, o.color];
        drawRich(ctx, t, o.align === 'center' ? o.x + o.w / 2 : o.x + 10, o.y + (o.top ?? 16) + i * lh, { size: o.size || 14, font: o.font || 'sans', color: col || C.GREY_A, align: o.align || 'left', bold: o.bold });
      });
    }, { opacity: 0, stroke: o.stroke || C.GREY_C, fill: o.fillOpacity ?? 0.15 });
  }
  const arrow = (s, p) => s.arrow(hidden(Object.assign({ color: C.GREY_B, width: 2, headSize: 9 }, p)));

  // ------------------------------------------------------------------ Scene 1: Table 2.1, greedy generation
  function sceneChain() {
    const VAR = { x: COL.x, p: COL.th, 'x̂': COL.cur, logp: COL.y };
    const s = new Scene('#s-chain', { code: { title: 'Greedy generation, (2.3)', lang: 'py', vars: VAR, lines: [
      ['1', 'x ← [⟨s⟩, a]'], ['2', 'logp ← log Pr(a | ⟨s⟩)'], ['3', 'repeat 3 times:'], ['4', '  p ← Pr(· | x)'],
      ['5', '  x̂ ← argmax p'], ['6', '  logp ← logp + log p[x̂]'], ['7', '  x ← x + [x̂]']] } });
    const V = ['a', 'b', 'c', 'd', '⟨/s⟩'];
    const dists = [[0.10, 0.50, 0.20, 0.15, 0.05], [0.05, 0.10, 0.60, 0.20, 0.05], [0.10, 0.05, 0.05, 0.70, 0.10]];
    const ctxs = ['⟨s⟩ a', '⟨s⟩ a b', '⟨s⟩ a b c'];
    const slot = i => ({ x: 40 + i * 84, y: 34, w: 72, h: 46 });
    const slots = range(5).map(i => s.cell(hidden(Object.assign(slot(i), { text: i === 0 ? '⟨s⟩' : i === 1 ? 'a' : '', font: 'sans', textSize: 19, stroke: i < 2 ? COL.x : C.GREY_D, textColor: COL.x, radius: 6, dash: i < 2 ? null : [4, 4] }))));
    const ctxLab = s.text(hidden({ x: 470, y: 57, text: 'context', size: 15, font: 'sans', color: C.GREY_C }));
    const bx = a => 60 + a * 92, y0 = 380, unit = 300;
    const bars = range(5).map(a => bar(s, { x: bx(a), y0, w: 56, unit, v: dists[0][a], color: COL.th, label: v => v.toFixed(2), size: 15 }));
    const vlab = range(5).map(a => s.cell(hidden({ x: bx(a) - 4, y: y0 + 8, w: 64, h: 34, text: V[a], font: 'sans', textSize: 18, stroke: C.BG, strokeOpacity: 0, textColor: C.GREY_A })));
    const base = s.line(hidden({ x1: 48, x2: 520, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 }));
    const dlab = s.text(hidden({ x: 284, y: 470, text: 'Pr(x_{2} | ⟨s⟩ a), over the vocabulary', size: 17, font: 'sans', color: COL.th, align: 'center' }));
    // The running product, as in the last column of Table 2.1.
    const facts = ['Pr(⟨s⟩) = 1', '× Pr(a | ⟨s⟩) = 0.40', '× Pr(b | ⟨s⟩ a) = 0.50', '× Pr(c | ⟨s⟩ a b) = 0.60', '× Pr(d | ⟨s⟩ a b c) = 0.70'];
    const fl = facts.map((t, i) => s.text(hidden({ x: 590, y: 140 + i * 38, text: t, size: 17, font: 'sans', color: i < 2 ? COL.x : COL.y })));
    const fhead = s.text(hidden({ x: 590, y: 104, text: 'sequence probability (2.1)', size: 15, font: 'sans', color: C.GREY_C }));
    const tot = s.text(hidden({ x: 590, y: 352, text: '', size: 19, font: 'sans', color: C.WHITE }));
    const tlog = s.text(hidden({ x: 590, y: 390, text: '', size: 17, font: 'sans', color: COL.y }));
    const prob = [0.4, 0.5, 0.6, 0.7];
    let lp = Math.log(0.4);
    s.step('The prefix is ⟨s⟩ <i>a</i>. Given it, the model returns a whole distribution over the next token, here over a five-token vocabulary. Its entries add up to 1. On the right, the probability of the sequence so far: Pr(⟨s⟩) = 1 by definition, times Pr(<i>a</i> | ⟨s⟩) = 0.40.',
      { hl: ['1', '2', '4'], tok: ['x', 'p', 'logp'], watch: { x: '⟨s⟩ a', logp: f2(lp) } }, t => {
        t.fadeIn([slots, ctxLab, base, vlab, dlab, fhead]).fadeIn(bars, { lag: 0.06 }).fadeIn(fl.slice(0, 2), { lag: 0.2 });
      });
    dists.forEach((D, k) => {
      const a = D.indexOf(Math.max(...D)), lpNew = lp + Math.log(D[a]);
      const cap = (k ? `The context is now ${ctxs[k]}, and the model returns a new distribution. ` : '') +
        `The largest entry is <span class="c-cur"><i>${V[a]}</i></span>, with probability ${D[a].toFixed(2)}: that is x̂<sub>${k + 2}</sub> by (2.3). It is appended to the context, and the sequence probability is multiplied by ${D[a].toFixed(2)}.`;
      s.step(cap, { hl: ['4'], tok: ['p', 'x'], watch: { x: ctxs[k], logp: f2(lp) }, trace: '' }, t => {
        if (k) {
          range(5).forEach(i => t.to(bars[i], { v: D[i], color: COL.th }, { dur: 0.7 }));
          t.set(dlab, { text: `Pr(x_{${k + 2}} | ${ctxs[k]}), over the vocabulary` }).then(0.2);
        }
        t.mark();
        t.hl(['5']).tok(['x̂', 'p']).watch({ x: ctxs[k], 'x̂': V[a], logp: f2(lp) });
        t.to(bars[a], { color: COL.cur }, { dur: 0.4 }).indicate(vlab[a]).mark();
        t.hl(['6']).tok(['logp', 'p', 'x̂']).watch({ x: ctxs[k], 'x̂': V[a], logp: f2(lpNew) });
        t.trace(`${s.v('logp')} ← ${s.v('logp', f2(lp))} + log ${s.v('p', D[a].toFixed(2))} = ${s.v('logp', f2(lpNew))}`);
        t.fadeIn(fl[k + 2]).mark();
        t.hl(['7']).tok(['x', 'x̂']).watch({ x: ctxs[k] + ' ' + V[a], 'x̂': V[a], logp: f2(lpNew) });
        t.fly(vlab[a], slots[k + 2], { ghost: { textColor: COL.cur }, set: { text: V[a], stroke: COL.y, textColor: COL.y, dash: null } });
      });
      lp = lpNew;
    });
    const P = prob.reduce((p, v) => p * v, 1);
    s.step(`Multiplying out: 1 × 0.4 × 0.5 × 0.6 × 0.7 = ${P.toFixed(3)}. The log form (2.2) adds instead: (${f3(Math.log(0.4))}) + (${f3(Math.log(0.5))}) + (${f3(Math.log(0.6))}) + (${f3(Math.log(0.7))}) = ${f3(lp)}, and e<sup>${f3(lp)}</sup> = ${Math.exp(lp).toFixed(3)}. Every factor is below 1, so long texts have tiny probabilities; sums of logs do not underflow.`,
      { hl: [], tok: [], watch: { x: '⟨s⟩ a b c d', logp: f2(lp) }, trace: '' }, t => {
        t.set(tot, { text: `= ${P.toFixed(3)}` }).set(tlog, { text: `log Pr = ${f3(lp)}` }).fadeIn([tot, tlog], { lag: 0.3 });
      });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 2: causal attention
  function sceneAttn() {
    const VAR = { Q: COL.q, K: COL.kv, V: COL.kv, S: C.GREY_A, Mask: COL.loss, 'α': COL.q, out: COL.h };
    const s = new Scene('#s-attn', { code: { title: 'QKV attention with a mask, (2.6)', lang: 'py', vars: VAR, lines: [
      ['1', 'S ← Q K^T / √d'], ['2', 'S ← S + Mask      # −∞ where key k > query i'], ['3', 'α ← Softmax(S)    # row by row'], ['4', 'out ← α V']] } });
    const Q = [[1, 1], [2, 0], [0, 2], [1, -1]], K = [[1, 0], [0, 1], [1, 1], [-1, 1]], Vv = [[1, 0], [0, 1], [1, 1], [2, 0]];
    const S = Q.map(q => K.map(k => (q[0] * k[0] + q[1] * k[1]) / Math.SQRT2));
    const A = S.map((row, i) => { const e = row.map((v, k) => (k <= i ? Math.exp(v) : 0)), z = sum(e); return e.map(v => v / z); });
    const O = A.map(w => [0, 1].map(c => sum(w.map((a, k) => a * Vv[k][c]))));
    const gx = 236, gy = 160, cw = 92, ch = 62, gap = 6, X = c => gx + c * (cw + gap), Y = r => gy + r * (ch + gap);
    const num = v => (Number.isInteger(v) ? String(v).replace('-', '−') : f2(v));
    const mat = (M, x0, col, w = 46) => M.map((row, r) => row.map((v, c) => s.cell(hidden({ x: x0 + c * (w + 4), y: Y(r) + 9, w, h: 44, text: num(v), font: 'sans', textSize: 17, stroke: col, textColor: col }))));
    const Qc = mat(Q, 108, COL.q), Vc = mat(Vv, 650, COL.kv), Oc = mat(O, 800, COL.h, 62);
    const Kc = K.map((k, c) => [0, 1].map(j => s.cell(hidden({ x: X(c) + 16, y: 46 + j * 50, w: 60, h: 44, text: num(k[j]), font: 'sans', textSize: 17, stroke: COL.kv, textColor: COL.kv }))));
    const grid = range(4).map(r => range(4).map(c => s.cell(hidden({ x: X(c), y: Y(r), w: cw, h: ch, text: '', font: 'sans', textSize: 18, stroke: C.GREY_D, textColor: C.GREY_A, fill: COL.q, fillOpacity: 0 }))));
    const rlab = range(4).map(r => s.text(hidden({ x: 28, y: Y(r) + ch / 2, text: `x_{${r}}`, size: 20, color: COL.x })));
    const heads = [s.text(hidden({ x: 157, y: 140, text: 'Q', size: 22, color: COL.q, align: 'center', bold: true })), s.text(hidden({ x: gx - 16, y: 94, text: 'Kᵀ', size: 22, color: COL.kv, align: 'right', bold: true })),
      s.text(hidden({ x: 700, y: 140, text: 'V', size: 22, color: COL.kv, align: 'center', bold: true })), s.text(hidden({ x: 866, y: 140, text: 'out', size: 20, color: COL.h, align: 'center', bold: true }))];
    const klab = range(4).map(c => s.text(hidden({ x: X(c) + cw / 2, y: 26, text: `key ${c}`, size: 14, font: 'sans', color: C.GREY_C, align: 'center' })));
    const note = s.text(hidden({ x: 480, y: 470 + 40, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const base = [Qc, Vc, Kc, grid, rlab, heads, klab];

    s.step('Four tokens and one head of width <i>d</i> = 2. Each token has a <span class="c-qq">query</span> row in <b>Q</b> and a <span class="c-kv">key</span> and <span class="c-kv">value</span> row in <b>K</b> and <b>V</b>. The grid will hold one score for every (query, key) pair: row <i>i</i> is what token <i>i</i> looks at.',
      { hl: [], tok: ['Q', 'K', 'V'] }, t => { t.fadeIn(base.flat(2), { lag: 0.006 }); });
    s.step('Every score is a dot product divided by √2. Row 2, column 1: query (0, 2) against key (0, 1) gives (0·0 + 2·1)/√2 = 1.41. All sixteen are computed, including scores of keys that come later than their query.',
      { hl: ['1'], tok: ['S', 'Q', 'K'], trace: '' }, t => {
        range(4).forEach(r => { range(4).forEach(c => t.set(grid[r][c], { text: f2(S[r][c]) }, { delay: 0.08 * (r * 4 + c) })); });
        t.then(0.3).indicate(grid[2][1]).trace(`${s.v('S', 'S[2][1]')} = (${s.v('Q', '0')}·${s.v('K', '0')} + ${s.v('Q', '2')}·${s.v('K', '1')}) / √2 = ${s.v('S', '1.41')}`);
      });
    s.step('The mask adds −∞ above the diagonal, where key <i>k</i> comes after query <i>i</i>. Token 0 may look only at itself; token 3 at all four. (The book’s text states this condition the other way round; see the note below.)',
      { hl: ['2'], tok: ['Mask', 'S'], trace: '' }, t => {
        range(4).forEach(r => range(4).forEach(c => { if (c > r) t.to(grid[r][c], { text: '−∞', textColor: COL.loss, stroke: COL.loss, fill: COL.loss, fillOpacity: 0.22 }, { dur: 0.4, delay: 0.1 * (r + c) }); }));
      });
    range(4).forEach(r => {
      const terms = range(r + 1).map(k => `e<sup>${f2(S[r][k])}</sup>`).join(' + ');
      const cap = r === 0 ? 'The softmax runs along each row. Row 0 has one entry left, so its weight is 1: the first token attends only to itself.'
        : r === 2 ? `Row 2: keys 1 and 2 tie at 1.41, so they get equal weight, ${f3(A[2][1])} each, and key 0 gets ${f3(A[2][0])}. The masked key gets exactly 0.`
          : `Row ${r}: the weights are ${range(r + 1).map(k => f3(A[r][k])).join(', ')}. They add up to 1, and every masked entry is exactly 0.`;
      s.step(cap, { hl: ['3'], tok: ['α', 'S'], trace: '' }, t => {
        range(r + 1).forEach(c => t.to(grid[r][c], { text: f3(A[r][c]), textColor: C.WHITE, stroke: COL.q, fillOpacity: 0.12 + 0.75 * A[r][c] }, { dur: 0.5, delay: 0.1 * c }));
        range(4).forEach(c => { if (c > r) t.to(grid[r][c], { text: '0', textColor: COL.loss, fillOpacity: 0.08 }, { dur: 0.4 }); });
        t.trace(`${s.v('α', `α[${r}][k]`)} = e<sup>S[${r}][k]</sup> / (${terms})`);
      });
    });
    s.step(`The output of token 3 is its weights times the value rows: ${f3(A[3][0])}·(1, 0) + ${f3(A[3][1])}·(0, 1) + ${f3(A[3][2])}·(1, 1) + ${f3(A[3][3])}·(2, 0) = (${f3(O[3][0])}, ${f3(O[3][1])}). Each output row is an average of the values its token is allowed to see.`,
      { hl: ['4'], tok: ['out', 'α', 'V'], trace: '' }, t => {
        t.indicate(grid[3]).indicate(Vc.flat(), { color: COL.kv }).then(0.1);
        t.fadeIn([Oc[3], heads[3]]).trace(`${s.v('out', 'out[3]')} = Σ<sub>k</sub> ${s.v('α', 'α[3][k]')} ${s.v('V', 'V[k]')} = (${f3(O[3][0])}, ${f3(O[3][1])})`);
      });
    s.step('All four rows at once: one matrix product. Change token 3 and only row 3 changes, because no earlier row has any weight on it. That is why one forward pass can train all four next-token predictions without any of them seeing its own answer.',
      { hl: ['1', '2', '3', '4'], tok: ['out'], trace: '' }, t => {
        t.fadeIn(Oc.slice(0, 3).flat(), { lag: 0.05 }).set(note, { text: 'row i of out depends on tokens 0 … i only' }).fadeIn(note);
      });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 3: Fig. 2.1, the decoder stack
  function sceneStack() {
    const s = new Scene('#s-stack');
    const n = 4, px = i => 100 + i * 108;
    const tok = range(n).map(i => s.cell(hidden({ x: px(i) - 32, y: 486, w: 64, h: 38, text: `x_{${i}}`, textSize: 20, stroke: COL.x, textColor: COL.x, radius: 6 })));
    const emb = range(n).map(i => s.cell(hidden({ x: px(i) - 32, y: 420, w: 64, h: 38, text: `e_{${i}}`, textSize: 20, stroke: COL.h, textColor: COL.h, radius: 6 })));
    const attBox = s.cell(hidden({ x: 50, y: 330, w: 510, h: 60, stroke: COL.q, radius: 8, text: '', textSize: 16 }));
    const attLab = s.text(hidden({ x: 552, y: 350, text: 'masked attention', size: 15, font: 'sans', color: COL.q, align: 'right' }));
    const ffnBox = s.cell(hidden({ x: 50, y: 240, w: 510, h: 60, stroke: C.GREY_B, radius: 8 }));
    const ffnLab = s.text(hidden({ x: 552, y: 270, text: 'FFN, per position', size: 15, font: 'sans', color: C.GREY_B, align: 'right' }));
    const links = [];
    range(n).forEach(i => range(i + 1).forEach(j => { const l = s.line(hidden({ x1: px(j), y1: 386, x2: px(i), y2: 334, color: COL.q, width: 1.6, progress: 0 })); links.push(l); }));
    const ffnArr = range(n).map(i => arrow(s, { x1: px(i), y1: 296, x2: px(i), y2: 246, color: C.GREY_B }));
    const embArr = range(n).map(i => arrow(s, { x1: px(i), y1: 486, x2: px(i), y2: 460, color: C.GREY_C }));
    const brace = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(644, 236); ctx.quadraticCurveTo(660, 236, 660, 260); ctx.lineTo(660, 300);
      ctx.quadraticCurveTo(660, 315, 672, 315); ctx.quadraticCurveTo(660, 315, 660, 330); ctx.lineTo(660, 370); ctx.quadraticCurveTo(660, 394, 644, 394); ctx.stroke();
      drawRich(ctx, '× L blocks', 682, 315, { size: 18, font: 'sans', color: C.GREY_A });
      drawRich(ctx, 'residual + norm around each', 682, 340, { size: 13, font: 'sans', color: C.GREY_C });
    }, { opacity: 0 });
    const hL = range(n).map(i => s.cell(hidden({ x: px(i) - 32, y: 176, w: 64, h: 38, text: `h^{L}_{${i}}`, textSize: 19, stroke: COL.h, textColor: COL.h, radius: 6 })));
    const hArr = range(n).map(i => arrow(s, { x1: px(i), y1: 240, x2: px(i), y2: 216, color: C.GREY_C }));
    // A small distribution over the vocabulary above each position: Softmax(H^L W^o).
    const dist = range(n).map(i => s.custom((ctx, p) => {
      const ws = [[0.2, 0.5, 0.3], [0.6, 0.25, 0.15], [0.15, 0.25, 0.6], [0.3, 0.55, 0.15]][i];
      ws.forEach((w, k) => { ctx.fillStyle = k === p.pick ? COL.cur : COL.th; ctx.globalAlpha *= 0.85; ctx.fillRect(px(i) - 30 + k * 21, 160 - w * 90, 17, w * 90); ctx.globalAlpha /= 0.85; });
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(px(i) - 34, 160); ctx.lineTo(px(i) + 34, 160); ctx.stroke();
    }, { opacity: 0, pick: -1 }));
    const outT = range(n).map(i => s.cell(hidden({ x: px(i) - 32, y: 22, w: 64, h: 36, text: `x_{${i + 1}}`, textSize: 19, stroke: COL.y, textColor: COL.y, radius: 6 })));
    const pLab = s.custom(ctx => { drawRich(ctx, 'Softmax(H^{L}W^{o}):', 470, 118, { size: 15, font: 'sans', color: COL.th }); drawRich(ctx, 'one per position', 470, 140, { size: 15, font: 'sans', color: COL.th }); drawRich(ctx, '(2.12)', 470, 162, { size: 15, font: 'sans', color: COL.th }); }, { opacity: 0 });
    const newTok = s.cell(hidden({ x: 582, y: 486, w: 64, h: 38, text: 'x_{4}', textSize: 20, stroke: COL.y, textColor: COL.y, radius: 6 }));
    const loop = s.custom((ctx, p) => {
      ctx.globalAlpha *= 1; ctx.strokeStyle = COL.cur; ctx.lineWidth = 2.2; ctx.setLineDash([6, 5]); ctx.beginPath();
      ctx.moveTo(px(3) + 34, 40); ctx.lineTo(614, 40); ctx.lineTo(614, 480); ctx.stroke(); ctx.setLineDash([]);
      Companion.arrowTo(ctx, 614, 470, 614, 484, COL.cur);
      drawRich(ctx, 'append, repeat', 604, 216, { size: 14, font: 'sans', color: COL.cur, align: 'right' });
    }, { opacity: 0 });
    // Multi-head detail on the right: d = 8 split into tau = 2 heads of width 4.
    const mh = s.custom((ctx, p) => {
      const x0 = 730, y0 = 60, w = 24;
      drawRich(ctx, 'one row of H, d = 8', x0, y0 - 22, { size: 14, font: 'sans', color: C.GREY_B });
      for (let k = 0; k < 8; k++) { ctx.fillStyle = k < 4 ? COL.q : COL.kv; ctx.globalAlpha *= 0.55; ctx.fillRect(x0 + k * w, y0, w - 3, 24); ctx.globalAlpha /= 0.55; }
      if (p.u > 0) {
        Companion.arrowTo(ctx, x0 + 46, y0 + 30, x0 + 30, y0 + 74, C.GREY_B); Companion.arrowTo(ctx, x0 + 146, y0 + 30, x0 + 160, y0 + 74, C.GREY_B);
        ctx.strokeStyle = COL.q; ctx.lineWidth = 1.5; ctx.strokeRect(x0 - 10, y0 + 80, 90, 40); ctx.strokeStyle = COL.kv; ctx.strokeRect(x0 + 110, y0 + 80, 90, 40);
        drawRich(ctx, 'head_{1}', x0 + 35, y0 + 100, { size: 16, color: COL.q, align: 'center' }); drawRich(ctx, 'head_{2}', x0 + 155, y0 + 100, { size: 16, color: COL.kv, align: 'center' });
        drawRich(ctx, 'each head: Att_{qkv} on width d/τ = 4', x0 - 10, y0 + 218, { size: 13, font: 'sans', color: C.GREY_B });
        Companion.arrowTo(ctx, x0 + 35, y0 + 124, x0 + 80, y0 + 170, C.GREY_B); Companion.arrowTo(ctx, x0 + 155, y0 + 124, x0 + 110, y0 + 170, C.GREY_B);
        drawRich(ctx, 'Merge, then W^{head}', x0 + 95, y0 + 188, { size: 15, color: C.GREY_A, align: 'center', font: 'sans' });
      }
    }, { opacity: 0, u: 0 });

    s.step('Four input tokens. Each becomes a vector <span class="c-hh"><b>e</b><sub><i>i</i></sub></span>: its token embedding plus the embedding of its position. Above them sit the blocks; the picture shows one and the stack repeats it <i>L</i> times.', t => {
      t.fadeIn([tok, embArr, emb]).fadeIn([attBox, attLab, ffnBox, ffnLab, brace], { lag: 0.1 });
    });
    s.step('Self-attention is the only place where positions exchange information, and only downward in time: position <i>i</i> reads positions 0 to <i>i</i>. The ten pink links are the ten unmasked entries of a 4 × 4 causal mask.', t => {
      t.draw(links, { dur: 0.5, lag: 0.08 }).fadeIn(links, { dur: 0.2, lag: 0.08 });
    });
    s.step('The FFN works on each position separately, with the same weights at every position. Attention mixes across positions; the FFN transforms each one. Residual connections and layer normalisation wrap both sub-layers (Section 2.2.2).', t => {
      t.fadeIn(ffnArr, { lag: 0.1 });
    });
    s.step('After the last block, position <i>i</i> holds <span class="c-hh"><b>h</b><sub><i>i</i></sub><sup><i>L</i></sup></span>. One matrix <b>W</b><sup><i>o</i></sup> and a softmax turn each into a <span class="c-th">distribution over the vocabulary</span>, the model’s guess for the token at position <i>i</i> + 1. In training, all four are scored at once.', t => {
      t.fadeIn([hArr, hL]).then(0.1).fadeIn([dist, pLab], { lag: 0.1 }).then(0.1).fadeIn(outT, { lag: 0.1 });
    });
    s.step('At inference only the last distribution matters. Its chosen token is appended as a new input, and the whole stack runs again: the autoregressive loop of Scene 1.', t => {
      t.set(dist[3], { pick: 1 }).indicate(outT[3]).fadeIn(loop).then(0.2).fadeIn(newTok);
    });
    s.step('Inside the attention box, <i>τ</i> heads run side by side (2.7–2.11). With <i>d</i> = 8 and <i>τ</i> = 2, each head projects the row into its own width-4 space, attends there, and the outputs are concatenated and mixed by <b>W</b><sup>head</sup>. Different heads can attend to different things at the same cost as one wide head.', t => {
      t.fadeOut([loop, newTok], { dur: 0.3 }).set(dist[3], { pick: -1 }).fadeIn(mh).to(mh, { u: 1 }, { dur: 0.01, delay: 0.5 }).indicate(attBox, { color: COL.q, scale: 1.03 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 4: the next-token loss
  function sceneLoss() {
    const VAR = { x: COL.x, logits: COL.th, targets: COL.y, loss: COL.loss };
    const s = new Scene('#s-loss', { code: { title: 'The loss (2.13), in code', lang: 'py', vars: VAR, lines: [
      ['1', 'logits = model(x[:, :-1])     # positions 0 … m−1'], ['2', 'targets = x[:, 1:]            # the token after each'], ['3', 'loss = cross_entropy(logits, targets)'], ['', '       # mean of −log Pr(target)']] } });
    const words = ['⟨s⟩', 'the', 'cat', 'sat', 'on', 'the', 'mat'], m = 6;
    const p0 = [0.20, 0.05, 0.30, 0.45, 0.60, 0.70], p1 = [0.36, 0.20, 0.65, 0.80, 0.70, 0.90];
    const px = i => 52 + i * 94, cw = 76;
    const inp = range(7).map(i => s.cell(hidden({ x: px(i), y: 420, w: cw, h: 42, text: words[i], font: 'sans', textSize: 17, stroke: COL.x, textColor: COL.x, radius: 6, strokeOpacity: i < m ? 1 : 0.35 })));
    const tgt = range(m).map(i => s.cell(hidden({ x: px(i), y: 40, w: cw, h: 42, text: words[i + 1], font: 'sans', textSize: 17, stroke: COL.y, textColor: COL.y, radius: 6 })));
    const shift = range(m).map(i => arrow(s, { x1: px(i + 1) + cw / 2, y1: 418, x2: px(i) + cw / 2 + 8, y2: 86, color: C.GREY_D, width: 1.2, progress: 0 }));
    const y0 = 330, unit = 210;
    const pb = range(m).map(i => bar(s, { x: px(i) + 14, y0, w: cw - 28, unit, v: p0[i], color: COL.th, label: v => v.toFixed(2), size: 15 }));
    const nl = range(m).map(i => s.text(hidden({ x: px(i) + cw / 2, y: 356, text: '', size: 16, font: 'sans', color: COL.loss, align: 'center' })));
    const nlLab = s.text(hidden({ x: 40, y: 384, text: '−log Pr', size: 14, font: 'sans', color: COL.loss }));
    const pLab = s.text(hidden({ x: 40, y: 104, text: 'Pr_{θ}(next token | prefix)', size: 15, font: 'sans', color: COL.th }));
    const tLab = s.text(hidden({ x: 700, y: 61, text: 'targets: x shifted by one', size: 14, font: 'sans', color: COL.y }));
    const res = s.text(hidden({ x: 700, y: 200, text: '', size: 20, font: 'sans', color: COL.loss }));
    const res2 = s.text(hidden({ x: 700, y: 232, text: '', size: 15, font: 'sans', color: C.GREY_B }));
    const nlog = p => p.map(v => -Math.log(v));
    const L0 = sum(nlog(p0)) / m, L1 = sum(nlog(p1)) / m;
    s.step('One training sequence of seven tokens. The input is all of it but the last token; the targets are all of it but the first. Each position is asked for the token that follows it.',
      { hl: ['1', '2'], tok: ['x', 'targets'] }, t => { t.fadeIn([inp, tgt, tLab]).draw(shift, { dur: 0.6, lag: 0.05 }).fadeIn(shift, { dur: 0.2, lag: 0.05 }); });
    s.step('One forward pass gives six distributions. The bars show the probability each one puts on its actual target: 0.20 on “the” after ⟨s⟩, only 0.05 on “cat” after “the”, which could have been many words.',
      { hl: ['1'], tok: ['logits'] }, t => { t.to(shift, { opacity: 0.25 }, { dur: 0.4 }).fadeIn([pb, pLab], { lag: 0.08 }); });
    s.step(`The loss at each position is −log of that probability: ${nlog(p0).map(v => v.toFixed(2)).join(', ')}. The surprising “cat” costs the most. Their mean, ${L0.toFixed(3)}, is the cross-entropy loss: the negative of (2.13) divided by 6.`,
      { hl: ['3'], tok: ['loss', 'logits', 'targets'], trace: '' }, t => {
        range(m).forEach(i => t.set(nl[i], { text: nlog(p0)[i].toFixed(2) }));
        t.fadeIn([nl, nlLab], { lag: 0.08 }).then(0.2).set(res, { text: `loss = ${L0.toFixed(3)}` }).set(res2, { text: `sum ${sum(nlog(p0)).toFixed(2)} over 6 positions` }).fadeIn([res, res2]);
        t.trace(`${s.v('loss')} = ${sum(nlog(p0)).toFixed(2)} / 6 = ${s.v('loss', L0.toFixed(3))}`);
      });
    s.step(`A gradient step on this loss raises every bar at once, because each target’s log-probability is a term of the sum. After some training: ${p1.map(v => v.toFixed(2)).join(', ')}, and the loss falls to ${L1.toFixed(3)}. Maximising (2.14) and minimising this are the same thing.`,
      { hl: ['3'], tok: ['loss'], trace: '' }, t => {
        range(m).forEach(i => t.to(pb[i], { v: p1[i] }, { dur: 1 }).set(nl[i], { text: nlog(p1)[i].toFixed(2) }, { delay: 0.6 }));
        t.set(res, { text: `loss = ${L1.toFixed(3)}` }, { delay: 0.6 }).set(res2, { text: `sum ${sum(nlog(p1)).toFixed(2)} over 6 positions` }, { delay: 0.6 });
        t.trace(`${s.v('loss')} = ${sum(nlog(p1)).toFixed(2)} / 6 = ${s.v('loss', L1.toFixed(3))}`);
      });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 5: loss on the response only
  function sceneSft() {
    const VAR = { x: COL.x, y: COL.y, labels: C.GREY_A, loss: COL.loss };
    const s = new Scene('#s-sft', { code: { title: 'sft_loss, (2.18)', lang: 'py', vars: VAR, lines: [
      ['1', 'seq = [x, y]'], ['2', 'labels = seq[1:]'], ['3', 'labels[: len(x) − 1] = −100'], ['4', 'loss = cross_entropy(model(seq[:-1]), labels,'], ['', '         ignore_index=−100)']] } });
    const W = ['⟨s⟩', 'Square', 'this', 'number', '.', '2', '.', 'The', 'result', 'is', '4', '.'], nx = 7, N = W.length;
    const pr = [0.30, 0.80, 0.90, 0.60, 0.85];
    const px = i => 20 + i * 78, cw = 72;
    const seq = range(N).map(i => s.cell(hidden({ x: px(i), y: 420, w: cw, h: 40, text: W[i], font: 'sans', textSize: 15, stroke: i < nx ? COL.x : COL.y, textColor: i < nx ? COL.x : COL.y, radius: 6 })));
    const lab = range(N - 1).map(i => s.cell(hidden({ x: px(i), y: 60, w: cw, h: 40, text: W[i + 1], font: 'sans', textSize: 15, stroke: C.GREY_B, textColor: C.GREY_A, radius: 6, fill: COL.loss, fillOpacity: 0 })));
    const shift = range(N - 1).map(i => arrow(s, { x1: px(i + 1) + cw / 2, y1: 418, x2: px(i) + cw / 2 + 6, y2: 104, color: C.GREY_D, width: 1.1, progress: 0 }));
    const braces = s.custom(ctx => {
      const br = (x1, x2, col, t) => { ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(x1, 468); ctx.lineTo(x1, 476); ctx.lineTo(x2, 476); ctx.lineTo(x2, 468); ctx.stroke(); drawRich(ctx, t, (x1 + x2) / 2, 494, { size: 14, font: 'sans', color: col, align: 'center' }); };
      br(px(0), px(nx - 1) + cw, COL.x, 'context (input) x'); br(px(nx), px(N - 1) + cw, COL.y, 'prediction (output) y');
    }, { opacity: 0 });
    const y0 = 320, unit = 170;
    const kept = range(5).map(k => nx - 1 + k);
    const pb = kept.map((i, k) => bar(s, { x: px(i) + 14, y0, w: cw - 28, unit, v: pr[k], color: COL.th, label: v => v.toFixed(2), size: 14 }));
    const nl = kept.map((i, k) => s.text(hidden({ x: px(i) + cw / 2, y: 344, text: (-Math.log(pr[k])).toFixed(2), size: 15, font: 'sans', color: COL.loss, align: 'center' })));
    const res = s.text(hidden({ x: 250, y: 200, text: '', size: 19, font: 'sans', color: COL.loss, align: 'center' }));
    const sftIntro = [
      s.text(hidden({ x: 480, y: 120, text: 'instruction fine-tuning:   ℒ(sample) = −log Pr(y | x)   (2.18)', size: 20, font: 'sans', color: C.WHITE, align: 'center' })),
      s.cell(hidden({ x: px(0), y: 230, w: px(nx - 1) + cw - px(0), h: 52, radius: 8, stroke: COL.x, dash: [5, 4], text: 'prompt x: read by the model, ignored in the loss', font: 'sans', textSize: 15, textColor: COL.x })),
      s.cell(hidden({ x: px(nx), y: 230, w: px(N - 1) + cw - px(nx), h: 52, radius: 8, stroke: COL.y, text: 'response y: scored by the loss', font: 'sans', textSize: 15, textColor: COL.y })),
      arrow(s, { x1: (px(0) + px(nx - 1) + cw) / 2, y1: 416, x2: (px(0) + px(nx - 1) + cw) / 2, y2: 286, color: COL.x }),
      arrow(s, { x1: (px(nx) + px(N - 1) + cw) / 2, y1: 416, x2: (px(nx) + px(N - 1) + cw) / 2, y2: 286, color: COL.y }),
    ];
    const L = sum(pr.map(p => -Math.log(p))) / 5;
    s.step('The book’s example: the context “⟨s⟩ Square this number . 2 .” and the response “The result is 4 .”, as one sequence of twelve tokens, <span class="c-x">input</span> first and <span class="c-y">output</span> after it.',
      { hl: ['1'], tok: ['x', 'y'] }, t => { t.fadeIn([seq, braces, sftIntro], { lag: 0.02 }); });
    s.step('As in pre-training, the labels are the sequence shifted by one: eleven positions, each with the token that follows it.',
      { hl: ['2'], tok: ['labels'] }, t => { t.fadeOut(sftIntro, { dur: 0.25 }).then().fadeIn(lab, { lag: 0.04 }).draw(shift, { dur: 0.5, lag: 0.03 }).fadeIn(shift, { dur: 0.2, lag: 0.03 }); });
    s.step('The first six labels are prompt tokens. They are replaced by −100, which the loss function skips. The model is not trained to predict the user’s question, only its answer.',
      { hl: ['3'], tok: ['labels', 'x'] }, t => {
        range(nx - 1).forEach(i => t.to(lab[i], { text: '−100', textColor: COL.loss, stroke: COL.loss, fillOpacity: 0.18 }, { dur: 0.4, delay: 0.06 * i }));
        kept.forEach(i => t.to(lab[i], { stroke: COL.y, textColor: COL.y }, { dur: 0.4, delay: 0.4 }));
      });
    s.step(`Five labels remain, starting with “The” predicted after the last prompt token. The loss is the mean of their −log probabilities, ${pr.map(p => (-Math.log(p)).toFixed(2)).join(', ')}: ${L.toFixed(3)}. The prompt still passes through the network, because the answer is conditioned on it; it just contributes no loss terms.`,
      { hl: ['4'], tok: ['loss', 'labels'], trace: '' }, t => {
        t.to(shift, { opacity: 0.2 }, { dur: 0.4 }).fadeIn([pb, nl], { lag: 0.08 }).then(0.2).set(res, { text: `loss = ${L.toFixed(3)}, over 5 response tokens` }).fadeIn(res);
        t.trace(`${s.v('loss')} = (${pr.map(p => (-Math.log(p)).toFixed(2)).join(' + ')}) / 5 = ${s.v('loss', L.toFixed(3))}`);
      });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 6: RLHF, Fig. 2.2
  function sceneRlhf() {
    const VAR = { r: COL.r, loss: COL.loss };
    const s = new Scene('#s-rlhf', { code: { title: 'Reward model from a ranking, (2.19)', lang: 'py', vars: VAR, lines: [
      ['1', 'r[k] ← R_ω([x, y_k, ⟨/s⟩])   for each output'], ['2', 'for each pair y_a ≻ y_b in the ranking:'], ['3', '  loss += −log Sigmoid(r[a] − r[b])'], ['4', 'loss ← loss / number of pairs'], ['5', 'ω ← ω − lr · ∇loss']] } });
    const st = ['(a) initial LLM', '(b) human preferences', '(c) reward model', '(d) RL fine-tuning'];
    const tabs = st.map((t, i) => s.cell(hidden({ x: 14 + i * 236, y: 12, w: 224, h: 36, text: t, font: 'sans', textSize: 15, stroke: C.GREY_D, textColor: C.GREY_C, radius: 6 })));
    const grp = [[], [], [], []];
    // (a)
    grp[0].push(block(s, { x: 90, y: 90, w: 380, h: 66, stroke: C.GREY_B, lines: ['Pre-training data', ['How can I get there? … I love the food here …', C.GREY_C]] }));
    grp[0].push(block(s, { x: 90, y: 172, w: 380, h: 66, stroke: C.GREY_B, lines: ['SFT data', ['Write a poem about the weather in London. …', C.GREY_C]] }));
    grp[0].push(arrow(s, { x1: 280, y1: 246, x2: 280, y2: 330, width: 3, color: C.GREY_A }));
    grp[0].push(s.text(hidden({ x: 300, y: 288, text: 'pre-training, then supervised fine-tuning', size: 15, font: 'sans', color: C.GREY_B })));
    grp[0].push(s.cell(hidden({ x: 190, y: 340, w: 180, h: 70, text: 'LLM', font: 'sans', textSize: 24, stroke: COL.th, textColor: COL.th, radius: 8 })));
    // (b)
    const outs = ['switch to an electric vehicle or bicycle', 'adopt a minimalist lifestyle', 'go off-grid, collect rainwater', 'support local farm products'];
    grp[1].push(block(s, { x: 20, y: 70, w: 410, h: 46, stroke: COL.x, color: COL.x, top: 23, lines: ['How can I live a more environmentally friendly life?'] }));
    grp[1].push(arrow(s, { x1: 225, y1: 118, x2: 225, y2: 150, color: C.GREY_B }));
    grp[1].push(s.cell(hidden({ x: 165, y: 152, w: 120, h: 44, text: 'LLM', font: 'sans', textSize: 19, stroke: COL.th, textColor: COL.th, radius: 8 })));
    const ocell = outs.map((o, k) => s.cell(hidden({ x: 20, y: 226 + k * 50, w: 410, h: 40, text: `y_{${k + 1}}: ${o}`, font: 'sans', textSize: 15, stroke: COL.y, textColor: COL.y, radius: 6 })));
    grp[1].push(ocell, arrow(s, { x1: 225, y1: 198, x2: 225, y2: 222, color: C.GREY_B }));
    const rank = s.text(hidden({ x: 225, y: 452, text: 'annotators rank:  y_{1} ≻ y_{4} ≻ y_{2} ≻ y_{3}', size: 19, color: COL.r, align: 'center' }));
    grp[1].push(rank);
    // (c) six pairs with rewards and losses (numbers as in checks/ch02a_numbers.py, part 3)
    const R = { 1: 1.2, 4: 0.7, 2: 0.1, 3: -0.5 }, order = [1, 4, 2, 3];
    const pairs = []; order.forEach((a, i) => order.slice(i + 1).forEach(b => pairs.push([a, b])));
    const pl = pairs.map(([a, b]) => -Math.log(1 / (1 + Math.exp(-(R[a] - R[b])))));
    const rb = order.map((k, i) => bar(s, { x: 50 + i * 90, y0: 300, w: 50, unit: 80, v: R[k], color: COL.r, label: v => f2(v), size: 14 }));
    const rl = order.map((k, i) => s.text(hidden({ x: 75 + i * 90, y: 400, text: `y_{${k}}`, size: 18, color: COL.y, align: 'center' })));
    const rhead = s.text(hidden({ x: 20, y: 90, text: 'reward model scores R_{ω}(x, y_{k})', size: 15, font: 'sans', color: COL.r }));
    const prow = pairs.map(([a, b], i) => s.text(hidden({ x: 440, y: 120 + i * 40, text: `y_{${a}} ≻ y_{${b}}:  −log σ(${f2(R[a] - R[b])}) = ${pl[i].toFixed(3)}`, size: 17, color: C.GREY_A })));
    const pmean = s.text(hidden({ x: 440, y: 120 + 6 * 40 + 10, text: `mean over 6 pairs = ${(sum(pl) / 6).toFixed(3)}`, size: 18, font: 'sans', color: COL.loss }));
    const zero = s.line(hidden({ x1: 40, x2: 400, y1: 300, y2: 300, color: C.GREY_C, width: 1.2 }));
    grp[2].push(rb, rl, rhead, prow, pmean, zero);
    // (d) the RL loop
    grp[3].push(block(s, { x: 30, y: 380, w: 170, h: 52, stroke: COL.x, color: COL.x, top: 26, align: 'center', lines: ['x ∼ 𝒟_{rlft}'] }));
    grp[3].push(s.cell(hidden({ x: 260, y: 372, w: 190, h: 68, text: 'LLM (policy)', font: 'sans', textSize: 19, stroke: COL.th, textColor: COL.th, radius: 8 })));
    grp[3].push(arrow(s, { x1: 202, y1: 406, x2: 256, y2: 406 }));
    grp[3].push(arrow(s, { x1: 355, y1: 368, x2: 355, y2: 312 }), s.text(hidden({ x: 368, y: 340, text: 'sample y ∼ Pr(y | x)', size: 15, font: 'sans', color: COL.y })));
    grp[3].push(s.cell(hidden({ x: 270, y: 250, w: 170, h: 58, text: 'reward model', font: 'sans', textSize: 18, stroke: COL.ref, textColor: COL.ref, radius: 8 })));
    grp[3].push(arrow(s, { x1: 355, y1: 246, x2: 355, y2: 190 }));
    grp[3].push(block(s, { x: 270, y: 132, w: 170, h: 54, stroke: COL.r, color: COL.r, top: 27, align: 'center', lines: ['reward r(x, y)'] }));
    grp[3].push(s.custom(ctx => {
      ctx.strokeStyle = C.GREY_A; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(268, 160); ctx.bezierCurveTo(150, 160, 150, 400, 256, 396); ctx.stroke();
      Companion.arrowTo(ctx, 230, 398, 258, 396, C.GREY_A, 2.5);
      drawRich(ctx, 'RL fine-tuning', 162, 268, { size: 15, font: 'sans', color: C.GREY_A, align: 'right' });
      drawRich(ctx, '(2.22)', 162, 290, { size: 14, font: 'sans', color: C.GREY_B, align: 'right' });
      drawRich(ctx, 'raise the expected reward', 600, 380, { size: 15, font: 'sans', color: C.GREY_B });
      drawRich(ctx, 'of the policy’s own samples', 600, 402, { size: 15, font: 'sans', color: C.GREY_B });
    }, { opacity: 0 }));
    const show = (t, k) => {
      tabs.forEach((c, i) => t.to(c, { stroke: i === k ? COL.cur : C.GREY_D, textColor: i === k ? COL.cur : C.GREY_C }, { dur: 0.3 }));
      if (k) t.fadeOut(grp[k - 1].flat(), { dur: 0.3 }).then();
    };
    s.step('Step (a): the policy starts as an LLM that has been pre-trained and then supervised-fine-tuned on instruction data, as in Section 2.1.3.', { hl: [], tok: [] }, t => {
      t.fadeIn(tabs, { lag: 0.05 }); show(t, 0); t.fadeIn(grp[0], { lag: 0.1 });
    });
    s.step('Step (b): for a user input, the model samples four outputs. Annotators do not score them; they rank them. The book’s ranking puts the electric vehicle first and going off-grid last: <b>y</b><sub>1</sub> ≻ <b>y</b><sub>4</sub> ≻ <b>y</b><sub>2</sub> ≻ <b>y</b><sub>3</sub>.', { hl: [], tok: [] }, t => {
      show(t, 1); t.fadeIn(grp[1].flat().filter(o => o !== rank), { lag: 0.1 }).then(0.2).fadeIn(rank);
    });
    s.step(`Step (c): a reward model gives each output one number. Suppose it scores them ${order.map(k => `y<sub>${k}</sub> ${f2(R[k])}`).join(', ')}. One ranking of four is six ordered pairs, and each pair adds −log Sigmoid of the score difference.`, { hl: ['1', '2'], tok: ['r'], trace: '' }, t => {
      show(t, 2); t.fadeIn([zero, rhead, rl]).fadeIn(rb, { lag: 0.1 }).then(0.2).fadeIn(prow, { lag: 0.15 });
    });
    s.step(`This model already orders every pair correctly, so every term is below log 2 = 0.693. The closest pair, <b>y</b><sub>1</sub> ≻ <b>y</b><sub>4</sub> with a gap of 0.5, costs the most: ${pl[0].toFixed(3)}. The mean, ${(sum(pl) / 6).toFixed(3)}, is what gradient descent on <i>ω</i> lowers, by pushing each gap wider.`, { hl: ['3', '4', '5'], tok: ['loss', 'r'], trace: '' }, t => {
      t.fadeIn(pmean).indicate(prow[0]).trace(`${s.v("loss")} = ${sum(pl).toFixed(3)} / 6 = ${s.v('loss', (sum(pl) / 6).toFixed(3))}`);
    });
    s.step('Step (d): the reward model is frozen and replaces the annotators. The policy samples outputs for inputs from a dataset, the reward model scores them, and reinforcement learning (PPO in practice) adjusts the policy to raise the reward. Double arrows in the book’s figure mark training; here it is the curved one.', { hl: [], tok: [], trace: '' }, t => {
      show(t, 3); t.fadeIn(grp[3], { lag: 0.12 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 7: prompting
  function scenePrompt() {
    const s = new Scene('#s-prompt', { poster: 3 });
    const rowY = r => 18 + r * 128, H = 112;
    const labels = ['zero-shot', 'one-shot (ICL)', 'one-shot CoT', 'zero-shot CoT'];
    const Q = ['Jack has 7 apples. He ate 2 of them', 'for dinner, but then his mom gave him 5', 'more. The next day, Jack gave 3 apples', 'to John. How many apples are left?'];
    const rows = [];
    const ans = [['The answer is 10.', false], ['The answer is 12.', false], ['… 5 + 5 = 10 … 10 − 3 = 7.', true], ['1. 7 − 2 = 5   2. 5 + 5 = 10', true]];
    const demo = [null, ['Tom has 12 marbles … wins 7 …', 'loses 5 … gets 3. How many now?', ['The answer is 17.', C.GREY_A]],
      ['Tom has 12 marbles … now?', ['12 + 7 = 19. 19 − 5 = 14.', C.GREY_A], ['14 + 3 = 17. The answer is 17.', C.GREY_A]], null];
    range(4).forEach(r => {
      const y = rowY(r), g = [];
      g.push(s.text(hidden({ x: 16, y: y + H / 2, text: labels[r], size: 16, font: 'sans', color: C.GREY_A })));
      if (demo[r]) g.push(block(s, { x: 150, y, w: 270, h: H, stroke: COL.x, dash: [5, 4], color: '#8fd5e8', lines: demo[r], size: 14, top: 22, lh: 26 }));
      const qlines = r === 3 ? Q.concat([['Let’s think step by step.', COL.cur]]) : Q;
      g.push(block(s, { x: 432, y, w: 300, h: H, stroke: COL.x, color: COL.x, lines: qlines, size: 13.5, top: 16, lh: r === 3 ? 20 : 22 }));
      const [a, ok] = ans[r];
      g.push(block(s, { x: 744, y, w: 206, h: H, stroke: ok ? COL.y : COL.loss, color: COL.y, lines: r === 3 ? [a, '3. 10 − 3 = 7', '7 apples left.', ['✓', COL.y]] : [a, ['', null], [ok ? '✓ correct' : '✗ wrong: it is 7', ok ? COL.y : COL.loss]], size: 14, top: 20, lh: 22 }));
      rows.push(g);
    });
    const head = [s.text(hidden({ x: 285, y: 10, text: 'demonstration', size: 13, font: 'sans', color: C.GREY_C, align: 'center' })),
      s.text(hidden({ x: 582, y: 10, text: 'the question', size: 13, font: 'sans', color: C.GREY_C, align: 'center' })),
      s.text(hidden({ x: 847, y: 10, text: 'model output (book’s example)', size: 13, font: 'sans', color: C.GREY_C, align: 'center' }))];
    head.forEach(h => { h.p0.y = h.cur.y = 8; });
    s.step('Asked plainly, the model in the book’s example answers 10. The right answer is 7 − 2 + 5 − 3 = 7.', t => { t.fadeIn(head).fadeIn(rows[0], { lag: 0.15 }); });
    s.step('In-context learning: put one solved problem of the same kind in the prompt first. The model imitates the format and still answers wrongly, 12. A demonstration shows what an answer looks like, not how to get it.', t => { t.fadeIn(rows[1], { lag: 0.15 }); });
    s.step('Chain of thought: the demonstration now spells out its steps, 12 + 7 = 19, 19 − 5 = 14, 14 + 3 = 17. The model writes steps for the new problem too, and the steps carry it to 7.', t => { t.fadeIn(rows[2], { lag: 0.15 }); });
    s.step('Zero-shot chain of thought: no demonstration at all, only “Let’s think step by step.” appended. That one sentence is enough to make the model write numbered steps and reach 7. With 0, 1 or a few demonstrations, the same ideas are called zero-, one- and few-shot prompting.', t => { t.fadeIn(rows[3], { lag: 0.15 }); });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 8: LayerNorm and RMSNorm
  function sceneLnorm() {
    const VAR = { h: COL.h, 'μ': C.GREY_A, 'σ': C.MAROON, 'σrms': C.MAROON };
    const s = new Scene('#s-lnorm', { code: { title: '(2.23) and (2.24): gain 1, bias 0, no epsilon', lang: 'py', vars: VAR, lines: [
      ['1', 'μ ← mean(h);   σ ← std(h)'], ['2', 'LNorm(h) ← α·(h − μ)/(σ + ε) + β'], ['3', 'σrms ← sqrt(mean(h²))'], ['4', 'RMSNorm(h) ← α·h/(σrms + ε) + β']] } });
    const h = [2, 4, 6, 12], mu = 6, sd = Math.sqrt(sum(h.map(v => (v - mu) ** 2)) / 4), rms = Math.sqrt(sum(h.map(v => v * v)) / 4);
    const ln = h.map(v => (v - mu) / sd), rn = h.map(v => v / rms);
    const unit = 16, y0 = 300, G = [70, 540];
    const mk = gx => h.map((v, i) => bar(s, { x: gx + i * 90, y0, w: 56, unit, v, color: COL.h, label: x => (Math.abs(x) >= 2 && Number.isInteger(+x.toFixed(3)) ? String(Math.round(x)) : f3(x)), size: 15 }));
    const L = mk(G[0]), Rb = mk(G[1]);
    const axis = G.map(gx => s.line(hidden({ x1: gx - 14, x2: gx + 352, y1: y0, y2: y0, color: C.GREY_C, width: 1.5 })));
    const title = [s.text(hidden({ x: G[0] + 170, y: 40, text: 'LayerNorm (2.23)', size: 20, font: 'sans', color: C.WHITE, align: 'center' })), s.text(hidden({ x: G[1] + 170, y: 40, text: 'RMSNorm (2.24)', size: 20, font: 'sans', color: C.WHITE, align: 'center' }))];
    const muL = s.line(hidden({ x1: G[0] - 14, x2: G[0] + 352, y1: y0 - mu * unit, y2: y0 - mu * unit, color: C.GREY_A, width: 1.5, dash: [6, 5] }));
    const muT = s.text(hidden({ x: G[0] + 356, y: y0 - mu * unit, text: 'μ = 6', size: 16, font: 'sans', color: C.GREY_A }));
    const noteL = s.text(hidden({ x: G[0] + 170, y: 470, text: '', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));
    const noteR = s.text(hidden({ x: G[1] + 170, y: 470, text: '', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));
    const hv = s.text(hidden({ x: 480, y: 510, text: 'h = (2, 4, 6, 12),  d = 4', size: 18, color: COL.h, align: 'center' }));
    s.step('One hidden vector <span class="c-hh"><b>h</b> = (2, 4, 6, 12)</span>, the same on both sides. Its entries are all positive and of very different sizes, the kind of input whose scale drifts during training.', { hl: [], tok: ['h'] }, t => { t.fadeIn([axis, title, L, Rb, hv]); });
    s.step(`LayerNorm first subtracts the mean, μ = 6. The vector is now centred: (−4, −2, 0, 6).`, { hl: ['1'], tok: ['μ', 'h'], trace: '' }, t => {
      t.fadeIn([muL, muT]).then(0.3); L.forEach((b, i) => t.to(b, { v: h[i] - mu }, { dur: 0.8 })); t.fadeOut([muL, muT], { delay: 0.6 });
      t.trace(`${s.v('μ')} = (2 + 4 + 6 + 12)/4 = 6`);
    });
    s.step(`Then it divides by the standard deviation, σ = √((16 + 4 + 0 + 36)/4) = ${sd.toFixed(3)}. The result has mean 0 and standard deviation 1: (${ln.map(f3).join(', ')}). The bars are drawn 6 times taller from here on.`, { hl: ['1', '2'], tok: ['σ', 'h'], trace: '' }, t => {
      L.forEach((b, i) => t.to(b, { v: ln[i], gain: 6 }, { dur: 1 }));
      t.set(noteL, { text: 'mean 0, standard deviation 1' }).fadeIn(noteL);
      t.trace(`${s.v('σ')} = √14 = ${sd.toFixed(3)}`);
    });
    s.step(`RMSNorm skips the centring and divides by the root mean square, σ<sub>rms</sub> = √((4 + 16 + 36 + 144)/4) = √50 = ${rms.toFixed(3)}. The result, (${rn.map(f3).join(', ')}), keeps the signs and the ratios of the entries, and its own root mean square is 1.`, { hl: ['3', '4'], tok: ['σrms', 'h'], trace: '' }, t => {
      Rb.forEach((b, i) => t.to(b, { v: rn[i], gain: 6 }, { dur: 1 }));
      t.set(noteR, { text: 'root mean square 1, mean not 0' }).fadeIn(noteR);
      t.trace(`${s.v('σrms')} = √50 = ${rms.toFixed(3)}`);
    });
    s.step('Both then apply a learned gain <i>α</i> and bias <i>β</i> per entry; LLaMA-style models drop <i>β</i>. RMSNorm needs one reduction over the vector instead of two, and models trained with it match LayerNorm’s quality (Zhang and Sennrich, 2019).', { hl: ['2', '4'], tok: [], trace: '' }, t => { t.indicate(title); });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 9: where the norm goes
  function sceneWiring() {
    const s = new Scene('#s-wiring');
    const cols = [{ cx: 160, kind: 'post', title: 'post-norm (2.4)' }, { cx: 480, kind: 'pre', title: 'pre-norm (usual)' }, { cx: 800, kind: 'printed', title: '(2.5) as printed' }];
    const parts = cols.map(c => {
      const sx = c.cx - 70, bx = c.cx + 60, plusY = 170;
      const g = {};
      g.title = s.text(hidden({ x: c.cx, y: 22, text: c.title, size: 19, font: 'sans', color: C.WHITE, align: 'center' }));
      g.formula = s.text(hidden({ x: c.cx, y: 520, text: c.kind === 'post' ? 'LNorm(F(x) + x)' : c.kind === 'pre' ? 'F(LNorm(x)) + x' : 'LNorm(F(x)) + x', size: 17, color: C.GREY_A, align: 'center' }));
      g.stream = s.custom((ctx, p) => {
        ctx.strokeStyle = p.color; ctx.lineWidth = p.w; ctx.beginPath(); ctx.moveTo(sx, 480); ctx.lineTo(sx, c.kind === 'post' ? 128 : 62); ctx.stroke();
        if (c.kind === 'post') { ctx.beginPath(); ctx.moveTo(sx, 82); ctx.lineTo(sx, 62); ctx.stroke(); }
        Companion.arrowTo(ctx, sx, 70, sx, 50, p.color, p.w);
        ctx.strokeStyle = COL.h; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(sx, 440); ctx.lineTo(bx, 440); ctx.lineTo(bx, plusY); ctx.lineTo(sx + 14, plusY); ctx.stroke();
        Companion.arrowTo(ctx, sx + 30, plusY, sx + 14, plusY, COL.h, 2);
        ctx.fillStyle = C.BG; ctx.strokeStyle = C.WHITE; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(sx, plusY, 13, 0, 7); ctx.fill(); ctx.stroke();
        drawRich(ctx, '+', sx, plusY, { size: 22, font: 'sans', color: C.WHITE, align: 'center' });
        drawRich(ctx, 'x', sx - 14, 470, { size: 20, color: COL.h, align: 'right' });
      }, { opacity: 0, color: COL.h, w: 3 });
      g.F = s.cell(hidden({ x: bx - 40, y: 270, w: 80, h: 52, text: 'F', textSize: 24, stroke: COL.q, textColor: COL.q, fill: C.BG, fillOpacity: 1, radius: 6 }));
      const lnPos = c.kind === 'post' ? { x: sx - 40, y: 84, w: 80, h: 44 } : c.kind === 'pre' ? { x: bx - 40, y: 360, w: 80, h: 44 } : { x: bx - 40, y: 196, w: 80, h: 44 };
      g.LN = s.cell(hidden(Object.assign(lnPos, { text: 'LNorm', font: 'sans', textSize: 16, stroke: C.GREY_A, textColor: C.GREY_A, fill: C.BG, fillOpacity: 1, radius: 6 })));
      g.note = s.text(hidden({ x: c.cx, y: 494 - 24, text: '', size: 14, font: 'sans', color: C.GREY_B, align: 'center' }));
      return g;
    });
    const all = parts.flatMap(g => [g.title, g.stream, g.F, g.LN, g.formula]);
    s.step('One sub-layer <i>F</i> (attention or FFN) with its residual connection, wired three ways. The thick lavender line is the residual stream: what is passed from block to block. The thin line is the branch through <i>F</i>.', t => { t.fadeIn(all, { lag: 0.04 }); });
    s.step('Post-norm, the original Transformer’s wiring: the norm sits <em>on the stream</em>, after the addition. Every block’s output is renormalised, so the stream keeps a fixed scale, but the signal from the input to the output, and the gradient back, passes through one norm per sub-layer: 2<i>L</i> of them in a deep model.', t => {
      t.to(parts[0].stream, { color: COL.cur }, { dur: 0.4 }).indicate(parts[0].LN).set(parts[0].note, { text: '' });
    });
    s.step('Pre-norm, as GPT-2 and LLaMA use it: the norm sits <em>on the branch</em>, before <i>F</i>. The stream itself is never normalised, so there is a clean identity path from the first block to the last: the output is the input plus a sum of every sub-layer’s contribution. Gradients reach early layers undiminished. The price: the stream grows with depth, and a final norm is needed before the output layer.', t => {
      t.to(parts[0].stream, { color: COL.h }, { dur: 0.3 }).to(parts[1].stream, { color: COL.cur }, { dur: 0.4 }).indicate(parts[1].LN);
    });
    s.step('The book’s (2.5) as printed puts the norm on the branch <em>after</em> <i>F</i>. The identity path is clean, as in pre-norm, and each sub-layer adds a vector of fixed size, so no single block can blow up the stream. <i>F</i> itself sees an unnormalised input. Swin Transformer V2 and OLMo 2 use this arrangement.', t => {
      t.to(parts[1].stream, { color: COL.h }, { dur: 0.3 }).to(parts[2].stream, { color: COL.cur }, { dur: 0.4 }).indicate(parts[2].LN);
    });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 10: data and tensor parallelism
  function sceneDp() {
    const VAR = { 'θ': COL.th, g: COL.loss, lr: C.GREY_A };
    const s = new Scene('#s-dp', { code: { title: 'Data parallelism, (2.32)–(2.33)', lang: 'py', vars: VAR, lines: [
      ['1', 'on worker k:  g_k ← ∂L(D^k)/∂θ'], ['2', 'g ← g_1 + … + g_N          # all-reduce'], ['3', 'θ ← θ − lr · g              # (2.32), on every worker']] } });
    const xs = [1, 2, 3, 4], ys = [2, 3, 7, 8], th = 1, g = xs.map((x, i) => 2 * (th * x - ys[i]) * x);
    const rowY = i => 96 + i * 58 + (i >= 2 ? 28 : 0);
    const W1 = '#3d7f91', W2 = '#8a6a2a';
    const hdr = s.text(hidden({ x: 40, y: 58, text: 'sample   x    y     ∂(θx − y)²/∂θ at θ = 1', size: 15, font: 'sans', color: C.GREY_C }));
    const rows = xs.map((x, i) => s.text(hidden({ x: 60, y: rowY(i) + 18, text: `${i + 1}          ${x}    ${ys[i]}`, size: 17, font: 'sans', color: COL.x })));
    const gT = g.map((v, i) => s.text(hidden({ x: 290, y: rowY(i) + 18, text: `2(${x2(xs[i])} − ${ys[i]})·${xs[i]} = ${String(v).replace('-', '−')}`, size: 17, font: 'sans', color: COL.loss })));
    function x2(x) { return String(x); }
    const wk = [0, 1].map(k => s.cell(hidden({ x: 28, y: rowY(2 * k) - 6, w: 432, h: 104, stroke: k ? W2 : W1, radius: 8, lineWidth: 2 })));
    const wkL = [0, 1].map(k => s.text(hidden({ x: 472, y: rowY(2 * k) + 44, text: `worker ${k + 1}`, size: 15, font: 'sans', color: k ? '#d9b46a' : '#7fc6d8' })));
    const wsum = [0, 1].map(k => s.text(hidden({ x: 472, y: rowY(2 * k) + 70, text: `g_{${k + 1}} = ${String(g[2 * k] + g[2 * k + 1]).replace('-', '−')}`, size: 18, color: COL.loss })));
    const dpIntro = block(s, { x: 490, y: 120, w: 420, h: 140, stroke: COL.th, lines: [
      ['minibatch 𝒟_{mini}: four (x, y) samples', C.WHITE],
      ['loss  L_{θ}(𝒟_{mini}) = Σ_{i=1}^{4} (θx_{i} − y_{i})^{2}', COL.loss],
      ['start at θ = 1,  learning rate lr = 0.01', COL.th],
      ['split the batch across workers → sum gradients', C.GREY_B],
    ], size: 16, top: 28, lh: 28 });
    const red = s.cell(hidden({ x: 120, y: 384, w: 330, h: 48, text: `all-reduce:  g = −6 + (−56) = ${String(sum(g)).replace('-', '−')}`, font: 'sans', textSize: 17, stroke: COL.loss, textColor: COL.loss, radius: 8 }));
    const upd = s.text(hidden({ x: 120, y: 470, text: `θ ← 1 − 0.01 × (−62) = ${(th - 0.01 * sum(g)).toFixed(2)}, on both workers`, size: 18, font: 'sans', color: COL.th }));
    // Tensor parallel: h (1 x 4) times W_h (4 x 6), split into two 4 x 3 column blocks.
    const tx = 560, cs = 26;
    const hcells = range(4).map(j => s.cell(hidden({ x: tx + j * cs, y: 250, w: cs - 3, h: cs - 3, stroke: COL.h, fill: COL.h, fillOpacity: 0.35 })));
    const Wc = range(4).map(r => range(6).map(c => s.cell(hidden({ x: tx + 140 + c * cs + (c >= 3 ? 12 : 0), y: 200 + r * cs, w: cs - 3, h: cs - 3, stroke: c < 3 ? W1 : W2, fill: c < 3 ? W1 : W2, fillOpacity: 0.5 }))));
    const out = range(6).map(c => s.cell(hidden({ x: tx + 140 + c * cs + (c >= 3 ? 12 : 0), y: 340, w: cs - 3, h: cs - 3, stroke: c < 3 ? W1 : W2, fill: COL.h, fillOpacity: 0.35 })));
    const tlab = [s.text(hidden({ x: tx + 50, y: 228, text: 'h', size: 20, color: COL.h, align: 'center' })), s.text(hidden({ x: tx + 225, y: 182, text: 'W_{h} = [W_{h}^{1}  W_{h}^{2}]', size: 18, color: C.GREY_A, align: 'center' })),
      s.text(hidden({ x: tx + 225, y: 388, text: '[hW_{h}^{1}  hW_{h}^{2}]  (2.35)', size: 18, color: COL.h, align: 'center' })), s.text(hidden({ x: tx + 225, y: 430, text: 'device 1: left block · device 2: right block', size: 14, font: 'sans', color: C.GREY_B, align: 'center' })),
      s.text(hidden({ x: tx + 120, y: 262, text: '×', size: 22, font: 'sans', color: C.GREY_A, align: 'center' })), s.text(hidden({ x: tx + 225, y: 70, text: 'tensor parallelism, M = 2', size: 17, font: 'sans', color: C.WHITE, align: 'center' }))];
    s.step('A model with one parameter <span class="c-th"><i>θ</i> = 1</span>, a squared-error loss summed over a minibatch of four samples. One step of (2.32) needs the gradient over all four.', { hl: [], tok: ['θ'] }, t => { t.fadeIn([hdr, rows, dpIntro]); });
    s.step('Data parallelism gives each of two workers a copy of <i>θ</i> and half of the minibatch.', { hl: [], tok: [] }, t => { t.fadeOut(dpIntro, { dur: 0.25 }).then().fadeIn([wk, wkL], { lag: 0.2 }); });
    s.step('Each worker differentiates its own samples’ loss: −2 and −4 on worker 1, −24 and −32 on worker 2. Nothing needs to be shared yet.', { hl: ['1'], tok: ['g', 'θ'], trace: '' }, t => {
      t.fadeIn(gT, { lag: 0.15 }).then(0.2).fadeIn(wsum, { lag: 0.2 }).trace(`${s.v('g', 'g_1')} = −6, ${s.v('g', 'g_2')} = −56`);
    });
    s.step('Because the loss is a sum over samples, the full gradient is the sum of the workers’ gradients (2.33): −62, exactly what one device would compute from all four samples. Adding across workers is the all-reduce, the one communication per step.', { hl: ['2'], tok: ['g'], trace: '' }, t => {
      t.fadeIn(red).trace(`${s.v('g')} = −6 + (−56) = ${s.v('g', '−62')}`);
    });
    s.step('Every worker applies the same update and stays in sync: with <i>lr</i> = 0.01, <i>θ</i> becomes 1.62.', { hl: ['3'], tok: ['θ', 'g', 'lr'], trace: '' }, t => {
      t.fadeIn(upd).trace(`${s.v('θ')} ← 1 − ${s.v('lr', '0.01')} × (${s.v('g', '−62')}) = ${s.v('θ', '1.62')}`);
    });
    s.step('Tensor parallelism splits a matrix instead of the batch. The FFN’s <b>W</b><sub><i>h</i></sub> (here 4 × 6) is cut into two column blocks on two devices. Each device multiplies the same <span class="c-hh"><b>h</b></span> by its own block.', { hl: [], tok: [], trace: '' }, t => {
      t.fadeIn([hcells, tlab.slice(0, 2), tlab[4], tlab[5]]).fadeIn(Wc.flat(), { lag: 0.01 });
    });
    s.step('The two halves of the result side by side are exactly <b>hW</b><sub><i>h</i></sub> (2.35). Neither device ever held the whole matrix, which is the point when a layer does not fit on one GPU.', { hl: [], tok: [] }, t => {
      t.fadeIn(out, { lag: 0.06 }).fadeIn(tlab.slice(2, 4));
    });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 11: model and pipeline parallelism
  function scenePipe() {
    const s = new Scene('#s-pipe');
    const Lw = 4, x0 = 120, slotW = 68, rowH = 54, top = 70;
    const RY = w => top + (Lw - 1 - w) * (rowH + 8);    // worker 1 at the bottom, as in the book
    const labels = range(Lw).map(w => s.text(hidden({ x: x0 - 14, y: RY(w) + rowH / 2, text: `worker ${w + 1}`, size: 15, font: 'sans', color: C.GREY_A, align: 'right' })));
    const frame = s.custom((ctx, p) => {
      ctx.strokeStyle = '#1d2029'; ctx.lineWidth = 1;
      for (let w = 0; w < Lw; w++) { ctx.fillStyle = '#0d0f14'; ctx.fillRect(x0, RY(w), slotW * p.n, rowH); }
      for (let k = 0; k <= p.n; k++) { ctx.beginPath(); ctx.moveTo(x0 + k * slotW, top - 6); ctx.lineTo(x0 + k * slotW, RY(0) + rowH + 6); ctx.stroke(); }
      drawRich(ctx, 'time →', x0 + slotW * p.n, RY(0) + rowH + 22, { size: 14, font: 'sans', color: C.GREY_C, align: 'right' });
    }, { opacity: 0, n: 8 });
    const box = (w, slot, fw, lab) => s.cell(hidden({ x: x0 + slot * slotW + 3, y: RY(w) + 4, w: slotW - 6, h: rowH - 8, text: lab, textSize: 15, stroke: fw ? COL.h : COL.loss, textColor: C.WHITE, fill: fw ? COL.h : COL.loss, fillOpacity: 0.45, radius: 4 }));
    const mp = [];
    range(Lw).forEach(w => { mp.push(box(w, w, true, `B_{${w + 1}}↑`)); mp.push(box(w, 2 * Lw - 1 - w, false, `B_{${w + 1}}↓`)); });
    const k = 3, T = 2 * (k + Lw - 1), pp = [];
    range(Lw).forEach(w => range(k).forEach(j => { pp.push(box(w, w + j, true, `B_{${w + 1},${j + 1}}`)); pp.push(box(w, T - 1 - w - (k - 1) + j, false, `B_{${w + 1},${j + 1}}`)); }));
    const note = s.text(hidden({ x: 480, y: 400, text: '', size: 18, font: 'sans', color: C.WHITE, align: 'center' }));
    const note2 = s.text(hidden({ x: 480, y: 436, text: '', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));
    const leg = s.text(hidden({ x: 480, y: 500, text: 'lavender: forward pass of a block   ·   red: backward pass   ·   dark: idle', size: 14, font: 'sans', color: C.GREY_C, align: 'center' }));
    s.step('Model parallelism with four workers, one block each (the book’s first timeline). The forward pass climbs from worker 1 to worker 4; the backward pass comes back down.', t => {
      t.fadeIn([labels, frame, leg]).fadeIn(mp.filter((_, i) => i % 2 === 0), { lag: 0.25 }).then(0.1).fadeIn(mp.filter((_, i) => i % 2 === 1).reverse(), { lag: 0.25 });
    });
    s.step('Count the slots: 4 workers × 8 time slots = 32, of which 8 do work. Each worker is idle 75% of the time, waiting for its neighbour.', t => {
      t.set(note, { text: 'busy 8 of 32 worker-slots: 75% idle' }).fadeIn(note);
    });
    s.step('Pipeline parallelism splits the batch into three micro-batches. Worker 1 starts micro-batch 2 as soon as it hands micro-batch 1 up. The same work for three micro-batches now takes 12 slots instead of 3 × 8 = 24.', t => {
      t.fadeOut([mp, note], { dur: 0.3 }).then().to(frame, { n: T }, { dur: 0.6 }).fadeIn(pp.filter((_, i) => i % 2 === 0), { lag: 0.06 }).then(0.1).fadeIn(pp.filter((_, i) => i % 2 === 1), { lag: 0.06 });
    });
    s.step('Idle slots: 48 − 24 = 24, so 50%. The two triangles of idle time are the <b>bubble</b>. With <i>L</i> stages and <i>k</i> micro-batches it is a fraction (<i>L</i> − 1)/(<i>k</i> + <i>L</i> − 1) of the time: 3/6 here, 3/15 = 20% with 12 micro-batches. The figure below lets you vary both.', t => {
      t.set(note, { text: 'busy 24 of 48 worker-slots: 50% idle', y: 410 }).set(note2, { text: 'bubble fraction (L − 1)/(k + L − 1) = 3/6' }).fadeIn([note, note2]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 12: scaling laws
  function sceneScale() {
    const s = new Scene('#s-scale');
    const lg = Math.log10;
    const A = axes(s, { x: 110, y: 50, w: 760, h: 380, xr: [3, 11], yr: [lg(1.3), lg(8)], xticks: [3, 5, 7, 9, 11], yticks: [1.5, 2, 3, 4, 6, 8].map(lg),
      xfmt: v => `10^{${v}}`, yfmt: v => String(+(10 ** v).toFixed(1)), ylabel: 'test loss (log scale)', size: 15 });
    const xl1 = s.text(hidden({ x: 490, y: 470, text: 'number of parameters N (log scale)', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));
    const kap = N => (N / 8.8e13) ** -0.076;
    const chi = N => 1.69 + 406.4 / N ** 0.34;
    const c1 = A.curve(x => lg(kap(10 ** x)), { color: COL.th, width: 3 });
    const c2 = A.curve(x => lg(chi(10 ** x)), { color: C.GREEN, width: 3 });
    const floor = A.hline(lg(1.69), { color: C.GREY_C, dash: [6, 5], label: 'floor ε∞ = 1.69', labelX: 122 });
    const pts = [5, 7, 9].map(e => A.dot({ vx: e, vy: lg(kap(10 ** e)), color: COL.cur, r: 6 }));
    const plab = [5, 7, 9].map(e => s.text(hidden({ x: A.X(e) + 10, y: A.Y(lg(kap(10 ** e))) - 18, text: `L(10^{${e}}) = ${kap(10 ** e).toFixed(2)}`, size: 15, font: 'sans', color: COL.cur })));
    const lab1 = s.text(hidden({ x: A.X(3.3), y: A.Y(lg(kap(10 ** 3.3))) + 112, text: 'Kaplan: (N / 8.8·10^{13})^{−0.076}', size: 16, font: 'sans', color: COL.th }));
    const lab2 = s.text(hidden({ x: A.X(6.6), y: A.Y(lg(chi(10 ** 6.6))) - 26, text: '1.69 + 406.4 / N^{0.34}', size: 16, font: 'sans', color: C.GREEN }));
    // Fig. 2.3: three phases, against dataset size (a generic curve with the shape Hestness et al. describe).
    const hest = x => 1.8 + 4.2 / (1 + (10 ** x / 1e5)) ** 0.5;
    const c3 = A.curve(x => lg(hest(x)), { color: C.BLUE, width: 3 });
    const sep = [5.0, 8.6].map(v => A.vline(v, { color: C.GREY_C, dash: [4, 5] }));
    const phase = [['slow', 4], ['power law', 6.8], ['irreducible error', 9.8]].map(([t, x]) => s.text(hidden({ x: A.X(x), y: 70, text: t, size: 16, font: 'sans', color: C.BLUE, align: 'center' })));
    const xl2 = s.text(hidden({ x: 490, y: 470, text: 'now: training data size D (log scale), illustrative curve', size: 16, font: 'sans', color: C.BLUE, align: 'center' }));
    s.step('Kaplan et al.’s law (2.36) for model size, ℒ(<i>N</i>) = (<i>N</i> / 8.8 × 10¹³)<sup>−0.076</sup>. On log-log axes a power law is a straight line, with slope equal to the exponent.', t => {
      t.fadeIn([A.frame, xl1]).fadeIn(c1, { dur: 0.2 }).to(c1, { u: 1 }, { dur: 1.4 }).fadeIn(lab1);
    });
    s.step(`Three points on it: ${[5, 7, 9].map(e => kap(10 ** e).toFixed(2)).join(', ')} at 10⁵, 10⁷ and 10⁹ parameters. Each factor of 100 in size multiplies the loss by the same 100<sup>−0.076</sup> = ${(100 ** -0.076).toFixed(3)}. A pure power law never stops falling.`, t => {
      t.fadeIn(pts, { lag: 0.2 }).fadeIn(plab, { lag: 0.2 });
    });
    s.step('Real losses cannot fall below the entropy of the text itself. (2.37) adds a floor ε<sub>∞</sub>. With Chinchilla’s constants for the model-size term (2.39), the curve bends toward 1.69: from 10¹⁰ parameters on, most of the remaining loss is the floor.', t => {
      t.fadeOut([pts, plab], { dur: 0.3 }).fadeIn(floor).fadeIn(c2, { dur: 0.2 }).to(c2, { u: 1 }, { dur: 1.4 }).fadeIn(lab2);
    });
    s.step('Against data size, Hestness et al. (2017) describe three phases, the book’s Fig. 2.3: a slow start while there is too little data to learn much, a power-law middle, and a flattening at the irreducible error. The curve here has that shape; the measured figure below shows the first two phases on real runs.', t => {
      t.fadeOut([c1, c2, lab1, lab2, floor, xl1], { dur: 0.4 }).then().fadeIn(c3, { dur: 0.2 }).to(c3, { u: 1 }, { dur: 1.6 }).fadeIn([sep, phase, xl2], { lag: 0.1 });
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch02a]', fn.name, e); } };
  [sceneChain, sceneAttn, sceneStack, sceneLoss, sceneSft, sceneRlhf, scenePrompt, sceneLnorm, sceneWiring, sceneDp, scenePipe, sceneScale].forEach(run);
})();
