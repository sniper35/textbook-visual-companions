/* Xiao & Zhu, Sections 3.3-3.4 (learning to prompt) — scenes. Interactive and measured figures are in ch03c-widgets.js.
 * Measured numbers come from window.CH03C (assets/ch03c-data.js, written by checks/ch03c_*.py). */
(function () {
  'use strict';
  const { Scene, C, drawRich, arrowTo } = Companion;
  const D = window.CH03C || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const fmt = n => Math.round(n).toLocaleString('en-US');

  // The book's colour key.
  const K = { x: C.BLUE, y: C.GREEN, th: C.TEAL, fz: C.MAROON_A, h: C.PURPLE_A, kv: C.ORANGE, r: C.GOLD, del: C.RED, cur: C.YELLOW_D,
    frozen: '#2a2d36', frozenLine: C.GREY_C, grad: C.PURPLE };
  const sm = xs => { const m = Math.max(...xs), e = xs.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); };

  // A box drawn as a frozen (grey) or trained (teal) component, with a label.
  const box = (s, p) => s.cell(hidden(Object.assign({ fill: K.frozen, fillOpacity: 1, stroke: K.frozenLine, radius: 6, font: 'sans', textSize: 17, textColor: C.GREY_A }, p)));
  const tokCell = (s, p) => s.cell(hidden(Object.assign({ w: 70, h: 34, radius: 5, font: 'mono', textSize: 15, stroke: K.x, textColor: K.x, fill: K.x, fillOpacity: 0.12 }, p)));
  // A small horizontal arrow / vertical arrow as a custom object (so it can fade).
  const arrow = (s, x1, y1, x2, y2, color = C.GREY_B, w = 2) => s.custom(ctx => arrowTo(ctx, x1, y1, x2, y2, color, w, 8), { opacity: 0 });

  // ------------------------------------------------------------------ scene 1: three ways
  function sceneThree() {
    const s = new Scene('#s-three', { height: 470, poster: 3 });
    const S = D.search;
    const y0 = 40;
    const lab = (y, t) => s.text(hidden({ x: 24, y, text: t, size: 15, font: 'sans', color: C.GREY_B }));
    const head = lab(y0 + 17, 'by hand');
    const c = tokCell(s, { x: 150, y: y0, w: 240, text: 'reverse the letters' });
    const z = tokCell(s, { x: 400, y: y0, w: 90, text: ':cafe>' });
    const a1 = arrow(s, 500, y0 + 17, 548, y0 + 17);
    const model = box(s, { x: 556, y: y0 - 4, w: 200, h: 42, text: 'LLM  θ  (frozen)' });
    const a2 = arrow(s, 762, y0 + 17, 808, y0 + 17);
    const y = s.cell(hidden({ x: 816, y: y0, w: 90, h: 34, radius: 5, font: 'mono', textSize: 15, stroke: K.y, textColor: K.y, fill: K.y, fillOpacity: 0.12, text: 'efac.' }));
    const rows = [{ y: 150, t: '3.3.1  search' }, { y: 270, t: '3.3.2  vectors' }, { y: 390, t: '3.3.3  shorter' }];
    const rowLab = rows.map(r => lab(r.y + 17, r.t));
    const rowZ = rows.map(r => tokCell(s, { x: 400, y: r.y, w: 90, text: ':cafe>' }));
    const rowM = rows.map(r => [arrow(s, 500, r.y + 17, 548, r.y + 17), box(s, { x: 556, y: r.y - 4, w: 200, h: 42, text: 'same frozen LLM' }), arrow(s, 762, r.y + 17, 808, r.y + 17),
      s.cell(hidden({ x: 816, y: r.y, w: 90, h: 34, radius: 5, font: 'mono', textSize: 15, stroke: K.y, textColor: K.y, fill: K.y, fillOpacity: 0.12, text: 'efac.' }))]);
    // Row 1: candidates with their measured scores (per-token probability of the right answer), if the search ran.
    let cands = [['copy it', 0.1], ['write it backwards', 0.9], ['reverse it', 1.0]];
    if (S && S.rounds) {
      const all = S.rounds.flat(), byP = {};
      all.forEach(r => { byP[r.prompt] = r.score; });
      const init = S.rounds[0].slice(0, 2).reverse();
      cands = [[init[0].prompt, Math.exp(init[0].score)], [init[1].prompt, Math.exp(init[1].score)], [S.best, Math.exp(S.best_score)]];
    }
    // A candidate: the prompt on the left, its measured score on the right, and a gold bar along the bottom edge.
    const cy = i => rows[0].y - 46 + i * 40, CW = 240;
    const candCells = cands.map((cd, i) => s.custom(ctx => {
      ctx.strokeStyle = K.x; ctx.lineWidth = 1.5; ctx.fillStyle = 'rgba(88,196,221,0.12)';
      ctx.beginPath(); ctx.roundRect(150, cy(i), CW, 32, 5); ctx.fill(); ctx.stroke();
      drawRich(ctx, cd[0], 160, cy(i) + 16, { size: 14, font: 'mono', color: K.x });
    }, { opacity: 0 }));
    const candBars = cands.map((cd, i) => s.custom((ctx, p) => {
      ctx.fillStyle = K.r; ctx.fillRect(151, cy(i) + 27, Math.max(1, (CW - 2) * p.u * cd[1]), 4);
      drawRich(ctx, (cd[1] < 0.1 ? cd[1].toFixed(3) : cd[1].toFixed(2)), 150 + CW - 8, cy(i) + 15, { size: 13, font: 'sans', color: K.r, align: 'right' });
    }, { u: 0, opacity: 0 }));
    // Row 2: four trained vectors in place of c.
    const vecs = range(4).map(i => s.cell(hidden({ x: 150 + i * 60, y: rows[1].y, w: 50, h: 34, radius: 5, font: 'math', textSize: 17, stroke: K.th, textColor: K.th, fill: K.th, fillOpacity: 0.18, text: `p_{${i}}` })));
    // Row 3: the instruction with words struck out.
    const words = [['reverse', 0], ['the', 1], ['letters', 1]];
    let wx = 150;
    const wcells = words.map(([w, del]) => { const wd = 18 + w.length * 9.5; const ce = tokCell(s, { x: wx, y: rows[2].y, w: wd, text: w }); wx += wd + 6; ce.del = del; return ce; });
    const strikes = wcells.filter(c2 => c2.del).map(c2 => s.line(hidden({ x1: c2.p0.x + 4, x2: c2.p0.x + c2.p0.w - 4, y1: rows[2].y + 17, y2: rows[2].y + 17, color: K.del, width: 2.5, progress: 0 })));

    s.step('A prompt is an instruction <b>c</b> and a user input <b>z</b>. A frozen model reads both and writes the output. In everything before this section a person wrote <b>c</b>. The next three steps fill in the three alternatives this section develops.', t => {
      t.fadeIn([head, c, z, a1, model, a2, y]).then(0.2).fadeIn(rowLab, { lag: 0.15 });
    });
    s.step(`<b>Search.</b> Keep a pool of candidate instructions, score each one by how well the model does with it on validation examples, keep the best and make new candidates from them. The gold numbers are measured, from the run in Scene 2: the probability per token that the model gives the right answer. “${cands[0][0]}” and “${cands[1][0]}” were in the starting pool, “${cands[2][0]}” is where the search ended.`, t => {
      t.fadeIn([rowZ[0], rowM[0]]).fadeIn(candCells, { lag: 0.15 }).then(0.1);
      t.fadeIn(candBars, { lag: 0.15 }).to(candBars, { u: 1 }, { dur: 0.8, lag: 0.15 });
    });
    s.step('<b>Vectors.</b> Replace the words by a few vectors <span class="k-th"><b>p</b></span> that sit where token embeddings would, and train only those vectors by gradient descent. The model is not changed at all.', t => {
      t.fadeIn([rowZ[1], rowM[1]]).fadeIn(vecs, { lag: 0.12 });
    });
    s.step('<b>Shorter.</b> Keep words, but delete those that add little. Here two of three words go. Section 3.3.3 lets a small language model decide which.', t => {
      t.fadeIn([rowZ[2], rowM[2]]).fadeIn(wcells, { lag: 0.12 }).then(0.2).fadeIn(strikes, { dur: 0.1 }).draw(strikes, { dur: 0.5, lag: 0.2 });
      t.to(wcells.filter(c2 => c2.del), { textColor: K.del, stroke: K.del }, { dur: 0.4, delay: 0.5 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the measured search loop
  function sceneSearch() {
    const S = D.search;
    const el = document.querySelector('#s-search');
    if (!S || !S.rounds) { if (el) { const p = document.createElement('p'); p.className = 'caption'; p.textContent = 'The data for this scene (data/ch03c-search.json) is missing.'; el.appendChild(p); } return; }
    const VAR = { C: K.x, 'C′': K.y, score: K.r, f: K.fz };
    const R = S.rounds, keep = S.keep || 4, per = S.per || 4;
    const s = new Scene('#s-search', { code: { title: 'Prompt search (Zhou et al., 2023c, as in the book)', lang: 'py', vars: VAR, lines: [
      ['1', 'C ← 6 initial prompts'],
      ['2', `repeat ${R.length} times:`],
      ['3', '  score[c] ← log Pr(y | c, z) on D_val'],
      ['', '                 for c in C'],
      ['4', `  C ← best ${keep} of C              # prune`],
      ['5', `  C′ ← Expand(C, f)            # ${per} edits each`],
      ['6', '  C ← C + C′'],
      ['7', 'return the best c ever scored'],
    ] } });
    const rowH = 22, top = 66, X0 = 24, BX = 430, BW = 330;
    const score = {}; R.flat().forEach(r => { score[r.prompt] = r.score; });
    const mix = (a, b, u) => { const h = v => [1, 3, 5].map(i => parseInt(v.slice(i, i + 2), 16)); const x = h(a), y = h(b); return '#' + x.map((v, i) => Math.round(v + (y[i] - v) * u).toString(16).padStart(2, '0')).join(''); };
    // One row object per distinct prompt. Props: y (stage), u (bar grown 0..1), red, green (colour mix), opacity.
    const rows = {};
    const rowFor = prompt => {
      if (rows[prompt]) return rows[prompt];
      const sc = score[prompt], pr = Math.exp(sc);
      rows[prompt] = s.custom((ctx, p) => {
        const col = p.red > 0 ? mix(K.x, K.del, p.red) : mix(K.x, K.y, p.green);
        drawRich(ctx, prompt, X0, p.y, { size: 15, font: 'mono', color: col });
        if (p.u > 0) {
          ctx.fillStyle = p.red > 0 ? mix(K.r, K.del, p.red) : K.r;
          ctx.globalAlpha *= 0.85; ctx.fillRect(BX, p.y - 7, Math.max(1.5, BW * pr * p.u), 14); ctx.globalAlpha /= 0.85;
          if (p.u > 0.95) drawRich(ctx, f2(sc), BX + Math.max(1.5, BW * pr) + 8, p.y, { size: 13, font: 'sans', color: p.red > 0 ? K.del : K.r });
        }
      }, { y: top, u: 0, red: 0, green: 0, opacity: 0 });
      return rows[prompt];
    };
    R.flat().forEach(x => rowFor(x.prompt));
    const head = s.text(hidden({ x: X0, y: 24, text: '', size: 17, font: 'sans', color: C.GREY_A }));
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1;
      for (const v of [0, 0.5, 1]) { ctx.beginPath(); ctx.moveTo(BX + BW * v, 50); ctx.lineTo(BX + BW * v, 530); ctx.stroke(); drawRich(ctx, String(v), BX + BW * v, 44, { size: 12, font: 'sans', color: C.GREY_C, align: 'center' }); }
      drawRich(ctx, 'per-token probability of the right answer', BX + BW / 2, 24, { size: 13, font: 'sans', color: K.r, align: 'center' });
    }, { opacity: 0 });
    const Y = i => top + i * rowH;
    const W = (r, n, b) => ({ round: r, '|C|': n, 'best score': f2(b) });
    const q = p => `“${p}”`;

    const r0 = R[0];
    let best = r0[0].score;
    s.step(`Round 1. The pool <span class="k-x"><i>C</i></span> holds ${r0.length} random prompts built from the words the model knows, with “reverse” and “backwards” left out. Each is scored on 64 validation inputs. The bar is the probability per output token that the model gives the right answer; the number is its logarithm, the score. The best start, ${q(r0[0].prompt)}, gives the right token with probability ${Math.exp(r0[0].score).toFixed(3)}.`,
      { hl: ['1', '3'], tok: ['C', 'score'], watch: W(1, r0.length, best) }, t => {
        t.fadeIn([head, axis]).set(head, { text: 'round 1 · evaluate' });
        r0.forEach((x, i) => t.set(rows[x.prompt], { y: Y(i) }));
        t.fadeIn(r0.map(x => rows[x.prompt]), { lag: 0.06 }).then(0.1);
        t.to(r0.map(x => rows[x.prompt]), { u: 1 }, { dur: 0.8, lag: 0.06 });
      });
    // The animation of one round after the first: prune round r, then expand and evaluate round r + 1.
    const prune = (t, r) => {
      const cur = R[r], kept = cur.filter(x => x.kept), gone = cur.filter(x => !x.kept);
      t.set(head, { text: `round ${r + 1} · prune` });
      if (gone.length) t.to(gone.map(x => rows[x.prompt]), { red: 1 }, { dur: 0.35 }).then(0.1).fadeOut(gone.map(x => rows[x.prompt]), { dur: 0.35 }).then(0.05);
      kept.forEach((x, i) => t.to(rows[x.prompt], { y: Y(i) }, { dur: 0.45 }));
      t.then(0.05);
      gone.forEach(x => t.set(rows[x.prompt], { red: 0 }));
      return kept;
    };
    const expand = (t, r, kept, fast) => {
      const next = R[r + 1], fresh = next.filter(x => !kept.some(k => k.prompt === x.prompt));
      t.set(head, { text: `round ${r + 2} · expand${fast ? ' and evaluate' : ''}` });
      fresh.forEach((x, i) => t.set(rows[x.prompt], { y: Y(kept.length + i), u: 0, green: 1, red: 0 }));
      t.fadeIn(fresh.map(x => rows[x.prompt]), { lag: fast ? 0.02 : 0.04, dur: 0.3 });
      return { next, fresh };
    };
    const evaluate = (t, r, next, fresh) => {
      t.set(head, { text: `round ${r + 2} · evaluate` });
      t.to(fresh.map(x => rows[x.prompt]), { u: 1, green: 0 }, { dur: 0.6, lag: 0.03 }).then(0.1);
      next.forEach((x, i) => t.to(rows[x.prompt], { y: Y(i) }, { dur: 0.5 }));
    };
    const detailed = 2;
    let r = 0;
    for (; r < detailed && r + 1 < R.length; r++) {
      const kept = R[r].filter(x => x.kept), next = R[r + 1], fresh = next.filter(x => !kept.some(k => k.prompt === x.prompt));
      s.step(`<b>Prune.</b> Keep the best ${keep} of round ${r + 1}: ${kept.map(x => q(x.prompt)).join(', ')}. The other ${R[r].length - kept.length} are dropped.`,
        { hl: ['4'], tok: ['C', 'score'], watch: W(r + 1, kept.length, best), trace: '' }, t => prune(t, r));
      s.step(`<b>Expand.</b> Each survivor gets ${per} random word edits: delete, insert, substitute or swap a word. That gives ${fresh.length} new prompts <span class="k-y"><i>C</i>′</span>${fresh.length < keep * per ? ' (an edit that reproduces a prompt already in the pool is not counted twice)' : ''}. In the book <i>f</i> is an LLM asked for new prompts; here <i>f</i> is the edit rule.`,
        { hl: ['5', '6'], tok: ['C′', 'f', 'C'], watch: W(r + 2, next.length, best) }, t => expand(t, r, kept, false));
      const nb = Math.max(best, next[0].score), lead = next[0];
      s.step(`<b>Evaluate</b> the new prompts and sort the pool. ${nb > best + 1e-9 ? `${q(lead.prompt)} takes the lead at ${f2(lead.score)}, probability ${Math.exp(lead.score).toFixed(3)} per token.` : `None beats the survivors; ${q(lead.prompt)} still leads.`}`,
        { hl: ['3'], tok: ['score', 'C'], watch: W(r + 2, next.length, nb), trace: `${s.v('score', 'score')}[${q(lead.prompt)}] = ${s.v('score', f2(lead.score))}` }, t => evaluate(t, r, next, fresh));
      best = nb;
    }
    // The remaining rounds, merged into one step while the leader does not change.
    while (r + 1 < R.length) {
      const start = r, lead0 = R[r][0].prompt;
      let end = r;
      while (end + 1 < R.length) {
        const changed = R[end + 1][0].prompt !== R[end][0].prompt;
        end++;
        if (changed) break;
      }
      const lead = R[end][0], improved = lead.prompt !== lead0;
      const span = end === start + 1 ? `Round ${end + 1}` : `Rounds ${start + 2}–${end + 1}`;
      const kw = R.slice(start + 1, end + 1).flat().find(x => /\b(reverse|backwards)\b/.test(x.prompt));
      const kwWord = kw && (/\breverse\b/.test(kw.prompt) ? 'reverse' : 'backwards');
      const kwNew = kw && !/\b(reverse|backwards)\b/.test(R[start].map(x => x.prompt).join(' '));
      const cap = improved
        ? `${span}: prune, expand, evaluate. ${kwNew ? (kw.prompt === lead.prompt ? `${q(kw.prompt)} introduces “${kwWord}” and takes the lead at ${f2(lead.score)}, probability ${Math.exp(lead.score).toFixed(3)} per token.` : `${q(kw.prompt)} introduces “${kwWord}” (${f2(kw.score)}, ${kw.kept ? 'kept' : 'dropped'}), while ${q(lead.prompt)} takes the lead at ${f2(lead.score)}, probability ${Math.exp(lead.score).toFixed(3)} per token.`) : `${q(lead.prompt)} takes the lead at ${f2(lead.score)}, probability ${Math.exp(lead.score).toFixed(3)} per token.`}`
        : `${span}: prune, expand, evaluate, and nothing beats ${q(lead.prompt)}.`;
      s.step(cap, { hl: ['3', '4', '5', '6'], tok: ['C', 'C′', 'score'], watch: W(end + 1, R[end].length, Math.max(best, lead.score)), trace: `${s.v('score', 'score')}[${q(lead.prompt)}] = ${s.v('score', f2(lead.score))}` }, t => {
        for (let k = start; k < end; k++) {
          const kept = prune(t, k), { next, fresh } = expand(t, k, kept, true);
          evaluate(t, k, next, fresh);
          if (k < end - 1) t.mark(0.3);
        }
      });
      best = Math.max(best, lead.score);
      r = end;
    }
    const last = R[R.length - 1], keptL = last.filter(x => x.kept), ref = S.reference || {};
    const refTxt = Object.keys(ref).length ? ` For comparison, the instructions the model was trained with, such as “${Object.keys(ref).slice(-1)[0]}”, score ${f2(Object.values(ref).slice(-1)[0].score)} and get 100%.` : '';
    s.step(`The search stops after ${R.length} rounds and ${new Set(R.flat().map(x => x.prompt)).size} distinct prompts. The best prompt ever scored is ${q(S.best)}: probability ${Math.exp(S.best_score).toFixed(2)} per token, and exact match on 500 held-out inputs ${(100 * S.best_acc).toFixed(0)}%. The search found the key word but not a phrase the model knows well.${refTxt}`,
      { hl: ['7'], tok: ['score'], watch: W(R.length, keptL.length, S.best_score), trace: '' }, t => {
        prune(t, R.length - 1);
        t.then(0.2).pulse(rows[S.best], { green: 1 }, { dur: 0.9 });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: hard and soft prompts (Fig. 3.3)
  function sceneSoft() {
    const s = new Scene('#s-soft', { height: 530 });
    const toks = ['translate', 'this', 'into', 'chinese', '.', 'I', 'have', 'a', 'cat', '.'];
    const n = toks.length, x0 = 70, cw = 84, cx = i => x0 + i * cw + cw / 2;
    const yT = 430, yB = 250, yH = 150;
    const tok = toks.map((w, i) => s.cell(hidden({ x: cx(i) - 38, y: yT, w: 76, h: 32, radius: 5, font: 'mono', textSize: 13, stroke: i < 5 ? K.x : C.GREY_C, textColor: i < 5 ? K.x : C.GREY_A, fill: K.x, fillOpacity: i < 5 ? 0.14 : 0, text: w })));
    const upIn = range(n).map(i => arrow(s, cx(i), yT - 6, cx(i), yB + 72, C.GREY_C, 1.6));
    const tr = box(s, { x: x0 - 6, y: yB, w: n * cw + 12, h: 64, text: 'Transformer (frozen)', textSize: 22 });
    const upOut = range(n).map(i => arrow(s, cx(i), yB - 6, cx(i), yH + 40, C.GREY_C, 1.6));
    const hid = range(n).map(i => s.cell(hidden({ x: cx(i) - 32, y: yH, w: 64, h: 34, radius: 5, font: 'math', textSize: 17, stroke: K.h, textColor: K.h, text: `h_{${i + 1}}` })));
    const softBox = s.cell(hidden({ x: x0 - 2, y: yH - 8, w: 5 * cw + 4, h: 50, radius: 8, stroke: K.th, lineWidth: 2.5, dash: [6, 5] }));
    const softLab = s.text(hidden({ x: x0 + 2.5 * cw, y: yH - 30, text: 'h_{1} … h_{5}: a soft prompt made from the hard prompt', size: 16, font: 'sans', color: K.th, align: 'center' }));
    const hardLab = s.text(hidden({ x: x0 + 2.5 * cw, y: yT + 52, text: 'hard prompt c_{1} … c_{5}', size: 16, font: 'sans', color: K.x, align: 'center' }));
    const userLab = s.text(hidden({ x: x0 + 7.5 * cw, y: yT + 52, text: 'user input', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));
    // Trained vectors in place of the instruction tokens.
    const pv = range(4).map(i => s.cell(hidden({ x: cx(i) - 38, y: yT, w: 76, h: 32, radius: 5, font: 'math', textSize: 17, stroke: K.th, textColor: K.th, fill: K.th, fillOpacity: 0.2, text: `p_{${i}}` })));
    const pLab = s.text(hidden({ x: x0 + 2 * cw, y: yT + 76, text: 'trained vectors p_{0} … p_{3}: no tokens behind them', size: 16, font: 'sans', color: K.th, align: 'center' }));
    const SV = D.softA && D.softA.soft_vectors;
    const near = SV ? SV.nearest.map((t, i) => s.text(hidden({ x: cx(i), y: yT + 48, text: `‘${t === ' ' ? '␣' : t}’ ${SV.cos[i].toFixed(2)}`, size: 14, font: 'sans', color: C.GREY_B, align: 'center' }))) : [];
    const toy = [':', 'c', 'a', 'f', 'e', '>'];
    const toyTok = toy.map((w, i) => s.cell(hidden({ x: cx(i + 4) - 30, y: yT, w: 60, h: 32, radius: 5, font: 'mono', textSize: 15, stroke: C.GREY_C, textColor: C.GREY_A, text: w })));

    s.step('Fig. 3.3. An instruction, “translate this into chinese .”, and a user input go into a Transformer. Every token becomes a hidden state on the way through.', t => {
      t.fadeIn([tok, upIn, tr, upOut, hid], { lag: 0.01 });
    });
    s.step('The instruction is a <b>hard prompt</b>: tokens <i>c</i><sub>1</sub> … <i>c</i><sub>5</sub>, in words a person can read.', t => {
      t.fadeIn([hardLab, userLab]).indicate(tok.slice(0, 5), { lag: 0.08 });
    });
    s.step('Above it, the model’s hidden states <span class="k-h"><b>h</b></span><sub>1</sub> … <b>h</b><sub>5</sub> are what the rest of the input actually attends to. They are a <b>soft prompt</b>: the same instruction, as vectors.', t => {
      t.fadeIn([softBox, softLab]).to(hid.slice(0, 5), { stroke: K.th, textColor: K.th }, { dur: 0.5, lag: 0.06 });
    });
    s.step('A soft prompt does not have to come from text. Put trainable vectors <span class="k-th"><b>p</b></span> where the instruction’s embeddings were and train them by gradient descent, with the model frozen. Nothing says they must be the embedding of any word.', t => {
      t.fadeOut([tok.slice(0, 5), hardLab, softBox, softLab], { dur: 0.4 }).to(hid.slice(0, 5), { stroke: K.h, textColor: K.h }, { dur: 0.4 }).then(0.1);
      t.fadeIn(pv, { lag: 0.1 }).fadeIn(pLab);
    });
    if (SV) {
      const nr = Math.min(...SV.norm) / SV.token_norm, xr = Math.max(...SV.norm) / SV.token_norm;
      s.step(`On this page’s tiny model, a 4-vector soft prompt was trained to make the model reverse its input with no instruction (task A below). Each label is the nearest real token embedding and its cosine similarity: ${Math.min(...SV.cos).toFixed(2)} to ${Math.max(...SV.cos).toFixed(2)}, where a token’s own embedding would score 1. The vectors are also ${nr.toFixed(1)} to ${xr.toFixed(1)} times as long as an average embedding. They work, and they are not words.`, t => {
        t.fadeOut([tok.slice(5), userLab], { dur: 0.3 }).then(0.05).fadeIn(toyTok, { lag: 0.05 }).fadeIn(near, { lag: 0.1 });
      });
    }
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: context distillation, one position
  function sceneDistill() {
    const VAR = { p_t: K.fz, p_s: K.th, s: C.TEAL_E, loss: K.del, g: K.grad };
    const s = new Scene('#s-distill', { height: 600, code: { title: 'Context distillation, one output position', lang: 'py', vars: VAR, lines: [
      ['1', 'p_t ← softmax(teacher(c, z))     # frozen'],
      ['2', 'p_s ← softmax(s)                 # student'],
      ['', '         s = logits of student(c′, z)'],
      ['3', 'loss ← Σ p_t (log p_t − log p_s)'],
      ['4', 'g ← p_s − p_t                    # ∂loss/∂s'],
      ['5', 's ← s − η g                      # η = 1'],
    ] } });
    const sym = ['e', 'f', 'a', 'c', '.'];
    const tl = [2.2, 0.9, 0.4, 0.1, -0.6], s0 = [0.1, 0.3, 0.2, 1.4, 0.0], eta = 1;
    const pt = sm(tl);
    const kl = s1 => { const ps = sm(s1); return pt.reduce((a, p, i) => a + p * (Math.log(p) - Math.log(ps[i])), 0); };
    const step = (s1, tgt) => { const ps = sm(s1); return s1.map((v, i) => v - eta * (ps[i] - tgt[i])); };
    // Teacher band (top) and student band (bottom).
    const yTop = 60, yBot = 300, BX = 560, bw = 52, gap = 22, H = 150;
    const bx = i => BX + i * (bw + gap);
    const cT = tokCell(s, { x: 20, y: yTop + 60, w: 196, text: 'reverse the letters' });
    const zT = tokCell(s, { x: 222, y: yTop + 60, w: 70, text: ':cafe>' });
    const mT = s.cell(hidden({ x: 312, y: yTop + 52, w: 200, h: 50, radius: 6, fill: K.fz, fillOpacity: 0.14, stroke: K.fz, font: 'sans', textSize: 16, textColor: K.fz, text: 'teacher Pr^{t}  (frozen)' }));
    const cS = tokCell(s, { x: 166, y: yBot + 60, w: 50, text: 'r' });
    const zS = tokCell(s, { x: 222, y: yBot + 60, w: 70, text: ':cafe>' });
    const mS = s.cell(hidden({ x: 312, y: yBot + 52, w: 200, h: 50, radius: 6, fill: K.th, fillOpacity: 0.14, stroke: K.th, font: 'sans', textSize: 16, textColor: K.th, text: 'student Pr^{s}_{θ}' }));
    const labT = s.text(hidden({ x: 20, y: yTop + 30, text: 'full context c', size: 15, font: 'sans', color: C.GREY_B }));
    const labS = s.text(hidden({ x: 166, y: yBot + 30, text: 'simplified c′', size: 15, font: 'sans', color: C.GREY_B }));
    const base = [yTop + H + 20, yBot + H + 20];
    const mkBars = (row, color, vals) => sym.map((_, i) => s.custom((ctx, p) => {
      const h = H * p.v; ctx.fillStyle = color; ctx.globalAlpha *= 0.75; ctx.fillRect(bx(i), base[row] - h, bw, h); ctx.globalAlpha /= 0.75;
      ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.strokeRect(bx(i), base[row] - h, bw, Math.max(0.5, h));
      const tick = H * pt[i], top = row === 1 && tick > h && tick - h < 22 ? tick + 2 : h;   // stay clear of the teacher's tick
      drawRich(ctx, p.v.toFixed(2), bx(i) + bw / 2, base[row] - top - 12, { size: 14, font: 'sans', color, align: 'center' });
    }, { v: vals[i], opacity: 0 }));
    const barT = mkBars(0, K.fz, pt), barS = mkBars(1, K.th, sm(s0));
    const ghost = sym.map((_, i) => s.custom((ctx, p) => {        // the teacher's value, drawn as a dashed tick on the student's axis
      ctx.strokeStyle = K.fz; ctx.lineWidth = 2; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(bx(i) - 5, base[1] - H * pt[i]); ctx.lineTo(bx(i) + bw + 5, base[1] - H * pt[i]); ctx.stroke(); ctx.setLineDash([]);
    }, { opacity: 0 }));
    const axes = [0, 1].map(row => s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(BX - 10, base[row]); ctx.lineTo(bx(4) + bw + 10, base[row]); ctx.stroke();
      sym.forEach((c2, i) => drawRich(ctx, `‘${c2}’`, bx(i) + bw / 2, base[row] + 16, { size: 15, font: 'mono', color: C.GREY_A, align: 'center' }));
    }, { opacity: 0 }));
    const arT = arrow(s, 518, yTop + 77, 548, yTop + 77), arS = arrow(s, 518, yBot + 77, 548, yBot + 77);
    const lossTxt = s.text(hidden({ x: 300, y: 260, text: '', size: 19, font: 'sans', color: K.del }));
    const grads = sym.map((_, i) => s.custom((ctx, p) => {
      if (Math.abs(p.g) < 0.004) return;
      const xm = bx(i) + bw / 2, yb = base[1] + 70, len = 80 * p.g;      // arrow: up = logit will rise (g < 0)
      arrowTo(ctx, xm, yb, xm, yb - (-len), K.grad, 3, 8);
    }, { g: 0, opacity: 0 }));
    const gLab = s.text(hidden({ x: BX - 14, y: base[1] + 70, text: '−g', size: 16, font: 'math', color: K.grad, align: 'right' }));

    const ps0 = sm(s0);
    s.step('Fig. 3.4 for one output position. The <span class="k-fz">teacher</span> reads the full instruction and puts most of its probability on ‘e’, the first letter of the reversed input, with some on the other letters. The <span class="k-th">student</span> reads only “r” and has no idea yet: its favourite is ‘c’, as if copying.', { hl: ['1', '2'], tok: ['p_t', 'p_s'], watch: { step: 0 } }, t => {
      t.fadeIn([labT, cT, zT, mT, arT, labS, cS, zS, mS, arS, axes]).then(0.1).fadeIn(barT, { lag: 0.05 }).fadeIn(barS, { lag: 0.05 });
    });
    s.step(`The loss is KL(<span class="k-fz">P<sup><i>t</i></sup></span> ‖ <span class="k-th">P<sup><i>s</i></sup></span>), (3.16): ${kl(s0).toFixed(3)} nats. The dashed rose ticks show the teacher’s probabilities on the student’s axis, the target the student is pulled toward.`, { hl: ['3'], tok: ['loss', 'p_t', 'p_s'], watch: { step: 0, loss: kl(s0).toFixed(3) } }, t => {
      t.set(lossTxt, { text: `KL = ${kl(s0).toFixed(3)}` }).fadeIn(lossTxt).fadeIn(ghost, { lag: 0.04 });
    });
    let cur = s0.slice();
    const g0 = ps0.map((p, i) => p - pt[i]);
    s.step(`The gradient with respect to the student’s logits is simply <span class="k-th">P<sup><i>s</i></sup></span> − <span class="k-fz">P<sup><i>t</i></sup></span>. The purple arrows show −<i>g</i>, the direction each logit will move: ‘e’ up by ${f2(-g0[0])}, ‘c’ down by ${f2(g0[3])}. The entries of <i>g</i> sum to zero.`,
      { hl: ['4'], tok: ['g', 'p_s', 'p_t'], watch: { step: 0, loss: kl(s0).toFixed(3) }, trace: `${s.v('g', 'g')}(‘e’) = ${s.v('p_s', ps0[0].toFixed(3))} − ${s.v('p_t', pt[0].toFixed(3))} = ${s.v('g', f3(g0[0]))}` }, t => {
        grads.forEach((ob, i) => t.set(ob, { g: g0[i] }));
        t.fadeIn([grads, gLab], { lag: 0.05 });
      });
    for (let k = 1; k <= 3; k++) {
      const nxt = step(cur, pt), ps = sm(nxt), g = sm(nxt).map((p, i) => p - pt[i]);
      const prev = cur;
      s.step(`<b>Step ${k}.</b> Move the logits against the gradient with η = 1. The student’s probability of ‘e’ goes from ${sm(prev)[0].toFixed(2)} to ${ps[0].toFixed(2)} and the loss falls to ${kl(nxt).toFixed(3)}.`,
        { hl: ['5'], tok: ['s', 'g'], watch: { step: k, loss: kl(nxt).toFixed(3) }, trace: `${s.v('s', 's')}(‘e’) ← ${s.v('s', f2(prev[0]))} − 1 · ${s.v('g', f3(sm(prev)[0] - pt[0]))} = ${s.v('s', f2(nxt[0]))}` }, t => {
          barS.forEach((b, i) => t.to(b, { v: ps[i] }, { dur: 0.7 }));
          grads.forEach((ob, i) => t.to(ob, { g: g[i] }, { dur: 0.7 }));
          t.set(lossTxt, { text: `KL = ${kl(nxt).toFixed(3)}` });
        });
      cur = nxt;
    }
    let far = cur; for (let k = 4; k <= 30; k++) far = step(far, pt);
    const psF = sm(far);
    s.step(`After 30 steps the student matches the teacher: ‘e’ ${psF[0].toFixed(2)} against ${pt[0].toFixed(2)}, and the second choices too. The loss is ${kl(far).toExponential(1)}. The student now behaves as if it had read the full instruction, while reading one letter.`,
      { hl: ['5'], tok: ['p_s', 'p_t'], watch: { step: 30, loss: kl(far).toExponential(1) }, trace: '' }, t => {
        barS.forEach((b, i) => t.to(b, { v: psF[i] }, { dur: 1.0 }));
        grads.forEach(ob => t.to(ob, { g: 0 }, { dur: 1.0 }));
        t.fadeOut(gLab, { dur: 0.6 });
        t.set(lossTxt, { text: `KL = ${kl(far).toExponential(1)}` });
      });
    // Hard target (3.15): from the same start, toward the one-hot of the teacher's arg max.
    const hot = sym.map((_, i) => (i === 0 ? 1 : 0));
    let hard = s0.slice(); for (let k = 1; k <= 30; k++) hard = step(hard, hot);
    const psH = sm(hard);
    s.step(`Compare (3.15). Start again and use only the teacher’s best token, ‘e’, as the target: the gradient becomes <span class="k-th">P<sup><i>s</i></sup></span> minus a one-hot vector. After 30 steps ‘e’ has ${psH[0].toFixed(2)} and every other letter almost nothing. The hard target keeps the teacher’s answer and throws away how sure it was.`,
      { hl: ['4', '5'], tok: ['g', 'p_s'], watch: { step: '30, hard target', loss: kl(hard).toFixed(3) }, trace: `${s.v('g', 'g')} = ${s.v('p_s', 'p_s')} − one_hot(‘e’)` }, t => {
        barS.forEach((b, i) => t.to(b, { v: psH[i] }, { dur: 1.0 }));
        t.set(lossTxt, { text: `KL to the teacher = ${kl(hard).toFixed(3)}` });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: prefix fine-tuning (Fig. 3.5)
  function scenePrefix() {
    const VAR = { tokens: K.x, h: K.h, H: C.PURPLE, p: K.th, l: K.cur, logits: K.y };
    const s = new Scene('#s-prefix', { poster: 4, code: { title: 'Prefix tuning, (3.20)–(3.22)', lang: 'py', vars: VAR, lines: [
      ['1', 'h ← embed(tokens)          # h_0 … h_m'],
      ['2', 'for l in range(L):'],
      ['3', '  H ← cat(p[l], h)         # (3.20)'],
      ['4', '  H ← layer[l](H)          # frozen'],
      ['5', '  h ← H[-m-1:]             # (3.21)'],
      ['6', 'logits ← head(h)'],
    ] } });
    const L = 3, n = 2, toks = ['Look', 'out', '!', '小心', '!'], m1 = toks.length;
    const PX = [126, 206], TX = k => 312 + k * 92, cw = 66, ch = 32;
    const rowY = [452, 332, 212, 92], boxY = [384, 264, 144];
    const tokens = toks.map((w, k) => s.cell(hidden({ x: TX(k) - 38, y: 500, w: 76, h: 30, radius: 5, font: 'sans', textSize: 15, stroke: K.x, textColor: K.x, fill: K.x, fillOpacity: 0.12, text: w })));
    const layers = range(L).map(l => box(s, { x: 96, y: boxY[l], w: 680, h: 40, text: `layer ${l}  (frozen)`, textSize: 16 }));
    const hRow = range(L + 1).map(l => range(m1).map(k => s.cell(hidden({ x: TX(k) - cw / 2, y: rowY[l] - ch / 2, w: cw, h: ch, radius: 5, font: 'math', textSize: 16, stroke: K.h, textColor: K.h, text: `h^{${l}}_{${k}}` }))));
    const pRow = range(L).map(l => range(n).map(i => s.cell(hidden({ x: PX[i] - cw / 2, y: rowY[l] - ch / 2, w: cw, h: ch, radius: 5, font: 'math', textSize: 16, stroke: K.th, textColor: K.th, fill: K.th, fillOpacity: 0.2, text: `p^{${l}}_{${i}}` }))));
    const pOut = range(L).map(l => range(n).map(i => s.cell(hidden({ x: PX[i] - cw / 2, y: rowY[l + 1] - ch / 2, w: cw, h: ch, radius: 5, font: 'sans', textSize: 15, stroke: C.GREY_C, textColor: C.GREY_B, text: 'out' }))));
    const xs = range(L).map(l => range(n).map(i => s.custom(ctx => {
      const x = PX[i], y = rowY[l + 1]; ctx.strokeStyle = K.del; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(x - 20, y - 14); ctx.lineTo(x + 20, y + 14); ctx.moveTo(x + 20, y - 14); ctx.lineTo(x - 20, y + 14); ctx.stroke();
    }, { opacity: 0 })));
    const ups = range(L).map(l => s.custom(ctx => {
      for (const x of [...PX, ...range(m1).map(TX)]) arrowTo(ctx, x, rowY[l] - ch / 2 - 2, x, boxY[l] + 42, C.GREY_C, 1.5, 7);
      for (const x of [...PX, ...range(m1).map(TX)]) arrowTo(ctx, x, boxY[l] - 2, x, rowY[l + 1] + ch / 2 + 2, C.GREY_C, 1.5, 7);
    }, { opacity: 0 }));
    const up0 = s.custom(ctx => { for (const x of range(m1).map(TX)) arrowTo(ctx, x, 498, x, rowY[0] + ch / 2 + 2, C.GREY_C, 1.5, 7); }, { opacity: 0 });
    const loss = [3, 4].map(k => s.text(hidden({ x: TX(k), y: 52, text: 'loss', size: 16, font: 'sans', color: K.del, align: 'center' })));
    // The gradient path: from the loss, over the top, down the left margin, into every layer's prefixes.
    const GX = 46, back = s.custom((ctx, p) => {
      ctx.strokeStyle = K.del; ctx.lineWidth = 2; ctx.setLineDash([6, 5]); ctx.globalAlpha *= 0.85;
      ctx.beginPath(); ctx.moveTo(TX(3.5), 40); ctx.lineTo(TX(3.5), 26); ctx.lineTo(GX, 26); ctx.lineTo(GX, 26 + (rowY[0] - 26) * p.u); ctx.stroke(); ctx.setLineDash([]);
      for (let l = 0; l < L; l++) if (26 + (rowY[0] - 26) * p.u >= rowY[l] - 1) arrowTo(ctx, GX, rowY[l], PX[0] - cw / 2 - 4, rowY[l], K.del, 1.8, 8);
    }, { u: 0, opacity: 0 });
    const gradLab = s.text(hidden({ x: 300, y: 14, text: 'gradient, to the prefixes only', size: 14, font: 'sans', color: K.del, align: 'center' }));

    s.step('Fig. 3.5 with three frozen layers, <i>n</i> = 2 prefixes per layer and <i>m</i> + 1 = 5 tokens: an English input and its Chinese translation, which the model is trained to predict. The tokens are embedded as <span class="k-h"><b>h</b><sup>0</sup><sub>0</sub> … <b>h</b><sup>0</sup><sub>4</sub></span>.',
      { hl: ['1'], tok: ['h', 'tokens'], watch: { L: 3, n: 2, m: 4 } }, t => {
        t.fadeIn([tokens, layers, up0]).then(0.1).fadeIn(hRow[0], { lag: 0.06 });
      });
    for (let l = 0; l < L; l++) {
      const w = { L: 3, n: 2, m: 4, l, trained: `${(l + 1) * n} vectors` };
      s.step(`<b>Layer ${l}.</b> Put the prefixes <span class="k-th"><b>p</b><sup>${l}</sup><sub>0</sub>, <b>p</b><sup>${l}</sup><sub>1</sub></span> in front, (3.20). The frozen layer processes all ${n + m1} positions together, so every token can attend to the prefixes. Its output has ${n + m1} vectors; the ${n} at the prefix positions are thrown away and the last <i>m</i> + 1 are kept, (3.21).`,
        { hl: ['2', '3'], tok: ['p', 'h', 'H', 'l'], watch: w }, t => {
          t.fadeIn(pRow[l], { lag: 0.1 }).mark();
          t.hl(['4']).tok(['H', 'l']);
          t.fadeIn(ups[l]).indicate(layers[l], { scale: 1.03, color: K.cur }).then(0.1);
          t.fadeIn([pOut[l], hRow[l + 1]], { lag: 0.04 }).mark();
          t.hl(['5']).tok(['h', 'H']).trace(`${s.v('h', 'h')} ← ${s.v('H', 'H')}[−5:]  keeps ${s.v('h', `h${"¹²³"[l]}₀ … h${"¹²³"[l]}₄`)}`);
          t.fadeIn(xs[l], { dur: 0.3 }).then(0.2).fadeOut([pOut[l], xs[l]], { dur: 0.4 });
        });
    }
    s.step(`After the last layer the outputs at the Chinese positions are scored against the right tokens, and the loss is back-propagated through the frozen layers. Only the ${L * n} prefix vectors receive updates: <i>L</i> × <i>n</i> × <i>d</i> = ${L} × ${n} × <i>d</i> numbers. On the tiny model (<i>d</i> = 64, <i>L</i> = 2) four prefixes per layer are 512 numbers out of 108,191.`,
      { hl: ['6'], tok: ['logits', 'p'], watch: { L: 3, n: 2, m: 4, trained: `${L * n} × d` }, trace: '' }, t => {
        t.fadeIn(loss, { lag: 0.1 }).then(0.2).fadeIn([back, gradLab]).to(back, { u: 1 }, { dur: 1.0 }).then(0.1);
        t.indicate(pRow.flat(), { lag: 0.05, color: K.th });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: where the trainable numbers sit (Fig. 3.7)
  function sceneWhere() {
    const s = new Scene('#s-where', { height: 520, poster: 4 });
    const I = D.identities && D.identities.counts;
    const total = I ? I.total : 108191, d = 64, L = 2, r = 8;
    const houlsby = L * 2 * (2 * d * r + r + d);
    const counts = I ? [I.prefix_n4, I.prompt_n4, I.last_layer, houlsby] : [512, 256, 49984, houlsby];
    const P = [{ x: 30, y: 40 }, { x: 500, y: 40 }, { x: 30, y: 290 }, { x: 500, y: 290 }];
    const titles = ['(a) soft prompts as prefixes', '(b) soft prompts as input embeddings', '(c) fine-tune part of the model', '(d) fine-tune an adaptor'];
    const notes = [`n = 4 per layer: L × n × d = ${fmt(counts[0])}`, `n = 4: n × d = ${fmt(counts[1])}`, `the last layer: ${fmt(counts[2])}`, `two bottlenecks of width 8 per layer: ${fmt(counts[3])}`];
    const panels = P.map((p, k) => {
      const llm = box(s, { x: p.x + 60, y: p.y + 30, w: 300, h: 80, text: '' });
      const lab = s.text(hidden({ x: p.x + 20, y: p.y + 70, text: 'LLM', size: 15, font: 'sans', color: C.GREY_B }));
      const nIn = k === 1 ? 7 : 6;
      const ins = range(nIn).map(i => {
        const soft = k === 1 && i < 2, x = p.x + 80 + i * 40 + (k === 1 ? 0 : 20);
        return s.cell(hidden({ x, y: p.y + 136, w: 26, h: 26, radius: 3, fill: soft ? K.th : '#3a3d46', fillOpacity: soft ? 0.5 : 1, stroke: soft ? K.th : C.GREY_C }));
      });
      const baseIns = k === 1 ? ins.slice(2) : ins;
      const arr = s.custom(ctx => { baseIns.forEach(c => arrowTo(ctx, c.p0.x + 13, c.p0.y - 2, c.p0.x + 13, p.y + 114, C.GREY_C, 1.4, 6)); }, { opacity: 0 });
      const extra = [];
      if (k === 0) range(2).forEach(i => range(2).forEach(j => extra.push(s.cell(hidden({ x: p.x + 76 + j * 38, y: p.y + 40 + i * 32, w: 24, h: 24, radius: 3, fill: K.th, fillOpacity: 0.5, stroke: K.th })))));
      if (k === 1) {
        extra.push(...ins.slice(0, 2));
        extra.push(s.custom(ctx => { ins.slice(0, 2).forEach(c => arrowTo(ctx, c.p0.x + 13, c.p0.y - 2, c.p0.x + 13, p.y + 114, K.th, 1.4, 6)); }, { opacity: 0 }));
      }
      if (k === 2) extra.push(s.cell(hidden({ x: p.x + 72, y: p.y + 40, w: 276, h: 26, radius: 3, fill: K.th, fillOpacity: 0.4, stroke: K.th, text: 'layer', font: 'sans', textSize: 13, textColor: C.WHITE })));
      if (k === 3) {
        extra.push(s.cell(hidden({ x: p.x + 392, y: p.y + 38, w: 30, h: 64, radius: 3, fill: K.th, fillOpacity: 0.45, stroke: K.th })));
        extra.push(s.custom(ctx => { arrowTo(ctx, p.x + 362, p.y + 52, p.x + 390, p.y + 46, C.GREY_B, 1.6, 7); arrowTo(ctx, p.x + 390, p.y + 92, p.x + 364, p.y + 88, C.GREY_B, 1.6, 7); }, { opacity: 0 }));
        extra.push(s.text(hidden({ x: p.x + 407, y: p.y + 118, text: 'adaptor', size: 13, font: 'sans', color: K.th, align: 'center' })));
      }
      const tt = s.text(hidden({ x: p.x + 210, y: p.y + 14, text: titles[k], size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
      const nt = s.text(hidden({ x: p.x + 210, y: p.y + 196, text: notes[k], size: 15, font: 'sans', color: K.th, align: 'center' }));
      const pc = s.text(hidden({ x: p.x + 210, y: p.y + 220, text: `${(100 * counts[k] / total).toPrecision(2)}% of the ${fmt(total)} weights`, size: 14, font: 'sans', color: C.GREY_B, align: 'center' }));
      return { base: [llm, lab, baseIns, arr, tt], extra, nt, pc };
    });
    s.step('Fig. 3.7. Four ways to adapt a frozen model. Grey is frozen; each of the next four steps highlights the trained part in teal and gives its count for the tiny model of this page (<i>d</i> = 64, <i>L</i> = 2).', t => {
      panels.forEach(pn => t.fadeIn(pn.base, { dur: 0.4 }));
    });
    const caps = [
      `(a) Prefix tuning: a few vectors in front of every layer’s input. ${fmt(counts[0])} numbers.`,
      `(b) Prompt tuning: the same, only at the input embeddings. ${fmt(counts[1])} numbers, the fewest.`,
      `(c) Fine-tune a part of the model, here its last layer: ${fmt(counts[2])} numbers. The book counts this as putting a soft prompt into that part.`,
      `(d) An adaptor: a small network beside a layer, trained while the layer stays fixed. With two bottleneck adaptors of width 8 per layer, as in Houlsby et al. (2019), 2 × <i>L</i> × (2<i>dr</i> + <i>r</i> + <i>d</i>) = ${fmt(counts[3])} numbers.`];
    panels.forEach((pn, k) => s.step(caps[k], t => { t.fadeIn(pn.extra, { lag: 0.05 }).fadeIn([pn.nt, pn.pc]); }));
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: compressing a context segment by segment (Fig. 3.8)
  function sceneCompress() {
    const s = new Scene('#s-compress', { poster: 4 });
    const segs = [['the', 'cat', 'sat', 'down'], ['on', 'the', 'warm', 'mat'], ['and', 'went', 'to', 'sleep']];
    const kap = 2, cw = 72, gap = 10, x0 = 110, X = i => x0 + i * (cw + gap);
    const yIn = 390, yOut = 120, yBox = 210;
    const sigIn = range(kap).map(i => s.cell(hidden({ x: X(i), y: yIn, w: cw, h: 36, radius: 5, font: 'math', textSize: 17, stroke: K.th, textColor: K.th, fill: K.th, fillOpacity: 0.2, text: `σ^{<1}_{${i + 1}}`, dash: null })));
    const segIn = range(4).map(i => s.cell(hidden({ x: X(kap + i), y: yIn, w: cw, h: 36, radius: 5, font: 'sans', textSize: 15, stroke: K.x, textColor: K.x, fill: K.x, fillOpacity: 0.12, text: segs[0][i] })));
    const gIn = range(kap).map(i => s.cell(hidden({ x: X(kap + 4 + i), y: yIn, w: cw, h: 36, radius: 5, font: 'sans', textSize: 15, stroke: K.kv, textColor: K.kv, fill: K.kv, fillOpacity: 0.15, text: `⟨g${i + 1}⟩` })));
    const nAll = kap + 4 + kap;
    const ar1 = s.custom(ctx => { for (let i = 0; i < nAll; i++) arrowTo(ctx, X(i) + cw / 2, yIn - 4, X(i) + cw / 2, yBox + 76, C.GREY_C, 1.5, 7); }, { opacity: 0 });
    const tf = s.cell(hidden({ x: x0 - 10, y: yBox, w: nAll * (cw + gap) + 10, h: 70, radius: 6, fill: K.frozen, fillOpacity: 1, stroke: K.th, font: 'sans', textSize: 20, textColor: C.GREY_A, text: 'Transformer layers (fine-tuned to summarise)' }));
    const ar2 = s.custom(ctx => { for (let i = 0; i < nAll; i++) arrowTo(ctx, X(i) + cw / 2, yBox - 4, X(i) + cw / 2, yOut + 40, C.GREY_C, 1.5, 7); }, { opacity: 0 });
    const outs = range(nAll).map(i => s.cell(hidden({ x: X(i), y: yOut, w: cw, h: 36, radius: 5, font: 'sans', textSize: 14, stroke: C.GREY_D, textColor: C.GREY_C, fill: '#20232b', fillOpacity: 1, text: 'h' })));
    const newSig = range(kap).map(i => s.cell(hidden({ x: X(kap + 4 + i), y: yOut, w: cw, h: 36, radius: 5, font: 'math', textSize: 17, stroke: K.th, textColor: K.th, fill: K.th, fillOpacity: 0.25, text: `σ^{<2}_{${i + 1}}` })));
    const head = s.text(hidden({ x: 480, y: 30, text: '', size: 17, font: 'sans', color: C.GREY_A, align: 'center' }));
    const ctxLab = s.text(hidden({ x: 480, y: 470, text: '', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));
    const labIn = s.text(hidden({ x: 480, y: yIn + 58, text: 'soft prompt so far  ·  segment z^{i}  ·  summary tokens', size: 15, font: 'sans', color: C.GREY_B, align: 'center' }));
    const empty = range(kap).map(i => s.cell(hidden({ x: X(i), y: yIn, w: cw, h: 36, radius: 5, stroke: C.GREY_C, dash: [4, 4], font: 'sans', textSize: 13, textColor: C.GREY_C, text: 'empty' })));

    s.step('Fig. 3.8 with κ = 2 summary tokens. A long context is cut into segments of four tokens. With the first segment the model reads two summary tokens ⟨g<sub>1</sub>⟩, ⟨g<sub>2</sub>⟩; there is no soft prompt yet.', t => {
      t.set(head, { text: 'segment 1 of 3' }).set(ctxLab, { text: 'context read so far: 0 tokens · carried forward: nothing' });
      t.fadeIn([head, empty, segIn, gIn, ar1, tf, labIn, ctxLab]);
    });
    s.step('The model runs as usual. Its outputs at the ordinary positions are not used; its outputs at the two summary positions are kept. They are <span class="k-th">σ<sup>&lt;2</sup></span>, a soft prompt standing for everything read so far.', t => {
      t.indicate(tf, { scale: 1.02, color: K.cur }).fadeIn(ar2).fadeIn(outs.slice(0, nAll - kap), { lag: 0.04 }).fadeIn(newSig, { lag: 0.1 });
      t.set(ctxLab, { text: 'context read so far: 4 tokens · carried forward: 2 vectors' });
    });
    for (let i = 2; i <= 3; i++) {
      s.step(`<b>Segment ${i}.</b> The two vectors move down and take the soft-prompt places at the start of the input. The next four tokens and the same summary tokens follow. The model works like a recurrent network whose state is <span class="k-kv">memory</span> in the form of a soft prompt.`, t => {
        t.set(head, { text: `segment ${i} of 3` }).fadeOut([outs, ar2], { dur: 0.3 }).fadeOut(i === 2 ? empty : sigIn, { dur: 0.3 });
        newSig.forEach((c, k) => t.to(c, { y: yIn, x: X(k), stroke: K.kv, textColor: K.kv, fill: K.kv }, { dur: 0.8 }));
        t.then(0.1);
        segIn.forEach((c, k) => t.to(c, { opacity: 0 }, { dur: 0.2 }).then().set(c, { text: segs[i - 1][k] }).to(c, { opacity: 1 }, { dur: 0.3 }));
        t.mark();
        t.indicate(tf, { scale: 1.02, color: K.cur }).fadeIn(ar2).fadeIn(outs.slice(0, nAll - kap), { lag: 0.03 });
        newSig.forEach((c, k) => t.set(c, { x: X(kap + 4 + k), y: yOut, text: `σ^{<${i + 1}}_{${k + 1}}`, stroke: K.th, textColor: K.th, fill: K.th, opacity: 0 }));
        t.then(0.05).fadeIn(newSig, { lag: 0.1 });
        newSig.forEach((c, k) => t.set(sigIn[k], { text: `σ^{<${i}}_{${k + 1}}`, opacity: 1, stroke: K.kv, textColor: K.kv, fill: K.kv }));
        t.set(ctxLab, { text: `context read so far: ${4 * i} tokens · carried forward: 2 vectors` });
      });
    }
    s.step('After the last segment, σ<sup>&lt;4</sup> stands for all twelve tokens of context. A question can now be asked with two vectors in front of it instead of twelve tokens, and the same scheme works for contexts far longer than the model could read at once.', t => {
      t.set(head, { text: 'the whole context, as 2 vectors' }).indicate(newSig, { color: K.th, scale: 1.12 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: self-information, and dropping the predictable tokens
  function sceneSelfInfo() {
    const S = D.selfinfo; if (!S) throw new Error('CH03C.selfinfo missing');
    const s = new Scene('#s-selfinfo');
    const NT = S.tokens.length, bits = S.bits.map(v => (v === null ? Infinity : v));
    // Keep the most surprising half of the whole prompt (the first token, with no context, is always kept).
    const keepN = Math.round(NT / 2), order = range(NT).sort((a, b) => bits[b] - bits[a]), keep = new Set(order.slice(0, keepN));
    const cut = (bits[order[keepN - 1]] + bits[order[keepN]]) / 2;
    const end = S.tokens.indexOf('.') + 1, idx = range(end);                    // the first sentence
    // Lay the tokens out like text, three rows of chips, each with a bar of its bits above it (monospace: 9 units a character).
    const BH = 44, BMAX = 13, rowsY = [92, 202, 312];
    let x = 40, row = 0;
    const pos = idx.map(i => { const w = Math.max(30, 9 * S.tokens[i].trim().length + 14); if (x + w > 920) { x = 40; row++; } const p = { x, w, y: rowsY[row] }; x += w + 8; return p; });
    const chips = idx.map(i => s.cell(hidden({ x: pos[i].x, y: pos[i].y, w: pos[i].w, h: 32, radius: 5, font: 'mono', textSize: 15, stroke: K.x, textColor: K.x, fill: K.x, fillOpacity: 0.12, text: S.tokens[i].trim() })));
    const bars = idx.map(i => s.custom((ctx, q) => {
      const v = Number.isFinite(bits[i]) ? bits[i] : null, cx = pos[i].x + pos[i].w / 2, base = pos[i].y - 4;
      if (v === null) { drawRich(ctx, 'no context', cx, base - 36, { size: 13, font: 'sans', color: C.GREY_B, align: 'center' }); return; }
      const h = Math.max(1.5, v / BMAX * BH); ctx.fillStyle = q.color; ctx.fillRect(cx - 9, base - h, 18, h);
    }, { opacity: 0, color: K.r }));
    const cutLines = rowsY.slice(0, row + 1).map(y => s.custom(ctx => { const yy = y - 4 - cut / BMAX * BH; ctx.strokeStyle = K.del; ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]); ctx.beginPath(); ctx.moveTo(34, yy); ctx.lineTo(926, yy); ctx.stroke(); ctx.setLineDash([]); }, { opacity: 0 }));
    const strikes = idx.filter(i => !keep.has(i)).map(i => s.line(hidden({ x1: pos[i].x + 4, y1: pos[i].y + 16, x2: pos[i].x + pos[i].w - 4, y2: pos[i].y + 16, color: K.del, width: 2.5 })));
    const under = idx.filter(i => S.in_book_deletion[i]).map(i => s.line(hidden({ x1: pos[i].x, y1: pos[i].y + 40, x2: pos[i].x + pos[i].w + (S.in_book_deletion[i + 1] ? 8 : 0), y2: pos[i].y + 40, color: C.GREY_A, width: 3 })));
    const lbl = (i, txt) => s.text(hidden({ x: pos[i].x + pos[i].w / 2, y: pos[i].y - 4 - bits[i] / BMAX * BH - 14, text: txt, size: 14, font: 'sans', color: K.cur, align: 'center' }));
    const iOf = idx.find(i => S.tokens[i] === ' of' && S.tokens[i - 1] === ' capable'), iHc = idx.find(i => S.tokens[i] === ' healthcare');
    const lOf = lbl(iOf, `${f2(bits[iOf])} bits`), lHc = lbl(iHc, `${f2(bits[iHc])} bits`);
    // The shortened sentence, wrapped onto two lines at a word boundary.
    const kept = idx.filter(i => keep.has(i)).map(i => S.tokens[i].trim());
    let l1 = [], l2 = []; kept.forEach(w => { if ((l1.join(' ') + ' ' + w).length * 8.3 < 860 && !l2.length) l1.push(w); else l2.push(w); });
    const out = [l1.join(' '), l2.join(' ')].map((t, j) => s.text(hidden({ x: 50, y: 400 + 28 * j, text: t, size: 15, font: 'sans', color: K.x })));
    const outHead = s.text(hidden({ x: 50, y: 372, text: 'what is left of the sentence:', size: 14, font: 'sans', color: C.GREY_B }));
    const head = s.text(hidden({ x: 40, y: 22, text: `−log₂ Pr(x_{i} | x_{<i}) under ${S.model}, one bar per token`, size: 15, font: 'sans', color: K.r }));
    const dropped = idx.filter(i => !keep.has(i)), inBook = dropped.filter(i => S.in_book_deletion[i]);
    const bookN = idx.filter(i => S.in_book_deletion[i]).length;
    const bookKept = idx.filter(i => S.in_book_deletion[i] && keep.has(i)), outside = dropped.filter(i => !S.in_book_deletion[i]);
    const note = s.text(hidden({ x: 50, y: 488, text: `dropped here: ${dropped.length};  inside the book’s deleted span: ${inBook.length} of its ${bookN} tokens`, size: 15, font: 'sans', color: C.GREY_A }));

    s.step(`The first sentence of the book’s task description, as the <span class="k-x">${end} tokens</span> GPT-2 sees. Above each token, a <span class="k-r">gold bar</span> shows its self-information, −log<sub>2</sub> Pr(<i>x<sub>i</sub></i> | <i>x</i><sub>&lt;<i>i</i></sub>): how surprised the small model is by that token, given every token before it. Tall bars are hard to guess; short ones are nearly certain.`, t => {
      t.fadeIn([head, chips, bars], { lag: 0.01 });
    });
    s.step(`“of” after “capable” scores ${f2(bits[iOf])} bits. Bits turn back into a probability as 2<sup>−bits</sup>: GPT-2 gave “of” a probability of ${f3(Math.pow(2, -bits[iOf]))} before it saw it. A reader who has seen “capable” loses almost nothing if “of” is missing.`, t => {
      t.to(bars[iOf], { color: K.cur }, { dur: 0.3 }).fadeIn(lOf).indicate(chips[iOf], { color: K.cur });
    });
    s.step(`“healthcare” after “with a particular emphasis on” scores ${f2(bits[iHc])} bits, a probability of about 1 in ${fmt(Math.pow(2, bits[iHc]))}. The model could not have guessed the domain, so the word carries information the rest of the sentence does not.`, t => {
      t.to(bars[iOf], { color: K.r }, { dur: 0.3 }).fadeOut(lOf, { dur: 0.3 }).to(bars[iHc], { color: K.cur }, { dur: 0.3 }).fadeIn(lHc).indicate(chips[iHc], { color: K.cur });
    });
    s.step(`To keep half of the ${NT}-token prompt, keep its ${keepN} most surprising tokens. Here that puts the cut at ${f2(cut)} bits, the dashed red line. In this sentence ${dropped.length} tokens fall below it and are <span class="k-del">struck out</span>: ${dropped.map(i => '“' + S.tokens[i].trim() + '”').join(', ')}.`, t => {
      t.to(bars[iHc], { color: K.r }, { dur: 0.3 }).fadeOut(lHc, { dur: 0.3 }).then().fadeIn(cutLines);
      dropped.forEach(i => t.to(chips[i], { textColor: K.del, stroke: K.del, fill: K.del }, { dur: 0.4 }).to(bars[i], { color: K.del }, { dur: 0.4 }));
      t.then().fadeIn(strikes, { lag: 0.04 });
    });
    s.step(`Read what is left in order. It keeps the tokens the model could not predict; what it loses is mostly the small words that make the sentence grammatical, plus a few predictable content words. ${kept.length} of ${end} tokens survive. Whether a large model still understands the task from this has to be measured on the task; this page did not measure it.`, t => {
      t.fadeIn([outHead, out], { lag: 0.2 });
    });
    s.step(`The book’s editor deleted a different set by hand: the grey underline marks the ${bookN} tokens of this sentence inside the span the book removed. Only ${inBook.length} of the ${dropped.length} tokens the scorer dropped lie in it. The editor removed a whole phrase, including ${bookKept.map(i => '“' + S.tokens[i].trim() + '” (' + f2(bits[i]) + ' bits)').join(' and ')}, which the scorer keeps, and kept ${outside.map(i => '“' + S.tokens[i].trim() + '”').join(', ')}, which the scorer drops.`, t => {
      t.fadeIn(under, { lag: 0.03 }).then().fadeIn(note);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch03c]', fn.name, e); } };
  [sceneThree, sceneSearch, sceneSoft, sceneDistill, scenePrefix, sceneWhere, sceneCompress, sceneSelfInfo].forEach(run);
})();
