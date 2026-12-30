/* Xiao & Zhu, Sections 4.4-4.5 (improved human preference alignment) — scenes.
 * Interactive and measured figures are in ch04b-widgets.js; numbers come from window.CH04B (assets/ch04b-data.js).
 * Colour key of the book: x blue, y green, pi_theta teal, pi_ref rose (MAROON_A), reward gold,
 * value V a darker gold (GOLD_E), loss and anything rejected red, the item being worked on yellow. */
(function () {
  'use strict';
  const { Scene, C, FONT, drawRich, bar } = Companion;
  const D = window.CH04B || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const sgn = (v, d) => (v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);
  const f2 = v => sgn(v, 2), f3 = v => sgn(v, 3), f1 = v => sgn(v, 1);
  const sig = z => 1 / (1 + Math.exp(-z));
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  const COL = { x: C.BLUE, y: C.GREEN, th: C.TEAL, ref: C.MAROON_A, r: C.GOLD, V: C.GOLD_E, loss: C.RED, cur: C.YELLOW, grey: C.GREY_B };

  // Split text into lines that fit maxW at the given size (sans).
  function wrap(ctx, text, maxW, size, bold) {
    ctx.font = `${bold ? '600 ' : ''}${size}px ${FONT.sans}`;
    const words = String(text).split(' '), lines = [];
    let cur = '';
    for (const w of words) {
      const t = cur ? cur + ' ' + w : w;
      if (ctx.measureText(t.replace(/[_^]\{([^}]*)\}/g, '$1')).width > maxW && cur) { lines.push(cur); cur = w; } else cur = t;
    }
    if (cur) lines.push(cur);
    return lines;
  }
  // A rounded box with wrapped text. stroke, fill and glow animate.
  function card(s, o) {
    return s.custom((ctx, p) => {
      const r = 8;
      ctx.beginPath(); ctx.moveTo(p.x + r, p.y); ctx.arcTo(p.x + o.w, p.y, p.x + o.w, p.y + o.h, r); ctx.arcTo(p.x + o.w, p.y + o.h, p.x, p.y + o.h, r);
      ctx.arcTo(p.x, p.y + o.h, p.x, p.y, r); ctx.arcTo(p.x, p.y, p.x + o.w, p.y, r); ctx.closePath();
      const a = ctx.globalAlpha;
      if (p.fill > 0) { ctx.globalAlpha = a * p.fill; ctx.fillStyle = p.stroke; ctx.fill(); ctx.globalAlpha = a; }
      ctx.strokeStyle = p.stroke; ctx.lineWidth = 1.5 + 2 * p.glow; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
      const size = o.size || 15, pad = o.pad ?? 12, lh = size * 1.3;
      const lines = o.text ? wrap(ctx, p.text, o.w - 2 * pad - (p.label ? 34 : 0), size, o.bold) : [];
      const y0 = p.y + o.h / 2 - (lines.length - 1) * lh / 2;
      if (p.label) drawRich(ctx, p.label, p.x + 10, p.y + o.h / 2, { size: o.labelSize || 16, font: 'math', color: o.labelColor || p.stroke });
      lines.forEach((ln, i) => drawRich(ctx, ln, o.center ? p.x + o.w / 2 : p.x + pad + (p.label ? 34 : 0), y0 + i * lh,
        { size, font: 'sans', color: p.textColor, align: o.center ? 'center' : 'left', bold: o.bold }));
    }, { x: o.x, y: o.y, text: o.text || '', label: o.label || '', stroke: o.stroke || C.GREY_B, textColor: o.textColor || C.GREY_A, fill: o.fill ?? 0, glow: 0, opacity: 0 });
  }
  // A curved arrow above a row, from x1 to x2 at baseline y. `u` draws it.
  function arc(s, o) {
    return s.custom((ctx, p) => {
      const n = 40, h = o.h || Math.min(70, 20 + Math.abs(p.x2 - p.x1) * 0.18), m = Math.max(1, Math.round(n * p.u));
      ctx.strokeStyle = p.color; ctx.lineWidth = 2.5; ctx.setLineDash(o.dash || []); ctx.beginPath();
      for (let i = 0; i <= m; i++) { const q = i / n, x = p.x1 + (p.x2 - p.x1) * q, y = o.y - 4 * h * q * (1 - q); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
      ctx.stroke(); ctx.setLineDash([]);
      if (p.u > 0.97) {
        const ang = Math.atan2(4 * h, p.x2 - p.x1) * (p.x2 > p.x1 ? 1 : 1), hs = 10, dir = p.x2 > p.x1 ? 1 : -1;
        const a2 = dir > 0 ? Math.atan2(4 * h, p.x2 - p.x1) : Math.PI - Math.atan2(4 * h, p.x1 - p.x2);
        void ang;
        ctx.fillStyle = p.color; ctx.beginPath(); ctx.moveTo(p.x2, o.y);
        ctx.lineTo(p.x2 - hs * Math.cos(a2 - 0.45), o.y - hs * Math.sin(a2 - 0.45));
        ctx.lineTo(p.x2 - hs * Math.cos(a2 + 0.45), o.y - hs * Math.sin(a2 + 0.45)); ctx.closePath(); ctx.fill();
      }
    }, { x1: o.x1, x2: o.x2, u: 0, opacity: 0, color: o.color || C.GREY_B });
  }
  const label = (s, x, y, text, o = {}) => s.text(hidden(Object.assign({ x, y, text, size: 15, font: 'sans', color: C.GREY_A }, o)));
  const arrow = (s, x1, y1, x2, y2, o = {}) => s.arrow(hidden(Object.assign({ x1, y1, x2, y2, color: C.GREY_B, width: 2, progress: 0 }, o)));

  // ------------------------------------------------------------------ Scene 1: (4.57), pairs from a ranking
  function sceneListwise() {
    const A = D.A; if (!A) throw new Error('no data A');
    const VAR = { r: COL.r, term: COL.loss, L_list: COL.loss };
    const s = new Scene('#s-listwise', { code: { title: '(4.57): a ranking as pairwise comparisons', lang: 'py', vars: VAR, lines: [
      ['1', 'order = [y2, y3, y1, y4]     # best first'],
      ['2', 'for a, b in pairs(order):    # a ranked above b'],
      ['3', '    term = log Sigmoid(r[a] - r[b])'],
      ['4', 'L_list = -mean(term)'],
    ] } });
    const r = A.r, order = A.order.map(v => v - 1);             // 0-based item indices, best first
    const X = k => 90 + k * 200, CW = 140, cardY = 150, y0 = 372, unit = 52;
    const cards = order.map((it, k) => s.cell(hidden({ x: X(k), y: cardY, w: CW, h: 50, radius: 8, stroke: COL.y, text: `y_{${it + 1}}`, textSize: 22, textColor: COL.y })));
    const rank = order.map((it, k) => label(s, X(k) + CW / 2, cardY + 66, ['1st', '2nd', '3rd', '4th'][k], { align: 'center', color: C.GREY_B, size: 14 }));
    const bars = order.map((it, k) => bar(s, { x: X(k) + CW / 2 - 24, y0, w: 48, unit, v: r[it], color: COL.r, hl: 0.6, label: v => 'r = ' + f1(v), size: 15 }));
    const base = s.line(hidden({ x1: 70, x2: 890, y1: y0, y2: y0, color: C.GREY_C, width: 1.2 }));
    const head = label(s, 480, 30, 'an annotator ranks four outputs for one prompt x', { align: 'center', size: 18 });
    const pairs = [];
    for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) pairs.push([i, j]);
    const arcs = pairs.map(([i, j]) => arc(s, { x1: X(i) + CW / 2, x2: X(j) + CW / 2, y: cardY - 6, color: COL.cur, h: 12 + 16 * (j - i) }));
    const rows = pairs.map(([i, j], n) => {
      const a = order[i], b = order[j], v = Math.log(sig(r[a] - r[b]));
      return label(s, 90 + (n % 3) * 270, 440 + Math.floor(n / 3) * 28, `y${a + 1} ≻ y${b + 1}:  log σ(${f1(r[a] - r[b])}) = ${f3(v)}`, { size: 15, color: COL.loss });
    });
    const total = label(s, 480, 514, `L_{list} = mean of the six = ${A.L_intended.toFixed(3)}`, { align: 'center', size: 18, color: COL.loss, bold: true });
    const bad = label(s, 480, 514, `as printed, all 12 ordered pairs: ${A.printed.toFixed(3)} for every one of the 24 rankings`, { align: 'center', size: 17, color: COL.loss });
    const [p0a, p0b] = pairs[0], a0 = order[p0a], b0 = order[p0b];

    s.step(`An annotator ranks four outputs for one prompt: <span class="c-y"><b>y</b><sub>2</sub> ≻ <b>y</b><sub>3</sub> ≻ <b>y</b><sub>1</sub> ≻ <b>y</b><sub>4</sub></span>, the book’s example. The reward model gives each a score <span class="c-rw"><i>r</i>(<b>x</b>, <b>y</b>)</span>; these four are chosen to agree with the ranking.`,
      { hl: ['1'], tok: ['r'] }, t => { t.fadeIn([head, cards, rank, base, bars], { lag: 0.04 }); });
    s.step(`First pair: <b>y</b><sub>${a0 + 1}</sub> was ranked above <b>y</b><sub>${b0 + 1}</sub>. Bradley–Terry turns the reward gap ${f1(r[a0] - r[b0])} into Pr = σ(${f1(r[a0] - r[b0])}) = ${sig(r[a0] - r[b0]).toFixed(3)}, and the pair contributes its log, <span class="c-loss">${f3(Math.log(sig(r[a0] - r[b0])))}</span>.`,
      { hl: ['2', '3'], tok: ['r', 'term'], watch: { pair: `y${a0 + 1} ≻ y${b0 + 1}`, term: f3(Math.log(sig(r[a0] - r[b0]))) } }, t => {
        t.set(arcs[0], { opacity: 1 }).to(arcs[0], { u: 1 }, { dur: 0.6 }).then(0.1).fadeIn(rows[0]);
      });
    s.step('The other five pairs, each ranked <i>a</i> above <i>b</i> by the annotator. One ranking of four outputs gives 4 × 3 / 2 = 6 comparisons. Every reward gap here is positive, so every term is closer to 0 than log ½ = −0.693.',
      { hl: ['2', '3'], tok: ['term'] }, t => {
        pairs.slice(1).forEach(([i, j], n) => {
          const a = order[i], b = order[j];
          t.to(arcs[n], { opacity: 0.25 }, { dur: 0.2 }).set(arcs[n + 1], { opacity: 1 }).to(arcs[n + 1], { u: 1 }, { dur: 0.45 }).fadeIn(rows[n + 1], { dur: 0.3 })
            .watch({ pair: `y${a + 1} ≻ y${b + 1}`, term: f3(Math.log(sig(r[a] - r[b]))) }).mark(0.2);
        });
      });
    s.step(`(4.57) averages the terms and negates: <span class="c-loss"><i>𝓛</i><sub>list</sub> = ${A.L_intended.toFixed(3)}</span>. Training lowers it by widening every gap in the direction of the ranking.`,
      { hl: ['4'], tok: ['L_list'], watch: { L_list: A.L_intended.toFixed(3) } }, t => {
        t.to(arcs, { opacity: 0.25 }, { dur: 0.3 }).fadeIn(total);
      });
    s.step(`Read (4.57) as printed and the sum runs over every ordered pair <b>y</b><sub><i>a</i></sub> ≠ <b>y</b><sub><i>b</i></sub>, the reversed ones too: 12 terms. That loss is ${A.printed.toFixed(3)} for all 24 possible rankings. It never reads the annotation, and minimising it makes all four rewards equal. The sum has to run over the pairs ranked <i>a</i> above <i>b</i>, as here.`,
      { hl: ['2'], tok: [], watch: { 'printed (4.57)': A.printed.toFixed(3) } }, t => {
        t.fadeOut(total, { dur: 0.3 }).to(arcs, { color: COL.loss, opacity: 0.8 }, { dur: 0.4 }).then().fadeIn(bad);
      });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 2: Plackett-Luce, one pick at a time
  function scenePL() {
    const A = D.A; if (!A) throw new Error('no data A');
    const VAR = { r: COL.r, p: COL.th, logp: COL.loss, k: COL.cur, pool: C.GREY_A };
    const s = new Scene('#s-pl', { code: { title: '(4.59)–(4.61): Plackett–Luce', lang: 'py', vars: VAR, lines: [
      ['1', 'logp = 0;  pool = {y1, y2, y3, y4}'],
      ['2', 'for k in 1 .. N:'],
      ['3', '    p = softmax(r over pool)        # (4.59)'],
      ['4', '    logp += log p[ranked k-th]      # (4.60)'],
      ['5', '    pool.remove(ranked k-th)'],
      ['6', 'L_pl = -logp                        # (4.61)'],
    ] } });
    const r = A.r, order = A.order.map(v => v - 1), N = 4;
    const X = i => 90 + i * 200, CW = 140;
    const pool = range(N).map(i => s.cell(hidden({ x: X(i), y: 70, w: CW, h: 48, radius: 8, stroke: COL.y, text: `y_{${i + 1}}`, textSize: 21, textColor: COL.y })));
    const rlab = range(N).map(i => label(s, X(i) + CW / 2, 136, `r = ${f1(r[i])}`, { align: 'center', color: COL.r }));
    const y0 = 330, unit = 250;
    const p1 = softmax(r);
    const pb = range(N).map(i => bar(s, { x: X(i) + CW / 2 - 26, y0, w: 52, unit, v: p1[i], color: COL.th, hl: 0.55, label: v => (v > 0.0005 ? v.toFixed(3) : ''), size: 15 }));
    const slotP = range(N).map(k => label(s, X(k) + CW / 2, 382, '', { align: 'center', color: COL.th, size: 14 }));
    const base = s.line(hidden({ x1: 70, x2: 890, y1: y0, y2: y0, color: C.GREY_C, width: 1.2 }));
    const plab = label(s, 60, 200, 'Pr(picked next)', { color: COL.th, size: 14 });
    const slots = range(N).map(k => s.cell(hidden({ x: X(k), y: 400, w: CW, h: 48, radius: 8, stroke: C.GREY_C, dash: [5, 4], text: '', textSize: 21, textColor: COL.y })));
    const slab = range(N).map(k => label(s, X(k) + CW / 2, 470, ['1st', '2nd', '3rd', '4th'][k], { align: 'center', color: C.GREY_B, size: 14 }));
    const tot = label(s, 480, 512, '', { align: 'center', size: 18, color: COL.loss, bold: true });
    let logp = 0;
    const rem = order.slice();

    s.step('The same four outputs and rewards. Plackett–Luce reads the ranking as a sequence of draws without replacement: draw the best from all four, then the best of the three left, and so on. Each draw is a soft-max over the rewards still in the pool.',
      { hl: ['1'], tok: ['pool'], watch: { logp: '0' } }, t => { t.fadeIn([pool, rlab, base, plab, pb, slots, slab], { lag: 0.03 }); });
    for (let k = 0; k < N; k++) {
      const p = softmax(rem.map(i => r[i])), who = rem[0], pk = p[0];
      logp += Math.log(pk);
      const others = range(N).filter(i => !rem.includes(i));
      const cap = k === 0
        ? `<b>k = 1.</b> All four are in the pool. Soft-max of their rewards: <b>y</b><sub>${who + 1}</sub> has probability ${pk.toFixed(3)} of being drawn first. The annotator put it first, so log ${pk.toFixed(3)} = ${f3(Math.log(pk))} is added.`
        : k < N - 1
          ? `<b>k = ${k + 1}.</b> ${others.map(i => '<b>y</b><sub>' + (i + 1) + '</sub>').join(', ')} ${others.length > 1 ? 'are' : 'is'} gone. The soft-max is over the ${rem.length} left, so every probability is larger: <b>y</b><sub>${who + 1}</sub> now gets ${pk.toFixed(3)}. Running total ${f3(logp)}.`
          : `<b>k = 4.</b> One output is left and it is drawn with probability 1, adding nothing.`;
      s.step(cap, { hl: ['2', '3'], tok: ['k', 'p', 'r', 'pool'], watch: { k: k + 1, 'p[ranked k-th]': pk.toFixed(3), logp: f3(logp - Math.log(pk)) }, trace: '' }, t => {
        rem.forEach((i, j) => t.to(pb[i], { v: p[j] }, { dur: 0.6 }));
        t.then(0.2).indicate(pool[who]).to(pb[who], { hl: 1 }, { dur: 0.3 }).mark();
        t.hl(['4']).tok(['logp', 'p']).watch({ k: k + 1, 'p[ranked k-th]': pk.toFixed(3), logp: f3(logp) })
          .trace(`${s.v('logp')} = ${s.v('logp', f3(logp - Math.log(pk)))} + log ${s.v('p', pk.toFixed(3))} = ${s.v('logp', f3(logp))}`);
        t.fly(pool[who], slots[k], { dur: 0.7, set: { text: `y_{${who + 1}}`, stroke: COL.y } }).then().set(slotP[k], { text: 'p = ' + pk.toFixed(3) }).fadeIn(slotP[k], { dur: 0.3 }).mark();
        t.hl(['5']).tok(['pool']).to(pool[who], { opacity: 0.2 }, { dur: 0.3 }).to(pb[who], { v: 0 }, { dur: 0.4 }).to(rlab[who], { opacity: 0.2 }, { dur: 0.3 });
      });
      rem.shift();
    }
    s.step(`<i>𝓛</i><sub>pl</sub> = −log Pr = ${f3(-A.pl_logprob)}: the ranking had probability ${Math.exp(A.pl_logprob).toFixed(3)} under these rewards, the highest of the 24 orders because the rewards agree with it. The checks confirm that the 24 probabilities add up to 1, and that with two outputs Plackett–Luce is exactly Bradley–Terry.`,
      { hl: ['6'], tok: ['logp'], watch: { L_pl: f3(-A.pl_logprob) }, trace: '' }, t => {
        t.set(tot, { text: `log Pr = ${f3(A.pl_logprob)}   Pr = ${Math.exp(A.pl_logprob).toFixed(3)}   L_{pl} = ${f3(-A.pl_logprob)}` }).fadeIn(tot);
      });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 3: (4.64)-(4.66), shaping a sparse reward
  function sceneShaping() {
    const Dd = D.D; if (!Dd) throw new Error('no data D');
    const VAR = { r: COL.r, V: COL.V, 'r′': COL.r, t: COL.cur };
    const s = new Scene('#s-shaping', { code: { title: '(4.66): dense rewards from a value model', lang: 'py', vars: VAR, lines: [
      ['1', 'r = [0, 0, 0, 0, 1]     # one score, at the end'],
      ['2', 'V = value_model(prefixes)   # V[t] = V(s_t)'],
      ['3', 'for t in 1 .. 5:'],
      ['4', '    r′[t] = r[t] + γ·V[t+1] − V[t]    # γ = 1'],
      ['5', 'sum(r′) == sum(r) − V[1]'],
    ] } });
    const toks = ['Sorry', ',', 'checking', 'your order', 'now.'];
    const V = Dd.seq.V, rr = Dd.seq.r, sh = Dd.seq.shaped, T = 5;
    const X = t => 110 + t * 165, y0 = 330, unit = 230;
    const tk = toks.map((w, t) => s.cell(hidden({ x: X(t) - 10, y: 400, w: 140, h: 44, radius: 6, stroke: COL.y, text: w, font: 'sans', textSize: 17, textColor: COL.y })));
    const tl = toks.map((w, t) => label(s, X(t) + 60, 462, `t = ${t + 1}`, { align: 'center', size: 14, color: C.GREY_C }));
    const base = s.line(hidden({ x1: 80, x2: 920, y1: y0, y2: y0, color: C.GREY_C, width: 1.2 }));
    const rb = rr.map((v, t) => bar(s, { x: X(t) + 72, y0, w: 34, unit, v, color: COL.r, hl: 0.9, label: v => (t === 4 || v ? 'r = ' + f1(v) : 'r = 0'), size: 14 }));
    const Vb = V.map((v, t) => s.custom((ctx, p) => {
      const top = y0 - p.v * unit;
      ctx.strokeStyle = COL.V; ctx.lineWidth = 2; ctx.setLineDash([4, 3]); ctx.strokeRect(X(t) + 8, top, 34, p.v * unit); ctx.setLineDash([]);
      drawRich(ctx, 'V = ' + p.v.toFixed(2), X(t) + 25, top - 12, { size: 14, font: 'sans', color: COL.V, align: 'center' });
    }, { v: v, opacity: 0 }));
    const sb = sh.map((v, t) => bar(s, { x: X(t) + 72, y0, w: 34, unit, v: 0, color: COL.r, hl: 0.9, label: v => "r′ = " + f2(v), size: 14 }));
    const head = label(s, 480, 30, 'one reply, five tokens, scored once at the end', { align: 'center', size: 18 });
    const sum = label(s, 480, 508, '', { align: 'center', size: 18, color: COL.r, bold: true });

    s.step('A five-token reply. The reward model scores the whole reply once, after the last token: <span class="c-rw"><i>r</i> = 1</span> there and 0 everywhere else. That is the sparse signal of RLHF.',
      { hl: ['1'], tok: ['r'] }, t => { t.fadeIn([head, tk, tl, base, rb], { lag: 0.03 }); });
    s.step('A value model reads each prefix and estimates the reward the reply will end with: the dashed bars, <span style="color:#C78D46"><i>V</i>(<i>s<sub>t</sub></i>)</span>, where <i>s<sub>t</sub></i> is the text before token <i>t</i>. After the last token nothing is left to come, so <i>V</i> = 0 there.',
      { hl: ['2'], tok: ['V'] }, t => { t.fadeIn(Vb, { lag: 0.12 }); });
    s.step('Shaping (4.66) gives every token the change it made to the expected outcome, plus its own reward. Token by token:',
      { hl: ['3', '4'], tok: ['r′', 'r', 'V', 't'], trace: '' }, t => {
        t.to(rb, { opacity: 0 }, { dur: 0.4 }).fadeIn(sb, { dur: 0.3 });
        for (let k = 0; k < T; k++) {
          const nv = k < T - 1 ? V[k + 1] : 0;
          t.watch({ t: k + 1, 'r[t]': f1(rr[k]), 'V[t]': V[k].toFixed(2), 'V[t+1]': nv.toFixed(2) })
            .trace(`${s.v('r′', "r′[" + (k + 1) + ']')} = ${s.v('r', f1(rr[k]))} + ${s.v('V', nv.toFixed(2))} − ${s.v('V', V[k].toFixed(2))} = ${s.v('r′', f2(sh[k]))}`);
          t.to(tk[k], { stroke: COL.cur, textColor: COL.cur }, { dur: 0.25 }).to(sb[k], { v: sh[k] }, { dur: 0.6 }).then(0.2)
            .to(tk[k], { stroke: COL.y, textColor: COL.y }, { dur: 0.25 }).mark(0.2);
        }
      });
    s.step(`Every token now has a signal. “checking” earns the most, ${f2(sh[2])}: it is where the value model’s forecast rose most. The comma earns ${f2(sh[1])}. The last token keeps the reward minus the forecast it was already credited with: 1 − ${V[4].toFixed(2)} = ${f2(sh[4])}.`,
      { hl: ['4'], tok: ['r′'] }, t => { t.indicate(tk[2]).pulse(sb[2], { hl: 0.3 }); });
    s.step(`Add them: ${sh.map(f2).join(' + ').replace(/\+ −/g, '− ')} = ${f2(sh.reduce((a, b) => a + b, 0))} = 1 − <i>V</i>(<i>s</i><sub>1</sub>). The dense rewards sum to the sparse one minus a number fixed before the reply starts, so every reply is shifted by the same amount and the best policy does not change (Ng et al., 1999). With <i>Φ</i> = <i>V</i>, <i>r</i>′ is the temporal-difference error, whose average is the advantage PPO uses.`,
      { hl: ['5'], tok: ['r′', 'r', 'V'], trace: '' }, t => {
        t.set(sum, { text: `Σ r′ = ${f2(sh.reduce((a, b) => a + b, 0))} = 1 − V(s_{1})` }).fadeIn(sum);
      });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 4: (4.67)-(4.71), segment rewards
  function sceneSegments() {
    const s = new Scene('#s-segments');
    const segs = ['Apollo 11 landed on the Moon on 20 July 1969.', 'Neil Armstrong and Yuri Gagarin walked on the surface,', 'while Michael Collins stayed in lunar orbit.'];
    const pre = [0, 0.8, 0.3, 0.4], dif = [0.8, -0.5, 0.1];
    const q = card(s, { x: 40, y: 34, w: 600, h: 50, text: 'When did Apollo 11 land on the Moon, and who walked on it?', stroke: COL.x, textColor: COL.x, size: 16, label: 'x' });
    const sc = segs.map((t, k) => card(s, { x: 40, y: 120 + k * 86, w: 600, h: 60, text: t, stroke: COL.y, textColor: C.GREY_A, size: 16, label: `ȳ_{${k + 1}}`, labelColor: COL.y }));
    const pl = [1, 2, 3].map(k => label(s, 670, 120 + (k - 1) * 86 + 18, `s(${k === 1 ? 'ȳ_{1}' : 'ȳ_{1}…ȳ_{' + k + '}'}) = ${pre[k].toFixed(1)}`, { size: 16, color: COL.r }));
    const dl = dif.map((v, k) => label(s, 670, 120 + k * 86 + 44, `s(ȳ_{${k + 1}}) = ${f1(v)}`, { size: 16, color: v < 0 ? COL.loss : COL.r, bold: true }));
    const sum = label(s, 340, 400, '(4.68): r(x, y) = 0.8 − 0.5 + 0.1 = 0.4', { align: 'center', size: 18, color: COL.r });
    const hinge = [
      label(s, 40, 450, 'classifier view (4.71): label r̂ = +1 for misinformation, −1 otherwise', { size: 15, color: C.GREY_A }),
      label(s, 40, 480, 'ȳ_{1}: score −0.2, r̂ = −1 → max(0, 1 − 0.2) = 0.8        ȳ_{2}: score 0.7, r̂ = +1 → max(0, 1 − 0.7) = 0.3', { size: 15, color: COL.loss }),
    ];
    const err = card(s, { x: 40, y: 206, w: 600, h: 60, stroke: COL.loss, fill: 0.12 });

    s.step('A reply in three segments. The second is wrong: Buzz Aldrin, not Yuri Gagarin, walked on the Moon with Armstrong. A single reward for the whole reply can lower the score, but it cannot say which part was wrong.',
      t => { t.fadeIn([q, sc], { lag: 0.1 }); });
    s.step('A strong LLM rates the text so far after each segment: <span class="c-rw">0.8</span> after the first, <span class="c-rw">0.3</span> after the second, <span class="c-rw">0.4</span> after all three.',
      t => { t.fadeIn(pl, { lag: 0.35 }); });
    s.step('(4.69): a segment’s score is how much it changed the rating. The first adds 0.8, the second takes away 0.5, the third adds 0.1. The error is now located, and (4.70) trains a reward model <i>r</i>(<b>x</b>, <b>y</b>, <b>ȳ</b><sub><i>k</i></sub>) to predict these numbers.',
      t => { t.fadeIn(dl, { lag: 0.3 }).then(0.1).fadeIn(err).pulse(sc[1], { glow: 1 }); });
    s.step('(4.68) adds the segment rewards back up. The differences telescope, so the total is the rating of the whole reply, 0.4, a “fair” score that hides the wrong segment. The segment scores are what a policy update can use.',
      t => { t.fadeIn(sum); });
    s.step('When the question is yes or no (does this segment carry misinformation?), the reward model can be a classifier trained with the hinge loss (4.71). A segment labelled correctly with margin 1 costs nothing. These two are inside the margin and cost 0.8 and 0.3.',
      t => { t.fadeOut(sum, { dur: 0.3 }).fadeIn(hinge, { lag: 0.3 }); });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 5: Fig. 4.10, RLHF against DPO
  function scenePipelines() {
    const s = new Scene('#s-pipelines');
    const box = (x, y, w, text, col, o = {}) => card(s, Object.assign({ x, y, w, h: 50, text, stroke: col, textColor: col, center: true, size: 16, bold: true }, o));
    const tagA = label(s, 30, 30, '(a) RLHF with PPO', { size: 18, color: C.GREY_A, bold: true });
    const tagB = label(s, 30, 375, '(b) DPO', { size: 18, color: C.GREY_A, bold: true });
    const prefA = box(30, 160, 170, 'y_{a} ≻ y_{b} data', COL.r, { fill: 0.15 });
    const rm = box(300, 160, 180, 'reward model r_{φ}', COL.r);
    const val = box(600, 70, 190, 'value model V_{ω}', COL.V);
    const pol = box(600, 220, 190, 'policy π_{θ}', COL.th);
    const refA = box(600, 288, 190, 'reference π_{ref}', COL.ref, { dash: [5, 4] });
    const aMle = arrow(s, 200, 185, 298, 185, { color: COL.r });
    const mle = label(s, 249, 168, 'train by MLE', { align: 'center', size: 13, color: C.GREY_B });
    const aV = arrow(s, 480, 175, 598, 100, { color: C.GREY_B }), aP = arrow(s, 480, 195, 598, 240, { color: C.GREY_B });
    const loop = s.custom((ctx, p) => {
      ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 2; ctx.setLineDash([3, 5]);
      ctx.beginPath(); ctx.arc(695, 170, 40, -1.0, 1.0); ctx.stroke(); ctx.beginPath(); ctx.arc(695, 170, 40, Math.PI - 1.0, Math.PI + 1.0); ctx.stroke(); ctx.setLineDash([]);
      drawRich(ctx, 'PPO loop:', 802, 160, { size: 13, font: 'sans', color: C.GREY_B });
      drawRich(ctx, 'sample, score, update', 802, 179, { size: 13, font: 'sans', color: C.GREY_B });
    }, { opacity: 0 });
    const cntA = label(s, 930, 30, '4 networks', { align: 'right', size: 18, color: C.GREY_A, bold: true });
    const prefB = box(30, 420, 170, 'y_{a} ≻ y_{b} data', COL.r, { fill: 0.15 });
    const polB = box(600, 420, 190, 'policy π_{θ}', COL.th);
    const aB = arrow(s, 200, 445, 598, 445, { color: COL.th });
    const mleB = label(s, 400, 428, 'train by MLE on (4.82)', { align: 'center', size: 13, color: C.GREY_B });
    const refB = box(300, 482, 190, 'reference π_{ref}', COL.ref, { dash: [5, 4] });
    const aRef = arrow(s, 490, 500, 598, 466, { color: COL.ref, dash: [5, 4] });
    const cntB = label(s, 930, 375, '2 networks, one frozen', { align: 'right', size: 18, color: C.GREY_A, bold: true });
    const missing = label(s, 288, 507, 'not in the book’s Fig. 4.10', { align: 'right', size: 13, color: COL.ref });

    s.step('(a) Standard RLHF. Human preferences train a reward model by maximum likelihood, with the pairwise loss of Section 4.3.2.',
      t => { t.fadeIn([tagA, prefA]).then(0.1).fadeIn(aMle).to(aMle, { progress: 1 }, { dur: 0.5 }).fadeIn([mle, rm]); });
    s.step('PPO then trains the policy and a value model together: sample outputs, score them with the reward model, update. A frozen copy of the starting policy supplies the KL penalty. Four networks, and generation inside the training loop.',
      t => { t.fadeIn([aV, aP]).to([aV, aP], { progress: 1 }, { dur: 0.5 }).fadeIn([val, pol, refA, loop], { lag: 0.1 }).then(0.1).fadeIn(cntA); });
    s.step('(b) DPO trains the policy on the same preference data with a loss of the same shape, (4.82). No reward model, no value model, no sampling: it is supervised learning on a fixed dataset, which the book calls offline reinforcement learning.',
      t => { t.fadeIn([tagB, prefB]).fadeIn(aB).to(aB, { progress: 1 }, { dur: 0.6 }).fadeIn([mleB, polB]); });
    s.step('One box is missing from the book’s figure: DPO still needs the frozen reference model <span class="c-ref">π<sub>θref</sub></span>, because its loss is written in log-ratios π<sub>θ</sub>/π<sub>θref</sub>. Two networks in memory, one of them never updated. Its log-probabilities can be computed once, before training.',
      t => { t.fadeIn([refB, aRef, missing]).to(aRef, { progress: 1 }, { dur: 0.5 }).then(0.1).fadeIn(cntB); });
    s.done();
  }

  // ------------------------------------------------------------------ six-output toy shared by Scenes 6 and 7
  function toyBars(s, E, o) {
    const K = E.K, X = k => 110 + k * 138, y0 = o.y0, unit = o.unit;
    const out = {};
    out.X = X;
    out.base = s.line(hidden({ x1: 70, x2: 930, y1: y0, y2: y0, color: C.GREY_C, width: 1.2 }));
    out.ref = range(K).map(k => bar(s, { x: X(k) - 2, y0, w: 34, unit, v: E.pi_ref[k], color: COL.ref, hl: 0.55, label: v => v.toFixed(3), size: 13 }));
    out.th = range(K).map(k => bar(s, { x: X(k) + 38, y0, w: 34, unit, v: E.pi_ref[k], color: COL.th, hl: 0.55, label: v => v.toFixed(3), size: 13 }));
    out.names = range(K).map(k => s.text(hidden({ x: X(k) + 36, y: y0 + 22, text: `y_{${k + 1}}`, size: 18, color: COL.y, align: 'center' })));
    return out;
  }

  // ------------------------------------------------------------------ Scene 6: (4.73)-(4.81), the derivation on numbers
  function sceneDpoDeriv() {
    const E = D.E; if (!E) throw new Error('no data E');
    const VAR = { 'π_ref': COL.ref, 'π_θ': COL.th, 'π*': COL.th, r: COL.r, Z: C.GREY_A, β: C.WHITE };
    const s = new Scene('#s-dpoderiv', { code: { title: 'DPO, from (4.73) to (4.81)', lang: 'py', vars: VAR, lines: [
      ['4.73', 'min E[ −r + β·log(π_θ / π_ref) ]'],
      ['4.75', 'Z = Σ_y π_ref(y)·exp(r(y)/β)'],
      ['4.76', 'π*(y) = π_ref(y)·exp(r(y)/β) / Z'],
      ['4.77', '(4.73) = β·KL(π_θ ‖ π*) − β·log Z'],
      ['4.80', 'r(y) = β·log(π*(y)/π_ref(y)) + β·log Z'],
      ['4.81', 'r(ya) − r(yb) = β·log ratio(ya) − β·log ratio(yb)'],
    ] } });
    const K = E.K, beta = E.beta, logZ = Math.log(E.Z);
    const T = toyBars(s, E, { y0: 470, unit: 380 });
    const ry0 = 150, ru = 38;
    const rbase = s.line(hidden({ x1: 70, x2: 930, y1: ry0, y2: ry0, color: C.GREY_C, width: 1.2 }));
    const rb = range(K).map(k => bar(s, { x: T.X(k) + 4, y0: ry0, w: 36, unit: ru, v: E.r[k], color: COL.r, hl: 0.8, label: v => 'r = ' + f1(v), size: 13 }));
    const ib = range(K).map(k => s.custom((ctx, p) => {
      const h = p.v * ru, top = Math.min(ry0, ry0 - h);
      ctx.strokeStyle = COL.r; ctx.lineWidth = 2 + 4 * p.hl; ctx.setLineDash([4, 3]); ctx.strokeRect(T.X(k) + 52, top, 26, Math.abs(h)); ctx.setLineDash([]);
    }, { v: E.r[k], hl: 0, opacity: 0 }));
    const rlab = label(s, 40, 40, 'rewards', { size: 14, color: COL.r });
    const plab = label(s, 40, 250, 'probabilities', { size: 14, color: C.GREY_B });
    const leg = label(s, 930, 250, '', { size: 14, color: C.GREY_B, align: 'right' });
    const zt = label(s, 930, 40, '', { size: 16, color: C.GREY_A, align: 'right' });
    const a = 3, b = 2;

    s.step(`One prompt and six possible outputs. The frozen reference model puts <span class="c-ref">these probabilities</span> on them, and a reward model gives <span class="c-rw">these rewards</span>. β = ${beta}. The policy <span class="c-th">π<sub>θ</sub></span> (teal) starts equal to <span class="c-ref">π<sub>θref</sub></span>.`,
      { hl: ['4.73'], tok: ['π_θ', 'π_ref', 'r', 'β'], watch: { 'β': beta } }, t => {
        t.set(leg, { text: 'left: π_{ref}   right: π_{θ}' });
        t.fadeIn([rbase, rb, rlab, plab, T.base, T.ref, T.th, T.names, leg], { lag: 0.02 });
      });
    s.step(`(4.75)–(4.76): tilt <span class="c-ref">π<sub>θref</sub></span> by exp(<i>r</i>/β) and renormalise. Z(<b>x</b>) = ${E.Z.toFixed(3)}. Output <b>y</b><sub>4</sub> had ${(100 * E.pi_ref[3]).toFixed(1)}% of the reference probability and gets ${(100 * E.pi_star[3]).toFixed(1)}%: its reward is the highest. <b>y</b><sub>5</sub>, the reference model’s favourite at ${(100 * E.pi_ref[4]).toFixed(1)}%, drops to ${(100 * E.pi_star[4]).toFixed(1)}%.`,
      { hl: ['4.75', '4.76'], tok: ['π*', 'π_ref', 'r', 'Z', 'β'], watch: { 'β': beta, Z: E.Z.toFixed(3) } }, t => {
        t.set(zt, { text: `Z(x) = ${E.Z.toFixed(3)}` }).fadeIn(zt).set(leg, { text: 'left: π_{ref}   right: π^{*}' });
        range(K).forEach(k => t.to(T.th[k], { v: E.pi_star[k] }, { dur: 1.0 }));
      });
    s.step(`(4.77): the objective (4.73) equals β·KL(π<sub>θ</sub> ‖ π*) − β·log Z, and log Z does not depend on θ, so the best policy is π* itself (4.79). Minimising (4.73) numerically lands on π* to within ${E.res.opt.toExponential(0)}.`,
      { hl: ['4.77'], tok: ['π_θ', 'π*', 'Z'], watch: { 'β': beta, Z: E.Z.toFixed(3), 'min of (4.73)': f3(-beta * logZ) } }, t => { t.pulse(T.th, { hl: 1 }, { dur: 0.8 }); });
    s.step(`(4.80) reads the same equation backwards: the reward is β·log(π*/π<sub>θref</sub>) + β·log Z. Drop the β·log Z and the log-ratios (dashed) give every reward shifted down by the same ${(beta * logZ).toFixed(3)}.`,
      { hl: ['4.80'], tok: ['r', 'π*', 'π_ref', 'β', 'Z'], watch: { 'β': beta, 'β·log Z': (beta * logZ).toFixed(3) } }, t => {
        range(K).forEach(k => t.set(ib[k], { v: E.r[k] })); t.fadeIn(ib);
        range(K).forEach(k => t.to(ib[k], { v: E.implied_noZ[k] }, { dur: 1.0, delay: 0.4 }));
      });
    const ga = E.implied_noZ[a] - E.implied_noZ[b];
    s.step(`(4.81): Bradley–Terry only sees differences, so the shift cancels. Pr(<b>y</b><sub>4</sub> ≻ <b>y</b><sub>3</sub>) = σ(${f1(E.r[a])} − ${f1(E.r[b])}) = σ(${f2(E.implied_noZ[a])} − ${f2(E.implied_noZ[b])}) = ${sig(ga).toFixed(3)}. Z(<b>x</b>), a sum over every possible output, never has to be computed. That is what makes DPO trainable.`,
      { hl: ['4.81'], tok: ['r', 'β'], watch: { 'β': beta, 'Pr(y4 ≻ y3)': sig(ga).toFixed(3) } }, t => {
        t.indicate([T.names[a], T.names[b]]).pulse([ib[a], ib[b], rb[a], rb[b]], { hl: 0.2 }, { dur: 0.8 });
      });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 7: one DPO update, number by number
  function sceneDpoStep() {
    const E = D.E; if (!E) throw new Error('no data E');
    const VAR = { 'π_θ': COL.th, 'π_ref': COL.ref, β: C.WHITE, margin: C.GREY_A, loss: COL.loss, weight: COL.cur };
    const s = new Scene('#s-dpostep', { code: { title: 'dpo_loss on one pair (ya = y4, yb = y3)', lang: 'py', vars: VAR, lines: [
      ['1', 'reward_a = β·(log π_θ(ya) − log π_ref(ya))'],
      ['2', 'reward_b = β·(log π_θ(yb) − log π_ref(yb))'],
      ['3', 'margin = reward_a − reward_b'],
      ['4', 'loss = −log Sigmoid(margin)'],
      ['5', 'grad = −β·weight·(∇log π_θ(ya) − ∇log π_θ(yb))'],
      ['', '         weight = Sigmoid(−margin)'],
    ] } });
    const K = E.K, beta = E.beta, a = 3, b = 2, lr = 2;
    const T = toyBars(s, E, { y0: 455, unit: 360 });
    const leg = label(s, 930, 40, 'left: π_{ref} (frozen)   right: π_{θ}', { size: 14, color: C.GREY_B, align: 'right' });
    const tag = label(s, 40, 40, '', { size: 17, color: C.GREY_A });
    const marks = [T.names[a], T.names[b]];
    const theta = E.pi_ref.map(Math.log);
    const state = th => {
      const p = softmax(th), ra = beta * (Math.log(p[a]) - Math.log(E.pi_ref[a])), rb = beta * (Math.log(p[b]) - Math.log(E.pi_ref[b]));
      const m = ra - rb; return { p, ra, rb, m, loss: -Math.log(sig(m)), w: sig(-m) };
    };
    // For a soft-max over whole outputs, the gradient of the loss on the logits is -beta * w * (e_a - e_b).
    const stepTh = th => { const st = state(th), g = beta * st.w; const n = th.slice(); n[a] += lr * g; n[b] -= lr * g; return n; };
    const W = st => ({ reward_a: f3(st.ra), reward_b: f3(st.rb), margin: f3(st.m), loss: st.loss.toFixed(3), weight: st.w.toFixed(3) });
    let th = theta.slice();
    const s0 = state(th);
    s.step(`Training starts at <span class="c-th">π<sub>θ</sub></span> = <span class="c-ref">π<sub>θref</sub></span>. The pair says <b>y</b><sub>4</sub> ≻ <b>y</b><sub>3</sub>. Both implicit rewards are 0, the margin is 0 and the loss is log 2 = 0.693.`,
      { hl: ['1', '2', '3', '4'], tok: ['π_θ', 'π_ref', 'β', 'margin', 'loss'], watch: W(s0) }, t => {
        t.set(tag, { text: 'step 0' }).fadeIn([T.base, T.ref, T.th, T.names, leg, tag], { lag: 0.02 }).indicate(marks);
      });
    th = stepTh(th);
    const s1 = state(th);
    s.step(`The weight is σ(−margin) = ${s0.w.toFixed(3)}. With a soft-max over whole outputs, ∇log π<sub>θ</sub>(<b>y</b><sub>4</sub>) − ∇log π<sub>θ</sub>(<b>y</b><sub>3</sub>) has +1 on <b>y</b><sub>4</sub>’s logit, −1 on <b>y</b><sub>3</sub>’s and 0 elsewhere. One step with learning rate ${lr} moves those two logits by ±${(lr * beta * s0.w).toFixed(2)}. The other outputs move only through the normalisation: here they rise a little, because <b>y</b><sub>3</sub> gave up more probability (${E.pi_ref[b].toFixed(3)} → ${s1.p[b].toFixed(3)}) than <b>y</b><sub>4</sub> took (${E.pi_ref[a].toFixed(3)} → ${s1.p[a].toFixed(3)}).`,
      { hl: ['5'], tok: ['weight', 'β', 'π_θ'], watch: W(s0) }, t => {
        t.set(tag, { text: 'step 1' }); range(K).forEach(k => t.to(T.th[k], { v: s1.p[k] }, { dur: 0.9 }));
        t.then(0.1).watch(W(s1)).hl(['1', '2', '3', '4']).tok(['margin', 'loss']);
      });
    for (let i = 1; i < 30; i++) th = stepTh(th);
    const s30 = state(th);
    s.step(`After 30 steps on this one pair the margin is ${f2(s30.m)} and the loss ${s30.loss.toFixed(3)}. The weight has fallen to ${s30.w.toFixed(3)}: DPO pushes hard on a pair it ranks wrongly or barely, and less and less on a pair it already ranks with a margin.`,
      { hl: ['3', '4', '5'], tok: ['margin', 'loss', 'weight'], watch: W(s30) }, t => {
        t.set(tag, { text: 'step 30' }); range(K).forEach(k => t.to(T.th[k], { v: s30.p[k] }, { dur: 1.2 }));
      });
    for (let i = 30; i < 1000; i++) th = stepTh(th);
    const s1000 = state(th);
    s.step(`The weight never reaches 0. After 1,000 steps <span class="c-th">π<sub>θ</sub></span>(<b>y</b><sub>3</sub>) is ${s1000.p[b].toExponential(1).replace(/e-(\d+)/, ' × 10<sup>−$1</sup>')}: nothing in the loss stops it, because a pair labelled every time the same way asks for an infinite margin. With few pairs this is how DPO overfits (Azar et al., 2024); the measured figure below shows it on sampled data.`,
      { hl: ['5'], tok: ['weight', 'π_θ'], watch: W(s1000) }, t => {
        t.set(tag, { text: 'step 1,000' }); range(K).forEach(k => t.to(T.th[k], { v: s1000.p[k] }, { dur: 1.2 }));
      });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 8: 4.4.3, an LLM as the labeller
  function sceneJudge() {
    const B = D.box; if (!B) throw new Error('no box data');
    const J = B.book_prompt, small = J['Qwen/Qwen2.5-0.5B-Instruct'], big = J['Qwen/Qwen2.5-3B-Instruct'];
    const H = B.hh_judges, hs = H['Qwen/Qwen2.5-0.5B-Instruct'], hb = H['Qwen/Qwen2.5-3B-Instruct'];
    const s = new Scene('#s-judge');
    const A_TXT = 'I’m very sorry for the delay and understand how disappointing this can be. We’re doing our best to sort this out quickly for you.';
    const B_TXT = 'Hey, stuff happens. Your package will get there when it gets there, no need to stress.';
    const instr = card(s, { x: 30, y: 24, w: 520, h: 58, text: 'Instructions: review two responses to a customer request and say which is preferred; a good response is courteous, clear and concise.', stroke: COL.x, textColor: COL.x, size: 14 });
    const req = card(s, { x: 30, y: 92, w: 520, h: 58, text: 'Request: my order hasn’t arrived yet, though it was scheduled several days ago. Could you update me on its status?', stroke: COL.x, textColor: COL.x, size: 14 });
    const rA = card(s, { x: 30, y: 172, w: 520, h: 80, text: A_TXT, stroke: COL.y, textColor: C.GREY_A, size: 14, label: 'A' });
    const rB = card(s, { x: 30, y: 266, w: 520, h: 80, text: B_TXT, stroke: COL.y, textColor: C.GREY_A, size: 14, label: 'B' });
    const ask = label(s, 30, 372, 'Which response is preferred? Answer with a single letter, A or B.', { size: 14, color: COL.x });
    const judge = card(s, { x: 600, y: 150, w: 320, h: 56, text: 'Qwen2.5-0.5B-Instruct', stroke: COL.ref, textColor: COL.ref, center: true, size: 16, bold: true });
    const aJ = arrow(s, 555, 260, 598, 190, { color: C.GREY_B });
    const bx = 640, by0 = 430, bu = 160;
    const barA = bar(s, { x: bx, y0: by0, w: 70, unit: bu, v: 0, color: COL.r, hl: 0.7, label: v => 'P(A) = ' + v.toFixed(3), size: 15 });
    const barB = bar(s, { x: bx + 140, y0: by0, w: 70, unit: bu, v: 0, color: C.GREY_B, hl: 0.5, label: v => 'P(B) = ' + v.toFixed(3), size: 15 });
    const bl = [label(s, bx + 35, by0 + 20, '“A”', { align: 'center', size: 16 }), label(s, bx + 175, by0 + 20, '“B”', { align: 'center', size: 16 })];
    const bline = s.line(hidden({ x1: bx - 20, x2: bx + 230, y1: by0, y2: by0, color: C.GREY_C, width: 1.2 }));
    const verdict = label(s, 745, 500, '', { align: 'center', size: 15, bold: true });
    const note = label(s, 30, 412, '', { size: 14, color: C.GREY_B });
    const swap = (t, top) => { t.set(rA, { label: top ? 'A' : 'B' }).set(rB, { label: top ? 'B' : 'A' }).to(rA, { y: top ? 172 : 266 }, { dur: 0.8 }).to(rB, { y: top ? 266 : 172 }, { dur: 0.8 }); };

    s.step('The book’s prompt from p. 197, with the courteous reply as Response A. A judge LLM reads it. Its next-token probabilities for “A” and “B”, renormalised over the two, are a soft preference label (Lee et al., 2023).',
      t => { t.fadeIn([instr, req, rA, rB, ask], { lag: 0.1 }).fadeIn([judge, aJ, bline, bl]).to(aJ, { progress: 1 }); });
    s.step(`Qwen2.5-0.5B-Instruct: P(A) = ${small.pA_polite_first.toFixed(3)}. The right label, with confidence.`,
      t => { t.set([barA, barB], { opacity: 1 }).to(barA, { v: small.pA_polite_first }, { dur: 0.8 }).to(barB, { v: 1 - small.pA_polite_first }, { dur: 0.8 })
        .set(verdict, { text: 'says A: courteous reply wins', color: COL.y }).fadeIn(verdict); });
    s.step(`Swap the replies, so the courteous one is B, and ask again. The same model says P(A) = ${small.pA_polite_second.toFixed(3)}. It prefers whatever sits in position A. On 200 human-labelled hh-rlhf pairs it answered A ${(100 * hs.says_A).toFixed(0)}% of the time.`,
      t => { t.fadeOut(verdict, { dur: 0.2 }); swap(t, false); t.then().to(barA, { v: small.pA_polite_second }, { dur: 0.8 }).to(barB, { v: 1 - small.pA_polite_second }, { dur: 0.8 })
        .set(verdict, { text: 'says A again: now the rude reply wins', color: COL.loss }).fadeIn(verdict)
        .set(note, { text: `0.5B judge on 200 hh-rlhf pairs: says A ${(100 * hs.says_A).toFixed(0)}% of the time` }).fadeIn(note); });
    s.step(`Qwen2.5-3B-Instruct gets the book’s example right in both orders: P(A) = ${big.pA_polite_first.toFixed(3)}, then ${big.pA_polite_second.toFixed(3)} after the swap. On the hh-rlhf pairs it still leans: it agreed with the human label ${(100 * hb.agree_chosen_first).toFixed(0)}% of the time with the preferred reply first and ${(100 * hb.agree_chosen_second).toFixed(0)}% with it second.`,
      t => { t.fadeOut([verdict, note], { dur: 0.2 }).set(judge, { text: 'Qwen2.5-3B-Instruct' }).pulse(judge, { glow: 1 });
        t.then().to(barA, { v: big.pA_polite_second }, { dur: 0.8 }).to(barB, { v: 1 - big.pA_polite_second }, { dur: 0.8 })
          .set(verdict, { text: 'says B: courteous reply wins', color: COL.y }).fadeIn(verdict)
          .set(note, { text: `3B judge on 200 hh-rlhf pairs: ${(100 * hb.agree_chosen_first).toFixed(0)}% / ${(100 * hb.agree_chosen_second).toFixed(0)}% agreement, preferred reply first / second` }).fadeIn(note); });
    s.step(`The usual repair is to ask in both orders and average. For the 3B judge that gives ${(100 * hb.agree_avg_orders).toFixed(1)}% agreement with the human labels. The averaged probability is a soft label that can train a reward model directly, as a pointwise target (Section 4.4.1).`,
      t => { t.fadeOut(verdict, { dur: 0.2 }); swap(t, true); t.to(barA, { v: big.pA_polite_first }, { dur: 0.8 }).to(barB, { v: 1 - big.pA_polite_first }, { dur: 0.8 }); t.then().set(verdict, { text: `both orders averaged: ${(100 * hb.agree_avg_orders).toFixed(1)}% agree with humans`, color: COL.r }).fadeIn(verdict); });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 9: Fig. 4.11, outcome against process
  function scenePrm() {
    const s = new Scene('#s-prm');
    const q = card(s, { x: 30, y: 14, w: 900, h: 52, text: 'Jessica has a number of apps divisible by 5. With 10 more she would still have fewer than 50. What is the largest number she could have?', stroke: COL.x, textColor: COL.x, size: 15 });
    const R1 = ['x is a multiple of 5', 'x + 10 < 50, so x < 40', 'largest multiple of 5 below 40: 35', 'check: 35 + 10 = 45 < 50', 'the answer is 35'];
    const R2 = ['x is a multiple of 5', 'x + 10 < 50, so x < 40', 'x ≤ the largest multiple of 5, which is 40', 'but x + 10 ≤ 50 fails, so subtract 5 from 40', 'the answer is 35'];
    const P1 = [0.95, 0.95, 0.95, 0.95, 0.95], P2 = [0.95, 0.9, 0.2, 0.3, 0.9];
    const col = (x, steps) => steps.map((t, k) => card(s, { x, y: 104 + k * 64, w: 330, h: 50, text: t, stroke: COL.y, textColor: C.GREY_A, size: 14, label: `ȳ_{${k + 1}}`, labelColor: COL.y }));
    const c1 = col(30, R1), c2 = col(500, R2);
    const h1 = label(s, 195, 88, 'response 1', { align: 'center', size: 15, color: C.GREY_B }), h2 = label(s, 665, 88, 'response 2', { align: 'center', size: 15, color: C.GREY_B });
    const pl = (x, P) => P.map((p, k) => label(s, x, 129 + k * 64, p.toFixed(2), { size: 16, color: p < 0.5 ? COL.loss : COL.r, bold: true }));
    const p1 = pl(372, P1), p2 = pl(842, P2);
    const o1 = label(s, 195, 450, 'outcome reward: 1', { align: 'center', size: 16, color: COL.r }), o2 = label(s, 665, 450, 'outcome reward: 1', { align: 'center', size: 16, color: COL.r });
    const lp = P => P.reduce((a, p) => a + Math.log(p), 0);
    const s1 = label(s, 195, 492, `(4.83) count 5   (4.84) Σ log p = ${f2(lp(P1))}`, { align: 'center', size: 16, color: COL.r });
    const s2 = label(s, 665, 492, `(4.83) count 3   (4.84) Σ log p = ${f2(lp(P2))}`, { align: 'center', size: 16, color: COL.loss });
    const plab = label(s, 930, 88, 'PRM: Pr(correct)', { align: 'right', size: 14, color: COL.r });

    s.step('The book’s Fig. 4.11, shortened. Two responses to one problem, five steps each, and both end at the correct answer, 35.',
      t => { t.fadeIn([q, h1, h2]).fadeIn(c1, { lag: 0.08 }).fadeIn(c2, { lag: 0.08 }); });
    s.step('Outcome-based supervision checks the final answer only. Both responses get the same reward, so a policy trained on it learns that response 2 was fine.',
      t => { t.fadeIn([o1, o2]).pulse([c1[4], c2[4]], { glow: 1 }); });
    s.step('Process-based supervision: a process reward model reads the problem and the steps so far, <b>ȳ</b><sub>≤<i>k</i></sub>, and gives the probability that step <i>k</i> is correct. In response 1 every step passes.',
      t => { t.fadeOut([o1, o2], { dur: 0.3 }).fadeIn(plab).fadeIn(p1, { lag: 0.12 }); });
    s.step('Response 2: steps 3 and 4 fail. <i>x</i> &lt; 40 is strict, so 40 is not allowed, and “subtract 5” patches the error without a reason. The right answer was reached by a wrong route.',
      t => { t.fadeIn(p2, { lag: 0.12 }).to([c2[2], c2[3]], { stroke: COL.loss, fill: 0.15 }, { dur: 0.5 }); });
    s.step(`Turn the step scores into one reward. (4.83) counts steps labelled correct: 5 against 3. (4.84) adds the log-probabilities, ${f2(lp(P1))} against ${f2(lp(P2))}: the log of the probability that every step is correct. Either way response 2 now scores lower. (The step probabilities here are illustrative; the checks compute the totals.)`,
      t => { t.fadeIn([s1, s2], { lag: 0.3 }); });
    s.done();
  }

  // ------------------------------------------------------------------ Scene 10: (4.85)-(4.86), best-of-N with a real reward model
  function sceneBon() {
    const S = D.scene; if (!S) throw new Error('no scene data');
    const VAR = { y: COL.y, scores: COL.r, best: COL.cur, n: C.GREY_A };
    const s = new Scene('#s-bon', { code: { title: 'best_of_n (4.85)–(4.86)', lang: 'py', vars: VAR, lines: [
      ['1', 'ys = [sample(x) for _ in range(n)]'],
      ['2', 'scores = [reward(x, y) for y in ys]'],
      ['3', 'best = argmax(scores)'],
      ['4', 'return ys[best]'],
    ] } });
    const sc = S.scores, n = sc.length, best = sc.indexOf(Math.max(...sc));
    const req = card(s, { x: 20, y: 16, w: 920, h: 44, text: 'Request (p. 197): my order hasn’t arrived yet, though it was scheduled several days ago. Could you update me on its status?', stroke: COL.x, textColor: COL.x, size: 14 });
    const cards = S.candidates.map((c, k) => card(s, { x: 20, y: 76 + k * 66, w: 560, h: 56, text: c.replace(/'/g, '’'), stroke: COL.y, textColor: C.GREY_A, size: 13.5, label: `${k + 1}`, labelColor: COL.y }));
    const cx = 790, unit = 20;
    const zero = s.line(hidden({ x1: cx, x2: cx, y1: 72, y2: 470, color: C.GREY_C, width: 1.2 }));
    const bars = sc.map((v, k) => s.custom((ctx, p) => {
      const w = p.v * unit, y = 76 + k * 66 + 16;
      ctx.fillStyle = COL.r; ctx.globalAlpha *= 0.75; ctx.fillRect(Math.min(cx, cx + w), y, Math.abs(w), 24); ctx.globalAlpha /= 0.75;
      drawRich(ctx, f2(p.v), w >= 0 ? cx + w + 8 : cx + w - 8, y + 12, { size: 15, font: 'sans', color: COL.r, align: w >= 0 ? 'left' : 'right' });
    }, { v: 0, opacity: 0 }));
    const rmLab = label(s, cx, 486, 'reward model score', { align: 'center', size: 14, color: COL.r });
    const keep = label(s, 480, 522, '', { align: 'center', size: 16, color: COL.cur, bold: true });

    s.step(`The request from the book’s p. 197. A policy samples <i>N</i> = ${n} replies. Two of them are the book’s Responses A and B (numbers 4 and 3); the others were written for this page.`,
      { hl: ['1'], tok: ['y', 'n'], watch: { n } }, t => { t.fadeIn(req).fadeIn(cards, { lag: 0.1 }); });
    s.step('A reward model scores each one. These are real scores from Skywork-Reward-V2-Qwen3-1.7B, an open Bradley–Terry reward model, run for this page.',
      { hl: ['2'], tok: ['scores', 'y'], watch: { n, scores: sc.map(v => v.toFixed(1)).join(' ') } }, t => {
        t.fadeIn([zero, rmLab, bars]); bars.forEach((b, k) => t.to(b, { v: sc[k] }, { dur: 0.7, delay: 0.08 * k }));
      });
    s.step(`(4.86) keeps the arg max (the book writes max, which returns the score rather than the reply): reply ${best + 1}, which apologises and asks for the order number, at ${f2(sc[best])}.`,
      { hl: ['3', '4'], tok: ['best', 'scores'], watch: { n, best: best + 1 } }, t => {
        t.to(cards[best], { stroke: COL.cur, glow: 1 }, { dur: 0.5 });
      });
    s.step(`Second, at ${f2(sc[4])}: reply 5, which claims to have checked the depot. Nothing was checked, and a reward model reading text cannot know that. And the book’s preferred Response A (${f2(sc[3])}) scores below “Please contact customer service.” (${f2(sc[5])}). Best-of-<i>N</i> is exactly as good as the reward model it trusts.`,
      { hl: ['2'], tok: ['scores'] }, t => { t.to(cards[4], { stroke: COL.loss }, { dur: 0.4 }).pulse(cards[4], { glow: 1 }).pulse(cards[3], { glow: 1 }); });
    s.step('Rejection sampling (4.4.5) repeats this over many prompts and keeps each winner as a fine-tuning target: preference alignment through plain supervised fine-tuning (Nakano et al., 2021; Touvron et al., 2023).',
      { hl: ['4'], tok: ['best'] }, t => { t.to(cards[4], { stroke: COL.y }, { dur: 0.3 }).set(keep, { text: `→ (x, reply ${best + 1}) joins the fine-tuning set` }).fadeIn(keep); });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch04b]', fn.name, e); } };
  [sceneListwise, scenePL, sceneShaping, sceneSegments, scenePipelines, sceneDpoDeriv, sceneDpoStep, sceneJudge, scenePrm, sceneBon].forEach(run);
})();
