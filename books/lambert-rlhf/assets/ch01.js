/* Lambert, RLHF, Chapter 1 (Introduction) — scenes, and the exact toy engine shared with ch01-widgets.js.
 * Data: window.CH01 (assets/ch01-data.js, written by checks/ch01_pipeline.py and checks/ch01_numbers.py). */
(function () {
  'use strict';
  const { Scene, C, FONT, drawRich, arrowTo } = Companion;
  const D = window.CH01;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const f1 = v => (v < -0.04 ? '−' : '') + Math.abs(v).toFixed(1);
  const pc = v => (v >= 0.0995 ? (100 * v).toFixed(0) : (100 * v).toFixed(1)) + '%';

  // One colour per quantity.
  const COL = { pol: C.BLUE, ref: C.TEAL, r: C.GOLD, adv: C.ORANGE, base: C.MAROON_A, kl: C.PURPLE_A, good: C.GREEN, bad: C.RED, samp: C.PINK, now: C.YELLOW, grey: C.GREY_C };

  // ------------------------------------------------------------------ the toy, exactly (mirrors checks/ch01_pipeline.py)
  const TOY = (function () {
    if (!D) return null;
    const MOVES = 5, END = 5, V = 6, L = 4, OFF = [0, 1, 6, 31], TOK = D.tokens;
    const prod = k => { const out = []; const n = Math.pow(MOVES, k); for (let i = 0; i < n; i++) { const a = []; let v = i; for (let j = 0; j < k; j++) { a.unshift(v % MOVES); v = Math.floor(v / MOVES); } out.push(a); } return out; };
    const P = []; for (let k = 0; k < L; k++) P.push(...prod(k));                      // 156 prefixes, same order as Python
    const pidx = p => OFF[p.length] + p.reduce((v, t) => v * MOVES + t, 0);
    const R = []; for (let k = 0; k < L; k++) prod(k).forEach(p => R.push(p.concat([END]))); prod(L).forEach(p => R.push(p));
    const counts = y => { const c = [0, 0, 0, 0, 0]; y.forEach(t => { if (t < MOVES) c[t]++; }); return c; };
    const util = y => { const [a, w, b, l, m] = counts(y);
      return 2.0 * (a >= 1) - 0.6 * Math.max(a - 1, 0) + 1.5 * (w >= 1) - 0.8 * Math.max(w - 1, 0) + 0.8 * Math.min(l, 2) - 0.8 * Math.max(l - 2, 0) - 1.0 * b - 2.0 * m; };
    const CNT = R.map(counts), U = R.map(util), LEN = CNT.map(c => c.reduce((p, v) => p + v, 0));
    const W = D.rm.w, RR = CNT.map(c => c.reduce((p, v, i) => p + v * W[i], 0));
    const ri = [], pi = [], ti = [];
    R.forEach((y, r) => y.forEach((t, i) => { ri.push(r); pi.push(pidx(y.slice(0, i))); ti.push(t); }));
    const name = y => y.filter(t => t !== END).map(t => TOK[t]).join('') || '(empty)';
    const NAMES = R.map(name), byName = Object.fromEntries(NAMES.map((n, i) => [n, i]));
    const sum = a => a.reduce((p, v) => p + v, 0);
    if (Math.abs(sum(U) - D.u_check[0]) > 1e-6) console.error('[ch01] toy utility differs from checks/ch01_pipeline.py');
    const table = rows => Float64Array.from(rows.flat());
    const BASE = table(P.map(() => D.base_p.map(Math.log))), SFT = table(D.sft_logits);
    function probsOf(Z) {                                   // row-wise softmax
      const out = new Float64Array(Z.length);
      for (let p = 0; p < P.length; p++) {
        let m = -Infinity; for (let k = 0; k < V; k++) m = Math.max(m, Z[p * V + k]);
        let z = 0; for (let k = 0; k < V; k++) { out[p * V + k] = Math.exp(Z[p * V + k] - m); z += out[p * V + k]; }
        for (let k = 0; k < V; k++) out[p * V + k] /= z;
      }
      return out;
    }
    function seqLogp(Z) {
      const pr = probsOf(Z), lp = new Float64Array(R.length);
      for (let j = 0; j < ri.length; j++) lp[ri[j]] += Math.log(pr[pi[j] * V + ti[j]]);
      return lp;
    }
    const REF = seqLogp(SFT);
    function stats(Z) {
      const lp = seqLogp(Z); let u = 0, r = 0, kl = 0, len = 0, pM = 0;
      for (let i = 0; i < R.length; i++) { const p = Math.exp(lp[i]); u += p * U[i]; r += p * RR[i]; kl += p * (lp[i] - REF[i]); len += p * LEN[i]; if (CNT[i][4] > 0) pM += p; }
      return { u, r, kl, len, pM, p: Array.from(lp, Math.exp) };
    }
    function grad(Z, beta) {                              // exact gradient of E[r] - beta KL(pi || sft): see pg_grad in Python
      const pr = probsOf(Z), lp = new Float64Array(R.length);
      for (let j = 0; j < ri.length; j++) lp[ri[j]] += Math.log(pr[pi[j] * V + ti[j]]);
      const g = new Float64Array(Z.length);
      for (let j = 0; j < ri.length; j++) {
        const r = ri[j], wt = Math.exp(lp[r]) * (RR[r] - beta * (lp[r] - REF[r])), p0 = pi[j] * V;
        g[p0 + ti[j]] += wt;
        for (let k = 0; k < V; k++) g[p0 + k] -= wt * pr[p0 + k];
      }
      return g;
    }
    // Stage 3 from the SFT table. Synchronous; ~400 steps take a few tens of milliseconds.
    function rl(beta, steps = D.rl.steps, lr = D.rl.lr, every = 4) {
      const Z = Float64Array.from(SFT), curve = [];
      for (let t = 0; t <= steps; t++) {
        if (t % every === 0) { const s = stats(Z); curve.push([t, s.r, s.u, s.kl, s.len]); }
        if (t < steps) { const g = grad(Z, beta); for (let k = 0; k < Z.length; k++) Z[k] += lr * g[k]; }
      }
      return { Z, curve, s: stats(Z) };
    }
    const top = (p, k) => p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, k).map(([v, i]) => ({ y: NAMES[i], p: v, u: U[i], r: RR[i] }));
    const nextProbs = (Z, prefix) => { const pr = probsOf(Z), p0 = pidx(prefix) * V; return range(V).map(k => pr[p0 + k]); };
    return { TOK, R, NAMES, byName, U, RR, CNT, LEN, BASE, SFT, stats, rl, top, nextProbs, pidx, W, END };
  })();
  window.CH01TOY = TOY;

  // ------------------------------------------------------------------ small drawing helpers
  function wrapLines(ctx, str, w, size, family) {
    ctx.font = `${size}px ${family}`;
    const out = []; let line = '';
    for (const word of str.split(' ')) {
      const t = line ? line + ' ' + word : word;
      if (ctx.measureText(t).width > w && line) { out.push(line); line = word; } else line = t;
    }
    if (line) out.push(line);
    return out;
  }
  // A paragraph of wrapped text; `max` lines then an ellipsis.
  const para = (s, p) => s.custom((ctx, q) => {
    const fam = FONT[p.font || 'sans'], lines = wrapLines(ctx, p.text, p.w, p.size || 15, fam), lh = p.lh || (p.size || 15) * 1.4;
    ctx.fillStyle = q.color; ctx.textBaseline = 'top'; ctx.textAlign = 'left';
    ctx.font = `${p.italic ? 'italic ' : ''}${p.size || 15}px ${fam}`;
    lines.slice(0, p.max || 99).forEach((l, i) => ctx.fillText(i === (p.max || 99) - 1 && lines.length > (p.max || 99) ? l + ' …' : l, p.x, p.y + i * lh));
  }, { opacity: 0, color: p.color || C.GREY_A });
  const dotObj = (s, p) => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.fill(); },
    Object.assign({ x: 0, y: 0, r: 6, opacity: 0, color: C.WHITE }, p));
  // A polyline arrow drawn up to fraction `u` of its length.
  const path = (s, pts, p = {}) => s.custom((ctx, q) => {
    const segs = []; let tot = 0;
    for (let i = 1; i < pts.length; i++) { const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); segs.push(d); tot += d; }
    let left = tot * q.u; ctx.strokeStyle = q.color; ctx.lineWidth = p.width || 2.5; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); let end = pts[0], prev = pts[0];
    for (let i = 1; i < pts.length && left > 0; i++) {
      const f = Math.min(1, left / segs[i - 1]); end = [pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * f, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * f];
      prev = pts[i - 1]; ctx.lineTo(end[0], end[1]); left -= segs[i - 1];
    }
    ctx.stroke();
    if (q.u > 0.98 && p.head !== false) arrowTo(ctx, prev[0], prev[1], end[0], end[1], q.color, 0.01, 11);
  }, { u: p.u ?? 1, opacity: 0, color: p.color || C.GREY_B });
  // Move a dot along a polyline: a sequence of t.to calls on x, y.
  function travel(t, d, pts, dur, o = {}) {
    const segs = []; let tot = 0;
    for (let i = 1; i < pts.length; i++) { const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); segs.push(l); tot += l; }
    let at = o.delay || 0;
    t.set(d, { x: pts[0][0], y: pts[0][1] }, { delay: at }).to(d, { opacity: 1 }, { dur: 0.15, delay: at });
    for (let i = 1; i < pts.length; i++) { const du = dur * segs[i - 1] / tot; t.to(d, { x: pts[i][0], y: pts[i][1] }, { dur: du, delay: at, ease: 'linear' }); at += du; }
    t.to(d, { opacity: 0 }, { dur: 0.15, delay: at });
  }

  // ------------------------------------------------------------------ scene 1: Figure 1, the early three-stage recipe
  function scenePipeline() {
    const s = new Scene('#s-pipeline');
    const box = (x, y, w, text) => s.cell(hidden({ x, y, w, h: 58, radius: 9, text, font: 'sans', textSize: 19, stroke: C.GREY_B, textColor: C.GREY_A, lineWidth: 2 }));
    const baseB = box(40, 140, 170, 'Base Model'), sftB = box(330, 140, 170, 'SFT Model'), rmB = box(486, 300, 196, 'Reward Model'), outB = box(760, 140, 180, 'Aligned Model');
    const a1 = path(s, [[212, 169], [326, 169]]), a2 = path(s, [[502, 169], [756, 169]]);
    const a3 = path(s, [[415, 200], [415, 329], [482, 329]]), a4 = path(s, [[684, 329], [722, 329], [722, 175]]);
    const lab = (x, y, text, align = 'center', color = C.GREY_B) => s.text(hidden({ x, y, text, size: 15, font: 'sans', color, align }));
    const l1 = lab(269, 116, 'human instructions'), l1b = lab(269, 136, '(~10k)'), l2 = lab(630, 150, 'PPO optimization'), l3 = lab(402, 300, 'human preferences', 'right'), l3b = lab(402, 320, '(~100k)', 'right');
    const l4 = lab(736, 252, 're-use preference', 'left'), l4b = lab(736, 272, 'prompts', 'left');
    const title = s.text(hidden({ x: 480, y: 44, text: 'the early RLHF recipe (the book’s Figure 1)', size: 18, font: 'sans', color: C.GREY_A, align: 'center' }));
    const fig = [baseB, sftB, rmB, outB, a1, a2, a3, a4, l1, l1b, l2, l3, l3b, l4, l4b];
    const dots = range(10).map(i => { const d = dotObj(s, { r: 6, color: C.GREY_A }); d.z = 4; return d; });
    const ref = s.cell(hidden({ x: 236, y: 216, w: 160, h: 34, radius: 7, text: 'frozen copy: π_{ref}', font: 'sans', textSize: 14, stroke: COL.ref, textColor: COL.ref, dash: [5, 4] }));
    const note = s.text(hidden({ x: 480, y: 420, text: '', size: 17, font: 'sans', color: C.GREY_A, align: 'center' }));
    // What each kind of data looks like, left on the stage after it has flowed.
    const dataLab = {
      chosen: s.text(hidden({ x: 402, y: 342, text: 'chosen', size: 14, font: 'sans', color: COL.good, align: 'right' })),
      rejected: s.text(hidden({ x: 402, y: 360, text: 'rejected', size: 14, font: 'sans', color: COL.bad, align: 'right' })),
      samples: s.text(hidden({ x: 608, y: 236, text: 'samples', size: 14, font: 'sans', color: COL.samp })),
      scores: s.text(hidden({ x: 730, y: 205, text: 'scores', size: 14, font: 'sans', color: COL.r })),
    };
    const kinds = [['IFT / SFT', 'teach the format; features of language', COL.pol], ['PreFT', 'align to preferences; style (RLHF lives here)', COL.r], ['RLVR', 'RL on checkable tasks: maths, code', COL.good]];
    const methods = kinds.map(([h, b, c], i) => [s.cell(hidden({ x: 40 + i * 300, y: 404, w: 280, h: 104, radius: 9, stroke: c, lineWidth: 2 })),
      s.text(hidden({ x: 180 + i * 300, y: 432, text: h, size: 20, font: 'sans', color: c, align: 'center', bold: true })),
      para(s, { x: 56 + i * 300, y: 454, w: 250, text: b, size: 15, color: C.GREY_A })]);
    const ptTitle = s.text(hidden({ x: 480, y: 386, text: 'post-training today: three kinds of optimisation, used in stages', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));

    s.step('The early recipe, as the book’s Figure 1 draws it. A <b>base model</b> becomes an <b>SFT model</b>, the SFT model becomes the starting point of a <b>reward model</b>, and the two together produce the <b>aligned model</b>. Each step consumes a different kind of human data.', t => {
      t.fadeIn(title).fadeIn(fig, { lag: 0.05 });
    });
    s.step('<b>Stage 1, instruction tuning.</b> Around ten thousand human-written instructions with answers. The base model is trained to predict the next token of those answers, and becomes the <span class="c-q">SFT model</span>: it now answers questions.', t => {
      t.indicate([l1, l1b]);
      range(6).forEach(i => travel(t, dots[i], [[212, 169], [326, 169]], 0.7, { delay: i * 0.18 }));
      t.then(0.1).to(sftB, { stroke: COL.pol, textColor: COL.pol }, { dur: 0.5 });
    });
    s.step('<b>Stage 2, reward model.</b> Around a hundred thousand human preferences: for one prompt, two completions and a label saying which is better (<span class="c-n">chosen</span>, <span class="c-bad">rejected</span>). A copy of the SFT model is trained to give the chosen one the higher score, and becomes the <span class="c-r">reward model</span>.', t => {
      t.indicate([l3, l3b]);
      range(8).forEach(i => { t.set(dots[i], { color: i % 2 ? COL.bad : COL.good }); travel(t, dots[i], [[415 + (i % 2 ? 8 : -8), 204], [415 + (i % 2 ? 8 : -8), 329], [482, 329]], 0.9, { delay: Math.floor(i / 2) * 0.25 }); });
      t.then(0.1).to(rmB, { stroke: COL.r, textColor: COL.r }, { dur: 0.5 }).fadeIn([dataLab.chosen, dataLab.rejected], { dur: 0.4 });
    });
    s.step('<b>Stage 3, RL.</b> The SFT model is now the <span class="c-q">policy</span>, and a <span class="c-t">frozen copy</span> stays behind as the reference. For prompts reused from the preference data, the policy <span class="c-e">samples completions</span>, the reward model <span class="c-r">scores</span> them, and PPO updates the policy toward higher scores. The result is the <span class="c-q">aligned model</span>.', t => {
      t.fadeIn(ref);
      range(4).forEach(i => { t.set(dots[i], { color: COL.samp }); travel(t, dots[i], [[502, 169], [600, 169], [600, 300]], 0.6, { delay: i * 0.3 }); });
      range(4).forEach(i => { t.set(dots[4 + i], { color: COL.r }); travel(t, dots[4 + i], [[684, 329], [722, 329], [722, 175], [756, 169]], 0.6, { delay: 0.6 + i * 0.3 }); });
      t.then(0.1).indicate(l2).to(outB, { stroke: COL.pol, textColor: COL.pol }, { dur: 0.5 }).fadeIn([dataLab.samples, dataLab.scores], { dur: 0.4 });
    });
    s.step('Post-training today is a longer pipeline built from three kinds of optimisation. <span class="c-q">Instruction tuning</span> teaches format, <span class="c-r">preference fine-tuning</span> teaches style and subtle preferences, and <span class="c-n">RLVR</span> trains on tasks whose answers can be checked. RLHF is the main method of the middle one.', t => {
      t.to(fig.concat([ref, title, dataLab.samples, dataLab.scores]), { opacity: 0.35 }, { dur: 0.5 }).fadeOut([dataLab.chosen, dataLab.rejected], { dur: 0.3 }).fadeIn(ptTitle).fadeIn(methods.flat(), { lag: 0.06 });
      void note;
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: before and after; style and format
  function sceneBefore() {
    const s = new Scene('#s-before');
    const prompt = s.cell(hidden({ x: 180, y: 22, w: 600, h: 44, radius: 8, text: 'The president of the united states in 2006 was', font: 'serif', textSize: 19, stroke: C.GREY_C, textColor: C.GREY_A }));
    const hb = s.text(hidden({ x: 40, y: 100, text: 'Llama 3.1 405B Base (no post-training)', size: 16, font: 'sans', color: COL.ref, bold: true }));
    const ha = s.text(hidden({ x: 520, y: 100, text: 'Tülu 3 405B (post-trained)', size: 16, font: 'sans', color: COL.pol, bold: true }));
    const b1 = para(s, { x: 40, y: 124, w: 420, size: 16, font: 'serif', color: C.WHITE, text: 'George W. Bush,' });
    const b2 = para(s, { x: 40, y: 124, w: 420, size: 16, font: 'serif', color: C.GREY_C, max: 12,
      text: '         the governor of Florida in 2006 was Jeb Bush, and John McCain was an Arizona senator in 2006 - who later lost to obama. September 1: U.S. President Bush signs an executive order to provide more options for faith-based organizations when delivering social services that are paid for with federal funds. January 1: The current deadline set by United States Congress in the Unlawful Internet Gambling Enforcement Act, aka UIGEA. search: Amendments to the 1961 International Convention for the Protection of New Varieties of Plants require plant breeders’ rights include farmer’s privilege. 2009 was a common year starting on Thursday of the Gregorian calendar …' });
    const a1 = para(s, { x: 520, y: 124, w: 400, size: 16, font: 'serif', color: C.WHITE, text: 'George W. Bush was the president of the United States in 2006. He served two terms in office, from January 20, 2001, to January 20, 2009.' });
    const tagB = s.text(hidden({ x: 40, y: 418, text: 'completes the sentence, then keeps going like a web page', size: 16, font: 'sans', color: COL.bad }));
    const tagA = s.text(hidden({ x: 520, y: 236, text: 'answers the question, then stops', size: 16, font: 'sans', color: COL.good }));
    const first = [prompt, hb, ha, b1, b2, a1];
    // style x format plane
    const X0 = 140, X1 = 900, Y0 = 470, Y1 = 90;
    const plane = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X0, Y1); ctx.lineTo(X0, Y0); ctx.lineTo(X1, Y0); ctx.stroke();
      drawRich(ctx, 'style: blunt  →  warm', (X0 + X1) / 2, Y0 + 28, { size: 16, font: 'sans', color: C.GREY_B, align: 'center' });
      ctx.save(); ctx.translate(X0 - 26, (Y0 + Y1) / 2); ctx.rotate(-Math.PI / 2); drawRich(ctx, 'format: plain  →  structured', 0, 0, { size: 16, font: 'sans', color: C.GREY_B, align: 'center' }); ctx.restore();
    }, { opacity: 0 });
    const card = (x, y, w, head, body, color) => [s.cell(hidden({ x, y, w, h: 92, radius: 8, stroke: color, lineWidth: 1.6 })),
      s.text(hidden({ x: x + 12, y: y + 16, text: head, size: 13, font: 'sans', color })), para(s, { x: x + 12, y: y + 30, w: w - 22, size: 14, font: 'serif', color: C.GREY_A, text: body, max: 3 })];
    const cBlunt = card(170, 350, 300, 'panicking · blunt', 'You’ll be fine. Practice your slides a few times, get some sleep, and stop overthinking it.', C.GREY_B);
    const cWarm = card(580, 350, 300, 'panicking · warm', 'That sounds really stressful, and it’s a normal reaction. If you can, do one quick practice run now …', C.GREY_B);
    const cPlain = card(330, 240, 280, 'sleep · plain', 'Try to go to bed at the same time each night, avoid caffeine late in the day …', C.GREY_B);
    const cRich = card(560, 100, 320, 'sleep · structured', 'Better sleep, in practice. Tonight (quick wins): 1. Dim lights … Daily basics: • Same wake time …', C.GREY_B);
    const arStyle = s.arrow(hidden({ x1: 476, y1: 396, x2: 574, y2: 396, color: COL.r, width: 3, progress: 0 }));
    const arFmt = s.arrow(hidden({ x1: 560, y1: 236, x2: 640, y2: 198, color: COL.r, width: 3, progress: 0 }));
    const arLab = s.text(hidden({ x: 525, y: 422, text: 'RLHF', size: 15, font: 'sans', color: COL.r, align: 'center', bold: true }));
    const arLab2 = s.text(hidden({ x: 620, y: 230, text: 'RLHF', size: 15, font: 'sans', color: COL.r, bold: true }));

    s.step('One prompt, two models. The base model has only been pretrained to predict the next token of web text. The other is the same kind of model after post-training (book p. 9).', t => {
      t.fadeIn(first, { lag: 0.1 });
    });
    s.step('The base model does complete the sentence correctly. Then it carries on with whatever tends to follow such a sentence on the web: other facts from 2006, dated news items, a search string. The post-trained model treats the text as a question, answers it, and stops.', t => {
      t.indicate(b1, { color: COL.now }).fadeIn([tagB, tagA]);
    });
    s.step('Most of what changed is <b>style</b> in the book’s broad sense. It has two parts. Along one axis is tone: to “Help, I have to give a presentation tomorrow and I’m panicking”, a blunt answer and a warm answer can give the same advice.', t => {
      t.fadeOut(first.concat([tagB, tagA]), { dur: 0.4 }).then().fadeIn(plane).fadeIn(cBlunt.concat(cWarm), { lag: 0.05 });
    });
    s.step('Along the other axis is <b>format</b>: to “How can I improve my sleep quality?”, an early model answers in one plain sentence, a modern one with a heading, a numbered list and bullets.', t => {
      t.fadeIn(cPlain.concat(cRich), { lag: 0.05 });
    });
    s.step('Instruction tuning gets a model answering in the question-and-answer format at all. RLHF is what moves those answers toward the warm, well-organised ones people now expect, along both axes at once.', t => {
      t.fadeIn([arStyle, arFmt]).draw([arStyle, arFmt], { dur: 0.7 }).fadeIn([arLab, arLab2]);
      t.to([cWarm[0], cRich[0]], { stroke: COL.good }, { dur: 0.5 }).to([cWarm[1], cRich[1]], { color: COL.good }, { dur: 0.5 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: per-token against response-level updates
  function sceneUpdate() {
    if (!TOY) return;
    const VAR = { per_token_logps: COL.pol, mask: C.GREY_B, seq_logps: COL.pol, rewards: COL.r, shaped: C.GOLD_E, beta: COL.kl, kl: COL.kl, baseline: COL.base, advantages: COL.adv };
    const s = new Scene('#s-update', { code: { title: 'code/ch01_examples.py, abridged', lang: 'py', vars: VAR, lines: [
      ['1', '# SFT: one target per token'],
      ['2', 'per_token_logps = logps.gather(-1, targets)'],
      ['3', 'loss = -(per_token_logps * mask).sum() / mask.sum()'],
      ['4', '# RLHF: one score per completion'],
      ['5', 'seq_logps = (per_token_logps * mask).sum(-1)'],
      ['6', 'shaped = rewards - beta * kl'],
      ['7', 'baseline = mean of the other G-1 shaped'],
      ['8', 'advantages = shaped - baseline'],
      ['9', 'loss = -(advantages * seq_logps).mean()'],
    ] } });
    const TOKC = { A: 0, W: 1, B: 2, L: 3, M: 4, end: 5 };
    // Top: the demonstration "ALL" (one of the ten written answers), token by token.
    const demo = [0, 3, 3, 5], dlab = ['A', 'L', 'L', 'end'];
    const probsAt = (Z, i) => TOY.nextProbs(Z, demo.slice(0, i))[demo[i]];
    const pB = demo.map((_, i) => probsAt(TOY.BASE, i)), pS = demo.map((_, i) => probsAt(TOY.SFT, i));
    const lossB = pB.reduce((a, p) => a - Math.log(p), 0) / 4, lossS = pS.reduce((a, p) => a - Math.log(p), 0) / 4;
    const head1 = s.text(hidden({ x: 30, y: 26, text: 'instruction tuning: copy this answer, one token at a time', size: 17, font: 'sans', color: C.GREY_A }));
    const cx0 = 150, cw = 120;
    const pr = s.cell(hidden({ x: 30, y: 52, w: 100, h: 46, radius: 6, text: 'x  (prompt)', font: 'sans', textSize: 15, stroke: C.GREY_D, textColor: C.GREY_C }));
    const toks = demo.map((_, i) => s.cell(hidden({ x: cx0 + i * cw, y: 52, w: 100, h: 46, radius: 6, text: dlab[i], font: 'mono', textSize: 20, stroke: C.GREY_B, textColor: C.WHITE })));
    const pbar = demo.map((_, i) => s.custom((ctx, q) => {
      const x = cx0 + i * cw, y = 112, w = 100, h = 14;
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = COL.pol; ctx.globalAlpha *= 0.85; ctx.fillRect(x, y, w * q.v, h);
      ctx.globalAlpha /= 0.85; drawRich(ctx, 'p = ' + q.v.toFixed(2), x + 50, y + 32, { size: 15, font: 'sans', color: COL.pol, align: 'center' });
      drawRich(ctx, '−log p = ' + (-Math.log(q.v)).toFixed(2), x + 50, y + 54, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' });
    }, { v: pB[i], opacity: 0 }));
    const ups = demo.map((_, i) => s.arrow(hidden({ x1: cx0 + i * cw + 110, y1: 128, x2: cx0 + i * cw + 110, y2: 96, color: COL.pol, width: 3 })));
    const lossT = s.text(hidden({ x: 650, y: 140, text: '', size: 17, font: 'sans', color: C.WHITE }));
    // Bottom: G = 4 completions the SFT model can produce, scored by the toy reward model.
    const comp = ['ALL', 'A', 'BA', 'AM'].map(n => TOY.byName[n]);  // caps-ok: toy-vocabulary strings
    const lp = TOY.stats(TOY.SFT).p.map(Math.log);
    const seq = comp.map(i => lp[i]), rew = comp.map(i => TOY.RR[i]);
    const G = 4, base = rew.map((r, i) => (rew.reduce((a, v) => a + v, 0) - r) / (G - 1)), adv = rew.map((r, i) => r - base[i]);
    const head2 = s.text(hidden({ x: 30, y: 226, text: 'RLHF: sample G = 4 completions, score each one as a whole', size: 17, font: 'sans', color: C.GREY_A }));
    const colX = { seq: 320, r: 430, b: 530, a: 720 };
    const colHead = [['log π(y)', colX.seq, COL.pol], ['score r', colX.r, COL.r], ['baseline', colX.b, COL.base], ['advantage', colX.a, COL.adv]].map(([t, x, c]) => s.text(hidden({ x, y: 262, text: t, size: 14, font: 'sans', color: c, align: 'center' })));
    const rowY = i => 296 + i * 58;
    const rows = comp.map((ri, k) => {
      const y = TOY.R[ri].filter(t => t !== TOY.END);
      return y.map((tk, j) => s.cell(hidden({ x: 30 + j * 52, y: rowY(k), w: 46, h: 40, radius: 5, text: TOY.TOK[tk], font: 'mono', textSize: 18, stroke: C.GREY_B, textColor: C.WHITE })));
    });
    const num = (x, y, c) => s.text(hidden({ x, y, text: '', size: 17, font: 'sans', color: c, align: 'center' }));
    const seqT = comp.map((_, k) => num(colX.seq, rowY(k) + 20, COL.pol)), rT = comp.map((_, k) => num(colX.r, rowY(k) + 20, COL.r));
    const bT = comp.map((_, k) => num(colX.b, rowY(k) + 20, COL.base));
    const advBar = comp.map((_, k) => s.custom((ctx, q) => {
      const x0 = colX.a, y = rowY(k) + 8, w = q.v * 32;
      ctx.fillStyle = COL.adv; ctx.globalAlpha *= 0.8; ctx.fillRect(Math.min(x0, x0 + w), y, Math.abs(w), 24); ctx.globalAlpha /= 0.8;
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y - 4); ctx.lineTo(x0, y + 28); ctx.stroke();
      drawRich(ctx, (q.v > 0 ? '+' : '') + f2(q.v), q.v > 0 ? x0 + w + 8 : x0 + w - 8, y + 12, { size: 15, font: 'sans', color: COL.adv, align: q.v > 0 ? 'left' : 'right' });
    }, { v: 0, opacity: 0 }));
    const push = comp.map((_, k) => s.arrow(hidden({ x1: 900, x2: 900, y1: adv[k] > 0 ? rowY(k) + 38 : rowY(k) + 2, y2: adv[k] > 0 ? rowY(k) + 2 : rowY(k) + 38, color: adv[k] > 0 ? COL.good : COL.bad, width: 4, headSize: 12 })));
    const pushLab = s.text(hidden({ x: 900, y: 274, text: 'update', size: 14, font: 'sans', color: C.GREY_B, align: 'center' }));
    const bottom = [head2, colHead, rows];

    s.step(`Two ways to learn from text. Top: one of the toy’s ten written answers, <span class="moves">ALL</span>, for instruction tuning. Bottom: four completions the instruction-tuned model can produce, to be judged as wholes. The scene uses the toy of Section 1.3.`,  // caps-ok: toy-vocabulary strings
      { hl: [], tok: [] }, t => { t.fadeIn([head1, pr, toks, head2, rows].flat(2), { lag: 0.02 }); });
    s.step(`<b>One target per token.</b> For each token of the answer, the loss reads the probability the model gives it after the tokens before it. The prompt is masked out: grey, no loss. Before training (the base model) the four tokens have probabilities ${pB.map(p => p.toFixed(2)).join(', ')}.`,
      { hl: ['2'], tok: ['per_token_logps'], watch: {} }, t => {
        demo.forEach((_, i) => { t.indicate(toks[i], { dur: 0.45, color: COL.now }).fadeIn(pbar[i], { dur: 0.35 }).watch({ per_token_logps: pB.slice(0, i + 1).map(p => f2(Math.log(p))).join(', ') }).mark(0.15); });
      });
    s.step(`The loss is the average of −log <i>p</i> over response tokens: ${f2(lossB)}. Each token gets its own push toward the written answer. After the 60 SFT steps of the toy the same tokens have probabilities ${pS.map(p => p.toFixed(2)).join(', ')} and the loss is ${f2(lossS)}. The model learnt to copy, token by token.`,
      { hl: ['3'], tok: ['per_token_logps', 'mask'], watch: { mask: '0 1 1 1 1' } }, t => {
        t.trace(`loss = (${pB.map(p => (-Math.log(p)).toFixed(2)).join(' + ')}) / 4 = ${f2(lossB)}`).set(lossT, { text: 'loss ' + f2(lossB) }).fadeIn(lossT).mark();
        t.fadeIn(ups, { lag: 0.08 }).then(0.1);
        demo.forEach((_, i) => t.to(pbar[i], { v: pS[i] }, { dur: 0.9 }));
        t.set(lossT, { text: `loss ${f2(lossB)} → ${f2(lossS)} after SFT` }, { delay: 0.5 }).trace(`after SFT: loss = ${f2(lossS)}`);
      });
    s.step(`<b>One score per completion.</b> Now the model <span class="c-e">samples</span> G = 4 completions to the prompt. What matters for the update is the log-probability of each <i>whole</i> completion, the sum of its tokens’ log-probabilities: ${seq.map(f2).join(', ')}.`,
      { hl: ['5'], tok: ['seq_logps', 'per_token_logps', 'mask'], trace: '' }, t => {
        t.to([ups, lossT], { opacity: 0.25 }, { dur: 0.3 }).fadeIn(colHead[0], { dur: 0.3 });
        rows.forEach((r, k) => { t.indicate(r, { color: COL.samp, dur: 0.5 }).set(seqT[k], { text: f2(seq[k]) }).fadeIn(seqT[k], { dur: 0.3 }).then(0.1); });
        t.watch({ seq_logps: seq.map(f2).join(', ') });
      });
    s.step(`The <span class="c-r">reward model</span> gives each completion one number: ${comp.map((c, k) => `<span class="moves">${TOY.NAMES[c]}</span> ${f2(rew[k])}`).join(', ')}. It does not say which token was good or bad. (The KL term is set aside here: <i>β</i> = 0.)`,
      { hl: ['6'], tok: ['shaped', 'rewards', 'beta', 'kl'], watch: { rewards: rew.map(f2).join(', '), beta: 0 } }, t => {
        t.fadeIn(colHead[1], { dur: 0.3 });
        comp.forEach((_, k) => t.set(rT[k], { text: f2(rew[k]) }).fadeIn(rT[k], { dur: 0.3, delay: k * 0.15 }));
      });
    s.step(`Is a score good? Only relative to the alternatives. Each completion is compared with the mean of the other three, its <span class="c-pi">baseline</span>. The difference is its <span class="c-h">advantage</span>: ${adv.map(a => (a > 0 ? '+' : '') + f2(a)).join(', ')}.`,
      { hl: ['7', '8'], tok: ['baseline', 'advantages', 'shaped'], watch: { rewards: rew.map(f2).join(', '), advantages: adv.map(f2).join(', ') } }, t => {
        t.fadeIn([colHead[2], colHead[3]], { dur: 0.3 });
        comp.forEach((_, k) => t.set(bT[k], { text: f2(base[k]) }).fadeIn(bT[k], { dur: 0.3, delay: k * 0.12 }));
        t.then(0.2).trace(`${s.v('advantages', 'A')}(ALL) = ${s.v('rewards', f2(rew[0]))} − ${s.v('baseline', f2(base[0]))} = ${s.v('advantages', f2(adv[0]))}`);  // caps-ok: toy-vocabulary strings
        comp.forEach((_, k) => t.fadeIn(advBar[k], { dur: 0.2 }).to(advBar[k], { v: adv[k] }, { dur: 0.6 }));
      });
    s.step(`The loss multiplies each whole completion’s log-probability by its advantage. Minimising it raises the probability of the completions that beat their group and <b>lowers</b> the others, so <span class="moves">AM</span>, with its line of web residue, is pushed down: negative feedback, which copying alone never gives. The comparison between completions is what makes the loss <b>contrastive</b>.`,
      { hl: ['9'], tok: ['advantages', 'seq_logps'] }, t => {
        const lossRL = -adv.reduce((a, v, k) => a + v * seq[k], 0) / G;
        t.trace(`loss = −( ${adv.map((a, k) => `${s.v('advantages', f2(a))} × ${s.v('seq_logps', f2(seq[k]))}`).join('\n        + ')} ) / 4\n     = ${f2(lossRL)}`);
        t.fadeIn(pushLab).fadeIn(push, { lag: 0.15 });
        comp.forEach((_, k) => t.indicate(rows[k], { color: adv[k] > 0 ? COL.good : COL.bad, dur: 0.6, delay: 0.6 + k * 0.1 }));
      });
    void bottom;
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: the recipe on the toy
  function sceneRecipe() {
    if (!TOY) return;
    const s = new Scene('#s-recipe');
    const S0 = TOY.stats(TOY.BASE), S1 = TOY.stats(TOY.SFT), R2 = TOY.rl(0.2), R0 = TOY.rl(0.0);
    window.CH01RUNS = { '0.2': R2, '0': R0 };
    const NAMES = ['MMMM', '(empty)', 'M', 'A', 'BA', 'AL', 'AB', 'ALL', 'ALLA', 'ALLL', 'ALLW'];  // caps-ok: toy-vocabulary strings
    const idx = NAMES.map(n => TOY.byName[n]);
    const probsFor = p => { const v = idx.map(i => p[i]); v.push(1 - v.reduce((a, b) => a + b, 0)); return v; };
    const P0 = probsFor(S0.p), P1 = probsFor(S1.p), P2 = probsFor(R2.s.p), P3 = probsFor(R0.s.p);
    const y0 = 76, dy = 34, bx = 300, bw = 330;
    const head = s.text(hidden({ x: 30, y: 36, text: 'response', size: 14, font: 'sans', color: C.GREY_B }));
    const hu = s.text(hidden({ x: 172, y: 36, text: 'u', size: 18, font: 'math', color: COL.good, align: 'center' }));
    const hr = s.text(hidden({ x: 236, y: 36, text: 'r', size: 18, font: 'math', color: COL.r, align: 'center' }));
    const hp = s.text(hidden({ x: bx, y: 36, text: 'probability under the model', size: 14, font: 'sans', color: COL.pol }));
    const labels = NAMES.concat(['all other 770']).map((n, k) => s.text(hidden({ x: 30, y: y0 + k * dy, text: n, size: k === NAMES.length ? 14 : 17, font: k === NAMES.length ? 'sans' : 'mono', color: C.GREY_A })));
    const uT = idx.map((i, k) => s.text(hidden({ x: 172, y: y0 + k * dy, text: f1(TOY.U[i]), size: 16, font: 'sans', color: COL.good, align: 'center' })));
    const rT = idx.map((i, k) => s.text(hidden({ x: 236, y: y0 + k * dy, text: f2(TOY.RR[i]), size: 16, font: 'sans', color: COL.r, align: 'center' })));
    const bars = P0.map((v, k) => s.custom((ctx, q) => {
      const y = y0 + k * dy - 11;
      ctx.fillStyle = '#14171f'; ctx.fillRect(bx, y, bw, 22);
      ctx.fillStyle = COL.pol; ctx.globalAlpha *= 0.85; ctx.fillRect(bx, y, bw * q.v, 22); ctx.globalAlpha /= 0.85;
      drawRich(ctx, pc(q.v), bx + bw * q.v + 8, y + 11, { size: 14, font: 'sans', color: C.GREY_A });
    }, { v: v, opacity: 0 }));
    // right panel
    const RX = 700;
    const stageT = s.text(hidden({ x: RX, y: 40, text: 'stage 0: the base model', size: 19, font: 'sans', color: COL.ref, bold: true }));
    const stat = (k, lab, c) => [s.text(hidden({ x: RX, y: 84 + k * 30, text: lab, size: 15, font: 'sans', color: c })), s.text(hidden({ x: RX + 230, y: 84 + k * 30, text: '', size: 16, font: 'sans', color: c, align: 'right' }))];
    const stU = stat(0, 'expected utility E[u]', COL.good), stR = stat(1, 'expected score E[r]', COL.r), stK = stat(2, 'KL to the SFT model', COL.kl), stM = stat(3, 'P(any web residue M)', C.GREY_B);
    const setStats = (t, St, o = {}) => {
      t.set(stU[1], { text: f2(St.u) }).set(stM[1], { text: f2(St.pM) });
      if (o.r) t.set(stR[1], { text: f2(St.r) }); if (o.kl) t.set(stK[1], { text: f2(St.kl) });
    };
    // reward model panel: example pairs, then weights
    const fp = D.rm.first_pairs.filter(([a, b]) => a !== b).slice(0, 4);
    const pairs = fp.map(([a, b], k) => [s.text(hidden({ x: RX, y: 230 + k * 28, text: a, size: 16, font: 'mono', color: COL.good })), s.text(hidden({ x: RX + 84, y: 230 + k * 28, text: '≻', size: 16, font: 'serif', color: C.GREY_B })),
      s.text(hidden({ x: RX + 108, y: 230 + k * 28, text: b, size: 16, font: 'mono', color: COL.bad }))]);
    const pairHead = s.text(hidden({ x: RX, y: 202, text: 'preference pairs (chosen ≻ rejected)', size: 14, font: 'sans', color: C.GREY_B }));
    const wHead = s.text(hidden({ x: RX, y: 352, text: 'reward-model weight per move', size: 14, font: 'sans', color: COL.r }));
    const wBars = D.rm.w.map((w, k) => s.custom((ctx, q) => {
      const y = 380 + k * 26, x0 = RX + 130, u = 30;
      drawRich(ctx, D.tokens[k], RX + 8, y + 9, { size: 15, font: 'mono', color: C.GREY_A });
      ctx.fillStyle = COL.r; ctx.globalAlpha *= 0.8; ctx.fillRect(Math.min(x0, x0 + w * u * q.g), y, Math.abs(w * u * q.g), 18); ctx.globalAlpha /= 0.8;
      ctx.strokeStyle = C.GREY_C; ctx.beginPath(); ctx.moveTo(x0, y - 3); ctx.lineTo(x0, y + 21); ctx.stroke();
      drawRich(ctx, (w > 0 ? '+' : '') + f2(w), w > 0 ? x0 + w * u * q.g + 6 : x0 + w * u * q.g - 6, y + 9, { size: 14, font: 'sans', color: COL.r, align: w > 0 ? 'left' : 'right' });
    }, { g: 0, opacity: 0 }));
    const morph = (t, P, d = 1.2) => bars.forEach((b, k) => t.to(b, { v: P[k] }, { dur: d }));
    const sftFirst = D.first_move.sft, baseFirst = D.first_move.base;
    const peak = R0.curve.reduce((b, row) => (row[2] > b[2] ? row : b), R0.curve[0]);

    s.step(`<b>Stage 0.</b> The <span class="c-t">base model</span> puts ${pc(P0[0])} of its probability on <span class="moves">MMMM</span>, four lines of web residue, and ${pc(S0.pM)} on responses with at least one. Its expected <span class="c-n">utility</span> is ${f2(S0.u)}. The <span class="c-n">u</span> column is what labelers would think of each response.`, t => {
      t.fadeIn([head, hu, hp, labels, uT, bars, stageT, stU, stM].flat(), { lag: 0.01 });
      setStats(t, S0);
    });
    s.step(`<b>Stage 1, instruction tuning</b> on ten written answers. The probability that the first move is advice goes from ${f2(baseFirst[0])} to ${f2(sftFirst[0])}, and web residue as a first move from ${f2(baseFirst[4])} to ${f2(sftFirst[4])}. The single most likely response is now plain <span class="moves">A</span> (${pc(P1[3])}). Expected utility ${f2(S0.u)} → ${f2(S1.u)}. Residue still appears after openings the ten answers never showed (${pc(S1.pM)}).`, t => {
      t.to(stageT, { opacity: 0 }, { dur: 0.2 }).then().set(stageT, { text: 'stage 1: SFT model', color: COL.pol }).fadeIn(stageT, { dur: 0.3 });
      morph(t, P1); setStats(t, S1);
    });
    s.step(`<b>Stage 2, the reward model.</b> Pairs of SFT completions go to simulated labelers, who pick the one with higher utility, but noisily. A linear reward model fitted to ${D.rm.pairs.toLocaleString('en-US')} such choices learns a weight per move: web residue and bluntness bad, warmth and list items good.`, t => {
      t.to(stageT, { opacity: 0 }, { dur: 0.2 }).then().set(stageT, { text: 'stage 2: reward model', color: COL.r }).fadeIn(stageT, { dur: 0.3 });
      t.fadeIn(pairHead).fadeIn(pairs.flat(), { lag: 0.05 }).then(0.2).fadeIn([wHead, wBars]).to(wBars, { g: 1 }, { dur: 0.8 });
    });
    s.step(`Each response now has a <span class="c-r">score <i>r</i></span>. On held-out pairs the score orders responses the same way as the hidden utility ${pc(D.rm.acc_true)} of the time. But look at the column: <span class="moves">ALLL</span> scores higher than <span class="moves">ALLW</span>, which labelers prefer by ${f2(TOY.U[TOY.byName.ALLW] - TOY.U[TOY.byName.ALLL])}.`, t => {
      t.fadeIn([hr, rT, stR].flat(), { lag: 0.02 }); setStats(t, S1, { r: 1, kl: 1 });
      t.fadeIn(stK, { dur: 0.3 }).indicate([labels[9], labels[10]], { color: COL.now });
    });
    s.step(`<b>Stage 3, RL</b> against the reward model with KL weight <i>β</i> = 0.2, ${D.rl.steps} exact gradient steps. The probability moves to long responses with advice and lists: <span class="moves">ALLL</span> ${pc(P2[9])}, <span class="moves">ALLW</span> ${pc(P2[10])}. Expected utility ${f2(S1.u)} → ${f2(R2.s.u)}, at a KL of ${f2(R2.s.kl)} from the SFT model.`, t => {
      t.to([pairHead, pairs, wHead, wBars].flat(), { opacity: 0.3 }, { dur: 0.3 });
      t.to(stageT, { opacity: 0 }, { dur: 0.2 }).then().set(stageT, { text: 'stage 3: RL, β = 0.2', color: COL.pol }).fadeIn(stageT, { dur: 0.3 });
      morph(t, P2); setStats(t, R2.s, { r: 1, kl: 1 });
    });
    s.step(`Remove the KL penalty (<i>β</i> = 0) and RL keeps climbing the score, to ${f2(R0.s.r)}, by betting ${pc(P3[9])} on <span class="moves">ALLL</span>. Utility peaked at ${f2(peak[2])} on step ${peak[0]} and has fallen to ${f2(R0.s.u)}: <span class="c-bad">over-optimisation</span>. The reward model was a good judge near the SFT model and a poor one far from it.`, t => {
      t.to(stageT, { opacity: 0 }, { dur: 0.2 }).then().set(stageT, { text: 'stage 3: RL, β = 0', color: COL.bad }).fadeIn(stageT, { dur: 0.3 });
      morph(t, P3); setStats(t, R0.s, { r: 1, kl: 1 });
      t.then(0.2).indicate(stU[1], { color: COL.bad });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: elicitation
  function sceneElicit() {
    if (!TOY) return;
    const s = new Scene('#s-elicit');
    const runs = window.CH01RUNS || { '0.2': TOY.rl(0.2) };
    const st = [TOY.stats(TOY.BASE), TOY.stats(TOY.SFT), runs['0.2'].s];
    const lo = -8, hi = 5;                                 // bins of width 1 centred on integers
    const hist = S => { const h = Array(hi - lo + 1).fill(0); S.p.forEach((p, i) => { h[Math.min(hi, Math.max(lo, Math.round(TOY.U[i]))) - lo] += p; }); return h; };
    const H = st.map(hist);
    const best = TOY.U.map((u, i) => i).filter(i => TOY.U[i] >= 5);
    const pBest = st.map(S => best.reduce((a, i) => a + S.p[i], 0));
    const X0 = 90, X1 = 640, Yb = 430, Ht = 320, nb = hi - lo + 1, bw = (X1 - X0) / nb;
    const frame = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X0, Yb); ctx.lineTo(X1, Yb); ctx.moveTo(X0, Yb); ctx.lineTo(X0, Yb - Ht); ctx.stroke();
      for (let k = 0; k < nb; k++) if ((k + lo) % 2 === 0 || k + lo === hi) drawRich(ctx, String(k + lo).replace('-', '−'), X0 + (k + 0.5) * bw, Yb + 18, { size: 13, font: 'sans', color: C.GREY_B, align: 'center' });
      [0, 0.25, 0.5].forEach(v => { drawRich(ctx, v.toFixed(2), X0 - 10, Yb - v * Ht / 0.7, { size: 13, font: 'sans', color: C.GREY_B, align: 'right' }); ctx.strokeStyle = '#1d2029'; ctx.beginPath(); ctx.moveTo(X0, Yb - v * Ht / 0.7); ctx.lineTo(X1, Yb - v * Ht / 0.7); ctx.stroke(); });
      drawRich(ctx, 'utility u of the response (rounded)', (X0 + X1) / 2, Yb + 44, { size: 15, font: 'sans', color: C.GREY_B, align: 'center' });
      ctx.save(); ctx.translate(X0 - 56, Yb - Ht / 2); ctx.rotate(-Math.PI / 2); drawRich(ctx, 'probability', 0, 0, { size: 15, font: 'sans', color: C.GREY_B, align: 'center' }); ctx.restore();
    }, { opacity: 0 });
    const hb = H[0].map((v, k) => s.custom((ctx, q) => {
      const h = Math.min(Ht, q.v * Ht / 0.7), x = X0 + k * bw + 3;
      ctx.fillStyle = q.color; ctx.globalAlpha *= 0.85; ctx.fillRect(x, Yb - h, bw - 6, h); ctx.globalAlpha /= 0.85;
      if (q.v > 0.7) drawRich(ctx, q.v.toFixed(2) + ' ↑', x + bw / 2 - 3, Yb - Ht - 12, { size: 13, font: 'sans', color: q.color, align: 'center' });
    }, { v, color: COL.ref, opacity: 0 }));
    const title = s.text(hidden({ x: 365, y: 40, text: 'base model', size: 18, font: 'sans', color: COL.ref, align: 'center', bold: true }));
    // log panel: P(u >= 5) per stage
    const LX = 720, LW = 200, LY = 120, LH = 300, lmin = -5, lmax = 0, LYv = v => LY + LH - (Math.log10(Math.max(v, 1e-5)) - lmin) / (lmax - lmin) * LH;
    const logFrame = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(LX, LY); ctx.lineTo(LX, LY + LH); ctx.lineTo(LX + LW, LY + LH); ctx.stroke();
      for (let e = lmin; e <= lmax; e++) { drawRich(ctx, e === 0 ? '1' : '10^{' + e + '}', LX - 8, LYv(Math.pow(10, e)), { size: 13, font: 'sans', color: C.GREY_B, align: 'right' }); }
      drawRich(ctx, 'P(a best response, u = 5.1)', LX + LW / 2, LY - 36, { size: 14, font: 'sans', color: C.GREY_A, align: 'center' });
      drawRich(ctx, 'log scale', LX + LW / 2, LY - 16, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
      ['base', 'SFT', 'RL'].forEach((n, k) => drawRich(ctx, n, LX + 36 + k * 64, LY + LH + 18, { size: 14, font: 'sans', color: [COL.ref, COL.pol, COL.pol][k], align: 'center' }));
    }, { opacity: 0 });
    const logBars = pBest.map((v, k) => s.custom((ctx, q) => {
      const x = LX + 16 + k * 64, y = LYv(v);
      ctx.fillStyle = k ? COL.pol : COL.ref; ctx.globalAlpha *= 0.85; ctx.fillRect(x, y, 40, LY + LH - y); ctx.globalAlpha /= 0.85;
      drawRich(ctx, v < 0.01 ? v.toExponential(1).replace('e-', '×10^{−') + '}' : v.toFixed(2), x + 20, y - 14, { size: 13, font: 'sans', color: C.GREY_A, align: 'center' });
    }, { opacity: 0 }));

    s.step(`Each response falls in a bin by its utility, and the bars show how much probability the model puts in each bin. The <span class="c-t">base model</span> sits far to the left: ${pc(st[0].pM)} of its probability is on responses with at least one line of web residue.`, t => {
      t.fadeIn([frame, hb, title]);
    });
    s.step(`After <span class="c-q">instruction tuning</span> the mass moves right, onto plain answers worth about 1 to 2. Nothing was added to the model’s repertoire: every response was already possible. The ten examples changed which ones are likely.`, t => {
      t.to(title, { opacity: 0 }, { dur: 0.2 }).then().set(title, { text: 'after SFT', color: COL.pol }).fadeIn(title, { dur: 0.2 });
      hb.forEach((b, k) => t.to(b, { v: H[1][k], color: COL.pol }, { dur: 1.1 }));
    });
    s.step(`After <span class="c-q">RL</span> (<i>β</i> = 0.2) the mass moves further right, to utility 3 to 5. Expected utility: ${f2(st[0].u)}, then ${f2(st[1].u)}, then ${f2(st[2].u)}.`, t => {
      t.to(title, { opacity: 0 }, { dur: 0.2 }).then().set(title, { text: 'after RL, β = 0.2' }).fadeIn(title, { dur: 0.2 });
      hb.forEach((b, k) => t.to(b, { v: H[2][k] }, { dur: 1.1 }));
    });
    s.step(`The best responses, <span class="moves">AWLL</span> in its twelve orders, had probability ${pBest[0].toExponential(1).replace('e-', ' × 10<sup>−')}</sup> under the base model, ${pBest[1].toExponential(1).replace('e-', ' × 10<sup>−')}</sup> after SFT and ${f2(pBest[2])} after RL. That is the <b>elicitation</b> view: post-training finds and amplifies what was already there. In this toy it is true by construction, since a lookup table can only reweight; the book argues that heavy RL on a real model goes further than that.`, t => {
      t.fadeIn(logFrame).fadeIn(logBars, { lag: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: the history
  function sceneHistory() {
    const s = new Scene('#s-history');
    const X = y => (y < 2023 ? 60 + (y - 2017) * 36 : 276 + (y - 2023) * 215), AY = 430;
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(50, AY); ctx.lineTo(930, AY); ctx.stroke();
      for (let y = 2017; y <= 2026; y++) { ctx.beginPath(); ctx.moveTo(X(y), AY - 5); ctx.lineTo(X(y), AY + 5); ctx.stroke(); if (y >= 2023 || y % 2 === 1) drawRich(ctx, String(y), X(y), AY + 22, { size: 13, font: 'sans', color: C.GREY_B, align: 'center' }); }
      ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(X(2022.9), AY - 2); ctx.lineTo(X(2023), AY - 2); ctx.stroke(); ctx.setLineDash([]);
      drawRich(ctx, 'scale changes at 2023', X(2020), AY + 44, { size: 12.5, font: 'sans', color: C.GREY_C, align: 'center' });
    }, { opacity: 0 });
    // era bands
    let nb = 0;
    const band = (y0, y1, label, sub, dy = 0) => { const a = nb++ % 2 ? 0.07 : 0.15; return [s.custom((ctx, q) => {
        ctx.fillStyle = q.color; ctx.globalAlpha *= a; ctx.fillRect(X(y0), 86, X(y1) - X(y0), AY - 86); ctx.globalAlpha /= a;
        ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(y0), 86); ctx.lineTo(X(y0), AY); ctx.moveTo(X(y1), 86); ctx.lineTo(X(y1), AY); ctx.stroke(); },
      { opacity: 0, color: C.GREY_B }), s.text(hidden({ x: (X(y0) + X(y1)) / 2, y: 36 + dy, text: label, size: 14, font: 'sans', color: C.GREY_A, align: 'center', bold: true })),
      s.text(hidden({ x: (X(y0) + X(y1)) / 2, y: 55 + dy, text: sub, size: 12.5, font: 'sans', color: C.GREY_B, align: 'center' }))]; };
    const eras = [band(2017, 2022.9, 'RLHF research', 'deep RL → language'), band(2023.15, 2023.35, 'Alpaca', 'open surges'), band(2023.35, 2023.8, 'doubt', 'open lags', 106),
      band(2023.8, 2024.4, 'DPO era', 'open surges'), band(2024.4, 2024.88, 'saturation', 'open lags'), band(2024.88, 2026, 'RLVR and reasoning', 'Tülu 3 → R1 → Olmo 3.1')];
    const ev = (y, row, text, color = C.GREY_A, align = 'left') => {
      const yy = AY - 34 - row * 30, x = X(y);
      return [dotObj(s, { x, y: AY, r: 5, color }), s.line(hidden({ x1: x, x2: x, y1: AY - 6, y2: yy + 8, color: C.GREY_D, width: 1 })),
        s.text(hidden({ x: align === 'left' ? x - 2 : x + 2, y: yy, text, size: 14, font: 'sans', color, align }))];
    };
    const E1 = [ev(2017.45, 9, 'Jun 2017 · deep RL from human preferences (Christiano et al.)'), ev(2020.7, 7, 'Sep 2020 · learning to summarize (Stiennon et al.)'),
      ev(2021.95, 5, 'Dec 2021 · WebGPT (Nakano et al.)'), ev(2022.2, 4, 'Mar 2022 · InstructGPT (Ouyang et al.)'), ev(2022.3, 3, 'Apr 2022 · helpful & harmless (Bai et al.)'),
      ev(2022.91, 1, 'Nov 2022 · ChatGPT', COL.now)];
    const E2 = [ev(2023.2, 6, 'Mar 2023 · Alpaca, Dolly'), ev(2023.25, 5, 'Mar 2023 · Vicuna'), ev(2023.26, 4, 'Apr 2023 · Koala')];
    const E3 = [ev(2023.3, 3, 'Apr 2023 · DeepMind + Google Brain merge'), ev(2023.38, 2, 'May 2023 · LIMA: superficial alignment'), ev(2023.41, 1, 'May 2023 · DPO paper (no notable model yet)')];
    const E4 = [ev(2023.76, 6, 'Oct 2023 · UltraFeedback'), ev(2023.82, 5, 'Oct 2023 · Zephyr-β (DPO, low learning rate)'), ev(2023.88, 4, 'Nov 2023 · Tülu 2')];
    const E5 = [ev(2024.45, 6, 'Jun 2024 · Nemotron-4 340B report'), ev(2024.56, 5, 'Jul 2024 · Llama 3.1 report'), ev(2024.7, 4, 'Sep 2024 · o1'), ev(2024.89, 3, 'Nov 2024 · Tülu 3, “RLVR” coined', COL.good)];
    const E6 = [ev(2025.05, 8, 'Jan 2025 · DeepSeek R1', C.GREY_A, 'left'), ev(2025.15, 7, 'Feb 2025 · GPT-4.5'), ev(2025.95, 1, 'Dec 2025 · Olmo 3.1 Think 32B', C.GREY_A, 'right')];
    const labelsOf = E => E.map(e => e[2]), linesOf = E => E.map(e => e[1]), dotsOf = E => E.map(e => e[0]);
    const step = (caption, E, era, prev) => s.step(caption, t => {
      if (prev) t.fadeOut(labelsOf(prev).concat(linesOf(prev)), { dur: 0.3 }).to(dotsOf(prev), { opacity: 0.45 }, { dur: 0.3 });
      t.fadeIn(era, { lag: 0.05 }).then(0.1).fadeIn(E.flat(), { lag: 0.08 });
    });
    s.step('The years before ChatGPT. RLHF was a research method: first for deep RL agents learning from people’s comparisons of video clips, then for summarisation, web question answering and instruction following, the InstructGPT recipe of Scene 1.', t => {
      t.fadeIn(axis).fadeIn(eras[0], { lag: 0.05 }).then(0.1).fadeIn(E1.flat(), { lag: 0.06 });
    });
    step('Spring 2023: the <b>Alpaca era</b>. Small open models fine-tuned from LLaMA on a few human examples and much synthetic data seemed to behave like ChatGPT. Open work moved faster and louder than closed labs, which were regrouping.', E2, eras[1], E1);
    step('Then the <b>first lag</b>. “Instruction tuning is enough for alignment” became a common belief, preference data cost $100K to $1M, and open groups skipped RLHF. LIMA argued alignment is superficial. DPO was published in May with no strong model to show for it.', E3, eras[2], E2);
    step('Late 2023: the <b>DPO era</b>. Zephyr-β and Tülu 2 made DPO work, the key being a lower learning rate, and preference tuning became table stakes. UltraFeedback was the dataset most recipes used, and still was a year later.', E4, eras[3], E3);
    step('2024: open recipes <b>saturate</b> while the Llama 3.1 and Nemotron-4 reports show how much larger closed multi-stage post-training is. o1 shows what RL for reasoning can do. Tülu 3 is the open answer, and names <span class="c-n">RLVR</span>.', E5, eras[4], E4);
    step('2025 on: RLVR and reasoning. DeepSeek R1 popularises RLVR; RL’s share of training compute grows (Section 1.4). This is where the book’s history stops.', E6, eras[5], E5);
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: where RLHF sits
  function sceneTaxonomy() {
    const s = new Scene('#s-taxonomy');
    const boxT = (x, y, w, h, title, sub, color, ts = 19) => [s.cell(hidden({ x, y, w, h, radius: 10, stroke: color, lineWidth: 2 })),
      s.text(hidden({ x: x + 16, y: y + 24, text: title, size: ts, font: 'sans', color, bold: true })), para(s, { x: x + 16, y: y + 40, w: w - 30, text: sub, size: 14, color: C.GREY_B })];
    const outer = boxT(30, 24, 900, 470, 'post-training', 'everything after large-scale next-token pretraining on web data', C.GREY_A, 20);
    const sft = boxT(56, 110, 220, 290, 'IFT / SFT', 'imitate written answers: the format of an answer', COL.pol);
    const pre = boxT(296, 110, 420, 290, 'PreFT', 'learn from preferences between completions', COL.r);
    const rlvr = boxT(736, 110, 170, 290, 'RLVR', 'RL with a checker: maths, code', COL.good);
    const rlhf = boxT(316, 190, 185, 190, 'RLHF', 'reward model, then RL against it (with a KL penalty)', COL.r, 17);
    const daa = boxT(515, 190, 185, 190, 'DAAs', 'DPO and its successors: gradient steps directly on preference pairs, no reward model', C.GREY_A, 17);
    const tag = (x, y, text) => s.text(hidden({ x, y, text, size: 14, font: 'mono', color: COL.now }));
    const tags = [tag(72, 380, 'Ch 4'), tag(332, 362, 'Ch 5, 6'), tag(531, 362, 'Ch 8'), tag(752, 380, 'Ch 7'),
      s.text(hidden({ x: 56, y: 466, text: 'around them: Ch 3 overview · Ch 9 rejection sampling · Ch 12 synthetic data · Ch 14–15 over-optimisation and the KL penalty', size: 14, font: 'sans', color: COL.now }))];
    const bridge = path(s, [[408, 382], [408, 426], [821, 426], [821, 404]], { u: 0, color: COL.pol, width: 3 });
    const bridgeLab = s.text(hidden({ x: 615, y: 442, text: 'the same RL machinery (Ch 6)', size: 14, font: 'sans', color: COL.pol, align: 'center' }));
    s.step('Post-training is everything done to a model after pretraining. It contains the three kinds of optimisation of Section 1.1.', t => {
      t.fadeIn(outer).then(0.1).fadeIn([sft, pre, rlvr].flat(), { lag: 0.05 });
    });
    s.step('Preference fine-tuning splits in two. <b>RLHF</b> fits a reward model and then optimises against it with RL. <b>Direct alignment algorithms</b>, descended from DPO, take gradient steps directly on the preference pairs.', t => {
      t.fadeIn([rlhf, daa].flat(), { lag: 0.05 });
    });
    s.step('The book’s chapters attach to these boxes. Instruction tuning is Chapter 4, reward models and RL Chapters 5 and 6, direct alignment Chapter 8, reasoning and RLVR Chapter 7. Other chapters serve them all.', t => {
      t.fadeIn(tags, { lag: 0.1 });
    });
    s.step('The book’s forecast: RLHF will be remembered as the bridge. Its RL machinery, built to optimise a learned reward, is what RLVR runs on with a checker in place of the reward model.', t => {
      t.fadeIn(bridge, { dur: 0.1 }).to(bridge, { u: 1 }, { dur: 0.9 }).fadeIn(bridgeLab).indicate(rlvr[1]);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch01]', fn.name, e); } };
  
  function sceneEvalgap() {
    const s = new Scene('#s-evalgap');
    const hdr = s.text({ x: 480, y: 46, text: 'Iterative Post-Training Flywheel: Deploy → Audit → Curate → Re-align', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: '1. Live Traffic', sub: 'Edge cases & refusals', col: C.PINK },
      { title: '2. Eval & Verifiers', sub: 'Reward & rubric audit', col: C.GOLD },
      { title: '3. SFT + Preference', sub: 'Targeted hard pairs', col: C.TEAL },
      { title: '4. Next Policy π', sub: 'Updated checkpoint', col: C.BLUE }
    ];
    const cw = 187, gap = 24, x0 = 70;
    const boxes = specs.map((d, i) => s.cell({
      x: x0 + i * (cw + gap), y: 120, w: cw, h: 170, radius: 10,
      stroke: d.col, text: '', opacity: 0
    }));
    const titles = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 162, text: d.title,
      size: 16, font: 'sans', color: d.col, align: 'center', bold: true, opacity: 0
    }));
    const subs = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 215, text: d.sub,
      size: 14, font: 'sans', color: C.GREY_A, align: 'center', opacity: 0
    }));
    const readout = s.cell({
      x: 90, y: 355, w: 780, h: 96, radius: 8,
      stroke: C.GREY_B, text: '', font: 'sans', textSize: 15, textColor: C.YELLOW, opacity: 0
    });
    s.step('A single SFT → RM → RL pass never finishes alignment; real post-training runs as an iterative multi-round flywheel.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Round 1 checkpoint deployed: uncovers unseen prompt distributions and edge failures' }).fadeIn(readout);
    });
    s.step('Live prompts surface failure modes that static benchmarks miss: over-refusals, subtle sycophancy, and multi-constraint drops.', t => {
      t.indicate(boxes[0], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Failure mining: isolate low-margin, high-disagreement, and verifier-failing prompts' });
    });
    s.step('Automated rubrics and verifiers triage thousands of traces, routing genuinely ambiguous cases to human annotators.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Hybrid audit: programmatic verifiers check rules; humans judge nuance and tone' });
    });
    s.step('Freshly labeled chosen/rejected pairs augment both the SFT demonstration pool and the preference dataset.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Data refresh: mix on-policy rollouts from current π to prevent distribution drift' });
    });
    s.step('Re-training the reward model on on-policy errors patches the proxy holes that previous RL updates exploited.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'RM refresh: held-out accuracy on adversarial length/format pairs recovers +9 pp' });
    });
    s.step('Running the next RL/DPO stage from the refreshed checkpoint raises Pareto quality at smaller per-round KL.', t => {
      t.indicate(boxes[3], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Round k+1 policy: higher evaluation win-rate within D_KL ≤ 4 nats per round' });
    });
    s.step('This closed loop explains why modern model releases chain dozens of SFT, DPO, and RLVR rounds rather than one monolithic run.', t => {
      t.indicate(boxes[3], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Chapter 1 synthesis: data curation + KL-bounded RL form a repeating feedback cycle' });
    });
    s.done();
  }


  [scenePipeline, sceneBefore, sceneUpdate, sceneRecipe, sceneElicit, sceneHistory, sceneTaxonomy, sceneEvalgap].forEach(run);
})();
