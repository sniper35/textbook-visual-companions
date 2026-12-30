/* Xiao & Zhu, Foundations of LLMs, Section 3.2 (advanced prompting methods) — scenes.
 * Interactive and measured figures are in ch03b-widgets.js. Colour key: BLUE prompt, context and
 * sub-problems; GREEN generated text and answers; TEAL the model; MAROON_A a second model; GOLD feedback,
 * scores and votes; ORANGE retrieved texts and tool results; RED errors and rejected answers; YELLOW the current step.
 * Engine additions made here (not in engine/): `block`, a wrapped text paragraph that can be typed out
 * character by character and can report where a substring sits; `words`, a line of differently styled words. */
(function () {
  'use strict';
  const { Scene, C, FONT } = Companion;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const COL = { x: C.BLUE, y: C.GREEN, M: C.TEAL, M2: C.MAROON_A, score: C.GOLD, ext: C.ORANGE, bad: C.RED, cur: C.YELLOW, dim: C.GREY_C };
  const FAM = { sans: FONT.sans, serif: FONT.serif, mono: FONT.mono };
  const mctx = document.createElement('canvas').getContext('2d');
  const fontOf = (size, font = 'sans', bold = false, italic = false) => `${italic ? 'italic ' : ''}${bold ? '600 ' : ''}${size}px ${FAM[font]}`;
  const measure = (str, size, font, bold) => { mctx.font = fontOf(size, font, bold); return mctx.measureText(str.replace(/ /g, ' ')).width; };

  // Word wrap by measured width. Spaces inside {...} are kept (a tool marker never breaks); a word wider than
  // the line (Chinese text has no spaces) is broken between characters.
  function wrap(text, size, maxW, font = 'sans', bold = false) {
    const keep = text.replace(/\{[^}]*\}/g, m => m.replace(/ /g, ' '));
    const out = [];
    for (const para of keep.split('\n')) {
      let line = '';
      const pieces = [];
      for (const w of para.split(' ')) {
        if (measure(w, size, font, bold) <= maxW) { pieces.push(w); continue; }
        let cur = '';
        for (const ch of w) { if (measure(cur + ch, size, font, bold) > maxW && !/[，。、；：！？）」]/.test(ch)) { pieces.push(cur); cur = ''; } cur += ch; }
        pieces.push(cur);
      }
      for (const w of pieces) {
        const cand = line ? line + ' ' + w : w;
        if (measure(cand, size, font, bold) > maxW && line) { out.push(line); line = w; } else line = cand;
      }
      out.push(line);
    }
    return out;
  }

  // A paragraph. `u` (0..1) is the fraction of characters shown, so t.to(b, { u: 1 }) types it out.
  function block(s, o) {
    const size = o.size || 16, lh = o.lh || Math.round(size * 1.42), font = o.font || 'sans';
    const lines = o.lines || wrap(o.text, size, o.w || 600, font, o.bold);
    const total = lines.reduce((p, l) => p + l.length, 0);
    const ob = s.custom((ctx, p) => {
      ctx.font = fontOf(size, font, o.bold, o.italic); ctx.textBaseline = 'middle'; ctx.textAlign = 'left'; ctx.fillStyle = p.color;
      let left = Math.round(p.u * total);
      lines.forEach((l, i) => {
        if (left <= 0) return;
        ctx.fillText(l.slice(0, left).replace(/ /g, ' '), p.x, p.y + i * lh + lh / 2);
        left -= l.length;
      });
    }, { opacity: o.opacity ?? 0, u: o.u ?? 1, color: o.color || C.WHITE, x: o.x, y: o.y });
    ob.lines = lines; ob.h = lines.length * lh; ob.lh = lh; ob.total = total;
    // Where a substring is drawn: { x, y, w, h } of its first (or nth) occurrence, on one line.
    ob.locate = (str, nth = 0) => {
      const key = str.replace(/ /g, ' ');
      let seen = 0;
      for (let i = 0; i < lines.length; i++) {
        const plain = lines[i].replace(/ /g, ' ');
        let idx = plain.indexOf(key);
        while (idx >= 0) {
          if (seen++ === nth) return { x: o.x + measure(plain.slice(0, idx), size, font, o.bold), y: o.y + i * lh, w: measure(key, size, font, o.bold), h: lh };
          idx = plain.indexOf(key, idx + 1);
        }
      }
      throw new Error('block.locate: not found: ' + str);
    };
    // The same for a phrase that may wrap: one rectangle per line it touches.
    ob.span = str => {
      const plain = lines.map(l => l.replace(/ /g, ' ')), joined = plain.join(' '), at = joined.indexOf(str);
      if (at < 0) throw new Error('block.span: not found: ' + str);
      const out = []; let start = 0;
      plain.forEach((l, i) => {
        const a = Math.max(at, start), b = Math.min(at + str.length, start + l.length);
        if (a < b) out.push({ x: o.x + measure(l.slice(0, a - start), size, font, o.bold), y: o.y + i * lh, w: measure(l.slice(a - start, b - start), size, font, o.bold), h: lh });
        start += l.length + 1;
      });
      return out;
    };
    return ob;
  }
  // A highlight box around a located substring.
  const mark = (s, r, color, o = {}) => s.cell(hidden(Object.assign({ x: r.x - 3, y: r.y + 1, w: r.w + 6, h: r.h - 2, radius: 4, fill: color, fillOpacity: o.fill ?? 0.22, stroke: color, lineWidth: 1.5 }, o.p || {})));
  // A rounded frame with a small label at its top left.
  function frame(s, o) {
    const box = s.cell(hidden({ x: o.x, y: o.y, w: o.w, h: o.h, radius: 8, stroke: o.color, strokeOpacity: o.so ?? 0.8, fill: o.color, fillOpacity: o.fo ?? 0.06, lineWidth: 1.5, dash: o.dash || null }));
    const lab = o.label ? s.text(hidden({ x: o.x + 10, y: o.y - 11, text: o.label, size: 13, font: 'sans', color: o.color })) : null;
    return { box, lab, all: [box, lab].filter(Boolean) };
  }
  const boxText = (s, o) => s.cell(hidden(Object.assign({ radius: 8, font: 'sans', textSize: 16, lineWidth: 2, fill: o.stroke, fillOpacity: 0.08, textColor: o.stroke }, o)));
  const label = (s, x, y, text, o = {}) => s.text(hidden(Object.assign({ x, y, text, size: 14, font: 'sans', color: C.GREY_B }, o)));
  // An arrow that is invisible until t.draw() grows it (progress 0 draws nothing).
  const arrow = (s, x1, y1, x2, y2, color = C.GREY_B, o = {}) => s.arrow(Object.assign({ x1, y1, x2, y2, color, width: 2, progress: 0 }, o));
  // A row of words, each with its own colour, optional background and strike-through; wraps at w.
  function words(s, o) {
    const size = o.size || 16, lh = Math.round(size * 1.5), sp = measure(' ', size);
    const pos = []; let x = 0, y = 0;
    for (const w of o.tokens) {
      const ww = measure(w.t, size);
      if (x + ww > o.w && x > 0) { x = 0; y += lh; }
      pos.push({ x, y, w: ww }); x += ww + sp;
    }
    const ob = s.custom((ctx, p) => {
      ctx.font = fontOf(size); ctx.textBaseline = 'middle';
      o.tokens.forEach((w, i) => {
        const q = pos[i], X = o.x + q.x, Y = o.y + q.y + lh / 2;
        if (w.bg) { ctx.globalAlpha *= 0.3; ctx.fillStyle = w.bg; ctx.fillRect(X - 2, Y - lh / 2 + 3, q.w + 4, lh - 6); ctx.globalAlpha /= 0.3; }
        ctx.fillStyle = w.c || o.color || C.WHITE; ctx.fillText(w.t, X, Y);
        if (w.strike) { ctx.strokeStyle = w.c || C.RED; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X, Y); ctx.lineTo(X + q.w, Y); ctx.stroke(); }
      });
    }, { opacity: 0 });
    ob.h = y + lh;
    return ob;
  }
  const toks = (text, c) => text.split(' ').map(t => ({ t, c }));

  // TF-IDF retrieval, the same arithmetic as TfidfIndex in code/ch03b_examples.py. Shared with the widgets.
  function tfidf(docs) {
    const tokens = t => (t.toLowerCase().match(/[a-z0-9]+/g) || []);
    const T = docs.map(tokens), vocab = [...new Set(T.flat())].sort(), at = new Map(vocab.map((w, i) => [w, i]));
    const df = new Float64Array(vocab.length);
    T.forEach(t => new Set(t).forEach(w => { df[at.get(w)]++; }));
    const idf = Array.from(df, d => Math.log((1 + docs.length) / (1 + d)) + 1);
    const vec = t => { const v = new Float64Array(vocab.length); t.forEach(w => { if (at.has(w)) v[at.get(w)]++; }); let n = 0; for (let i = 0; i < v.length; i++) { v[i] *= idf[i]; n += v[i] * v[i]; } n = Math.sqrt(n) || 1; return v.map(x => x / n); };
    const M = T.map(vec);
    return { vocab, idf, search: (q, k = docs.length) => { const v = vec(tokens(q)); return M.map((m, i) => ({ i, doc: docs[i], score: m.reduce((p, x, j) => p + x * v[j], 0) })).sort((a, b) => b.score - a.score || a.i - b.i).slice(0, k); } };
  }
  const OLYMPIC_DOCS = [
    'The 2028 Summer Olympics, officially the Games of the XXXIV Olympiad and commonly known as Los Angeles 2028 or LA28, is an upcoming international multi-sport event scheduled for July 14-30, 2028.',
    'In 2028, Los Angeles will become the third city, following London and Paris, to host three Olympics.',
    'The 2024 Summer Olympics, officially the Games of the XXXIII Olympiad and branded as Paris 2024, were an international multi-sport event.',
    'A swimming pool 10 meters long, 4 meters wide and 2 meters deep holds 80 cubic meters of water.',
    'Hamsters are prey animals. Prey are food for predators.'];
  window.CH03B_LIB = { tfidf, OLYMPIC_DOCS };

  // ------------------------------------------------------------------ scene 1: chain of thought
  function sceneCot() {
    const s = new Scene('#s-cot');
    const L = 34, W = 560, S = 16;
    const q = 'Q: Please calculate the average of the numbers 2, 4, and 9.';
    const head = label(s, L, 26, 'the prompt, and what the model writes after it', { color: C.GREY_A, size: 15 });
    const rhead = label(s, 800, 26, 'what came back', { color: C.GREY_A, size: 15, align: 'center' });
    const divider = s.line(hidden({ x1: 640, x2: 640, y1: 16, y2: 520, color: C.GREY_D, width: 1 }));
    // state A: the question alone
    const qA = block(s, { x: L, y: 56, w: W, text: q, size: S, color: COL.x });
    const aA = block(s, { x: L, y: 56 + 24, w: W, text: 'A: The answer is 6.', size: S, color: COL.y, u: 0 });
    // state B: one demonstration with its answer
    const dB = block(s, { x: L, y: 56, w: W, text: 'Q: Please calculate the average of the numbers 1, 3, 5, and 7.\nA: The answer is 4.', size: S, color: C.GREY_B });
    const qB = block(s, { x: L, y: 56 + 64, w: W, text: q, size: S, color: COL.x });
    const aB = block(s, { x: L, y: 56 + 88, w: W, text: 'A: The answer is 7.', size: S, color: COL.y, u: 0 });
    // state C: one demonstration with its reasoning
    const dC = block(s, { x: L, y: 56, w: W, size: S, color: C.GREY_B, text: 'Q: Please calculate the mean square of the numbers 1, 3, 5, and 7.\nA: Calculate the square of each number: 1² = 1, 3² = 9, 5² = 25, and 7² = 49. Sum the squares, 1 + 9 + 25 + 49 = 84. There are 4 numbers in total. Divide the sum by the number of items, 84/4 = 21. The answer is 21.' });
    const reasonBar = s.line(hidden({ x1: L - 12, x2: L - 12, y1: 56 + dC.lh + 4, y2: 56 + dC.h - 4, color: C.GREY_B, width: 3 }));
    const reasonLab = label(s, L, 56 + dC.h + 14, '↑ the demonstration shows its working, not only its answer', { size: 13, color: C.GREY_C });
    const yq = 56 + dC.h + 40;
    const qC = block(s, { x: L, y: yq, w: W, text: q, size: S, color: COL.x });
    const aCtext = 'A: Calculate 2 + 4 + 9, which equals 15. There are three numbers. Divide the total sum by the count, resulting in 15/3 = 5. The answer is 5.';
    const aC = block(s, { x: L, y: yq + 24, w: W, text: aCtext, size: S, color: COL.y, u: 0 });
    const r15 = aC.locate('15'), r153 = aC.locate('15/3');
    const m15 = mark(s, r15, C.YELLOW), m153 = mark(s, r153, C.YELLOW);
    const tagR = label(s, r153.x + r153.w / 2, r153.y + r153.h + 12, '↑ 15, read back', { size: 13, color: C.YELLOW, align: 'center' });
    const loop = [tagR];
    const loopLab = block(s, { x: L, y: aC.locate('15/3').y + 50, w: W, size: 15, color: C.YELLOW, text: 'The model wrote 15 itself. When it reaches 15/3 = 5, the sum is already in the text it reads.' });
    // state D: zero-shot CoT
    const qD = block(s, { x: L, y: 56, w: W, text: q, size: S, color: COL.x });
    const trig = block(s, { x: L, y: 80, w: W, text: 'A: Let\'s think step by step.', size: S, color: COL.x });
    const aD = block(s, { x: L, y: 104, w: W, size: S, color: COL.y, u: 0, text: 'We have three numbers: 2, 4, and 9. Add these numbers together, 2 + 4 + 9 = 15. Determine how many numbers there are, which in this case is three. The average is calculated by dividing the total sum by the number of elements. Completing the division gives 15/3 = 5. So the answer is 5.' });
    const y2 = 104 + aD.h + 34;
    const second = frame(s, { x: L - 10, y: y2, w: W + 20, h: 96, color: C.GREY_C, label: 'a second call (Kojima et al., 2022)', fo: 0.03 });
    const s2a = block(s, { x: L, y: y2 + 12, w: W, size: 15, color: C.GREY_C, text: '[the question, the trigger and the reasoning above]' });
    const s2b = block(s, { x: L, y: y2 + 36, w: W, size: S, color: COL.x, text: 'Therefore, the answer (arabic numerals) is' });
    const s2c = block(s, { x: L + measure('Therefore, the answer (arabic numerals) is ', S), y: y2 + 36, w: 60, size: S, color: COL.y, text: '5', u: 0 });
    const s2note = label(s, L, y2 + 76, 'the first call reasons; the second only reads off the number', { size: 13, color: C.GREY_C });
    // the right-hand tally
    const rows = [['the question alone', '6', false], ['+ one demonstration, answer only', '7', false], ['+ one demonstration with reasoning', '5', true], ['+ “Let’s think step by step.”', '5', true]];
    const R = rows.map(([lab, v, ok], i) => {
      const y = 76 + i * 92;
      return [block(s, { x: 660, y, w: 270, size: 14, color: C.GREY_B, text: lab }),
        s.text(hidden({ x: 680, y: y + 52, text: v, size: 30, font: 'serif', color: ok ? COL.y : COL.bad })),
        s.text(hidden({ x: 712, y: y + 52, text: ok ? '✓ correct' : '✗ the mean is 15/3 = 5', size: 15, font: 'sans', color: ok ? COL.y : COL.bad }))];
    });
    const A = [qA, aA], B = [dB, qB, aB], Cc = [dC, reasonBar, reasonLab, qC, aC], D = [qD, trig, aD];

    s.step('Asked directly, a model has to produce the answer in the very next tokens. The book’s example: the average of 2, 4 and 9, answered with 6. The correct answer is 5.', t => {
      t.fadeIn([head, rhead, divider, qA]).then(0.1).fadeIn(aA, { dur: 0.1 }).to(aA, { u: 1 }, { dur: 0.6, ease: 'linear' }).then(0.1).fadeIn(R[0], { lag: 0.1 });
    });
    s.step('Add one solved example in front of the question: in-context learning. The model sees how a question maps to an answer, and still answers wrongly, with 7.', t => {
      t.fadeOut(A, { dur: 0.3 }).then().fadeIn([dB, qB], { lag: 0.15 }).then(0.1).fadeIn(aB, { dur: 0.1 }).to(aB, { u: 1 }, { dur: 0.6, ease: 'linear' }).then(0.1).fadeIn(R[1], { lag: 0.1 });
    });
    s.step('Chain of thought: the demonstration now shows its working, step by step, before its answer. Given the same question, the model writes the steps for its own problem first, and arrives at 5.', t => {
      t.fadeOut(B, { dur: 0.3 }).then().fadeIn([dC, reasonBar, reasonLab, qC], { lag: 0.12 }).then(0.2).fadeIn(aC, { dur: 0.1 }).to(aC, { u: 1 }, { dur: 2.6, ease: 'linear' }).then(0.1).fadeIn(R[2], { lag: 0.1 });
    });
    s.step('Why it helps. Each token is computed from all the text before it. The model wrote down the sum, 15, and when it later produces 15/3 = 5 that intermediate result is part of its input. The written steps are working memory, and each one is a further pass through the network.', t => {
      t.fadeIn([m15]).indicate(m15, { dur: 0.6 }).then(0.1).fadeIn([loop, m153]).then(0.1).fadeIn(loopLab);
    });
    s.step('Zero-shot CoT needs no demonstration. Start the answer with “Let’s think step by step.” and the model writes its own reasoning. This is the book’s zero-shot example, which also reaches 5.', t => {
      t.fadeOut([Cc, m15, m153, loop, loopLab], { dur: 0.3 }).then().fadeIn([qD, trig], { lag: 0.15 }).then(0.15).fadeIn(aD, { dur: 0.1 }).to(aD, { u: 1 }, { dur: 2.6, ease: 'linear' }).then(0.1).fadeIn(R[3], { lag: 0.1 });
    });
    s.step('Reasoning written this way does not always end in a clear answer. Kojima et al. (2022) add a second call: the first prompt and its reasoning, followed by “Therefore, the answer (arabic numerals) is”. The model then only has to copy the conclusion.', t => {
      t.fadeIn(second.all).fadeIn([s2a, s2b], { lag: 0.2 }).then(0.1).fadeIn(s2c, { dur: 0.1 }).to(s2c, { u: 1 }, { dur: 0.3 }).then(0.1).fadeIn(s2note);
    });
    s.done();
  }

  // ------------------------------------------------------------------ shared layout for the decomposition scenes
  function qaItem(s, x, y, w, q, a, o = {}) {
    const qb = block(s, { x, y, w, size: 17, color: o.qc || COL.x, text: 'Q: ' + q });
    const ab = block(s, { x, y: y + qb.h, w, size: 17, color: o.ac || COL.y, text: 'A: ' + a });
    return { qb, ab, h: qb.h + ab.h, all: [qb, ab] };
  }

  // ------------------------------------------------------------------ scene 2: least-to-most prompting
  function sceneL2m() {
    const VAR = { p0: COL.x, subs: C.YELLOW_D, p: COL.cur, a: COL.y, a0: COL.y, ctx: C.GREY_A, G: COL.M, S: COL.M };
    const s = new Scene('#s-l2m', { poster: 5, code: { title: 'Least-to-most prompting, (3.2)–(3.4)', lang: 'py', vars: VAR, lines: [
      ['1', 'subs = G(p0)                 # (3.2)'],
      ['2', 'ctx = [p0]'],
      ['3', 'for p in subs:'],
      ['4', '    a = S(p, ctx)            # (3.3)'],
      ['5', '    ctx = ctx + [p, a]'],
      ['6', 'a0 = S(p0, ctx)              # (3.4)'],
    ] } });
    const p0text = 'The environmental study conducted from 2015 to 2020 revealed that the average temperature in the region increased by 2.3 degrees Celsius. What was the duration of the environmental study?';
    const p0f = frame(s, { x: 24, y: 30, w: 560, h: 110, color: COL.x, label: 'p0, the problem' });
    const p0 = block(s, { x: 36, y: 38, w: 536, size: 17, color: COL.x, text: p0text });
    const G = boxText(s, { x: 640, y: 40, w: 92, h: 50, text: 'G', stroke: COL.M, textSize: 22 });
    const Glab = label(s, 744, 65, 'write the sub-problems', { size: 15, color: COL.M });
    const aG = arrow(s, 586, 65, 638, 65, COL.x);
    const subQ = ['When did the environmental study start?', 'When did the environmental study end?'];
    const chips = subQ.map((q, i) => s.cell(hidden({ x: 640, y: 116 + i * 48, w: 310, h: 38, radius: 6, stroke: C.YELLOW_D, text: `p${i + 1}: ${q.replace('environmental ', '')}`, font: 'sans', textSize: 16, textColor: C.YELLOW_D })));
    const aChip = arrow(s, 686, 92, 686, 114, C.YELLOW_D);
    const ctxF = frame(s, { x: 24, y: 172, w: 560, h: 280, color: C.GREY_A, label: 'ctx: what the solver reads', fo: 0.02, so: 0.5 });
    const ctxP0 = block(s, { x: 36, y: 184, w: 536, size: 16, color: COL.x, text: 'p0: The environmental study conducted from 2015 to 2020 revealed …' });
    const answers = ['The environmental study started in 2015.', 'The environmental study ended in 2020.'];
    const items = subQ.map((q, i) => qaItem(s, 36, 222 + i * 74, 536, q, answers[i]));
    const Sbox = boxText(s, { x: 640, y: 276, w: 92, h: 50, text: 'S', stroke: COL.M, textSize: 22 });
    const Slab = label(s, 744, 301, 'answer, reading ctx', { size: 15, color: COL.M });
    const inCtx = arrow(s, 586, 301, 638, 301, C.GREY_A);
    const inP = arrow(s, 686, 214, 686, 274, C.YELLOW);
    const outA = arrow(s, 686, 328, 686, 356, COL.y);
    const aOut = answers.map(a => block(s, { x: 640, y: 362, w: 300, size: 17, color: COL.y, text: a }));
    const fin = frame(s, { x: 24, y: 474, w: 916, h: 52, color: COL.y, label: 'a0 = S(p0, ctx)' });
    const finQ = block(s, { x: 36, y: 486, w: 420, size: 16, color: COL.x, text: 'Q: What was the duration of the study?' });
    const finA = block(s, { x: 400, y: 486, w: 536, size: 17, color: COL.y, bold: true, text: 'A: The duration of the environmental study was 5 years.', u: 0 });
    const curP = chips.map(c => s.cell(hidden({ x: c.p0.x - 4, y: c.p0.y - 4, w: c.p0.w + 8, h: c.p0.h + 8, radius: 8, stroke: C.YELLOW, lineWidth: 2.5 })));

    s.step('Least-to-most prompting (Zhou et al., 2023) splits a problem in two jobs. A generator <i>G</i> writes the sub-problems; a solver <i>S</i> answers them one at a time. Both are the same LLM with different prompts. Here is the book’s problem <span class="c-q"><i>p</i><sub>0</sub></span>.', { hl: [], tok: [] }, t => {
      t.fadeIn([p0f.all, p0, G, Glab, Sbox, Slab, ctxF.all], { lag: 0.05 });
    });
    s.step('One call to <i>G</i>, with a two-shot decomposition prompt, returns the list of sub-problems all at once: when the study started, and when it ended. This is (3.2).', { hl: ['1'], tok: ['subs', 'G', 'p0'], watch: { subs: '[p1, p2]' } }, t => {
      t.draw(aG, { dur: 0.4 }).then(0.1).draw(aChip, { dur: 0.3 }).then().fadeIn(chips, { lag: 0.3 });
    });
    s.step('The solver will not see sub-problems in isolation. Its context starts with the original problem, which holds the facts.', { hl: ['2'], tok: ['ctx', 'p0'], watch: { subs: '[p1, p2]', ctx: '[p0]' } }, t => {
      t.fadeIn(ctxP0).indicate(ctxP0, { color: COL.x });
    });
    subQ.forEach((q, i) => {
      const prior = i ? ' The context now holds p1 and its answer as well.' : '';
      s.step(`<b>Sub-problem ${i + 1}.</b> <i>S</i> reads the context and <span class="c-a">p<sub>${i + 1}</sub></span> and answers: <span class="c-n">${answers[i]}</span>${prior} The question–answer pair is then appended to the context, which is (3.3): each answer is conditioned on <i>p</i><sub>0</sub> and every earlier pair.`,
        { hl: ['3', '4'], tok: ['p', 'S', 'ctx'], watch: { p: `p${i + 1}`, ctx: i ? '[p0, p1, a1]' : '[p0]' }, trace: `${s.v('a', 'a' + (i + 1))} = ${s.v('S', 'S')}(${s.v('p', 'p' + (i + 1))}, ${s.v('ctx', i ? '{p0, p1, a1}' : '{p0}')})` }, t => {
          t.fadeIn(curP[i], { dur: 0.3 }).draw(inP, { dur: 0.3 }).draw(inCtx, { dur: 0.3 }).then(0.2).indicate(Sbox, { color: COL.M });
          if (i) t.indicate(items[0].ab, { color: COL.y });
          t.then().draw(outA, { dur: 0.3 }).then().fadeIn(aOut[i]).mark();
          t.hl(['5']).tok(['ctx', 'p', 'a']).watch({ p: `p${i + 1}`, a: answers[i].match(/\d{4}/)[0], ctx: i ? '[p0, p1, a1, p2, a2]' : '[p0, p1, a1]' });
          t.fadeIn(items[i].all, { lag: 0.15 }).fadeOut([aOut[i], curP[i]], { dur: 0.4 }).then().set([inP, inCtx, outA], { progress: 0 });
        });
    });
    s.step('Last, the solver answers <i>p</i><sub>0</sub> itself with every sub-answer in view, which is (3.4). Subtracting 2015 from 2020 is easy once both years have been written down.', { hl: ['6'], tok: ['a0', 'S', 'p0', 'ctx'], watch: { ctx: '[p0, p1, a1, p2, a2]', a0: '5 years' }, trace: '' }, t => {
      t.fadeIn([fin.all, finQ]).then(0.1).fadeIn(finA, { dur: 0.1 }).to(finA, { u: 1 }, { dur: 1.0, ease: 'linear' });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: sub-problems generated on the fly (3.5)
  function sceneDynamic() {
    const VAR = { p0: COL.x, p: COL.cur, a: COL.y, a0: COL.y, hist: C.GREY_A, G: COL.M, S: COL.ext };
    const s = new Scene('#s-dynamic', { poster: 5, code: { title: 'Sub-problems generated on the fly, (3.5)', lang: 'py', vars: VAR, lines: [
      ['1', 'hist = []'],
      ['2', 'loop:'],
      ['3', '    p = G(p0, hist)          # (3.5)'],
      ['4', '    if p is DONE: break'],
      ['5', '    a = S[p.tool](p)         # LLM, search, calculator'],
      ['6', '    hist = hist + [(p, a)]'],
      ['7', 'a0 = S0(p0, hist)            # (3.4)'],
    ] } });
    const p0f = frame(s, { x: 24, y: 30, w: 560, h: 62, color: COL.x, label: 'p0, the problem' });
    const p0 = block(s, { x: 36, y: 37, w: 536, size: 17, color: COL.x, text: 'What is the capital of the country where Albert Einstein was born?' });
    const G = boxText(s, { x: 640, y: 30, w: 92, h: 50, text: 'G', stroke: COL.M, textSize: 22 });
    const Glab = label(s, 744, 55, 'next sub-question, or DONE', { size: 15, color: COL.M });
    const histF = frame(s, { x: 24, y: 130, w: 560, h: 256, color: C.GREY_A, label: 'hist: questions asked and answers found', fo: 0.02, so: 0.5 });
    const tools = [boxText(s, { x: 640, y: 250, w: 130, h: 46, text: 'web search', stroke: COL.ext, textSize: 17 }), boxText(s, { x: 800, y: 250, w: 130, h: 46, text: 'LLM', stroke: COL.M, textSize: 17 })];
    const toolLab = label(s, 640, 230, 'solvers S', { size: 15, color: C.GREY_B });
    const steps = [{ q: 'Where was Albert Einstein born?', tool: 0, a: 'Ulm, Germany' }, { q: 'What is the capital of Germany?', tool: 1, a: 'Berlin' }];
    const chip = steps.map(st => s.cell(hidden({ x: 600, y: 120, w: 340, h: 40, radius: 6, stroke: C.YELLOW, text: st.q, font: 'sans', textSize: 17, textColor: C.YELLOW })));
    const aG = arrow(s, 686, 82, 686, 118, C.YELLOW);
    const toT = steps.map(st => arrow(s, 770, 162, st.tool ? 865 : 705, 248, C.YELLOW));
    const res = steps.map(st => block(s, { x: st.tool ? 800 : 640, y: 312, w: 150, size: 17, color: st.tool ? COL.y : COL.ext, text: st.a }));
    const items = steps.map((st, i) => qaItem(s, 36, 146 + i * 70, 536, st.q, st.a, { qc: C.YELLOW_D, ac: st.tool ? COL.y : COL.ext }));
    const done = s.cell(hidden({ x: 600, y: 120, w: 340, h: 40, radius: 6, stroke: C.GREY_B, text: 'DONE', font: 'sans', textSize: 17, textColor: C.GREY_B }));
    const fin = frame(s, { x: 24, y: 412, w: 916, h: 52, color: COL.y, label: 'a0 = S0(p0, hist)' });
    const finA = block(s, { x: 36, y: 425, w: 880, size: 17, bold: true, color: COL.y, text: 'The capital of Germany, the country where Einstein was born, is Berlin.' });
    const why = mark(s, items[0].ab.locate('Germany'), C.YELLOW);
    const why2 = block(s, { x: 36, y: 400, w: 880, size: 15, color: C.YELLOW, text: 'p2 names Germany, which was not known until p1 was answered: it could not have been written in advance.' });

    s.step('A multi-hop question from the book. Least-to-most would write every sub-question first. Here the generator <i>G</i> writes one sub-question at a time, after seeing the answers so far, which is (3.5) (Dua et al., 2022).', { hl: ['1'], tok: ['hist'], watch: { hist: '[]' } }, t => {
      t.fadeIn([p0f.all, p0, G, Glab, histF.all, tools, toolLab], { lag: 0.05 });
    });
    steps.forEach((st, i) => {
      s.step(i === 0 ? `<i>G</i> reads <i>p</i><sub>0</sub> and an empty history and asks the first thing it needs: <span class="c-a">${st.q}</span>`
        : `<i>G</i> is called again, now with the first answer in its history, and writes <span class="c-a">${st.q}</span>`,
      { hl: ['3', '4'], tok: ['p', 'G', 'p0', 'hist'], watch: { hist: i ? '[(p1, a1)]' : '[]', p: 'p' + (i + 1) }, trace: '' }, t => {
        if (i) t.fadeOut([chip[0], res[0]], { dur: 0.3 }).set(toT[0], { progress: 0, opacity: 0 });
        t.indicate(G, { color: COL.M }).draw(aG, { dur: 0.3 }).then().fadeIn(chip[i]);
        if (i) t.then(0.2).fadeIn([why, why2]);
      });
      s.step(st.tool === 0 ? 'A solver need not be a language model. This sub-question is a lookup, so it goes to <span class="c-h">web search</span>, which returns <span class="c-h">Ulm, Germany</span>. The pair is added to the history.'
        : 'This one the LLM can answer from what it learned in training: <span class="c-n">Berlin</span>. The pair is added to the history.',
      { hl: ['5', '6'], tok: ['a', 'S', 'p', 'hist'], watch: { p: 'p' + (i + 1), a: st.a, hist: i ? '[(p1, a1), (p2, a2)]' : '[(p1, a1)]' }, trace: `${s.v('a', 'a' + (i + 1))} = ${s.v('S', st.tool ? 'LLM' : 'search')}(${s.v('p', 'p' + (i + 1))})` }, t => {
        t.fadeOut(aG, { dur: 0.2 }).set(aG, { progress: 0 }).then().to(aG, { opacity: 1 }, { dur: 0 });
        t.fadeIn(toT[i], { dur: 0.01 }).draw(toT[i], { dur: 0.4 }).then().indicate(tools[st.tool]).then().fadeIn(res[i]).then(0.2).fadeIn(items[i].all, { lag: 0.15 });
      });
    });
    s.step('Called a third time, <i>G</i> decides the history is enough and returns DONE. A final call answers <i>p</i><sub>0</sub> from the history. The path was not fixed in advance; each step chose the next. The book notes that a solver can itself decompose (Khot et al., 2023), and that choosing these calls is a sequential decision problem of the kind reinforcement learning studies.', { hl: ['4', '7'], tok: ['p', 'a0', 'hist', 'p0'], watch: { hist: '[(p1, a1), (p2, a2)]', a0: 'Berlin' }, trace: '' }, t => {
      t.fadeOut([chip[1], res[1], toT[1], why, why2], { dur: 0.3 }).then().indicate(G, { color: COL.M }).fadeIn(done).then(0.3).fadeIn([fin.all, finA]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: self-refinement loop
  function sceneRefine() {
    const VAR = { x: COL.x, y: COL.y, fb: COL.score, M: COL.M, t: COL.cur };
    const s = new Scene('#s-refine', { poster: 4, code: { title: 'Self-refinement (Madaan et al., 2024)', lang: 'py', vars: VAR, lines: [
      ['1', 'y = M(predict(x))              # prediction'],
      ['2', 'for t in range(T):'],
      ['3', '    fb = M(feedback(x, y))     # feedback'],
      ['4', '    if fb says "no issues": break'],
      ['5', '    y = M(refine(x, y, fb))    # refinement'],
    ] } });
    const W = 884, X = 38, S = 16, GAP = 30;
    // Paragraphs first, then frames sized to them, stacked from the top.
    let yy = 24;
    const card = (text, color, lab, o = {}) => {
      const b = block(s, { x: X, y: yy + 5, w: W, size: S, color, u: o.u ?? 1, text });
      const f = frame(s, { x: X - 12, y: yy, w: W + 24, h: b.h + 10, color, label: lab, dash: o.dash });
      yy += b.h + 10 + GAP;
      return [f, b];
    };
    const [xf, xb] = card('Generate a response to the question: “What are some major environmental concerns today?”', COL.x, 'x');
    const [y0f, y0] = card('Major environmental concerns today include climate change, air and water pollution, deforestation, loss of biodiversity, and ocean degradation.', COL.y, 'y, round 0', { u: 0 });
    const [fbf, fb] = card('The response provided is accurate and highlights key environmental concerns. However, it would benefit from more specific and detailed descriptions of these concerns. Suggestions: 1. Include specific examples of environmental issues. 2. Add information about major pollutants. 3. Specify the regions most affected.', COL.score, 'fb, from the same model', { u: 0 });
    const [y1f, y1] = card('Key environmental concerns include climate change, evidenced by rising global temperatures and severe weather patterns; significant air and water pollution in urban and industrial areas; rampant deforestation in regions like the Amazon, causing biodiversity loss; and ocean degradation, highlighted by coral reef bleaching and widespread overfishing.', COL.y, 'y, round 1', { u: 0 });
    const adds = ['rising global temperatures', 'urban and industrial areas', 'the Amazon', 'coral reef bleaching'].flatMap(w => y1.span(w)).map(r => mark(s, r, COL.score, { fill: 0.15 }));
    const [fb2f, fb2] = card('No further issues.', COL.score, 'fb, round 2 (illustration)', { dash: [5, 4] });
    const stop = label(s, X, yy - 8, 'loop ends: the last refinement is the output', { size: 16, color: C.GREY_A });

    s.step('Self-refinement makes the model check its own work. The task <span class="c-q"><i>x</i></span> is the book’s example: a question to answer.', { hl: [], tok: ['x'] }, t => {
      t.fadeIn([xf.all, xb]);
    });
    s.step('<b>Prediction.</b> The model answers as usual. The response <span class="c-n"><i>y</i></span> is correct and general.', { hl: ['1'], tok: ['y', 'M', 'x'] }, t => {
      t.fadeIn([y0f.all, y0], { dur: 0.3 }).to(y0, { u: 1 }, { dur: 1.2, ease: 'linear' });
    });
    s.step('<b>Feedback.</b> A second prompt hands the question and the response back to the same model and asks it to judge accuracy and depth. The <span class="c-r">feedback</span> names three specific gaps.', { hl: ['2', '3'], tok: ['fb', 'M', 'x', 'y'], watch: { t: 0 } }, t => {
      t.fadeIn([fbf.all, fb], { dur: 0.3 }).to(fb, { u: 1 }, { dur: 2.0, ease: 'linear' });
    });
    s.step('<b>Refinement.</b> The feedback is not “no issues”, so a third prompt holds the question, the response and the feedback and asks for a refined response. The new <span class="c-n"><i>y</i></span> adds the examples, pollutants and regions that were asked for.', { hl: ['4', '5'], tok: ['y', 'fb', 'M'], watch: { t: 0 } }, t => {
      t.fadeIn([y1f.all, y1], { dur: 0.3 }).to(y1, { u: 1 }, { dur: 2.2, ease: 'linear' }).then(0.1).fadeIn(adds, { lag: 0.2 });
    });
    s.step('The last two steps can repeat. Something has to stop the loop: here, feedback that finds nothing more to fix, or a cap of <i>T</i> rounds. The book leaves the stopping rule open, and notes that errors made early carry into later rounds.', { hl: ['3', '4'], tok: ['fb', 't'], watch: { t: 1 } }, t => {
      t.fadeIn([fb2f.all, fb2]).then(0.2).fadeIn(stop);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: refining a translation, and deliberate-then-generate
  function sceneDtg() {
    const s = new Scene('#s-dtg');
    const X = 40, W = 880;
    const src = block(s, { x: X, y: 44, w: W, size: 17, color: COL.x, text: '一系列考古发现奠定红山文化在中华文明起源研究中的重要地位。最新公布的研究成果认为，大约从距今5800年开始，中华大地上各个区域相继出现较为明显的社会分化，进入文明起源的加速阶段。' });
    const srcLab = label(s, X, 24, 'source (Chinese)', { size: 13, color: COL.x });
    const before = 'A series of discoveries have cemented the significant role of the Hongshan culture in studies on the origins of Chinese civilization. The latest research findings suggests that, starting from around 5800 years ago, many regions across China began to experience noticeable social differentiations, entering an accelerated phase in the origin of civilization.';
    const y0Lab = label(s, X, 128, 'translation to refine', { size: 13, color: COL.y });
    const y0 = block(s, { x: X, y: 140, w: W, size: 16, color: COL.y, text: before });
    const edits = { discoveries: ['archaeological', 'discoveries'], suggests: ['suggest'], many: ['various'] };
    const diffTok = [];
    before.split(' ').forEach(w => {
      if (w === 'discoveries') diffTok.push({ t: 'archaeological', c: C.WHITE, bg: COL.y }, { t: w, c: COL.y });
      else if (w === 'suggests') diffTok.push({ t: 'suggests', c: COL.bad, strike: true }, { t: 'suggest', c: C.WHITE, bg: COL.y });
      else if (w === 'many') diffTok.push({ t: 'many', c: COL.bad, strike: true }, { t: 'various', c: C.WHITE, bg: COL.y });
      else diffTok.push({ t: w, c: COL.y });
    });
    void edits;
    const y1Lab = label(s, X, 268, 'after “Please refine the translation”: the three edits in the book', { size: 13, color: COL.y });
    const y1 = words(s, { x: X, y: 280, w: W, size: 16, tokens: diffTok });
    const note = block(s, { x: X, y: 420, w: W, size: 15, color: C.GREY_B, text: 'A bare “please refine” gives the model no hint where to look. Feedback that names an aspect, such as “correct all the grammatical errors”, points it at suggests → suggest.' });
    // DTG
    const dtgF = frame(s, { x: X - 12, y: 140, w: W + 24, h: 264, color: C.GREY_C, label: 'deliberate-then-generate prompt (Li et al., 2023)', fo: 0.03 });
    const d1 = block(s, { x: X, y: 152, w: W, size: 16, color: COL.x, text: 'Given the Chinese sentence: 一系列考古发现奠定红山文化在中华文明起源研究中的重要地位。' });
    const d2 = block(s, { x: X, y: 152 + d1.h + 6, w: W, size: 16, color: COL.x, text: 'The English translation is: A variety of innovative techniques have redefined the importance of modern art in contemporary cultural studies.' });
    const wrongR = d2.span('A variety of innovative techniques have redefined the importance of modern art in contemporary cultural studies.').map(r => mark(s, r, COL.bad, { fill: 0.1 }));
    const d3 = block(s, { x: X, y: 152 + d1.h + d2.h + 18, w: W, size: 16, color: COL.x, text: 'Please first detect the type of error, and then refine the translation.' });
    const yE = 152 + d1.h + d2.h + 18 + d3.h + 8;
    const d4 = block(s, { x: X, y: yE, w: 120, size: 16, color: COL.x, text: 'Error Type:' });
    const d5 = block(s, { x: X + 104, y: yE, w: 400, size: 16, color: COL.bad, bold: true, text: 'Incorrect Translation' });
    const d6 = block(s, { x: X, y: yE + 30, w: W, size: 16, color: COL.y, u: 0, text: 'A series of archaeological discoveries have cemented the significant role of the Hongshan culture in studies on the origins of Chinese civilization.' });
    const d6lab = label(s, X, yE + 30 + 2 * 23 + 12, 'the model writes the refined translation after the error type (shown: the book’s refinement of this sentence)', { size: 13, color: C.GREY_C });
    const neg = block(s, { x: X, y: 432, w: W, size: 15, color: C.GREY_B, text: 'The “translation” is a random sentence from the dataset, and the error type is set by hand. The model only has to deliberate and write; it never has to find an error. The book calls this learning from negative evidence.' });

    s.step('Self-refinement without a feedback step: translate, then ask the same model to “refine the translation to improve its accuracy and fluency if necessary”. This is the source and the translation to be refined, from the book.', t => {
      t.fadeIn([srcLab, src, y0Lab, y0], { lag: 0.1 });
    });
    s.step('The refinement makes three edits: it adds “archaeological”, corrects “suggests” to “suggest”, and replaces “many” with “various”. The process can be iterated, with each output fed back in.', t => {
      t.fadeIn([y1Lab, y1]).then(0.2).fadeIn(note);
    });
    s.step('Deliberate-then-generate (DTG) asks for the error type first and the refined output after it, in one call: feedback and refinement merged. Here the “translation” it is given is plainly wrong.', t => {
      t.fadeOut([y0Lab, y0, y1Lab, y1, note], { dur: 0.3 }).then().fadeIn([dtgF.all, d1, d2, d3], { lag: 0.1 }).then(0.1).fadeIn(wrongR);
    });
    s.step('The error type is filled in as “Incorrect Translation”, and the model writes a new translation after it. The wrong input was sampled on purpose.', t => {
      t.fadeIn([d4, d5], { lag: 0.2 }).then(0.2).fadeIn(d6, { dur: 0.1 }).to(d6, { u: 1 }, { dur: 1.6, ease: 'linear' }).then().fadeIn([d6lab, neg]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: three kinds of ensembling, and self-consistency
  function sceneEnsemble() {
    const s = new Scene('#s-ensemble');
    const rowsY = [24, 192, 360], H = 150;
    function diagram(y0, kind) {
      const objs = [], mid = y0 + H / 2 - 18, ys = [y0 + 22, mid, y0 + H - 58];
      const t = label(s, 30, y0 + 6, ['(a) model ensembling', '(b) prompt ensembling', '(c) output ensembling'][kind], { size: 14, color: C.GREY_A });
      objs.push(t);
      const inp = kind === 1 ? ys.map((y, i) => boxText(s, { x: 40, y, w: 150, h: 36, text: 'prompt ' + (3 - i), stroke: COL.x, textSize: 14 })) : [boxText(s, { x: 40, y: mid, w: 150, h: 36, text: 'prompt', stroke: COL.x, textSize: 14 })];
      const mod = kind === 0 ? ys.map((y, i) => boxText(s, { x: 300, y, w: 150, h: 36, text: 'LLM' + (3 - i), stroke: COL.M, textSize: 14 })) : [boxText(s, { x: 300, y: mid, w: 150, h: 36, text: 'LLM', stroke: COL.M, textSize: 14 })];
      const pred = ys.map((y, i) => boxText(s, { x: 560, y, w: 150, h: 36, text: 'prediction ' + (3 - i), stroke: COL.y, textSize: 14 }));
      objs.push(inp, mod, pred);
      const ar = [];
      if (kind === 0) ys.forEach(y => ar.push(arrow(s, 192, mid + 18, 298, y + 18, C.GREY_B)));
      else if (kind === 1) ys.forEach(y => ar.push(arrow(s, 192, y + 18, 298, mid + 18, C.GREY_B)));
      else ar.push(arrow(s, 192, mid + 18, 298, mid + 18, C.GREY_B));
      if (kind === 0) ys.forEach(y => ar.push(arrow(s, 452, y + 18, 558, y + 18, C.GREY_B)));
      else ys.forEach(y => ar.push(arrow(s, 452, mid + 18, 558, y + 18, C.GREY_B)));
      if (kind === 2) objs.push(label(s, 470, ys[0] + 8, 'sample', { size: 13, color: C.GREY_C }));
      const brace = s.custom((ctx) => {
        const x = 724, a = ys[0], b = ys[2] + 36;
        ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, a); ctx.quadraticCurveTo(x + 12, a, x + 12, a + 12); ctx.lineTo(x + 12, (a + b) / 2 - 8);
        ctx.lineTo(x + 20, (a + b) / 2); ctx.lineTo(x + 12, (a + b) / 2 + 8); ctx.lineTo(x + 12, b - 12); ctx.quadraticCurveTo(x + 12, b, x, b); ctx.stroke();
      }, { opacity: 0 });
      const comb = block(s, { x: 756, y: mid - 2, w: 190, size: 15, color: COL.score, text: 'combine or select → final prediction' });
      objs.push(brace, comb);
      return { objs, ar };
    }
    const D = [0, 1, 2].map(k => diagram(rowsY[k], k));
    // self-consistency
    const Q = block(s, { x: 30, y: 22, w: 900, size: 15, color: COL.x, text: 'Q: Three friends play a game where they flip a fair coin. Each friend flips the coin once. What is the probability that exactly one of them flips heads?  A: Let’s think step by step.' });
    const paths = [
      'Each coin flip is an independent event … Consider the possible outcomes for three flips: HHH, HHT, HTH, HTT, THH, THT, TTH, TTT. Out of these, only HHH, HHT, HTH, and THH are relevant. We are only interested in scenarios with exactly one head: HTT, THT, and TTH. There are 3 such outcomes out of 8 total, giving a probability of 3/8.',
      'Using a binomial probability formula, where p is 0.5 … the formula for exactly k successes in n trials is C(n, k) pᵏ (1 − p)ⁿ⁻ᵏ. Plugging in the values, we get C(3, 1)(0.5)¹(0.5)² = 3 · 0.5 · 0.25 = 0.375.',
      '… we might initially think this is simply a matter of picking which flip is the heads. There are three flips, so one might incorrectly assume that the chance … would be 1 out of 3. Thus, they might conclude that the probability of exactly one head is 1/3 = 33.3%.'];
    let yy = 22 + Q.h + 26;
    const PY = [];
    const PB = paths.map((p, i) => { const b = block(s, { x: 44, y: yy + 6, w: 572, size: 14, lh: 19, color: COL.y, text: p }); PY.push(yy); yy += b.h + 12 + 24; return b; });
    const PF = PB.map((b, i) => frame(s, { x: 30, y: PY[i], w: 600, h: b.h + 12, color: COL.y, label: `sampled path ${i + 1}`, fo: 0.03, so: 0.5 }));
    const raw = ['3/8', '0.375', '1/3 = 33.3%'], norm = ['0.375', '0.375', '0.333'];
    const ansRaw = raw.map((r, i) => s.text(hidden({ x: 650, y: PY[i] + 16, text: r, size: 22, font: 'serif', color: COL.y })));
    const ansN = norm.map((r, i) => s.text(hidden({ x: 650, y: PY[i] + 46, text: '= ' + r, size: 17, font: 'sans', color: C.GREY_B })));
    const tallyLab = label(s, 790, 100, 'votes', { size: 15, color: COL.score });
    const bar1 = s.cell(hidden({ x: 790, y: 130, w: 0, h: 34, fill: COL.score, fillOpacity: 0.5, stroke: COL.score })), bar2 = s.cell(hidden({ x: 790, y: 196, w: 0, h: 34, fill: COL.score, fillOpacity: 0.5, stroke: COL.score }));
    const bl1 = label(s, 790, 182, '0.375: 2 votes', { size: 15, color: COL.y }), bl2 = label(s, 790, 248, '0.333: 1 vote', { size: 15, color: COL.bad });
    const win = block(s, { x: 790, y: 290, w: 160, size: 17, bold: true, color: COL.y, text: 'answer: 0.375, the consensus' });
    const bad = PB[0].span('Out of these, only HHH, HHT, HTH, and THH are relevant.').map(r => mark(s, r, COL.bad, { fill: 0.12 }));
    const badLab = block(s, { x: 30, y: yy - 14, w: 900, size: 14, color: COL.bad, text: 'The marked sentence in path 1 is false (those are the outcomes with two or more heads), yet the path counts as a correct vote: only its final answer is compared.' });

    D.forEach((d, k) => {
      const txt = [
        '<b>Model ensembling</b> (the book’s Fig. 3.2a): one prompt, several different LLMs, one prediction from each, then combine them or select one.',
        '<b>Prompt ensembling</b> (Fig. 3.2b): one LLM, several prompts for the same task, such as “Make this text simpler”, “Condense and simplify this text”, “Rewrite for easy reading”. This is (3.6): ŷ = Combine(ŷ<sub>1</sub>, …, ŷ<sub><i>K</i></sub>).',
        '<b>Output ensembling</b> (Fig. 3.2c): one LLM, one prompt, several samples from its output distribution. The variety comes from sampling alone. The three can be mixed, for example several prompts with several samples each.'][k];
      s.step(txt, t => { t.fadeIn(d.objs, { lag: 0.04 }).then(0.05).draw(d.ar, { dur: 0.4, lag: 0.05 }); });
    });
    s.step('<b>Self-consistency</b> (Wang et al., 2022) is output ensembling for reasoning: prompt with chain of thought, sample several paths, and keep the answer most paths agree on. These are the book’s three sampled paths for a probability question.', t => {
      t.fadeOut(D.flatMap(d => d.objs.concat(d.ar)), { dur: 0.4 }).then().fadeIn(Q).then(0.1);
      PB.forEach((b, i) => { t.fadeIn(PF[i].all, { dur: 0.3 }).fadeIn(b, { dur: 0.3 }).then(0.15); });
    });
    s.step('Read off each path’s final answer. 3/8 and 0.375 are the same number, so the answers are normalised before they are counted.', t => {
      t.fadeIn(ansRaw, { lag: 0.25 }).then(0.2).fadeIn(ansN, { lag: 0.25 });
    });
    s.step('Count. 0.375 has two votes and 1/3 has one, so 0.375 is the output. The answer with the most votes is chosen, not the path with the highest probability.', t => {
      t.fadeIn([tallyLab, bar1, bar2], { dur: 0.2 }).to(bar1, { w: 140 }, { dur: 0.6 }).to(bar2, { w: 70 }, { dur: 0.6 }).then().fadeIn([bl1, bl2]).then(0.1).fadeIn(win).to([ansRaw[2], ansN[2]], { color: COL.bad }, { dur: 0.4 });
    });
    s.step('A detail in the book’s own example: path 1, labelled correct, contains a false sentence. Self-consistency never reads the reasoning. It is a vote on answers, so it helps where answers can be compared exactly, such as numbers or multiple-choice letters.', t => {
      t.fadeIn(bad).then(0.1).fadeIn(badLab);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: token-level combination (3.7)
  function sceneTokens() {
    const VAR = { x_k: COL.x, y: COL.y, logp: COL.M, score: COL.score, y_j: COL.cur };
    const s = new Scene('#s-tokens', { poster: 3, code: { title: 'Combining K prompts token by token, (3.7)', lang: 'py', vars: VAR, lines: [
      ['1', 'y = []'],
      ['2', 'for j = 1, 2, ...:'],
      ['3', '    for k = 1..K:  logp[k] = log Pr(· | x_k, y)'],
      ['4', '    score = logp[1] + ... + logp[K]     # (3.7)'],
      ['5', '    y_j = argmax score'],
      ['6', '    y.append(y_j)'],
    ] } });
    const prompts = ['Make this text simpler.', 'Condense and simplify this text.', 'Rewrite for easy reading.'];
    const cand = ['Discoveries', 'Archaeologists', 'New'];
    const P = [[0.5, 0.4, 0.1], [0.1, 0.4, 0.5], [0.45, 0.4, 0.15]];
    const rowY = [30, 160, 290], bx = 470, bw = 230;
    const pr = prompts.map((p, k) => block(s, { x: 30, y: rowY[k] + 10, w: 250, size: 17, color: COL.x, text: `x${k + 1}: ${p} {text}` }));
    const ylab = prompts.map((p, k) => block(s, { x: 30, y: rowY[k] + 10 + pr[k].h + 6, w: 250, size: 17, color: COL.y, text: 'y:', u: 1 }));
    const ytok = prompts.map((p, k) => block(s, { x: 56, y: rowY[k] + 10 + pr[k].h + 6, w: 230, size: 17, bold: true, color: COL.y, text: 'Archaeologists' }));
    const cl = [], bars = [], vl = [], lg = [];
    P.forEach((row, k) => row.forEach((p, v) => {
      const y = rowY[k] + 6 + v * 36;
      cl.push(s.text(hidden({ x: bx - 10, y: y + 13, text: cand[v], size: 16, font: 'sans', color: C.GREY_A, align: 'right' })));
      bars.push(s.cell(hidden({ x: bx, y, w: bw * p, h: 26, fill: COL.M, fillOpacity: 0.45, stroke: COL.M, lineWidth: 1 })));
      vl.push(s.text(hidden({ x: bx + bw * p + 8, y: y + 13, text: p.toFixed(2), size: 16, font: 'sans', color: COL.M })));
      lg.push(s.text(hidden({ x: 900, y: y + 13, text: 'log ' + Math.log(p).toFixed(2).replace('-', '−'), size: 16, font: 'sans', color: COL.M, align: 'right' })));
    }));
    const top1 = P.map((row, k) => { const v = row.indexOf(Math.max(...row)); return s.cell(hidden({ x: bx - 120, y: rowY[k] + 4 + v * 36, w: 120 + bw * row[v] + 50, h: 30, radius: 5, stroke: COL.score, lineWidth: 2 })); });
    const sy = 420;
    const scoreLab = label(s, 30, sy + 16, 'score = Σ log Pr', { size: 16, color: COL.score });
    const prod = cand.map((c, v) => P.reduce((a, row) => a * row[v], 1));
    const sbars = cand.map((c, v) => s.cell(hidden({ x: 200 + v * 230, y: sy, w: 0, h: 30, fill: COL.score, fillOpacity: 0.5, stroke: COL.score })));
    const slab = cand.map((c, v) => s.text(hidden({ x: 200 + v * 230, y: sy + 48, text: `${c}: ${P.reduce((a, row) => a + Math.log(row[v]), 0).toFixed(2).replace('-', '−')}`, size: 16, font: 'sans', color: COL.score })));
    const plab = cand.map((c, v) => s.text(hidden({ x: 200 + v * 230, y: sy + 70, text: `product ${prod[v].toFixed(4).replace(/0+$/, '')}`, size: 13, font: 'sans', color: C.GREY_B })));
    const winBox = s.cell(hidden({ x: 190 + 230, y: sy - 8, w: 220, h: 92, radius: 8, stroke: C.YELLOW, lineWidth: 2.5 }));
    const voteNote = block(s, { x: 30, y: 506, w: 900, size: 14, color: C.GREY_A, text: 'A vote over each prompt’s favourite word would pick Discoveries, 2 to 1.' });

    s.step('Prompt ensembling can also combine the prompts at every token, which is (3.7). Three prompts for the same simplification task. The next steps show made-up probabilities for each prompt; the widget below lets you change them.', { hl: ['1', '2'], tok: ['y'] }, t => {
      t.fadeIn(pr, { lag: 0.15 });
    });
    s.step('For the first output token, run the model once per prompt. Each prompt gives its own <span class="c-t">distribution</span> over the next word. Prompt 1 prefers “Discoveries”, prompt 2 prefers “New”.', { hl: ['3'], tok: ['logp', 'x_k'], watch: { j: 1, K: 3 } }, t => {
      t.fadeIn([cl, bars, vl], { lag: 0.03 }).then(0.2).fadeIn(top1, { lag: 0.2 });
    });
    s.step('Take logs and add them across prompts, word by word. Adding logs multiplies the probabilities, so a word that any one prompt finds unlikely is pulled down hard.', { hl: ['4'], tok: ['score', 'logp'], watch: { j: 1, K: 3 }, trace: '' }, t => {
      t.fadeOut(top1, { dur: 0.3 }).fadeIn(lg, { lag: 0.04 }).then(0.2).fadeIn([scoreLab, sbars, slab, plab], { dur: 0.3 });
      const sc = cand.map((c, v) => P.reduce((a, row) => a + Math.log(row[v]), 0));
      sbars.forEach((b, v) => t.to(b, { w: 200 * Math.exp(sc[v] - Math.max(...sc)) }, { dur: 0.7 }));
      t.trace(cand.map((c, v) => `${c}: ${P.map(row => s.v('logp', Math.log(row[v]).toFixed(2))).join(' + ')} = ${s.v('score', sc[v].toFixed(2))}`).join('<br>') + '<br>(terms rounded; the sums are exact)');
    });
    s.step('The arg max of the summed scores is “Archaeologists”, a word no single prompt ranked first. A vote on each prompt’s favourite would have chosen “Discoveries”.', { hl: ['5'], tok: ['y_j', 'score'], watch: { j: 1, y_j: 'Archaeologists' } }, t => {
      t.fadeIn(winBox).indicate(slab[1], { color: C.YELLOW }).then(0.2).fadeIn(voteNote);
    });
    s.step('The chosen word is appended to the output of every prompt, and step 2 starts from three contexts that all end in “Archaeologists”. Each output token costs <i>K</i> forward passes, one per prompt.', { hl: ['6', '2'], tok: ['y', 'y_j'], watch: { j: 2, y: '[Archaeologists]' }, trace: '' }, t => {
      t.fadeOut([cl, bars, vl, lg, voteNote], { dur: 0.4 }).then().fadeIn([ylab, ytok], { lag: 0.1 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: retrieval-augmented generation
  function sceneRag() {
    const VAR = { q: COL.x, index: COL.ext, hits: COL.ext, prompt: C.BLUE_D, y: COL.y, M: COL.M };
    const s = new Scene('#s-rag', { poster: 3, code: { title: 'Retrieve, then read', lang: 'py', vars: VAR, lines: [
      ['1', 'hits = index.search(q, k=2)     # steps 1-2'],
      ['2', 'prompt = template(q, hits)       # step 3'],
      ['3', 'y = M(prompt)'],
    ] } });
    const { tfidf, OLYMPIC_DOCS } = window.CH03B_LIB;
    const q = 'Where will the 2028 Olympics be held?';
    const qb = s.cell(hidden({ x: 24, y: 20, w: 420, h: 40, radius: 6, stroke: COL.x, fill: COL.x, fillOpacity: 0.08, text: 'q: ' + q, font: 'sans', textSize: 16, textColor: COL.x }));
    const short = ['The 2028 Summer Olympics … commonly known as Los Angeles 2028 or LA28 …', 'In 2028, Los Angeles will become the third city … to host three Olympics.', 'The 2024 Summer Olympics … branded as Paris 2024 …', 'A swimming pool 10 meters long … holds 80 cubic meters of water.', 'Hamsters are prey animals. Prey are food for predators.'];
    const dy = i => 100 + i * 66;
    const docs = short.map((d, i) => s.cell(hidden({ x: 24, y: dy(i), w: 330, h: 54, radius: 6, stroke: COL.ext, fill: COL.ext, fillOpacity: 0.05, text: '', lineWidth: 1.2 })));
    const docT = short.map((d, i) => block(s, { x: 34, y: dy(i) + 6, w: 312, size: 13, color: COL.ext, text: d }));
    const idxLab = label(s, 24, 84, 'index: five texts', { size: 13, color: COL.ext });
    const full = tfidf(OLYMPIC_DOCS).search(q), part = tfidf(OLYMPIC_DOCS.slice(2)).search(q);
    const scoreOf = (res, i) => res.find(r => r.i === i).score;
    const sb = OLYMPIC_DOCS.map((d, i) => s.cell(hidden({ x: 364, y: dy(i) + 16, w: 0, h: 22, fill: COL.ext, fillOpacity: 0.5, stroke: COL.ext, lineWidth: 1 })));
    const sv = OLYMPIC_DOCS.map((d, i) => s.text(hidden({ x: 364, y: dy(i) + 27, text: scoreOf(full, i).toFixed(3), size: 14, font: 'sans', color: COL.ext })));
    const sLab = label(s, 364, 84, 'cosine score', { size: 13, color: COL.ext });
    const U = 150;
    const top2 = full.slice(0, 2).map(r => r.i);
    const PX = 560, PW = 380;
    const pf = frame(s, { x: PX, y: 100, w: PW, h: 246, color: C.BLUE_D, label: 'prompt', fo: 0.03 });
    const p1 = block(s, { x: PX + 10, y: 108, w: PW - 20, size: 13, color: COL.x, text: 'Your task is to answer the following question. … Please base your answer on these texts.' });
    const pFaith = block(s, { x: PX + 10, y: 108 + p1.h, w: PW - 20, size: 13, color: C.WHITE, text: 'If the information provided is insufficient for an accurate response, you may simply output “No answer!”.' });
    const p2 = block(s, { x: PX + 10, y: 204, w: PW - 20, size: 13, color: COL.x, text: 'Question: ' + q });
    const rt = top2.map((i, k) => block(s, { x: PX + 10, y: 232 + k * 52, w: PW - 20, size: 13, color: COL.ext, text: `Relevant Text ${k + 1}: ` + short[i] }));
    const rtParis = block(s, { x: PX + 10, y: 232, w: PW - 20, size: 13, color: COL.ext, text: 'Relevant Text 1: ' + short[2] });
    const fly = top2.map((i, k) => arrow(s, 364 + U * scoreOf(full, i) + 58, dy(i) + 27, PX - 4, 244 + k * 52, COL.ext, { width: 1.5 }));
    const flyP = arrow(s, 364 + U * scoreOf(part, 0) + 58, dy(2) + 27, PX - 4, 244, COL.ext, { width: 1.5 });
    const M = boxText(s, { x: PX + 120, y: 368, w: 140, h: 40, text: 'LLM', stroke: COL.M, textSize: 16 });
    const aM = arrow(s, PX + 190, 348, PX + 190, 366, C.GREY_B), aOut = arrow(s, PX + 190, 410, PX + 190, 432, COL.y);
    const ans = block(s, { x: PX, y: 438, w: PW, size: 16, bold: true, color: COL.y, text: 'The 2028 Olympics will be held in Los Angeles.' });
    const ansBad = block(s, { x: PX, y: 438, w: PW, size: 16, bold: true, color: COL.bad, text: 'Paris.' });
    const ansBadLab = label(s, PX, 476, 'a likely reply without the faithfulness line', { size: 13, color: C.GREY_C });
    const ansNo = block(s, { x: PX, y: 438, w: PW, size: 16, bold: true, color: COL.y, text: '“No answer!”' });
    const noteRemoved = label(s, 24, 452, 'the two 2028 texts removed from the index', { size: 13, color: COL.bad });
    const ex = [docs[0], docs[1], docT[0], docT[1], sb[0], sb[1], sv[0], sv[1]];

    s.step('Retrieval-augmented generation in three steps: keep a collection of texts, retrieve the ones relevant to the question, and put them in the prompt. The question is the book’s, and the five texts form a toy index.', { hl: [] }, t => {
      t.fadeIn([qb, idxLab, docs, docT], { lag: 0.04 });
    });
    s.step(`Score every text against the question. This toy retriever uses TF-IDF vectors and cosine similarity, the code below; real systems embed texts with a neural encoder and search a vector database. The two texts about 2028 score ${scoreOf(full, 1).toFixed(3)} and ${scoreOf(full, 0).toFixed(3)}.`, { hl: ['1'], tok: ['hits', 'index', 'q'], watch: { k: 2 } }, t => {
      t.fadeIn([sLab, sb, sv], { dur: 0.3 });
      OLYMPIC_DOCS.forEach((d, i) => t.to(sb[i], { w: U * scoreOf(full, i) }, { dur: 0.7 }));
      OLYMPIC_DOCS.forEach((d, i) => t.to(sv[i], { x: 364 + U * scoreOf(full, i) + 8 }, { dur: 0.7 }));
      t.then(0.2).indicate([docs[0], docs[1]], { color: C.YELLOW });
    });
    s.step('The top two texts are pasted into the book’s RAG prompt under the question.', { hl: ['2'], tok: ['prompt', 'hits', 'q'] }, t => {
      t.fadeIn([pf.all, p1, p2], { lag: 0.1 }).then().draw(fly, { dur: 0.5, lag: 0.15 }).then().fadeIn(rt, { lag: 0.15 });
    });
    s.step('The model reads the texts and answers from them: <span class="c-n">Los Angeles</span>. Nothing about the model changed; the knowledge arrived in the prompt.', { hl: ['3'], tok: ['y', 'M', 'prompt'] }, t => {
      t.fadeIn(M).draw(aM, { dur: 0.3 }).then().indicate(M, { color: COL.M }).draw(aOut, { dur: 0.3 }).then().fadeIn(ans);
    });
    s.step(`Now remove the two 2028 texts. The best match left is about Paris 2024, and its score, ${scoreOf(part, 0).toFixed(3)}, is higher than the right texts scored before: in the smaller collection the words it shares with the question, “Olympics” and “the”, are rarer and weigh more. A score threshold would let it through.`, { hl: ['1'], tok: ['hits', 'index'] }, t => {
      t.fadeOut([ans, rt, fly, ex, aOut], { dur: 0.4 }).then().set(idxLab, { text: 'index: three texts left' }).fadeIn(noteRemoved);
      [2, 3, 4].forEach((i, k) => { t.to(sb[i], { w: U * part[part.findIndex(r => r.i === k)].score }, { dur: 0.7 }).to(sv[i], { x: 364 + U * part[part.findIndex(r => r.i === k)].score + 8 }, { dur: 0.7 }).set(sv[i], { text: part[part.findIndex(r => r.i === k)].score.toFixed(3) }); });
      t.then(0.2).set(flyP, { opacity: 1 }).draw(flyP, { dur: 0.5 }).then().fadeIn(rtParis);
    });
    s.step('With the first prompt the model is told to base its answer on these texts, and a text about the Paris Games invites a wrong answer. The book’s second prompt adds one instruction: be faithful, and output “No answer!” when the texts are insufficient. The model refuses.', { hl: ['2', '3'], tok: ['prompt', 'y'] }, t => {
      t.fadeIn([ansBad, ansBadLab]).then(0.6).fadeOut([ansBad, ansBadLab], { dur: 0.3 }).then().fadeIn(pFaith).indicate(pFaith, { color: C.YELLOW }).then(0.2).fadeIn(aOut, { dur: 0.01 }).draw(aOut, { dur: 0.3 }).then().fadeIn(ansNo);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: tool calls written into the text
  function sceneTool() {
    const VAR = { prompt: COL.x, text: COL.y, call: COL.cur, r: COL.ext, M: COL.M, TOOLS: COL.ext };
    const s = new Scene('#s-tool', { poster: 3, code: { title: 'Executing tool markers in the output', lang: 'py', vars: VAR, lines: [
      ['1', 'text = ""'],
      ['2', 'loop:'],
      ['3', '    text += M(prompt + text, stop="}")'],
      ['4', '    call = MARKER.search(text)'],
      ['5', '    if call is None: break'],
      ['6', '    r = TOOLS[call.tool](call.arg)'],
      ['7', '    text = text.replace(call, r)'],
    ] } });
    const X = 36, W = 880;
    const prob = block(s, { x: X, y: 34, w: W, size: 16, color: COL.x, text: 'Problem: A swimming pool needs to be filled with water. The pool measures 10 meters in length, 4 meters in width, and 2 meters in depth. Calculate the volume of the pool in cubic meters and then determine how many liters of water are needed to fill it (considering 1 cubic meter equals 1000 liters).' });
    const probLab = label(s, X, 18, 'prompt', { size: 13, color: COL.x });
    const y0 = 34 + prob.h + 30;
    const solLab = label(s, X, y0 - 14, 'Solution: generated text', { size: 13, color: COL.y });
    const p1 = 'To solve this problem, the LLM needs to first calculate the volume of the pool by using the formula for the volume of a rectangular prism: Length × Width × Depth. Therefore, the volume is 10 m × 4 m × 2 m = ';
    const m1 = '{tool: calculator, expression: 10 * 4 * 2}';
    const p2 = ' m³. Next, to find out how many liters of water are needed, the LLM multiplies the volume in cubic meters by 1000 (since 1 cubic meter equals 1000 liters). Thus, 80 × 1000 = ';
    const m2 = '{tool: calculator, expression: 80*1000}';
    const p3 = ' liters.';
    const S = 18;
    const v1 = block(s, { x: X, y: y0, w: W, size: S, color: COL.y, u: 0, text: p1 + m1 });
    const v2 = block(s, { x: X, y: y0, w: W, size: S, color: COL.y, text: p1 + '80' + p2 + m2 });
    const v3 = block(s, { x: X, y: y0, w: W, size: S, color: COL.y, text: p1 + '80' + p2 + '80000' + p3 });
    v2.p0.u = v2.cur.u = (p1.length + 2) / (p1 + '80' + p2 + m2).length;
    const r1 = v1.locate(m1), r2 = v2.locate(m2), r80 = v2.locate('80 m³'), r8k = v3.locate('80000');
    const hm1 = mark(s, r1, C.YELLOW), hm2 = mark(s, r2, C.YELLOW);
    const h80 = mark(s, { x: r80.x, y: r80.y, w: measure('80', S), h: r80.h }, COL.ext), h8k = mark(s, r8k, COL.ext);
    const exF = frame(s, { x: 560, y: 410, w: 360, h: 100, color: COL.ext, label: 'calculator, run outside the model' });
    const ex1 = block(s, { x: 576, y: 432, w: 330, size: 17, font: 'mono', color: COL.ext, text: '10 * 4 * 2  →  80' });
    const ex2 = block(s, { x: 576, y: 432, w: 330, size: 17, font: 'mono', color: COL.ext, text: '80*1000  →  80000' });
    const exNote = label(s, 576, 486, 'parsed as arithmetic, never eval()-ed', { size: 13, color: C.GREY_C });
    const pause = label(s, X, 440, '', { size: 15, color: C.YELLOW });

    s.step('Tool use in the book’s form: the model writes a marker such as {tool: calculator, expression: …} into its own output, and the program that runs the model executes it. The task is the book’s swimming pool.', { hl: ['1'], tok: ['text', 'prompt'] }, t => {
      t.fadeIn([probLab, prob, solLab, v1, exF.all]);
    });
    s.step('Generation runs with “}” as a stop string. The model writes its reasoning, reaches the volume, and writes a calculator marker instead of doing the multiplication itself. Generation stops at the closing brace.', { hl: ['3'], tok: ['text', 'M', 'prompt'] }, t => {
      t.to(v1, { u: 1 }, { dur: 3.0, ease: 'linear' }).then(0.1).fadeIn(hm1).set(pause, { text: 'stopped at “}”' }).fadeIn(pause);
    });
    s.step('The program finds the marker, parses its arguments and calls the calculator: 10 * 4 * 2 = 80.', { hl: ['4', '5', '6'], tok: ['call', 'r', 'TOOLS'], watch: { call: 'calculator(10 * 4 * 2)', r: '80' }, trace: `${s.v('r', 'r')} = ${s.v('TOOLS', 'calculator')}(${s.v('call', '"10 * 4 * 2"')}) = ${s.v('r', '80')}` }, t => {
      t.fadeOut(pause, { dur: 0.2 }).fadeIn([ex1, exNote]).indicate(exF.box, { color: COL.ext });
    });
    s.step('The result replaces the marker in the text, and generation resumes with “80” in its context. Later tokens use 80, never the marker.', { hl: ['7', '3'], tok: ['text', 'r', 'call'], watch: { r: '80' }, trace: '' }, t => {
      t.fadeOut([hm1, v1], { dur: 0.3 }).fadeIn(v2, { dur: 0.3 }).then().fadeIn(h80).then(0.1).to(v2, { u: 1 }, { dur: 2.6, ease: 'linear' }).then().fadeIn(hm2);
    });
    s.step('The second marker goes through the same loop: 80*1000 = 80000. After it the model writes “ liters.” and stops without a marker, which ends the loop.', { hl: ['4', '5', '6', '7'], tok: ['call', 'r', 'text'], watch: { call: 'calculator(80*1000)', r: '80000' } }, t => {
      t.fadeOut([ex1], { dur: 0.2 }).fadeIn(ex2).then(0.3).fadeOut([hm2, v2, h80], { dur: 0.3 }).fadeIn(v3, { dur: 0.3 }).then().fadeIn(h8k);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch03b]', fn.name, e); } };
  const all = () => [sceneCot, sceneL2m, sceneDynamic, sceneRefine, sceneDtg, sceneEnsemble, sceneTokens, sceneRag, sceneTool].forEach(run);
  // Wrapping and highlight boxes measure text, so the fonts the scenes draw with must be loaded first;
  // otherwise the layout is measured in a fallback font and drawn in Inter. A font that fails to load
  // leaves both on the fallback, which is consistent too.
  const faces = ['16px Inter', '600 16px Inter', '16px "JetBrains Mono"'];
  if (document.fonts && document.fonts.load) Promise.all(faces.map(f => document.fonts.load(f).catch(() => null))).then(all, all);
  else all();
})();
