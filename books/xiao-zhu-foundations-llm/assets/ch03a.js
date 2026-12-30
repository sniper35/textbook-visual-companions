/* Xiao & Zhu, Foundations of LLMs, Section 3.1 (General Prompt Design) — scenes.
 * Interactive and measured figures are in ch03a-widgets.js. Measured numbers: window.CH03A (assets/ch03a-data.js).
 * New primitive (the engine has no wrapped text): flow(), a box of word-wrapped, coloured text segments.
 */
(function () {
  'use strict';
  const { Scene, C, FONT, drawRich } = Companion;
  const D = window.CH03A || {}, G = D.gpu || {}, NUM = D.numbers || {};
  const BASE = 'Qwen/Qwen3-1.7B-Base', POST = 'Qwen/Qwen3-1.7B';
  const hidden = p => Object.assign({ opacity: 0 }, p);

  // Colour key: input x, c, z blue; output y green; the model teal; external text orange;
  // removed or wrong red; the slot or position being worked on yellow.
  const K = { x: C.BLUE, y: C.GREEN, th: C.TEAL, ext: C.ORANGE, bad: C.RED, now: C.YELLOW_D, dim: C.GREY_C, demoY: '#9fd889' };

  // ---- flow: word-wrapped coloured text in an optional box -----------------------------------------
  // segs: [{t, c, b (bold), u (underline colour), box (outline colour)}]; '\n' in t breaks the line.
  function layout(ctx, segs, w, size, font) {
    const fam = font === 'mono' ? FONT.mono : font === 'serif' ? FONT.serif : FONT.sans;
    const words = [];
    segs.forEach(sg => String(sg.t).split(/(\n| )/).forEach(p => { if (p !== '' && p !== ' ') words.push({ p, sg }); else if (p === ' ') words.push({ p: ' ', sg }); }));
    const lines = [[]]; let x = 0;
    for (const wd of words) {
      if (wd.p === '\n') { lines.push([]); x = 0; continue; }
      ctx.font = `${wd.sg.b ? '600 ' : ''}${size}px ${fam}`;
      const ww = ctx.measureText(wd.p).width;
      if (wd.p === ' ') { if (x > 0) { lines[lines.length - 1].push({ p: ' ', sg: wd.sg, w: ww, x }); x += ww; } continue; }
      if (x + ww > w && x > 0) { const L = lines[lines.length - 1]; while (L.length && L[L.length - 1].p === ' ') L.pop(); lines.push([]); x = 0; }
      lines[lines.length - 1].push({ p: wd.p, sg: wd.sg, w: ww, x, font: ctx.font }); x += ww;
    }
    return { lines, fam };
  }
  function flow(s, o) {
    const size = o.size || 15, lh = o.lh || Math.round(size * 1.45), pad = o.pad ?? 10, tagW = o.tag ? (o.tagW ?? 74) : 0;
    const ob = s.custom((ctx, p) => {
      const segs = typeof p.segs === 'function' ? p.segs() : (ob.segs || o.segs);
      const tw = p.w - 2 * pad - tagW, { lines, fam } = layout(ctx, segs, tw, size, o.font);
      const h = Math.max(o.minH || 0, lines.length * lh + 2 * pad - (lh - size) + 6);
      ob.h = h;
      if (p.box > 0) {
        ctx.save(); ctx.beginPath(); ctx.roundRect(p.x, p.y, p.w, h, 7);
        ctx.globalAlpha *= p.box; ctx.fillStyle = p.fill; ctx.globalAlpha *= p.fillA; ctx.fill(); ctx.globalAlpha /= p.fillA;
        ctx.strokeStyle = p.stroke; ctx.lineWidth = p.lw; if (o.dash) ctx.setLineDash(o.dash); ctx.stroke(); ctx.restore();
      }
      if (o.tag) drawRich(ctx, o.tag, p.x + pad, p.y + pad + size * 0.6, { size: 12, font: 'sans', color: p.tagColor });
      lines.forEach((L, i) => {
        const y = p.y + pad + size * 0.6 + i * lh + 2;
        for (const r of L) {
          const x = p.x + pad + tagW + r.x;
          if (r.sg.bg) { ctx.save(); ctx.globalAlpha *= 0.28; ctx.fillStyle = r.sg.bg; ctx.fillRect(x, y - size * 0.62, r.w, size * 1.24); ctx.restore(); }
          if (r.p === ' ') continue;
          ctx.font = r.font; ctx.fillStyle = r.sg.c || C.GREY_A; ctx.textBaseline = 'middle'; ctx.fillText(r.p, x, y);
          if (r.sg.u) { ctx.strokeStyle = r.sg.u; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x, y + size * 0.62); ctx.lineTo(x + r.w + (r.sg.uTail ? 4 : 0), y + size * 0.62); ctx.stroke(); }
          if (r.sg.box) { ctx.strokeStyle = r.sg.box; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.strokeRect(x - 1.5, y - size * 0.68, r.w + 3, size * 1.36); ctx.setLineDash([]); }
        }
      });
    }, { x: o.x, y: o.y, w: o.w, opacity: o.opacity ?? 0, box: o.box ?? 1, fill: o.fill || o.stroke || C.GREY_D, fillA: o.fillA ?? 0.1,
      stroke: o.stroke || C.GREY_D, lw: o.lw || 1.3, tagColor: o.tagColor || C.GREY_C });
    ob.segs = o.segs; ob.h = 0;
    return ob;
  }
  const seg = (t, c, more) => Object.assign({ t, c }, more || {});
  const blank = (c = K.y) => seg('______', c);
  const box = (s, o) => s.cell(hidden(Object.assign({ radius: 10, font: 'sans', lineWidth: 2 }, o)));
  const arrow = (s, x1, y1, x2, y2, color = C.GREY_B, w = 2.5) => s.arrow(hidden({ x1, y1, x2, y2, color, width: w }));
  const label = (s, x, y, text, o) => s.text(hidden(Object.assign({ x, y, text, size: 15, font: 'sans', color: C.GREY_B }, o)));
  const fmt = (v, d = 3) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  const vis = t => t.replace(/ /g, '␣').replace(/\n/g, '↵');

  // ------------------------------------------------------------------ scene 1: one model, the prompt is what changes
  function scenePrompt() {
    const s = new Scene('#s-prompt', { poster: 1 });
    const px = flow(s, { x: 30, y: 168, w: 440, size: 16, stroke: K.x, fill: K.x, segs: [
      seg('Translate the text from English to Chinese.\n', K.x), seg('Text: The early bird catches the worm.\n', K.x), seg('Translation: ', K.x), blank()] });
    const px2 = flow(s, { x: 30, y: 104, w: 440, size: 15, stroke: K.x, fill: K.x, segs: [
      seg('Here are some examples of text classification.\n', K.x),
      seg('Example 1: We had a delightful dinner together. → Label: ', K.x), seg('Positive\n', K.demoY),
      seg('Example 2: I’m frustrated with the delays. → Label: ', K.x), seg('Negative\n', K.demoY),
      seg('What is the label for “That comment was quite hurtful.”?\n', K.x), seg('Label: ', K.x), blank()] });
    const model = box(s, { x: 512, y: 150, w: 170, h: 130, stroke: K.th, fill: K.th, fillOpacity: 0.12, text: '' });
    const mT = label(s, 597, 190, 'LLM', { size: 26, color: K.th, align: 'center', font: 'serif' });
    const mP = label(s, 597, 238, 'Pr_{θ}(y | x)', { size: 20, color: K.th, align: 'center', font: 'serif' });
    const a1 = arrow(s, 474, 215, 506, 215, K.x), a2 = arrow(s, 688, 215, 742, 215, K.y);
    const xl = label(s, 250, 146, 'prompt  x', { size: 17, color: K.x, align: 'center', font: 'math' });
    const yl = label(s, 838, 172, 'output  y', { size: 17, color: K.y, align: 'center', font: 'math' });
    const y1 = label(s, 838, 215, '早起的鸟儿有虫吃', { size: 21, color: K.y, align: 'center', font: 'serif' });
    const y2 = label(s, 838, 215, 'Negative', { size: 21, color: K.y, align: 'center', font: 'serif' });
    const lock = label(s, 597, 300, 'θ fixed', { size: 15, color: K.th, align: 'center' });
    // the contrast: fine-tuning moves θ, prompting moves x
    const ftBox = box(s, { x: 30, y: 396, w: 440, h: 96, stroke: C.GREY_D, text: '' });
    const ftT = flow(s, { x: 40, y: 406, w: 420, size: 15, box: 0, segs: [seg('Fine-tuning ', C.WHITE, { b: true }), seg('changes θ: labelled examples, a loss ', C.GREY_A), seg('𝓛', K.bad), seg(', gradient steps. A new copy of the model per task.', C.GREY_A)] });
    const icBox = box(s, { x: 496, y: 396, w: 434, h: 96, stroke: C.GREY_D, text: '' });
    const icT = flow(s, { x: 506, y: 406, w: 414, size: 15, box: 0, segs: [seg('In-context learning ', C.WHITE, { b: true }), seg('changes x: the examples go into the prompt. θ is untouched, and one model serves every task.', C.GREY_A)] });
    const grad = [0, 1, 2].map(i => arrow(s, 548 + i * 50, 120, 560 + i * 50, 146, K.bad, 2.5));

    s.step('A prompt is the text the model reads, written <span class="c-x"><b>x</b></span>. The model generates a text <span class="c-y"><b>y</b></span> by making Pr<sub><i>θ</i></sub>(<b>y</b> | <b>x</b>) large. Here the prompt asks for a translation and leaves a blank where the answer goes.', t => {
      t.fadeIn([px, xl, model, mT, mP, a1, a2, yl]);
    });
    s.step('The model fills the blank with a translation. Nothing about translation was set up for this task: the instruction in <b>x</b> is the whole specification.', t => {
      t.fadeIn(y1).indicate(y1, { color: K.y });
    });
    s.step('Change only the prompt. Two worked examples now sit inside <b>x</b>, each with its answer, followed by a new case. The model continues the pattern. This is <b>in-context learning</b>: the examples teach the task, and the weights <i>θ</i> do not change.', t => {
      t.fadeOut([px, y1], { dur: 0.3 }).to(xl, { y: 82 }, { dur: 0.3 }).then().fadeIn([px2, lock]).then(0.3).fadeIn(y2).indicate(y2, { color: K.y });
    });
    s.step('The contrast with fine-tuning. Fine-tuning adapts the model by <span class="c-bad">gradient steps on a loss</span>, which changes <i>θ</i>. Prompting adapts it by changing <b>x</b>. Prompt engineering is the search over <b>x</b>; the rest of this section is about how to write it.', t => {
      t.fadeIn([ftBox, ftT, icBox, icT]).then(0.2).fadeIn(grad, { lag: 0.1 }).then(0.3).fadeOut(grad, { dur: 0.4 }).indicate(lock, { color: K.th });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: a template is a function
  function sceneTemplate() {
    const VAR = { premise: K.now, x: K.x, y: K.y, spec: K.x };
    const s = new Scene('#s-template', { poster: 5, code: { title: 'code/ch03a_examples.py, simplified', lang: 'py', vars: VAR, lines: [
      ['1', 't = Template("If {premise}, what are your'], ['', '      suggestions for a fun weekend.")'],
      ['2', 'x = t(premise="the weather is nice this weekend")'],
      ['3', 'y = llm(x)'],
      ['4', 't2 = Template("Q: {question}\\nA:")'],
      ['5', 'spec = {"Task": "Translation", ...}'],
      ['6', 'x = json.dumps(spec)'],
    ] } });
    const tpl = flow(s, { x: 40, y: 60, w: 600, size: 18, stroke: C.GREY_B, fill: C.GREY_D, segs: [
      seg('If '), seg('{*premise*}', K.now, { box: K.now }), seg(', what are your suggestions for a fun weekend.\n'), blank(C.GREY_C)] });
    const filled = flow(s, { x: 40, y: 60, w: 600, size: 18, stroke: K.x, fill: K.x, segs: [
      seg('If ', K.x), seg('the weather is nice this weekend', K.x, { bg: K.now }), seg(', what are your suggestions for a fun weekend.\n', K.x), blank()] });
    const tl = label(s, 40, 40, 'template', { size: 14, color: C.GREY_C });
    const xl = label(s, 40, 40, 'prompt x = template(premise)', { size: 14, color: K.x });
    const val = s.cell(hidden({ x: 40, y: 180, w: 330, h: 40, radius: 6, stroke: K.now, text: 'the weather is nice this weekend', font: 'sans', textSize: 16, textColor: K.x }));
    const valL = label(s, 384, 200, '← premise, from the user', { size: 14, color: K.now });
    const model = box(s, { x: 690, y: 64, w: 110, h: 64, stroke: K.th, fill: K.th, fillOpacity: 0.12, text: 'LLM', textColor: K.th, textSize: 20 });
    const ar = arrow(s, 644, 96, 684, 96, K.x);
    const yout = flow(s, { x: 690, y: 150, w: 250, size: 15, stroke: K.y, fill: K.y, segs: [seg('1. Go for a hike in a nearby park …', K.y)] });
    const ar2 = arrow(s, 745, 132, 745, 148, K.y);
    // other shapes of template
    const qa = flow(s, { x: 40, y: 226, w: 280, size: 16, stroke: C.GREY_B, fill: C.GREY_D, tag: 'name:content', tagW: 0, segs: [
      seg('\nQ: '), seg('{*question*}', K.now, { box: K.now }), seg('\nA: '), blank(C.GREY_C)] });
    const dlg = flow(s, { x: 340, y: 226, w: 300, size: 16, stroke: C.GREY_B, fill: C.GREY_D, tag: 'a conversation', tagW: 0, segs: [
      seg('\nJohn: '), seg('{*utterance1*}', K.now, { box: K.now }), seg('\nDavid: '), seg('{*utterance2*}', K.now, { box: K.now }), seg('\nJohn: '), seg('{*utterance3*}', K.now, { box: K.now }), seg('\nDavid: '), blank(C.GREY_C)] });
    const spec = flow(s, { x: 40, y: 392, w: 300, size: 15, stroke: C.GREY_B, fill: C.GREY_D, tag: 'attributes', tagW: 0, segs: [
      seg('\nTask: Translation\nSource language: English\nTarget language: Chinese\nStyle: Formal text')] });
    const json = flow(s, { x: 380, y: 392, w: 420, size: 14, font: 'mono', stroke: K.x, fill: K.x, tag: 'the same as JSON', tagW: 0, segs: [
      seg('\n{"Task": "Translation",\n "Source language": "English",\n "Target language": "Chinese",\n "Style": "Formal text"}', K.x)] });
    const ar3 = arrow(s, 346, 450, 374, 450, K.x);

    s.step('A <b>template</b> is prompt text with a hole in it. The book writes the hole <span class="c-a">{*premise*}</span>; the underline at the end marks where the model’s answer will go.', { hl: ['1'], tok: ['premise'] }, t => {
      t.fadeIn([tpl, tl]);
    });
    s.step('A user supplies the missing piece: the weather is nice this weekend.', { hl: ['2'], tok: ['premise'], watch: { premise: 'the weather is nice…' } }, t => {
      t.fadeIn([val, valL]);
    });
    s.step('Filling the slot turns the template into a prompt <span class="c-x"><b>x</b></span>. In code a template is a function of its slots, and calling it is string formatting.', { hl: ['2'], tok: ['premise', 'x'] }, t => {
      t.to(val, { y: 52, x: 70, w: 320 }, { dur: 0.8 }).then().fadeOut([val, valL, tpl, tl], { dur: 0.3 }).fadeIn([filled, xl], { dur: 0.4 });
    });
    s.step('The prompt goes to the model and the answer <span class="c-y"><b>y</b></span> is written where the blank was. (The answer shown is a placeholder, not a measured one.)', { hl: ['3'], tok: ['x', 'y'], watch: { x: 'If the weather is nice…', y: '1. Go for a hike…' } }, t => {
      t.fadeIn([ar, model]).then(0.2).fadeIn([ar2, yout]);
    });
    s.step('Many templates use a <b>name:content</b> layout: “Q:” and “A:” for question answering, or speaker names for a dialogue the model is asked to continue. The last name with nothing after it tells the model whose turn it is.', { hl: ['4'], tok: [] }, t => {
      t.fadeIn([qa, dlg], { lag: 0.2 });
    });
    s.step('A task can also be specified as attributes: task, source and target language, style. Practical systems store such a specification as key–value pairs, typically JSON, and turn it into prompt text when it is needed.', { hl: ['5', '6'], tok: ['spec', 'x'] }, t => {
      t.fadeIn(spec).then(0.2).fadeIn([ar3, json]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: zero-, one-, few-shot
  function sceneShots() {
    const s = new Scene('#s-shots', { poster: 2 });
    const tokN = G.p100_tokens || {};
    const TASK = [seg('You will be provided with a sentence in English.\nThe task is to output the correct sentence.\n', K.x)];
    const mk = (tag, segs, y, stroke) => flow(s, { x: 40, y, w: 640, size: 14, lh: 20, tag, tagW: 70, stroke: stroke || K.x, fill: stroke || K.x, fillA: 0.07, segs });
    const sys = mk('SYSTEM', [seg('You are a helpful assistant, and are great at grammar correction.', K.x)], 52);
    const d1 = mk('DEMO1', TASK.concat([seg('Input: There is many reasons to celebrate.\n', K.x), seg('Output: ', K.x), seg('There are many reasons to celebrate.', K.demoY)]), 106);
    const d2 = mk('DEMO2', TASK.concat([seg('Input: Me and my friend goes to the gym every day.\n', K.x), seg('Output: ', K.x), seg('My friend and I go to the gym every day.', K.demoY)]), 216);
    const us = mk('USER', TASK.concat([seg('Input: She don’t like going to the park.\n', K.x), seg('Output: ', K.x), blank()]), 106, K.x);
    const cnt = k => label(s, 770, 0, '', { size: 15, font: 'mono', color: C.GREY_B, align: 'left' });
    const cS = cnt(), c1 = cnt(), c2 = cnt(), cU = cnt();
    const head = label(s, 770, 36, 'tokens (Qwen3)', { size: 14, color: C.GREY_C });
    const total = label(s, 770, 470, '', { size: 17, font: 'sans', color: C.WHITE });
    const theta = label(s, 40, 500, '', { size: 16, color: K.th });
    const at = (o, y) => [o, { y }];
    const n = k => tokN[k] ?? '?';
    const sum = ks => ks.reduce((a, k) => a + (tokN[k] || 0), 0);
    const yS = 52, yD1 = 106, yD2 = 216, yU0 = 106, yU1 = 216, yU2 = 326;
    const repBars = [yD1, yD2, yU2].map(y => s.line(hidden({ x1: 30, x2: 30, y1: y + 8, y2: y + 50, color: K.now, width: 3.5 })));
    const repNote = label(s, 770, 412, '', { size: 13, color: K.now });
    const repSub = label(s, 770, 430, '', { size: 13, color: K.now, font: 'mono' });
    const cy = (y, h) => y + h / 2;

    s.step(`<b>Zero-shot.</b> A system message sets the role, and the user’s request carries the task and the input. No example of a correction is shown. The prompt is ${sum(['system', 'user'])} tokens.`, t => {
      t.set(us, { y: yU0 }).fadeIn([sys, us, head]);
      t.set(cS, { y: yS + 18, text: `${n('system')}` }).set(cU, { y: yU0 + 40, text: `${n('user')}` }).fadeIn([cS, cU]);
      t.set(total, { text: `total ${sum(['system', 'user'])}` }).fadeIn(total);
      t.set(theta, { text: 'θ: the same weights in every step of this scene' }).fadeIn(theta);
    });
    s.step(`<b>One-shot.</b> Insert one demonstration: the same task, a wrong sentence, and its <span class="c-y">correction</span>. The model can now see what “correct” means here. ${n('demo1')} more tokens.`, t => {
      t.to(us, { y: yU1 }, { dur: 0.6 }).to(cU, { y: yU1 + 40 }, { dur: 0.6 }).then().fadeIn(d1).set(c1, { y: yD1 + 40, text: `${n('demo1')}` }).fadeIn(c1);
      t.set(total, { text: `total ${sum(['system', 'demo1', 'user'])}` });
    });
    s.step(`<b>Few-shot.</b> A second demonstration with a different kind of error. Each demonstration is an input–output pair, and the model is expected to continue the pattern on the user’s sentence. ${sum(['system', 'demo1', 'demo2', 'user'])} tokens in all.`, t => {
      t.to(us, { y: yU2 }, { dur: 0.6 }).to(cU, { y: yU2 + 40 }, { dur: 0.6 }).then().fadeIn(d2).set(c2, { y: yD2 + 40, text: `${n('demo2')}` }).fadeIn(c2);
      t.set(total, { text: `total ${sum(['system', 'demo1', 'demo2', 'user'])}` });
    });
    s.step(`Every shot is paid for in tokens on every call, and the weights never move: the “learning” lasts exactly as long as the prompt. Repeating the task line in each demonstration, as the book does, costs ${NUM.task_line_tokens ?? '?'} tokens a time; a shared instruction stated once is the cheaper layout.`, t => {
      const tl = NUM.task_line_tokens ?? 19;
      t.to([c1, c2], { color: K.now }, { dur: 0.35 }).fadeIn(repBars, { lag: 0.08 });
      t.set(repNote, { text: 'repeated task line (×3):' }).set(repSub, { text: `${tl} × 3 = ${tl * 3} tokens` }).fadeIn([repNote, repSub]);
      t.indicate(theta, { color: K.th });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: a pattern with numbers
  function scenePattern() {
    const s = new Scene('#s-pattern');
    const P = NUM.pattern || { rows: [], query: {} };
    const M = (G.models && G.models[BASE]) || {}, MP = (G.models && G.models[POST]) || {};
    const X0 = 70, cols = [X0, 190, 236, 540, 712, 812], y0 = 110, dy = 58;
    const hdr = ['a  b', '', 'demonstration as printed', 'exact value', 'rounded', ''];
    const H = hdr.map((h, i) => label(s, cols[i], 70, h, { size: 14, color: C.GREY_C }));
    const rows = P.rows.map((r, i) => {
      const y = y0 + i * dy, a = r.a < 0 ? '−' + Math.abs(r.a) : r.a;
      return {
        ab: label(s, cols[0], y, `${a}  ${r.b}`, { size: 19, color: K.x, font: 'serif' }),
        arr: label(s, cols[1], y, '→', { size: 19, color: C.GREY_B }),
        rhs: label(s, cols[2], y, `(${a}+${r.b})/(${a}×${r.b}) = ${r.printed}`, { size: 19, color: K.demoY, font: 'serif' }),
        ex: label(s, cols[3], y, `${r.num}/${r.den}`.replace(/-/g, '−') + ` = ${r.exact.toFixed(4)}`, { size: 16, color: C.GREY_B }),
        rd: label(s, cols[4] + 20, y, r.rounded, { size: 18, color: r.ok ? K.y : K.bad, font: 'serif' }),
        ok: label(s, cols[5], y, r.ok ? '✓ matches' : '✗ truncated', { size: 15, color: r.ok ? K.y : K.bad }),
      };
    });
    const qy = y0 + P.rows.length * dy + 10;
    const qab = label(s, cols[0], qy, '19  73', { size: 19, color: K.x, font: 'serif' });
    const qarr = label(s, cols[1], qy, '→', { size: 19, color: C.GREY_B });
    const qb = label(s, cols[2], qy, '______', { size: 19, color: K.y, font: 'serif' });
    const qtag = label(s, X0 - 12, qy, 'USER', { size: 12, color: C.GREY_C, align: 'right' });
    const dtag = label(s, X0 - 12, y0, 'DEMO', { size: 12, color: C.GREY_C, align: 'right' });
    const mb = (M.book_math || '').trim(), mp = (MP.book_math || '').trim();
    const qm = label(s, cols[2], qy, mb, { size: 19, color: K.y, font: 'serif' });
    const qx = label(s, cols[3], qy, `92/1387 = ${(P.query.exact || 0).toFixed(4)}`, { size: 16, color: C.GREY_B });
    const verdict = label(s, 480, 470, '', { size: 16, color: C.GREY_A, align: 'center' });
    const words = label(s, 480, 510, '', { size: 15, color: C.GREY_B, align: 'center' });
    const mbVal = (mb.match(/=\s*(-?[\d.]+)/) || [])[1];

    s.step('The book’s few-shot prompt for a small calculation: each <span class="c-x">pair of numbers</span> is followed by their sum divided by their product. Nothing says so in words; the four <span class="c-y">demonstrations</span> are the whole specification.', t => {
      t.fadeIn([H[0], H[2], dtag]).fadeIn(rows.flatMap(r => [r.ab, r.arr, r.rhs]), { lag: 0.04 });
    });
    s.step('Check the demonstrations. Three of the printed values are their exact values rounded. For −9 and 4 the value is 5/36 = 0.1389, which rounds to 0.139; the book prints 0.138, the digits cut off rather than rounded. A model learns from whatever the demonstrations contain, slips included.', t => {
      t.fadeIn([H[3], H[4]]);
      rows.forEach(r => { t.fadeIn([r.ex, r.rd], { dur: 0.3 }).then(0.15).fadeIn(r.ok, { dur: 0.3 }).mark(0.15); });
    });
    s.step(`The user’s case is 19 and 73. The intended answer is (19+73)/(19×73) = 92/1387 = ${(P.query.exact || 0).toFixed(4)}.`, t => {
      t.fadeIn([qtag, qab, qarr, qb]).then(0.2).fadeIn(qx);
    });
    s.step(`Measured: Qwen3-1.7B-Base continues the prompt with “${mb}”. It reproduced the form of the pattern exactly and got the arithmetic ${mbVal && Math.abs(+mbVal - P.query.exact) < 0.0006 ? 'right' : 'wrong'}. The post-trained Qwen3-1.7B writes “${mp}”${/= 0\.133$/.test(mp) ? ', which is the value of the last demonstration, copied' : ''}.`, t => {
      t.fadeOut(qb, { dur: 0.2 }).fadeIn(qm).indicate(qm, { color: K.now });
      t.set(verdict, { text: 'the pattern was learned from four examples; the calculation is a separate skill' }).fadeIn(verdict);
      t.set(words, { text: `the word-translation prompt of p. 101 (现在 → now, …, 女孩 →): base model writes “${(M.book_words || '').trim()}”` }).fadeIn(words);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: four strategies
  function sceneStrategies() {
    const s = new Scene('#s-strategies', { height: 460 });
    const W = 432, L = 30, R = 498, T1 = 36, T2 = 276;
    const card = (x, y, title, before, after, col) => {
      const tt = label(s, x, y, title, { size: 16, color: C.WHITE, font: 'sans' });
      const b = flow(s, { x, y: y + 16, w: W, size: 14, lh: 20, stroke: C.GREY_D, fill: C.GREY_D, segs: before });
      const a = flow(s, { x, y: y + 16, w: W, size: 14, lh: 20, stroke: col, fill: col, fillA: 0.08, segs: after });
      return { tt, b, a };
    };
    const g = C.GREY_B;
    const c1 = card(L, T1, '1 · Describe the task clearly', [seg('Tell me about climate change. ', g), blank(C.GREY_C)],
      [seg('Explain the causes and effects of climate change ', g), seg('to a 10-year-old child', K.x, { bg: K.x }), seg('. Talk about how it affects ', g), seg('the weather, sea levels, and temperatures', K.x, { bg: K.x }), seg('. Also, mention some things people are doing to help. ', g), seg('Try to explain in simple terms and do not exceed 500 words.', K.x, { bg: K.x }), seg(' ', g), blank()]);
    const c2 = card(R, T1, '2 · Guide the model to think', [seg('You are a mathematician. You will be provided with a math problem. Please solve the problem. ', g), blank(C.GREY_C)],
      [seg('You are a mathematician. ', g), seg('You will follow these detailed reasoning steps: Step 1: Problem Interpretation. Step 2: Strategy Formulation. Step 3: Detailed Calculation. Step 4: Solution Review.', K.th, { bg: K.th }), seg(' You will be provided with a math problem. Please solve the problem. {*problem*} ', g), blank()]);
    const c3 = card(L, T2, '3 · Provide reference information', [seg('Please answer the query. Query: {*query*} ', g), blank(C.GREY_C)],
      [seg('You are an expert that can generate answers to input queries. … Please generate an answer based on this context information. ', g), seg('Context information: {*IR-result*}', K.ext, { bg: K.ext }), seg(' Query: {*query*} ', g), blank()]);
    const c4 = card(R, T2, '4 · Pay attention to the format', [seg('Translate I have an orange into German, like I have an apple is Ich habe einen Apfel. ', g), blank(C.GREY_C)],
      [seg('[English] = [', K.x, { b: true }), seg('I have an apple.', g), seg(']\n[German] = [', K.x, { b: true }), seg('Ich habe einen Apfel.', g), seg(']\n[English] = [', K.x, { b: true }), seg('I have an orange.', g), seg(']\n[German] = ', K.x, { b: true }), blank()]);
    const cards = [c1, c2, c3, c4];
    s.step('The book’s four strategies for writing prompts, each shown as a weak prompt (grey) to be improved. The first card: “Tell me about climate change” leaves the model to guess what you want.', t => {
      t.fadeIn(cards.flatMap(c => [c.tt, c.b]), { lag: 0.08 });
    });
    s.step('<b>Describe the task clearly.</b> Say who the answer is for, what it must cover, and its limits. The <span class="c-x">added parts</span> are constraints the model could not have guessed.', t => {
      t.fadeOut(c1.b, { dur: 0.3 }).fadeIn(c1.a);
    });
    s.step('<b>Guide the model to think.</b> Ask for <span class="c-t">steps before the answer</span>. The book cites Kojima et al. (2022): adding “Let’s think step by step” alone improved results on several reasoning tasks. Section 3.2 develops this into chain of thought.', t => {
      t.fadeOut(c2.b, { dur: 0.3 }).fadeIn(c2.a);
    });
    s.step('<b>Provide reference information.</b> Put <span class="c-h">text retrieved for the query</span> into the prompt and ask for an answer based on it. This is retrieval-augmented generation (RAG): the answer can only be as good as what was retrieved.', t => {
      t.fadeOut(c3.b, { dur: 0.3 }).fadeIn(c3.a);
    });
    s.step('<b>Pay attention to the format.</b> Fields, quotes, XML tags or a code-like layout make clear where each part starts and ends. Small changes of format change the output; the measured figure below shows by how much.', t => {
      t.fadeOut(c4.b, { dur: 0.3 }).fadeIn(c4.a);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: two rounds of interaction
  function sceneRounds() {
    const s = new Scene('#s-rounds', { poster: 4 });
    const prob = 'Boris has 100 apples. Beck has 23 fewer apples than Boris. If Boris gives Beck 10 apples, how many fewer apples does Beck have than Boris now?';
    const t1 = flow(s, { x: 30, y: 46, w: 420, size: 14, lh: 19, stroke: K.x, fill: K.x, tag: 'ROUND 1', tagW: 0, segs: [
      seg('\nYou will be provided with a math problem. Please solve the problem.\n', K.x), seg(prob, K.x, { bg: K.now })] });
    const m1 = box(s, { x: 486, y: 84, w: 84, h: 50, stroke: K.th, fill: K.th, fillOpacity: 0.12, text: 'LLM', textColor: K.th, textSize: 17 });
    const y1 = flow(s, { x: 606, y: 46, w: 330, size: 14, lh: 19, stroke: K.y, fill: K.y, segs: [
      seg('Beck has 100 − 23 = 77, then 77 + 10 = 87. Boris has 100, so Beck has 100 − 87 = 13 fewer.', K.y)] });
    const a1 = arrow(s, 454, 109, 482, 109, K.x), a2 = arrow(s, 574, 109, 602, 109, K.y);
    const t2 = flow(s, { x: 30, y: 250, w: 420, size: 14, lh: 19, stroke: K.x, fill: K.x, tag: 'ROUND 2', tagW: 0, segs: [
      seg('\nYou will be provided with a math problem, along with a solution. Evaluate the correctness of this solution, and identify any errors if present. Then, work out your own solution.\nProblem: ', K.x), seg('{*problem*}', K.now, { box: K.now }), seg('\nSolution: ', K.x), seg('{*solution*}', K.now, { box: K.now })] });
    const m2 = box(s, { x: 486, y: 300, w: 84, h: 50, stroke: K.th, fill: K.th, fillOpacity: 0.12, text: 'LLM', textColor: K.th, textSize: 17 });
    const y2 = flow(s, { x: 606, y: 262, w: 330, size: 14, lh: 19, stroke: K.y, fill: K.y, segs: [
      seg('The solution forgets that Boris gave 10 apples away: he has 100 − 10 = 90. Beck has 87, so Beck has 90 − 87 = 3 fewer.', K.y)] });
    const a3 = arrow(s, 454, 325, 482, 325, K.x), a4 = arrow(s, 574, 325, 602, 325, K.y);
    const fly = arrow(s, 770, 146, 456, 356, K.y, 2);
    const note = label(s, 480, 510, 'both answers are written by hand to show the flow; they are not model output', { size: 14, color: C.GREY_C, align: 'center' });
    s.step('A second way to make a model “think”: more than one round. In round 1 the model is simply asked to solve the problem.', t => {
      t.fadeIn([t1, m1, a1, note]);
    });
    s.step('It answers <span class="c-y">13</span>. Suppose that is wrong: it subtracted from Boris’s original 100.', t => {
      t.fadeIn([a2, y1]);
    });
    s.step('Round 2 uses a second template with two slots: the problem, and a solution to check.', t => {
      t.fadeIn(t2);
    });
    s.step('The first round’s <span class="c-y">output</span> becomes the second round’s <span class="c-x">input</span>: it fills the {*solution*} slot.', t => {
      t.fadeIn(fly).then(0.3);
    });
    s.step('The model now evaluates a given solution rather than producing one, finds the slip, and reworks it: <span class="c-y">3</span>. The idea behind the prompt is that checking a given solution is often easier than producing one. Section 3.2 returns to it as self-refinement.', t => {
      t.fadeOut(fly, { dur: 0.3 }).fadeIn([m2, a3]).then(0.2).fadeIn([a4, y2]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: label = arg max over Y (3.1)
  function sceneLabel() {
    const VAR = { x: K.x, p: K.th, Y: K.y, label: K.y };
    const s = new Scene('#s-label', { code: { title: 'Equation (3.1), as code', lang: 'py', vars: VAR, lines: [
      ['1', 'x = prompt + "The polarity of the text is"'],
      ['2', 'p = softmax(model(x).logits[-1])   # Pr(· | x)'],
      ['3', 'Y = ["positive", "negative", "neutral"]'],
      ['4', 'score = {y: p[token(" " + y)] for y in Y}'],
      ['5', 'label = argmax(score)               # (3.1)'],
    ] } });
    const B = (G.book_sentence && G.book_sentence.models) || {};
    const mb = B[BASE] || { top: [], labels: {} }, mp = B[POST] || { top: [], labels: {} };
    const LAB = ['negative', 'neutral', 'positive'];
    const isLab = tk => LAB.includes(tk.trim());
    const n = 10, x0 = 210, y0 = 92, bh = 30, gap = 8, unit = 560;
    // rows: the top-n tokens of the base model; label words not in the top n are added at the end
    const rowsFor = m => {
      const top = m.top.slice(0, n).map(([tk, p]) => ({ tk, p }));
      LAB.forEach(l => { if (!top.some(r => r.tk.trim() === l)) top.push({ tk: ' ' + l, p: m.labels[l] || 0, extra: true }); });
      return top;
    };
    const R0 = rowsFor(mb);
    const bars = R0.map((r, i) => {
      const y = y0 + i * (bh + gap) + (r.extra ? 10 : 0);
      const ob = s.custom((ctx, q) => {
        const w = Math.max(1.5, q.v * unit * q.gain);
        ctx.globalAlpha *= 0.35 + 0.65 * q.hl; ctx.fillStyle = q.color; ctx.fillRect(x0, y, w, bh);
        ctx.globalAlpha /= 0.35 + 0.65 * q.hl;
        drawRich(ctx, q.name, x0 - 12, y + bh / 2, { size: 15, font: 'mono', color: q.tcol, align: 'right' });
        drawRich(ctx, q.v >= 0.0005 ? q.v.toFixed(3) : q.v.toExponential(1), x0 + w + 8, y + bh / 2, { size: 14, font: 'sans', color: q.tcol });
        if (q.strike > 0) { ctx.globalAlpha *= q.strike; ctx.strokeStyle = K.bad; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x0 - 120, y + bh / 2); ctx.lineTo(x0 + w + 60, y + bh / 2); ctx.stroke(); }
      }, { v: r.p, gain: 1, hl: 0.5, color: isLab(r.tk) ? K.th : K.th, tcol: C.GREY_A, name: vis(r.tk), strike: 0, opacity: 0 });
      ob.row = r; return ob;
    });
    const head = label(s, x0, 50, 'Pr(next token | x), Qwen3-1.7B-Base, the ten most likely tokens', { size: 15, color: K.th });
    const extraL = label(s, x0 - 200, y0 + n * (bh + gap) + 10 + bh / 2, '', { size: 13, color: C.GREY_C });
    const mass = label(s, 480, 520, '', { size: 16, color: C.GREY_A, align: 'center' });
    const labIdx = bars.map((b, i) => (isLab(b.row.tk) ? i : -1)).filter(i => i >= 0);
    const other = bars.filter((b, i) => !labIdx.includes(i));
    const sumY = LAB.reduce((a, l) => a + (mb.labels[l] || 0), 0);
    const best = LAB.reduce((a, l) => ((mb.labels[l] || 0) > (mb.labels[a] || 0) ? l : a), LAB[0]);
    const pct = v => (100 * v).toFixed(1) + '%';
    const topTok = mb.top[0] ? vis(mb.top[0][0]) : '';
    const second = mb.top.find(([tk]) => !isLab(tk));

    s.step(`The book’s example ends in a cloze: “… The polarity of the text is”. Measured: the model’s distribution over its whole vocabulary for the next token. The top token is <span class="c-t">${topTok}</span>, and the second is “${second ? vis(second[0]) : ''}” (${second ? pct(second[1]) : ''}), a model starting to write markdown bold.`, { hl: ['1', '2'], tok: ['x', 'p'] }, t => {
      t.fadeIn([head]).fadeIn(bars, { lag: 0.04 });
    });
    s.step(`Nothing forces the next token to be a label. Restrict to the label words <span class="c-y">Y</span> = {positive, negative, neutral}: every other token is <span class="c-bad">ruled out</span>. Together the three label words had ${pct(sumY)} of the probability.`, { hl: ['3', '4'], tok: ['Y', 'p'] }, t => {
      t.to(other, { strike: 1, tcol: C.GREY_C, hl: 0 }, { dur: 0.5 }).to(other, { opacity: 0.35 }, { dur: 0.5, delay: 0.4 });
      labIdx.forEach(i => t.to(bars[i], { hl: 1, color: K.y }, { dur: 0.5 }));
      t.set(mass, { text: `mass on Y: ${(sumY).toFixed(3)}` }).fadeIn(mass);
    });
    s.step(`Equation (3.1): label = arg max over <i>y</i> ∈ Y of Pr(<i>y</i> | <b>x</b>). Renormalised over Y the scores are ${LAB.map(l => `${l} ${((mb.labels[l] || 0) / sumY).toFixed(3)}`).join(', ')}. The label is <b class="c-y">${best}</b>.`, { hl: ['5'], tok: ['label'], watch: { label: best } }, t => {
      labIdx.forEach(i => t.to(bars[i], { v: (mb.labels[bars[i].row.tk.trim()] || 0) / sumY }, { dur: 0.8 }));
      t.set(mass, { text: `renormalised over Y; arg max = ${best}` });
    });
    const sumP = LAB.reduce((a, l) => a + (mp.labels[l] || 0), 0);
    s.step(`The same prompt on the post-trained Qwen3-1.7B. It puts ${pct(mp.labels.negative || 0)} on “negative” directly and ${pct(sumP)} on Y in total: post-training has taught it to answer in the requested form, so the restriction matters less. For a base model it is what turns a text generator into a classifier.`, { hl: ['2'], tok: ['p'] }, t => {
      t.to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'Pr(next token | x), Qwen3-1.7B (post-trained), probabilities on Y before renormalising' }).fadeIn(head, { dur: 0.3 });
      t.fadeOut(other, { dur: 0.4 });
      labIdx.forEach(i => t.to(bars[i], { v: mp.labels[bars[i].row.tk.trim()] || 0 }, { dur: 0.8 }));
      t.set(mass, { text: `mass on Y: ${sumP.toFixed(3)}` });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: information extraction
  function sceneExtract() {
    const s = new Scene('#s-extract', { poster: 3 });
    const ENT = { p: K.y, o: K.y, l: K.y, d: K.y };
    const mkText = hl => [seg('Is the ', C.GREY_A), seg('UK', C.GREY_A, hl.uk), seg(' really doing that badly or have travel trends shifted, post-pandemic? For ', C.GREY_A),
      seg('Tom Jenkins', C.GREY_A, hl.tj), seg(', CEO of the ', C.GREY_A), seg('European Tourism Organisation', C.GREY_A, hl.eto),
      seg(', it’s the latter. “I think the ', C.GREY_A), seg('UK', C.GREY_A, hl.uk), seg(' is doing perfectly well but we’ll see more people going to ', C.GREY_A), seg('Europe', C.GREY_A, hl.eu),
      seg(',” he says of ', C.GREY_A), seg('2024', C.GREY_A, hl.yr), seg(', adding that there’s “allegedly a slight plateau of American demand for the ', C.GREY_A), seg('UK', C.GREY_A, hl.uk), seg('.”', C.GREY_A)];
    const states = [{}, { tj: { bg: K.now } }, { tj: { u: K.y }, eto: { bg: K.now } }, { tj: { u: K.y }, eto: { u: K.y }, uk: { bg: K.now } },
      { tj: { u: K.y }, eto: { u: K.y }, uk: { u: K.y }, eu: { bg: K.now } }, { tj: { u: K.y }, eto: { u: K.y }, uk: { u: K.y }, eu: { u: K.y }, yr: { bg: K.now } },
      { tj: { u: K.y }, eto: { u: K.y }, uk: { u: K.y }, eu: { u: K.y }, yr: { u: K.y } }];
    const ins = flow(s, { x: 24, y: 30, w: 540, size: 14, lh: 19, stroke: K.x, fill: K.x, segs: [seg('Identify and classify all named entities in the provided text into categories such as person names, locations, dates, and organizations. List each entity with its type on one line.', K.x)] });
    const txt = states.map(st => flow(s, { x: 24, y: 118, w: 540, size: 15, lh: 21, stroke: C.GREY_D, segs: mkText(st) }));
    const reply = ['1. Tom Jenkins - Person Name', '2. European Tourism Organisation - Organization', '3. UK - Location', '4. Europe - Location', '5. 2024 - Date'];
    const rep = reply.map((r, i) => label(s, 590, 50 + i * 26, r, { size: 14, color: K.y }));
    const repH = label(s, 590, 24, 'the model’s reply (from the book, p. 109)', { size: 13, color: C.GREY_C });
    const recs = [['Tom Jenkins', 'Person Name'], ['European Tourism Organisation', 'Organization'], ['UK', 'Location'], ['Europe', 'Location'], ['2024', 'Date']];
    const tH = label(s, 590, 210, 'parse_entities(reply)  →  records', { size: 13, color: C.GREY_C, font: 'mono' });
    const tRows = recs.map((r, i) => [label(s, 590, 238 + i * 25, r[0], { size: 14, color: K.y }), label(s, 940, 238 + i * 25, r[1], { size: 13, color: C.GREY_B, align: 'right' })]);
    const relBox = flow(s, { x: 24, y: 330, w: 540, size: 14, lh: 19, stroke: K.x, fill: K.x, segs: [seg('Given a text and a list of named entities identified within it, analyze and describe the relationships between these entities. … Named Entity: Tom Jenkins, European Tourism Organisation, UK, Europe, 2024', K.x)] });
    const n1 = box(s, { x: 40, y: 438, w: 150, h: 44, stroke: K.y, text: 'Tom Jenkins', textColor: K.y, textSize: 15 });
    const n2 = box(s, { x: 304, y: 438, w: 260, h: 44, stroke: K.y, text: 'European Tourism Organisation', textColor: K.y, textSize: 15 });
    const rel = arrow(s, 194, 460, 300, 460, K.y, 2.5);
    const relL = label(s, 247, 428, 'is CEO of', { size: 15, color: K.y, align: 'center' });
    const cur = [0];
    s.step('Information extraction: the instruction asks for every named entity and its type, one per line. The text is from the book (p. 109).', t => {
      t.fadeIn([ins, txt[0]]);
    });
    s.step('The book’s model replies with a numbered list in the requested shape. It is still free text: a program has to turn it into records before anything downstream can use it.', t => {
      t.fadeIn([repH]).fadeIn(rep, { lag: 0.12 });
    });
    s.step('Parsing, one line at a time: each line is matched against “number. entity - type”, and the entity is found in the source text.', t => {
      t.fadeIn(tH);
      recs.forEach((r, i) => {
        t.fadeOut(txt[i], { dur: 0.15 }).fadeIn(txt[i + 1], { dur: 0.15 }).indicate(rep[i], { color: K.now }).fadeIn(tRows[i], { dur: 0.3 }).mark(0.15);
      });
      t.fadeOut(txt[recs.length], { dur: 0.15 }).fadeIn(txt[recs.length + 1], { dur: 0.15 });
    });
    s.step('A second prompt takes the text and the entity list and asks how the entities are related: <b>relation extraction</b>. The book’s reply begins with Tom Jenkins being CEO of the European Tourism Organisation.', t => {
      t.fadeIn(relBox).then(0.2).fadeIn([n1, n2]).then(0.1).fadeIn([rel, relL]);
    });
    void ENT; void cur;
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: the calculator of footnote 4
  function sceneCalc() {
    const VAR = { chunk: K.y, text: K.y, value: K.ext };
    const s = new Scene('#s-calc', { poster: 5, code: { title: 'generate_with_calculator (code/ch03a_examples.py)', lang: 'py', vars: VAR, lines: [
      ['1', 'text = ""'],
      ['2', 'for _ in range(max_steps):'],
      ['3', '    chunk = lm(prompt + text)'],
      ['4', '    text += chunk'],
      ['5', '    inside = text.rfind("<<") > text.rfind(">>")'],
      ['6', '    if use_calc and inside and text.endswith("="):'],
      ['7', '        value = calc(text[text.rfind("<<") + 2:-1])'],
      ['8', '        text += value + ">>"'],
      ['9', '    if FINAL.search(text): break'],
    ] } });
    const pieces = [
      { pre: 'Boris gives Beck 10 apples, leaving him with 100 - 10 = <<100-10=', own: '90', expr: '100-10', val: '90', after: '90 apples.' },
      { pre: ' Beck starts with 100 - 23 = <<100-23=', own: '77', expr: '100-23', val: '77', after: '77 apples.' },
      { pre: ' After receiving 10 apples, Beck has 77 + 10 = <<77+10=', own: '86', expr: '77+10', val: '87', after: ' apples.' },
      { pre: ' So Beck has 90 - ', own: '', expr: '90-87', val: '3', after: '' },
    ];
    const q = flow(s, { x: 24, y: 24, w: 620, size: 15, lh: 20, stroke: K.x, fill: K.x, tag: 'Q', tagW: 22, segs: [seg('Boris has 100 apples. Beck has 23 fewer apples than Boris. If Boris gives Beck 10 apples, how many fewer apples does Beck have than Boris now?', K.x)] });
    // the answer tape: states of the text, one flow per state
    const S = [];
    const mk = segs => flow(s, { x: 24, y: 112, w: 620, size: 17, lh: 25, stroke: K.y, fill: K.y, fillA: 0.05, minH: 150, tag: 'A', tagW: 22, segs });
    const gy = t => seg(t, K.y), cal = t => seg(t, K.ext, { b: true }), red = t => seg(t, K.bad, { b: true });
    const st0 = [gy(pieces[0].pre)];
    const st1 = st0.concat([cal('90>>'), gy('90 apples.' + pieces[1].pre)]);
    const st2 = st1.concat([cal('77>>'), gy('77 apples.' + pieces[2].pre)]);
    const st3 = st2.concat([cal('87>>'), gy('87 apples.')]);
    const st4 = st3.concat([gy(' So Beck has 90 - 87 = <<90-87='), cal('3>>'), gy('3 fewer apples than Boris.\n#### 3')]);
    const off = st0.concat([gy('90>>90 apples.' + pieces[1].pre + '77>>77 apples.' + pieces[2].pre), red('86>>86'), gy(' apples. So Beck has 90 - 86 = <<90-86=4>>4 fewer apples than Boris.\n'), red('#### 4')]);
    [st0, st1, st2, st3, st4, off].forEach(x => S.push(mk(x)));
    const calcB = box(s, { x: 690, y: 150, w: 240, h: 92, stroke: K.ext, fill: K.ext, fillOpacity: 0.1, text: '' });
    const calcT = label(s, 810, 128, 'calculator', { size: 15, color: K.ext, align: 'center' });
    const calcE = label(s, 810, 196, '', { size: 22, color: K.ext, align: 'center', font: 'serif' });
    const own = label(s, 810, 270, '', { size: 15, color: K.bad, align: 'center' });
    const res = label(s, 330, 440, '', { size: 20, color: C.WHITE, align: 'center' });
    const leg = label(s, 24, 512, 'green: written by the model (a scripted stand-in here) · orange: written by the calculator', { size: 14, color: C.GREY_C });
    const showState = (t, i, prev) => { if (prev != null) t.fadeOut(S[prev], { dur: 0.2 }); t.fadeIn(S[i], { dur: 0.3 }); };
    // one calculation: the model reaches '=', the calculator answers, the tape moves from state `from` to `to`
    s.step('GSM8K solutions mark each calculation as &lt;&lt;expression=value&gt;&gt;. Footnote 4: while the model generates, a calculator watches for “=” inside &lt;&lt; … &gt;&gt; and writes the value itself. Here a scripted stand-in plays the model, with one arithmetic slip planted.', { hl: ['1'], tok: ['text'], watch: { text: '""' } }, t => {
      t.fadeIn([q, leg, calcB, calcT]);
    });
    const step = (from, to, p) => {
      s.step(`The model writes up to “=” inside an open annotation: <code>&lt;&lt;${p.expr}=</code>. The loop sees it and hands <code>${p.expr}</code> to the calculator, which writes <span class="c-h">${p.val}&gt;&gt;</span>.${p.own !== p.val ? ` The model’s own next tokens would have been <span class="c-bad">${p.own}</span>.` : ''}`,
        { hl: ['5', '6'], tok: ['text'], watch: { chunk: '…' + p.pre.slice(-14) }, trace: '' }, t => {
          t.set(calcE, { text: p.expr + ' =', opacity: 1 }).indicate(calcB, { color: K.ext }).mark();
          t.hl(['7', '8']).tok(['value', 'text']).watch({ chunk: '…' + p.pre.slice(-14), value: p.val });
          t.trace(`${s.v('value')} = calc("${p.expr}") = ${s.v('value', p.val)}`);
          t.set(calcE, { text: `${p.expr} = ${p.val}` });
          if (p.own !== p.val) t.set(own, { text: `the model alone: ${p.expr} = ${p.own}` }).fadeIn(own);
          showState(t, to, from);
          t.then(0.3).mark();
          t.hl(['3', '4']).tok(['chunk', 'text']).watch({ chunk: p.after || '…' });
        });
    };
    s.step('The model starts writing the solution and opens its first annotation.', { hl: ['3', '4'], tok: ['chunk', 'text'], watch: { chunk: '…' + pieces[0].pre.slice(-14) } }, t => { showState(t, 0); });
    step(0, 1, pieces[0]);
    step(1, 2, pieces[1]);
    step(2, 3, pieces[2]);
    s.step('After each annotation the model copies the value inside it, so the corrected 87 is carried into the final subtraction, whose annotation the calculator also fills. The answer line is <b>#### 3</b>, which is GSM8K’s answer.', { hl: ['9'], tok: ['text'], trace: '' }, t => {
      t.fadeOut(own, { dur: 0.2 }).set(calcE, { text: '90-87 = 3' }).then().fadeOut(S[3], { dur: 0.2 }).fadeIn(S[4], { dur: 0.3 }).then(0.2).set(res, { text: 'with the calculator: #### 3' }).fadeIn(res);
    });
    s.step('The same stand-in with the calculator switched off writes its own <span class="c-bad">86</span>, carries it forward, and ends with <span class="c-bad">#### 4</span>. The reasoning is identical; one wrong sum decides the answer.', { hl: ['6'], tok: [], watch: {}, trace: '' }, t => {
      t.fadeOut([S[4], res, calcE], { dur: 0.3 }).then().fadeIn(S[5]).set(res, { text: 'calculator off: #### 4', color: K.bad }).fadeIn(res);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch03a]', fn.name, e); } };
  [scenePrompt, sceneTemplate, sceneShots, scenePattern, sceneStrategies, sceneRounds, sceneLabel, sceneExtract, sceneCalc].forEach(run);
})();
