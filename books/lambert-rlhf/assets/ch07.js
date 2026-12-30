/* Lambert, RLHF, Chapter 7 (Reasoning and inference-time scaling) — scenes. Interactive figures are in ch07-widgets.js.
 * Measured numbers come from window.CH07 (assets/ch07-data.js, built by checks/ch07_build_data.py). */
(function () {
  'use strict';
  const { Scene, C, bar, rng, drawRich, arrowTo } = Companion;
  const D = window.CH07 || {}, RO = D.rollouts || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const pct = (v, d = 1) => (100 * v).toFixed(d) + '%';
  const num = v => (Number.isInteger(v) ? String(v) : String(+v.toFixed(2)));

  // The colour key of the whole companion.
  const COL = { pol: C.BLUE, ref: C.TEAL, r: C.GOLD, A: C.ORANGE, base: C.MAROON_A, kl: C.PURPLE_A, ok: C.GREEN, bad: C.RED, samp: C.PINK, cur: C.YELLOW, dim: C.GREY_C };

  // A box with a header and several lines of left-aligned text. Returns { box, lines, all }.
  function card(s, o) {
    const box = s.cell(hidden({ x: o.x, y: o.y, w: o.w, h: o.h, radius: 8, stroke: o.stroke || C.GREY_B, fill: o.fill || '#000000', fillOpacity: o.fillOpacity || 0, lineWidth: o.lw || 1.5 }));
    const lines = (o.lines || []).map((t, i) => s.text(hidden({ x: o.x + 14, y: o.y + (o.top || 22) + i * (o.lh || 22), text: t, size: o.size || 15, font: o.font || 'sans', color: (o.colors && o.colors[i]) || o.color || C.GREY_A })));
    return { box, lines, all: [box, lines] };
  }
  const label = (s, x, y, text, o = {}) => s.text(hidden(Object.assign({ x, y, text, size: 15, font: 'sans', color: C.GREY_B }, o)));
  const arrow = (s, x1, y1, x2, y2, color = C.GREY_B, o = {}) => s.arrow(hidden(Object.assign({ x1, y1, x2, y2, color, width: 2.5, headSize: 10 }, o)));
  const dot = (s, p) => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.fill(); if (q.ring > 0) { ctx.lineWidth = 2; ctx.strokeStyle = q.ringColor; ctx.stroke(); } },
    Object.assign({ x: 0, y: 0, r: 8, color: C.GREY_D, opacity: 0, ring: 0, ringColor: C.YELLOW }, p));
  function wrap(text, n) {
    const out = []; let cur = '';
    for (const w of text.split(/\s+/)) { if ((cur + ' ' + w).trim().length > n) { out.push(cur.trim()); cur = w; } else cur += ' ' + w; }
    if (cur.trim()) out.push(cur.trim());
    return out;
  }

  // ------------------------------------------------------------------ scene 1: RLHF score against RLVR check
  function sceneScore() {
    const s = new Scene('#s-score');
    const yT = 70, yB = 320;
    const tagT = label(s, 30, yT - 34, 'RLHF · a learned reward model', { size: 17, color: C.GREY_A });
    const tagB = label(s, 30, yB - 34, 'RLVR · a verification function', { size: 17, color: C.GREY_A });
    const pT = card(s, { x: 30, y: yT, w: 220, h: 120, lines: ['prompt', 'Explain the concept of', 'opportunity cost in', 'economics.'], colors: [COL.dim] });
    const aT = card(s, { x: 280, y: yT, w: 330, h: 120, stroke: COL.pol, lines: ['response', 'Opportunity cost is the value of the', 'next best alternative you give up', 'when making a decision. For …'], colors: [COL.dim, COL.pol, COL.pol, COL.pol] });
    const rm = card(s, { x: 640, y: yT + 20, w: 140, h: 80, stroke: COL.ref, lines: ['reward model', 'r_{θ}(s, a)'], colors: [COL.ref, COL.ref] });
    rm.lines[1].p0.font = rm.lines[1].cur.font = 'math'; rm.lines[1].p0.size = rm.lines[1].cur.size = 19;
    const a1 = arrow(s, 612, yT + 60, 636, yT + 60), a2 = arrow(s, 782, yT + 60, 806, yT + 60, COL.r);
    // A score with no answer key: a band of plausible values, not a point.
    const band = s.custom((ctx, p) => {
      const x = 814, y0 = yT + 112, y1 = yT + 8;
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke();
      const g = ctx.createLinearGradient(0, y1, 0, y0); g.addColorStop(0, 'rgba(240,172,95,0)'); g.addColorStop(0.35, 'rgba(240,172,95,0.85)'); g.addColorStop(0.7, 'rgba(240,172,95,0.85)'); g.addColorStop(1, 'rgba(240,172,95,0)');
      ctx.fillStyle = g; ctx.fillRect(x + 4, y1 + 10, 18, y0 - y1 - 20);
      drawRich(ctx, 'score?', x + 30, yT + 50, { size: 16, font: 'sans', color: COL.r });
      drawRich(ctx, 'no answer key', x + 30, yT + 72, { size: 13, font: 'sans', color: C.GREY_C });
    }, { opacity: 0 });
    const pB = card(s, { x: 30, y: yB, w: 220, h: 120, lines: ['prompt', 'What is the sum of all', 'prime numbers less', 'than 20?'], colors: [COL.dim] });
    const aB = card(s, { x: 280, y: yB, w: 330, h: 120, stroke: COL.pol, lines: ['response', '2 + 3 = 5, then 5 + 5 = 10, …', 'then 58 + 19 = 77.', 'The answer is'], colors: [COL.dim, COL.pol, COL.pol, COL.pol] });
    const boxed = s.text(hidden({ x: 400, y: yB + 88, text: '\\boxed{77}', size: 15, font: 'mono', color: COL.cur }));
    const ver = card(s, { x: 650, y: yB, w: 160, h: 120, stroke: COL.ref, lines: ['verifier', 'extracted:', 'reference:'], colors: [COL.ref, C.GREY_B, C.GREY_B] });
    const got = s.text(hidden({ x: 750, y: yB + 44, text: '77', size: 17, font: 'mono', color: COL.cur }));
    const refv = s.text(hidden({ x: 750, y: yB + 66, text: '77', size: 17, font: 'mono', color: COL.ref }));
    const fly = s.text(hidden({ x: 400, y: yB + 88, text: '77', size: 17, font: 'mono', color: COL.cur })); fly.z = 5;
    const b1 = arrow(s, 612, yB + 60, 646, yB + 60), b2 = arrow(s, 812, yB + 60, 846, yB + 60, COL.r);
    const rew = s.text(hidden({ x: 856, y: yB + 60, text: 'r = 1', size: 26, font: 'math', color: COL.r }));
    const verdict = s.text(hidden({ x: 856, y: yB + 94, text: 'correct', size: 15, font: 'sans', color: COL.ok }));
    const foot = label(s, 480, 500, '', { align: 'center', size: 16, color: C.GREY_A });

    s.step('Two prompts and two responses. The top one asks for an explanation; the bottom one asks for a number. Both are scored by a function of the prompt <i>s</i> and the completion <i>a</i>, and the two functions could hardly be more different.', t => {
      t.fadeIn([tagT, tagB, pT.all, aT.all, pB.all, aB.all, boxed]);
    });
    s.step('RLHF scores with a <span class="c-t">reward model</span>, a network trained on human preferences. It has to judge clarity, accuracy, completeness and helpfulness, and none of those has an answer key: the score is a learned judgement.', t => {
      t.fadeIn(rm.all).draw(a1, { dur: 0.4 }).then().fadeIn(a2).fadeIn(band, { dur: 0.8 });
    });
    s.step('RLVR scores with a program. First it finds the final answer: the <span class="c-a">\\boxed{77}</span> at the end of the response, whatever the reasoning before it.', t => {
      t.fadeIn(ver.all).fadeIn(b1).indicate(boxed).then(0.1);
      t.set(fly, { opacity: 1 }).to(fly, { x: 750, y: yB + 44 }, { dur: 0.9 }).then().set(fly, { opacity: 0 }).set(got, { opacity: 1 });
    });
    s.step('Then it compares the answer with the <span class="c-t">reference</span>, 77, which is right: 2 + 3 + 5 + 7 + 11 + 13 + 17 + 19 = 77. The <span class="c-r">reward is 1</span>. No preference model, no judgement call.', t => {
      t.fadeIn(refv).then(0.2).indicate([got, refv]).fadeIn(b2).fadeIn([rew, verdict]);
      t.set(foot, { text: 'r = 1 if the extracted answer equals the reference, otherwise 0' }).fadeIn(foot);
    });
    s.step('Had the last addition gone wrong, 58 + 19 = 75, the same program returns <span class="c-bad">0</span>. The verifier never reads the reasoning; it checks only the answer the response commits to.', t => {
      t.to([aB.lines[2]], { opacity: 0 }, { dur: 0.25 }).to([boxed, got], { opacity: 0 }, { dur: 0.25 }).to([rew, verdict], { opacity: 0 }, { dur: 0.25 }).then();
      t.set(aB.lines[2], { text: 'then 58 + 19 = 75.' }).set(boxed, { text: '\\boxed{75}', color: COL.bad }).set(got, { text: '75', color: COL.bad });
      t.set(rew, { text: 'r = 0', color: COL.bad }).set(verdict, { text: 'wrong', color: COL.bad });
      t.fadeIn([aB.lines[2], boxed]).then(0.2).fadeIn(got).then(0.2).fadeIn([rew, verdict]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the maths verifier, rule by rule
  function sceneVerify() {
    const VAR = { completion: COL.pol, tail: COL.pol, rule: C.WHITE, found: COL.cur, pred: COL.cur, gold: COL.ref, ref: COL.ref };
    const s = new Scene('#s-verify', { code: { title: 'math_reward, as in code/ch07_examples.py', lang: 'py', vars: VAR, lines: [
      ['1', 'def math_reward(completion, gold):'],
      ['2', '  tail = completion.split("</think>")[-1]'],
      ['3', '  for rule in RULES:   # boxed, tag, hash,'],
      ['', '                        # answer_is, last_number'],
      ['4', '    found = rule(tail)'],
      ['5', '    if found and has_number(found): break'],
      ['6', '  pred, ref = to_number(found), to_number(gold)'],
      ['7', '  return 1.0 if pred == ref else 0.0'],
    ] } });
    const ex = [
      { think: ['<think>', '… Leftover: 16 − 7 = 9.  9 × $2 = $18.', 'So the final answer is $18.', 'Therefore, the line is <<18>>.', '</think>'], tail: '<<18>>', gold: '18',
        res: [null, null, null, null, '18'], src: 'GSM8K test question 1, rollout 1 (Janet’s ducks)' },
      { think: ['<think>', '… (reasoning not shown) …', '', '', '</think>'], tail: '260 #### <number>', gold: '260',
        res: [null, null, '<number>', null, '260'], src: 'a real ending: the model copied the template' },
    ];
    const RULES = ['\\boxed{}', '<answer>', '####', 'answer is', 'last number'];
    const bx = 30, by = 42, bw = 900;
    const box = s.cell(hidden({ x: bx, y: by, w: bw, h: 206, radius: 8, stroke: COL.pol }));
    const head = label(s, bx, by - 18, 'completion', { size: 16, color: COL.pol });
    const think = range(5).map(i => s.text(hidden({ x: bx + 16, y: by + 22 + i * 26, text: ex[0].think[i], size: 17, font: 'mono', color: C.GREY_B })));
    const tailT = s.text(hidden({ x: bx + 16, y: by + 178, text: ex[0].tail, size: 20, font: 'mono', color: COL.pol }));
    const tailBox = s.cell(hidden({ x: bx + 6, y: by + 158, w: bw - 12, h: 40, radius: 6, stroke: COL.cur, lineWidth: 2 }));
    const src = label(s, bx + bw, by - 18, ex[0].src, { size: 15, color: C.GREY_C, align: 'right' });
    const cw = 168, cy = 300;
    const chips = RULES.map((r, i) => s.cell(hidden({ x: 30 + i * (cw + 15), y: cy, w: cw, h: 44, radius: 6, stroke: C.GREY_C, text: r, font: 'mono', textSize: 17, textColor: C.GREY_A })));
    const res = RULES.map((r, i) => s.text(hidden({ x: 30 + i * (cw + 15) + cw / 2, y: cy + 68, text: '', size: 17, font: 'mono', color: C.GREY_C, align: 'center' })));
    const rulesLab = label(s, 30, cy - 20, 'rules, tried in order on the tail', { size: 16 });
    const predT = s.text(hidden({ x: 30, y: 444, text: '', size: 26, font: 'mono', color: COL.cur }));
    const refT = s.text(hidden({ x: 250, y: 444, text: '', size: 26, font: 'mono', color: COL.ref }));
    const eqT = s.text(hidden({ x: 215, y: 444, text: '=', size: 26, font: 'mono', color: C.GREY_A, align: 'center' }));
    const rew = s.text(hidden({ x: 440, y: 444, text: '', size: 32, font: 'math', color: COL.r }));
    const strict = label(s, 30, 504, '', { size: 18, color: C.GREY_B });

    function scan(t, e, n) {
      e.res.forEach((r, i) => {
        const hit = r !== null && /\d/.test(r), empty = r !== null && !hit;
        t.hl(['5']).tok(['rule', 'found', 'tail']).watch({ rule: RULES[i], found: r === null ? 'None' : JSON.stringify(r) });
        t.to(chips[i], { stroke: hit ? COL.ok : empty ? COL.cur : COL.bad, textColor: hit ? COL.ok : C.GREY_A }, { dur: 0.3 });
        t.set(res[i], { text: r === null ? 'no match' : hit ? r : r + ', no number', color: hit ? COL.ok : empty ? COL.cur : COL.bad }).fadeIn(res[i], { dur: 0.3 });
        if (hit) { t.indicate(chips[i]); return; }
        t.then(0.15);
        if (i < n - 1) t.mark(0.15);
      });
      t.then(0.4);
    }
    function reward(t, e) {
      t.hl(['6', '7']).tok(['pred', 'ref', 'found', 'gold']).watch({ pred: e.gold + '.0', ref: e.gold + '.0', reward: '1.0' });
      t.trace(`${s.v('pred', e.gold)} == ${s.v('ref', e.gold)} → reward = ${s.v('reward', '1.0')}`);
      t.set(predT, { text: 'pred ' + e.gold }).set(refT, { text: e.gold + ' ref' }).set(rew, { text: 'r = 1' });
      t.fadeIn([predT, refT, eqT]).then(0.3).fadeIn(rew).indicate(rew);
    }

    s.step('A real completion of Qwen3-0.6B. It thinks between <code>&lt;think&gt;</code> tags, and the thinking already contains the answer twice. The reference answer is <span class="c-t">18</span>.', { hl: ['1'], tok: ['completion', 'gold'], watch: { gold: '"18"' } }, t => {
      t.fadeIn([box, head, think, tailT, src, rulesLab, chips]);
    });
    s.step('Only the text after <code>&lt;/think&gt;</code> counts: here, <code>&lt;&lt;18&gt;&gt;</code>. Reading the thinking would reward an answer the model considered and then abandoned.', { hl: ['2'], tok: ['tail', 'completion'], watch: { tail: '"<<18>>"' } }, t => {
      t.to(think, { opacity: 0.35 }, { dur: 0.5 }).fadeIn(tailBox);
    });
    s.step('The rules are tried in order. There is no <code>\\boxed{}</code>, no <code>&lt;answer&gt;</code> tag, no <code>####</code> line (the format the prompt asked for) and no “the answer is”. The last rule, the last number in the tail, finds <span class="c-a">18</span>.', { hl: ['3', '4'], tok: ['rule', 'found', 'tail'] }, t => scan(t, ex[0], 5));
    s.step('The answer is turned into a number and compared with the reference: 18 = 18, <span class="c-r">reward 1</span>. A verifier that accepted only the <code>####</code> line would have scored this correct answer 0.', { trace: '' }, t => reward(t, ex[0]));
    s.step('A second real ending, reference <span class="c-t">260</span>. The model wrote its answer and then copied the template from the prompt, <code>#### &lt;number&gt;</code>, word for word.', { hl: ['2'], tok: ['tail'], watch: { gold: '"260"', tail: '"260 #### <number>"' }, trace: '' }, t => {
      t.fadeOut([predT, refT, eqT, rew, res], { dur: 0.3 }).to(chips, { stroke: C.GREY_C, textColor: C.GREY_A }, { dur: 0.3 }).to([think, tailT, src], { opacity: 0 }, { dur: 0.3 }).then();
      ex[1].think.forEach((l, i) => t.set(think[i], { text: l }));
      t.set(tailT, { text: ex[1].tail }).set(src, { text: ex[1].src });
      t.to(think, { opacity: 0.35 }, { dur: 0.4 }).fadeIn([tailT, src]);
    });
    s.step('This time the <code>####</code> rule fires, but what it captures is the word <span class="c-a">&lt;number&gt;</span>, with no digits. Taken as the answer, it would score 0. The flexible rule skips a capture without a number and moves on, and the last number in the tail is 260.', { hl: ['3', '4', '5'], tok: ['rule', 'found'] }, t => scan(t, ex[1], 5));
    s.step('260 = 260, <span class="c-r">reward 1</span>. On 131,900 real rollouts, the strict <code>####</code> rule would have scored 44,731 correct answers as wrong; the flexible rule agrees with the dataset’s labels 99.83% of the time.', { trace: '' }, t => {
      reward(t, ex[1]);
      t.then(0.3).set(strict, { text: 'strict “####” rule: 0     flexible rule: 1' }).fadeIn(strict);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: unit tests
  function sceneTests() {
    const VAR = { solution: COL.pol, test: COL.cur, ok: C.WHITE, passed: COL.ok, gated: COL.r, partial: COL.r };
    const s = new Scene('#s-tests', { code: { title: 'code_reward, as in code/ch07_examples.py', lang: 'py', vars: VAR, lines: [
      ['1', 'passed = 0'],
      ['2', 'for test in tests:'],
      ['3', '  ok = run(solution + test, timeout=2)'],
      ['4', '  passed += ok'],
      ['5', 'gated = 1.0 if passed == len(tests) else 0.0'],
      ['6', 'partial = passed / len(tests)'],
    ] } });
    const SOL = {
      ok: { name: 'the book’s solution', code: ['def fib(n):', '    if n < 2:', '        return n', '    return fib(n - 1) + fib(n - 2)'], got: ['0', '1', '55'], pass: [1, 1, 1] },
      bug: { name: 'an off-by-one base case', code: ['def fib(n):', '    if n <= 1:', '        return 1', '    return fib(n - 1) + fib(n - 2)'], got: ['1', '1', '89'], pass: [0, 1, 0] },
      hang: { name: 'a loop that never ends', code: ['def fib(n):', '    while True:', '        pass', ''], got: ['timeout', 'timeout', 'timeout'], pass: [0, 0, 0] },
    };
    const TESTS = ['assert fib(0) == 0', 'assert fib(1) == 1', 'assert fib(10) == 55'];
    const sol = card(s, { x: 30, y: 66, w: 420, h: 170, stroke: COL.pol, font: 'mono', size: 19, lh: 34, top: 32, lines: SOL.ok.code, color: COL.pol });
    const solHead = label(s, 30, 42, 'model’s solution: ' + SOL.ok.name, { size: 17, color: COL.pol });
    const testHead = label(s, 480, 42, 'unit tests', { size: 17 });
    const rows = TESTS.map((tx, i) => s.cell(hidden({ x: 480, y: 66 + i * 60, w: 270, h: 48, radius: 6, stroke: C.GREY_C, text: tx, font: 'mono', textSize: 18, textColor: C.GREY_A })));
    const outs = TESTS.map((_, i) => s.text(hidden({ x: 764, y: 90 + i * 60, text: '', size: 18, font: 'mono', color: C.GREY_A })));
    const marks = TESTS.map((_, i) => s.text(hidden({ x: 925, y: 90 + i * 60, text: '', size: 28, font: 'sans', color: COL.ok, align: 'center' })));
    const passT = s.text(hidden({ x: 480, y: 290, text: 'passed = 0 of 3', size: 24, font: 'sans', color: COL.ok }));
    const gatedT = s.text(hidden({ x: 480, y: 350, text: '', size: 26, font: 'sans', color: COL.r }));
    const partT = s.text(hidden({ x: 480, y: 396, text: '', size: 26, font: 'sans', color: COL.r }));
    const note = label(s, 30, 480, '', { size: 18, color: C.GREY_A });

    function run(t, key, first) {
      const S = SOL[key]; let p = 0;
      S.pass.forEach((ok, i) => {
        p += ok;
        t.hl(['2', '3']).tok(['test', 'solution', 'ok']).watch({ test: TESTS[i], ok: ok ? 'True' : 'False', passed: p - ok });
        t.indicate(rows[i], { dur: 0.5 }).set(outs[i], { text: 'fib → ' + S.got[i].replace('timeout', '…') }).set(marks[i], { text: ok ? '✓' : (S.got[i] === 'timeout' ? '⏱' : '✗'), color: ok ? COL.ok : COL.bad });
        if (S.got[i] === 'timeout') t.set(outs[i], { text: 'killed at 2 s' });
        t.fadeIn([outs[i], marks[i]], { dur: 0.3 }).then(0.1);
        t.hl(['4']).tok(['passed', 'ok']).watch({ test: TESTS[i], ok: ok ? 'True' : 'False', passed: p }).set(passT, { text: `passed = ${p} of 3` });
        if (ok) t.indicate(passT, { color: COL.ok });
        t.mark(first && i === 0 ? 0.3 : 0.2);
      });
      const g = p === 3 ? 1 : 0, pr = p / 3;
      t.hl(['5', '6']).tok(['gated', 'partial', 'passed']).watch({ passed: p, gated: g.toFixed(1), partial: pr.toFixed(4) });
      t.trace(`${s.v('gated', 'gated')} = ${g.toFixed(1)}   ${s.v('partial', 'partial')} = ${p}/3 = ${pr.toFixed(4)}`);
      t.set(gatedT, { text: `gated reward   ${g.toFixed(1)}` }).set(partT, { text: `partial credit ${pr.toFixed(2)}` }).fadeIn([gatedT, partT]).then(0.5);
    }
    function swap(t, key) {
      t.fadeOut([outs, marks, gatedT, partT, sol.lines, solHead], { dur: 0.3 }).then();
      SOL[key].code.forEach((l, i) => t.set(sol.lines[i], { text: l }));
      t.set(solHead, { text: 'model’s solution: ' + SOL[key].name }).set(passT, { text: 'passed = 0 of 3' });
      t.fadeIn([sol.lines, solHead], { dur: 0.4 });
    }

    s.step('The book’s code example: write <code>fib(n)</code> with fib(0) = 0 and fib(1) = 1. The reward comes from three asserts, each run against the model’s code in a fresh interpreter.', { hl: ['1'], tok: ['solution', 'passed'], watch: { passed: 0 } }, t => {
      t.fadeIn([sol.all, solHead, testHead, rows, passT]);
    });
    s.step('Run the tests one by one. The book’s solution returns 0, 1 and 55, so all three pass. Gated or partial, the <span class="c-r">reward is 1</span>.', { trace: '' }, t => run(t, 'ok', true));
    s.step('A plausible mistake: the base case returns 1 for both 0 and 1. Now fib(0) is 1 and fib(10) is 89. Only the middle test passes.', { trace: '', hl: ['1'], tok: ['solution'], watch: { passed: 0 } }, t => swap(t, 'bug'));
    s.step('Gating gives <span class="c-r">0</span>: one failure fails the whole answer. Partial credit gives <span class="c-r">1/3</span>, a signal that this answer is closer than one that passes nothing, and also a reward for code that is still wrong.', { trace: '' }, t => run(t, 'bug', false));
    s.step('A solution that never returns must not hang training. Each run has a time limit; a test killed at the limit counts as failed, and the reward is 0 either way.', { trace: '', hl: ['3'], tok: ['solution'] }, t => {
      swap(t, 'hang'); t.then(0.3); run(t, 'hang', false);
      t.set(note, { text: 'the self-test of code/ch07_examples.py runs all three: 1.0 / 1.0,  0.0 / 0.3333,  0.0 / 0.0' }).fadeIn(note);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: fig. 28 as a loop
  function sceneLoop() {
    const s = new Scene('#s-loop');
    const data = s.cell(hidden({ x: 30, y: 300, w: 150, h: 80, radius: 12, fill: '#555555', fillOpacity: 0.9, stroke: C.GREY_B, text: 'training data', font: 'sans', textSize: 17, textColor: C.WHITE }));
    const agent = s.cell(hidden({ x: 300, y: 290, w: 200, h: 100, radius: 18, fill: COL.pol, fillOpacity: 0.2, stroke: COL.pol, lineWidth: 2.5, text: 'agent  π_{θ}(·)', font: 'math', textSize: 22, textColor: COL.pol }));
    const ver = s.cell(hidden({ x: 300, y: 40, w: 200, h: 92, radius: 10, fill: COL.ref, fillOpacity: 0.15, stroke: COL.ref, lineWidth: 2, text: '', font: 'sans', textSize: 16 }));
    const verT = [label(s, 400, 66, 'verifier', { size: 18, color: COL.ref, align: 'center' }), label(s, 400, 96, 'r = 1 if correct, else 0', { size: 15, color: COL.ref, align: 'center' })];
    const aS = arrow(s, 184, 340, 296, 340), sLab = s.text(hidden({ x: 232, y: 318, text: 's_{i}', size: 22, color: C.GREY_A, align: 'center' }));
    const sSub = label(s, 240, 366, 'prompts', { size: 13, color: C.GREY_C, align: 'center' });
    const aA = arrow(s, 504, 340, 586, 340), aLab = s.text(hidden({ x: 545, y: 318, text: 'a_{i}', size: 22, color: COL.samp, align: 'center' }));
    const back = s.custom((ctx, p) => {
      ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(680, 200); ctx.lineTo(680, 86); ctx.lineTo(518, 86); ctx.stroke();
      arrowTo(ctx, 530, 86, 504, 86, C.GREY_B, 2.5, 10);
    }, { opacity: 0 });
    const compBox = s.cell(hidden({ x: 596, y: 300, w: 170, h: 80, radius: 10, fill: COL.samp, fillOpacity: 0.1, stroke: COL.samp, lineWidth: 2, dash: [6, 4], text: 'completions', font: 'sans', textSize: 17, textColor: COL.samp }));
    const compUp = s.line(hidden({ x1: 680, y1: 300, x2: 680, y2: 200, color: C.GREY_B, width: 2.5 }));
    const aR = arrow(s, 400, 136, 400, 284, COL.r), rLab = s.text(hidden({ x: 416, y: 200, text: 'r_{i}', size: 22, color: COL.r }));
    const upd = s.text(hidden({ x: 400, y: 420, text: 'θ_{t+1} = θ_{t} + α ∇_{θ} J(π_{θ})', size: 19, color: C.GREY_A, align: 'center' }));
    const updSub = label(s, 400, 448, 'policy update', { size: 14, color: C.GREY_C, align: 'center' });
    const G = 4, cx = 596, cy0 = 210, ch = 46;
    const comps = range(G).map(i => s.cell(hidden({ x: cx, y: cy0 + i * (ch + 10), w: 170, h: ch, radius: 6, stroke: COL.samp, text: '', font: 'sans', textSize: 16, textColor: C.GREY_A })));
    const rs = range(G).map(i => s.text(hidden({ x: cx + 184, y: cy0 + i * (ch + 10) + ch / 2, text: '', size: 18, font: 'math', color: COL.r })));
    const advs = range(G).map(i => s.text(hidden({ x: cx + 248, y: cy0 + i * (ch + 10) + ch / 2, text: '', size: 17, font: 'sans', color: COL.A })));
    const meanT = label(s, cx, cy0 + G * (ch + 10) + 14, '', { size: 16, color: COL.base });
    const prompt = s.text(hidden({ x: 30, y: 506, text: '', size: 17, font: 'sans', color: C.GREY_A }));
    const pdot = s.custom((ctx, p) => { ctx.fillStyle = C.GREY_A; ctx.beginPath(); ctx.arc(p.x, 340, 7, 0, 7); ctx.fill(); }, { x: 180, opacity: 0 });
    const ROUNDS = [
      { q: 'prompt: “What is the sum of all prime numbers less than 20?”  reference 77', ans: ['… answer is 77', '… answer is 75', '… answer is 77', '… answer is 58'], r: [1, 0, 1, 0] },
      { q: 'prompt: “What is 7 × 8?”  reference 56', ans: ['… answer is 56', '… answer is 56', '… answer is 56', '… answer is 56'], r: [1, 1, 1, 1] },
    ];
    function round(t, R, detail) {
      t.set(prompt, { text: R.q }).fadeIn(prompt).set(pdot, { x: 180, opacity: 1 }).to(pdot, { x: 296 }, { dur: 0.6 }).then().set(pdot, { opacity: 0 }).indicate(agent, { color: COL.pol, scale: 1.05 });
      if (detail) t.mark();
      R.ans.forEach((a, i) => t.set(comps[i], { text: a, stroke: COL.samp, textColor: C.GREY_A }).fadeIn(comps[i], { dur: 0.3, delay: i * 0.12 }));
      t.then(0.2);
    }
    function score(t, R) {
      R.r.forEach((v, i) => { t.to(comps[i], { stroke: v ? COL.ok : COL.bad, textColor: v ? COL.ok : COL.bad }, { dur: 0.3, delay: i * 0.1 }); t.set(rs[i], { text: `r = ${v}` }).fadeIn(rs[i], { dur: 0.3, delay: i * 0.1 }); });
    }
    function advantage(t, R) {
      const m = R.r.reduce((a, b) => a + b, 0) / G;
      t.set(meanT, { text: `group mean = ${num(m)}     advantage A = r − mean` }).fadeIn(meanT);
      R.r.forEach((v, i) => { const A = v - m; t.set(advs[i], { text: `A = ${A > 0 ? '+' : A < 0 ? '−' : ''}${num(Math.abs(A))}${A > 0 ? '  ↑' : A < 0 ? '  ↓' : ''}` }).fadeIn(advs[i], { dur: 0.3, delay: i * 0.1 }); });
    }

    s.step('Figure 28 of the book. <b>Training data</b> supplies prompts <i>s<sub>i</sub></i>, the <span class="c-q">agent π<sub>θ</sub></span> writes completions <i>a<sub>i</sub></i>, a <span class="c-t">verifier</span> scores them, and the scalar <span class="c-r">reward <i>r<sub>i</sub></i></span> drives a policy update. Where RLHF has a reward model, RLVR has a checking function.', t => {
      t.fadeIn([data, agent, ver, verT, aS, sLab, sSub, aA, aLab, compBox, compUp, back, aR, rLab, upd, updSub]);
    });
    s.step('One prompt goes in. RLVR samples a group of completions for it, here four, at temperature above zero so that they differ.', t => { t.fadeOut([compBox, compUp], { dur: 0.25 }); round(t, ROUNDS[0], true); });
    s.step('The verifier checks each final answer against the reference: two are right, two are wrong. The <span class="c-r">rewards</span> are 1, 0, 1, 0.', t => { t.indicate(ver, { color: COL.ref, scale: 1.04 }); score(t, ROUNDS[0]); });
    s.step('The group is its own baseline. Its <span class="c-pi">mean reward</span> is 0.5, and each completion’s <span class="c-h">advantage</span> is its reward minus that mean: +0.5 for the right answers, −0.5 for the wrong ones.', t => advantage(t, ROUNDS[0]));
    s.step('The update raises the log-probability of the completions with a positive advantage and lowers the others, each in proportion to its advantage. That is the “step towards the answers that are correct” of p. 104. Chapter 6 gives the loss.', t => {
      t.indicate(upd, { color: C.YELLOW, scale: 1.08 }).to(agent, { fillOpacity: 0.4 }, { dur: 0.4 }).then().to(agent, { fillOpacity: 0.2 }, { dur: 0.4 });
    });
    s.step('The next prompt is easy for this model: all four completions are right. Every reward is 1, the mean is 1, and every advantage is 0. This prompt teaches nothing, a fact that section 7.3.3 turns into a recipe.', t => {
      t.fadeOut([comps, rs, advs, meanT, prompt], { dur: 0.3 }).then();
      round(t, ROUNDS[1], false); score(t, ROUNDS[1]); t.then(0.2); advantage(t, ROUNDS[1]);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: the cycle on a toy
  function sceneCycle() {
    const s = new Scene('#s-cycle');
    const NAMES = ['guess', 'one short step', 'step by step', 'steps + check', 'long detour'];
    const S = [[0.2, 0.5, 0.7, 0.9, 0.3], [0.1, 0.3, 0.6, 0.8, 0.2], [0.0, 0.2, 0.5, 0.9, 0.1], [0.3, 0.6, 0.8, 0.9, 0.4],
      [0.1, 0.4, 0.6, 0.85, 0.2], [0.0, 0.1, 0.4, 0.8, 0.1]];
    const K = 5, G = 6, LR = 1.5, EPOCHS = 8;
    const soft = th => { const m = Math.max(...th), e = th.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); };
    const acc = (pi, rows) => rows.reduce((a, i) => a + S[i].reduce((b, sv, j) => b + sv * pi[j], 0), 0) / rows.length;
    const theta = [1.2, 1.0, 0.3, -0.8, 0.3];
    const g = rng(20261129);
    const hist = [{ pi: soft(theta) }], used = Array(K).fill(0);
    let first = null;
    for (let e = 0; e < EPOCHS; e++) {
      for (let i = 0; i < 4; i++) {
        const pi = soft(theta), a = [], r = [];
        for (let k = 0; k < G; k++) { let u = g.u(), j = 0; while (j < K - 1 && u > pi[j]) { u -= pi[j]; j++; } a.push(j); r.push(g.u() < S[i][j] ? 1 : 0); }
        const m = r.reduce((x, y) => x + y, 0) / G;
        if (!first) first = { a, r, m, pi };
        a.forEach(j => { used[j]++; });
        for (let k = 0; k < G; k++) for (let j = 0; j < K; j++) theta[j] += LR * (r[k] - m) * ((a[k] === j ? 1 : 0) - pi[j]) / G;
      }
      hist.push({ pi: soft(theta) });
    }
    const TR = [0, 1, 2, 3], TE = [4, 5];
    hist.forEach(h => { h.train = acc(h.pi, TR); h.test = acc(h.pi, TE); });
    // Left: the policy over behaviours. Right: which behaviour solves which question.
    const x0 = 40, yb = 380, unit = 300, bw = 54, pitch = 78;
    const bars = range(K).map(j => bar(s, { x: x0 + j * pitch, y0: yb, w: bw, unit, v: hist[0].pi[j], color: COL.pol, hl: 0.5, label: v => v.toFixed(2), size: 14 }));
    const names = range(K).map(j => wrap(NAMES[j], 9).map((l, k) => s.text(hidden({ x: x0 + j * pitch + bw / 2, y: yb + 20 + k * 17, text: l, size: 13, font: 'sans', color: C.GREY_B, align: 'center' }))));
    const base = s.line(hidden({ x1: x0 - 8, x2: x0 + K * pitch - 16, y1: yb, y2: yb, color: C.GREY_C, width: 1.5 }));
    const piLab = label(s, x0, 34, 'policy π_{θ}: how often each behaviour is used', { size: 15, color: COL.pol });
    const gx = 470, gy = 70, gw = 66, gh = 40;
    const cells = S.map((row, i) => row.map((v, j) => s.cell(hidden({ x: gx + 92 + j * gw, y: gy + i * gh + (i >= 4 ? 24 : 0), w: gw - 4, h: gh - 4, radius: 4, stroke: '#333333', fill: COL.ok, fillOpacity: 0.12 + 0.6 * v, text: v.toFixed(1), font: 'sans', textSize: 14, textColor: C.WHITE }))));
    const qlab = S.map((_, i) => label(s, gx + 80, gy + i * gh + (i >= 4 ? 24 : 0) + 18, i < 4 ? `train Q${i + 1}` : `held-out Q${i + 1}`, { size: 14, align: 'right', color: i < 4 ? C.GREY_A : COL.ref }));
    const colLab = range(K).map(j => label(s, gx + 92 + j * gw + gw / 2 - 2, gy - 14, String.fromCharCode(65 + j), { size: 14, align: 'center' }));
    const gridLab = label(s, gx, 34, 'chance that a behaviour solves a question', { size: 15, color: COL.ok });
    const letters = range(K).map(j => label(s, x0 + j * pitch + bw / 2, yb + 56, String.fromCharCode(65 + j), { size: 14, align: 'center', color: C.GREY_C }));
    const accT = label(s, gx, 352, '', { size: 18, color: C.GREY_A });
    const accH = label(s, gx, 384, '', { size: 18, color: COL.ref });
    const epochT = label(s, gx, 430, '', { size: 16, color: C.GREY_B });
    const samp = range(G).map(k => s.cell(hidden({ x: x0 + k * 62, y: 450, w: 54, h: 34, radius: 6, stroke: COL.samp, text: '', font: 'sans', textSize: 15, textColor: C.GREY_A })));
    const sampLab = label(s, x0 + G * 62 + 6, 467, '', { size: 16, color: COL.base });
    const sampA = range(G).map(k => label(s, x0 + k * 62 + 27, 504, '', { size: 15, color: COL.A, align: 'center' }));
    const showAcc = (t, h, e) => {
      t.set(accT, { text: `train accuracy ${pct(h.train)}` }).set(accH, { text: `held-out accuracy ${pct(h.test)}` }).set(epochT, { text: e === 0 ? 'before training' : `after ${e} pass${e > 1 ? 'es' : ''} over the same 4 questions` });
    };
    const F = first, nR = F.r.reduce((a, b) => a + b, 0);
    s.step(`A toy model chooses among five behaviours, A to E, with the <span class="c-q">probabilities</span> on the left. The grid says how often each behaviour solves each question; “steps + check” (D) is the best on every question, but the model uses it only ${pct(hist[0].pi[3], 0)} of the time. Accuracy is the probability-weighted average of the grid.`, t => {
      t.fadeIn([bars, names, base, piLab, cells.flat(), qlab, colLab, gridLab, letters, accT, accH, epochT]); showAcc(t, hist[0], 0);
    });
    s.step(`Question 1: sample <span class="c-e">${G} answers</span>. Their behaviours are ${F.a.map(j => String.fromCharCode(65 + j)).join(', ')}, and the verifier marks ${nR} of them right. Each gets the advantage reward − ${num(+F.m.toFixed(2))}: <span class="c-h">positive for the right ones</span>, negative for the wrong ones.`, t => {
      t.indicate(qlab[0]);
      F.a.forEach((j, k) => t.set(samp[k], { text: String.fromCharCode(65 + j), stroke: F.r[k] ? COL.ok : COL.bad, textColor: F.r[k] ? COL.ok : COL.bad }).fadeIn(samp[k], { dur: 0.25, delay: k * 0.1 }));
      t.then(0.2).set(sampLab, { text: `group mean ${num(+F.m.toFixed(2))}` }).fadeIn(sampLab);
      F.r.forEach((rv, k) => { const A = rv - F.m; t.set(sampA[k], { text: (A > 0 ? '+' : '−') + Math.abs(A).toFixed(2) }); });
      t.then(0.2).fadeIn(sampA, { lag: 0.05 });
    });
    const L = j => `${String.fromCharCode(65 + j)} (${NAMES[j]})`;
    const gain1 = range(K).reduce((b, j) => (hist[1].pi[j] - hist[0].pi[j] > hist[1].pi[b] - hist[0].pi[b] ? j : b), 0);
    const win = range(K).reduce((b, j) => (hist[EPOCHS].pi[j] > hist[EPOCHS].pi[b] ? j : b), 0);
    const best = 3, nPull = EPOCHS * 4 * G;
    s.step(`One pass over the four training questions moves probability towards the behaviours that were right more often than their group. The biggest gain goes to ${L(gain1)}: from ${pct(hist[0].pi[gain1], 0)} to ${pct(hist[1].pi[gain1], 0)}.`, t => {
      t.fadeOut([samp, sampLab, sampA], { dur: 0.3 });
      range(K).forEach(j => t.to(bars[j], { v: hist[1].pi[j] }, { dur: 1.0 })); showAcc(t, hist[1], 1);
    });
    s.step(`Repeat on the <b>same</b> four questions, ${EPOCHS} passes in all. RLVR revisits its data many times; there is nothing new to memorise in a 0/1 reward, only behaviours to prefer.`, t => {
      for (let e = 2; e <= EPOCHS; e++) { range(K).forEach(j => t.to(bars[j], { v: hist[e].pi[j] }, { dur: 0.45 })); showAcc(t, hist[e], e); t.then(0.1); }
    });
    s.step(`Training accuracy went from ${pct(hist[0].train)} to ${pct(hist[EPOCHS].train)}. The <span class="c-t">held-out questions</span> were never sampled, yet their accuracy went from ${pct(hist[0].test)} to ${pct(hist[EPOCHS].test)}, because the behaviour that was learned, ${L(win)}, works on them too. That is the generalisation the book calls remarkable, in miniature.`, t => {
      t.indicate([accH, qlab[4], qlab[5]]).to(bars[win], { hl: 1 }, { dur: 0.4 });
    });
    if (win !== best) s.step(`Note what was <i>not</i> learned. ${L(best)} is better on every question, but it started at ${pct(hist[0].pi[best], 0)} and was sampled only ${used[best]} times in ${nPull}; ${L(win)} was sampled ${used[win]} times and took over first. RL raises the probability of what the model already does often enough to be rewarded, which fits the book’s remark that reasoning RL needed capable base models (7.2.1). The probability of D is now ${pct(hist[EPOCHS].pi[best], 0)}.`, t => {
      t.indicate([colLab[best], letters[best]]).to(bars[best], { hl: 1 }, { dur: 0.4 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: where the practices act
  function scenePractices() {
    const s = new Scene('#s-practices');
    const COLS = ['choose prompts', 'sample rollouts', 'score', 'loss and update', 'at inference'];
    const cw = 172, gap = 13, x0 = 22, y0 = 40;
    const X = i => x0 + i * (cw + gap);
    const heads = COLS.map((c, i) => s.cell(hidden({ x: X(i), y: y0, w: cw, h: 44, radius: 8, stroke: i === 4 ? C.GREY_C : C.GREY_A, fill: '#222222', fillOpacity: 1, text: (i < 4 ? (i + 1) + ' · ' : '') + c, font: 'sans', textSize: 15, textColor: C.WHITE, dash: i === 4 ? [5, 4] : null })));
    const arrows = range(4).map(i => arrow(s, X(i) + cw + 1, y0 + 22, X(i + 1) - 1, y0 + 22, C.GREY_B, { headSize: 8, width: 2 }));
    const loop = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]); ctx.beginPath();
      ctx.moveTo(X(3) + cw / 2, y0 + 46); ctx.lineTo(X(3) + cw / 2, y0 + 58); ctx.lineTo(X(0) + cw / 2, y0 + 58); ctx.lineTo(X(0) + cw / 2, y0 + 48); ctx.stroke(); ctx.setLineDash([]);
      drawRich(ctx, 'repeat, revisiting the same prompts', (X(0) + X(3) + cw) / 2, y0 + 70, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
    }, { opacity: 0 });
    const P = [
      [0, ['difficulty filter', 'solved 20–80% offline'], COL.ok], [0, ['online filter,', 'curriculum'], COL.ok],
      [1, ['asynchronous,', 'off-policy rollouts'], COL.samp], [1, ['length budget', 'grown in stages'], COL.samp],
      [2, ['format reward', '<think> … </think>'], COL.r], [2, ['language', 'consistency reward'], COL.r], [2, ['length penalty or', 'overlong filter'], COL.r],
      [3, ['KL penalty', 'removed'], COL.kl], [3, ['relaxed clipping', 'ε_{high} > ε_{low}'], COL.kl], [3, ['batch-level', 'normalisation'], COL.A],
      [4, ['parallel samples,', 'vote or selector'], COL.samp], [4, ['thinking on / off,', 'effort level'], COL.cur],
    ];
    const per = [0, 0, 0, 0, 0];
    const chips = P.map(([c, lines, col]) => {
      const y = y0 + 96 + per[c]++ * 92;
      const box = s.cell(hidden({ x: X(c), y, w: cw, h: 72, radius: 8, stroke: col, fill: col, fillOpacity: 0.1, lineWidth: 2 }));
      const tx = lines.map((l, k) => s.text(hidden({ x: X(c) + cw / 2, y: y + 24 + k * 24, text: l, size: 14, font: 'sans', color: k ? C.GREY_A : col, align: 'center' })));
      return [box, tx];
    });
    const KL = chips[7];
    const strike = s.line(hidden({ x1: X(3) + 24, x2: X(3) + cw - 24, y1: y0 + 96 + 24, y2: y0 + 96 + 24, color: COL.bad, width: 2.5, progress: 0 }));
    s.step('One step of RLVR training has four stages, and the trained model has a fifth when it is used. The book’s list of common practices (pp. 110–111) touches every one of them.', t => { t.fadeIn([heads, arrows, loop]); });
    s.step('<b>Choosing prompts.</b> Keep the questions the starting model solves 20–80% of the time, estimated from about 16 samples each, and during training filter or order questions per batch so that each batch keeps teaching.', t => { t.fadeIn([chips[0], chips[1]], { lag: 0.3 }); });
    s.step('<b>Sampling.</b> Completions vary wildly in length, so waiting for the slowest one leaves GPUs idle: training moves to asynchronous rollouts, some of them generated by slightly older weights. The allowed length can be grown in stages, so the model learns to reason within a short budget first.', t => { t.fadeIn([chips[2], chips[3]], { lag: 0.3 }); });
    s.step('<b>Scoring.</b> Next to the 0/1 correctness reward sit small shaping terms: a reward for the <code>&lt;think&gt;</code> format, a reward for not switching language mid-thought, and a penalty for running too long (or simply dropping truncated samples).', t => { t.fadeIn([chips[4], chips[5], chips[6]], { lag: 0.3 }); });
    s.step('<b>The update.</b> Long runs against a verifier that is hard to fool drop the KL penalty. The clip is relaxed upwards so that unlikely good tokens can keep growing. Advantages or losses are normalised over the batch instead of each group.', t => {
      t.fadeIn([chips[7], chips[8], chips[9]], { lag: 0.3 }).then().draw(strike, { dur: 0.4 }).fadeIn(strike, { dur: 0.01 });
      void KL;
    });
    s.step('<b>At inference.</b> Sample several answers in parallel and take the majority, or let a trained scorer choose. And let the user turn thinking on or off, or set its effort, through the system prompt.', t => { t.fadeIn([chips[10], chips[11]], { lag: 0.3 }).to(heads[4], { textColor: C.YELLOW }, { dur: 0.4 }); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: no gradient at 0% or 100%
  function sceneFilter() {
    const s = new Scene('#s-filter');
    const T = RO.train || {};
    const rows = [{ name: 'easy question', k: 16 }, { name: 'medium question', k: 7 }, { name: 'hard question', k: 0 }];
    const G = 16, x0 = 190, dx = 34, ys = [90, 190, 290];
    const order = [1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0];       // which of the medium question's 16 are right (7)
    const right = (r, i) => (r.k === 16 ? 1 : r.k === 0 ? 0 : order[i]);
    const names = rows.map((r, j) => label(s, 20, ys[j], r.name, { size: 16, color: C.GREY_A }));
    const dots = rows.map((r, j) => range(G).map(i => dot(s, { x: x0 + i * dx, y: ys[j], r: 10, color: C.GREY_D })));
    const stats = rows.map((r, j) => label(s, x0 + G * dx + 4, ys[j], '', { size: 15, color: C.GREY_A }));
    const advs = rows.map((r, j) => label(s, x0 - 10, ys[j] + 30, '', { size: 14, color: COL.A }));
    // pass-rate axis with the 20-80% band
    const ax = { x: 190, y: 410, w: 540 }, PX = p => ax.x + p * ax.w;
    const axis = s.custom(ctx => {
      ctx.fillStyle = 'rgba(131,193,103,0.18)'; ctx.fillRect(PX(0.2), ax.y - 22, PX(0.8) - PX(0.2), 44);
      ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(ax.x, ax.y); ctx.lineTo(ax.x + ax.w, ax.y); ctx.stroke();
      for (const p of [0, 0.2, 0.5, 0.8, 1]) { ctx.beginPath(); ctx.moveTo(PX(p), ax.y - 5); ctx.lineTo(PX(p), ax.y + 5); ctx.stroke(); drawRich(ctx, (100 * p) + '%', PX(p), ax.y + 36, { size: 13, font: 'sans', color: C.GREY_B, align: 'center' }); }
      drawRich(ctx, 'pass rate', ax.x - 22, ax.y, { size: 16, font: 'sans', color: C.GREY_B, align: 'right' });
      drawRich(ctx, 'kept', PX(0.5), ax.y - 32, { size: 14, font: 'sans', color: COL.ok, align: 'center' });
    }, { opacity: 0 });
    const marks = rows.map((r, j) => s.cell(hidden({ x: PX(r.k / 16) - 15, y: ax.y - 15, w: 30, h: 30, radius: 15, stroke: r.k === 7 ? COL.ok : COL.bad, fill: r.k === 7 ? '#22361a' : '#3d1a17', fillOpacity: 1, text: ['E', 'M', 'H'][j], font: 'sans', textSize: 15, textColor: C.WHITE })));
    const real = [label(s, 20, 476, '', { size: 16, color: C.GREY_A }), label(s, 20, 504, '', { size: 16, color: C.GREY_A })];

    s.step('Three questions, sixteen sampled completions each, not yet scored. The book’s point is about what happens next.', t => { t.fadeIn([names, dots.flat()]); });
    s.step('Score them. The easy question is solved <span class="c-n">16 times of 16</span>, the hard one <span class="c-bad">0 times</span>, the medium one 7 times.', t => {
      rows.forEach((r, j) => range(G).forEach(i => t.to(dots[j][i], { color: right(r, i) ? COL.ok : COL.bad }, { dur: 0.25, delay: 0.02 * i })));
      t.then(0.1); rows.forEach((r, j) => t.set(stats[j], { text: `${r.k} / 16` }).fadeIn(stats[j]));
    });
    s.step('Advantages are rewards minus the group mean. For the easy question the mean is 1 and every advantage is 0; for the hard one the mean is 0 and every advantage is 0 again. Only the medium question has <span class="c-h">non-zero advantages</span>: +0.56 for its right answers, −0.44 for its wrong ones.', t => {
      t.set(advs[0], { text: 'mean 1 · every A = 0' }).set(advs[1], { text: 'mean 0.44 · A = +0.56 right, −0.44 wrong' }).set(advs[2], { text: 'mean 0 · every A = 0' });
      t.fadeIn(advs, { lag: 0.3 });
    });
    s.step('The policy gradient is a sum of advantage × gradient of log-probability. Two of the three questions contribute exactly zero: their 32 completions cost as much to generate as the medium question’s 16 and teach nothing.', t => {
      t.to([dots[0], dots[2]].flat(), { opacity: 0.3 }, { dur: 0.6 }).indicate(names[1]);
    });
    s.step('Hence offline difficulty filtering: estimate each question’s pass rate from about 16 samples before training, and keep only the questions in the 20–80% band. The medium one stays; the other two are dropped.', t => {
      t.fadeIn(axis).fadeIn(marks, { lag: 0.2 });
    });
    if (T.prompts) s.step(`On real data: for Qwen3-0.6B, ${pct(T.frac_all)} of GSM8K’s ${T.prompts.toLocaleString('en-US')} training questions are solved in all 100 samples and ${pct(T.frac_zero)} in none; only ${pct(T.frac_band100)} lie in the band. Unfiltered, ${pct(T.groups['16'].no_signal_measured)} of groups of 16 would carry no signal.`, t => {
      t.set(real[0], { text: `GSM8K train, Qwen3-0.6B: ${pct(T.frac_all)} always solved · ${pct(T.frac_zero)} never · ${pct(T.frac_band100)} in the 20–80% band` });
      t.set(real[1], { text: `groups of 16 with no signal, unfiltered: ${pct(T.groups['16'].no_signal_measured)}` });
      t.fadeIn(real, { lag: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: majority vote on real rollouts
  function sceneVote() {
    const s = new Scene('#s-vote');
    const VE = RO.vote_examples || {}, SC = RO.scaling || {};
    const A = VE.rescued, B = VE.fooled;
    if (!A || !B) throw new Error('vote examples missing from CH07');
    const qLines = range(3).map(i => label(s, 30, 30 + i * 24, '', { size: 16, color: C.GREY_A }));
    const goldT = label(s, 30, 112, '', { size: 16, color: COL.ref });
    const cw = 104, ch = 40, gx = 30, gy = 140;
    const chips = range(16).map(i => s.cell(hidden({ x: gx + (i % 8) * (cw + 10), y: gy + Math.floor(i / 8) * (ch + 10), w: cw, h: ch, radius: 6, stroke: COL.samp, text: '', font: 'mono', textSize: 17, textColor: C.GREY_A })));
    const tallyY = 280, unitW = 46;
    const MAXA = 5;
    const tLab = range(MAXA).map(i => label(s, 120, tallyY + i * 36, '', { size: 17, color: C.GREY_A, align: 'right', font: 'mono' }));
    const tBar = range(MAXA).map(i => s.custom((ctx, p) => { ctx.fillStyle = p.color; ctx.globalAlpha *= 0.75; ctx.fillRect(132, tallyY + i * 36 - 12, p.v * unitW, 24); ctx.globalAlpha /= 0.75; drawRich(ctx, String(Math.round(p.v)), 140 + p.v * unitW, tallyY + i * 36, { size: 15, font: 'sans', color: p.color }); }, { v: 0, color: C.GREY_C, opacity: 0 }));
    const verdict = label(s, 560, tallyY + 10, '', { size: 18, color: COL.ok });
    const verdict2 = label(s, 560, tallyY + 42, '', { size: 16, color: C.GREY_A });
    const verdict3 = label(s, 560, tallyY + 72, '', { size: 16, color: C.GREY_A });
    const foot = label(s, 30, 500, '', { size: 16, color: C.GREY_A });
    const close = (a, b) => a !== null && Math.abs(a - b) < 1e-6;
    function tally(E) {
      const c = new Map(); E.answers.forEach(a => { if (a !== null) c.set(a, (c.get(a) || 0) + 1); });
      return [...c.entries()].sort((x, y) => y[1] - x[1] || x[0] - y[0]).slice(0, MAXA);
    }
    function show(t, E) {
      wrap(E.prompt, 92).slice(0, 3).forEach((l, i) => t.set(qLines[i], { text: l }));
      t.set(goldT, { text: `reference answer ${num(E.gold)}` });
      E.answers.forEach((a, i) => t.set(chips[i], { text: a === null ? '—' : num(a), stroke: COL.samp, textColor: C.GREY_A }));
      t.fadeIn([qLines, goldT]).fadeIn(chips, { lag: 0.04, dur: 0.25 });
    }
    function colour(t, E) {
      E.answers.forEach((a, i) => t.to(chips[i], { stroke: close(a, E.gold) ? COL.ok : COL.bad, textColor: close(a, E.gold) ? COL.ok : COL.bad }, { dur: 0.25, delay: i * 0.03 }));
    }
    function votes(t, E) {
      const T = tally(E);
      T.forEach(([a, n], i) => { t.set(tLab[i], { text: num(a), color: close(a, E.gold) ? COL.ok : COL.bad }).set(tBar[i], { v: 0, color: close(a, E.gold) ? COL.ok : COL.bad }); t.fadeIn([tLab[i], tBar[i]], { dur: 0.2 }).to(tBar[i], { v: n }, { dur: 0.7 }); });
      return T;
    }
    const TA = tally(A), TB = tally(B);
    s.step(`A GSM8K test question and sixteen of Qwen3-0.6B’s completions to it, each reduced to its <span class="c-e">final answer</span>. Over all 100 samples this question is answered correctly ${A.rate100} times: one sample is close to a coin flip.`, t => show(t, A));
    s.step(`Check them against the <span class="c-t">reference</span>, ${num(A.gold)}: ${A.right16} of the 16 are right. The wrong ones disagree with each other: ${TA.filter(x => !close(x[0], A.gold)).map(x => num(x[0])).join(', ')}.`, t => colour(t, A));
    s.step(`Count the votes. ${num(TA[0][0])} has ${TA[0][1]}, the runner-up ${TA[1][1]}. The majority is right, so answering with the most common of 16 answers turns a coin flip into a correct answer. This is the naive parallel scaling of p. 111.`, t => {
      votes(t, A); t.then(0.2).set(verdict, { text: `majority: ${num(TA[0][0])} ✓`, color: COL.ok }).fadeIn(verdict);
    });
    s.step(`A second question, reference ${num(B.gold)}. The model is right on ${B.rate100} of 100 samples, and ${B.right16} of these 16.`, t => {
      t.fadeOut([qLines, goldT, chips, tLab, tBar, verdict], { dur: 0.3 }).then(); show(t, B); t.then(0.3); colour(t, B);
    });
    s.step(`This time the most common answer is a wrong one: ${num(TB[0][0])} gets ${TB[0][1]} votes against ${TB.find(x => close(x[0], B.gold))[1]} for ${num(B.gold)}. Wrong answers can agree with each other when they make the same mistake. The vote fails, although the right answer is right there among the samples.`, t => {
      votes(t, B); t.then(0.2).set(verdict, { text: `majority: ${num(TB[0][0])} ✗`, color: COL.bad }).fadeIn(verdict);
      t.set(verdict2, { text: `any sample right? yes, ${B.right16} of 16` }).fadeIn(verdict2);
      t.set(verdict3, { text: 'a trained selector could still pick it' }).fadeIn(verdict3);
    });
    if (SC.maj) s.step(`Over all 1,319 test questions: one sample is right ${pct(SC.pass[0])} of the time, the majority of 16 ${pct(SC.maj[4])}, and some sample among the 16 ${pct(SC.pass[4])}. The gap between the last two is what a selector trained to pick the right answer could recover.`, t => {
      t.set(foot, { text: `GSM8K test, N = 16:  one sample ${pct(SC.pass[0])}  ·  majority vote ${pct(SC.maj[4])}  ·  pass@16 ${pct(SC.pass[4])}` }).fadeIn(foot);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch07]', fn.name, e); } };
  [sceneScore, sceneVerify, sceneTests, sceneLoop, sceneCycle, scenePractices, sceneFilter, sceneVote].forEach(run);
})();
