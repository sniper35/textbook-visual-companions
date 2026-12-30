/* Lambert, RLHF, Chapter 2 (A tiny history of RLHF) — scenes. Interactive and measured figures are in ch02-widgets.js. */
(function () {
  'use strict';
  const { Scene, C, drawRich, arrowTo } = Companion;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const sg2 = v => (v < -0.004 ? '−' : '+') + Math.abs(v).toFixed(2);
  const f3 = v => (v < -0.0004 ? '−' : '') + Math.abs(v).toFixed(3);
  const sig = z => 1 / (1 + Math.exp(-z));

  // The book's colour key, one meaning per colour for every page of this book.
  const COL = { policy: C.BLUE, frozen: C.TEAL, reward: C.GOLD, adv: C.ORANGE, value: C.MAROON_A, kl: C.PURPLE_A,
    chosen: C.GREEN, rejected: C.RED, sample: C.PINK, now: C.YELLOW, grey: C.GREY_C };

  // A box with up to three centred lines of text. Returns [frame, ...lines] so it fades as one.
  function box(s, o) {
    const fr = s.cell(hidden({ x: o.x, y: o.y, w: o.w, h: o.h, radius: o.radius ?? 8, stroke: o.color || C.GREY_B, lineWidth: o.lw || 1.6,
      fill: o.color || C.GREY_B, fillOpacity: o.fill ?? 0, dash: o.dash || null }));
    const lines = [].concat(o.text || []), lh = o.lh || 19, size = o.size || 15;
    const y0 = o.y + o.h / 2 - (lines.length - 1) * lh / 2;
    const txt = lines.map((t, i) => s.text(hidden({ x: o.x + o.w / 2, y: y0 + i * lh, text: t, size: i === 0 && o.bold ? size + 1 : size,
      font: o.font || 'sans', color: o.textColor || (i === 0 ? C.WHITE : C.GREY_A), align: 'center', bold: !!(o.bold && i === 0) })));
    return [fr, ...txt];
  }
  // An arrow drawn by a custom object, so it can carry a label and a dash.
  function arrow(s, o) {
    return s.custom((ctx, p) => {
      if (o.dash) ctx.setLineDash(o.dash);
      const x2 = o.x1 + (o.x2 - o.x1) * p.u, y2 = o.y1 + (o.y2 - o.y1) * p.u;
      if (p.u > 0.02) arrowTo(ctx, o.x1, o.y1, x2, y2, p.color, o.w || 2.2, 9);
      ctx.setLineDash([]);
      if (o.label && p.u > 0.6) drawRich(ctx, o.label, o.lx, o.ly, { size: o.size || 14, font: 'sans', color: o.labelColor || p.color, align: o.align || 'center' });
    }, { u: 1, opacity: 0, color: o.color || C.GREY_B });
  }
  const dot = (s, p) => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.fill(); },
    Object.assign({ x: 0, y: 0, r: 7, opacity: 0, color: C.WHITE }, p));

  // ------------------------------------------------------------------ scene 1: Figure 2, built era by era
  function sceneTimeline() {
    const s = new Scene('#s-timeline', { poster: 5 });
    const AX = 300;
    const X = y => (y < 2012 ? 70 + (y - 2008) * 30 : 190 + (y - 2017) * 76.8);
    const axis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 2.5; ctx.beginPath();
      ctx.moveTo(44, AX); ctx.lineTo(112, AX); ctx.lineTo(122, AX - 12); ctx.lineTo(134, AX + 12); ctx.lineTo(144, AX); ctx.lineTo(934, AX); ctx.stroke();
      ctx.lineWidth = 1.5;
      for (const yr of [2008, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]) {
        ctx.beginPath(); ctx.moveTo(X(yr), AX - 6); ctx.lineTo(X(yr), AX + 6); ctx.stroke();
        drawRich(ctx, String(yr), X(yr), AX + 20, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
      }
    }, { opacity: 0 });
    const eras = [
      { x0: 40, x1: X(2018.5), name: 'RL on preferences', sig: 'people judge an agent’s actions', a: 0.16 },
      { x0: X(2018.5) + 4, x1: X(2022.6), name: 'Early RLHF on language models', sig: 'people compare pieces of text', a: 0.11 },
      { x0: X(2022.6) + 4, x1: 936, name: 'The ChatGPT era', sig: 'people, AI judges, answer checkers', a: 0.16 },
    ];
    const band = eras.map(e => s.cell(hidden({ x: e.x0, y: AX - 34, w: e.x1 - e.x0, h: 68, radius: 10, fill: C.GREY_B, fillOpacity: e.a, stroke: null, lineWidth: 0 })));
    eras.forEach(e => { e.cx = (e.x0 + e.x1) / 2; });
    const eraName = eras.map(e => s.text(hidden({ x: e.cx, y: 460, text: e.name, size: 17, font: 'sans', color: C.WHITE, align: 'center', bold: true })));
    const eraSig = eras.map(e => s.text(hidden({ x: e.cx, y: 492, text: e.sig, size: 15, font: 'sans', color: COL.reward, align: 'center' })));
    const LV = { u1: 240, u2: 207, u3: 174, d1: 372, d2: 404 };
    const ev = [
      ['TAMER', 2008.6, 'u1', 0], ['Christiano et al.', 2017.45, 'u1', 0],
      ['Ziegler et al.', 2019.67, 'u1', 1], ['Learning to summarize', 2020.67, 'u2', 1], ['InstructGPT', 2022.17, 'u3', 1],
      ['ChatGPT', 2022.91, 'u1', 2], ['Constitutional AI', 2022.96, 'd2', 2], ['DPO', 2023.41, 'u2', 2], ['Llama 2', 2023.55, 'd1', 2],
      ['OpenAI o1', 2024.70, 'u1', 2], ['DeepSeek R1', 2025.05, 'd1', 2],
    ].map(([name, y, lv, era]) => {
      const x = X(y), ly = LV[lv], up = lv[0] === 'u';
      const stem = s.line(hidden({ x1: x, x2: x, y1: AX + (up ? -8 : Math.abs(x - X(Math.round(y))) < 16 ? 30 : 8), y2: ly + (up ? 10 : -10), color: C.GREY_C, width: 1.4 }));
      const d = dot(s, { x, y: AX, r: 7 }); d.z = 2;
      const lab = s.text(hidden({ x, y: ly, text: name, size: 15, font: 'sans', color: C.GREY_A, align: 'center' }));
      return { name, era, all: [stem, d, lab], d, lab };
    });
    const of = k => ev.filter(e => e.era === k);
    const gap = s.text(hidden({ x: 130, y: AX + 20, text: '9 years', size: 13, font: 'sans', color: C.GREY_C, align: 'center' }));

    s.step('The book’s Figure 2 as an axis. It jumps from 2008 to 2017: almost nothing on this path happened in between, then everything happened in about eight years.', t => {
      t.fadeIn([axis, gap]);
    });
    s.step('<b>2008 to 2018, RL on preferences.</b> TAMER (2008) learns from a person pressing a key to score each action of an agent. Christiano et al. (2017) ask the person to compare two short clips of the agent instead. Neither involves language.', t => {
      t.fadeIn(band[0]).then(0.1).fadeIn(of(0).map(e => e.all), { lag: 0.25 }).then(0.1).fadeIn(eraName[0]);
    });
    s.step('<b>2019 to 2022, the same recipe on language models.</b> Ziegler et al. (2019) fine-tune GPT-2 on human comparisons, Stiennon et al. (2020) do it for summaries, and InstructGPT (March 2022) applies it to following instructions.', t => {
      t.fadeIn(band[1]).then(0.1).fadeIn(of(1).map(e => e.all), { lag: 0.25 }).then(0.1).fadeIn(eraName[1]);
    });
    s.step('<b>From November 2022, the ChatGPT era.</b> ChatGPT ships with the InstructGPT recipe. Constitutional AI replaces many human labels with a model’s, DPO removes the RL step, and Llama 2 publishes a full open recipe.', t => {
      t.fadeIn(band[2]).then(0.1).fadeIn(of(2).slice(0, 4).map(e => e.all), { lag: 0.25 }).then(0.1).fadeIn(eraName[2]);
    });
    s.step('The figure ends with OpenAI o1 (September 2024) and DeepSeek R1 (January 2025): reasoning models trained with RL on answers that a program can check. That is where Chapter 7 picks up.', t => {
      t.fadeIn(of(2).slice(4).map(e => e.all), { lag: 0.3 }).then(0.1).indicate(of(2).slice(4).map(e => e.lab));
    });
    s.step('One thing changes from era to era: who supplies the signal. First a person judging a robot or game agent, then people comparing texts, now a mix of people, AI judges and programs that check answers.', t => {
      t.fadeIn(eraSig, { lag: 0.3 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: TAMER and COACH
  function sceneTamer() {
    const VAR = { 'Ĥ': COL.reward, h: COL.reward, 'θ': COL.policy, 'π': COL.policy, f: COL.adv, 'α': COL.kl, a: COL.now };
    const s = new Scene('#s-tamer', { code: { title: 'Two uses of one key press', lang: 'py', vars: VAR, lines: [
      ['1', '# TAMER (Knox and Stone, 2008)'],
      ['2', 'a ← argmax_b Ĥ(s, b)'],
      ['3', 'h ← trainer’s key: +1 or −1'],
      ['4', 'Ĥ(s, a) ← Ĥ(s, a) + α (h − Ĥ(s, a))'],
      ['5', '# COACH (MacGlashan et al., 2017)'],
      ['6', 'a ~ π(·|s) = softmax θ(s, ·)'],
      ['7', 'f ← trainer’s key: +1 or −1'],
      ['8', 'θ(s, ·) ← θ(s, ·) + α f ∇log π(a|s)'],
    ] } });
    const al = 0.5, cx0 = 110, cw = 130, cy = 110, ch = 80;
    const CX = k => cx0 + (k - 0.5) * cw;                         // states 1..5
    const cells = range(5).map(k => s.cell(hidden({ x: cx0 + k * cw, y: cy, w: cw, h: ch, stroke: k === 4 ? COL.chosen : C.GREY_C, lineWidth: k === 4 ? 2.4 : 1.4 })));
    const nums = range(5).map(k => s.text(hidden({ x: cx0 + k * cw + 10, y: cy + 14, text: String(k + 1), size: 13, font: 'sans', color: C.GREY_C })));
    const goal = s.text(hidden({ x: CX(5), y: cy - 16, text: 'goal', size: 17, font: 'sans', color: COL.chosen, align: 'center', bold: true }));
    const agent = dot(s, { x: CX(2), y: cy + ch / 2, r: 17, color: COL.now }); agent.z = 3;
    const step = s.custom((ctx, p) => { if (p.u > 0.02) arrowTo(ctx, p.x1, p.y, p.x1 + (p.x2 - p.x1) * p.u, p.y, COL.now, 3, 11); }, { x1: 0, x2: 0, y: cy + ch + 18, u: 0, opacity: 0 });
    const trainer = box(s, { x: 790, y: cy, w: 140, h: ch, text: ['trainer', 'presses + or −'], size: 15 });
    const key = s.text(hidden({ x: 860, y: cy + ch + 40, text: '+1', size: 34, font: 'sans', color: COL.reward, align: 'center', bold: true }));
    const head = s.text(hidden({ x: 470, y: 262, text: 'TAMER’s table: Ĥ(s, a), its prediction of the trainer’s key press', size: 16, font: 'sans', color: COL.reward, align: 'center' }));
    const rowY = { L: 285, R: 340 };
    const tbl = { L: [], R: [] };
    for (const d of ['L', 'R']) for (let k = 1; k <= 4; k++) tbl[d].push(s.cell(hidden({ x: CX(k) - 45, y: rowY[d], w: 90, h: 44, text: '0', font: 'sans', textSize: 17, textColor: COL.reward, stroke: C.GREY_D })));
    const rowLab = ['L', 'R'].map(d => s.text(hidden({ x: cx0 - 12, y: rowY[d] + 22, text: d === 'L' ? '←' : '→', size: 22, font: 'sans', color: C.GREY_A, align: 'right' })));
    const piRow = range(4).map(k => s.text(hidden({ x: CX(k + 1), y: 420, text: '0.50', size: 17, font: 'sans', color: COL.policy, align: 'center' })));
    const piLab = s.text(hidden({ x: cx0 - 12, y: 420, text: 'π(→|s)', size: 17, color: COL.policy, align: 'right' }));
    const note = s.text(hidden({ x: 470, y: 485, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const H = { L: [0, 0, 0, 0], R: [0, 0, 0, 0] };
    let pos = 2;
    const move = (t, to) => {
      t.set(step, { x1: CX(pos) + (to > pos ? 22 : -22), x2: CX(to) + (to > pos ? -22 : 22), u: 0, opacity: 1 }).to(step, { u: 1 }, { dur: 0.35 }).then();
      t.to(agent, { x: CX(to) }, { dur: 0.5 }).fadeOut(step, { dur: 0.3 });
      pos = to;
    };
    const press = (t, v, color) => t.set(key, { text: v > 0 ? '+1' : '−1', color }).fadeIn(key, { dur: 0.2 }).indicate(trainer[0], { dur: 0.5, color });
    const fmt = v => (Math.abs(v) < 1e-9 ? '0' : f2(v));

    s.step('A corridor of five cells with the goal on the right. The agent knows nothing about the goal. A trainer watches and presses + or − after each move. TAMER keeps a table <span class="c-r">Ĥ(<i>s</i>, <i>a</i>)</span>: its prediction of the key the trainer will press for action <i>a</i> in cell <i>s</i>.',
      { hl: ['1'], tok: [], watch: { 'α': al } }, t => {
        t.fadeIn([cells, nums, goal, agent, trainer, head, tbl.L, tbl.R, rowLab]);
      });
    const tamer = [[2, 'L', -1, 'All predictions are 0, a tie, and the agent happens to step left.'], [1, 'R', 1, 'In cell 1 both predictions are 0 again. It steps right.'],
      [2, 'R', 1, 'Back in cell 2, ← now predicts −0.50 and → predicts 0, so greedy picks →.'], [3, 'R', 1, 'Cell 3 is a tie; it steps right.'], [4, 'R', 1, 'Cell 4 likewise, and the agent reaches the goal.']];
    tamer.forEach(([st, d, h, why], i) => {
      const old = H[d][st - 1], nw = old + al * (h - old);
      s.step(`<b>Move ${i + 1}.</b> ${why} The trainer presses <span class="c-r">${h > 0 ? '+1' : '−1'}</span>, and the prediction moves half way to it: ${fmt(old)} + 0.5 × (${h > 0 ? '1' : '−1'} − ${fmt(old)}) = <span class="c-r">${fmt(nw)}</span>.`,
        { hl: ['2'], tok: ['a', 'Ĥ'], watch: { 'α': al, s: st, a: d === 'L' ? '←' : '→' }, trace: '' }, t => {
          t.indicate(tbl[d][st - 1], { dur: 0.5 }).then(0.1);
          move(t, d === 'L' ? st - 1 : st + 1);
          t.mark();
          t.hl(['3']).tok(['h']).watch({ 'α': al, s: st, a: d === 'L' ? '←' : '→', h: h > 0 ? '+1' : '−1' });
          press(t, h, COL.reward); t.mark();
          t.hl(['4']).tok(['Ĥ', 'h', 'α']).trace(`${s.v('Ĥ', 'Ĥ(' + st + ', ' + (d === 'L' ? '←' : '→') + ')')} ← ${s.v('Ĥ', fmt(old))} + ${s.v('α', '0.5')} (${s.v('h', h > 0 ? '1' : '−1')} − ${s.v('Ĥ', fmt(old))}) = ${s.v('Ĥ', fmt(nw))}`);
          t.set(tbl[d][st - 1], { text: fmt(nw) }).indicate(tbl[d][st - 1], { color: COL.reward }).then(0.2).fadeOut(key, { dur: 0.3 });
        });
      H[d][st - 1] = nw;
    });
    s.step('TAMER acts greedily on the predicted key press, one move ahead, with no discounting and no return. The idea is that the trainer’s judgement already accounts for where a move leads. What it learns is a model of the trainer, which is a reward model.',
      { hl: ['2', '3', '4'], tok: ['Ĥ'], trace: '' }, t => {
        t.set(note, { text: 'the key press is a label: a reward to predict' }).fadeIn(note).indicate(tbl.R);
      });
    // COACH
    const th = [[0, 0], [0, 0], [0, 0], [0, 0]];                  // theta(s, [L, R]) for s = 1..4
    const piR = k => sig(th[k][1] - th[k][0]);
    s.step('COACH uses the same key press differently. Now the agent has a policy: preferences <span class="c-q">θ(<i>s</i>, ·)</span> turned into probabilities by a soft-max, so in every cell it starts at <span class="c-q">π(→|<i>s</i>)</span> = 0.50.',
      { hl: ['5', '6'], tok: ['θ', 'π'], watch: { 'α': al }, trace: '' }, t => {
        t.fadeOut(note, { dur: 0.3 }).to(agent, { x: CX(2) }, { dur: 0.5 });
        t.to(head, { opacity: 0 }, { dur: 0.25 }).then().set(head, { text: 'COACH’s table: θ(s, a), the policy’s preferences', color: COL.policy }).fadeIn(head, { dur: 0.3 });
        for (const d of ['L', 'R']) t.set(tbl[d], { text: '0', textColor: COL.policy });
        t.fadeIn([piRow, piLab]);
      });
    pos = 2;
    const coach = [[2, 'R', 1], [3, 'L', -1], [2, 'R', 1]];
    coach.forEach(([st, d, f], i) => {
      const k = st - 1, p = d === 'R' ? piR(k) : 1 - piR(k), j = d === 'R' ? 1 : 0;
      const old = th[k].slice();
      th[k][j] += al * f * (1 - p); th[k][1 - j] -= al * f * (1 - p);   // the other action's probability is 1 - p
      const p1 = piR(k);
      const cap = i === 0 ? `<b>Move 1.</b> In cell 2 the agent samples → (probability 0.50). The trainer presses <span class="c-h">+1</span>. COACH treats it as the <span class="c-h">advantage</span>: → gains 0.5 × 1 × (1 − 0.50) = 0.25, ← loses the same, and <span class="c-q">π(→|2)</span> rises to ${p1.toFixed(2)}.`
        : i === 1 ? `<b>Move 2.</b> In cell 3 it samples ← and the trainer presses <span class="c-h">−1</span>. A negative advantage lowers the action taken: ← loses 0.25, → gains 0.25, and π(→|3) becomes ${p1.toFixed(2)}.`
          : `<b>Move 3.</b> Back in cell 2 it samples → again (probability ${p.toFixed(2)}) and gets <span class="c-h">+1</span>. The step is smaller now, 0.5 × (1 − ${p.toFixed(2)}) = ${(al * (1 - p)).toFixed(2)}, because → was already likely. π(→|2) = ${p1.toFixed(2)}.`;
      s.step(cap, { hl: ['6'], tok: ['a', 'π'], watch: { 'α': al, s: st, a: d === 'L' ? '←' : '→' }, trace: '' }, t => {
        move(t, d === 'L' ? st - 1 : st + 1);
        t.mark();
        t.hl(['7']).tok(['f']).watch({ 'α': al, s: st, a: d === 'L' ? '←' : '→', f: f > 0 ? '+1' : '−1' });
        press(t, f, COL.adv); t.mark();
        t.hl(['8']).tok(['θ', 'f', 'α', 'π']).trace(`${s.v('θ', 'θ(' + st + ', ' + (d === 'L' ? '←' : '→') + ')')} += ${s.v('α', '0.5')} × ${s.v('f', f > 0 ? '1' : '−1')} × (1 − ${s.v('π', p.toFixed(2))}) = ${s.v('θ', sg2(th[k][j] - old[j]))}`);
        t.set(tbl.L[k], { text: fmt(th[k][0]) }).set(tbl.R[k], { text: fmt(th[k][1]) }).indicate([tbl.L[k], tbl.R[k]], { color: COL.adv });
        t.then(0.1).set(piRow[k], { text: p1.toFixed(2) }).indicate(piRow[k], { color: COL.policy }).then(0.2).fadeOut(key, { dur: 0.3 });
      });
    });
    s.step('The same +1 played two roles. In TAMER it is a <span class="c-r">reward</span> that a model learns to predict. In COACH it is the <span class="c-h">advantage</span> that multiplies ∇log π, the form every policy-gradient method in this book takes. MacGlashan et al. argue the second reading fits people better: trainers praise improvement and go quiet once behaviour is good.',
      { hl: ['4', '8'], tok: ['h', 'f'], trace: '' }, t => {
        t.set(note, { text: 'TAMER: + is a reward to predict       COACH: + is an advantage to follow' }).fadeIn(note);
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: Christiano et al. (2017), Figure 3 and one comparison
  function sceneLoop() {
    const VAR = { 'r̂': COL.reward, 'S_a': COL.reward, 'S_b': COL.reward, 'μ': COL.chosen, P: C.GREY_A, lr: COL.kl, 'σ_a': COL.sample, 'σ_b': COL.sample };
    const s = new Scene('#s-loop', { code: { title: 'Reward from comparisons (Christiano et al., 2017)', lang: 'py', vars: VAR, lines: [
      ['1', 'σ_a, σ_b ← two short clips of the agent'],
      ['2', 'μ ← 1 if human prefers σ_a, 0 if σ_b, ½ if equal'],
      ['3', 'S_a ← Σ r̂(o, act) over σ_a;  S_b likewise'],
      ['4', 'P ← exp S_a / (exp S_a + exp S_b)'],
      ['5', 'loss ← −[μ log P + (1 − μ) log(1 − P)]'],
      ['6', 'r̂ ← r̂ − lr · ∂loss/∂r̂'],
      ['7', 'agent: maximise Σ r̂ (A2C or TRPO)'],
    ] } });
    const RP = box(s, { x: 140, y: 40, w: 210, h: 62, text: ['Reward predictor', '(trained asynchronously)'], size: 15, color: COL.reward, textColor: C.WHITE });
    RP[2].p0.color = RP[2].cur.color = C.GREY_C; RP[2].p0.size = RP[2].cur.size = 13;
    const HU = box(s, { x: 410, y: 46, w: 100, h: 50, text: 'human', size: 16, color: COL.chosen });
    const RL = box(s, { x: 30, y: 330, w: 180, h: 60, text: 'RL algorithm', size: 16, color: COL.policy });
    const EN = box(s, { x: 290, y: 330, w: 180, h: 60, text: 'Environment', size: 16 });
    const aAct = arrow(s, { x1: 210, y1: 350, x2: 290, y2: 350, label: 'action', lx: 250, ly: 316, size: 13 });
    const aObs = arrow(s, { x1: 290, y1: 372, x2: 210, y2: 372, label: 'observation', lx: 250, ly: 408, size: 13 });
    const aTraj = arrow(s, { x1: 400, y1: 330, x2: 318, y2: 104, label: 'trajectories', lx: 400, ly: 220, size: 13, align: 'left' });
    const aCmp = arrow(s, { x1: 410, y1: 71, x2: 352, y2: 71, dash: [5, 4], color: COL.chosen, label: '', lx: 0, ly: 0 });
    const aPred = arrow(s, { x1: 172, y1: 104, x2: 110, y2: 330, label: 'predicted r̂', lx: 132, ly: 215, size: 13, align: 'right', color: COL.reward });
    const diagram = [RP, HU, RL, EN, aAct, aObs, aTraj, aCmp, aPred];
    // The comparison, on the right.
    const ra = [0.2, 0.5, -0.1, 0.4], rb = [0.1, -0.3, 0.2, 0.0], lr = 0.5;
    const Sa = ra.reduce((p, v) => p + v, 0), Sb = rb.reduce((p, v) => p + v, 0), P = sig(Sa - Sb), loss = -Math.log(1 - P);
    const X0 = 600, pitch = 62, rowY = [175, 250];
    const clip = [ra, rb].map((r, i) => range(4).map(k => s.cell(hidden({ x: X0 + k * pitch, y: rowY[i], w: 56, h: 44, text: '', font: 'sans', textSize: 16, textColor: COL.reward, stroke: COL.sample }))));
    const clipLab = ['σ_{a}', 'σ_{b}'].map((t, i) => s.text(hidden({ x: X0 - 14, y: rowY[i] + 22, text: t, size: 22, color: COL.sample, align: 'right' })));
    const sum = [0, 1].map(i => s.text(hidden({ x: X0 + 4 * pitch + 2, y: rowY[i] + 22, text: '', size: 16, font: 'sans', color: COL.reward })));
    const stepLab = s.text(hidden({ x: X0 + 2 * pitch - 3, y: rowY[0] - 18, text: 'four steps of play per clip', size: 13, font: 'sans', color: C.GREY_C, align: 'center' }));
    const choice = s.text(hidden({ x: 760, y: 128, text: 'human: clip b is better, μ = 0', size: 16, font: 'sans', color: COL.chosen, align: 'center' }));
    const lines = [330, 365, 400, 440].map(y => s.text(hidden({ x: 560, y, text: '', size: 16, font: 'sans', color: C.GREY_A })));

    s.step('The loop of Christiano et al. (2017), the book’s Figure 3. The RL algorithm plays in the environment. Short clips of its trajectories go to a human, who says which of two is better. A reward predictor learns from those answers, and the agent is trained on the predictor’s reward.',
      { hl: [], tok: [] }, t => {
        t.fadeIn(diagram.flat(), { lag: 0.02 });
      });
    s.step('The agent acts and observes as in any RL problem (Atari games and MuJoCo robots in the paper). It never sees a score from the game. Its only reward is <span class="c-r">r̂</span>, the predictor’s guess.',
      { hl: ['7'], tok: ['r̂'] }, t => {
        t.set(aAct, { u: 0 }).set(aObs, { u: 0 }).to(aAct, { u: 1 }, { dur: 0.5 }).then().to(aObs, { u: 1 }, { dur: 0.5 }).then().indicate(RL[0]).pulse(aPred, { color: COL.now }, { dur: 0.8 });
      });
    s.step('Two clips are cut from recent trajectories, <span class="c-e">σ<sub>a</sub></span> and <span class="c-e">σ<sub>b</sub></span>, a second or two of play each. Here each clip has four steps.',
      { hl: ['1'], tok: ['σ_a', 'σ_b'], watch: {} }, t => {
        t.pulse(aTraj, { color: COL.sample }, { dur: 0.7 }).then(0.1).fadeIn([clip.flat(), clipLab, stepLab], { lag: 0.02 });
      });
    s.step('The human watches both and prefers <span class="c-n">clip b</span>, so the label is <span class="c-n">μ</span> = 0. A comparison asks only which is better: no number on any scale.',
      { hl: ['2'], tok: ['μ', 'σ_a', 'σ_b'], watch: { 'μ': 0 } }, t => {
        t.pulse(aCmp, { color: COL.now }, { dur: 0.7 }).fadeIn(choice);
        t.to(clip[1], { stroke: COL.chosen }, { dur: 0.4 }).to(clip[0], { stroke: COL.rejected }, { dur: 0.4 }).to(clipLab[1], { color: COL.chosen }).to(clipLab[0], { color: COL.rejected });
      });
    s.step(`The predictor scores every step of both clips and adds them up: <span class="c-r">S<sub>a</sub> = ${f2(Sa)}</span>, <span class="c-r">S<sub>b</sub> = ${f2(Sb)}</span>. It currently thinks clip a is better.`,
      { hl: ['3'], tok: ['S_a', 'S_b', 'r̂'], watch: { 'μ': 0, S_a: f2(Sa), S_b: f2(Sb) } }, t => {
        range(4).forEach(k => { t.set(clip[0][k], { text: f2(ra[k]) }).set(clip[1][k], { text: f2(rb[k]) }); });
        t.indicate(clip.flat(), { lag: 0.04, color: COL.reward }).then(0.1).set(sum[0], { text: 'S_{a} = ' + f2(Sa) }).set(sum[1], { text: 'S_{b} = ' + f2(Sb) }).fadeIn(sum);
      });
    s.step(`The Bradley–Terry model turns the two sums into a probability: P(a ≻ b) = e<sup>${f2(Sa)}</sup> / (e<sup>${f2(Sa)}</sup> + e<sup>${f2(Sb)}</sup>) = σ(${f2(Sa - Sb)}) = ${f3(P)}. The predictor gives the human’s answer only ${f3(1 - P)}.`,
      { hl: ['4'], tok: ['P', 'S_a', 'S_b'], watch: { 'μ': 0, S_a: f2(Sa), S_b: f2(Sb), P: f3(P) } }, t => {
        t.set(lines[0], { text: `P(a ≻ b) = σ(S_{a} − S_{b}) = ${f3(P)}` }).fadeIn(lines[0]);
      });
    s.step(`The loss is the cross-entropy against μ = 0: −log(1 − ${f3(P)}) = ${f3(loss)}. Its derivative with respect to every r̂ in clip a is P − μ = +${f3(P)}, and −${f3(P)} for every r̂ in clip b.`,
      { hl: ['5'], tok: ['μ', 'P'], watch: { 'μ': 0, P: f3(P) }, trace: '' }, t => {
        t.set(lines[1], { text: `loss = −log(1 − P) = ${f3(loss)}` }).fadeIn(lines[1]).then(0.2);
        t.set(lines[2], { text: `∂loss/∂r̂ per step: a +${f3(P)}, b −${f3(P)}`, color: C.GREY_A }).fadeIn(lines[2]);
      });
    const na = ra.map(v => v - lr * P), nb = rb.map(v => v + lr * P), Sa1 = Sa - 4 * lr * P, Sb1 = Sb + 4 * lr * P, P1 = sig(Sa1 - Sb1);
    s.step(`One gradient step with learning rate 0.5 moves every step of clip a down by ${f3(lr * P)} and every step of clip b up by the same. Now S<sub>a</sub> = ${f2(Sa1)}, S<sub>b</sub> = ${f2(Sb1)}, and P(a ≻ b) = ${f3(P1)}: the predictor agrees with the human.`,
      { hl: ['6'], tok: ['r̂', 'lr'], watch: { 'μ': 0, lr, S_a: f2(Sa1), S_b: f2(Sb1), P: f3(P1) }, trace: '' }, t => {
        t.trace(`${s.v('r̂')} ← ${s.v('r̂')} − ${s.v('lr', '0.5')} × (±${f3(P)}) = ${s.v('r̂')} ∓ ${f3(lr * P)}`);
        range(4).forEach(k => { t.set(clip[0][k], { text: f2(na[k]) }).set(clip[1][k], { text: f2(nb[k]) }); });
        t.indicate(clip.flat(), { lag: 0.03, color: COL.reward }).then(0.1);
        t.set(sum[0], { text: 'S_{a} = ' + f2(Sa1) }).set(sum[1], { text: 'S_{b} = ' + f2(Sb1) }).indicate(sum);
        t.set(lines[3], { text: `after one step: P(a ≻ b) = ${f3(P1)}`, color: COL.chosen }).fadeIn(lines[3]);
      });
    s.step('All three processes run at the same time: the agent plays, the human labels clips now and then, and the predictor keeps fitting the labels. The paper’s agents learned from feedback on less than 1% of their interactions with the environment.',
      { hl: ['7'], tok: ['r̂'], trace: '' }, t => {
        t.pulse([aAct, aObs, aTraj], { color: COL.now }, { dur: 0.6, lag: 0.15 }).then().pulse(aCmp, { color: COL.now }, { dur: 0.6 }).then().pulse(aPred, { color: COL.now }, { dur: 0.6 });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: Ziegler et al. (2019), the reward and the KL penalty
  function sceneKL() {
    const VAR = { r: COL.reward, 'π': COL.policy, 'π_ref': COL.frozen, 'β': COL.kl, log_ratio: COL.kl, R: C.WHITE };
    const s = new Scene('#s-kl', { code: { title: 'Reward with a KL penalty (Ziegler et al., 2019)', lang: 'py', vars: VAR, lines: [
      ['1', 'r ← reward model score r(x, y)'],
      ['2', 'log_ratio ← log π(y|x) − log π_ref(y|x)'],
      ['3', 'R ← r − β · log_ratio'],
      ['4', 'PPO maximises the average R over sampled y'],
    ] } });
    const xs = [330, 480, 630, 780], beta = 0.5;
    const r = [2.0, 1.5, 0.3, -0.5], lp = [-3.0, -4.0, -5.0, -7.0], lref = [-6.0, -4.2, -4.5, -7.0];
    const lrat = lp.map((v, i) => v - lref[i]), Rn = r.map((v, i) => v - beta * lrat[i]);
    const ez = r.map(Math.exp), Z = ez.reduce((a, b) => a + b, 0), pr = ez.map(v => v / Z), l4 = -Math.log(pr[1]);
    const head = xs.map((x, i) => s.text(hidden({ x, y: 40, text: `y_{${i + 1}}`, size: 22, align: 'center' })));
    const prompt = s.text(hidden({ x: 30, y: 16, text: 'one prompt x, four sampled completions', size: 14, font: 'sans', color: C.GREY_C }));
    const lab = (y, t, c, sub) => [s.text(hidden({ x: 225, y, text: t, size: 17, font: 'sans', color: c, align: 'right' })), sub ? s.text(hidden({ x: 225, y: y + 20, text: sub, size: 13, font: 'sans', color: C.GREY_C, align: 'right' })) : null].filter(Boolean);
    const { bar } = Companion;
    const yA = 190, uA = 38, yB = 238, uB = 12.5, yC = 470, uC = 38;
    const rBar = xs.map((x, i) => bar(s, { x: x - 25, y0: yA, w: 50, unit: uA, v: r[i], color: COL.reward, label: v => f2(v), size: 15 }));
    const pText = xs.map((x, i) => s.text(hidden({ x, y: 68, text: `p = ${pr[i].toFixed(2)}`, size: 13, font: 'sans', color: COL.reward, align: 'center' })));
    const pick = s.cell(hidden({ x: xs[1] - 58, y: 22, w: 116, h: 210, radius: 10, stroke: COL.chosen, lineWidth: 2.4 }));
    const pickLab = s.text(hidden({ x: xs[1], y: 14, text: 'labeller’s pick', size: 13, font: 'sans', color: COL.chosen, align: 'center' }));
    const lpBar = xs.map((x, i) => bar(s, { x: x - 30, y0: yB, w: 26, unit: uB, v: lp[i], color: COL.policy, hl: 0.7 }));
    const lrBar = xs.map((x, i) => bar(s, { x: x + 4, y0: yB, w: 26, unit: uB, v: lref[i], color: COL.frozen, hl: 0.7 }));
    const zeroB = s.line(hidden({ x1: 250, x2: 860, y1: yB, y2: yB, color: C.GREY_D, width: 1 }));
    const ratio = xs.map((x, i) => s.text(hidden({ x, y: 352, text: (Math.abs(lrat[i]) < 1e-9 ? '' : lrat[i] > 0 ? '+' : '−') + Math.abs(lrat[i]).toFixed(1), size: 17, font: 'sans', color: COL.kl, align: 'center' })));
    const pen = xs.map((x, i) => s.text(hidden({ x, y: 382, text: Math.abs(lrat[i]) < 1e-9 ? '0.00' : sg2(-beta * lrat[i]), size: 17, font: 'sans', color: COL.kl, align: 'center' })));
    const RBar = xs.map((x, i) => bar(s, { x: x - 25, y0: yC, w: 50, unit: uC, v: Rn[i], color: C.WHITE, label: v => f2(v), size: 15 }));
    const zeroA = s.line(hidden({ x1: 250, x2: 860, y1: yA, y2: yA, color: C.GREY_D, width: 1 }));
    const zeroC = s.line(hidden({ x1: 250, x2: 860, y1: yC, y2: yC, color: C.GREY_D, width: 1 }));
    const LA = lab(yA - 30, 'r(x, y)', COL.reward, 'reward model'), LB = lab(yB + 40, 'log π, log π_{ref}', C.GREY_A, 'blue policy, teal reference');
    const LR = lab(352, 'log ratio', COL.kl), LP = lab(382, '− β × log ratio', COL.kl), LC = lab(yC - 30, 'R', C.WHITE, 'what PPO maximises');

    s.step('One prompt <i>x</i> and four completions sampled from the policy. A reward model gives each a score <span class="c-r"><i>r</i>(<i>x</i>, <i>y</i>)</span>. On its own, this score says <i>y</i><sub>1</sub> is best.',
      { hl: ['1'], tok: ['r'] }, t => {
        t.fadeIn([head, prompt, rBar, zeroA, LA]);
      });
    s.step(`Where the scores come from. Ziegler et al.’s labellers saw four samples and picked the best one. The reward model is trained with a soft-max over the four scores: here p = ${pr.map(v => v.toFixed(2)).join(', ')}, and if the labeller picked <i>y</i><sub>2</sub> the loss is −log ${pr[1].toFixed(3)} = ${l4.toFixed(3)}, which pushes r(<i>y</i><sub>2</sub>) up and the other three down.`,
      { hl: ['1'], tok: ['r'] }, t => {
        t.fadeIn([pick, pickLab]).fadeIn(pText, { lag: 0.08 });
      });
    s.step('Now the two language models. Each bar is the log-probability of the whole completion: <span class="c-q">blue</span> under the policy being trained, <span class="c-t">teal</span> under the frozen reference it started from. Longer bars are less likely completions.',
      { hl: ['2'], tok: ['π', 'π_ref'] }, t => {
        t.fadeOut([pick, pickLab, pText], { dur: 0.3 }).fadeIn([lpBar, lrBar, zeroB, LB], { lag: 0.03 });
      });
    s.step(`The <span class="c-u">log ratio</span> is how far the policy has moved on each sample. <i>y</i><sub>1</sub> is ${lrat[0].toFixed(1)} nats more likely than under the reference, e<sup>3</sup> ≈ 20 times. <i>y</i><sub>3</sub> has become less likely. Averaged over samples from the policy, this number estimates the KL divergence.`,
      { hl: ['2'], tok: ['log_ratio', 'π', 'π_ref'] }, t => {
        t.fadeIn([ratio, LR], { lag: 0.08 }).indicate(ratio[0]);
      });
    s.step(`The penalty is <span class="c-u">β</span> = ${beta} times the log ratio, subtracted from the score. It charges the policy for every nat it has moved away from the reference on the samples it actually draws.`,
      { hl: ['3'], tok: ['β', 'log_ratio'], watch: { 'β': beta } }, t => {
        t.fadeIn([pen, LP], { lag: 0.08 });
      });
    s.step(`The reward PPO maximises: R = ${Rn.map(f2).join(', ')}. <i>y</i><sub>2</sub> is now on top. <i>y</i><sub>1</sub> scored highest but drifted furthest, and most of its score was spent on the penalty. The policy can still chase reward, at a price.`,
      { hl: ['3', '4'], tok: ['R', 'r', 'β'], watch: { 'β': beta, R: Rn.map(v => v.toFixed(2)).join(', ') } }, t => {
        t.fadeIn([RBar, zeroC, LC], { lag: 0.05 }).then(0.2).indicate(head[1], { color: COL.chosen });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: one recipe, many variants
  function sceneRecipes() {
    const s = new Scene('#s-recipes', { poster: 8 });
    const FAM = { sft: [COL.policy, 'imitate'], rm: [COL.reward, 'learn a reward'], rl: [COL.adv, 'RL on a reward'], dpo: [COL.chosen, 'preference loss, no RL'] };
    const rows = [
      ['InstructGPT', 'Mar 2022', [['sft', 'SFT'], ['rm', 'reward model'], ['rl', 'PPO + pretraining mix']]],
      ['ChatGPT', 'Nov 2022', [['sft', 'SFT'], ['rm', 'reward model'], ['rl', 'PPO']]],
      ['Constitutional AI', 'Dec 2022', [['sft', 'SFT on self-revisions'], ['rm', 'AI-labelled pref. model'], ['rl', 'RL from AI feedback']]],
      ['Llama 2-Chat', 'Jul 2023', [['sft', 'SFT'], ['rm', '2 reward models'], ['sft', 'rejection sampling'], ['rl', 'PPO'], ['x', '5 rounds']]],
      ['Llama 3', 'Jul 2024', [['sft', 'SFT'], ['rm', 'reward model'], ['sft', 'rejection sampling'], ['dpo', 'DPO'], ['x', '6 rounds']]],
      ['Nemotron-4 340B', 'Jun 2024', [['sft', 'SFT, 2 stages'], ['dpo', 'DPO'], ['dpo', 'RPO'], ['x', '98% synthetic data']]],
      ['Tülu 3', 'Nov 2024', [['sft', 'SFT'], ['dpo', 'DPO'], ['rl', 'RL, verifiable rewards']]],
      ['DeepSeek R1', 'Jan 2025', [['sft', 'cold-start SFT'], ['rl', 'RL, verifiable'], ['sft', 'rejection-sampling SFT'], ['rl', 'RL, rules + RMs']]],
    ];
    const y0 = 66, rh = 54, bx = 240;
    const legend = Object.keys(FAM).map((k, i) => {
      const x = 220 + i * 178;
      return [s.cell(hidden({ x, y: 18, w: 18, h: 18, radius: 4, fill: FAM[k][0], fillOpacity: 0.35, stroke: FAM[k][0] })),
        s.text(hidden({ x: x + 26, y: 27, text: FAM[k][1], size: 14, font: 'sans', color: C.GREY_A }))];
    });
    const R = rows.map(([name, date, stages], i) => {
      const y = y0 + i * rh;
      const nm = s.text(hidden({ x: 24, y: y + 15, text: name, size: 16, font: 'sans', color: C.WHITE, bold: true }));
      const dt = s.text(hidden({ x: 24, y: y + 34, text: date, size: 13, font: 'sans', color: C.GREY_C }));
      let x = bx;
      const blocks = [];
      stages.forEach(([fam, label], j) => {
        if (fam === 'x') { blocks.push(s.text(hidden({ x: x + 4, y: y + 22, text: label, size: 14, font: 'sans', color: C.GREY_B }))); return; }
        const w = Math.max(64, label.length * 7.6 + 22);
        blocks.push(s.cell(hidden({ x, y: y + 4, w, h: 38, radius: 6, fill: FAM[fam][0], fillOpacity: 0.22, stroke: FAM[fam][0], text: label, font: 'sans', textSize: 14, textColor: C.WHITE })));
        x += w + 8;
      });
      return { nm, dt, blocks, all: [nm, dt, blocks] };
    });
    const caps = [
      'InstructGPT (Ouyang et al., 2022) is the recipe the rest of the book starts from: supervised fine-tuning on human demonstrations, a reward model from human rankings, then PPO against it, with some pretraining data mixed in.',
      'ChatGPT, announced 30 November 2022: “the same methods as InstructGPT, but with slight differences in the data collection setup”.',
      'Constitutional AI (Bai et al., December 2022) keeps the shape but lets a model supply many labels: it revises its own answers against written principles, and AI comparisons train the harmlessness part of the preference model.',
      'Llama 2-Chat (Touvron et al., 2023) trains separate helpfulness and safety reward models and runs five rounds, using rejection sampling (sample many, keep the best by reward, fine-tune on it) and PPO.',
      'Llama 3 (Grattafiori et al., 2024) repeats six rounds of reward model, rejection sampling, SFT and DPO. The preference step is no longer RL.',
      'Nemotron-4 340B (Adler et al., 2024) follows SFT with DPO and then RPO, a reward-aware preference loss. Over 98% of its alignment data was generated by models.',
      'Tülu 3 (Lambert et al., 2024): SFT, then DPO on on-policy preference data, then a small RL stage whose reward is whether a math or instruction-following answer checks out.',
      'DeepSeek R1 (Guo et al., 2025) puts RL with checkable rewards at the centre: a cold-start SFT, long RL on reasoning, rejection-sampling SFT, then RL with rules and reward models.',
      'Read down the colours. Orange RL on a reward is the last stage of every 2022 recipe. In Llama 3 and Nemotron (2024) green preference losses take its place, and in Tülu 3 and R1 it returns, fed by answers a program can check. The signal moves from people, to models, to programs.',
    ];
    s.step(caps[0], t => { t.fadeIn(legend.flat()).fadeIn(R[0].all.flat(), { lag: 0.05 }); });
    for (let i = 1; i < rows.length; i++) s.step(caps[i], t => { t.fadeIn(R[i].all.flat(), { lag: 0.05 }); });
    s.step(caps[8], t => {
      t.indicate(R.flatMap(r => r.blocks.filter(b => b.type === 'cell' && b.p0.stroke === COL.adv)), { lag: 0.08, color: COL.adv, scale: 1.08 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: where the signal comes from (section 2.3, "preference fine-tuning")
  function sceneSignals() {
    const s = new Scene('#s-signals', { poster: 4 });
    const cols = [
      { x: 30, title: 'RLHF', cite: 'Ch. 5, 6', boxes: [[['people compare', 'two answers'], COL.chosen], [['a reward model', 'scores any answer'], COL.reward], [['RL raises what', 'scores high'], COL.adv]] },
      { x: 265, title: 'Process rewards', cite: 'Ch. 5 · Lightman et al. 2024', boxes: [[['people mark each', 'reasoning step'], COL.chosen], [['a model scores', 'every step'], COL.reward], [['rank solutions, or', 'reward each step'], COL.adv]] },
      { x: 500, title: 'Direct alignment', cite: 'Ch. 8 · Rafailov et al. 2023', boxes: [[['people compare', 'two answers'], COL.chosen], [['no reward model:', 'log π / π_{ref} of the pair'], COL.kl], [['a loss on fixed data,', 'no sampling in training'], COL.policy]] },
      { x: 735, title: 'Execution feedback', cite: 'Ch. 7 · o1, DeepSeek R1', boxes: [[['a program checks', 'the final answer'], COL.chosen], [['reward is', '0 or 1'], COL.reward], [['RL on many', 'sampled attempts'], COL.adv]] },
    ];
    const W = 200, ys = [90, 210, 330], H = 74;
    const C6 = cols.map(c => {
      const title = s.text(hidden({ x: c.x + W / 2, y: 50, text: c.title, size: 19, font: 'sans', color: C.WHITE, align: 'center', bold: true }));
      const bx = c.boxes.map(([txt, col], i) => box(s, { x: c.x, y: ys[i], w: W, h: H, text: txt, size: 15, color: col, fill: 0.12, textColor: C.WHITE }));
      bx.forEach(b => { b[2].p0.color = b[2].cur.color = C.WHITE; });
      const ar = [0, 1].map(i => arrow(s, { x1: c.x + W / 2, y1: ys[i] + H + 4, x2: c.x + W / 2, y2: ys[i + 1] - 4 }));
      const cite = s.text(hidden({ x: c.x + W / 2, y: 438, text: c.cite, size: 13, font: 'sans', color: C.GREY_C, align: 'center' }));
      return [title, bx, ar, cite];
    });
    const end = s.text(hidden({ x: 480, y: 495, text: 'every column ends by making the preferred outputs more likely under π_{θ}', size: 17, font: 'sans', color: COL.policy, align: 'center' }));
    const caps = [
      'Section 2.3 calls the field <b>preference fine-tuning</b> now. Four ways of getting the training signal, each a later chapter. First, classic RLHF: people compare answers, a reward model generalises their choices, and RL optimises the reward model.',
      'Process rewards: people label every step of a worked solution, and a model learns to score steps. Lightman et al. (2024) used it to pick the best of many solutions. It can also give RL a reward per step.',
      'Direct alignment algorithms such as DPO use the same comparisons with no reward model and no RL. The loss acts on how much more likely the policy makes the chosen answer than the reference does.',
      'Execution feedback: when an answer can be checked by running code or comparing a number, no person is needed at all. The reward is 0 or 1, and RL on many attempts is how o1-style reasoning models are trained.',
      'Four sources of signal, one destination. Each ends in an update to the policy that makes preferred outputs more likely. What changed in seventeen years is mostly where the preference comes from.',
    ];
    caps.slice(0, 4).forEach((c, i) => s.step(c, t => { t.fadeIn(C6[i].flat(2), { lag: 0.04 }); }));
    s.step(caps[4], t => { t.fadeIn(end).indicate(C6.map(c => c[1][2][0])); });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch02]', fn.name, e); } };
  
  function sceneInstructgpt() {
    const s = new Scene('#s-instructgpt');
    const hdr = s.text({ x: 480, y: 46, text: 'Ouyang et al. (2022): Alignment Leverage vs Raw Pretraining Scale', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'GPT-3 175B Base', sub: 'Next-token web prior', col: C.TEAL },
      { title: 'GPT-3 175B SFT', sub: 'Demonstration cloning', col: C.PURPLE_A },
      { title: 'InstructGPT 1.3B', sub: 'SFT + RM + PPO', col: C.BLUE }
    ];
    const cw = 257, gap = 24, x0 = 70;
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
    s.step('Before InstructGPT, capability improvements were sought almost exclusively by scaling pretraining parameters and tokens.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: '175B Base GPT-3: strong world knowledge, but frequently ignores user intent' }).fadeIn(readout);
    });
    s.step('Supervised fine-tuning on human demonstrations teaches instruction format, lifting preference win-rate substantially.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: '175B SFT checkpoint: follows instructions, yet hallucinates and wanders on edge prompts' });
    });
    s.step('Adding a 6B reward model and PPO updates lets a 1.3B-parameter policy beat the 135× larger 175B base model in human evaluations.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Scaling inversion: 1.3B PPO preferred over 175B Base on >70% of customer prompts' });
    });
    s.step('Post-training unlocks latent pretraining knowledge at a tiny fraction (<1%) of pretraining FLOPs, sparking the modern RLHF era.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Compute ratio: post-training costs <1% of pretraining FLOPs while transforming usability' });
    });
    s.done();
  }


  function sceneOpenweights() {
    const s = new Scene('#s-openweights');
    const hdr = s.text({ x: 480, y: 46, text: 'Open Post-Training Evolution (2023 to 2025)', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: '2023: DPO Wave', sub: 'Zephyr & Tülu 2', col: C.TEAL },
      { title: '2024: Synthetic + RM', sub: 'Llama 3 & Nemotron', col: C.GOLD },
      { title: '2025: Open RLVR', sub: 'Tülu 3 & DeepSeek-R1', col: C.BLUE }
    ];
    const cw = 257, gap = 24, x0 = 70;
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
    s.step('Early open models lacked stable PPO infrastructure; Direct Preference Optimization (2023) made offline alignment reproducible on 1 node.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: '2023 milestone: Zephyr-7B & Tülu 2 match chat baselines via offline DPO + UltraFeedback' }).fadeIn(readout);
    });
    s.step('By 2024, frontier open-weights recipes scaled synthetic preference pipelines and iterative multi-round DPO/PPO.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: '2024 milestone: Llama 3 post-training chains 6 iterative rounds of rejection sampling + DPO' });
    });
    s.step('In 2024-2025, Group Relative Policy Optimization (GRPO) and verifiable rewards brought online RL to math and code reasoning.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: '2025 milestone: Tülu 3 & DeepSeek-R1 show RLVR elicits long chain-of-thought verification' });
    });
    s.step('Modern post-training unifies all three eras: SFT for format, DPO/RM for human tone, and online RLVR for checkable reasoning.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Unified stack: SFT → Preference Alignment → Verifiable RL' });
    });
    s.done();
  }


  [sceneTimeline, sceneTamer, sceneLoop, sceneKL, sceneRecipes, sceneSignals, sceneInstructgpt, sceneOpenweights].forEach(run);
})();
