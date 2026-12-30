/* Lambert, RLHF, Chapter 2 — interactive and measured figures. Data: window.CH02 (assets/ch02-data.js, written by checks/ch02_toys.py). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH02 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  // The book's colour key.
  const K = { grey: '#9a9a9a', policy: '#58C4DD', frozen: '#5CD0B3', reward: '#F0AC5F', adv: '#FF862F', value: '#ECABC1', kl: '#CAA3E8',
    chosen: '#83C167', rejected: '#FC6255', sample: '#D147BD', now: '#F4D345' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  const mn = v => (v < -0.0005 ? '−' : '') + Math.abs(v).toFixed(3);
  function seg(el, name, options, onchange, first) {
    let cur = first ?? options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }

  // ------------------------------------------------------------------ Figure 2 as a tool: every paper the chapter cites
  // d: decimal year used for placement; when: what the page prints. Dates are arXiv or announcement dates.
  const EVENTS = [
    { d: 2008.6, when: '2008', name: 'TAMER', who: 'Knox and Stone, ICDL 2008 [34]', set: 'fig', era: 0,
      signal: 'A trainer presses a + or − key after each of the agent’s actions.', learned: 'A model Ĥ(s, a) of the key press the trainer would give. The agent picks the action with the highest prediction.', where: '§2.1 · Scene 2' },
    { d: 2017.05, when: '2017', name: 'COACH', who: 'MacGlashan et al., ICML 2017 [35]', set: 'cited', era: 0,
      signal: 'The same kind of + or − feedback.', learned: 'Nothing separate: the feedback is used as the advantage in an actor-critic update of the policy.', where: '§2.1 · Scene 2' },
    { d: 2017.45, when: 'Jun 2017', name: 'Christiano et al.', who: 'Christiano, Leike, Brown, Martic, Legg and Amodei, NeurIPS 2017 [1]', set: 'fig', era: 0,
      signal: 'A person watches two clips of one to two seconds and says which is better.', learned: 'A reward predictor fitted with the Bradley–Terry model; the agent (A2C on Atari, TRPO on MuJoCo) maximises its prediction.', where: '§2.1 · Scene 3 · Chapter 5' },
    { d: 2018.1, when: '2018', name: 'Deep TAMER', who: 'Warnell, Waytowich, Lawhern and Stone, AAAI 2018 [37]', set: 'cited', era: 0,
      signal: 'Key presses, as in TAMER.', learned: 'TAMER’s model of the trainer as a deep network over raw pixels.', where: '§2.1' },
    { d: 2018.85, when: 'Nov 2018', name: 'Ibarz et al.', who: 'Ibarz, Leike, Pohlen, Irving, Legg and Amodei, NeurIPS 2018 [36]', set: 'cited', era: 0,
      signal: 'Clip comparisons plus expert demonstrations.', learned: 'A reward model for Atari, with the policy first trained to imitate the demonstrations.', where: '§2.1' },
    { d: 2018.88, when: 'Nov 2018', name: 'Leike et al.', who: 'Leike, Krueger, Everitt, Martic, Maini and Legg, arXiv 2018 [38]', set: 'cited', era: 0,
      signal: 'A research agenda, not an experiment.', learned: 'The proposal that learning a reward model from people is a general route to aligning agents, not only a trick for hard RL problems.', where: '§2.1' },
    { d: 2019.67, when: 'Sep 2019', name: 'Ziegler et al.', who: 'Ziegler et al., arXiv 2019 [39]', set: 'fig', era: 1,
      signal: 'Labellers pick the best of four continuations or summaries written by GPT-2.', learned: 'A reward model with a four-way soft-max loss, and PPO on reward minus a KL penalty to the original model, with an adaptive β.', where: '§2.2 · Scene 4 · Chapters 6, 15' },
    { d: 2020.0, when: '2020', name: 'TRL', who: 'von Werra et al., GitHub [47]', set: 'cited', era: 1,
      signal: 'Software.', learned: 'Hugging Face’s library for RL on transformers; today it also holds the DPO and GRPO trainers.', where: '§2.2 · Chapter 6' },
    { d: 2020.67, when: 'Sep 2020', name: 'Learning to summarize', who: 'Stiennon et al., NeurIPS 2020 [2]', set: 'fig', era: 1,
      signal: 'Pairwise comparisons of summaries of Reddit posts.', learned: 'A reward model and PPO policy whose summaries people preferred to the human-written references; a 1.3B RLHF model beat a 12.9B supervised one.', where: '§2.2' },
    { d: 2021.7, when: 'Sep 2021', name: 'Book summaries', who: 'Wu et al., arXiv 2021 [40]', set: 'cited', era: 1,
      signal: 'Comparisons of summaries of book sections, then of summaries of summaries.', learned: 'Recursive task decomposition, so people can judge pieces short enough to read.', where: '§2.2' },
    { d: 2021.93, when: 'Dec 2021', name: 'WebGPT', who: 'Nakano et al., arXiv 2021 [4]', set: 'cited', era: 1,
      signal: 'Comparisons of answers written with a text browser and citations.', learned: 'A reward model; its best policy sampled many answers and kept the one the reward model liked most (best-of-n).', where: '§2.2 · Chapter 9' },
    { d: 2021.95, when: 'Dec 2021', name: 'Askell et al.', who: 'Askell et al., arXiv 2021 [23]', set: 'cited', era: 1,
      signal: 'Comparisons for helpful, honest and harmless behaviour.', learned: 'The case for studying alignment with general language assistants, and preference-model pretraining.', where: '§2.2 · Chapter 17' },
    { d: 2022.17, when: 'Mar 2022', name: 'InstructGPT', who: 'Ouyang et al., NeurIPS 2022 [3]', set: 'fig', era: 1,
      signal: 'Demonstrations, then rankings of four to nine outputs per prompt.', learned: 'SFT, a reward model and PPO with a pretraining mix: the three-step recipe of Chapter 3.', where: '§2.2 · Scene 5 · Chapter 3' },
    { d: 2022.21, when: 'Mar 2022', name: 'GopherCite', who: 'Menick et al., arXiv 2022 [41]', set: 'cited', era: 1,
      signal: 'Comparisons of answers that quote their evidence.', learned: 'A model that supports claims with verified quotes and declines to answer when unsure.', where: '§2.2' },
    { d: 2022.28, when: 'Apr 2022', name: 'Anthropic HH', who: 'Bai et al., arXiv 2022 [5]', set: 'cited', era: 1,
      signal: 'Comparisons for helpfulness and for harmlessness, collected in conversation.', learned: 'An RLHF assistant and the HH-RLHF preference dataset; the start of RLHF for Claude.', where: '§2.2 · Chapter 11' },
    { d: 2022.68, when: 'Sep 2022', name: 'Red teaming', who: 'Ganguli et al., arXiv 2022 [44]', set: 'cited', era: 1,
      signal: 'People trying to make a model produce harmful output.', learned: 'Methods and scaling behaviour of red teaming, and a released dataset of attacks.', where: '§2.2 · Chapter 14' },
    { d: 2022.73, when: 'Sep 2022', name: 'Sparrow', who: 'Glaese et al., arXiv 2022 [42]', set: 'cited', era: 1,
      signal: 'Comparisons plus judgements of whether a specific rule was broken.', learned: 'Rule-conditional reward models for a dialogue agent that searches the web.', where: '§2.2' },
    { d: 2022.76, when: 'Oct 2022', name: 'RL4LMs', who: 'Ramamurthy et al., ICLR 2023 [45]', set: 'cited', era: 1,
      signal: 'Software and benchmarks.', learned: 'An open library and benchmark for RL on language models.', where: '§2.2' },
    { d: 2022.8, when: 'Oct 2022', name: 'Over-optimisation', who: 'Gao, Schulman and Hilton, ICML 2023 [43]', set: 'cited', era: 1,
      signal: 'A large “gold” reward model standing in for people.', learned: 'Scaling laws for how far a policy can push a smaller proxy reward model before the gold reward falls.', where: '§2.2 · measured figure · Chapter 14' },
    { d: 2022.91, when: '30 Nov 2022', name: 'ChatGPT', who: 'OpenAI blog [48]', set: 'fig', era: 2,
      signal: 'As InstructGPT, with dialogue data.', learned: '“The same methods as InstructGPT, but with slight differences in the data collection setup.”', where: '§2.3 · Scene 5' },
    { d: 2022.96, when: 'Dec 2022', name: 'Constitutional AI', who: 'Bai et al., arXiv 2022 [24]', set: 'fig', era: 2,
      signal: 'A written list of principles; a model compares answers against them.', learned: 'SFT on self-revised answers, then RL from AI feedback for harmlessness.', where: '§2.3 · Scene 5 · Chapter 12' },
    { d: 2023.41, when: 'May 2023', name: 'DPO', who: 'Rafailov et al., NeurIPS 2023 [25]', set: 'fig', era: 2,
      signal: 'The same pairwise comparisons.', learned: 'A loss on the policy’s log-probability ratios that needs no reward model and no RL.', where: '§2.3 · Scene 6 · Chapter 8' },
    { d: 2023.42, when: 'May 2023', name: 'Let’s verify step by step', who: 'Lightman et al., ICLR 2024 [50]', set: 'cited', era: 2,
      signal: 'Labels on each step of a math solution.', learned: 'A process reward model, used to pick the best of many solutions.', where: '§2.3 · Scene 6 · Chapter 5' },
    { d: 2023.55, when: 'Jul 2023', name: 'Llama 2', who: 'Touvron et al., arXiv 2023 [49]', set: 'fig', era: 2,
      signal: 'Over a million human comparisons, rated for helpfulness and for safety.', learned: 'Two reward models, five rounds of rejection sampling and PPO.', where: '§2.3 · Scene 5' },
    { d: 2023.9, when: '2023', name: 'trlX', who: 'Havrilla et al., EMNLP 2023 [46]', set: 'cited', era: 2,
      signal: 'Software.', learned: 'A framework for RLHF at scale.', where: '§2.2' },
    { d: 2023.93, when: 'Dec 2023', name: 'Beyond human data', who: 'Singh et al., TMLR 2024 [52]', set: 'cited', era: 2,
      signal: 'Whether a math answer or program is correct.', learned: 'Self-training: sample, keep the correct answers, fine-tune, repeat.', where: '§2.3 · Chapter 7' },
    { d: 2024.45, when: 'Jun 2024', name: 'Nemotron-4 340B', who: 'Adler et al., arXiv 2024 [30]', set: 'cited', era: 2,
      signal: 'Mostly synthetic: model-written prompts, answers and judgements.', learned: 'SFT, DPO, then RPO (a reward-aware preference loss).', where: '§2.3 · Scene 5' },
    { d: 2024.56, when: 'Jul 2024', name: 'Llama 3', who: 'Grattafiori et al., arXiv 2024 [29]', set: 'cited', era: 2,
      signal: 'Human comparisons, used to train a reward model.', learned: 'Six rounds of reward model, rejection sampling, SFT and DPO.', where: '§2.3 · Scene 5' },
    { d: 2024.70, when: '12 Sep 2024', name: 'OpenAI o1', who: 'OpenAI blog [53]', set: 'fig', era: 2,
      signal: 'Not disclosed in detail; described as large-scale RL on chains of thought.', learned: 'A model that reasons at length before it answers.', where: '§2.3 · Chapter 7' },
    { d: 2024.72, when: 'Sep 2024', name: 'SCoRe', who: 'Kumar et al., ICLR 2025 [51]', set: 'cited', era: 2,
      signal: 'Whether the answer is correct, on a first and a second attempt.', learned: 'RL that teaches a model to correct its own mistakes.', where: '§2.3 · Chapter 7' },
    { d: 2024.88, when: 'Nov 2024', name: 'Tülu 3', who: 'Lambert et al., arXiv 2024 [6]', set: 'cited', era: 2,
      signal: 'Synthetic SFT data, on-policy preference pairs, and checkable answers.', learned: 'SFT, DPO, then RL with verifiable rewards.', where: '§2.3 · Scene 5 · Chapter 3' },
    { d: 2025.05, when: 'Jan 2025', name: 'DeepSeek R1', who: 'Guo et al., arXiv 2025 [15]', set: 'fig', era: 2,
      signal: 'Mostly rules that check answers and formats.', learned: 'Long reasoning learned by RL (GRPO) from checkable rewards, then made general with SFT and a final RL stage.', where: '§2.3 · Scene 5 · Chapters 3, 7' },
    // After the book's Figure 2: what the book's own Section 3.2 and bibliography add.
    { d: 2025.36, when: 'May 2025', name: 'Qwen3', who: 'Yang et al., arXiv 2025 [60]', set: 'later', era: 2,
      signal: 'As DeepSeek R1 for the larger models (Lambert, §3.2.3).', learned: 'An R1-style multi-stage recipe for the 32B dense and 235B mixture-of-experts models.', where: 'Chapter 3.2.3' },
    { d: 2025.37, when: 'May 2025', name: 'MiMo 7B', who: 'Xia et al., arXiv 2025 [61]', set: 'later', era: 2,
      signal: 'As DeepSeek R1 (Lambert, §3.2.3).', learned: 'The R1 recipe at 7B.', where: 'Chapter 3.2.3' },
    { d: 2025.95, when: 'Dec 2025', name: 'Olmo 3', who: 'Olmo team, arXiv 2025 [18]', set: 'later', era: 2,
      signal: 'SFT data, preference pairs, verifiable rewards.', learned: 'Fully open models with a documented SFT, DPO and RLVR pipeline.', where: 'Chapters 1, 3' },
    { d: 2026.0, when: 'Jan 2026', name: 'MiMo-V2-Flash', who: 'Xiaomi LLM-Core Team, arXiv 2026 [63]', set: 'later', era: 2,
      signal: 'Specialist teachers, each trained with SFT and RL on one domain.', learned: 'The first report of multi-teacher on-policy distillation (MOPD) merging them into one model (Lambert, §3.2.4).', where: 'Chapters 3.2.4, 12' },
    { d: 2026.12, when: 'Feb 2026', name: 'GLM-5', who: 'GLM-5 Team, arXiv 2026 [68]', set: 'later', era: 2,
      signal: 'Several stages of RL, then teachers.', learned: 'A three-stage RL process before MOPD (Lambert, §3.2.4, Figure 13).', where: 'Chapter 3.2.4' },
    { d: 2026.43, when: 'Jun 2026', name: 'Nemotron 3 Ultra', who: 'NVIDIA, arXiv 2026 [65]', set: 'later', era: 2,
      signal: 'More than ten specialist teachers.', learned: 'Two consecutive MOPD phases (Lambert, §3.2.4).', where: 'Chapter 3.2.4' },
    { d: 2026.47, when: 'Jun 2026', name: 'MOPD paper', who: 'Ma et al., arXiv 2026 [64]', set: 'later', era: 2,
      signal: 'Teachers’ log-probabilities on the student’s own samples.', learned: 'The Xiaomi team’s standalone account of multi-teacher on-policy distillation.', where: 'Chapter 12' },
    { d: 2026.53, when: 'Jul 2026', name: 'Kimi K3', who: 'Kimi Team, arXiv 2026 [66]', set: 'later', era: 2,
      signal: 'Nine specialist teachers.', learned: 'MOPD as the final stage (Lambert, §3.2.4).', where: 'Chapter 3.2.4' },
    { d: 2026.62, when: '2026', name: 'DeepSeek V4', who: 'DeepSeek-AI, technical report 2026 [67]', set: 'later', era: 2,
      signal: 'More than ten specialist teachers.', learned: 'MOPD as the final stage (Lambert, §3.2.4). The book’s citation gives no month; the dot is placed by its order in the book, not by date.', where: 'Chapter 3.2.4' },
  ];

  function timeline() {
    const el = $('#w-timeline'); if (!el) return;
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Which events" data-seg="set"></div>
        <button type="button" class="btn" id="tl-prev" aria-label="Previous event">◂ Earlier</button>
        <button type="button" class="btn" id="tl-next" aria-label="Next event">Later ▸</button></div>
      <div class="single"><div class="scroll" id="tl-svg"></div></div>
      <div class="split"><div id="tl-chips"></div><div class="readout" id="tl-card" aria-live="polite"></div></div>`);
    const W = 900, H = 170, AX = 96;
    const X = y => (y < 2012 ? 40 + (y - 2008) * 25 : 120 + (y - 2017) * 76.5);
    const ERAS = [[24, X(2018.5), 'RL on preferences'], [X(2018.5) + 3, X(2022.6), 'Early RLHF on language models'], [X(2022.6) + 3, W - 12, 'The ChatGPT era']];
    let sel = EVENTS.findIndex(e => e.name === 'Christiano et al.');
    const which = seg(el, 'set', [['fig', 'The book’s Figure 2'], ['cited', 'Every paper the chapter cites'], ['later', 'Add 2025–26, from Chapter 3']], () => draw(true), 'cited');
    const visible = () => EVENTS.filter(e => e.set === 'fig' || (which() !== 'fig' && e.set === 'cited') || (which() === 'later' && e.set === 'later'));
    function draw(keep) {
      const ev = visible();
      if (!ev.includes(EVENTS[sel]) || !keep) { if (!ev.includes(EVENTS[sel])) sel = EVENTS.indexOf(ev[0]); }
      let g = ERAS.map(([a, b, n]) => `<rect x="${a}" y="${AX - 26}" width="${b - a}" height="52" rx="8" fill="#BBBBBB" fill-opacity="0.12"/><text x="${(a + b) / 2}" y="${AX + 52}" text-anchor="middle" style="fill:#ddd;font-weight:600">${n}</text>`).join('');
      g += `<path d="M14 ${AX} H70 l6 -9 l8 18 l6 -9 H${W - 12}" fill="none" stroke="#888" stroke-width="2"/>`;
      for (const y of [2008, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]) g += `<line x1="${X(y)}" x2="${X(y)}" y1="${AX - 5}" y2="${AX + 5}" stroke="#888"/><text x="${X(y)}" y="${AX + 22}" text-anchor="middle">${y}</text>`;
      const cur = EVENTS[sel];
      for (const e of ev) {
        const i = EVENTS.indexOf(e), on = i === sel;
        const col = on ? K.now : e.set === 'fig' ? '#ffffff' : e.set === 'later' ? K.sample : '#9a9a9a';
        g += `<circle data-i="${i}" cx="${X(e.d).toFixed(1)}" cy="${AX}" r="${on ? 8 : e.set === 'fig' ? 6 : 4.5}" fill="${col}" stroke="#000" stroke-width="1.5" style="cursor:pointer"><title>${esc(e.name)}, ${e.when}</title></circle>`;
      }
      const lx = Math.min(W - 80, Math.max(80, X(cur.d)));
      g += `<line x1="${X(cur.d)}" x2="${lx}" y1="${AX - 10}" y2="${AX - 40}" stroke="${K.now}"/><text x="${lx}" y="${AX - 46}" text-anchor="middle" style="fill:${K.now};font-weight:600;font-size:15px">${esc(cur.name)} · ${cur.when}</text>`;
      $('#tl-svg', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Timeline of RLHF, 2008 to 2026">${g}</svg>`;
      $('#tl-svg', el).querySelectorAll('circle').forEach(c => { c.onclick = () => { sel = +c.dataset.i; draw(true); }; });
      const eras = ['RL on preferences', 'Early RLHF on language models', 'The ChatGPT era'];
      $('#tl-chips', el).innerHTML = eras.map((n, k) => `<p class="src" style="margin:10px 0 4px">${n}</p><div class="seg" style="flex-wrap:wrap">${ev.filter(e => e.era === k).map(e => `<button type="button" style="font-family:var(--sans);font-size:13px" data-i="${EVENTS.indexOf(e)}" aria-pressed="${EVENTS.indexOf(e) === sel}">${esc(e.name)}</button>`).join('')}</div>`).join('');
      $('#tl-chips', el).querySelectorAll('button').forEach(b => { b.onclick = () => { sel = +b.dataset.i; draw(true); }; });
      const tag = cur.set === 'fig' ? 'In the book’s Figure 2' : cur.set === 'cited' ? 'Cited in the chapter’s text, not in its figure' : 'After the figure; from the book’s Chapter 3 and bibliography';
      $('#tl-card', el).innerHTML = `<div class="big" style="font-size:1.35em">${esc(cur.name)}</div><dl>
        <dt>When</dt><dd>${cur.when}</dd><dt>Paper</dt><dd>${esc(cur.who)}</dd>
        <dt>The signal</dt><dd>${esc(cur.signal)}</dd><dt>What was learned from it</dt><dd>${esc(cur.learned)}</dd>
        <dt>On this page and in the book</dt><dd>${esc(cur.where)}</dd></dl><p>${tag}. Numbers in brackets are the book’s reference numbers.</p>`;
    }
    const stepTo = dir => { const ev = visible().slice().sort((a, b) => a.d - b.d), k = ev.indexOf(EVENTS[sel]); const n = ev[Math.min(ev.length - 1, Math.max(0, k + dir))]; sel = EVENTS.indexOf(n); draw(true); };
    $('#tl-prev', el).onclick = () => stepTo(-1);
    $('#tl-next', el).onclick = () => stepTo(1);
    draw(true);
  }

  // ------------------------------------------------------------------ scores or comparisons (measured)
  function prefs() {
    const el = $('#w-prefs'), P = D.prefs; if (!el || !P) return;
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="View" data-seg="view"></div>
        <div class="seg" role="group" aria-label="Rater offset spread" data-seg="tau"></div></div>
      <div class="split"><div class="scroll" id="pf-chart"></div><div class="readout" id="pf-out"></div></div>
      ${legend([{ color: K.reward, label: 'scores: each label is a rater’s number' }, { color: K.chosen, label: 'comparisons: each label is which of two clips' }])}
      <p class="src">${P.seeds} random problems per point, paired: both methods see the same true reward and clips. Linear reward over ${P.d} features, clips of ${P.T} steps, rater noise sd ${P.sigma}, ${P.raters} raters. Accuracy is the share of fresh clip pairs the learned reward orders correctly. <code>checks/ch02_toys.py</code>, part B.</p>`);
    const view = seg(el, 'view', [['n', 'Against the number of labels'], ['tau', 'Against the raters’ offsets, 128 labels']], () => draw());
    const tau = seg(el, 'tau', P.taus.map(t => [String(t), 'offset sd ' + t]), () => draw(), '2');
    const i128 = P.Ns.indexOf(128);
    const verdict = d => {   // by more than two standard errors of the paired difference
      const c = P.Ns.filter((n, i) => d.mean[i] > 2 * d.se[i]).length, sc = P.Ns.filter((n, i) => d.mean[i] < -2 * d.se[i]).length, tie = P.Ns.length - c - sc;
      return `Of the ${P.Ns.length} budgets, comparisons are ahead at ${c}, scores at ${sc}${tie ? `, and ${tie} ${tie > 1 ? 'are' : 'is'} within noise` : ''}.`;
    };
    function draw() {
      const v = view(), A = P.acc;
      $('[data-seg="tau"]', el).style.display = v === 'n' ? '' : 'none';
      let svg;
      if (v === 'n') {
        const a = A[tau() === '0' ? '0.0' : tau().includes('.') ? tau() : tau() + '.0'];
        svg = chart({ W: 660, H: 380, xlog: true, xr: [8, 1024], xticks: P.Ns, yr: [0.5, 1], yticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1], yfmt: x => Math.round(100 * x) + '%',
          xlabel: 'labels (log scale)', ylabel: 'pairs ordered correctly', aria: 'Accuracy against the number of labels',
          series: [{ pts: P.Ns.map((n, i) => [n, a.score.mean[i]]), color: K.reward, points: true }, { pts: P.Ns.map((n, i) => [n, a.compare.mean[i]]), color: K.chosen, points: true }] });
        const d = a.diff;
        $('#pf-out', el).innerHTML = `<div class="big">${d.mean[i128] >= 0 ? '+' : '−'}${Math.abs(100 * d.mean[i128]).toFixed(1)} <span style="font-size:0.5em;color:var(--muted)">points for comparisons at 128 labels</span></div><dl>
          <dt>Scores, 128 labels</dt><dd>${(100 * a.score.mean[i128]).toFixed(1)}%</dd><dt>Comparisons, 128 labels</dt><dd>${(100 * a.compare.mean[i128]).toFixed(1)}%</dd>
          <dt>Paired difference</dt><dd>${(100 * d.mean[i128]).toFixed(1)} ± ${(100 * d.se[i128]).toFixed(1)} points (± one standard error)</dd></dl>
          <p>${verdict(d)} ${+tau() === 0 ? 'With no rater offsets a score carries more information than a yes-or-no comparison.' : 'Each rater’s private zero point is noise in a score and cancels in a comparison.'}</p>`;
      } else {
        const ts = P.taus, sc = ts.map(t => A[t.toFixed(1)].score.mean[i128]), cp = ts.map(t => A[t.toFixed(1)].compare.mean[i128]);
        svg = chart({ W: 660, H: 380, xr: [0, 3], xticks: ts, yr: [0.65, 1], yticks: [0.7, 0.8, 0.9, 1], yfmt: x => Math.round(100 * x) + '%',
          xlabel: 'spread of the raters’ offsets (sd), true returns have sd 1', ylabel: 'pairs ordered correctly', aria: 'Accuracy against rater offset spread',
          series: [{ pts: ts.map((t, i) => [t, sc[i]]), color: K.reward, points: true }, { pts: ts.map((t, i) => [t, cp[i]]), color: K.chosen, points: true }] });
        const rows = ts.map(t => { const d = A[t.toFixed(1)].diff; return `<dt>offset sd ${t}</dt><dd>${(100 * d.mean[i128] >= 0 ? '+' : '')}${(100 * d.mean[i128]).toFixed(1)} ± ${(100 * d.se[i128]).toFixed(1)}</dd>`; }).join('');
        $('#pf-out', el).innerHTML = `<div class="big" style="font-size:1.2em">Comparisons minus scores, points</div><dl>${rows}</dl><p>The comparison curve is flat: the offsets cancel exactly. The crossover lies between offsets of 0.5 and 1, about the spread of the true returns.</p>`;
      }
      $('#pf-chart', el).innerHTML = svg;
    }
    draw();
  }

  // ------------------------------------------------------------------ the KL dial (explore)
  function dial() {
    const el = $('#w-dial'), Q = D.dial; if (!el || !Q) return;
    body(el, `
      <div class="row"><label for="kd-b">β <input id="kd-b" type="range" min="-3" max="1.6" step="0.01" value="-0.69"><output id="kd-b-out">0.50</output></label>
        <div class="seg" role="group" aria-label="Reward model" data-seg="rm"></div></div>
      <div class="split"><div class="scroll" id="kd-chart"></div><div class="readout" id="kd-out"></div></div>
      ${legend([{ color: K.frozen, label: 'π<sub>ref</sub>, the frozen reference' }, { color: K.policy, label: 'π*, the best policy for this β' }, { color: K.reward, label: 'reward-model score' }, { color: K.rejected, label: 'true reward, where it differs' }])}
      <p class="src">One prompt with eight possible completions. π* = π<sub>ref</sub> · exp(r/β) / Z maximises E[r] − β·KL(π ‖ π<sub>ref</sub>); <code>checks/ch02_toys.py</code> part C checks it against an iterative solver (largest difference ${Q.worst.toExponential(0)}) and against 20,000 random nearby policies, none of which scores higher.</p>`);
    const rm = seg(el, 'rm', [['true', 'Reward model is right'], ['blind', 'Reward model has a blind spot on y8']], () => draw());
    const beta = () => Math.exp(+$('#kd-b', el).value);
    function draw() {
      const b = beta(), ref = Q.pi_ref, rt = Q.reward, r = rm() === 'blind' ? Q.proxy : Q.reward;
      const lo = ref.map((p, i) => Math.log(p) + r[i] / b), m = Math.max(...lo), e = lo.map(v => Math.exp(v - m)), z = e.reduce((a, c) => a + c, 0), pi = e.map(v => v / z);
      const kl = pi.reduce((a, p, i) => a + (p > 0 ? p * Math.log(p / ref[i]) : 0), 0);
      const Er = pi.reduce((a, p, i) => a + p * r[i], 0), Et = pi.reduce((a, p, i) => a + p * rt[i], 0), E0 = ref.reduce((a, p, i) => a + p * rt[i], 0);
      $('#kd-b-out', el).textContent = b.toFixed(2);
      const W = 660, H = 360, L = 50, T = 20, bw = 26, gw = (W - L - 10) / 8, base = 250, unit = 220;
      let g = `<line x1="${L}" x2="${W - 10}" y1="${base}" y2="${base}" stroke="#888"/>`;
      for (const v of [0.25, 0.5, 0.75, 1]) g += `<line x1="${L}" x2="${W - 10}" y1="${base - v * unit}" y2="${base - v * unit}" stroke="#1d2029"/><text x="${L - 8}" y="${base - v * unit + 4}" text-anchor="end">${v}</text>`;
      g += `<text transform="translate(14 ${base - unit / 2}) rotate(-90)" text-anchor="middle">probability</text>`;
      ref.forEach((p, i) => {
        const x = L + i * gw + gw / 2;
        g += `<rect x="${x - bw - 1}" y="${base - p * unit}" width="${bw}" height="${p * unit}" fill="${K.frozen}" fill-opacity="0.75"/>`;
        g += `<rect x="${x + 1}" y="${base - pi[i] * unit}" width="${bw}" height="${pi[i] * unit}" fill="${K.policy}" fill-opacity="0.9"/>`;
        g += `<text x="${x}" y="${base + 20}" text-anchor="middle" style="fill:#ddd">y${i + 1}</text>`;
        g += `<text x="${x}" y="${base + 42}" text-anchor="middle" style="fill:${K.reward}">${mn(r[i]).replace(/0+$/, '').replace(/\.$/, '')}</text>`;
        if (r[i] !== rt[i]) g += `<text x="${x}" y="${base + 62}" text-anchor="middle" style="fill:${K.rejected}">true ${mn(rt[i]).replace(/0+$/, '').replace(/\.$/, '')}</text>`;
      });
      g += `<text x="${L - 8}" y="${base + 42}" text-anchor="end" style="fill:${K.reward}">r</text>`;
      $('#kd-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Reference and optimal policy over eight completions">${g}</svg>`;
      $('#kd-out', el).innerHTML = `<div class="big">${kl.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">nats of KL from the reference</span></div><dl>
        <dt>Average reward-model score</dt><dd>${mn(Er)}</dd><dt>Average true reward</dt><dd>${mn(Et)} (reference: ${mn(E0)})</dd>
        <dt>Objective E[r] − β·KL</dt><dd>${mn(Er - b * kl)} = β log Z</dd></dl>
        <p>${rm() === 'blind' ? (pi[7] > 0.5 ? `At this β the policy puts ${Math.round(100 * pi[7])}% on y8, the completion the reward model overrates, and the true reward falls below the reference’s. This is over-optimisation in miniature.` : `y8 holds ${(100 * pi[7]).toFixed(1)}% of the probability. The penalty keeps the policy near the reference, where the blind spot costs little.`)
          : (b > 2 ? 'Large β: the policy barely moves from the reference.' : b < 0.15 ? 'Small β: nearly everything goes to the best-scored completion, y5, at a large KL.' : 'In between, probability shifts toward high-reward completions in proportion to exp(r/β).')}</p>`;
    }
    $('#kd-b', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ over-optimisation under best-of-n (measured)
  function bon() {
    const el = $('#w-bon'), B = D.bon; if (!el || !B) return;
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Which rewards" data-seg="y"></div><div class="seg" role="group" aria-label="Horizontal axis" data-seg="x"></div></div>
      <div class="single"><div class="scroll" id="bo-chart"></div></div>
      <div id="bo-legend"></div>
      <p class="src">Lines: exact, by integrating over the distribution of the best of <i>n</i> normal samples. Dots: Monte Carlo, ${B.runs.toLocaleString('en-US')} prompts per <i>n</i>, <i>n</i> = 1, 2, 4, …, 8192; the largest gap from the exact line is ${B.z_max.toFixed(1)} standard errors. KL of best-of-<i>n</i>: log <i>n</i> − (<i>n</i> − 1)/<i>n</i>, checked by integration to ${B.kl_res.toExponential(0)}. <code>checks/ch02_toys.py</code>, part A.</p>`);
    const ymode = seg(el, 'y', [['true', 'True reward'], ['both', 'True reward and reward-model score']], () => draw());
    const xmode = seg(el, 'x', [['kl', 'KL in nats'], ['d', '√KL, Gao et al.’s axis']], () => draw());
    const rows = B.rows;
    function draw() {
      const sq = xmode() === 'd', fx = r => (sq ? Math.sqrt(r.kl) : r.kl), both = ymode() === 'both';
      const xr = sq ? [0, 3] : [0, 8.2], xticks = sq ? [0, 0.5, 1, 1.5, 2, 2.5, 3] : [0, 1, 2, 3, 4, 5, 6, 7, 8];
      const fit = []; for (let i = 0; i <= 120; i++) { const d = 2.85 * i / 120; fit.push([sq ? d : d * d, rows[0].gold + d * (B.fit.alpha - B.fit.beta * d)]); }
      const series = [
        { pts: rows.map(r => [fx(r), r.ctrl]), color: K.grey, width: 1.8, dash: '6 4' },
        { pts: fit, color: K.kl, width: 1.4, dash: '3 3' },
        { pts: rows.map(r => [fx(r), r.gold]), color: K.frozen, width: 2.4 },
        { pts: rows.map(r => [fx(r), r.gold_mc]), color: K.frozen, width: 0.001, points: true },
      ];
      if (both) series.push({ pts: rows.map(r => [fx(r), r.proxy]), color: K.reward, width: 2.4 }, { pts: rows.map(r => [fx(r), r.proxy_mc]), color: K.reward, width: 0.001, points: true });
      const pk = sq ? Math.sqrt(B.kl_peak) : B.kl_peak;
      $('#bo-chart', el).innerHTML = chart({ W: 900, H: 380, xr, xticks, xlabel: sq ? '√KL from the reference' : 'KL from the reference (nats)', yr: both ? [-0.6, 5.6] : [-0.6, 2.4],
        yticks: both ? [0, 1, 2, 3, 4, 5] : [-0.5, 0, 0.5, 1, 1.5, 2], ylabel: 'average reward of the kept answer', aria: 'Best-of-n over-optimisation', series,
        vlines: [{ x: pk, label: `true reward peaks: n = ${B.n_peak}, KL ${B.kl_peak.toFixed(2)}`, color: K.now }] });
      $('#bo-legend', el).innerHTML = legend([{ color: K.frozen, label: 'true reward of the kept answer' }].concat(both ? [{ color: K.reward, label: 'reward-model score of the kept answer' }] : [])
        .concat([{ color: K.grey, label: 'true reward, control: a reward model with the same noise but no taste for length' }, { color: K.kl, label: `Gao et al.’s best-of-n form, gain = d(a − b·d), fitted: a = ${B.fit.alpha.toFixed(2)}, b = ${B.fit.beta.toFixed(2)}` }]));
    }
    draw();
  }

  function all() { timeline(); prefs(); dial(); bon(); }
  try { all(); } catch (e) { console.error('[ch02 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
