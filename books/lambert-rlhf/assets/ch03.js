/* Lambert, RLHF, Chapter 3 (Training overview) — scenes. Interactive and measured figures are in ch03-widgets.js. */
(function () {
  'use strict';
  const { Scene, C, drawRich, axes } = Companion;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const sgn = v => (v < -0.0005 ? '−' : v > 0.0005 ? '+' : '');
  const f2 = v => (v < -0.0049 ? '−' : '') + Math.abs(v).toFixed(2);
  const fs2 = v => (Math.abs(v) < 0.005 ? '0.00' : sgn(v) + Math.abs(v).toFixed(2));
  const f3 = v => (v < -0.0005 ? '−' : '') + Math.abs(v).toFixed(3);

  // The book's colour key, for the whole book.
  const K = {
    policy: C.BLUE, frozen: C.TEAL, reward: C.GOLD, adv: C.ORANGE, value: C.MAROON_A, kl: C.PURPLE_A,
    good: C.GREEN, bad: C.RED, sample: C.PINK, now: C.YELLOW, prompt: C.GREY_C, state: C.GREY_A,
  };

  // A box with a coloured outline and a faint fill of the same colour.
  const box = (s, o) => s.cell(hidden(Object.assign({ radius: 10, fill: o.stroke || C.GREY_B, fillOpacity: 0.12, font: 'sans', textSize: 17, textColor: C.WHITE, lineWidth: 2 }, o)));
  // A polyline with an arrowhead, drawn up to `progress` of its length.
  function path(s, pts, o = {}) {
    return s.custom((ctx, p) => {
      if (p.progress <= 0) return;
      const seg = [], P = p.pts || pts; let L = 0;
      for (let i = 1; i < P.length; i++) { const d = Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]); seg.push(d); L += d; }
      let left = L * p.progress, end = P[0], prev = P[0];
      ctx.strokeStyle = p.color; ctx.fillStyle = p.color; ctx.lineWidth = o.width || 2.5; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      if (o.dash) ctx.setLineDash(o.dash);
      ctx.beginPath(); ctx.moveTo(P[0][0], P[0][1]);
      for (let i = 1; i < P.length && left > 0; i++) {
        const f = Math.min(1, left / seg[i - 1]);
        end = [P[i - 1][0] + (P[i][0] - P[i - 1][0]) * f, P[i - 1][1] + (P[i][1] - P[i - 1][1]) * f]; prev = P[i - 1];
        ctx.lineTo(end[0], end[1]); left -= seg[i - 1];
      }
      ctx.stroke(); ctx.setLineDash([]);
      if (o.head !== false) {
        const a = Math.atan2(end[1] - prev[1], end[0] - prev[0]), hs = 11;
        ctx.beginPath(); ctx.moveTo(end[0], end[1]);
        ctx.lineTo(end[0] - hs * Math.cos(a - 0.42), end[1] - hs * Math.sin(a - 0.42));
        ctx.lineTo(end[0] - hs * Math.cos(a + 0.42), end[1] - hs * Math.sin(a + 0.42)); ctx.closePath(); ctx.fill();
      }
    }, { progress: 0, opacity: 0, color: o.color || C.GREY_B });
  }
  const label = (s, x, y, text, color, o = {}) => s.text(hidden(Object.assign({ x, y, text, size: 16, font: 'sans', color: color || C.GREY_A }, o)));

  // ================================================================== scene 1: the RL loop and eq. (1), on the thermostat
  function sceneLoop() {
    const VAR = { s: K.state, a: K.policy, r: K.reward, rho0: K.frozen, pi: K.policy, p: K.frozen, logp: C.WHITE, s2: K.state };
    const s = new Scene('#s-loop', { code: { title: 'One episode, and log p(τ) of eq. (1)', lang: 'py', vars: VAR, lines: [
      ['1', 's = sample(rho0)               # room starts somewhere'],
      ['2', 'logp = log(rho0(s))'],
      ['3', 'for t in range(T):'],
      ['4', '    a = sample(pi(· | s))      # heater on or off'],
      ['5', '    r = reward(s, a)           # +1 inside 68..72 °F'],
      ['6', '    s2 = sample(p(· | s, a))   # the room\'s physics'],
      ['7', '    logp += log(pi(a | s)) + log(p(s2 | s, a))'],
      ['8', '    s = s2'],
    ] } });
    // The diagram of fig. 4.
    const agent = box(s, { x: 130, y: 36, w: 210, h: 70, stroke: K.policy, text: 'Agent  π_{θ}(a | s)', font: 'math', textSize: 21 });
    const env = box(s, { x: 130, y: 196, w: 210, h: 70, stroke: K.frozen, text: 'Environment: the room', textSize: 17 });
    const aArr = path(s, [[340, 71], [410, 71], [410, 231], [346, 231]], { color: K.policy });
    const sArr = path(s, [[130, 231], [62, 231], [62, 71], [124, 71]], { color: C.GREY_B });
    const aLab = label(s, 422, 151, 'a_{t}', K.policy, { font: 'math', size: 22 });
    const sLab = label(s, 50, 140, 's_{t}', K.state, { font: 'math', size: 22, align: 'right' });
    const rLab = label(s, 50, 168, 'r_{t}', K.reward, { font: 'math', size: 22, align: 'right' });
    // The temperature strip.
    const TX = v => 500 + (v - 60) * 20.5, TY = 150;
    const strip = s.custom(ctx => {
      ctx.fillStyle = K.reward; ctx.globalAlpha *= 0.22; ctx.fillRect(TX(68), TY - 26, TX(72) - TX(68), 52); ctx.globalAlpha /= 0.22;
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(TX(60), TY); ctx.lineTo(TX(80), TY); ctx.stroke();
      for (let v = 60; v <= 80; v++) { ctx.beginPath(); ctx.moveTo(TX(v), TY - (v % 5 ? 4 : 8)); ctx.lineTo(TX(v), TY + (v % 5 ? 4 : 8)); ctx.stroke(); }
      for (const v of [60, 65, 70, 75, 80]) drawRich(ctx, v + '°', TX(v), TY + 26, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' });
      drawRich(ctx, 'room temperature, °F', TX(70), TY - 74, { size: 15, font: 'sans', color: C.GREY_B, align: 'center' });
      drawRich(ctx, 'reward band', TX(70), TY - 40, { size: 13, font: 'sans', color: K.reward, align: 'center' });
    }, { opacity: 0 });
    const marker = s.custom((ctx, p) => {
      const x = TX(p.v);
      ctx.fillStyle = K.now; ctx.beginPath(); ctx.moveTo(x, TY - 4); ctx.lineTo(x - 9, TY - 20); ctx.lineTo(x + 9, TY - 20); ctx.closePath(); ctx.fill();
      drawRich(ctx, Math.round(p.v) + '°F', x, TY + 50, { size: 16, font: 'sans', color: K.now, align: 'center', bold: true });
    }, { v: 65, opacity: 0 });
    const heat = label(s, 710, 236, '', K.policy, { align: 'center', size: 16 });

    // The trajectory row.
    const st = [65, 67, 69, 70, 69], act = [1, 1, 1, 0];
    const pi = v => (v < 70 ? 0.9 : 0.1), trans = (v, a, v2) => (a ? { 2: 0.6, 1: 0.4 }[v2 - v] : { '-1': 0.7, 0: 0.3 }[v2 - v]);
    const rew = v => (Math.abs(v - 70) <= 2 ? 1 : 0);
    const X0 = 34, PITCH = 99, CW = 80, RY = 318;
    const cx = i => X0 + i * PITCH + CW / 2;
    const cells = range(9).map(i => box(s, { x: X0 + i * PITCH, y: RY, w: CW, h: 46, stroke: i % 2 ? K.policy : K.state,
      text: i % 2 ? (act[(i - 1) / 2] ? 'on' : 'off') : st[i / 2] + '°', textSize: 18, fillOpacity: 0.08 }));
    const tags = range(9).map(i => label(s, cx(i), RY - 16, i % 2 ? `a_{${(i - 1) / 2}}` : `s_{${i / 2}}`, i % 2 ? K.policy : K.state, { font: 'math', size: 17, align: 'center' }));
    const fac = range(9).map(i => {
      const k = Math.floor(i / 2);
      const txt = i === 0 ? 'ρ₀ = 1/21' : i % 2 ? `π = ${(act[k] ? pi(st[k]) : 1 - pi(st[k])).toFixed(1)}` : `p = ${trans(st[k - 1], act[k - 1], st[k]).toFixed(1)}`;
      return label(s, cx(i), RY + 68, txt, i % 2 ? K.policy : K.frozen, { align: 'center', size: 15 });
    });
    const rw = range(4).map(k => label(s, cx(2 * k + 1), RY + 100, `r = ${rew(st[k])}`, K.reward, { align: 'center', size: 15 }));
    const prodTxt = label(s, 480, 494, '', C.WHITE, { align: 'center', size: 17 });

    let logp = Math.log(1 / 21), prod = 1 / 21, G = 0;
    s.step('The loop of fig. 4, on the book’s thermostat. The <span class="c-q">agent</span> sees the <b>state</b> (the room’s temperature), chooses an <b>action</b> (heater on or off), and the room answers with a new temperature and a <span class="c-r">reward</span>: +1 whenever it is within 2° of 70 °F. Below, one episode will be written down, factor by factor.', { hl: [], tok: [] }, t => {
      t.fadeIn([agent, env, strip]).draw([aArr, sArr], { dur: 0.01 }).fadeIn([aArr, sArr, aLab, sLab, rLab]).fadeIn(tags, { to: 0.35, lag: 0.03 });
    });
    s.step('The episode starts by drawing a temperature from the initial-state distribution <span class="c-t"><i>ρ</i><sub>0</sub></span>. Here the room starts anywhere from 60 to 80 °F with equal probability, so 65 °F has probability 1/21. It came out 65 °F.', { hl: ['1', '2'], tok: ['s', 'rho0', 'logp'], watch: { s: '65', logp: f2(logp) } }, t => {
      t.set(marker, { v: 65 }).fadeIn(marker).then(0.1).fadeIn([cells[0], tags[0]]).fadeIn(fac[0], { delay: 0.2 });
      t.set(prodTxt, { text: 'p(τ) = 1/21' }).fadeIn(prodTxt);
    });
    const prodStr = ['1/21'];
    for (let k = 0; k < 4; k++) {
      const a = act[k], v = st[k], v2 = st[k + 1], pa = a ? pi(v) : 1 - pi(v), pt = trans(v, a, v2), r = rew(v);
      prodStr.push(pa.toFixed(1), pt.toFixed(1));
      const lp0 = logp; logp += Math.log(pa) + Math.log(pt); prod *= pa * pt; G += r;
      const why = a ? `It is ${v} °F, below 70, and this policy turns the heater on with probability 0.9.` : `It is ${v} °F, not below 70, so the heater goes on with probability only 0.1. It stays off (probability 0.9).`;
      const cap = `<b><i>t</i> = ${k}.</b> ${why} The reward for this step is <span class="c-r">${r}</span>${r ? ': the room is inside the band' : ''}. The room then moves ${v2 > v ? 'up' : 'down'} to ${v2} °F, an outcome the physics gives probability <span class="c-t">${pt.toFixed(1)}</span>.`;
      s.step(cap, { hl: ['4'], tok: ['a', 'pi', 's'], watch: { s: v + '°', logp: f2(lp0) }, trace: '' }, t => {
        t.set(heat, { text: a ? 'heater ON' : 'heater off', color: a ? K.policy : C.GREY_B }).fadeIn(heat, { dur: 0.25 });
        t.indicate(agent, { dur: 0.5 }).draw(aArr, { dur: 0.01 }).pulse(aArr, { color: K.now }, { dur: 0.6 });
        t.fadeIn([cells[2 * k + 1], tags[2 * k + 1]]).fadeIn(fac[2 * k + 1], { delay: 0.2 }).mark();
        t.hl(['5']).tok(['r', 's', 'a']).watch({ s: v + '°', a: a ? 'on' : 'off', r: String(r), logp: f2(lp0) });
        t.fadeIn(rw[k]).indicate(rw[k], { color: K.reward }).mark();
        t.hl(['6']).tok(['s2', 'p', 's', 'a']).watch({ s: v + '°', a: a ? 'on' : 'off', r: String(r), s2: v2 + '°', logp: f2(lp0) });
        t.indicate(env, { dur: 0.5, color: K.frozen }).to(marker, { v: v2 }, { dur: 0.7 }).then();
        t.fadeIn([cells[2 * k + 2], tags[2 * k + 2]]).fadeIn(fac[2 * k + 2], { delay: 0.2 }).mark();
        t.hl(['7', '8']).tok(['logp', 'pi', 'p']).watch({ s: v2 + '°', a: a ? 'on' : 'off', r: String(r), logp: f2(logp) });
        t.trace(`${s.v('logp')} = ${f2(lp0)} + log ${s.v('pi', pa.toFixed(1))} + log ${s.v('p', pt.toFixed(1))} = ${s.v('logp', f2(logp))}`);
        t.to(prodTxt, { opacity: 0 }, { dur: 0.15 }).then().set(prodTxt, { text: 'p(τ) = ' + prodStr.join(' × ') }).fadeIn(prodTxt, { dur: 0.25 });
        t.fadeOut(heat, { dur: 0.2 });
      });
    }
    s.step(`Multiply every factor and you have eq. (1): <i>p</i>(<i>τ</i>) = ${prod.toExponential(2).replace('e-3', ' × 10<sup>−3</sup>')}, or log <i>p</i>(<i>τ</i>) = ${f2(logp)}. The return of the episode is the sum of the <span class="c-r">rewards</span>, ${G}. Notice which factors carry the policy: only the four <span class="c-q"><i>π</i></span> terms. <span class="c-t"><i>ρ</i><sub>0</sub></span> and <span class="c-t"><i>p</i></span> belong to the room, so the gradient of log <i>p</i>(<i>τ</i>) with respect to the policy’s weights involves the policy alone. Chapter 6 is built on that fact.`,
      { hl: ['7'], tok: ['pi'], watch: { logp: f2(logp), 'return': String(G) }, trace: `p(τ) = e<sup>${f2(logp)}</sup> = ${prod.toExponential(3)}` }, t => {
        t.indicate(range(4).map(k => fac[2 * k + 1]), { color: K.policy, lag: 0.12 });
      });
    s.done();
  }

  // ================================================================== scene 2: CartPole, eqs. (4)-(9)
  const CP = { g: 9.8, mc: 1.0, mp: 0.1, l: 0.5, F: 10, dt: 0.02 };
  function cpStep(st, a) {
    const [x, xd, th, thd] = st, tot = CP.mc + CP.mp, c = Math.cos(th), sn = Math.sin(th);
    const alpha = (a + CP.mp * CP.l * thd * thd * sn) / tot;
    const thAcc = (CP.g * sn - c * alpha) / (CP.l * (4 / 3 - CP.mp * c * c / tot));
    const xAcc = alpha - CP.mp * CP.l * thAcc * c / tot;
    const n = [x + CP.dt * xd, xd + CP.dt * xAcc, th + CP.dt * thd, thd + CP.dt * thAcc];
    return { n, alpha, thAcc, xAcc, done: Math.abs(n[0]) > 2.4 || Math.abs(n[2]) > 12 * Math.PI / 180 };
  }
  function cpRun(st, pol, cap) {
    const out = [st];
    for (let i = 0; i < cap; i++) { const r = cpStep(st, pol(st)); st = r.n; out.push(st); if (r.done) break; }
    return out;
  }
  function sceneCartpole() {
    const VAR = { a: K.policy, alpha: K.frozen, th_acc: K.frozen, x_acc: K.frozen, x: C.WHITE, x_dot: C.WHITE, th: C.WHITE, th_dot: C.WHITE, reward: K.reward, done: K.bad };
    const s = new Scene('#s-cartpole', { code: { title: 'cartpole_step: eqs. (5)–(9)', lang: 'py', vars: VAR, lines: [
      ['5', 'alpha = (a + m_p*l*th_dot**2*sin(th)) / (m_c + m_p)'],
      ['6', 'th_acc = (g*sin(th) - cos(th)*alpha)'],
      ['', '         / (l*(4/3 - m_p*cos(th)**2/(m_c + m_p)))'],
      ['7', 'x_acc = alpha - m_p*l*th_acc*cos(th) / (m_c + m_p)'],
      ['8', 'x, x_dot = x + dt*x_dot, x_dot + dt*x_acc'],
      ['9', 'th, th_dot = th + dt*th_dot, th_dot + dt*th_acc'],
      ['10', 'done = abs(x) > 2.4 or abs(th) > 12°'],
      ['11', 'reward = 0 if done else 1'],
    ] } });
    const UX = 220 / 2.4, X = v => 250 + v * UX, YT = 430, POLE = 2 * CP.l * UX;
    const track = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(-2.4) - 10, YT); ctx.lineTo(X(2.4) + 10, YT); ctx.stroke();
      ctx.setLineDash([4, 5]); ctx.strokeStyle = K.bad; ctx.lineWidth = 1.5;
      for (const v of [-2.4, 2.4]) { ctx.beginPath(); ctx.moveTo(X(v), YT - 70); ctx.lineTo(X(v), YT + 10); ctx.stroke(); drawRich(ctx, (v < 0 ? '−' : '') + '2.4 m', X(v), YT + 24, { size: 13, font: 'sans', color: K.bad, align: 'center' }); }
      ctx.setLineDash([]);
      drawRich(ctx, '0', X(0), YT + 24, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
    }, { opacity: 0 });
    const cart = s.custom((ctx, p) => {
      const cx = X(p.x), top = YT - 34;
      ctx.fillStyle = '#16232b'; ctx.strokeStyle = C.WHITE; ctx.lineWidth = 2; ctx.fillRect(cx - 34, top, 68, 30); ctx.strokeRect(cx - 34, top, 68, 30);
      ctx.fillStyle = C.GREY_B; for (const dx of [-20, 20]) { ctx.beginPath(); ctx.arc(cx + dx, YT - 3, 5, 0, 2 * Math.PI); ctx.fill(); }
      const tx = cx + POLE * Math.sin(p.th), ty = top - POLE * Math.cos(p.th);
      ctx.strokeStyle = '#e8e8e8'; ctx.lineWidth = 6; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(cx, top); ctx.lineTo(tx, ty); ctx.stroke();
      ctx.fillStyle = C.WHITE; ctx.beginPath(); ctx.arc(cx, top, 5, 0, 2 * Math.PI); ctx.fill();
      ctx.setLineDash([3, 4]); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(cx, top); ctx.lineTo(cx, top - POLE - 8); ctx.stroke(); ctx.setLineDash([]);
      if (p.F > 0.01 || p.F < -0.01) {          // the push
        const d = Math.sign(p.F), x0 = cx + d * 40;
        ctx.globalAlpha *= Math.min(1, Math.abs(p.F));
        ctx.strokeStyle = K.policy; ctx.fillStyle = K.policy; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(x0, top + 15); ctx.lineTo(x0 + d * 40, top + 15); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x0 + d * 52, top + 15); ctx.lineTo(x0 + d * 38, top + 7); ctx.lineTo(x0 + d * 38, top + 23); ctx.closePath(); ctx.fill();
      }
      drawRich(ctx, `θ = ${(p.th * 180 / Math.PI).toFixed(1)}°`, cx + 46, top - POLE * 0.55, { size: 15, font: 'sans', color: C.GREY_A });
    }, { x: 0, th: 0.05, F: 0, opacity: 0 });
    const head = label(s, 250, 40, 'state s_{t} = (x, x_dot, θ, θ_dot) · action a_{t} ∈ {−F, +F}', C.GREY_A, { align: 'center', size: 17 });
    // Two plots of θ over time.
    const deg = v => v * 180 / Math.PI;
    const A1 = axes(s, { x: 580, y: 70, w: 340, h: 140, xr: [0, 50], yr: [-15, 15], xticks: [0, 10, 20, 30, 40, 50], yticks: [-12, 0, 12], ylabel: 'θ (°)', ylabelGap: 40 });
    const A2 = axes(s, { x: 580, y: 330, w: 340, h: 140, xr: [0, 500], yr: [-15, 15], xticks: [0, 100, 200, 300, 400, 500], yticks: [-12, 0, 12], ylabel: 'θ (°)', xlabel: 'step', ylabelGap: 40 });
    const t1 = label(s, 750, 50, 'push toward the lean: a = F·sign(θ)', C.GREY_A, { align: 'center', size: 15 });
    const t2 = label(s, 750, 310, 'lean and spin: a = F·sign(θ + 0.5 θ_dot)', C.GREY_A, { align: 'center', size: 15 });
    const lim1 = [A1.hline(12, { color: K.bad, dash: [4, 4] }), A1.hline(-12, { color: K.bad, dash: [4, 4] })];
    const lim2 = [A2.hline(12, { color: K.bad, dash: [4, 4] }), A2.hline(-12, { color: K.bad, dash: [4, 4] })];
    const lean = st => (st[2] > 0 ? CP.F : -CP.F), spin = st => (st[2] + 0.5 * st[3] > 0 ? CP.F : -CP.F);
    const s0 = [0, 0, 0.05, 0];
    const runL = cpRun(s0, lean, 500), runS = cpRun(s0, spin, 500);
    const c1 = A1.curve(runL.map((v, i) => [i, deg(v[2])]), { color: K.policy, width: 2.2 });
    const c2 = A2.curve(runS.map((v, i) => [i, deg(v[2])]), { color: K.policy, width: 2 });
    const end1 = label(s, 0, 0, '', K.bad, { size: 14 });
    const r1 = cpStep(s0, CP.F);
    const ctr = label(s, 250, 170, 'step 0 · return 0', C.GREY_A, { align: 'center', size: 22 });
    const ctrSet = (t, i, d, fell) => t.set(ctr, { text: `step ${i} · return ${fell ? i - 1 : i}` }, { delay: d });
    const W = (st, extra) => Object.assign({ x: f3(st[0]), x_dot: f3(st[1]), th: f3(st[2]), th_dot: f3(st[3]) }, extra || {});

    s.step('CartPole has four state variables, <i>s<sub>t</sub></i> = (<i>x</i>, <i>ẋ</i>, <i>θ</i>, <i>θ̇</i>) in eq. (4): where the cart is, how fast it moves, the pole’s angle from upright and how fast that angle changes. The action is a push of 10 N to the left or right. Here the pole starts leaning 0.05 rad (2.9°) to the right, everything else at 0.', { hl: [], tok: [], watch: W(s0) }, t => {
      t.fadeIn([track, cart, head, ctr]);
    });
    s.step('Push right, <i>a</i> = +10 N. Eq. (5) first: <i>α</i> is the push plus the pole’s centrifugal pull, divided by the total mass 1.1 kg. The pole is not spinning yet, so <i>α</i> = 10 / 1.1.', { hl: ['5'], tok: ['alpha', 'a', 'th_dot', 'th'], watch: W(s0, { a: '+10' }) }, t => {
      t.to(cart, { F: 1 }, { dur: 0.4 }).trace(`${s.v('alpha')} = (${s.v('a', '10')} + 0.05·0²·sin 0.05) / 1.1 = ${s.v('alpha', f3(r1.alpha))}`);
    });
    s.step(`Eq. (6): the pole’s angular acceleration. Gravity pulls the leaning pole further over (<i>g</i> sin <i>θ</i> = ${f3(CP.g * Math.sin(0.05))}), and pushing the cart right swings it back (−cos <i>θ</i>·<i>α</i> = ${f3(-Math.cos(0.05) * r1.alpha)}). The push wins: <i>θ̈</i> = ${f2(r1.thAcc)} rad/s², toward upright.`, { hl: ['6'], tok: ['th_acc', 'alpha', 'th'], watch: W(s0, { a: '+10', alpha: f3(r1.alpha) }) }, t => {
      t.trace(`${s.v('th_acc')} = (${f3(CP.g * Math.sin(0.05))} − ${f3(Math.cos(0.05) * r1.alpha)}) / ${f3(CP.l * (4 / 3 - CP.mp * Math.cos(0.05) ** 2 / 1.1))} = ${s.v('th_acc', f2(r1.thAcc))}`);
    });
    s.step(`Eq. (7): the cart’s acceleration is <i>α</i> corrected for the pole’s swing: <i>ẍ</i> = ${f2(r1.xAcc)} m/s².`, { hl: ['7'], tok: ['x_acc', 'alpha', 'th_acc'], watch: W(s0, { a: '+10', alpha: f3(r1.alpha), th_acc: f2(r1.thAcc) }) }, t => {
      t.trace(`${s.v('x_acc')} = ${f3(r1.alpha)} − 0.05·(${f2(r1.thAcc)})·cos 0.05 / 1.1 = ${s.v('x_acc', f2(r1.xAcc))}`);
    });
    s.step(`Eqs. (8) and (9): one Euler step of Δ<i>t</i> = 0.02 s. Positions move with the <em>old</em> velocities, so <i>x</i> and <i>θ</i> do not change yet; the velocities pick up the accelerations: <i>ẋ</i> = ${f3(r1.n[1])} and <i>θ̇</i> = ${f3(r1.n[3])}. Neither bound is crossed, so the reward for this step is 1.`, { hl: ['8', '9', '10', '11'], tok: ['x', 'x_dot', 'th', 'th_dot', 'x_acc', 'th_acc', 'reward'], watch: W(r1.n, { reward: '1' }) }, t => {
      t.trace(`${s.v('x_dot')} = 0 + 0.02·${f2(r1.xAcc)} = ${s.v('x_dot', f3(r1.n[1]))}<br>${s.v('th_dot')} = 0 + 0.02·(${f2(r1.thAcc)}) = ${s.v('th_dot', f3(r1.n[3]))}`);
      t.to(cart, { F: 0 }, { dur: 0.4 }).set(ctr, { text: 'step 1 · return 1' });
    });
    const nL = runL.length - 1, last = runL[nL];
    s.step(`A policy repeats this every 0.02 s. The obvious one pushes toward the side the pole leans. It keeps the angle small at first, but each push overcorrects and the swings grow. On step ${nL} |<i>θ</i>| passes 12° and the episode ends. The return is ${nL - 1}: one reward for every step that ended with the pole still up.`, { hl: ['10', '11'], tok: ['done', 'reward', 'th'], watch: W(last, { reward: '0', done: 'True' }), trace: '' }, t => {
      t.fadeIn([A1.frame, t1, lim1]).set(c1, { opacity: 1 }).then();
      const d = 0.09;
      runL.forEach((st, i) => { if (i) { t.to(cart, { x: st[0], th: st[2], F: lean(runL[i - 1]) / CP.F * 0.8 }, { dur: d, delay: (i - 1) * d, ease: 'linear' }); ctrSet(t, i, i * d, i === runL.length - 1); } });
      t.to(c1, { u: 1 }, { dur: nL * d, ease: 'linear' }).then();
      t.set(end1, { x: A1.X(nL) + 8, y: A1.Y(0), text: `ends at step ${nL}` }).fadeIn(end1).to(cart, { F: 0 }, { dur: 0.3 });
    });
    const sMax = Math.max(...runS.map(v => Math.abs(deg(v[2]))));
    s.step(`Add the angular velocity to the rule, <i>a</i> = <i>F</i>·sign(<i>θ</i> + 0.5 <i>θ̇</i>), and the pole is caught before it swings past upright. It survives all 500 steps, the usual cap, never leaning more than ${sMax.toFixed(1)}°. (The rule ignores <i>x</i>, and the cart has drifted ${f2(runS[500][0])} m of the 2.4 allowed. Without the cap the episode ends at step ${cpRun(s0, spin, 5000).length - 1}, at the track’s edge.) Same dynamics, same reward, a different policy: the whole of RL is the search for the second kind of rule from the reward alone.`, { hl: [], tok: [], watch: W(runS[500], { reward: '1' }) }, t => {
      t.set(cart, { x: 0, th: 0.05, F: 0 }).set(ctr, { text: 'step 0 · return 0' }).fadeIn([A2.frame, t2, lim2]).set(c2, { opacity: 1 }).then();
      const d = 0.05;
      for (let i = 4; i <= 500; i += 4) { t.to(cart, { x: runS[i][0], th: runS[i][2] }, { dur: d, delay: (i / 4 - 1) * d, ease: 'linear' }); ctrSet(t, i, (i / 4) * d); }
      t.to(c2, { u: 1 }, { dur: 125 * d, ease: 'linear' });
    });
    s.done();
  }

  // ================================================================== scene 3: from the RL loop to the RLHF loop
  function sceneRlhf() {
    const VAR = { s: K.state, a: K.policy, r: K.reward, kl: K.kl, beta: K.kl, J: C.WHITE, ref_logp: K.frozen, logp: K.policy };
    const s = new Scene('#s-rlhf', { code: { title: 'The RLHF loop of fig. 7', lang: 'py', vars: VAR, lines: [
      ['1', 'for step in range(num_steps):'],
      ['2', '    s = prompts.sample(B)      # prompts'],
      ['3', '    a = policy.generate(s)     # completions'],
      ['4', '    r = reward_model(s, a)     # one score each'],
      ['5', '    kl = logp(a|s) - ref_logp(a|s)'],
      ['6', '    J = mean(r - beta * kl)    # eq. (11)'],
      ['7', '    policy.step(grad(J))       # θ ← θ + α∇J'],
    ] } });
    const agent = box(s, { x: 200, y: 230, w: 210, h: 72, stroke: K.policy, text: 'Agent  π_{θ}(a | s)', font: 'math', textSize: 21 });
    const top = box(s, { x: 200, y: 46, w: 210, h: 66, stroke: K.frozen, text: 'Environment', textSize: 18 });
    const rm = box(s, { x: 200, y: 46, w: 210, h: 66, stroke: K.reward, text: 'Reward model r_{θ}(s, a)', font: 'math', textSize: 19 });
    const data = box(s, { x: 10, y: 236, w: 140, h: 60, stroke: K.prompt, text: 'Training data', textSize: 17 });
    const ref = box(s, { x: 200, y: 420, w: 210, h: 60, stroke: K.frozen, text: 'π_{ref}: frozen copy', font: 'math', textSize: 19 });
    const aArr = path(s, [[410, 266], [470, 266], [470, 79], [416, 79]], { color: K.policy });
    const dArr = path(s, [[305, 112], [305, 224]], { color: C.GREY_B });
    const pArr = path(s, [[150, 266], [194, 266]], { color: K.prompt });
    const kl = path(s, [[305, 302], [305, 414]], { color: K.kl, dash: [6, 5], head: false });
    const upd = path(s, [[120, 352], [196, 304]], { color: K.policy });
    const aLab = label(s, 482, 172, 'a_{t}', K.policy, { font: 'math', size: 22 });
    const dLab = label(s, 317, 168, 's_{t+1}, r_{t}', C.GREY_A, { font: 'math', size: 20 });
    const rLab = label(s, 317, 168, 'r: one scalar', K.reward, { size: 17 });
    const aLab2 = label(s, 482, 172, 'a: completion', K.policy, { size: 17 });
    const pLab = label(s, 172, 252, 's', K.prompt, { font: 'math', size: 20, align: 'center' });
    const klLab = label(s, 317, 362, 'β · KL(π_{θ} ‖ π_{ref})', K.kl, { font: 'math', size: 19 });
    const updLab = label(s, 14, 370, 'θ ← θ + α ∇_{θ} J', K.policy, { font: 'math', size: 18 });
    // Right-hand notes: the three changes.
    const RX = 610;
    const note = (y, h, lines, col) => lines.map((l, i) => label(s, RX, y + i * 24, l, i ? C.GREY_A : col, { size: i ? 15 : 17, bold: !i }));
    const n1 = note(60, 0, ['1 · reward model', 'a learned r_{θ}(s, a) replaces', 'the environment’s reward'], K.reward);
    const n2 = note(160, 0, ['2 · no state transitions', 's: a prompt from the dataset', 'a: the whole completion', 'prompt + completion = one episode'], K.prompt);
    const n3 = note(285, 0, ['3 · one reward, no discounting', 'scored once per completion, γ = 1', 'max_{π} E[r_{θ}(s, a)]   (10)'], K.reward);
    const n4 = note(390, 0, ['+ stay near the start', 'max_{π} E[r_{θ}] − β D_{KL}(π ‖ π_{ref})   (11)'], K.kl);

    s.step('The standard RL loop of fig. 4. The environment sends a state and a reward; the agent answers with an action; the next state depends on that action, and the loop goes round for many steps.', { hl: [], tok: [] }, t => {
      t.fadeIn([agent, top]).set([aArr, dArr], { progress: 1 }).fadeIn([aArr, dArr, aLab, dLab]);
    });
    s.step('<b>Change 1.</b> The reward no longer comes from the world. A <span class="c-r">reward model</span> <i>r<sub>θ</sub></i>(<i>s</i>, <i>a</i>), a network trained on human preferences (Chapter 5), scores what the agent wrote. The designer now controls the reward, and pays for it in complexity.', { hl: ['4'], tok: ['r'] }, t => {
      t.fadeOut(top, { dur: 0.4 }).fadeIn(rm, { dur: 0.6 }).fadeIn(n1, { lag: 0.1 });
    });
    s.step('<b>Change 2.</b> There are no state transitions. A state is a <b>prompt</b> drawn from a training set, and the action is the <b>whole completion</b> the model writes. The completion does not decide the next prompt, so one prompt and one completion are a complete episode.', { hl: ['2', '3'], tok: ['s', 'a'] }, t => {
      t.fadeIn(data).set(pArr, { progress: 0, opacity: 1 }).draw(pArr, { dur: 0.5 }).fadeIn(pLab);
      t.fadeOut(aLab, { dur: 0.3 }).fadeIn(aLab2, { delay: 0.3 }).to(aArr, { color: K.policy }).fadeIn(n2, { lag: 0.1 });
    });
    s.step('<b>Change 3.</b> The reward model scores the completion once, as a whole: one number for hundreds of tokens, as in a bandit problem. Every token belongs to the same action, so implementations use <i>γ</i> = 1. The objective loses its sum over time and its discount: eq. (10).', { hl: ['4'], tok: ['r', 'a', 's'] }, t => {
      t.fadeOut(dLab, { dur: 0.3 }).fadeIn(rLab, { delay: 0.3 }).to(dArr, { color: K.reward }, { dur: 0.5 }).fadeIn(n3, { lag: 0.1 });
    });
    s.step('RL usually starts from random weights. RLHF starts from a strong pretrained model, and must not wander far from it. A <span class="c-t">frozen copy</span> <i>π</i><sub>ref</sub> is kept, and a <span class="c-u">KL penalty</span> weighted by <span class="c-u"><i>β</i></span> charges the policy for every bit it moves away: eq. (11). Larger <i>β</i> holds it closer.', { hl: ['5', '6'], tok: ['kl', 'beta', 'logp', 'ref_logp', 'J', 'r'] }, t => {
      t.fadeIn(ref).set(kl, { progress: 0, opacity: 1 }).draw(kl, { dur: 0.6 }).fadeIn(klLab).fadeIn(n4, { lag: 0.1 });
    });
    s.step('Close the loop. The gradient of <i>J</i>, estimated from the batch, updates the policy’s weights: <i>θ</i> ← <i>θ</i> + <i>α</i>∇<sub><i>θ</i></sub><i>J</i>. This is fig. 7. Chapter 6 is about how to estimate that gradient well.', { hl: ['7'], tok: ['J'] }, t => {
      t.set(upd, { progress: 0, opacity: 1 }).draw(upd, { dur: 0.7 }).fadeIn(updLab).indicate(agent, { color: K.policy });
    });
    s.done();
  }

  // ================================================================== scene 4: one reward per completion, a penalty per token
  function sceneTokens() {
    const VAR = { kl: K.kl, logprobs: K.policy, ref_logprobs: K.frozen, rewards: K.reward, beta: K.kl, last: K.now, scores: K.reward, returns: K.reward, mask: K.prompt };
    const s = new Scene('#s-tokens', { code: { title: 'code/ch03_examples.py · per_token_rewards', lang: 'py', vars: VAR, lines: [
      ['1', 'kl = (logprobs - ref_logprobs) * mask      # (B, L)'],
      ['2', 'rewards = -beta * kl                       # (B, L)'],
      ['3', 'last = L - 1 - mask.flip(-1).argmax(-1)    # (B,)'],
      ['4', 'rewards[arange(B), last] += scores        # (B, L)'],
      ['5', 'returns = rewards.flip(-1).cumsum(-1).flip(-1) * mask'],
    ] } });
    const toks = ['Sky', 'colour', '?', 'It', 'is', 'blue', 'by', 'day'], mask = [0, 0, 0, 1, 1, 1, 1, 1];
    const lp = [0, 0, 0, -1.2, -0.4, -1.6, -0.3, -0.9], rlp = [0, 0, 0, -1.5, -0.5, -1.0, -0.3, -1.4];
    const beta = 0.1, score = 0.8, L = 8;
    const kl = lp.map((v, i) => (v - rlp[i]) * mask[i]);
    const rw0 = kl.map(v => -beta * v), last = 7, rw = rw0.slice(); rw[last] += score;
    const ret = []; { let acc = 0; for (let i = L - 1; i >= 0; i--) { acc += rw[i]; ret[i] = acc * mask[i]; } }
    const X0 = 190, P = 94, CW = 84, cx = i => X0 + i * P + CW / 2;
    const rows = { tok: 46, lp: 120, rlp: 166, kl: 230, rw: 300, ret: 420 };
    const rowLab = (y, txt, col) => label(s, X0 - 14, y, txt, col, { font: 'mono', size: 15, align: 'right' });
    const labs = [rowLab(rows.lp, 'logprobs', K.policy), rowLab(rows.rlp, 'ref_logprobs', K.frozen), rowLab(rows.kl, 'kl', K.kl), rowLab(rows.rw, 'rewards', K.reward), rowLab(rows.ret - 46, 'returns', K.reward)];
    const tokC = toks.map((w, i) => box(s, { x: X0 + i * P, y: rows.tok - 22, w: CW, h: 44, stroke: mask[i] ? K.policy : K.prompt, text: w, textSize: 17, textColor: mask[i] ? C.WHITE : C.GREY_C, fillOpacity: mask[i] ? 0.12 : 0.05 }));
    const brace = [label(s, X0 + 1.5 * P + CW / 2, rows.tok + 36, 'prompt s (masked)', K.prompt, { align: 'center', size: 14 }), label(s, X0 + 5.5 * P + CW / 2, rows.tok + 36, 'completion a: five tokens', K.policy, { align: 'center', size: 14 })];
    const num = (row, vals, col, fmt) => vals.map((v, i) => label(s, cx(i), rows[row], mask[i] ? fmt(v) : '·', mask[i] ? col : C.GREY_D, { align: 'center', size: 17, font: 'sans' }));
    const lpT = num('lp', lp, K.policy, f2), rlpT = num('rlp', rlp, K.frozen, f2), klT = num('kl', kl, K.kl, fs2);
    const rwT = num('rw', rw0, K.reward, fs2);
    // Return bars, growing from a baseline.
    const BY = rows.ret + 40, UNIT = 70;
    const bars = range(L).map(i => Companion.bar(s, { x: cx(i) - 22, y0: BY, w: 44, unit: UNIT, v: 0, color: K.reward, hl: 0.5 }));
    const retT = range(L).map(i => label(s, cx(i), rows.ret - 46, '', K.reward, { align: 'center', size: 17 }));
    const base = s.line(hidden({ x1: X0 + 3 * P - 6, x2: X0 + 8 * P, y1: BY, y2: BY, color: C.GREY_C, width: 1.5 }));
    const scoreTag = label(s, cx(last), rows.rw - 34, '+ r_{θ} = 0.80', K.reward, { align: 'center', size: 16, font: 'math' });
    const sumArr = path(s, [[cx(7), rows.ret - 70], [cx(3), rows.ret - 70]], { color: K.reward, width: 2 });

    s.step('A prompt of three tokens and a completion of five. The reward model will give the completion one number, <span class="c-r">0.80</span>. The trainer has the log-probability of every completion token under the <span class="c-q">policy</span> and under the <span class="c-t">frozen reference</span>. Prompt tokens are masked out of everything.', { hl: [], tok: [] }, t => {
      t.fadeIn([tokC, brace]).fadeIn([labs[0], labs[1], lpT, rlpT], { lag: 0.02 });
    });
    s.step(`The <span class="c-u">log-ratio</span> per token. Where the policy likes a token more than the reference did, it is positive. Their sum, ${f2(kl.reduce((a, b) => a + b, 0))}, is a one-sample estimate of the KL divergence between the two models on this prompt.`, { hl: ['1'], tok: ['kl', 'logprobs', 'ref_logprobs', 'mask'] }, t => {
      t.fadeIn(labs[2]).fadeIn(klT, { lag: 0.08 });
      t.trace(`${s.v('kl')}[3] = ${s.v('logprobs', '−1.20')} − (${s.v('ref_logprobs', '−1.50')}) = ${s.v('kl', '+0.30')}`);
    });
    s.step('Every token pays <span class="c-u"><i>β</i></span> times its log-ratio as a negative reward, with <i>β</i> = 0.1. A token the policy now favours costs a little; the third token, which the policy likes less than the reference, earns a little.', { hl: ['2'], tok: ['rewards', 'beta', 'kl'], watch: { beta: '0.1' } }, t => {
      t.fadeIn(labs[3]).fadeIn(rwT, { lag: 0.08 });
      t.trace(`${s.v('rewards')}[5] = −${s.v('beta', '0.1')} × (${s.v('kl', '−0.60')}) = ${s.v('rewards', '+0.06')}`);
    });
    s.step('Find the last completion token. With prompt tokens in front it is not at <code>mask.sum() − 1</code>; it is the last 1 in the mask, position 7.', { hl: ['3'], tok: ['last', 'mask'], watch: { beta: '0.1', last: '7' }, trace: '' }, t => {
      t.indicate(tokC[last], { color: K.now });
    });
    s.step(`The reward model’s score lands on that token alone: ${fs2(rw0[last])} + 0.80 = ${fs2(rw[last])}. This is change 3 of Scene 3 in code: one scalar for the whole completion, attached where the completion ends.`, { hl: ['4'], tok: ['rewards', 'scores', 'last'], watch: { beta: '0.1', last: '7', scores: '0.80' } }, t => {
      t.fadeIn(scoreTag).then(0.3).to(rwT[last], { opacity: 0 }, { dur: 0.2 }).then().set(rwT[last], { text: fs2(rw[last]) }).fadeIn(rwT[last], { dur: 0.3 }).indicate(rwT[last], { color: K.reward });
      t.trace(`${s.v('rewards')}[7] = ${fs2(rw0[last])} + ${s.v('scores', '0.80')} = ${s.v('rewards', fs2(rw[last]))}`);
    });
    s.step(`With <i>γ</i> = 1 the return at each token is the plain sum of the rewards from there to the end, a reversed cumulative sum. The score reaches every token undiscounted: the first token’s return is 0.80 − 0.1 × ${f2(kl.reduce((a, b) => a + b, 0))} = ${f2(ret[3])}, which is <i>r</i> − <i>β</i>·KL of eq. (11) for this one sample.`, { hl: ['5'], tok: ['returns', 'rewards', 'mask'], watch: { beta: '0.1', last: '7', scores: '0.80' }, trace: '' }, t => {
      t.fadeIn([labs[4], base]).set(sumArr, { progress: 0, opacity: 1 }).draw(sumArr, { dur: 1.2 });
      for (let i = L - 1; i >= 3; i--) {
        t.set(retT[i], { text: fs2(ret[i]) }, { delay: (L - 1 - i) * 0.3 }).fadeIn(bars[i], { delay: (L - 1 - i) * 0.3, dur: 0.2 }).to(bars[i], { v: ret[i] }, { delay: (L - 1 - i) * 0.3, dur: 0.4 }).fadeIn(retT[i], { delay: (L - 1 - i) * 0.3, dur: 0.3 });
      }
      t.then().trace(`${s.v('returns')}[3] = ${[3, 4, 5, 6, 7].map(i => fs2(rw[i])).join(' ')} summed = ${s.v('returns', f2(ret[3]))}`);
    });
    s.done();
  }

  // ================================================================== scene 5: eq. (11) on five completions
  function sceneKl() {
    const D = (window.CH03 && window.CH03.kl) || { r: [0.1, 0.6, 1.0, 1.2, 2.0], pi_ref: [0.45, 0.25, 0.15, 0.10, 0.05] };
    const r = D.r, ref = D.pi_ref, n = r.length;
    const opt = b => { const lg = ref.map((p, i) => Math.log(p) + r[i] / b), m = Math.max(...lg), e = lg.map(v => Math.exp(v - m)), z = e.reduce((a, c) => a + c, 0); return e.map(v => v / z); };
    const stats = pi => { const er = pi.reduce((a, p, i) => a + p * r[i], 0), kl = pi.reduce((a, p, i) => a + (p > 0 ? p * Math.log(p / ref[i]) : 0), 0); return { er, kl }; };
    const s = new Scene('#s-kl');
    const X0 = 70, P = 92, BW = 34, Y0 = 400, U = 300;
    const cx = i => X0 + i * P + P / 2;
    const refB = range(n).map(i => Companion.bar(s, { x: cx(i) - BW - 2, y0: Y0, w: BW, unit: U, v: ref[i], color: K.frozen, hl: 0.15 }));
    const piB = range(n).map(i => Companion.bar(s, { x: cx(i) + 2, y0: Y0, w: BW, unit: U, v: ref[i], color: K.policy, hl: 0.7, label: v => v.toFixed(2), size: 14 }));
    const xl = range(n).map(i => label(s, cx(i), Y0 + 22, `a_{${i + 1}}`, C.GREY_A, { font: 'math', align: 'center', size: 18 }));
    const rl = range(n).map(i => label(s, cx(i), Y0 + 50, `r = ${r[i].toFixed(1)}`, K.reward, { align: 'center', size: 15 }));
    const baseL = s.line(hidden({ x1: X0, x2: X0 + n * P, y1: Y0, y2: Y0, color: C.GREY_C, width: 1.5 }));
    const legend = [label(s, X0, 40, '■ π_{ref}, frozen', K.frozen, { size: 15 }), label(s, X0 + 160, 40, '■ π*, the best policy for this β', K.policy, { size: 15 })];
    const A = axes(s, { x: 600, y: 70, w: 320, h: 300, xr: [0, 3.2], yr: [0.4, 2.1], xticks: [0, 1, 2, 3], yticks: [0.5, 1, 1.5, 2], xlabel: 'KL(π* ‖ π_{ref})', ylabel: 'E[r] under π*', ylabelGap: 44 });
    const betas = Array.from({ length: 121 }, (_, i) => Math.exp(Math.log(0.03) + i * (Math.log(40) - Math.log(0.03)) / 120));
    const fpts = betas.map(b => { const q = stats(opt(b)); return [q.kl, q.er]; }).sort((a, b) => a[0] - b[0]);
    const frontier = A.curve(fpts, { color: K.kl, width: 2.5 });
    const ghost = A.curve(fpts, { color: K.kl, width: 1.2, u: 1, dash: [4, 5] });
    const st0 = stats(ref);
    const dotP = A.dot({ vx: 0, vy: st0.er, color: K.now, r: 7 });
    const read = label(s, 760, 450, '', C.WHITE, { align: 'center', size: 18, font: 'math' });
    const read2 = label(s, 760, 482, '', C.GREY_A, { align: 'center', size: 16 });
    const stepB = [Infinity, 2, 0.5, 0.2, 0.05];
    let prevDots = [];
    s.step(`One prompt, five possible completions. The <span class="c-t">reference model</span> mostly writes <i>a</i><sub>1</sub>, which the <span class="c-r">reward model</span> rates at 0.1. The rare <i>a</i><sub>5</sub> gets 2.0. With <i>β</i> very large, the best policy is the reference itself: expected reward ${f3(st0.er)}, KL 0.`, t => {
      t.fadeIn([refB, piB, xl, rl, baseL, legend, A.frame]).fadeIn(ghost, { to: 0.45 }).fadeIn(dotP);
      t.set(read, { text: 'β = ∞' }).set(read2, { text: `E[r] = ${f3(st0.er)}   KL = 0.000` }).fadeIn([read, read2]);
    });
    stepB.slice(1).forEach((b, j) => {
      const pi = opt(b), q = stats(pi), obj = q.er - b * q.kl;
      const cap = j === 0 ? `Lower <span class="c-u"><i>β</i></span> to ${b}. The maximiser of eq. (11) has a closed form, <i>π</i>*(<i>a</i>) ∝ <i>π</i><sub>ref</sub>(<i>a</i>) exp(<i>r</i>(<i>a</i>)/<i>β</i>): reweight the reference by exponentiated reward. Probability shifts toward high reward, a little: E[<i>r</i>] = ${f3(q.er)} for a KL of ${f3(q.kl)}.`
        : j === 1 ? `<i>β</i> = ${b}. Now <i>a</i><sub>5</sub>, once a 5% event, is the most likely completion at ${(100 * pi[4]).toFixed(0)}%. Expected reward ${f3(q.er)}, KL ${f3(q.kl)} nats. The yellow dot walks along the <span class="c-u">frontier</span> of what each KL budget can buy.`
          : j === 2 ? `<i>β</i> = ${b}: ${(100 * pi[4]).toFixed(1)}% on <i>a</i><sub>5</sub>, E[<i>r</i>] = ${f3(q.er)}, KL ${f3(q.kl)}. Each further step along the frontier buys less reward for more KL.`
            : `<i>β</i> = ${b}: the policy has collapsed onto the single highest-scoring completion. If <i>a</i><sub>5</sub> scores 2.0 because the reward model is wrong about it, the optimiser has found the flaw and spent everything on it. That is over-optimisation (Chapter 14), and the KL term is the first defence (Chapter 15).`;
      s.step(cap, t => {
        piB.forEach((bb, i) => t.to(bb, { v: pi[i] }, { dur: 1.0 }));
        const q0 = j ? stats(opt(stepB[j])) : st0;
        if (j === 0) { t.set(frontier, { opacity: 1 }); }
        const lo = q0.kl, hi = q.kl;
        t.to(frontier, { u: Math.min(1, (hi - fpts[0][0]) / (fpts[fpts.length - 1][0] - fpts[0][0]) + 0.002) }, { dur: 1.0 });
        void lo;
        t.to(dotP, { vx: q.kl, vy: q.er }, { dur: 1.0 });
        t.to(read, { opacity: 0 }, { dur: 0.15 }).to(read2, { opacity: 0 }, { dur: 0.15 }).then()
          .set(read, { text: `β = ${b}` }).set(read2, { text: `E[r] = ${f3(q.er)}   KL = ${f3(q.kl)}   objective = ${f3(obj)}` }).fadeIn([read, read2], { dur: 0.3 });
      });
    });
    void prevDots;
    s.done();
  }

  // ================================================================== scene 6: where each tool of 3.1.5 sits
  function sceneTools() {
    const s = new Scene('#s-tools', { height: 400 });
    const pre = box(s, { x: 30, y: 210, w: 140, h: 60, stroke: C.GREY_B, text: 'Base model', textSize: 17 });
    const pol = box(s, { x: 260, y: 210, w: 170, h: 60, stroke: K.policy, text: 'Policy π_{θ}', font: 'math', textSize: 20 });
    const rm = box(s, { x: 260, y: 50, w: 170, h: 60, stroke: K.reward, text: 'Reward model', textSize: 17 });
    const prefs = box(s, { x: 30, y: 50, w: 150, h: 60, stroke: K.good, text: 'y_{c} ≻ y_{r} pairs', font: 'math', textSize: 18 });
    const gen = box(s, { x: 520, y: 210, w: 160, h: 60, stroke: K.sample, text: 'N completions', textSize: 17 });
    const a1 = path(s, [[170, 240], [254, 240]], { color: C.GREY_B });
    const a2 = path(s, [[180, 80], [254, 80]], { color: K.good });
    const a3 = path(s, [[430, 240], [514, 240]], { color: K.sample });
    const a4 = path(s, [[600, 210], [600, 80], [436, 80]], { color: K.sample });
    const a5 = path(s, [[345, 110], [345, 204]], { color: K.reward });
    const a6 = path(s, [[600, 270], [600, 330], [345, 330], [345, 276]], { color: K.good });
    const a7 = path(s, [[105, 110], [105, 150], [320, 150], [320, 204]], { color: K.good, dash: [6, 5] });
    const tags = {
      ift: label(s, 212, 228, 'IFT', C.WHITE, { align: 'center', size: 15, bold: true }),
      rmT: label(s, 217, 68, 'fit', K.good, { align: 'center', size: 14 }),
      rs: label(s, 470, 348, 'keep the best, SFT on them', K.good, { align: 'center', size: 15 }),
      pg: label(s, 357, 160, 'r → gradient step', K.reward, { size: 15 }),
      daa: label(s, 112, 172, 'no reward model', K.good, { size: 15 }),
    };
    const card = label(s, 706, 60, '', C.WHITE, { size: 20, bold: true });
    const card2 = [0, 1, 2, 3, 4, 5].map(i => label(s, 706, 100 + i * 26, '', C.GREY_A, { size: 15 }));
    const setCard = (t, title, col, lines) => {
      t.to([card, ...card2], { opacity: 0 }, { dur: 0.15 }).then().set(card, { text: title, color: col });
      card2.forEach((c, i) => t.set(c, { text: lines[i] || '' }));
      t.fadeIn([card, ...card2], { dur: 0.3 });
    };
    const all = [a1, a2, a3, a4, a5, a6, a7];
    s.step('The parts every post-training method is built from: a pretrained <b>base model</b>, the <span class="c-q">policy</span> being trained, <span class="c-n">preference pairs</span> (a chosen completion <i>y<sub>c</sub></i> and a rejected one <i>y<sub>r</sub></i>), a <span class="c-r">reward model</span>, and <span class="c-e">samples</span> drawn from the policy. Each tool of Section 3.1.5 wires some of them together.', t => {
      t.fadeIn([pre, pol, rm, prefs, gen]);
      setCard(t, 'The toolbox', C.WHITE, ['Ch 4 · instruction fine-tuning', 'Ch 5 · reward modelling', 'Ch 6 · policy gradients', 'Ch 8 · direct alignment', 'Ch 9 · rejection sampling']);
    });
    const go = (cap, on, title, col, lines, extra) => s.step(cap, t => {
      all.forEach(a => { if (!on.includes(a)) t.to(a, { opacity: 0 }, { dur: 0.3 }); });
      Object.values(tags).forEach(x => t.to(x, { opacity: 0 }, { dur: 0.3 }));
      t.then();
      on.forEach(a => { t.set(a, { progress: 0, opacity: 1 }).draw(a, { dur: 0.6 }); });
      (extra || []).forEach(x => t.fadeIn(x, { delay: 0.3 }));
      setCard(t, title, col, lines);
    });
    go('<b>Instruction fine-tuning</b> (Chapter 4) comes first in every modern recipe. The base model imitates curated question–answer examples and becomes a policy that answers in chat format.', [a1], 'Instruction fine-tuning', K.policy, ['imitate demonstrations', 'next-token loss on answers', 'always the first stage'], [tags.ift]);
    go('<b>Reward modelling</b> (Chapter 5) fits a network to the preference pairs, so that it scores chosen completions above rejected ones. It then stands in for a human judge.', [a2], 'Reward modelling', K.reward, ['learn r_θ from y_c ≻ y_r', 'a scalar per completion', 'the target RLHF optimises'], [tags.rmT]);
    go('<b>Rejection sampling</b> (Chapter 9), the simplest RLHF method. Sample <i>N</i> completions per prompt, let the reward model score them, keep the best and fine-tune on those, as in instruction tuning.', [a3, a4, a6], 'Rejection sampling', K.good, ['sample N, score, filter', 'then plain SFT', 'no RL machinery'], [tags.rs]);
    go('<b>Policy gradients</b> (Chapter 6): the loop of Scene 3. Completions are scored and the scores drive a gradient step on the policy’s weights, regularised toward the reference.', [a3, a4, a5], 'Policy gradients', K.reward, ['REINFORCE, PPO, GRPO …', 'online: samples from the', 'current policy every step'], [tags.pg]);
    go('<b>Direct alignment</b> (Chapter 8), such as DPO, skips the reward model and the sampling: the preference pairs train the policy directly through a classification-style loss.', [a7], 'Direct alignment', K.good, ['DPO and relatives', 'offline: a fixed dataset', 'no reward model, no rollouts'], [tags.daa]);
    s.done();
  }

  // ================================================================== scene 7: four recipes
  function sceneRecipes() {
    const s = new Scene('#s-recipes');
    const B = (x, y, w, txt, col, sub) => [box(s, { x, y, w, h: 44, stroke: col, text: txt, textSize: 15 }), sub ? label(s, x + w / 2, y + 58, sub, C.GREY_B, { align: 'center', size: 13 }) : null].filter(Boolean);
    const ar = (x1, x2, y) => path(s, [[x1, y], [x2, y]], { color: C.GREY_C, width: 2 });
    const name = (y, t1, t2) => [label(s, 18, y + 14, t1, C.WHITE, { size: 17, bold: true }), label(s, 18, y + 38, t2, C.GREY_B, { size: 13 })];
    // InstructGPT
    const yI = 34;
    const rI = [name(yI, 'InstructGPT', '2022 · 3.2.1'), B(180, yI, 110, 'Base', C.GREY_B), ar(290, 316, yI + 22), B(316, yI, 130, 'SFT', K.policy, '~10K demonstrations'), ar(446, 472, yI + 22),
      B(472, yI, 150, 'Reward model', K.reward, '33K prompts, ranked'), ar(622, 648, yI + 22), B(648, yI, 140, 'PPO', K.policy, '31K prompts'), ar(788, 814, yI + 22), B(814, yI, 130, 'Aligned', K.good)];
    const yT = 150;
    const rT = [name(yT, 'Tülu 3', '2024 · 3.2.2'), B(180, yT, 110, 'Base', C.GREY_B), ar(290, 316, yT + 22), B(316, yT, 130, 'SFT', K.policy, '~1M, mostly synthetic'), ar(446, 472, yT + 22),
      B(472, yT, 150, 'DPO', K.good, '~1M preference pairs'), ar(622, 648, yT + 22), B(648, yT, 140, 'RLVR', K.reward, '~10K prompts'), ar(788, 814, yT + 22), B(814, yT, 130, 'Tülu 3', K.good)];
    const yR = 266;
    const rR = [name(yR, 'DeepSeek R1', '2025 · 3.2.3'), B(180, yR, 110, 'V3-Base', C.GREY_B), ar(290, 304, yR + 22), B(304, yR, 120, 'Cold start', K.policy, 'long-CoT SFT'), ar(424, 438, yR + 22),
      B(438, yR, 120, 'RLVR', K.reward, 'until convergence'), ar(558, 572, yR + 22), B(572, yR, 150, 'RS → SFT', K.good, '~800K, ¾ reasoning'), ar(722, 736, yR + 22), B(736, yR, 110, 'Mixed RL', K.reward, 'rules + RM'), ar(846, 860, yR + 22), B(860, yR, 84, 'R1', K.good)];
    const yM = 390;
    const tch = [0, 1, 2].map(i => box(s, { x: 470, y: yM - 34 + i * 44, w: 200, h: 36, stroke: K.frozen, text: ['teacher 1: writing', 'teacher 2: code', 'teacher N: math'][i], textSize: 15 }));
    const fanIn = [0, 1, 2].map(i => path(s, [[436, yM + 16], [452, yM + 16], [452, yM - 16 + i * 44], [466, yM - 16 + i * 44]], { color: C.GREY_C, width: 2 }));
    const fanOut = [0, 1, 2].map(i => path(s, [[670, yM - 16 + i * 44], [690, yM - 16 + i * 44], [690, yM + 16], [704, yM + 16]], { color: C.GREY_C, width: 2, head: i === 1 }));
    const rM = [name(yM, 'MOPD', '2025–26 · 3.2.4'), B(180, yM - 6, 110, 'Base', C.GREY_B), ar(290, 316, yM + 16), B(316, yM - 6, 120, 'SFT', K.policy), fanIn, tch,
      label(s, 570, yM + 106, 'each: domain SFT + RL', C.GREY_B, { align: 'center', size: 13 }), fanOut, B(704, yM - 6, 120, 'MOPD', K.policy, 'distil all into one'), ar(824, 846, yM + 16), B(846, yM - 6, 98, 'Final', K.good)];
    const rows = [rI, rT, rR, rM];
    const dim = (t, r) => t.to(r.flat(Infinity).filter(Boolean), { opacity: 0.35 }, { dur: 0.4 });
    const show = (t, r) => { const objs = r.flat(Infinity).filter(Boolean); objs.forEach(o => { if (o.p0.progress !== undefined) t.set(o, { progress: 1 }); }); t.fadeIn(objs, { lag: 0.03 }); };
    s.step('<b>InstructGPT</b> (Ouyang et al., 2022), the recipe behind the first ChatGPT. Three stages on top of a base model: supervised fine-tuning on human demonstrations, a reward model from human rankings, and PPO against that reward model.', t => { show(t, rI); });
    s.step('<b>Tülu 3</b> (Lambert et al., 2024), a fully open recipe. The same three stages, each about a hundred times larger in data, mostly synthetic. Preference tuning is DPO on on-policy pairs, and the final RL stage uses <b>verifiable rewards</b> (RLVR): a checker that says whether a math answer is right, not a learned model.', t => { dim(t, rI); show(t, rT); });
    s.step('<b>DeepSeek R1</b> (2025) puts large-scale RLVR at the centre. A small long-chain-of-thought SFT warms the model up, RL runs until convergence, rejection sampling from that checkpoint builds about 800K SFT examples (three quarters reasoning) on which the base model is fine-tuned again, and a final mixed RL stage uses rules and reward models together.', t => { dim(t, rT); show(t, rR); });
    s.step('<b>Multi-teacher on-policy distillation</b> (MiMo-V2-Flash, Nemotron 3 Ultra, Kimi K3, DeepSeek V4, GLM-5). After a shared SFT, several domain experts are each trained with their own SFT and RL; then one student is distilled from all of them on its own samples. The recipe got shallower and wider.', t => { dim(t, rR); show(t, rM); });
    s.step('Read the rows top to bottom: three stages on human data; the same three stages a hundred times larger, partly synthetic and partly verified; one long RL stage at the centre; many experts trained in parallel and distilled into one. The book’s word for the last shift: less <b>depth</b> (iterative versions of one model), more <b>breadth</b> (many specialists). Every row still begins with instruction fine-tuning.', t => {
      rows.forEach(r => t.to(r.flat(Infinity).filter(Boolean), { opacity: 1 }, { dur: 0.4 }));
      t.then(0.2).indicate([rI[3][0], rT[3][0], rR[3][0], rM[3][0]], { color: K.policy, lag: 0.12 });
    });
    s.step(`Takeaway (§3.3): setting γ = 1 in token-level MDPs aligns trajectory return with sequence-level reward while per-token KL penalties shape intermediate logits.`, t => { t.wait(0.2); });
    s.done();
  }

  // ================================================================== scene 8: MOPD, token by token
  function sceneMopd() {
    const VAR = { student_logps: K.policy, teacher_logps: K.frozen, adv: K.adv, per_token: C.WHITE, teacher_of: K.now, mask: K.prompt };
    const s = new Scene('#s-mopd', { code: { title: 'code/ch03_examples.py · mopd_loss', lang: 'py', vars: VAR, lines: [
      ['1', 'teacher_logps = stack([by_name[n][i]'],
      ['', '        for i, n in enumerate(teacher_of)])     # (B, L)'],
      ['2', 'adv = (teacher_logps - student_logps).detach()  # (B, L)'],
      ['3', 'per_token = -adv * student_logps              # (B, L)'],
      ['4', 'return (per_token * mask).sum() / mask.sum()'],
    ] } });
    const stu = box(s, { x: 40, y: 200, w: 170, h: 64, stroke: K.policy, text: 'Student π_{θ}', font: 'math', textSize: 20 });
    const tm = box(s, { x: 700, y: 60, w: 220, h: 56, stroke: K.frozen, text: 'math teacher', textSize: 17 });
    const tc = box(s, { x: 700, y: 340, w: 220, h: 56, stroke: K.frozen, text: 'code teacher', textSize: 17 });
    const ex = [
      { prompt: 'What is 7 × 8?', toks: ['7 × 8', '= 56'], s: [-0.5, -1.0], t: [-0.2, -1.5], who: 'math', y: 70 },
      { prompt: 'Reverse a list in Python', toks: ['return', 'xs[::-1]'], s: [-2.0, -0.1], t: [-1.0, -0.1], who: 'code', y: 300 },
    ];
    const parts = ex.map(e => {
      const pr = label(s, 250, e.y, 's: “' + e.prompt + '”', K.prompt, { size: 16 });
      const tk = e.toks.map((w, i) => box(s, { x: 250 + i * 150, y: e.y + 22, w: 136, h: 40, stroke: K.policy, text: w, textSize: 16 }));
      const sl = e.s.map((v, i) => label(s, 318 + i * 150, e.y + 82, 'student ' + f2(v), K.policy, { align: 'center', size: 15 }));
      const tl = e.t.map((v, i) => label(s, 318 + i * 150, e.y + 106, 'teacher ' + f2(v), K.frozen, { align: 'center', size: 15 }));
      const adv = e.t.map((v, i) => v - e.s[i]);
      const ab = adv.map((v, i) => Companion.bar(s, { x: 300 + i * 150, y0: e.y + 170, w: 36, unit: 30, v: 0, color: K.adv, hl: 0.6 }));
      const al = adv.map((v, i) => label(s, 344 + i * 150, e.y + 170 - (v >= 0 ? Math.max(v * 15, 11) : v * 15), 'A = ' + fs2(v), K.adv, { size: 15 }));
      const zero = s.line(hidden({ x1: 290, x2: 560, y1: e.y + 170, y2: e.y + 170, color: C.GREY_C, width: 1 }));
      const route = path(s, e.who === 'math' ? [[560, e.y + 42], [640, e.y + 42], [640, 88], [694, 88]] : [[560, e.y + 42], [640, e.y + 42], [640, 368], [694, 368]], { color: K.now, width: 2 });
      const gen = path(s, [[210, 232], [230, 232], [230, e.y + 42], [246, e.y + 42]], { color: K.sample, width: 2 });
      return { pr, tk, sl, tl, ab, al, zero, route, gen, adv };
    });
    const lossT = label(s, 40, 524, '', C.WHITE, { size: 18, font: 'sans' });
    s.step('After the shared SFT and the per-domain training, there is one <span class="c-q">student</span> and several <span class="c-t">frozen teachers</span>, each the best model for its own domain. The student will learn from all of them at once.', { hl: [], tok: [] }, t => {
      t.fadeIn([stu, tm, tc]);
    });
    const e0 = ex[0], P0 = parts[0];
    s.step('<b>On-policy</b>: the student writes the completion itself, here for a math prompt. Its log-probability for each token it wrote is recorded.', { hl: [], tok: ['student_logps'], watch: { student_logps: '−0.50, −1.00' } }, t => {
      t.set(P0.gen, { progress: 0, opacity: 1 }).draw(P0.gen, { dur: 0.5 }).fadeIn(P0.pr).fadeIn(P0.tk, { lag: 0.2 }).fadeIn(P0.sl, { lag: 0.2 });
    });
    s.step('<b>Multi-teacher</b>: the prompt is routed to the teacher of its domain, the math teacher, which scores the same tokens. No teacher writes anything.', { hl: ['1'], tok: ['teacher_of', 'teacher_logps'], watch: { student_logps: '−0.50, −1.00', teacher_of: '"math"', teacher_logps: '−0.20, −1.50' } }, t => {
      t.set(P0.route, { progress: 0, opacity: 1 }).draw(P0.route, { dur: 0.6 }).indicate(tm, { color: K.frozen }).fadeIn(P0.tl, { lag: 0.2 });
    });
    s.step(`Each token’s <span class="c-h">advantage</span> is the teacher’s log-probability minus the student’s. The teacher likes the first token more than the student does (${fs2(P0.adv[0])}): push it up. It likes the second less (${fs2(P0.adv[1])}): push it down. A dense signal on every token, where RLVR gives one bit per answer.`, { hl: ['2'], tok: ['adv', 'teacher_logps', 'student_logps'], watch: { adv: P0.adv.map(fs2).join(', ') } }, t => {
      t.fadeIn(P0.zero); P0.ab.forEach((b, i) => t.fadeIn(b, { dur: 0.2 }).to(b, { v: P0.adv[i] }, { dur: 0.6 })); t.fadeIn(P0.al, { delay: 0.4 });
      t.trace(`${s.v('adv')} = ${s.v('teacher_logps', '−0.20')} − (${s.v('student_logps', '−0.50')}) = ${s.v('adv', '+0.30')}`);
    });
    const e1 = ex[1], P1 = parts[1];
    s.step(`A code prompt goes to the code teacher instead. On <code>return</code> the teacher is much surer than the student (${fs2(P1.adv[0])}); on the second token they agree, and the advantage is 0.`, { hl: ['1', '2'], tok: ['teacher_of', 'adv'], watch: { teacher_of: '"math", "code"', adv: P1.adv.map(fs2).join(', ') }, trace: '' }, t => {
      t.set(P1.gen, { progress: 0, opacity: 1 }).draw(P1.gen, { dur: 0.5 }).fadeIn(P1.pr).fadeIn(P1.tk, { lag: 0.2 }).fadeIn(P1.sl, { lag: 0.2 }).then(0.2);
      t.set(P1.route, { progress: 0, opacity: 1 }).draw(P1.route, { dur: 0.6 }).indicate(tc, { color: K.frozen }).fadeIn(P1.tl, { lag: 0.2 }).then(0.2);
      t.fadeIn(P1.zero); P1.ab.forEach((b, i) => t.fadeIn(b, { dur: 0.2 }).to(b, { v: P1.adv[i] }, { dur: 0.6 })); t.fadeIn(P1.al, { delay: 0.4 });
    });
    const sum = -(P0.adv[0] * e0.s[0] + P0.adv[1] * e0.s[1] + P1.adv[0] * e1.s[0] + P1.adv[1] * e1.s[1]) / 4;
    s.step(`The loss is −advantage × log-probability, averaged over the four completion tokens: ${sum.toFixed(4)}. Its gradient raises the tokens with positive advantage and lowers the others. Averaged over what the student might sample, that gradient equals the gradient of the reverse KL from student to teacher (checked to 6 × 10<sup>−8</sup> in the code’s self-test). It is the policy-gradient loss of Chapter 6 with the teacher’s opinion in place of a reward.`, { hl: ['3', '4'], tok: ['per_token', 'adv', 'student_logps', 'mask'], watch: { loss: sum.toFixed(4) } }, t => {
      t.set(lossT, { text: `loss = −(0.3·(−0.5) + (−0.5)·(−1.0) + 1.0·(−2.0) + 0·(−0.1)) / 4 = ${sum.toFixed(4)}` }).fadeIn(lossT);
    });
    s.step(`Takeaway (§3.4): multi-objective and teacher distillation rewards combine cleanly in log-probability space when anchored to a frozen reference checkpoint.`, t => { t.wait(0.2); });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch03]', fn.name, e); } };
  [sceneLoop, sceneCartpole, sceneRlhf, sceneTokens, sceneKl, sceneTools, sceneRecipes, sceneMopd].forEach(run);
  window.CH03_CP = { cpStep, cpRun, CP };     // shared with the CartPole widget
})();
