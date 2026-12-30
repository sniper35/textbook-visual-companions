/* Lambert, RLHF, Chapter 8 (Direct alignment algorithms) — scenes. Interactive and measured figures are in ch08-widgets.js.
 * Numbers in the scenes are computed here from the formulas on the page; checks/ch08_toy.py and code/ch08_examples.py
 * compute the same ones and their logs are in data/. */
(function () {
  'use strict';
  const { Scene, C, axes, drawRich, arrowTo } = Companion;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const sgn = v => (v < -0.00005 ? '−' : v > 0.00005 ? '+' : '');
  const f = (v, d = 2) => (v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);
  const fs = (v, d = 2) => sgn(v) + Math.abs(v).toFixed(d);
  const sig = z => 1 / (1 + Math.exp(-z));
  const nlsig = z => Math.log1p(Math.exp(-z));          // −log σ(z)

  // One colour per quantity, for the whole book.
  const COL = { pol: C.BLUE, ref: C.TEAL, r: C.GOLD, w: C.ORANGE, Z: C.MAROON_A, beta: C.PURPLE_A, c: C.GREEN, rj: C.RED, u: C.PINK, now: C.YELLOW_D, grey: C.GREY_C };

  const dot = (s, p) => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.fill(); },
    Object.assign({ x: 0, y: 0, r: 6, opacity: 0, color: C.WHITE }, p));
  // An arrow whose ends animate (x1, y1, x2, y2); `label` is drawn beside its middle.
  const arrow = (s, p) => s.custom((ctx, q) => {
    if (Math.hypot(q.x2 - q.x1, q.y2 - q.y1) < 2) return;
    arrowTo(ctx, q.x1, q.y1, q.x2, q.y2, q.color, q.w, 10);
    if (q.label) drawRich(ctx, q.label, (q.x1 + q.x2) / 2 + q.lx, (q.y1 + q.y2) / 2 + q.ly, { size: q.size, font: 'sans', color: q.color, align: q.align });
  }, Object.assign({ x1: 0, y1: 0, x2: 0, y2: 0, color: C.WHITE, w: 3, label: '', lx: 10, ly: 0, size: 15, align: 'left', opacity: 0 }, p));

  // ------------------------------------------------------------------ scene 1: the loss on one pair (8.1.1)
  function sceneLoss() {
    const s = new Scene('#s-loss');
    const beta = 0.1, P = { pc: -12.0, pr: -14.0, rc: -12.5, rr: -13.0 };
    const W = { pc: -13.0, pr: -11.5, rc: -12.5, rr: -13.0 };            // a pair the policy has moved the wrong way
    const sc = p => p.pc - p.rc, sr = p => p.pr - p.rr, h = p => sc(p) - sr(p);
    // Left: one log-prob axis per completion.
    const Y = v => 90 + (-10.5 - v) * 80, xC = 250, xR = 450;
    const axis = s.custom(ctx => {
      ctx.lineWidth = 1; ctx.strokeStyle = '#1d2029';
      for (let v = -11; v >= -15; v--) { ctx.beginPath(); ctx.moveTo(112, Y(v)); ctx.lineTo(520, Y(v)); ctx.stroke(); }
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5;
      for (const x of [xC, xR]) { ctx.beginPath(); ctx.moveTo(x, Y(-10.5)); ctx.lineTo(x, Y(-15)); ctx.stroke(); }
      for (let v = -11; v >= -15; v--) drawRich(ctx, '−' + Math.abs(v), 100, Y(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
      ctx.save(); ctx.translate(44, Y(-12.75)); ctx.rotate(-Math.PI / 2);
      drawRich(ctx, 'log-probability of the whole completion', 0, 0, { size: 14, font: 'sans', color: C.GREY_C, align: 'center' }); ctx.restore();
    }, { opacity: 0 });
    const head = [s.text(hidden({ x: xC, y: 46, text: 'chosen y_{c}', size: 19, color: COL.c, align: 'center' })),
      s.text(hidden({ x: xR, y: 46, text: 'rejected y_{r}', size: 19, color: COL.rj, align: 'center' }))];
    // Chosen column: value labels on the right, shift arrow on the left. Rejected column: the mirror image.
    const tick = (x, color, v, left) => s.custom((ctx, q) => {
      ctx.strokeStyle = color; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(x - 24, Y(q.v)); ctx.lineTo(x + 24, Y(q.v)); ctx.stroke();
      drawRich(ctx, f(q.v, 1), x + (q.left ? -32 : 32), Y(q.v), { size: 15, font: 'sans', color, align: q.left ? 'right' : 'left' });
    }, { v, left, opacity: 0 });
    const refC = tick(xC, COL.ref, P.rc, 0), refR = tick(xR, COL.ref, P.rr, 1), polC = tick(xC, COL.pol, P.rc, 0), polR = tick(xR, COL.pol, P.rr, 1);
    const keyRef = s.text(hidden({ x: 290, y: 486, text: '— π_{ref}', size: 17, color: COL.ref, align: 'center' }));
    const keyPol = s.text(hidden({ x: 410, y: 486, text: '— π_{θ}', size: 17, color: COL.pol, align: 'center' }));
    const shC = arrow(s, { color: COL.c, lx: -12, align: 'right', size: 15 }), shR = arrow(s, { color: COL.rj, lx: 12, size: 15 });
    // Right: the arithmetic and the curve −log σ(z).
    const line = range(4).map(i => s.text(hidden({ x: 600, y: 64 + i * 36, text: '', size: 16, font: 'sans', color: C.GREY_A })));
    const A = axes(s, { x: 620, y: 250, w: 300, h: 200, xr: [-3, 3], yr: [0, 2], xticks: [-3, -2, -1, 0, 1, 2, 3], yticks: [0, 0.5, 1, 1.5, 2],
      xlabel: 'z = β (chosen shift − rejected shift)', ylabel: 'loss', ylabelGap: 40 });
    const curve = A.curve(z => nlsig(z), { color: C.WHITE, width: 2.5 });
    const ln2 = A.hline(Math.log(2), { color: C.GREY_C, dash: [5, 5], label: 'log 2 = 0.693' });
    const pt = A.dot({ vx: 0, vy: Math.log(2), r: 8, color: COL.now });
    const ptLab = s.text(hidden({ x: 0, y: 0, text: '', size: 15, font: 'sans', color: COL.now }));
    const setPt = (t, z, d = 0.8) => { t.to(pt, { vx: z, vy: nlsig(z) }, { dur: d }); t.set(ptLab, { x: A.X(z) + 12, y: A.Y(nlsig(z)) - 18, text: `loss ${nlsig(z).toFixed(4)}` }, { delay: d }); };
    const setTicks = (t, p, d) => { t.to(refC, { v: p.rc }, { dur: d }).to(refR, { v: p.rr }, { dur: d }).to(polC, { v: p.pc }, { dur: d }).to(polR, { v: p.pr }, { dur: d }); };
    const setShifts = (t, p, d) => {
      t.to(shC, { x1: xC - 40, x2: xC - 40, y1: Y(p.rc), y2: Y(p.pc), label: fs(sc(p), 1) }, { dur: d })
        .to(shR, { x1: xR + 40, x2: xR + 40, y1: Y(p.rr), y2: Y(p.pr), label: fs(sr(p), 1) }, { dur: d });
    };

    s.step('One prompt, two completions: the <span class="c-n">chosen</span> one and the <span class="c-bad">rejected</span> one. The frozen <span class="c-t">reference model</span> gives each a log-probability, the sum of its token log-probabilities: −12.5 and −13.0.', t => {
      t.fadeIn([axis, head, keyRef]);
      t.fadeIn([refC, refR]);
    });
    s.step(`The <span class="c-q">policy</span> being trained has moved. It gives the chosen completion ${f(P.pc, 1)} and the rejected one ${f(P.pr, 1)}. What DPO looks at is how far each moved from the reference: the <b>log-ratio</b>, log <i>π<sub>θ</sub></i>/<i>π</i><sub>ref</sub>.`, t => {
      t.fadeIn([polC, polR, keyPol]).to(polC, { v: P.pc }, { dur: 0.9 }).to(polR, { v: P.pr }, { dur: 0.9 }).then(0.1);
      t.set(shC, { x1: xC - 40, x2: xC - 40, y1: Y(P.rc), y2: Y(P.rc) }).set(shR, { x1: xR + 40, x2: xR + 40, y1: Y(P.rr), y2: Y(P.rr) }).fadeIn([shC, shR], { dur: 0.2 });
      setShifts(t, P, 0.7);
    });
    s.step(`Chosen shift ${fs(sc(P), 1)}, rejected shift ${fs(sr(P), 1)}. Their difference, ${f(h(P), 1)}, times <span class="c-u"><i>β</i> = 0.1</span>, is the number inside the sigmoid of eq. (94): <i>z</i> = ${f(beta * h(P), 2)}.`, t => {
      t.set(line[0], { text: `chosen shift  ${fs(sc(P), 1)}`, color: COL.c }).set(line[1], { text: `rejected shift  ${fs(sr(P), 1)}`, color: COL.rj })
        .set(line[2], { text: `z = 0.1 × (${f(sc(P), 1)} − (${f(sr(P), 1)})) = ${f(beta * h(P), 2)}`, color: C.WHITE });
      t.fadeIn(line.slice(0, 3), { lag: 0.35 });
    });
    s.step(`The loss is −log <i>σ</i>(<i>z</i>). Before training the policy equals the reference, both shifts are 0, and every pair starts at log 2 = 0.693. This pair is at <i>z</i> = ${f(beta * h(P), 2)}: loss ${nlsig(beta * h(P)).toFixed(4)}, a little lower.`, t => {
      t.fadeIn(A.frame).then().to(curve, { opacity: 1, u: 1 }, { dur: 1.0 }).fadeIn(ln2).then(0.1);
      t.fadeIn(pt, { dur: 0.3 }).set(ptLab, { x: A.X(0) + 12, y: A.Y(Math.log(2)) - 18, text: 'loss 0.6931' }).fadeIn(ptLab, { dur: 0.3 }).then(0.3);
      t.to(ptLab, { opacity: 0 }, { dur: 0.2 }); setPt(t, beta * h(P)); t.then().to(ptLab, { opacity: 1 }, { dur: 0.3 });
    });
    s.step(`The loss falls as <i>z</i> grows, so training widens the gap between the two shifts. Nothing in it says the chosen log-probability must rise: both may fall, as long as the rejected one falls further. Each shift times <i>β</i> is an <span class="c-r">implicit reward</span>: ${fs(beta * sc(P), 2)} for the chosen, ${fs(beta * sr(P), 2)} for the rejected (eq. 95).`, t => {
      t.set(line[3], { text: `implicit rewards  ${fs(beta * sc(P), 2)}  and  ${fs(beta * sr(P), 2)}`, color: COL.r }).fadeIn(line[3]);
      t.indicate(line[3], { color: COL.r, scale: 1.05 });
    });
    s.step(`A pair the policy has got wrong: the chosen completion fell to ${f(W.pc, 1)} and the rejected rose to ${f(W.pr, 1)}. Now <i>z</i> = ${f(beta * h(W), 2)} and the loss is ${nlsig(beta * h(W)).toFixed(3)}. The gradient weight of eq. (96), <i>σ</i>(−<i>z</i>) = <span class="c-h">${sig(-beta * h(W)).toFixed(3)}</span>, is larger than for the first pair (${sig(-beta * h(P)).toFixed(3)}): wrong pairs get the bigger push.`, t => {
      t.fadeOut(line, { dur: 0.3 }).to(ptLab, { opacity: 0 }, { dur: 0.2 });
      setTicks(t, W, 0.9); setShifts(t, W, 0.9); setPt(t, beta * h(W), 0.9);
      t.then().to(ptLab, { opacity: 1 }, { dur: 0.3 });
      t.set(line[0], { text: `chosen shift  ${fs(sc(W), 1)}`, color: COL.c }).set(line[1], { text: `rejected shift  ${fs(sr(W), 1)}`, color: COL.rj })
        .set(line[2], { text: `z = ${f(beta * h(W), 2)}   weight σ(−z) = ${sig(-beta * h(W)).toFixed(3)}`, color: COL.w });
      t.fadeIn(line.slice(0, 3), { lag: 0.2 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the optimal policy (8.1.2.1)
  const REF = [0.30, 0.25, 0.20, 0.12, 0.08, 0.05], R = [0.2, 1.0, -0.5, 1.6, 0.4, 2.2];
  function sceneOptimal() {
    const s = new Scene('#s-optimal');
    const beta = 1, K = 6, wts = REF.map((p, i) => p * Math.exp(R[i] / beta)), Z = wts.reduce((a, b) => a + b, 0), ps = wts.map(w => w / Z);
    const kl = (p, q) => p.reduce((a, v, i) => a + (v > 1e-12 ? v * Math.log(v / q[i]) : 0), 0);
    const Er = p => p.reduce((a, v, i) => a + v * R[i], 0), J = p => Er(p) - beta * kl(p, REF);
    const best = R.indexOf(Math.max(...R)), greedy = range(K).map(i => (i === best ? 1 : 0));
    const x0 = 120, pitch = 132, base = 392, unit = 400, bw = 40;
    const cx = i => x0 + i * pitch + pitch / 2;
    const barP = (i, color, dx, v0) => s.custom((ctx, q) => {
      const hgt = q.v * unit, x = cx(i) + dx - bw / 2;
      ctx.globalAlpha *= q.fill; ctx.fillStyle = q.color; ctx.fillRect(x, base - hgt, bw, hgt); ctx.globalAlpha /= q.fill;
      ctx.strokeStyle = q.color; ctx.lineWidth = 2; ctx.strokeRect(x, base - hgt, bw, hgt);
      if (q.lab > 0.5) drawRich(ctx, q.v.toFixed(3), cx(i) + dx, base - hgt - 13, { size: 13, font: 'sans', color: q.color, align: 'center' });
    }, { v: v0, fill: 0.55, lab: 1, color, opacity: 0 });
    const refB = range(K).map(i => barP(i, COL.ref, -22, REF[i])), starB = range(K).map(i => barP(i, COL.pol, 22, 0));
    const baseLine = s.line(hidden({ x1: x0, x2: x0 + K * pitch, y1: base, y2: base, color: C.GREY_C, width: 1.5 }));
    const ylab = range(K).map(i => s.text(hidden({ x: cx(i), y: base + 22, text: `y_{${i + 1}}`, size: 19, align: 'center' })));
    const rlab = range(K).map(i => s.text(hidden({ x: cx(i), y: base + 52, text: 'r = ' + f(R[i], 1), size: 16, font: 'sans', color: COL.r, align: 'center' })));
    const head = s.text(hidden({ x: 480, y: 30, text: '', size: 18, font: 'sans', color: C.GREY_A, align: 'center' }));
    const zLab = s.text(hidden({ x: 480, y: 64, text: '', size: 20, color: COL.Z, align: 'center' }));
    const keyR = s.text(hidden({ x: 60, y: 500, text: '■ π_{ref}', size: 17, color: COL.ref }));
    const keyW = s.text(hidden({ x: 190, y: 500, text: '□ π_{ref} · exp(r/β)', size: 17, color: COL.Z }));
    const keyS = s.text(hidden({ x: 420, y: 500, text: '■ π^{*} = π_{ref} · exp(r/β) / Z', size: 17, color: COL.pol }));
    // A small table for the last two steps.
    const rowsT = [['π_{ref}', REF], ['always y_{6}', greedy], ['π^{*}', ps]];
    const tab = s.custom((ctx, q) => {
      const X = [260, 450, 590, 730], y0 = 150, dy = 52;
      ctx.fillStyle = '#000'; ctx.globalAlpha *= 0.88; ctx.fillRect(150, 100, 700, 250); ctx.globalAlpha /= 0.88;
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(150, 100, 700, 250);
      const hd = q.mode > 0.5 ? ['policy', 'β KL(π‖π^{*})', 'β log Z − β KL', 'J'] : ['policy', 'E[r]', 'β KL(π‖π_{ref})', 'J = E[r] − β KL'];
      hd.forEach((h, j) => drawRich(ctx, h, X[j], y0 - 10, { size: 15, font: j ? 'sans' : 'sans', color: j === 1 && q.mode < 0.5 ? COL.r : j === 2 && q.mode < 0.5 ? COL.beta : C.GREY_B, align: 'center' }));
      rowsT.forEach(([name, p], k) => {
        const y = y0 + 40 + k * dy, klS = kl(p, ps), vals = q.mode > 0.5 ? [beta * klS, beta * Math.log(Z) - beta * klS, J(p)] : [Er(p), beta * kl(p, REF), J(p)];
        drawRich(ctx, name, X[0], y, { size: 18, color: k === 2 ? COL.pol : k === 0 ? COL.ref : C.GREY_A, align: 'center' });
        vals.forEach((v, j) => drawRich(ctx, f(v, 3), X[j + 1], y, { size: 17, font: 'sans', color: j === 2 ? C.WHITE : C.GREY_A, align: 'center', bold: j === 2 }));
      });
    }, { opacity: 0, mode: 0 });
    tab.z = 5;

    s.step('One prompt and six completions it could get. Each has a probability under the <span class="c-t">reference model</span> (teal) and a <span class="c-r">reward</span> (gold). The most likely completion, <i>y</i><sub>1</sub>, has a low reward; the best one, <i>y</i><sub>6</sub>, is rare.', t => {
      t.set(head, { text: 'one prompt x, six completions y, β = 1' });
      t.fadeIn([baseLine, ylab, head]).fadeIn(refB, { lag: 0.08 }).then(0.1).fadeIn(rlab, { lag: 0.08 }).fadeIn(keyR);
    });
    s.step(`Multiply each reference probability by exp(<i>r</i>/<i>β</i>). A completion with reward 2.2 is boosted by a factor e<sup>2.2</sup> = 9.0; one with reward −0.5 shrinks by e<sup>−0.5</sup> = 0.61. These are the terms of the partition function, eq. (102).`, t => {
      t.set(starB, { v: 0, color: COL.Z, fill: 0.04 }).fadeIn(starB).fadeIn(keyW);
      starB.forEach((b, i) => t.to(b, { v: wts[i] }, { dur: 1.0, delay: i * 0.08 }));
    });
    s.step(`They no longer sum to 1. Their sum is <span class="c-pi"><i>Z</i>(<i>x</i>) = ${Z.toFixed(3)}</span>. Divide by it and the result is a probability distribution: the optimal policy <span class="c-q"><i>π</i><sup>*</sup></span> of eq. (110).`, t => {
      t.set(zLab, { text: `Z(x) = ${wts.map(w => w.toFixed(3)).join(' + ')} = ${Z.toFixed(3)}` }).fadeIn(zLab).then(0.3);
      starB.forEach((b, i) => t.to(b, { v: ps[i], color: COL.pol, fill: 0.55 }, { dur: 1.0 }));
      t.fadeOut(keyW, { dur: 0.3 }).then().fadeIn(keyS);
    });
    s.step(`<i>π</i><sup>*</sup> keeps the shape of the reference and tilts it toward reward. <i>y</i><sub>6</sub> goes from ${REF[5].toFixed(2)} to ${ps[5].toFixed(3)}; <i>y</i><sub>1</sub> drops from ${REF[0].toFixed(2)} to ${ps[0].toFixed(3)}. Nothing goes to zero: a completion the reference can produce keeps some probability.`, t => {
      t.indicate([ylab[5], ylab[0]], { color: COL.now }).to([refB[5], starB[5]], { fill: 0.9 }, { dur: 0.4 });
    });
    s.step(`Score three policies on the objective (97), <i>J</i> = 𝔼[<i>r</i>] − <i>β</i> KL. The reference earns ${J(REF).toFixed(3)}. Always answering <i>y</i><sub>6</sub> earns the top reward, 2.2, but pays KL = log(1/0.05) = 3.0 and ends at ${J(greedy).toFixed(3)}. <i>π</i><sup>*</sup> earns ${J(ps).toFixed(3)}, the best of the three.`, t => {
      t.to([refB, starB, baseLine, ylab, rlab, zLab, keyR, keyS], { opacity: 0.18 }, { dur: 0.4 }).fadeIn(tab);
    });
    s.step(`Why <i>π</i><sup>*</sup> is the best of all policies: for any <i>π</i>, <i>J</i>(<i>π</i>) = <i>β</i> log <i>Z</i> − <i>β</i> KL(<i>π</i> ‖ <i>π</i><sup>*</sup>), which is eq. (109) multiplied out. The first term does not depend on <i>π</i>, and a KL is zero only when the two distributions are equal (Gibbs’ inequality). So the maximum is <span class="c-pi"><i>β</i> log <i>Z</i> = ${(beta * Math.log(Z)).toFixed(3)}</span>, reached at <i>π</i> = <i>π</i><sup>*</sup>.`, t => {
      t.to(tab, { opacity: 0 }, { dur: 0.25 }).then().set(tab, { mode: 1 }).to(tab, { opacity: 1 }, { dur: 0.35 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: from pi* to the Bradley-Terry likelihood (8.1.2.2)
  function sceneBT() {
    const s = new Scene('#s-bt', { height: 500 });
    const beta = 1, wts = REF.map((p, i) => p * Math.exp(R[i] / beta)), Z = wts.reduce((a, b) => a + b, 0), ps = wts.map(w => w / Z), bZ = beta * Math.log(Z);
    const i1 = 3, i2 = 1;                                                        // y4 (r 1.6) against y2 (r 1.0)
    const imp = [i1, i2].map(i => beta * Math.log(ps[i] / REF[i]));              // r − β log Z
    const X = v => 170 + (v + 0.25) * 280, yA = 170, yB = 320;
    const ax = (y, label) => s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(-0.25), y); ctx.lineTo(X(2.2), y); ctx.stroke();
      for (const v of [0, 0.5, 1, 1.5, 2]) { ctx.beginPath(); ctx.moveTo(X(v), y - 5); ctx.lineTo(X(v), y + 5); ctx.stroke(); drawRich(ctx, String(v), X(v), y + 20, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' }); }
      drawRich(ctx, label, X(-0.25) - 14, y, { size: 17, color: C.GREY_A, align: 'right' });
    }, { opacity: 0 });
    const axA = ax(yA, 'β log π^{*}/π_{ref}'), axB = ax(yB, 'r^{*}(x, y)');
    const dA = imp.map((v, k) => dot(s, { x: X(v), y: yA, r: 9, color: k ? COL.rj : COL.c }));
    const dB = imp.map((v, k) => dot(s, { x: X(v), y: yA, r: 9, color: k ? COL.rj : COL.c }));
    const labA = imp.map((v, k) => s.text(hidden({ x: X(v), y: yA - 26, text: `y_{${[i1, i2][k] + 1}}: ${v.toFixed(3)}`, size: 16, color: k ? COL.rj : COL.c, align: 'center' })));
    const labB = [i1, i2].map((i, k) => s.text(hidden({ x: X(R[i]), y: yB + 44, text: `y_{${i + 1}}: ${R[i].toFixed(3)}`, size: 16, color: k ? COL.rj : COL.c, align: 'center' })));
    const lift = imp.map((v, k) => arrow(s, { x1: X(v), y1: yA + 12, x2: X(v), y2: yA + 12, color: COL.Z, label: k ? '' : '+ β log Z = ' + bZ.toFixed(3), lx: -12, align: 'right', size: 15 }));
    const gap = (y, a, b) => s.custom((ctx, q) => {
      ctx.strokeStyle = COL.now; ctx.lineWidth = 2; const yy = y - 46;
      ctx.beginPath(); ctx.moveTo(X(b), yy + 6); ctx.lineTo(X(b), yy); ctx.lineTo(X(a), yy); ctx.lineTo(X(a), yy + 6); ctx.stroke();
      drawRich(ctx, 'gap ' + (a - b).toFixed(3), (X(a) + X(b)) / 2, yy - 13, { size: 15, font: 'sans', color: COL.now, align: 'center' });
    }, { opacity: 0 });
    const gA = gap(yA - 2, imp[0], imp[1]), gB = gap(yB + 140, R[i1], R[i2]);
    const prob = s.text(hidden({ x: 800, y: 250, text: '', size: 19, color: C.WHITE, align: 'center' }));
    const prob2 = s.text(hidden({ x: 800, y: 285, text: '', size: 15, font: 'sans', color: C.GREY_B, align: 'center' }));
    const loss = s.text(hidden({ x: 480, y: 470, text: 'L_{DPO} = −log σ( β log π_{θ}(y_{c}|x)/π_{ref}(y_{c}|x) − β log π_{θ}(y_{r}|x)/π_{ref}(y_{r}|x) )', size: 20, color: C.WHITE, align: 'center' }));
    const p12 = Math.exp(R[i1]) / (Math.exp(R[i1]) + Math.exp(R[i2]));

    s.step(`Take two completions from the last scene, <i>y</i><sub>4</sub> and <i>y</i><sub>2</sub>, and compute <i>β</i> log <i>π</i><sup>*</sup>/<i>π</i><sub>ref</sub> for each: ${imp[0].toFixed(3)} and ${imp[1].toFixed(3)}. These are known as soon as <i>π</i><sup>*</sup> and <i>π</i><sub>ref</sub> are.`, t => {
      t.fadeIn(axA).fadeIn(dA, { lag: 0.2 }).fadeIn(labA, { lag: 0.2 });
    });
    s.step(`Solve eq. (110) for the reward and it comes back with one extra term, eq. (115): <i>r</i><sup>*</sup> = <i>β</i> log <i>π</i><sup>*</sup>/<i>π</i><sub>ref</sub> + <span class="c-pi"><i>β</i> log <i>Z</i>(<i>x</i>)</span>. Adding ${bZ.toFixed(3)} to both recovers the true rewards, 1.6 and 1.0.`, t => {
      t.fadeIn(axB).fadeIn(dB, { dur: 0.01 }).fadeIn(lift, { dur: 0.2 });
      dB.forEach((d, k) => t.to(d, { x: X(R[[i1, i2][k]]), y: yB }, { dur: 1.2 }));
      lift.forEach((a, k) => t.to(a, { x2: X(R[[i1, i2][k]]), y2: yB - 12 }, { dur: 1.2 }));
      t.then().fadeIn(labB, { lag: 0.15 });
    });
    s.step('<i>Z</i>(<i>x</i>) is a sum over every completion of the prompt, which no one can compute for a language model. It does not matter: it is the same for both completions, so it moves them by the same amount and the gap between them stays the same.', t => {
      t.fadeIn([gA, gB], { lag: 0.3 });
    });
    s.step(`The Bradley-Terry model (eq. 111) uses only that gap: <i>P</i>(<i>y</i><sub>4</sub> ≻ <i>y</i><sub>2</sub>) = <i>σ</i>(1.6 − 1.0) = ${p12.toFixed(4)}. Written with <i>π</i><sup>*</sup> it is <i>σ</i>(${imp[0].toFixed(3)} − ${imp[1].toFixed(3)}), the same number, and <i>Z</i> has gone. That is eq. (119).`, t => {
      t.set(prob, { text: `σ(0.600) = ${p12.toFixed(4)}` }).set(prob2, { text: 'the same from either row' }).fadeIn([prob, prob2]).indicate(prob);
    });
    s.step('Now put the policy being trained in the place of <i>π</i><sup>*</sup> and maximise the likelihood of the labelled pairs. The negative log-likelihood is the DPO loss, eq. (120): the policy is fitted as if it were the optimal policy of some reward, and that reward is never written down.', t => {
      t.to([axA, dA, labA, lift], { opacity: 0.3 }, { dur: 0.4 }).fadeIn(loss);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: preference displacement (8.2)
  function sceneDisplace() {
    const s = new Scene('#s-displace');
    const phi = [[1, 1], [1, 0], [0, 3]], beta = 1, lr = 0.5, steps = 40;
    const rows = []; let th = [0, 0];
    for (let k = 0; k <= steps; k++) {
      const z = phi.map(p => p[0] * th[0] + p[1] * th[1]), m = Math.max(...z), e = z.map(v => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0);
      const lp = e.map(v => Math.log(v / sum));
      rows.push(lp);
      const g = lr * beta * sig(-beta * (lp[0] - lp[1]));
      th = [th[0] + g * (phi[0][0] - phi[1][0]), th[1] + g * (phi[0][1] - phi[1][1])];
    }
    const names = ['chosen c', 'rejected r', 'unseen u'], cols = [COL.c, COL.rj, COL.u];
    const card = (i, y) => s.cell(hidden({ x: 40, y, w: 250, h: 70, radius: 10, stroke: cols[i], text: '', fill: cols[i], fillOpacity: 0.08 }));
    const cards = [card(0, 90), card(1, 190), card(2, 290)];
    const ctext = range(3).map(i => s.text(hidden({ x: 60, y: 125 + 100 * i, text: `${names[i]}   φ = (${phi[i][0]}, ${phi[i][1]})`, size: 18, font: 'sans', color: cols[i] })));
    const dir = s.text(hidden({ x: 165, y: 410, text: 'update direction  φ(c) − φ(r) = (0, 1)', size: 16, font: 'sans', color: COL.now, align: 'center' }));
    const dir2 = s.text(hidden({ x: 165, y: 440, text: 'raises feature 2: u has 3 of it, c has 1', size: 15, font: 'sans', color: C.GREY_B, align: 'center' }));
    const A = axes(s, { x: 410, y: 50, w: 440, h: 350, xr: [0, 40], yr: [-9, 3], xticks: [0, 10, 20, 30, 40], yticks: [-9, -6, -3, 0, 3],
      xlabel: 'DPO step', ylabel: 'log-probability (and margin)', ylabelGap: 46, xaxis: 'zero' });
    const pts = j => rows.map((r, k) => [k, r[j]]);
    const cur = [A.curve(pts(0), { color: COL.c, width: 3 }), A.curve(pts(1), { color: COL.rj, width: 3 }), A.curve(pts(2), { color: COL.u, width: 3 }),
      A.curve(rows.map((r, k) => [k, r[0] - r[1]]), { color: C.WHITE, width: 2.2, dash: [7, 5] })];
    const last = rows[steps];
    const startDots = [A.dot({ vx: 0, vy: rows[0][0], color: COL.u, r: 6 }), A.dot({ vx: 0, vy: 0, color: C.WHITE, r: 5 })];
    const startLab = [s.text(hidden({ x: A.X(0) + 12, y: A.Y(rows[0][0]) + 4, text: 'c, r, u start at −1.10', size: 14, font: 'sans', color: C.GREY_A })),
      s.text(hidden({ x: A.X(0) + 12, y: A.Y(0) - 12, text: 'margin = 0', size: 14, font: 'sans', color: C.WHITE }))];
    const endLab = [s.text(hidden({ x: A.X(40) + 6, y: A.Y(last[0]), text: 'c', size: 17, color: COL.c })), s.text(hidden({ x: A.X(40) + 6, y: A.Y(last[1]), text: 'r', size: 17, color: COL.rj })),
      s.text(hidden({ x: A.X(40) + 6, y: A.Y(last[2]) - 14, text: 'u', size: 17, color: COL.u })), s.text(hidden({ x: A.X(40) + 6, y: A.Y(last[0] - last[1]), text: 'margin', size: 15, font: 'sans', color: C.WHITE }))];
    const hdr = s.text(hidden({ x: 630, y: 505, text: '', size: 15, font: 'sans', color: C.GREY_A, align: 'center' }));

    s.step('A policy over three completions, <i>π</i>(<i>y</i>) ∝ exp(<i>θ</i> · <i>φ</i>(<i>y</i>)), with two shared features. The data has one pair: <span class="c-n">c</span> preferred to <span class="c-bad">r</span>. A third completion, <span class="c-e">u</span>, is in no pair. All three start at probability 1/3, log-probability −1.10.', t => {
      t.fadeIn(cards, { lag: 0.15 }).fadeIn(ctext, { lag: 0.15 }).fadeIn([A.frame, startDots, startLab]);
    });
    s.step('The DPO gradient moves <i>θ</i> along <i>φ</i>(c) − <i>φ</i>(r): c and r share feature 1, so only feature 2 is pushed up. But <span class="c-e">u</span> has more of feature 2 than c does.', t => {
      t.fadeIn([dir, dir2], { lag: 0.4 }).indicate(cards[2], { color: COL.u, scale: 1.05 });
    });
    s.step(`Forty steps of gradient descent on the DPO loss. The <b>margin</b> (dashed) rises from 0 to ${f(last[0] - last[1], 2)}, so by its own measure training succeeds. Both log-probabilities fall: <span class="c-n">c</span> to ${f(last[0], 2)}, <span class="c-bad">r</span> to ${f(last[1], 2)}. The probability went to <span class="c-e">u</span>, which no label mentions: <i>π</i>(u) is now ${Math.exp(last[2]).toFixed(3)}.`, t => {
      t.fadeOut([startDots, startLab], { dur: 0.25 });
      cur.forEach(c => t.set(c, { opacity: 1 }));
      t.to(cur, { u: 1 }, { dur: 3.0, ease: 'linear' }).then().fadeIn(endLab, { lag: 0.1 });
      t.set(hdr, { text: 'chosen down, rejected down further, margin up: the book’s Figure 30' }).fadeIn(hdr);
    });
    s.step(`Takeaway (§8.2): implicit reward parameterizations r(x,y) = β log(π(y|x)/π_ref(y|x)) eliminate separate reward-model training while preserving the exact KL-constrained optimum.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: the book's listing, on three pairs (8.3)
  function sceneListing() {
    const VAR = { beta: COL.beta, policy_chosen_logps: COL.pol, policy_rejected_logps: COL.pol, reference_chosen_logps: COL.ref, reference_rejected_logps: COL.ref,
      pi_logratios: COL.pol, ref_logratios: COL.ref, logits: COL.w, losses: C.WHITE, chosen_rewards: COL.c, rejected_rewards: COL.rj };
    const s = new Scene('#s-listing', { code: { title: 'DPO loss (book p. 121)', lang: 'py', vars: VAR, lines: [
      ['1', 'pi_logratios = policy_chosen_logps'],
      ['', '        - policy_rejected_logps'],
      ['2', 'ref_logratios = reference_chosen_logps'],
      ['', '        - reference_rejected_logps'],
      ['3', 'logits = pi_logratios - ref_logratios'],
      ['4', 'losses = -F.logsigmoid(beta * logits)'],
      ['5', 'chosen_rewards = beta * (policy_chosen_logps'],
      ['', '        - reference_chosen_logps).detach()'],
      ['6', 'rejected_rewards = beta * (policy_rejected_logps'],
      ['', '        - reference_rejected_logps).detach()'],
    ] } });
    const beta = 0.1;
    const pc = [-12.0, -20.5, -8.0], pr = [-14.0, -19.0, -9.5], rc = [-12.5, -20.0, -8.4], rr = [-13.0, -18.0, -9.0];
    const pil = pc.map((v, i) => v - pr[i]), refl = rc.map((v, i) => v - rr[i]), lg = pil.map((v, i) => v - refl[i]);
    const ls = lg.map(v => nlsig(beta * v)), cr = pc.map((v, i) => beta * (v - rc[i])), rj = pr.map((v, i) => beta * (v - rr[i]));
    const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
    const ROWS = [['policy_chosen_logps', pc, COL.pol, 1], ['policy_rejected_logps', pr, COL.pol, 1], ['reference_chosen_logps', rc, COL.ref, 1], ['reference_rejected_logps', rr, COL.ref, 1],
      ['pi_logratios', pil, COL.pol, 1], ['ref_logratios', refl, COL.ref, 1], ['logits', lg, COL.w, 1], ['losses', ls, C.WHITE, 4], ['chosen_rewards', cr, COL.c, 2], ['rejected_rewards', rj, COL.rj, 2]];
    const y0 = 70, dy = 44, X = [320, 490, 660], xm = 840;
    const hdr = ['pair 1', 'pair 2', 'pair 3'].map((h, j) => s.text(hidden({ x: X[j], y: 34, text: h, size: 16, font: 'sans', color: C.GREY_B, align: 'center' })));
    const mh = s.text(hidden({ x: xm, y: 34, text: 'mean', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));
    const lab = ROWS.map(([n, , c], i) => s.text(hidden({ x: 230, y: y0 + i * dy, text: n, size: 15, font: 'mono', color: c, align: 'right' })));
    const cell = ROWS.map(([, v, c, d], i) => v.map((x, j) => s.cell(hidden({ x: X[j] - 66, y: y0 + i * dy - 17, w: 132, h: 34, radius: 5, stroke: c, strokeOpacity: 0.5, text: f(x, d), font: 'sans', textSize: 16, textColor: c }))));
    const means = [7, 8, 9].map(i => s.text(hidden({ x: xm, y: y0 + i * dy, text: f(mean(ROWS[i][1]), ROWS[i][3]), size: 16, font: 'sans', color: ROWS[i][2], align: 'center' })));
    const sep = s.line(hidden({ x1: 40, x2: 920, y1: y0 + 3.5 * dy, y2: y0 + 3.5 * dy, color: C.GREY_D, width: 1 }));
    const acc = s.text(hidden({ x: xm, y: y0 + 9 * dy + 40, text: 'accuracy 3/3', size: 15, font: 'sans', color: C.GREY_A, align: 'center' }));
    const tv = (n, v) => s.v(n, v);

    s.step('The listing takes four numbers per pair: the summed log-probability of the chosen and of the rejected completion, under the <span class="c-q">policy</span> and under the <span class="c-t">reference</span>. Three pairs, <i>β</i> = 0.1.', { hl: [], tok: ['policy_chosen_logps', 'policy_rejected_logps', 'reference_chosen_logps', 'reference_rejected_logps'], watch: { beta: '0.1' } }, t => {
      t.fadeIn([hdr, sep]).fadeIn(lab.slice(0, 4), { lag: 0.08 }).fadeIn(cell.slice(0, 4).flat(), { lag: 0.04 });
    });
    const stepRow = (i, cap, hl, tok, trace, extra) => s.step(cap, { hl, tok, watch: { beta: '0.1' }, trace }, t => {
      t.fadeIn(lab[i]).fadeIn(cell[i], { lag: 0.25 }).then(0.1).indicate(cell[i], { color: COL.now, scale: 1.08, lag: 0.1 });
      if (extra) extra(t);
    });
    stepRow(4, `Line 1: how much more the policy likes the chosen completion than the rejected one. Pair 2 is negative: the policy still prefers the rejected completion, by 1.5 nats.`, ['1'], ['pi_logratios', 'policy_chosen_logps', 'policy_rejected_logps'],
      `${tv('pi_logratios', 'pi_logratios[0]')} = ${tv('policy_chosen_logps', '−12.0')} − (${tv('policy_rejected_logps', '−14.0')}) = ${tv('pi_logratios', '2.0')}`);
    stepRow(5, 'Line 2: the same gap under the reference. Pair 2 is −2.0: the reference preferred the rejected completion even more.', ['2'], ['ref_logratios', 'reference_chosen_logps', 'reference_rejected_logps'],
      `${tv('ref_logratios', 'ref_logratios[1]')} = ${tv('reference_chosen_logps', '−20.0')} − (${tv('reference_rejected_logps', '−18.0')}) = ${tv('ref_logratios', '−2.0')}`);
    stepRow(6, 'Line 3: the difference of the two gaps. Pair 2 comes out positive, +0.5: DPO scores the <i>change</i> from the reference, and the policy has moved half a nat in the right direction even though it still ranks the pair the wrong way.', ['3'], ['logits', 'pi_logratios', 'ref_logratios'],
      `${tv('logits', 'logits[1]')} = ${tv('pi_logratios', '−1.5')} − (${tv('ref_logratios', '−2.0')}) = ${tv('logits', '0.5')}`);
    stepRow(7, `Line 4: the loss per pair, −log <i>σ</i>(0.1 × logits). With <i>β</i> = 0.1 the logits are scaled down tenfold, so all three losses sit just under log 2 = 0.693. The trainer minimises their mean, ${mean(ls).toFixed(4)}.`, ['4'], ['losses', 'beta', 'logits'],
      `${tv('losses', 'losses[0]')} = −log σ(${tv('beta', '0.1')} × ${tv('logits', '1.5')}) = ${tv('losses', ls[0].toFixed(4))}`, t => t.then(0.1).fadeIn(means[0]).fadeIn(mh));
    s.step(`Lines 5 and 6: the implicit rewards, <i>β</i> times each completion’s own shift. They are detached: logged, never differentiated. Every pair has chosen reward above rejected reward, so the logged <b>accuracy</b> is 3/3; the logged <b>margin</b> is the mean gap, ${f(mean(cr) - mean(rj), 4)}.`, { hl: ['5', '6'], tok: ['chosen_rewards', 'rejected_rewards', 'beta'], watch: { beta: '0.1' },
      trace: `${tv('chosen_rewards', 'chosen_rewards[0]')} = ${tv('beta', '0.1')} × (−12.0 − (−12.5)) = ${tv('chosen_rewards', '0.05')}` }, t => {
      t.fadeIn([lab[8], lab[9]]).fadeIn(cell[8], { lag: 0.2 }).fadeIn(cell[9], { lag: 0.2 }).then(0.1).fadeIn([means[1], means[2], acc]);
    });
    s.step(`Takeaway (§8.3): Bradley-Terry pairwise margins depend only on reward differences between chosen and rejected completions, cancelling prompt-dependent partition constants Z(x).`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: synthetic preference data (8.4)
  function sceneSynthetic() {
    const s = new Scene('#s-synthetic');
    const box = (x, y, w, h, text, color, o = {}) => s.cell(hidden(Object.assign({ x, y, w, h, radius: 8, text, font: 'sans', textSize: 15, stroke: color, textColor: color, fill: color, fillOpacity: 0.07 }, o)));
    const prompt = box(30, 230, 120, 56, 'prompt x', C.GREY_A);
    const models = ['model A', 'model B', 'model C', 'model D'].map((m, i) => box(210, 80 + i * 100, 130, 50, m, C.GREY_B));
    const comps = range(4).map(i => box(400, 80 + i * 100, 120, 50, `y_{${i + 1}}`, C.GREY_A, { font: 'math', textSize: 19 }));
    const judge = box(580, 215, 130, 86, 'LLM judge', COL.r);
    const scores = [7.5, 4.0, 8.5, 6.0];
    const sc = range(4).map(i => s.text(hidden({ x: 535, y: 105 + i * 100, text: '', size: 15, font: 'sans', color: COL.r })));
    const outC = box(770, 150, 160, 56, 'chosen: y_{3}', COL.c, { font: 'math', textSize: 18 }), outR = box(770, 310, 160, 56, 'rejected: y_{2}', COL.rj, { font: 'math', textSize: 18 });
    const ar = [];
    const link = (x1, y1, x2, y2, c = C.GREY_C) => { const a = s.arrow(hidden({ x1, y1, x2, y2, color: c, width: 2, headSize: 8 })); ar.push(a); return a; };
    const a1 = models.map((m, i) => link(150, 258, 208, 105 + i * 100)), a2 = models.map((m, i) => link(342, 105 + i * 100, 398, 105 + i * 100));
    const a3 = comps.map((m, i) => link(522, 105 + i * 100, 578, 258, C.GREY_D)), a4 = [link(712, 245, 768, 180, COL.c), link(712, 275, 768, 336, COL.rj)];
    const note = s.text(hidden({ x: 480, y: 505, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const tag = s.text(hidden({ x: 275, y: 46, text: '', size: 15, font: 'sans', color: COL.pol, align: 'center' }));

    s.step('How most DAA datasets are made (UltraFeedback and its successors): a prompt goes to a pool of different models, and each writes a completion.', t => {
      t.fadeIn(prompt).fadeIn(a1, { lag: 0.08 }).fadeIn(models, { lag: 0.08 }).then().fadeIn(a2, { lag: 0.08 }).fadeIn(comps, { lag: 0.08 });
    });
    s.step('A strong model acts as judge and scores every completion. The highest score becomes <span class="c-n">chosen</span>; a lower one becomes <span class="c-bad">rejected</span>. No human reads the pair.', t => {
      t.fadeIn(a3, { lag: 0.06 }).fadeIn(judge).then(0.1);
      scores.forEach((v, i) => t.set(sc[i], { text: String(v) }));
      t.fadeIn(sc, { lag: 0.1 }).then(0.1).fadeIn(a4).fadeIn([outC, outR], { lag: 0.2 }).indicate(comps[2], { color: COL.c }).indicate(comps[1], { color: COL.rj });
    });
    s.step('Tülu 3 (late 2024) found the data has to be partly <b>on-policy</b>: one of the pool is the model about to be trained, so that some completions come from the space it actually generates in.', t => {
      t.to(models[0], { stroke: COL.pol, textColor: COL.pol, fill: COL.pol }, { dur: 0.5 }).set(models[0], { text: 'the policy' }).set(tag, { text: 'the model being trained' }).fadeIn(tag);
    });
    s.step('Olmo 3 and SmolLM 3 (2025) took a different line, <b>delta learning</b>: chosen from a large model (Qwen 3 32B), rejected from a small one (Qwen 3 0.6B). The bet is that the size of the quality gap matters more than which models wrote the two completions.', t => {
      t.fadeOut([tag, sc, judge, a3, a4], { dur: 0.3 }).set(models[0], { text: 'model A', stroke: C.GREY_B, textColor: C.GREY_B, fill: C.GREY_B });
      t.to(models[2], { stroke: COL.c, textColor: COL.c, fill: COL.c }, { dur: 0.4 }).set(models[2], { text: 'Qwen 3 32B' });
      t.to(models[1], { stroke: COL.rj, textColor: COL.rj, fill: COL.rj }, { dur: 0.4 }).set(models[1], { text: 'Qwen 3 0.6B' });
    });
    s.step('A judge brings its own tastes into the labels: frontier judges are known to prefer longer answers and answers in their own style. A model trained on the pairs learns those tastes too.', t => {
      t.set(models[1], { text: 'model B', stroke: C.GREY_B, textColor: C.GREY_B, fill: C.GREY_B }).set(models[2], { text: 'model C', stroke: C.GREY_B, textColor: C.GREY_B, fill: C.GREY_B });
      t.fadeIn([judge, a3, a4, sc]).set(note, { text: 'the labels carry the judge’s biases: length, and a preference for its own style' }).fadeIn(note).indicate(judge, { color: COL.r });
    });
    s.step(`Takeaway (§8.4): probability displacement occurs whenever chosen and rejected completions share high token overlap or unnormalized likelihood drifts downward on both.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: offline against online (8.5)
  function sceneOnline() {
    const s = new Scene('#s-online', { height: 470 });
    const box = (x, y, w, h, text, color) => s.cell(hidden({ x, y, w, h, radius: 10, text, font: 'sans', textSize: 16, stroke: color, textColor: color, fill: color, fillOpacity: 0.07 }));
    const ttl = [s.text(hidden({ x: 240, y: 36, text: 'offline (DPO as in the book)', size: 18, font: 'sans', color: C.GREY_A, align: 'center' })),
      s.text(hidden({ x: 720, y: 36, text: 'online (online DPO, RL)', size: 18, font: 'sans', color: C.GREY_A, align: 'center' }))];
    const dsOff = box(140, 80, 200, 64, 'fixed preference pairs', C.GREY_A), upOff = box(140, 210, 200, 64, 'DPO update', COL.beta), polOff = box(140, 340, 200, 64, 'policy π_{θ}', COL.pol);
    const aOff = [s.arrow(hidden({ x1: 240, y1: 146, x2: 240, y2: 207, color: C.GREY_C, width: 2.5 })), s.arrow(hidden({ x1: 240, y1: 276, x2: 240, y2: 337, color: C.GREY_C, width: 2.5 }))];
    const src = s.text(hidden({ x: 254, y: 176, text: 'written before training, by other models', size: 14, font: 'sans', color: C.GREY_B }));
    const pol = box(620, 80, 200, 64, 'policy π_{θ}', COL.pol), smp = box(800, 210, 140, 64, 'sample 2', COL.u), lab = box(620, 340, 200, 64, 'judge or RM labels', COL.r), up = box(500, 210, 140, 64, 'update', COL.beta);
    const aOn = [s.arrow(hidden({ x1: 822, y1: 120, x2: 868, y2: 207, color: C.GREY_C, width: 2.5 })), s.arrow(hidden({ x1: 868, y1: 276, x2: 822, y2: 360, color: C.GREY_C, width: 2.5 })),
      s.arrow(hidden({ x1: 618, y1: 360, x2: 572, y2: 276, color: C.GREY_C, width: 2.5 })), s.arrow(hidden({ x1: 572, y1: 207, x2: 618, y2: 120, color: C.GREY_C, width: 2.5 }))];
    const cross = s.text(hidden({ x: 240, y: 440, text: 'the policy never writes the data it learns from', size: 15, font: 'sans', color: COL.rj, align: 'center' }));
    const loop = s.text(hidden({ x: 720, y: 440, text: 'each round labels what the current policy writes', size: 15, font: 'sans', color: COL.c, align: 'center' }));

    s.step('Offline: the preference pairs exist before training starts, written by other models or by an earlier version of this one. DPO makes passes over them; the policy is updated but never asked to write anything.', t => {
      t.fadeIn(ttl[0]).fadeIn([dsOff, src]).fadeIn(aOff[0]).fadeIn(upOff).fadeIn(aOff[1]).fadeIn(polOff).then(0.1).fadeIn(cross);
    });
    s.step('Online: each round, the current policy writes completions, a judge or reward model labels them, and the update uses those labels. Online DPO keeps the DPO loss and adds this loop; RL methods have had it from the start.', t => {
      t.fadeIn(ttl[1]).fadeIn(pol).fadeIn(aOn[0]).fadeIn(smp).fadeIn(aOn[1]).fadeIn(lab).fadeIn(aOn[2]).fadeIn(up).fadeIn(aOn[3]).then(0.1).fadeIn(loop);
    });
    s.step('The difference that matters is coverage. Offline pairs say nothing about completions the policy starts to favour after training begins, and nothing stops probability from flowing there (Scene 4). An online loop sees those completions and gets them labelled.', t => {
      t.indicate([smp, lab], { color: COL.now, scale: 1.06 }).indicate(cross, { color: COL.rj, scale: 1.04 });
    });
    s.step(`Takeaway (§8.5): iterative online preference collection closes the off-policy distribution gap that limits purely static DPO datasets.`, t => { t.wait(0.2); });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch08]', fn.name, e); } };
  
  function sceneIpoKto() {
    const s = new Scene('#s-ipo-kto');
    const hdr = s.text({ x: 480, y: 46, text: 'Direct Alignment Variants: DPO vs IPO vs SimPO vs KTO', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'DPO (Log-Sigmoid)', sub: 'Unbounded margin push', col: C.BLUE },
      { title: 'IPO (Squared Target)', sub: 'Fixed margin 1/(2β)', col: C.TEAL },
      { title: 'SimPO / KTO', sub: 'Ref-free / Unpaired', col: C.GOLD }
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
    s.step('Standard DPO minimizes −log σ(β Δlog(π/π_ref)): when deterministic pairs have zero noise, optimal margins diverge toward +∞.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Deterministic preference limit: DPO pushes π(y_w)/π(y_l) → ∞ regardless of β > 0' }).fadeIn(readout);
    });
    s.step('Identity Preference Optimization (IPO) regresses the implicit log-ratio gap onto a finite target 1/(2β), halting runaway margins.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'IPO loss: (Δlog(π/π_ref) − 1/(2β))² enforces a bounded equilibrium margin' });
    });
    s.step('SimPO replaces the frozen reference forward pass with length-normalized average log-likelihood plus a target margin γ.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'SimPO: saves 50% reference memory via length-normalized log π(y|x) / |y| − γ' });
    });
    s.step('KTO (Kahneman-Tversky Optimization) learns directly from unpaired thumbs-up / thumbs-down signals against a KL baseline.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'KTO: works on binary +1/−1 feedback logs without requiring matched completion pairs' });
    });
    s.step('All direct alignment methods trade online exploration for simplicity, motivating hybrid iterative DPO or online GRPO.', t => {
      t.indicate(boxes[0], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Synthesis: choose IPO/regularization when pairs are noisy; iterate online when compute allows' });
    });
    s.done();
  }


  [sceneLoss, sceneOptimal, sceneBT, sceneDisplace, sceneListing, sceneSynthetic, sceneOnline, sceneIpoKto].forEach(run);
})();
