/* Axler, Linear Algebra Done Right 4e, ch01 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, fade, lerp } = F;
  // Colour key of the book (hero): vector blue, scalar green, subspace purple, map gold, bad red.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, T: C.GOLD, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- Scene 1: C, F, lists vs sets
  (function () {
    if (!document.getElementById('s-complex-field-and-lists')) return;
    const s = new Scene('#s-complex-field-and-lists');
    F.title(s, 'Section 1A (1.1-1.9): the complex plane, the scalar field F, and lists versus sets');
    const P = plane({ x: 30, y: 56, w: 440, h: 410, xr: [-8, 5], yr: [-1, 23], step: 1, xlab: 'Re', ylab: 'Im' });
    const Q = plane({ x: 30, y: 56, w: 440, h: 410, xr: [-3, 4], yr: [-3.6, 3.6], xlab: 'Re', ylab: 'Im', ticks: { x: [1, 2, 3], y: [-3, 3] } });
    const L = F.layer(s, (ctx, p) => {
      // view 0: the product (2 + 3i)(4 + 5i) = -7 + 22i; lengths multiply, angles add
      fade(ctx, 1 - p.v, () => {
        P.draw(ctx);
        const o = [P.X(0), P.Y(0)];
        vec(ctx, ...o, P.X(2), P.Y(3), K.s); tx(ctx, 'α = 2 + 3i', P.X(2) + 42, P.Y(3) + 4, { color: K.s, size: 14 });
        vec(ctx, ...o, P.X(4), P.Y(5), K.v); tx(ctx, 'β = 4 + 5i', P.X(4) + 4, P.Y(5) - 14, { color: K.v, size: 14 });
        vec(ctx, ...o, P.X(-7), P.Y(22), K.T, { u: p.prod });
        fade(ctx, (p.prod - 0.8) * 5, () => { tx(ctx, 'αβ = -7 + 22i', P.X(-7) - 10, P.Y(22), { color: K.T, size: 14.5, align: 'right' }); tx(ctx, '|αβ| = √13 · √41', P.X(-7) - 10, P.Y(20.4), { color: K.T, size: 13.5, align: 'right' }); });
        // angle arcs: arg(2+3i) = 56.3°, arg(4+5i) = 51.3°, sum 107.7° = arg(-7+22i)
        const a1 = Math.atan2(3, 2), a2 = Math.atan2(5, 4);
        ctx.save(); ctx.lineWidth = 2;
        ctx.strokeStyle = K.s; ctx.beginPath(); ctx.arc(...o, 34, 0, -a1, true); ctx.stroke();
        ctx.globalAlpha *= p.prod; ctx.strokeStyle = K.T; ctx.beginPath(); ctx.arc(...o, 52, 0, -(a1 + a2), true); ctx.stroke();
        ctx.restore();
        fade(ctx, p.prod, () => { tx(ctx, 'angles add:', 118, P.Y(6), { size: 13, font: 'sans', color: K.T }); tx(ctx, '56.3° + 51.3° = 107.7°', 118, P.Y(4.9), { size: 13, font: 'sans', color: K.T }); });
      });
      // view 1: the inverse 1/(2 + 3i) = (2 - 3i)/13
      fade(ctx, p.v, () => {
        Q.draw(ctx);
        // R inside C (step 3)
        fade(ctx, p.r, () => {
          ctx.save(); ctx.globalAlpha *= 0.08; ctx.fillStyle = K.v; ctx.fillRect(Q.x, Q.y, Q.w, Q.h); ctx.restore();
          seg(ctx, Q.x, Q.Y(0), Q.x + Q.w, Q.Y(0), K.s, { width: 5 });
          tx(ctx, 'R: the real line', Q.X(-2.9), Q.Y(0) + 18, { size: 13.5, font: 'sans', color: K.s, align: 'left' });
          tx(ctx, 'C: the whole plane', Q.X(-2.9), Q.Y(3.2), { size: 13.5, font: 'sans', color: K.v, align: 'left' });
          tx(ctx, 'F means R or C', Q.X(-1.6), Q.Y(2.4), { size: 15, font: 'sans', color: K.hi });
        });
        const o = [Q.X(0), Q.Y(0)];
        vec(ctx, ...o, Q.X(2), Q.Y(3), K.s); tx(ctx, 'α = 2 + 3i', Q.X(2) + 8, Q.Y(3) + 2, { color: K.s, size: 14, align: 'left' });
        fade(ctx, 1 - p.r * 0.7, () => {
          seg(ctx, Q.X(2), Q.Y(3), Q.X(2), Q.Y(-3), C.GREY_C, { dash: [4, 4], width: 1.4 });
          vec(ctx, ...o, Q.X(2), Q.Y(-3), C.GREY_B, { width: 2 }); tx(ctx, 'ᾱ = 2 - 3i', Q.X(2) + 8, Q.Y(-3), { color: C.GREY_B, size: 14, align: 'left' });
          vec(ctx, ...o, Q.X(2 / 13), Q.Y(-3 / 13), K.T, { width: 3.4, head: 8 });
          dot(ctx, Q.X(2 / 13), Q.Y(-3 / 13), K.T, 4);
          tx(ctx, '1/α = (2 - 3i)/13', Q.X(-0.3), Q.Y(-1.0), { color: K.T, size: 14, align: 'right' });
          tx(ctx, 'a² + b² = 13 > 0', Q.X(-0.3), Q.Y(-1.5), { color: C.GREY_A, size: 13.5, align: 'right', font: 'sans' });
        });
      });
      // right panel: lists versus sets
      const x0 = 500;
      fade(ctx, 0.6 + 0.4 * Math.max(p.list, p.set), () => {
        panel(ctx, x0, 56, 430, 410, { title: 'Lists (1.8) and sets (1.9)', color: K.v });
        fade(ctx, 0.55 + 0.45 * p.list, () => {
          tx(ctx, 'a list of length n: ordered, finite', x0 + 215, 104, { size: 13.5, font: 'sans', color: C.GREY_A });
          slots(ctx, x0 + 60, 120, ['z_{1}', 'z_{2}', '...', 'z_{n}'], { color: K.v, cw: 62 });
          tx(ctx, 'length 0: the empty list ( )', x0 + 215, 182, { size: 13.5, font: 'sans', color: C.GREY_B });
          slots(ctx, x0 + 40, 200, ['x_{1}', 'x_{2}', 'x_{3}', 'x_{4}', '. . .'], { color: K.bad, cw: 58, textColor: C.GREY_B });
          seg(ctx, x0 + 34, 244, x0 + 344, 196, K.bad, { width: 2.5 });
          tx(ctx, 'a sequence has no last entry: not a list', x0 + 215, 260, { size: 13, font: 'sans', color: K.bad });
        });
        fade(ctx, 0.55 + 0.45 * p.set, () => {
          const y = 290;
          slots(ctx, x0 + 30, y, ['3', '5'], { color: K.v, cw: 40 }); tx(ctx, '≠', x0 + 140, y + 19, { size: 20, color: K.bad });
          slots(ctx, x0 + 166, y, ['5', '3'], { color: K.v, cw: 40 });
          tx(ctx, '{3, 5} = {5, 3}', x0 + 340, y + 19, { size: 15.5, color: K.U });
          const y2 = 350;
          slots(ctx, x0 + 30, y2, ['4', '4'], { color: K.v, cw: 40 }); tx(ctx, '≠', x0 + 140, y2 + 19, { size: 20, color: K.bad });
          slots(ctx, x0 + 166, y2, ['4', '4', '4'], { color: K.v, cw: 40 });
          tx(ctx, '{4, 4, 4} = {4}', x0 + 352, y2 + 19, { size: 15.5, color: K.U });
          tx(ctx, 'lists: order and repeats count     sets: neither counts', x0 + 215, 420, { size: 13.5, font: 'sans', color: C.GREY_A });
        });
      });
    }, { v: 0, prod: 1, r: 0, list: 0, set: 0 });
    const n = F.note(s, 'Example 1.2: (2 + 3i)(4 + 5i) = 8 + 10i + 12i − 15 = −7 + 22i.');
    s.step('1.1-1.2: Complex numbers C = {a + bi : a, b ∈ R} obey i<sup>2</sup> = −1 and real distributivity', t => {
      t.set(L, { prod: 0 }); t.to(L, { prod: 1 }, { dur: 1.2 });
      F.say(t, n, 'Example 1.2: (2 + 3i)(4 + 5i) = 8 + 10i + 12i − 15 = −7 + 22i.');
    });
    s.step('1.3-1.5: Every nonzero α = a + bi has unique inverse (a − bi)/(a<sup>2</sup> + b<sup>2</sup>)', t => {
      t.to(L, { v: 1 }, { dur: 0.9 });
      F.say(t, n, 'Because a, b ∈ R not both zero implies a^{2} + b^{2} > 0 strictly.');
    });
    s.step('1.6: Throughout Axler 4e, F denotes either R or C so proofs cover both fields at once', t => {
      t.to(L, { r: 1 }, { dur: 0.8 });
      F.say(t, n, 'Putting C on page 1 unlocks eigenvalues and polynomial zeros cleanly later.');
    });
    s.step('1.8: A list of length n is a finite ordered tuple (z<sub>1</sub>, …, z<sub>n</sub>) (length 0 is ())', t => {
      t.to(L, { list: 1 }, { dur: 0.7 });
      F.say(t, n, 'Infinite sequences (x_{1}, x_{2}, …) are not lists; span and basis apply only to finite lists of vectors.');
    });
    s.step('1.9: Lists keep order and multiplicity, unlike unordered duplicate-free sets', t => {
      t.to(L, { list: 0, set: 1 }, { dur: 0.7 });
      F.say(t, n, '(3, 5) ≠ (5, 3) and (4, 4) ≠ (4, 4, 4), whereas {4, 4} = {4, 4, 4} = {4}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: F^n, +, 0, -x, scalar multiple
  (function () {
    if (!document.getElementById('s-fn-coordinate-geometry')) return;
    const s = new Scene('#s-fn-coordinate-geometry');
    F.title(s, 'Section 1A (1.10-1.18): coordinate space F^n and its two operations');
    const P = plane({ x: 30, y: 52, w: 470, h: 420, xr: [-4.5, 5.5], yr: [-3.5, 5], xlab: 'x_{1}', ylab: 'x_{2}', ticks: { x: [-4, -2, 2, 4], y: [-2, 2, 4] } });
    const x = [3, 1], y = [1, 2.5];
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)];
      // x and y
      vec(ctx, ...O, P.X(x[0]), P.Y(x[1]), K.v); tx(ctx, 'x = (3, 1)', P.X(x[0]) + 8, P.Y(x[1]) + 14, { color: K.v, size: 14, align: 'left' });
      fade(ctx, p.add, () => {
        vec(ctx, ...O, P.X(y[0]), P.Y(y[1]), K.w); tx(ctx, 'y = (1, 2.5)', P.X(y[0]) - 8, P.Y(y[1]) - 4, { color: K.w, size: 14, align: 'right' });
        vec(ctx, P.X(x[0]), P.Y(x[1]), P.X(x[0] + y[0]), P.Y(x[1] + y[1]), K.w, { dash: [5, 4], u: p.add });
        vec(ctx, P.X(y[0]), P.Y(y[1]), P.X(x[0] + y[0]), P.Y(x[1] + y[1]), K.v, { dash: [5, 4], u: p.add });
        vec(ctx, ...O, P.X(4), P.Y(3.5), K.hi, { u: p.add });
        tx(ctx, 'x + y = y + x = (4, 3.5)', P.X(4) - 10, P.Y(3.5) - 14, { color: K.hi, size: 14 });
      });
      fade(ctx, p.zero, () => {
        dot(ctx, ...O, K.hi, 6);
        tx(ctx, '0 = (0, 0)', P.X(0) - 10, P.Y(0) + 18, { color: K.hi, size: 14, align: 'right' });
      });
      fade(ctx, p.neg, () => {
        vec(ctx, ...O, P.X(-3), P.Y(-1), K.bad);
        tx(ctx, '-x = (-3, -1)', P.X(-3) - 4, P.Y(-1) + 18, { color: K.bad, size: 14 });
      });
      fade(ctx, p.sc, () => {
        vec(ctx, ...O, P.X(1.5 * x[0]), P.Y(1.5 * x[1]), K.s, { width: 2, head: 9 });
        tx(ctx, '1.5x', P.X(4.5) + 4, P.Y(1.5) - 12, { color: K.s, size: 14 });
        vec(ctx, ...O, P.X(-1.2 * x[0]), P.Y(-1.2 * x[1]), K.s, { width: 2, head: 9, dash: [5, 4] });
        tx(ctx, '-1.2x', P.X(-3.6) - 4, P.Y(-1.2) - 14, { color: K.s, size: 14 });
      });
      // right: the same objects as coordinate lists
      const rx = 530;
      panel(ctx, rx, 52, 400, 420, { title: 'The same vectors as lists in F^n', color: K.v });
      const row = (y0, label, vals, col, a) => fade(ctx, a, () => {
        tx(ctx, label, rx + 70, y0 + 19, { color: col, size: 15, align: 'right' });
        slots(ctx, rx + 86, y0, vals, { color: col, cw: 52 });
      });
      row(96, 'x', ['3', '1'], K.v, 1);
      row(146, 'y', ['1', '2.5'], K.w, p.add);
      row(196, 'x + y', ['4', '3.5'], K.hi, p.add);
      row(256, '0', ['0', '0'], K.hi, p.zero);
      row(306, '-x', ['-3', '-1'], K.bad, p.neg);
      row(366, '1.5x', ['4.5', '1.5'], K.s, p.sc);
      fade(ctx, p.n, () => {
        tx(ctx, 'x in F^{n}: x = (x_{1}, ..., x_{n}), x_{k} = k-th coordinate', rx + 200, 440, { size: 13.5, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, p.sc, () => tx(ctx, 'λx = (λx_{1}, ..., λx_{n})', rx + 300, 385, { size: 14, color: K.s }));
    }, { add: 0, zero: 0, neg: 0, sc: 0, n: 1 });
    const n = F.note(s, 'Algebra works identically in R^{5000} or C^{4}, where 3D spatial pictures are no longer available.');
    s.step('1.11-1.12: F<sup>n</sup> collects all length-n lists of scalars; x<sub>k</sub> is the k-th coordinate', t => {
      F.say(t, n, 'Algebra works identically in R^{5000} or C^{4}, where 3D spatial pictures are no longer available.');
    });
    s.step('1.13-1.14: Vector addition adds matching coordinates and commutes (x + y = y + x)', t => {
      t.to(L, { add: 1 }, { dur: 1.2 });
      F.say(t, n, 'In R^{2}, moving arrow v tail-to-tip onto u traces diagonal u + v.');
    });
    s.step('1.15-1.16: Context distinguishes vector 0 = (0, …, 0) in F<sup>n</sup> from scalar 0 ∈ F', t => {
      t.to(L, { zero: 1, add: 0.35 }, { dur: 0.7 });
      F.say(t, n, 'In x + 0 = x, the 0 is the length-n zero list, because vector + scalar is undefined.');
    });
    s.step('1.17: Additive inverse −x = (−x<sub>1</sub>, …, −x<sub>n</sub>) satisfies x + (−x) = 0', t => {
      t.to(L, { neg: 1 }, { dur: 0.8 });
      F.say(t, n, 'Geometrically in R^{2}, −x has identical length to x and opposite direction.');
    });
    s.step('1.18: Why not entrywise vector·vector? Linear algebra needs scalar · vector → vector', t => {
      t.to(L, { neg: 0.3, sc: 1 }, { dur: 0.8 });
      F.say(t, n, 'λ · x stretches the arrow by |λ| and reverses its direction whenever λ < 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: fields, F_2, floating point
  (function () {
    if (!document.getElementById('s-fields-digression-f2')) return;
    const s = new Scene('#s-fields-digression-f2');
    F.title(s, 'Book p. 10: other fields, the two-element field F_2, and why floats are not a field');
    const L = F.layer(s, (ctx, p) => {
      // left: nested number systems Q ⊂ R ⊂ C, and F_2 apart
      fade(ctx, 0.6 + 0.4 * p.f, () => {
        panel(ctx, 30, 56, 290, 410, { title: 'Fields obey the laws 1.3', color: K.s });
        blob(ctx, 175, 260, 125, 165, K.v, { fillAlpha: 0.06 }); tx(ctx, 'C', 175, 120, { size: 20, color: K.v });
        blob(ctx, 175, 290, 92, 118, K.s, { fillAlpha: 0.08 }); tx(ctx, 'R', 175, 196, { size: 20, color: K.s });
        blob(ctx, 175, 320, 58, 68, C.GREY_B, { fillAlpha: 0.08 }); tx(ctx, 'Q', 175, 320, { size: 20, color: C.GREY_A });
        fade(ctx, p.clo, () => {
          tx(ctx, 'z² + 1 = 0 has roots ±i in C,', 175, 418, { size: 13, font: 'sans', color: K.v });
          tx(ctx, 'none in R: C is algebraically closed', 175, 436, { size: 13, font: 'sans', color: K.v });
        });
      });
      // middle: F_2 tables and its three lines through 0 covering F_2^2
      fade(ctx, 0.6 + 0.4 * p.f2, () => {
        panel(ctx, 336, 56, 300, 410, { title: 'F_2 = {0, 1}', color: C.ORANGE });
        tx(ctx, '+', 386, 102, { size: 16, color: C.ORANGE }); tx(ctx, '·', 506, 102, { size: 18, color: C.ORANGE });
        F.matrix(ctx, 362, 112, [['0', '1'], ['1', '0']], { cw: 30, ch: 26, color: (r, c) => (r === 1 && c === 0 ? K.hi : C.WHITE) });
        F.matrix(ctx, 482, 112, [['0', '0'], ['0', '1']], { cw: 30, ch: 26 });
        tx(ctx, 'rows and columns: 0, 1', 506, 180, { size: 12.5, font: 'sans', color: C.GREY_C });
        tx(ctx, '1 + 1 = 0', 391, 180, { size: 14, color: K.hi });
        // F_2^2: four points; three lines through 0
        const pt = { '00': [400, 390], '10': [560, 390], '01': [400, 240], '11': [560, 240] };
        const lines = [['10', C.BLUE], ['01', C.TEAL], ['11', C.PINK]];
        fade(ctx, p.f2, () => {
          lines.forEach(([k, col], i) => {
            ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.globalAlpha *= 0.85;
            ctx.beginPath(); ctx.moveTo(...pt['00']); ctx.lineTo(...pt[k]); ctx.stroke(); ctx.restore();
          });
          tx(ctx, 'line {0, (1,0)}', 480, 410, { size: 12.5, font: 'sans', color: C.BLUE });
          tx(ctx, 'line {0, (0,1)}', 380, 316, { size: 12.5, font: 'sans', color: C.TEAL, align: 'right' });
          tx(ctx, 'line {0, (1,1)}', 512, 300, { size: 12.5, font: 'sans', color: C.PINK, align: 'left' });
        });
        for (const k in pt) { dot(ctx, ...pt[k], C.WHITE, 6); tx(ctx, `(${k[0]}, ${k[1]})`, pt[k][0], pt[k][1] + (k[1] === '0' ? 20 : -18), { size: 13.5 }); }
        tx(ctx, 'F_{2}^{2} has exactly 4 points', 486, 448, { size: 13, font: 'sans', color: C.GREY_B });
      });
      // right: positivity and float64
      fade(ctx, 0.6 + 0.4 * Math.max(p.pos, p.fl), () => {
        panel(ctx, 652, 56, 278, 410, { title: 'Order and rounding', color: K.bad });
        fade(ctx, 0.55 + 0.45 * p.pos, () => {
          tx(ctx, 'need ⟨v, v⟩ ≥ 0 (Ch 6)', 791, 100, { size: 14, color: C.GREY_A });
          tx(ctx, 'in F_2: 1 + 1 = 0,', 791, 132, { size: 14, color: C.ORANGE });
          tx(ctx, 'so "1 > 0" would give 0 > 0', 791, 154, { size: 13.5, font: 'sans', color: C.ORANGE });
          tx(ctx, 'in C: i² = -1 < 0 breaks', 791, 186, { size: 14, color: K.v });
          tx(ctx, '"squares are ≥ 0"', 791, 208, { size: 13.5, font: 'sans', color: K.v });
        });
        fade(ctx, 0.55 + 0.45 * p.fl, () => {
          // a float64 grid near 1: spacing 2^-52 above 1, 2^-53 below 1
          const y = 300, xa = 676, xb = 906;
          seg(ctx, xa, y, xb, y, C.GREY_B, { width: 1.5 });
          for (let i = -4; i <= 4; i++) { const xx = 791 + i * 26 * (i < 0 ? 0.5 : 1); seg(ctx, xx, y - 6, xx, y + 6, C.GREY_B, { width: 1.3 }); }
          dot(ctx, 791, y, K.hi, 5); tx(ctx, '1', 791, y + 20, { size: 14, color: K.hi });
          tx(ctx, 'float64 grid near 1', 791, y - 26, { size: 13, font: 'sans', color: C.GREY_A });
          tx(ctx, '1 + 1e-16 rounds back to 1', 791, 344, { size: 13.5, font: 'sans', color: K.bad });
          tx(ctx, '(1 + 1e-16) - 1 = 0', 791, 376, { size: 14, color: K.bad });
          tx(ctx, '1 + (1e-16 - 1) = 1.11e-16', 791, 404, { size: 14, color: K.s });
          tx(ctx, 'addition is not associative', 791, 440, { size: 13.5, font: 'sans', color: C.GREY_A });
        });
      });
    }, { f: 1, clo: 0, f2: 0, pos: 0, fl: 0 });
    const n = F.note(s, 'Most Chapters 1-5 & 8-9 proofs carry over verbatim to arbitrary fields.');
    s.step('Any set with 0 ≠ 1 and +, * obeying 1.3 is a field (Q, R, C, finite fields F<sub>p</sub>)', t => {
      F.say(t, n, 'Most Chapters 1-5 & 8-9 proofs carry over verbatim to arbitrary fields.');
    });
    s.step('Where F = C specifically matters (outside inner products): algebraic closure', t => {
      t.to(L, { clo: 1 }, { dur: 0.7 });
      F.say(t, n, 'Every nonconstant polynomial over C has a root → every operator on finite-dim complex V ≠ {0} has an eigenvalue.');
    });
    s.step('Smallest field F<sub>2</sub> = {0, 1} sets 1 + 1 = 0 (used across CRC/FEC coding & AES)', t => {
      t.to(L, { f: 0, f2: 1 }, { dur: 1 });
      F.say(t, n, 'Watch F_{2}: F_{2}^{2} is the union of its three lines through 0, so the 3-subspace union result 1C.13 fails.');
    });
    s.step('Why Chapters 6-7 restrict F to R or C: inner products require positivity ⟨v, v⟩ ≥ 0', t => {
      t.to(L, { f2: 0.3, pos: 1 }, { dur: 0.8 });
      F.say(t, n, 'No ordering compatible with field arithmetic exists on finite fields or C.');
    });
    s.step('Computational warning: IEEE-754 float64 is not a field (addition is non-associative)', t => {
      t.to(L, { pos: 0.3, fl: 1 }, { dur: 0.8 });
      F.say(t, n, '(1.0 + 1e-16) + (−1.0) = 0.0 ≠ 1.0 + (1e-16 − 1.0) = 1.1102e-16, due to 53-bit significand rounding.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- helpers for scenes 4-9
  const clamp = F.clamp, NONE = '#000000';
  // Crossfade weight of view i while the view index k moves between views.
  const wt = (k, i) => clamp(1 - Math.abs(k - i));
  // A faint yellow band behind a highlighted row.
  const band = (ctx, x, y, w, h, a) => fade(ctx, a, () => {
    ctx.save(); ctx.globalAlpha *= 0.13; ctx.fillStyle = K.hi; ctx.fillRect(x, y, w, h); ctx.restore();
  });
  // The graph of f over [a, b] in frame P.
  const graph = (ctx, P, f, a, b, col, o = {}) => {
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    b = a + (b - a) * (o.u ?? 1);
    for (let i = 0; i <= 160; i++) { const x = a + (b - a) * i / 160, X = P.X(x), Y = P.Y(f(x)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
    ctx.stroke(); ctx.restore();
  };
  // The whole line through the origin with direction d, clipped to frame P.
  const lineThru = (ctx, P, d, col, o = {}) => {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    seg(ctx, P.X(-40 * d[0] + (o.off ? o.off[0] : 0)), P.Y(-40 * d[1] + (o.off ? o.off[1] : 0)),
      P.X(40 * d[0] + (o.off ? o.off[0] : 0)), P.Y(40 * d[1] + (o.off ? o.off[1] : 0)), col, o);
    ctx.restore();
  };
  // Oblique projection of R^3 onto the stage: x toward the viewer (down-left), y right, z up.
  const proj3 = (O, ex, ey, ez) => (x, y, z) => [O[0] + x * ex[0] + y * ey[0] + z * ez[0], O[1] + x * ex[1] + y * ey[1] + z * ez[1]];
  const poly = (ctx, pts, col, o = {}) => {
    ctx.save(); ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.14;
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  };
  // A line of text in several colours: parts = [[text, colour], ...]; returns its width.
  const parts = (ctx, ps, x, y, o = {}) => {
    const size = o.size ?? 16, font = o.font || 'math';
    let w = 0;
    ctx.save(); ctx.globalAlpha = 0;
    for (const [str, col] of ps) w += tx(ctx, str, x + w, y, { size, font, color: col, align: 'left' });
    ctx.restore();
    let cx = o.align === 'right' ? x - w : o.align === 'center' ? x - w / 2 : x;
    for (const [str, col] of ps) cx += tx(ctx, str, cx, y, { size, font, color: col, align: 'left' });
    return w;
  };
  // Markup for parts(): #...# marks a scalar (green), @...@ a highlighted term (yellow); the rest is vector blue.
  const mk = (str, base = K.v) => {
    const out = []; let cur = '', col = base;
    for (const ch of str) {
      if (ch === '#' || ch === '@') {
        if (cur) out.push([cur, col]); cur = '';
        const c = ch === '#' ? K.s : K.hi;
        col = col === c ? base : c;
      } else cur += ch;
    }
    if (cur) out.push([cur, col]);
    return out;
  };

  // ---------------------------------------------------------------- Scene 4: the axioms of a vector space
  (function () {
    if (!document.getElementById('s-vector-space-axioms-120')) return;
    const s = new Scene('#s-vector-space-axioms-120');
    F.title(s, 'Section 1B (1.19-1.22): the axioms of a vector space V over F');
    const P = plane({ x: 30, y: 56, w: 440, h: 410, xr: [-2.5, 5.5], yr: [-2.5, 5], ticks: { x: [2, 4], y: [2, 4] } });
    const u = [2, 1], v = [1, 2];
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)], A = q => [P.X(q[0]), P.Y(q[1])];
      // the R^2 model of V: u, v and what each axiom group says about them
      fade(ctx, 1 - p.f, () => {
        // 1.19: the two operations land back in V
        fade(ctx, p.mp, () => {
          vec(ctx, ...O, ...A([4, 2]), K.s, { width: 2.4 });
          tx(ctx, '2u ∈ V', P.X(4) + 6, P.Y(2) + 14, { color: K.s, size: 14.5, align: 'left' });
          vec(ctx, ...O, ...A([3, 3]), K.hi, { width: 2.4 });
          tx(ctx, 'u + v ∈ V', P.X(3) + 6, P.Y(3) - 12, { color: K.hi, size: 14.5, align: 'left' });
        });
        // 1.20 additive group: u + v = v + u, the vector 0, the inverse -v
        fade(ctx, p.A, () => {
          vec(ctx, ...A(u), ...A([3, 3]), K.v, { dash: [5, 4], width: 2 });
          vec(ctx, ...A(v), ...A([3, 3]), K.v, { dash: [5, 4], width: 2 });
          vec(ctx, ...O, ...A([3, 3]), K.hi, { width: 2.4 });
          tx(ctx, 'u + v = v + u', P.X(3) + 6, P.Y(3) - 12, { color: K.hi, size: 14.5, align: 'left' });
          vec(ctx, ...O, ...A([-1, -2]), K.bad);
          tx(ctx, '-v, with v + (-v) = 0', P.X(-1) + 8, P.Y(-2) + 4, { color: K.bad, size: 14.5, align: 'left' });
          dot(ctx, ...O, K.hi, 6);
          tx(ctx, '0', P.X(0) - 10, P.Y(0) - 12, { color: K.hi, size: 15, align: 'right' });
        });
        // 1.20 scalar laws: (ab)u = a(bu) with a = b = 1.5, and 1v = v
        fade(ctx, p.M, () => {
          const n = [0.447 * 7, 0.894 * 7];  // a small sideways offset so the collinear arrows stay visible
          vec(ctx, O[0] + n[0], O[1] + n[1], P.X(4.5) + n[0], P.Y(2.25) + n[1], K.s, { width: 2.4 });
          vec(ctx, O[0] - n[0], O[1] - n[1], P.X(3) - n[0], P.Y(1.5) - n[1], K.s, { width: 2.4, dash: [5, 4] });
          tx(ctx, 'bu = 1.5u', P.X(3) - 4, P.Y(1.5) - 26, { color: K.s, size: 14.5, align: 'right' });
          tx(ctx, 'a(bu) = (ab)u = 2.25u', P.X(4.2), P.Y(1.05), { color: K.s, size: 14.5, align: 'center' });
          tx(ctx, '1v = v', P.X(1) - 12, P.Y(2) + 12, { color: K.s, size: 14.5, align: 'right' });
        });
        // 1.20 distributive: 1.5(u + v) = 1.5u + 1.5v, the parallelogram scaled
        fade(ctx, p.D, () => {
          vec(ctx, ...O, ...A([3, 3]), K.v, { width: 1.6, dash: [3, 4] });
          vec(ctx, ...O, ...A([3, 1.5]), K.T, { width: 2.2 });
          vec(ctx, ...O, ...A([1.5, 3]), K.T, { width: 2.2 });
          seg(ctx, ...A([3, 1.5]), ...A([4.5, 4.5]), K.T, { dash: [5, 4], width: 1.6 });
          seg(ctx, ...A([1.5, 3]), ...A([4.5, 4.5]), K.T, { dash: [5, 4], width: 1.6 });
          vec(ctx, ...O, ...A([4.5, 4.5]), K.T, { width: 3 });
          tx(ctx, 'a(u + v) = au + av', P.X(4.5) - 8, P.Y(4.5) - 16, { color: K.T, size: 14.5, align: 'right' });
          tx(ctx, 'a = 1.5', P.X(3) + 10, P.Y(1.5) + 14, { color: K.s, size: 14.5, align: 'left' });
        });
        vec(ctx, ...O, ...A(u), K.v); tx(ctx, 'u', P.X(2) + 10, P.Y(1) + 6, { color: K.v, size: 16 });
        vec(ctx, ...O, ...A(v), K.v); tx(ctx, 'v', P.X(1) - 4, P.Y(2) - 14, { color: K.v, size: 16 });
      });
      // 1.22: the plane as C; real multiples of v = 2 + i form a line, complex multiples fill C
      fade(ctx, p.f, () => {
        ctx.save(); ctx.globalAlpha *= 0.09; ctx.fillStyle = K.v; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore();
        lineThru(ctx, P, [2, 1], K.s, { width: 3.5 });
        vec(ctx, ...O, P.X(2), P.Y(1), K.v, { width: 3.2 });
        tx(ctx, 'v = 2 + i', P.X(2) + 6, P.Y(1) + 16, { color: K.v, size: 15, align: 'left' });
        vec(ctx, ...O, P.X(-1), P.Y(2), K.v, { width: 2.4, dash: [5, 4] });
        tx(ctx, 'iv = -1 + 2i', P.X(-1) - 6, P.Y(2) - 12, { color: K.v, size: 15, align: 'center' });
        tx(ctx, 'over R: tv (t ∈ R) is only a line', P.X(5.3), P.Y(3.8), { color: K.s, size: 14, font: 'sans', align: 'right' });
        tx(ctx, 'over C: λv (λ ∈ C) fills all of C', P.X(5.3), P.Y(4.4), { color: K.v, size: 14, font: 'sans', align: 'right' });
        tx(ctx, 'Re', P.x + P.w - 4, P.Y(0) - 12, { color: C.GREY_B, size: 14, align: 'right' });
        tx(ctx, 'Im', P.X(0) + 8, P.y + 12, { color: C.GREY_B, size: 14, align: 'left' });
      });
      // right: the definition, group by group
      const x0 = 500, fx = x0 + 186;
      panel(ctx, x0, 56, 430, 410, { title: 'A vector space V over F (1.19-1.20)', color: K.v });
      const row = (y, name, formula, col, hi) => {
        band(ctx, x0 + 8, y - 15, 414, 30, hi);
        fade(ctx, 0.5 + 0.5 * hi, () => {
          if (name) tx(ctx, name, x0 + 18, y, { font: 'sans', size: 13.5, color: C.GREY_A, align: 'left' });
          tx(ctx, formula, fx, y, { size: 15, color: col, align: 'left' });
        });
      };
      row(100, 'addition', 'V × V → V, (u, v) ↦ u + v', K.v, p.mp);
      row(130, 'scalar multiplication', 'F × V → V, (λ, v) ↦ λv', K.s, p.mp);
      seg(ctx, x0 + 14, 152, x0 + 416, 152, C.GREY_D, { width: 1 });
      row(174, 'commutativity', 'u + v = v + u', K.v, p.A);
      row(206, 'associativity', '(u + v) + w = u + (v + w)', K.v, p.A);
      row(238, '', '(ab)v = a(bv)', K.s, p.M);
      row(270, 'additive identity', 'v + 0 = v', K.v, p.A);
      fade(ctx, p.A, () => tx(ctx, 'the empty set fails here', x0 + 416, 270, { font: 'sans', size: 13, color: K.bad, align: 'right' }));
      row(302, 'additive inverse', 'v + w = 0 for some w', K.v, p.A);
      row(334, 'multiplicative identity', '1v = v', K.s, p.M);
      row(366, 'distributive', 'a(u + v) = au + av', K.T, p.D);
      row(398, '', '(a + b)v = av + bv', K.T, p.D);
      seg(ctx, x0 + 14, 424, x0 + 416, 424, C.GREY_D, { width: 1 });
      band(ctx, x0 + 8, 430, 414, 28, p.f);
      fade(ctx, 0.5 + 0.5 * p.f, () => tx(ctx, 'F = R: real vector space;  F = C: complex vector space', x0 + 215, 444, { font: 'sans', size: 13.5, color: C.GREY_A }));
    }, { mp: 1, A: 0, M: 0, D: 0, f: 0 });
    const n = F.note(s, 'Closure into V is built directly into the domain and codomain of these two maps.');
    s.step('1.19: Addition maps V × V → V and scalar multiplication maps F × V → V', t => {
      t.set(L, { mp: 0 }); t.to(L, { mp: 1 }, { dur: 0.8 });
      F.say(t, n, 'Closure into V is built directly into the domain and codomain of these two maps.');
    });
    s.step('1.20 Additive axioms: commutativity, associativity, additive identity 0, additive inverse', t => {
      t.to(L, { mp: 0, A: 1 }, { dur: 0.9 });
      F.say(t, n, "The empty set fails only the existential 'there exists 0 ∈ V' axiom; the others hold vacuously.");
    });
    s.step('1.20 Multiplicative axioms: mixed associativity (ab)v = a(bv) and unit law 1v = v', t => {
      t.to(L, { A: 0, M: 1 }, { dur: 0.9 });
      F.say(t, n, 'Without 1v = v, setting λ·v = 0 for all λ, v would satisfy every other axiom.');
    });
    s.step('1.20 Two distributive laws connect scalar field F to vector addition on V', t => {
      t.to(L, { M: 0, D: 1 }, { dur: 0.9 });
      F.say(t, n, 'Every proof linking 0 ∈ F or −1 in F to vectors in V passes through these distributive laws.');
    });
    s.step('1.22: Changing scalar field F changes the vector space structure', t => {
      t.to(L, { D: 0, f: 1 }, { dur: 1 });
      F.say(t, n, 'C^{n} is a complex vector space over C, and also a real vector space if scalars are restricted to R.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: F^inf, F^S, and F^n as functions
  (function () {
    if (!document.getElementById('s-function-sequence-spaces-125')) return;
    const s = new Scene('#s-function-sequence-spaces-125');
    F.title(s, 'Section 1B (1.23-1.25): sequence space F^{∞} and function spaces F^{S}');
    const S1 = plane({ x: 44, y: 96, w: 262, h: 176, xr: [0.3, 11.2], yr: [-0.9, 2.4], equal: false, grid: false });
    const S2 = plane({ x: 354, y: 96, w: 254, h: 230, xr: [-0.06, 1.08], yr: [-1.15, 1.2], equal: false, grid: false, ticks: { x: [0.5, 1], y: [-1, 1] } });
    const f = x => 4 * x * (1 - x), g = x => x - 0.5;
    const L = F.layer(s, (ctx, p) => {
      // panel 1: F^inf, sequences added term by term
      fade(ctx, 0.55 + 0.45 * p.e1, () => {
        panel(ctx, 30, 56, 290, 330, { title: 'F^{∞}: infinite sequences (1.23)', color: K.v });
        S1.draw(ctx);
        tx(ctx, 'k', S1.x + S1.w + 2, S1.Y(0) + 14, { size: 14, color: C.GREY_B, align: 'right' });
        for (let k = 1; k <= 11; k++) {
          const a = k <= 7 ? 1 : 1 - (k - 7) / 4.5, xk = 1 / k, yk = (k % 2 ? 0.5 : -0.5);
          fade(ctx, a, () => {
            seg(ctx, S1.X(k - 0.17), S1.Y(0), S1.X(k - 0.17), S1.Y(xk), K.v, { width: 2.6 }); dot(ctx, S1.X(k - 0.17), S1.Y(xk), K.v, 3.5);
            seg(ctx, S1.X(k + 0.17), S1.Y(0), S1.X(k + 0.17), S1.Y(yk), K.w, { width: 2.6 }); dot(ctx, S1.X(k + 0.17), S1.Y(yk), K.w, 3.5);
            fade(ctx, p.sq, () => dot(ctx, S1.X(k), S1.Y(xk + yk), K.hi, 4.5));
          });
        }
        tx(ctx, 'x_{k} = 1/k', 200, 108, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'y_{k} = ±1/2', 200, 128, { size: 14.5, color: K.w, align: 'left' });
        fade(ctx, p.sq, () => tx(ctx, '(x + y)_{k}', 200, 148, { size: 14.5, color: K.hi, align: 'left' }));
        tx(ctx, 'x =', 62, 302, { size: 15, color: K.v, align: 'right' });
        slots(ctx, 70, 286, ['1', '1/2', '1/3', '1/4', '...'], { color: K.v, cw: 42, ch: 32, size: 14.5 });
        tx(ctx, 'no last entry, so not a list', 175, 338, { size: 13.5, font: 'sans', color: C.GREY_A });
        tx(ctx, '0 = (0, 0, 0, ...)', 175, 364, { size: 14.5, color: K.hi });
      });
      // panel 2: F^S with S = [0, 1], pointwise operations
      fade(ctx, 0.55 + 0.45 * p.e2, () => {
        panel(ctx, 336, 56, 290, 330, { title: 'F^{S}: functions S → F (1.24)', color: K.w });
        S2.draw(ctx);
        tx(ctx, 'S = [0, 1]', S2.X(1.05), S2.Y(-1.05), { size: 14, color: C.GREY_B, align: 'right' });
        const a1 = 1 - p.z, x0 = 0.75;
        graph(ctx, S2, f, 0, 1, K.v);
        tx(ctx, 'f', S2.X(0.5), S2.Y(1) - 12, { size: 16, color: K.v });
        fade(ctx, a1, () => {
          graph(ctx, S2, g, 0, 1, K.w);
          tx(ctx, 'g', S2.X(0.05), S2.Y(g(0.05)) + 14, { size: 16, color: K.w });
          graph(ctx, S2, x => f(x) + g(x), 0, 1, K.hi, { u: p.sum, width: 2.4 });
          tx(ctx, 'f + g', S2.X(0.97), S2.Y(f(0.97) + g(0.97)) - 14, { size: 15, color: K.hi, align: 'right' });
          graph(ctx, S2, x => 0.5 * f(x), 0, 1, K.s, { dash: [6, 4], width: 2 });
          tx(ctx, '0.5f', S2.X(0.2), S2.Y(0.5 * f(0.2)) + 14, { size: 15, color: K.s, align: 'left' });
          // the pointwise sum at x = 0.75: f(0.75) = 0.75, g(0.75) = 0.25, total 1
          seg(ctx, S2.X(x0), S2.Y(0), S2.X(x0), S2.Y(f(x0)), K.v, { width: 4 });
          seg(ctx, S2.X(x0), S2.Y(f(x0)), S2.X(x0), S2.Y(f(x0) + g(x0)), K.w, { width: 4 });
          dot(ctx, S2.X(x0), S2.Y(1), K.hi, 5.5);
          tx(ctx, '(f + g)(x) = f(x) + g(x)', 481, 346, { size: 14.5, color: K.hi });
          tx(ctx, 'at x = 0.75: 0.75 + 0.25 = 1', 481, 370, { size: 14, color: C.GREY_A });
        });
        fade(ctx, p.z, () => {
          seg(ctx, S2.X(0), S2.Y(0), S2.X(1), S2.Y(0), K.hi, { width: 4.5 });
          tx(ctx, '0', S2.X(1) + 10, S2.Y(0) - 12, { size: 16, color: K.hi });
          graph(ctx, S2, x => -f(x), 0, 1, K.bad);
          tx(ctx, '-f', S2.X(0.5), S2.Y(-1) + 14, { size: 16, color: K.bad });
          tx(ctx, '0(x) = 0 for every x in S', 481, 346, { size: 14.5, color: K.hi });
          tx(ctx, '(-f)(x) = -f(x)', 481, 370, { size: 14.5, color: K.bad });
        });
      });
      // panel 3: a list in F^3 is a function {1, 2, 3} -> F
      fade(ctx, 0.55 + 0.45 * p.e3, () => {
        panel(ctx, 642, 56, 288, 330, { title: 'F^{n}: functions on {1, ..., n} (1.25)', color: K.U });
        tx(ctx, 'x =', 684, 106, { size: 15, color: K.v, align: 'right' });
        slots(ctx, 692, 90, ['3', '-1', '2'], { color: K.v, cw: 40, ch: 32 });
        blob(ctx, 712, 230, 34, 84, K.U, { fillAlpha: 0.08 });
        const dy = [0, 176, 230, 284], Yv = v => 334 - (v + 2) * 38;
        for (let k = 1; k <= 3; k++) { dot(ctx, 712, dy[k], C.WHITE, 4.5); tx(ctx, String(k), 696, dy[k], { size: 15, align: 'right' }); }
        tx(ctx, '{1, 2, 3}', 712, 330, { size: 14, color: K.U });
        seg(ctx, 862, Yv(-2.2), 862, Yv(3.4), C.GREY_B, { width: 1.6 });
        for (let v = -2; v <= 3; v++) { seg(ctx, 856, Yv(v), 868, Yv(v), C.GREY_B, { width: 1.4 }); tx(ctx, String(v), 876, Yv(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'left' }); }
        tx(ctx, 'F', 862, Yv(3.4) - 12, { size: 15, color: C.GREY_A });
        const vals = [0, 3, -1, 2];
        for (let k = 1; k <= 3; k++) {
          bow(ctx, 718, dy[k], 852, Yv(vals[k]), K.v, { bend: k === 2 ? 14 : -14, u: p.map, width: 2 });
          fade(ctx, p.map, () => dot(ctx, 862, Yv(vals[k]), K.v, 4.5));
        }
        tx(ctx, 'x(k) = x_{k}', 786, 348, { size: 14.5, color: K.v });
        tx(ctx, 'F^{∞}: functions on {1, 2, 3, ...}', 786, 372, { size: 14, color: C.GREY_A });
      });
      // the payoff: one theorem about V covers every model
      fade(ctx, p.hub, () => {
        const cx = 480, cy = 434;
        panel(ctx, cx - 104, cy - 18, 208, 36, { color: K.hi, fill: K.hi, fillAlpha: 0.08, radius: 8 });
        tx(ctx, 'one theorem about V', cx, cy, { size: 14.5, font: 'sans', color: K.hi });
        const ends = [[160, 414, 'arrows in R^{3}', K.v], [160, 454, 'tuples in C^{n}', K.v], [800, 414, 'waveforms in R^{[0,1]}', K.w], [800, 454, 'sequences in F^{∞}', K.v]];
        for (const [x, y, lab, col] of ends) {
          const left = x < cx;
          seg(ctx, left ? cx - 104 : cx + 104, cy + (y < cy ? -8 : 8), left ? x + 92 : x - 92, y, C.GREY_C, { width: 1.4 });
          tx(ctx, lab, x, y, { size: 14.5, color: col });
        }
      });
    }, { e1: 1, e2: 0, e3: 0, sq: 1, sum: 1, z: 0, map: 1, hub: 0 });
    const n = F.note(s, 'Unlike finite lists, sequences have no last entry; addition and scaling act term by term.');
    s.step('1.23: F<sup>∞</sup> collects all infinite sequences (x<sub>1</sub>, x<sub>2</sub>, …) with x<sub>k</sub> ∈ F', t => {
      t.set(L, { sq: 0 }); t.to(L, { sq: 1 }, { dur: 0.9 });
      F.say(t, n, 'Unlike finite lists, sequences have no last entry; addition and scaling act term by term.');
    });
    s.step('1.24: For any nonempty set S, F<sup>S</sup> is the set of all functions f : S → F', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 0.6 });
      t.set(L, { sum: 0 }); t.to(L, { sum: 1 }, { dur: 1, delay: 0.3 });
      F.say(t, n, 'Sum f + g and scalar multiple λ·f are defined pointwise at every x ∈ S.');
    });
    s.step('1.25: Additive identity in F<sup>S</sup> is the identically-zero function 0(x) = 0 for all x ∈ S', t => {
      t.to(L, { z: 1 }, { dur: 0.9 });
      F.say(t, n, 'Additive inverse −f evaluates to (−f)(x) = −f(x) at every x ∈ S.');
    });
    s.step('Unifying insight: a length-n list (x<sub>1</sub>, …, x<sub>n</sub>) is just a function {1,…,n} → F', t => {
      t.to(L, { e2: 0, e3: 1 }, { dur: 0.6 });
      t.set(L, { map: 0 }); t.to(L, { map: 1 }, { dur: 1, delay: 0.3 });
      F.say(t, n, 'So F^{n} = F^{1,…,n} and F^{∞} = F^{1,2,…} are both special cases of F^{S}.');
    });
    s.step('Why abstract V pays off: one theorem proved for V covers every example at once', t => {
      t.to(L, { e1: 1, e2: 1, hub: 1 }, { dur: 0.9 });
      F.say(t, n, 'arrows in R^{3}, complex tuples in C^{n}, waveforms in R^{[0,1]}, and sequences in F^{∞}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: five consequences of the axioms
  (function () {
    if (!document.getElementById('s-uniqueness-zero-scaling-132')) return;
    const s = new Scene('#s-uniqueness-zero-scaling-132');
    F.title(s, 'Section 1B (1.26-1.32): five consequences of the axioms');
    const P = plane({ x: 34, y: 60, w: 352, h: 318, xr: [-3, 3], yr: [-2.6, 2.6], ticks: { x: [-2, 2], y: [-2, 2] } });
    // Each proof: a header, rows [lhs, rhs, reason], and a conclusion.
    const proofs = [
      { head: 'Suppose 0 and 0′ are both additive identities.', rows: [
        ['0′', '0′ + 0', '0 is an additive identity'], ['', '0 + 0′', 'commutativity'], ['', '0', '0′ is an additive identity']],
        end: 'So 0′ = 0: V has exactly one additive identity.' },
      { head: 'Suppose v + w = 0 and v + w′ = 0.', rows: [
        ['w', 'w + 0', 'additive identity'], ['', 'w + (v + w′)', 'v + w′ = 0'], ['', '(w + v) + w′', 'associativity'],
        ['', '0 + w′', 'w + v = v + w = 0'], ['', 'w′', 'additive identity']],
        end: 'So w = w′: the inverse is unique, written -v (1.28).' },
      { head: 'Take any v in V and expand the number 0 = 0 + 0.', rows: [
        ['#0#v', '(#0 + 0#)v', '0 + 0 = 0 in F'], ['', '#0#v + #0#v', 'distributive property'],
        ['0', '#0#v', 'add -(0v) to both sides']],
        end: 'So 0v = 0: the number 0 times any vector is 0.' },
      { head: 'Take any a in F and expand the vector 0 = 0 + 0.', rows: [
        ['#a#0', '#a#(0 + 0)', '0 + 0 = 0 in V'], ['', '#a#0 + #a#0', 'distributive property'],
        ['0', '#a#0', 'add -(a0) to both sides']],
        end: 'So a0 = 0: any scalar times the vector 0 is 0.' },
      { head: 'Add v and (-1)v.', rows: [
        ['v + (#-1#)v', '#1#v + (#-1#)v', '1v = v'], ['', '(#1 + (-1)#)v', 'distributive property'],
        ['', '#0#v', '1 + (-1) = 0 in F'], ['', '0', 'result 1.30']],
        end: 'So (-1)v is an additive inverse of v; by 1.27, (-1)v = -v.' },
    ];
    const chips = ['1.26  unique 0', '1.27  unique -v', '1.30  0v = 0', '1.31  a0 = 0', '1.32  (-1)v = -v'];
    const L = F.layer(s, (ctx, p) => {
      const rs = [p.r0, p.r1, p.r2, p.r3, p.r4];
      // left: a picture of each statement in R^2
      panel(ctx, 30, 56, 360, 326, { color: C.GREY_D });
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)], A = q => [P.X(q[0]), P.Y(q[1])];
      fade(ctx, wt(p.k, 0), () => {
        const r = rs[0], q = [lerp(1.4, 0, r), lerp(1.1, 0, r)];
        vec(ctx, ...O, ...A([2, 1.2]), K.v, { width: 2 }); tx(ctx, 'v + 0 = v', P.X(2) + 6, P.Y(1.2) - 14, { size: 14.5, color: K.v });
        dot(ctx, ...O, K.hi, 7, { hollow: true }); tx(ctx, '0', P.X(0) - 12, P.Y(0) + 16, { size: 16, color: K.hi });
        dot(ctx, ...A(q), K.s, 6, { hollow: true }); tx(ctx, '0′', P.X(q[0]) + 12, P.Y(q[1]) - 12, { size: 16, color: K.s, align: 'left' });
        fade(ctx, (r - 0.8) * 5, () => tx(ctx, 'the two candidates coincide', P.X(0), P.Y(-1.6), { size: 14, font: 'sans', color: K.hi }));
      });
      fade(ctx, wt(p.k, 1), () => {
        const r = rs[1], q = [lerp(-1.1, -2, r), lerp(-1.9, -1, r)];
        vec(ctx, ...O, ...A([2, 1]), K.v); tx(ctx, 'v', P.X(2) + 10, P.Y(1) - 8, { size: 16, color: K.v });
        vec(ctx, ...O, ...A([-2, -1]), K.bad); tx(ctx, 'w', P.X(-2) - 6, P.Y(-1) - 14, { size: 16, color: K.bad });
        vec(ctx, ...O, ...A(q), K.bad, { dash: [5, 4], width: 2.2 }); tx(ctx, 'w′', P.X(q[0]) + 10, P.Y(q[1]) + 14, { size: 16, color: K.bad, align: 'left' });
        fade(ctx, (r - 0.8) * 5, () => tx(ctx, 'w = w′ = -v', P.X(-1.2), P.Y(1.6), { size: 15, color: K.hi }));
      });
      fade(ctx, wt(p.k, 2), () => {
        const r = rs[2], c = 1 - r;
        vec(ctx, ...O, ...A([2, 1]), K.v, { width: 1.6, dash: [3, 4] }); tx(ctx, 'v', P.X(2) + 10, P.Y(1) - 8, { size: 16, color: K.v });
        if (c > 0.05) vec(ctx, ...O, ...A([2 * c, 1 * c]), K.s, { width: 3 });
        tx(ctx, 'scalar c → 0: cv shrinks', P.X(0), P.Y(2.4), { size: 14, font: 'sans', color: K.s });
        fade(ctx, (r - 0.8) * 5, () => { dot(ctx, ...O, K.hi, 6); tx(ctx, '0v = 0', P.X(0) - 10, P.Y(0) + 18, { size: 15, color: K.hi, align: 'right' }); });
      });
      fade(ctx, wt(p.k, 3), () => {
        const a = 1 + rs[3];
        const pts = [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]];
        for (const q of pts) {
          seg(ctx, ...O, ...A([q[0] * a, q[1] * a]), K.s, { width: 1, dash: [2, 4] });
          dot(ctx, ...A(q), C.GREY_C, 3);
          dot(ctx, ...A([q[0] * a, q[1] * a]), K.v, 4.5);
        }
        dot(ctx, ...O, K.hi, 7);
        tx(ctx, 'scale by a = 2: every point moves', P.X(0), P.Y(2.35), { size: 14, font: 'sans', color: K.s });
        tx(ctx, 'except 0: a0 = 0', P.X(0.2), P.Y(-0.35), { size: 15, color: K.hi, align: 'left' });
      });
      fade(ctx, wt(p.k, 4), () => {
        const r = rs[4];
        vec(ctx, ...O, ...A([2, 1]), K.v); tx(ctx, 'v', P.X(2) + 10, P.Y(1) - 8, { size: 16, color: K.v });
        vec(ctx, ...O, ...A([-2, -1]), K.bad, { u: r }); fade(ctx, r, () => tx(ctx, '(-1)v', P.X(-2) - 6, P.Y(-1) + 18, { size: 16, color: K.bad }));
        vec(ctx, ...A([2, 1]), ...O, K.bad, { u: r, dash: [5, 4], width: 2 });
        fade(ctx, (r - 0.8) * 5, () => { dot(ctx, ...O, K.hi, 6); tx(ctx, 'v + (-1)v = 0', P.X(-1.6), P.Y(1.1), { size: 15, color: K.hi }); });
      });
      // right: the proof as aligned equalities, terms coloured (scalars green, vectors blue)
      panel(ctx, 406, 56, 524, 326, { color: C.GREY_D });
      proofs.forEach((pr, i) => {
        const a = wt(p.k, i);
        if (a <= 0.003) return;
        fade(ctx, a, () => {
          const n = pr.rows.length + 1, r = rs[i];
          tx(ctx, pr.head, 668, 86, { size: 14.5, font: 'sans', color: C.GREY_A });
          pr.rows.forEach(([l, rhs, why], j) => {
            fade(ctx, clamp(r * n - j), () => {
              const y = 128 + j * 38;
              if (l) parts(ctx, mk(l), 556, y, { align: 'right' });
              tx(ctx, '=', 572, y, { size: 16, color: C.GREY_A });
              parts(ctx, mk(rhs), 590, y);
              tx(ctx, why, 914, y, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
            });
          });
          fade(ctx, clamp(r * n - pr.rows.length), () => tx(ctx, pr.end, 668, 128 + pr.rows.length * 38 + 14, { size: 14.5, font: 'sans', color: K.hi }));
        });
      });
      // bottom: the five results, ticked off as they are proved
      chips.forEach((c, i) => {
        const x = 35 + i * 180, cur = wt(p.k, i), done = clamp(p.k - i);
        const col = cur > 0.5 ? K.hi : done > 0.5 ? K.s : C.GREY_C;
        panel(ctx, x, 404, 170, 40, { color: col, fill: col, fillAlpha: 0.06 + 0.1 * cur, radius: 8 });
        tx(ctx, (done > 0.5 && cur < 0.5 ? '✓ ' : '') + c, x + 85, 424, { size: 14, font: 'sans', color: col });
      });
    }, { k: 0, r0: 1, r1: 0, r2: 0, r3: 0, r4: 0 });
    const n = F.note(s, "0' = 0' + 0 (since 0 is id) = 0 + 0' (commutativity) = 0 (since 0' is id).");
    s.step("1.26 Unique additive identity: assume 0 and 0' are both additive identities", t => {
      t.set(L, { r0: 0 }); t.to(L, { r0: 1 }, { dur: 1.4 });
      F.say(t, n, "0' = 0' + 0 (since 0 is id) = 0 + 0' (commutativity) = 0 (since 0' is id).");
    });
    s.step("1.27-1.28 Unique additive inverse: assume v + w = 0 and v + w′ = 0", t => {
      t.to(L, { k: 1 }, { dur: 0.6 }); t.to(L, { r1: 1 }, { dur: 1.6, delay: 0.4 });
      F.say(t, n, "w = w + 0 = w + (v + w′) = (w + v) + w′ = 0 + w′ = w′ → justifies writing −v.");
    });
    s.step('1.30 Number 0 times vector v: expand scalar 0 = 0 + 0 via right distributivity', t => {
      t.to(L, { k: 2 }, { dur: 0.6 }); t.to(L, { r2: 1 }, { dur: 1.3, delay: 0.4 });
      F.say(t, n, '0v = (0 + 0)v = 0v + 0v; add −(0v) to both sides → 0 = 0v.');
    });
    s.step('1.31 Scalar a times zero vector 0: expand vector 0 = 0 + 0 via left distributivity', t => {
      t.to(L, { k: 3 }, { dur: 0.6 }); t.to(L, { r3: 1 }, { dur: 1.3, delay: 0.4 });
      F.say(t, n, 'a0 = a(0 + 0) = a0 + a0; add −(a0) to both sides → 0 = a0.');
    });
    s.step('1.32 (−1)v = −v: compute v + (−1)v = 1v + (−1)v = (1 + (−1))v = 0v = 0', t => {
      t.to(L, { k: 4 }, { dur: 0.6 }); t.to(L, { r4: 1 }, { dur: 1.5, delay: 0.4 });
      F.say(t, n, 'By uniqueness of additive inverse (1.27), (−1)v must equal −v.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: the subspace test
  (function () {
    if (!document.getElementById('s-subspace-three-conditions-134')) return;
    const s = new Scene('#s-subspace-three-conditions-134');
    F.title(s, 'Section 1C (1.33-1.35): the three-condition subspace test');
    const P = plane({ x: 30, y: 56, w: 440, h: 410, xr: [-4.5, 4.5], yr: [-3.5, 5] });
    const Fn = plane({ x: 60, y: 96, w: 390, h: 300, xr: [-0.05, 1.08], yr: [-1.1, 1.5], equal: false, grid: false, ticks: { x: [1] } });
    const Q = plane({ x: 526, y: 104, w: 380, h: 220, xr: [-0.05, 3.1], yr: [-1.8, 1.8], equal: false, grid: false, ticks: { x: [1, 2, 3] } });
    const Z = plane({ x: 526, y: 104, w: 380, h: 220, xr: [0.3, 12.5], yr: [-1.1, 2.0], equal: false, grid: false });
    const R3 = proj3([713, 296], [-40, 28], [74, 0], [0, -74]);
    const fq = x => 0.4 * (x - 2) ** 2 - 0.6, gq = x => 0.5 * Math.cos(Math.PI * (x - 2)), hq = x => x - 1.6;
    const L = F.layer(s, (ctx, p) => {
      const k = p.k, O = [P.X(0), P.Y(0)], A = q => [P.X(q[0]), P.Y(q[1])];
      const planeA = 1 - wt(k, 3);
      // ---- left side
      fade(ctx, planeA, () => {
        P.draw(ctx);
        const ax = wt(k, 2);
        fade(ctx, 1 - ax, () => { tx(ctx, 'x_{1}', P.x + P.w - 4, P.Y(0) - 12, { size: 14, color: C.GREY_B, align: 'right' }); tx(ctx, 'x_{2}', P.X(0) + 8, P.y + 12, { size: 14, color: C.GREY_B, align: 'left' }); });
        fade(ctx, ax, () => { tx(ctx, 'x_{4}', P.x + P.w - 4, P.Y(0) - 12, { size: 14, color: C.GREY_B, align: 'right' }); tx(ctx, 'x_{3}', P.X(0) + 8, P.y + 12, { size: 14, color: C.GREY_B, align: 'left' }); });
      });
      // view 0: U a line through 0; 0, sums and multiples stay on it
      fade(ctx, wt(k, 0), () => {
        const r = p.r0;
        lineThru(ctx, P, [2, 1], K.U, { width: 3.5 });
        tx(ctx, 'U', P.X(4.1), P.Y(2.05) - 16, { size: 17, color: K.U });
        const pt = (q, lab, col, dy) => { dot(ctx, ...A(q), col, 5.5); tx(ctx, lab, P.X(q[0]) - dy * 0.4, P.Y(q[1]) + dy, { size: 15, color: col }); };
        pt([1, 0.5], 'u', K.v, -18); pt([2, 1], 'w', K.v, 18);
        fade(ctx, clamp(r * 3), () => { dot(ctx, ...O, K.hi, 6); tx(ctx, '0 ∈ U', P.X(0) - 8, P.Y(0) - 16, { size: 15, color: K.hi, align: 'right' }); });
        fade(ctx, clamp(r * 3 - 1), () => { bow(ctx, P.X(2), P.Y(1) - 8, P.X(3), P.Y(1.5) - 8, K.hi, { bend: -18, width: 1.8 }); pt([3, 1.5], 'u + w', K.hi, -22); });
        fade(ctx, clamp(r * 3 - 2), () => { pt([-2, -1], '-2u', K.s, 20); dot(ctx, ...A([-1, -0.5]), K.s, 5.5); tx(ctx, '(-1)u = -u', P.X(-1) + 10, P.Y(-0.5) + 24, { size: 15, color: K.s, align: 'left' }); });
      });
      // view 1: a shifted line misses 0 and is not closed
      fade(ctx, wt(k, 1), () => {
        lineThru(ctx, P, [2, 1], K.U, { width: 2, dash: [3, 5] });
        lineThru(ctx, P, [2, 1], K.bad, { width: 3, dash: [8, 5], off: [0, 2] });
        tx(ctx, 'x_{2} = x_{1}/2 + 2', P.X(-4.3), P.Y(2.3), { size: 15, color: K.bad, align: 'left' });
        dot(ctx, ...A([-2, 1]), K.bad, 5.5); tx(ctx, 'p', P.X(-2), P.Y(1) + 18, { size: 15, color: K.bad });
        dot(ctx, ...A([1, 2.5]), K.bad, 5.5); tx(ctx, 'q', P.X(1) + 4, P.Y(2.5) + 18, { size: 15, color: K.bad });
        dot(ctx, ...A([-1, 3.5]), K.bad, 6, { hollow: true });
        tx(ctx, 'p + q = (-1, 3.5)', P.X(-1.3), P.Y(3.5) - 8, { size: 15, color: K.bad, align: 'right' }); tx(ctx, 'is off the line', P.X(-1.3), P.Y(3.5) + 14, { size: 14, color: K.bad, align: 'right', font: 'sans' });
        dot(ctx, ...O, K.hi, 6, { hollow: true }); tx(ctx, '0 is not on it', P.X(0.3), P.Y(0) + 18, { size: 14, color: K.hi, align: 'left', font: 'sans' });
      });
      // view 2: in F^4, coordinates (x_4, x_3) of the set x_3 = 5x_4 + b
      fade(ctx, wt(k, 2), () => {
        lineThru(ctx, P, [1, 5], K.U, { width: 3.5 });
        lineThru(ctx, P, [1, 5], K.bad, { width: 3, dash: [8, 5], off: [0, 2] });
        tx(ctx, 'b = 0: x_{3} = 5x_{4}', P.X(1.1), P.Y(4.4), { size: 15, color: K.U, align: 'left' });
        tx(ctx, 'b = 2: x_{3} = 5x_{4} + 2', P.X(-0.75), P.Y(4.4), { size: 15, color: K.bad, align: 'right' });
        dot(ctx, ...A([0.2, 1]), K.v, 5); dot(ctx, ...A([0.4, 2]), K.v, 5); dot(ctx, ...A([0.6, 3]), K.hi, 5.5);
        tx(ctx, '(0.2, 1) + (0.4, 2) = (0.6, 3)', P.X(0.85), P.Y(2.2), { size: 14, color: K.hi, align: 'left' });
        dot(ctx, ...O, K.hi, 6);
        tx(ctx, 'x_{1}, x_{2} are free;', P.X(0.6), P.Y(-2.4), { size: 13.5, font: 'sans', color: C.GREY_A, align: 'left' }); tx(ctx, 'only x_{3}, x_{4} are drawn', P.X(0.6), P.Y(-2.85), { size: 13.5, font: 'sans', color: C.GREY_A, align: 'left' });
      });
      // view 3: continuous functions on [0, 1] are closed under + and scalars
      fade(ctx, wt(k, 3), () => {
        panel(ctx, 30, 56, 440, 410, { title: 'C[0, 1]: continuous functions', color: K.U });
        Fn.draw(ctx);
        const f1 = x => 0.8 * Math.sin(2 * Math.PI * x), f2 = x => x * x - 0.4;
        graph(ctx, Fn, f1, 0, 1, K.v); graph(ctx, Fn, f2, 0, 1, K.w); graph(ctx, Fn, x => f1(x) + f2(x), 0, 1, K.hi, { width: 3 });
        graph(ctx, Fn, x => 2 * f2(x), 0, 1, K.s, { dash: [6, 4], width: 2 });
        tx(ctx, 'f', Fn.X(0.24), Fn.Y(0.8) - 14, { size: 16, color: K.v });
        tx(ctx, 'g', Fn.X(1) + 6, Fn.Y(0.6) + 4, { size: 16, color: K.w, align: 'left' });
        tx(ctx, 'f + g', Fn.X(0.25), Fn.Y(f1(0.25) + f2(0.25)) + 22, { size: 15, color: K.hi });
        tx(ctx, '2g', Fn.X(1) + 6, Fn.Y(1.2), { size: 15, color: K.s, align: 'left' });
        tx(ctx, 'sums and multiples of continuous', 250, 420, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'functions are continuous', 250, 442, { size: 14, font: 'sans', color: C.GREY_A });
      });
      // view 4: subspaces of R^2
      fade(ctx, wt(k, 4), () => {
        ctx.save(); ctx.globalAlpha *= 0.08; ctx.fillStyle = K.U; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore();
        for (const d of [[2, 1], [1, -1.4], [0.3, 1]]) lineThru(ctx, P, d, K.U, { width: 2.8 });
        dot(ctx, ...O, K.hi, 7);
        tx(ctx, '{0}', P.X(0) + 12, P.Y(0) + 18, { size: 16, color: K.hi, align: 'left' });
        tx(ctx, 'lines through 0', P.X(2.9), P.Y(1.45) + 22, { size: 14, font: 'sans', color: K.U });
        tx(ctx, 'R^{2} itself', P.X(-3.2), P.Y(4.5), { size: 15, font: 'sans', color: K.U });
      });
      // ---- right panel
      panel(ctx, 496, 56, 434, 410, { color: K.U });
      const heads = ['The test 1.34 for U ⊆ V', 'Why 0 ∈ U comes first', "Example 1.35(d): f′(2) = b on (0, 3)", 'Example 1.35(e): null sequences in C^{∞}', 'Subspaces of R^{3}'];
      heads.forEach((h, i) => fade(ctx, wt(k, i), () => tx(ctx, h, 713, 78, { size: 15, font: 'sans', color: K.U, bold: true })));
      fade(ctx, wt(k, 0), () => {
        const r = p.r0, items = ['1.  0 ∈ U', '2.  u, w ∈ U  ⇒  u + w ∈ U', '3.  a ∈ F, u ∈ U  ⇒  au ∈ U'];
        items.forEach((it, i) => {
          const on = clamp(r * 3 - i);
          band(ctx, 512, 112 + i * 52, 402, 36, on * (1 - clamp(r * 3 - i - 1)));
          tx(ctx, it, 540, 130 + i * 52, { size: 16, color: C.WHITE, align: 'left' });
          fade(ctx, on, () => tx(ctx, '✓', 890, 130 + i * 52, { size: 18, color: K.s }));
        });
        tx(ctx, 'U uses the same 0, + and scalar', 713, 300, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'multiplication as V', 713, 322, { size: 14, font: 'sans', color: C.GREY_A });
        fade(ctx, clamp(r * 3 - 2), () => {
          tx(ctx, 'inverses come free:', 713, 372, { size: 14, font: 'sans', color: K.s });
          tx(ctx, 'u ∈ U  ⇒  (-1)u = -u ∈ U  (1.32)', 713, 398, { size: 15, color: K.s });
        });
      });
      fade(ctx, wt(k, 1), () => {
        blob(ctx, 600, 190, 60, 46, K.bad, { dash: [6, 5], fillAlpha: 0.04 });
        tx(ctx, '∅', 600, 190, { size: 24, color: K.bad });
        tx(ctx, 'u + w ∈ ∅ for all u, w ∈ ∅', 680, 156, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'au ∈ ∅ for all u ∈ ∅', 680, 182, { size: 14.5, color: C.GREY_A, align: 'left' });
        tx(ctx, 'both hold vacuously', 680, 208, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        tx(ctx, 'but 0 ∉ ∅: check 1 fails', 713, 270, { size: 15, color: K.bad });
        tx(ctx, 'a shifted line (b ≠ 0) misses 0 too,', 713, 330, { size: 14, font: 'sans', color: K.bad });
        tx(ctx, 'so check 1 rejects it at once', 713, 352, { size: 14, font: 'sans', color: K.bad });
      });
      fade(ctx, wt(k, 2), () => {
        Q.draw(ctx);
        graph(ctx, Q, fq, 0, 3, K.U); graph(ctx, Q, gq, 0, 3, K.U, { dash: [6, 4], width: 2 });
        graph(ctx, Q, x => fq(x) + gq(x), 0, 3, K.hi, { width: 2.4 });
        graph(ctx, Q, hq, 0, 3, K.bad, { width: 2.2 });
        seg(ctx, Q.X(1.6), Q.Y(fq(2)), Q.X(2.4), Q.Y(fq(2)), K.U, { width: 2 });
        seg(ctx, Q.X(1.6), Q.Y(fq(2) + gq(2)), Q.X(2.4), Q.Y(fq(2) + gq(2)), K.hi, { width: 2 });
        dot(ctx, Q.X(2), Q.Y(hq(2)), K.bad, 4.5);
        tx(ctx, 'f', Q.X(0.1), Q.Y(fq(0.1)) - 14, { size: 15, color: K.U });
        tx(ctx, 'g', Q.X(0.1), Q.Y(gq(0.1)) - 14, { size: 15, color: K.U });
        tx(ctx, 'f + g', Q.X(0.12) + 8, Q.Y(1.62), { size: 15, color: K.hi, align: 'left' });
        tx(ctx, 'h', Q.X(3) + 4, Q.Y(hq(3)) - 12, { size: 15, color: K.bad, align: 'left' });
        tx(ctx, 'f′(2) = g′(2) = 0, so (f + g)′(2) = 0', 713, 356, { size: 14.5, color: K.U });
        tx(ctx, "h′(2) = 1, but (2h)′(2) = 2 and 0′(2) = 0", 713, 386, { size: 14.5, color: K.bad });
        tx(ctx, 'b = 0 gives a subspace; b = 1 does not', 713, 420, { size: 13.5, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(k, 3), () => {
        Z.draw(ctx);
        tx(ctx, 'k', Z.x + Z.w, Z.Y(0) + 14, { size: 14, color: C.GREY_B, align: 'right' });
        for (let j = 1; j <= 12; j++) {
          const z = 1 / j, w = (j % 2 ? -0.9 : 0.9) / Math.sqrt(j);
          seg(ctx, Z.X(j - 0.15), Z.Y(0), Z.X(j - 0.15), Z.Y(z), K.v, { width: 2.4 }); dot(ctx, Z.X(j - 0.15), Z.Y(z), K.v, 3.5);
          seg(ctx, Z.X(j + 0.15), Z.Y(0), Z.X(j + 0.15), Z.Y(w), K.w, { width: 2.4 }); dot(ctx, Z.X(j + 0.15), Z.Y(w), K.w, 3.5);
          dot(ctx, Z.X(j), Z.Y(z + w), K.hi, 4.5);
        }
        tx(ctx, 'z_{k} = 1/k', 760, 130, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'w_{k} = ±0.9/√k', 760, 152, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'z_{k} + w_{k}', 760, 174, { size: 14.5, color: K.hi, align: 'left' });
        tx(ctx, 'lim z_{k} = lim w_{k} = 0  ⇒  lim (z_{k} + w_{k}) = 0', 713, 356, { size: 14.5, color: K.hi });
        tx(ctx, 'and lim (a z_{k}) = 0: closed under + and scalars', 713, 384, { size: 14, color: C.GREY_A });
        tx(ctx, 'also subspaces: differentiable functions on R', 713, 420, { size: 13.5, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(k, 4), () => {
        const ax = (q, lab) => { seg(ctx, ...R3(0, 0, 0), ...R3(...q), C.GREY_C, { width: 1.2 }); tx(ctx, lab, ...R3(...q.map(c => c * 1.1)), { size: 14, color: C.GREY_B }); };
        ax([2.2, 0, 0], 'x'); ax([0, 2.5, 0], 'y'); ax([0, 0, 2.1], 'z');
        const pz = (x, y) => R3(x, y, -0.2 * x + 0.15 * y);
        poly(ctx, [pz(-1.5, -1.6), pz(1.5, -1.6), pz(1.5, 1.6), pz(-1.5, 1.6)], K.U, { fillAlpha: 0.18 });
        const d = [0.5, 0.9, 1.1];
        seg(ctx, ...R3(...d.map(c => -1.3 * c)), ...R3(...d.map(c => 1.3 * c)), K.w, { width: 3 });
        dot(ctx, ...R3(0, 0, 0), K.hi, 6);
        tx(ctx, '{0}', R3(0, 0, 0)[0] + 10, R3(0, 0, 0)[1] + 16, { size: 15, color: K.hi, align: 'left' });
        tx(ctx, 'a plane through 0', pz(1.5, 1.6)[0] + 18, pz(1.5, 1.6)[1] + 6, { size: 14, font: 'sans', color: K.U, align: 'left' });
        tx(ctx, 'a line through 0', R3(...d.map(c => 1.3 * c))[0] + 8, R3(...d.map(c => 1.3 * c))[1] - 6, { size: 14, font: 'sans', color: K.w, align: 'left' });
        tx(ctx, '{0}, lines through 0, planes through 0, R^{3}', 713, 438, { size: 14, font: 'sans', color: K.U });
      });
    }, { k: 0, r0: 1 });
    const n = F.note(s, 'Additive inverses follow automatically from scalar closure: (−1)u = −u in U.');
    s.step('1.33-1.34: U ⊆ V is a subspace iff 0 ∈ U, closed under +, and closed under · F', t => {
      t.set(L, { r0: 0 }); t.to(L, { r0: 1 }, { dur: 1.8, ease: 'linear' });
      F.say(t, n, 'Additive inverses follow automatically from scalar closure: (−1)u = −u in U.');
    });
    s.step('Why check 0 ∈ U first? Empty set {} passes both closure laws vacuously yet lacks 0', t => {
      t.to(L, { k: 1 }, { dur: 0.9 });
      F.say(t, n, 'And shifted affine sets (b ≠ 0) fail at once, because they do not contain 0.');
    });
    s.step("1.35(a,d): {x ∈ F<sup>4</sup> : x<sub>3</sub> = 5x<sub>4</sub> + b} and {f : f′(2) = b} contain 0 iff b = 0", t => {
      t.to(L, { k: 2 }, { dur: 0.9 });
      F.say(t, n, 'When b = 0, linearity of coordinates and of differentiation gives closure under + and scalar *.');
    });
    s.step('1.35(b,c,e): Continuous functions, differentiable functions and null sequences are closed under + and scalar *', t => {
      t.to(L, { k: 3 }, { dur: 0.9 });
      F.say(t, n, 'Sums and multiples stay continuous, differentiable, or null → subspaces of R^{[0,1]}, R^{R} and C^{∞}.');
    });
    s.step('Geometric census: subspaces of R<sup>2</sup> are {0}, lines through 0, and R<sup>2</sup>', t => {
      t.to(L, { k: 4 }, { dur: 0.9 });
      F.say(t, n, 'Subspaces of R^{3} are {0}, lines through 0, planes through 0, and R^{3}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: sums of subspaces
  (function () {
    if (!document.getElementById('s-sum-of-subspaces-138-140')) return;
    const s = new Scene('#s-sum-of-subspaces-138-140');
    F.title(s, 'Section 1C (1.36-1.40): sums of subspaces versus unions');
    const P = plane({ x: 30, y: 56, w: 440, h: 410, xr: [-2, 2.6], yr: [-1.8, 2.4] });
    const R3 = proj3([250, 290], [-36, 26], [64, 0], [0, -64]);
    const L = F.layer(s, (ctx, p) => {
      const k = p.k;
      const a0 = wt(k, 0), a1 = k <= 1 ? wt(k, 1) : (k <= 3 ? 1 - 0.45 * clamp(k - 1) : 0.55 * clamp(4 - k)), a4 = clamp(k - 3);
      // view 0: the union of the two axes is not closed under addition
      fade(ctx, a0, () => {
        P.draw(ctx);
        const O = [P.X(0), P.Y(0)];
        seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), K.U, { width: 4 });
        seg(ctx, P.X(0), P.y, P.X(0), P.y + P.h, K.w, { width: 4 });
        tx(ctx, 'U_{1}: x-axis', P.X(1.7), P.Y(0) + 20, { size: 15, color: K.U });
        tx(ctx, 'U_{2}: y-axis', P.X(0) - 10, P.Y(2.2), { size: 15, color: K.w, align: 'right' });
        vec(ctx, ...O, P.X(1), P.Y(0), K.v, { width: 3.2 }); tx(ctx, '(1, 0)', P.X(1), P.Y(0) - 16, { size: 14.5, color: K.v });
        vec(ctx, ...O, P.X(0), P.Y(1), K.v, { width: 3.2 }); tx(ctx, '(0, 1)', P.X(0) - 10, P.Y(1), { size: 14.5, color: K.v, align: 'right' });
        seg(ctx, P.X(1), P.Y(0), P.X(1), P.Y(1), K.bad, { dash: [5, 4], width: 1.6 });
        seg(ctx, P.X(0), P.Y(1), P.X(1), P.Y(1), K.bad, { dash: [5, 4], width: 1.6 });
        vec(ctx, ...O, P.X(1), P.Y(1), K.bad, { width: 3 });
        dot(ctx, P.X(1), P.Y(1), K.bad, 5.5);
        tx(ctx, '(1, 1) ∉ U_{1} ∪ U_{2}', P.X(1) + 10, P.Y(1) - 14, { size: 15, color: K.bad, align: 'left' });
        tx(ctx, 'U_{1} + U_{2} = R^{2} is closed', P.X(-1.9), P.Y(-1.45), { size: 14, font: 'sans', color: K.hi, align: 'left' });
      });
      // view 1: U = x-axis and W = y-axis in F^3 sum to the plane z = 0
      fade(ctx, a1, () => {
        const ax = (q, lab) => { seg(ctx, ...R3(0, 0, 0), ...R3(...q), C.GREY_C, { width: 1.2, dash: [4, 4] }); tx(ctx, lab, ...R3(...q.map(c => c * 1.1)), { size: 14, color: C.GREY_B }); };
        poly(ctx, [R3(-2, -1.8, 0), R3(2, -1.8, 0), R3(2, 2.2, 0), R3(-2, 2.2, 0)], K.hi, { fillAlpha: 0.09, width: 1.2 });
        ax([0, 0, 2.6], 'z');
        seg(ctx, ...R3(-2.4, 0, 0), ...R3(2.4, 0, 0), K.U, { width: 3.5 });
        seg(ctx, ...R3(0, -2.2, 0), ...R3(0, 2.6, 0), K.w, { width: 3.5 });
        tx(ctx, 'U = {(x, 0, 0)}', R3(2.4, 0, 0)[0] + 8, R3(2.4, 0, 0)[1] + 14, { size: 15, color: K.U, align: 'left' });
        tx(ctx, 'W = {(0, y, 0)}', R3(0, 2.6, 0)[0] - 30, R3(0, 2.6, 0)[1] - 26, { size: 15, color: K.w, align: 'center' });
        vec(ctx, ...R3(0, 0, 0), ...R3(1.5, 0, 0), K.v); vec(ctx, ...R3(0, 0, 0), ...R3(0, 1.6, 0), K.v);
        seg(ctx, ...R3(1.5, 0, 0), ...R3(1.5, 1.6, 0), K.hi, { dash: [5, 4], width: 1.5 });
        seg(ctx, ...R3(0, 1.6, 0), ...R3(1.5, 1.6, 0), K.hi, { dash: [5, 4], width: 1.5 });
        vec(ctx, ...R3(0, 0, 0), ...R3(1.5, 1.6, 0), K.hi, { width: 3 });
        tx(ctx, '(x, 0, 0) + (0, y, 0) = (x, y, 0)', 250, 410, { size: 15, color: K.hi });
        tx(ctx, 'U + W = {(x, y, 0)}: the xy-plane', 250, 438, { size: 14, font: 'sans', color: K.hi });
      });
      // view 4: V_1 + V_2 is inside every subspace that contains V_1 and V_2
      fade(ctx, a4, () => {
        blob(ctx, 250, 262, 212, 196, C.GREY_C, { fillAlpha: 0.03 });
        tx(ctx, 'V', 250, 88, { size: 17, color: C.GREY_B });
        blob(ctx, 250, 282, 190, 160, K.s, { dash: [7, 5], fillAlpha: 0.04 });
        tx(ctx, 'any subspace', 250, 156, { size: 14, font: 'sans', color: K.s });
        tx(ctx, 'containing V_{1} and V_{2}', 250, 176, { size: 14, font: 'sans', color: K.s });
        blob(ctx, 250, 296, 140, 104, K.hi, { fillAlpha: 0.06 });
        tx(ctx, 'V_{1} + V_{2}', 250, 214, { size: 15, color: K.hi });
        blob(ctx, 200, 310, 62, 46, K.U, { fillAlpha: 0.12 }); tx(ctx, 'V_{1}', 168, 290, { size: 15, color: K.U });
        blob(ctx, 300, 310, 62, 46, K.w, { fillAlpha: 0.12 }); tx(ctx, 'V_{2}', 332, 290, { size: 15, color: K.w });
        dot(ctx, 176, 326, K.U, 5); tx(ctx, 'v_{1}', 176, 344, { size: 14, color: K.U });
        dot(ctx, 324, 326, K.w, 5); tx(ctx, 'v_{2}', 324, 344, { size: 14, color: K.w });
        dot(ctx, 250, 374, K.hi, 6);
        bow(ctx, 180, 332, 244, 372, K.hi, { bend: 12, width: 1.8 });
        bow(ctx, 320, 332, 256, 372, K.hi, { bend: -12, width: 1.8 });
        tx(ctx, 'v_{1} + v_{2}', 250, 392, { size: 14.5, color: K.hi });
      });
      // right: Example 1.38 in F^4 by two inclusions
      const x0 = 500, sx = x0 + 104, cw = 70;
      const eA = wt(k, 2), eB = wt(k, 3);
      fade(ctx, 0.55 + 0.45 * Math.max(eA, eB), () => {
        panel(ctx, x0, 56, 430, 410, { title: 'Example 1.38 in F^{4}', color: K.v });
        tx(ctx, 'U = {(x, x, y, y)},  W = {(x, x, x, y)}', x0 + 215, 100, { size: 15, color: C.GREY_A });
        const row = (y, lab, vals, col, o = {}) => {
          tx(ctx, lab, sx - 10, y + 16, { size: 15, color: col, align: 'right' });
          slots(ctx, sx, y, vals, Object.assign({ color: col, cw, ch: 32, gap: 6, size: 14.5 }, o));
        };
        fade(ctx, 0.65 + 0.35 * eA, () => {
          row(122, 'u ∈ U', ['a', 'a', 'b', 'b'], K.U);
          row(160, 'w ∈ W', ['c', 'c', 'c', 'd'], K.w);
          seg(ctx, sx - 60, 199, sx + 4 * cw + 18, 199, C.GREY_B, { width: 1.3 });
          row(205, 'u + w', ['a + c', 'a + c', 'b + c', 'b + d'], K.hi, { fill: i => (i < 2 ? K.hi : NONE), textColor: C.WHITE });
          tx(ctx, 'slots 1 and 2 agree: U + W ⊆ {(x, x, y, z)}', x0 + 215, 256, { size: 14, color: K.hi });
        });
        seg(ctx, x0 + 20, 274, x0 + 410, 274, C.GREY_D, { width: 1 });
        fade(ctx, 0.65 + 0.35 * eB, () => {
          row(290, 'u′ ∈ U', ['x', 'x', 'y', 'y'], K.U);
          row(328, 'w′ ∈ W', ['0', '0', '0', 'z - y'], K.w);
          seg(ctx, sx - 60, 367, sx + 4 * cw + 18, 367, C.GREY_B, { width: 1.3 });
          row(373, 'u′ + w′', ['x', 'x', 'y', 'z'], K.hi);
          tx(ctx, 'every (x, x, y, z) is in U + W, so', x0 + 215, 424, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'U + W = {(x, x, y, z) : x, y, z ∈ F}', x0 + 215, 448, { size: 15, color: K.hi });
        });
      });
    }, { k: 0 });
    const n = F.note(s, 'To stay inside the category of subspaces, replace set union with the subspace sum U_{1} + U_{2}.');
    s.step('Unions of subspaces break addition: U<sub>1</sub> ∪ U<sub>2</sub> is a subspace iff one contains the other', t => {
      F.say(t, n, 'To stay inside the category of subspaces, replace set union with the subspace sum U_{1} + U_{2}.');
    });
    s.step('1.36-1.37: U = {(x,0,0)} + W = {(0,y,0)} in F<sup>3</sup> gives xy-plane {(x,y,0)}', t => {
      t.to(L, { k: 1 }, { dur: 1 });
      F.say(t, n, 'Every summand V_{k} sits inside V_{1} + ⋯ + V_{m} by setting all other v_{j} = 0.');
    });
    s.step('1.38 Two-inclusion method in F<sup>4</sup>: (a,a,b,b) + (c,c,c,d) = (a+c, a+c, b+c, b+d)', t => {
      t.to(L, { k: 2 }, { dur: 0.8 });
      F.say(t, n, 'First two coordinates always match → U + W ⊆ {(x, x, y, z)}.');
    });
    s.step('1.38 Reverse inclusion: decompose arbitrary (x,x,y,z) = (x,x,y,y) + (0,0,0,z-y)', t => {
      t.to(L, { k: 3 }, { dur: 0.8 });
      F.say(t, n, 'First term is in U, second term is in W → U + W = {(x, x, y, z)}.');
    });
    s.step('1.40 Universal property: any subspace containing V<sub>1</sub>, …, V<sub>m</sub> must contain their finite sums', t => {
      t.to(L, { k: 4 }, { dur: 1 });
      F.say(t, n, 'Hence V_{1} + ⋯ + V_{m} is the smallest subspace of V containing all of V_{1}, …, V_{m}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: direct sums
  (function () {
    if (!document.getElementById('s-direct-sum-zero-test-144-146')) return;
    const s = new Scene('#s-direct-sum-zero-test-144-146');
    F.title(s, 'Section 1C (1.41-1.46): direct sums and the zero test');
    const P = plane({ x: 30, y: 56, w: 440, h: 410, xr: [-2.6, 3.8], yr: [-1.4, 3.6], ticks: { x: [1, 2, 3], y: [1, 2, 3] } });
    const R3 = proj3([240, 300], [-42, 30], [80, 0], [0, -80]);
    const V3 = C.ORANGE;
    const L = F.layer(s, (ctx, p) => {
      const k = p.k, a2 = clamp(3 - k), a3 = clamp(k - 2);
      // ---- left, views 0-2: decompositions in R^2
      fade(ctx, a2, () => {
        P.draw(ctx);
        const O = [P.X(0), P.Y(0)], A = q => [P.X(q[0]), P.Y(q[1])];
        fade(ctx, clamp(2 - k), () => {
          seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), K.U, { width: 3.5 });
          seg(ctx, P.X(0), P.y, P.X(0), P.y + P.h, K.w, { width: 3.5 });
          tx(ctx, 'V_{1}', P.X(3.5), P.Y(0) + 20, { size: 16, color: K.U });
          tx(ctx, 'V_{2}', P.X(0) - 14, P.Y(3.4), { size: 16, color: K.w, align: 'right' });
          fade(ctx, 1 - 0.6 * wt(k, 1), () => {
            seg(ctx, ...A([3, 0]), ...A([3, 2]), C.GREY_B, { dash: [5, 4], width: 1.4 });
            seg(ctx, ...A([0, 2]), ...A([3, 2]), C.GREY_B, { dash: [5, 4], width: 1.4 });
            vec(ctx, ...O, ...A([3, 0]), K.U, { width: 3 }); tx(ctx, '(3, 0)', P.X(1.5), P.Y(0) - 14, { size: 14.5, color: K.U });
            vec(ctx, ...O, ...A([0, 2]), K.w, { width: 3 }); tx(ctx, '(0, 2)', P.X(0) + 8, P.Y(1.2), { size: 14.5, color: K.w, align: 'left' });
            vec(ctx, ...O, ...A([3, 2]), C.WHITE, { width: 3 }); tx(ctx, 'v = (3, 2)', P.X(3) + 8, P.Y(2) - 14, { size: 15, color: C.WHITE, align: 'left' });
            tx(ctx, 'only one way: v_{1} = (3, 0), v_{2} = (0, 2)', P.X(0.2), P.Y(-1.1), { size: 14, font: 'sans', color: C.GREY_A, align: 'left' });
          });
          fade(ctx, wt(k, 1), () => {
            dot(ctx, ...O, K.hi, 7);
            tx(ctx, '0 = 0 + 0 is the only zero sum', P.X(0.25), P.Y(-0.55), { size: 14.5, color: K.hi, align: 'left' });
          });
        });
        fade(ctx, wt(k, 2), () => {
          lineThru(ctx, P, [2, 1], K.U, { width: 3.5 });
          lineThru(ctx, P, [-1, 1.5], K.w, { width: 3.5 });
          tx(ctx, 'U', P.X(3.5), P.Y(1.75) + 18, { size: 17, color: K.U });
          tx(ctx, 'W', P.X(-2.2) + 22, P.Y(3.3), { size: 17, color: K.w });
          seg(ctx, ...A([2, 1]), ...A([1, 2.5]), C.GREY_B, { dash: [5, 4], width: 1.4 });
          seg(ctx, ...A([-1, 1.5]), ...A([1, 2.5]), C.GREY_B, { dash: [5, 4], width: 1.4 });
          vec(ctx, ...O, ...A([2, 1]), K.U, { width: 3 }); tx(ctx, 'u = (2, 1)', P.X(2) + 8, P.Y(1) + 14, { size: 14.5, color: K.U, align: 'left' });
          vec(ctx, ...O, ...A([-1, 1.5]), K.w, { width: 3 }); tx(ctx, 'w = (-1, 1.5)', P.X(-1) - 8, P.Y(1.5) + 4, { size: 14.5, color: K.w, align: 'right' });
          vec(ctx, ...O, ...A([1, 2.5]), C.WHITE, { width: 3 }); tx(ctx, 'v = (1, 2.5)', P.X(1) + 8, P.Y(2.5) - 12, { size: 15, color: C.WHITE, align: 'left' });
          dot(ctx, ...O, K.hi, 7);
          tx(ctx, 'U ∩ W = {0}', P.X(0.3), P.Y(-0.55), { size: 15, color: K.hi, align: 'left' });
        });
      });
      // ---- left, views 3-4: Example 1.44 in F^3
      fade(ctx, a3, () => {
        const ax = (q, lab) => tx(ctx, lab, ...R3(...q), { size: 14, color: C.GREY_B });
        seg(ctx, ...R3(-1.9, 0, 0), ...R3(1.9, 0, 0), C.GREY_C, { width: 1.1, dash: [4, 4] }); ax([2.15, 0, 0], 'x');
        poly(ctx, [R3(-1.6, -1.3, 0), R3(1.6, -1.3, 0), R3(1.6, 1.9, 0), R3(-1.6, 1.9, 0)], K.U, { fillAlpha: 0.13 });
        ax([0, 2.1, 0], 'y');
        fade(ctx, 1 - 0.6 * clamp(k - 3), () => {
          seg(ctx, ...R3(0, 0, -1.5), ...R3(0, 0, 2.4), K.w, { width: 3.2 });
          seg(ctx, ...R3(0, -1.4, -1.4), ...R3(0, 2.1, 2.1), V3, { width: 3.2 });
        });
        ax([0, 0, 2.62], 'z');
        tx(ctx, 'V_{1} = {(x, y, 0)}', ...R3(1.6, 1.9, 0).map((c, i) => c + (i ? 20 : 0)), { size: 15, color: K.U });
        tx(ctx, 'V_{2} = {(0, 0, z)}', R3(0, 0, 2.4)[0] - 14, R3(0, 0, 2.4)[1] + 6, { size: 15, color: K.w, align: 'right' });
        tx(ctx, 'V_{3} = {(0, y, y)}', R3(0, 2.1, 2.1)[0] - 12, R3(0, 2.1, 2.1)[1] - 16, { size: 15, color: V3, align: 'right' });
        dot(ctx, ...R3(0, 0, 0), K.hi, 6.5);
        fade(ctx, wt(k, 3), () => tx(ctx, 'any two of them meet only in 0', 250, 452, { size: 14.5, font: 'sans', color: K.hi }));
        fade(ctx, clamp(k - 3), () => {
          const u = p.tri;
          vec(ctx, ...R3(0, 0, 0), ...R3(0, 1, 0), K.U, { width: 4.5, head: 13, u: clamp(u * 3) });
          vec(ctx, ...R3(0, 1, 0), ...R3(0, 1, 1), K.w, { width: 4.5, head: 13, u: clamp(u * 3 - 1) });
          vec(ctx, ...R3(0, 1, 1), ...R3(0, 0, 0), V3, { width: 4.5, head: 13, u: clamp(u * 3 - 2) });
          fade(ctx, clamp(u * 3), () => tx(ctx, '(0, 1, 0)', ...R3(0, 0.55, 0).map((c, i) => c + (i ? 18 : 0)), { size: 14, color: K.U }));
          fade(ctx, clamp(u * 3 - 1), () => tx(ctx, '(0, 0, 1)', R3(0, 1, 0.5)[0] + 8, R3(0, 1, 0.5)[1], { size: 14, color: K.w, align: 'left' }));
          fade(ctx, clamp(u * 3 - 2), () => { tx(ctx, '(0, -1, -1)', 226, 226, { size: 14, color: V3, align: 'right' }); seg(ctx, 230, 232, ...R3(0, 0.45, 0.45), V3, { width: 1, dash: [2, 3] }); });
        });
      });
      // ---- right panel, one view per step
      panel(ctx, 496, 56, 434, 410, { color: K.U });
      const heads = ['Example 1.43: F^{3} = V_{1} ⊕ V_{2} ⊕ V_{3}', 'The zero test 1.45', 'Two subspaces: 1.46', 'Example 1.44: three subspaces of F^{3}', 'A nontrivial way to write 0'];
      heads.forEach((h, i) => fade(ctx, wt(k, i), () => tx(ctx, h, 713, 80, { size: 15, font: 'sans', color: K.U, bold: true })));
      const sx = 620, row = (y, lab, vals, col, o = {}) => {
        tx(ctx, lab, sx - 12, y + 16, { size: 15, color: col, align: 'right' });
        slots(ctx, sx, y, vals, Object.assign({ color: col, cw: 64, ch: 32, gap: 6, size: 15 }, o));
      };
      const lines = (arr, y0, dy) => arr.forEach(([str, col, o], i) => tx(ctx, str, 713, y0 + i * dy, Object.assign({ size: 14.5, color: col }, o || {})));
      fade(ctx, wt(k, 0), () => {
        row(110, 'v', ['3', '-1', '2'], C.WHITE);
        seg(ctx, 530, 156, 896, 156, C.GREY_D, { width: 1 });
        row(166, 'v_{1} ∈ V_{1}', ['3', '0', '0'], K.U, { fill: i => (i === 0 ? K.U : NONE) });
        row(206, 'v_{2} ∈ V_{2}', ['0', '-1', '0'], K.w, { fill: i => (i === 1 ? K.w : NONE) });
        row(246, 'v_{3} ∈ V_{3}', ['0', '0', '2'], V3, { fill: i => (i === 2 ? V3 : NONE) });
        lines([['V_{k}: vectors that are 0 outside slot k', C.GREY_A, { font: 'sans', size: 14 }],
          ['slot k of v fixes v_{k}, so the', C.GREY_A, { font: 'sans', size: 14 }],
          ['decomposition is unique: a direct sum', K.hi, { font: 'sans', size: 14 }]], 322, 26);
      });
      fade(ctx, wt(k, 1), () => lines([
        ['direct  ⟺  0 = v_{1} + ... + v_{m} forces all v_{k} = 0', K.hi],
        ['if v = v_{1} + ... + v_{m} = u_{1} + ... + u_{m},', C.GREY_A],
        ['subtract: 0 = (v_{1} - u_{1}) + ... + (v_{m} - u_{m})', K.v],
        ['each v_{k} - u_{k} ∈ V_{k}, so each is 0', K.v],
        ['hence v_{k} = u_{k}: one check at 0 suffices', K.hi]], 130, 52));
      fade(ctx, wt(k, 2), () => lines([
        ['U + W direct  ⟺  U ∩ W = {0}', K.hi, { size: 15.5 }],
        ['(⇐) let 0 = u + w with u ∈ U, w ∈ W', C.GREY_A],
        ['then u = -w ∈ W, so u ∈ U ∩ W = {0}', K.v],
        ['so u = w = 0: the zero test passes', K.s],
        ['(⇒) take v ∈ U ∩ W: 0 = v + (-v)', C.GREY_A],
        ['with v ∈ U and -v ∈ W, so v = 0', K.v]], 126, 50));
      fade(ctx, wt(k, 3), () => lines([
        ['V_{1} = {(x, y, 0)}', K.U], ['V_{2} = {(0, 0, z)}', K.w], ['V_{3} = {(0, y, y)}', V3],
        ['V_{1} ∩ V_{2}: (x, y, 0) = (0, 0, z) only for 0', C.GREY_A, { size: 14 }],
        ['V_{1} ∩ V_{3}: (0, y, y) has y = 0 only for 0', C.GREY_A, { size: 14 }],
        ['V_{2} ∩ V_{3}: (0, y, y) = (0, 0, z) only for 0', C.GREY_A, { size: 14 }],
        ['every pairwise intersection is {0}', K.hi, { font: 'sans', size: 14 }]], 122, 44));
      fade(ctx, wt(k, 4), () => {
        row(112, '∈ V_{1}', ['0', '1', '0'], K.U);
        row(152, '∈ V_{2}', ['0', '0', '1'], K.w);
        row(192, '∈ V_{3}', ['0', '-1', '-1'], V3);
        seg(ctx, sx - 50, 232, sx + 3 * 64 + 12, 232, C.GREY_B, { width: 1.3 });
        row(240, 'sum', ['0', '0', '0'], K.bad, { fill: () => K.bad });
        lines([['three nonzero vectors add up to 0, so', C.GREY_A, { font: 'sans', size: 14 }],
          ['V_{1} + V_{2} + V_{3} = F^{3} is not direct', K.bad, { font: 'sans', size: 14.5 }],
          ['pairwise checks are not enough for m ≥ 3', K.hi, { font: 'sans', size: 14 }]], 320, 28);
      });
    }, { k: 0, tri: 1 });
    const n = F.note(s, 'Example 1.43: F^{n} = V_{1} ⊕ ⋯ ⊕ V_{n} where V_{k} has nonzeros only in slot k.');
    s.step('1.41-1.43: Direct sum V<sub>1</sub> ⊕ ⋯ ⊕ V<sub>m</sub> demands unique v<sub>k</sub> ∈ V<sub>k</sub> for every v in sum', t => {
      F.say(t, n, 'Example 1.43: F^{n} = V_{1} ⊕ ⋯ ⊕ V_{n} where V_{k} has nonzeros only in slot k.');
    });
    s.step('1.45 Zero test: uniqueness for all v holds iff 0 has only trivial 0 = 0 + ⋯ + 0', t => {
      t.to(L, { k: 1 }, { dur: 0.8 });
      F.say(t, n, 'Proof: if v = sum v_{k} = sum u_{k}, subtracting gives 0 = sum (v_{k} − u_{k}) → each v_{k} = u_{k}.');
    });
    s.step('1.46 Two subspaces only: U + W is direct ⇔ U ∩ W = {0}', t => {
      t.to(L, { k: 2 }, { dur: 0.8 });
      F.say(t, n, 'Proof: 0 = u + w gives u = −w in U ∩ W = {0} → u = w = 0; conversely v ∈ U ∩ W gives 0 = v + (−v), so v = 0.');
    });
    s.step('1.44 Crucial warning for m ≥ 3: V<sub>1</sub>={(x,y,0)}, V<sub>2</sub>={(0,0,z)}, V<sub>3</sub>={(0,y,y)} in F<sup>3</sup>', t => {
      t.to(L, { k: 3 }, { dur: 1 });
      F.say(t, n, 'Every pairwise intersection V_{1} ∩ V_{2} = V_{1} ∩ V_{3} = V_{2} ∩ V_{3} equals {0}.');
    });
    s.step('Yet (0, 1, 0) + (0, 0, 1) + (0, −1, −1) = (0, 0, 0) is a nontrivial zero sum', t => {
      t.to(L, { k: 4 }, { dur: 0.6 });
      t.set(L, { tri: 0 }); t.to(L, { tri: 1 }, { dur: 1.5, delay: 0.3, ease: 'linear' });
      F.say(t, n, 'So V_{1} + V_{2} + V_{3} = F^{3} is not a direct sum: always use 1.45 when m ≥ 3.');
    });
    s.done();
  })();
})();
