/* Axler, Linear Algebra Done Right 4e, ch02x1 (exercises 2A.1-2A.10) - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C, drawRich } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, fade, clamp } = F;
  // Colour key of the book: vector blue, second list teal, scalar green, subspace purple, map gold,
  // eigenvalue pink, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, T: C.GOLD, bad: C.RED, hi: C.YELLOW, pk: C.PINK };

  // Weight of view i when a numeric prop k crossfades between views 0, 1, 2, ...
  const wt = (k, i) => clamp(1 - Math.abs(k - i));

  // Width of rich text without drawing it.
  function measure(ctx, str, o) {
    ctx.save(); ctx.globalAlpha = 0;
    const w = drawRich(ctx, str, 0, -100, Object.assign({ size: 15, font: 'math', align: 'left' }, o));
    ctx.restore();
    return w;
  }

  // One line made of coloured pieces: parts = [[text, colour, font?], ...]; centred on cx unless o.align = 'left'.
  function rowc(ctx, parts, cx, y, o = {}) {
    const ws = parts.map(([s, , font]) => measure(ctx, s, font ? Object.assign({}, o, { font }) : o));
    const W = ws.reduce((a, b) => a + b, 0);
    let x = o.align === 'left' ? cx : cx - W / 2;
    parts.forEach(([s, col, font], i) => { tx(ctx, s, x, y, Object.assign({}, o, { align: 'left', color: col || C.GREY_A }, font ? { font } : {})); x += ws[i]; });
    return W;
  }

  // Oblique projection of R^3: x toward the viewer (down left), y to the right, z up.
  const proj3 = (O, ex, ey, ez) => (x, y, z) => [O[0] + x * ex[0] + y * ey[0] + z * ez[0], O[1] + x * ex[1] + y * ey[1] + z * ez[1]];
  function poly(ctx, pts, col, o = {}) {
    ctx.save(); ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.14;
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  }
  function axes3(ctx, R, r, labels = ['x', 'y', 'z']) {
    const E = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    E.forEach((e, i) => {
      const a = R(...e.map(c => -r * c)), b = R(...e.map(c => r * c)), l = R(...e.map(c => (r + 0.35) * c));
      seg(ctx, ...a, ...b, C.GREY_C, { width: 1.2 });
      tx(ctx, labels[i], ...l, { size: 14, color: C.GREY_B });
    });
  }
  // A rounded highlight box around a cell.
  function box(ctx, x, y, w, h, col, a = 0.18) {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.restore();
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.strokeRect(x, y, w, h); ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 2A.1-2A.3 spans
  (function () {
    if (!document.getElementById('s-2a1-2a3-span-transforms')) return;
    const s = new Scene('#s-2a1-2a3-span-transforms');
    F.title(s, 'Exercises 2A.1-2A.3: a redundant spanning list, and two list changes that keep the span');
    const R = proj3([244, 272], [-29, 20.5], [51, 0], [0, -51]);
    const P = plane({ x: 30, y: 80, w: 440, h: 380, xr: [-1.9, 5], yr: [-1.6, 3.8], ticks: { x: [1, 2, 3, 4], y: [-1, 1, 2, 3] } });
    const vA = [[4, 1], [3, 3], [0, 2], [-1, 1]];   // 2A.2 drawn with v_1, ..., v_4
    const vB = [[1, 2], [2.5, -1], [1, 1.5]];       // 2A.3 drawn with v_1, v_2, v_3
    const wB = [[1, 2], [3.5, 1], [4.5, 2.5]];       // w_k = v_1 + ... + v_k
    const L = F.layer(s, (ctx, p) => {
      // ---- left, view 0: the plane U in R^3
      fade(ctx, wt(p.k, 0), () => {
        panel(ctx, 30, 56, 440, 410, { title: 'U = {(x, y, z) : x + y + z = 0}, a plane in R^{3}', color: K.U });
        const a = 2.1;
        axes3(ctx, R, 2.6);
        poly(ctx, [R(a, -a, 0), R(a, 0, -a), R(0, a, -a), R(-a, a, 0), R(-a, 0, a), R(0, -a, a)].map(q => q), K.U, { fillAlpha: 0.16, width: 1.8 });
        const O = R(0, 0, 0);
        // the general point (x, y, -x-y) with x = 1.5, y = 0.5
        fade(ctx, p.dec, () => {
          seg(ctx, ...O, ...R(1.5, 0, -1.5), K.s, { dash: [5, 4], width: 2 });
          seg(ctx, ...R(1.5, 0, -1.5), ...R(1.5, 0.5, -2), K.s, { dash: [5, 4], width: 2 });
          vec(ctx, ...O, ...R(1.5, 0.5, -2), C.WHITE, { width: 2.2, u: p.dec });
          dot(ctx, ...R(1.5, 0.5, -2), C.WHITE, 4.5);
          tx(ctx, '(x, y, -x - y)', R(1.5, 0.5, -2)[0] + 14, R(1.5, 0.5, -2)[1] - 4, { size: 14, color: C.WHITE, align: 'left' });
          tx(ctx, 'x = 1.5, y = 0.5', R(1.5, 0.5, -2)[0] + 14, R(1.5, 0.5, -2)[1] + 16, { size: 13.5, font: 'sans', color: K.s, align: 'left' });
        });
        vec(ctx, ...O, ...R(1, 0, -1), K.v); tx(ctx, '(1, 0, -1)', R(1, 0, -1)[0] - 8, R(1, 0, -1)[1] + 18, { size: 14, color: K.v, align: 'right' });
        vec(ctx, ...O, ...R(0, 1, -1), K.v); tx(ctx, '(0, 1, -1)', R(0, 1, -1)[0] + 8, R(0, 1, -1)[1] + 4, { size: 14, color: K.v, align: 'left' });
        fade(ctx, p.pad, () => {
          vec(ctx, ...O, ...R(1, -1, 0), K.hi, { u: p.pad }); tx(ctx, '(1, -1, 0)', R(1, -1, 0)[0] - 6, R(1, -1, 0)[1] - 12, { size: 14, color: K.hi, align: 'right' });
          vec(ctx, ...O, ...R(2, -1, -1), K.hi, { u: p.pad }); tx(ctx, '(2, -1, -1)', R(2, -1, -1)[0] - 6, R(2, -1, -1)[1] + 16, { size: 14, color: K.hi, align: 'right' });
        });
        dot(ctx, ...O, C.WHITE, 3.5);
      });
      // ---- left, views 1 and 2: a drawn instance in R^2
      fade(ctx, Math.max(wt(p.k, 1), wt(p.k, 2)), () => {
        panel(ctx, 30, 56, 440, 410, { title: 'A drawn instance in R^{2}', color: K.v });
        P.draw(ctx);
      });
      const A = q => [P.X(q[0]), P.Y(q[1])], O2 = [P.X(0), P.Y(0)];
      fade(ctx, wt(p.k, 1), () => {
        // v_1, ..., v_4 from the origin
        vA.forEach((q, i) => {
          vec(ctx, ...O2, ...A(q), K.v, { width: 2.4 });
          fade(ctx, p.inc, () => vec(ctx, ...O2, ...A(q), K.hi, { width: 1.2, head: 0.1 }));
        });
        tx(ctx, 'v_{1}', P.X(4) + 12, P.Y(1) + 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v_{2}', P.X(3) + 2, P.Y(3) - 14, { size: 15, color: K.v });
        tx(ctx, 'v_{3}', P.X(0) + 8, P.Y(2) + 18, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v_{4}', P.X(-1) - 8, P.Y(1) + 6, { size: 15, color: K.v, align: 'right' });
        // the u chain: u_4 = v_4 from 0, then u_3, u_2, u_1 tip to tip
        const chain = [[[0, 0], vA[3], 'u_{4}'], [vA[3], vA[2], 'u_{3}'], [vA[2], vA[1], 'u_{2}'], [vA[1], vA[0], 'u_{1}']];
        chain.forEach(([a, b, lab], i) => {
          const u = clamp(p.ch * 4 - i);
          vec(ctx, ...A(a), ...A(b), K.w, { u, width: 3.2, dash: i === 0 ? [] : [7, 4] });
          const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
          const off = [[-12, 14], [-16, -6], [0, -16], [14, 2]][i];
          fade(ctx, (u - 0.6) * 2.5, () => tx(ctx, lab, P.X(m[0]) + off[0], P.Y(m[1]) + off[1], { size: 15, color: K.w, align: i <= 1 ? 'right' : (i === 3 ? 'left' : 'center') }));
        });
        fade(ctx, p.inc, () => {
          tx(ctx, 'v_{3} = u_{3} + u_{4}', P.X(0.45), P.Y(-0.55), { size: 14, color: K.hi, align: 'left' });
          tx(ctx, 'v_{2} = u_{2} + u_{3} + u_{4}', P.X(0.45), P.Y(-0.88), { size: 14, color: K.hi, align: 'left' });
          tx(ctx, 'v_{1} = u_{1} + u_{2} + u_{3} + u_{4}', P.X(0.45), P.Y(-1.21), { size: 14, color: K.hi, align: 'left' });
        });
      });
      fade(ctx, wt(p.k, 2), () => {
        // v_1, v_2, v_3 tip to tail; w_k from the origin to each joint
        const joints = [[0, 0], ...wB];
        vB.forEach((q, i) => {
          vec(ctx, ...A(joints[i]), ...A(joints[i + 1]), K.v, { width: 2.6 });
        });
        tx(ctx, 'v_{1}', P.X(0.5) - 10, P.Y(1) - 4, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'v_{2}', P.X(2.25) + 6, P.Y(1.5) - 10, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v_{3}', P.X(4) + 4, P.Y(1.75) + 14, { size: 15, color: K.v, align: 'left' });
        wB.forEach((q, i) => {
          const u = clamp(p.tel * 3 - i);
          vec(ctx, ...O2, ...A(q), K.w, { u, width: 3, dash: i ? [7, 4] : [] });
          fade(ctx, (u - 0.6) * 2.5, () => tx(ctx, ['w_{1} = v_{1}', 'w_{2}', 'w_{3}'][i], P.X(q[0]) + [-14, 8, 10][i], P.Y(q[1]) + [-12, 18, -10][i], { size: 15, color: K.w, align: i ? 'left' : 'right' }));
        });
        fade(ctx, p.tel, () => {
          tx(ctx, 'v_{2} = w_{2} - w_{1}, v_{3} = w_{3} - w_{2}', P.X(0.9), P.Y(-1.05), { size: 14, color: K.hi, align: 'left' });
        });
      });

      // ---- right panel
      const x0 = 490, cx = 710;
      panel(ctx, x0, 56, 440, 410, { title: ['2A.1: a spanning list of U', '2A.2: u_{k} = v_{k} - v_{k+1}, u_{4} = v_{4}', '2A.3: w_{k} = v_{1} + ... + v_{k}'][Math.round(p.k)], color: [K.U, K.w, K.w][Math.round(p.k)] });
      fade(ctx, wt(p.k, 0), () => {
        tx(ctx, 'x + y + z = 0 means z = -x - y, so', cx, 100, { size: 14, font: 'sans', color: C.GREY_A });
        rowc(ctx, [['(x, y, -x - y)', C.WHITE], [' = ', C.GREY_B], ['x', K.s], ['(1, 0, -1)', K.v], [' + ', C.GREY_B], ['y', K.s], ['(0, 1, -1)', K.v]], cx, 130, { size: 15.5 });
        rowc(ctx, [['U = span(', K.U], ['(1, 0, -1), (0, 1, -1)', K.v], [')', K.U]], cx, 162, { size: 15.5 });
        seg(ctx, x0 + 40, 186, x0 + 400, 186, C.GREY_D, { width: 1 });
        tx(ctx, 'a list of four distinct vectors in U:', cx, 210, { size: 14, font: 'sans', color: C.GREY_A });
        const rows = [[['1', '-1', '0'], '= (1, 0, -1) - (0, 1, -1)', true], [['1', '0', '-1'], 'from the spanning pair', false],
          [['0', '1', '-1'], 'from the spanning pair', false], [['2', '-1', '-1'], '= 2(1, 0, -1) - (0, 1, -1)', true]];
        rows.forEach(([vals, why, padded], i) => fade(ctx, padded ? p.pad : 1, () => {
          const y = 228 + i * 44, col = padded ? K.hi : K.v;
          slots(ctx, x0 + 26, y, vals, { color: col, cw: 38, ch: 30, gap: 4, size: 14.5 });
          tx(ctx, 'sum 0', x0 + 172, y + 16, { size: 13.5, font: 'sans', color: K.U });
          tx(ctx, why, x0 + 214, y + 16, { size: 13.5, color: padded ? K.hi : C.GREY_B, align: 'left', font: padded ? 'math' : 'sans' });
        }));
        fade(ctx, p.pad, () => {
          tx(ctx, 'each added vector already lies in U, so by 2.6', cx, 416, { size: 13.5, font: 'sans', color: K.hi });
          tx(ctx, 'the span of all four is still U', cx, 438, { size: 13.5, font: 'sans', color: K.hi });
        });
      });
      const tri = (x, y, cells, rl, cl, colr) => {
        F.matrix(ctx, x, y, cells, { cw: 34, ch: 26, size: 14.5, color: (r, c) => (cells[r][c] === '0' ? C.GREY_D : colr) });
        rl.forEach((l, i) => tx(ctx, l, x - 8, y + 13 + i * 26, { size: 14, color: K.v, align: 'right' }));
        cl.forEach((l, i) => tx(ctx, l, x + 17 + i * 34, y - 12, { size: 14, color: colr }));
      };
      fade(ctx, wt(p.k, 1), () => {
        const n4 = [0, 1, 2, 3];
        const M1 = n4.map(r => n4.map(c => (r === c ? '1' : r === c + 1 ? '-1' : '0')));
        const M2 = n4.map(r => n4.map(c => (r >= c ? '1' : '0')));
        tx(ctx, 'column k: u_{k} in terms of v', x0 + 110, 98, { size: 13.5, font: 'sans', color: K.w });
        tri(x0 + 46, 128, M1, ['v_{1}', 'v_{2}', 'v_{3}', 'v_{4}'], ['u_{1}', 'u_{2}', 'u_{3}', 'u_{4}'], K.w);
        fade(ctx, clamp(p.ch * 1.5), () => {
          tx(ctx, 'column j: v_{j} in terms of u', x0 + 330, 98, { size: 13.5, font: 'sans', color: K.v });
          F.matrix(ctx, x0 + 262, 128, M2, { cw: 34, ch: 26, size: 14.5, color: (r, c) => (M2[r][c] === '0' ? C.GREY_D : K.v) });
          ['u_{1}', 'u_{2}', 'u_{3}', 'u_{4}'].forEach((l, i) => tx(ctx, l, x0 + 254, 141 + i * 26, { size: 14, color: K.w, align: 'right' }));
          ['v_{1}', 'v_{2}', 'v_{3}', 'v_{4}'].forEach((l, i) => tx(ctx, l, x0 + 279 + i * 34, 116, { size: 14, color: K.v }));
        });
        tx(ctx, 'each u_{k} is in span(v_{1}, ..., v_{4}) = V', cx, 268, { size: 15, color: K.w });
        tx(ctx, 'so span(u_{1}, ..., u_{4}) ⊆ V', cx, 296, { size: 15, color: K.w });
        fade(ctx, p.inc, () => {
          seg(ctx, x0 + 40, 320, x0 + 400, 320, C.GREY_D, { width: 1 });
          tx(ctx, 'each v_{j} is in span(u_{1}, ..., u_{4}), so by 2.6', cx, 346, { size: 15, color: K.v });
          tx(ctx, 'V = span(v_{1}, ..., v_{4}) ⊆ span(u_{1}, ..., u_{4})', cx, 374, { size: 15, color: K.v });
          rowc(ctx, [['both inclusions:  ', K.hi, 'sans'], ['span(u_{1}, ..., u_{4}) = V', K.hi]], cx, 418, { size: 16 });
        });
      });
      fade(ctx, wt(p.k, 2), () => {
        const n3 = [0, 1, 2];
        const W1 = n3.map(r => n3.map(c => (r <= c ? '1' : '0')));
        const W2 = n3.map(r => n3.map(c => (r === c ? '1' : r === c - 1 ? '-1' : '0')));
        tx(ctx, 'column k: w_{k} in terms of v', x0 + 110, 98, { size: 13.5, font: 'sans', color: K.w });
        F.matrix(ctx, x0 + 60, 128, W1, { cw: 34, ch: 26, size: 14.5, color: (r, c) => (W1[r][c] === '0' ? C.GREY_D : K.w) });
        ['v_{1}', 'v_{2}', 'v_{3}'].forEach((l, i) => tx(ctx, l, x0 + 52, 141 + i * 26, { size: 14, color: K.v, align: 'right' }));
        ['w_{1}', 'w_{2}', 'w_{3}'].forEach((l, i) => tx(ctx, l, x0 + 77 + i * 34, 116, { size: 14, color: K.w }));
        tx(ctx, 'column k: v_{k} in terms of w', x0 + 330, 98, { size: 13.5, font: 'sans', color: K.v });
        F.matrix(ctx, x0 + 280, 128, W2, { cw: 34, ch: 26, size: 14.5, color: (r, c) => (W2[r][c] === '0' ? C.GREY_D : K.v) });
        ['w_{1}', 'w_{2}', 'w_{3}'].forEach((l, i) => tx(ctx, l, x0 + 272, 141 + i * 26, { size: 14, color: K.w, align: 'right' }));
        ['v_{1}', 'v_{2}', 'v_{3}'].forEach((l, i) => tx(ctx, l, x0 + 297 + i * 34, 116, { size: 14, color: K.v }));
        tx(ctx, 'drawn for m = 3; the pattern is the same for any m', cx, 232, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'w_{k} = v_{1} + ... + v_{k} ∈ span(v_{1}, ..., v_{m})', cx, 270, { size: 15, color: K.w });
        tx(ctx, 'so span(w_{1}, ..., w_{m}) ⊆ span(v_{1}, ..., v_{m})', cx, 298, { size: 15, color: K.w });
        seg(ctx, x0 + 40, 322, x0 + 400, 322, C.GREY_D, { width: 1 });
        tx(ctx, 'v_{1} = w_{1},  v_{k} = w_{k} - w_{k-1} ∈ span(w_{1}, ..., w_{m})', cx, 348, { size: 15, color: K.v });
        tx(ctx, 'so span(v_{1}, ..., v_{m}) ⊆ span(w_{1}, ..., w_{m})', cx, 376, { size: 15, color: K.v });
        rowc(ctx, [['both inclusions:  ', K.hi, 'sans'], ['the two spans are equal', K.hi, 'sans']], cx, 418, { size: 16 });
      });
    }, { k: 0, dec: 1, pad: 0, ch: 0, inc: 0, tel: 0 });
    const n = F.note(s, 'So (x, y, −x-y) = x(1, 0, −1) + y(0, 1, −1) already spans U with 2 vectors.');
    s.step('2A.1 Key observation: any (x, y, z) with x + y + z = 0 has z = −x − y', t => {
      t.set(L, { dec: 0 }); t.to(L, { dec: 1 }, { dur: 1.0 });
      F.say(t, n, 'So (x, y, −x-y) = x(1, 0, −1) + y(0, 1, −1) already spans U with 2 vectors.');
    });
    s.step('2A.1 Padding with distinct vectors inside U preserves span(list) = U (by 2.6)', t => {
      t.to(L, { pad: 1, dec: 0.3 }, { dur: 1.0 });
      F.say(t, n, 'Adjoining (1,−1,0) and (2,−1,−1) gives 4 distinct vectors in U whose span is still U.');
    });
    s.step('2A.2 Verdict: true. Each u<sub>k</sub> = v<sub>k</sub> − v<sub>k+1</sub> (and u<sub>4</sub> = v<sub>4</sub>) lies in span(v<sub>1</sub>.v<sub>4</sub>)', t => {
      t.to(L, { k: 1 }, { dur: 0.8 });
      t.then();
      t.to(L, { ch: 1 }, { dur: 1.6 });
      F.say(t, n, 'Reverse telescope: v_{4} = u_{4}, v_{3} = u_{3} + u_{4}, v_{2} = u_{2} + u_{3} + u_{4}, v_{1} = u_{1} + u_{2} + u_{3} + u_{4}.');
    });
    s.step('2A.2 Since every v<sub>j</sub> lies in span(u<sub>1</sub>.u<sub>4</sub>), Result 2.6 gives V = span(v<sub>1</sub>.v<sub>4</sub>) ≤ span(u<sub>1</sub>.u<sub>4</sub>)', t => {
      t.to(L, { inc: 1 }, { dur: 0.8 });
      F.say(t, n, 'Hence span(v_{1}-v_{2}, v_{2}-v_{3}, v_{3}-v_{4}, v_{4}) = V.');
    });
    s.step('2A.3 Two-inclusion telescope: w<sub>k</sub> = v<sub>1</sub> + ⋯ + v<sub>k</sub> ∈ span(v) ⇒ span(w) ≤ span(v)', t => {
      t.to(L, { k: 2 }, { dur: 0.8 });
      t.then();
      t.to(L, { tel: 1 }, { dur: 1.4 });
      F.say(t, n, 'Conversely v_{1} = w_{1} and v_{k} = w_{k} − w_{k−1} (k ≥ 2) in span(w) ⇒ span(v) ≤ span(w).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 2A.4 lists of length 1 and 2
  (function () {
    if (!document.getElementById('s-2a4-length-one-two')) return;
    const s = new Scene('#s-2a4-length-one-two');
    F.title(s, 'Exercise 2A.4: when are lists of length 1 and 2 linearly independent');
    const PL = plane({ x: 44, y: 84, w: 412, h: 250, xr: [-2.6, 3.4], yr: [-1.5, 2.1], ticks: { x: [-2, -1, 1, 2, 3], y: [-1, 1, 2] } });
    const PR = plane({ x: 504, y: 84, w: 412, h: 250, xr: [-3.5, 3.5], yr: [-1.9, 1.9], ticks: { x: [-3, -2, -1, 1, 2, 3], y: [-1, 1] } });
    const L = F.layer(s, (ctx, p) => {
      // ---- left panel: a list of length 1
      fade(ctx, 0.55 + 0.45 * p.A, () => {
        panel(ctx, 30, 56, 440, 410, { title: '(a) the list v of length 1', color: K.v });
        PL.draw(ctx);
        const O = [PL.X(0), PL.Y(0)], A = q => [PL.X(q[0]), PL.Y(q[1])];
        fade(ctx, 1 - p.ka, () => {
          dot(ctx, ...O, K.bad, 7);
          tx(ctx, 'v = 0', PL.X(0) + 12, PL.Y(0) - 14, { size: 15, color: K.bad, align: 'left' });
          F.bow(ctx, PL.X(-1.6), PL.Y(1.2), PL.X(-0.12), PL.Y(0.1), K.s, { bend: -30, width: 2 });
          tx(ctx, 'scalar 1 ≠ 0', PL.X(-1.6), PL.Y(1.2) - 14, { size: 14, color: K.s });
          tx(ctx, '1 · v = 1 · 0 = 0 (1.31)', 250, 372, { size: 15, color: C.GREY_A });
          tx(ctx, 'a nontrivial combination equal to 0:', 250, 404, { size: 14, font: 'sans', color: C.GREY_B });
          tx(ctx, 'the list 0 is linearly dependent', 250, 428, { size: 14.5, font: 'sans', color: K.bad });
        });
        fade(ctx, p.ka, () => {
          ctx.save(); ctx.beginPath(); ctx.rect(PL.x, PL.y, PL.w, PL.h); ctx.clip();
          seg(ctx, PL.X(-4), PL.Y(-2), PL.X(6), PL.Y(3), K.U, { dash: [6, 5], width: 1.6 }); ctx.restore();
          tx(ctx, 'all multiples av', PL.X(-2.4), PL.Y(1.7), { size: 13.5, font: 'sans', color: K.U, align: 'left' });
          vec(ctx, ...O, ...A([2, 1]), K.v); tx(ctx, 'v ≠ 0', PL.X(2) + 4, PL.Y(1) + 20, { size: 15, color: K.v, align: 'left' });
          [-1, -0.5, 0.5, 1.5].forEach(a => { dot(ctx, ...A([2 * a, a]), K.s, 4.5); tx(ctx, String(a), PL.X(2 * a) + (a < 0 ? 10 : -6), PL.Y(a) + (a < 0 ? 14 : -14), { size: 13, color: K.s, font: 'sans' }); });
          dot(ctx, ...O, K.hi, 6.5); tx(ctx, 'a = 0', PL.X(0) - 4, PL.Y(0) - 14, { size: 14, color: K.hi, align: 'right' });
          tx(ctx, 'a · v = 0  ⇒  a = 0 or v = 0 (1B.2)', 250, 372, { size: 15, color: C.GREY_A });
          tx(ctx, 'v ≠ 0 leaves only a = 0:', 250, 404, { size: 14, font: 'sans', color: C.GREY_B });
          tx(ctx, 'the list v is linearly independent', 250, 428, { size: 14.5, font: 'sans', color: K.s });
        });
      });
      // ---- right panel: a list of length 2
      fade(ctx, 0.55 + 0.45 * p.B, () => {
        panel(ctx, 490, 56, 440, 410, { title: '(b) the list v_{1}, v_{2} of length 2', color: K.v });
        PR.draw(ctx);
        const O = [PR.X(0), PR.Y(0)], A = q => [PR.X(q[0]), PR.Y(q[1])];
        const v2 = [1, 0.5], v1 = [-1.5, -0.75];
        // offset a vector perpendicular to the common line so tip-to-tail loops stay visible
        const nrm = [-0.5 / Math.hypot(1, 0.5), 1 / Math.hypot(1, 0.5)];
        const sh = (q, d) => [q[0] + nrm[0] * d / PR.k, q[1] + nrm[1] * d / PR.k];
        fade(ctx, Math.max(wt(p.kb, 0), wt(p.kb, 1)), () => {
          ctx.save(); ctx.beginPath(); ctx.rect(PR.x, PR.y, PR.w, PR.h); ctx.clip();
          seg(ctx, PR.X(-8), PR.Y(-4), PR.X(8), PR.Y(4), K.U, { dash: [6, 5], width: 1.6 }); ctx.restore();
          vec(ctx, ...O, ...A(v2), K.v); tx(ctx, 'v_{2}', PR.X(1) + 4, PR.Y(0.5) - 16, { size: 15, color: K.v });
          vec(ctx, ...O, ...A(v1), K.v); tx(ctx, 'v_{1}', PR.X(-1.5) - 10, PR.Y(-0.75) + 5, { size: 15, color: K.v, align: 'right' });
        });
        fade(ctx, wt(p.kb, 0), () => {
          // 1 v_1 + 1.5 v_2 = 0, tip to tail
          vec(ctx, ...A(sh([0, 0], -20)), ...A(sh(v1, -20)), K.s, { width: 2.2, u: clamp(p.lp * 2) });
          vec(ctx, ...A(sh(v1, 20)), ...A(sh([0, 0], 20)), K.hi, { width: 2.2, u: clamp(p.lp * 2 - 1) });
          fade(ctx, p.lp * 2, () => tx(ctx, '1 · v_{1}', ...A(sh([-1.05, -0.525], -38)), { size: 14, color: K.s }));
          fade(ctx, p.lp * 2 - 1, () => tx(ctx, '1.5 · v_{2}', ...A(sh([-1.05, -0.525], 38)), { size: 14, color: K.hi }));
          tx(ctx, 'v_{1} = c v_{2} with c = -1.5', 710, 362, { size: 15, color: C.GREY_A });
          rowc(ctx, [['1', K.s], [' · v_{1} + ', C.GREY_A], ['1.5', K.s], [' · v_{2} = 0', C.GREY_A]], 710, 392, { size: 15 });
          tx(ctx, 'in general 1 · v_{1} + (-c) · v_{2} = 0 with 1 ≠ 0', 710, 424, { size: 14, color: C.GREY_B });
          tx(ctx, 'one vector scales the other  ⇒  dependent', 710, 448, { size: 14, font: 'sans', color: K.bad });
        });
        fade(ctx, wt(p.kb, 1), () => {
          // 2 v_1 + 3 v_2 = 0
          vec(ctx, ...A(sh([0, 0], -20)), ...A(sh([-3, -1.5], -20)), K.s, { width: 2.2, u: clamp(p.lp2 * 2) });
          vec(ctx, ...A(sh([-3, -1.5], 20)), ...A(sh([0, 0], 20)), K.hi, { width: 2.2, u: clamp(p.lp2 * 2 - 1) });
          fade(ctx, p.lp2 * 2, () => tx(ctx, '2v_{1}', ...A(sh([-2, -1], -40)), { size: 14, color: K.s }));
          fade(ctx, p.lp2 * 2 - 1, () => tx(ctx, '3v_{2}', ...A(sh([-2, -1], 40)), { size: 14, color: K.hi }));
          tx(ctx, 'a_{1}v_{1} + a_{2}v_{2} = 0 with a_{1} ≠ 0:', 710, 362, { size: 15, color: C.GREY_A });
          tx(ctx, 'v_{1} = (-a_{2}/a_{1}) v_{2}', 710, 392, { size: 15.5, color: K.hi });
          tx(ctx, 'drawn: 2v_{1} + 3v_{2} = 0 gives v_{1} = -1.5 v_{2}', 710, 424, { size: 14, color: C.GREY_B });
          tx(ctx, 'dependent  ⇒  one vector scales the other', 710, 448, { size: 14, font: 'sans', color: K.s });
        });
        fade(ctx, wt(p.kb, 2), () => {
          // the trap: the list (0, v_2)
          vec(ctx, ...O, ...A([2, 1.2]), K.v); tx(ctx, 'v_{2} ≠ 0', PR.X(2) + 8, PR.Y(1.2) - 8, { size: 15, color: K.v, align: 'left' });
          dot(ctx, ...O, K.bad, 7); tx(ctx, 'v_{1} = 0', PR.X(0) + 8, PR.Y(0) + 32, { size: 15, color: K.bad, align: 'left' });
          tx(ctx, 'multiples of v_{1}: only {0}', PR.X(-3.3), PR.Y(1.55), { size: 13.5, font: 'sans', color: K.bad, align: 'left' });
          tx(ctx, 'but v_{1} = 0 · v_{2}', PR.X(-3.3), PR.Y(1.2), { size: 14, color: K.hi, align: 'left' });
          tx(ctx, 'case 2: a_{1} = 0, a_{2} ≠ 0, so a_{2}v_{2} = 0', 710, 362, { size: 15, color: C.GREY_A });
          tx(ctx, 'v_{2} = 0 = 0 · v_{1}', 710, 392, { size: 15.5, color: K.hi });
          tx(ctx, 'the list (0, v_{2}) is dependent, yet v_{2} is no', 710, 424, { size: 14, font: 'sans', color: C.GREY_B });
          tx(ctx, 'multiple of v_{1}: check both directions', 710, 448, { size: 14, font: 'sans', color: K.bad });
        });
      });
    }, { A: 1, B: 0, ka: 0, kb: 0, lp: 1, lp2: 0 });
    const n = F.note(s, 'So the length-1 list 0 is linearly dependent.');
    s.step('2A.4(a) Contrapositive 1: if v = 0, then 1 · v = 1 · 0 = 0 (1.31) with scalar 1 ≠ 0', t => {
      F.say(t, n, 'So the length-1 list 0 is linearly dependent.');
    });
    s.step('2A.4(a) Direction 2: suppose v ≠ 0 and a · v = 0; by Exercise 1B.2, a = 0 or v = 0', t => {
      t.to(L, { ka: 1 }, { dur: 0.9 });
      F.say(t, n, 'Since v ≠ 0, we must have a = 0 → the length-1 list v is linearly independent.');
    });
    s.step('2A.4(b) Contrapositive equivalence: prove v<sub>1</sub>, v<sub>2</sub> dependent ⇔ one scales the other', t => {
      t.set(L, { lp: 0 });
      t.to(L, { A: 0, B: 1 }, { dur: 0.7 });
      t.then();
      t.to(L, { lp: 1 }, { dur: 1.2 });
      F.say(t, n, 'If v_{1} = c v_{2}, then 1·v_{1} + (−c)·v_{2} = 0 (coeff 1 ≠ 0); similarly if v_{2} = c v_{1}.');
    });
    s.step('2A.4(b) Converse: suppose a<sub>1</sub> v<sub>1</sub> + a<sub>2</sub> v<sub>2</sub> = 0 with (a<sub>1</sub>, a<sub>2</sub>) ≠ (0, 0)', t => {
      t.to(L, { kb: 1 }, { dur: 0.7 });
      t.then();
      t.to(L, { lp2: 1 }, { dur: 1.2 });
      F.say(t, n, 'Case 1 (a_{1} ≠ 0): multiply by 1/a_{1} → v_{1} = (−a_{2} / a_{1}) v_{2}.');
    });
    s.step('2A.4(b) Case 2 (a<sub>1</sub> = 0, so a<sub>2</sub> ≠ 0): 0·v<sub>1</sub> + a<sub>2</sub> v<sub>2</sub> = 0 → v<sub>2</sub> = 0 = 0 · v<sub>1</sub>', t => {
      t.to(L, { kb: 2 }, { dur: 0.8 });
      F.say(t, n, "Watch trap: 'v_{2} is a multiple of v_{1}' alone misses (0, v_{2}) with v_{2} ≠ 0, where v_{1} = 0 · v_{2}.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 2A.5-2A.6 thresholds
  (function () {
    if (!document.getElementById('s-2a5-2a6-threshold-solvers')) return;
    const s = new Scene('#s-2a5-2a6-threshold-solvers');
    F.title(s, 'Exercises 2A.5-2A.6: the third vector joins the span exactly at t = 2 and at c = 8');
    // exercise data: a, b span a plane; the third vector (p, q, h) runs on a vertical line
    // The span of a, b is the graph of x_3 = f(x_1, x_2) over the floor; the projection squeezes x_3 by half
    // (a linear map, so "the point lies on the plane" is drawn faithfully). It is fitted to the left panel.
    function fit3(E) {
      const [x1a, x1b] = E.fx, [x2a, x2b] = E.fy, f = (u, v) => -(E.n[0] * u + E.n[1] * v) / E.n[2];
      E.f = f;
      const raw = (x, y, z) => [x + 0.5 * y, -0.3 * y - 0.5 * z];
      const pts = [[x1a, x2a, f(x1a, x2a)], [x1b, x2a, f(x1b, x2a)], [x1b, x2b, f(x1b, x2b)], [x1a, x2b, f(x1a, x2b)],
        [x1a, x2a, 0], [x1b, x2b, 0], [E.tg[0], E.tg[1], E.hr[0]], [E.tg[0], E.tg[1], E.hr[1] + 1.6], [0, 0, E.zx]].map(q => raw(...q));
      const xs = pts.map(q => q[0]), ys = pts.map(q => q[1]);
      const mx = Math.min(...xs), Mx = Math.max(...xs), my = Math.min(...ys), My = Math.max(...ys);
      const bx = 52, by = 84, bw = 396, bh = 304, k = Math.min(bw / (Mx - mx), bh / (My - my));
      const ox = bx + (bw - k * (Mx - mx)) / 2 - k * mx, oy = by + (bh - k * (My - my)) / 2 - k * my;
      E.R = (x, y, z) => { const [u, v] = raw(x, y, z); return [ox + k * u, oy + k * v]; };
    }
    const EX = [
      { a: [3, 1, 4], b: [2, -3, 5], al: 3, be: -2, tg: [5, 9, 2], h: 't', hr: [-5, 9], n: [17, -7, -11], fx: [-1, 6], fy: [-3.8, 10], zx: 6, lab: [1, 7],
        Q: plane({ x: 506, y: 92, w: 408, h: 214, xr: [-5, 10], yr: [-4, 10], grid: false, ticks: { x: [-4, 5, 9], y: [-3, 3, 6, 9] } }) },
      { a: [2, 3, 1], b: [1, -1, 2], al: 2, be: 3, tg: [7, 3, 8], h: 'c', hr: [0, 13], n: [7, -3, -5], fx: [-1, 8], fy: [-2, 4.5], zx: 5, lab: [3.5, 4],
        Q: plane({ x: 506, y: 92, w: 408, h: 214, xr: [-2, 8], yr: [-4, 7], grid: false, ticks: { x: [1, 2, 4, 7], y: [-3, 3, 6] } }) }];
    EX.forEach(fit3);
    const sc = (k, v) => v.map(c => k * c);
    function draw3(ctx, E, sol, nec) {
      const R = E.R, O = R(0, 0, 0), f = E.f, [x1a, x1b] = E.fx, [x2a, x2b] = E.fy;
      // floor x_3 = 0 and the axes
      poly(ctx, [R(x1a, x2a, 0), R(x1b, x2a, 0), R(x1b, x2b, 0), R(x1a, x2b, 0)], C.GREY_C, { fillAlpha: 0.04, width: 1, dash: [3, 5] });
      seg(ctx, ...R(x1a, 0, 0), ...R(x1b, 0, 0), C.GREY_C, { width: 1.2 }); tx(ctx, 'x_{1}', R(x1b, 0, 0)[0] + 14, R(x1b, 0, 0)[1] + 4, { size: 14, color: C.GREY_B });
      seg(ctx, ...R(0, x2a, 0), ...R(0, x2b, 0), C.GREY_C, { width: 1.2 }); tx(ctx, 'x_{2}', R(0, x2b, 0)[0] + 4, R(0, x2b, 0)[1] - 10, { size: 14, color: C.GREY_B });
      seg(ctx, ...O, ...R(0, 0, E.zx), C.GREY_C, { width: 1.2 }); tx(ctx, 'x_{3}', R(0, 0, E.zx)[0] - 6, R(0, 0, E.zx)[1] - 6, { size: 14, color: C.GREY_B, align: 'right' });
      // span(a, b) over the floor rectangle
      poly(ctx, [R(x1a, x2a, f(x1a, x2a)), R(x1b, x2a, f(x1b, x2a)), R(x1b, x2b, f(x1b, x2b)), R(x1a, x2b, f(x1a, x2b))], K.U, { fillAlpha: 0.16, width: 1.6 });
      tx(ctx, 'span(v_{1}, v_{2})', ...R(E.lab[0], E.lab[1], f(E.lab[0], E.lab[1])), { size: 14, color: K.U });
      vec(ctx, ...O, ...R(...E.a), K.v, { width: 2.6 }); vec(ctx, ...O, ...R(...E.b), K.v, { width: 2.6 });
      tx(ctx, `(${E.a.join(', ')})`, R(...E.a)[0] + 6, R(...E.a)[1] + 14, { size: 13.5, color: K.v, align: 'left' });
      tx(ctx, `(${E.b.join(', ')})`, O[0] - 8, R(...E.b)[1] + 4, { size: 13.5, color: K.v, align: 'right' });
      // the vertical line of candidates (p, q, h)
      const [px, py] = E.tg;
      dot(ctx, ...R(px, py, 0), C.GREY_B, 3.5);
      seg(ctx, ...R(px, py, E.hr[0]), ...R(px, py, E.hr[1]), K.bad, { dash: [7, 5], width: 2 });
      tx(ctx, `(${px}, ${py}, ${E.h})`, R(px, py, E.hr[1])[0], R(px, py, E.hr[1])[1] - 12, { size: 14.5, color: K.bad });
      fade(ctx, sol, () => {
        vec(ctx, ...O, ...R(...E.tg), K.hi, { width: 2.6, u: sol });
        dot(ctx, ...R(...E.tg), K.hi, 6);
        tx(ctx, `${E.h} = ${E.tg[2]}`, R(...E.tg)[0] + 18, R(...E.tg)[1] + 4, { size: 15, color: K.hi, align: 'left' });
        if (nec > 0.01) { ctx.save(); ctx.globalAlpha *= nec; ctx.strokeStyle = K.hi; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(...R(...E.tg), 13, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); }
      });
      dot(ctx, ...O, C.WHITE, 3.5);
    }
    function draw2(ctx, E, sol, labs) {
      const Q = E.Q, O = [Q.X(0), Q.Y(0)], A = q => [Q.X(q[0]), Q.Y(q[1])];
      Q.draw(ctx);
      const a = E.a.slice(0, 2), b = E.b.slice(0, 2), A1 = sc(E.al, a), B1 = sc(E.be, b), tg = E.tg.slice(0, 2);
      ctx.save(); ctx.beginPath(); ctx.rect(Q.x, Q.y, Q.w, Q.h); ctx.clip();
      seg(ctx, Q.X(-20 * a[0]), Q.Y(-20 * a[1]), Q.X(20 * a[0]), Q.Y(20 * a[1]), K.v, { width: 1, dash: [2, 5] });
      seg(ctx, Q.X(-20 * b[0]), Q.Y(-20 * b[1]), Q.X(20 * b[0]), Q.Y(20 * b[1]), K.v, { width: 1, dash: [2, 5] });
      ctx.restore();
      fade(ctx, sol, () => {
        vec(ctx, ...O, ...A(A1), K.s, { width: 2, dash: [5, 4] }); vec(ctx, ...O, ...A(B1), K.s, { width: 2, dash: [5, 4] });
        seg(ctx, ...A(A1), ...A(tg), K.s, { dash: [3, 4], width: 1.4 }); seg(ctx, ...A(B1), ...A(tg), K.s, { dash: [3, 4], width: 1.4 });
        vec(ctx, ...O, ...A(tg), K.hi, { width: 2.6, u: sol });
        labs.forEach(([str, q, dx, dy, al, col]) => tx(ctx, str, Q.X(q[0]) + dx, Q.Y(q[1]) + dy, { size: 14, color: col || K.s, align: al || 'center' }));
      });
      vec(ctx, ...O, ...A(a), K.v, { width: 2.6 }); vec(ctx, ...O, ...A(b), K.v, { width: 2.6 });
    }
    const T = [
      { rows: [['a ×', ['3', '1', '4']], ['b ×', ['2', '-3', '5']], ['=', ['5', '9', 't']]], hi: -1 },
      { rows: [['3 ×', ['3', '1', '4']], ['-2 ×', ['2', '-3', '5']], ['=', ['5', '9', '2']]], hi: 2 },
      { rows: [['2 ×', ['2', '3', '1']], ['3 ×', ['1', '-1', '2']], ['=', ['7', '3', '8']]], hi: 3 },
      { rows: [['a_{1} ×', ['2', '3', '1']], ['a_{2} ×', ['1', '-1', '2']], ['=', ['0', '0', '0']]], hi: -1 },
      { rows: [['x = 2 ×', ['2', '3', '1']], ['y = 3 ×', ['1', '-1', '2']], ['=', ['7', '3', '8']]], hi: 2 }];
    const TXT = [
      ['v_{1}, v_{2} are not proportional (3/2 ≠ 1/(-3)), so they span', 'a plane; the list is dependent iff (5, 9, t) is on it'],
      ['3a + 2b = 5, a - 3b = 9  ⇒  11a = 33, a = 3, b = -2', 't = 3(4) + (-2)(5) = 2: the line meets the plane there'],
      ['2(2, 3, 1) + 3(1, -1, 2) + (-1)(7, 3, 8) = (0, 0, 0)', 'coefficients (2, 3, -1) are not all 0: dependent'],
      ['a_{3} = 0 would force 2a_{1} + a_{2} = 0 and 3a_{1} - a_{2} = 0,', 'so 5a_{1} = 0 and a_{1} = a_{2} = 0: hence a_{3} ≠ 0'],
      ['(7, 3, c) = x(2, 3, 1) + y(1, -1, 2): 2x + y = 7, 3x - y = 3', 'x = 2, y = 3, so c = 2(1) + 3(2) = 8 is the only crossing']];
    const L = F.layer(s, (ctx, p) => {
      const e5 = 1 - p.ex, e6 = p.ex;
      // ---- left: the plane span(a, b) in R^3 and the vertical line of candidates
      panel(ctx, 30, 56, 440, 410, { title: e6 < 0.5 ? '2A.5: (5, 9, t) against span((3, 1, 4), (2, -3, 5))' : '2A.6: (7, 3, c) against span((2, 3, 1), (1, -1, 2))', color: K.U });
      fade(ctx, e5, () => draw3(ctx, EX[0], p.s5, 0));
      fade(ctx, e6, () => draw3(ctx, EX[1], p.s6, p.nec));
      for (let i = 0; i < 5; i++) fade(ctx, wt(p.st, i), () => {
        tx(ctx, TXT[i][0], 250, 418, { size: 14, color: C.GREY_A });
        tx(ctx, TXT[i][1], 250, 442, { size: 14, color: i === 3 ? C.GREY_A : K.hi });
      });
      // ---- right: slots 1 and 2 in the plane, slot 3 as arithmetic
      panel(ctx, 490, 56, 440, 410, { title: 'Slots 1 and 2 decide the coefficients', color: K.v });
      fade(ctx, e5, () => draw2(ctx, EX[0], p.s5, [['3v_{1}', [9, 3], 6, 14, 'left'], ['-2v_{2}', [-4, 6], -6, -8, 'right'], ['(5, 9)', [5, 9], 8, 4, 'left', K.hi]]));
      fade(ctx, e6, () => draw2(ctx, EX[1], p.s6, [['2(2, 3)', [4, 6], -6, -6, 'right'], ['3(1, -1)', [3, -3], 8, 6, 'left'], ['(7, 3)', [7, 3], 8, -6, 'left', K.hi]]));
      fade(ctx, e5, () => { tx(ctx, '(3, 1)', EX[0].Q.X(3) + 6, EX[0].Q.Y(1) + 12, { size: 13.5, color: K.v, align: 'left' }); tx(ctx, '(2, -3)', EX[0].Q.X(2) + 8, EX[0].Q.Y(-3) + 4, { size: 13.5, color: K.v, align: 'left' }); });
      fade(ctx, e6, () => { tx(ctx, '(2, 3)', EX[1].Q.X(2) - 8, EX[1].Q.Y(3) - 6, { size: 13.5, color: K.v, align: 'right' }); tx(ctx, '(1, -1)', EX[1].Q.X(1) + 8, EX[1].Q.Y(-1) + 12, { size: 13.5, color: K.v, align: 'left' }); });
      for (let i = 0; i < 5; i++) fade(ctx, wt(p.st, i), () => {
        T[i].rows.forEach(([lab, vals], r) => {
          const y = 318 + r * 40;
          tx(ctx, lab, 616, y + 15, { size: 15, color: r === 2 ? K.hi : K.s, align: 'right' });
          slots(ctx, 628, y, vals, { cw: 44, ch: 30, gap: 5, size: 15,
            color: c => (r === 2 && (T[i].hi === c || T[i].hi === 3) ? K.hi : (c === 2 ? C.GREY_C : K.v)),
            textColor: c => (r === 2 ? K.hi : C.WHITE) });
        });
        tx(ctx, 'slot 1', 650, 448, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, 'slot 2', 699, 448, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, 'slot 3', 748, 448, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, ['unknowns', 'slot 3 forces t', 'a witness', 'a_{3} = 0 case', 'slot 3 forces c'][i], 860, 360, { size: 13.5, font: i === 3 ? 'math' : 'sans', color: C.GREY_B });
      });
    }, { ex: 0, st: 0, s5: 0, s6: 0, nec: 0 });
    const n = F.note(s, 'By LDL (2.19), the 3-vector list is dependent iff (5, 9, t) lies in span((3,1,4), (2,−3,5)).');
    s.step('2A.5 Notice (3,1,4) and (2,−3,5) are linearly independent (3/2 ≠ 1/−3)', t => {
      F.say(t, n, 'By LDL (2.19), the 3-vector list is dependent iff (5, 9, t) lies in span((3,1,4), (2,−3,5)).');
    });
    s.step('2A.5 Solve slots 1 & 2: 3a + 2b = 5 and a − 3b = 9 ⇒ 11a = 33 ⇒ a = 3, b = −2', t => {
      t.to(L, { st: 1 }, { dur: 0.6 });
      t.to(L, { s5: 1 }, { dur: 1.4 });
      F.say(t, n, 'Slot 3 forces t = 3(4) + (−2)(5) = 12 − 10 = 2; witness 3v_{1} − 2v_{2} − v_{3} = 0.');
    });
    s.step('2A.6 Sufficiency (c = 8 ⇒ dependent): 2(2,3,1) + 3(1,−1,2) + (−1)(7,3,8) = (0,0,0)', t => {
      t.set(L, { s6: 0 });
      t.to(L, { ex: 1, st: 2 }, { dur: 0.9 });
      t.then();
      t.to(L, { s6: 1 }, { dur: 1.2 });
      F.say(t, n, 'Coefficients (2, 3, −1) are not all zero → linearly dependent.');
    });
    s.step('2A.6 Necessity (dependent ⇒ c = 8): suppose a<sub>1</sub>(2,3,1) + a<sub>2</sub>(1,−1,2) + a<sub>3</sub>(7,3,c) = (0,0,0)', t => {
      t.to(L, { st: 3, s6: 0.15 }, { dur: 0.8 });
      F.say(t, n, 'If a_{3} = 0, slots 1 & 2 give 2a_{1} + a_{2} = 0, 3a_{1} − a_{2} = 0 ⇒ a_{1} = a_{2} = 0, so a_{3} ≠ 0.');
    });
    s.step('2A.6 Divide by nonzero a<sub>3</sub> (set x = −a<sub>1</sub>/a<sub>3</sub>, y = −a<sub>2</sub>/a<sub>3</sub>): 2x + y = 7, 3x − y = 3 ⇒ x = 2, y = 3', t => {
      t.to(L, { st: 4 }, { dur: 0.6 });
      t.to(L, { s6: 1, nec: 1 }, { dur: 1.2 });
      F.say(t, n, 'Slot 3 forces c = 2(1) + 3(2) = 8 uniquely → dependent iff c = 8.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 2A.7 over R versus over C
  (function () {
    if (!document.getElementById('s-2a7-field-r-vs-c')) return;
    const s = new Scene('#s-2a7-field-r-vs-c');
    F.title(s, 'Exercise 2A.7: the list 1 + i, 1 - i in C, with real scalars and with complex scalars');
    const P = plane({ x: 30, y: 56, w: 440, h: 410, xr: [-2.4, 2.9], yr: [-2.1, 2.6], xlab: 'Re', ylab: 'Im', ticks: { x: [-2, -1, 1, 2], y: [-2, -1, 1, 2] } });
    const L = F.layer(s, (ctx, p) => {
      const O = [P.X(0), P.Y(0)], A = q => [P.X(q[0]), P.Y(q[1])];
      // over C: every complex multiple of 1 + i, i.e. the whole plane
      fade(ctx, p.cc, () => { ctx.save(); ctx.globalAlpha *= 0.09; ctx.fillStyle = K.pk; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore(); });
      P.draw(ctx);
      fade(ctx, p.cc, () => tx(ctx, 'C(1 + i) = all of C', P.X(-2.3), P.Y(2.35), { size: 14.5, color: K.pk, align: 'left' }));
      // the two real lines R(1 + i) and R(1 - i)
      fade(ctx, 1 - 0.6 * p.cc, () => {
        ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
        seg(ctx, P.X(-3), P.Y(-3), P.X(3), P.Y(3), K.v, { width: 1.5, dash: [6, 5] });
        seg(ctx, P.X(-3), P.Y(3), P.X(3), P.Y(-3), K.w, { width: 1.5, dash: [6, 5] });
        ctx.restore();
        tx(ctx, 'R(1 + i)', P.X(2.2) + 2, P.Y(2.2) + 18, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'R(1 - i)', P.X(2.0) + 6, P.Y(-2.0) - 6, { size: 14, color: K.w, align: 'left' });
      });
      // a real combination 1.5(1 + i) + 0.5(1 - i) = 2 + i
      fade(ctx, p.ex, () => {
        vec(ctx, ...O, ...A([1.5, 1.5]), K.s, { width: 2, dash: [5, 4] });
        vec(ctx, ...A([1.5, 1.5]), ...A([2, 1]), K.s, { width: 2, dash: [5, 4] });
        vec(ctx, ...O, ...A([2, 1]), C.WHITE, { width: 2.4 });
        dot(ctx, ...A([2, 1]), C.WHITE, 4);
        tx(ctx, '2 + i', P.X(2) + 10, P.Y(1) + 4, { size: 15, color: C.WHITE, align: 'left' });
        tx(ctx, '1.5(1 + i)', P.X(1.5) - 12, P.Y(1.5) - 8, { size: 14, color: K.s, align: 'right' });
        tx(ctx, '+ 0.5(1 - i)', P.X(1.75) + 10, P.Y(1.25) - 12, { size: 14, color: K.s, align: 'left' });
      });
      fade(ctx, p.re, () => {
        seg(ctx, ...A([2, 1]), P.X(2), P.Y(0), K.hi, { dash: [3, 4], width: 1.6 });
        seg(ctx, ...A([2, 1]), P.X(0), P.Y(1), K.hi, { dash: [3, 4], width: 1.6 });
        tx(ctx, 'a + b', P.X(2) + 4, P.Y(0) + 18, { size: 14, color: K.hi, align: 'left' });
        tx(ctx, 'a - b', P.X(0) - 8, P.Y(1) - 2, { size: 14, color: K.hi, align: 'right' });
      });
      // the list itself
      vec(ctx, ...O, ...A([1, 1]), K.v, { width: 3 }); tx(ctx, '1 + i', P.X(1) + 10, P.Y(1) + 6, { size: 15, color: K.v, align: 'left' });
      vec(ctx, ...O, ...A([1, -1]), K.w, { width: 3 }); tx(ctx, '1 - i', P.X(1) + 10, P.Y(-1) + 6, { size: 15, color: K.w, align: 'left' });
      // multiplying by i turns 1 + i a quarter turn to -1 + i, then adding 1 - i returns to 0
      fade(ctx, p.rot, () => {
        const r = Math.SQRT2 * P.k, a0 = Math.PI / 4, a1 = a0 + p.rot * Math.PI / 2;
        ctx.save(); ctx.strokeStyle = K.pk; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.arc(...O, r, -a0, -a1, true); ctx.stroke(); ctx.restore();
        vec(ctx, ...O, O[0] + r * Math.cos(a1), O[1] - r * Math.sin(a1), K.pk, { width: 2.8 });
        fade(ctx, (p.rot - 0.8) * 5, () => tx(ctx, 'i(1 + i) = -1 + i', P.X(-1) - 8, P.Y(1) - 12, { size: 15, color: K.pk, align: 'right' }));
      });
      fade(ctx, p.loop, () => {
        vec(ctx, ...A([-1, 1]), P.X(-0.04), P.Y(0.04), K.w, { width: 2.6, dash: [6, 4], u: p.loop });
        tx(ctx, '+ 1(1 - i)', P.X(-0.5) - 12, P.Y(0.5) - 4, { size: 14, color: K.w, align: 'right' });
        dot(ctx, ...O, K.hi, 6);
        tx(ctx, '= 0', P.X(0) - 10, P.Y(0) + 18, { size: 15, color: K.hi, align: 'right' });
      });
      // the ratio (1 - i)/(1 + i) = -i is off the real line
      fade(ctx, p.rat, () => {
        seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), K.s, { width: 4 });
        tx(ctx, 'R', P.X(-2.2), P.Y(0) - 12, { size: 15, color: K.s });
        dot(ctx, P.X(0), P.Y(-1), K.bad, 6.5);
        tx(ctx, '-i ∉ R', P.X(0) - 10, P.Y(-1) + 4, { size: 15, color: K.bad, align: 'right' });
        const r = Math.SQRT2 * P.k * 0.55;
        ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(...O, r, -Math.PI / 4, Math.PI / 4, false); ctx.stroke(); ctx.restore();
        tx(ctx, '× (-i): a quarter turn', P.X(0.9), P.Y(0) - 16, { size: 13.5, color: K.bad, align: 'left', font: 'sans' });
      });
      // ---- right panel: the algebra
      const x0 = 490, cx = 710;
      panel(ctx, x0, 56, 440, 410, { title: p.st < 1.5 ? 'F = R: scalars a, b are real' : 'F = C: scalars a, b are complex', color: p.st < 1.5 ? K.s : K.pk });
      const page = (i, lines) => fade(ctx, wt(p.st, i), () => lines.forEach(([str, col, sz, font], j) => {
        if (Array.isArray(str)) rowc(ctx, str, cx, 106 + j * 40, { size: sz || 15.5 });
        else tx(ctx, str, cx, 106 + j * 40, { size: sz || 15.5, color: col || C.GREY_A, font: font || 'math' });
      }));
      page(0, [
        [[['a', K.s], ['(1 + i) + ', K.v], ['b', K.s], ['(1 - i)', K.w]]],
        ['= (a + b) + (a - b)i', C.GREY_A],
        ['a + b and a - b are real numbers:', C.GREY_B, 14, 'sans'],
        ['they are the real and imaginary parts', C.GREY_B, 14, 'sans'],
        ['drawn: a = 1.5, b = 0.5 gives 2 + i', C.WHITE, 14.5],
        ['each vector alone spans only a line in C', C.GREY_B, 14, 'sans'],
        ['real combinations of the two fill the plane', C.GREY_B, 14, 'sans']]);
      page(1, [
        ['(a + b) + (a - b)i = 0 + 0i', C.GREY_A],
        ['Re:  a + b = 0', K.hi],
        ['Im:  a - b = 0', K.hi],
        ['add:  2a = 0, so a = 0 and then b = 0', C.GREY_A, 15],
        ['only the trivial combination gives 0', C.GREY_B, 14, 'sans'],
        ['independent over R', K.s, 16, 'sans'],
        ['(dim_{R} C = 2)', C.GREY_B, 14.5]]);
      page(2, [
        ['now a + b may itself be complex,', C.GREY_B, 14, 'sans'],
        ['so we may not read off Re = 0, Im = 0', C.GREY_B, 14, 'sans'],
        ['complex multiples of 1 + i rotate and scale it:', C.GREY_A, 14, 'sans'],
        ['C · (1 + i) = C', K.pk, 16],
        ['any u, w in C:  w · u + (-u) · w = 0', C.GREY_A, 15],
        ['C over C has dimension 1', C.GREY_B, 14, 'sans']]);
      page(3, [
        ['i(1 + i) = i + i^{2} = i - 1', K.pk],
        [[['i', K.s], ['(1 + i)', K.v], [' + ', C.GREY_A], ['1', K.s], ['(1 - i)', K.w]]],
        ['= (i - 1) + (1 - i) = 0', K.hi],
        ['scalars (a, b) = (i, 1) ≠ (0, 0)', C.GREY_A],
        ['dependent over C', K.pk, 16, 'sans'],
        ['(dim_{C} C = 1)', C.GREY_B, 14.5]]);
      page(4, [
        ['(1 - i)/(1 + i) = (1 - i)^{2} / ((1 + i)(1 - i))', C.GREY_A, 15],
        ['= (1 - 2i + i^{2}) / 2 = -2i / 2 = -i', C.GREY_A, 15],
        ['so 1 - i = (-i)(1 + i)', K.pk, 16],
        ['-i is in C but not in R:', C.GREY_B, 14, 'sans'],
        ['1 - i is a C-multiple of 1 + i,', K.pk, 14.5, 'sans'],
        ['not an R-multiple', K.s, 14.5, 'sans'],
        ['enlarging the field adds relations', C.GREY_B, 14, 'sans']]);
    }, { st: 0, ex: 1, re: 0, cc: 0, rot: 0, loop: 0, rat: 0 });
    const n = F.note(s, 'Group real & imaginary parts: a(1 + i) + b(1 − i) = (a + b) + (a − b)i = 0 with a, b ∈ R.');
    s.step('2A.7(a) Over F = R, scalars a, b are restricted to real numbers', t => {
      F.say(t, n, 'Group real & imaginary parts: a(1 + i) + b(1 − i) = (a + b) + (a − b)i = 0 with a, b ∈ R.');
    });
    s.step('2A.7(a) Because a + b ∈ R and a − b ∈ R, Definition 1.1 equates Re = 0 and Im = 0', t => {
      t.to(L, { st: 1, re: 1 }, { dur: 0.8 });
      F.say(t, n, 'a + b = 0 and a − b = 0 ⇒ 2a = 0 ⇒ a = 0 and b = 0 → linearly independent over R.');
    });
    s.step('2A.7(b) Over F = C, scalars a, b may be complex numbers (so Re(a+b) Trick is illegal)', t => {
      t.to(L, { st: 2, re: 0, ex: 0, cc: 1 }, { dur: 0.9 });
      F.say(t, n, 'In fact any two vectors u, w in the 1D space C^{1} over C are dependent: if w ≠ 0, take a = w, b = −u.');
    });
    s.step('2A.7(b) Explicit check: i(1 + i) + 1(1 − i) = (i + i<sup>2</sup>) + (1 − i) = (i − 1) + (1 − i) = 0', t => {
      t.to(L, { st: 3, cc: 0.4 }, { dur: 0.6 });
      t.to(L, { rot: 1 }, { dur: 1.1 });
      t.then();
      t.to(L, { loop: 1 }, { dur: 0.9 });
      F.say(t, n, 'With (a, b) = (i, 1) ≠ (0, 0) in C^{2} → linearly dependent over C.');
    });
    s.step('Equivalent ratio check: (1 − i)/(1 + i) = (1 − i)<sup>2</sup> / 2 = −2i / 2 = −i in C ∖ R', t => {
      t.to(L, { st: 4, rot: 0, loop: 0, cc: 0, rat: 1 }, { dur: 0.9 });
      F.say(t, n, 'Because the ratio −i lies in C but not in R, 1 − i is a C-multiple but not an R-multiple of 1 + i.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 2A.8-2A.10 regrouping
  (function () {
    if (!document.getElementById('s-2a8-2a10-indep-transforms')) return;
    const s = new Scene('#s-2a8-2a10-indep-transforms');
    F.title(s, 'Exercises 2A.8-2A.10: expand, regroup on v_1, ..., v_m, and set every column total to 0');
    const RC = [C.BLUE, C.TEAL, C.GREEN, C.GOLD, C.MAROON_A];
    // table: cols = column headers; rows = [label, cells by column, colour index]; sums = column totals; zero = a_k = 0 chips
    const TB = [
      { name: '2A.8: the list v_{1} - v_{2}, v_{2} - v_{3}, v_{3} - v_{4}, v_{4}', cols: ['v_{1}', 'v_{2}', 'v_{3}', 'v_{4}'],
        rows: [['a_{1}(v_{1} - v_{2})', ['a_{1}', '-a_{1}', '', '']], ['a_{2}(v_{2} - v_{3})', ['', 'a_{2}', '-a_{2}', '']],
          ['a_{3}(v_{3} - v_{4})', ['', '', 'a_{3}', '-a_{3}']], ['a_{4}v_{4}', ['', '', '', 'a_{4}']]],
        sums: ['a_{1}', 'a_{2} - a_{1}', 'a_{3} - a_{2}', 'a_{4} - a_{3}'], zero: ['a_{1} = 0', 'a_{2} = 0', 'a_{3} = 0', 'a_{4} = 0'], q: [0, 1, 2, 3], links: [1, 2, 3] },
      { name: '2A.9: the list 5v_{1} - 4v_{2}, v_{2}, v_{3}, ..., v_{m}', cols: ['v_{1}', 'v_{2}', 'v_{3}', '...', 'v_{m}'],
        rows: [['a_{1}(5v_{1} - 4v_{2})', ['5a_{1}', '-4a_{1}', '', '', '']], ['a_{2}v_{2}', ['', 'a_{2}', '', '', '']],
          ['a_{3}v_{3}', ['', '', 'a_{3}', '', '']], ['...', ['', '', '', '...', '']], ['a_{m}v_{m}', ['', '', '', '', 'a_{m}']]],
        sums: ['5a_{1}', 'a_{2} - 4a_{1}', 'a_{3}', '...', 'a_{m}'], zero: ['a_{1} = 0', 'a_{2} = 0', 'a_{3} = 0', '', 'a_{m} = 0'], q: [0, 1, 2, 2, 2], links: [1] },
      { name: '2A.10: the list λv_{1}, ..., λv_{m} with λ ≠ 0', cols: ['v_{1}', 'v_{2}', '...', 'v_{m}'],
        rows: [['a_{1}(λv_{1})', ['λa_{1}', '', '', '']], ['a_{2}(λv_{2})', ['', 'λa_{2}', '', '']], ['...', ['', '', '...', '']], ['a_{m}(λv_{m})', ['', '', '', 'λa_{m}']]],
        sums: ['λa_{1}', 'λa_{2}', '...', 'λa_{m}'], zero: ['a_{1} = 0', 'a_{2} = 0', '', 'a_{m} = 0'], q: [0, 0, 0, 0], links: [] }];
    const TXT = [
      ['a_{1}u_{1} + ... + a_{m}u_{m} = 0: expand each term into v_{1}, ..., v_{m}', 'each column total is the coefficient of v_{k}, so independence makes it 0'],
      ['a_{1}v_{1} + (a_{2} - a_{1})v_{2} + (a_{3} - a_{2})v_{3} + (a_{4} - a_{3})v_{4} = 0', 'independence of v_{1}, ..., v_{4}: every column total is 0'],
      ['each total = 0 knocks over the next coefficient', 'so v_{1} - v_{2}, v_{2} - v_{3}, v_{3} - v_{4}, v_{4} is linearly independent'],
      ['5a_{1} = 0 and 5 ≠ 0 give a_{1} = 0; then a_{2} - 4a_{1} = a_{2} = 0', 'and a_{3} = ... = a_{m} = 0: the new list is independent'],
      ['each column total λa_{k} = 0, and λ ≠ 0 has an inverse in F', 'so every a_{k} = 0: the scaled list is independent']];
    const L = F.layer(s, (ctx, p) => {
      const drawT = (T, sm, cas) => {
        const q = T.q, nq = Math.max(...q) + 1;
        const nc = T.cols.length, cw = nc === 5 ? 104 : 120, lw = 190, ch = 37;
        const W = lw + nc * cw, x0 = 480 - W / 2, y0 = 100;
        tx(ctx, T.name, 480, 76, { size: 15, color: C.WHITE, font: 'math' });
        T.cols.forEach((c, j) => tx(ctx, c, x0 + lw + cw * j + cw / 2, y0 + 16, { size: 16, color: K.v }));
        seg(ctx, x0, y0 + 34, x0 + W, y0 + 34, C.GREY_D, { width: 1 });
        T.rows.forEach(([lab, cells], i) => {
          const y = y0 + 34 + i * ch, col = RC[i % RC.length];
          tx(ctx, lab, x0 + lw - 14, y + ch / 2, { size: 15, color: lab === '...' ? C.GREY_B : col, align: 'right' });
          cells.forEach((c, j) => { if (c) tx(ctx, c, x0 + lw + cw * j + cw / 2, y + ch / 2, { size: 15, color: c === '...' ? C.GREY_B : col }); });
        });
        for (let j = 0; j <= nc; j++) seg(ctx, x0 + lw + cw * j, y0 + 6, x0 + lw + cw * j, y0 + 34 + T.rows.length * ch, C.GREY_D, { width: 1 });
        const ys = y0 + 34 + T.rows.length * ch + 6;
        fade(ctx, sm, () => {
          seg(ctx, x0, ys - 3, x0 + W, ys - 3, K.hi, { width: 1.4 });
          tx(ctx, 'column total = 0', x0 + lw - 14, ys + 18, { size: 14, color: K.hi, align: 'right', font: 'sans' });
          T.sums.forEach((c, j) => {
            const bx = x0 + lw + cw * j + 6;
            if (c !== '...') box(ctx, bx, ys + 2, cw - 12, 32, K.hi, 0.12);
            tx(ctx, c === '...' ? c : c + ' = 0', bx + (cw - 12) / 2, ys + 19, { size: 15, color: c === '...' ? C.GREY_B : K.hi });
          });
        });
        // the cascade: a_k = 0 chips under the totals, each one triggered by the one before
        const yz = ys + 62;
        T.zero.forEach((z, j) => {
          if (!z) return;
          const u = clamp(cas * nq - q[j]), bx = x0 + lw + cw * j + cw / 2;
          fade(ctx, u, () => {
            box(ctx, bx - 40, yz - 15, 80, 30, K.s, 0.16);
            tx(ctx, z, bx, yz + 1, { size: 15, color: K.s });
            if (T.links.includes(j)) vec(ctx, bx - cw + 42, yz, bx - 42, yz, K.s, { width: 2, head: 8 });
          });
        });
      };
      fade(ctx, wt(p.pg, 0), () => drawT(TB[0], p.sm, p.cas));
      fade(ctx, wt(p.pg, 1), () => drawT(TB[1], 1, p.cas9));
      fade(ctx, wt(p.pg, 2), () => drawT(TB[2], 1, p.cas10));
      for (let i = 0; i < 5; i++) fade(ctx, wt(p.st, i), () => {
        tx(ctx, TXT[i][0], 480, 438, { size: 14.5, color: C.GREY_A });
        tx(ctx, TXT[i][1], 480, 462, { size: 14.5, color: i === 0 ? C.GREY_B : K.hi, font: i === 0 ? 'math' : 'math' });
      });
    }, { pg: 0, st: 0, sm: 0.35, cas: 0, cas9: 0, cas10: 0 });
    const n = F.note(s, 'Independence of v_{1}.v_{m} equates every coefficient of v_{k} simultaneously to 0.');
    s.step('Master technique for 2A.8-2A.10: set linear combination = 0, expand, and regroup on v<sub>1</sub>, …, v<sub>m</sub>', t => {
      F.say(t, n, 'Independence of v_{1}.v_{m} equates every coefficient of v_{k} simultaneously to 0.');
    });
    s.step('2A.8: a<sub>1</sub>(v<sub>1</sub>−v<sub>2</sub>) + a<sub>2</sub>(v<sub>2</sub>−v<sub>3</sub>) + a<sub>3</sub>(v<sub>3</sub>−v<sub>4</sub>) + a<sub>4</sub> v<sub>4</sub> = 0 regroups to a<sub>1</sub> v<sub>1</sub> + (a<sub>2</sub> − a<sub>1</sub>)v<sub>2</sub> + (a<sub>3</sub> − a<sub>2</sub>)v<sub>3</sub> + (a<sub>4</sub> − a<sub>3</sub>)v<sub>4</sub> = 0.', t => {
      t.to(L, { st: 1, sm: 1 }, { dur: 0.9 });
      F.say(t, n, '');
    });
    s.step('2A.8 Domino cascade: a<sub>1</sub> = 0 ⇒ a<sub>2</sub> = a<sub>1</sub> = 0 ⇒ a<sub>3</sub> = a<sub>2</sub> = 0 ⇒ a<sub>4</sub> = a<sub>3</sub> = 0', t => {
      t.to(L, { st: 2 }, { dur: 0.5 });
      t.to(L, { cas: 1 }, { dur: 2.0, ease: 'linear' });
      F.say(t, n, 'Proving v_{1} − v_{2}, v_{2} − v_{3}, v_{3} − v_{4}, v_{4} is linearly independent.');
    });
    s.step('2A.9 Verdict: true. a<sub>1</sub>(5v<sub>1</sub> − 4v<sub>2</sub>) + a<sub>2</sub> v<sub>2</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub> = 0 regroups to (5a<sub>1</sub>)v<sub>1</sub> + (a<sub>2</sub> − 4a<sub>1</sub>)v<sub>2</sub> + a<sub>3</sub> v<sub>3</sub> + ⋯ + a<sub>m</sub> v<sub>m</sub> = 0, so 5a<sub>1</sub> = 0, hence a<sub>1</sub> = 0 and then every a<sub>k</sub> = 0.', t => {
      t.to(L, { pg: 1, st: 3 }, { dur: 0.8 });
      t.then();
      t.to(L, { cas9: 1 }, { dur: 1.8, ease: 'linear' });
      F.say(t, n, '');
    });
    s.step('2A.10 Verdict: true (for λ ≠ 0). sum a<sub>k</sub> (λ v<sub>k</sub>) = sum (a<sub>k</sub> λ) v<sub>k</sub> = 0', t => {
      t.to(L, { pg: 2, st: 4 }, { dur: 0.8 });
      t.then();
      t.to(L, { cas10: 1 }, { dur: 0.9 });
      F.say(t, n, 'Independence gives a_{k} * λ = 0 for each k; since λ ≠ 0 in F, every a_{k} = 0.');
    });
    s.done();
  })();
})();
