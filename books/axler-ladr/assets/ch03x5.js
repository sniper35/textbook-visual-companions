/* Axler, Linear Algebra Done Right 4e, ch03x5 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, linear map gold, scalar/dim green,
  // subspace purple, polynomial orange, functional maroon, null space or failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, map: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // A small cross mark (for a case that is ruled out).
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A square bracket under (dir 1) or over (dir -1) the span x1..x2 at height y, with a label.
  function brace(ctx, x1, x2, y, color, label, dir = 1, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(x1, y - 6 * dir); ctx.lineTo(x1, y); ctx.lineTo(x2, y); ctx.lineTo(x2, y - 6 * dir); ctx.stroke();
    ctx.restore();
    if (label) tx(ctx, label, (x1 + x2) / 2, y + 13 * dir, { size: o.size ?? 13.5, font: 'sans', color });
  }
  // A filled polygon (a plane drawn in perspective).
  function poly(ctx, pts, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.moveTo(...pts[0]); pts.slice(1).forEach(q => ctx.lineTo(...q)); ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.12; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.12;
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // A rectangle outline (a highlight box around slots).
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    if (o.fill) { ctx.globalAlpha *= 0.14; ctx.fillStyle = o.fill; ctx.fillRect(x, y, w, h); ctx.globalAlpha /= 0.14; }
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 3B.23 and 3B.24
  (function () {
    if (!document.getElementById('s-3b23-3b24-product-rank-bounds')) return;
    const s = new Scene('#s-3b23-3b24-product-rank-bounds');
    F.title(s, 'Exercises 3B.23-3B.24: dim range ST ≤ min(dim range S, dim range T), and ST = 0 on F^{5} gives dim range TS ≤ 2');
    const Lat = plane({ x: 540, y: 232, w: 186, h: 186, xr: [-0.5, 5.5], yr: [-0.5, 5.5], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left panel: 3B.23 as a chain of sets, then 3B.24(b) as coordinate slots
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { color: p.ex > 0.5 ? K.map : K.v });
        fade(ctx, 1 - p.ex, () => {
          tx(ctx, '3B.23: T ∈ L(U, V), S ∈ L(V, W)', 245, 72, { size: 14.5, font: 'sans', bold: true, color: K.v });
          // the three sets and the two maps
          tx(ctx, 'U', 105, 102, { size: 17, color: K.v }); tx(ctx, 'V', 245, 102, { size: 17, color: C.GREY_A }); tx(ctx, 'W', 385, 102, { size: 17, color: K.w });
          vec(ctx, 122, 102, 226, 102, K.map, { width: 2.2, head: 9 }); tx(ctx, 'T', 174, 89, { size: 15, color: K.map });
          vec(ctx, 262, 102, 366, 102, K.map, { width: 2.2, head: 9 }); tx(ctx, 'S', 314, 89, { size: 15, color: K.map });
          blob(ctx, 105, 220, 52, 100, K.v);
          blob(ctx, 245, 220, 52, 100, C.GREY_B);
          blob(ctx, 385, 220, 52, 100, K.w);
          // null T inside null ST, around 0 of U
          fade(ctx, 0.3 + 0.7 * p.r2, () => {
            blob(ctx, 105, 252, 38, 36, K.bad, { dash: [5, 4], fillAlpha: 0.06 });
            blob(ctx, 105, 262, 21, 15, K.bad, { fillAlpha: 0.3 });
            tx(ctx, 'null T ⊆ null ST', 105, 338, { size: 13.5, font: 'sans', color: K.bad });
          });
          dot(ctx, 105, 262, C.GREY_A, 3.5);
          // range T in V, range ST inside range S in W
          blob(ctx, 245, 225, 34, 62, K.w, { fillAlpha: 0.16 });
          tx(ctx, 'range T', 245, 338, { size: 13.5, font: 'sans', color: K.w });
          blob(ctx, 385, 215, 40, 74, K.w, { fillAlpha: 0.12 });
          blob(ctx, 385, 232, 24, 38, K.hi, { fillAlpha: 0.1 + 0.2 * p.r1 });
          tx(ctx, 'range ST ⊆ range S', 385, 338, { size: 13.5, font: 'sans', color: K.hi });
          dot(ctx, 245, 262, C.GREY_A, 3.5); dot(ctx, 385, 255, C.GREY_A, 3.5);
          // u -> Tu -> S(Tu)
          fade(ctx, p.r1, () => {
            vec(ctx, 99, 158, 238, 168, K.map, { width: 2, head: 8, u: p.r1 });
            vec(ctx, 252, 170, 378, 207, K.map, { width: 2, head: 8, u: p.r1 });
            dot(ctx, 95, 158, K.v, 5); tx(ctx, 'u', 86, 146, { size: 15, color: K.v });
            dot(ctx, 245, 170, K.w, 5); tx(ctx, 'Tu', 245, 186, { size: 14, color: K.w });
            dot(ctx, 385, 210, K.hi, 5); tx(ctx, 'S(Tu)', 385, 226, { size: 14, color: K.hi });
          });
          // a vector of null T goes to 0, then to 0
          fade(ctx, p.r2, () => {
            vec(ctx, 112, 268, 238, 266, K.bad, { width: 2, head: 8, u: p.r2, dash: [5, 4] });
            vec(ctx, 252, 266, 378, 258, K.bad, { width: 2, head: 8, u: p.r2, dash: [5, 4] });
            tx(ctx, '0', 245, 280, { size: 14, color: C.GREY_A }); tx(ctx, '0', 385, 272, { size: 14, color: C.GREY_A });
          });
          tx(ctx, 'range ST ⊆ range S  ⇒  dim range ST ≤ dim range S', 245, 374, { size: 14, font: 'sans', color: K.hi });
          fade(ctx, p.r2, () => {
            tx(ctx, 'null T ⊆ null ST  ⇒  dim null T ≤ dim null ST', 245, 402, { size: 14, font: 'sans', color: K.bad });
            tx(ctx, 'dim range ST = dim U - dim null ST', 245, 430, { size: 14, font: 'sans', color: C.GREY_A });
            tx(ctx, '≤ dim U - dim null T = dim range T', 262, 454, { size: 14, font: 'sans', color: K.w });
          });
        });
        // 3B.24(b): S and T on F^5, coordinate by coordinate
        fade(ctx, p.ex, () => {
          tx(ctx, '3B.24(b): the bound 2 is attained on F^{5}', 245, 72, { size: 14.5, font: 'sans', bold: true, color: K.map });
          const cw = 36, gp = 4, st = cw + gp, A = 42, B = 256, sx = (c, k) => c + k * st + cw / 2;
          const rows = [104, 196, 288], ch = 32;
          const xs = ['x_{1}', 'x_{2}', 'x_{3}', 'x_{4}', 'x_{5}'];
          const colA = [xs, ['0', '0', 'x_{1}', 'x_{2}', '0'], ['0', '0', '0', 'x_{1}', 'x_{2}']];
          const colB = [xs, ['0', '0', '0', 'x_{3}', 'x_{4}'], ['0', '0', '0', '0', '0']];
          const labA = ['x', 'Sx', 'T(Sx)'], labB = ['x', 'Tx', 'S(Tx)'];
          const zc = v => (v === '0' ? C.GREY_C : C.WHITE);
          [[A, colA, labA, [K.map, K.map]], [B, colB, labB, [K.map, K.map]]].forEach(([c, col, lab], ci) => {
            rows.forEach((y, r) => {
              // labels sit where no coordinate arrow passes: centred, at the right end, or at the left end
              const lx = r === 0 ? c + 98 : (r === 1) === (ci === 0) ? c + 196 : c, la = r === 0 ? 'center' : (r === 1) === (ci === 0) ? 'right' : 'left';
              tx(ctx, lab[r], lx, y - 12, { size: 14, align: la, color: r === 2 ? (ci === 0 ? K.hi : K.bad) : (r === 0 ? K.v : K.w) });
              const last = r === 2;
              slots(ctx, c, y, col[r], {
                cw, ch, gap: gp, size: 14, textColor: i => zc(col[r][i]),
                color: i => (last && ci === 1 ? K.bad : last && col[r][i] !== '0' ? K.hi : r === 0 ? K.v : K.w),
              });
            });
          });
          // the coordinate moves: S sends slots 1, 2 to 3, 4; T sends slots 3, 4 to 4, 5
          const mv = (c, y0, y1, k, j, col, dash) => vec(ctx, sx(c, k), y0 + ch + 2, sx(c, j), y1 - 2, col, { width: 1.8, head: 7, u: clamp(p.ex * 1.4 - 0.2), dash });
          mv(A, rows[0], rows[1], 0, 2, K.map); mv(A, rows[0], rows[1], 1, 3, K.map);
          mv(A, rows[1], rows[2], 2, 3, K.map); mv(A, rows[1], rows[2], 3, 4, K.map);
          mv(B, rows[0], rows[1], 2, 3, K.map); mv(B, rows[0], rows[1], 3, 4, K.map);
          mv(B, rows[1], rows[2], 0, 2, K.bad, [4, 3]); mv(B, rows[1], rows[2], 1, 3, K.bad, [4, 3]);
          tx(ctx, 'S(x) = (0, 0, x_{1}, x_{2}, 0),   T(x) = (0, 0, 0, x_{3}, x_{4})', 245, 352, { size: 14.5, color: C.GREY_A });
          tx(ctx, 'S reads only x_{1}, x_{2}, which T always sets to 0:  ST = 0', 245, 384, { size: 14, font: 'sans', color: K.bad });
          tx(ctx, 'range TS = {(0, 0, 0, a, b)}, so dim range TS = 2', 245, 414, { size: 14, font: 'sans', color: K.hi });
          tx(ctx, 'dim range S = dim range T = 2, and 2 + 2 ≤ 5', 245, 444, { size: 13.5, font: 'sans', color: K.s });
        });
      });
      // ---- right panel: 3B.24(a)
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 420, { title: '3B.24(a): S, T ∈ L(F^{5}) with ST = 0', color: K.s });
        // a basis of V = F^5 split as null S plus a complement of dimension dim range S (as in the example)
        fade(ctx, 0.45 + 0.55 * p.bar, () => {
          const x0 = 553, cw = 56, gp = 6, st = cw + gp;
          slots(ctx, x0, 116, ['e_{3}', 'e_{4}', 'e_{5}', 'e_{1}', 'e_{2}'], {
            cw, ch: 36, gap: gp, size: 15, color: i => (i < 3 ? K.bad : K.s), fill: i => (i < 3 ? K.bad : K.s),
          });
          brace(ctx, x0 + st, x0 + 3 * st - gp, 108, K.w, 'range T ⊆ null S', -1);
          brace(ctx, x0, x0 + 3 * st - gp, 160, K.bad, 'dim null S = 5 - dim range S', 1, { size: 13 });
          brace(ctx, x0 + 3 * st, x0 + 5 * st - gp, 160, K.s, 'dim range S', 1, { size: 13 });
          tx(ctx, 'ST = 0 ⇒ range T ⊆ null S ⇒ dim range T + dim range S ≤ 5', 705, 204, { size: 14, font: 'sans', color: C.GREY_A });
        });
        // lattice of possible (a, b) = (dim range T, dim range S)
        fade(ctx, 0.4 + 0.6 * p.lat, () => {
          const X = Lat.X, Y = Lat.Y;
          seg(ctx, X(-0.3), Y(0), X(5.45), Y(0), C.GREY_C, { width: 1.3 });
          seg(ctx, X(0), Y(-0.3), X(0), Y(5.45), C.GREY_C, { width: 1.3 });
          for (let k = 0; k <= 5; k++) {
            tx(ctx, String(k), X(k), Y(0) + 15, { size: 12.5, font: 'sans', color: C.GREY_C });
            if (k) tx(ctx, String(k), X(0) - 10, Y(k), { size: 12.5, font: 'sans', color: C.GREY_C });
          }
          tx(ctx, 'a = dim range T', X(2.5), Y(0) + 33, { size: 13.5, font: 'sans', color: K.w });
          tx(ctx, 'b = dim range S', X(0) - 4, Y(5.5) - 9, { size: 13.5, font: 'sans', color: K.s, align: 'left' });
          // the square min(a, b) >= 3 lies beyond a + b = 5
          fade(ctx, p.lat, () => {
            ctx.save(); ctx.globalAlpha *= 0.14; ctx.fillStyle = K.bad; ctx.fillRect(X(2.6), Y(5.4), X(5.4) - X(2.6), Y(2.6) - Y(5.4)); ctx.restore();
            box(ctx, X(2.6), Y(5.4), X(5.4) - X(2.6), Y(2.6) - Y(5.4), K.bad, { width: 1.4, dash: [4, 3] });
            tx(ctx, 'min ≥ 3', X(4), Y(4.6), { size: 13, font: 'sans', color: K.bad });
          });
          seg(ctx, X(-0.3), Y(5.3), X(5.3), Y(-0.3), K.s, { width: 1.6, dash: [6, 4] });
          for (let a = 0; a <= 5; a++) for (let b = 0; b <= 5; b++) {
            if (a + b <= 5) dot(ctx, X(a), Y(b), K.s, 4.5); else dot(ctx, X(a), Y(b), C.GREY_D, 3.5, { hollow: true });
          }
          fade(ctx, p.lat, () => [[2, 2], [2, 3], [3, 2]].forEach(([a, b]) => dot(ctx, X(a), Y(b), K.hi, 8, { hollow: true })));
        });
        fade(ctx, 0.3 + 0.7 * p.lat, () => {
          const cx = 832;
          tx(ctx, 'green dots: a + b ≤ 5', cx, 262, { size: 13.5, font: 'sans', color: K.s });
          tx(ctx, 'min(a, b) ≤ (a + b)/2 ≤ 5/2', cx, 292, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'an integer, so min(a, b) ≤ 2', cx, 318, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'best points: yellow rings', cx, 344, { size: 13, font: 'sans', color: K.hi });
          tx(ctx, '3B.23 with the roles', cx, 384, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'of S and T swapped:', cx, 404, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'dim range TS ≤ min(a, b) ≤ 2', cx, 432, { size: 14, font: 'sans', color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, r1: 1, r2: 0, bar: 0, lat: 0, ex: 0 });
    const n = F.note(s, '(Note: range S is finite-dimensional by 3.21 applied to S on finite-dimensional V.)');
    s.step('3B.23 First bound: every S(Tu) lies in range S, so range(ST) ≤ range S → dim range ST ≤ dim range S.', t => {
      F.say(t, n, '(Note: range S is finite-dimensional by 3.21 applied to S on finite-dimensional V.)');
    });
    s.step('3B.23 Second bound: if Tu = 0 then S(Tu) = 0, so null T ≤ null(ST) → dim null T ≤ dim null ST.', t => {
      t.to(L, { r2: 1 }, { dur: 1.1 });
      F.say(t, n, 'By 3.21 on U: dim range ST = dim U − dim null ST ≤ dim U − dim null T = dim range T.');
    });
    s.step('3B.24(a): ST = 0 means range T ≤ null S, so dim range T ≤ dim null S = 5 − dim range S.', t => {
      t.to(L, { eA: 0, eB: 1, bar: 1 }, { dur: 1.0 });
      F.say(t, n, 'Hence dim range T + dim range S ≤ 5.');
    });
    s.step('3B.24(a): By 3B.23, dim range(TS) ≤ min(dim range T, dim range S) ≤ (dim range T + dim range S)/2 ≤ 5/2.', t => {
      t.to(L, { lat: 1 }, { dur: 1.1 });
      F.say(t, n, 'Since dim range(TS) is an integer, dim range(TS) ≤ 2.');
    });
    s.step('3B.24(b) Attaining 2 on F<sup>5</sup>: S(x<sub>1</sub>, …, x<sub>5</sub>) = (0,0,x<sub>1</sub>,x<sub>2</sub>,0) and T(x<sub>1</sub>, …, x<sub>5</sub>) = (0,0,0,x<sub>3</sub>,x<sub>4</sub>)', t => {
      t.to(L, { eA: 1, eB: 0, ex: 1 }, { dur: 1.3 });
      F.say(t, n, '(ST)(x) = S(0,0,0,x_{3},x_{4}) = 0, while (TS)(x) = T(0,0,x_{1},x_{2},0) = (0,0,0,x_{1},x_{2}), so dim range TS = 2.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3B.25 to 3B.27
  (function () {
    if (!document.getElementById('s-3b25-3b27-factorization-idempotent')) return;
    const s = new Scene('#s-3b25-3b27-factorization-idempotent');
    F.title(s, 'Exercises 3B.25-3B.27: when T = ES or S = TE is possible, and how P^{2} = P splits V into null P and range P');
    const Pl = plane({ x: 650, y: 84, w: 276, h: 226, xr: [-2.2, 3.2], yr: [-1.4, 2.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- panel 1: 3B.25
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 52, 296, 420, { title: '3B.25: null S ⊆ null T ⟺ T = ES', color: K.v });
        blob(ctx, 100, 175, 62, 78, K.v); tx(ctx, 'V', 100, 114, { size: 16, color: K.v });
        blob(ctx, 255, 165, 52, 72, K.w); tx(ctx, 'W', 255, 106, { size: 16, color: K.w });
        blob(ctx, 255, 352, 52, 56, K.w); tx(ctx, 'W', 280, 394, { size: 16, color: K.w });
        vec(ctx, 164, 104, 204, 104, K.map, { width: 2, head: 8 }); tx(ctx, 'S', 184, 92, { size: 15, color: K.map });
        blob(ctx, 100, 210, 44, 32, K.bad, { dash: [5, 4], fillAlpha: 0.05 }); tx(ctx, 'null T', 38, 268, { size: 13, font: 'sans', color: K.bad, align: 'left' });
        blob(ctx, 100, 214, 20, 13, K.bad, { fillAlpha: 0.3 });
        // range S inside W, with its 0
        blob(ctx, 255, 170, 30, 48, K.w, { fillAlpha: 0.08 + 0.2 * p.e0 });
        dot(ctx, 255, 200, C.GREY_A, 3.5); tx(ctx, '0', 266, 200, { size: 13.5, color: C.GREY_A, align: 'left' });
        dot(ctx, 255, 384, C.GREY_A, 3.5); tx(ctx, '0', 244, 386, { size: 13.5, color: C.GREY_A, align: 'right' });
        // (<=): v in null S goes to 0, E(0) = 0, so Tv = 0
        vec(ctx, 105, 214, 249, 201, K.map, { width: 1.8, head: 7 });
        vec(ctx, 255, 207, 255, 377, K.map, { width: 1.8, head: 7 }); tx(ctx, 'E', 246, 292, { size: 14, color: K.map, align: 'right' });
        bow(ctx, 95, 223, 248, 386, K.bad, { bend: 40, width: 1.6, head: 7, dash: [5, 4] });
        tx(ctx, 'T = ES', 112, 330, { size: 15, color: K.map });
        dot(ctx, 100, 214, K.bad, 4.5); tx(ctx, 'v', 88, 214, { size: 14, color: K.bad, align: 'right' });
        // (=>): v_1 - v_2 in null S, same Sv, so the same Tv
        seg(ctx, 68, 128, 124, 150, K.bad, { width: 1.4, dash: [3, 3] });
        vec(ctx, 72, 128, 249, 145, K.map, { width: 1.8, head: 7 });
        vec(ctx, 128, 150, 249, 147, K.map, { width: 1.8, head: 7 });
        dot(ctx, 68, 128, K.v, 4.5); tx(ctx, 'v_{1}', 62, 116, { size: 14, color: K.v, align: 'right' });
        dot(ctx, 124, 150, K.v, 4.5); tx(ctx, 'v_{2}', 118, 166, { size: 14, color: K.v, align: 'right' });
        dot(ctx, 255, 146, K.hi, 5); tx(ctx, 'Sv_{1} = Sv_{2}', 255, 124, { size: 13, color: K.hi });
        // step 2: E_0 on range S sends Sv to Tv; then extend to all of W
        fade(ctx, p.e0, () => {
          bow(ctx, 262, 148, 284, 316, K.hi, { bend: -30, width: 2.2, head: 8, u: p.e0 }); tx(ctx, 'E_{0}', 306, 236, { size: 14, color: K.hi });
          dot(ctx, 285, 322, K.hi, 5); tx(ctx, 'Tv_{i}', 284, 340, { size: 13, color: K.hi });
          fade(ctx, clamp(p.e0 * 2 - 1), () => blob(ctx, 255, 165, 52, 72, K.map, { width: 3, dash: [7, 4], fillAlpha: 0.001 }));
        });
        fade(ctx, 1 - p.e0, () => {
          tx(ctx, 'Sv = 0 ⇒ Tv = E(Sv) = E(0) = 0', 172, 428, { size: 13.5, font: 'sans', color: K.bad });
          tx(ctx, 'Sv_{1} = Sv_{2} ⇒ Tv_{1} = Tv_{2}', 172, 452, { size: 13.5, font: 'sans', color: K.hi });
        });
        fade(ctx, p.e0, () => {
          tx(ctx, 'E_{0}(Sv) = Tv on range S; 3A.13', 172, 428, { size: 13.5, font: 'sans', color: K.hi });
          tx(ctx, 'extends it to E ∈ L(W), so T = ES', 172, 452, { size: 13.5, font: 'sans', color: K.map });
        });
      });
      // ---- panel 2: 3B.26
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 332, 52, 296, 420, { title: '3B.26: range S ⊆ range T ⟺ S = TE', color: K.map });
        blob(ctx, 405, 160, 52, 60, K.v); tx(ctx, 'V', 405, 114, { size: 16, color: K.v });
        blob(ctx, 405, 352, 52, 52, K.v); tx(ctx, 'V', 405, 390, { size: 16, color: K.v });
        blob(ctx, 560, 258, 56, 104, K.w); tx(ctx, 'W', 560, 170, { size: 16, color: K.w });
        blob(ctx, 560, 268, 42, 76, K.w, { fillAlpha: 0.12 }); tx(ctx, 'range T', 560, 328, { size: 13, font: 'sans', color: K.w });
        blob(ctx, 560, 258, 24, 40, K.hi, { fillAlpha: 0.12 }); tx(ctx, 'range S', 560, 205, { size: 13, font: 'sans', color: K.hi });
        const vk = [[390, 150], [425, 178]], sk = [[552, 240], [568, 274]], uk = [[390, 338], [425, 364]];
        vk.forEach((q, i) => vec(ctx, q[0] + 4, q[1], sk[i][0] - 5, sk[i][1] - 1, K.map, { width: 1.8, head: 7 }));
        tx(ctx, 'S', 476, 176, { size: 15, color: K.map });
        fade(ctx, p.b, () => {
          vk.forEach((q, i) => vec(ctx, q[0], q[1] + 6, uk[i][0], uk[i][1] - 7, K.hi, { width: 2, head: 8, u: clamp(p.b * 2) }));
          tx(ctx, 'E', 372, 250, { size: 15, color: K.hi });
          uk.forEach((q, i) => vec(ctx, q[0] + 5, q[1] - 2, sk[i][0] - 4, sk[i][1] + 4, K.map, { width: 1.8, head: 7, dash: [5, 3], u: clamp(p.b * 2 - 1) }));
          tx(ctx, 'T', 480, 318, { size: 15, color: K.map });
          uk.forEach((q, i) => { dot(ctx, ...q, K.v, 4.5); tx(ctx, 'u_{' + (i + 1) + '}', q[0] - 9, q[1] + (i ? 4 : -4), { size: 14, color: K.v, align: 'right' }); });
        });
        vk.forEach((q, i) => { dot(ctx, ...q, K.v, 4.5); tx(ctx, 'v_{' + (i + 1) + '}', q[0] - 9, q[1] + (i ? 6 : -6), { size: 14, color: K.v, align: 'right' }); });
        sk.forEach((q, i) => { dot(ctx, ...q, K.hi, 4.5); tx(ctx, 'Sv_{' + (i + 1) + '}', q[0] + 9, q[1] + (i ? 10 : -9), { size: 13, color: K.hi, align: 'left' }); });
        tx(ctx, '(⇐) Sv = T(Ev) ∈ range T', 480, 420, { size: 13.5, font: 'sans', color: C.GREY_A });
        fade(ctx, 0.35 + 0.65 * p.b, () => {
          tx(ctx, '(⇒) Sv_{k} ∈ range T: pick Tu_{k} = Sv_{k},', 480, 442, { size: 13.5, font: 'sans', color: K.map });
          tx(ctx, 'set Ev_{k} = u_{k} (3.4); then S = TE', 480, 464, { size: 13.5, font: 'sans', color: K.hi });
        });
      });
      // ---- panel 3: 3B.27 in R^2 with P = (1/3)[2 2; 1 1]
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 640, 52, 296, 420, { title: '3B.27: P^{2} = P, here on R^{2}', color: K.U });
        Pl.draw(ctx);
        const X = Pl.X, Y = Pl.Y, O = [X(0), Y(0)];
        seg(ctx, X(-1.4), Y(-0.7), X(3.1), Y(1.55), K.w, { width: 2.2 });
        tx(ctx, 'range P', X(3.1), Y(1.55) - 14, { size: 14, font: 'sans', color: K.w, align: 'right' });
        seg(ctx, X(1.3), Y(-1.3), X(-2.1), Y(2.1), K.bad, { width: 2.2 });
        tx(ctx, 'null P', X(-1.8) + 12, Y(2.25), { size: 14, font: 'sans', color: K.bad, align: 'left' });
        // v = (v - Pv) + Pv
        fade(ctx, p.d, () => {
          seg(ctx, X(-1), Y(1), X(1), Y(2), C.GREY_B, { width: 1.3, dash: [4, 4] });
          seg(ctx, X(2), Y(1), X(1), Y(2), C.GREY_B, { width: 1.3, dash: [4, 4] });
          vec(ctx, ...O, X(2), Y(1), K.w, { width: 3, u: p.d });
          vec(ctx, ...O, X(-1), Y(1), K.bad, { width: 3, u: p.d });
          tx(ctx, 'Pv = (2, 1)', X(2) + 4, Y(1) + 16, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'v - Pv', X(-1.55), Y(0.78), { size: 14, color: K.bad }); tx(ctx, '= (-1, 1)', X(-1.55), Y(0.42), { size: 14, color: K.bad });
        });
        vec(ctx, ...O, X(1), Y(2), K.v, { width: 3 });
        tx(ctx, 'v = (1, 2)', X(1) + 8, Y(2) - 8, { size: 14, color: K.v, align: 'left' });
        fade(ctx, p.z, () => { dot(ctx, ...O, K.hi, 7); dot(ctx, ...O, K.hi, 13, { hollow: true }); tx(ctx, '0', O[0] + 10, O[1] + 16, { size: 14, color: K.hi, align: 'left' }); });
        tx(ctx, 'P = (1/3)', 762, 338, { size: 15, color: K.map, align: 'right' });
        matrix(ctx, 770, 316, [['2', '2'], ['1', '1']], { cw: 30, ch: 22, size: 15, color: () => K.map });
        tx(ctx, 'P^{2} = P', 846, 338, { size: 15, color: K.map, align: 'left' });
        fade(ctx, 0.35 + 0.65 * p.d, () => {
          tx(ctx, 'v = (v - Pv) + Pv = (-1, 1) + (2, 1)', 788, 384, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'P(v - Pv) = Pv - P^{2}v = 0', 788, 408, { size: 13.5, color: K.bad });
        });
        fade(ctx, 0.25 + 0.75 * p.z, () => {
          tx(ctx, 'w = Pu, Pw = 0 ⇒ w = Pu = P^{2}u = Pw = 0', 788, 436, { size: 13.5, color: K.hi });
          tx(ctx, 'V = null P ⊕ range P', 788, 460, { size: 14.5, color: K.U });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, e0: 0, b: 0, d: 0, z: 0 });
    const n = F.note(s, '3B.25 (⇒): Define E_{0} : range S → W by E_{0}(Sv) = Tv; Sv_{1} = Sv_{2} ⇒ v_{1} − v_{2} ∈ null S ≤ null T ⇒ Tv_{1} = Tv_{2}.');
    s.step('3B.25 (⇐): If T = ES and Sv = 0, then Tv = E(Sv) = E(0) = 0 → null S ≤ null T', t => {
      F.say(t, n, '3B.25 (⇒): Define E_{0} : range S → W by E_{0}(Sv) = Tv; Sv_{1} = Sv_{2} ⇒ v_{1} − v_{2} ∈ null S ≤ null T ⇒ Tv_{1} = Tv_{2}.');
    });
    s.step('3B.25 (⇒) Finish: E<sub>0</sub> ∈ L(range S, W) and W is finite-dimensional, so 3A.13 extends E<sub>0</sub> to some E ∈ L(W).', t => {
      t.to(L, { e0: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then (ES)(v) = E(Sv) = E_{0}(Sv) = Tv for all v ∈ V → T = ES.');
    });
    s.step('3B.26 (⇐): S = TE ⇒ Sv = T(Ev) in range T. (⇒): Pick basis v<sub>1</sub>, …, v<sub>n</sub> of fin-dim V', t => {
      t.to(L, { eA: 0, eB: 1, b: 1 }, { dur: 1.3 });
      F.say(t, n, 'For each k, Sv_{k} in range S ≤ range T, so pick u_{k} ∈ V with Tu_{k} = Sv_{k}; 3.4 gives Ev_{k} = u_{k} and S = TE.');
    });
    s.step('3B.27 Idempotent P ∈ L(V) with P<sup>2</sup> = P (works even on infinite-dimensional V)', t => {
      t.to(L, { eB: 0, eC: 1, d: 1 }, { dur: 1.2 });
      F.say(t, n, 'Sum check: every v ∈ V writes as v = (v − Pv) + Pv; P(v − Pv) = Pv − P^{2} v = 0, so v − Pv in null P.');
    });
    s.step('3B.27 Intersection check (1.46): if w ∈ (null P) ∩ (range P), then Pw = 0 and w = Pu', t => {
      t.to(L, { z: 1 }, { dur: 1.0 });
      F.say(t, n, 'Apply P to w = Pu: 0 = Pw = P^{2} u = Pu = w → null P ∩ range P = {0} → V = null P ⊕ range P.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3B.28 and 3B.29
  (function () {
    if (!document.getElementById('s-3b28-3b29-polynomial-ode-surjectivity')) return;
    const s = new Scene('#s-3b28-3b29-polynomial-ode-surjectivity');
    F.title(s, "Exercises 3B.28-3B.29: a degree-lowering D is onto P(R), so 5q'' + 3q' = p is always solvable");
    const cw = 52, sx = k => 120 + k * 62, yT = 112, yB = 290, ch = 38;
    const pw = ['1', 'x', 'x^{2}', 'x^{3}', 'x^{4}', 'x^{5}', 'x^{6}'];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the degree ladder for m = 3
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 580, 420, { title: '3B.28 with m = 3: D_{3} = D restricted to P_{4}(R)', color: K.p });
        tx(ctx, 'P(R) = span(1, x, x^{2}, ...) has no finite basis: restrict to a window', 340, 94, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'P_{4}(R)', 108, yT + ch / 2, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'P_{3}(R)', 108, yB + ch / 2, { size: 15, color: K.w, align: 'right' });
        // the infinite tail, faded
        fade(ctx, 0.35, () => {
          slots(ctx, sx(5), yT, pw.slice(5), { cw, ch, gap: 10, color: C.GREY_C, size: 15 });
          slots(ctx, sx(4), yB, pw.slice(4), { cw, ch, gap: 10, color: C.GREY_C, size: 15 });
        });
        tx(ctx, '...', sx(7) + 20, yT + ch / 2, { size: 18, color: C.GREY_C });
        tx(ctx, '...', sx(7) + 20, yB + ch / 2, { size: 18, color: C.GREY_C });
        // the windows P_4(R) and P_3(R)
        slots(ctx, sx(0), yT, pw.slice(0, 5), { cw, ch, gap: 10, color: K.v, size: 15 });
        slots(ctx, sx(0), yB, pw.slice(0, 4), {
          cw, ch, gap: 10, size: 15, color: K.w, fill: p.nl > 0.01 ? K.s : undefined,
        });
        box(ctx, sx(0) - 6, yT - 6, sx(4) + cw + 6 - (sx(0) - 6), ch + 12, K.U, { width: 1.6, dash: [6, 4] });
        box(ctx, sx(0) - 6, yB - 6, sx(3) + cw + 6 - (sx(0) - 6), ch + 12, p.nl > 0.5 ? K.s : K.U, { width: 1.6 + 1.2 * p.nl, dash: [6, 4] });
        // the target q
        fade(ctx, 1 - 0.5 * p.dk, () => box(ctx, sx(0) - 10, yB - 10, sx(3) + cw + 10 - (sx(0) - 10), ch + 20, K.hi, { width: 1.4 }));
        tx(ctx, 'target q = 2x^{3} - x + 4 ∈ P_{3}(R)', sx(0) - 8, yB + ch + 24, { size: 14, color: K.hi, align: 'left' });
        // D lowers each degree by one
        for (let k = 1; k <= 4; k++) {
          vec(ctx, sx(k) + cw / 2, yT + ch + 4, sx(k - 1) + cw / 2, yB - 8, K.map, { width: 2.2, head: 9, u: p.dk });
        }
        fade(ctx, p.dk, () => tx(ctx, 'deg D x^{k} = k - 1', sx(4) + 14, 266, { size: 14, color: K.map, align: 'left' }));
        // the constant 1: unknown, then settled
        fade(ctx, p.dk * (1 - p.c1), () => {
          seg(ctx, sx(0) + cw / 2, yT + ch + 4, sx(0) + cw / 2, yB - 10, K.bad, { width: 2, dash: [5, 4] });
          tx(ctx, 'D(1) = ?', sx(0) + cw / 2 - 8, 210, { size: 14, color: K.bad, align: 'right' });
        });
        fade(ctx, p.c1, () => {
          vec(ctx, sx(0) + cw / 2, yT + ch + 4, sx(0) + cw / 2, yB - 8, K.map, { width: 2.2, head: 9, u: p.c1 });
          tx(ctx, '1 = (x + 1) - x', 505, 186, { size: 14, color: K.p });
          tx(ctx, 'deg D(x + 1) = deg D(x) = 0', 505, 212, { size: 13.5, font: 'sans', color: K.map });
          tx(ctx, 'so D(1) is a constant', 505, 238, { size: 13.5, font: 'sans', color: K.map });
        });
        // the null space can only sit in the constants
        fade(ctx, p.nl, () => {
          box(ctx, sx(0) - 3, yT - 3, cw + 6, ch + 6, K.bad, { width: 3 });
          tx(ctx, 'null D_{3}', sx(0) + cw / 2 - 8, 196, { size: 14, color: K.bad, align: 'right' });
          tx(ctx, '⊆ span(1)', sx(0) + cw / 2 - 8, 218, { size: 14, color: K.bad, align: 'right' });
        });
        tx(ctx, 'take m = 3 and restrict D to P_{4}(R) = P_{m+1}(R)', 320, 376, { size: 14, font: 'sans', color: C.GREY_A });
        fade(ctx, 0.25 + 0.75 * p.dk, () => tx(ctx, 'p ∈ P_{4}(R) nonconstant: deg Dp = deg p - 1 ≤ 3, so Dp ∈ P_{3}(R)', 320, 402, { size: 14, font: 'sans', color: K.map }));
        fade(ctx, 0.25 + 0.75 * p.nl, () => {
          tx(ctx, 'Dp ≠ 0 for nonconstant p, so dim null D_{3} ≤ 1', 320, 428, { size: 14, font: 'sans', color: K.bad });
          tx(ctx, 'dim range D_{3} ≥ 5 - 1 = 4 = dim P_{3}(R), so range D_{3} = P_{3}(R) ∋ q', 320, 454, { size: 14, font: 'sans', color: K.s });
        });
      });
      // ---- right: 3B.29
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 626, 52, 304, 420, { title: "3B.29: L(q) = 5q'' + 3q'", color: K.map });
        tx(ctx, 'q = a_{k}x^{k} + (lower terms), k ≥ 1', 778, 100, { size: 14.5, color: K.p });
        tx(ctx, "3q' = 3k a_{k}x^{k-1} + ...", 778, 126, { size: 14.5, color: C.GREY_A });
        tx(ctx, "5q'' = 5k(k - 1)a_{k}x^{k-2} + ...", 778, 152, { size: 14.5, color: C.GREY_A });
        tx(ctx, 'Lq = 3k a_{k}x^{k-1} + (lower terms)', 778, 178, { size: 14.5, color: K.hi });
        tx(ctx, 'example: k = 3, q = x^{3}', 778, 210, { size: 13.5, font: 'sans', color: C.GREY_B });
        const c0 = 712, cs = 50, cc = 44;
        ['1', 'x', 'x^{2}', 'x^{3}'].forEach((h, i) => tx(ctx, h, c0 + i * cs + cc / 2, 232, { size: 14, color: C.GREY_B }));
        const rows = [['q', ['0', '0', '0', '1'], K.p], ["3q'", ['0', '0', '9', '0'], C.GREY_A], ["5q''", ['0', '30', '0', '0'], C.GREY_A], ['Lq', ['0', '30', '9', '0'], K.hi]];
        rows.forEach(([lab, v, col], r) => {
          const y = 244 + r * 36;
          tx(ctx, lab, c0 - 10, y + 15, { size: 15, color: col, align: 'right' });
          fade(ctx, r === 0 ? 1 : 0.3 + 0.7 * p.ex, () => slots(ctx, c0, y, v, {
            cw: cc, ch: 30, gap: cs - cc, size: 14,
            textColor: i => (v[i] === '0' ? C.GREY_C : col),
            color: i => (r === 3 && i === 2 ? K.hi : r === 3 && i === 3 ? K.bad : C.GREY_C),
          }));
        });
        fade(ctx, p.ex, () => tx(ctx, 'lead 9 = 3·3·1', c0 + 2 * cs + cc / 2, 400, { size: 13.5, color: K.hi }));
        fade(ctx, 0.3 + 0.7 * p.ex, () => {
          tx(ctx, '3k a_{k} ≠ 0, so deg Lq = deg q - 1', 778, 424, { size: 13.5, font: 'sans', color: K.hi });
          tx(ctx, "by 3B.28, 5q'' + 3q' = p has a solution q", 778, 450, { size: 13.5, font: 'sans', color: K.s });
        });
      });
    }, { eA: 1, eB: 0, dk: 0, c1: 0, nl: 0, ex: 0 });
    const n = F.note(s, 'Given target q ∈ P(R), pick integer m ≥ 0 with q ∈ P_{m}(R) (e.g. m = deg q if q ≠ 0, m = 0 if q = 0).');
    s.step('3B.28 Why we truncate: P(R) is infinite-dimensional, so 3.21 cannot apply to P(R) directly', t => {
      F.say(t, n, 'Given target q ∈ P(R), pick integer m ≥ 0 with q ∈ P_{m}(R) (e.g. m = deg q if q ≠ 0, m = 0 if q = 0).');
    });
    s.step('3B.28 Check codomain of restriction D<sub>m</sub> = D|<sub>P<sub>m+1</sub>(R)</sub>: for any p ∈ P<sub>m+1</sub>(R)', t => {
      t.to(L, { dk: 1 }, { dur: 1.2 });
      F.say(t, n, 'If p is nonconstant, deg Dp = deg p − 1 ≤ m; constant p is not covered by the hypothesis and needs a check.');
    });
    s.step('3B.28 Careful check on D(1): the hypothesis says nothing about constants, so write 1 = (x + 1) − x as a difference of nonconstant polynomials.', t => {
      t.to(L, { c1: 1 }, { dur: 1.0 });
      F.say(t, n, 'Specifically deg D(x) = 0 and deg D(x+1) = 0, so D(1) = D(x+1) − D(x) is constant → D_{m} maps into P_{m}(R).');
    });
    s.step('3B.28 Nullity of D<sub>m</sub>: every nonconstant p has deg Dp = deg p − 1 ≥ 0, so Dp ≠ 0', t => {
      t.to(L, { nl: 1 }, { dur: 1.0 });
      F.say(t, n, 'Hence null D_{m} ⊆ P_{0}(R) (dim 1) → dim null D_{m} ≤ 1 → dim range D_{m} ≥ m + 1 = dim P_{m}(R).');
    });
    s.step("3B.29 Apply 3B.28 directly to L(q) = 5q″ + 3q′: if deg q = k ≥ 1, lead term a<sub>k</sub> x<sup>k</sup> → lead term 3k a<sub>k</sub> x<sup>k−1</sup> of Lq.", t => {
      t.to(L, { eA: 0, eB: 1, ex: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since 3k a_{k} ≠ 0, deg(Lq) = (deg q) − 1 for every nonconstant q → by 3B.28, L is surjective.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3B.30 and 3B.31
  (function () {
    if (!document.getElementById('s-3b30-3b31-hyperplane-and-realization')) return;
    const s = new Scene('#s-3b30-3b31-hyperplane-and-realization');
    F.title(s, 'Exercises 3B.30-3B.31: null φ and span(u) split V when φ(u) ≠ 0, and null T = X, range T = Y when dims add up');
    // oblique picture of R^3: the floor z = 0 is null φ for φ(x, y, z) = z
    const O = [220, 310], ex = [58, 16], ey = [34, -22], ez = [0, -62];
    const pr = (x, y, z) => [O[0] + x * ex[0] + y * ey[0] + z * ez[0], O[1] + x * ex[1] + y * ey[1] + z * ez[1]];
    const u = [1, 1, 2], v = [3, 1, 3], au = [1.5, 1.5, 3], r = [1.5, -0.5, 0];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3B.30
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 500, 420, { title: '3B.30 in R^{3}: φ(x, y, z) = z, null φ is the floor', color: K.U });
        poly(ctx, [pr(-1.5, -1.5, 0), pr(3.5, -1.5, 0), pr(3.5, 2.5, 0), pr(-1.5, 2.5, 0)], K.U);
        tx(ctx, 'null φ', ...pr(-1.0, 1.9, 0), { size: 14.5, font: 'sans', color: K.U });
        // the line span(u): below the floor dashed
        seg(ctx, ...pr(0, 0, 0), ...pr(-0.6, -0.6, -1.2), K.v, { width: 1.6, dash: [4, 4] });
        seg(ctx, ...pr(0, 0, 0), ...pr(1.65, 1.65, 3.3), K.v, { width: 1.6, dash: [4, 4] });
        tx(ctx, 'span(u)', pr(1.65, 1.65, 3.3)[0] + 8, pr(1.65, 1.65, 3.3)[1] + 4, { size: 14, font: 'sans', color: K.v, align: 'left' });
        const o = pr(0, 0, 0);
        // v = (v - au) + au
        vec(ctx, ...o, ...pr(...au), K.w, { width: 2.6, dash: [6, 4] });
        tx(ctx, 'au = (1.5, 1.5, 3)', pr(...au)[0] - 10, pr(...au)[1] - 4, { size: 14, color: K.w, align: 'right' });
        fade(ctx, p.r, () => {
          seg(ctx, ...pr(...au), ...pr(...v), C.GREY_B, { width: 1.3, dash: [4, 4] });
          seg(ctx, ...pr(...r), ...pr(...v), C.GREY_B, { width: 1.3, dash: [4, 4] });
          vec(ctx, ...o, ...pr(...r), K.bad, { width: 3, u: p.r });
          tx(ctx, 'v - au = (1.5, -0.5, 0)', pr(...r)[0] + 6, pr(...r)[1] + 18, { size: 14, color: K.bad, align: 'left' });
        });
        vec(ctx, ...o, ...pr(...u), K.v, { width: 3 });
        tx(ctx, 'u = (1, 1, 2)', pr(...u)[0] - 10, pr(...u)[1] + 6, { size: 14, color: K.v, align: 'right' });
        vec(ctx, ...o, ...pr(...v), C.BLUE_D, { width: 3 });
        tx(ctx, 'v = (3, 1, 3)', pr(...v)[0] + 8, pr(...v)[1] - 6, { size: 14, color: C.BLUE_D, align: 'left' });
        // the only common point is 0
        fade(ctx, p.z, () => {
          dot(ctx, ...o, K.hi, 6); dot(ctx, ...o, K.hi, 13, { hollow: true });
          tx(ctx, 'null φ ∩ span(u) = {0}', o[0] - 18, o[1] + 22, { size: 14, color: K.hi, align: 'right' });
        });
        tx(ctx, 'φ(u) = 2 ≠ 0,  φ(v) = 3,  a = φ(v)/φ(u) = 3/2', 280, 412, { size: 14.5, color: C.GREY_A });
        fade(ctx, p.r * (1 - p.z), () => tx(ctx, 'φ(v - au) = 3 - (3/2)·2 = 0, so v - au ∈ null φ', 280, 442, { size: 14.5, color: K.bad }));
        fade(ctx, p.z, () => tx(ctx, 'w = cu ∈ null φ ⇒ 0 = φ(w) = 2c ⇒ c = 0 ⇒ w = 0', 280, 442, { size: 14.5, color: K.hi }));
      });
      // ---- right: 3B.31 with r = 2, s = 3, n = 5
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 546, 52, 384, 420, { title: '3B.31: shown with r = 2, s = 3, n = 5', color: K.v });
        const x0 = 596, cw = 54, st = 62, yV = 112, yW = 292, ch = 38;
        tx(ctx, 'basis of V', 588, 98, { size: 13.5, font: 'sans', color: K.v, align: 'left' });
        slots(ctx, x0, yV, ['x_{1}', 'x_{2}', 'v_{1}', 'v_{2}', 'v_{3}'], {
          cw, ch, gap: st - cw, size: 15, color: i => (i < 2 ? K.bad : K.v), fill: i => (i < 2 ? K.bad : K.v),
        });
        brace(ctx, x0, x0 + 2 * st - 8, yV + ch + 10, K.bad, 'basis of X', 1);
        brace(ctx, x0 + 2 * st, x0 + 5 * st - 8, yV + ch + 10, K.v, 'extension (2.32)', 1);
        slots(ctx, x0 + 2 * st, yW, ['y_{1}', 'y_{2}', 'y_{3}'], { cw, ch, gap: st - cw, size: 15, color: K.w, fill: K.w });
        brace(ctx, x0 + 2 * st, x0 + 5 * st - 8, yW + ch + 10, K.w, 'basis of Y ⊆ W', 1);
        tx(ctx, 'in W', 588, yW - 14, { size: 13.5, font: 'sans', color: K.w, align: 'left' });
        for (let i = 0; i < 2; i++) {
          const cx = x0 + i * st + cw / 2;
          dot(ctx, cx, yW + ch / 2, K.bad, 15, { hollow: true }); tx(ctx, '0', cx, yW + ch / 2, { size: 15, color: K.bad });
        }
        fade(ctx, p.T, () => {
          for (let i = 0; i < 2; i++) { const cx = x0 + i * st + cw / 2; vec(ctx, cx, yV + ch + 38, cx, yW + 2, K.bad, { width: 2, head: 8, u: p.T, dash: [5, 4] }); }
          for (let j = 0; j < 3; j++) { const cx = x0 + (2 + j) * st + cw / 2; vec(ctx, cx, yV + ch + 38, cx, yW - 4, K.map, { width: 2.4, head: 9, u: p.T }); }
          tx(ctx, 'T', x0 + 5 * st - 2, 232, { size: 16, color: K.map, align: 'left' });
        });
        fade(ctx, 0.3 + 0.7 * p.cnt, () => {
          tx(ctx, '(⇒) 3.21: dim V = dim null T + dim range T', 738, 382, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, '= dim X + dim Y', 738, 404, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, '(⇐) r + s = n: here 2 + 3 = 5', 738, 428, { size: 13.5, font: 'sans', color: K.s });
        });
        fade(ctx, p.T, () => tx(ctx, 'null T = span(x_{1}, x_{2}) = X,  range T = Y', 738, 454, { size: 14, color: K.hi }));
      });
    }, { eA: 1, eB: 0, r: 0, z: 0, cnt: 0, T: 0 });
    const n = F.note(s, 'For any v ∈ V, set a = φ(v) / φ(u) in F and write v = (v − a u) + a u.');
    s.step('3B.30 Works on any vector space V (finite- or infinite-dimensional): u ∉ null φ ⇒ φ(u) ≠ 0.', t => {
      F.say(t, n, 'For any v ∈ V, set a = φ(v) / φ(u) in F and write v = (v − a u) + a u.');
    });
    s.step('3B.30 Check first piece lies in null φ: φ(v − a u) = φ(v) − [φ(v)/φ(u)] φ(u) = 0.', t => {
      t.to(L, { r: 1 }, { dur: 1.1 });
      F.say(t, n, 'Hence V = null φ + {a u : a ∈ F}.');
    });
    s.step('3B.30 Check intersection (1.46): if w ∈ (null φ) ∩ span(u), then w = c u and 0 = φ(w) = c φ(u).', t => {
      t.to(L, { z: 1 }, { dur: 1.0 });
      F.say(t, n, 'Since φ(u) ≠ 0, c = 0 → w = 0 → V = null φ ⊕ {a u : a ∈ F}.');
    });
    s.step('3B.31 (⇒): Immediate from Theorem 3.21: null T = X and range T = Y ⇒ dim X + dim Y = dim V.', t => {
      t.to(L, { eA: 0, eB: 1, cnt: 1 }, { dur: 1.1 });
      F.say(t, n, '3B.31 (⇐): Assume r + s = n where r = dim X, s = dim Y, n = dim V.');
    });
    s.step('3B.31 Extend basis x<sub>1</sub>, …, x<sub>r</sub> of X to x<sub>1</sub>, …, x<sub>r</sub>, v<sub>1</sub>, …, v<sub>s</sub> of V (2.32), pick basis y<sub>1</sub>, …, y<sub>s</sub> of Y', t => {
      t.to(L, { T: 1 }, { dur: 1.2 });
      F.say(t, n, 'Define Tx_{i} = 0, Tv_{j} = y_{j} (3.4) → range T = span(y_{1}, …, y_{s}) = Y and null T = span(x_{1}, …, x_{r}) = X.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3B.32 and 3B.33
  (function () {
    if (!document.getElementById('s-3b32-3b33-characters-complexification')) return;
    const s = new Scene('#s-3b32-3b33-characters-complexification');
    F.title(s, 'Exercises 3B.32-3B.33: a multiplicative φ on L(V) must be 0, and T_{C} acts slot by slot');
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3B.32
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 440, 420, { title: '3B.32: φ ∈ L(L(V), F), φ(ST) = φ(S)φ(T)', color: K.phi });
        blob(ctx, 150, 172, 110, 78, K.map); tx(ctx, 'L(V)', 150, 110, { size: 16, color: K.map });
        blob(ctx, 160, 190, 78, 46, K.U, { fillAlpha: 0.2 }); tx(ctx, 'null φ', 160, 244, { size: 13.5, font: 'sans', color: K.U });
        dot(ctx, 108, 196, C.GREY_A, 3.5); tx(ctx, '0', 100, 196, { size: 13, color: C.GREY_A, align: 'right' });
        // E in null phi, and TE, ET stay inside
        dot(ctx, 140, 176, K.U, 5); tx(ctx, 'E', 132, 165, { size: 14, color: K.U, align: 'right' });
        vec(ctx, 144, 174, 182, 165, K.map, { width: 1.7, head: 7 }); dot(ctx, 186, 164, K.map, 4); tx(ctx, 'TE', 193, 160, { size: 13, color: K.map, align: 'left' });
        vec(ctx, 143, 180, 172, 203, K.map, { width: 1.7, head: 7 }); dot(ctx, 176, 206, K.map, 4); tx(ctx, 'ET', 184, 212, { size: 13, color: K.map, align: 'left' });
        // phi maps to the line F
        seg(ctx, 312, 172, 452, 172, K.s, { width: 1.8 });
        [-1, 0, 1].forEach(k => { seg(ctx, 382 + 50 * k, 166, 382 + 50 * k, 178, K.s, { width: 1.6 }); tx(ctx, String(k), 382 + 50 * k, 190, { size: 13, color: K.s }); });
        tx(ctx, 'F', 452, 156, { size: 15, color: K.s });
        bow(ctx, 236, 186, 378, 168, K.phi, { bend: -26, width: 2, head: 8 }); tx(ctx, 'φ', 300, 145, { size: 16, color: K.phi });
        tx(ctx, 'φ(TE) = φ(T)φ(E) = 0', 382, 218, { size: 13.5, color: K.phi });
        tx(ctx, 'φ(ET) = φ(E)φ(T) = 0', 382, 240, { size: 13.5, color: K.phi });
        // step 2: an ideal is {0} or everything (3A.17)
        fade(ctx, 0.3 + 0.7 * p.id, () => {
          tx(ctx, '3A.17: the two-sided ideal null φ is one of', 250, 270, { size: 13.5, font: 'sans', color: C.GREY_A });
          blob(ctx, 140, 306, 56, 22, K.U, { fillAlpha: 0.3 }); tx(ctx, 'L(V): φ = 0', 140, 342, { size: 13.5, font: 'sans', color: K.U });
          blob(ctx, 340, 306, 56, 22, K.map, { fillAlpha: 0.03 }); dot(ctx, 340, 306, K.U, 5); tx(ctx, '{0}', 340, 342, { size: 13.5, color: K.U });
        });
        fade(ctx, p.nc, () => {
          cross(ctx, 340, 306, 18, K.bad);
          blob(ctx, 140, 306, 60, 26, K.s, { width: 2.6, fillAlpha: 0.001 });
          // the commutator sits in null phi but is not 0
          dot(ctx, 120, 218, K.bad, 5); tx(ctx, 'ST - TS', 127, 224, { size: 12.5, color: K.bad, align: 'left' });
          tx(ctx, 'S =', 64, 386, { size: 15, color: K.map, align: 'right' });
          matrix(ctx, 70, 364, [['0', '1'], ['0', '0']], { cw: 22, ch: 22, size: 14 });
          tx(ctx, 'T =', 142, 386, { size: 15, color: K.map, align: 'right' });
          matrix(ctx, 148, 364, [['0', '0'], ['1', '0']], { cw: 22, ch: 22, size: 14 });
          tx(ctx, 'ST - TS =', 286, 386, { size: 15, color: K.bad, align: 'right' });
          matrix(ctx, 292, 364, [['1', '0'], ['0', '-1']], { cw: 26, ch: 22, size: 14, color: (r, c) => (r === c ? K.bad : C.GREY_C) });
          tx(ctx, '≠ 0', 352, 386, { size: 15, color: K.bad, align: 'left' });
          tx(ctx, 'φ(ST - TS) = φ(S)φ(T) - φ(T)φ(S) = 0', 250, 432, { size: 14, color: K.phi });
          tx(ctx, 'so null φ ≠ {0}, hence null φ = L(V) and φ = 0', 250, 456, { size: 14, font: 'sans', color: K.s });
        });
      });
      // ---- right: 3B.33, the commuting square
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 490, 52, 440, 420, { title: '3B.33: T_{C}(u + iv) = Tu + iTv', color: K.v });
        const cw = 82, L1 = 505, R1 = 745, yT = 112, yB = 246, ch = 32;
        const pair = (x, y, a, b, col, txc) => slots(ctx, x, y, [a, b], { cw, ch, gap: 6, size: 14, color: col, textColor: txc || C.WHITE });
        tx(ctx, 'real slot', L1 + cw / 2, yT - 12, { size: 12.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'imaginary slot', L1 + cw + 6 + cw / 2, yT - 12, { size: 12.5, font: 'sans', color: C.GREY_B });
        pair(L1, yT, 'u', 'v', K.v);
        pair(R1, yT, 'Tu', 'Tv', K.w);
        fade(ctx, 0.35 + 0.65 * p.sq, () => {
          pair(L1, yB, 'au - bv', 'av + bu', K.v);
          pair(R1, yB, 'aTu - bTv', 'aTv + bTu', K.hi);
          vec(ctx, L1 + 85, yT + ch + 6, L1 + 85, yB - 6, K.s, { width: 2.2, head: 8 });
          vec(ctx, R1 + 85, yT + ch + 6, R1 + 85, yB - 6, K.s, { width: 2.2, head: 8 });
          tx(ctx, '(a + bi)·', L1 + 95, (yT + yB + ch) / 2, { size: 14, color: K.s, align: 'left' });
          tx(ctx, '(a + bi)·', R1 + 95, (yT + yB + ch) / 2, { size: 14, color: K.s, align: 'left' });
          vec(ctx, L1 + 2 * cw + 12, yB + ch / 2, R1 - 8, yB + ch / 2, K.map, { width: 2.4, head: 9, u: p.sq });
          tx(ctx, 'T_{C}', (L1 + 2 * cw + R1) / 2, yB + ch / 2 - 14, { size: 14, color: K.map });
          tx(ctx, 'both paths: (a + bi)(Tu + iTv)', 710, 306, { size: 14, color: K.hi });
        });
        vec(ctx, L1 + 2 * cw + 12, yT + ch / 2, R1 - 8, yT + ch / 2, K.map, { width: 2.4, head: 9 });
        tx(ctx, 'T_{C}', (L1 + 2 * cw + R1) / 2, yT + ch / 2 - 14, { size: 14, color: K.map });
        // injective and surjective, slot by slot
        fade(ctx, 0.3 + 0.7 * p.dc, () => {
          seg(ctx, 510, 326, 910, 326, C.GREY_D, { width: 1 });
          tx(ctx, 'T_{C}(u + iv) = 0:', 610, 358, { size: 14, color: C.GREY_A, align: 'right' });
          slots(ctx, 620, 342, ['Tu = 0', 'Tv = 0'], { cw: 74, ch: 30, gap: 6, size: 13.5, color: K.bad, textColor: K.bad });
          tx(ctx, 'inj ⟺ inj', 784, 358, { size: 14, font: 'sans', color: K.bad, align: 'left' });
          tx(ctx, 'T_{C}(u + iv) = x + iy:', 610, 400, { size: 14, color: C.GREY_A, align: 'right' });
          slots(ctx, 620, 384, ['Tu = x', 'Tv = y'], { cw: 74, ch: 30, gap: 6, size: 13.5, color: K.w, textColor: K.w });
          tx(ctx, 'surj ⟺ surj', 784, 400, { size: 14, font: 'sans', color: K.w, align: 'left' });
          tx(ctx, 'each slot is its own copy of T: no dimension count needed', 710, 446, { size: 13.5, font: 'sans', color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, id: 0, nc: 0, sq: 0, dc: 0 });
    const n = F.note(s, 'null φ is a subspace (3.13); if φ(E) = 0, then φ(TE) = φ(T)φ(E) = 0 and φ(ET) = 0 for all T.');
    s.step('3B.32 Step 1: check that null φ is a two-sided ideal of L(V)', t => {
      F.say(t, n, 'null φ is a subspace (3.13); if φ(E) = 0, then φ(TE) = φ(T)φ(E) = 0 and φ(ET) = 0 for all T.');
    });
    s.step('3B.32 Step 2: by Exercise 3A.17, the only two-sided ideals of L(V) are {0} and L(V)', t => {
      t.to(L, { id: 1 }, { dur: 1.0 });
      F.say(t, n, 'So either null φ = L(V) (meaning φ = 0, done) or null φ = {0}, which we now rule out.');
    });
    s.step('3B.32 Step 3: rule out null φ = {0} using Exercise 3A.16 (dim V &gt; 1 ⇒ exists S, T with ST ≠ TS).', t => {
      t.to(L, { nc: 1 }, { dur: 1.1 });
      F.say(t, n, 'Since F is commutative, φ(ST − TS) = φ(S)φ(T) − φ(T)φ(S) = 0 with ST − TS ≠ 0, so null φ ≠ {0}.');
    });
    s.step('3B.33(a): T<sub>C</sub>((a + bi)(u + iv)) = T<sub>C</sub>((au − bv) + i(av + bu)) = (a Tu − b Tv) + i(a Tv + b Tu) = (a + bi)(Tu + i Tv).', t => {
      t.to(L, { eA: 0, eB: 1, sq: 1 }, { dur: 1.2 });
      F.say(t, n, 'Together with componentwise additivity, T_{C} ∈ L(V_{C}, W_{C}) over C.');
    });
    s.step('3B.33(b,c): Tu + i Tv = 0 + i 0 ⇔ Tu = 0 & Tv = 0 (inj ⇔ inj); x + iy = Tu + i Tv ⇔ Tu = x & Tv = y (surj ⇔ surj).', t => {
      t.to(L, { dc: 1 }, { dur: 1.0 });
      F.say(t, n, 'Real and imaginary slots decouple cleanly without requiring V or W to be finite-dimensional.');
    });
    s.done();
  })();
})();
