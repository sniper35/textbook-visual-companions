/* Axler, Linear Algebra Done Right 4e, ch03x3 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C, drawRich } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, fade, clamp } = F;
  // Colour key of the book: vector blue, codomain / image / range teal, linear map gold, dim green,
  // subspace purple, null space and failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, bad: C.RED, hi: C.YELLOW };

  // One line of maths in several colours: parts = [[text, colour], ...], centred on x unless o.align.
  function line(ctx, parts, x, y, o = {}) {
    const size = o.size ?? 14.5, font = o.font || 'math';
    const ws = parts.map(([str]) => {
      ctx.save(); ctx.globalAlpha = 0;
      const w = drawRich(ctx, str, 0, 0, { size, font, align: 'left' });
      ctx.restore();
      return w;
    });
    const W = ws.reduce((a, b) => a + b, 0);
    let cx = o.align === 'left' ? x : o.align === 'right' ? x - W : x - W / 2;
    parts.forEach(([str, col], i) => { tx(ctx, str, cx, y, { size, font, color: col, align: 'left', bold: o.bold }); cx += ws[i]; });
    return W;
  }

  // Shade the box of plane P.
  function shade(ctx, P, color, a) {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore();
  }

  // The line through 0 in direction d, clipped to plane P.
  function spanLine(ctx, P, d, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    seg(ctx, P.X(-20 * d[0]), P.Y(-20 * d[1]), P.X(20 * d[0]), P.Y(20 * d[1]), color, o);
    ctx.restore();
  }

  // A small cross (an element that is not in the set).
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }

  // ---------------------------------------------------------------- Scene 1: 3B.1, 3B.2, 3B.3
  (function () {
    if (!document.getElementById('s-3b1-3b3-synthesis-and-nilpotent')) return;
    const s = new Scene('#s-3b1-3b3-synthesis-and-nilpotent');
    F.title(s, 'Exercises 3B.1-3B.3: a map with prescribed nullity and rank, (ST)^{2} = 0, and the synthesis map');
    const P = plane({ x: 656, y: 156, w: 260, h: 180, xr: [-1.4, 2.4], yr: [-1.1, 2.1], xlab: 'x', ylab: 'y' });
    const L = F.layer(s, (ctx, p) => {
      // ---- A: 3B.1, the projection F^5 -> F^2
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 52, 300, 420, { title: '3B.1: T : F^{5} → F^{2}', color: K.v });
        slots(ctx, 48, 98, ['x_{1}', 'x_{2}', 'x_{3}', 'x_{4}', 'x_{5}'], {
          cw: 44, gap: 8, ch: 34, size: 15, color: i => (i < 2 ? K.v : (p.nul > 0.5 ? K.bad : K.v)),
          fill: i => (i < 2 ? K.v : K.bad), textColor: K.v,
        });
        vec(ctx, 70, 136, 70, 194, K.T); vec(ctx, 122, 136, 122, 194, K.T);
        tx(ctx, 'T', 96, 166, { size: 16, color: K.T });
        for (const cx of [174, 226, 278]) seg(ctx, cx, 136, cx, 160, C.GREY_C, { width: 1.4, dash: [3, 4] });
        tx(ctx, 'dropped', 226, 174, { size: 13, font: 'sans', color: C.GREY_C });
        slots(ctx, 48, 198, ['x_{1}', 'x_{2}'], { cw: 44, gap: 8, ch: 34, size: 15, color: K.w, textColor: K.w });
        tx(ctx, '= Tx ∈ F^{2}', 156, 216, { size: 14.5, color: K.w, align: 'left' });
        // step 2: the null space and the range
        fade(ctx, p.nul, () => {
          tx(ctx, 'null T = {(0, 0, x_{3}, x_{4}, x_{5})}', 174, 252, { size: 14, color: K.bad });
          slots(ctx, 48, 264, ['0', '0', 'x_{3}', 'x_{4}', 'x_{5}'], {
            cw: 44, gap: 8, ch: 32, size: 14.5, color: i => (i < 2 ? C.GREY_C : K.bad), textColor: i => (i < 2 ? C.GREY_B : K.bad),
          });
          tx(ctx, 'basis e_{3}, e_{4}, e_{5}: dim null T = 3', 174, 316, { size: 13.5, color: K.bad });
          tx(ctx, 'T(a, b, 0, 0, 0) = (a, b): range T = F^{2}', 174, 342, { size: 13.5, color: K.w });
        });
        // the dimension count 3 + 2 = 5
        for (let i = 0; i < 5; i++) {
          const col = i < 3 ? K.bad : K.w;
          ctx.save(); ctx.globalAlpha *= 0.28; ctx.fillStyle = col; ctx.fillRect(48 + i * 52, 372, 48, 26); ctx.restore();
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.strokeRect(48 + i * 52, 372, 48, 26); ctx.restore();
        }
        tx(ctx, 'dim null T = 3', 124, 414, { size: 13.5, color: K.bad });
        tx(ctx, 'dim range T = 2', 254, 414, { size: 13.5, color: K.w });
        line(ctx, [['3 + 2 = 5 = dim V', K.s]], 174, 446, { size: 15.5 });
      });

      // ---- B: 3B.2, range S inside null T
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 338, 52, 284, 420, { title: '3B.2: range S ⊆ null T in V', color: K.T });
        blob(ctx, 480, 104, 66, 22, K.v, { fillAlpha: 0.08 });
        tx(ctx, 'V', 398, 104, { size: 15, color: K.v });
        dot(ctx, 480, 104, K.v, 4.5); tx(ctx, 'v', 492, 100, { size: 15, color: K.v, align: 'left' });
        blob(ctx, 480, 214, 124, 52, C.GREY_B, { fillAlpha: 0.04, width: 1.6 });
        tx(ctx, 'V', 368, 178, { size: 15, color: C.GREY_B });
        blob(ctx, 498, 222, 92, 38, K.bad, { fillAlpha: 0.1 });
        tx(ctx, 'null T', 444, 212, { size: 14, color: K.bad });
        blob(ctx, 528, 226, 46, 19, K.w, { fillAlpha: 0.18 });
        tx(ctx, 'range S', 528, 252, { size: 13, color: K.w });
        const hl = p.ts > 0.5 ? K.hi : K.T;
        dot(ctx, 512, 226, K.w, 4.5); tx(ctx, 'Sv', 524, 224, { size: 14, color: K.w, align: 'left' });
        bow(ctx, 484, 110, 510, 220, hl, { bend: -26, width: 2.2 });
        tx(ctx, 'S', 520, 160, { size: 15, color: hl });
        vec(ctx, 510, 232, 482, 300, hl, { width: 2.4 });
        tx(ctx, 'T', 508, 276, { size: 15, color: hl, align: 'left' });
        dot(ctx, 480, 306, C.WHITE, 5); tx(ctx, '0', 466, 306, { size: 15, color: C.WHITE, align: 'right' });
        fade(ctx, p.ts, () => tx(ctx, '(TS)(v) = T(Sv) = 0 for every v:  TS = 0', 480, 338, { size: 13.5, color: K.hi }));
        fade(ctx, 0.25 + 0.75 * p.sq, () => {
          line(ctx, [['(ST)^{2} = (ST)(ST) = S', C.GREY_A], ['(TS)', K.hi], ['T', C.GREY_A]], 480, 370, { size: 14.5 });
          line(ctx, [['((ST)^{2})(v) = S(', C.GREY_A], ['(TS)', K.hi], ['(Tv))', C.GREY_A]], 480, 398, { size: 14 });
          line(ctx, [['= S(', C.GREY_A], ['0', K.hi], [') = 0  for every v ∈ V', C.GREY_A]], 480, 424, { size: 14 });
          line(ctx, [['so (ST)^{2} = 0', K.s]], 480, 452, { size: 15.5 });
        });
      });

      // ---- C: 3B.3, the synthesis map
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 636, 52, 300, 420, { title: '3B.3: T(z) = z_{1}v_{1} + .. + z_{m}v_{m}', color: K.s });
        tx(ctx, 'F^{3}', 700, 105, { size: 14, color: K.v, align: 'right' });
        slots(ctx, 709, 88, ['z_{1}', 'z_{2}', 'z_{3}'], { cw: 46, gap: 8, ch: 34, size: 15, color: K.v, textColor: K.v });
        vec(ctx, 786, 126, 786, 156, K.T, { head: 8 }); tx(ctx, 'T', 798, 140, { size: 15, color: K.T, align: 'left' });
        fade(ctx, p.syn, () => shade(ctx, P, K.w, 0.12));
        P.draw(ctx);
        const O = [P.X(0), P.Y(0)];
        fade(ctx, p.syn, () => {
          vec(ctx, P.X(1), P.Y(0), P.X(1), P.Y(1), K.bad, { width: 2, dash: [5, 4], head: 8 });
          vec(ctx, P.X(1) + 5, P.Y(1) + 5, O[0] + 5, O[1] + 5, K.bad, { width: 2, dash: [5, 4], head: 8 });
          tx(ctx, '-v_{3}', P.X(0.66), P.Y(0.2), { size: 13, color: K.bad });
        });
        vec(ctx, ...O, P.X(1), P.Y(0), K.v); tx(ctx, 'v_{1} = (1, 0)', P.X(1) + 6, P.Y(0) + 14, { size: 13, color: K.v, align: 'left' });
        vec(ctx, ...O, P.X(0), P.Y(1), K.v); tx(ctx, 'v_{2} = (0, 1)', P.X(0) - 6, P.Y(1) - 10, { size: 13, color: K.v, align: 'right' });
        vec(ctx, ...O, P.X(1), P.Y(1), K.v); tx(ctx, 'v_{3} = (1, 1)', P.X(1) + 6, P.Y(1) - 10, { size: 13, color: K.v, align: 'left' });
        tx(ctx, 'range T = span(v_{1}, .., v_{m})', 786, 360, { size: 14, color: K.w });
        tx(ctx, 'null T = {z : z_{1}v_{1} + .. + z_{m}v_{m} = 0}', 786, 384, { size: 13, color: K.bad });
        fade(ctx, p.syn, () => {
          tx(ctx, 'here span(v_{1}, v_{2}, v_{3}) = R^{2}: T is onto', 786, 412, { size: 13, color: K.w });
          tx(ctx, 'T(1, 1, -1) = v_{1} + v_{2} - v_{3} = 0', 786, 436, { size: 13.5, color: K.bad });
          tx(ctx, 'the list is dependent: T is not injective', 786, 458, { size: 13, color: K.bad });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, nul: 0, ts: 0, sq: 0, syn: 0 });
    const n = F.note(s, 'Define T : F^{5} → F^{2} by T(x_{1}, x_{2}, x_{3}, x_{4}, x_{5}) = (x_{1}, x_{2}).');
    s.step('3B.1 Use 3.21 backward: dim null T = 3 and dim range T = 2 requires dim V = 3 + 2 = 5', t => {
      F.say(t, n, 'Define T : F^{5} → F^{2} by T(x_{1}, x_{2}, x_{3}, x_{4}, x_{5}) = (x_{1}, x_{2}).');
    });
    s.step('3B.1 Verify: null T = {(0,0,x<sub>3</sub>,x<sub>4</sub>,x<sub>5</sub>)} (basis e<sub>3</sub>, e<sub>4</sub>, e<sub>5</sub>, dim 3); range T = F<sup>2</sup> (dim 2).', t => {
      t.to(L, { nul: 1 }, { dur: 1.0 });
      F.say(t, n, '(Any codomain F^{m} with m ≥ 2 works equally well by padding zeros.)');
    });
    s.step('3B.2 Key associative re-bracketing: range S ≤ null T means Sv in null T for every v ∈ V', t => {
      t.to(L, { eA: 0, eB: 1, ts: 1 }, { dur: 1.0 });
      F.say(t, n, 'Therefore (TS)(v) = T(Sv) = 0 for all v → TS = 0 in L(V).');
    });
    s.step('3B.2 Now expand (ST)<sup>2</sup> = (ST)(ST) = S(TS)T by associativity (3.8)', t => {
      t.to(L, { sq: 1 }, { dur: 1.0 });
      F.say(t, n, 'Substitute TS = 0: ((ST)^{2})(v) = S(0(Tv)) = S(0) = 0 for all v → (ST)^{2} = 0.');
    });
    s.step('3B.3 Synthesis map T : F<sup>m</sup> → V has range T = span(v<sub>1</sub>, …, v<sub>m</sub>) and null T = {(z<sub>1</sub>, …, z<sub>m</sub>) : sum z<sub>k</sub> v<sub>k</sub> = 0}.', t => {
      t.to(L, { eB: 0, eC: 1, syn: 1 }, { dur: 1.1 });
      F.say(t, n, '(a) v_{1}, …, v_{m} spans V ⇔ T is surjective; (b) v_{1}, …, v_{m} is independent ⇔ T is injective.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3B.4, 3B.7, 3B.8
  (function () {
    if (!document.getElementById('s-3b4-3b7-3b8-non-subspace-cones')) return;
    const s = new Scene('#s-3b4-3b7-3b8-non-subspace-cones');
    F.title(s, 'Exercises 3B.4, 3B.7 & 3B.8: sets of degenerate maps contain 0 and scale, but sums escape them');
    const P = plane({ x: 40, y: 80, w: 294, h: 220, xr: [-2.6, 2.6], yr: [-2, 2.4], grid: false });
    const T1 = [2, 0], T2 = [0, 1.6];
    // 4 x 5 matrices of T_1, T_2 and T_1 + T_2 in the standard bases
    const mat = on => [0, 1, 2, 3].map(r => [0, 1, 2, 3, 4].map(c => (r === c && on.includes(r) ? '1' : '0')));
    const M1 = mat([0, 1]), M2 = mat([2, 3]), M3 = mat([0, 1, 2, 3]);
    const zeroCol = (M, c) => M.every(row => row[c] === '0');
    // a basis diagram: v_k on the left, w_k on the right, arrows v_k -> w_k for k in `hit`
    function diagram(ctx, cx, n, m, hit, head, foot, footCol) {
      const y0 = 316, dy = 30, xv = cx - 40, xw = cx + 40;
      tx(ctx, head, cx, 290, { size: 15, color: K.T });
      for (let k = 0; k < n; k++) {
        const killed = !hit.includes(k);
        dot(ctx, xv, y0 + k * dy, K.v, 4.5);
        if (killed) dot(ctx, xv, y0 + k * dy, K.bad, 8, { hollow: true });
        tx(ctx, 'v_{' + (k + 1) + '}', xv - 12, y0 + k * dy, { size: 14, color: killed ? K.bad : K.v, align: 'right' });
      }
      for (let k = 0; k < m; k++) {
        const missed = !hit.includes(k);
        dot(ctx, xw, y0 + k * dy, missed ? C.GREY_C : K.w, 4.5);
        tx(ctx, 'w_{' + (k + 1) + '}', xw + 12, y0 + k * dy, { size: 14, color: missed ? C.GREY_C : K.w, align: 'left' });
      }
      for (const k of hit) vec(ctx, xv + 6, y0 + k * dy, xw - 7, y0 + k * dy, K.T, { width: 2, head: 8 });
      tx(ctx, foot, cx, 446, { size: 13, color: footCol });
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the schematic cone E inside L(V, W)
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 24, 52, 326, 420, { title: 'Each set E is a cone through 0', color: K.bad });
        tx(ctx, 'L(V, W)', 50, 92, { size: 14, color: C.GREY_B, align: 'left' });
        P.draw(ctx);
        seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), K.bad, { width: 3.5 });
        seg(ctx, P.X(0), P.y, P.X(0), P.y + P.h, K.bad, { width: 3.5 });
        tx(ctx, 'E', P.X(-2.3), P.Y(0) - 14, { size: 16, color: K.bad });
        tx(ctx, 'E', P.X(0) + 12, P.Y(-1.8), { size: 16, color: K.bad, align: 'left' });
        // scaling stays on the line
        fade(ctx, p.scale, () => {
          for (const lam of [-1, 0.5]) dot(ctx, P.X(lam * T1[0]), P.Y(0), K.s, 5);
          dot(ctx, P.X(0), P.Y(-0.8), K.s, 5);
          tx(ctx, '-T_{1}', P.X(-2), P.Y(0) + 16, { size: 13.5, color: K.s });
          tx(ctx, 'T_{1}/2', P.X(1), P.Y(0) + 16, { size: 13.5, color: K.s });
          tx(ctx, '-T_{2}/2', P.X(0) + 10, P.Y(-0.8), { size: 13.5, color: K.s, align: 'left' });
        });
        dot(ctx, P.X(T1[0]), P.Y(T1[1]), K.T, 6); tx(ctx, 'T_{1}', P.X(2) + 10, P.Y(0) + 16, { size: 15, color: K.T, align: 'left' });
        dot(ctx, P.X(T2[0]), P.Y(T2[1]), K.T, 6); tx(ctx, 'T_{2}', P.X(0) - 12, P.Y(1.6), { size: 15, color: K.T, align: 'right' });
        // the sum leaves E
        fade(ctx, p.sum, () => {
          seg(ctx, P.X(2), P.Y(0), P.X(2), P.Y(1.6), K.T, { width: 1.4, dash: [4, 4] });
          seg(ctx, P.X(0), P.Y(1.6), P.X(2), P.Y(1.6), K.T, { width: 1.4, dash: [4, 4] });
          vec(ctx, P.X(0), P.Y(0), P.X(2), P.Y(1.6), K.hi, { u: p.sum, width: 2.4 });
          cross(ctx, P.X(2), P.Y(1.6), 6, K.bad);
          tx(ctx, 'T_{1} + T_{2} ∉ E', P.X(2) - 4, P.Y(1.6) - 18, { size: 14, color: K.hi, align: 'right' });
        });
        const zc = p.zero > 0.5 ? K.hi : C.WHITE;
        dot(ctx, P.X(0), P.Y(0), zc, 6.5); tx(ctx, '0', P.X(0) - 10, P.Y(0) + 14, { size: 15, color: zc, align: 'right' });
        tx(ctx, 'the zero map 0 lies in all three sets:', 187, 324, { size: 13.5, font: 'sans', color: C.GREY_A });
        tx(ctx, '3B.4:  dim null 0 = 5 > 2', 60, 350, { size: 14, color: zc, align: 'left' });
        tx(ctx, '3B.7:  null 0 = V ≠ {0}', 60, 374, { size: 14, color: zc, align: 'left' });
        tx(ctx, '3B.8:  range 0 = {0} ≠ W', 60, 398, { size: 14, color: zc, align: 'left' });
        fade(ctx, p.scale, () => tx(ctx, 'λT ∈ E for every T ∈ E: only + can fail', 187, 428, { size: 13.5, font: 'sans', color: K.s }));
        fade(ctx, p.sum, () => tx(ctx, 'T_{1}, T_{2} ∈ E  but  T_{1} + T_{2} ∉ E', 187, 454, { size: 14, color: K.hi }));
      });

      // ---- right top: 3B.4 with matrices
      fade(ctx, 0.55 + 0.45 * p.eM, () => {
        panel(ctx, 366, 52, 570, 186, { title: '3B.4 in L(R^{5}, R^{4}): E = {T : dim null T > 2}', color: K.bad });
        const opt = M => ({ cw: 22, ch: 21, size: 13.5, color: (r, c) => (M[r][c] === '1' ? K.T : C.GREY_C), bg: (r, c) => (zeroCol(M, c) ? K.bad : null) });
        tx(ctx, 'M(T_{1})', 511, 92, { size: 14, color: K.T });
        F.matrix(ctx, 456, 104, M1, opt(M1));
        tx(ctx, '+', 581, 146, { size: 20, color: C.GREY_A });
        tx(ctx, 'M(T_{2})', 651, 92, { size: 14, color: K.T });
        F.matrix(ctx, 596, 104, M2, opt(M2));
        tx(ctx, 'dim null T_{1} = 3', 511, 206, { size: 13.5, color: K.bad });
        tx(ctx, 'dim null T_{2} = 3', 651, 206, { size: 13.5, color: K.bad });
        fade(ctx, p.sum, () => {
          tx(ctx, '=', 721, 146, { size: 20, color: C.GREY_A });
          tx(ctx, 'M(T_{1} + T_{2})', 791, 92, { size: 14, color: K.hi });
          F.matrix(ctx, 736, 104, M3, opt(M3));
          tx(ctx, 'dim null = 1 ≤ 2', 791, 206, { size: 13.5, color: K.hi });
        });
        tx(ctx, 'red columns: e_{k} ∈ null T', 470, 226, { size: 13, color: K.bad, align: 'left' });
      });

      // ---- right bottom: 3B.7 (n = 3, m = 4) then 3B.8 (n = 4, m = 3)
      fade(ctx, 0.55 + 0.45 * p.eD, () => {
        panel(ctx, 366, 250, 570, 222, { color: p.c8 > 0.5 ? K.bad : K.bad });
        fade(ctx, 1 - p.c8, () => {
          tx(ctx, '3B.7: T not injective, shown with n = 3, m = 4', 651, 268, { size: 14.5, font: 'sans', color: K.bad, bold: true });
          diagram(ctx, 460, 3, 4, [0], 'T_{1}', 'kills v_{2}, v_{3}', K.bad);
          diagram(ctx, 651, 3, 4, [1, 2], 'T_{2}', 'kills v_{1}', K.bad);
          diagram(ctx, 842, 3, 4, [0, 1, 2], 'T_{1} + T_{2}', 'v_{k} ↦ w_{k}: injective', K.s);
        });
        fade(ctx, p.c8, () => {
          tx(ctx, '3B.8: T not surjective, shown with n = 4, m = 3', 651, 268, { size: 14.5, font: 'sans', color: K.bad, bold: true });
          diagram(ctx, 460, 4, 3, [0], 'T_{1}', 'misses w_{2}, w_{3}', K.bad);
          diagram(ctx, 651, 4, 3, [1, 2], 'T_{2}', 'misses w_{1}', K.bad);
          diagram(ctx, 842, 4, 3, [0, 1, 2], 'T_{1} + T_{2}', 'hits every w_{k}: surjective', K.s);
        });
        tx(ctx, '+', 556, 362, { size: 20, color: C.GREY_A });
        tx(ctx, '=', 747, 362, { size: 20, color: C.GREY_A });
      });
    }, { eL: 1, eM: 0, eD: 0, zero: 1, scale: 0, sum: 0, c8: 0 });
    const n = F.note(s, 'Because dim null 0 = 5 > 2 (3B.4), 0 is not injective when dim V ≥ 2, and 0 is not surjective when dim W ≥ 2.');
    s.step('Watch common student error on 3B.4/7/8: the zero map 0 is in all three sets', t => {
      F.say(t, n, 'Because dim null 0 = 5 > 2 (3B.4), 0 is not injective when dim V ≥ 2, and 0 is not surjective when dim W ≥ 2.');
    });
    s.step('All three sets are also closed under nonzero scaling (and scalar 0) → they are cones, so closure under addition is the only property that can fail.', t => {
      t.to(L, { zero: 0, scale: 1, eM: 1 }, { dur: 1.0 });
      F.say(t, n, 'In 3B.4: T_{1}(x)=(x_{1},x_{2},0,0) and T_{2}(x)=(0,0,x_{3},x_{4}) each have dim null T = 3 > 2.');
    });
    s.step('3B.4 Sum breaks out: (T<sub>1</sub>+T<sub>2</sub>)(x) = (x<sub>1</sub>,x<sub>2</sub>,x<sub>3</sub>,x<sub>4</sub>) has null = {(0,0,0,0,x<sub>5</sub>)} of dim 1.', t => {
      t.to(L, { sum: 1 }, { dur: 1.1 });
      F.say(t, n, 'So {T ∈ L(R^{5}, R^{4}) : dim null T > 2} is not closed under addition → not a subspace.');
    });
    s.step('3B.7 (2 ≤ n = dim V ≤ m = dim W): pick bases v<sub>1</sub>, …, v<sub>n</sub> of V and w<sub>1</sub>, …, w<sub>m</sub> of W', t => {
      t.to(L, { eM: 0, eL: 0, eD: 1 }, { dur: 1.0 });
      F.say(t, n, 'T_{1}(v_{1})=w_{1} (0 on v_{2}, …, v_{n}) and T_{2}(v_{1})=0 (T_{2}(v_{k})=w_{k} for k = 2, …, n) are not injective, yet T_{1} + T_{2} is.');
    });
    s.step('3B.8 (n = dim V ≥ m = dim W ≥ 2): use the exact same split on indices 1 vs 2, …, m', t => {
      t.to(L, { c8: 1 }, { dur: 1.0 });
      F.say(t, n, 'T_{1}(v_{1})=w_{1} (range dim 1 < m) and T_{2}(v_{k})=w_{k} for k = 2, …, m (range dim m-1 < m) are not surjective, yet T_{1} + T_{2} is.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3B.5 and 3B.6
  (function () {
    if (!document.getElementById('s-3b5-3b6-exact-parity-r4-r5')) return;
    const s = new Scene('#s-3b5-3b6-exact-parity-r4-r5');
    F.title(s, 'Exercises 3B.5-3B.6: range T = null T is possible on R^{4} but impossible on R^{5}');
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3B.5 on R^4
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 52, 442, 420, { title: '3B.5: T(x_{1}, x_{2}, x_{3}, x_{4}) = (0, 0, x_{1}, x_{2})', color: K.s });
        const sx = 128, cw = 56, gp = 10, cxk = k => sx + k * (cw + gp) + cw / 2;
        tx(ctx, 'x', sx - 14, 113, { size: 16, color: K.v, align: 'right' });
        slots(ctx, sx, 94, ['x_{1}', 'x_{2}', 'x_{3}', 'x_{4}'], {
          cw, gap: gp, ch: 38, size: 15.5, color: i => (i >= 2 && p.nul > 0.5 ? K.bad : K.v), textColor: K.v,
          fill: i => (i >= 2 ? K.bad : K.v),
        });
        vec(ctx, cxk(0), 136, cxk(2), 198, K.T); vec(ctx, cxk(1), 136, cxk(3), 198, K.T);
        tx(ctx, 'T', 212, 186, { size: 16, color: K.T, align: 'right' });
        tx(ctx, 'Tx', sx - 14, 221, { size: 16, color: K.w, align: 'right' });
        slots(ctx, sx, 202, ['0', '0', 'x_{1}', 'x_{2}'], { cw, gap: gp, ch: 38, size: 15.5, color: i => (i < 2 ? C.GREY_C : K.w), textColor: i => (i < 2 ? C.GREY_B : K.w) });
        // step 2: the two subspaces, slot by slot
        fade(ctx, p.nul, () => {
          tx(ctx, 'null T', sx - 14, 279, { size: 14.5, color: K.bad, align: 'right' });
          slots(ctx, sx, 262, ['0', '0', 'a', 'b'], { cw, gap: gp, ch: 34, size: 15, color: i => (i < 2 ? C.GREY_C : K.bad), textColor: i => (i < 2 ? C.GREY_B : K.bad) });
          tx(ctx, 'range T', sx - 14, 325, { size: 14.5, color: K.w, align: 'right' });
          slots(ctx, sx, 308, ['0', '0', 'a', 'b'], { cw, gap: gp, ch: 34, size: 15, color: i => (i < 2 ? C.GREY_C : K.w), textColor: i => (i < 2 ? C.GREY_B : K.w) });
          tx(ctx, 'same', cxk(3) + 48, 302, { size: 14, color: K.U, align: 'left' });
          tx(ctx, 'range T = null T = {(0, 0, a, b) : a, b ∈ R}', 245, 364, { size: 14.5, color: K.U });
        });
        // the count 4 = 2 + 2
        for (let i = 0; i < 4; i++) {
          const col = i < 2 ? K.bad : K.w, bx = sx + i * (cw + gp);
          ctx.save(); ctx.globalAlpha *= 0.28; ctx.fillStyle = col; ctx.fillRect(bx, 392, cw, 24); ctx.restore();
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.strokeRect(bx, 392, cw, 24); ctx.restore();
        }
        tx(ctx, 'dim null T', cxk(0) + 33, 430, { size: 13.5, color: K.bad });
        tx(ctx, 'dim range T', cxk(2) + 33, 430, { size: 13.5, color: K.w });
        tx(ctx, '4 = 2 + 2', 245, 454, { size: 15.5, color: K.s });
      });
      // ---- right: 3B.6 on R^5
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 494, 52, 442, 420, { title: '3B.6: no T ∈ L(R^{5}) with range T = null T', color: K.bad });
        const bx0 = 575, u = 56;
        tx(ctx, 'x', bx0 - 12, 109, { size: 16, color: K.v, align: 'right' });
        slots(ctx, bx0, 92, ['x_{1}', 'x_{2}', 'x_{3}', 'x_{4}', 'x_{5}'], { cw: 50, gap: 7.5, ch: 34, size: 15, color: K.v, textColor: K.v });
        tx(ctx, 'suppose range T = null T', 715, 152, { size: 14.5, color: K.bad });
        fade(ctx, p.eq, () => tx(ctx, 'equal subspaces: dim range T = dim null T = k', 715, 178, { size: 14, color: K.s }));
        // the bar of 5 dimensions cut in half
        fade(ctx, p.cut, () => {
          ctx.save(); ctx.globalAlpha *= 0.25; ctx.fillStyle = K.bad; ctx.fillRect(bx0, 204, 2.5 * u, 30);
          ctx.fillStyle = K.w; ctx.fillRect(bx0 + 2.5 * u, 204, 2.5 * u, 30); ctx.restore();
          for (let i = 0; i < 5; i++) { ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.4; ctx.strokeRect(bx0 + i * u, 204, u, 30); ctx.restore(); }
          seg(ctx, bx0 + 2.5 * u, 196, bx0 + 2.5 * u, 242, K.hi, { width: 2.4, dash: [4, 3] });
          tx(ctx, 'null T: k', bx0 + 1.25 * u, 254, { size: 14, color: K.bad });
          tx(ctx, 'range T: k', bx0 + 3.75 * u, 254, { size: 14, color: K.w });
          tx(ctx, '5 = dim null T + dim range T = 2k', 715, 284, { size: 15, color: K.s });
        });
        // possible values of 2k on a number line
        fade(ctx, p.par, () => {
          const nx = k => 590 + k * 42, ny = 344;
          seg(ctx, nx(0) - 10, ny, nx(6) + 14, ny, C.GREY_C, { width: 1.6 });
          for (let k = 0; k <= 6; k++) {
            seg(ctx, nx(k), ny - 5, nx(k), ny + 5, C.GREY_C, { width: 1.4 });
            tx(ctx, String(k), nx(k), ny + 18, { size: 13.5, font: 'sans', color: C.GREY_B });
          }
          for (const k of [0, 2, 4, 6]) dot(ctx, nx(k), ny, K.s, 6);
          tx(ctx, '2k for k = 0, 1, 2, 3', nx(3), ny - 22, { size: 13.5, color: K.s });
          cross(ctx, nx(5), ny, 7, K.bad);
          tx(ctx, '5', nx(5), ny - 22, { size: 15, color: K.bad });
          tx(ctx, '2k is even, 5 is odd: k = 5/2 is not an integer', 715, 398, { size: 14, color: K.bad });
          tx(ctx, 'so no T ∈ L(R^{5}) has range T = null T', 715, 424, { size: 14.5, color: K.bad });
          tx(ctx, 'range T = null T needs dim V even', 715, 452, { size: 14.5, color: K.U });
        });
      });
    }, { eA: 1, eB: 0, nul: 0, eq: 0, cut: 0, par: 0 });
    const n = F.note(s, 'Shift first 2 coordinates into slots 3 & 4: T(x_{1}, x_{2}, x_{3}, x_{4}) = (0, 0, x_{1}, x_{2}).');
    s.step('3B.5 Design on R<sup>4</sup>: by 3.21, range T = null T forces dim null T = dim range T = 4 / 2 = 2', t => {
      F.say(t, n, 'Shift first 2 coordinates into slots 3 & 4: T(x_{1}, x_{2}, x_{3}, x_{4}) = (0, 0, x_{1}, x_{2}).');
    });
    s.step('3B.5 Check null T: (0, 0, x<sub>1</sub>, x<sub>2</sub>) = (0,0,0,0) ⇔ x<sub>1</sub> = x<sub>2</sub> = 0 → null T = {(0, 0, x<sub>3</sub>, x<sub>4</sub>) : x<sub>3</sub>, x<sub>4</sub> ∈ R}.', t => {
      t.to(L, { nul: 1 }, { dur: 1.0 });
      F.say(t, n, 'Check range T: {(0, 0, x_{1}, x_{2}) : x_{1}, x_{2} ∈ R} = {(0, 0, a, b) : a, b ∈ R} = null T.');
    });
    s.step('3B.6 Proof of impossibility on R<sup>5</sup>: suppose for contradiction T ∈ L(R<sup>5</sup>) had range T = null T.', t => {
      t.to(L, { eA: 0, eB: 1, eq: 1 }, { dur: 1.0 });
      F.say(t, n, 'Equal subspaces have equal dimensions: dim range T = dim null T.');
    });
    s.step('3B.6 Apply Fundamental Theorem of Linear Maps (3.21) to T : R<sup>5</sup> → R<sup>5</sup>', t => {
      t.to(L, { cut: 1 }, { dur: 1.0 });
      F.say(t, n, '5 = dim R^{5} = dim null T + dim range T = 2 · (dim null T).');
    });
    s.step('3B.6 Parity contradiction: dim null T is a nonnegative integer, so 2·(dim null T) is even and cannot equal 5.', t => {
      t.to(L, { par: 1 }, { dur: 1.0 });
      F.say(t, n, 'Hence no linear operator on any odd-dimensional vector space satisfies range T = null T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3B.9 and 3B.10
  (function () {
    if (!document.getElementById('s-3b9-3b10-pushforward-indep-span')) return;
    const s = new Scene('#s-3b9-3b10-pushforward-indep-span');
    F.title(s, 'Exercises 3B.9-3B.10: injective maps keep independence, every linear map carries spans to spans');
    // 3B.9: T(x, y) = (x + y/2, x/2 + y), det 3/4, injective
    const A = plane({ x: 38, y: 104, w: 180, h: 160, xr: [-1.2, 2.4], yr: [-0.8, 2] });
    const B = plane({ x: 272, y: 104, w: 180, h: 160, xr: [-1.2, 2.4], yr: [-0.8, 2] });
    const v1 = [1.5, 0.5], v2 = [-0.5, 1.2], Tv1 = [1.75, 1.25], Tv2 = [0.1, 0.95];
    // 3B.10: T(x, y) = (x + y, (x + y)/2), range T = span((2, 1))
    const Cq = plane({ x: 506, y: 104, w: 180, h: 160, xr: [-0.6, 2.4], yr: [-0.6, 1.6] });
    const D = plane({ x: 740, y: 104, w: 180, h: 160, xr: [-0.6, 2.9], yr: [-0.6, 1.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3B.9
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 52, 444, 420, { title: '3B.9: T injective, v_{1}, v_{2} independent', color: K.v });
        tx(ctx, 'V', A.x + 4, A.y - 10, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'W', B.x + 4, B.y - 10, { size: 15, color: K.w, align: 'left' });
        A.draw(ctx); B.draw(ctx);
        vec(ctx, A.x + A.w + 4, A.y + 22, B.x - 4, A.y + 22, K.T, { head: 8 });
        tx(ctx, 'T', (A.x + A.w + B.x) / 2, A.y + 8, { size: 15, color: K.T });
        const oA = [A.X(0), A.Y(0)], oB = [B.X(0), B.Y(0)];
        // independence of Tv_1, Tv_2: the parallelogram they span has nonzero area
        fade(ctx, p.ind, () => {
          ctx.save(); ctx.beginPath(); ctx.moveTo(...oB); ctx.lineTo(B.X(Tv1[0]), B.Y(Tv1[1]));
          ctx.lineTo(B.X(Tv1[0] + Tv2[0]), B.Y(Tv1[1] + Tv2[1])); ctx.lineTo(B.X(Tv2[0]), B.Y(Tv2[1])); ctx.closePath();
          ctx.globalAlpha *= 0.22; ctx.fillStyle = K.hi; ctx.fill(); ctx.restore();
        });
        vec(ctx, ...oA, A.X(v1[0]), A.Y(v1[1]), K.v); tx(ctx, 'v_{1}', A.X(v1[0]) + 4, A.Y(v1[1]) + 14, { size: 14, color: K.v, align: 'left' });
        vec(ctx, ...oA, A.X(v2[0]), A.Y(v2[1]), K.v); tx(ctx, 'v_{2}', A.X(v2[0]) - 4, A.Y(v2[1]) - 8, { size: 14, color: K.v, align: 'right' });
        const tc = p.ind > 0.5 ? K.hi : K.w;
        vec(ctx, ...oB, B.X(Tv1[0]), B.Y(Tv1[1]), tc); tx(ctx, 'Tv_{1}', B.X(Tv1[0]) + 4, B.Y(Tv1[1]) - 10, { size: 14, color: tc, align: 'left' });
        vec(ctx, ...oB, B.X(Tv2[0]), B.Y(Tv2[1]), tc); tx(ctx, 'Tv_{2}', B.X(Tv2[0]) - 6, B.Y(Tv2[1]) - 8, { size: 14, color: tc, align: 'right' });
        // null T = {0}: only the origin of V goes to 0
        const nc = p.pull > 0.5 ? K.hi : K.bad;
        dot(ctx, ...oA, nc, 9, { hollow: true });
        tx(ctx, 'null T = {0}', A.X(0.9), A.Y(-0.5), { size: 13.5, color: nc });
        fade(ctx, p.pull, () => bow(ctx, oA[0] + 6, oA[1] + 8, oB[0] - 8, oB[1] + 8, K.hi, { bend: -26, width: 1.8, head: 7 }));
        tx(ctx, 'T(x, y) = (x + y/2, x/2 + y), det = 3/4 ≠ 0', 246, 290, { size: 13.5, color: K.T });
        tx(ctx, 'a_{1}Tv_{1} + a_{2}Tv_{2} = 0', 246, 320, { size: 15, color: K.w });
        fade(ctx, p.pull, () => {
          line(ctx, [['⇒  T(', C.GREY_A], ['a_{1}v_{1} + a_{2}v_{2}', K.v], [') = 0', C.GREY_A]], 246, 348, { size: 15 });
          line(ctx, [['⇒  ', C.GREY_A], ['a_{1}v_{1} + a_{2}v_{2}', K.v], [' ∈ null T = {0}', K.bad]], 246, 376, { size: 15 });
        });
        fade(ctx, p.ind, () => {
          line(ctx, [['⇒  a_{1} = a_{2} = 0:  ', K.s], ['Tv_{1}, Tv_{2} independent', K.hi]], 246, 404, { size: 15 });
          tx(ctx, 'T = 0 instead: Tv_{1} = 0, and a list containing 0 is dependent', 246, 436, { size: 13, font: 'sans', color: K.bad });
        });
      });
      // ---- right: 3B.10
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 492, 52, 444, 420, { title: '3B.10: v_{1}, v_{2}, v_{3} spans V, T arbitrary', color: K.w });
        tx(ctx, 'V', Cq.x + 4, Cq.y - 10, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'W', D.x + 4, D.y - 10, { size: 15, color: K.w, align: 'left' });
        Cq.draw(ctx); D.draw(ctx);
        vec(ctx, Cq.x + Cq.w + 4, Cq.y + 22, D.x - 4, Cq.y + 22, K.T, { head: 8 });
        tx(ctx, 'T', (Cq.x + Cq.w + D.x) / 2, Cq.y + 8, { size: 15, color: K.T });
        const oC = [Cq.X(0), Cq.Y(0)], oD = [D.X(0), D.Y(0)];
        fade(ctx, 0.6, () => spanLine(ctx, D, [2, 1], K.w, { width: 2.6 }));
        tx(ctx, 'range T', D.X(-0.5), D.Y(1.25), { size: 13.5, color: K.w, align: 'left' });
        // v = 1.5 v_1 + 0.5 v_3
        fade(ctx, p.comb, () => {
          vec(ctx, ...oC, Cq.X(1.5), Cq.Y(0), K.s, { width: 2, dash: [5, 4], head: 7 });
          vec(ctx, Cq.X(1.5), Cq.Y(0), Cq.X(2), Cq.Y(0.5), K.s, { width: 2, dash: [5, 4], head: 7 });
          vec(ctx, ...oC, Cq.X(2), Cq.Y(0.5), K.hi, { width: 2.6 });
          tx(ctx, 'v', Cq.X(2) + 4, Cq.Y(0.5) - 10, { size: 15, color: K.hi, align: 'left' });
          dot(ctx, D.X(2.5), D.Y(1.25), K.hi, 6);
          tx(ctx, 'Tv', D.X(2.5) - 2, D.Y(1.25) - 16, { size: 15, color: K.hi });
          bow(ctx, Cq.X(2) + 6, Cq.Y(0.5) - 2, D.X(2.5) - 8, D.Y(1.25) + 2, K.hi, { bend: -12, width: 1.8, head: 7 });
        });
        vec(ctx, ...oC, Cq.X(1), Cq.Y(0), K.v); tx(ctx, 'v_{1}', Cq.X(1), Cq.Y(0) + 15, { size: 14, color: K.v });
        vec(ctx, ...oC, Cq.X(0), Cq.Y(1), K.v); tx(ctx, 'v_{2}', Cq.X(0) - 6, Cq.Y(1), { size: 14, color: K.v, align: 'right' });
        vec(ctx, ...oC, Cq.X(1), Cq.Y(1), K.v); tx(ctx, 'v_{3}', Cq.X(1) + 6, Cq.Y(1) - 8, { size: 14, color: K.v, align: 'left' });
        const tc = p.inc > 0.5 ? K.hi : K.w;
        vec(ctx, ...oD, D.X(2), D.Y(1), tc, { width: 2.4 }); tx(ctx, 'Tv_{3}', D.X(2) + 6, D.Y(1) + 12, { size: 14, color: tc, align: 'left' });
        vec(ctx, ...oD, D.X(1), D.Y(0.5), p.inc > 0.5 ? C.YELLOW_D : C.TEAL_E, { width: 4.2 }); tx(ctx, 'Tv_{1} = Tv_{2}', D.X(1) + 4, D.Y(0.5) + 16, { size: 14, color: tc, align: 'left' });
        tx(ctx, 'T(x, y) = (x + y, (x + y)/2)', 714, 290, { size: 13.5, color: K.T });
        tx(ctx, 'Tv_{1} = Tv_{2} = (1, 0.5),  Tv_{3} = (2, 1)', 714, 316, { size: 14, color: K.w });
        fade(ctx, p.inc, () => tx(ctx, 'each Tv_{k} ∈ range T:  span(Tv_{1}, Tv_{2}, Tv_{3}) ⊆ range T', 714, 344, { size: 13.5, color: K.hi }));
        fade(ctx, p.comb, () => {
          line(ctx, [['v = (2, 0.5) = ', C.GREY_A], ['1.5', K.s], ['v_{1} + ', K.v], ['0.5', K.s], ['v_{3}', K.v]], 714, 374, { size: 14.5 });
          line(ctx, [['Tv = ', C.GREY_A], ['1.5', K.s], ['Tv_{1} + ', K.w], ['0.5', K.s], ['Tv_{3}', K.w], [' = (2.5, 1.25)', C.GREY_A]], 714, 400, { size: 14.5 });
          tx(ctx, 'so range T ⊆ span(Tv_{1}, Tv_{2}, Tv_{3}): the two are equal', 714, 428, { size: 13.5, color: K.hi });
          tx(ctx, 'here range T is a line ≠ W, so this T is not surjective', 714, 454, { size: 13, font: 'sans', color: K.bad });
        });
      });
    }, { eA: 1, eB: 0, pull: 0, ind: 0, inc: 0, comb: 0 });
    const n = F.note(s, 'Suppose a_{1}(Tv_{1}) + ⋯ + a_{n}(Tv_{n}) = 0 in W.');
    s.step('3B.9 Setup: T ∈ L(V, W) is injective (so null T = {0} by 3.15) and v<sub>1</sub>, …, v<sub>n</sub> is independent in V.', t => {
      F.say(t, n, 'Suppose a_{1}(Tv_{1}) + ⋯ + a_{n}(Tv_{n}) = 0 in W.');
    });
    s.step('3B.9 Pull scalars and sum inside T by linearity: T(a<sub>1</sub> v<sub>1</sub> + ⋯ + a<sub>n</sub> v<sub>n</sub>) = 0', t => {
      t.to(L, { pull: 1 }, { dur: 1.0 });
      F.say(t, n, 'Therefore a_{1} v_{1} + ⋯ + a_{n} v_{n} lies in null T = {0}.');
    });
    s.step('3B.9 Independence of v<sub>1</sub>, …, v<sub>n</sub> ∈ V forces a<sub>1</sub> = ⋯ = a<sub>n</sub> = 0 → Tv<sub>1</sub>, …, Tv<sub>n</sub> is independent in W.', t => {
      t.to(L, { ind: 1 }, { dur: 1.0 });
      F.say(t, n, '(Without T injective, T = 0 sends independent v_{1} to 0, which is dependent.)');
    });
    s.step('3B.10 Setup: v<sub>1</sub>, …, v<sub>n</sub> spans V and T ∈ L(V, W) is arbitrary', t => {
      t.to(L, { eA: 0, eB: 1, inc: 1 }, { dur: 1.0 });
      F.say(t, n, 'Inclusion 1: each Tv_{k} lies in range T (subspace of W, 3.18), so span(Tv_{1}, …, Tv_{n}) ≤ range T.');
    });
    s.step('3B.10 Inclusion 2: any w ∈ range T equals Tv = T(sum a<sub>k</sub> v<sub>k</sub>) = sum a<sub>k</sub> (Tv<sub>k</sub>) in span(Tv<sub>1</sub>, …, Tv<sub>n</sub>).', t => {
      t.to(L, { comb: 1 }, { dur: 1.1 });
      F.say(t, n, 'Hence span(Tv_{1}, …, Tv_{n}) = range T (and T is surjective iff Tv_{1}, …, Tv_{n} spans W).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3B.11
  (function () {
    if (!document.getElementById('s-3b11-null-space-complement')) return;
    const s = new Scene('#s-3b11-null-space-complement');
    F.title(s, 'Exercise 3B.11: a complement U of null T, and T maps U onto range T');
    // T(x, y) = (x - y, (x - y)/2): null T = span((1, 1)), U = span((1, 0)), range T = span((2, 1))
    const V = plane({ x: 40, y: 84, w: 412, h: 300, xr: [-1.2, 3.6], yr: [-1.2, 2.4], xlab: 'x', ylab: 'y' });
    const W = plane({ x: 508, y: 84, w: 412, h: 300, xr: [-1.2, 3.2], yr: [-1.2, 2.2], xlab: 'x', ylab: 'y' });
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, 1, () => {
        panel(ctx, 24, 52, 444, 344, { title: 'V = R^{2} = null T ⊕ U', color: K.v });
        V.draw(ctx);
        spanLine(ctx, V, [1, 1], K.bad, { width: 3.4 });
        tx(ctx, 'null T = span((1, 1))', V.X(1.95), V.Y(2.1), { size: 14, color: K.bad, align: 'right' });
        spanLine(ctx, V, [1, 0], K.U, { width: 3.4 });
        tx(ctx, 'U = span((1, 0))', V.X(3.5), V.Y(0) + 18, { size: 14, color: K.U, align: 'right' });
        // U ∩ null T = {0}
        const ic = p.cap > 0.5 ? K.hi : C.WHITE;
        dot(ctx, V.X(0), V.Y(0), ic, 6);
        fade(ctx, p.cap, () => {
          dot(ctx, V.X(0), V.Y(0), K.hi, 11, { hollow: true });
          tx(ctx, 'U ∩ null T = {0}', V.X(-0.15), V.Y(-0.75), { size: 14, color: K.hi, align: 'left' });
        });
        // matching dots on U for the bijection
        fade(ctx, p.bij, () => { for (const a of [-1, 1, 3]) dot(ctx, V.X(a), V.Y(0), K.U, 4.5); });
        // u in U and its image
        fade(ctx, p.sub, () => {
          vec(ctx, V.X(0), V.Y(0), V.X(2), V.Y(0), K.U, { width: 3 });
          tx(ctx, 'u = (2, 0)', V.X(2), V.Y(0) - 14, { size: 14, color: K.U });
        });
        // v = v_0 + u
        fade(ctx, p.dec, () => {
          vec(ctx, V.X(0), V.Y(0), V.X(1), V.Y(1), K.bad, { width: 2.6 });
          tx(ctx, 'v_{0} = (1, 1)', V.X(1) - 8, V.Y(1) - 6, { size: 14, color: K.bad, align: 'right' });
          seg(ctx, V.X(1), V.Y(1), V.X(3), V.Y(1), K.U, { width: 1.6, dash: [5, 4] });
          seg(ctx, V.X(2), V.Y(0), V.X(3), V.Y(1), K.bad, { width: 1.6, dash: [5, 4] });
          vec(ctx, V.X(0), V.Y(0), V.X(3), V.Y(1), K.v, { width: 3 });
          tx(ctx, 'v = (3, 1) = v_{0} + u', V.X(3) - 2, V.Y(1) - 16, { size: 14, color: K.v, align: 'right' });
        });
      });
      fade(ctx, 0.55 + 0.45 * p.eW, () => {
        panel(ctx, 492, 52, 444, 344, { title: 'W = R^{2}:  range T = span((2, 1))', color: K.w });
        W.draw(ctx);
        spanLine(ctx, W, [2, 1], K.w, { width: 3.4 });
        tx(ctx, 'range T', W.X(-1.1), W.Y(-0.9), { size: 14, color: K.w, align: 'left' });
        dot(ctx, W.X(0), W.Y(0), C.WHITE, 6);
        fade(ctx, p.bij, () => {
          for (const a of [-1, 1, 3]) dot(ctx, W.X(a), W.Y(a / 2), K.U, 4.5);
          tx(ctx, 'T(a, 0) = (a, a/2): U → range T is one to one and onto', W.X(1.3), W.Y(-0.85), { size: 13.5, color: K.U });
        });
        fade(ctx, p.sub, () => {
          dot(ctx, W.X(2), W.Y(1), K.hi, 6.5);
          tx(ctx, 'Tu = (2, 1)', W.X(2) + 10, W.Y(1) + 16, { size: 14, color: K.hi, align: 'left' });
        });
        fade(ctx, p.fin, () => tx(ctx, 'w = Tv = Tu', W.X(2) + 10, W.Y(1) - 16, { size: 14, color: K.hi, align: 'left' }));
      });
      // maps from V to W
      fade(ctx, p.sub, () => bow(ctx, V.X(2) + 4, V.Y(0) - 4, W.X(2) - 8, W.Y(1) + 4, K.T, { bend: 40, width: 2.2 }));
      fade(ctx, p.fin, () => {
        bow(ctx, V.X(3) + 4, V.Y(1) - 4, W.X(2) - 6, W.Y(1) - 4, K.v, { bend: -30, width: 2, dash: [6, 4] });
        bow(ctx, V.X(1) + 4, V.Y(1) - 6, W.X(0) - 6, W.Y(0) - 6, K.bad, { bend: -46, width: 1.8, dash: [6, 4] });
        tx(ctx, 'Tv_{0} = 0', W.X(0.15), W.Y(-0.38), { size: 14, color: K.bad, align: 'left' });
      });
      // the four facts
      tx(ctx, 'T(x, y) = (x - y, (x - y)/2):  null T = {x = y},  and U is one complement (Theorem 2.33)', 480, 414, { size: 14, color: K.T });
      fade(ctx, 0.3 + 0.7 * p.sub, () => tx(ctx, 'u ∈ U ⊆ V, so Tu ∈ range T:   {Tu : u ∈ U} ⊆ range T', 480, 440, { size: 14, color: K.w }));
      fade(ctx, 0.3 + 0.7 * p.dec, () => line(ctx, [['Tv = T(', C.GREY_A], ['v_{0}', K.bad], [' + ', C.GREY_A], ['u', K.U], [') = ', C.GREY_A], ['0', K.bad], [' + Tu = Tu:   range T ⊆ {Tu : u ∈ U}', C.GREY_A]], 480, 466, { size: 14 }));
    }, { eW: 0, cap: 0, sub: 0, dec: 0, fin: 0, bij: 0 });
    const n = F.note(s, 'By Theorem 2.33, there exists a subspace U of V such that V = (null T) ⊕ U.');
    s.step('3B.11 Step 1: null T is a subspace of finite-dimensional V (3.13)', t => {
      F.say(t, n, 'By Theorem 2.33, there exists a subspace U of V such that V = (null T) ⊕ U.');
    });
    s.step('3B.11 Step 2: verify U ∩ null T = {0}', t => {
      t.to(L, { cap: 1 }, { dur: 0.9 });
      F.say(t, n, 'Immediate from Theorem 1.46 (two subspaces form a direct sum iff their intersection is {0}).');
    });
    s.step('3B.11 Step 3: verify {Tu : u ∈ U} ⊆ range T', t => {
      t.to(L, { eW: 1, sub: 1 }, { dur: 1.0 });
      F.say(t, n, 'Obvious because every u ∈ U belongs to V, so Tu belongs to range T = {Tv : v ∈ V}.');
    });
    s.step('3B.11 Step 4: verify range T ⊆ {Tu : u ∈ U}', t => {
      t.to(L, { dec: 1 }, { dur: 1.0 });
      F.say(t, n, 'Take any w = Tv in range T (v ∈ V); since V = null T + U, write v = v_{0} + u with v_{0} ∈ null T and u ∈ U.');
    });
    s.step('3B.11 Apply T: w = Tv = T(v<sub>0</sub> + u) = Tv<sub>0</sub> + Tu = 0 + Tu = Tu in {Tu : u ∈ U}', t => {
      t.to(L, { fin: 1, bij: 1 }, { dur: 1.1 });
      F.say(t, n, 'Geometric picture of 3.21: T restricted to U is a bijection from U onto range T.');
    });
    s.done();
  })();
})();
