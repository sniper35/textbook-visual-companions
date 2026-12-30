/* Axler, Linear Algebra Done Right 4e, ch05x2 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // Oblique projection of R^3: e_1 toward the viewer (down-left), e_2 to the right, e_3 up.
  function proj3(ox, oy, k) {
    return (x, y, z) => [ox + k * (-0.55 * x + 0.95 * y), oy + k * (0.42 * x + 0.18 * y - z)];
  }
  // A filled polygon (a piece of a plane) with outline.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A labelled row of slots: the picture of a sequence in F^inf.
  function srow(ctx, x, y, lab, vals, o = {}) {
    tx(ctx, lab, x - 10, y + 17, { size: 15, color: o.lc || C.GREY_A, align: 'right' });
    slots(ctx, x, y, vals, Object.assign({ cw: 46, ch: 32, gap: 6, size: 13.5 }, o));
  }
  const SC = (x, k) => x + k * 52 + 23;           // centre of slot k in a row of 46-wide slots

  // ---------------------------------------------------------------- Scene 1: 5A.16-5A.18
  (function () {
    if (!document.getElementById('s-5a16-5a18-bound-and-complexification')) return;
    const s = new Scene('#s-5a16-5a18-bound-and-complexification');
    F.title(s, 'Exercises 5A.16-5A.18: the max-entry bound on |λ|, and eigenvalues of the complexification T_{C}');
    // 5A.16 example: A b = 3 b with b = (1, 2, -1); M = 3, n = 3; eig(A) = {3, 1}
    const A = [['1', '1', '0'], ['1', '3', '1'], ['0', '-1', '1']];
    // 5A.17-5A.18: the two slots of V_C = V x V with V = R^2
    const PR = plane({ x: 490, y: 128, w: 206, h: 186, xr: [-2.4, 2.4], yr: [-1.6, 1.6] });
    const PI = plane({ x: 716, y: 128, w: 206, h: 186, xr: [-2.4, 2.4], yr: [-1.6, 1.6] });
    const NX = v => 244 + v * 18.9;                  // number line for eigenvalues, [-9.5, 9.5]
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5A.16
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 440, 422, { title: '5A.16 example: n = 3,  M = max |A_{j,k}| = 3', color: K.s });
        const my = 104;
        tx(ctx, 'A = M(T)', 121, 91, { size: 14.5, color: K.T });
        tx(ctx, 'b = M(v)', 216, 91, { size: 14.5, color: K.v });
        tx(ctx, 'λb, λ = 3', 292, 91, { size: 14.5, color: K.e });
        matrix(ctx, 64, my, A, { cw: 38, ch: 32, size: 16, bg: r => (r === 1 ? K.hi : null) });
        matrix(ctx, 196, my, [['1'], ['2'], ['-1']], { cw: 40, ch: 32, size: 16, color: () => K.v, bg: r => (r === 1 ? K.s : null) });
        tx(ctx, '=', 254, my + 48, { size: 18 });
        matrix(ctx, 272, my, [['3'], ['6'], ['-3']], { cw: 40, ch: 32, size: 16, color: () => K.e, bg: r => (r === 1 ? K.hi : null) });
        tx(ctx, '|b_{1}| = 1', 332, my + 16, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, '|b_{2}| = 2  (max)', 332, my + 48, { size: 14.5, color: K.s, align: 'left' });
        tx(ctx, '|b_{3}| = 1', 332, my + 80, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'm = 2,  |b_{m}| > 0', 332, my + 108, { size: 14.5, color: K.hi, align: 'left' });
        tx(ctx, 'row m = 2:   λb_{2} = 3 · 2 = 1 · 1 + 3 · 2 + 1 · (-1) = 6', 244, 238, { size: 14.5, color: C.GREY_A });
        // step 2: the triangle-inequality chain as bars, then the bound on a number line
        fade(ctx, p.tri, () => {
          tx(ctx, 'triangle inequality, then |A_{2,k}| ≤ M = 3 and |b_{k}| ≤ |b_{2}| = 2', 244, 266, { size: 13.5, color: C.GREY_B });
          const bx = 240, sc = 11, rows = [
            ['|λ| |b_{2}| = 3 · 2 = 6', 6, K.hi], ['Σ_{k} |A_{2,k}| |b_{k}| = 8', 8, K.T], ['nM |b_{2}| = 3 · 3 · 2 = 18', 18, K.s]];
          rows.forEach(([lab, v, col], i) => {
            const y = 290 + i * 26;
            tx(ctx, lab, bx - 10, y + 7, { size: 14, color: col, align: 'right' });
            ctx.save(); ctx.fillStyle = col; ctx.globalAlpha *= 0.75; ctx.fillRect(bx, y, v * sc * p.tri, 14); ctx.restore();
            if (i > 0) tx(ctx, '≤', 44, y - 6, { size: 15, color: C.GREY_B });
          });
          seg(ctx, bx, 284, bx, 358, C.GREY_C, { width: 1.2 });
          // number line: |λ| ≤ nM = 9, and the eigenvalues 3, 1 of A
          ctx.save(); ctx.fillStyle = K.s; ctx.globalAlpha *= 0.22; ctx.fillRect(NX(-9), 394, NX(9) - NX(-9), 12); ctx.restore();
          seg(ctx, NX(-9.6), 400, NX(9.6), 400, C.GREY_B, { width: 1.5 });
          [-9, -3, 0, 3, 9].forEach(v => { seg(ctx, NX(v), 394, NX(v), 406, C.GREY_B, { width: 1.3 }); tx(ctx, String(v), NX(v), 418, { size: 13, font: 'sans', color: C.GREY_C }); });
          seg(ctx, NX(-9), 388, NX(-9), 412, K.s, { width: 2.5 }); seg(ctx, NX(9), 388, NX(9), 412, K.s, { width: 2.5 });
          dot(ctx, NX(3), 400, K.e, 6); tx(ctx, 'λ = 3', NX(3), 381, { size: 14, color: K.e });
          dot(ctx, NX(1), 400, K.e, 5); tx(ctx, '1', NX(1), 381, { size: 14, color: K.e });
          tx(ctx, 'divide by |b_{2}| = 2:   |λ| = 3 ≤ nM = 9', 244, 446, { size: 15, color: K.s, bold: true });
        });
      });
      // ---- right: 5A.17 and 5A.18
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 476, 50, 460, 422, { title: '5A.17-5A.18: V_{C} = V × V, an element is u + iv', color: K.v });
        tx(ctx, '(a + bi)(u + iv) = (au - bv) + i(av + bu)', 706, 92, { size: 14.5 });
        tx(ctx, 'T_{C}(u + iv) = Tu + iTv', 706, 116, { size: 14.5, color: K.T });
        PR.draw(ctx); PI.draw(ctx);
        tx(ctx, 'real slot: u', PR.x + 2, PR.y - 9, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        tx(ctx, 'imaginary slot: v', PI.x + 2, PI.y - 9, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        const R = (x, y) => [PR.X(x), PR.Y(y)], I = (x, y) => [PI.X(x), PI.Y(y)];
        // 5A.17: T(x, y) = (2x + y, -y), eigenvalue 2 with eigenvector (1, 0)
        fade(ctx, 1 - p.c, () => {
          vec(ctx, ...R(0, 0), ...R(2, 0), K.w, { width: 5 });
          vec(ctx, ...R(0, 0), ...R(1, 0), K.v, { width: 3 });
          tx(ctx, 'u', R(1, 0)[0] - 4, R(1, 0)[1] + 16, { size: 15, color: K.v });
          tx(ctx, 'Tu = 2u', R(2, 0)[0] - 6, R(2, 0)[1] - 16, { size: 14.5, color: K.w });
          fade(ctx, 1 - p.conv, () => { dot(ctx, ...I(0, 0), K.v, 5); tx(ctx, 'v = 0', I(0, 0)[0] + 8, I(0, 0)[1] - 14, { size: 14.5, color: K.v, align: 'left' }); });
          fade(ctx, p.conv, () => {
            vec(ctx, ...I(0, 0), ...I(-2, 0), K.w, { width: 5 });
            vec(ctx, ...I(0, 0), ...I(-1, 0), K.v, { width: 3 });
            tx(ctx, 'v', I(-1, 0)[0] + 4, I(-1, 0)[1] + 16, { size: 15, color: K.v });
            tx(ctx, 'Tv = 2v', I(-2, 0)[0] + 8, I(-2, 0)[1] - 16, { size: 14.5, color: K.w });
          });
          tx(ctx, 'T(x, y) = (2x + y, -y),   u = (1, 0)', 706, 336, { size: 14, color: K.T });
          tx(ctx, '(⇒)  Tu = 2u:   T_{C}(u + i0) = 2u + i0 = 2(u + i0)', 706, 362, { size: 14 });
          fade(ctx, p.conv, () => {
            tx(ctx, '(⇐)  v = (-1, 0):   T_{C}(u + iv) = 2u + i2v = 2(u + iv)', 706, 392, { size: 14 });
            tx(ctx, 'compare slots:  Tu = 2u  and  Tv = 2v', 706, 418, { size: 14 });
            tx(ctx, 'u ≠ 0 or v ≠ 0, so λ = 2 ∈ eig(T)', 706, 446, { size: 14.5, color: K.e });
          });
        });
        // 5A.18: T(x, y) = (x - y, x + y), λ = 1 + i, u = (1, 0), v = (0, -1)
        fade(ctx, p.c, () => {
          vec(ctx, ...R(0, 0), ...R(1, 1), K.w, { width: 3 });
          vec(ctx, ...R(0, 0), ...R(1, 0), K.v, { width: 3 });
          tx(ctx, 'u', R(1, 0)[0] - 4, R(1, 0)[1] + 16, { size: 15, color: K.v });
          tx(ctx, 'Tu = u - v', R(1, 1)[0] + 6, R(1, 1)[1] - 12, { size: 14.5, color: K.w, align: 'left' });
          const f = p.flip, vy = lerp(-1, 1, f);
          fade(ctx, 1 - f, () => {
            vec(ctx, ...I(0, 0), ...I(1, -1), K.w, { width: 3 });
            tx(ctx, 'Tv = u + v', I(1, -1)[0] + 6, I(1, -1)[1] + 12, { size: 14.5, color: K.w, align: 'left' });
          });
          fade(ctx, f, () => {
            vec(ctx, ...I(0, 0), ...I(0, -1), K.v, { width: 1.8, dash: [5, 4], head: 8 });
            vec(ctx, ...I(0, 0), ...I(-1, 1), K.w, { width: 3 });
            tx(ctx, 'T(-v)', I(-1, 1)[0] - 6, I(-1, 1)[1] - 4, { size: 14.5, color: K.w, align: 'right' });
          });
          if (Math.abs(vy) > 0.05) vec(ctx, ...I(0, 0), ...I(0, vy), K.v, { width: 3 });
          tx(ctx, f < 0.5 ? 'v' : '-v', I(0, vy)[0] + 8, I(0, vy)[1] + (vy < 0 ? 4 : -4), { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'T(x, y) = (x - y, x + y),   λ = 1 + i,   a = b = 1', 706, 336, { size: 14, color: K.T });
          tx(ctx, 'u = (1, 0), v = (0, -1):  Tu = au - bv,  Tv = av + bu', 706, 362, { size: 14 });
          fade(ctx, f, () => {
            tx(ctx, 'replace v by -v:  T(-v) = -(av + bu) = (-1, 1)', 706, 392, { size: 14 });
            tx(ctx, 'T_{C}(u - iv) = (u - v) - i(u + v) = (1 - i)(u - iv)', 706, 418, { size: 14 });
            tx(ctx, 'so conj(λ) = 1 - i ∈ eig(T_{C})', 706, 446, { size: 14.5, color: K.e });
          });
        });
      });
    }, { eA: 1, eB: 0, tri: 0, conv: 0, c: 0, flip: 0 });
    const n = F.note(s, 'Row m of M(Tv) = M(T)M(v) reads λ b_{m} = Σ_{k=1}^{n} A_{m,k} b_{k}.');
    s.step('5A.16: Expand eigenvector v = b<sub>1</sub> v<sub>1</sub> + ⋯ + b<sub>n</sub> v<sub>n</sub> ≠ 0; pick index m maximizing |b<sub>m</sub>|, so |b<sub>m</sub>| &gt; 0.', t => {
      F.say(t, n, 'Row m of M(Tv) = M(T)M(v) reads λ b_{m} = Σ_{k=1}^{n} A_{m,k} b_{k}.');
    });
    s.step('5A.16 Triangle inequality: |λ‖b<sub>m</sub>| ≤ Σ<sub>k=1</sub><sup>n</sup> |A<sub>m,k</sub>‖b<sub>k</sub>| ≤ Σ<sub>k=1</sub><sup>n</sup> M |b<sub>m</sub>| = n M |b<sub>m</sub>|, where M = max<sub>j,k</sub> |A<sub>j,k</sub>|.', t => {
      t.to(L, { tri: 1 }, { dur: 1.2 });
      F.say(t, n, 'Dividing by |b_{m}| > 0 gives |λ| ≤ n max_{j,k} |M(T)_{j,k}|.');
    });
    s.step('5A.17 Recall Ex 3B.33: V<sub>C</sub> = u + iv (≅ (u, v) in V<sup>2</sup>) with (a + bi)(u + iv) = (au − bv) + i(av + bu).', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'And T_{C}(u + iv) = Tu + i Tv; if Tu = λ u (u ≠ 0, λ ∈ R), then T_{C}(u + i0) = λ(u + i0).');
    });
    s.step('5A.17 Converse for real λ ∈ R: T<sub>C</sub>(u + iv) = λ(u + iv) means Tu + i Tv = λ u + i λ v.', t => {
      t.to(L, { conv: 1 }, { dur: 1.1 });
      F.say(t, n, 'Equating real and imag slots gives Tu = λ u and Tv = λ v; since u ≠ 0 or v ≠ 0, λ in eig(T).');
    });
    s.step('5A.18 Note on p. 140 print: tests λ ∈ C vs conj(λ) on T<sub>C</sub>', t => {
      t.to(L, { c: 1 }, { dur: 0.9 });
      t.then(0.15);
      t.to(L, { flip: 1 }, { dur: 1.1 });
      F.say(t, n, 'Write λ = a + bi: Tu = au − bv and Tv = av + bu; then T_{C}(u − iv) = conj(λ)(u − iv).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5A.19-5A.21
  (function () {
    if (!document.getElementById('s-5a19-5a21-shifts-and-inverse')) return;
    const s = new Scene('#s-5a19-5a21-shifts-and-inverse');
    F.title(s, 'Exercises 5A.19-5A.21: shifts on F^{∞} with no eigenvalue or every eigenvalue, and the eigenvalues of T^{-1}');
    const X0 = 92;                                    // left edge of every slot row
    const zs = ['z_{1}', 'z_{2}', 'z_{3}', 'z_{4}', 'z_{5}', '..'];
    // stem plot of k -> λ^(k-1) for λ = 1/2 and λ = -3/4
    const PS = plane({ x: 416, y: 300, w: 194, h: 140, xr: [0.4, 6.7], yr: [-1, 1.15], equal: false, grid: false });
    // 5A.21: T(x, y) = (2x, x + y/2), eigenvectors v_1 = (3/2, 1) for 2 and v_2 = (0, 1) for 1/2
    const PV = plane({ x: 650, y: 140, w: 272, h: 170, xr: [-1.6, 3.4], yr: [-0.4, 2.4] });
    const L = F.layer(s, (ctx, p) => {
      // ---- top: forward shift
      fade(ctx, 0.55 + 0.45 * p.eT, () => {
        panel(ctx, 24, 50, 596, 208, { title: '5A.19  forward shift  T(z_{1}, z_{2}, ..) = (0, z_{1}, z_{2}, ..)', color: K.bad });
        const y1 = 84, y2 = 132, y3 = 180;
        fade(ctx, 1 - p.zero, () => srow(ctx, X0, y1, 'z', zs, { color: K.v }));
        fade(ctx, p.zero, () => srow(ctx, X0, y1, 'z', ['0', '0', '0', '0', '0', '..'], { color: K.bad, textColor: K.bad }));
        srow(ctx, X0, y2, 'Tz', ['0', 'z_{1}', 'z_{2}', 'z_{3}', 'z_{4}', '..'], { color: i => (i === 0 ? K.bad : K.w) });
        srow(ctx, X0, y3, 'λz', ['λz_{1}', 'λz_{2}', 'λz_{3}', 'λz_{4}', 'λz_{5}', '..'], { color: i => (i === 0 ? K.bad : K.e), size: 13 });
        for (let k = 0; k < 5; k++) vec(ctx, SC(X0, k), y1 + 33, SC(X0, k + 1) - 4, y2 - 1, K.T, { width: 1.6, head: 7 });
        for (let k = 0; k < 5; k++) {
          const c = k === 0 ? K.bad : C.GREY_B;
          seg(ctx, SC(X0, k) - 3, y2 + 35, SC(X0, k) - 3, y3 - 3, c, { width: 1.6 });
          seg(ctx, SC(X0, k) + 3, y2 + 35, SC(X0, k) + 3, y3 - 3, c, { width: 1.6 });
        }
        tx(ctx, 'Tz = λz, slot by slot:', 412, 92, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        tx(ctx, 'slot 1:  0 = λz_{1}', 412, 116, { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'slot k + 1:  z_{k} = λz_{k+1}', 412, 140, { size: 14, color: C.GREY_A, align: 'left' });
        fade(ctx, p.zero, () => {
          tx(ctx, 'λ = 0:  z_{k} = 0 · z_{k+1} = 0', 412, 170, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'λ ≠ 0:  z_{1} = 0, then', 412, 194, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'z_{k+1} = z_{k}/λ = 0', 470, 216, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, 'only z = (0, 0, ..):  T has no eigenvalue', 322, 240, { size: 14, font: 'sans', color: K.bad, bold: true });
        });
      });
      // ---- bottom: backward shift
      fade(ctx, 0.55 + 0.45 * p.eS, () => {
        panel(ctx, 24, 266, 596, 206, { title: '5A.20  backward shift  S(z_{1}, z_{2}, z_{3}, ..) = (z_{2}, z_{3}, ..)', color: K.e });
        const y1 = 304, y2 = 350, y3 = 396, g = p.geo;
        const geoZ = ['z_{1}', 'λz_{1}', 'λ^{2}z_{1}', 'λ^{3}z_{1}', 'λ^{4}z_{1}', '..'];
        const geoS = ['λz_{1}', 'λ^{2}z_{1}', 'λ^{3}z_{1}', 'λ^{4}z_{1}', 'λ^{5}z_{1}', '..'];
        fade(ctx, 1 - g, () => {
          srow(ctx, X0, y1, 'z', zs, { color: K.v });
          srow(ctx, X0, y2, 'Sz', ['z_{2}', 'z_{3}', 'z_{4}', 'z_{5}', 'z_{6}', '..'], { color: K.w });
          srow(ctx, X0, y3, 'λz', ['λz_{1}', 'λz_{2}', 'λz_{3}', 'λz_{4}', 'λz_{5}', '..'], { color: K.e, size: 13 });
        });
        fade(ctx, g, () => {
          srow(ctx, X0, y1, 'z', geoZ, { color: K.v, size: 12.5 });
          srow(ctx, X0, y2, 'Sz', geoS, { color: K.s, size: 12.5 });
          srow(ctx, X0, y3, 'λz', geoS, { color: K.s, size: 12.5 });
        });
        for (let k = 0; k < 5; k++) vec(ctx, SC(X0, k + 1), y1 + 33, SC(X0, k) + 4, y2 - 1, K.T, { width: 1.6, head: 7 });
        for (let k = 0; k < 5; k++) {
          seg(ctx, SC(X0, k) - 3, y2 + 35, SC(X0, k) - 3, y3 - 3, C.GREY_B, { width: 1.6 });
          seg(ctx, SC(X0, k) + 3, y2 + 35, SC(X0, k) + 3, y3 - 3, C.GREY_B, { width: 1.6 });
        }
        fade(ctx, 1 - g, () => {
          tx(ctx, 'Sz = λz, slot by slot:', 412, 312, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
          tx(ctx, 'z_{k+1} = λz_{k}  (k ≥ 1)', 412, 338, { size: 14, color: C.GREY_A, align: 'left' });
          tx(ctx, '⇒  z_{k} = λ^{k-1}z_{1}', 412, 364, { size: 14, color: K.s, align: 'left' });
          tx(ctx, 'z ≠ 0  ⇔  z_{1} ≠ 0', 412, 390, { size: 14, color: K.v, align: 'left' });
          tx(ctx, 'Sz = λz  ⇔  z_{k+1} = λz_{k} for every k ≥ 1', 245, 452, { size: 14, color: C.GREY_A });
        });
        fade(ctx, g, () => {
          // stems of λ^(k-1)
          seg(ctx, PS.X(0.4), PS.Y(0), PS.X(6.7), PS.Y(0), C.GREY_C, { width: 1.3 });
          seg(ctx, PS.X(0.4), PS.Y(-1), PS.X(0.4), PS.Y(1.1), C.GREY_C, { width: 1.3 });
          tx(ctx, '1', PS.X(0.4) - 6, PS.Y(1), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
          tx(ctx, '-1', PS.X(0.4) - 6, PS.Y(-1), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
          for (let k = 1; k <= 6; k++) {
            const a = Math.pow(0.5, k - 1), b = Math.pow(-0.75, k - 1), xa = PS.X(k - 0.13), xb = PS.X(k + 0.13);
            seg(ctx, xa, PS.Y(0), xa, PS.Y(a), K.e, { width: 2 }); dot(ctx, xa, PS.Y(a), K.e, 4.5);
            seg(ctx, xb, PS.Y(0), xb, PS.Y(b), C.MAROON_A, { width: 2 }); dot(ctx, xb, PS.Y(b), C.MAROON_A, 4.5, { hollow: true });
          }
          tx(ctx, 'z_{k} = λ^{k-1}:', 572, 314, { size: 13.5, color: C.GREY_B });
          tx(ctx, '• λ = 1/2    ∘ λ = -3/4', 514, 458, { size: 13.5, color: K.e });
          tx(ctx, 'every λ ∈ F:  z = z_{1}(1, λ, λ^{2}, λ^{3}, ..)', 245, 452, { size: 14, color: K.s });
        });
      });
      // ---- right: 5A.21
      fade(ctx, 0.55 + 0.45 * p.eI, () => {
        panel(ctx, 636, 50, 300, 422, { title: '5A.21  invertible T and T^{-1}', color: K.T });
        tx(ctx, 'T =', 700, 104, { size: 16, color: K.T, align: 'right' });
        matrix(ctx, 708, 80, [['2', '0'], ['1', '1/2']], { cw: 36, ch: 24, size: 15 });
        tx(ctx, 'T^{-1} =', 846, 104, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 854, 80, [['1/2', '0'], ['-1', '2']], { cw: 34, ch: 24, size: 14 });
        PV.draw(ctx);
        const P = (x, y) => [PV.X(x), PV.Y(y)];
        clipP(ctx, PV, () => {
          seg(ctx, ...P(-0.6, -0.4), ...P(3.6, 2.4), K.U, { width: 1.6, dash: [6, 5] });
          seg(ctx, ...P(0, -0.4), ...P(0, 2.4), K.U, { width: 1.6, dash: [6, 5] });
        });
        const u = p.grow;
        // T v teal (solid), T^{-1} v white (dashed); the longer arrow of each pair is drawn first
        vec(ctx, ...P(0, 0), ...P(3, 2), K.w, { width: 2.6, u });
        vec(ctx, ...P(0, 0), ...P(0, 2), C.WHITE, { width: 2.2, dash: [6, 4], u });
        vec(ctx, ...P(0, 0), ...P(1.5, 1), K.v, { width: 3.2 });
        vec(ctx, ...P(0, 0), ...P(0, 1), K.v, { width: 3.2 });
        fade(ctx, u, () => {
          vec(ctx, ...P(0, 0), ...P(0.75, 0.5), C.WHITE, { width: 2.2, dash: [4, 3], head: 8 });
          vec(ctx, ...P(0, 0), ...P(0, 0.5), K.w, { width: 2.6, head: 8 });
          tx(ctx, 'Tv_{1}', P(3, 2)[0] - 2, P(3, 2)[1] + 20, { size: 14, color: K.w });
          tx(ctx, 'T^{-1}v_{2}', P(0, 2)[0] - 8, P(0, 2)[1] + 4, { size: 14, color: C.WHITE, align: 'right' });
          tx(ctx, 'T^{-1}v_{1}', P(0.75, 0.5)[0] + 10, P(0.75, 0.5)[1] + 10, { size: 13.5, color: C.WHITE, align: 'left' });
          tx(ctx, 'Tv_{2}', P(0, 0.5)[0] - 8, P(0, 0.5)[1] + 2, { size: 13.5, color: K.w, align: 'right' });
        });
        tx(ctx, 'v_{1}', P(1.5, 1)[0] + 10, P(1.5, 1)[1] + 12, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v_{2}', P(0, 1)[0] - 8, P(0, 1)[1] + 2, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'v_{1} = (3/2, 1),   v_{2} = (0, 1)', 786, 330, { size: 14, color: K.v });
        fade(ctx, u, () => {
          tx(ctx, 'Tv_{1} = 2v_{1},   T^{-1}v_{1} = (1/2)v_{1}', 786, 356, { size: 14 });
          tx(ctx, 'Tv_{2} = (1/2)v_{2},   T^{-1}v_{2} = 2v_{2}', 786, 380, { size: 14 });
          tx(ctx, 'same eigenvectors, λ ↔ 1/λ', 786, 410, { size: 14.5, font: 'sans', color: K.e });
          tx(ctx, 'null T = null T^{-1} = {0}:  0 ∉ eig', 786, 440, { size: 14, color: K.bad });
        });
      });
    }, { eT: 1, eS: 0, eI: 0, zero: 0, geo: 0, grow: 0 });
    const n = F.note(s, 'Slot 1 gives 0 = λ z_{1}, and slot k + 1 gives z_{k} = λ z_{k+1} for every k ≥ 1.');
    s.step('5A.19 Forward shift T(z<sub>1</sub>, z<sub>2</sub>, …) = (0, z<sub>1</sub>, z<sub>2</sub>, …): suppose Tz = λ z', t => {
      F.say(t, n, 'Slot 1 gives 0 = λ z_{1}, and slot k + 1 gives z_{k} = λ z_{k+1} for every k ≥ 1.');
    });
    s.step('5A.19 Split on λ: if λ = 0, z<sub>k</sub> = 0·z<sub>k+1</sub> = 0 for all k; if λ ≠ 0, 0 = λ z<sub>1</sub> forces z<sub>1</sub> = 0, then z<sub>k+1</sub> = z<sub>k</sub> / λ = 0 by induction.', t => {
      t.to(L, { zero: 1 }, { dur: 1.2 });
      F.say(t, n, 'In both cases z = (0, 0, …), so no nonzero eigenvector exists.');
    });
    s.step('5A.20 Backward shift S(z<sub>1</sub>, z<sub>2</sub>, z<sub>3</sub>, …) = (z<sub>2</sub>, z<sub>3</sub>, …): Sz = λ z means z<sub>k+1</sub> = λ z<sub>k</sub> for all k ≥ 1.', t => {
      t.to(L, { eT: 0, eS: 1 }, { dur: 1 });
      F.say(t, n, 'By induction z_{k} = λ^{k−1} z_{1} for all k ≥ 1; z ≠ 0 iff z_{1} ≠ 0.');
    });
    s.step('5A.20 Thus every λ ∈ F is an eigenvalue of S (no conflict with 5.12, which needs finite dimension, while F<sup>∞</sup> is infinite-dimensional).', t => {
      t.to(L, { geo: 1 }, { dur: 1.2 });
      F.say(t, n, 'Eigenvectors for λ are {z_{1}(1, λ, λ^{2}, λ^{3}, …) : z_{1} ∈ F, z_{1} ≠ 0}.');
    });
    s.step('5A.21 T invertible ⇒ 0 is not an eigenvalue of T or T<sup>−1</sup> (null T = null T<sup>−1</sup> = {0})', t => {
      t.to(L, { eS: 0, eI: 1 }, { dur: 0.9 });
      t.then();
      t.to(L, { grow: 1 }, { dur: 1.3 });
      F.say(t, n, 'For λ ≠ 0 and v ≠ 0: Tv = λ v ⇔ v = λ T^{−1}v ⇔ T^{−1}v = (1/λ)v.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5A.22-5A.24
  (function () {
    if (!document.getElementById('s-5a22-5a24-cycles-products-stochastic')) return;
    const s = new Scene('#s-5a22-5a24-cycles-products-stochastic');
    F.title(s, 'Exercises 5A.22-5A.24: a two-cycle gives 3 or -3, eig(ST) = eig(TS), and row or column sums equal to 1');
    // 5A.22 case 1: T(x, y) = (3y, 3x), u = e_1, w = e_2; case 2: T = -3I, w = -u
    const P1 = plane({ x: 40, y: 100, w: 264, h: 162, xr: [-0.5, 3.6], yr: [-0.5, 3.6] });
    const P2 = plane({ x: 40, y: 316, w: 264, h: 74, xr: [-3.6, 1.6], yr: [-0.7, 0.7] });
    // 5A.23: S = [[0, 1], [0, 0]], T = [[0, 0], [1, 0]], ST = diag(1, 0), TS = diag(0, 1)
    const PQ = plane({ x: 360, y: 152, w: 240, h: 150, xr: [-0.5, 1.6], yr: [-0.5, 1.6] });
    // 5A.24: rows of A sum to 1; B = A^t has columns summing to 1 and B(10, 14, 9) = (10, 14, 9)
    const A = [['0.5', '0.2', '0.3'], ['0.1', '0.6', '0.3'], ['0.4', '0.4', '0.2']];
    const B = [['0.5', '0.1', '0.4'], ['0.2', '0.6', '0.4'], ['0.3', '0.3', '0.2']];
    const L = F.layer(s, (ctx, p) => {
      // ---- 5A.22
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 296, 422, { title: '5A.22  Tu = 3w,  Tw = 3u', color: K.e });
        tx(ctx, 'case 1:  T(x, y) = (3y, 3x)', 172, 84, { size: 14, color: K.T });
        P1.draw(ctx);
        const Q = (x, y) => [P1.X(x), P1.Y(y)];
        clipP(ctx, P1, () => seg(ctx, ...Q(-0.5, -0.5), ...Q(3.6, 3.6), K.U, { width: 1.6, dash: [6, 5] }));
        vec(ctx, ...Q(0, 0), ...Q(0, 3), K.w, { width: 2.6 });
        vec(ctx, ...Q(0, 0), ...Q(3, 0), K.w, { width: 2.6 });
        vec(ctx, ...Q(0, 0), ...Q(3, 3), K.hi, { width: 2.6 });
        vec(ctx, ...Q(0, 0), ...Q(1, 0), K.v, { width: 3.2 });
        vec(ctx, ...Q(0, 0), ...Q(0, 1), K.v, { width: 3.2 });
        vec(ctx, ...Q(0, 0), ...Q(1, 1), K.hi, { width: 3.6 });
        tx(ctx, 'u', Q(1, 0)[0], Q(1, 0)[1] + 15, { size: 15, color: K.v });
        tx(ctx, 'w', Q(0, 1)[0] - 8, Q(0, 1)[1] + 2, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Tu = 3w', Q(0, 3)[0] + 8, Q(0, 3)[1] + 6, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'Tw = 3u', Q(3, 0)[0] - 2, Q(3, 0)[1] - 14, { size: 14, color: K.w });
        tx(ctx, 'u + w', Q(1, 1)[0] + 8, Q(1, 1)[1] + 8, { size: 14, color: K.hi, align: 'left' });
        tx(ctx, 'T(u + w)', Q(3, 3)[0] + 8, Q(3, 3)[1] + 6, { size: 14, color: K.hi, align: 'left' });
        tx(ctx, 'u + w ≠ 0  ⇒  3 ∈ eig(T)', 172, 282, { size: 14.5, color: K.e });
        fade(ctx, 0.15 + 0.85 * p.c2, () => {
          tx(ctx, 'case 2:  u + w = 0, e.g. T = -3I', 172, 306, { size: 14, color: K.T });
          P2.draw(ctx);
          const R = (x, y) => [P2.X(x), P2.Y(y)];
          vec(ctx, ...R(0, 0), ...R(-3, 0), K.w, { width: 5 });
          vec(ctx, ...R(0, 0), ...R(-1, 0), K.v, { width: 3 });
          vec(ctx, ...R(0, 0), ...R(1, 0), K.v, { width: 3 });
          dot(ctx, ...R(0, 0), K.bad, 4.5);
          tx(ctx, 'u', R(1, 0)[0], R(1, 0)[1] - 14, { size: 15, color: K.v });
          tx(ctx, 'w = -u', R(-1, 0)[0], R(-1, 0)[1] - 14, { size: 14, color: K.v });
          tx(ctx, 'Tu = -3u', R(-2, 0)[0], R(-2, 0)[1] + 16, { size: 14, color: K.w });
          tx(ctx, 'u + w = 0', R(0, 0)[0] + 4, R(0, 0)[1] + 16, { size: 14, color: K.bad });
          tx(ctx, 'Tu = 3w = 3(-u) = -3u,  u ≠ 0', 172, 410, { size: 14 });
          tx(ctx, '⇒  -3 ∈ eig(T)', 172, 434, { size: 14.5, color: K.e });
          tx(ctx, 'either way 3 or -3 is an eigenvalue', 172, 458, { size: 14, font: 'sans', color: K.s });
        });
      });
      // ---- 5A.23
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 332, 50, 296, 422, { title: '5A.23  eig(ST) = eig(TS)', color: K.T });
        const mats = [['S', [['0', '1'], ['0', '0']]], ['T', [['0', '0'], ['1', '0']]], ['ST', [['1', '0'], ['0', '0']]], ['TS', [['0', '0'], ['0', '1']]]];
        mats.forEach(([lab, m], i) => {
          const cx = 369 + i * 74;
          tx(ctx, lab, cx, 84, { size: 15, color: K.T });
          matrix(ctx, cx - 24, 96, m, { cw: 24, ch: 24, size: 14, bg: (r, c) => (i >= 2 && m[r][c] === '1' ? K.e : null) });
        });
        PQ.draw(ctx);
        const Q = (x, y) => [PQ.X(x), PQ.Y(y)];
        fade(ctx, p.zero, () => {
          seg(ctx, ...Q(0, -0.5), ...Q(0, 1.6), K.bad, { width: 2.4, dash: [6, 5] });
          seg(ctx, ...Q(-0.5, 0), ...Q(1.6, 0), K.bad, { width: 2.4, dash: [6, 5] });
          tx(ctx, 'null ST', Q(0, 1.5)[0] + 8, Q(0, 1.5)[1], { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, 'null TS', Q(1.55, 0)[0], Q(1.55, 0)[1] - 13, { size: 13.5, color: K.bad, align: 'right' });
        });
        vec(ctx, ...Q(0, 0), ...Q(1, 0), K.v, { width: 3.2 });
        tx(ctx, 'v = e_{1}', Q(1, 0)[0], Q(1, 0)[1] + 16, { size: 14.5, color: K.v });
        fade(ctx, p.push, () => {
          bow(ctx, Q(1, 0)[0] - 4, Q(1, 0)[1] - 8, Q(0, 1)[0] + 8, Q(0, 1)[1] + 2, K.T, { bend: -26, u: p.push, width: 2 });
          tx(ctx, 'T', Q(0.68, 0.68)[0], Q(0.68, 0.68)[1], { size: 15, color: K.T });
          vec(ctx, ...Q(0, 0), ...Q(0, 1), K.w, { width: 3.2, u: p.push });
          tx(ctx, 'Tv = e_{2}', Q(0, 1)[0] - 8, Q(0, 1)[1] + 2, { size: 14.5, color: K.w, align: 'right' });
        });
        tx(ctx, 'λ = 1:  (ST)e_{1} = e_{1},   Te_{1} = e_{2} ≠ 0', 480, 322, { size: 14 });
        fade(ctx, p.push, () => {
          tx(ctx, '(TS)e_{2} = e_{2}:  same λ, eigenvector Tv', 480, 346, { size: 14, color: K.w });
        });
        fade(ctx, p.zero, () => {
          tx(ctx, 'λ = 0:  ST e_{2} = 0  and  TS e_{1} = 0', 480, 372, { size: 14, color: K.bad });
          tx(ctx, 'S, T not invertible, so neither are ST, TS', 480, 394, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'dim V < ∞ is needed: on F^{∞} take the', 480, 421, { size: 13, font: 'sans', color: C.GREY_B });
          tx(ctx, 'backward shift S_{b}, forward shift T_{f}:', 480, 440, { size: 13, font: 'sans', color: C.GREY_B });
          tx(ctx, 'S_{b}T_{f} = I, yet T_{f}S_{b}(1, 0, 0, ..) = 0', 480, 459, { size: 13.5, color: C.GREY_B });
        });
      });
      // ---- 5A.24
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 640, 50, 296, 422, { title: '5A.24  rows or columns summing to 1', color: K.s });
        const sw = p.sweep, rowOn = r => sw >= 1 || (sw > 0 && Math.floor(sw * 3) === r);
        tx(ctx, 'A', 720, 84, { size: 15, color: K.T });
        tx(ctx, 'e', 807, 84, { size: 15, color: K.v });
        tx(ctx, 'Ae = e', 876, 84, { size: 15, color: K.s });
        matrix(ctx, 660, 96, A, { cw: 40, ch: 28, size: 14, bg: r => (rowOn(r) ? K.s : null) });
        matrix(ctx, 792, 96, [['1'], ['1'], ['1']], { cw: 30, ch: 28, size: 14, color: () => K.v });
        tx(ctx, '=', 838, 138, { size: 17 });
        matrix(ctx, 852, 96, [['1'], ['1'], ['1']], { cw: 30, ch: 28, size: 14, color: () => K.s, bg: r => (rowOn(r) ? K.s : null) });
        tx(ctx, 'entry j of Ae = A_{j,1} + A_{j,2} + A_{j,3} = 1', 788, 200, { size: 13.5 });
        tx(ctx, '(a)  e ≠ 0 and Ae = e:  1 ∈ eig(T)', 788, 224, { size: 14, color: K.s });
        tx(ctx, 'B = A^{t}: every column sums to 1', 788, 254, { size: 14, color: K.T });
        matrix(ctx, 728, 266, B, { cw: 40, ch: 28, size: 14, bg: () => (sw >= 1 ? K.s : null) });
        for (let c = 0; c < 3; c++) {
          seg(ctx, 734 + c * 40, 355, 762 + c * 40, 355, K.s, { width: 1.6 });
          tx(ctx, '1', 748 + c * 40, 368, { size: 14, color: K.s });
        }
        tx(ctx, '(b)  M(T\') = B^{t} = A has row sums 1 (3.132)', 788, 394, { size: 13.5 });
        tx(ctx, '1 ∈ eig(T\') = eig(T)  (Ex 5A.15)', 788, 418, { size: 14, color: K.s });
        tx(ctx, 'here B(10, 14, 9)^{t} = (10, 14, 9)^{t}', 788, 446, { size: 14, color: K.e });
      });
    }, { eA: 1, eB: 0, eC: 0, c2: 0, push: 0, zero: 0, sweep: 0 });
    const n = F.note(s, 'Case 1: if u + w ≠ 0, then u + w is an eigenvector of T for eigenvalue 3.');
    s.step('5A.22 Test candidate vector u + w: T(u + w) = Tu + Tw = 3w + 3u = 3(u + w)', t => {
      F.say(t, n, 'Case 1: if u + w ≠ 0, then u + w is an eigenvector of T for eigenvalue 3.');
    });
    s.step('5A.22 Case 2: if u + w = 0, then w = −u, so Tu = 3w = 3(−u) = −3u with u ≠ 0', t => {
      t.to(L, { c2: 1 }, { dur: 1.1 });
      F.say(t, n, 'Then u itself is an eigenvector of T for eigenvalue −3 → in all cases, 3 or −3 is an eigenvalue of T.');
    });
    s.step('5A.23 Nonzero λ ≠ 0 (valid in any dimension): if (ST)v = λ v with v ≠ 0, note Tv ≠ 0, since otherwise λ v = S(Tv) = 0.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      t.then();
      t.to(L, { push: 1 }, { dur: 1.3 });
      F.say(t, n, 'Apply T: (TS)(Tv) = T((ST)v) = T(λ v) = λ(Tv) → Tv is a λ-eigenvector of TS.');
    });
    s.step('5A.23 Zero eigenvalue λ = 0 (requires dim V &lt; ∞): 0 in eig(ST) ⇔ ST not invertible (5.7).', t => {
      t.to(L, { zero: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Ex 3D.11, ST not inv ⇔ S or T not inv ⇔ TS not inv ⇔ 0 in eig(TS).');
    });
    s.step('5A.24(a) Row sums = 1: for e = (1, 1, …, 1)<sup>t</sup> ≠ 0, entry j of Ae is Σ<sub>k=1</sub><sup>n</sup> A<sub>j,k</sub> = 1, so Ae = e and 1 is an eigenvalue.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 0.9 });
      t.then();
      t.to(L, { sweep: 1 }, { dur: 1.8, ease: 'linear' });
      F.say(t, n, "5A.24(b) Column sums = 1: row sums of A^{t} = M(T′) (3.132) equal 1 ⇒ 1 in eig(T′) = eig(T) (Ex 5A.15).");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5A.25-5A.27
  (function () {
    if (!document.getElementById('s-5a25-5a27-scalar-operator-rigidity')) return;
    const s = new Scene('#s-5a25-5a27-scalar-operator-rigidity');
    F.title(s, 'Exercises 5A.25-5A.27: eigenvectors u, w, u + w share one eigenvalue, and universal invariance forces T = cI');
    // 5A.25 attempt with a ≠ b: T = diag(2, 3/2), u = e_1, w = e_2
    const PA = plane({ x: 40, y: 82, w: 268, h: 196, xr: [-0.4, 2.6], yr: [-0.4, 1.9] });
    // 5A.26: T = cI with c = 3/2
    const PB = plane({ x: 350, y: 82, w: 262, h: 222, xr: [-1.8, 1.8], yr: [-1.6, 1.6] });
    const vs = [[0.8, 0], [0.2, 0.7], [1, 0.7], [-0.6, 0], [-0.5, 0.55], [-0.45, -0.6], [0.35, -0.75], [0.75, -0.4]];
    // 5A.27: n = 3, k = 2, basis v = e_3, u_1 = e_1, u_2 = e_2
    const Q3 = proj3(787, 240, 78);
    const L = F.layer(s, (ctx, p) => {
      // ---- 5A.25
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 300, 422, { title: '5A.25  u, w, u + w all eigenvectors', color: K.e });
        PA.draw(ctx);
        const Q = (x, y) => [PA.X(x), PA.Y(y)];
        clipP(ctx, PA, () => seg(ctx, ...Q(-0.4, -0.4), ...Q(1.9, 1.9), K.U, { width: 1.8, dash: [6, 5] }));
        tx(ctx, 'span(u + w)', Q(1.6, 1.6)[0] - 8, Q(1.6, 1.6)[1] - 6, { size: 13.5, color: K.U, align: 'right' });
        seg(ctx, ...Q(2, 0), ...Q(2, 1.5), K.w, { width: 1.4, dash: [4, 4] });
        seg(ctx, ...Q(0, 1.5), ...Q(2, 1.5), K.w, { width: 1.4, dash: [4, 4] });
        vec(ctx, ...Q(0, 0), ...Q(2, 0), K.w, { width: 4.4 });
        vec(ctx, ...Q(0, 0), ...Q(0, 1.5), K.w, { width: 4.4 });
        vec(ctx, ...Q(0, 0), ...Q(1, 0), K.v, { width: 3 });
        vec(ctx, ...Q(0, 0), ...Q(0, 1), K.v, { width: 3 });
        vec(ctx, ...Q(0, 0), ...Q(1, 1), K.v, { width: 3 });
        vec(ctx, ...Q(0, 0), ...Q(2, 1.5), K.bad, { width: 3 });
        tx(ctx, 'u', Q(1, 0)[0] - 2, Q(1, 0)[1] + 15, { size: 15, color: K.v });
        tx(ctx, 'Tu = au', Q(2, 0)[0] - 2, Q(2, 0)[1] + 15, { size: 14, color: K.w });
        tx(ctx, 'w', Q(0, 1)[0] - 8, Q(0, 1)[1] + 2, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'Tw = bw', Q(0, 1.5)[0] + 6, Q(0, 1.5)[1] - 12, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'u + w', Q(1, 1)[0] - 8, Q(1, 1)[1] - 10, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'T(u + w)', Q(2, 1.5)[0] + 6, Q(2, 1.5)[1] + 2, { size: 14, color: K.bad, align: 'left' });
        tx(ctx, 'a = 2, b = 3/2:  T(u + w) = (2, 3/2) is off', 174, 296, { size: 13.5, color: K.bad });
        tx(ctx, 'the line span(u + w), so no c works', 174, 318, { size: 13.5, color: K.bad });
        tx(ctx, 'au + bw = c(u + w)  ⇒', 174, 348, { size: 14 });
        tx(ctx, '(a - c)u + (b - c)w = 0', 174, 372, { size: 14.5, color: K.hi });
        fade(ctx, p.contra, () => {
          tx(ctx, 'a ≠ b: u, w independent (5.11), so', 174, 404, { size: 14 });
          tx(ctx, 'a - c = 0 = b - c, a = b: contradiction', 174, 428, { size: 14, color: K.bad });
          tx(ctx, 'hence a = b = c', 174, 454, { size: 15, color: K.s, bold: true });
        });
      });
      // ---- 5A.26
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 336, 50, 290, 422, { title: '5A.26  every v ≠ 0 an eigenvector', color: K.v });
        PB.draw(ctx);
        const Q = (x, y) => [PB.X(x), PB.Y(y)], g = lerp(1, 1.5, p.grow);
        vs.forEach(([x, y], i) => {
          const main = i < 4;
          fade(ctx, main ? 1 : 0.55, () => {
            if (p.grow > 0.01) vec(ctx, ...Q(0, 0), ...Q(g * x, g * y), K.w, { width: 4.4 });
            vec(ctx, ...Q(0, 0), ...Q(x, y), K.v, { width: main ? 3 : 2.2 });
          });
        });
        tx(ctx, 'u', Q(0.8, 0)[0] - 4, Q(0.8, 0)[1] + 15, { size: 15, color: K.v });
        tx(ctx, 'w', Q(0.2, 0.7)[0] - 8, Q(0.2, 0.7)[1] - 6, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'u + w', Q(1, 0.7)[0] + 8, Q(1, 0.7)[1] + 4, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'αu', Q(-0.6, 0)[0], Q(-0.6, 0)[1] + 15, { size: 14, color: K.v });
        tx(ctx, 'Tu = cu; take any w ≠ 0:', 481, 322, { size: 14 });
        tx(ctx, 'w = αu:  Tw = α(cu) = cw', 481, 346, { size: 14 });
        tx(ctx, 'u, w independent: u + w ≠ 0 is an', 481, 372, { size: 14 });
        tx(ctx, 'eigenvector, so Tw = cw (5A.25)', 481, 394, { size: 14 });
        tx(ctx, 'one scalar c for every v:  T = cI', 481, 426, { size: 14.5, color: K.s, bold: true });
        tx(ctx, 'picture: c = 3/2, teal arrows Tv = cv', 481, 452, { size: 13, font: 'sans', color: C.GREY_B });
      });
      // ---- 5A.27
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 638, 50, 298, 422, { title: '5A.27  n = 3, k = 2', color: K.U });
        const pl = p.planes, o = Q3(0, 0, 0);
        fade(ctx, 0.12 + 0.88 * pl, () => {
          poly(ctx, [Q3(0, -1.2, -1), Q3(0, 1.2, -1), Q3(0, 1.2, 1.1), Q3(0, -1.2, 1.1)], K.U, { fa: 0.16 });
          poly(ctx, [Q3(-1.2, 0, -1), Q3(1.2, 0, -1), Q3(1.2, 0, 1.1), Q3(-1.2, 0, 1.1)], C.PURPLE, { fa: 0.2 });
        });
        fade(ctx, pl, () => {
          tx(ctx, 'U_{1}', Q3(0, 1.2, 1.1)[0] - 14, Q3(0, 1.2, 1.1)[1] + 14, { size: 15, color: K.U });
          tx(ctx, 'U_{2}', Q3(1.2, 0, -1)[0] - 18, Q3(1.2, 0, -1)[1] - 10, { size: 15, color: C.PURPLE });
          seg(ctx, ...Q3(0, 0, -1.25), ...Q3(0, 0, 1.4), K.hi, { width: 3.4 });
          tx(ctx, 'span(v)', Q3(0, 0, 1.4)[0] + 8, Q3(0, 0, 1.4)[1] + 2, { size: 14, color: K.hi, align: 'left' });
        });
        vec(ctx, ...o, ...Q3(0, 0, 1), K.v, { width: 3.2 });
        vec(ctx, ...o, ...Q3(1, 0, 0), K.v, { width: 2.6 });
        vec(ctx, ...o, ...Q3(0, 1, 0), K.v, { width: 2.6 });
        tx(ctx, 'v', Q3(0, 0, 1)[0] - 10, Q3(0, 0, 1)[1] + 2, { size: 16, color: K.v, align: 'right' });
        tx(ctx, 'u_{1}', Q3(1, 0, 0)[0] - 8, Q3(1, 0, 0)[1] + 8, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'u_{2}', Q3(0, 1, 0)[0] + 6, Q3(0, 1, 0)[1] + 12, { size: 15, color: K.v, align: 'left' });
        fade(ctx, 1 - pl, () => {
          tx(ctx, 'basis v, u_{1}, u_{2} of V', 787, 390, { size: 14 });
          tx(ctx, 'k - 1 = 1 ≤ n - 2 = 1', 787, 414, { size: 14, color: K.s });
          tx(ctx, 'k = 1: span(v) itself is invariant', 787, 440, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, pl, () => {
          tx(ctx, 'U_{1} = span(v, u_{2}),  U_{2} = span(v, u_{1})', 787, 386, { size: 14, color: K.U });
          tx(ctx, 'both have dim k = 2, so both are invariant', 787, 408, { size: 13.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'U_{1} ∩ U_{2} = span(v) is invariant (5A.3)', 787, 432, { size: 14, color: K.hi });
          tx(ctx, 'Tv ∈ span(v) for all v:  T = cI (5A.26)', 787, 456, { size: 14, color: K.s });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, contra: 0, grow: 0, planes: 0 });
    const n = F.note(s, 'Expanding gives a u + b w = c u + c w ⇒ (a − c)u + (b − c)w = 0.');
    s.step('5A.25 Suppose Tu = a u, Tw = b w, and T(u + w) = c(u + w) with a ≠ b', t => {
      F.say(t, n, 'Expanding gives a u + b w = c u + c w ⇒ (a − c)u + (b − c)w = 0.');
    });
    s.step('5A.25 If a ≠ b, Theorem 5.11 says u, w is linearly independent ⇒ a − c = 0 and b − c = 0, so a = b, a contradiction.', t => {
      t.to(L, { contra: 1 }, { dur: 1.1 });
      F.say(t, n, 'Therefore u and w must correspond to the exact same eigenvalue.');
    });
    s.step('5A.26 Fix u ≠ 0 with Tu = c u (if V = {0}, T = 0·I trivially); take any w ≠ 0 in V', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.9 });
      t.then();
      t.to(L, { grow: 1 }, { dur: 1.3 });
      F.say(t, n, 'If w = α u, Tw = α(cu) = cw; if u, w are independent, u + w ≠ 0 is an eigenvector, so Tw = cw by 5A.25.');
    });
    s.step('5A.27 Let n = dim V and 1 ≤ k ≤ n − 1: fix any v ≠ 0 and extend it to a basis v, u<sub>1</sub>, …, u<sub>n−1</sub> of V.', t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 1 });
      F.say(t, n, 'If k = 1, span(v) has dim 1 so Tv in span(v) directly; if k ≥ 2, note n − 2 ≥ k − 1 ≥ 1.');
    });
    s.step('5A.27 For each j ∈ {1, …, n-1}, pick k − 1 vectors S<sub>j</sub> ⊆ {u<sub>1</sub>, …, u<sub>n−1</sub>} ∖ {u<sub>j</sub>} and set U<sub>j</sub> = span({v} ∪ S<sub>j</sub>).', t => {
      t.to(L, { planes: 1 }, { dur: 1.3 });
      F.say(t, n, 'Each U_{j} (dim k) is T-invariant, so bigcap_{j=1}^{n−1} U_{j} = span(v) is too (5A.3); then 5A.26 gives T = cI.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5A.28-5A.29
  (function () {
    if (!document.getElementById('s-5a28-5a29-rank-cap-and-r3-solve')) return;
    const s = new Scene('#s-5a28-5a29-rank-cap-and-r3-solve');
    F.title(s, 'Exercises 5A.28-5A.29: at most 1 + dim range T distinct eigenvalues, and solving Tx - 9x = (-4, 5, √7)');
    // 5A.28 example: T(x, y, z) = (2x, -y, 0); range T = xy-plane, null T = z-axis
    const Q3 = proj3(250, 215, 75);
    const NX = v => 556 + (v + 14) * 15;              // number line [-14, 10]
    const r7 = Math.sqrt(7);
    const L = F.layer(s, (ctx, p) => {
      // ---- 5A.28
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 500, 422, { title: '5A.28 example on R^{3}:  T(x, y, z) = (2x, -y, 0)', color: K.T });
        const o = Q3(0, 0, 0);
        poly(ctx, [Q3(-0.6, -1.4, 0), Q3(2.3, -1.4, 0), Q3(2.3, 1.6, 0), Q3(-0.6, 1.6, 0)], K.w, { fa: 0.13 });
        tx(ctx, 'range T', Q3(-0.6, 1.6, 0)[0] - 30, Q3(-0.6, 1.6, 0)[1] + 18, { size: 14.5, color: K.w });
        seg(ctx, ...Q3(0, 0, -0.9), ...Q3(0, 0, 1.55), K.bad, { width: 2, dash: [6, 5] });
        tx(ctx, 'null T', Q3(0, 0, 1.55)[0] + 8, Q3(0, 0, 1.55)[1] + 4, { size: 14, color: K.bad, align: 'left' });
        // v_1 = e_1, eigenvalue 2
        vec(ctx, ...o, ...Q3(2, 0, 0), K.w, { width: 4.6 });
        vec(ctx, ...o, ...Q3(1, 0, 0), K.v, { width: 3 });
        vec(ctx, ...o, ...Q3(0.5, 0, 0), C.WHITE, { width: 2, head: 8 });
        tx(ctx, 'Tv_{1} = 2v_{1}', Q3(2, 0, 0)[0] - 10, Q3(2, 0, 0)[1] - 12, { size: 14, color: K.w, align: 'right' });
        tx(ctx, 'v_{1}', Q3(1, 0, 0)[0] - 10, Q3(1, 0, 0)[1] - 2, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'v_{1} = T(v_{1}/2) ∈ range T   (white arrow: v_{1}/2)', 200, 352, { size: 14.5, color: K.w });
        // v_2 = e_2, eigenvalue -1
        fade(ctx, p.two, () => {
          vec(ctx, ...o, ...Q3(0, -1, 0), K.w, { width: 3 });
          vec(ctx, ...o, ...Q3(0, 1, 0), K.v, { width: 3 });
          tx(ctx, 'v_{2}', Q3(0, 1, 0)[0] + 4, Q3(0, 1, 0)[1] - 12, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'Tv_{2} = -v_{2}', 150, 168, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'λ_{1} = 2, λ_{2} = -1:  v_{1}, v_{2} independent (5.11)', 200, 380, { size: 14 });
          tx(ctx, 'inside range T, so m ≤ dim range T = 2', 200, 404, { size: 14, color: K.w });
        });
        fade(ctx, p.cnt, () => {
          vec(ctx, ...o, ...Q3(0, 0, 1), K.bad, { width: 3 });
          tx(ctx, 'Te_{3} = 0', Q3(0, 0, 1)[0] - 8, Q3(0, 0, 1)[1], { size: 14, color: K.bad, align: 'right' });
          tx(ctx, '+ eigenvalue 0:  at most 1 + dim range T = 3', 200, 434, { size: 14.5, color: K.s });
          tx(ctx, 'rank 1, e.g. the all-ones 3 × 3 matrix: eig = {3, 0}', 200, 458, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        // the count of distinct eigenvalues
        tx(ctx, 'distinct eigenvalues', 456, 92, { size: 13.5, font: 'sans', color: C.GREY_B });
        slots(ctx, 402, 106, ['2'], { cw: 50, ch: 32, color: K.e, size: 15 });
        fade(ctx, p.two, () => slots(ctx, 402, 144, ['-1'], { cw: 50, ch: 32, color: K.e, size: 15 }));
        fade(ctx, p.cnt, () => slots(ctx, 402, 196, ['0'], { cw: 50, ch: 32, color: K.bad, textColor: K.bad, size: 15 }));
        fade(ctx, 0.3 + 0.7 * p.two, () => {
          seg(ctx, 460, 108, 460, 174, K.w, { width: 2 });
          tx(ctx, '≤ 2', 468, 141, { size: 14, color: K.w, align: 'left' });
        });
        fade(ctx, p.cnt, () => {
          tx(ctx, '+1', 468, 212, { size: 14, color: K.bad, align: 'left' });
          tx(ctx, '≤ 1 + dim range T', 456, 250, { size: 13.5, color: K.s });
        });
      });
      // ---- 5A.29
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 536, 50, 400, 422, { title: '5A.29  T ∈ L(R^{3}) with eigenvalues -4, 5, √7', color: K.e });
        const line = (y, lab, col, ly) => {
          seg(ctx, NX(-14), y, NX(10), y, C.GREY_B, { width: 1.5 });
          for (let v = -12; v <= 9; v += 3) seg(ctx, NX(v), y - 4, NX(v), y + 4, C.GREY_C, { width: 1.2 });
          tx(ctx, lab, ly ? 916 : 556, ly ? y + 18 : y - 22, { size: 14, color: col, align: ly ? 'right' : 'left' });
        };
        // eigenvalues of T, labels above the line
        line(140, 'eig(T)', K.e, false);
        [-4, 5, r7].forEach((v, i) => {
          dot(ctx, NX(v), 140, K.e, 6);
          tx(ctx, ['-4', '5', '√7'][i], NX(v), 122, { size: 14, color: K.e });
        });
        dot(ctx, NX(0), 140, C.GREY_C, 3);
        tx(ctx, '0', NX(0), 122, { size: 13, font: 'sans', color: C.GREY_C });
        dot(ctx, NX(9), 140, C.GREY_B, 6, { hollow: true });
        tx(ctx, '9', NX(9), 122, { size: 14, color: C.GREY_B });
        fade(ctx, p.shift, () => cross(ctx, NX(9), 140, 8, K.bad));
        // eigenvalues of T - 9I: every eigenvalue moves 9 to the left
        fade(ctx, p.shift, () => {
          line(222, 'eig(T - 9I)', K.T, true);
          [-4, 5, r7].forEach(v => {
            vec(ctx, NX(v), 147, NX(v - 9), 215, K.T, { width: 1.6, dash: [5, 4], head: 8, u: p.shift });
            dot(ctx, NX(v - 9), 222, K.e, 6);
          });
          tx(ctx, '-13', NX(-13), 240, { size: 14, color: K.e });
          tx(ctx, '√7 - 9', NX(r7 - 9), 240, { size: 14, color: K.e });
          tx(ctx, '-4', NX(-4), 240, { size: 14, color: K.e });
          dot(ctx, NX(0), 222, K.s, 6, { hollow: true });
          tx(ctx, '0 ∉', NX(0), 240, { size: 14, color: K.s });
          tx(ctx, 'shift by -9', 812, 186, { size: 13.5, font: 'sans', color: K.T, align: 'left' });
        });
        tx(ctx, '3 distinct eigenvalues fill dim R^{3} = 3 (5.12)', 736, 274, { size: 13.5, color: C.GREY_A });
        slots(ctx, 652, 288, ['-4', '5', '√7'], { cw: 52, ch: 32, gap: 8, color: K.e, size: 15 });
        tx(ctx, 'no slot left:  9 ∉ eig(T)', 736, 342, { size: 14.5, color: K.bad });
        fade(ctx, p.shift, () => {
          tx(ctx, '0 ∉ eig(T - 9I): injective, so surjective (5.7)', 736, 372, { size: 13.5, color: K.T });
          tx(ctx, 'some x ∈ R^{3} has Tx - 9x = (-4, 5, √7)', 736, 396, { size: 14, color: K.w });
          tx(ctx, 'e.g. T = diag(-4, 5, √7):', 736, 426, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'x = (4/13, -5/4, √7/(√7 - 9))', 736, 450, { size: 14, color: K.v });
        });
      });
    }, { eA: 1, eB: 0, two: 0, cnt: 0, shift: 0 });
    const n = F.note(s, 'Then v = (1/λ)(Tv) = T((1/λ)v) belongs to the subspace range T.');
    s.step('5A.28 Key observation: let λ ≠ 0 be an eigenvalue of T with eigenvector v ≠ 0 (Tv = λ v).', t => {
      F.say(t, n, 'Then v = (1/λ)(Tv) = T((1/λ)v) belongs to the subspace range T.');
    });
    s.step('5A.28 Let λ<sub>1</sub>, …, λ<sub>m</sub> be all distinct nonzero eigenvalues of T, with eigenvectors v<sub>1</sub>, …, v<sub>m</sub>.', t => {
      t.to(L, { two: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Theorem 5.11, v_{1}, …, v_{m} is linearly independent inside range T, so m ≤ dim range T.');
    });
    s.step('5A.28 Since 0 can contribute at most one additional eigenvalue, T has at most 1 + dim range T distinct eigenvalues.', t => {
      t.to(L, { cnt: 1 }, { dur: 1.1 });
      F.say(t, n, '(Strictly sharpens 5.12 whenever dim range T ≤ dim V − 2; e.g. a rank-1 operator has at most 2 eigenvalues.)');
    });
    s.step('5A.29 Given T ∈ L(R<sup>3</sup>) has eigenvalues −4, 5, and √(7): that is already 3 distinct eigenvalues on a 3-dimensional space.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'Because dim R^{3} = 3, Theorem 5.12 implies T can have no other eigenvalues.');
    });
    s.step('5A.29 In particular, 9 ∉ {−4, 5, √(7)} is not an eigenvalue of T', t => {
      t.to(L, { shift: 1 }, { dur: 1.4 });
      F.say(t, n, 'By Theorem 5.7 (a) ⇔ (c), T − 9I is surjective onto R^{3} → exists x ∈ R^{3} with Tx − 9x = (−4, 5, √(7)).');
    });
    s.done();
  })();
})();
