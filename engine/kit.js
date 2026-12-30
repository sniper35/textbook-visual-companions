/* Textbook visual companions — shared stage pieces built on scene.js.
 * Load after scene.js. Each returns a scene object whose numeric properties animate like any other.
 */
(function () {
  'use strict';
  const { C } = Companion;

  function arrowTo(ctx, x1, y1, x2, y2, color, w = 2.5, hs = 9) {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - Math.cos(ang) * hs * 0.8, y2 - Math.sin(ang) * hs * 0.8); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - hs * Math.cos(ang - 0.45), y2 - hs * Math.sin(ang - 0.45));
    ctx.lineTo(x2 - hs * Math.cos(ang + 0.45), y2 - hs * Math.sin(ang + 0.45)); ctx.closePath(); ctx.fill();
  }

  // An offset ruler along one edge of a grid: `a` cells in one colour, then `b` cells in another, ending in an
  // arrow at the row or column that a + b selects. dir 'h' sits above the grid ('h' + flip: below), 'v' to its left.
  // a, b and opacity are animated like any other property.
  function ruler(s, o) {
    const lab = (f, p) => (typeof f === 'function' ? f(p) : f);
    const sgn = o.flip ? -1 : 1, gap = o.gap || 12;
    return s.custom((ctx, p) => {
      const u = o.unit, A = p.a * u, B = p.b * u, tip = (p.a + p.b) * u + u / 2;
      const seg = (from, len, color, text) => {
        if (len < 1) return;
        ctx.strokeStyle = color; ctx.lineWidth = 4; ctx.lineCap = 'butt'; ctx.beginPath();
        if (o.dir === 'h') { ctx.moveTo(o.x + from + 1.5, o.y); ctx.lineTo(o.x + from + len - 1.5, o.y); }
        else { ctx.moveTo(o.x, o.y + from + 1.5); ctx.lineTo(o.x, o.y + from + len - 1.5); }
        ctx.stroke();
        if (len > u * 0.6 && text) {
          if (o.dir === 'h') Companion.drawRich(ctx, text, o.x + from + len / 2, o.y - sgn * 13, { size: 12.5, font: 'sans', color, align: 'center' });
          else Companion.drawRich(ctx, text, o.x - 8, o.y + from + len / 2, { size: 12.5, font: 'sans', color, align: 'right' });
        }
      };
      seg(0, A, o.colA, lab(o.labA, p)); seg(A, B, o.colB, lab(o.labB, p));
      const ac = o.colArrow || C.WHITE, text = lab(o.labArrow, p);
      if (o.dir === 'h') {
        arrowTo(ctx, o.x + tip, o.y + sgn * 3, o.x + tip, o.y + sgn * gap, ac);
        if (text) Companion.drawRich(ctx, text, o.x + tip, o.y - sgn * 29, { size: 12.5, font: 'sans', color: o.colLab || ac, align: 'center' });
      } else {
        arrowTo(ctx, o.x + 3, o.y + tip, o.x + gap, o.y + tip, ac);
        if (text) Companion.drawRich(ctx, text, o.x - 8, o.y + tip, { size: 12.5, font: 'sans', color: o.colLab || ac, align: 'right' });
      }
    }, { a: o.a || 0, b: o.b || 0, opacity: 0 });
  }

  // An arc that hops along a linear strip from cell i0 to cell i1. `u` draws it progressively.
  function hop(s, o) {
    return s.custom((ctx, p) => {
      const x1 = o.cx(o.i0), x2 = o.cx(o.i1), y = o.y, h = Math.min(58, 18 + (x2 - x1) * 0.12), n = 40;
      const m = Math.max(1, Math.round(n * p.u));
      ctx.strokeStyle = o.color; ctx.lineWidth = 3; ctx.lineCap = 'round'; ctx.beginPath();
      for (let i = 0; i <= m; i++) { const q = i / n, x = x1 + (x2 - x1) * q, yy = y - 4 * h * q * (1 - q); if (i) ctx.lineTo(x, yy); else ctx.moveTo(x, yy); }
      ctx.stroke();
      if (p.u > 0.97) {
        const ang = Math.atan2(4 * h, x2 - x1), hs = 10;
        ctx.fillStyle = o.color; ctx.beginPath(); ctx.moveTo(x2, y + 1);
        ctx.lineTo(x2 - hs * Math.cos(ang - 0.45), y + 1 - hs * Math.sin(ang - 0.45));
        ctx.lineTo(x2 - hs * Math.cos(ang + 0.45), y + 1 - hs * Math.sin(ang + 0.45)); ctx.closePath(); ctx.fill();
      }
      if (p.u > 0.4) {
        ctx.globalAlpha *= Math.min(1, (p.u - 0.4) / 0.3);
        Companion.drawRich(ctx, o.label, (x1 + x2) / 2, y - h - 13, { size: 13, font: 'sans', color: o.color, align: 'center' });
      }
    }, { u: 0, opacity: 0 });
  }

  Object.assign(Companion, { arrowTo, ruler, hop });
})();
