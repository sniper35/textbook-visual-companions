// A label that would run past the edge of the stage is moved in, so that no part of it is cut off.
import { load, drawn, check, near, finish } from './engine_dom.mjs';
const { Companion, scene } = load();
const put = (props, H = 540, draw, dots = 1) => {
  const s = scene({ height: H });
  if (draw) s.custom(ctx => { draw(ctx); Companion.drawRich(ctx, props.text, props.x, props.y, { size: 20, font: 'sans' }); }); else s.text({ size: 20, font: 'sans', ...props });
  s.canvas.width = 960 * dots; s.step('still', () => {}); s.done(); return drawn(s, s.steps[0].tEnd)[0];
};
// the stand-in canvas makes every character half its size wide: ten characters at 20 are 100 units
const ten = '0123456789';
check(near(put({ x: 870, y: 100, text: ten }).x, 860), 'cut on the right: moved left until it ends at the edge');
check(near(put({ x: -10, y: 100, text: ten }).x, 0), 'cut on the left: moved right');
check(near(put({ x: 100, y: 345, text: 'abc' }, 350).y, 350 - 7.2), 'cut at the bottom: moved up');
check(near(put({ x: 400, y: 100, text: 'abc' }).x, 400) && near(put({ x: 400, y: 100, text: 'abc' }).y, 100), 'a label inside stays where it is');
check(near(put({ x: -1000, y: 100, text: 'abc' }).x, -1000), 'a label parked outside the stage stays outside');
check(near(put({ x: 10, y: 100, text: 'x'.repeat(120) }).x, 10), 'a label wider than the stage is left alone (the gate reports it)');
check(near(put({ x: 890, y: 100, text: ten }).x, 890) && near(put({ x: -30, y: 100, text: ten }).x, -30), 'a label that sticks out by more than 12 stays, so that it never lands on its neighbours (the gate reports it)');
let far = 0; for (let x = -130; x <= 990; x += 0.5) far = Math.max(far, Math.abs(put({ x, y: 100, text: ten }).x - x));
check(far <= 12, `a label sliding across an edge is never moved by more than 12 (${far})`);
check(near(put({ x: 0, y: 0, text: ten }, 540, ctx => ctx.translate(870, 100)).X, 860), 'inside a shifted drawing the place on the stage counts');
check(near(put({ x: 385, y: 50, text: ten }, 540, ctx => ctx.scale(2, 2)).X, 760), 'inside a scaled drawing the drawn size counts');
check(near(put({ x: 0, y: 0, text: ten }, 540, ctx => { ctx.translate(955, 300); ctx.rotate(-Math.PI / 2); }).X, 955), 'a turned label stays');
check(near(put({ x: 0, y: 0, text: ten }, 540, ctx => { ctx.translate(880, 300); ctx.rotate(-0.5); }).X, 880), 'also one that sticks out a little');
check(near(put({ x: 870, y: 100, text: ten }, 540, undefined, 2).X, 1720), 'on a screen with two dots per unit the stage ends at 960 all the same');
finish();
