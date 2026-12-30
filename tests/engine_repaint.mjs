// A typeface that arrives late is shown: the engine paints again when the browser has loaded one, not only once at the start.
import { load, drawn, fonts, check, finish } from './engine_dom.mjs';
const { scene } = load();
const s = scene(); s.text({ x: 100, y: 100, text: 'x₁' }); s.step('still', () => {}); s.done(); drawn(s, s.steps[0].tEnd);
s.ctx.log.length = 0; (fonts.on.loadingdone || []).forEach(f => f());
check(s.ctx.log.some(q => q.kind === 'text'), 'a face loaded at the first ₁ of a later step is painted');
finish();
