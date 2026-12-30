/* Navigation shared by every page of every book. Load last, after the book's own book.js.
 *
 * book.js sets window.BOOK = { id, short, title, home: 'index.html', library: '../../index.html',
 *   pages: [[id, file, short label, title, built?], …] }   in book order.
 *
 * On each chapter page this adds: a Home button and a Chapters menu in the top bar; a line above the
 * title (all chapters, previous, next); and a previous / home / next block before the footer. Chapters
 * that are not written yet are listed in the menu without a link.
 *
 * Each link is written as a whole quoted file name ('ch03.html') so a bundler can rewrite it to
 * the page's published address. A published page cannot read its own file name, so the bundle sets
 * window.COMPANION_PAGE.
 *
 * It also turns a code span whose whole text is a file beside the page (data/…, checks/…, code/…, assets/…)
 * into a link to that file, when the page is opened from disk; builds the Contents sidebar from the
 * page's own headings; and colours the code in <pre class="listing" data-lang="py">.
 */
(function () {
  'use strict';
  if (/[?&]only=/.test(location.search)) return;          // figure-only screenshots stay bare
  const BOOK = window.BOOK;

  if (!window.COMPANION_PAGE && location.protocol === 'file:') {   // local files only: a published page has no siblings
    const LOCAL = /^(data|checks|code|assets)\/[\w.+\-\/]+\.\w+$/;
    document.querySelectorAll('code').forEach(c => {
      if (c.closest('a, pre, button, summary, .code, .controls')) return;
      const text = c.textContent.trim();
      if (!LOCAL.test(text)) return;
      const a = document.createElement('a');
      a.className = 'ref'; a.href = text; a.title = 'Open this file';
      c.parentNode.insertBefore(a, c); a.appendChild(c);
    });
  }
  // Preserve bare lowercase Greek letters (φ, μ, λ, σ, π, ε, ...) inside uppercase captions and tags.
  const GREEK_LC = /[\u03b1-\u03c9\u03d1\u03d5\u03f0\u03f1\u03f5]+/g;
  if (typeof document.createTreeWalker === 'function') document.querySelectorAll('figure > figcaption, .note .tag').forEach(root => {
    const w = document.createTreeWalker(root, 4);
    const nodes = [];
    while (w.nextNode()) {
      const tn = w.currentNode;
      if (tn.parentElement && !tn.parentElement.closest('i, sub, sup, code, .keep') && GREEK_LC.test(tn.nodeValue)) {
        GREEK_LC.lastIndex = 0;
        nodes.push(tn);
      }
    }
    nodes.forEach(tn => {
      const frag = document.createDocumentFragment();
      let last = 0, m;
      GREEK_LC.lastIndex = 0;
      while ((m = GREEK_LC.exec(tn.nodeValue)) !== null) {
        if (m.index > last) frag.appendChild(document.createTextNode(tn.nodeValue.slice(last, m.index)));
        const sp = document.createElement('span');
        sp.className = 'keep';
        sp.textContent = m[0];
        frag.appendChild(sp);
        last = m.index + m[0].length;
      }
      if (last < tn.nodeValue.length) frag.appendChild(document.createTextNode(tn.nodeValue.slice(last)));
      tn.parentNode.replaceChild(frag, tn);
    });
  });

  // ---- Contents sidebar --------------------------------------------------------------------------
  // Built from the page itself: every <section id> with an <h2>, its <h3> sub-headings, and its
  // exercises. Pinned at the left on a wide screen; behind a "Contents" button on a narrow one.
  // The entry for the part of the page being read is marked as you scroll.
  (function () {
    const secs = [...document.querySelectorAll('main > section[id]')].filter(sec => sec.querySelector('h2'));
    if (secs.length < 3) return;
    const esc = t => t.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    let html = '';
    secs.forEach(sec => {
      const h2 = sec.querySelector('h2'), tag = h2.querySelector('.sec');
      const first = tag ? tag.textContent.split('·')[0].trim() : '';
      const num = /^[0-9A-Z]+(\.[0-9]+)*$/.test(first) ? first : '';
      const title = [...h2.childNodes].filter(n => n !== tag).map(n => n.textContent).join('').trim();
      html += `<li><a href="#${sec.id}" data-t="${sec.id}"><span class="n">${esc(num)}</span><span>${esc(title)}</span></a>`;
      const subs = [...sec.querySelectorAll(':scope > h3')];
      if (subs.length) {
        html += '<ol class="toc-sub">' + subs.map((h, i) => { if (!h.id) h.id = `${sec.id}-h${i + 1}`; return `<li><a href="#${h.id}" data-t="${h.id}">${esc(h.textContent.trim())}</a></li>`; }).join('') + '</ol>';
      }
      const exs = [...sec.querySelectorAll(':scope > article.ex[id]')];
      if (exs.length) {
        html += '<div class="toc-ex">' + exs.map(x => { const n = x.querySelector('.num'); const label = (n ? n.textContent : x.id).replace(/^Exercises?\s*/i, '').trim(); return `<a href="#${x.id}" data-t="${x.id}" title="${esc(n ? n.textContent : x.id)}">${esc(label)}</a>`; }).join('') + '</div>';
      }
      html += '</li>';
    });
    const aside = document.createElement('aside');
    aside.className = 'toc'; aside.id = 'toc'; aside.setAttribute('aria-label', 'Contents of this page');
    aside.innerHTML = `<div class="toc-in"><p class="toc-h">On this page</p><ol>${html}</ol></div>`;
    document.body.appendChild(aside);
    document.body.classList.add('has-toc');
    const bar = document.querySelector('.topbar-in');
    const btn = document.createElement('button');
    btn.type = 'button'; btn.className = 'toc-btn'; btn.id = 'toc-btn'; btn.setAttribute('aria-controls', 'toc'); btn.setAttribute('aria-expanded', 'false');
    btn.innerHTML = '<span aria-hidden="true">☰</span> Contents';
    if (bar) bar.insertBefore(btn, bar.firstChild);
    const set = open => { document.body.classList.toggle('toc-open', open); btn.setAttribute('aria-expanded', String(open)); };
    btn.addEventListener('click', e => { e.stopPropagation(); set(!document.body.classList.contains('toc-open')); });
    aside.addEventListener('click', e => { if (e.target.closest('a')) set(false); });
    document.addEventListener('click', e => { if (document.body.classList.contains('toc-open') && !aside.contains(e.target)) set(false); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') set(false); });

    const links = [...aside.querySelectorAll('a[data-t]')], targets = links.map(a => document.getElementById(a.dataset.t));
    let queued = false, curKey = '';
    const mark = () => {
      queued = false;
      let sec = -1, sub = -1;
      targets.forEach((t, i) => {
        if (!t || t.getBoundingClientRect().top > 150) return;
        if (t.tagName === 'SECTION') { sec = i; sub = -1; } else sub = i;
      });
      const key = sec + ':' + sub;
      if (key === curKey) return;
      curKey = key;
      links.forEach((a, i) => a.classList.toggle('cur', i === sec || i === sub));
      const show = links[sub >= 0 ? sub : sec];
      if (show && aside.scrollHeight > aside.clientHeight) {                     // keep the marked entry in view inside the sidebar
        const r = show.getBoundingClientRect(), box = aside.getBoundingClientRect();
        if (r.top < box.top + 70 || r.bottom > box.bottom - 30) aside.scrollTop += r.top - box.top - box.height / 3;
      }
    };
    addEventListener('scroll', () => { if (!queued) { queued = true; requestAnimationFrame(mark); } }, { passive: true });
    mark();
  })();

  // ---- Listings: colour the code in <pre class="listing" data-lang="py"> ---------------------------
  if (window.Companion && Companion.highlighter) {
    document.querySelectorAll('pre.listing[data-lang]').forEach(pre => {
      const hi = Companion.highlighter(pre.dataset.lang);
      pre.innerHTML = pre.textContent.replace(/\n$/, '').split('\n').map(hi).join('\n');
    });
  }

  if (!BOOK) return;

  const PAGES = BOOK.pages, HOME = BOOK.home || 'index.html';
  const here = window.COMPANION_PAGE || (location.pathname.split('/').pop() || '').replace(/\.html$/, '');
  const at = PAGES.findIndex(p => p[0] === here);
  if (at < 0) return;                                      // the book's home page, or a page not in the list
  const built = p => p && p[4] !== false;
  let prev = null, next = null;
  for (let i = at - 1; i >= 0; i--) if (built(PAGES[i])) { prev = PAGES[i]; break; }
  for (let i = at + 1; i < PAGES.length; i++) if (built(PAGES[i])) { next = PAGES[i]; break; }

  const el = (tag, attrs, html) => {
    const n = document.createElement(tag);
    for (const k in attrs || {}) n.setAttribute(k, attrs[k]);
    if (html != null) n.innerHTML = html;
    return n;
  };
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
  const link = (p, cls, inner) => `<a class="${cls}" href="${p[1]}">${inner}</a>`;

  // 1. Top bar: Home button and the Chapters menu, before the page's own section links.
  const bar = document.querySelector('.topbar-in');
  if (bar) {
    const home = el('a', { class: 'nav-home', href: HOME, title: 'Book home: every chapter' }, '<span aria-hidden="true">←</span> Home');
    const btn = el('button', { class: 'nav-menu-btn', type: 'button', id: 'nav-menu-btn', 'aria-expanded': 'false', 'aria-controls': 'nav-menu' }, 'Chapters <span aria-hidden="true">▾</span>');
    const menu = el('div', { class: 'nav-menu', id: 'nav-menu', hidden: '' });
    const inner = p => `<span class="n">${p[2]}</span><span>${esc(p[3])}</span>`;
    const item = p => built(p) ? link(p, 'nav-item' + (p[0] === here ? ' cur' : ''), inner(p))
      : `<span class="nav-item todo" title="Not written yet">${inner(p)}</span>`;
    menu.innerHTML =
      `<div class="nav-menu-in"><a class="nav-item nav-item-home" href="${HOME}"><span class="n">←</span><span>${esc(BOOK.title)}: every chapter</span></a>` +
      `<p class="nav-group">The book, in order</p><div class="nav-grid">${PAGES.map(item).join('')}</div></div>`;
    bar.insertBefore(home, bar.firstChild);
    const mark = bar.querySelector('.mark');
    bar.insertBefore(btn, mark ? mark.nextSibling : home.nextSibling);
    bar.parentElement.appendChild(menu);
    const set = open => { menu.hidden = !open; btn.setAttribute('aria-expanded', String(open)); };
    btn.addEventListener('click', e => { e.stopPropagation(); set(menu.hidden); });
    document.addEventListener('click', e => { if (!menu.hidden && !menu.contains(e.target)) set(false); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && !menu.hidden) { set(false); btn.focus(); } });
  }

  // 2. Above the title: where this page sits, and the way out.
  const hero = document.querySelector('header.hero');
  if (hero) {
    const parts = [`<a class="crumb-home" href="${HOME}"><span aria-hidden="true">←</span> All chapters</a>`];
    if (prev) parts.push(link(prev, 'crumb-step', `<span aria-hidden="true">‹</span> ${prev[2]} · ${esc(prev[3])}`));
    if (next) parts.push(link(next, 'crumb-step', `${next[2]} · ${esc(next[3])} <span aria-hidden="true">›</span>`));
    hero.insertBefore(el('nav', { class: 'crumb', 'aria-label': 'Companion pages' }, parts.join('')), hero.firstChild);
  }

  // 3. Before the footer, or at the end of a page without one: previous, home, next.
  const main = document.querySelector('main');
  const foot = document.querySelector('footer.end, main > footer');
  if (foot || main) {
    const card = (p, dir) => p
      ? link(p, 'pager-card ' + dir, `<span class="k">${dir === 'prev' ? '← Previous' : 'Next →'}</span><span class="t">${p[2]} · ${esc(p[3])}</span>`)
      : '<span class="pager-card none"></span>';
    const pager = el('nav', { class: 'pager', 'aria-label': 'Previous and next page' },
      card(prev, 'prev') +
      `<a class="pager-card mid" href="${HOME}"><span class="k">Home</span><span class="t">All chapters</span></a>` +
      card(next, 'next'));
    if (foot) foot.parentElement.insertBefore(pager, foot); else main.appendChild(pager);
  }
})();
