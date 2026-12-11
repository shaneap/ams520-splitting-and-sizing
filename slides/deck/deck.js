/* Deck modes, chosen by ?mode= in the URL:
 *   (none)     every slide stacked; what prints to final_presentation.pdf
 *   present    the audience window: one slide, scaled to fit, F for full screen
 *   presenter  your window: current and next slide, notes, timer, pace
 *   notes      a printable page per slide: the slide over its notes
 * Windows on the same origin stay in step through a BroadcastChannel, so serve
 * the folder (python slides/build_deck.py --serve) rather than opening the file. */
(() => {
  const mode = new URLSearchParams(location.search).get('mode');
  if (!mode) return;

  const slides = [...document.querySelectorAll('.deck > .slide')];
  const n = slides.length;
  const times = slides.map((s) => Number(s.dataset.time || 0));
  const ends = times.reduce((acc, t) => (acc.push((acc.at(-1) || 0) + t), acc), []);
  const notesOf = (i) => slides[i].querySelector('template.notes')?.innerHTML || '';
  const titleOf = (i) => slides[i].dataset.notesTitle || '';
  const fmt = (s) => { const a = Math.abs(Math.round(s)); return `${Math.floor(a / 60)}:${String(a % 60).padStart(2, '0')}`; };
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

  const head = (title, secs, cls) => { const h = el('div', 'notes-head'); h.append(el('h2', cls, title)); if (secs != null) h.append(el('span', 'notes-time', fmt(secs))); return h; };

  document.body.classList.add(`mode-${mode}`);

  // a slide copy that scales to the width of its box
  function stage(box) {
    const fit = () => {
      const s = box.firstElementChild;
      if (!s) return;
      const k = box.clientWidth / 1280;
      s.style.transform = `scale(${k})`;
      box.style.height = `${720 * k}px`;
    };
    new ResizeObserver(fit).observe(box);
    return (i) => {
      box.replaceChildren();
      if (i >= 0 && i < n) { const c = slides[i].cloneNode(true); c.removeAttribute('aria-label'); box.append(c); }
      fit();
    };
  }

  // ---------------------------------------------------------------- printable notes
  if (mode === 'notes') {
    const wrap = el('div', 'notes-print');
    slides.forEach((s, i) => {
      const page = el('article', 'notes-page');
      const box = el('div', 'notes-page__slide');
      box.append(s.cloneNode(true));
      page.append(box, head(titleOf(i), times[i], 'notes-page__title'), el('div', 'notes-page__notes', notesOf(i)));
      wrap.append(page);
    });
    const qa = document.getElementById('qa');
    if (qa) { const page = el('article', 'notes-page notes-page--qa'); page.append(head('Q&amp;A prep', null, 'notes-page__title'), el('div', 'notes-page__notes', qa.innerHTML)); wrap.append(page); }
    document.body.append(wrap);
    return;
  }

  // ---------------------------------------------------------------- shared position
  let i = Math.min(Math.max(parseInt(location.hash.slice(1), 10) - 1 || 0, 0), n - 1);
  const chan = 'BroadcastChannel' in window ? new BroadcastChannel('splitting-and-sizing-deck') : null;
  const listeners = [];
  function go(j, from) {
    j = Math.min(Math.max(j, 0), n - 1);
    i = j;
    history.replaceState(null, '', `${location.search}#${i + 1}`);
    listeners.forEach((f) => f(i));
    if (!from) {
      chan?.postMessage({ i });
      try { localStorage.setItem('deck-slide', JSON.stringify({ i, t: Date.now() })); } catch (e) { /* storage off */ }
    }
  }
  chan && (chan.onmessage = (e) => go(e.data.i, 'remote'));
  window.addEventListener('storage', (e) => { if (e.key === 'deck-slide' && e.newValue) { try { go(JSON.parse(e.newValue).i, 'remote'); } catch (x) { /* ignore */ } } });

  const extra = {};
  document.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key;
    if (['ArrowRight', 'ArrowDown', 'PageDown', ' ', 'Enter'].includes(k)) { e.preventDefault(); go(i + 1); }
    else if (['ArrowLeft', 'ArrowUp', 'PageUp', 'Backspace'].includes(k)) { e.preventDefault(); go(i - 1); }
    else if (k === 'Home') go(0);
    else if (k === 'End') go(n - 1);
    else if (extra[k.toLowerCase()]) extra[k.toLowerCase()]();
  });

  // ---------------------------------------------------------------- audience window
  if (mode === 'present') {
    const box = el('div', 'present');
    document.body.append(box);
    const fit = () => {
      const s = box.firstElementChild; if (!s) return;
      const k = Math.min(innerWidth / 1280, innerHeight / 720);
      s.style.transform = `translate(-50%, -50%) scale(${k})`;
    };
    listeners.push((j) => { box.replaceChildren(slides[j].cloneNode(true)); fit(); });
    addEventListener('resize', fit);
    box.addEventListener('click', () => go(i + 1));
    extra.f = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());
    go(i, 'init');
    return;
  }

  // ---------------------------------------------------------------- presenter console
  if (mode === 'presenter') {
    const ui = el('div', 'console');
    ui.innerHTML = `
      <header class="console__bar">
        <p class="console__count"><span class="num" data-k="count"></span></p>
        <p class="console__clock"><span class="console__elapsed num" data-k="elapsed">0:00</span>
          <span class="console__pace" data-k="pace">Timer stopped</span></p>
        <div class="console__actions">
          <button type="button" class="btn" data-a="prev">Previous</button>
          <button type="button" class="btn" data-a="next">Next</button>
          <button type="button" class="btn" data-a="timer">Start timer</button>
          <button type="button" class="btn" data-a="reset">Reset</button>
          <button type="button" class="btn" data-a="qa" aria-pressed="false">Q&amp;A prep</button>
          <button type="button" class="btn btn--primary" data-a="open">Open audience window</button>
        </div>
      </header>
      <div class="console__main">
        <section class="console__current" aria-label="Current slide"><div class="stage" data-k="cur"></div></section>
        <aside class="console__side">
          <div class="console__next"><p class="label">Next</p><div class="stage" data-k="next"></div><p class="console__end" data-k="end" hidden>End of the deck</p></div>
          <div class="console__notes" data-k="notes" aria-live="polite"></div>
        </aside>
      </div>
      <p class="console__keys">Arrow keys, Page Up and Page Down, or a clicker move both windows. T starts or pauses the timer, R resets it, Q shows the Q&amp;A prep.</p>`;
    document.body.append(ui);
    const $ = (k) => ui.querySelector(`[data-k="${k}"]`);
    const showCur = stage($('cur')), showNext = stage($('next'));
    let showQA = false;
    const renderNotes = () => {
      const qa = document.getElementById('qa');
      $('notes').innerHTML = showQA && qa
        ? `${head('Q&amp;A prep', null).outerHTML}${qa.innerHTML}`
        : `${head(titleOf(i), times[i]).outerHTML}${notesOf(i)}`;
    };
    listeners.push((j) => {
      showCur(j); showNext(j + 1);
      $('end').hidden = j + 1 < n;
      $('count').textContent = `${j + 1} / ${n}`;
      ui.querySelector('[data-a="prev"]').disabled = j === 0;
      ui.querySelector('[data-a="next"]').disabled = j === n - 1;
      renderNotes(); tick();
    });

    // timer: elapsed time against the pace in the notes
    let started = null, banked = 0;
    const elapsed = () => banked + (started ? (Date.now() - started) / 1000 : 0);
    function tick() {
      const t = elapsed();
      $('elapsed').textContent = fmt(t);
      const pace = $('pace');
      if (!started && t === 0) { pace.textContent = `Timer stopped. Target ${fmt(ends[n - 1])} in all`; pace.className = 'console__pace'; return; }
      const target = ends[i], gap = t - target;
      pace.textContent = `Slide ${i + 1} should end by ${fmt(target)}: ${gap > 0 ? `${fmt(gap)} behind` : `${fmt(gap)} ahead`}${started ? '' : ', paused'}`;
      pace.className = `console__pace${gap > 15 ? ' is-behind' : ''}`;
    }
    setInterval(tick, 500);
    const timerBtn = ui.querySelector('[data-a="timer"]');
    const toggleTimer = () => {
      if (started) { banked = elapsed(); started = null; timerBtn.textContent = 'Resume timer'; }
      else { started = Date.now(); timerBtn.textContent = 'Pause timer'; }
      tick();
    };
    const resetTimer = () => { started = null; banked = 0; timerBtn.textContent = 'Start timer'; tick(); };
    const toggleQA = () => { showQA = !showQA; ui.querySelector('[data-a="qa"]').setAttribute('aria-pressed', String(showQA)); renderNotes(); };
    extra.t = toggleTimer; extra.r = resetTimer; extra.q = toggleQA;
    ui.addEventListener('click', (e) => {
      const a = e.target.closest('button')?.dataset.a;
      if (a === 'prev') go(i - 1);
      else if (a === 'next') { if (!started && elapsed() === 0) toggleTimer(); go(i + 1); }
      else if (a === 'timer') toggleTimer();
      else if (a === 'reset') resetTimer();
      else if (a === 'qa') toggleQA();
      else if (a === 'open') window.open(`?mode=present#${i + 1}`, 'deck-audience');
    });
    go(i, 'init');
  }
})();
