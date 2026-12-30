// Virtual clock: the game only moves when the runner calls __lab.advance(). 60 ticks per game second.
(() => {
  const native = { D: Date, setTimeout: window.setTimeout.bind(window), raf: window.requestAnimationFrame.bind(window) };
  const BASE = 1700000000000; let now = 0, id = 1, timers = new Map(), rafs = new Map(), errors = [];
  let s = (__SEED__ >>> 0) || 1;
  Math.random = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const vnow = () => Math.floor(BASE + now);
  window.Date = new Proxy(native.D, { construct: (T, a, n) => a.length ? new T(...a) : new T(vnow()), apply: () => new native.D(vnow()).toString(),
    get: (T, k) => k === 'now' ? vnow : Reflect.get(T, k) });
  Object.defineProperty(performance, 'now', { value: () => now, configurable: true });
  const run = (f, a) => { try { typeof f === 'string' ? (0, eval)(f) : f(...a); } catch (e) { if (errors.length < 5) errors.push(String(e).slice(0, 200)); } };
  const add = (f, ms, a, every) => { ms = Math.max(0, +ms || 0); timers.set(id, { t: now + (every ? Math.max(4, ms) : ms), f, a, every: every ? Math.max(4, ms) : 0, n: id }); return id++; };
  window.setTimeout = (f, ms, ...a) => add(f, ms, a, false);
  window.setInterval = (f, ms, ...a) => add(f, ms, a, true);
  window.clearTimeout = window.clearInterval = i => { timers.delete(i); };
  window.requestAnimationFrame = window.webkitRequestAnimationFrame = window.mozRequestAnimationFrame = f => { rafs.set(id, f); return id++; };
  window.cancelAnimationFrame = window.webkitCancelAnimationFrame = i => { rafs.delete(i); };
  // Loading happens in real time, so nothing the game can notice may depend on how long it takes.
  // Sound: nothing is played. Every sound is "ready" one tick after the game asks for it, and "ends" on the game's clock. What the
  // browser itself reports about sounds is kept from the game.
  const media = new Set(), M = HTMLMediaElement.prototype, RA = window.Audio, told = new WeakMap();
  const track = m => { media.add(m); return m; };
  window.Audio = function (...a) { const m = track(new RA(...a)); guard(m); return m; }; window.Audio.prototype = RA.prototype;
  const MEDIA = ['loadstart', 'progress', 'suspend', 'loadedmetadata', 'loadeddata', 'canplay', 'canplaythrough', 'durationchange', 'error', 'stalled', 'abort', 'emptied', 'ended', 'timeupdate', 'play', 'playing', 'pause', 'waiting'];
  const quietly = e => { if (e.isTrusted && (e.target instanceof HTMLMediaElement || e.target instanceof HTMLSourceElement)) e.stopImmediatePropagation(); };
  for (const n of MEDIA) addEventListener(n, quietly, true);                        // for sounds that are part of the page
  const guard = m => { if (!m.__guarded) { m.__guarded = true; for (const n of MEDIA) listen.call(m, n, quietly, true); } }, listen = EventTarget.prototype.addEventListener;
  Object.defineProperty(M, 'readyState', { get() { return told.has(this) ? 4 : 0; }, configurable: true }); Object.defineProperty(M, 'error', { get: () => null, configurable: true });
  const source = m => m.getAttribute('src') || m.querySelector('source')?.getAttribute('src') || '';
  const ready = m => { guard(m); const u = source(m); if (!u || told.get(m) === u) return; told.set(m, u); for (const n of ['loadstart', 'loadedmetadata', 'loadeddata', 'canplay', 'canplaythrough']) m.dispatchEvent(new Event(n)); };
  const sounds = () => { for (const m of document.querySelectorAll('audio,video')) media.add(m); for (const m of [...media]) run(ready, [m]); };
  const load = M.load; M.load = function () { track(this); told.delete(this); try { load.call(this); } catch (e) { } };
  M.play = function () { track(this); clearTimeout(this.__end); if (!this.loop) this.__end = setTimeout(() => this.dispatchEvent(new Event('ended')), 1000); return Promise.resolve(); };
  M.pause = function () { clearTimeout(this.__end); };
  // Pictures, data and decoded sound: the game's clock stands still until everything asked for has arrived
  let owed = 0; const pics = new Set(), owe = p => { owed++; const done = () => { owed--; }; Promise.resolve(p).then(done, done); return p; };
  // A picture has arrived when the page has been told so ("load" or "error"): the browser calls it complete a moment earlier
  const landed = e => { pics.delete(e.currentTarget); }, due = i => { pics.add(i); for (const n of ['load', 'error']) listen.call(i, n, landed); };
  const I = HTMLImageElement.prototype, src = Object.getOwnPropertyDescriptor(I, 'src'), put = I.setAttribute;
  Object.defineProperty(I, 'src', { ...src, set(u) { due(this); src.set.call(this, u); } });
  I.setAttribute = function (k, v) { if (/^src$/i.test(k)) due(this); return put.call(this, k, v); };
  const make = document.createElement.bind(document); document.createElement = (t, ...a) => { const e = make(t, ...a); if (/^(audio|video)$/i.test(t)) { track(e); guard(e); } return e; };
  if (window.fetch) { const f = window.fetch.bind(window); window.fetch = (...a) => owe(f(...a)); for (const n of ['json', 'text', 'blob', 'arrayBuffer']) { const b = Response.prototype[n]; Response.prototype[n] = function () { return owe(b.call(this)); }; } }
  const send = XMLHttpRequest.prototype.send; XMLHttpRequest.prototype.send = function (...a) { owed++; let once = () => { once = () => { }; owed--; }; this.addEventListener('loadend', () => once()); try { return send.apply(this, a); } catch (e) { once(); throw e; } };
  for (const C of [window.BaseAudioContext, window.webkitAudioContext]) if (C && C.prototype.decodeAudioData && !C.prototype.__lab) { C.prototype.__lab = true; const d = C.prototype.decodeAudioData; C.prototype.decodeAudioData = function (...a) { const p = d.apply(this, a); return p && p.then ? owe(p) : p; }; Object.defineProperty(C.prototype, 'currentTime', { get: () => now / 1000, configurable: true }); }
  const seen = () => { for (const i of document.images) if (!i.complete && i.loading !== 'lazy') due(i); };      // pictures written into the page as HTML
  const lettering = () => { if (!document.fonts.size) return false; document.body?.offsetHeight; return document.fonts.status === 'loading'; };      // laying out the page is what makes the browser ask for a font
  const coming = () => { seen(); for (const i of [...pics]) if (!i.getAttribute('src')) pics.delete(i); return owed > 0 || lettering() || pics.size > 0; };
  // The blinking line in a text box runs on the real clock: leave it out
  const calm = new CSSStyleSheet(); calm.replaceSync('* { caret-color: transparent !important; }'); document.adoptedStyleSheets = [calm];
  let patience = 6000;                                     // in all, for things that never arrive
  const arrived = async () => { while (coming() && patience > 0) { await new Promise(r => native.setTimeout(r, 5)); patience -= 5; if (!coming()) await new Promise(r => native.setTimeout(r, 5)); } };
  // Everything the page has asked for so far has arrived (or failed), and the page has been told
  const settled = async () => { const quiet = ![...document.images].some(i => !i.complete) && !coming() && document.fonts.status === 'loaded'; await new Promise(r => native.setTimeout(r, quiet ? 15 : 25)); return quiet; };
  const ch = new MessageChannel(); let wake = null; ch.port1.onmessage = () => { const w = wake; wake = null; w && w(); };
  const breathe = () => new Promise(r => { wake = r; ch.port2.postMessage(0); });   // lets promises and loads settle
  const anims = new WeakMap();
  let ended = false;                                       // the browser announces the end of an animation at its next real refresh, and games start things on it
  function css(dt) {                                       // CSS animations and transitions follow the same clock
    for (const a of document.getAnimations()) try {
      if (!anims.has(a)) { a.pause(); a.currentTime = 0; anims.set(a, 0); }
      if (a.playState === 'finished') continue;
      const end = a.effect.getComputedTiming().endTime, t = anims.get(a) + dt; anims.set(a, t);
      if (t >= end) { a.finish(); ended = true; } else a.currentTime = t;
    } catch (e) { }
  }
  function tick() {
    const dt = 1000 / 60, target = now + dt; let guard = 0;
    while (guard++ < 5000) {
      let best = null; for (const x of timers.values()) if (x.t <= target && (!best || x.t < best.t || (x.t === best.t && x.n < best.n))) best = x;
      if (!best) break;
      now = Math.max(now, best.t);
      if (best.every) best.t += best.every; else timers.delete(best.n);
      inTimer = true; run(best.f, best.a); inTimer = false;
    }
    now = target; sounds(); const q = rafs; rafs = new Map(); for (const [i, f] of q) run(f, [now]);
    css(dt);
  }
  // The browser delivers mouse moves, scrolling and resizing at its next real screen refresh. Wait for that refresh, so they
  // always reach the game at the same moment of the game's clock.
  const refresh = () => new Promise(r => { let done = false; const end = () => { if (!done) { done = true; r(); } }; native.raf(() => native.setTimeout(end, 0)); native.setTimeout(end, 250); });
  let place = '0,0,0,0'; const where = () => `${scrollX},${scrollY},${innerWidth},${innerHeight}`;
  let mouse = null, over = null; addEventListener('mousemove', e => { if (e.isTrusted) mouse = [e.clientX, e.clientY]; }, true);
  // Something new under a still mouse lights up when the browser's own timer says so. So the runner stops at that tick and nudges the
  // mouse on the spot, which makes the browser look at once.
  const under = () => mouse && document.elementFromPoint(mouse[0], mouse[1]);
  const shifted = async () => { let stir = false; for (let i = 0; i < 5 && (where() !== place || under() !== over); i++) { stir ||= under() !== over; place = where(); over = under(); await refresh(); css(0); } return stir; };
  const heed = async () => { await refresh(); css(0); const stir = await shifted(); await refresh(); css(0); return stir; };      // after a key or the mouse: let the page finish reacting before the clock moves on
  // Something growing or shrinking is drawn at a sharpness that depends on which sizes the real screen happened to show. Hidden for one
  // refresh just before the photo, it is drawn afresh at the size it has now. Never what is under the mouse: that the game could notice.
  const redraw = async () => {
    const off = [], here = under();
    for (const e of new Set(document.getAnimations().map(a => a.effect?.target))) if (e && !e.contains(here)) {
      const m = new DOMMatrix(getComputedStyle(e).transform); if (Math.abs(Math.hypot(m.a, m.b) - 1) < 1e-6 && Math.abs(Math.hypot(m.c, m.d) - 1) < 1e-6) continue;
      const a = animate.call(e, [{ visibility: 'hidden' }, { visibility: 'hidden' }], { duration: 1000 }); a.pause(); off.push(a);
    }
    if (off.length) { await refresh(); await refresh(); for (const a of off) a.cancel(); await refresh(); }
  }, animate = Element.prototype.animate;
  // Some games load their page again after a win or a loss. How long that takes is real time, so the clock stops the moment the page starts to leave.
  let leaving = false; addEventListener('beforeunload', () => { leaving = true; }, true);
  // links lead out of the game (stores, share buttons): the runner keeps the player inside
  addEventListener('click', e => { const a = e.target.closest && e.target.closest('a[href]'); if (a && !/^(#|javascript:)/i.test(a.getAttribute('href'))) e.preventDefault(); }, true);
  window.open = () => null;
  // For games that repaint the whole screen every tick, painting is skipped except on the tick we photograph. That is only safe for what
  // the game draws once a tick, so drawing from timers and on hidden canvases always happens. If a game still draws less often than every
  // tick, the photo would show an old picture: the first time that happens, skipping is switched off for good.
  // Only pixels are skipped: every line of game code still runs.
  let paint = true, inTimer = false, skipped = 0, drew = 0, always = false;
  if (__LAZY__) {
    const wrap = (P, names) => { for (const m of names) { const f = P[m]; if (f) P[m] = function (...a) { if (paint || inTimer || always || !this.canvas.isConnected) { drew++; return f.apply(this, a); } skipped++; }; } };
    wrap(CanvasRenderingContext2D.prototype, ['drawImage', 'fill', 'stroke', 'fillRect', 'strokeRect', 'clearRect', 'fillText', 'strokeText']);
    for (const G of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) if (G) wrap(G.prototype, ['drawElements', 'drawArrays', 'clear']);
  }
  // Reading a score we were never told about: numbers next to a word like "score", drawn on a canvas or in the page
  const WORDS = 'score|points|pts|kills|coins|money|cash|distance|wave|level|lines|floor', shown = {};
  const note = s => { if (__TEXT__ && String(s).length < 200 && lines.size < 2000) lines.set(String(s).trim(), 1); s = String(s).replace(/\s+/g, ' ').slice(0, 300); let m; const a = new RegExp(`(high|best|top|max)?[ -]*(${WORDS})\\b\\s*[:=#-]?\\s*\\$?(\\d[\\d,]*)`, 'gi'), b = new RegExp(`(\\d[\\d,]*)\\s*(${WORDS})\\b`, 'gi');
    while ((m = a.exec(s))) if (!m[1]) shown[m[2].toLowerCase()] = +m[3].replace(/,/g, ''); while ((m = b.exec(s))) shown[m[2].toLowerCase()] = +m[1].replace(/,/g, ''); };
  const before = new Set(Object.getOwnPropertyNames(window));
  if (__TEXT__) for (const m of ['fillText', 'strokeText']) { const f = CanvasRenderingContext2D.prototype[m]; CanvasRenderingContext2D.prototype[m] = function (...a) { note(a[0]); return f.apply(this, a); }; }
  const lines = new Map();                                // everything the game writes on its canvas, for working out the controls
  const heard = () => [...lines.keys()].slice(0, 400);
  const readText = w => { if (document.body) note(document.body.innerText); return shown[w] ?? null; };
  function scan(names) {                                   // every number we can find that is named like a score
    const out = {}, seen = new Set(), ok = new RegExp(WORDS, 'i'); let n = 0;
    const walk = (o, path, d) => { if (!o || seen.has(o) || n > 6000 || d > 3 || o === window || o instanceof Node) return; seen.add(o);
      for (const k of Object.keys(o).slice(0, 150)) { n++; let v; try { v = o[k]; } catch (e) { continue; } const p = /^[A-Za-z_$][\w$]*$/.test(k) ? `${path}.${k}` : `${path}[${JSON.stringify(k)}]`;
        if (typeof v === 'number' && ok.test(k)) out[p] = v; else if (v && typeof v === 'object') walk(v, p, d + 1); } };
    for (const k of [...Object.getOwnPropertyNames(window).filter(k => !before.has(k) && k !== '__lab'), ...names]) { let v; try { v = (0, eval)(k); } catch (e) { continue; } if (typeof v === 'number' && ok.test(k)) out[k] = v; else if (v && (typeof v === 'object' || typeof v === 'function')) walk(v, k, 0); }
    readText('score'); for (const [w, v] of Object.entries(shown)) out[`__lab.text('${w}')`] = v; return out;
  }
  const watched = {}; let looks = 0;
  const watch = names => { if (looks++ % 3 === 0) for (const [k, v] of Object.entries(scan(names))) if (Number.isFinite(v)) { const w = watched[k]; if (w) w[1] = Math.max(w[1], v); else if (Object.keys(watched).length < 400) watched[k] = [v, v]; } return 0; };
  window.__lab = { mine: false, stay: () => { leaving = false; }, settled, refresh: heed, look: async () => { await refresh(); css(0); }, text: readText, scan, watch, watched, lazy: () => always ? 'off' : 'on', heard: () => [...heard(), ...(document.body?.innerText || '').split('\n').slice(0, 200)], async advance(n, read, last) { let left = 0, stir = false; if (leaving) return { leaving, left: n, errors: [] }; if (coming()) await arrived();      /* what a key or the mouse asked for */ for (let i = 0; i < n; i++) { paint = last !== false && i === n - 1; if (paint) drew = 0; tick(); if (leaving) return { leaving, left: n - 1 - i, errors: errors.splice(0) }; seen(); await breathe(); if (leaving) return { leaving, left: n - 1 - i, errors: errors.splice(0) }; if (coming()) await arrived(); if (ended) { ended = false; await refresh(); } if (await shifted()) { left = n - 1 - i; stir = true; break; } } paint = true; if (last !== false && !left) { if (skipped && !drew) always = true; skipped = 0; }
      if (last !== false && !left) { for (let i = 0; i < 2; i++) { await refresh(); css(0); } await redraw(); }     // things that moved under a still mouse light up now, before the photo. A photo in between (last = 'peek') is taken the same way
      let score = null; if (read) try { score = Number((0, eval)(read)); } catch (e) { }
      return { score: Number.isFinite(score) ? score : null, errors: errors.splice(0), left, stir }; } };
})();
