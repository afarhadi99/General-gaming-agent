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
  // Sound: nothing is played, and a sound "ends" on the game's clock instead of in real time
  const media = new Set(), M = HTMLMediaElement.prototype, RA = window.Audio;
  const track = m => { if (!media.has(m)) media.add(m); return m; };
  window.Audio = function (...a) { return track(new RA(...a)); }; window.Audio.prototype = RA.prototype;
  const make = document.createElement.bind(document); document.createElement = (t, ...a) => { const e = make(t, ...a); if (/^(audio|video)$/i.test(t)) track(e); return e; };
  M.play = function () { track(this); clearTimeout(this.__end); if (!this.loop) this.__end = setTimeout(() => this.dispatchEvent(new Event('ended')), 1000 * (isFinite(this.duration) && this.duration ? this.duration : 1)); return Promise.resolve(); };
  M.pause = function () { clearTimeout(this.__end); };
  // Everything the page has asked for so far has arrived (or failed), and the page has been told
  const settled = async () => { const pics = [...document.images].filter(i => !i.complete), wait = [...media].filter(m => (m.src || m.currentSrc) && m.readyState < 4 && !m.error && m.networkState === 2);
    const quiet = !pics.length && !wait.length && document.fonts.status === 'loaded'; await new Promise(r => native.setTimeout(r, quiet ? 15 : 25)); return quiet; };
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
      run(best.f, best.a);
    }
    now = target; const q = rafs; rafs = new Map(); for (const [i, f] of q) run(f, [now]);
    css(dt);
  }
  // The browser delivers mouse moves, scrolling and resizing at its next real screen refresh. Wait for that refresh, so they
  // always reach the game at the same moment of the game's clock.
  const refresh = () => new Promise(r => { let done = false; const end = () => { if (!done) { done = true; r(); } }; native.raf(() => native.setTimeout(end, 0)); native.setTimeout(end, 250); });
  let place = '0,0,0,0'; const where = () => `${scrollX},${scrollY},${innerWidth},${innerHeight}`;
  const shifted = async () => { for (let i = 0; i < 5 && where() !== place; i++) { place = where(); await refresh(); } };
  // links lead out of the game (stores, share buttons): the runner keeps the player inside
  addEventListener('click', e => { const a = e.target.closest && e.target.closest('a[href]'); if (a && !/^(#|javascript:)/i.test(a.getAttribute('href'))) e.preventDefault(); }, true);
  window.open = () => null;
  // For games that repaint the whole screen every tick, painting is skipped except on the tick we photograph.
  // Only pixels are skipped: every line of game code still runs.
  let paint = true;
  if (__LAZY__) {
    const wrap = (P, names) => { for (const m of names) { const f = P[m]; if (f) P[m] = function (...a) { if (paint) return f.apply(this, a); }; } };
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
  window.__lab = { settled, refresh, text: readText, scan, watch, watched, heard: () => [...heard(), ...(document.body?.innerText || '').split('\n').slice(0, 200)], async advance(n, read, last) { for (let i = 0; i < n; i++) { paint = last !== false && i === n - 1; tick(); await breathe(); if (ended) { ended = false; await refresh(); } await shifted(); } paint = true;
      if (last !== false) for (let i = 0; i < 2; i++) { await refresh(); css(0); }     // things that moved under a still mouse light up now, before the photo
      let score = null; if (read) try { score = Number((0, eval)(read)); } catch (e) { }
      return { score: Number.isFinite(score) ? score : null, errors: errors.splice(0) }; } };
})();
