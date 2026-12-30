"""Endless runners seen from the side: something runs by itself, the world rushes past, and we jump, duck and drop at the right moment.

  look      what differs from the usual colour of its row is a thing. The one that keeps its place while the rest goes by, and rises when
            we press jump, is us. The others are followed from the edge of the screen, which gives the speed of the world and of each of them
  physics   how high we are at every moment after a press: eight numbers, fitted to all heights seen so far. Short and long presses and
            the fast fall with the down key are part of it, so a few practice jumps on open ground teach them
  plan      for every 1/60 s of the next two seconds we know which heights are blocked. A table filled backwards from the horizon holds the
            best that can still be done from standing on the ground at each moment, so a jump is judged with everything that follows its landing

All work is counted in steps, never timed."""
import re
import cv2, numpy as np
from skills import Skill

SLOT, SUB, N = .05, 3, 40                                  # a key slot in seconds, model ticks in it, slots we look ahead
TICK, J = SLOT / SUB, N * SUB
AIR = 28 * SUB                                             # the longest jump we can plan, in ticks

# ---- physics --------------------------------------------------------------------------------------------------------------------
class Jump:
    """Height after a press, in screen heights. While the key is held (at least lo, at most hi seconds) gravity is g * soft; then the speed
    is cut to cut, and gravity is g. The down key sets the speed to -down and makes gravity fall times as strong."""
    NAMES = ("v", "g", "soft", "lo", "hi", "cut", "down", "fall", "late")
    LOW, HIGH = np.array([.4, 1.0, 0., .0, .05, .05, .1, 1., .0]), np.array([4., 14., 1., .3, .6, 4., 5., 8., .05])
    FIRST = np.array([1.7, 5.5, 1., .05, .2, 2., .5, 3., .008]); TRUST = 1e-6
    def __init__(self):
        self.p = self.FIRST.copy(); self.data = []; self.n = self.odd = 0; self.err = .1; self.rng = np.random.default_rng(1)
        self.pop = self.LOW + self.rng.random((40, 9)) * (np.minimum(self.HIGH, 3 * self.FIRST + .02) - self.LOW); self.pop[0] = self.p
    @staticmethod
    def height(P, t, hold, drop):
        """P: parameters, one row per guess. t, hold, drop: seconds since the press, one per sample. Returns guesses x samples."""
        v, g, soft, lo, hi, cut, down, fall, late = (P[:, i:i + 1] for i in range(9)); t = np.maximum(t[None] - late, 0)
        h = np.clip(hold[None], lo, np.maximum(lo, hi)); a = np.minimum(t, h); y = v * a - g * soft * a * a / 2
        u = np.maximum(np.minimum(t, drop[None]) - h, 0); vh = np.minimum(v - g * soft * h, cut); y = y + vh * u - g * u * u / 2
        w = np.maximum(t - np.maximum(drop[None], h), 0); return y - down * w - g * fall * w * w / 2
    def add(self, t, hold, drop, y):
        if len(self.data) > 12 and self.err < .02 and abs(max(0, y) - max(0, self.height(self.p[None], np.array([t]), np.array([hold]), np.array([drop]))[0, 0])) > .1 and self.odd < 4: self.odd += 1; return      # that was no jump of ours
        self.odd = 0; self.data = self.data[-79:] + [(t, hold, drop, y)]; self.n += 1
    def loss(self, Q):
        m = self.height(Q, self.D[:, 0], self.D[:, 1], self.D[:, 2]); y = self.D[:, 3]; e = np.minimum(np.where(y < 0, np.maximum(m, 0), np.abs(m - y)), .12); return (e ** 2 * self.w).sum(1) + self.TRUST * (np.log((Q + .1) / (self.FIRST + .1)) ** 2).sum(1)
    def fit(self, rounds=24):
        """Forty guesses that learn from each other (differential evolution). New sightings weigh more, because some games jump higher as
        they speed up. A negative height only says that we had landed."""
        if len(self.data) < 4: return
        self.D = np.array(self.data); w = .98 ** np.arange(len(self.data))[::-1]; self.w = w / w.sum(); r, P = self.rng, self.pop; n = len(P); S = self.loss(P)
        for _ in range(rounds):
            best = P[S.argmin()]; a, b = P[r.integers(0, n, n)], P[r.integers(0, n, n)]; f = r.uniform(.3, .9, (n, 1)); lead = np.where(r.random((n, 1)) < .5, best, P); Q = np.where(r.random(P.shape) < .7, lead + f * (a - b) + r.normal(0, .004, P.shape) * (self.HIGH - self.LOW), P); Q = np.clip(Q, self.LOW, self.HIGH); s = self.loss(Q); ok = s < S; P[ok], S[ok] = Q[ok], s[ok]
        i = int(S.argmin()); self.p = P[i].copy(); self.err = float(np.sqrt((np.minimum(np.where(self.D[:, 3] < 0, np.maximum(self.height(self.p[None], *self.D[:, :3].T)[0], 0), np.abs(self.height(self.p[None], *self.D[:, :3].T)[0] - self.D[:, 3])), .12) ** 2 * self.w).sum()))
    def path(self, holds, drops):
        """Heights for each (hold, drop) in slots, at ticks 1, 2, ... after the press."""
        T = np.arange(1, AIR + 1) * TICK; n = len(holds); t = np.tile(T, n); h = np.repeat(np.array(holds) * SLOT, AIR); d = np.repeat(np.array(drops) * SLOT, AIR)
        return self.height(self.p[None], t, h, d)[0].reshape(n, AIR)

# ---- things that come --------------------------------------------------------------------------------------------------------------
class Thing:
    __slots__ = ("x", "w", "top", "bot", "t", "n", "v", "seen", "x0", "t0", "hue", "area", "y")
    def __init__(s, x, top, bot, t, hue, area): s.x, s.top, s.bot, s.t, s.n, s.v, s.seen, s.x0, s.t0, s.hue, s.area = x, top, bot, t, 1, None, t, x, t, hue, area; s.w = len(top); s.y = float(bot.min() + top.max()) / 2

class Run(Skill):
    name = "run"
    def __init__(self, a):
        super().__init__(a); b = self.b; self.jump = b.jump or b.dirs.get("up") or b.act or "@click"; d = b.dirs.get("down"); self.down = d if d and b.has(r"\bduck|\bcrouch|\bslid|\broll|\bdown\b") else None
        self.phys = Jump(); self.cmd = {}; self.press = None; self.look = None; self.box = None; self.floor = None; self.votes = {}; self.things = []; self.pace = None; self.paces = {}; self.began = None; self.dead = 0; self.tried = 0; self.y = None; self.blind = 0; self.low = None; self.ducks = []; self.lesson = 0; self.missed = 0; self.tap = -9; self.before = []; self.hop = -9; self.runs = 0; self.up = None
    def marks(self): return [(t.x * self.eye.k, self.eye.H * .5, (0, 0, 255)) for t in self.things]

    # ---- look. Everything here is in pixels of the small picture; heights are measured upwards from the floor
    def mask(self):
        img = self.eye.img; h, w = img.shape[:2]; usual = np.median(img[:, ::5], axis=1).astype(np.uint8)[:, None]
        fg = (cv2.absdiff(img, np.repeat(usual, w, 1)).max(2) > 45).astype(np.uint8); return fg
    def pieces(self, fg):
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8)), connectivity=8); return lab, [(i, *map(int, st[i])) for i in range(1, n) if st[i][4] > 12]
    def find_me(self, fg, ps):
        """Who are we? The piece that stays at its place, and best of all goes up and down there after a jump."""
        h, w = fg.shape; now = [(x, y, bw, bh, a) for _, x, y, bw, bh, a in ps if .04 * h < bh < .4 * h and .012 * w < bw < .3 * w and x + bw < .6 * w and a > .25 * bw * bh]; t = self.eye.t
        for q in self.votes.values(): q[0] *= .97
        for x, y, bw, bh, a in now:
            for X, Y, bW, bH, A in self.before:
                if abs(X - x) <= 3 and abs(bW - bw) <= .3 * bw + 2 and abs(bH - bh) <= .25 * bh + 2:
                    q = self.votes.setdefault(round(x / 6), [0, []]); up = .02 * h < abs(Y + bH - y - bh) and t - self.hop < 1.3; q[0] += 3 if up else .25 if self.eye.change > .002 else 0; q[1] = q[1][-8:] + [(y + bh, x, y, bw, bh)]; break
        self.before = now
        if not self.votes: return
        k = max(self.votes, key=lambda k: self.votes[k][0]); s, seen = self.votes[k]
        if s < 5 or len(seen) < 3: return
        for x, y, bw, bh, a in now:
            low = max(q[0] for q in seen)
            if abs(x - seen[-1][1]) <= 4 and abs(y + bh - low) <= 2: self.look = fg[y:y + bh, x:x + bw] * 255; self.box = [x, bw, bh]; self.floor = float(y + bh); self.high = y; self.shape(); return
    def shape(self):
        """Our outline in four slices: for each the first and last column, and how high its lowest and highest pixel are."""
        m = self.look > 0; h, w = m.shape; self.slices = []
        for a, z in zip(np.linspace(0, w, 5).astype(int)[:-1], np.linspace(0, w, 5).astype(int)[1:]):
            r = np.flatnonzero(m[:, a:max(z, a + 1)].sum(1) > .15 * (z - a))
            if len(r): self.slices.append((a, z, h - 1 - int(r[-1]), h - int(r[0])))
    def where(self, fg, guess):
        """Our height above the floor: our own outline, searched for in our own columns."""
        x, w, h = self.box; x0 = max(0, x - 3); strip = fg[:, x0:x + w + 3] * 255
        if strip.shape[1] < w or strip.shape[0] < h: return None
        r = cv2.matchTemplate(strip, self.look, cv2.TM_CCOEFF_NORMED).max(1)
        if guess is not None: at = np.arange(len(r)) + h; r = r - .4 * np.minimum(1, np.abs(self.floor - at - guess) / (.35 * len(fg)))
        i = int(r.argmax()); return self.floor - (i + h) if r[i] > .5 else None

    def follow(self, fg, ps, lab, y):
        """Match every thing with what we saw before, and learn from the distances how fast the world goes."""
        e = self.eye; t = e.t; h, w = fg.shape; mx, mw, mh = self.box; F = int(round(self.floor)); out = []; pace = self.pace or None
        for i, x, py, bw, bh, a in ps:
            if x + bw < mx - .02 * w or py > F - max(3, .2 * mh) or bw > .6 * w or bh < .12 * mh or py + bh < F - 5 * mh: continue
            m = lab[py:min(py + bh, F), x:x + bw] == i
            if not m.any() or a < .02 * mh * mh: continue
            some = m.any(0); top = np.where(some, F - py - m.argmax(0), 0).astype(float); bot = np.where(some, F - py - m.shape[0] + m[::-1].argmax(0), 1e4).astype(float); q = np.median(e.img[py:py + bh, x:x + bw][lab[py:py + bh, x:x + bw] == i], 0) if a < 4000 else e.img[py + bh // 2, x + bw // 2]
            out.append(Thing(float(x), top, bot, t, tuple(int(v) // 40 for v in q), a))
        old = list(self.things); steps = []
        for u in out:
            best, bd = None, 1e9
            for o in old:
                if abs(o.x - u.x) < 1.6 and abs(o.w - u.w) < 3 and abs(o.y - u.y) < 2: best, bd = o, -1; break      # it stands still: part of the display
                dt = t - o.seen; shift = o.x - u.x; want = (o.v or pace or 0) * dt
                if abs(o.y - u.y) > .35 * mh or abs(o.top.max() - u.top.max()) > .35 * mh: continue
                if pace is None and not (.01 * w < shift < .4 * w * dt / .2): continue
                d = abs(shift - want) + 30 * (o.hue != u.hue)
                if d < bd and (pace is None or abs(shift - want) < .04 * w + .25 * want): best, bd = o, d
            if best is not None:
                old.remove(best)
                if u.x <= 1 and bd >= 0: v = best.v or pace or 0; u.n, u.x0, u.t0, u.v, u.top, u.bot, u.w, u.x = best.n + 1, best.x0, best.t0, best.v, best.top, best.bot, best.w, best.x - v * (t - best.seen); continue      # half gone: its left edge is outside
                u.n, u.x0, u.t0 = best.n + 1, best.x0, best.t0; u.v = (best.x - u.x) / (t - best.seen) if best.v is None else .4 * best.v + .6 * (best.x - u.x) / (t - best.seen)
                steps.append(((best.x - u.x) / (t - best.seen), u))
                if u.w == best.w: u.top, u.bot = np.maximum(u.top, best.top), np.minimum(u.bot, best.bot)      # wings flap: keep the largest outline
        good = [s for s, u in steps if s > .08 * w and (u.bot.min() < .5 * mh)] or [s for s, u in steps if s > .15 * w]
        if good: m = float(np.median(good)); self.pace = m if pace is None else pace + max(-.1 * pace, min(.1 * pace, (.45 if len(good) > 1 else .3) * (m - pace)))
        for o in old:                                                          # unseen for a moment: it is still there
            if t - o.seen < .25 and o.n > 2: o.x -= (o.v or pace or 0) * (t - o.t); o.t = t; out.append(o)
        self.things = [u for u in out if u.x + u.w > mx - .1 * w]
        if self.began is not None and self.pace: self.paces[int((t - self.began) / 2)] = self.pace

    # ---- plan
    def blocked(self):
        """Cost of having our feet at each height at each tick, standing up and ducking. Tick 0 is when this reply lands."""
        h, w = self.eye.gray.shape; mx, mw, mh = self.box; pace = self.pace or .35 * w; Y = self.Y = np.arange(0, int(4.5 * mh) + 2, 2.0); C = np.zeros((J, len(Y))); D = np.zeros((J, 1)); T = .2 + (np.arange(J) + 1) * TICK; step = pace * TICK / 2
        low = self.low or .55 * mh; pad = .12 * mh; ph = self.p["run_side"] * mw + self.p["run_slack"] * pace * TICK; fade = .985 ** np.arange(J)
        for u in self.things:
            v = pace if u.v is None or u.n < 3 else u.v if abs(u.v - pace) < .5 * pace else None
            if v is None: v = u.v
            if v < .45 * pace and u.n >= 3 or u.v is not None and abs(u.v) < .02 * w: continue                                  # scenery far away goes by slowly
            left = u.x - v * T; near = np.flatnonzero((left < mx + mw + ph + step) & (left + u.w > mx - ph - step))
            for j in near:
                for a, z, b0, b1 in self.slices:
                    p, q = mx + a - left[j] - step, mx + z - left[j] + step; i0, i1 = int(max(0, p)), int(min(u.w, q))
                    if i1 > i0:
                        top, bot = u.top[i0:i1].max(), u.bot[i0:i1].min()
                        if top > 0 and bot < 1e3: C[j] += 60 * fade[j] * ((Y + b0 < top - .03 * mh) & (Y + b1 > bot + .03 * mh))
                p, q = mx - left[j] - ph - step, mx + mw - left[j] + ph + step; i0, i1 = int(max(0, p)), int(min(u.w, q)) + 1; top, bot = u.top[i0:i1].max(initial=0), u.bot[i0:i1].min(initial=1e4)
                if top > 0 and bot < 1e3:
                    C[j] += self.p["run_near"] * ((Y < top + pad) & (Y + mh > bot - pad)); hit = bot < low - .03 * mh; D[j] += 60 * fade[j] if hit else self.p["run_near"] * (bot < low + pad)
        return C, D[:, 0]
    # one slot is never used: some games ignore the release of a very short press, and then it jumps highest of all
    HOLDS = [(h, d) for h in (2, 3, 4, 6, 9) for d in (99, 3, 4, 5, 6, 7, 8, 9, 10, 12) if d > h]
    def options(self): return self.HOLDS if self.down else [q for q in self.HOLDS if q[1] == 99]
    def fly(self, C, start, y, path):
        """Cost and landing slot of flights that begin at tick start. path: heights in pixels, flights x ticks."""
        n, L = path.shape; down = (path <= 0) & (np.cumsum(path > 0, 1) > 0); land = np.where(down.any(1), down.argmax(1), L - 1)
        js = start + np.arange(L); ok = js < J; iy = np.clip(np.rint(path / 2), 0, C.shape[1] - 1).astype(int); c = np.where(ok[None], C[np.minimum(js, J - 1)[None], iy], 0); c[np.arange(L)[None] > land[:, None]] = 0
        return c.sum(1) + .01 * land + self.p["run_late"] * np.minimum(start + land, J) + .3, land      # the sooner we are down again, the better we can deal with what we don't see yet
    def plan(self, C, D, air):
        """air: None when we stand, else (slots since the press at the moment this reply lands, slots held so far, still held, dropped at, correction)."""
        self.safe = SUB + (1 if self.phys.err < .006 else SUB); opts = self.options(); H = self.eye.gray.shape[0]; path = self.phys.path([o[0] for o in opts], [o[1] for o in opts]) * H; V = np.zeros(N + 30); act = [None] * (N + 1); ground = C[:, 0]
        for i in range(N - 1, -1, -1):
            s = i * SUB; run = ground[s:s + SUB].sum() + V[i + 1]; best, what = run, None
            if self.down: duck = D[s:s + SUB].sum() + .12 + V[i + 1]; best, what = (duck, "duck") if duck < best - 1e-9 else (best, what)
            c, land = self.fly(C, s, 0, path); to = np.minimum(i + (land + self.safe) // SUB, N + 29); c = c + V[to]; k = int(c.argmin())
            if c[k] < best - 1e-9: best, what = c[k], k
            V[i], act[i] = best, what
        keys = [[] for _ in range(N + 40)]; i = 0; self.landing = None
        if air:
            since, held, holding, drop, fix = air
            if since is None: since, rel, p = 0, [(0, 99)], np.maximum(held + holding * TICK * np.arange(1, AIR + 1) - self.phys.p[1] * H * (TICK * np.arange(1, AIR + 1)) ** 2 / 2, 0)[None]
            else: rel = [(h, d) for h, d in ([(held + q, 99) for q in range(0, 7)] + ([(held + q, since + z) for q in (0, 1, 2) for z in range(max(q, 0), 9)] if self.down else []) if holding else [(held, 99)] + ([(held, since + z) for z in range(0, 9)] if self.down and drop is None else [])) if h > 1 or not holding]
            if drop is not None: rel = [(held, drop)]
            if held is not None and air[0] is not None: p = self.phys.path([r[0] for r in rel], [r[1] for r in rel])[:, since * SUB:] * H + fix; p = np.maximum(p, .0) if p.shape[1] else p
            if p.shape[1]:
                q = p.copy(); down = q <= .5; land = np.where(down.any(1), down.argmax(1), q.shape[1] - 1); js = np.arange(q.shape[1]); iy = np.clip(np.rint(q / 2), 0, C.shape[1] - 1).astype(int); c = np.where((js < J)[None], C[np.minimum(js, J - 1)[None], iy], 0); c[js[None] > land[:, None]] = 0
                to = np.minimum((land + self.safe) // SUB, N + 29); tot = c.sum(1) + V[to] + .01 * np.array([r[1] != 99 for r in rel]); k = int(tot.argmin()); hh, dd = rel[k]; i = int(to[k]); self.risk = float(tot[k])
                for s in range(min(i, 12)):
                    if s < hh - since: keys[s].append(self.jump)
                    elif self.down and dd != 99 and s + since >= dd: keys[s].append(self.down)
                if i <= N and i >= 1: keys[i - 1] = [k for k in keys[i - 1] if k != self.jump]
        else: self.risk = float(V[0])
        first = None
        while i < 4:
            a = act[i]
            if a is None: i += 1
            elif a == "duck": keys[i] = [self.down]; i += 1
            else:
                hh, dd = opts[a]; first = i if first is None else first; _, land = self.fly(C, i * SUB, 0, path[a:a + 1]); L = (int(land[0]) + self.safe) // SUB - 1
                for s in range(L):
                    if s < hh: keys[i + s] = [self.jump]
                    elif dd != 99 and s >= dd: keys[i + s] = [self.down]
                i += L + 1
        return keys[:4], first
    def practise(self, C, D):
        """On open ground: jumps with short and long presses, a fast fall and a duck, so that we know how we move before it matters."""
        list_ = [(2, 99), (5, 99), (3, 99)] + ([(2, 7), (0, 0), (4, 6)] if self.down else [(2, 99)]) + [(8, 99), (2, 99)]
        if self.lesson >= len(list_) or C[:26 * SUB, 0].any() or (self.eye.gray.shape[1] - self.box[0] - self.box[1]) < 1.25 * self.pace or any(u.v is None or abs(u.v) > .3 * self.pace for u in self.things): return None      # when we see little more than a second ahead, no ground is open
        h, d = list_[self.lesson]; self.lesson += 1
        return ([[self.down]] * 4 if h == 0 else [[self.jump] if s < h else [self.down] if s >= d else [] for s in range(4)])

    # ---- what we did and where we are
    def flight(self, now):
        """The flight we are in at slot now, from our own keys: (press slot, held, holding, dropped after) or None."""
        last = None; s = now - 34; land = -99
        while s < now:
            if self.cmd.get(s, 0) & 1 and not self.cmd.get(s - 1, 0) & 1 and s >= land and s not in self.void:
                held = 0
                while s + held < now and self.cmd.get(s + held, 0) & 1: held += 1
                drop = next((z - s for z in range(s + held, now) if self.cmd.get(z, 0) & 2), None); H = self.eye.gray.shape[0]
                p = self.phys.path([held if s + held < now else 12], [99 if drop is None else drop])[0] * H; down = (p <= 0) & (np.cumsum(p > 0) > 0); L = (int(down.argmax()) if down.any() else AIR - 1); last = (s, held, s + held >= now, drop, L); land = s + (L + SUB) // SUB
            s += 1
        return last if last and land > now else None
    void = ()
    def send(self, keys, slot):
        p = self.prog()
        for i, k in enumerate(keys): self.cmd[slot + i] = (self.jump in k) + 2 * (self.down is not None and self.down in k); p.hold(k, 50)
        if any(self.jump in k for k in keys): self.hop = self.eye.t + .2
        for s in [s for s in self.cmd if s < slot - 60]: del self.cmd[s]
        return p
    def game_over(self): self.things = []; self.began = None; self.pace = None; self.void = (); self.dead = 0; self.blind = 0
    def crashed(self, slot):
        t = self.eye.t; self.why = "crashed: start again"
        if self.dead == 2: self.runs += 1; self.things = []; self.began = None
        restart = [k for g, k in self.b.again if g == "key"]; mine = [k for k in restart if k not in self.a.hands_off] or [self.jump]
        if restart and mine == [self.jump] and self.jump not in restart: self.a.still_since = min(self.a.still_since, t - 99)      # a key that is only for starting again: the agent has it
        if t - self.tap < .39: return self.send([[]] * 4, slot)
        self.tap = t; k = mine[(self.dead // 2) % len(mine)]; p = self.prog().hold(k, 100).hold((), 100); return p
    def step(self):
        e, t = self.eye, self.eye.t; slot = round((t + .2) / SLOT); now = slot - 4; self.alive = t if self.dead < 6 else -9
        self.dead = self.dead + 1 if e.change < .0002 else 0
        if self.dead >= 2: return self.crashed(slot)
        if self.began is None: self.began = t; self.cmd = {}; self.void = (); self.pace = self.paces.get(0, None); self.things = []
        fg = self.mask(); lab, ps = self.pieces(fg); H = fg.shape[0]
        if self.look is None:
            self.find_me(fg, ps); self.why = "who am I? hopping to find out"
            if self.look is None: beat = round(t / .2) % 7 == 3; return self.send([[self.jump] if beat and i < 2 else [] for i in range(4)], slot)
        now_air = self.flight(now); guess = None
        if now_air: s, held, holding, drop, L = now_air; T = now - s; pr = self.phys.path([held if not holding else 12], [99 if drop is None else drop])[0] * H; guess = float(pr[T * SUB - 1]) if T * SUB <= AIR and T else 0.
        y = self.where(fg, guess if guess is not None else 0.); fix = 0.
        ducking = all(self.cmd.get(now - i, 0) & 2 for i in (1, 2)) and not now_air
        if ducking and self.down:
            x, w, h = self.box; F = int(self.floor); col = fg[max(0, F - h - 2):F, x + w // 4:x + w - w // 4].any(1); r = np.flatnonzero(col)
            if len(r) and not any(u.x < x + 1.6 * w for u in self.things): self.ducks = self.ducks[-8:] + [len(col) - int(r[0])]; self.low = float(np.median(self.ducks))
            y = 0.
        if y is None: self.blind += 1
        else: self.blind = 0
        if y is not None and now_air and not ducking:
            T = now - now_air[0]
            if y < .02 * H and guess > .06 * H and T >= 3 and T * SUB < now_air[4] - 3 * SUB: self.void = {*[v for v in self.void if v > now - 60], now_air[0]}; self.missed += 1; now_air = None      # the press did nothing
            else:
                if T >= 1: self.phys.add(T * SLOT, (now_air[1] if not now_air[2] else 12) * SLOT, (99 if now_air[3] is None else now_air[3]) * SLOT, y / H) if y > .01 * H else None
                if y > .03 * H: self.up = now_air
                fix = max(-.06 * H, min(.06 * H, y - guess))
        if self.up and y is not None and y < .01 * H and not any(self.cmd.get(z, 0) & 1 and not self.cmd.get(z - 1, 0) & 1 for z in range(self.up[0] + 1, now)): s, held, holding, drop, L = self.up; self.phys.add((now - s) * SLOT, held * SLOT, (99 if drop is None else drop) * SLOT, -1.); self.up = None
        elif self.up and not now_air: self.up = None
        if self.phys.n != getattr(self, "fitted", -1): self.fitted = self.phys.n; self.phys.fit()
        if y is not None: x, w, h = self.box; Y0 = int(self.floor - y); body = fg.copy(); body[max(0, Y0 - h - 1):Y0 + 1, x - 1 if x else 0:x + w + (w // 2 if ducking else 1)] = 0; lab, ps = self.pieces(body)
        self.follow(fg, ps, lab, y); C, D = self.blocked(); air = self.flight(slot)
        if air: s, held, holding, drop, L = air; air = (slot - s, held, holding, drop, fix * .7)
        elif y is not None and y > .04 * H and not ducking and not now_air:                      # higher than we thought: we are still coming down from the last jump
            G = self.phys.p[1] * H; top = max(y, .8 * self.phys.path([2], [99])[0].max() * H); vy = -np.sqrt(2 * G * (top - y)); y1 = y + vy * .2 - G * .02
            if y1 > 0: air = (None, y1, vy - G * .2, None, 0.)
        keys = self.practise(C, D) if not air and not any(self.cmd.get(slot - i, 0) for i in (1, 2, 3)) and self.pace else None
        if keys is None: keys, first = self.plan(C, D, air)
        else: self.risk = 0
        self.why = f"{'in the air' if air else 'running'}, height {y if y is not None else -1:.0f} ({guess if guess is not None else 0:.0f}), {len(self.things)} ahead, speed {(self.pace or 0) * e.k:.0f}, risk {self.risk:.1f}, fit {self.phys.err * H:.1f}"
        return self.send(keys, slot)
