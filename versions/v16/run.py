"""Endless runners seen from the side: something runs by itself, the world rushes past, and we jump, duck and drop at the right moment.

  look      what differs from the usual colour of its row is a thing. Before busy scenery, a thing is what neither stands still nor drifts by
            slowly. The one that keeps its place, and rises when we press jump, is us. The others are followed from the edge of the
            screen, which gives the speed of the world and of each of them. Ground is what looks like the strip we have stood on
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
    FIRST = np.array([1.7, 5.5, 1., .05, .2, 2., .5, 3., .008]); TRUST = 4e-6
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
        m = self.height(Q, self.D[:, 0], self.D[:, 1], self.D[:, 2]); y = self.D[:, 3]; e = np.minimum(np.where(y < 0, np.maximum(m, 0), np.abs(m - y)), .06); return (e ** 2 * self.w).sum(1) + self.TRUST * (np.log((Q + .1) / (self.FIRST + .1)) ** 2).sum(1)
    def fit(self, rounds=24):
        """Forty guesses that learn from each other (differential evolution). New sightings weigh more, because some games jump higher as
        they speed up. A negative height only says that we had landed."""
        if len(self.data) < 4: return
        self.D = np.array(self.data); w = .98 ** np.arange(len(self.data))[::-1]; self.w = w / w.sum(); r, P = self.rng, self.pop; n = len(P); S = self.loss(P)
        for _ in range(rounds):
            best = P[S.argmin()]; a, b = P[r.integers(0, n, n)], P[r.integers(0, n, n)]; f = r.uniform(.3, .9, (n, 1)); lead = np.where(r.random((n, 1)) < .5, best, P); Q = np.where(r.random(P.shape) < .7, lead + f * (a - b) + r.normal(0, .004, P.shape) * (self.HIGH - self.LOW), P); Q = np.clip(Q, self.LOW, self.HIGH); s = self.loss(Q); ok = s < S; P[ok], S[ok] = Q[ok], s[ok]
        i = int(S.argmin()); self.p = P[i].copy(); self.err = float(np.sqrt((np.minimum(np.where(self.D[:, 3] < 0, np.maximum(self.height(self.p[None], *self.D[:, :3].T)[0], 0), np.abs(self.height(self.p[None], *self.D[:, :3].T)[0] - self.D[:, 3])), .06) ** 2 * self.w).sum()))
    def path(self, holds, drops):
        """Heights for each (hold, drop) in slots, at ticks 1, 2, ... after the press."""
        T = np.arange(1, AIR + 1) * TICK; n = len(holds); t = np.tile(T, n); h = np.repeat(np.array(holds) * SLOT, AIR); d = np.repeat(np.array(drops) * SLOT, AIR)
        return self.height(self.p[None], t, h, d)[0].reshape(n, AIR)

# ---- things that come --------------------------------------------------------------------------------------------------------------
class Thing:
    __slots__ = ("solid", "up", "high", "vy", "x", "w", "top", "bot", "t", "n", "v", "seen", "x0", "t0", "hue", "area", "y")
    def __init__(s, x, top, bot, t, hue, area): s.x, s.top, s.bot, s.t, s.n, s.v, s.seen, s.x0, s.t0, s.hue, s.area = x, top, bot, t, 1, None, t, x, t, hue, area; s.w = len(top); s.high, s.vy, s.solid, s.up = False, 0., False, 0; s.y = float(bot.min() + top.max()) / 2

class Run(Skill):
    name = "run"
    PAST = 4 * SUB                                                            # ticks between the picture and the moment our reply lands
    def __init__(self, a):
        super().__init__(a); b = self.b; self.jump = b.jump or b.dirs.get("up") or b.act or "@click"; d = b.dirs.get("down"); self.down = d if d and b.has(r"\bduck|\bcrouch|\bslid|\broll|\bdown\b") else None
        self.double = b.has(r"\bdouble[- ]jump|\bjump(?:s|ing)? (?:again|twice)|\bagain in the air|\bsecond jump|\bin mid-?air"); self.gaps = b.has(r"\bgaps?\b|\bfall(?:s|ing)?\b|\bpits?\b|\bholes?\b|\bplatforms?\b|\broofs?|\bbuildings?\b|\bledges?\b|\bcliffs?\b|\bchasms?\b"); self.greedy = b.has(r"\b(?:collect|catch|grab|pick|gather|eat)\w*\b|\b(?:coins?|stars?|gems?) (?:are|give|earn)")
        self.phys = Jump(); self.cmd = {}; self.look = self.shade = self.box = self.floor = None; self.votes = {}; self.before = []; self.things = []; self.pace = None; self.paces = {}; self.began = None
        self.air = None; self.dead = self.blind = self.lesson = self.tries = 0; self.tap = self.hop = -9; self.low = None; self.ducks = []; self.busy = None; self.old = []; self.med = None; self.n = 0; self.soil = []; self.kind = {}; self.rest = []; self.lost = False
        self.risk = 0.; self.safe = 2 * SUB
    def marks(self): return [(t.x * self.eye.k, self.eye.H * .5, (0, 0, 255)) for t in self.things]

    # ---- look. Everything here is in pixels of the small picture; heights are measured upwards from the floor we first stood on
    def mask(self):
        """1 where there is a thing. On plain ground colours that is easy. Before scenery we compare with the usual picture of the last
        seconds, and keep only what the last picture does not explain by standing still or by drifting slowly."""
        e = self.eye; img = e.img; h, w = img.shape[:2]; usual = np.median(img[:, ::5], axis=1).astype(np.uint8)[:, None]
        fg = (cv2.absdiff(img, np.repeat(usual, w, 1)).max(2) > 45).astype(np.uint8); top = int(self.floor) if self.floor else h; share = float(fg[:top].mean()); self.busy = share if self.busy is None else .9 * self.busy + .1 * share
        if self.n % 2 == 0 and self.dead == 0: self.old = [o for o in self.old if o.shape == e.gray.shape][-8:] + [e.gray]
        self.n += 1; self.plain = self.busy < .08 if self.look is None else self.shade is None
        if self.plain or len(self.old) < 4 or e.prev is None: return fg
        if self.n % 2 or self.med is None or self.med.shape != e.gray.shape: a = np.stack(self.old[-9:]); self.med = np.partition(a, len(a) // 2, 0)[len(a) // 2]
        odd = cv2.absdiff(e.gray, e.prev); most = int(max(.012 * w, min(.06 * w, .5 * (self.pace or .15 * w) * e.dt)))
        for s in range(1, most + 1): odd[:, :-s] = np.minimum(odd[:, :-s], cv2.absdiff(e.gray[:, :-s], e.prev[:, s:]))
        odd = (odd > 22).astype(np.uint8); far = (cv2.absdiff(e.gray, self.med) > 20).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(far, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), connectivity=4)
        some = np.bincount(lab.ravel(), odd.ravel(), n); keep = some > np.maximum(6, .12 * st[:, 4]);
        keep[0] = False; return keep[lab].astype(np.uint8)
    def pieces(self, fg):
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8)), connectivity=8); return lab, [(i, *map(int, st[i])) for i in range(1, n) if st[i][4] > 12]
    def find_me(self, fg, ps):
        """Who are we? The piece that stays at its place, and best of all goes up and down there after a jump."""
        h, w = fg.shape; now = [(x, y, bw, bh, a) for _, x, y, bw, bh, a in ps if .04 * h < bh < .4 * h and .012 * w < bw < .3 * w and x + bw < .65 * w and a > .25 * bw * bh]; t = self.eye.t
        for q in self.votes.values(): q[0] *= .97
        for x, y, bw, bh, a in now:
            for X, Y, bW, bH, A in self.before:
                if abs(X + bW / 2 - x - bw / 2) <= 3 and abs(bW - bw) <= .3 * bw + 2 and abs(bH - bh) <= .25 * bh + 2:
                    q = self.votes.setdefault(round((x + bw / 2) / 6), [0, []]); up = .02 * h < abs(Y + bH - y - bh) and t - self.hop < 1.3; q[0] += 3 if up else .25 if self.eye.change > .002 else 0; q[1] = q[1][-8:] + [(y + bh, x, y, bw, bh)]; break
        self.before = now
        if not self.votes: return
        k = max(self.votes, key=lambda k: self.votes[k][0]); s, seen = self.votes[k]
        if s < 5 or len(seen) < (3 if self.plain else 2): return
        for x, y, bw, bh, a in now:
            if abs(x - seen[-1][1]) > 4 or abs(bh - seen[-1][4]) > 3: continue
            if self.plain and abs(y + bh - max(q[0] for q in seen)) > 2: continue
            self.look = fg[y:y + bh, x:x + bw] * 255; self.shade = None if self.plain else self.eye.img[y:y + bh, x:x + bw].copy(); self.poses = [self.shade]; self.box = [x, bw, bh]; self.floor = float(y + bh) if self.plain else None; self.shape()
            if not self.plain and self.still is not None and self.still.shape == self.eye.img.shape:      # where we stood before the hop now looks odd too: there is the ground, and that is how we look on it
                new = cv2.matchTemplate(fg[:, x:x + bw], self.look, cv2.TM_CCORR)[:, 0] / (255. * max(1, (self.look > 0).sum())); new[:y + bh // 4] = 0; i = int(new.argmax())
                if new[i] > .55 and i + bh <= h: self.floor = float(i + bh); self.y = float(bh and i - y); self.poses.append(self.still[i:i + bh, x:x + bw].copy()); self.air = ("fall", round(t / SLOT), self.y, 0.)
            return
    def shape(self):
        """Our outline in four slices: for each the first and last column, and how high its lowest and highest pixel are."""
        m = self.look > 0; h, w = m.shape; self.slices = []
        for a, z in zip(np.linspace(0, w, 5).astype(int)[:-1], np.linspace(0, w, 5).astype(int)[1:]):
            r = np.flatnonzero(m[:, a:max(z, a + 1)].sum(1) > .15 * (z - a))
            if len(r): self.slices.append((int(a), int(z), h - 1 - int(r[-1]), h - int(r[0])))
    def where(self, fg, guess):
        """The row under our feet: our own outline or picture, searched for in our own columns."""
        x, w, h = self.box; x0 = max(0, x - 3)
        if self.shade is None: strip = fg[:, x0:x + w + 3] * 255; r = cv2.matchTemplate(strip, self.look, cv2.TM_CCOEFF_NORMED).max(1); good = .5
        else:                                                                  # before scenery: like one of the pictures we have of ourselves, or something new right above our place
            strip = self.eye.img[:, x0:x + w + 3]; n = max(1, (self.look > 0).sum()); self.new = cv2.matchTemplate(fg[:, x0:x + w + 3], self.look, cv2.TM_CCORR).max(1) / (255. * n); best = -9
            for by in ("colour", "shape"):                                     # of two ways to compare, trust the one that singles out one place most clearly
                q = np.max([1 - np.sqrt(np.maximum(cv2.matchTemplate(strip, z, cv2.TM_SQDIFF, mask=self.look), 0).min(1) / (3 * n)) / 60 if by == "colour" else cv2.matchTemplate(strip, z, cv2.TM_CCOEFF_NORMED).max(1) for z in self.poses], 0)
                i = int(q.argmax()); rest = q.copy(); rest[max(0, i - h // 3):i + h // 3 + 1] = -9; clear = float(q[i] - rest.max())
                if clear > best: best, r = clear, q - q[i] + .5 + clear
            r = r + .3 * np.minimum(self.new, .8); good = .55; self.clear = best
        if guess is not None: at = np.arange(len(r)) + h; r = r - (.4 if self.shade is None or self.clear < .3 else .2) * np.minimum(1, np.abs(at - guess) / (.35 * len(fg)))
        i = int(r.argmax())
        if self.shade is not None and r[i] > good and self.dead == 0 and len(self.poses) < 5 and self.clear > .3 and guess is not None and abs(i + h - guess) < .08 * len(fg):      # another pose of ours
            q = self.eye.img[i:i + h, x:x + w]; m = self.look > 0
            if q.shape == self.shade.shape and min(np.abs(q[m].astype(int) - z[m]).mean() for z in self.poses) > 14: self.poses.append(q.copy())
        return float(i + h) if r[i] > good else None

    def ground(self, foot):
        """Height of the ground in every column, from strips that look like the ground we have stood on. Nothing there: a gap."""
        img = self.eye.img; h, w = img.shape[:2]; x, mw, mh = self.box; D = max(5, int(.04 * h)); flat = np.zeros(w)
        if not self.gaps: return flat
        F = int(round(foot)) if foot is not None else None
        if F is not None and F + D < h and len(self.rest) > 2 and max(self.rest[-3:]) - min(self.rest[-3:]) < 1.5:                         # we stand: remember what is under us
            here = np.median(img[F - 1:F - 1 + D, x + mw // 4:x + mw - mw // 4], 1); above = np.median(img[max(0, F - D - 2):F - 2, min(w - 1, x + mw + 3):x + 2 * mw + 3], 1)
            if len(above) == D and np.abs(here - above).mean() > 14 and all(np.abs(here - s).mean() > 12 for s in self.soil): self.soil = self.soil[-3:] + [here]
        if not self.soil: return flat
        lo = max(0, int(self.floor - 3.5 * mh)); part = cv2.blur(img[lo:], (3, 1))[:, ::2]; best = None
        for z in self.soil: q = cv2.matchTemplate(part, z.astype(np.uint8)[:, None], cv2.TM_SQDIFF); best = q if best is None else np.minimum(best, q)
        best = np.repeat(np.sqrt(np.maximum(best, 0) / (3 * D)), 2, 1)[:, :w]
        fit = best < 22; row = fit.argmax(0); s = np.where(fit.any(0), self.floor - (row + lo + 1), -1e4).astype(np.float32)
        n = max(2, int(.25 * mw)) * 2 + 1; k = np.ones(n, np.uint8); level = cv2.dilate(s[None], k)[0] - cv2.erode(s[None], k)[0] < 2.5; return np.where(cv2.dilate(level.astype(np.uint8)[None], k)[0] > 0, s, -1e4)      # ground is level, hills are round
    def surface(self, foot):
        s = self.ground(foot); w = len(s); x, mw, _ = self.box
        if self.gaps and self.soil and self.pace:                              # scenery can look like ground too, but it goes by at another speed: a column is what most of its last pictures say
            self.gone += self.pace * self.eye.dt; self.strata = [q for q in list(self.strata) if self.gone - q[1] < w][-4:] + [(s, self.gone)]; A = np.full((len(self.strata), w), np.nan, np.float32)
            for i, (q, at) in enumerate(self.strata): d = int(round(self.gone - at)); A[i, :w - d] = q[d:]
            n = np.sum(~np.isnan(A), 0); s = np.sort(A, 0)[(n - 1) // 2, np.arange(w)].copy()
        else: self.strata = []
        out = s.copy()
        for i in range(1, 5): out[i:-i or None] = np.where((s[i:-i] < -999) & (s[:-2 * i] > -999) & (np.abs(s[:-2 * i] - s[2 * i:]) < 4), s[:-2 * i], out[i:-i])      # small cracks don't matter
        at = out[x + mw // 4:x + 3 * mw // 4]; self.sure_ground = bool(self.soil) and foot is not None and np.median(at) > -999
        if self.gaps and self.soil:                                            # beyond the edge of the game we know nothing: count on ground at the last level
            r = self.right; known = out[max(0, r - w // 3):r - 1]; known = known[known > -999]; out[max(0, r - 1):] = known[-1] if len(known) else 0.
        return out

    def follow(self, ps, lab, S):
        """Match every thing with what we saw before, and learn from the distances how fast the world goes."""
        e = self.eye; t = e.t; h, w = lab.shape; mx, mw, mh = self.box; F = int(round(self.floor)); out = []; pace = self.pace or None
        for i, x, py, bw, bh, a in ps:
            g = S[max(0, x):x + bw]; g = float(g.max()) if len(g) and g.max() > -999 else 0. if not self.gaps else -.5 * h; low = int(F - g)
            if x + bw < mx - .02 * w or py > low - max(3, .2 * mh) or bw > .6 * w or bh < .12 * mh or py + bh < F - 5 * mh: continue
            m = lab[py:min(py + bh, low), x:x + bw] == i
            if not m.any() or a < .02 * mh * mh: continue
            some = m.any(0); top = np.where(some, F - py - m.argmax(0), -1e4).astype(float); bot = np.where(some, F - py - m.shape[0] + m[::-1].argmax(0), 1e4).astype(float); q = np.median(e.img[py:py + bh, x:x + bw][lab[py:py + bh, x:x + bw] == i], 0) if a < 4000 else e.img[py + bh // 2, x + bw // 2]
            u = Thing(float(x), top, bot, t, tuple(int(v) // 40 for v in q), a); u.high = bool(bot.min() > g + .35 * mh); out.append(u)
        old = list(self.things); steps = []
        for u in out:
            best, bd = None, 1e9
            for o in old:
                if abs(o.x - u.x) < 1.6 and abs(o.w - u.w) < 3 and abs(o.y - u.y) < 2: best, bd = o, -1; break      # it stands still: part of the display
                dt = t - o.seen; shift = o.x - u.x; want = (pace or 0) * dt if o.v is None else o.v * dt
                if abs(o.y - u.y) > (.8 if u.high else .35) * mh or abs((o.top.max() - o.y) - (u.top.max() - u.y)) > .3 * mh: continue
                if pace is None and not (.01 * w < shift < .4 * w * dt / .2): continue
                d = abs(shift - want) + 30 * (o.hue != u.hue)
                if d < bd and (pace is None or abs(shift - want) < .04 * w + .25 * want or o.v is None and u.high and 0 < shift < 1.6 * want): best, bd = o, d
            if best is not None:
                old.remove(best); dt = t - best.seen
                close = best.n > 2 and u.x < mx + 1.6 * mw and u.x + u.w > mx - 3 and bd >= 0
                if u.x <= 1 and bd >= 0 or close: v = best.v or pace or 0; u.n, u.x0, u.t0, u.v, u.top, u.bot, u.w, u.x = best.n + 1, best.x0, best.t0, best.v, best.top, best.bot, best.w, best.x - v * dt; u.high, u.vy, u.up = best.high, best.vy, best.up; continue      # half off the screen, or partly hidden by ourselves: it is as it was
                u.n, u.x0, u.t0 = best.n + 1, best.x0, best.t0; v = (best.x - u.x) / dt; u.v = v if best.v is None else .4 * best.v + .6 * v; steps.append((v, u)); vy = (u.y - best.y) / dt; u.vy, u.up = (.4 * best.vy + .6 * vy, best.up + 1) if vy * best.vy > 0 else (vy, 0)      # beating wings are no climb: that keeps its direction
                if u.w == best.w and abs(u.vy) < .05 * h: u.top, u.bot = np.maximum(u.top, best.top), np.minimum(u.bot, best.bot)      # wings flap: keep the largest outline
        if any(s > .05 * w for s, _ in steps): self.proof = t
        good = [s for s, u in steps if s > .08 * w and not u.high] or [s for s, u in steps if s > .15 * w]
        if good: m = float(np.median(good)); self.pace = m if pace is None else pace + max(-.1 * pace, min(.1 * pace, (.45 if len(good) > 1 else .3) * (m - pace)))
        for o in old:                                                          # unseen for a moment: it is still there
            if t - o.seen < (.5 if o.x < mx + 1.6 * mw else .25) and o.n > 2: o.x -= (o.v or pace or 0) * (t - o.t); o.t = t; out.append(o)
        self.things = [u for u in out if u.x + u.w > mx - .1 * w]
        if self.began is not None and self.pace: self.paces[int((t - self.began) / 2)] = self.pace

    def boards(self, S):
        """Where there are gaps, a wide thing with a level top that comes with the ground is one more place to stand, whatever it is made of."""
        S = S.copy(); mw = self.box[1]
        for u in self.things if self.gaps and self.pace else ():
            u.solid = False
            if u.n < 2 or u.v is None or abs(u.v - self.pace) > .2 * self.pace or u.w < 1.4 * mw or u.x + u.w < 0: continue
            top = float(np.median(u.top)); even = np.abs(u.top - top) < 3
            if even.mean() < .75 or top > 3.2 * self.box[2] + (self.y or 0): continue
            c = np.flatnonzero(even) + int(round(u.x)); c = c[(c >= 0) & (c < len(S))]
            if len(c): S[c[0]:c[-1] + 1] = np.maximum(S[c[0]:c[-1] + 1], top); u.solid = True
        return S
    def edges(self, S):
        """The speed of the world from the ends of the ground, when nothing stands on it."""
        s = S > -999; d = np.flatnonzero((s[1:] != s[:-1]) | (np.abs(S[1:] - S[:-1]) > 4)); now = [(int(x), bool(s[x + 1]), float(max(S[x], S[x + 1]))) for x in d if 3 < x < len(S) - 4]; was, self.ends = getattr(self, "ends", []), now; w = len(S)
        v = [(X - x) / self.eye.dt for x, a, y in now for X, A, Y in was if a == A and abs(y - Y) < 3 and .015 * w < X - x < .4 * w]
        if self.pace: near = [q for q in v if abs(q - self.pace) < .25 * self.pace]; crowd = [[z for z in near if abs(z - q) < .035 * q + 3] for q in near]; near = max(crowd, key=lambda c: (len(c), -abs(c[0] - self.pace)), default=[]); near = near if len(near) > 1 or near and abs(near[0] - self.pace) < .07 * self.pace else []
        else: near = [q for q in v if any(abs(q - z) < .06 * q for z in self.paired)]
        self.paired = v                                                        # any two ends could be a pair: believe a speed that several agree on, and at first one that comes up twice
        self.proof = self.eye.t if near else self.proof
        self.off = 0 if near or len(v) < 2 else self.off + 1
        if near: m = float(np.median(near)); self.pace = m if self.pace is None else .7 * self.pace + .3 * m
        elif self.off > 6: self.pace = None; self.off = 0; self.paces = {}

    # ---- what we did and where we are. self.air is None on the ground, ("jump", slot, from height, held, holding, dropped after, second press) or ("fall", slot, height, speed)
    def heights(self, air, slot, n):
        """Our height at the n ticks that follow the start of slot."""
        H = self.eye.gray.shape[0]
        if air[0] == "fall": T = ((slot - air[1]) * SUB + np.arange(1, n + 1)) * TICK; return air[2] + air[3] * T - self.phys.p[1] * H * T * T / 2
        _, s, y0, held, holding, drop, twice = air; p = self.phys.path([12 if holding else held], [99 if drop is None else drop])[0] * H; p = np.concatenate([[0.], p])
        if twice: k = (twice[0] - s) * SUB; q = np.concatenate([[0.], self.phys.path([12 if holding else twice[1]], [99])[0] * H]); p = np.concatenate([p[:k], p[k] + q])
        i = (slot - s) * SUB + np.arange(1, n + 1); return y0 + p[np.clip(i, 0, len(p) - 1)]
    def forward(self, air, slot, y, S):
        """Our state after the slot, given the keys we sent for it. S: ground under us for its ticks."""
        c, before = self.cmd.get(slot, 0), self.cmd.get(slot - 1, 0); press = c & 1 and not before & 1
        if air is None:
            if press: air = ("jump", slot, y, 1, True, None, None)
            elif min(S) < y - 4: air = ("fall", slot, y, 0.)
            else: return None, float(S[-1]) if S[-1] > -999 else y
        elif air[0] == "jump":
            _, s, y0, held, holding, drop, twice = air
            if press and self.double and not twice and slot > s: twice, holding = (slot, 1), True
            elif holding and c & 1: held, twice = (held if twice else slot - s + 1), (twice[0], slot - twice[0] + 1) if twice else None
            elif holding: holding = False
            if c & 2 and drop is None and not c & 1 and not twice: drop = slot - s
            air = ("jump", s, y0, held, holding, drop, twice)
        p = self.heights(air, slot, SUB); last = self.heights(air, slot - 1, SUB)[-1] if air[1] < slot else y
        for i, (q, g) in enumerate(zip(p, S)):
            if q < last - 1e-6 and q <= g and last >= g - max(4, .5 * (last - q)): self.down_at = slot * SUB + i; return None, float(g)
            last = q
        return air, float(p[-1])
    def send(self, keys, slot):
        p = self.prog()
        for i, k in enumerate(keys): self.cmd[slot + i] = (self.jump in k) + 2 * (self.down is not None and self.down in k); p.hold(k, 50)
        if any(self.jump in k for k in keys): self.hop = self.eye.t + .2
        for s in [s for s in self.cmd if s < slot - 60]: del self.cmd[s]
        return p

    # ---- plan
    def under(self, S, n):
        """The ground under us at each of the next n ticks, as the world goes by. Ticks count from the picture."""
        mx, mw, _ = self.box; v = self.pace or 0; a = mx + .3 * mw + v * TICK * np.arange(1, n + 1); z = mx + .75 * mw + v * TICK * np.arange(1, n + 1); w = len(S); I = lambda q: np.clip(q, 0, w - 1).astype(int); return np.maximum(S[I(a)], S[I(z)])
    def blocked(self, S):
        """Cost of having our feet at each height at each tick, standing up and ducking."""
        h, w = self.eye.gray.shape; mx, mw, mh = self.box; pace = self.pace or .35 * w; low0 = min(0., S[S > -999].min(initial=0.)) - 2; self.y0 = low0; Y = np.arange(low0, max(0, S.max()) + 4.5 * mh + 2, 2.0); JJ = J + self.PAST; C = np.zeros((JJ, len(Y))); D = np.zeros(JJ); T = (np.arange(JJ) + 1) * TICK; step = pace * TICK / 2; G = self.under(S, JJ)
        low = self.low or .55 * mh; pad = .12 * mh; ph = self.p["run_side"] * mw + self.p["run_slack"] * pace * TICK; fade = .985 ** np.arange(JJ)
        for u in self.things:
            v = pace if u.v is None or u.n < 3 else u.v
            if u.v is not None and abs(u.v) < .02 * w or v < .45 * pace and u.n >= 3 and not (self.greedy and u.high): continue      # the display, and scenery far away that goes by slowly
            if u.solid: continue
            good = self.kind.get(u.hue, 0); treat = u.high and self.greedy and good >= 0 and len(u.top) < mw and u.top.max(initial=0) - u.bot.min(initial=0) < 1.1 * mh; climb = u.vy if u.high and u.up > 0 else 0.
            left = u.x - v * T; near = np.flatnonzero((left < mx + mw + ph + step) & (left + u.w > mx - ph - step))
            for j in near:
                up = climb * min(T[j], .4)
                p, q = mx - left[j] - ph - step, mx + mw - left[j] + ph + step; i0, i1 = int(max(0, p)), int(min(u.w, q)) + 1; top, bot = u.top[i0:i1].max(initial=-1e4) + up, u.bot[i0:i1].min(initial=1e4) + up
                if top < -999 or bot > 1e3: continue
                if treat:                                                      # worth having, as far as we know: once touched without harm we go for it
                    if left[j] < mx + .8 * mw and left[j] + u.w > mx + .2 * mw: C[j] -= (self.p["run_treat"] if good > 0 else .08) * ((Y < top - .1 * mh) & (Y + mh > bot + .1 * mh))
                    continue
                for a, z, b0, b1 in self.slices:
                    p, q = mx + a - left[j] - step, mx + z - left[j] + step; k0, k1 = int(max(0, p)), int(min(u.w, q))
                    if k1 > k0:
                        t0, t1 = u.top[k0:k1].max() + up, u.bot[k0:k1].min() + up
                        if t0 > -999 and t1 < 1e3: C[j] += 60 * fade[j] * ((Y + b0 < t0 - .03 * mh) & (Y + b1 > t1 + .03 * mh))
                C[j] += self.p["run_near"] * ((Y < top + pad) & (Y + mh > bot - pad)); g = G[j] if G[j] > -999 else 0; hit = bot < g + low - .1 * mh and top > g + .1 * mh; D[j] += 60 * fade[j] if hit else self.p["run_near"] * (bot < g + low + pad)
        self.fade = fade; return C, D, G
    # one slot is never used: some games ignore the release of a very short press, and then it jumps highest of all
    HOLDS = [(h, d, 0) for h in (2, 3, 4, 6, 9) for d in (99, 3, 4, 5, 6, 7, 8, 9, 10, 12) if d > h]; TWICE = [(h, 99, k) for h in (2, 4) for k in (4, 6, 8, 10, 12)]
    def options(self): return (self.HOLDS if self.down else [q for q in self.HOLDS if q[1] == 99]) + (self.TWICE if self.double else [])
    def fly(self, C, G, start, path, late=True):
        """Cost, first free slot and end height of flights from tick start. path: heights, flights x ticks. We land where we come down on the ground."""
        n, L = path.shape; js = start + np.arange(L); ok = js < len(C); jj = np.minimum(js, len(C) - 1); g = G[jj][None]; was = np.concatenate([path[:, :1], path[:, :-1]], 1); down = (path < was - 1e-6) & (path <= g) & (was >= g - np.maximum(4, .5 * (was - path))) & (np.arange(L)[None] > 0)
        inside = (path < g - 4) & ~down; land = np.where(down.any(1), down.argmax(1), L - 1); iy = np.clip(np.rint((path - self.y0) / 2), 0, C.shape[1] - 1).astype(int); c = np.where(ok[None], C[jj[None], iy] + 60 * self.fade[jj][None] * ((path < self.y0) | inside), 0); c[np.arange(L)[None] > land[:, None]] = 0
        return c.sum(1) + .01 * land + (self.p["run_late"] * np.minimum(start + land, J) if late else 0) + .3, land, (start + land + self.safe) // SUB
    def plan(self, C, D, G, slot, air, y):
        """Fill the table of the best that can be done from standing at each slot, then read our keys out of it."""
        H = self.eye.gray.shape[0]; P0 = self.PAST; self.safe = SUB + (2 if self.phys.err < .006 else SUB); opts = self.options(); base = self.phys.path([o[0] for o in opts], [o[1] for o in opts]) * H; V = np.zeros(N + 60); act = [None] * (N + 1)
        for i, (h, d, k) in enumerate(opts):
            if k: base[i, k * SUB:] = base[i, k * SUB - 1] + base[[o[:2] for o in opts].index((3, 99))][:AIR - k * SUB]
        C, D, G = C[P0:], D[P0:], G[P0:]; T = np.arange(1, AIR + 1) * TICK; drop0 = -self.phys.p[1] * H * T * T / 2; iy = np.clip(np.rint((G - self.y0) / 2), 0, C.shape[1] - 1).astype(int); on = C[np.arange(len(C)), iy]; hs = np.where(G > -999, G, np.nan)
        fresh = not air and (slot * SUB - self.down_at < 3 or self.cmd.get(slot - 1, 0) & 1)
        for i in range(N - 1, -1, -1):
            s = i * SUB; g = G[s]
            if g < -999: V[i] = 60 * self.fade[s]; continue                     # nobody stands here
            step = G[s:min(s + SUB + 1, J)]; run = on[s:s + SUB].sum() + V[i + 1]
            if (step > g + 4).any(): run += 60 * self.fade[s]                  # we run into a wall
            elif (step < g - 4).any(): c, _, to = self.fly(C, G, s, g + drop0[None], False); run = float(c[0] + V[min(int(to[0]), N + 59)])      # we run off an edge
            best, what = run, None
            if self.down: duck = D[s:s + SUB].sum() + .12 + (run - on[s:s + SUB].sum()); best, what = (duck, "duck") if duck < best - 1e-9 else (best, what)
            c, _, to = self.fly(C, G, s, g + base); c = c + V[np.minimum(to, N + 59)]; k = int(c.argmin())
            if c[k] < best - 1e-9: best, what = c[k], k
            if i == 0 and fresh and what not in (None, "duck"): best, what = run, None      # only just landing, or the key is still down from a press that came too early: it must come up first
            V[i], act[i] = best, what
        keys = [[] for _ in range(N + 99)]; i = 0
        if air:
            now = self.heights(air, slot, AIR)[None] + self.fix; ways = [(None, None, None)]; paths = [now]
            if air[0] == "jump":
                _, s, y0, held, holding, drop, twice = air; since = slot - s
                if drop is not None: ways = [(held, drop, 0)]                 # keep the down key pressed until we are there: some games stop the fast fall when it comes up
                if not twice and drop is None:
                    ways = [(h, 99, 0) for h in ([held + q for q in range(7)] if holding else [held]) if h > 1 or not holding]
                    if self.down: ways += [(h, since + z, 0) for h in ([held, held + 1, held + 2] if holding else [held]) for z in range(9) if h > 1 and since + z >= h]
                    p = self.phys.path([a[0] for a in ways], [a[1] for a in ways]) * H; paths = [y0 + self.fix + p[:, since * SUB:]] if since * SUB < AIR - 3 else paths
                    if since * SUB >= AIR - 3: ways, paths = [(held, 99, 0)], [now]
                    elif self.double:
                        h = max(2, held); q = self.phys.path([3], [99])[0] * H; full = np.concatenate([[y0 + self.fix], y0 + self.fix + self.phys.path([h], [99])[0] * H])
                        for z in range(1 if holding else 0, 9): at = (since + z) * SUB; r = np.concatenate([full[since * SUB + 1:at + 1], full[min(at, AIR)] + q])[:paths[0].shape[1]]; ways.append((h, 99, since + z)); paths.append(r[None])
            p = np.concatenate(paths); c, _, to = self.fly(C, G, 0, p); tot = c + V[np.minimum(to, N + 59)] + np.array([.01 * (a[1] not in (99, None)) + .1 * bool(a[2]) for a in ways]); k = int(tot.argmin()); h, d, z = ways[k]; i = int(to[k]); self.risk = float(tot[k])
            if h is not None:
                for q in range(min(i, 12)):
                    if q < h - since or z and 0 <= q + since - z < 3: keys[q] = [self.jump]
                    elif self.down and d != 99 and q + since >= d: keys[q] = [self.down]
                if 1 <= i <= N: keys[i - 1] = [k for k in keys[i - 1] if k != self.jump]
            elif holding if air[0] == "jump" else False: keys[0] = [self.jump]
        else: self.risk = float(V[0])
        while i < 4:
            a = act[i]
            if a is None: i += 1
            elif a == "duck": keys[i] = [self.down]; i += 1
            else:
                h, d, z = opts[a]; _, _, to = self.fly(C, G, i * SUB, G[i * SUB] + base[a:a + 1]); L = max(1, int(to[0]) - i)
                for s in range(L - 1):
                    if s < h or z and 0 <= s - z < 3: keys[i + s] = [self.jump]
                    elif d != 99 and s >= d: keys[i + s] = [self.down]
                i += L
        return keys[:4]
    def practise(self, C, G):
        """On open ground: jumps with short and long presses, a fast fall and a duck, so that we know how we move before it matters."""
        todo = [(2, 99), (5, 99), (3, 99)] + ([(2, 7), (0, 0), (4, 6)] if self.down else [(2, 99)]) + [(8, 99), (2, 99)]; x, w, _ = self.box
        if self.lesson >= len(todo) or C[:30 * SUB, int(-self.y0 / 2)].any() or G[:30 * SUB].max() - G[:30 * SUB].min() > 3 or self.pace and (self.right - x - w) < 1.25 * self.pace or any(u.v is None or abs(u.v) > .05 * self.eye.gray.shape[1] for u in self.things): return None      # when we see little more than a second ahead, no ground is open
        h, d = todo[self.lesson]; self.lesson += 1; return [[self.down]] * 4 if h == 0 else [[self.jump] if s < h else [self.down] if s >= d else [] for s in range(4)]

    # ---- the end of a run
    def game_over(self): self.things = []; self.began = None; self.pace = None; self.air = None; self.dead = self.blind = 0; self.ends = []; self.rest = []; self.strata = []
    def crashed(self, slot):
        """Everything stands still: start again with whatever the brief says does that, one try after the other."""
        t = self.eye.t; self.why = "crashed: start again"
        if self.dead == 2:
            for u in self.things:
                if self.touches(u, .15): self.kind[u.hue] = -3
            self.things = []; self.began = None; self.air = None; self.tries = 0
        if t - self.tap < .39: return self.send([[]] * 4, slot)
        self.tap = t; self.cmd = {}; e = self.eye; again = list(self.b.again) or [m for m in self.b.first]; ways = [("key", k) for g, k in again if g == "key" and k not in self.a.hands_off] or ([("key", self.jump)] if not any(g == "click" for g, _ in again) or self.jump == "@click" else [])
        if any(g == "click" for g, _ in again) and self.jump != "@click": ways = [("at", b) for b in e.buttons()[:3]] + [("at", (e.W / 2, e.H / 2))] + ways
        if any(g == "key" and k in self.a.hands_off for g, k in again): self.a.still_since = min(self.a.still_since, t - 99)      # a key that is only for starting again: the agent has it
        ways = [self.works] * (self.works is not None) + ways; how, what = self.tried = ways[self.tries % len(ways)]; self.tries += 1; return self.prog().hold(what, 100).hold((), 100) if how == "key" else self.prog().click(*what)
    def lesson_page(self, slot):
        """Something blinks, but the world stands still: a lesson that waits for one move, or a page over the game. Try each move in turn, ducking first:
        jumps in the air may be counted."""
        self.why = "the world stands still: trying each move"; self.air = None; self.things = []; self.rest = []; self.began = None; j, d = self.jump, self.down; b = self.eye.buttons()[:2]
        moves = ([[[d]] * 12] if d else []) + [[[j], [j], [], []] * 2] + [[[j], [j], [], [], [], [j], [j], []]] + [q for q in b]; m = moves[((self.idle - 5) // 4) % len(moves)]; k = (self.idle - 5) % 4
        if isinstance(m, tuple): return self.prog().click(*m).hold((), 50) if k == 0 else self.send([[]] * 4, slot)
        m = m + [[]] * (16 - len(m)); return self.send(m[4 * k:4 * k + 4], slot)
    def touches(self, u, more=0.):
        x, w, h = self.box; y = self.y or 0; return u.x < x + w * (1 + more) and u.x + u.w > x - w * more and u.bot.min() < y + h * (1 + more) and u.top.max() > y - h * more
    y = None; fix = 0.; sure_ground = False; works = tried = still = None; paired = (); off = trust = idle = 0; proof = -9.; seen = None; right = 0; down_at = -99; gone = 0.; strata = (); last = None
    def hops(self, slot): beat = round(self.eye.t / .2) % 7 == 3; self.still = self.eye.img.copy() if beat else self.still; return self.send([[self.jump] if beat and i < 2 else [] for i in range(4)], slot)
    def step(self):
        e, t = self.eye, self.eye.t; slot = round((t + .2) / SLOT); now = slot - 4; self.alive = t if self.dead < 12 else -9
        self.dead = self.dead + 1 if e.change < .0002 else 0
        if self.dead >= 2: return self.crashed(slot)
        self.idle = self.idle + 1 if float((e.diff > 18).any(0).mean()) < .15 else 0
        if self.idle > 4: return self.lesson_page(slot)
        if self.began is None:
            if self.tried: self.works = self.tried
            self.began = t; self.rest = []; self.strata = []; self.cmd = {}; self.air = None; self.pace = self.paces.get(0, None); self.things = []; self.y = None
        if t - max(self.proof, self.began) > 6:                                # nothing has come toward us for a long time: the run is over, though something still glitters
            self.why = "nothing comes any more: start again"
            if t - self.tap > 1.2: self.tried = None; self.dead = 3; p = self.crashed(slot); self.dead = 0; self.why = "nothing comes any more: start again"; self.air = None; self.y = 0.; return p
        fg = self.mask(); lab, ps = self.pieces(fg); H, W = fg.shape
        if self.seen is None or len(self.seen) != W: self.seen = np.zeros(W, int)
        self.seen += (e.diff > 18).sum(0) > 2; c = np.flatnonzero(self.seen > 4); self.right = int(c[-1]) + 1 if len(c) and self.n > 30 else W      # the game may not fill the picture
        if self.look is None:
            self.find_me(fg, ps); self.why = "who am I? hopping to find out"
            if self.look is None: return self.hops(slot)
        air = self.air; foot = self.where(fg, self.floor - (self.y or 0) if self.floor is not None and self.blind < 5 else None); x, w, h = self.box; self.rest = self.rest[-5:] + [foot if foot is not None else -99]
        if self.floor is None:                                                 # we know our picture, but not yet where the ground is
            self.why = "where is the ground?"; r = self.rest
            if len(r) > 2 and max(r[-3:]) - min(r[-3:]) < 1.5 and foot is not None: self.floor = foot; self.y = 0.; air = None
            else: return self.hops(slot) if len(r) > 5 and foot is None else self.send([[]] * 4, slot)
        F = self.floor; y = None if foot is None else F - foot; still = foot is not None and len(self.rest) > 2 and max(self.rest[-3:]) - min(self.rest[-3:]) < 1.5; S = self.surface(foot if air is None or still else None); guess = self.y if self.y is not None else 0.; g0 = float(self.under(S, 1)[0]); g0 = g0 if g0 > -999 else (guess if air is None else -1e4)
        if self.gaps and self.soil and y is not None and len(self.rest) > 2 and max(self.rest[-3:]) - min(self.rest[-3:]) < 1.5:      # we stand: does the ground we see agree?
            self.trust += 1 if abs(float(np.median(S[x + w // 4:x + w - w // 4])) - y) < 4 else -1; self.trust = min(self.trust, 12)
            if self.trust < -6: self.gaps = False; S = np.zeros(W); g0 = 0.
        ducking = self.down and air is None and all(self.cmd.get(now - i, 0) & 2 for i in (1, 2)); self.fix = 0.
        if ducking:
            b = int(F - guess); col = fg[max(0, b - h - 2):b, x + w // 4:x + w - w // 4].any(1); r = np.flatnonzero(col)
            if len(r) and self.plain and not any(u.x < x + 1.6 * w for u in self.things): self.ducks = self.ducks[-8:] + [len(col) - int(r[0])]; self.low = float(np.median(self.ducks))
            y = guess
        self.blind = self.blind + 1 if y is None else 0
        if air and still and (air[0] == "fall" or now - air[1] > 5): air = None; guess = y      # nobody hangs in the air: we stand on something
        if air and y is None and guess < min(0., S[S > -999].min(initial=0.)) - .15 * H: air = None; guess = 0.      # we lost sight of ourselves
        if y is not None and not ducking:
            if air:
                since = now - air[1]; jumped = air[0] == "jump"
                if jumped and y < g0 + .02 * H and guess > g0 + .06 * H and since >= 3 and abs(y - air[2]) < .02 * H and self.heights(air, now, 1)[0] > guess - .02 * H + (0 if since < 6 else 9e9): air = None; y = guess = max(y, g0)      # the press did nothing
                else:
                    if jumped and since >= 1 and not air[6] and y > g0 + .01 * H: self.phys.add(since * SLOT, (12 if air[4] else air[3]) * SLOT, (99 if air[5] is None else air[5]) * SLOT, (y - air[2]) / H)
                    if abs(y - guess) > .07 * H and self.last is not None and self.phys.err < .03: air = ("fall", now, y, (y - self.last) / e.dt - self.phys.p[1] * H * e.dt / 2); guess = y; jumped = False      # not where we thought: go by the last two pictures
                    self.fix = max(-.06 * H, min(.06 * H, y - guess)); self.flew = air if jumped and not air[6] and abs(g0 - air[2]) < 3 else None
            else:
                if getattr(self, "flew", None) and y < g0 + .01 * H: f = self.flew; self.phys.add((now - f[1]) * SLOT, f[3] * SLOT, (99 if f[5] is None else f[5]) * SLOT, -1.)
                self.flew = None
                if y > g0 + .04 * H: G = self.phys.p[1] * H; top = max(y - g0, .8 * self.phys.path([2], [99])[0].max() * H); air = ("fall", now, y, -float(np.sqrt(2 * G * (top - y + g0))))      # higher than we thought: still coming down
                elif abs(y - guess) < .05 * H and self.gaps: guess = y if g0 < -999 or abs(g0 - y) > 5 else g0
            self.y = y
        self.last = y
        if self.phys.n != getattr(self, "fitted", -1): self.fitted = self.phys.n; self.phys.fit()
        b = int(F - (y if y is not None else guess)); body = fg.copy(); body[max(0, b - (int(self.low or .6 * h) if ducking else h) - 1):b + 1, max(0, x - 1):x + w + (w // 2 if ducking else 1)] = 0
        if self.gaps and self.soil: rows = np.arange(H)[:, None]; body[rows >= np.where(S > -999, F - S, H)[None]] = 0; self.edges(S)
        else: body[int(F) + 2:] = 0
        lab, ps = self.pieces(body)
        for u in self.things:
            if u.n > 1 and self.touches(u, -.1) and self.greedy: self.kind[u.hue] = self.kind.get(u.hue, 0) + 1
        self.follow(ps, lab, S); S = self.boards(S); self.lastS = S; C, D, G = self.blocked(S); y = guess if air is None or y is None else y
        for i in range(4): air, y = self.forward(air, now + i, y, G[i * SUB:(i + 1) * SUB])
        self.air, self.y = air, y; keys = self.practise(C, G) if not air and not any(self.cmd.get(slot - i, 0) for i in (1, 2, 3)) and self.phys.n < 60 else None
        if keys is None: keys = self.plan(C, D, G, slot, air, y)
        else: self.risk = 0
        self.why = f"{'in the air' if air else 'running'}, height {F - foot if foot is not None else -1:.0f} ({guess:.0f}), {len(self.things)} ahead, speed {(self.pace or 0) * e.k:.0f}, risk {self.risk:.1f}, fit {self.phys.err * H:.1f}"
        return self.send(keys, slot)

def pick(a):
    """Some runners turn gravity over instead of jumping."""
    from flip import Flip
    return Flip(a) if a.brief.has(r"\bgravity\b") else Run(a)
