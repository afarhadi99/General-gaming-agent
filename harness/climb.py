"""Games where we bounce by ourselves from platform to platform, higher and higher, and can only steer sideways.

1. Platforms are flat bars that differ from what surrounds them and whose colours are rare in the picture. All of them slide down together when the
   view climbs: that shift gives a height that stays the same while the picture moves.
2. We are what moves against the platforms, up and down all the time, and goes the way we push.
3. Learned while playing: how high we bounce, how fast we fall, our top speed, how quickly we start and stop, and whether a colour of platform holds.
4. Among the platforms that we can still reach on the way down, take the one from which the next ones up can be reached best, and steer to land on it.

Work is a fixed amount for every picture. Nothing is known about any particular game."""
import re
import cv2, numpy as np
from skills import Skill

T, SLOT = .2, .05

class Bar:
    __slots__ = ("x", "y", "w", "h", "code", "v", "age")
    def __init__(s, x, y, w, h, code): s.x, s.y, s.w, s.h, s.code, s.v, s.age = x, y, w, h, code, 0., 0

class Climb(Skill):
    name = "climbing"
    resign = False
    def __init__(self, a):
        super().__init__(a); b = self.b; self.L, self.R = b.dirs.get("left", "ArrowLeft"), b.dirs.get("right", "ArrowRight")
        self.wrap = bool(re.search(r"\bwrap\w*|other side|around the (?:sides?|edges?)|through the (?:sides?|walls?|edges?)", b.text.lower())); self.born = self.eye.t; self.found = 0
        self.speed, self.start, self.stop = None, .12, .12; self.rises, self.pulls, self.runs, self.fits = [], [], [], []; self.holds = {}; self.look = None; self.forget()
    def forget(self):
        """A new run begins."""
        self.me = None; self.bars = []; self.high = 0.; self.old = []; self.tracks = []; self.path = []; self.sent = [0] * 4; self.acted = [0] * 4; self.lost = 0; self.k = 0; self.base = None; self.goal = None; self.since = self.eye.t
    def game_over(self): self.forget()
    def marks(self):
        k = self.eye.k; m = [((b.x + b.w / 2) * k, (b.y - self.high) * k, (0, 255, 0)) for b in self.bars]
        if self.goal: m.append(((self.goal.x + self.goal.w / 2) * k, (self.goal.y - self.high) * k, (255, 0, 255)))
        return m + ([(self.me[0] * k, (self.me[1] - self.high) * k, (0, 0, 255))] if self.me else [])

    # ---- what the picture shows. x, y: pixels of the small picture; heights are world heights, down is more ----
    def find_bars(self):
        img = self.eye.img; H, W = img.shape[:2]; code = (img[..., 0] >> 5).astype(np.int32) * 64 + (img[..., 1] >> 5) * 8 + (img[..., 2] >> 5); share = np.bincount(code.ravel(), minlength=512) / code.size
        small = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA); k = max(9, int(.05 * H)) | 1; near = cv2.resize(cv2.medianBlur(small, min(k, 31)), (W, H), interpolation=cv2.INTER_LINEAR); d = cv2.absdiff(img, near); d = cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2])
        fg = ((d > 26) & (share[code] < .035)).astype(np.uint8); fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((2, max(5, W // 40)), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(fg); out = []
        for x, y, w, h, a in st[1:]:
            if .035 * W < w < .4 * W and h < .07 * H and w > 1.8 * h and a > .45 * w * h: out.append(Bar(float(x), float(y), float(w), float(h), int(np.bincount(code[y:y + h, x + w // 4:x + w - w // 4].ravel(), minlength=1).argmax())))
        return sorted(out, key=lambda b: -b.w * b.h)[:40]
    def scroll(self, new):
        """How far the platforms slid down since the last picture: most of them agree."""
        votes = [round(n.y - (o.y - self.high)) for n in new for o in self.bars if abs(n.w - o.w) < 5 and abs(n.x - o.x) < 5 and n.code == o.code and -.12 * self.H < n.y - (o.y - self.high) < .5 * self.H]
        if not votes: return 0.
        v = np.array(votes); c = [(int((np.abs(v - q) < 3).sum()), -abs(q), q) for q in set(votes)]; best = max(c); return float(np.median(v[np.abs(v - best[2]) < 3]))
    def moving(self, dy):
        """What moves against the platforms: it differs from each of the last two pictures, laid over this one."""
        img = self.eye.img; self.old = [(p, s + dy) for p, s in self.old if p.shape == img.shape][-2:]; m = None; H, W = img.shape[:2]; low, high = cv2.erode(img, np.ones((3, 3), np.uint8)), cv2.dilate(img, np.ones((3, 3), np.uint8))
        for p, s in self.old:
            q = cv2.warpAffine(p, np.float32([[1, 0, 0], [0, 1, round(s)]]), (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE); d = cv2.max(cv2.subtract(low, q), cv2.subtract(q, high)); d = cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2]); still = cv2.absdiff(img, p); still = cv2.max(cv2.max(still[..., 0], still[..., 1]), still[..., 2]) if abs(s) > 3 else None
            if still is not None: d = np.minimum(d, still)                    # a pattern behind the game stands still while the platforms slide
            m = d if m is None else np.minimum(m, d)
        self.old.append((img.copy(), 0.))
        if m is None or len(self.old) < 3: return []
        m = cv2.morphologyEx(cv2.morphologyEx((m > 24).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(m); out = []
        for i, (x, y, w, h, a) in enumerate(st[1:], 1):
            if .012 * W < w < .2 * W and .015 * H < h < .25 * H and a > .25 * w * h and w < 3 * h: c = img[lab == i] >> 5; out.append((float(x), float(y), float(w), float(h), np.bincount(c[:, 0].astype(np.int32) * 64 + c[:, 1] * 8 + c[:, 2], minlength=512) / len(c)))
        return sorted(out, key=lambda b: -b[2] * b[3])[:12]

    # ---- every picture ----
    def step(self):
        e = self.eye; self.H, self.W = e.gray.shape; self.k += 1
        new = self.find_bars(); dy = self.scroll(new); self.high -= dy; things = self.moving(dy)
        for b in new:
            b.y += self.high; o = min(self.bars, key=lambda o: abs(o.y - b.y) * 3 + abs(o.x - b.x), default=None)
            if o is not None and abs(o.y - b.y) < 4 and abs(o.x - b.x) < .12 * self.W and abs(o.w - b.w) < 6: b.age = o.age + 1; v = (b.x - o.x) / T; b.v = 0. if abs(v) < 8 else v if o.age < 1 else .5 * o.v + .5 * v
        seen = [o for o in self.bars if o.age > 1 and o.y - self.high < .97 * self.H and not any(abs(o.y - b.y) < 6 and b.x < o.x + o.w and o.x < b.x + b.w for b in new) and self.me and abs(self.me[0] - o.x - o.w / 2) < o.w and abs(self.me[1] - o.y) < .15 * self.H]      # hidden behind us
        for o in seen: o.age = 1
        me = self.me; self.bars = [b for b in new if not (me and abs(b.x + b.w / 2 - me[0]) < .5 * me[4] + 3 and b.w < 1.3 * me[4] and me[1] - me[5] - 4 < b.y < me[1] - 3)] + seen; self.whoami(things)
        self.in_game = self.me is not None                                  # then a button that seems to wait is only a part of the page
        if self.me is None:
            if e.t - self.born > 30 and not self.found: self.resign = True
            d = (1, 1, -1, -1)[self.k % 4]; self.acted, self.sent = self.sent, [d] * 4; self.why = f"which one am I? {len(things)} things move, {len(self.bars)} platforms"; return self.press(self.sent)
        return self.steer()
    def press(self, keys):
        p = self.prog(); i = 0
        while i < 4:
            n = i
            while n < 4 and keys[n] == keys[i]: n += 1
            p.hold({1: self.R, -1: self.L}.get(keys[i]) or (), 50 * (n - i)); i = n
        return p

    def whoami(self, things):
        """me = middle x, feet (world), vx, vy, width, height."""
        lies = lambda x, y, w, h: any(min(x + w, b.x + b.w) - max(x, b.x) > .7 * w and abs(y + h / 2 + self.high - b.y - b.h / 2) < .6 * max(h, b.h) and h < 2 * b.h + 4 for b in self.bars)      # a platform that slides to and fro is not us
        now = [(x + w / 2, y + h + self.high, w, h, c) for x, y, w, h, c in things if not lies(x, y, w, h)]
        if len(self.path) > 9 and np.ptp([p[2] for p in self.path[-9:]]) < .05 * self.H: self.me = None; self.look = None; self.tracks = []; self.path = []; self.fits, self.glides = [], []      # whoever does not bounce is not us
        if self.me:
            px, py, vx, vy = self.guess(self.acted); w, h = self.me[4:]; best = None
            for q in now:
                far = abs(q[0] - px) / (.15 * self.W) + abs(q[1] - py) / (.3 * self.H); far = min(far, abs(abs(q[0] - px) - self.around()) / (.1 * self.W) + abs(q[1] - py) / (.3 * self.H)) if self.wrap or min(px - self.span()[0], self.span()[1] - px) < self.me[4] and abs(q[0] - px) > .6 * (self.span()[1] - self.span()[0]) else far; far = far if self.lost < 2 else min(far, .35 + .1 * far); s = 1.2 * float(np.minimum(q[4], self.look).sum()) - far - .5 * abs(np.log(q[2] / w)) - .5 * abs(np.log(q[3] / h))
                if best is None or s > best[0]: best = (s, q)
            if best and best[0] > -.35:
                x, y, w1, h1, c = best[1]; ox, oy = self.me[:2]; self.lost = 0; mx, my = (x - ox) / T, (y - oy) / T
                self.wrap |= abs(x - ox) > .7 * (self.span()[1] - self.span()[0]) and abs(y - py) < .12 * self.H
                if self.wrap and abs(x - ox) > .5 * (self.span()[1] - self.span()[0]) and abs(abs(x - px) - self.around()) > 3: self.loop = float(np.clip(abs(x - self.run(ox, vx, self.acted)[0]), .8 * self.around(), 1.4 * self.around()))
                if abs(mx) < 1.2 * self.W: self.learn(x, y, mx, my)
                w, h = .9 * w + .1 * np.clip(w1, .6 * w, 1.6 * w), .9 * h + .1 * np.clip(h1, .6 * h, 1.6 * h); self.look = .9 * self.look + .1 * c
                g = self.pull(); up = self.bounce(); vy = my + .5 * g * T
                if self.path and my < 0 and self.path[-1][3] > 0: vy = my + .5 * g * T                     # thrown up a moment ago
                self.me = (x, y, .5 * self.speed_now(vx) + .5 * mx if abs(x - px) < .05 * self.W else mx, vy, w, h); self.path = (self.path + [(self.eye.t, x, y, my)])[-40:]; return
            self.lost += 1; self.me = (px, py, vx, vy, w, h)
            if self.lost > 5: self.me = None; self.tracks = []
            return
        d = self.acted[0]; out = []
        for q in now:
            t = min((t for t in self.tracks if .5 < t[0][2] / q[2] < 2 and .5 < t[0][3] / q[3] < 2), key=lambda t: abs(t[0][0] - q[0]) + abs(t[0][1] - q[1]) - .1 * self.H * float(np.minimum(t[0][4], q[4]).sum()), default=None)
            if t is None or abs(t[0][0] - q[0]) > .3 * self.W or abs(t[0][1] - q[1]) > .4 * self.H: out.append((q, 0., 0, [])); continue
            dx, dy = q[0] - t[0][0], q[1] - t[0][1]; s = .85 * t[1] + (.6 if abs(dy) > .02 * self.H else -.2) + ((1. if dx * d > 1.5 else -.6 if dx * d < -1.5 else -.2) if d else 0.) + .4 * float(np.minimum(t[0][4], q[4]).sum()); out.append((q, s, t[2] + 1, t[3] + [(t[3][-1][2] / T if t[3] else 0., tuple(self.acted), dx)]))
        if self.look is not None: out = [(q, s + 2.5 * float(np.minimum(q[4], self.look).sum()) - .5, n, f) for q, s, n, f in out]
        self.tracks = out; best = max(out, key=lambda t: t[1], default=None)
        if best and (best[1] > 2.6 and best[2] > 1 or self.look is not None and best[1] > 1.3): q = best[0]; self.me = (q[0], q[1], 0., 0., q[2], q[3]); self.look = q[4] if self.look is None else self.look; self.path = [(self.eye.t, q[0], q[1], 0.)]; self.found += 1; self.lost = 0; [self.note_step(*f) for f in best[3][-8:]]; self.fit(); self.me = (q[0], q[1], best[3][-1][2] / T if best[3] else 0., 0., q[2], q[3])

    # ---- how we move ----
    def span(self):
        """The part of the picture between the walls."""
        b = [q for q in self.bars if q.code in self.holds] if self.holds else self.bars
        if b: lo, hi = min(q.x for q in b), max(q.x + q.w for q in b); self.wide = (min(self.wide[0], lo), max(self.wide[1], hi)) if self.wide else (lo, hi)
        return self.wide or (0, self.W)
    wide = loop = None
    def around(self): lo, hi = self.span(); return self.loop or 1.1 * (hi - lo) + self.me[4]      # how far apart the two edges are for somebody who goes round
    def pull(self): return float(np.median(self.pulls)) if len(self.pulls) > 2 else 2.2 * self.H
    def bounce(self): return float(np.percentile(self.rises, 60)) if self.rises else .25 * self.H
    def fast(self): return self.speed or .5 * self.W
    def speed_now(self, v): return float(np.clip(v, -1.2 * self.fast(), 1.2 * self.fast()))
    def run(self, x, v, keys, s=None):
        a, b = s or (self.start, self.stop); V = self.fast()
        for d in keys: v = d * V + (v - d * V) * np.exp(-SLOT / a) if d else v * np.exp(-SLOT / b); x += v * SLOT
        return x, v
    def fall(self, y, v, t): return y + v * t + .5 * self.pull() * t * t, v + self.pull() * t
    def guess(self, keys):
        """Where these keys take us in one step."""
        x, y, vx, vy = self.me[:4]; nx, v = self.run(x, vx, keys); yy, w = self.fall(y, vy, T)
        if vy >= -.1 * self.H:
            for b in self.bars:
                if b.x - .3 * self.me[4] < nx < b.x + b.w + .3 * self.me[4] and y <= b.y + 4 and yy >= b.y: t = max(0., (b.y - y) / max(1., .5 * (vy + w))); up = (2 * self.pull() * self.bounce()) ** .5; yy, w = self.fall(b.y, -up, max(0., T - t)); break
        if self.wrap:
            lo, hi = self.span(); L = self.around(); m = (L - hi + lo) / 2; nx = nx + L if nx < lo - m else nx - L if nx > hi + m else nx
        return nx, yy, v, w
    def learn(self, x, y, mx, my):
        P = self.path
        if len(P) > 1:
            a = (my - P[-1][3]) / T
            if a > 0 and P[-1][3] * my > 0 or a > .3 * self.H and P[-1][3] < 0: self.pulls = (self.pulls + [a])[-25:]
            if P[-1][3] > 0 and my < 0: self.base = max(p[2] for p in P[-2:]); self.landed(x)
            if P[-1][3] < 0 and my < 0 and self.base is not None:                  # two steps up in a row: from there the curve tells how high we get, for the top lies between two pictures
                v = my + .5 * self.pull() * T; r = self.base - y + v * v / 2 / self.pull()
                if v < 0 and r > .04 * self.H: self.rises = (self.rises + [r])[-15:]
                self.base = None
        if self.me and not self.lost and abs(x - self.me[0]) < .4 * self.W: self.note_step(self.me[2], tuple(self.acted), x - self.me[0]); self.fit()
    def note_step(self, v, keys, dx):
        """Steps without a push say little about our speed, so they never crowd out the others."""
        if any(keys): self.fits = (self.fits + [(v, keys, dx)])[-20:]
        else: self.glides = (self.glides + [(v, keys, dx)])[-8:]
    glides = []
    def fit(self):
        """Top speed, and how quickly we start and stop: the numbers that explain our last steps best."""
        if len(self.fits) < 3 or self.k % 3 and len(self.fits) > 6: return
        F = self.fits + self.glides; now = self.speed or 0.; best = None; v0 = np.array([f[0] for f in F]); keys = np.array([f[1] for f in F]); dx = np.array([f[2] for f in F])
        for V in ([now * q for q in (.9, 1., 1.12)] if now else []) + [q * self.W for q in (.1, .16, .25, .4, .6, .9, 1.3)]:
            for a in (.02, .1, .25, .6):
                for b in (.02, .1, .3, .8, 1e6):
                    x, v = 0., v0
                    for q in range(4): d = keys[:, q]; v = np.where(d != 0, d * V + (v - d * V) * np.exp(-SLOT / a), v * np.exp(-SLOT / b)); x = x + v * SLOT
                    c = float(np.minimum(np.abs(x - dx), .06 * self.W).sum()) + .002 * self.W * (abs(a - .1) > .01) + .002 * self.W * (b > .1)
                    if best is None or c < best[0]: best = (c, V, a, b)
        self.speed, self.start, self.stop = best[1:]
    stays = 0; last = None
    def landed(self, x):
        b = min((b for b in self.bars if b.x - .6 * self.me[4] < x < b.x + b.w + .6 * self.me[4]), key=lambda b: abs(b.y - self.base), default=None)
        if b is not None and abs(b.y - self.base) < .1 * self.H: self.holds[b.code] = self.holds.get(b.code, 0) + 1; same = self.last is not None and abs(self.last - b.y) < 8; self.stays = self.stays + 1 if same else 0; self.last = self.base = b.y      # always the same platform? Then dare more

    # ---- where to ----
    def when(self, y, v, top):
        """Seconds until our feet come down onto this height, or None."""
        g = self.pull(); peak = y - v * v / 2 / g if v < 0 else y
        if peak > top - 2: return None
        return (-v + (max(0., v * v + 2 * g * (top - y))) ** .5) / g
    def steer(self):
        x, y, vx, vy = self.guess(self.sent); w = self.me[4]; lo, hi = self.span(); V = max(self.fast(), .05 * self.W * max(0, self.stays)) * (1 + .12 * max(0, self.stays - 2)); up = (2 * self.pull() * self.bounce()) ** .5; air = self.when(0., -up, 0.) or 1.; best = None; m = .25 * w
        def gap(a, b, x):
            """How far sideways to a stretch, perhaps around the edge."""
            q = a - x if x < a else b - x if x > b else 0.
            if self.wrap and hi - lo > .2 * self.W: q = min((q, *(((a + s) - x if x < a + s else (b + s) - x if x > b + s else 0.) for s in (-self.around(), self.around()))), key=lambda v: abs(v) + .12 * self.W * (abs(v) > .4 * (hi - lo) or v != q))
            return q
        def reach(d, v, t):
            """How far we get that way in this time, from this speed."""
            v = v if d > 0 else -v; return max(2., .92 * (V * t + (v - V) * self.start * (1 - np.exp(-t / self.start))))
        for b in self.bars:
            sy = b.y - self.high
            if sy > .985 * self.H or sy < .01 * self.H: continue
            t = self.when(y, vy, b.y)
            if t is None: continue
            bx = b.x + b.v * min(t, 1.); d = gap(bx + min(m, .3 * b.w), bx + b.w - min(m, .3 * b.w), x); need = abs(d) / reach(d, vx, t)
            if need > 1.05: continue
            peak = y - vy * vy / 2 / self.pull() if vy < 0 else y; tight = max(0., .15 - (b.y - peak) / self.bounce()) / .15      # just above the top of our flight: a small mistake and we miss it
            nxt = 0.                                                         # what could be reached from there?
            for c in self.bars:
                if c is b or not 4 < b.y - c.y < .92 * self.bounce(): continue
                tt = self.when(b.y, -up, c.y)
                if tt and (z := gap(c.x, c.x + c.w, b.x + b.w / 2)) is not None and abs(z) < .8 * reach(z, 0., tt): nxt = max(nxt, (b.y - c.y) / self.H)
            s = (self.me[1] - b.y) / self.H + .8 * nxt - .05 * self.stays * (self.last is not None and abs(self.last - b.y) < 8) - .4 * max(0., need - .5) - .2 * tight - .1 * (abs(b.v) > 0) - .15 * (sum(self.holds.values()) > 6 and b.code not in self.holds) + .12 * (self.goal is not None and abs(self.goal.y - b.y) < 5) - .6 * (sy > .93 * self.H)
            if best is None or s > best[0]: best = (s, b, d, t)
        if best is None:                                                      # nothing within reach: towards the nearest one below us
            low = [b for b in self.bars if b.y > y]; b = min(low, key=lambda b: abs(gap(b.x, b.x + b.w, x)), default=None); self.goal = b; d = gap(b.x + .2 * b.w, b.x + .8 * b.w, x) if b else (lo + hi) / 2 - x; t = .4
        else: self.goal, d, t = best[1:]
        near = None
        for a in (0, 1, -1):
            for n in range(1, 5) if a else (4,):
                for z in (0, -a) if a and n < 4 else (0,):
                    keys = [a] * n + [z] * (4 - n); q, v = self.run(0., vx, keys); rest = q + v * min(self.stop, t, .3) - d; c = abs(rest) + .02 * w * (a != 0) + .01 * w * (z != 0)
                    if near is None or c < near[0]: near = (c, keys)
        self.acted, self.sent = self.sent, near[1]; self.why = f"{len(self.bars)} platforms, going {d:+.0f} in {t:.1f}s, bounce {self.bounce() / self.H:.2f}, fall {self.pull() / self.H:.1f}, speed {self.fast() / self.W:.2f} {self.start} {self.stop}"
        return self.press(self.sent)
