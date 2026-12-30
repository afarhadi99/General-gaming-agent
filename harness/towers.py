"""Tower defence: things walk along a road, and we buy towers beside it.

Nothing about a game is known in advance. The skill presses buttons until something walks, reads the road from where it walks,
clicks the square that sees the most road, learns from the picture which of the things that pop up builds, and goes on from there.
Where towers are chosen first and placed afterwards, it finds out which key or which box of a panel chooses one."""
from collections import deque
import re
import cv2, numpy as np
from puzzles import Poke, rects
from skills import Skill

class Tower:
    def __init__(self, x, y, bare): self.x, self.y, self.bare, self.lvl, self.fails = x, y, bare, 0, 0

class Towers(Skill):
    name = "towers"; own_start = True; bars = Poke.bars
    FIRST = 6                                      # build this many before the first upgrade, then take turns
    REACH = 1.9                                    # how far a tower is assumed to see, in road widths
    def __init__(self, a):
        super().__init__(a); self.plan = None; self.trail = []; self.walked = -9.0; self.speeds = []; self.busy = 0.0; self.past = None, None
        self.starter = None; self.road = None; self.w = None; self.entry = None                     # kept when the game starts over: the road stays the same
        self.build_c = None; self.sell_c = []; self.up_c = None; self.palette = None; self.bad_c = []; self.dead = {}; self.tries = {}; self.opened = 0
        self.tested = []; self.best = None; self.top = 0.0; self.fast_on = False; self.fast_at = self.FIRST; self.towers = []; self.games = 1; self.why = "looking for the start button"
        b = self.b; low = b.controls.lower(); taps = [(k, c, roles) for how, k, roles, c in b.uses if how == "tap" and k]; up = re.search(r"upgrad\w*\s*\(\W?(\w)\W?\)|\b(\w)\b[^\w.;]*(?:key )?(?:to |= ?|: ?|- ?)?upgrad", low); up = up and (up[1] or up[2])
        self.picks = [("key", k) for k in sorted({k for k, c, _ in taps if k.isdigit() and not re.search(r"speed|fast", c)})]; self.up_key = up if up in b.other else None      # what the brief says about choosing and upgrading
        self.waves = [k for k, c, roles in taps if not k.isdigit() and "avoid" not in roles and re.search(r"\bwaves?\b|\brounds?\b", c)]; self.begun = False; self.dear = {}; self.up_miss = 0; self.keyed = 0; self.called = -99.0
    def marks(self): return [(t.x, t.y, (0, 200, 0)) for t in self.towers] + [(x, y, (0, 0, 255)) for x, y, _ in self.trail[::6]]

    # ---- one reply after another: the plan is a generator that hands out one input program at a time ----
    def step(self):
        self.look(); t = self.eye.t
        if t - max(self.walked, self.busy) < 25: self.alive = t                                        # a quiet board is not a frozen screen
        if self.plan is None: self.plan = self.main()
        try: p = next(self.plan)
        except StopIteration: self.plan = self.main(); p = next(self.plan)
        p.commit = True; return p
    def wait(self, ms=200): return self.prog().hold((), ms, self.park())
    def click(self, x, y, ms=100): return self.prog().click(x, y).hold((), ms)
    def park(self):
        """Somewhere harmless for the mouse: on the road, where nothing lights up."""
        if self.road is None: return None
        return self.parking

    def movers(self):
        """Like the eye's movers, but in colour: a green thing on a tan road can be exactly as bright as the road."""
        e = self.eye; now, one, two = e.img, *self.past; self.past = now, one
        if one is None or two is None or not one.shape == two.shape == now.shape: return []
        m = (cv2.absdiff(now, one).max(2) > 24) & (cv2.absdiff(now, two).max(2) > 24)
        return e.blobs(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), 5)
    def look(self):
        """Note who walks where, and how fast."""
        e = self.eye; t = e.t; H, W = e.gray.shape
        for b in e.track(self.movers()):
            v = float(np.hypot(b.vx, b.vy)); x, y = min(W - 1, int(b.x / e.k)), min(H - 1, int(b.y / e.k))
            if self.road is not None and not self.road[y, x]: continue
            if max(b.w, b.h) < .08 * e.W and self.road is not None and b.age >= 2 and v > .01 * e.W: self.walked = t      # smoke stays where it is
            if b.age >= 3 and .01 * e.W < v < .6 * e.W and max(b.w, b.h) < .08 * e.W and .03 * e.H < b.y < .97 * e.H:
                self.walked = t; self.speeds = (self.speeds + [(t, v)])[-60:]
                if self.road is None: self.trail = (self.trail + [(b.x, b.y, t)])[-300:]

    def main(self):
        yield from self.begin()
        if self.road is None: yield from self.find_road()
        poor = 0
        while True:
            if self.started_over():
                self.towers = []; self.games += 1; self.fast_on = False; self.tested = []; self.best = None; self.top = 0.0; self.dead = {}; self.tries = {}; self.fast_at = min(24, self.fast_at * 2); self.walked = -9.0; self.dear = {}
                if self.share(self.board, 25) > .04: self.road = None; self.trail = []                        # another board: learn the road again
                return
            if self.eye.t - self.walked > 5: yield from self.begin()                                   # a quiet road: the next wave may want a press
            if self.waves and poor >= 2 and self.eye.t - self.called > 8:                              # no money, and money only comes from what walks: call the next wave
                self.called = self.eye.t; self.why = "calling a wave"; yield self.prog().tap(self.waves[0], 100, 100); continue
            if len(self.towers) >= self.fast_at and (yield from self.hurry()): continue
            done = yield from self.spend(poor)
            if done == "poor":
                poor += 1; until = self.eye.t + min(3, 1 + .5 * poor)
                while self.eye.t < until: self.why = f"saving up, {len(self.towers)} towers"; yield self.wait()
            elif done: poor = 0
            else: yield self.wait()

    # ---- getting started ----
    def share(self, img, lim=7): return float((np.abs(self.eye.img.astype(np.int16) - img).max(2) > lim).mean()) if img.shape == self.eye.img.shape else 1.0
    def begin(self):
        """Press things until something walks. What worked is pressed first next time. A menu can be alive too: when the brief says that a
        click starts the game, what walked before the first press that brought up another screen does not count."""
        t0 = self.eye.t; shy = self.b.click_start and not self.begun
        while self.eye.t - t0 < (.6 if self.starter else 1.6):
            self.why = "is anything moving?"; yield self.wait()
            if self.eye.t - self.walked < .5 and not shy: return
        shy = shy and self.eye.t - self.walked < 1.5; spent = []; calm = self.eye.img; opened = False; pages = 0; over = [k for g, k in self.b.again if g == "key" and k not in self.b.both]; keys = self.waves + [k for k in self.b.start if k not in self.waves + over][:2]
        for lap in range(3):
            todo = [self.starter] * (2 * bool(self.starter)) + [("key", k) for k in keys + over * (lap > 0)] + [("click", b) for b in (self.eye.buttons()[:3] if shy else []) + self.bars()[:8] + self.eye.buttons()[:4]]
            while todo:
                how, what = todo.pop(0); again = (how, what) == self.starter
                if not again and any(h == how and (q == what or how == "click" and abs(q[0] - what[0]) + abs(q[1] - what[1]) < 20) for h, q in spent): continue
                spent.append((how, what)); was = self.eye.img; self.why = "pressing the start button again" if again else "trying a button"; self.busy = self.eye.t
                yield self.click(*what) if how == "click" else self.prog().tap(what, 100, 100)
                t1 = self.eye.t; stay = 3; looked = False
                while self.eye.t - t1 < stay:
                    yield self.prog().hold((), 200, (self.eye.W / 2, self.eye.H / 2))
                    if not looked and self.eye.t - t1 > .5:
                        looked = True
                        if how == "click" and self.share(was, 20) > .2 and pages < 12:                         # another screen: what is on it?
                            pages += 1; self.begun = True; shy = False; self.trail = []; self.walked = -9.0; spent = []; calm = self.eye.img; opened = False
                            todo = [("click", b) for b in self.eye.buttons()[:3]] + [("key", k) for k in self.waves] + [q for q in todo if q[0] == "key"]; stay = 1.6; continue
                    if self.eye.t - self.walked < .5 and not shy: self.starter = (how, what); self.begun = True; return
                    if stay == 3 and self.eye.t - t1 > 1:
                        off = self.share(calm) > .05
                        if opened and not off: opened = False; spent.pop(); todo.insert(0, (how, what)); break      # this click only closed what the last one had opened: once more
                        opened = off
                        if how == "click" and self.differs(was, *what, r=8) > 8: stay = 6                           # it looks pressed: give it time
            spent = []

    # ---- seeing ----
    def differs(self, img, x, y, r=None):
        """How different a small square looks now, compared with an earlier picture."""
        r = r or max(3, int(.35 * (self.w or 16))); x, y = int(x / self.eye.k), int(y / self.eye.k); a, b = (g[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].astype(int) for g in (self.eye.img, img)); return float(np.abs(a - b).mean())
    def find_road(self):
        t0 = self.eye.t
        while True:
            self.why = f"watching where they walk, {len(self.trail)} points"
            if len(self.trail) >= 8 and self.read_road(self.eye.t - t0 > 14): return
            if self.eye.t - self.walked > 8: yield from self.begin()
            yield self.prog().hold((), 200)
    def read_road(self, last_try):
        """The road is everything that has the colour they walk on and hangs together with it, if that is a narrow strip."""
        e = self.eye; img = cv2.medianBlur(e.img, 3).astype(np.int16); H, W = e.gray.shape; P = np.array([(min(W - 1, int(x / e.k)), min(H - 1, int(y / e.k))) for x, y, t in self.trail]); old = P[[q[2] < e.t - .7 for q in self.trail]]
        if len(old) < 5: return False
        c = np.median(img[old[:, 1], old[:, 0]], 0); d = np.abs(img - c).max(2); found = None
        for tol in (32, 22, 14, 9, 6):
            m = cv2.morphologyEx((d <= tol).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4); ids = lab[old[:, 1], old[:, 0]]; ids = ids[ids > 0]
            if len(ids) < .6 * len(old): continue
            i = np.bincount(ids).argmax(); m = (lab == i).astype(np.uint8); w = self.breadth(m)
            if (ids == i).mean() > .7 and st[i][4] < .45 * m.size and w: found = m, w; break
        if found is None:
            if not last_try: return False
            m = np.zeros((H, W), np.uint8); w = max(8, W // 28)                                       # no clear edge: where they walked is the road
            for x, y in P: cv2.circle(m, (int(x), int(y)), int(w // 2), 1, -1)
            found = m, w
        m, w = found; self.w = float(w); self.road = m.astype(bool); first = min(self.trail, key=lambda q: q[2]); self.entry = first[:2]; self.survey(); return True
    def breadth(self, m):
        """Width of a strip, or None when the shape is not a strip."""
        dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; top = dt[(dt >= cv2.dilate(dt, np.ones((3, 3)))) & (dt > 1.5)]
        if len(top) < 5: return None
        half = float(np.median(top)); return 2 * half if 2.5 < half < .08 * m.shape[1] and np.percentile(top, 97) < 2.2 * half else None
    def survey(self):
        """Lay squares as wide as the road over the board, in step with the road's edges, and rate them: how much road they see, and how early."""
        H, W = self.road.shape; w, k = self.w, self.eye.k; R = self.road.astype(np.float32)
        ex, ey = np.abs(np.diff(R, axis=1)).sum(0), np.abs(np.diff(R, axis=0)).sum(1); wave = lambda edge, w: (edge * np.exp(2j * np.pi * np.arange(len(edge)) / w)).sum()
        w = self.w = float(max(w * np.linspace(.88, 1.12, 49), key=lambda q: abs(wave(ex, q)) + abs(wave(ey, q))))      # the width at which the road's edges line up best
        px, py = (float(np.angle(wave(edge, w)) / (2 * np.pi) * w) % w + .5 for edge in (ex, ey))
        s = w / 2; gw, gh = int(W / s), int(H / s); cells = cv2.resize(R, (gw, gh), interpolation=cv2.INTER_AREA) > .5; far = np.full((gh, gw), np.inf); ys, xs = np.nonzero(cells)
        if not len(xs): self.squares = []; return
        i = ((xs * s + s / 2 - self.entry[0] / k) ** 2 + (ys * s + s / 2 - self.entry[1] / k) ** 2).argmin(); q = deque([(ys[i], xs[i])]); far[ys[i], xs[i]] = 0      # steps along the road from where they come in
        while q:
            y, x = q.popleft()
            for a, b in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= a < gh and 0 <= b < gw and cells[a, b] and far[a, b] == np.inf: far[a, b] = far[y, x] + 1; q.append((a, b))
        ok = np.isfinite(far); RX, RY, F = np.nonzero(ok)[1] * s + s / 2, np.nonzero(ok)[0] * s + s / 2, far[ok] / 2; out = []; img = self.eye.img.astype(np.float32); looks = []
        for cy in np.arange(py + w / 2 - w, H - w * .4, w):
            for cx in np.arange(px + w / 2 - w, W - w * .4, w):
                if cx < w * .4 or cy < w * .4: continue
                r = w * .4; box = np.s_[int(max(0, cy - r)):int(cy + r) + 1, int(max(0, cx - r)):int(cx + r) + 1]
                if self.road[box].mean() > .06: continue
                near = (RX - cx) ** 2 + (RY - cy) ** 2 < (self.REACH * w) ** 2
                if not near.any(): continue
                patch = img[box].reshape(-1, 3); look = np.r_[patch.mean(0), patch.std(0)]; looks.append(look); out.append([near.sum() / 4 - .1 * F[near].min(), cx * k, cy * k, look])
        if looks:
            usual = np.median(np.array(looks), 0)                                                      # odd-looking squares are signs, trees or panels: later
            for o in out: o[0] -= float(np.abs(o[3] - usual).mean()) / 6
        out.sort(key=lambda o: -o[0]); self.squares = [(x, y) for _, x, y, _ in out]
        self.board = self.eye.img; j = far[ok].argmax() if len(F) else 0; self.parking = (float(RX[j] * k), float(RY[j] * k))

    def started_over(self):
        """Most of our towers are gone from the picture: a new game."""
        if not self.towers: return False
        gone = [t for t in self.towers if self.same_as_bare(t)]
        if len(gone) >= max(1, .7 * len(self.towers)): return True
        for t in gone:
            t.missing = getattr(t, "missing", 0) + 1
            if t.missing > 3: self.towers.remove(t)
        return False
    def cut(self, x, y): r = max(3, int(.35 * self.w)); x, y = int(x / self.eye.k), int(y / self.eye.k); return self.eye.img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].astype(np.int16)
    def same_as_bare(self, t): c = self.cut(t.x, t.y); return c.shape == t.bare.shape and np.abs(c - t.bare).mean() < 5

    def popped(self, before, x, y):
        """What appeared since `before`, away from the place we clicked: button-like boxes as (x, y, size, colour), and how much changed."""
        e = self.eye; k = e.k; w = self.w; d = np.abs(e.img.astype(np.int16) - before).max(2); X, Y = x / k, y / k; H, W = d.shape; r = .62 * w
        d[int(max(0, Y - r)):int(Y + r) + 1, int(max(0, X - r)):int(X + r) + 1] = 0; best = []
        box = np.s_[int(max(0, Y - 4 * w)):int(Y + 4 * w), int(max(0, X - 7 * w)):int(X + 7 * w)]; quiet = ~self.road; q = int(.6 * w)        # look where nobody walks and no tower turns
        for t in self.towers: a, b = int(t.y / k), int(t.x / k); quiet[max(0, a - q):a + q + 1, max(0, b - q):b + q + 1] = False
        changed = float((cv2.morphologyEx((d > 10).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0)[box][quiet[box]].mean()) if quiet[box].any() else 0.0
        for lim in (90, 60, 35):
            m = cv2.morphologyEx((d > lim).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=4); out = []
            for i in range(1, min(n, 200)):
                bx, by, bw, bh, a = st[i]
                if not (.45 * w < bw < 4 * w and .45 * w < bh < 4 * w and .4 < bw / bh < 2.6 and a > .45 * bw * bh): continue
                if min(bw, bh) < .6 * w and self.road[lab == i].mean() > .5: continue                     # somebody walking
                c = np.median(e.img[lab == i].astype(int), 0); out.append(((bx + bw / 2) * k, (by + bh / 2) * k, max(bw, bh), c))
            if len(out) > len(best): best = out
            if len(best) >= 2: break
        if len(best) > 2: s = np.median([o[2] for o in best]); best = [o for o in best if .6 < o[2] / s < 1.6]
        return sorted(best, key=lambda o: (round(o[1] / (w * k)), o[0])), changed

    def find(self, before, x, y, c, size):
        """A box we know by colour and size, even where it lies over something of the same colour."""
        e = self.eye; w = self.w; d = np.abs(e.img.astype(np.int16) - before).max(2) > 25; n, lab, st, _ = cv2.connectedComponentsWithStats((np.abs(e.img.astype(np.int16) - c).max(2) < 45).astype(np.uint8), connectivity=4); out = []
        for i in range(1, n):
            bx, by, bw, bh, a = st[i]; cx, cy = (bx + bw / 2) * e.k, (by + bh / 2) * e.k
            if .7 * size < max(bw, bh) < 1.4 * size and a > .55 * bw * bh and abs(cx - x) + abs(cy - y) > .6 * w * e.k and d[lab == i].mean() > .2: out.append((cx, cy, max(bw, bh), c))
        return sorted(out, key=lambda o: abs(o[0] - x) + abs(o[1] - y))

    # ---- spending ----
    def spend(self, poor):
        """Buy a tower or an upgrade. True: something was bought. "poor": not enough money yet. False: that did not work."""
        if not self.palette and self.picks and self.keyed < 3 and self.squares: return (yield from self.try_keys())
        n = len(self.towers); ups = sum(t.lvl for t in self.towers); can = [t for t in self.towers if t.fails < 3]; free = [q for q in self.squares if self.dead.get(q, 0) < (1 if self.opened else 2) and all(abs(q[0] - t.x) + abs(q[1] - t.y) > .5 * self.w * self.eye.k for t in self.towers)]
        spot = min(free, key=lambda q: self.tries.get(q, 0) // 5, default=None)                       # a square that keeps refusing steps back in the queue
        if can and (spot is None or (not self.palette or self.up_key or self.up_miss < 3) and n >= self.FIRST and ups < n - self.FIRST and poor < 4): return (yield from self.upgrade(min(can, key=lambda t: (t.fails, t.lvl))))
        if spot is None: self.dead = {}; return "poor"
        return (yield from self.build(spot))
    def vivid(self, c): return float(max(c) - min(c))
    def like(self, c, cs, lim=45): return any(np.abs(np.asarray(c) - q).max() < lim for q in cs)
    def shut(self, before, x, y):
        """Close whatever is still open."""
        for go in range(3):
            if self.popped(before, x, y)[1] < .04: return
            if go < 2: px, py = self.away(x, y); yield self.click(px, py, 150)
            else: yield self.prog().tap("Escape", 100, 150)
    def away(self, x, y):
        ys, xs = np.nonzero(self.road); i = ((xs * self.eye.k - x) ** 2 + (ys * self.eye.k - y) ** 2).argmax(); return float(xs[i] * self.eye.k), float(ys[i] * self.eye.k)

    def build(self, spot):
        x, y = spot; yield self.wait(); before, bare = self.eye.img.astype(np.int16), self.cut(x, y); self.busy = self.eye.t; self.why = f"building number {len(self.towers) + 1}"
        if self.palette: one = self.choice(); yield self.choose(one)
        yield self.click(x, y, 200)
        opts, changed = self.popped(before, x, y)
        if self.palette or len(opts) < 2 and changed < .04:                                                # no menu: either a tower stands there now, or nothing happened
            yield self.wait(600)
            if self.differs(before, x, y) > 6: self.towers.append(Tower(x, y, bare)); return True
            if self.palette and one != self.palette[0]: self.dear[one] = self.dear.get(one, 0) + 1; return "poor" if self.dear[one] % 3 else False      # wait for the better one a little, then go on with the cheapest
            if self.palette: self.tries[spot] = self.tries.get(spot, 0) + 2; return "poor"
            self.dead[spot] = self.dead.get(spot, 0) + 1
            if not self.opened and len(self.dead) >= 3 and (yield from self.try_palette(spot)): return True
            return False
        self.opened += 1; pick = [o for o in opts if self.like(o[3], [self.build_c])] or self.find(before, x, y, self.build_c, self.build_s) if self.build_c is not None else [o for o in opts if not self.like(o[3], self.bad_c, 25)]
        if not pick: self.tries[spot] = self.tries.get(spot, 0) + 1; yield from self.shut(before, x, y); return "poor"                                 # the menu is there but what we want is not lit
        o = pick[0]; yield self.click(o[0], o[1], 200)
        if self.build_c is None or len(self.towers) < 2: yield self.wait(600)                          # look twice at the first ones
        open_ = any(self.like(q[3], [o[3]]) and abs(q[0] - o[0]) + abs(q[1] - o[1]) < self.w * self.eye.k for q in self.popped(before, x, y)[0])
        if open_: yield from self.shut(before, x, y); yield self.wait(400)
        if self.differs(before, x, y) > 6: self.build_c, self.build_s = o[3], o[2]; self.towers.append(Tower(x, y, bare)); return True
        if self.build_c is None: self.bad_c.append(o[3])
        return "poor"
    def choose(self, one): return self.click(*one[1]) if one[0] == "click" else self.prog().tap(one[1], 100, 100)
    def choice(self):
        """Mostly the first kind of tower, which tends to be the cheapest, and more and more of the others: they are good at different things."""
        n = len(self.towers); c = self.palette; i = n % min(len(c), 1 + n // 3); return c[i] if self.dear.get(c[i], 0) % 3 != 0 or self.dear.get(c[i], 0) <= 3 * (n // 6) else c[0]
    def try_keys(self):
        """The brief names keys that choose a tower: press one, click a square, see whether something stands there."""
        self.keyed += 1
        for one in self.picks[:3]:
            for spot in [q for q in self.squares if not self.dead.get(q)][:3]:
                yield self.wait(); before, bare = self.eye.img.astype(np.int16), self.cut(*spot); self.busy = self.eye.t; self.why = f"choosing a tower with {one[1]}"
                yield self.choose(one); yield self.click(*spot, 200); yield self.wait(600)
                if self.differs(before, *spot) > 6:
                    yield self.wait(600)
                    if self.differs(before, *spot) > 6: self.palette = self.picks; self.dead = {}; self.towers.append(Tower(*spot, bare)); return True
                self.dead[spot] = 1
            self.dead = {}
        return False
    def try_palette(self, spot):
        """Some games want a tower chosen from a panel first. Try the boxes that are not on the board, one by one."""
        e = self.eye; k = e.k; boxes = [((x + w / 2) * k, (y + h / 2) * k) for x, y, w, h in rects(e.gray, .02, .2) if .4 < w / h < 3]
        boxes = [b for b in dict.fromkeys(boxes) if min(b[0], e.W - b[0]) < .25 * e.W or min(b[1], e.H - b[1]) < .2 * e.H]
        for b in boxes[:12]:
            if self.starter and self.starter[0] == "click" and abs(b[0] - self.starter[1][0]) + abs(b[1] - self.starter[1][1]) < 30: continue
            yield self.wait(); before, bare = e.img.astype(np.int16), self.cut(*spot); self.busy = e.t; self.why = "choosing a tower from the panel"
            yield self.click(*b); yield self.click(*spot, 200); yield self.wait(600)
            if self.differs(before, *spot) > 6: self.palette = [("click", b)] + [("click", q) for q in boxes if q != b and (abs(q[0] - b[0]) < 8 or abs(q[1] - b[1]) < 8)][:6]; self.dead = {}; self.towers.append(Tower(*spot, bare)); return True
        return False

    def upgrade(self, t):
        yield self.wait(); before = self.eye.img.astype(np.int16); self.busy = self.eye.t; self.why = f"upgrading a tower, {len(self.towers)} stand"
        if self.up_key: yield self.click(t.x, t.y, 200); yield self.prog().tap(self.up_key, 100, 100); yield self.wait(400); t.lvl += 1; return True
        yield self.click(t.x, t.y, 200); opts, changed = self.popped(before, t.x, t.y); lit = [o for o in opts if not self.like(o[3], self.sell_c, 25)]; pick = [o for o in lit if self.vivid(o[3]) > 60] or (lit if len(lit) > 1 and self.up_c is None else []) or (self.find(before, t.x, t.y, self.up_c, self.up_s) if self.up_c is not None else [])
        if not pick: t.fails += 1; self.up_miss += self.up_c is None; yield from self.shut(before, t.x, t.y); return "poor"
        o = pick[0]; yield self.click(o[0], o[1], 200); yield from self.shut(before, t.x, t.y); yield self.wait(500)
        if self.same_as_bare(t): self.sell_c.append(o[3]); self.towers.remove(t); return False          # that sold it: never again
        t.lvl += 1; t.fails = 0; self.up_c, self.up_s = o[3], o[2]; return True

    # ---- time is points: faster, once the road is held ----
    def beside(self):
        """Smaller boxes in one row with the start button."""
        if not self.starter or self.starter[0] != "click": return []
        k = self.eye.k; g = cv2.createCLAHE(4.0, (6, 6)).apply(self.eye.gray); return [((x + w / 2) * k, (y + h / 2) * k) for x, y, w, h in rects(g, .02, .3) if abs((y + h / 2) * k - self.starter[1][1]) < .02 * self.eye.H and h < .12 * self.eye.H][:10]
    def hurry(self):
        if self.fast_on or any(how == "click" and "again" in roles for how, _, roles, _ in self.b.uses): return False      # one of the buttons starts the game over: better not try them
        todo = [b for b in self.bars() + self.beside() if all(abs(b[0] - q[0]) + abs(b[1] - q[1]) > 20 for q in self.tested + ([self.starter[1]] if self.starter and self.starter[0] == "click" else []))]
        if not todo or len(self.tested) > 14: self.fast_on = True; return False
        b = min(todo, key=lambda b: (b[1] > .5 * self.eye.H, b[0])); pace = lambda t0: (lambda v: float(np.percentile(v, 25)) if len(v) >= 6 else None)([v for t, v in self.speeds if t >= t0])
        was = pace(self.eye.t - 6)                                                                    # the slow quarter: shots on the road are faster than walkers
        if was is None: return False
        self.tested.append(b); self.why = "what does this button do?"; self.busy = self.eye.t; yield self.click(*b); yield self.wait(400); t0 = self.eye.t
        while self.eye.t - t0 < 1.8 or pace(t0) is None and self.eye.t - t0 < 4: yield self.wait()
        now = pace(t0)
        if now and now > 1.3 * max(was, self.top): self.best, self.top = b, now
        elif self.eye.t - self.walked > 1.2: yield self.click(*b)                                      # it stopped everything: press again
        elif now and now < .75 * was and self.best: yield self.click(*self.best)
        if len(todo) == 1 or len(self.tested) > 14: self.fast_on = True
        return True
