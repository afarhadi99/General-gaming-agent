"""Side-on games whose level is larger than the screen.

1. Scroll: the shift that lines up the edges of two pictures. Adding the shifts up gives world coordinates, and a map that grows as we go.
2. Who are we? The moving thing that goes the way we push, measured in the world, and rises when we jump. After that we know our colours.
3. What is solid? Learned from colours: what we stand on is solid, what we pass through is not.
4. Physics: top speed and the curve of our jump, measured in play.
5. Act: five times a second, play a few hundred short key plans forward in the model of platform_plan.py and use the best one: far towards the side
   where the level goes on, not into a gap or a creature, and rather to places we have not been often.
6. Deaths are remembered with their place. If the level starts over, plans that end the same way cost more.

A level that fits on one screen is left to platform_plan.py. All work is counted in steps, never timed."""
import re
import cv2, numpy as np
import platform_plan as pp
from platform_plan import DT, REPLY, SLOT, Ground, Goals
from skills import Skill

BOX = np.ones((3, 3), np.uint8)
KEY = r"(left arrow|right arrow|up arrow|down arrow|space(?:bar)?|shift|ctrl|control|enter|\b[A-Z]\b)"

def key_of(text, verbs):
    """The key that a sentence gives for something: "S jumps", "hold A to run", "jump with X"."""
    for c in re.split(r"[.;,]", text):
        m = re.search(rf"{KEY}[^A-Z]*?\b(?:{verbs})", c) or re.search(rf"\b(?:{verbs})\w*\b[^.;]*?{KEY}", c, 0) or re.search(rf"(?i:{KEY})[^A-Z]*?\b(?:{verbs})", c)
        if m:
            k = m[1].lower(); return {"space": "Space", "spacebar": "Space", "shift": "Shift", "ctrl": "Control", "control": "Control", "enter": "Enter"}.get(k) or ("Arrow" + k.split()[0].capitalize() if "arrow" in k else k)
    return None

# longer runs before a jump than the one-screen planner needs, and going back a little for a run-up
GROUND = np.concatenate([pp.FULL, pp.plans([(d, 999, d, 1, n, d, 999, d) for d in (1, -1) for n in (24, 30, 36, 42, 48)] + [(-d, n, d, 1, 2 * n + m, d, 999, d) for d in (1, -1) for n in (12, 21, 30) for m in (3, 9, 15, 21, 27)])], 1)

class Shift:
    """How far the picture slid since the last one, from signed edges, so that flat areas and brightness say nothing."""
    N = (270, 480)                                                          # room for the edges of a half-size picture and its shifts
    def edges(self, gray):
        g = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA).astype(np.float32); out = np.zeros((*self.N, 2), np.float32)
        x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1); H, W = min(g.shape[0], 200), g.shape[1]; self.shape = H, W
        for i, a in enumerate((x, y)): out[:H, :W, i] = (np.sign(a) * (np.abs(a) > 60))[:H]
        return out
    def __init__(self): self.last = self.F = None
    def see(self, gray, guess=(0, 0), trust=.0012):
        """(dx, dy, how sure 0 to 1). A thing at x is now at x + dx."""
        E = self.edges(gray); F = cv2.dft(E, flags=cv2.DFT_COMPLEX_OUTPUT); old, oldF = self.last, self.F; self.before = oldF; self.last, self.F = E, F
        if old is None: return 0, 0, 1.
        c = cv2.idft(cv2.mulSpectrums(F, oldF, 0, conjB=True), flags=cv2.DFT_SCALE)[..., 0]; H, W = self.shape; mx, my = W // 3, H // 4
        q = np.roll(c, (my, mx), (0, 1))[:2 * my + 1, :2 * mx + 1]; ys, xs = np.mgrid[-my:my + 1, -mx:mx + 1]
        q = q / ((1 - np.abs(xs) / W) * (1 - np.abs(ys) / H)); n = float(min((E ** 2).sum(), (old ** 2).sum())) + 1
        far = np.abs(xs - guess[0] / 2) + np.abs(ys - guess[1] / 2); j, i = np.unravel_index((q - n * trust * np.minimum(far, 60)).argmax(), q.shape); return int(i - mx) * 2, int(j - my) * 2, float(q[j, i] / n)

    def other(self, left, lo, hi):
        """Scenery far away slides too, only slower. left: a mask of what the main shift does not explain. The best shift for that, between two bounds."""
        g = cv2.resize(left, (left.shape[1] // 2, left.shape[0] // 2), interpolation=cv2.INTER_AREA)[:self.shape[0]] > 60; E = np.zeros_like(self.last); H, W = self.shape; E[:H, :W] = self.last[:H, :W] * g[..., None]; n = float((E ** 2).sum()) + 1
        if n < 150: return None
        c = cv2.idft(cv2.mulSpectrums(cv2.dft(E, flags=cv2.DFT_COMPLEX_OUTPUT), self.before, 0, conjB=True), flags=cv2.DFT_SCALE)[..., 0]
        x0, x1 = sorted((lo[0] // 2, hi[0] // 2)); y0, y1 = sorted((lo[1] // 2, hi[1] // 2)); xs, ys = np.arange(x0 - 1, x1 + 2), np.arange(y0 - 1, y1 + 2); q = c[np.ix_(ys, xs)]; far = np.abs(xs - hi[0] / 2)[None] + np.abs(ys - hi[1] / 2)[:, None] > 1.6; q = np.where(far, q, 0)
        j, i = np.unravel_index(q.argmax(), q.shape); return (int(xs[i]) * 2, int(ys[j]) * 2) if q[j, i] > .2 * n else None

def finer(prev, cur, dx, dy):
    """The shift was found on a half-size picture: settle the last pixel."""
    H, W = cur.shape; best = None; m = 4
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            x, y = dx + a, dy + b; X0, X1, Y0, Y1 = max(0, x) + m, W + min(0, x) - m, max(0, y) + m, H + min(0, y) - m
            if X1 - X0 < W // 4 or Y1 - Y0 < H // 4: continue
            d = cv2.absdiff(cur[Y0:Y1:3, X0:X1:2].copy(), prev[Y0 - y:Y1 - y:3, X0 - x:X1 - x:2].copy()); s = float(np.minimum(d, 40).mean()) + .01 * (abs(a) + abs(b))
            if best is None or s < best[0]: best = (s, x, y)
    return best[1:] if best else (dx, dy)

class Colours:
    """Counts of colours, 16 steps a channel, blurred so that near colours help each other."""
    def __init__(self): self.n = np.zeros((16, 16, 16), np.float32); self.soft = self.n.copy(); self.total = 0.
    def add(self, code, w=1.):
        """One look counts the same whatever its size."""
        if len(code) < 4: return
        self.n = .995 * self.n + w * np.bincount(code, minlength=4096).reshape(16, 16, 16).astype(np.float32) / len(code); s = self.n
        for ax in range(3): p = np.pad(s, [(1, 1) if i == ax else (0, 0) for i in range(3)]); s = .25 * np.take(p, range(16), ax) + .5 * np.take(p, range(1, 17), ax) + .25 * np.take(p, range(2, 18), ax)
        self.soft = s; self.total = float(self.n.sum())
    def of(self, code): return self.soft.ravel()[code]

def codes(img): return (img[..., 0] >> 4).astype(np.int32) * 256 + (img[..., 1] >> 4) * 16 + (img[..., 2] >> 4)
def box(a, w, h): return cv2.boxFilter(a.astype(np.float32), -1, (int(w), int(h)), borderType=cv2.BORDER_CONSTANT)

class Side(Skill):
    name = "side view"; own_start = False
    def __init__(self, a):
        super().__init__(a); b = self.b; text = b.controls; self.one = pp.Planner(a); self.scrolls = 0; self.mine = False
        self.L, self.R, self.U, self.D = (b.dirs.get(d, pp.skills.__dict__.get("ARROWS", {}).get(d) or "Arrow" + d.capitalize()) for d in ("left", "right", "up", "down"))
        self.jump = key_of(text, "[Jj]ump|[Ll]eap|[Hh]op") or b.jump or b.dirs.get("up") or "Space"; self.one.jump = b.jump or self.jump
        self.run = key_of(text, "[Rr]un(?!s? and)|[Ff]aster|[Dd]ash|[Ss]print|[Ss]peed")
        if self.run in (self.jump, self.L, self.R, self.U, self.D): self.run = None
        self.kill = self.one.kill; self.shift = Shift(); self.size = None; self.body = Colours(); self.solid = Colours(); self.free = Colours(); self.phys = None; self.jumps = []
        self.deaths = []; self.level = 0; self.best = 0.; self.tried = {}; self.roams = 0; self.first = None; self.fresh()
    def fresh(self):
        """A new place, or the start of a level."""
        self.ox = self.oy = 0; self.me = None; self.mode = "find"; self.since = self.eye.t; self.tracks = []; self.sent = [(0, False)] * 4; self.pushes = []; self.lost = 0; self.path = []; self.count = {}; self.high = 0.; self.when = self.eye.t; self.air = []; self.holding = 0; self.drift = (0, 0); self.old = []; self.k = 0; self.way = 1; self.foes = []; self.plan = None; self.life = getattr(self, 'life', 0) + 1; self.leap = None; self.rest = 0; self.bumps = []; self.fast = False; self.took = None
    # ---- what the screen shows ----
    def marks(self):
        if not self.mine: return self.one.marks()
        k = self.eye.k; w, h = self.size or (0, 0); m = [((self.me[0] - self.ox + w / 2) * k, (self.me[1] - self.oy + h / 2) * k, (0, 0, 255))] if self.me else []
        return m + [((f[0] - self.ox + f[2] / 2) * k, (f[1] - self.oy + f[3] / 2) * k, (0, 255, 0)) for f in self.foes]
    def step(self):
        e = self.eye; cur = e.gray; prev = e.prev; self.code = codes(e.img); dx, dy, sure = self.shift.see(cur, *self.expected()); cut = False
        if prev is None or prev.shape != cur.shape: dx = dy = 0; cut = prev is not None
        elif e.change < .004: dx = dy = 0
        elif sure < .28 and e.change > .25: cut = True; dx = dy = 0
        elif dx or dy: dx, dy = finer(prev, cur, dx, dy)
        self.drift = (dx, dy); self.cut = cut
        if not cut and (abs(dx) > 2 or abs(dy) > 2) and sure > .3: self.scrolls += 1
        if not self.mine:
            if self.scrolls >= 2 or self.one.off: self.mine = True; self.fresh()
            else:
                p = self.one.step(); self.why = getattr(self.one, "why", ""); self.bad = min(30, self.bad + 1) if self.one.me and self.one.miss > .4 else max(0, self.bad - 1); self.one.off |= self.bad > 24      # its predictions keep failing: it does not understand this picture
                return p
        if cut: self.moved_on()
        self.ox -= dx; self.oy -= dy                                          # where the top left corner of the picture is in the world
        self.stir(prev, dx, dy, cut); self.k += 1
        return {"find": self.find, "play": self.play, "roam": self.roam}[self.mode]()

    def expected(self):
        """Tiles repeat, so several shifts can look right. We know how fast we go: compared with where we are on the screen now, that tells how far the view moved."""
        if self.mode != "play" or not self.path or self.lost or self.eye.prev is None: return self.drift, .0012
        x0, y0 = self.path[-1][0] - self.ox, self.path[-1][1] - self.oy; mx, my = self.expect[0] - self.path[-1][0], self.expect[1] - self.path[-1][1]; q = self.spot((x0 + mx / 2, y0 + my / 2), .04, False)
        return (self.drift, .0012) if q is None else ((q[0] - x0 - mx, q[1] - y0 - my), .004)
    def stir(self, prev, dx, dy, cut):
        """What moves in the world: it differs from the last two pictures, laid over this one."""
        g = self.eye.gray; H, W = g.shape
        def off(old, x, y, new=0):
            M = np.float32([[1, 0, x], [0, 1, y]]); a = cv2.warpAffine(old, M, (W, H), borderMode=cv2.BORDER_REPLICATE); lo = cv2.erode(a, BOX); hi = cv2.dilate(a, BOX); d = (np.maximum(cv2.subtract(g, hi), cv2.subtract(lo, g)) > 14).astype(np.uint8) * 255      # a pixel of slack: the shift is not exact
            if x > 0: d[:, :x] = new
            elif x < 0: d[:, x:] = new
            if y > 0: d[:y] = new
            elif y < 0: d[y:] = new
            return d
        self.moving = np.zeros_like(g); self.lively = self.scene = self.moving
        if cut or prev is None: self.pics = []
        else:
            self.pics = [(p, x + dx, y + dy) for p, x, y in self.pics[-5:]] + [(prev, dx, dy)]; m = np.full(g.shape, 255, np.uint8)
            for i in {0, max(0, len(self.pics) - 2), len(self.pics) - 1}:       # also one from a second ago: the place that a slow walker has just left is no creature
                p, x, y = self.pics[i]
                if abs(x) < W and abs(y) < H: m &= off(p, x, y, 0 if i == len(self.pics) - 1 else 255)
            self.moving = m; m = m.copy()
            if abs(dx) + abs(dy) > 5:                                       # scenery further away, and what is fixed to the glass
                m &= off(prev, 0, 0)
                for _ in range(2):
                    q = self.shift.other(m, (0, 0), (dx, dy))
                    if q is None: break
                    a = cv2.erode(off(prev, *q), np.ones((1, 2), np.uint8)); m &= a
                    if abs(q[0]) + abs(q[1]) > 3: self.scene = self.scene | (self.moving & ~a)
            self.lively = m
    def things(self, lo, hi, m=None):
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(self.moving if m is None else m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), connectivity=8); st = st[1:]; st = st[(np.maximum(st[:, 2], st[:, 3]) >= lo) & (st[:, 2] <= hi) & (st[:, 3] <= hi) & (st[:, 4] > 6)]
        return [tuple(float(v) for v in s[:4]) for s in st[np.argsort(-st[:, 4])][:40]]

    # ---- a new place ----
    def moved_on(self):
        """The picture was replaced: we died, or finished, or a menu came."""
        if self.mode == "play" and self.path: self.died("the picture was replaced")
        self.fresh()
    def died(self, why):
        if self.took and self.eye.t - self.took[2] < 3.5: self.deaths = (self.deaths + [self.took[:2]])[-40:]      # the jump that led to it
        self.why = why
    took = None

    def stranger(self):
        """What we took for ourselves does not do what we press."""
        self.size = self.phys = None; self.usual = 0.; self.body, self.solid, self.free = Colours(), Colours(), Colours(); self.jumps, self.log, self.doubt, self.far, self.flops, self.sizes = [], [], 0., 0., 0, []; self.fresh()
    usual = got = 0.; doubt = far = 0.; odd = flops = 0

    # ---- who are we ----
    PUSH = [(1, 0), (1, 0), (1, 0), (1, 1), (1, 1), (0, 0), (0, 0), (-1, 0), (-1, 0), (-1, 0), (-1, 1), (-1, 1), (0, 0), (0, 0)]
    def find(self):
        e = self.eye; H, W = e.gray.shape; k = len(self.pushes)
        if self.size:                                                       # we know what we look like
            q = self.spot(None)
            if q and k > 1: self.me = (*q, 0., 0., True); self.begin(); return self.play()
            if k < 8: self.pushes.append((0, 0)); self.why = "looking for myself"; return self.prog().hold((), 200)      # running blindly kills
        push = self.pushes[k - 2] if k > 1 else (0, 0); now = []
        for b in self.things(.012 * W, .15 * W):
            cut = slice(int(b[1]), int(b[1] + b[3])), slice(int(b[0]), int(b[0] + b[2]))
            if (self.scene[cut] > 0).sum() > .5 * (self.moving[cut] > 0).sum(): continue      # it slides with the scenery further away
            x, y = b[0] + b[2] / 2 + self.ox, b[1] + b[3] / 2 + self.oy; near = [t for t in self.tracks if abs(t[0] - x) < .16 * W and abs(t[1] - y) < .25 * H and .4 < (t[2] + 4) / (b[2] + 4) < 2.5 and .4 < (t[3] + 4) / (b[3] + 4) < 2.5]; t = min(near, key=lambda t: abs(t[0] - x) + abs(t[1] - y), default=None); s, up = (0., 0.) if t is None else (t[4] * .9, t[5])
            if t is not None:
                dx, dy = x - t[0], y - t[1]; s = max(-1., s - max(0., abs(np.log((t[2] + 4) / (b[2] + 4))) - .25) - max(0., abs(np.log((t[3] + 4) / (b[3] + 4))) - .25)); s += (1 if dx * push[0] > 1.5 else -1 if dx * push[0] < -1.5 else -.3) if push[0] else (.2 if abs(dx) < 1.5 else -.1)
                if push[1] and dy < -max(.02 * H, .3 * b[3]) and .7 < (t[3] + 2) / (b[3] + 2) < 1.4: up = 1.
            sx, sy = b[0] + b[2] / 2, b[1] + b[3] / 2
            if .08 * H < sy < .97 * H: now.append((x, y, b[2], b[3], s, up, b, 0 if t is None else t[7] + 1))
        self.tracks = now + [(*t[:7], t[7]) for t in self.tracks if not any(abs(t[0] - n[0]) + abs(t[1] - n[1]) < 25 for n in now)][:20]; good = sorted((t for t in now if t[4] > 1.4 and t[5] > 0), key=lambda t: -t[4])
        for t in good if k > 3 else ():
            b = t[6]; self.size = (max(6., b[2]), max(6., b[3])); self.learn_me(b); me, other = self.body.of(self.code), self.free.of(self.code); area = float((me > other + 4e-3 * self.body.total).sum())
            if area < 12 * b[2] * b[3]: self.me = (b[0], b[1], 0., 0., False); self.begin(); self.why = "found myself"; return self.play()
            self.size = None; self.body, self.free = Colours(), Colours(); self.tracks = [(*q[:4], -2., 0., *q[6:]) if q is t else q for q in self.tracks]      # half the picture has these colours: a piece of scenery
        if k >= 2 * len(self.PUSH): self.mode = "roam"; self.roams = 0; self.marker = None; return self.roam()
        d, j = self.PUSH[k % len(self.PUSH)]; self.pushes.append((d, j)); self.why = f"which one am I? {len(now)} things move"
        return self.prog().hold([{1: self.R, -1: self.L}.get(d), self.jump if j else None], 200)
    def begin(self):
        self.mode = "play"; self.lost = 0; self.sent = [(0, False)] * 4; self.path = []; w = self.size[0]
        self.phys = self.phys or dict(speed=9. * w, run=30. * w, stop=40. * w, air=25. * w, drift=25. * w, jump=20. * self.size[1], g=50. * self.size[1])
    def learn_me(self, b):
        x, y, w, h = (int(v) for v in b); H, W = self.moving.shape; x0, y0 = max(0, x), max(0, y); c = self.code[y0:y + h, x0:x + w]; m = self.moving[y0:y + h, x0:x + w] > 0; self.body.add(c[m])
        X0, Y0, X1 = max(0, x - w), max(0, y - h // 2), min(W, x + 2 * w); a = self.code[Y0:y + h - 2, X0:X1]; ring = np.ones(a.shape, bool); ring[max(0, y - 2 - Y0):, max(0, x - 2 - X0):x + w + 2 - X0] = False; self.free.add(a[ring])

    def spot(self, guess, near=.12, stir=True):
        """Our top left corner: the window with most of our colours and most movement, near where we should be."""
        w, h = (int(v) for v in self.size); c = self.code; me = self.body.of(c); other = self.solid.of(c) + self.free.of(c); mine = me / (me + .5 * other + 2e-3 * max(1e-3, self.body.total)); q = mine + .35 * (self.moving > 0) if stir else mine
        s = box(q, w, h); H, W = s.shape; X, Y = np.arange(W) - w / 2, (np.arange(H) - h / 2)[:, None]; low = .3
        if guess is not None: s = s - near * np.maximum(0, np.abs(X - guess[0]) / w - .15) - near * np.maximum(0, np.abs(Y - guess[1]) / h - .15); low = .16
        else: s[:int(.1 * H)] = 0
        j, i = np.unravel_index(s.argmax(), s.shape); self.got = float(box(q, w, h)[j, i]) if stir else 0.
        if s[j, i] < low: return None
        # settle the edges: rows and columns that really hold us
        x0, y0 = max(0, i - w // 2 - w // 4), max(0, j - h // 2 - h // 4); p = q[y0:y0 + h + h // 2, x0:x0 + w + w // 2] > .5; ys = np.nonzero(p[:, w // 4:w + w // 4].sum(1) >= max(2, .15 * w))[0]; xs = np.nonzero(p.sum(0) >= max(2, .15 * h))[0]
        if len(ys) < .4 * h or len(xs) < .4 * w: return float(i - w / 2), float(j - h / 2)
        self.seen = (float(xs[-1] - xs[0] + 1), float(ys[-1] - ys[0] + 1)); return float(x0 + (xs[0] + xs[-1] + 1 - w) / 2), float(y0 + ys[-1] + 1 - h)

    # ---- playing ----
    def play(self):
        e = self.eye; H, W = e.gray.shape; w, h = self.size
        if self.path:                                                       # where the model expects us
            x, y, vx, vy, gr = self.expect; self.said = x; w, h = self.size; q = self.spot((x - self.ox, y - self.oy)); good = self.got if q else 0.
            if good < .55 * self.usual:                                     # poor: are we somewhere else?
                far = self.spot(None); q = far if far and self.got > max(.7 * self.usual, 1.4 * good) else q if good > .35 * self.usual else None; good = self.got if far and q is far else good
            q = self.regain(q); w, h = self.size; x, y, vx, vy, gr = self.expect
            if q: self.usual = .95 * self.usual + .05 * good if self.usual else good
            if q is None:
                self.lost += 1; self.me = (x, y, vx, vy, gr); far = self.spot(None) if self.lost > 1 else None
                if far: self.me = (far[0] + self.ox, far[1] + self.oy, 0., 0., False); self.lost = 0; self.life += 1; self.leap = self.plan = None
                if self.lost > 6: self.died("gone"); self.fresh(); return self.find()
            else:
                self.lost = 0; X, Y = q[0] + self.ox, q[1] + self.oy; lx, ly = self.path[-1][:2]; T = e.dt; mx, my = (X - lx) / T, (Y - ly) / T
                self.measure(X, Y, mx, my); self.err = ((X - x) / w, (Y - y) / h); self.me = (X, Y, .7 * (vx + 1.0 * (X - x) / T) + .3 * mx if abs(X - x) > 1 else vx, self.upward(Y, y, ly, vy, T), self.me_stands); self.log = (self.log + [(X, self.me[2], self.sent, self.me_stands, self.life, self.blocked > 0 or abs(X - lx) < .05 * w and abs(x - lx) > .3 * w)])[-50:]
        else: self.me = (self.me[0] + self.ox, self.me[1] + self.oy, 0., 0., True)
        self.far = max(self.far, abs(self.me[0] - self.path[0][0])) if self.path else self.far
        if self.doubt > 7:                                                  # it does not do what we press: a map between levels, or never us
            self.doubt = 0.; self.flops = 0; self.odd += 1
            if self.far > 25 * w and self.odd % 4: self.fresh(); self.mode = "roam"; self.roams = 0; return self.roam()
            self.why = "that was not me"; self.stranger(); return self.find()
        if self.far > 25 * w and len(self.path) > 50: self.odd = 0
        x, y, vx, vy, gr = self.me; sx, sy = x - self.ox, y - self.oy
        self.learn(sx, sy, vy); self.ground(sx, sy); self.creatures(sx, sy)
        if self.path: self.path.append((x, y, self.sent[0]))
        else: self.path = [(x, y, (0, False))]
        self.path = self.path[-60:]; self.bump(); return self.decide()
    def bump(self):
        """The model said we would go on, and we did not: something stands there, whatever its colour."""
        if len(self.path) < 3 or self.lost: return
        (x0, y0, _), (x1, y1, d) = self.path[-2:]; w, h = self.size; way = d[0]
        self.blocked = self.blocked + 1 if way and self.sent[-1][0] == way and abs(x1 - x0) < .06 * w and abs(self.said - x0) > .25 * w else 0
        if self.blocked >= 1:
            x = x1 + w if way > 0 else x1 - .5 * w; self.bumps = (self.bumps + [(x + .05 * w * way, y1 + .1 * h, .5 * w, .75 * h)])[-60:]; X, Y = int(x - self.ox), int(y1 - self.oy)
            self.solid.add(self.code[max(0, Y + int(.3 * h)):max(0, Y + int(.9 * h)), max(0, X):max(0, X + int(.5 * w))].ravel(), .7)
    blocked = 0; said = 0.

    def regain(self, q):
        """We press keys and nothing moves where we think we are, but something with our colours moves elsewhere: that is us. We may also have grown."""
        w, h = self.size; c = self.code; me = self.body.of(c); other = self.solid.of(c) + self.free.of(c); mine = me / (me + .5 * other + 2e-3 * max(1e-3, self.body.total)); on = self.moving > 0
        def share(b): x, y = max(0, int(b[0])), max(0, int(b[1])); k = slice(y, max(y + 1, int(b[1] + b[3]))), slice(x, max(x + 1, int(b[0] + b[2]))); return (mine[k] * on[k]).sum() / (b[2] * b[3]), (mine[k] * on[k]).sum() / max(1, on[k].sum())
        still = q is None or share((*q, w, h))[0] < .05; keys = any(d or j for d, j in self.sent); self.idle = self.idle + 1 if still and keys else 0; best = None
        for b in self.things(.5 * min(w, h), 2.4 * max(w, h)):
            if min(b[2], b[3]) < .4 * min(w, h): continue
            a, colour = share(b)
            if q and abs(b[0] + b[2] / 2 - q[0] - w / 2) < .5 * w and abs(b[1] + b[3] - q[1] - h) < .35 * h and colour > .35: self.sizes = (self.sizes + [(b[2], b[3])])[-11:]
            if self.idle >= 3 and colour > .45 and a > .15 and (best is None or a * b[2] * b[3] > best[0]): best = (a * b[2] * b[3], b)
        if best:
            b = best[1]; self.idle = 0; self.size = (max(6., .75 * w, b[2]), max(6., .75 * h, b[3])); self.sizes = []; self.life += 1; self.leap = self.plan = None; self.expect = (b[0] + self.ox, b[1] + self.oy, 0., 0., False); return b[0], b[1]
        if len(self.sizes) > 8:
            W, H = (float(np.percentile([v[i] for v in self.sizes], 70)) for i in (0, 1))
            if H > 1.3 * h or H < .72 * h:
                self.size = (max(6., W), max(6., H)); self.sizes = []; d = h - H
                if q: q = q[0], q[1] + d; x, y, *v = self.expect; self.expect = (x, y + d, *v); self.path = [(a, b + d, k) for a, b, k in self.path]
        return q
    idle = 0; sizes = []
    def upward(self, Y, y, ly, vy, T):
        """Our vertical speed now, from two places and the curve of our jumps."""
        g, j, h = self.phys["g"], self.phys["jump"], self.size[1]
        if self.me_stands and Y < ly - .25 * h: t = min(T, (j - max(0., j * j - 2 * g * (ly - Y)) ** .5) / g); return g * t - j      # we left the ground a moment ago
        if self.me_stands: return vy if abs(Y - y) < .2 * h else (Y - ly) / T
        seen = (Y - ly) / T + .5 * g * T; return .5 * (vy + seen) if abs(Y - y) < .3 * h else seen
    def measure(self, X, Y, mx, my):
        """How we run, and the curve of our jump, from what we saw."""
        P = self.phys; w, h = self.size; self.doubt = max(0., self.doubt + (1. if abs(X - self.expect[0]) > .7 * w and self.life == self.log[-1][4] else -.4)) if self.log else 0.; self.phys["speed"] = max(P["speed"], min(.95 * abs(mx), 1.5 * P["speed"]))
        if self.leap:
            self.air.append((self.eye.t - self.leap[0], self.leap[1] - Y)); t = np.array(self.air); up = t[:, 1].max()
            if (self.me_stands or len(t) > 5) and t[-1, 0] > .35: self.flops = 0 if up > .5 * h else self.flops + 1 if up < .3 * h else self.flops; self.doubt += 8. * (self.flops >= (4 if self.jumps else 2))
            if self.me_stands and t[-1, 0] > .2 or up > .5 * h and t[-1, 1] < -.5 * h or len(t) > 12:
                if self.me_stands: t = t[:-1]                               # the last one is the ground, wherever that was
                t = t[(t[:, 1] > -h) & (t[:, 0] > .02)]
                if len(t) >= 2 and up > .5 * h: self.jumps = (self.jumps + [t])[-8:]; P["jump"], P["g"] = self.curve(P["jump"], P["g"])
                self.leap = None; self.air = []
        L = 3; at = [i for i in range(len(self.log) - L) if self.log[i][4] == self.log[i + L][4] and not any(q[5] for q in self.log[i:i + L + 1])]; n = len(at)
        if n < 4: return
        # replay every stretch of three decisions with each number a little larger and smaller, and keep the best
        names = ("speed", "run", "stop", "air", "drift"); base = np.array([P[q] for q in names]); tries = [base] + [base * np.where(np.arange(5) == i, f, 1) for i in range(5) for f in (.7, .9, 1.1, 1.4)]; V = len(tries); Q = np.repeat(np.array(tries), n, 0).T
        x = np.tile([self.log[i][0] for i in at], V); v = np.tile([self.log[i][1] for i in at], V); cost = np.zeros((V, n))
        for q in range(L):
            gr = np.tile([self.log[i + q][3] for i in at], V); K = np.array([[d for d, _ in self.log[i + q][2]] for i in at]); see = np.array([self.log[i + q + 1][0] for i in at])
            for i in range(REPLY):
                d = np.tile(K[:, i // SLOT], V); sg = np.sign(v); x = x + v * DT; nv = v + (d * np.where(gr, Q[1], Q[3]) - sg * np.where(gr, Q[2], Q[4]) * (d != sg)) * DT; v = np.clip(np.where((d != sg) & (sg * nv < 0), 0, nv), -Q[0], Q[0])
            r = (x.reshape(V, n) - see) / w; cost += r * r / (1 + (r / .4) ** 2); x = np.tile(see, V); v = v - .5 * np.clip(r, -1, 1).ravel() * w / (REPLY * DT)
        Z = np.log(np.array(tries)[:, 1:] / np.array(tries)[:, :1] / np.array([3.5, 5, 3, 3])); cost = cost.sum(1) + .03 * n * (Z ** 2).sum(1) + 1e3 * (np.abs(Z) > 1.3).any(1); cost[1:] *= 1.02; k = int(cost.argmin())
        for q, z in zip(names, tries[k]): P[q] = float(z)
    def curve(self, j, g):
        """The one curve that fits the last jumps best, when each may have begun a moment earlier or later than we think."""
        h = self.size[1]; off = np.arange(-.08, .081, .01); best = None
        for a in (.12, .18, .25, .35, .5):                                  # the time to the top, to begin with
            top = max(t[:, 1].max() for t in self.jumps); g0 = 2 * top / a ** 2; q = np.array([g0 * a, g0])
            for _ in range(5):
                X, Y, C = [], [], .02 * h * len(self.jumps)
                for t in self.jumps:
                    T = t[:, 0][None] + off[:, None]; r = q[0] * T - .5 * q[1] * T * T - t[:, 1]; c = np.minimum(np.abs(r), h).sum(1) + 1. * h * np.abs(off); i = int(c.argmin()); C += c[i]; X += list(T[i]); Y += list(t[:, 1])
                if best is None or C < best[0]: best = (C, *q)
                X, Y = np.array(X), np.array(Y); (u, v), *_ = np.linalg.lstsq(np.stack([X, -.5 * X * X], 1), Y, rcond=None)
                if v < 5 * h or u < 2 * h: break
                q = np.array([u, v])
        return float(best[1]), float(best[2])
    log = []
    leap = None; me_stands = was = False

    def learn(self, sx, sy, vy):
        """What we stand on is solid, what surrounds us in the air and what we move through is not."""
        H, W = self.code.shape; w, h = self.size; x0, x1, y0, y1 = int(sx), int(sx + w), int(sy), int(sy + h); cut = lambda a, b, c, d: self.code[max(0, a):max(0, b), max(0, c):max(0, d)].ravel()
        last = self.path[-1][1] if self.path else None; still = last is not None and abs(last + 0. - (sy + self.oy)) < .04 * h + 1; self.rest = self.rest + 1 if still else 0; self.me_stands = self.rest >= 1 and self.lost == 0
        if self.lost or self.eye.change < .0004: return                        # a frozen picture, as after a fall, is no proof that we stand on something
        if self.rest >= 1: self.solid.add(cut(y1 + 2, y1 + int(.5 * h), x0 + int(.2 * w), x1 - int(.2 * w)))
        self.free.add(np.concatenate([cut(y0 - int(.5 * h), y0 - 2, x0, x1), cut(y0, y0 + int(.6 * h), x0 - int(.5 * w), x0 - 2)]), .6)
        if not still and self.k % 2 == 0: self.free.add(cut(y0, y1, x1 + 2, x1 + int(.3 * w)), .3)
        if self.moving.any():
            c = self.code[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]; m = self.moving[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] > 0
            if m.sum() > .1 * w * h: self.body.add(c[m], .5)
    rest = 0; bad = 0; pics = []

    def ground(self, sx, sy):
        """The chance that each pixel is solid, smoothed, and the ground as the model wants it. The part past the edge of the view is a guess: more of the same."""
        c = self.code; H, W = c.shape; w, h = self.size; s, f = self.solid.of(c), self.free.of(c); s = s / max(1e-6, self.solid.total); f = f / max(1e-6, self.free.total); p = (s + 5e-4) / (s + f + 1e-3)
        x0, y0 = int(sx - .15 * w), int(sy - .1 * h); a = self.moving > 0; p = np.where(a, .2, p).astype(np.float32); p[max(0, y0):max(0, int(sy + h - 1)), max(0, x0):max(0, int(sx + 1.15 * w))] = 0
        k = max(3, int(min(w, h) * .3)) | 1; m = (cv2.blur(p, (k, 3)) > .55).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(3, int(.25 * h)), max(3, int(.4 * w))), np.uint8))
        for f in self.foes: m[max(0, int(f[1] - self.oy)):max(0, int(f[1] - self.oy + f[3] - 1)), max(0, int(f[0] - self.ox)):max(0, int(f[0] - self.ox + f[2]))] = 0
        for x, y, a, b in self.bumps: m[max(0, int(y - self.oy)):max(0, int(y - self.oy + b)), max(0, int(x - self.ox)):max(0, int(x - self.ox + a))] = 1
        self.mask = m; self.pad = pad = int(4 * w); right = np.repeat(m[:, -3:-2], pad, 1); left = np.repeat(m[:, 2:3], pad, 1); self.G = Ground(np.hstack([left, m, right]) > 0, max(4, int(.8 * w)), max(4, int(.9 * h)), .3 * h); self.G.dn = np.minimum(self.G.dn, self.G.H - 2)

    def creatures(self, sx, sy):
        """Things that move, apart from us. Speeds are measured in the world."""
        w, h = self.size; now = []; T = self.eye.dt
        for b in self.things(.35 * min(w, h), 3 * max(w, h), self.lively):
            if b[0] < sx + 1.1 * w and b[0] + b[2] > sx - .1 * w and b[1] < sy + 1.1 * h and b[1] + b[3] > sy - .1 * h: continue
            if min(b[2], b[3]) < .3 * min(w, h): continue
            x, y = b[0] + self.ox, b[1] + self.oy; near = [f for f in self.foes if abs(f[0] + f[4] * T - x) < 1.2 * w and abs(f[1] - y) < 1.2 * h]; f = min(near, key=lambda f: abs(f[0] + f[4] * T - x) + abs(f[1] - y), default=None)
            slid = -self.drift[0]                                            # how far the view moved. What keeps pace with a part of it is scenery
            if f and abs(slid) > 5 and .3 < (x - f[0]) / slid < 1.1: self.scenery += 1; continue
            if f is None and (not self.mask_below(b) or len(self.path) > 5 and abs(b[0] + b[2] / 2 - sx - w / 2) < 3.2 * w): continue      # nothing real appears right beside us
            v = float(np.clip((x - f[0]) / T, -15 * w, 15 * w)) if f else 0.; v = .5 * f[4] + .5 * v if f and f[6] else v; now.append((x, y, b[2], b[3], v, 0, 0 if f is None else f[6] + 1))
        kept = [(f[0] + f[4] * T, f[1], f[2], f[3], f[4], f[5] + 1, f[6]) for f in self.foes if f[5] < 4 and f[6] > 0 and not any(abs(f[0] + f[4] * T - n[0]) < 1.2 * w and abs(f[1] - n[1]) < 1.2 * h for n in now)]; self.foes = (now + kept)[:12]

    def mask_below(self, b): x, y = int(b[0] + b[2] / 2), int(b[1] + b[3]); h = self.size[1]; return bool(self.mask[max(0, y - int(.2 * h)):y + int(.4 * h), max(0, min(x, self.mask.shape[1] - 1))].any())
    scenery = 0

    # ---- the next move ----
    def spots(self, x, y): return int(x // (2 * self.size[0])), int(y // (2 * self.size[1]))
    def decide(self):
        P = self.phys; x, y, vx, vy, gr = self.me; G, pad = self.G, self.pad; foes = self.foes; w, h = self.size; ix, iy = .1 * w, .1 * h; par = [P[q] for q in ("speed", "run", "stop", "air", "drift", "g", "jump")] + [0.]
        X, Y = x - self.ox + pad + ix, y - self.oy + iy; col = int(np.clip(round(X), 0, G.W - 1)); near = [r for r in range(max(0, int(Y - .35 * h)), min(G.H - 1, int(Y + .35 * h))) if G.stand[r, col]]; row = min(near, key=lambda r: abs(r - Y), default=None)
        if row is not None and (self.me_stands or vy >= 0 and self.leap is None and abs(row - Y) < .2 * h): Y, vy, gr = float(row), 0., True
        else: gr = self.me_stands and row is not None
        s = [np.array([v]) for v in (X, Y, vx, vy, gr)]
        for i in range(REPLY):
            d, j = self.sent[i // SLOT]; new = j and i % SLOT == 0 and not (self.sent[i // SLOT - 1][1] if i >= SLOT else self.was); s = G.tick(par, *s, np.array([d]), np.array([new]))      # only pressing the key makes us jump, not holding it
        self.was = self.sent[-1][1]; S = tuple(v[0].item() for v in s); self.expect = (S[0] - pad - ix + self.ox, S[1] - iy + self.oy, S[2], S[3], S[4]); m = len(foes); T = np.arange(330) * DT + REPLY * DT
        g = Goals(np.stack([f[0] - self.ox + pad + (f[2] - G.w) / 2 + np.clip(f[4], -8 * w, 8 * w) * T for f in foes], 1), np.tile([f[1] - self.oy + f[3] - G.h for f in foes], (330, 1)), np.array([(f[2] + G.w) / 2 for f in foes]), np.array([(f[3] + G.h) / 2 for f in foes]), np.ones(m, bool), np.full(m, self.kill)) if m else None
        K = GROUND if S[4] else pp.FALL
        if S[4] and not self.jumps and len(self.path) > 1: K = K[:, (K[3] > 0) & (K[4] < 6)]; self.plan = None      # measure a jump first: it also proves who we are
        if self.plan is not None: K = np.concatenate([K, self.plan[:, None]], 1)      # going on as planned is one of the choices, and wins a near tie
        if self.was: K = K.copy(); K[4] = np.maximum(K[4], SLOT)                 # let go of the key first
        o = pp.play(G, par, S, K, g); cost = self.price(S[0], o["x"], o["y"], o["t"] * DT, o["dead"], o["landed"], K)
        first = cost; again = np.zeros(len(cost))
        for a, b in self.deaths[-12:]: again += (o["jt"] < 99) & (np.abs(self.expect[0] + S[2] * o["jt"] * DT - a) < .3 * w) & (abs(self.expect[1] - b) < h)
        cost = cost + np.minimum(.4 * again, 1.)                            # this very jump killed us before: rather jump a little earlier or later
        order = np.argsort(cost, kind="stable"); picks = []; met = set()
        for i in order[:150]:
            key = (int(o["x"][i] // (.5 * w)), int(o["y"][i] // (.5 * h)))
            if key in met: continue
            met.add(key); picks.append(i)
            if len(picks) == 10: break
        picks = np.array(picks); off = np.repeat([-.35 * w, .35 * w], len(picks)); two = np.tile(picks, 2); o3 = pp.play(G, par, (S[0] + off, *S[1:]), K[:, two], g); risk = np.zeros(K.shape[1]); np.add.at(risk, two, np.where(o3["dead"] & ~o["dead"][two], 1.5, 0))
        n = pp.SECOND.shape[1]; r = np.repeat(picks, n); o2 = pp.play(G, par, (o["x"][r], o["y"][r], o["vx"][r], 0., True), np.tile(pp.SECOND, len(picks)), g, o["t"][r].astype(int), 84)
        total = self.price(S[0], o2["x"], o2["y"], (o["t"][r] + o2["t"]) * DT, o["dead"][r] | o2["dead"], o2["landed"], None) + (cost - first)[r] + risk[r] + 2 * ~o["landed"][r] + .5 * self.known(o["x"][r], o["y"][r]); total -= .15 * (r == K.shape[1] - 1) * (self.plan is not None); b = int(total.argmin()); best = int(r[b]); k, jt = K[:, best], int(o["jt"][best]); jt += SLOT * (not S[4] and jt < 99); slots = []      # after a fall, press a moment after landing: a key pressed too early does nothing in many games
        for q in range(4):
            i = q * SLOT; d = (k[5] if i < jt + k[6] else k[7]) if i >= jt else (k[0] if i < k[1] else k[2]); slots.append((int(d), jt <= i or q < self.holding and S[3] + P["g"] * i * DT < 0))
        if jt < REPLY: self.took = (self.expect[0] + S[2] * jt * DT, self.expect[1], self.eye.t)
        if jt < REPLY: self.leap = (self.eye.t + .2 + jt * DT, self.expect[1]); self.air = []; self.holding = 8 - (4 - jt // SLOT)
        else: self.holding = max(0, self.holding - 4)
        if jt < REPLY: self.plan = np.array([k[5], jt + k[6] - REPLY, k[7], 0, 0, 0, 0, 0])
        else: self.plan = np.array([k[0], k[1] - REPLY, k[2], k[3], max(0, k[4] - REPLY), k[5], k[6], k[7]])
        self.sent = slots; c = self.spots(x, y); self.count[c] = self.count.get(c, 0) + 1; self.high = max(self.high, x); self.why = f"at {x / w:.0f},{y / h:.0f} {'on ground' if gr else 'in the air'}, {m} creatures, cost {total[b]:.1f}, speed {P['speed'] / w:.0f} {P['run'] / w:.0f} {P['stop'] / w:.0f} {P['air'] / w:.0f} {P['drift'] / w:.0f} jump {P['jump'] ** 2 / 2 / P['g'] / h:.1f}"
        return self.press(slots)
    def known(self, x, y):
        w, h = self.size; X, Y = x - self.pad - .1 * w + self.ox, y + self.oy; out = np.array([self.count.get(self.spots(a, b), 0) for a, b in zip(X, Y)], float); return np.minimum(out, 40) * .12
    def price(self, x0, x, y, t, dead, landed, K):
        """Seconds lost against running freely towards the side where the level goes on."""
        far = np.minimum(x - x0, self.G.W - self.pad - self.G.w - x0 + self.size[0]) * self.way; return t - far / self.phys["speed"] + 12 * dead + 1.5 * (~landed & ~dead) + self.known(x, y)
    def press(self, slots):
        p = self.prog(); i = 0
        while i < len(slots):
            n = i
            while n < len(slots) and slots[n] == slots[i]: n += 1
            d, j = slots[i]; p.hold([{1: self.R, -1: self.L}.get(d), self.jump if j else None, self.run if d and self.fast else None], 50 * (n - i)); i = n
        return p

    # ---- not a side view: perhaps a map between levels, or a menu that we do not understand ----
    def roam(self):
        """Walk each way in turn from every place we come to, least tried first, and press the jump key there: that enters a level on most maps."""
        H, W = self.eye.gray.shape; b = max(self.things(.012 * W, .2 * W), key=lambda b: b[2] * b[3], default=None); self.roams += 1; q = self.roams % 6
        if b is not None and q in (2, 3): self.marker = (round((b[0] + b[2] / 2 + self.ox) / (.03 * W)), round((b[1] + b[3] / 2 + self.oy) / (.03 * W)))
        if self.roams > 36: self.fresh(); return self.find()
        self.why = f"not a side view? walking about, at {self.marker}"
        if q == 1:
            ways = [k for k in (self.R, self.U, self.D, self.L) if k]; k = min(ways, key=lambda k: self.tried.get((self.marker, k), 0)); self.tried[self.marker, k] = self.tried.get((self.marker, k), 0) + 1; return self.prog().hold(k, 200)
        if q == 5: return self.prog().hold((), 50).hold(self.jump, 100).hold((), 50)
        return self.prog().hold((), 200)
    marker = None
