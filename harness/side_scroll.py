"""Side-on games whose level is larger than the screen.

1. Scroll: the shift that lines up the edges of two pictures. Hills far away slide more slowly, always by the same ratio, so the ground is told from them.
   Adding the shifts up gives world coordinates.
2. Who are we? What goes the way we push and rises when we jump, or what stays in place on the screen while the view follows it. After that we know our colours.
3. What is solid? Learned from colours: what we stand on is solid, what we pass through is not. What we walk in front of holds us only from above.
4. Creatures: what moves against every layer of the picture and does not have the colours of the scenery. They walk to the edge of their floor and may fall.
5. Physics: top speed, the curve of our jump, and how long after a picture the keys work, measured in play.
6. Act: five times a second, play a few hundred short key plans forward in the model of platform_plan.py and use the best one: far to the right, not into
   a gap or a creature. When the right leads nowhere, a map of the level shows the way to places that we have not seen.
7. A new scene must prove that something in it obeys us, or else we walk about and press the jump key: that gets past most maps and menus. What we learned
   is kept in copies, because fades and menus teach nonsense.

A level that fits on one screen is left to platform_plan.py. All work is counted in steps, never timed."""
import copy, re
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

THIRD = pp.plans([(d, 999, d, 0, 0, 0, 0, 0) for d in (-1, 0, 1)] + [(d, 999, d, 1, n, d, 999, d) for d in (-1, 0, 1) for n in (0, 9)])      # to see whether we would still be alive a moment later

class Land(Ground):
    """Ground that also has tops which only hold us when we come from above. tops: the first solid pixel of each."""
    def __init__(self, solid, w, h, lip, tops=None):
        super().__init__(solid, w, h, lip); self.next = None
        if tops is None or not tops.any(): return
        H, W = solid.shape; t = np.zeros((H, W + w), np.int32); t[:, 1:W + 1] = tops.cumsum(1)[:, :]; t[:, W + 1:] = t[:, W:W + 1]; on = np.zeros((H, W), bool)
        x = np.arange(W); n = t[:, np.minimum(x + w - 1, W)] - t[:, np.minimum(x + 1, W)] > max(1, w // 6); on[:H - h] = n[h:]; on[:H - 1] = on[:H - 1] & ~on[1:]; on[H - h - 1:] = False; on &= ~self.C.reshape(H, W)      # rows where our feet are just above a top
        ys = np.where(on, np.arange(H, dtype=np.int32)[:, None], 9999); self.next = np.minimum.accumulate(ys[::-1], 0)[::-1].ravel(); self.on = on.ravel(); self.stand = self.stand | on
    def tick(self, P, x, y, vx, vy, gr, d, j):
        nx, ny, wx, wy, on = super().tick(P, x, y, vx, vy, gr, d, j)
        if self.next is None: return nx, ny, wx, wy, on
        W = self.W; ix = np.minimum(np.maximum(np.rint(nx), 0), W - 1).astype(np.int64); row = np.minimum(np.maximum(np.rint(y - .02), 0), self.H - 2).astype(np.int64); top = self.next[row * W + ix]
        hit = (wy >= 0) & ~j & (np.rint(ny + 1) >= top); ny = np.where(hit, np.minimum(ny, top), ny); return nx, ny, wx, np.where(hit, 0, wy), on | hit

class Shift:
    """How far the picture slid since the last one, from signed edges, so that flat areas and brightness say nothing."""
    N = (270, 480)                                                          # room for the edges of a half-size picture and its shifts
    def edges(self, gray):
        g = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA).astype(np.float32); out = np.zeros((*self.N, 2), np.float32)
        x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1); H, W = min(g.shape[0], 200), g.shape[1]; self.shape = H, W
        for i, a in enumerate((x, y)): out[:H, :W, i] = (np.sign(a) * (np.abs(a) > 60))[:H]
        return out
    def __init__(self): self.last = self.F = self.rival = None
    def see(self, gray, guess=(0, 0), trust=.0012, near=None):
        """(dx, dy, how sure 0 to 1). A thing at x is now at x + dx."""
        E = self.edges(gray); H, W = self.shape
        if near is not None: E[:H, :W] *= cv2.resize(near, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)[:H, :W, None]
        F = cv2.dft(E, flags=cv2.DFT_COMPLEX_OUTPUT); old, oldF = self.last, self.F; self.last, self.F = E, F
        if old is None: return 0, 0, 1.
        c = cv2.idft(cv2.mulSpectrums(F, oldF, 0, conjB=True), flags=cv2.DFT_SCALE)[..., 0]; H, W = self.shape; mx, my = W // 3, H // 4
        q = np.roll(c, (my, mx), (0, 1))[:2 * my + 1, :2 * mx + 1]; ys, xs = np.mgrid[-my:my + 1, -mx:mx + 1]
        q = q / ((1 - np.abs(xs) / W) * (1 - np.abs(ys) / H)); n = float(min((E ** 2).sum(), (old ** 2).sum())) + 1
        far = np.abs(xs - guess[0] / 2) + np.abs(ys - guess[1] / 2); j, i = np.unravel_index((q - n * trust * np.minimum(far, 60)).argmax(), q.shape); X, Y = int(i - mx), int(j - my); self.rival = None
        # another layer of the picture that slides the same way, only faster? The nearest one is the ground
        ok = ((xs * X > 0) & (np.abs(xs) > 1.3 * abs(X)) if abs(X) > 1 else (np.abs(xs) > 1) & (abs(Y) < 1)) & (np.abs(ys - Y) < 3) | ((ys * Y > 0) & (np.abs(ys) > 1.3 * abs(Y)) & (np.abs(xs - X) < 3) if abs(Y) > 1 else False); z = np.where(ok, q, -1); more = []
        for _ in range(5):
            b, a = np.unravel_index(z.argmax(), z.shape)
            if z[b, a] < max(.2 * q[j, i], .05 * n): break
            more.append((int(a - mx) * 2, int(b - my) * 2)); z[max(0, b - 2):b + 3, max(0, a - 2):a + 3] = -1
        self.rival = more or None
        return int(i - mx) * 2, int(j - my) * 2, float(q[j, i] / n)

def finer(prev, cur, dx, dy, near=None):
    """The shift was found on a half-size picture: settle the last pixel."""
    H, W = cur.shape; best = None; m = 4
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            x, y = dx + a, dy + b; X0, X1, Y0, Y1 = max(0, x) + m, W + min(0, x) - m, max(0, y) + m, H + min(0, y) - m
            if X1 - X0 < W // 4 or Y1 - Y0 < H // 4: continue
            d = cv2.absdiff(cur[Y0:Y1:3, X0:X1:2].copy(), prev[Y0 - y:Y1 - y:3, X0 - x:X1 - x:2].copy()); d = np.minimum(d, 40); q = None if near is None else near[Y0:Y1:3, X0:X1:2]; s = float(d.mean() if q is None else (d * q).sum() / max(1., q.sum())) + .01 * (abs(a) + abs(b))
            if best is None or s < best[0]: best = (s, x, y)
    return best[1:] if best else (dx, dy)

def busy(a, b):
    """The part of the picture in which something changes: around the game may be a page."""
    m = cv2.absdiff(a, b) > 18; r, c = np.nonzero(m.sum(1) > 1)[0], np.nonzero(m.sum(0) > 1)[0]
    return (slice(int(r[0]), int(r[-1]) + 1, 2), slice(int(c[0]), int(c[-1]) + 1, 2)) if len(r) and len(c) else (slice(0, None, 2), slice(0, None, 2))

class Colours:
    """Counts of colours, 16 steps a channel, blurred so that near colours help each other."""
    def __init__(self): self.n = np.zeros((16, 16, 16), np.float32); self.soft = self.n.copy(); self.total = 0.
    def add(self, code, w=1.):
        """One look counts the same whatever its size."""
        if len(code) < 4: return
        self.n = .995 * self.n + w * np.bincount(code, minlength=4096).reshape(16, 16, 16).astype(np.float32) / len(code); self.soft = self.blur(); self.total = float(self.n.sum())
    def blur(self):
        s = self.n
        for ax in range(3): p = np.pad(s, [(1, 1) if i == ax else (0, 0) for i in range(3)]); s = .25 * np.take(p, range(16), ax) + .5 * np.take(p, range(1, 17), ax) + .25 * np.take(p, range(2, 18), ax)
        return s
    def of(self, code): return self.soft.ravel()[code]

def codes(img): return (img[..., 0] >> 4).astype(np.int32) * 256 + (img[..., 1] >> 4) * 16 + (img[..., 2] >> 4)
def box(a, w, h): return cv2.boxFilter(a.astype(np.float32), -1, (int(w), int(h)), borderType=cv2.BORDER_CONSTANT)

class Atlas:
    """What we know of the level, in cells of half our size, and how far every place is from one that we have not been to.
    Up only goes as high as we jump above something to stand on. Drawn anew all the time, a fixed amount of work at every decision."""
    N = (260, 520)
    def __init__(self, size): self.c = max(3., .5 * min(size)); self.b = [max(1, int(round(v / self.c))) for v in size]; N = self.N; self.wall = np.full(N, -1, np.float32); self.top = np.zeros(N, bool); self.seen = np.zeros(N, np.float32); self.tired = np.zeros(N, np.float32); self.V = np.full(N, 1e4, np.float32); self.at = [-N[0] // 2, -N[1] // 2]; self.work = None; self.turn = 0; self.goal = None
    def cell(self, x, y): return np.rint(np.asarray(y) / self.c - self.at[0]).astype(int), np.rint(np.asarray(x) / self.c - self.at[1]).astype(int)
    def centre(self, x, y):
        """Keep us away from the border of the sheet."""
        for ax, v in enumerate(self.cell(x, y)):
            n = self.N[ax]
            if .2 * n < v < .8 * n: continue
            d = int(v) - n // 2; self.at[ax] += d; self.work = None; cut = [slice(None)] * 2; cut[ax] = slice(max(0, n - d), n) if d > 0 else slice(0, min(n, -d))
            for name, blank in (("wall", -1), ("top", False), ("seen", 0), ("tired", 0), ("V", 1e4)): a = np.roll(getattr(self, name), -d, ax); a[tuple(cut)] = blank; setattr(self, name, a)
    def draw(self, mask, tops, ox, oy, view):
        c = self.c; x0, y0, x1, y1 = view; k = max(1, int(c)); R = np.arange(int(np.ceil((oy + y0) / c)), int((oy + y1) / c)); C = np.arange(int(np.ceil((ox + x0) / c)), int((ox + x1) / c)); i, j = R - self.at[0], C - self.at[1]; a, b = (i >= 0) & (i < self.N[0]), (j >= 0) & (j < self.N[1])
        R, C, i, j = R[a], C[b], i[a], j[b]; y, x = np.clip(((R + .5) * c - oy).astype(int), 0, mask.shape[0] - 1), np.clip(((C + .5) * c - ox).astype(int), 0, mask.shape[1] - 1)
        if not len(i) or not len(j): return
        q = cv2.blur(mask.astype(np.float32), (k, k))[np.ix_(y, x)]; old = self.wall[np.ix_(i, j)]; self.wall[np.ix_(i, j)] = np.where(old < 0, q, .6 * old + .4 * q)
        if tops is not None: self.top[np.ix_(i, j)] = cv2.dilate(tops.astype(np.uint8), np.ones((k, 1), np.uint8))[np.ix_(y, x)] > 0
    def been(self, x, y): r, c = self.cell(x, y); self.seen[max(0, r - 2):r + 3, max(0, c - 2):c + 3] += 1
    def think(self, x, y, jump):
        r, c = (int(v) for v in self.cell(x, y))
        if self.work is None or self.turn >= 4:
            if self.work is not None: self.V[:] = 1e4; self.V[self.cut] = self.work; self.aim(r, c)
            self.turn = 0; A, B = 48, 72; self.cut = cut = slice(max(0, r - A), r + A), slice(max(0, c - B), c + B); wall = self.wall[cut]; bw, bh = self.b; full = wall > .5; body = full.copy()
            for i in range(bh):
                for j in range(bw):
                    if i or j: q = np.ones_like(full); q[:full.shape[0] - i, :full.shape[1] - j] = full[i:, j:]; body |= q
            hold = full | self.top[cut]; under = np.ones_like(full); under[:-bh] = hold[bh:]
            for j in range(1, bw): under[:-bh, :-j] |= hold[bh:, j:]
            self.body = body; high = np.full(full.shape, 99, np.int32); n = np.full(full.shape[1], 99)
            for i in range(full.shape[0] - 1, -1, -1): n = np.where(under[i], 0, np.minimum(n + 1, 99)); high[i] = n
            near = -cv2.dilate(-high.astype(np.float32), np.ones((1, 9), np.uint8)); self.up = near <= jump / self.c + .5
            edge = cv2.dilate((wall < 0).astype(np.uint8), BOX) > 0; seen, tired = self.seen[cut], self.tired[cut]; self.seed = np.where(body, 1e4, np.where(seen > 0, 70 + 4 * np.minimum(seen, 40), np.where(edge, 0, 10)) + tired).astype(np.float32); self.work = self.seed.copy()
        V = self.work; lift = np.where(self.up, 1.5, 1e4).astype(np.float32); block = self.body
        for _ in range(60):
            W = V.copy(); np.minimum(W[:, 1:], V[:, :-1] + 1, out=W[:, 1:]); np.minimum(W[:, :-1], V[:, 1:] + 1, out=W[:, :-1]); np.minimum(W[:-1], V[1:] + .7, out=W[:-1]); np.minimum(W[1:], V[:-1] + lift[:-1], out=W[1:]); W[block] = 1e4; V = W
        self.work = V; self.turn += 1
    def aim(self, r, c):
        """Which place are we going to? The longer we try, the less we want it."""
        V = self.V
        for _ in range(250):
            a, b = max(0, r - 1), max(0, c - 1); q = V[a:r + 2, b:c + 2]
            if q.size == 0: return
            i, j = np.unravel_index(q.argmin(), q.shape); i, j = a + int(i), b + int(j)
            if (i, j) == (r, c) or V[i, j] >= V[r, c] and V[r, c] < 9e3: break
            r, c = i, j
        self.goal = r, c; self.tired[max(0, r - 3):r + 4, max(0, c - 3):c + 4] += 8
    def cost(self, x, y):
        """Steps still to go from each place."""
        r, c = self.cell(x, y); out = np.full(len(r), 1e4, np.float32)
        for i in (0, -1, 1):
            for j in (0, -1, 1): a, b = np.clip(r + i, 0, self.N[0] - 1), np.clip(c + j, 0, self.N[1] - 1); out = np.minimum(out, self.V[a, b] + 1.5 * (abs(i) + abs(j)))
        return out

class Side(Skill):
    name = "side view"; own_start = False
    def __init__(self, a):
        super().__init__(a); self.born = self.fresh_view = self.eye.t; self.views = {}; self.won, self.spent = [0., 0.], [0., 0.]; self.touches = {}; self.met = []; b = self.b; text = b.controls; self.one = pp.Planner(a); self.scrolls = 0; self.mine = False
        self.L, self.R, self.U, self.D = (b.dirs.get(d, pp.skills.__dict__.get("ARROWS", {}).get(d) or "Arrow" + d.capitalize()) for d in ("left", "right", "up", "down"))
        self.jump = key_of(text, "[Jj]ump|[Ll]eap|[Hh]op") or b.jump or b.dirs.get("up") or "Space"; self.one.jump = b.jump or self.jump
        self.run = key_of(text, "[Rr]un(?!s? and)|[Ff]aster|[Dd]ash|[Ss]print|[Ss]peed")
        if self.run in (self.jump, self.L, self.R, self.U, self.D): self.run = None
        self.hold = np.array(self.HOLD); self.kill = self.one.kill; self.shift = Shift(); self.size = None; self.body = Colours(); self.solid = Colours(); self.free = Colours(); self.phys = None; self.jumps = []
        self.skin, self.deep, self.thru = Colours(), Colours(), Colours(); self.harm, self.safe, self.view_colours = Colours(), Colours(), Colours(); self.near = []; self.view = None; self.stirred = None; self.thin = False; self.inside = 0; self.proved = False; self.empty = 0; self.deaths = []; self.level = 0; self.best = 0.; self.tried = {}; self.roams = 0; self.first = None; self.fresh()
    def fresh(self):
        """A new place, or the start of a level."""
        self.in_game = False; self.scene += 1; self.fresh_view = self.eye.t if not self.dashing else self.fresh_view; self.store(); self.place = None; self.graves = []; self.recall()
        self.ox = self.oy = 0; self.me = None; self.mode = "find"; self.since = self.eye.t; self.tracks = []; self.sent = [(0, False)] * 4; self.arm = False; self.guesses = self.maybe = None; self.pushes = []; self.lost = 0; self.path = []; self.count = {}; self.high = 0.; self.when = self.eye.t; self.air = []; self.rising = -9.; self.gone = self.hops = 0; self.blinks = {}; self.drift = (0, 0); self.old = []; self.way = 1; self.foes = []; self.plan = None; self.life = getattr(self, 'life', 0) + 1; self.leap = None; self.rest = 0; self.bumps = []; self.fast = False; self.took = None; self.floating = 0; self.atlas = None; self.fresh_high = self.eye.t; self.search = False; self.hunts = 0; self.shown = None; self.near = []; self.trial = self.obeyed = self.pushed = 0; self.stood = None; self.steady = None; self.slides = 0
    # ---- what the screen shows ----
    def marks(self):
        if not self.mine and not self.probing: return self.one.marks()
        k = self.eye.k; w, h = self.size or (0, 0); m = [((self.me[0] - self.ox + w / 2) * k, (self.me[1] - self.oy + h / 2) * k, (0, 0, 255))] if self.me else []
        return m + [((f[0] - self.ox + f[2] / 2) * k, (f[1] - self.oy + f[3] / 2) * k, (0, 255, 0)) for f in self.foes if f[8]]
    def step(self):
        """A picture that we did not think of must not stop the game: begin afresh, and after many surprises leave it to the other planner."""
        try: return self.look() if self.odds < 12 else self.one.step()
        except (ValueError, IndexError, TypeError, ArithmeticError, cv2.error, np.linalg.LinAlgError) as err:
            self.odds += 1; self.mine = True; self.atlas = self.place = None; self.places = []; self.copies = self.copies[:1]; self.shift = Shift(); self.pics = []; self.fresh(); self.why = f"surprised: {type(err).__name__}"; return self.prog().hold((), 200)
    odds = failed = 0; blind = -1.; probed = 0; probing = resign = seen_me = False
    def look(self):
        e = self.eye; cur = e.gray
        if e.t < self.blind: p = self.one.step(); self.why = self.one.why; return p
        if self.blind > 0: self.blind = -1.; self.shift = Shift(); self.pics = []; self.fresh()
        prev = e.prev; self.code = codes(e.img); floor = self.ground_edges(); near = self.loose(prev, cur, floor); guess, trust = self.expected(); dx, dy, sure = self.shift.see(cur, guess, trust, near); cut = False
        if prev is None or prev.shape != cur.shape: dx = dy = 0; cut = prev is not None
        elif e.change < .0006: dx = dy = 0                                    # flat colours: even a slow slide changes only a few edges
        elif sure < .28 and e.change > .25: cut = True; dx = dy = 0
        elif self.shift.rival or self.ratio: dx, dy = self.nearest(prev, cur, (dx, dy), self.shift.rival or [], guess if trust > .002 else None)
        elif dx or dy: dx, dy = finer(prev, cur, dx, dy, near)
        if not self.ratio and not cut and prev is not None and prev.shape == cur.shape and abs(dx) > 11 and e.change > .03: self.behind(prev, cur, dx)
        if (dx or dy) and not cut:                                            # does the picture really slide, or is it water that glitters? Then most of it stays
            m = cv2.warpAffine(prev, np.float32([[1, 0, dx], [0, 1, dy]]), (cur.shape[1], cur.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE); part = busy(prev, cur); off = cv2.absdiff(m, cur)[part] > 22; still = e.diff[part] < 9
            if (off & still).mean() > max(.12, 1.5 * (~still & ~off).mean()): dx = dy = 0
        self.drift = (dx, dy); self.cut = cut
        if self.mine and cur[cur.shape[0] // 5:-cur.shape[0] // 5, cur.shape[1] // 6:-cur.shape[1] // 6].std() < 5:      # one colour all over: between two scenes
            if self.mode != "blank": self.moved_on(); self.mode = "blank"
            self.why = "nothing to see"; return self.prog().hold((), 200)
        if self.mode == "blank": self.fresh(); cut = False
        if e.t - self.stepped > .9 and self.mode == "play": self.stalls = [t for t in self.stalls if e.t - t < 25] + [e.t]      # the agent took over, because nothing moved any more
        self.stepped = e.t
        if len(self.stalls) > 1: self.stalls = []; self.moved_on(); return self.walk()
        if not cut and (abs(dx) > 2 or abs(dy) > 2) and sure > .3: self.scrolls += 1
        if not self.mine:
            if self.scrolls >= 2 or self.one.off:
                self.mine = True
                if not self.probing: self.fresh()
                self.probing = False
            elif self.probed < 25: self.probed += 1; self.probing = True      # the first five seconds go to the right: that shows who we are and whether the view follows, whatever kind of level it is
            else:
                if self.probing: self.probing = False; self.fresh()
                p = self.one.step(); self.empty = 0 if any(g.alive for g in self.one.goals) else self.empty + str(getattr(self.one, "why", "")).startswith("nothing left"); self.one.off |= self.empty > 2      # it plays for things to collect, and there are none
                self.why = getattr(self.one, "why", ""); self.bad = min(30, self.bad + 1) if self.one.me and self.one.miss > .4 else max(0, self.bad - 1); self.one.off |= self.bad > 24      # its predictions keep failing: it does not understand this picture
                return p
        if self.ratio and not self.sure_ratio:                                # until now we took hills for ground now and then: the map and the speeds are nonsense
            self.sure_ratio = True; self.atlas = self.place = None; self.places = []; self.blinks = {}; self.bumps, self.graves, self.deaths, self.foes, self.pics, self.paces, self.log, self.steps, self.path = [], [], [], [], [], [], [], [], []; self.phys = None; self.copies = (); self.high = -1e9; self.fresh_high = e.t; self.search = False; self.doubt = 0.
            if self.mode == "play" and self.me: self.me = (self.me[0] - self.ox, self.me[1] - self.oy, 0., 0., self.me[4]); self.ox = self.oy = 0; self.leap = self.plan = None; self.begin()
            if self.me: self.high = self.me[0]
        if cut: self.moved_on()
        self.ox -= dx; self.oy -= dy                                          # where the top left corner of the picture is in the world
        self.stir(prev, dx, dy, cut); self.k += 1
        p = self.onward()
        return p or {"find": self.find, "play": self.play, "roam": self.roam}[self.mode]()

    def onward(self):
        """Whatever we think we understand: when nothing new has come into view for a while, just run on and jump. That needs no understanding,
        and it goes on for as long as it helps. Going back the other way is tried now and then."""
        e = self.eye; H, W = e.gray.shape; c = round(self.ox / (.25 * W)), round(self.oy / (.35 * H)), self.scene
        way = bool(self.dashing); self.spent[way] += e.dt if e.dt < 1 else 0
        if c not in self.views: self.views[c] = 0; self.fresh_view = e.t; self.won[way] += 1
        if len(self.views) > 4000: self.views = {c: 0}
        idle = e.t - self.fresh_view
        if self.dashing:
            if idle < 4 or e.t - self.dashing < 6: return self.dash()
            self.dashing = 0.; good = self.won[1] / self.spent[1] > 1.3 * self.won[0] / max(1., self.spent[0]); self.patience = max(3., .6 * self.patience) if good else min(40., 1.5 * self.patience);      # which way of playing shows us more of the level? self.fresh_view = e.t; self.fresh(); return None
        if idle > self.patience and self.mode != "roam": self.dashing = e.t; self.dashes += 1; self.beat = 0; self.why = ""; return self.dash()
        return None
    def dash(self):
        stuck = max(map(abs, self.drift)) < 2 and self.eye.change < .02; self.beat = 0 if stuck and self.beat > 2 else self.beat + 1; j = self.beat % 6 < 2; self.why = "nothing new for a while: running on"; k = self.L if self.dashes % 4 == 0 else self.R
        return self.prog().hold([k, self.jump if j else None], 200)
    views = {}; fresh_view = dashing = 0.; patience = 9.; dashes = beat = scene = 0

    def nearest(self, prev, cur, a, more, guess=None):
        """Layers far away slide more slowly than the ground, always by the same ratio, and often they fill more of the picture. Tiles that repeat
        look like a second layer too, but they are off by a fixed distance. So a ratio that holds at several speeds is a real layer."""
        a = finer(prev, cur, *a) if a[0] or a[1] else a; H, W = cur.shape; ax = int(abs(a[1]) > abs(a[0])); R = self.ratio
        if R: more = more + [(round(R * a[0]), round(R * a[1]))]
        elif abs(a[ax]) > 3: more = more + [(2 * a[0], 2 * a[1])]
        def off(s): M = np.float32([[1, 0, s[0]], [0, 1, s[1]]]); return cv2.absdiff(cv2.warpAffine(prev, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0), cur)[::2, ::2]
        A = off(a); step = (0, 1) if ax else (1, 0); A = np.minimum(A, np.minimum(off((a[0] + step[0], a[1] + step[1])), off((a[0] - step[0], a[1] - step[1]))))      # the picture was made smaller, so a shift can fall between two pixels
        m, k = (min(n // 5, max(max(abs(s[i]) for s in more), abs(a[i])) // 2 + 2) for i, n in ((0, W), (1, H))); p = busy(prev, cur); cut = tuple(slice(max(e, (q.start or 0) // 2), max(max(e, (q.start or 0) // 2) + 8, min(N // 2 - e, (q.stop or N) // 2))) for e, q, N in ((k, p[0], H), (m, p[1], W))); rich = cv2.subtract(cv2.dilate(cur, BOX), cv2.erode(cur, BOX))[::2, ::2][cut] > 25; plain = A[cut] > 20; far = plain & rich; good = (A[cut] < 10) & rich; area = far.size; best = None; found = []
        if plain.mean() < .015 or far.size < .04 * W * H: return a                                       # one layer explains it all. Only places with a pattern count: a plain place fits every shift
        for s in dict.fromkeys(more):
            top = None
            for t in [(s[0] + i, s[1] + j) for i in (-1, 0, 1) for j in ((-1, 0, 1) if s[1] else (0,))]:
                B = off(t)[cut]; mine = cv2.countNonZero((far & (B < 10)).astype(np.uint8)) / area
                if top is None or mine > top[0]: top = (mine, t, B)
            his = cv2.countNonZero((good & (top[2] > 20)).astype(np.uint8)) / area; found.append((top[0], his, top[1])); t = top[1]; z = top[0] * (1 - .004 * abs(t[0] - a[0]) - .004 * abs(t[1] - a[1]) - .012 * max(0, abs(t[0]) - 2.2 * abs(a[0]) - 5) - .012 * max(0, abs(t[1]) - 2.2 * abs(a[1]) - 5))
            if best is None or z > best[0]: best = (z, his, t)
        if R:
            t = found[list(dict.fromkeys(more)).index(more[-1])][2]; slack = lambda s: np.minimum(off(s), np.minimum(off((s[0] + step[0], s[1] + step[1])), off((s[0] - step[0], s[1] - step[1]))))[cut]
            rest = lambda s: cv2.countNonZero((far & (slack(s) > 20)).astype(np.uint8)) / area; odd = lambda s: 0. if guess is None else 3e-4 * min(30, abs(s[ax] - guess[ax]))      # where we should be on the screen by now says something too
            return t if rest(t) + odd(t) + .001 < rest((round(a[0] / R), round(a[1] / R))) + odd(a) else a      # is this shift the near layer or the far one? What it leaves over must fit the other
        least = max(.004, .25 * float(far.mean()))
        if abs(a[ax]) > 6:
            self.seen_ratios = (self.seen_ratios + [(abs(a[ax]), [t[ax] / a[ax] for mine, _, t in found if mine > least and t[ax] * a[ax] > 0])])[-14:]
            for q in {round(v, 1) for _, vs in self.seen_ratios for v in vs if 1.25 < v < 6}:
                hit = [(n, v) for n, vs in self.seen_ratios for v in vs if abs(v - q) < .09]; n = [h[0] for h in hit]
                if len(set(n)) > 3 and max(n) > 1.5 * min(n) and len(set(n)) >= .6 * len({v[0] for v in self.seen_ratios}): self.ratio = float(np.median([h[1] for h in hit])); break
        if best[0] <= max(.1 * best[1], least) or not a[ax]: return a
        q = best[2][ax] / a[ax]; twins = {n for n, vs in self.seen_ratios if any(abs(v - q) < .12 for v in vs)}; return best[2] if len(twins) > 2 else a      # seen once, it may be a row of bricks that fits one brick further on
    def behind(self, prev, cur, x):
        """We know how the ground slides. Does something behind it slide more slowly?"""
        H, W = cur.shape; a, b = cur[H // 8:-8, W // 4:-W // 4], prev[H // 8:-8]; k = 1 if x > 0 else -1; q = W // 4
        def at(s): return cv2.absdiff(a[::3, ::2].copy(), b[::3, q - s:q - s + a.shape[1]][:, ::2].copy())
        rich = cv2.subtract(cv2.dilate(a, BOX), cv2.erode(a, BOX))[::3, ::2] > 25; far = rich & (np.minimum(at(x), np.minimum(at(x + 1), at(x - 1))) > 20); n = int(far.sum())
        if n < .02 * far.size: return
        f = [(int((far & (at(k * s) < 10)).sum()), s) for s in range(max(2, abs(x) // 6), int(abs(x) / 1.2))]; best = max(f); mid = sorted(f)[len(f) // 2][0]
        if best[0] < .4 * n or best[0] < 1.6 * mid: return
        self.behinds = (self.behinds + [(abs(x), abs(x) / best[1])])[-12:]; v = float(np.median([r for _, r in self.behinds])); hit = {m for m, r in self.behinds if abs(r - v) < .1 * v}
        if len(hit) > 3 and max(hit) > 1.5 * min(hit) and len(hit) > .6 * len(self.behinds): self.ratio = float(np.median([r for m, r in self.behinds if m in hit and abs(r - v) < .1 * v]))
    behinds = []
    ratio = None; seen_ratios = []; sure_ratio = False
    def loose(self, prev, cur, near):
        """While the picture slides, what stays where it is, such as the score, is fixed to the glass."""
        if prev is None or prev.shape != cur.shape: return near
        v = getattr(self, "view", None); inside = v is not None and v[2] - v[0] > .4 * cur.shape[1] and v[3] - v[1] > .4 * cur.shape[0] and (v[2] - v[0]) * (v[3] - v[1]) < .97 * cur.size
        if inside: m = np.zeros(cur.shape, np.float32); m[v[1] + 3:v[3] - 3, v[0] + 3:v[2] - 3] = 1; near = m if near is None else near * m      # around the game may be a page
        d = cv2.absdiff(prev, cur)
        if (d[::3, ::3] > 18).mean() < .07: return near
        m = cv2.dilate((d > 12).astype(np.uint8), BOX).astype(np.float32); return m if near is None else m * near
    def ground_edges(self):
        """Hills far away slide more slowly than the ground, and often they fill more of the picture. What counts is what we stand on."""
        c = self.code
        if not self.mine or self.solid.total < 4: return None
        q = (self.share(self.solid) > .01) & (self.share(self.solid) > 1.5 * self.share(self.free)); m = cv2.dilate(cv2.morphologyEx(q[c].astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), np.ones((7, 7), np.uint8)).astype(np.float32); share = float(m.mean())
        return .2 + .8 * m if share > .03 else None
    def expected(self):
        """Tiles repeat, so several shifts can look right. We know how fast we go: compared with where we are on the screen now, that tells how far the view moved."""
        if self.mode != "play" or not self.path or self.lost or self.eye.prev is None: return self.drift, .0012
        x0, y0 = self.path[-1][0] - self.ox, self.path[-1][1] - self.oy; mx, my = self.expect[0] - self.path[-1][0], self.expect[1] - self.path[-1][1]; q = self.spot((x0 + mx / 2, y0 + my / 2), .04, False)
        return (self.drift, .0012) if q is None else ((q[0] - x0 - mx, q[1] - y0 - my), .004)
    def stir(self, prev, dx, dy, cut):
        """What moves in the world: it differs from several earlier pictures, laid over this one as the ground slides, and also as the hills far away slide."""
        g = self.eye.img; H, W = g.shape[:2]; low, high = cv2.erode(g, BOX), cv2.dilate(g, BOX); R = self.ratio or 0      # in colour: old games draw figures as bright as the sky behind them
        def off(old, x, y, new):
            d = np.full((H, W), new, np.uint8); A, B = (slice(max(0, y), H + min(0, y)), slice(max(0, x), W + min(0, x))), (slice(max(0, -y), H + min(0, -y)), slice(max(0, -x), W + min(0, -x)))
            q = old[B]; q = cv2.max(cv2.subtract(low[A], q), cv2.subtract(q, high[A])); d[A] = cv2.max(cv2.max(q[..., 0], q[..., 1]), q[..., 2]); return d      # a pixel of slack
        self.moving = np.zeros((H, W), np.uint8); self.lively = self.moving; prev = self.eye.prev_img
        if cut or prev is None: self.pics = []; return
        self.pics = [(p, x + dx, y + dy) for p, x, y in self.pics[-5:]] + [(prev, dx, dy)]; m = np.full((H, W), 255, np.uint8); glass = m; n = len(self.pics)
        for i in sorted({0, max(0, n - 3), n - 1}):                          # also one from a second ago: the place that a slow walker has just left is no creature
            p, x, y = self.pics[i]
            if abs(x) >= W or abs(y) >= H: continue
            new = 0 if i == n - 1 else 255; d = off(p, x, y, new); fx, fy = (round(x / R), round(y / R)) if R else (0, 0)
            if (fx, fy) != (x, y): d = np.minimum(d, off(p, fx, fy, new))
            if R and abs(x) > 3: d = np.minimum(d, off(p, round(x / R / R), round(y / R / R), new))      # and what is still further away
            m = np.minimum(m, d)
            if x or y: glass = np.minimum(glass, off(p, 0, 0, new))          # what stays where it is on the screen, like the score. Or like us
        self.moving = (m > 20).astype(np.uint8) * 255; self.lively = self.moving & ((glass > 20).astype(np.uint8) * 255)
        if self.k % 2 == 0: c = self.code[1::3, 1::3]; self.view_colours.add(c[self.moving[1::3, 1::3] == 0])
    def things(self, lo, hi, m=None):
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(self.moving if m is None else m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), connectivity=8); st = st[1:]; st = st[(np.maximum(st[:, 2], st[:, 3]) >= lo) & (st[:, 2] <= hi) & (st[:, 3] <= hi) & (st[:, 4] > 6)]
        return [tuple(float(v) for v in s[:4]) for s in st[np.argsort(-st[:, 4])][:40]]

    # ---- a new place ----
    KNOWN = ("body", "solid", "free", "skin", "deep", "thru", "phys", "size", "jumps", "paces", "thin", "proved", "usual", "peaks")
    stepped = 0.; stalls = []; rested = 0; copies = (); kept = k = fails = 0; lately = []
    def keep(self):
        """We go where we push, so what we have learned is worth a copy."""
        self.fails = self.failed = 0; self.kept = self.k; self.broad = self.broad or self.size; self.copies = (*self.copies, (self.k, copy.deepcopy({n: getattr(self, n) for n in self.KNOWN})))[-6:]
    def recall(self):
        """The last seconds before a new scene, a menu or a fade taught us nonsense: go back to a copy from before that."""
        if not self.copies: return
        old = [c for c in self.copies if c[0] < self.k - 14] or self.copies[:1]; self.copies = tuple(old)
        now = copy.deepcopy(old[-1][1])
        if len(self.jumps) >= len(now["jumps"]): now.update(jumps=self.jumps, peaks=self.peaks, phys=self.phys or now["phys"])      # how we jump, seen many times, is no nonsense: without it every life would make the same mistake again
        for n, v in now.items(): setattr(self, n, v)
        for c in self.lessons: self.unlearn(c)                                # but not what the fall itself has taught us
        self.lessons = []
        self.log = []; self.lately = []; self.kept = self.k
    def moved_on(self):
        """The picture was replaced: we died, or finished, or a menu came."""
        if self.mode == "play" and self.path: self.died("the picture was replaced")
        self.fresh()
    def died(self, why):
        self.met = []
        if self.took and self.eye.t - self.took[2] < 3.5: self.deaths = (self.deaths + [self.took[:2]])[-40:]      # the jump that led to it
        if self.path and not self.close and self.place is not None: self.graves = (self.graves + [self.path[-1][:2]])[-30:]
        self.why = why; end = max((n[0] for n in self.near), default=0.); c = [n[1] for n in self.near if n[0] > end - 1.7]
        if c and not self.close: self.harm.add(np.concatenate(c))              # a creature explains a death better than a colour does
        self.near = []
    took = None
    def share(self, a): return a.soft.ravel() / max(1e-6, a.total)
    def feel(self, sx, sy):
        """Remember the colours of strange things beside us. If we die, they are dangerous; if we are well for a while, they are not."""
        w, h = self.size; F, S, B = self.share(self.free), self.share(self.solid), self.share(self.body); odd = (F < .004) & (S < .004) & (B < .008); D, A = self.share(self.harm), self.share(self.safe)
        self.danger = (D > .012) & (D > 3 * F) & (D > 3 * S) & (D > 1.5 * B) & (D * self.harm.total > 1.5 * A * self.safe.total) & (self.share(self.view_colours) < .006) & (self.harm.total > 1.5)      # one death proves little
        if self.danger.any() and self.danger[self.code].mean() > .025: self.danger[:] = False      # half the scenery is not deadly
        self.known_colour = (self.share(self.view_colours) > .002) | (A > .02) & ~self.danger if self.view_colours.total > 3 else None
        if self.lost: return
        if any(f[8] and abs(f[0] + f[2] / 2 - self.ox - sx - w / 2) < 1.6 * w and abs(f[1] - self.oy - sy) < 1.6 * h for f in self.foes): self.touch = self.eye.t
        self.close = self.eye.t - self.touch < 2
        c = self.code[max(0, int(sy - .5 * h)):max(0, int(sy + 1.5 * h)), max(0, int(sx - .6 * w)):max(0, int(sx + 1.6 * w))].ravel(); c = c[odd[c]]
        if len(c) > .06 * w * h: self.near.append((self.eye.t, c))
        old = [n for n in self.near if n[0] < self.eye.t - 4]
        if old: self.safe.add(np.concatenate([n[1] for n in old])); self.near = self.near[len(old):]
    pace = 2.5; danger = known_colour = None; touch = -9.; close = False

    def stranger(self):
        """What we took for ourselves does not do what we press."""
        self.idle_push = 0.; self.misses = 0; self.fails += 1
        if self.copies and self.fails < 4: self.fresh(); return
        self.copies = (); self.fails = 0; self.broad = None; self.proved = False; self.size = self.phys = None; self.usual = 0.; self.body, self.solid, self.free = Colours(), Colours(), Colours(); self.lessons = []; self.peaks = []; self.jumps, self.log, self.doubt, self.far, self.flops, self.sizes = [], [], 0., 0., 0, []; self.fresh()
    usual = got = 0.; doubt = far = 0.; odd = flops = 0

    # ---- who are we ----
    PUSH = [(1, 0), (1, 0), (1, 1), (1, 1), (1, 0), (1, 0), (1, 0), (1, 1), (1, 1), (1, 0), (1, 0), (1, 0), (-1, 0), (-1, 0), (-1, 1), (-1, 1), (-1, 0), (0, 0)]      # the way the level goes on, so that no time is lost
    def find(self):
        e = self.eye; H, W = e.gray.shape; k = len(self.pushes)
        if not self.seen_me and e.t - self.born > 30: self.resign = True      # nothing here obeys us: perhaps another skill knows better
        if self.size and not self.proved and k == 0: self.misses += 1
        if self.size and not self.proved and self.misses > 3: self.stranger()
        if self.size:                                                       # we know what we look like
            q = self.spot(None); q = q if self.got > .6 * self.usual else None      # a title page has some of our colours too, but never so many in one place
            if q and k > 1: self.me = (*q, 0., 0., True); self.begin(); return self.play()
            if k < 8:                                                       # running blindly kills, but the jump key gets past most menus
                self.pushes.append((0, 0)); self.why = "looking for myself"; return self.prog().hold(self.jump if k in (3, 6) else (), 100).hold((), 100)
        push = self.pushes[k - 2] if k > 1 else (0, 0); turned = k > 2 and self.pushes[k - 3][0] != push[0]; now = []; b = self.followed()
        if b and self.adopt(b, self.steady > 1.2): self.why = "the view follows me"; return self.play()
        for b in self.things(.012 * W, .15 * W):
            cut = slice(int(b[1]), int(b[1] + b[3])), slice(int(b[0]), int(b[0] + b[2]))
            x, y = b[0] + b[2] / 2 + self.ox, b[1] + b[3] / 2 + self.oy; near = [t for t in self.tracks if abs(t[0] - x) < .16 * W and abs(t[1] - y) < .25 * H and .4 < (t[2] + 4) / (b[2] + 4) < 2.5 and .4 < (t[3] + 4) / (b[3] + 4) < 2.5]; t = min(near, key=lambda t: abs(t[0] - x) + abs(t[1] - y) - .06 * W * max(0., t[4]) + .04 * W * t[8], default=None); s, up = (0., 0.) if t is None else (t[4] * .9, t[5])
            if t is not None:
                dx, dy = x - t[0], y - t[1]; s = max(-1.5, s - max(0., abs(np.log((t[2] + 4) / (b[2] + 4))) - .25) * .5 - max(0., abs(np.log((t[3] + 4) / (b[3] + 4))) - .25) * .5); s += (1 if dx * push[0] > 1.5 else 0 if turned else -1 if dx * push[0] < -1.5 else -.3) if push[0] else (.2 if abs(dx) < 1.5 else -.1)      # who has just been told to turn slides on a little
                if (push[1] or k > 2 and self.pushes[k - 3][1]) and dy < -max(.02 * H, .3 * b[3]) and dy + (b[3] - t[3]) / 2 < -.4 * b[3] and abs(dx) < .12 * W: up = 1.; s += .5
            sx, sy = b[0] + b[2] / 2, b[1] + b[3] / 2; foot = t[9] if t is not None else None; low = y + b[3] / 2
            if t is not None and abs(low - t[1] - t[3] / 2) < 2: foot = (x, low)      # it stands on something here
            if .08 * H < sy < .97 * H: now.append((x, y, b[2], b[3], s, up, b, 0 if t is None else t[7] + 1, 0, foot))
        self.tracks = now + [(*t[:8], t[8] + 1, t[9]) for t in self.tracks if t[8] < 3 and not any(abs(t[0] - n[0]) + abs(t[1] - n[1]) < 25 for n in now)][:20]; good = sorted((t for t in now if t[4] > 1.4 and t[5] > 0 and t[7] > 2 and max(t[2], t[3]) > .028 * W), key=lambda t: -t[4] - .04 * min(40., t[2]))
        for t in good if k > 3 else ():
            if self.adopt(t[6]): self.floor_at(t[9]); self.why = "found myself"; return self.play()
            self.tracks = [(*q[:4], -2., 0., *q[6:]) if q[:4] == t[:4] else q for q in self.tracks]      # half the picture has these colours: a piece of scenery
        if k >= (1 if self.proved else 2) * len(self.PUSH):
            self.failed += 1
            if self.failed > 2 and not self.copies: self.failed = 1; self.blind = e.t + 30; self.one.off = True; return self.one.step()      # we never find ourselves here: running and jumping blindly gets further than looking on
            return self.walk()
        d, j = self.PUSH[k % len(self.PUSH)]; self.pushes.append((d, j)); self.why = f"which one am I? {len(now)} things move"
        return self.prog().hold([{1: self.R, -1: self.L}.get(d), self.jump if j else None], 200)
    def floor_at(self, foot):
        """Where we stood a moment ago is solid ground, and what looks like it is too."""
        if foot is None or self.solid.total > 3: return
        w, h = self.size; x, y = int(foot[0] - self.ox), int(foot[1] - self.oy); cut = lambda a, b: self.code[max(0, y + a):max(0, y + b), max(0, x - int(.3 * w)):max(0, x + int(.3 * w))].ravel()
        for _ in range(4): self.solid.add(cut(2, int(.5 * h)))
        self.skin.add(cut(0, max(2, int(.14 * h)))); self.deep.add(cut(int(.35 * h), int(.7 * h)))
    def spread(self):
        """How much of the picture has our colours, measured in bodies."""
        me, other = self.body.of(self.code), self.free.of(self.code) + self.body.total * self.share(self.view_colours)[self.code]; m = (me > other + 4e-3 * self.body.total).astype(np.uint8); return cv2.countNonZero(m) / (self.size[0] * self.size[1])
    def adopt(self, b, held=None):
        """Is this us? Not if half the picture has these colours: then it is a piece of scenery."""
        self.size = (max(6., b[2]), max(6., b[3])); self.learn_me(b, held)
        if 0 < self.spread() < 7: self.me = (b[0], b[1], 0., 0., False); self.begin(); return True
        self.size = None; self.body, self.free = Colours(), Colours(); return False
    def followed(self):
        """Most views follow us. Then the world slides, and we stay where we are on the screen."""
        g, prev = self.eye.gray, self.eye.prev; dx, dy = self.drift; H, W = g.shape
        if abs(dx) + abs(dy) < 8 or self.cut or prev is None or self.eye.change < .02: return None
        d = lambda x, y: cv2.absdiff(cv2.warpAffine(prev, np.float32([[1, 0, x], [0, 1, y]]), (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE), g); near = np.minimum.reduce([d(round(dx * f), round(dy * f)) for f in (1, .75, .67, .5, .33, .25)])      # a hill far away slides too, only less
        q = ((cv2.erode(near, np.ones((2, 2), np.uint8)) > 22) & (d(0, 0) < 14)).astype(np.float32); self.steady = q if self.steady is None or self.steady.shape != q.shape else .75 * self.steady + q; self.slides += 1
        if self.slides < 2 or q.mean() > .12: return None
        n, _, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx((self.steady > 1.2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))); best = None
        for (x, y, w, h, a), (cx, cy) in zip(st[1:], ce[1:]):
            if not (.012 * W < max(w, h) < .16 * W and min(w, h) > .008 * W and a > .3 * w * h and .12 * H < cy < .95 * H and .1 * W < cx < .9 * W): continue
            z = a * (1 - abs(cx / W - .5))
            if best is None or z > best[0]: best = (z, (float(x), float(y), float(w), float(h)))
        if best is None: return None
        x, y, w, h = best[1]; cx, cy = x + w / 2, y + h / 2                    # legs that run never look the same: what moves around it is the rest of us
        whole = [t for t in self.things(.012 * W, .16 * W) if t[0] - 3 < cx < t[0] + t[2] + 3 and t[1] - 3 < cy < t[1] + t[3] + 3]
        if whole: a = max(whole, key=lambda t: t[2] * t[3]); q = min(x, a[0]), min(y, a[1]); best = 0, (*q, max(x + w, a[0] + a[2]) - q[0], max(y + h, a[1] + a[3]) - q[1])
        return best[1] if max(best[1][2:]) > .028 * W else None
    steady = None; slides = apart = 0; rose = None
    def known_place(self):
        """Have we begun here before? Then the map, the walls and the deadly places of that time still hold."""
        g = self.eye.gray
        for old in self.places:
            if old["pic"].shape != g.shape or abs(old["size"] - self.size[1]) > .4 * self.size[1]: continue
            s = Shift(); s.see(old["pic"]); dx, dy, sure = s.see(g)
            if sure < .6 or abs(dx) > .3 * g.shape[1] or abs(dy) > .25 * g.shape[0]: continue
            H, W = g.shape; a = cv2.absdiff(g[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)].copy(), old["pic"][max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)].copy())
            if float((a > 25).mean()) > .08: continue
            self.ox, self.oy = old["ox"] - dx, old["oy"] - dy; self.place = old; self.atlas, self.bumps, self.graves, self.high, self.hunts = old["atlas"], old["bumps"], old["graves"], self.me[0] + self.ox, old["hunts"] // 2; self.fresh_high = self.eye.t; return
        self.place = dict(pic=g.copy(), ox=self.ox, oy=self.oy, size=self.size[1], atlas=None, bumps=[], graves=[], high=0., hunts=0); self.places = ([self.place] + self.places)[:6]
    def store(self):
        if self.place is not None: self.place.update(atlas=self.atlas, bumps=self.bumps, graves=self.graves, high=self.high, hunts=self.hunts)
    places = []; place = None; graves = ()
    def begin(self):
        self.seen_me = True; self.mode = "play"; self.lost = 0; self.sent = [(0, False)] * 4; self.path = []; w = self.size[0]; self.known_place()
        self.phys = self.phys or dict(speed=9. * w, run=30. * w, stop=40. * w, air=25. * w, drift=25. * w, jump=20. * self.size[1], g=50. * self.size[1])
    def learn_me(self, b, held=None):
        x, y, w, h = (int(v) for v in b); H, W = self.moving.shape; x0, y0 = max(0, x), max(0, y); c = self.code[y0:y + h, x0:x + w]; m = (self.moving if held is None else held)[y0:y + h, x0:x + w] > 0; self.body.add(c[m])
        X0, Y0, X1 = max(0, x - w), max(0, y - h // 2), min(W, x + 2 * w); a = self.code[Y0:y + h - 2, X0:X1]; ring = np.ones(a.shape, bool); ring[max(0, y - 2 - Y0):, max(0, x - 2 - X0):x + w + 2 - X0] = False; self.free.add(a[ring])

    seen_map = None
    def spot(self, guess, near=.12, stir=True):
        """Our top left corner: the window with most of our colours and most movement, near where we should be."""
        w, h = (int(v) for v in self.size); key = self.eye.t, stir, w, h, self.body.total, self.free.total, self.solid.total
        if self.seen_map is None or self.seen_map[0] != key:
            c = self.code; me = self.body.of(c); other = self.solid.of(c) + self.free.of(c); mine = me / (me + .5 * other + 2e-3 * max(1e-3, self.body.total)); q = mine + .35 * (self.moving > 0) if stir else mine; self.seen_map = key, q, box(q, w, h)
        _, q, s = self.seen_map; s = s.copy(); H, W = s.shape; X, Y = np.arange(W) - w / 2, (np.arange(H) - h / 2)[:, None]; low = .3
        if guess is not None: s = s - near * np.maximum(0, np.abs(X - guess[0]) / w - .15) - near * np.maximum(0, np.abs(Y - guess[1]) / h - .15); low = .16
        else:
            s[:int(.1 * H)] = 0
            if self.other and self.eye.t - self.other[2] < 3: x, y = self.other[0] - self.ox, self.other[1] - self.oy; s[max(0, int(y - h)):max(0, int(y + 2 * h)), max(0, int(x - w)):max(0, int(x + 2 * w))] = 0      # that one did not obey
        j, i = np.unravel_index(s.argmax(), s.shape); self.got = float(self.seen_map[2][j, i]) if stir else 0.
        if s[j, i] < low: return None
        # settle the edges: rows and columns that really hold us
        x0, y0 = max(0, i - w // 2 - w // 4), max(0, j - h // 2 - h // 4); p = q[y0:y0 + h + h // 2, x0:x0 + w + w // 2] > .5; ys = np.nonzero(p[:, w // 4:w + w // 4].sum(1) >= max(2, .15 * w))[0]; xs = np.nonzero(p.sum(0) >= max(2, .15 * h))[0]
        if len(ys) < .4 * h or len(xs) < .4 * w: return float(i - w / 2), float(j - h / 2)
        self.seen = (float(xs[-1] - xs[0] + 1), float(ys[-1] - ys[0] + 1)); return float(x0 + (xs[0] + xs[-1] + 1 - w) / 2), float(y0 + ys[-1] + 1 - h)

    # ---- playing ----
    def play(self):
        e = self.eye; H, W = e.gray.shape; w, h = self.size
        if self.path:                                                       # where the model expects us
            w, h = self.size; best = None
            for e_ in self.maybe or [self.expect]:                              # the jump key may work in several ways, and some ledges let us through: which story fits the picture?
                q = self.spot((e_[0] - self.ox, e_[1] - self.oy)); z = (self.got - .12 * (max(0., abs(q[0] - e_[0] + self.ox) / w - .15) + max(0., abs(q[1] - e_[1] + self.oy) / h - .15)) + .04 * (best is None) if q else -1.)
                if best is None or z > best[0]: best = z, e_, q, self.got if q else 0.
            _, self.expect, q, good = best; x, y, vx, vy, gr = self.expect; self.said = x
            if good < .55 * self.usual:                                     # poor: are we somewhere else?
                far = self.spot(None); far = far if far and (self.lost > 3 or abs(far[0] - x + self.ox) + abs(far[1] - y + self.oy) < 5 * w) else None      # nobody jumps across the screen: that is someone who looks like us
                q = far if far and self.got > max(.7 * self.usual, 1.4 * good) else q if good > .35 * self.usual else None; good = self.got if far and q is far else good
            q = self.regain(q); w, h = self.size; x, y, vx, vy, gr = self.expect
            if q: self.usual = .95 * self.usual + .05 * good if self.usual else good
            if q is None:
                self.lost += 1; self.me = (x, y, vx, vy, gr); far = self.spot(None) if self.lost > 3 else None
                if far: self.doubt += 1.5; self.me = (far[0] + self.ox, far[1] + self.oy, 0., 0., False); self.lost = 0; self.life += 1; self.leap = self.plan = None
                if self.lost > 6: self.died("gone"); self.fresh(); return self.find()
            else:
                self.lost = 0; X, Y = q[0] + self.ox, q[1] + self.oy; lx, ly = self.path[-1][:2]; T = e.dt; mx, my = (X - lx) / T, (Y - ly) / T
                if self.guesses is not None and np.ptp(self.guesses) > .6 * h: self.hold = .85 * self.hold - np.minimum(np.abs(self.guesses - Y) / h, 2.)
                self.measure(X, Y, mx, my); self.err = ((X - x) / w, (Y - y) / h); self.me = (X, Y, .7 * (vx + 1.0 * (X - x) / T) + .3 * mx if abs(X - x) > 1 else vx, self.upward(Y, y, ly, vy, T), self.me_stands); self.log = (self.log + [(X, self.me[2], self.sent, self.me_stands, self.life, self.blocked > 0 or abs(X - lx) < .05 * w and abs(x - lx) > .3 * w)])[-50:]
        else: self.me = (self.me[0] + self.ox, self.me[1] + self.oy, 0., 0., True)
        self.far = max(self.far, abs(self.me[0] - self.path[0][0])) if self.path else self.far
        self.trial += 1; self.gone = max(self.gone, abs(self.me[0] - self.path[0][0])) if self.path else self.gone; sure = self.in_game = self.gone > 4 * self.size[0] and self.hops > 1      # it runs and jumps when we say so: no doubt then
        if self.leap and self.leap[1] - self.me[1] > .6 * self.size[1] and not self.lost and self.leap[0] != self.rose: self.rose = self.leap[0]; self.obeyed += 1; self.hops += 1; self.rested = self.k      # it jumps when we say so
        if not sure and (self.obeyed < 2 and (self.trial > 9 and self.pushed > 3 or self.trial > 16) or self.trial < 60 and self.pushed > 5 and self.obeyed < .35 * self.pushed):      # a menu or a map: something there only looks like us
            self.fails += 1
            if self.copies and self.fails < 6: self.fresh(); return self.walk(14)
            self.stranger(); return self.find()
        if len(self.path) > 2 and not self.lost:                            # do we go where we push?
            d = self.sent[0][0]; go = (self.me[0] - self.path[-1][0]) * d; steady = d and all(k[0] == d for k in self.sent) and self.path[-1][2][0] == d
            if steady and not self.proved: self.idle_push = self.idle_push + (1 if go < .12 * w else -1.5)
            if not self.proved and self.idle_push > 7: self.stranger(); return self.find()      # it hardly ever goes where we push
            self.pushed += bool(steady); self.obeyed += bool(steady) and go > .15 * w
            if len(self.lately) == 8 and sum(self.lately) < 2 and self.k - self.rested > 40 and not self.search: self.lately = []; self.fresh(); return self.walk(14)
            if steady: self.lately = (self.lately + [go > .15 * w])[-8:]
            if self.k - self.kept > 9 and self.obeyed > 5 and sum(self.lately) > 5: self.keep()
            if steady: self.wrong = self.wrong + 1 if go < -.08 * w else 0. if go > .3 * w else self.wrong
            if self.wrong >= 3:
                self.wrong = 0.; self.other = (self.me[0], self.me[1], e.t); far = self.spot(None)
                if far: self.me = (far[0] + self.ox, far[1] + self.oy, 0., 0., False); self.path = []; self.life += 1; self.leap = self.plan = None; self.near = []
        if self.doubt > (30 if sure else 12 if self.proved else 7):                                                  # it does not do what we press: a map between levels, or never us
            self.doubt = 0.; self.flops = 0; self.odd += 1
            if self.proved and self.odd % 8 or self.far > 25 * w and self.odd % 4: self.fresh(); return self.walk()
            self.why = "that was not me"; self.stranger(); return self.find()
        if self.far > 25 * w and len(self.path) > 50: self.odd = 0
        self.proved |= self.far > 8 * w and len(self.path) > 25 and self.obeyed > 7
        still = len(self.path) > 1 and abs(self.path[-1][1] - self.me[1]) < .08 * h; self.floating = self.floating + 1 if still and not self.mask_under() else 0
        if self.floating > (20 if sure else 6) and self.proved: self.fresh(); return self.walk()
        x, y, vx, vy, gr = self.me; sx, sy = x - self.ox, y - self.oy; b = self.followed(); w, h = self.size
        if b:                                                               # the view follows something: is it what we take for ourselves?
            off = abs(b[0] + b[2] / 2 - sx - w / 2) > .5 * (w + b[2]) or abs(b[1] + b[3] / 2 - sy - h / 2) > .5 * (h + b[3]); self.apart = self.apart + 1 if off else 0
            if self.apart > 1:
                self.apart = 0; old = self.body, self.size; self.body = Colours(); held = self.steady > 1.2; phys = self.phys
                if self.adopt(b, held): self.usual = 0.; self.me = (b[0] + self.ox, b[1] + self.oy, 0., 0., False); self.life += 1; self.leap = self.plan = None; self.near = []; self.obeyed = max(self.obeyed, 2); x, y, vx, vy, gr = self.me; sx, sy = b[0], b[1]
                else: self.body, self.size = old
                self.phys = phys
        elif self.k % 5 == 0 and self.spread() > 12: self.body = Colours(); self.why = "half the picture looks like me"; self.stranger(); return self.find()
        self.learn(sx, sy, vy); self.feel(sx, sy); self.ground(sx, sy); self.creatures(sx, sy); self.chart(x, y)
        if self.path: self.path.append((x, y, self.sent[0]))
        else: self.path = [(x, y, (0, False))]
        self.path = self.path[-60:]; self.bump(); return self.decide()
    def frame(self):
        """The part of the picture that slides. Around it may be a page."""
        if max(map(abs, self.drift)) > 2 and not self.cut:
            m = self.eye.diff > 18
            if self.stirred is None or self.stirred.shape != m.shape: self.stirred = m.copy(); self.view = None
            self.stirred |= m; r, c = np.nonzero(self.stirred.mean(1) > .04)[0], np.nonzero(self.stirred.mean(0) > .04)[0]
            if len(r) and len(c): self.view = int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1
        H, W = self.eye.gray.shape; v = self.view; return v if v and v[2] - v[0] > .4 * W and v[3] - v[1] > .4 * H else (0, 0, W, H)
    def chart(self, x, y):
        """Going to the right is a good start. When it no longer helps, look for places where we have not been."""
        if self.atlas is None: self.atlas = Atlas(self.size)
        t = self.eye.t; w = self.size[0]; a = self.atlas; a.centre(x, y); r, c = (int(v) for v in a.cell(x, y))
        if a.seen[r, c] == 0: self.news = t
        a.been(x, y)
        if self.search and t - max(self.news, self.began) > 7: self.search = False; self.fresh_high = t      # we find nothing new: back to where the level goes on
        if x > self.high + (6 if self.search else 1) * w: self.high = x; self.fresh_high = t; self.search = False
        if not self.search and t - self.fresh_high > max(1.5, 5. - 1.2 * self.hunts): self.search = True; self.began = t; self.hunts += 1; a.V[:] = 1e4; a.work = None
        if self.k % 2 == 0 or self.search: a.draw(self.mask if not self.thin else self.G.solid[:, self.pad:-self.pad], self.tops, self.ox, self.oy, self.frame())
        if self.search: a.think(x, y, self.phys["jump"] ** 2 / 2 / self.phys["g"])
    hunts = 0; tops = None; news = began = -99.
    mask = None
    def mask_under(self):
        if self.mask is None or self.mask.shape != self.eye.gray.shape: return True
        x, y = int(self.me[0] - self.ox), int(self.me[1] - self.oy); w, h = (int(v) for v in self.size); return bool(self.mask[max(0, y + h // 2):max(1, y + h + h // 2), max(0, x):max(1, x + w)].any())
    def bump(self):
        """The model said we would go on, and we did not: something stands there, whatever its colour."""
        if len(self.path) < 3 or self.lost: return
        (x0, y0, _), (x1, y1, d) = self.path[-2:]; w, h = self.size; way = d[0]
        self.blocked = self.blocked + 1 if way and self.sent[-1][0] == way and abs(x1 - x0) < .06 * w and abs(self.said - x0) > .25 * w else 0
        if self.blocked >= 1:
            x = x1 + w if way > 0 else x1 - .5 * w; X, Y = int(x - self.ox), int(y1 - self.oy); up = 0.
            if self.thin:                                                   # a wall of the colour that we can often walk through: it goes up to where that colour ends
                H, W = self.mask.shape; col = self.mask[:max(0, min(H, int(Y + .4 * h))), int(np.clip(X + .25 * w, 0, W - 1))][::-1]; gap = np.nonzero(col == 0)[0]; up = max(0., (float(gap[0]) if len(gap) else 0.) - .3 * h)
            f = self.frame(); edge = f[0] if way < 0 else f[2]
            if self.atlas is not None and abs(self.me[0] - self.ox - edge + (w if way > 0 else 0)) < .4 * w:      # the end of the picture stops us: the view does not go that way
                c = int(self.atlas.cell(self.me[0], y1)[1]); a = self.atlas; cut = slice(c + a.b[1], None) if way > 0 else slice(0, max(0, c))
                if (a.wall[:, cut] < 1).any(): a.wall[:, cut] = 1; a.work = None
            self.bumps = (self.bumps + [(x + .05 * w * way, y1 + .1 * h - up, .5 * w, .75 * h + up)])[-60:]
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
            b = best[1]; self.idle = 0; self.size = self.fit(max(.75 * w, b[2]), max(.75 * h, b[3])); self.sizes = []; self.life += 1; self.leap = self.plan = None; self.expect = (b[0] + self.ox, b[1] + self.oy, 0., 0., False); return b[0], b[1]
        if len(self.sizes) > 8:
            low, high = (float(np.percentile([v[1] for v in self.sizes], q)) for q in (25, 75)); W, H = (float(np.median([v[i] for v in self.sizes])) for i in (0, 1))
            if low > 1.3 * h or high < .72 * h:                             # most looks agree: dust and coins beside us are soon gone
                W = float(np.clip(W, .8 * w, 1.25 * w)); self.size = self.fit(W, H); self.sizes = []; d = h - H      # taller or smaller, but hardly wider
                if q: q = q[0], q[1] + d; x, y, *v = self.expect; self.expect = (x, y + d, *v); self.path = [(a, b + d, k) for a, b, k in self.path]
        return q
    idle = 0; paces = []; sizes = []; wrong = idle_push = 0.; other = None; misses = 0
    def fit(self, w, h):
        """Once we have run and jumped at some size, we may grow or shrink, but not become a stranger: often only a part of us is seen to move."""
        if self.broad: w, h = float(np.clip(w, .75 * self.broad[0], 1.6 * self.broad[0])), float(np.clip(h, .5 * self.broad[1], 2.4 * self.broad[1]))
        return max(6., w), max(6., h)
    broad = None
    def upward(self, Y, y, ly, vy, T):
        """Our vertical speed now, from two places and the curve of our jumps."""
        g, j, h = self.phys["g"], self.phys["jump"], self.size[1]
        if self.me_stands and Y < ly - .25 * h: t = min(T, (j - max(0., j * j - 2 * g * (ly - Y)) ** .5) / g); return g * t - j      # we left the ground a moment ago
        if self.me_stands: return vy if abs(Y - y) < .2 * h else (Y - ly) / T
        seen = (Y - ly) / T + .5 * g * T; return .5 * (vy + seen) if abs(Y - y) < .3 * h else seen
    def measure(self, X, Y, mx, my):
        """How we run, and the curve of our jump, from what we saw."""
        P = self.phys; w, h = self.size; self.doubt = max(0., self.doubt + (1. if abs(X - self.expect[0]) > .7 * w and self.life == self.log[-1][4] else -.4)) if self.log else 0.; self.paces = (self.paces + [abs(mx)])[-80:] if self.log and self.life == self.log[-1][4] else self.paces
        if len(self.paces) > 2: P["speed"] = max(P["speed"], min(.95 * sorted(self.paces[-3:])[1], 1.5 * P["speed"]))      # seen twice, not once: one wrong look is no speed
        if len(self.paces) > 40: P["speed"] = min(P["speed"], max(4. * w, 1.05 * sorted(self.paces)[-4]))      # one wrong look must not make us believe that we can fly
        way = self.sent[0][0]; full = way and all(k[0] == way for k in self.sent) and self.lately_way == way and mx * way > 2 * w; self.steps = (self.steps + [abs(mx)])[-3:] if full else []; self.lately_way = self.sent[-1][0]
        if len(self.steps) == 3 and max(self.steps) < 1.08 * min(self.steps): P["speed"] = 1.02 * sum(self.steps) / 3      # three steps as fast as each other: that is as fast as we go
        if self.leap:
            self.air.append((self.eye.t - self.leap[0], self.leap[1] - Y)); t = np.array(self.air); up = t[:, 1].max()
            if (self.me_stands or len(t) > 5) and t[-1, 0] > .35: self.flops = 0 if up > .5 * h else self.flops + 1 if up < .3 * h else self.flops; self.doubt += 8. * (self.flops >= (4 if self.jumps else 2)) * (not self.proved)      # under a low ceiling every jump is a flop
            if self.me_stands and t[-1, 0] > .2 or up > .5 * h and t[-1, 1] < -.5 * h or len(t) > 12:
                self.landed(self.me_stands)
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
    def landed(self, ground):
        """The jump is over: what did it look like?"""
        P, h = self.phys, self.size[1]; t = np.array(self.air).reshape(-1, 2); t = np.c_[t, np.ones(len(t))]; self.leap = None; self.air = []
        if ground and len(t): t[-1, 2] = 0                                   # the last one is the ground, wherever that was: we have come down to it by then, perhaps a while ago
        t = t[((t[:, 1] > -h) | (t[:, 2] == 0)) & (t[:, 0] > .02)]
        if (t[:, 2] > 0).sum() >= 1 and len(t) >= 2 and t[t[:, 2] > 0, 1].max() > .5 * h: self.jumps = (self.jumps + [t])[-8:]; self.peaks = (self.peaks + [t[t[:, 2] > 0, 1].max()])[-20:]; P["jump"], P["g"] = self.curve(P["jump"], P["g"])
    steps = (); lately_way = 0; peaks = []
    def curve(self, j, g):
        """The one curve that fits the last jumps best, when each may have begun a moment earlier or later than we think."""
        h = self.size[1]; off = np.arange(-.08, .081, .01); best = None; tops = sorted(t[t[:, 2] > 0, 1].max() for t in self.jumps); tall = tops[int(.75 * (len(tops) - 1) + .5)]; reach = min(sorted(self.peaks)[int(.7 * (len(self.peaks) - 1))] if len(self.peaks) > 1 else 0., 1.2 * tall)      # a ceiling makes some jumps low: a creature we bounce off makes some high: we go as high as in most of them
        for a in (.12, .18, .25, .35, .5):                                  # the time to the top, to begin with
            top = tops[-1]; g0 = 2 * top / a ** 2; q = np.array([g0 * a, g0])
            for _ in range(5):
                X, Y, C, late = [], [], .02 * h * len(self.jumps), []
                for t in self.jumps:
                    T = t[:, 0][None] + off[:, None]; r = q[0] * T - .5 * q[1] * T * T - t[:, 1]; r = np.where(t[:, 2] > 0, r, np.maximum(0, r) * (T > q[0] / q[1]) + h * (T < q[0] / q[1])); c = np.minimum(np.abs(r), h).sum(1) + 1. * h * np.abs(off); i = int(c.argmin()); C += c[i]; late.append(-off[i]); f = (t[:, 2] > 0) | (r[i] > 0); X += list(T[i][f]); Y += list(t[f, 1])
                C += 4 * max(0., q[0] ** 2 / 2 / max(q[1], 1.) - 1.3 * tall - .3 * h) + 10 * max(0., reach - q[0] ** 2 / 2 / max(q[1], 1.)) + 20 * h * max(0., .4 - 2 * q[0] / max(q[1], 1.))      # not much higher than we have ever been seen
                if best is None or C < best[0]: best = (C, *q, float(np.median(late)))
                X, Y = np.array(X), np.array(Y); (u, v), *_ = np.linalg.lstsq(np.stack([X, -.5 * X * X], 1), Y, rcond=None)
                if v < 5 * h or u < 2 * h: break
                q = np.array([u, v])
        self.late = .5 * self.late + .5 * float(np.clip(best[3], 0, .08)); return float(best[1]), float(best[2])      # and how long after the picture our keys really work
    log = []; late = 0.
    leap = None; me_stands = was = False

    def learn(self, sx, sy, vy):
        """What we stand on is solid, what surrounds us in the air and what we move through is not."""
        H, W = self.code.shape; w, h = self.size; x0, x1, y0, y1 = int(sx), int(sx + w), int(sy), int(sy + h); cut = lambda a, b, c, d: self.code[max(0, a):max(0, b), max(0, c):max(0, d)].ravel()
        last = self.path[-1][1] if self.path else None; still = last is not None and abs(last + 0. - (sy + self.oy)) < .04 * h + 1; self.rest = self.rest + 1 if still else 0; self.me_stands = self.rest >= 1 and self.lost == 0
        if self.lost or self.eye.change < .0004: return                        # a frozen picture, as after a fall, is no proof that we stand on something
        if self.rest >= 1: self.skin.add(cut(y1, y1 + max(2, int(.14 * h)), x0 + int(.2 * w), x1 - int(.2 * w))); self.deep.add(cut(y1 + int(.35 * h), y1 + int(.7 * h), x0, x1))
        if self.rest >= 1:
            m = (x0 + x1) // 2; sides = [cut(y1 + 2, y1 + int(.5 * h), x0 + int(.2 * w), m), cut(y1 + 2, y1 + int(.5 * h), m, x1 - int(.2 * w))]
            if self.solid.total > 3 and min(len(q) for q in sides) and len(np.intersect1d(*sides)) < .3 * min(len(np.unique(q)) for q in sides): sides = [max(sides, key=lambda q: float(self.share(self.solid)[q].mean()))]      # at the edge of a gap only one foot stands on something
            self.solid.add(np.concatenate(sides))
        sunk = self.path and self.stood is not None and vy > 0 and sy + self.oy > self.stood + .4 * h and self.got > .7 * self.usual      # we fall through this: whatever we thought, it is air
        if self.rest >= 1: self.stood = sy + self.oy
        if sunk:
            c = cut(y0 - int(.5 * h), y0 - 2, x0, x1); c = c[self.firm(c)]
            if len(c) > .1 * w * h: self.lessons = (self.lessons + [c])[-12:]; self.unlearn(c)
        around = np.concatenate([cut(y0 - int(.5 * h), y0 - 2, x0, x1), cut(y0, y0 + int(.6 * h), x0 - int(.5 * w), x0 - 2)]); both = np.concatenate([cut(y0, y0 + int(.6 * h), x0 - int(.5 * w), x0 - 2), cut(y0, y0 + int(.6 * h), x1 + 2, x1 + int(.5 * w))])
        if len(both) and self.solid.total > 3:
            deep = float(self.firm(both).mean()); go = len(self.path) > 3 and abs(self.path[-3][0] - sx - self.ox) > .6 * w; self.inside = max(0., self.inside + (1. if deep > .85 and go else -.1 if deep < .3 else 0.)); self.thin |= self.inside > 3; self.thru.add(both, float(deep > .85 and go)) if deep > .85 and go else None      # we walk in front of what we also stand on: only its top holds us
        if self.thin: around = around[~self.firm(around)]
        self.free.add(around, .6)
        if self.thin: still = True
        if not still and self.k % 2 == 0: self.free.add(cut(y0, y1, x1 + 2, x1 + int(.3 * w)), .3)
        if self.moving.any():
            c = self.code[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]; m = self.moving[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] > 0
            if m.sum() > .1 * w * h: self.body.add(c[m], .5)
    rest = 0; bad = 0; pics = []; stood = None; lessons = []
    def unlearn(self, c):
        q = np.unique(c); self.solid.n.reshape(-1)[q] *= .3; self.solid.soft = self.solid.blur(); self.free.add(c, 1.5)

    def firm(self, c): s = self.solid.of(c) / max(1e-6, self.solid.total); return (s > .02) & (s > self.free.of(c) / max(1e-6, self.free.total))
    def ground(self, sx, sy):
        """The chance that each pixel is solid, smoothed, and the ground as the model wants it. The part past the edge of the view is a guess: more of the same."""
        c = self.code; H, W = c.shape; w, h = self.size; s, f = self.solid.of(c), self.free.of(c); s = s / max(1e-6, self.solid.total); f = f / max(1e-6, self.free.total); p = (s + 5e-4) / (s + f + 1e-3)
        x0, y0 = int(sx - .15 * w), int(sy - .1 * h); a = self.moving > 0; p = np.where(a, .2, p).astype(np.float32); p[max(0, y0):max(0, int(sy + h - 1)), max(0, x0):max(0, int(sx + 1.15 * w))] = 0
        k = max(3, int(min(w, h) * .3)) | 1; m = (cv2.blur(p, (k, 3)) > .55).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(3, int(.25 * h)), max(3, int(.4 * w))), np.uint8))
        for f in self.foes:
            if f[8]: m[max(0, int(f[1] - self.oy)):max(0, int(f[1] - self.oy + f[3] - 1)), max(0, int(f[0] - self.ox)):max(0, int(f[0] - self.ox + f[2]))] = 0
        for x, y, a, b in self.bumps: m[max(0, int(y - self.oy)):max(0, int(y - self.oy + b)), max(0, int(x - self.ox)):max(0, int(x - self.ox + a))] = 1
        x1 = self.frame()[2]; m[:, x1 - 2:] = m[:, x1 - 4:x1 - 3]; self.mask = m; self.tops = None; self.pad = pad = int(4 * w); wide = lambda m: np.hstack([np.repeat(m[:, 2:3], pad, 1), m, np.repeat(m[:, -3:-2], pad, 1)]) > 0; tops = None
        if self.thin:
            a, b = self.skin.of(c) / max(1e-6, self.skin.total), self.deep.of(c) / max(1e-6, self.deep.total); line = cv2.blur(((a > .02) & (a > 2 * b)).astype(np.float32), (k, 3)) > .5; line = line | (m > 0) & (np.roll(m, 1, 0) == 0); line[:3] = False
            tops = line.copy(); tops[1:] &= ~line[:-1]; self.tops = tops; tops = wide(tops)
            t = self.share(self.thru); walk = cv2.blur(((t > .004) & (t > .15 * self.share(self.solid)))[c].astype(np.float32), (k, k)) > .4; m = m & ~walk; m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((max(3, int(.6 * h)), max(3, int(.5 * w))), np.uint8))      # what we never walked in front of blocks us as usual
            for x, y, a, b in self.bumps: m[max(0, int(y - self.oy)):max(0, int(y - self.oy + b)), max(0, int(x - self.ox)):max(0, int(x - self.ox + a))] = 1
        self.surface = self.tops if self.tops is not None else np.diff(m, axis=0, prepend=m[:1]) == 1
        self.G = Land(wide(m), max(4, int(.8 * w)), max(4, int(.9 * h)), .3 * h, tops); self.G.dn = np.minimum(self.G.dn, self.G.H - 2)

    def creatures(self, sx, sy):
        """Things that move, apart from us. Speeds are measured in the world."""
        w, h = self.size; now = []; T = self.eye.dt
        bad = []; H, W = self.code.shape
        if self.harm.total > 0 and self.danger.any():
            q = self.danger[self.code].astype(np.uint8) * 255; bad = self.things(.4 * min(w, h), 6 * max(w, h), cv2.morphologyEx(q, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)))
            bad = [b for b in bad if (q[int(b[1]):int(b[1] + b[3]), int(b[0]):int(b[0] + b[2])] > 0).sum() > .06 * w * h and min(b[2], b[3]) > .25 * min(w, h)]
        for b in bad:
            x, y = b[0] + self.ox, b[1] + self.oy; f = min((f for f in self.foes if abs(f[0] + f[4] * T - x) < 1.2 * w and abs(f[1] - y) < 1.2 * h), key=lambda f: abs(f[0] + f[4] * T - x) + abs(f[1] - y), default=None); v = float(np.clip((x - f[0]) / T, -8 * w, 8 * w)) if f else 0.; now.append((x, y, b[2], b[3], .5 * f[4] + .5 * v if f and f[6] else v, 0, 1 if f is None else f[6] + 1, 0, True, 0., 0., (x, y) if f is None else f[11]))
        wild = cv2.countNonZero(self.lively) > .1 * self.lively.size          # the scroll was misjudged, or something else shook the whole picture
        right = self.frame()[2]
        for b in self.things(.35 * min(w, h), 3 * max(w, h), self.lively):
            cx, by = b[0] + b[2] / 2, b[1] + b[3]; bw, bh = max(b[2], .8 * w), max(b[3], .8 * h)      # often only a part of it changes
            if any(q[0] - self.ox < cx < q[0] - self.ox + q[2] and b[1] < q[1] - self.oy + q[3] and by > q[1] - self.oy for q in now[:len(bad)]): continue
            if abs(cx - sx - w / 2) < .6 * w and abs(b[1] + b[3] / 2 - sy - h / 2) < .7 * h or min(b[2], b[3]) < .25 * min(w, h): continue
            x, y = cx - bw / 2 + self.ox, by - bh + self.oy
            if by - b[1] > .3 * h and b[0] + b[2] > right - 3: x = b[0] + self.ox      # just coming in: we see only its front
            near = [f for f in self.foes if abs(f[0] + f[4] * T - x) < 1.2 * w and abs(f[1] - y) < 1.2 * h]; f = min(near, key=lambda f: abs(f[0] + f[4] * T - x) + abs(f[1] - y), default=None)
            if f is None and wild: continue
            if f is None and self.known_colour is not None:                               # an edge of the ground in front of far hills changes too, but it has the colours of ground and hills
                cut = slice(int(b[1]), int(by)), slice(int(b[0]), int(b[0] + b[2])); on = self.lively[cut] > 0
                if float(self.known_colour[self.code[cut][on]].mean()) > .85: continue
            look = self.look_of(b)
            if self.touches.get(look, 0) > 2: continue                         # leaves, sparks, coins: such things touched us often, and nothing happened
            if abs(cx - sx - w / 2) < .5 * (w + b[2]) and abs(b[1] + b[3] / 2 - sy - h / 2) < .5 * (h + b[3]) and not self.lost: self.met.append((self.eye.t, look))
            v = float(np.clip((x - f[0]) / T, -15 * w, 15 * w)) if f else self.pace * w * (1 if x < self.me[0] else -1)      # a stranger is coming for us
            if f and f[7] > 1: self.pace = .9 * self.pace + .1 * min(8., abs(v) / w)
            v = .5 * f[4] + .5 * v if f and f[6] > 1 else v; now.append((x, y, bw, bh, v, 0, 0 if f is None else f[6] + 1, *self.goes(f, x, y), (x, y) if f is None else f[11]))
        kept = [(f[0] + f[4] * T, f[1], f[2], f[3], f[4], f[5] + 1, *f[6:]) for f in self.foes if f[5] < (5 if f[7] > 0 else 2 if f[6] else 1) and not any(abs(f[0] + f[4] * T - n[0]) < 1.2 * w and abs(f[1] - n[1]) < 1.2 * h for n in now)]
        for f in self.foes:                                                  # gone without having gone anywhere: a coin that turns, a brick that shines, the edge of a hill
            if f[5] == 0 and f[6] and not any(abs(f[0] + f[4] * T - n[0]) < 1.2 * w and abs(f[1] - n[1]) < 1.2 * h for n in now) and abs(f[0] - f[11][0]) < 1.5 * w and len(self.blinks) < 400 and abs(f[0] - self.me[0]) > 1.5 * w: self.blinks[self.place_of(*f[:2])] = self.blinks.get(self.place_of(*f[:2]), 0) + 1
        self.foes = sorted(now + kept, key=lambda f: not f[8])[:24]
        for m in [m for m in self.met if m[0] < self.eye.t - 2.5]: self.met.remove(m); self.touches[m[1]] = self.touches.get(m[1], 0) + 1
    def look_of(self, b):
        """Its commonest colour, roughly, and its size compared with ours."""
        cut = slice(int(b[1]), int(b[1] + b[3])), slice(int(b[0]), int(b[0] + b[2])); c = self.code[cut][self.lively[cut] > 0]; return (int(np.bincount(c).argmax()) if len(c) else -1), round(2 * np.log2(max(1., b[2] * b[3]) / (self.size[0] * self.size[1])))
    def place_of(self, x, y): return round(x / self.size[0]), round(y / self.size[1])
    def blinking(self, x, y): a, b = self.place_of(x, y); return any((a + i, b + j) in self.blinks for i in (-1, 0, 1) for j in (-1, 0, 1))

    def goes(self, f, x, y):
        """A creature goes on the way it went, step by step. What only blinks, or the edge of a wall, is cleared after two looks."""
        w, h = self.size
        if f is None: return 0, abs(x - self.me[0]) < 9 * w and not self.blinking(x, y), 0., 0.      # near us we do not wait for a second look
        dx, dy = x - f[0], y - f[1]; on = lambda d, old, s: .07 * s < abs(d) < 1.1 * s and (d * old > 0 or old == 0); n = min(4, f[7] + 1) if on(dx, f[9], w) or on(dy, f[10], h) else max(0, f[7] - 1); 
        if n == 0 and f[7] == 0 and len(self.blinks) < 400 and f[6] >= 1: self.blinks[self.place_of(x, y)] = 1      # it only blinks: a box, or a corner of the scenery
        return n, n > 0 and (abs(x - f[11][0]) + abs(y - f[11][1]) > .9 * w or not self.blinking(x, y)), dx, dy

    # ---- the next move ----
    def spots(self, x, y): return int(x // (2 * self.size[0])), int(y // (2 * self.size[1]))
    def decide(self):
        P = self.phys; x, y, vx, vy, gr = self.me; G, pad = self.G, self.pad; foes = [f for f in self.foes if f[8]] + self.deadly(); w, h = self.size; ix, iy = .1 * w, .1 * h; par = [P[q] for q in ("speed", "run", "stop", "air", "drift", "g", "jump")] + [0.]
        if self.eye.t - self.fresh_high > 2.5 and self.k // 8 % 2: par[6] *= 1.18      # we get no further: perhaps we can jump higher than we have seen so far
        X, Y = x - self.ox + pad + ix, y - self.oy + iy; col = int(np.clip(round(X), 0, G.W - 1)); near = [r for r in range(max(0, int(Y - .35 * h)), min(G.H - 1, int(Y + .35 * h))) if G.stand[r, col]]; row = min(near, key=lambda r: abs(r - Y), default=None)
        if row is not None and (self.me_stands or vy >= 0 and self.leap is None and abs(row - Y) < .2 * h): Y, vy, gr = float(row), 0., True
        else: gr = self.me_stands and row is not None
        s = [np.array([v] * 3) for v in (X, Y, vx, vy, gr)]                   # three kinds of jump keys, played side by side: see HOLD
        slow = int(round(self.late / DT)); arm, last = self.arm, self.before[1]      # the picture is a little older than the game
        for i in range(REPLY + slow):
            q = (i - slow) // SLOT; d, j = self.sent[q] if q >= 0 else self.before; edge = j and not last; arm = j and (arm or edge); last = j; on = s[4]; s = G.tick(par, *s, np.array([d] * 3), np.array([edge, arm, j])); arm = arm and not on[1]
            if i == REPLY - 1: there = [v.copy() for v in s]; self.arm = arm
        way = int(np.argmax(self.hold)); self.guesses = there[1] - iy + self.oy; stories = [tuple(v[k].item() for v in there) for k in dict.fromkeys((way, 1, 0, 2))] + [self.through(par, X, Y, vx, vy, gr, slow)]
        self.maybe = []
        for a, b, *z in stories:
            if not any(abs(a - pad - ix + self.ox - m[0]) < .3 * w and abs(b - iy + self.oy - m[1]) < .3 * h for m in self.maybe): self.maybe.append((a - pad - ix + self.ox, b - iy + self.oy, *z))
        there = [v[way].item() for v in there]; s = [v[way:way + 1] for v in s]
        self.before = self.sent[-1]
        self.was = self.sent[-1][1]; S = tuple(v[0].item() for v in s); self.expect = (there[0] - pad - ix + self.ox, there[1] - iy + self.oy, there[2], there[3], there[4]); m = len(foes); T = np.arange(330) * DT + (REPLY + slow) * DT
        g = self.hazards(foes, T); wide = g and pp.Goals(g.X, g.Y, g.w + .45 * w, g.h, g.foe, g.kill); hurt = lambda o: np.where(o["dead"] & (o["y"] < G.H - G.h - 1), .4, o["dead"])      # later on nothing is certain: keep more distance, but a close shave is no sure death. So a jump is not put off until it is too late
        K = GROUND if S[4] else pp.FALL
        if S[4] and not self.jumps and len(self.path) > 1: K = K[:, (K[3] > 0) & (K[4] < 6)]; self.plan = None      # measure a jump first: it also proves who we are
        if self.plan is not None: K = np.concatenate([K, self.plan[:, None]], 1)      # going on as planned is one of the choices, and wins a near tie
        if self.was: K = K.copy(); K[4] = np.maximum(K[4], SLOT)                 # let go of the key first
        o = pp.play(G, par, S, K, g); cost = self.price(S[0], o["x"], o["y"], o["t"] * DT, o["dead"], o["landed"], K)
        grim = 0. if g is None or cost.min() < 11 else pp.play(G, par, S, K, pp.Goals(g.X, g.Y, g.w - .3 * w, .8 * g.h, g.foe, g.kill))      # every way out looks deadly: then rather a close shave than a full hit, and rather later than now
        if g is not None and cost.min() >= 11: cost = cost - 4 * (o["dead"] & ~grim["dead"]) - np.minimum(o["t"] * DT, 1.) * o["dead"] * 2; o["dead"] = grim["dead"]
        first = cost; again = np.zeros(len(cost))
        for a, b in self.deaths[-12:]: again += (o["jt"] < 99) & (np.abs(self.expect[0] + S[2] * o["jt"] * DT - a) < .3 * w) & (abs(self.expect[1] - b) < h)
        cost = cost + np.minimum(.4 * again, 1.)                            # this very jump killed us before: rather jump a little earlier or later
        order = np.argsort(cost, kind="stable"); picks = []; met = set()
        for i in order[:150]:
            key = (int(o["x"][i] // (.5 * w)), int(o["y"][i] // (.5 * h)))
            if key in met: continue
            met.add(key); picks.append(i)
            if len(picks) == 10: break
        picks = np.array(picks); off = np.repeat([-.35 * w, .35 * w, -.8 * w, .8 * w], len(picks)); two = np.tile(picks, 4); o3 = pp.play(G, par, (S[0] + off, *S[1:]), K[:, two], g); risk = np.zeros(K.shape[1]); np.add.at(risk, two, np.where(o3["dead"] & ~o["dead"][two], np.repeat([2.5, .8], 2 * len(picks)), 0))
        n = pp.SECOND.shape[1]; r = np.repeat(picks, n); o2 = pp.play(G, par, (o["x"][r], o["y"][r], o["vx"][r], 0., True), np.tile(pp.SECOND, len(picks)), wide, o["t"][r].astype(int), 84)
        total = self.price(S[0], o2["x"], o2["y"], (o["t"][r] + o2["t"]) * DT, np.maximum(o["dead"][r], hurt(o2)), o2["landed"] | o2["dead"], None) + (cost - first)[r] + risk[r] + 2 * ~o["landed"][r] + .5 * self.known(o["x"][r], o["y"][r]); keep = .3 * (r == K.shape[1] - 1) * (self.plan is not None); total -= keep
        ends, met = [], set()                                                # and a third step from the best ends: a place where a creature will corner us is no good place to be
        for i in np.argsort(total, kind="stable")[:120]:
            key = (int(r[i]), int(o2["x"][i] // w), int(o2["y"][i] // (.5 * h)))
            if key in met: continue
            met.add(key); ends.append(i)
            if len(ends) == 12: break
        ends = np.array(ends); go = ends[(o2["landed"] & ~o2["dead"])[ends] & ~o["dead"][r[ends]]]
        if len(go):
            m3 = THIRD.shape[1]; q = np.repeat(go, m3); t3 = o["t"][r[q]] + o2["t"][q]; o3 = pp.play(G, par, (o2["x"][q], o2["y"][q], o2["vx"][q], 0., True), np.tile(THIRD, len(go)), wide, t3.astype(int), 60)
            last = self.price(S[0], o3["x"], o3["y"], (t3 + o3["t"]) * DT, hurt(o3), o3["landed"] | o3["dead"], None) + np.repeat((total - self.price(S[0], o2["x"], o2["y"], (o["t"][r] + o2["t"]) * DT, np.maximum(o["dead"][r], hurt(o2)), o2["landed"] | o2["dead"], None))[go], m3)
            far = total.copy(); far[:] = 1e9; far[ends] = total[ends]; far[go] = last.reshape(len(go), m3).min(1); total = np.where(far < 1e8, far, 1e9)
        b = int(total.argmin()); best = int(r[b]); k, jt = K[:, best], int(o["jt"][best]); jt += SLOT * (way == 0 and not S[4] and jt < 99); slots = []      # after a fall, press a moment after landing: a key pressed too early does nothing in many games
        for q in range(4):
            i = q * SLOT; d = (k[5] if i < jt + k[6] else k[7]) if i >= jt else (k[0] if i < k[1] else k[2]); slots.append((int(d), jt <= i or not S[4] and self.eye.t + .2 + i * DT < self.rising))
        if jt < REPLY: self.took = (self.expect[0] + S[2] * jt * DT, self.expect[1], self.eye.t)
        if jt < REPLY and self.leap and self.air: self.landed(not S[4] or gr or abs(self.air[-1][1]) < .2 * h)      # straight on to the next jump
        if jt < REPLY: self.leap = (self.eye.t + .2 + jt * DT, S[1] - iy + self.oy); self.air = []; self.rising = self.leap[0] + P["jump"] / P["g"] + .1      # held until we surely fall: many games cut a jump short when the key goes up
        if jt < REPLY: self.plan = np.array([k[5], jt + k[6] - REPLY, k[7], 0, 0, 0, 0, 0])
        else: self.plan = np.array([k[0], k[1] - REPLY, k[2], k[3], max(0, k[4] - REPLY), k[5], k[6], k[7]])
        self.sent = slots; c = self.spots(x, y); self.count[c] = self.count.get(c, 0) + 1; self.why = f"{'looking for a way, ' * self.search}at {x / w:.0f},{y / h:.0f} {'on ground' if gr else 'in the air'}, {m} creatures, cost {total[b]:.1f}, speed {P['speed'] / w:.0f} {P['run'] / w:.0f} {P['stop'] / w:.0f} {P['air'] / w:.0f} {P['drift'] / w:.0f} jump {P['jump'] ** 2 / 2 / P['g'] / h:.1f}"
        return self.press(slots)
    before = (0, False); arm = False; guesses = None; maybe = None
    def through(self, P, x, y, vx, vy, gr, slow):
        """Where we would be if nothing in our way were solid."""
        speed, run, stop, air, drift, g, jump = P[:7]; last = self.before[1]
        for i in range(REPLY):
            q = (i - slow) // SLOT; d, j = self.sent[q] if q >= 0 else self.before
            if gr and j and not last: vy = -jump; gr = False
            last = j; x += vx * DT; y += vy * DT; vx = float(np.clip(vx + d * (run if gr else air) * DT, -speed, speed)); vy = 0. if gr else vy + g * DT
        return x, y, vx, vy, gr
    HOLD = -.3, 0., -.2                                                     # the key makes us jump: only at the moment we press it; also when we land soon after, once; every time while we hold it
    def deadly(self):
        """Places where we died twice without a creature near."""
        w, h = self.size; g = self.graves; return [(a, b, w, h, 0., 0, 9, 0, True, 0., 0.) for i, (a, b) in enumerate(g) if any(abs(a - c) < .8 * w and abs(b - d) < .8 * h for c, d in g[:i]) and abs(a - self.me[0]) < 12 * w][:4]
    def floor(self, x, y):
        """The first ground under a place on the screen, or None."""
        H, W = self.surface.shape; c = self.surface[max(0, int(y)):, min(max(0, int(x)), W - 1)]; k = np.nonzero(c)[0]; return max(0, int(y)) + int(k[0]) if len(k) else None
    def hazards(self, foes, T):
        """Where the creatures will be. One walks on along its floor. At the edge it may turn round or fall: both are possible, so we keep clear of both."""
        if not foes: return None
        G, pad = self.G, self.pad; w, h = self.size; X, Y, A, B = [], [], [], []; n = len(T); AWAY = 9e4; g = self.phys["g"]
        def add(x, foot, fw, fh): X.append(x); Y.append(foot - G.h); A.append((fw + G.w) / 2 + .1 * w); B.append(fh)
        for f in foes:
            v = float(np.clip(f[4], -8 * w, 8 * w)); to_us = 1 if f[0] < self.me[0] else -1
            if f[6] < 2 and f[8] and v * to_us < self.pace * w: v = self.pace * w * to_us      # one step tells little about its speed: expect the usual, towards us
            cx, foot = f[0] - self.ox + f[2] / 2, f[1] - self.oy + f[3]; hh = (f[3] + G.h) / 2; to = lambda x: x + pad - G.w / 2; way = 1 if v > 0 else -1
            near = abs(cx - self.me[0] + self.ox) < 9 * w; under = self.floor(cx, foot - .3 * h) if near else None; down = f[10] > .2 * h; fall = None
            if near and (down or under is None or under > foot + .4 * h): fall = 0., cx, max(0., f[10] / self.eye.dt)      # in the air already
            elif near and abs(v) > .4 * w:
                for k in range(1, 14):                                       # does the floor end on its way?
                    x = cx + way * k * .4 * w; q = self.floor(x, foot - .3 * h)
                    if q is None or q > foot + .4 * h: fall = (abs(x - cx) + .2 * w) / abs(v), x + way * .2 * w, 0.; break
            if fall is None: add(to(cx + v * T), foot, f[2], hh); continue
            t0, x0, v0 = fall
            if t0 > 0: add(np.where(T < t0, to(cx + v * T), to(x0 - .4 * w * way)), foot, f[2], hh)      # it walks to the edge, and may stay
            q = self.floor(x0, foot + .2 * h); low = q if q is not None else foot + 4 * h; deep = max(0., low - foot); parts = 4 if deep > h else 2; last = t0
            for k in range(parts):
                d = deep * (k + 1) / parts; t = t0 + (-v0 + (v0 * v0 + 2 * g * d) ** .5) / g; on = (T >= last - .05) & (T <= t + .05); add(np.where(on, to(x0 + v * (T - t0)), AWAY), foot + d - deep / parts / 2, f[2], hh + deep / parts / 2); last = t
            if q is not None: add(np.where(T > last - .05, to(x0 + v * (T - t0)), AWAY), low, f[2], hh)
        m = len(X); return Goals(np.stack(X, 1), np.tile(np.array(Y), (n, 1)), np.array(A), np.array(B), np.ones(m, bool), np.full(m, self.kill))
    def known(self, x, y):
        w, h = self.size; X, Y = x - self.pad - .1 * w + self.ox, y + self.oy; out = np.array([self.count.get(self.spots(a, b), 0) for a, b in zip(X, Y)], float); return np.minimum(out, 40) * .12
    def price(self, x0, x, y, t, dead, landed, K):
        """Seconds lost against running freely towards the side where the level goes on."""
        if self.search:
            w, h = self.size; a = self.atlas; go = lambda x, y: a.cost(np.asarray(x) - self.pad - .1 * w + self.ox, np.asarray(y) - .1 * h + self.oy); V = go(x, y)
            if V.min(initial=1e4) < 9e3: return t + np.minimum(V, V.min() + 60) * a.c * 1.4 / self.phys["speed"] + 12 * dead + 1.5 * (~landed & (dead == 0))
        far = np.minimum(x - x0, self.G.W - self.pad - self.G.w - x0 + self.size[0]) * self.way; return t - far / self.phys["speed"] + 12 * dead + 1.5 * (~landed & (dead == 0)) + self.known(x, y)
    def press(self, slots):
        p = self.prog(); i = 0
        while i < len(slots):
            n = i
            while n < len(slots) and slots[n] == slots[i]: n += 1
            d, j = slots[i]; p.hold([{1: self.R, -1: self.L}.get(d), self.jump if j else None, self.run if d and self.fast else None], 50 * (n - i)); i = n
        return p

    def walk(self, long=36): self.mode = "roam"; self.roams = 4; self.long = long; self.marker = None; return self.roam()
    # ---- not a side view: perhaps a map between levels, or a menu that we do not understand ----
    def roam(self):
        """Walk each way in turn from every place we come to, least tried first, and press the jump key there: that enters a level on most maps."""
        H, W = self.eye.gray.shape; b = max(self.things(.012 * W, .2 * W), key=lambda b: b[2] * b[3], default=None); self.roams += 1; q = self.roams % 6; self.alive = self.eye.t      # a map stands still, and that is fine
        if b is not None and q in (2, 3): self.marker = (round((b[0] + b[2] / 2 + self.ox) / (.03 * W)), round((b[1] + b[3] / 2 + self.oy) / (.03 * W)))
        if q == 5: self.shown = self.eye.gray.copy()
        if self.roams > self.long or self.shown is not None and self.shown.shape == self.eye.gray.shape and float((cv2.absdiff(self.shown, self.eye.gray) > 25).mean()) > .35: self.fresh(); return self.find()      # another scene
        self.why = f"not a side view? walking about, at {self.marker}"
        if q == 1:
            ways = [k for k in (self.R, self.U, self.D, self.L) if k]; k = min(ways, key=lambda k: self.tried.get((self.marker, k), 0)); self.tried[self.marker, k] = self.tried.get((self.marker, k), 0) + 1; return self.prog().hold(k, 200)
        if q == 5: return self.prog().hold((), 50).hold(self.jump, 100).hold((), 50)
        return self.prog().hold((), 200)
    marker = None
