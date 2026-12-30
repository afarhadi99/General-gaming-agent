"""Shooters where our ship flies freely (or along one side) through things that come at it: side-scrollers, upward flyers, waves in curved columns.

shooter.py knows rows that march. Here nothing marches, so everything is learned from what was seen to happen:
  who we are      the thing that goes where we push it. Then we remember its picture and follow that, not its outline: a flame, a shield or
                  a wall that touches it changes the outline but not the picture
  what is what    big things are solid ground or a boss: they are kept as a map of blocked places. Small things are shots when that colour is mostly born next
                  to enemies, and stars when it is born anywhere. What an enemy leaves behind and drifts slowly is a present
  how it moves    every place remembers where things that passed it went next. In a column each enemy follows the one before it, so the
                  path of the first tells the path of the rest, also in later waves
The plan is the cheapest path over a grid of time and place, two seconds long.
"""
import re
import cv2, numpy as np
from skills import Skill

LOOK, H, K = .2, .1, 16                                         # our answer starts this long after the picture; the plan has K steps of H seconds
FAR = 31                                                         # paths are foretold for this many steps
HIT = 240.0                                                       # one hit costs as much as this many kills

class Thing:
    __slots__ = ("x", "y", "w", "h", "area", "col", "vx", "vy", "age", "small", "born", "still", "kind", "tone", "path", "hit", "gift", "obey", "id", "risk", "alien", "path0")
    def __init__(o, x, y, w, h, area, col):
        o.x, o.y, o.w, o.h, o.area, o.col = x, y, w, h, area, col; o.vx = o.vy = 0.0; o.age = o.still = 0; o.small = o.gift = False; o.born = (x, y); o.kind = ""; o.tone = 0; o.path = []; o.hit = 0; o.obey = {}; o.id = 0; o.risk = 0.0; o.alien = False; o.path0 = (x, y)

def tone(c):
    """A rough name for a colour: one of four greys, or one of twelve hues."""
    b, g, r = (float(v) for v in c); hi, lo = max(b, g, r), min(b, g, r)
    if hi - lo < .25 * hi + 10: return 12 + (hi > 90) + (hi > 150) + (hi > 210)
    q = (g - b) / (hi - lo) if hi == r else 2 + (b - r) / (hi - lo) if hi == g else 4 + (r - g) / (hi - lo)
    return int(round(2 * q)) % 12

class Flow:
    """What passed a place, how fast, and where it was at later moments."""
    N = 4000
    def __init__(self): self.at = np.zeros((self.N, 4), np.float32); self.go = np.full((self.N, 8, 2), np.nan, np.float32); self.n = 0
    def add(self, x, y, vx, vy): i = self.n % self.N; self.at[i] = x, y, .2 * vx, .2 * vy; self.go[i] = np.nan; self.n += 1; return i
    def tell(self, i, n, d): self.go[i, n] = d
    def ask(self, P, V, near):
        """For things at P with speeds V: how far each will have gone after .2, .4 ... 1.6 seconds; nan where nobody knows."""
        m = min(self.n, self.N)
        if not m or not len(P): return np.full((len(P), 8, 2), np.nan)
        q = np.concatenate([P, .2 * V], 1).astype(np.float32); d = np.abs(q[:, None] - self.at[None, :m]).sum(2); k = min(5, m); idx = np.argpartition(d, k - 1, 1)[:, :k]; dd = np.take_along_axis(d, idx, 1)
        g = np.where((dd < near)[:, :, None, None], self.go[idx], np.nan); known = ~np.isnan(g[..., 0]); n = known.sum(1); out = np.where(known[..., None], g, 0).sum(1) / np.maximum(n, 1)[..., None]
        spread = np.where(known[..., None], np.abs(g - out[:, None]), 0).max((1, 3)); return np.where(((n > 0) & (spread < 2.5 * near))[..., None], out, np.nan)

def pick(a):
    """A ship that keeps to one line under marching rows, or one that turns, is for shooter.py. One that flies up, down and sideways is for us."""
    import shooter
    b = a.brief; return (Gunner if {"left", "right", "up", "down"} <= set(b.dirs) and not b.has(r"\brotat|\bthrust|\bturns?\b|\baccelerat|\binvaders?\b") else shooter.Gunship)(a)

class Gunner(Skill):
    name = "gunner"
    def __init__(self, a):
        super().__init__(a); b = self.b; low = b.text.lower(); d = set(b.dirs); self.mouse = any(str(k).startswith("@") for k in b.dirs.values())
        self.ax = {"left", "right"} <= d; self.ay = {"up", "down"} <= d; self.fire = b.fire or (b.act if b.act not in b.start or b.act == "Space" else None)
        if not self.fire and any(how in ("click", "hold") and "fire" in roles for how, _, roles, _ in b.uses): self.fire = "@click"
        side = re.search(r"side[- ]?scroll|sideways|left to right|(?:from|on) the right|horizontal", low); up = re.search(r"vertical|from (?:above|the top)|upwards?|at the bottom|top[- ]down", low)
        self.face = None if side and up else "right" if side else "up" if up else None
        if self.ax != self.ay: self.face = self.face if self.face == ("up" if self.ax else "right") else None
        self.gifts = b.has(r"\bcollect|\bpower|\bpick|\bgrab|\bupgrade|\bbonus|\bcapsule|\bpresent|\bgives?\b|\bextra\b|\bboost|\bheal|\brepair|\bshields?\b|\bcatch")
        self.flow = Flow(); self.near, self.luck, self.births, self.time, self.busy_at = np.zeros(48), np.zeros(48), np.zeros((2, 48)), np.zeros(2), -9.0; self.fly, self.my = {}, np.zeros(48); self.looks = []; self.taken = []; self.shots = []; self.theirs = []
        self.reset_ship(); self.things, self.gone, self.graves, self.t0 = [], [], [], None; self.solid = self.solid_was = None; self.sv = np.zeros(2)
        self.plan = [(0, 0)] * 4; self.running = [(0, 0)] * 4; self.probe = 0; self.known = False; self.sizes = []; self.count = 0; self.found_at = -99.0; self.died = -99.0; self.frozen = 0; self.field = self.guess = None; self.looked = 0; self.lines = []; self.solid_was = None
    def reset_ship(self):
        self.pic = self.pics = None; self.me = None; self.miss = 99; self.size = None; self.speed = [None, None]; self.speeds = [[], []]; self.lo, self.hi, self.bump = {}, {}, {}; self.doubt = 0; self.slim = 0; self.offset = None; self.numb = set()

    # ---- seeing
    def look(self):
        """A mask of everything that stands out, without the thin lines that frame a playfield."""
        e = self.eye; k = self.k = max(1, int(np.ceil(e.W / 1000))); im = self.im = e.full if k == 1 else cv2.resize(e.full, (e.W // k, e.H // k), interpolation=cv2.INTER_AREA); H_, W_ = im.shape[:2]
        if self.field is None or self.looked % 40 == 0: self.stage(im)
        self.looked += 1; x0, y0, x1, y1 = (int(v / k) for v in self.box()); full, im = im, im[y0:y1, x0:x1]; out = np.zeros((H_, W_), np.uint8); H_, W_ = im.shape[:2]; share, c = self.common(im)
        if share > .3: diff = cv2.absdiff(im, (*c, 0.0))
        else:                                                    # a painted background: what is small stands out from its surroundings
            q = cv2.medianBlur(cv2.resize(im, (W_ // 4, H_ // 4), interpolation=cv2.INTER_AREA), 21); diff = cv2.absdiff(im, cv2.resize(q, (W_, H_)))
        b, g, r = cv2.split(diff); m = (cv2.max(cv2.max(b, g), r) > 48).astype(np.uint8)
        for n, shape in ((W_ // 4, (1, 0)), (H_ // 4, (0, 1))):   # long and thin: a frame
            line = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, n) if shape[0] else (n, 1), np.uint8))
            if line.any(): thick = cv2.morphologyEx(line, cv2.MORPH_OPEN, np.ones((6, 1) if shape[0] else (1, 6), np.uint8)); m &= ~(line & ~thick & 1) & 1
        out[y0:y1, x0:x1] = m; return out
    def common(self, im):
        """The most common colour, and how much of the picture has it."""
        q = (im[::3, ::3] >> 4).astype(np.int32); c = np.bincount(((q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]).ravel(), minlength=4096); i = int(c.argmax()); return c[i] / max(1, q[..., 0].size), tuple((i >> z & 15) * 16.0 + 8 for z in (8, 4, 0))
    def stage(self, im):
        """Where on the page the game is played: a panel of another colour than the page, or the inside of a thin frame. Else the whole picture."""
        k = self.k; s = im[::4, ::4]; H_, W_ = s.shape[:2]; share, c = self.common(im); field = (0, 0, self.eye.W, self.eye.H)
        if share > .2:
            m = (cv2.absdiff(s, (*c, 0.0)).max(2) > 40).astype(np.uint8); n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
            if n > 1:
                x, y, w, h, area = (int(v) for v in st[1 + st[1:, 4].argmax()])
                if area > .85 * w * h and .12 * W_ * H_ < w * h < .97 * W_ * H_ and min(w, h) > .3 * min(W_, H_): field = tuple(4 * k * v for v in (x + 1, y + 1, x + w - 1, y + h - 1))
                else:
                    m = (cv2.absdiff(im, (*c, 0.0)).max(2) > 40).astype(np.uint8); H_, W_ = m.shape; a, b = (np.flatnonzero(m.mean(i) > t) for i, t in ((1, .4), (0, .4)))      # rows and columns that are one long line
                    if len(a) > 1 and len(b) > 1 and a[-1] - a[0] > .4 * H_ and b[-1] - b[0] > .4 * W_ and m[a[0]:a[-1] + 1, b[0]].mean() > .8 and m[a[0]:a[-1] + 1, b[-1]].mean() > .8 and m[a[0], b[0]:b[-1] + 1].mean() > .8 and m[a[-1], b[0]:b[-1] + 1].mean() > .8: field = tuple(k * int(v) for v in (b[0] + 2, a[0] + 2, b[-1] - 1, a[-1] - 1))
        if self.field is None or any(abs(p - q) > 12 for p, q in zip(field, self.field)):
            self.guess = (self.guess[0] + 1, field) if self.guess and all(abs(p - q) <= 12 for p, q in zip(field, self.guess[1])) else (1, field)
            if self.field is None or self.guess[0] >= 3 or field[2] - field[0] < self.field[2] - self.field[0]: self.field = field      # a wider one may be a menu that covers the frame
    def box(self): return self.field or (0, 0, self.eye.W, self.eye.H)
    @property
    def wide(self): b = self.box(); return b[2] - b[0], b[3] - b[1]
    def find(self):
        m = self.look(); k = self.k; soft = cv2.blur(self.im, (3, 3)); out = []; H_, W_ = m.shape; s = self.size or (.05 * W_ * k, .05 * W_ * k); lim = max(7 * s[0] * s[1], .006 * W_ * H_ * k * k) / k / k
        unit = float(np.median(self.sizes)) / k if len(self.sizes) >= 12 else None
        # solid things first: broad and mostly filled, also when their picture is ragged
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), connectivity=8); big = np.zeros(n, bool); thick = 1.7 * max(min(s) / k, unit or 0)
        for i in np.flatnonzero(st[1:, 4] > lim) + 1:
            x, y, w, h, area = (int(v) for v in st[i])
            if min(w, h) > thick and area > .45 * w * h and (self.was_solid(x, y, w, h) or not any(x * k - 10 < gx < (x + w) * k + 10 and y * k - 10 < gy < (y + h) * k + 10 for gx, gy, *_ in self.graves)): big[i] = True
        rock = None
        if big.any(): rock = big[lab]; m = m & ~rock
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        order = np.argsort(-st[1:, 4], kind="stable")[:260] + 1
        for i in order:
            x, y, w, h, area = (int(v) for v in st[i])
            if area < 3: break
            if unit and (w > 1.6 * unit or h > 1.6 * unit) and area < 40 * unit * unit and w * h < .2 * W_ * H_:      # some of a kind that touch: cut them up by the usual size of one
                box = lab[y:y + h, x:x + w] == i; nx, ny = max(1, round(w / unit)), max(1, round(h / unit)); cells = cv2.resize(box.astype(np.float32), (nx, ny), interpolation=cv2.INTER_AREA)
                if cells.mean() < .8 and min(cells.shape) < 6 or min(cells.shape) == 1:
                    if self.usual(soft, x, y, w, h, box):
                        for j, l in zip(*np.nonzero(cells > .3)): out.append(self.thing(soft, x + w * l / nx, y + h * j / ny, w / nx, h / ny, area / nx / ny))
                        continue
            if w > .3 * W_ or h > .4 * H_: continue
            out.append(self.thing(soft, x, y, w, h, area))
        self.solid = cv2.resize(rock.astype(np.float32), (W_ // 4, H_ // 4), interpolation=cv2.INTER_AREA) if rock is not None else None
        if self.solid is not None:                                # crumbs at the rim of something solid belong to it
            near = cv2.dilate((self.solid > .3).astype(np.uint8), np.ones((7, 7), np.uint8)); q = 4 * k; out = [o for o in out if not near[min(near.shape[0] - 1, int(o.y / q)), min(near.shape[1] - 1, int(o.x / q))]]
        return out
    def was_solid(self, x, y, w, h):
        """Did a good part of this place hold something solid a moment ago, moved on with the ground?"""
        m = self.solid_was
        if m is None: return False
        q = 4; dx, dy = self.sv * .2 / self.k; x, y = x - dx, y - dy; c = m[int(max(0, y / q)):int(max(0, (y + h) / q)) + 1, int(max(0, x / q)):int(max(0, (x + w) / q)) + 1]; return c.size > 0 and float((c > .4).mean()) > .3
    def usual(self, soft, x, y, w, h, box):
        """Is this heap painted in the colour of the enemies we know?"""
        c = np.median(soft[y:y + h, x:x + w][box], 0); return getattr(self, "paint", None) is not None and float(np.abs(c - self.paint).max()) < 25
    def thing(self, soft, x, y, w, h, area):
        k = self.k; c = soft[min(soft.shape[0] - 1, int(y + h / 2)), min(soft.shape[1] - 1, int(x + w / 2))].astype(np.float32)
        if w * h < 150: q = self.im[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))].reshape(-1, 3); c = q[q.max(1).argmax()].astype(np.float32) if len(q) else c      # a small one is as bright as its brightest point
        o = Thing((x + w / 2) * k, (y + h / 2) * k, w * k, h * k, area * k * k, c); o.tone = tone(c); s = min(self.size) if self.size else .03 * self.eye.W
        o.small = max(w, h) * k < max(.6 * s, 8); o.tone = 3 * o.tone + (0 if max(w, h) <= 4 else 1 if max(w, h) <= 9 else 2); return o

    # ---- following
    def match(self, new, dt):
        """Join each thing to one of the last picture. Known ones are expected where their speed and those before them say; fresh ones at the rim have come further in."""
        W, H_ = self.eye.W, self.eye.H; old = self.things + self.gone; joined = set(); used = set(); L = max(W, H_)
        if old and new:
            P, V = np.array([(o.x, o.y) for o in old]), np.array([(o.vx, o.vy) for o in old]); g = self.ask(P, V)[:, 0]; exp = P + np.where(np.isnan(g), V * dt, g * dt / .2); Q = np.array([(o.x, o.y) for o in new])
            D = np.abs(Q[:, None] - exp[None]).max(2); fresh = np.array([o.age == 0 for o in old]); small0, small1 = np.array([o.small for o in old]), np.array([o.small for o in new]); s = max(self.size) if self.size else .05 * W
            known = ~np.isnan(g[:, 0]); gate = np.where(fresh & ~known, np.where(small0, .75, .55) * L * dt, 6 + .35 * np.abs(V).max(1) * dt + .3 * s)
            bx = self.box(); rim = lambda X: np.minimum(np.minimum(X[:, 0] - bx[0], bx[2] - X[:, 0]), np.minimum(X[:, 1] - bx[1], bx[3] - X[:, 1])); lead = np.clip(rim(Q)[:, None] - rim(P)[None], 0, None) / (L * dt)
            size0, size1 = np.array([(o.w, o.h) for o in old]), np.array([(o.w, o.h) for o in new]); odd = (np.abs(size1[:, None] - size0[None]) > 6 + .5 * np.maximum(size1[:, None], size0[None])).any(2) | (small0[None] != small1[:, None]) & (np.abs(size1[:, None] - size0[None]).max(2) > 6)
            paint = np.abs(np.array([o.col for o in new])[:, None] - np.array([o.col for o in old])[None]).max(2); cost = D / np.maximum(gate, 1)[None] + .003 * paint - np.where(fresh & ~small0, .4 * lead, 0); cost = np.where((D > gate[None]) | odd | (paint > 130) & small1[:, None], 1e9, cost)
            f = self.unit(); first = np.array([o.kind == "ours" and o.age == 0 for o in old])
            if first.any(): d = Q[:, None] - P[None]; along, off = d[..., 0] * f[0] + d[..., 1] * f[1], np.abs(d[..., 0] * f[1]) + np.abs(d[..., 1] * f[0]); cost = np.where(first[None], np.where((off < 5) & (along > 5) & (along < .5 * L) & ~odd, .3 * np.abs(along / dt - self.shot_speed()) / self.shot_speed(), 1e9), cost)
            push = np.mean(self.ran, 0)
            if (not self.pics or self.miss > 7) and np.abs(push).max() > .7:          # one of these is us, and we may turn round at any moment
                i = int(np.abs(push).argmax()); go = (Q[:, None] - P[None])[..., i] * np.sign(push[i]); off = np.abs((Q[:, None] - P[None])[..., 1 - i]) if abs(push[1 - i]) < .1 else 0 * go
                turn = (go > .01 * W) & (go < .6 * L * dt) & (off < .1 * s + 3) & ~small0[None] & ~small1[:, None] & ~odd; cost = np.where(turn, np.minimum(cost, .5 + .003 * paint + .3 * go / (L * dt)), cost)
            i, j = np.nonzero(cost < 1e8)
            for q in np.argsort(cost[i, j], kind="stable"):
                a, b = int(i[q]), int(j[q])
                if a not in joined and b not in used: joined.add(a); used.add(b); self.join(new[a], old[b], dt)
        bx = self.box(); foes = [o for o in self.things if o.kind == "foe" and o.still < 6 and not o.small]; F = np.array([(o.x, o.y) for o in foes]) if foes else np.zeros((0, 2)); lost = [o for q, o in enumerate(old) if q not in used and o.kind == "foe" and not o.gift and bx[0] + .02 * W < o.x < bx[2] - .02 * W and bx[1] + .02 * H_ < o.y < bx[3] - .02 * H_]
        self.graves = [g for g in self.graves if self.eye.t - g[2] < .7] + [(o.x + o.vx * dt * .5, o.y + o.vy * dt * .5, self.eye.t, o.w * o.h, o.col) for o in lost if self.shot_at(o)]; s = max(self.size) if self.size else .05 * W
        r = s + 1.1 * self.their_speed() * dt; share = 0.0
        if len(F): gx, gy = np.meshgrid((np.arange(16) + .5) * W / 16, (np.arange(12) + .5) * H_ / 12); share = float((np.maximum(np.abs(gx[..., None] - F[:, 0]), np.abs(gy[..., None] - F[:, 1])).min(2) < r).mean())
        if len(F): self.busy_at = self.eye.t
        calm = self.eye.t - self.busy_at > 1.0; count = calm or len(F) > 0; self.time[int(calm)] += dt * count      # with nobody there to shoot, only stars are born
        for q, o in enumerate(new):
            if q in joined: continue
            if o.small and count: self.births[int(calm), o.tone] += 1
            self.count += 1; o.id = self.count; me = self.me
            if o.small and self.size:
                ahead, side = self.rel(o.x, o.y); mine = self.miss < 3 and abs(side) < .7 * max(self.size) + 6 and -.5 * s < ahead < (self.shot_speed() * dt * 1.2 + s)
                close = bool(len(F)) and float(np.abs(F - (o.x, o.y)).max(1).min()) < r
                if mine and (self.my.sum() < 6 or self.my[o.tone] > .12 * self.my.sum()): o.kind = "ours"; f = self.unit(); v = self.shot_speed(); o.vx, o.vy = f[0] * v, f[1] * v
                else:
                    o.kind = "theirs" if close else "speck"; self.near[o.tone] += close; self.luck[o.tone] += share      # share: how often chance alone would put it there
                    f = self.unit(); v = self.their_speed(); u = np.median(self.fly[o.tone], 0) if len(self.fly.get(o.tone, ())) > 4 else np.array([-f[0] * v, -f[1] * v]) if close else np.zeros(2); i = 0 if f[0] else 1
                    if close and self.miss < 5 and u[i] * (self.me[i] - (o.x, o.y)[i]) < 0: u[i] = -u[i]      # from behind they shoot the other way
                    o.vx, o.vy = float(u[0]), float(u[1])
            elif not o.small and any(abs(o.x - x) + abs(o.y - y) < 1.5 * s + .2 * W * dt and (float(np.abs(o.col - c).max()) > 45 or not .6 < o.w * o.h / a < 1.7) for x, y, _, a, c in self.graves) and not self.known_foe(o): o.kind = "puff"      # an explosion, or a present
            else: o.kind = "foe"
        self.gone = [o for q, o in enumerate(old) if q not in used and o.age and o.hit == 0 and o.kind in ("theirs", "foe")]
        for o in self.gone: o.hit = 1; o.x += o.vx * dt; o.y += o.vy * dt
        self.near *= .9995; self.luck *= .9995; self.things = new
    def known_foe(self, o):
        """Does it look like something that has come in from outside, or like a present that hurt?"""
        return any(float(np.abs(o.col - c).max()) < 45 and .6 < o.w * o.h / a < 1.7 for c, a in self.looks)
    def remember(self, o):
        if not self.known_foe(o): self.looks = (self.looks + [(o.col, o.w * o.h)])[-40:]
    def shot_at(self, o):
        """Could one of our shots have hit it? Only then does its end leave an explosion or a present."""
        if self.me is None or self.miss > 8: return True
        a, _ = self.rel(o.x, o.y); i = 1 if self.unit()[0] else 0; p, w = (o.x, o.y)[i], .5 * ((o.w, o.h)[i] + self.size[i]) + 6
        return a > 0 and (any(abs(q - p) < w for q in self.lines) or any(b.kind == "ours" and abs((b.x, b.y)[i] - p) < w for b in self.things))
    def join(self, n, o, dt):
        vx, vy = (n.x - o.x) / dt, (n.y - o.y) / dt
        if o.hit: vx, vy = (n.x - o.x) / dt + o.vx, (n.y - o.y) / dt + o.vy
        n.path0 = o.path0; n.age, n.kind, n.born, n.obey, n.id, n.gift, n.risk, n.alien = o.age + 1, o.kind, o.born, o.obey, o.id, o.gift, o.risk, o.alien; u = 1.0 if o.age == 0 or abs(vx - o.vx) + abs(vy - o.vy) > .3 * (abs(o.vx) + abs(o.vy)) else .5; n.vx, n.vy = u * vx + (1 - u) * o.vx, u * vy + (1 - u) * o.vy
        s = .2 * max(n.w, n.h) + 2
        if abs(n.x - n.born[0]) + abs(n.y - n.born[1]) > s: n.born = (n.x, n.y); n.still = 0
        else: n.still = o.still + 1
        if n.kind == "puff" and n.age >= 3 and abs(n.w - o.w) + abs(n.h - o.h) < .35 * (n.w + n.h): n.kind = "foe"; n.gift = self.gifts and not self.known_foe(n) and self.speed_of(n) < .35 * max(self.eye.W, self.eye.H) and self.size is not None and max(n.w, n.h) < 2 * max(self.size)
        if n.kind == "ours" and n.age == 1:
            f = self.unit(); v = vx * f[0] + vy * f[1]
            if v > .1 * self.eye.W: self.shots = (self.shots + [v])[-15:]; self.my[n.tone] += 1
            else: n.kind = "theirs"
        if n.small and n.kind != "ours" and n.age == 2: self.fly[n.tone] = (self.fly.get(n.tone, []) + [(n.vx, n.vy)])[-25:]
        if n.kind == "theirs" and n.age == 2: self.theirs = (self.theirs + [self.speed_of(n)])[-25:]
        if n.age == 2 and n.kind == "foe" and not n.small and not n.gift:
            b = self.box(); x, y = n.path0; e = .1 * min(self.wide)
            if min(x - b[0], b[2] - x, y - b[1], b[3] - y) < e and self.speed_of(n) > .02 * self.eye.W: self.remember(n)
        # what this one did tells what the next one at the same place will do
        if not n.small and n.kind == "foe":
            n.path = o.path[-8:]
            for i, x, y, t in n.path:
                q = int(round((self.eye.t - t) / .2)) - 1
                if 0 <= q < 8: self.flow.tell(i, q, (n.x - x, n.y - y))
            if n.still < 5: n.path = n.path + [(self.flow.add(n.x, n.y, n.vx, n.vy), n.x, n.y, self.eye.t)]
    def speed_of(self, o): return float(np.hypot(o.vx, o.vy))
    def shot_speed(self): return float(np.median(self.shots)) if len(self.shots) > 2 else .8 * self.eye.W
    def their_speed(self): return float(np.median(self.theirs)) if len(self.theirs) > 2 else .35 * self.eye.W
    def ask(self, P, V): return self.flow.ask(P, V, .02 * self.eye.W + 4)
    def unit(self): return {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}[self.face or "up"]
    def rel(self, x, y): f = self.unit(); dx, dy = x - self.me[0], y - self.me[1]; return dx * f[0] + dy * f[1], dx * abs(f[1]) + dy * abs(f[0])

    # ---- finding ourselves
    def v(self, i): return self.speed[i] or (.6 * min(self.wide) if self.mouse else .35 * self.eye.H)
    def moved(self, plan): return np.array([sum(p[i] for p in plan) * .05 * self.v(i) for i in (0, 1)])
    def clip(self, p): b = self.box(); return np.array([min(max(p[i], self.lo.get(i, b[i])), self.hi.get(i, b[2 + i])) for i in (0, 1)])
    def fresh(self, x, y):
        """Has anything changed here lately? A ship that comes back has; the small ships that count our lives have not."""
        q = 4 * self.k; w, h = self.size; c = self.changed[int(max(0, (y - h / 2) / q)):int((y + h / 2) / q) + 1, int(max(0, (x - w / 2) / q)):int((x + w / 2) / q) + 1]; return c.size > 0 and self.eye.t - float(np.median(c)) < 2.5
    def note_changes(self):
        g = cv2.resize(cv2.cvtColor(self.im, cv2.COLOR_BGR2GRAY), (self.im.shape[1] // 4, self.im.shape[0] // 4), interpolation=cv2.INTER_AREA); was = getattr(self, "small_was", None); self.small_was = g
        if was is None or was.shape != g.shape: self.changed = np.full(g.shape, -99.0, np.float32)
        else: self.changed[cv2.absdiff(g, was) > 14] = self.eye.t
    def cut(self, x, y, w, h):
        k = self.k; x0, y0, w, h = int(round((x - w / 2) / k)), int(round((y - h / 2) / k)), int(round(w / k)), int(round(h / k)); p = self.im[max(0, y0):y0 + h, max(0, x0):x0 + w]
        return p.copy() if p.shape[0] >= 4 and p.shape[1] >= 4 and x0 >= 0 and y0 >= 0 and p.shape[:2] == (h, w) and p.std() > 3 else None
    def search(self, p, reach):
        """The best fit for our picture around a place: (how good, x, y)."""
        k = self.k; best = (0, 0, 0); self.first = 0.0; H_, W_ = self.im.shape[:2]
        for pic in self.pics:
            h, w = pic.shape[:2]; x0, y0 = int(max(0, (p[0] - reach[0]) / k - w / 2)), int(max(0, (p[1] - reach[1]) / k - h / 2)); area = self.im[y0:int(min(H_, (p[1] + reach[1]) / k + h / 2 + 2)), x0:int(min(W_, (p[0] + reach[0]) / k + w / 2 + 2))]
            if area.shape[0] < h or area.shape[1] < w: continue
            big = area.size > 9e5 or reach[0] > .3 * W_ * k; z = 2 if big and min(h, w) >= 12 else 1
            q = cv2.matchTemplate(area[::z, ::z], pic[::z, ::z], cv2.TM_CCOEFF_NORMED); _, s, _, (i, j) = cv2.minMaxLoc(q)
            if pic is self.pics[0]: self.first = float(s)          # how much it still looks like at first
            if s > best[0]: best = (float(s), (x0 + i * z + w / 2) * k, (y0 + j * z + h / 2) * k)
        return best
    def mine(self, dt):
        """Where our ship is now, or None."""
        ran = self.ran; W, H_ = self.eye.W, self.eye.H
        if self.pics:
            step = self.moved(ran); p = self.clip(self.me + step) if self.miss < 5 else self.me
            if self.miss < 5: r = .35 * np.abs(step) + .5 * max(self.size) + 8 + self.miss * 12; s, x, y = self.search(p, np.maximum(r, 10))
            else: s, x, y = self.search((W / 2, H_ / 2), (W, H_)); s = s if self.fresh(x, y) else 0
            if not np.any(ran) and self.eye.t - self.found_at < 1.5 and self.miss < 5:      # we stand still and the flame is out: what is left in our place is all there is of us
                (x0, y0), (w, h) = self.me, self.size; c = [o for o in self.things if abs(o.x - x0) < .5 * w and abs(o.y - y0) < .5 * h and o.w < 1.1 * w and o.h < 1.1 * h and .25 * w * h < o.w * o.h < .85 * w * h]
                pic = self.cut(c[0].x, c[0].y, c[0].w, c[0].h) if len(c) == 1 else None
                if pic is not None: self.pics = [pic]; self.size = (c[0].w, c[0].h); self.slim = 0; return np.array([c[0].x, c[0].y])
            if s > (.62 if self.miss < 5 else .8): return self.settle(x, y, s)
            if self.miss < 8: return None
        # nothing known yet, or lost for long: what has gone where we pushed, both ways?
        push = np.mean(ran, 0)
        for o in self.things:
            if not o.age or o.small: continue
            d = np.array([o.vx, o.vy]) * dt; big = .012 * W
            for i in (0, 1):
                if abs(push[i]) > .7:
                    go = d[i] * push[i]; other = abs(d[1 - i]) if abs(push[1 - i]) < .1 else 0
                    if go > big and other < .5 * go + 3: o.obey[i, push[i] > 0] = o.obey.get((i, push[i] > 0), 0) + 1
                    elif go < -big or other > big: o.obey.clear()
        c = [(sum(min(3, v) for v in o.obey.values()), o) for o in self.things if any(o.obey.get((i, True), 0) >= 1 and o.obey.get((i, False), 0) >= 1 and o.obey.get((i, True), 0) + o.obey.get((i, False), 0) >= (3 if not self.pics else 4 if self.like_us(o) else 9) for i in (0, 1))]
        if self.size: c = [q for q in c if q[1].area > .35 * self.size[0] * self.size[1] * .5 or self.miss > 100]
        if not c: return None
        o = max(c, key=lambda q: (q[0], q[1].area))[1]; pic = self.cut(o.x, o.y, o.w, o.h)
        if pic is None: return None
        self.reset_ship(); self.pics = [pic]; self.size = (o.w, o.h); self.me = np.array([o.x, o.y]); self.miss = 0; self.found_at = self.eye.t
        if self.face is None or self.ax != self.ay:
            b = self.box(); u, v = (o.x - b[0]) / (b[2] - b[0]), (o.y - b[1]) / (b[3] - b[1])
            if self.ax != self.ay: self.face = ("up" if v > .5 else "down") if self.ax else ("right" if u < .5 else "left")
            else: self.face = "right" if u < .3 and .1 < v < .9 else "up"
        o.kind = "me"; return self.me
    def like_us(self, o):
        c = np.median(self.pics[0].reshape(-1, 3), 0); p = self.cut(o.x, o.y, o.w, o.h); return p is not None and .5 < o.w * o.h / (self.size[0] * self.size[1]) < 3 and float(np.abs(np.median(p.reshape(-1, 3), 0) - c).max()) < 35 and self.known_foe(o) is False
    def settle(self, x, y, s):
        """We found our picture. Is there less around it than we thought? A flame that comes and goes does not belong to us."""
        w, h = self.size; best = None
        for o in self.things:
            if abs(o.x - x) < .5 * (w + o.w) and abs(o.y - y) < .5 * (h + o.h) and o.w <= 1.1 * w and o.h <= 1.1 * h and .3 * w * h < o.w * o.h < .75 * w * h: best = o
        if best is not None and self.miss == 0 and self.eye.t - self.found_at < 8:
            self.slim += 1
            if self.slim >= 2:
                pic = self.cut(best.x, best.y, best.w, best.h)
                if pic is not None: self.pics = [pic]; self.size = (best.w, best.h); x, y = best.x, best.y; self.slim = 0
        elif best is None: self.slim = max(0, self.slim - .5)
        if .62 < s < .85 and self.miss == 0 and self.slim == 0 and self.first > .5:                       # it looks a little different now: remember a few of its faces
            pic = self.cut(x, y, *self.size)
            if pic is not None: self.pics = (self.pics[:1] + [q for q in self.pics[1:] if q.shape == pic.shape] + [pic]); self.pics = self.pics[:1] + self.pics[1:][-3:]
        return np.array([x, y])
    def learn(self, was, now, dt):
        """How fast we go each way, and where we cannot go any further."""
        push = np.mean(self.ran, 0)
        for i in (0, 1):
            if self.mouse or abs(push[i]) < .99: continue
            go = (now[i] - was[i]) * (1 if push[i] > 0 else -1); v = self.v(i)
            if go < -.3 * v * dt - 4: self.doubt += 1
            elif go > 4: self.doubt = max(0, self.doubt - 1)
            if go > .06 * v * dt and go > 3 and (not self.speeds[i] or go > .5 * self.speed[i] * dt): self.speeds[i] = (self.speeds[i] + [go / dt])[-9:]; self.speed[i] = float(np.percentile(self.speeds[i], 60))
            elif len(self.speeds[i]) > 2 and go < .15 * v * dt: (self.hi if push[i] > 0 else self.lo)[i] = float(now[i]); self.bump[i, push[i] > 0] = self.eye.t
        for (i, far), t in list(self.bump.items()):
            if self.eye.t - t > 45: del self.bump[i, far]; (self.hi if far else self.lo).pop(i, None)
        for i in (0, 1):
            if i in self.lo: self.lo[i] = min(self.lo[i], float(now[i]))
            if i in self.hi: self.hi[i] = max(self.hi[i], float(now[i]))

    # ---- what will be where
    def deaf(self, was, now):
        """We push and push, both ways, and it stays exactly where it is: that is not us."""
        p = np.mean(self.ran, 0)
        if np.abs(now - was).max() > 2: self.numb = set()
        else: self.numb |= {(i, p[i] > 0) for i in (0, 1) if abs(p[i]) > .9}
        return any((i, True) in self.numb and (i, False) in self.numb for i in (0, 1))
    def ground(self, dt):
        """How fast the solid things go by, from the shift between the last two pictures of them."""
        a, b = self.solid_was, self.solid; self.solid_was = b
        if a is None or b is None or a.shape != b.shape: return
        g = cv2.resize(cv2.cvtColor(self.im, cv2.COLOR_BGR2GRAY), (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32); was, self.gray_was = getattr(self, "gray_was", None), g
        if was is None or was.shape != g.shape: return
        (dx, dy), r = cv2.phaseCorrelate((a * was).astype(np.float32), (b * g).astype(np.float32))
        if r > .15: v = np.array([dx, dy]) * 4 * self.k / dt; self.sv = v if np.abs(v - self.sv).max() > .3 * np.abs(self.sv).max() + 10 else .5 * v + .5 * self.sv
    def paths(self, os):
        """Where each thing will be every tenth of a second for three seconds: things, times, (x, y)."""
        P, V = np.array([(o.x, o.y) for o in os], float), np.array([(o.vx, o.vy) for o in os], float); T = H * np.arange(FAR); out = P[:, None] + V[:, None] * T[None, :, None]
        foe = np.array([o.kind == "foe" and o.age > 0 for o in os])
        if foe.any():
            at, v, base = P[foe], V[foe], np.zeros((int(foe.sum()), 0, 2)); steps = [at[:, None]]
            for lap in range(2):                                 # follow the path of those before it, and from its end on once more
                g = self.ask(at, v); q = at[:, None] + np.where(np.isnan(g), np.nan, g); row = []; last, lv = at, v
                for n in range(8):
                    nxt = np.where(np.isnan(q[:, n]), last + lv * .2, q[:, n]); lv = np.where(np.isnan(q[:, n]), lv, (nxt - last) / .2); last = nxt; row.append(nxt)
                steps.append(np.stack(row, 1)); at, v = last, lv
            S = np.concatenate(steps, 1); t = T / .2; i = np.minimum(t.astype(int), S.shape[1] - 2); f = (t - i)[None, :, None]; out[foe] = S[:, i] * (1 - f) + S[:, i + 1] * f
        return out

    # ---- the plan
    def decide(self, me, foes, shots, gifts):
        bx = self.box(); W, H_ = self.wide; size = self.size; f = self.unit(); ia = 0 if f[0] else 1; start = self.clip(me + self.moved(self.plan)); free = self.ax and self.ay; T = LOOK + H * np.arange(1, K + 1); grid = []; at0 = []
        for i, on in ((0, self.ax), (1, self.ay)):
            if not on: grid.append(np.array([start[i]])); at0.append(0); continue
            g = max(4.0, self.v(i) * H); lo, hi = self.lo.get(i, bx[i] + size[i] / 2), self.hi.get(i, bx[2 + i] - size[i] / 2)
            if free and i == ia: near, far = (lo, lo + .5 * (hi - lo)) if f[i] > 0 else (hi - .5 * (hi - lo), hi); lo, hi = min(near, start[i]), max(far, start[i])
            a, b = int(max(0, start[i] - lo) / g + .01), int(max(0, hi - start[i]) / g + .01); grid.append(start[i] + g * np.arange(-a, b + 1)); at0.append(a)
        X, Y = grid; cost = np.zeros((K, len(X), len(Y))); idx = 2 + np.arange(1, K + 1); fp = self.paths(foes) if foes else np.zeros((0, FAR, 2))
        danger = [(o, p) for o, p in zip(foes, fp)]; sp = self.paths(shots) if shots else np.zeros((0, FAR, 2)); danger += [(o, p) for o, p in zip(shots, sp)]
        if danger:
            C = np.stack([p[idx] for _, p in danger], 1); wt = np.array([self.threat(o) for o, _ in danger]); o_w = np.array([(o.w, o.h) for o, _ in danger]); v = np.abs(np.stack([np.gradient(p, H, axis=0)[idx] for _, p in danger], 1)); shy = np.array([.25 if o.kind == "foe" else .1 for o, _ in danger]) * max(size); soft = (3 + 8 * (T - LOOK))[:, None, None] + shy[None, :, None]
            def over(P, i): half = (.8 * o_w[:, i] + .8 * size[i]) / 2 + v[:, :, i] * H / 2 + 2; return np.clip((half[:, :, None] + soft - np.abs(P[None, None] - C[:, :, i, None])) / soft, 0, 1)
            A, B = over(X, 0), over(Y, 1); A = np.where(A >= 1, 1, .3 * A * A); B = np.where(B >= 1, 1, .5 * B); cost += HIT * np.minimum(1.5, np.matmul((A * wt[None, :, None]).transpose(0, 2, 1), B)) / 2.5
        if self.solid is not None: cost += HIT / 2.5 * self.blocked(X, Y, T)
        S = X if ia == 1 else Y; gain, press = self.chances(me, foes, fp, S, ia, f); gain, press = (gain[:, :, None], press[:, :, None]) if ia == 1 else (gain[:, None], press[:, None]); cost += H * (press - 3 * gain)
        for o in gifts:
            C = np.array([(o.x + o.vx * t, o.y + o.vy * t) for t in T]); near = np.clip(1 - np.abs(X[None] - C[:, :1]) / (.4 * W), 0, 1)[:, :, None] * np.clip(1 - np.abs(Y[None] - C[:, 1:]) / (.4 * W), 0, 1)[:, None]; touch = (np.abs(X[None] - C[:, :1]) < .5 * (size[0] + o.w))[:, :, None] & (np.abs(Y[None] - C[:, 1:]) < .5 * (size[1] + o.h))[:, None]; cost -= H * (2.5 * near ** 2 + 25 * touch)
        A_ = X if ia == 0 else Y; L = (W, H_)[ia]; home = bx[ia] + .2 * L if f[ia] > 0 else bx[2 + ia] - .2 * L; home = min(max(home, self.lo.get(ia, home)), self.hi.get(ia, home)); a_cost = np.abs(A_ - home) / (.2 * L) if free else np.zeros(len(A_)); mid = (bx[1 - ia] + bx[3 - ia]) / 2
        s_cost = 1.2 * (np.abs(S - mid) / (.5 * (W, H_)[1 - ia])) ** 2; cost += H * ((a_cost[:, None] + s_cost[None]) if ia == 0 else (s_cost[:, None] + a_cost[None]))[None]
        moves = [(a, b) for a in ((0, -1, 1) if self.ax else (0,)) for b in ((0, -1, 1) if self.ay else (0,))]; V = 4 * cost[-1]; best = np.zeros((K, *V.shape), np.int8); n, m = V.shape
        for k in range(K - 1, -1, -1):
            U = np.full((n + 2, m + 2), 1e6); U[1:-1, 1:-1] = V + cost[k]; Q = np.stack([U[1 + a:n + 1 + a, 1 + b:m + 1 + b] + .004 * (abs(a) + abs(b)) for a, b in moves]); best[k] = Q.argmin(0); V = Q.min(0)
        i, j = at0; out = []; self.path = []
        for k in range(K): a, b = moves[int(best[k, i, j])]; i += a; j += b; out += [(a, b)] * 2; self.path.append((X[i], Y[j]))
        self.risk = float(V[at0[0], at0[1]]); return out[:4]
    def threat(self, o):
        """How sure we are that touching this hurts. One that flickers keeps the worst it has shown."""
        o.risk = max(.93 * o.risk, self.judge(o)); return o.risk
    def judge(self, o):
        if o.kind != "foe":
            n, l = self.near[o.tone], self.luck[o.tone]; q = float(np.clip((n + 1.5) / (2 * l + 1) - .6, 0, 1))
            if self.time[1] > 2: rate = (self.births[:, o.tone] + (.5, .1)) / (self.time + 1); q = float(np.clip(1.2 - 1.6 * rate[1] / rate[0], 0, 1))
            return q if o.age < 3 or self.speed_of(o) > .05 * self.eye.W else .1
        return 1.0 if o.age or not o.small else .5
    def blocked(self, X, Y, T):
        """The map of solid things, grown by our own size and moved along with the ground."""
        q = 4 * self.k; w, h = self.size; m = cv2.dilate((self.solid > .4).astype(np.float32), np.ones((int(.7 * h / q) | 1, int(.7 * w / q) | 1), np.uint8)); m = np.maximum(m, .3 * cv2.dilate(m, np.ones((5, 7), np.uint8))); out = np.zeros((len(T), len(X), len(Y)))
        for k, t in enumerate(T):
            x, y = ((X - self.sv[0] * t) / q).astype(int), ((Y - self.sv[1] * t) / q).astype(int); ok = ((x >= 0) & (x < m.shape[1]))[:, None] & ((y >= 0) & (y < m.shape[0]))[None]; out[k] = np.where(ok, m[np.clip(y, 0, m.shape[0] - 1)][:, np.clip(x, 0, m.shape[1] - 1)].T, 0)
        return out
    def chances(self, me, foes, fp, S, ia, f):
        """For each moment and line: what a shot fired then would hit, and how much we stand right before a gun."""
        gain, press = np.zeros((K, len(S))), np.zeros((K, len(S))); sg = f[ia]; a0 = me[ia] * sg; t = H * np.arange(FAR); v = self.shot_speed(); D = self.wide[ia]; bx = self.box()
        live = [(o, p) for o, p in zip(foes, fp) if o.still < 10 and o.age]
        if live:
            A = np.stack([p[:, ia] for _, p in live]) * sg; C = np.stack([p[:, 1 - ia] for _, p in live]); w = np.array([(o.w, o.h)[1 - ia] for o, _ in live]); hp = [min(6, o.hit) for o, _ in live]
            for k in range(K):
                s = 2 + k + 1; fly = a0 + v * (t[s:] - t[s])[None] >= A[:, s:]; ok = fly.any(1) & (A[:, s] > a0); j = np.where(ok, fly.argmax(1), 0) + s; c = C[np.arange(len(live)), j]; e = A[np.arange(len(live)), j] * sg; inside = (c > bx[1 - ia]) & (c < bx[3 - ia]) & (e > bx[ia]) & (e < bx[2 + ia])
                hit = np.clip(1.2 - ((S[None] - c[:, None]) / (w[:, None] / 2 + 3)) ** 2, 0, 1) * (ok & inside)[:, None]; gain[k] = np.minimum(1.6, hit.max(0) + .2 * hit.sum(0))
                da = A[:, s] - a0; close = np.clip(1 - np.abs(da) / (.3 * self.their_speed() + .12 * D), 0, 1); near = np.clip(1.3 - np.abs(S[None] - C[:, s, None]) / (.5 * w[:, None] + .5 * self.size[1 - ia]), 0, 1); press[k] = 12 * np.minimum(1.5, (close[:, None] * near).sum(0))
        if self.solid is not None:                                # a boss, or ground: worth a shot when it stays where it is
            slow = np.abs(self.sv).max() < .08 * self.eye.W; prof = (self.solid.max(0) if ia == 1 else self.solid.max(1)) > .4; j = np.clip((S / (4 * self.k)).astype(int), 0, len(prof) - 1)
            if slow: gain += .8 * prof[j][None] * (gain < .1)
        return gain, press

    # ---- one reply
    @property
    def lost(self): return self.miss > 25
    @property
    def lost_long(self): return self.miss > 45 and (self.miss % 60 > 44)
    def game_over(self): self.miss = max(self.miss, 6); self.things, self.gone, self.solid_was = [], [], None
    def step(self):
        e = self.eye; dt = max(.05, min(.6, e.t - self.t0)) if self.t0 is not None else .2; self.t0 = e.t; self.ran = self.running
        if e.prev is not None and not e.diff.any():
            self.frozen += 1; self.why = "the picture stands still"; self.running = self.plan; self.plan = self.wiggle(); return self.keys(self.plan)
        self.frozen = 0; new = self.find(); self.note_changes(); self.match(new, dt); self.ground(dt); was = self.me; seen = self.mine(dt)
        if seen is not None:
            if self.miss == 0 and was is not None and self.found_at < e.t: self.learn(was, seen, dt); self.doubt += 9 * self.deaf(was, seen)
            self.me, self.miss = np.array(seen, float), 0
            if self.mouse: self.beside()
        else:
            self.miss += 1
            if self.miss == 3: [self.remember(o) for t, o in self.taken if e.t - t < 1.3]; self.taken = []      # that present cost us a life
        if self.doubt > 4: self.reset_ship(); self.things = []
        if self.me is None or self.miss > 4:
            self.why = "looking for my ship"; self.running, self.plan = self.plan, self.wiggle(); return self.keys(self.plan)
        me = self.me = self.me if self.miss == 0 else self.clip(self.me + self.moved(self.ran)); w, h = self.size
        apart = lambda o: max(abs(o.x - me[0]) - .5 * (w + o.w), abs(o.y - me[1]) - .5 * (h + o.h))
        for o in self.things:                                     # flames and shields sit on us. What came from elsewhere never becomes a part of us
            near = apart(o) < .1 * min(w, h)
            if not near and (o.age or apart(o) > .5 * max(w, h)): o.alien = True
            if self.miss == 0 and abs(o.x - me[0]) < .3 * w and abs(o.y - me[1]) < .3 * h and .4 < o.w * o.h / (w * h) < 3: o.alien = False      # right where our picture was found
            if near and not o.alien and o.kind != "ours" or o.kind == "me" and near: o.kind = "me"
            elif o.kind == "me": o.kind = "speck" if o.small else "foe"
        self.lines = (self.lines + [float(me[1 if self.unit()[0] else 0])])[-8:]
        for o in self.things:
            if o.gift and max(abs(o.x - me[0]) - .5 * (w + o.w), abs(o.y - me[1]) - .5 * (h + o.h)) < .1 * w: self.taken = (self.taken + [(e.t, o)])[-4:]
        rest = [o for o in self.things if o.kind != "me" and o.still < 6]; gifts = [o for o in rest if o.gift]; foes = [o for o in rest if o.kind == "foe" and not o.gift and not o.small][:70]
        shots = [o for o in rest + self.gone if o.kind in ("theirs", "speck") and self.threat(o) > .25][:90]
        many = [o for o in foes if o.age > 1 and self.speed_of(o) > .03 * e.W]
        if len(many) >= 3:                                       # several alike: this is what one enemy looks like
            q = np.array([(o.w, o.h, *o.col) for o in many]); d = np.abs(q[:, None] - q[None]); kin = ((d[..., :2] < 4 + .15 * q[:, None, :2]).all(2) & (d[..., 2:] < 35).all(2)).sum(1)
            if kin.max() >= 3: i = int(kin.argmax()); self.sizes = (self.sizes + [max(q[i, 0], q[i, 1])] * 2)[-60:]; self.paint = q[i, 2:]
        if e.t - self.found_at < .9 and not self.known: self.why = "standing still to see myself"; self.running, self.plan = self.plan, [(0, 0)] * 4; return self.keys(self.plan)
        self.known = True; plan = self.decide(me, foes, shots, gifts); self.running, self.plan = self.plan, plan; self.seen = foes, shots, gifts
        self.why = f"{len(foes)} enemies, {len(shots)} shots, {len(gifts)} presents" + (", ground" if self.solid is not None else ""); return self.keys(plan)
    def wiggle(self):
        """Push one way, then the other, and see what follows."""
        self.probe += 1; q = self.probe % 12; i = q // 6; d = 1 if q % 6 < 3 else -1; i = i if self.ax and self.ay else 0 if self.ax else 1; return [(d, 0) if i == 0 else (0, d)] * 4
    def keys(self, plan):
        b, p = self.b.dirs, self.prog(); on = lambda n: self.fire if n < 3 else None
        if self.mouse: return self.point(plan, p, on)
        for n, (x, y) in enumerate(plan): p.hold([b.get("right" if x > 0 else "left") if x else None, b.get("down" if y > 0 else "up") if y else None, on(n)], 50)
        return p
    def point(self, plan, p, on):
        """The ship goes to the pointer: put it where we want to be in a moment. Some games keep the ship a little beside it."""
        x0, y0, x1, y1 = self.box(); now = np.array(self.a.cursor or ((x0 + x1) / 2, (y0 + y1) / 2), float); step = .05 * np.array([self.v(0), self.v(1)])
        if self.me is None or self.miss > 4: at = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) + (self.probe % 3 - 1.5) * 4 * step * plan[0]      # to and fro through the middle
        else: at = self.clip(self.me + self.moved(self.running)) - (self.offset if self.offset is not None else 0)
        for n, d in enumerate(plan):
            at = at + step * d; q = np.clip(at, (x0 + 2, y0 + 2), (x1 - 3, y1 - 3)); q = [q[0] if self.ax else now[0], q[1] if self.ay else now[1]]; p.hold([on(n)], 50, q)
        return p
    def beside(self):
        """How far the ship stands from the pointer once it has arrived."""
        c = self.a.cursor
        if c is None or self.me is None: return
        self.gaps = (getattr(self, "gaps", []) + [self.me - np.array(c, float)])[-40:]
        if len(self.gaps) >= 6: self.offset = np.median(self.gaps, 0)
    def marks(self):
        c = {"foe": (0, 255, 0), "theirs": (0, 0, 255), "ours": (255, 255, 0), "me": (255, 0, 255), "speck": (120, 120, 120), "puff": (0, 160, 255)}; return [(o.x, o.y, c.get(o.kind, (255, 255, 255))) for o in self.things]
