"""Games where our ship moves along one side and shoots across: rows above us, or a side-scroller with enemies from the right.

Everything is measured from the picture while we play:
  who we are      the thing that moves the way we push. After that its look and its line are known
  what is what    small things that leave our ship are our shots, small things that leave an enemy are theirs, tiny things that come from
                  nowhere are stars. Bigger moving things are targets
  how it moves    many targets that shift together are one formation: it turns at the same two edges every time, often stepping closer
Then a plan for the next two seconds: on a grid of time and place, the cheapest path that stays clear of everything that will be there and
spends its time where a shot fired now will meet a target when it arrives.

Places are (side, ahead): "ahead" is the direction we shoot in, "side" is across it, so one plan serves every orientation.
"""
import re
import cv2, numpy as np
from skills import Skill

LOOK = .2                                                       # seconds between a picture and the moment our answer to it starts
SMALL, HIT_COST = .5, 60.0                                     # a bullet is under half our size. One hit costs as much as this many kills

class Thing:
    __slots__ = ("s", "a", "w", "d", "area", "col", "vs", "va", "age", "kind", "seen", "born", "still", "resp", "sure", "near", "us", "ua", "cs", "ca", "ends", "alone")
    def __init__(o, s, a, w, d, area, col): o.s, o.a, o.w, o.d, o.area, o.col = s, a, w, d, area, col; o.vs = o.va = o.us = o.ua = o.cs = o.ca = 0.0; o.age, o.kind, o.seen, o.born, o.still, o.resp, o.sure, o.near, o.ends, o.alone = 0, "", 0, (s, a), 0, (0, 0), False, False, (True, True), False

def hue(c):
    """A rough name for a colour: grey, or one of six hues."""
    b, g, r = (float(v) for v in c); hi, lo = max(b, g, r), min(b, g, r)
    if hi - lo < .3 * hi + 12: return "grey"
    h = (g - b) / (hi - lo) if hi == r else 2 + (b - r) / (hi - lo) if hi == g else 4 + (r - g) / (hi - lo)
    return int(round(h % 6)) % 6

class Gunship(Skill):
    name = "shooter"
    def __init__(self, a):
        super().__init__(a); b = self.b; low = b.text.lower(); d = set(b.dirs)
        self.fire = b.fire or b.act or "Space"; self.free = {"up", "down"} <= d and {"left", "right"} <= d
        self.face = None                                          # which way we shoot. Known from the keys, the words or, later, our own shots
        if self.free: self.face = "right" if re.search(r"side[- ]?scroll|left to right|from the right|horizontal", low) else "up" if re.search(r"vertical|from (?:above|the top)|upwards?|bottom", low) else None
        self.shot_v, self.shot_look, self.shot_n, self.bomb_v = None, None, [], []       # speed of our shots and of theirs
        self.speed, self.speeds = None, []; self.lo, self.hi, self.bump = {}, {}, {}
        self.plan = [(0, 0)] * 4; self.running = [(0, 0)] * 4      # what we chose last time, and what was running before that
        self.near, self.far, self.drift = {}, {}, []; self.turn = {-1: None, 1: None}; self.step_a = self.step_t = 0.0; self.form = None; self.slide = []
        self.look_w = None; self.faces = {}; self.things, self.me, self.miss, self.t0, self.trail = [], None, 5, None, []; self.unit = {}; self.tapping, self.tried, self.fired = 0, [0, 0], [0, 0]; self.probe = self.doubt = self.frozen = 0; self.gone = None

    # ---- seeing
    def frame(self):
        """Side and ahead for a place on screen, and the length of both ways."""
        e = self.eye; return (e.W, e.H) if self.face in ("up", "down", None) else (e.H, e.W)
    def turned(self, x, y):
        f = self.face or "up"; e = self.eye
        return (x, e.H - y) if f == "up" else (x, y) if f == "down" else (y, x) if f == "right" else (y, e.W - x)
    def screen(self, s, a):
        f = self.face or "up"; e = self.eye
        return (s, e.H - a) if f == "up" else (s, a) if f == "down" else (a, s) if f == "right" else (e.W - a, s)

    def find(self):
        """Every separate thing in the picture, at up to 1000 pixels wide so that thin bullets survive."""
        e = self.eye; k = max(1, int(np.ceil(e.W / 1000))); im = self.im = e.full if k == 1 else cv2.resize(e.full, (e.W // k, e.H // k), interpolation=cv2.INTER_AREA)
        q = (im[::3, ::3] >> 4).astype(np.int32); c = np.bincount(((q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]).ravel(), minlength=4096); i = int(c.argmax())
        if c[i] > .4 * q[..., 0].size: diff = cv2.absdiff(im, (*((i >> z & 15) * 16.0 + 8 for z in (8, 4, 0)), 0.0))
        else:                                                     # a painted background: what is small stands out from its surroundings
            q = cv2.resize(im, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv2.INTER_AREA); q = cv2.medianBlur(q, 21); diff = cv2.absdiff(im, cv2.resize(q, (im.shape[1], im.shape[0])))
        b, g, r = cv2.split(diff); d = cv2.max(cv2.max(b, g), r); m = (d > 45).astype(np.uint8); self.k = k; self.soft = cv2.blur(im, (3, 3))
        n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=4); out = []; H, W = m.shape; self.big = []
        order = [int(i) for i in np.argsort(-st[1:, 4])[:260] + 1]
        for i in order:
            x, y, w, h, area = (int(v) for v in st[i])
            if w > .3 * W or h > .4 * H: self.big.append((x * k, y * k, w * k, h * k))
            if area < 3: break
            if w > 12 and h > 5 and (w > 1.5 * h or h > 1.5 * w or w * h > 1200):       # neighbours in a tight row may touch: look again at their brighter cores
                c = lab[y:y + h, x:x + w] == i; q = d[y:y + h, x:x + w]; lim = .62 * float(np.percentile(q[c], 75)); m2 = (c & (q > lim)).astype(np.uint8)
                n2, l2, s2, _ = cv2.connectedComponentsWithStats(m2, connectivity=4); parts = [s for s in s2[1:] if s[4] >= 12]
                if len(parts) > 1 and len(parts) < 60 and sum(p[4] for p in parts) > .5 * area and min(p[3] for p in parts) > .6 * max(p[3] for p in parts):
                    for p in parts: out.append(self.thing(x + p[0], y + p[1], p[2], p[3], p[4]))
                    continue
            if h > .4 * H or w > .3 * W and not (h < .08 * H and w < .85 * W and area > .7 * w * h): continue
            out.append(self.thing(x, y, w, h, area))
        return out
    def cut(self, new):
        """Targets of a tight row may touch and look like one long bar: cut it by the usual size of one."""
        seen = [o for o in self.things if o.kind == "foe" and o.still < 8]      # not the writing on the screen
        if len(seen) < 4: return new
        d = sorted(o.d for o in seen)[len(seen) // 2]; rows = [o for o in seen if .75 * d < o.d < 1.35 * d and all(o.ends)]; key = round(d / 4)
        if len(rows) > 11 and self.form and self.miss == 0: w = sorted(o.w for o in rows)[len(rows) // 4]; self.unit[key] = min(self.unit.get(key, 1e9), max(w, .7 * d))
        one = min(self.unit.get(key, 1e9), 2 * d); out = []
        for o in new:
            ours = self.look_w and abs(o.w - self.look_w[0]) < 3 and abs(o.d - self.look_w[1]) < 3 and float(np.abs(o.col - self.look_w[2]).max()) < 40
            n = round(o.w / one) if not ours and o.w > 1.55 * one and .75 * d < o.d < 1.35 * d else 1
            if n < 2: out.append(o); continue
            for i in range(n): q = Thing(o.s - o.w / 2 + (i + .5) * o.w / n, o.a, o.w / n, o.d, o.area / n, o.col); q.ends = (i == 0, i == n - 1); out.append(q)
        return out
    def thing(self, x, y, w, h, area):
        k = self.k; c = self.soft[int(y + h / 2), int(x + w / 2)].astype(np.float32)
        s, a = self.turned((x + w / 2) * k, (y + h / 2) * k); w, h = w * k, h * k
        return Thing(s, a, w if self.face in ("up", "down", None) else h, h if self.face in ("up", "down", None) else w, area * k * k, c)

    # ---- following things from picture to picture
    def match(self, new, dt):
        old = [*self.things, *self.ghosts]; L, D = self.frame(); me = self.me; size = max(me.w, me.d) if me else .03 * L
        small = lambda o: max(o.w, o.d) < SMALL * size
        if old and new:
            go = [dt if self.look_w or small(o) else 0 for o in old]; free = [(self.form is None or o.alone) and o.kind == "foe" and o.age > 1 for o in old]; P = np.array([(o.s + (o.us + o.cs * dt) * t, o.a + (o.ua + o.ca * dt) * t, o.w, o.d) if f else (o.s + o.vs * t, o.a + o.va * t, o.w, o.d) for o, t, f in zip(old, go, free)]); Q = np.array([(o.s, o.a, o.w, o.d) for o in new])
            C0 = np.array([o.col for o in old]); C1 = np.array([o.col for o in new])
            ds, da = Q[:, None, 0] - P[None, :, 0], Q[:, None, 1] - P[None, :, 1]; dist = np.abs(ds) + np.abs(da)
            fresh = np.array([o.age == 0 for o in old]); v = np.array([abs(o.vs) + abs(o.va) for o in old])
            gate = np.where(fresh, [.5 * D * dt if o.near else .035 * L + .1 * size if small(o) else (.3 if o.vs or o.va else .6) * L * dt + .1 * size for o in old], 5 + .25 * v * dt + np.where(free, .5, .15) * size)
            if not self.look_w: gate = np.where(np.array(go) == 0, .6 * L * dt, gate)      # one of these is us, and we may turn round at any moment
            first = np.array([o.kind == "ours" and o.age == 0 and self.shot_v is None for o in old])      # our very first shots: they may go any speed, but straight ahead
            straight = (np.abs(ds) < 5) & (da > 3) & (da < .4 * D)
            dist = np.where(first[None], np.where(straight, .02 * da, 1e9), dist); gate = np.where(first, 1e8, gate)
            # a column of enemies comes in one by one, and each soon stands where the one before it stood: what just came in at the rim has gone further in
            rim = lambda X: np.minimum(np.minimum(X[:, 0], L - X[:, 0]), np.minimum(X[:, 1], D - X[:, 1])); entered = fresh & np.array([not o.vs and not o.va and not small(o) for o in old]) & (rim(P) < 1.5 * size)
            if self.look_w: dist = np.where(entered[None] & (dist < gate[None]), np.maximum(0, gate[None] - (rim(Q)[:, None] - rim(P)[None])) * .9, dist)
            odd = np.abs(Q[:, None, 2:] - P[None, :, 2:]).max(2) > 5 + .5 * np.maximum(Q[:, None, 2:], P[None, :, 2:]).max(2)
            paint = np.abs(C1[:, None] - C0[None]).max(2); odd |= (paint > 110) & (gate[None] > .1 * L * dt) & (Q[:, None, 2:].max(2) < SMALL * size); cost = dist + (.08 if self.look_w else .4) * paint + 1e6 * odd; cost = np.where((dist > gate[None]) | odd, 1e9, cost)
            i, j = np.nonzero(cost < 1e8); taken_i, taken_j = set(), set()
            for q in np.argsort(cost[i, j], kind="stable"):
                a, b = int(i[q]), int(j[q])
                if a in taken_i or b in taken_j: continue
                taken_i.add(a); taken_j.add(b); self.join(new[a], old[b], dt)
        targets = [o for o in old if o.kind == "foe"]; T = np.array([(o.s, o.a) for o in targets]) if targets else np.zeros((0, 2)); reach = 1.6 * (np.median([max(o.w, o.d) for o in targets]) if targets else 1)
        for o in new:
            if o.age: continue
            if not small(o):                                       # it probably does what others of its look do, and stands still where something stood still
                for q in old:
                    if q.still >= 8 and abs(q.s - o.s) < (q.w + o.w) / 2 and abs(q.a - o.a) < (q.d + o.d) / 2 and not small(q): o.still = 8; break
                like = [q for q in targets if q.age and q.still < 8 and abs(q.w - o.w) + abs(q.d - o.d) < .5 * size and float(np.abs(q.col - o.col).max()) < 60 and abs(q.s - o.s) + abs(q.a - o.a) < .3 * L] if not o.still and self.look_w else []
                if like: q = min(like, key=lambda q: abs(q.s - o.s) + abs(q.a - o.a)); o.vs, o.va = q.vs, q.va
                continue
            by = me and self.miss == 0 and abs(o.s - me.s) < me.w * .5 + abs(self.moved) + 4 and 0 < o.a - me.a < (self.shot_v * dt * 1.15 if self.shot_v else .3 * D) + me.d
            close = len(T) and float(np.abs(T - (o.s, o.a)).sum(1).min()) < reach + 1.2 * self.bomb_speed() * dt
            look = self.shot_look; unlike = look is not None and (abs(o.w - look[0]) > 3 or abs(o.d - look[1]) > 3 + .3 * look[1] or float(np.abs(o.col - look[2]).max()) > 70)
            if by and not (close and (not self.shot_v or unlike)): o.kind = "ours"; o.va = self.shot_v or 0; self.fired[self.tapping] += 1
            elif close: o.near = True; o.kind = "theirs"; o.va = -self.bomb_speed()
            elif look is not None and abs(o.w - look[0]) <= 2 and abs(o.d - look[1]) <= 2 and float(np.abs(o.col - look[2]).max()) < 40: o.kind = "ours"; o.va = self.shot_v      # lost from sight for a while
            else: k = hue(o.col); self.far[k] = self.far.get(k, 0) + 1
        kept = [o for o in old if o not in self.joined and o.seen < 2 and o.kind in ("theirs", "ours") and o.age] if old else []       # hidden for a moment
        for o in kept: o.seen += 1; o.s += o.vs * dt; o.a += o.va * dt
        self.things = new; self.ghosts = kept
        usual = float(np.median(self.drift)) if self.drift else 0
        for o in new:
            if o.kind == "ours": continue
            if small(o):
                k = hue(o.col); star = self.far.get(k, 0) >= 5 and self.far.get(k, 0) > 3 * self.near.get(k, 0); v = abs(o.vs) + abs(o.va)
                if star and o.age > 1: self.drift = (self.drift + [v])[-60:]
                quick = o.age > 0 and v > max(2.2 * usual, .08 * D)
                if o.age == 2 and o.near and v > 1.6 * usual: self.near[k] = self.near.get(k, 0) + 1
                o.kind = "star" if star and not (quick and o.va < 0) else "theirs"
            else: o.kind = "foe" if o.age or len(targets) > 3 else "new"

    joined, ghosts, moved = (), (), 0.0
    def join(self, n, o, dt):
        gap = dt; vs, va = ((n.s - o.s) / gap, (n.a - o.a) / gap) if not o.seen else (o.vs, o.va); n.age, n.kind, n.born, n.resp, n.near = o.age + 1, o.kind, o.born, o.resp, o.near
        n.us, n.ua = vs, va                                          # and how its path bends
        if o.age > 1: n.cs, n.ca = (float(np.clip((v - u) / gap, -900, 900)) for v, u in ((vs, o.us), (va, o.ua)))
        k = 1.0 if o.age < 2 else .5
        if abs(vs - o.vs) + abs(va - o.va) > .5 * (abs(o.vs) + abs(o.va)) + 15 and max(n.w, n.d) > 10: k = 1.0        # it turned
        n.vs, n.va = k * vs + (1 - k) * o.vs, k * va + (1 - k) * o.va
        if abs(n.s - n.born[0]) + abs(n.a - n.born[1]) > max(3, .25 * max(n.w, n.d)): n.born, n.still = (n.s, n.a), 0      # moved since we last took note of its place
        else: n.still = o.still + 1
        if n.kind == "ours":
            if va > 0: self.shot_n = (self.shot_n + [va])[-15:]; self.shot_v = float(np.median(self.shot_n)); self.shot_look = (n.w, n.d, n.col)
            else: n.kind = "theirs"
        elif n.kind == "theirs" and o.kind == "theirs" and va < -5 and o.age: self.bomb_v = (self.bomb_v + [-va])[-15:]
        self.joined = (*self.joined, o)
    def bomb_speed(self): return sorted(self.bomb_v)[len(self.bomb_v) // 2] if self.bomb_v else .15 * self.frame()[1]

    # ---- finding ourselves
    def mine(self, dt):
        """Our ship is the thing that goes where we push it. Later it is the thing of that look, near where it should be."""
        ran = np.mean(self.ran, 0); push = float(ran[0]); L, D = self.frame(); v = self.speed or .2 * L
        if self.look_w:
            w, d, col, line = self.look_w; p = (self.me.s + self.moved_by(self.ran), self.me.a + (ran[1] * v * dt if self.free else 0)); best = None
            for o in self.things:
                if abs(o.w - w) > 3 + .3 * w or abs(o.d - d) > 3 + .3 * d or float(np.abs(o.col - col).max()) > 70: continue
                if not self.free and abs(o.a - line) > 4 + .3 * d: continue
                far = abs(o.s - p[0]) + abs(o.a - p[1])
                if self.miss < 3 and far > 12 + .5 * w + .6 * v * dt: continue
                if best is None or far < best[0]: best = (far, o)
            if best: return best[1]
            if self.miss < 10: return self.by_picture(p) if self.miss < 5 else None      # gone for longer: we may have got it wrong, so look for what follows our pushes too
        for o in self.things:
            if not o.age: continue
            along, (l, r) = o.vs * push, o.resp                    # how often it went left when pushed left, and right when pushed right
            if abs(push) > .7: go = along > .03 * L; l, r = (0, 0) if along < -.03 * L else (l + (go and push < 0), r + (go and push > 0))
            elif abs(push) < .1 and abs(o.vs) > .03 * L: l, r = 0, 0
            o.resp = l, r
        c = [o for o in self.things if min(o.resp) >= 1 and sum(o.resp) >= 3 and max(o.w, o.d) > .012 * L and (self.free or min(o.a, D - o.a) < .4 * D)]
        if not c: return None
        o = max(c, key=lambda o: min(6, sum(o.resp)) + .5 * (abs(o.va) < 5) + .3 * min(1, o.area / (.001 * L * D)))
        x, y = self.screen(o.s, o.a); e = self.eye; old = self.face
        if self.face is None or not self.free:
            if self.free: self.face = "right" if x < .3 * e.W else "up"
            elif self.b.axis == "y": self.face = "right" if x < .5 * e.W else "left"
            else: self.face = "up" if y > .5 * e.H else "down"
        if (old or "up") != self.face:                             # everything was measured the other way round: start again
            self.restart_measuring(); return None
        self.look_w = (o.w, o.d, o.col, o.a); return o
    def restart_measuring(self): self.things, self.ghosts, self.me, self.look_w, self.plan, self.running = [], [], None, None, [(0, 0)] * 4, [(0, 0)] * 4; self.miss = 5; self.near, self.far = {}, {}
    def by_picture(self, p):
        """Something touches or covers our ship: search for its picture close to where it should be."""
        if getattr(self, "face_im", None) is None: return None
        k = self.k; x, y = self.screen(*p); h, w = self.face_im.shape[:2]; r = int(10 + .4 * w); x0, y0 = int(max(0, x / k - w / 2 - r)), int(max(0, y / k - h / 2 - r)); area = self.im[y0:y0 + h + 2 * r, x0:x0 + w + 2 * r]
        if area.shape[0] < h or area.shape[1] < w: return None
        q = cv2.matchTemplate(area, self.face_im, cv2.TM_CCOEFF_NORMED); _, best, _, (i, j) = cv2.minMaxLoc(q)
        if best < .6: return None
        s, a = self.turned((x0 + i + w / 2) * k, (y0 + j + h / 2) * k); o = Thing(s, a if self.free else self.look_w[3], self.look_w[0], self.look_w[1], 1, self.look_w[2]); o.sure = True
        return o
    def moved_by(self, plan): return sum(p[0] for p in plan) * .05 * (self.speed or .2 * self.frame()[0])

    def learn(self, me, old, dt):
        """How fast we go, and where we cannot go any further."""
        L, D = self.frame(); ran = np.mean(self.ran, 0); self.moved = me.s - old.s
        for i, (now, was) in enumerate(((me.s, old.s), (me.a, old.a))):
            d = float(ran[i]); go = (now - was) * (1 if d > 0 else -1)
            if abs(d) < .99: continue
            if go < -.3 * (self.speed or .1 * L) * dt: self.doubt += 1
            elif go > 3: self.doubt = max(0, self.doubt - 1)
            if go > .25 * (self.speed or .1 * L) * dt and go > 3: self.speeds = (self.speeds + [go / dt])[-9:]; self.speed = float(np.median(self.speeds))
            elif len(self.speeds) > 3 and go < .25 * self.speed * dt:
                (self.hi if d > 0 else self.lo)[i] = now; self.bump[i, d > 0] = self.eye.t
        for (i, far), t in list(self.bump.items()):               # a wall may have been a mistake: try it again now and then
            if self.eye.t - t > 15: del self.bump[i, far]; (self.hi if far else self.lo).pop(i, None)
        for i, now in enumerate((me.s, me.a)):
            if i in self.lo: self.lo[i] = min(self.lo[i], now)
            if i in self.hi: self.hi[i] = max(self.hi[i], now)
        if me.sure is False and self.miss == 0:
            w, d, c, line = self.look_w; self.look_w = (.9 * w + .1 * me.w, .9 * d + .1 * me.d, .9 * c + .1 * me.col, me.a if self.free else line); x, y = self.screen(me.s, me.a); k = self.k
            sw, sh = (me.w, me.d) if self.face in ("up", "down") else (me.d, me.w); x0, y0 = int(x / k - sw / k / 2) - 1, int(y / k - sh / k / 2) - 1
            if x0 >= 0 and y0 >= 0: self.face_im = self.im[y0:y0 + int(sh / k) + 2, x0:x0 + int(sw / k) + 2].copy()

    # ---- the formation
    def shift(self, foes, dt):
        """The one shift that carries most targets of the last picture onto targets of this one. The edge of a repeating pattern settles which."""
        L, _ = self.frame(); now = np.array([(o.s + (i - .5) * o.w, o.a, i) for o in foes for i in (0, 1) if o.ends[i]]).reshape(-1, 3); old, self.last_foes = getattr(self, "last_foes", np.zeros((0, 3))), now      # left rims go with left rims, right with right
        if len(foes) < 4 or len(old) < 4: return None
        D = (now[:, None] - old[None]).reshape(-1, 3); D = D[D[:, 2] == 0, :2]; D = D[(np.abs(D[:, 0]) < 1.0 * L * dt) & (np.abs(D[:, 1]) < .5 * L * dt)]
        if not len(D): return None
        q = np.round(D / 2).astype(int); mid = np.abs(q).max(0) + 2; votes = np.zeros(2 * mid + 1, np.float32); np.add.at(votes, tuple((q + mid).T), 1); votes = cv2.blur(votes, (3, 3), borderType=cv2.BORDER_CONSTANT)
        best = (0, None); was = np.array([self.form["v"], 0]) * dt if self.form else np.zeros(2)
        for _ in range(9):
            _, top, _, (j, i) = cv2.minMaxLoc(votes); votes[max(0, i - 2):i + 3, max(0, j - 2):j + 3] = 0
            if top <= 0: break
            near = np.abs(D - (np.array([i, j]) - mid) * 2.0).max(1) < 3.5; n = int(near.sum()); m = D[near].mean(0); s = n - .05 * float(np.abs(m - was).sum())
            if s > best[0]: best = (s, m, n)
        if best[1] is None or best[2] < .65 * min(len(now), len(old)): return None
        return best[1] / dt
    def ranks(self, foes):
        """The targets without those that have left the formation and come down on their own."""
        out = [o for o in foes if o.age and abs(o.ua) > 1.5 * self.form["speed"] + 25] if self.form else []
        if 2 * len(out) > len(foes): out = []                       # all of them came down a step
        for o in out: o.alone = True
        return [o for o in foes if not o.alone]
    def formation(self, foes, dt):
        """Speed along, the two edges where it turns, and how much closer it comes at each turn."""
        L, D = self.frame(); s = self.shift(foes, dt); f = self.form
        if s is None:
            if f and len(foes) < 4 and foes:                          # the last few: follow each one, keep what we know about the edges
                v = float(np.median([o.vs for o in foes])); f["v"] = v if abs(v) > .3 * f["speed"] else f["v"]; f["speed"] = .6 * f["speed"] + .4 * abs(v) if abs(v) > .5 * f["speed"] else f["speed"]
                f["left"], f["right"] = min(o.s for o in foes), max(o.s for o in foes); self.turns(f, v); return f
            self.form = f if foes and self.gone is not None and self.eye.t - self.gone < 1 else None; return self.form
        self.gone = self.eye.t; v, va = float(s[0]), float(s[1]); self.slide = (self.slide + [(abs(v), abs(va))])[-12:]; m = np.mean(self.slide, 0)
        if self.free or m[1] > .6 * m[0] + 2: self.form = None; return None             # they come at us rather than march to and fro
        if f is None: f = self.form = dict(v=v, speed=abs(v), a0=None, down=0.0, side=0)
        f["left"], f["right"] = min(o.s for o in foes), max(o.s for o in foes)
        self.turns(f, v, va, dt)
        if abs(v) > 5 and abs(va) < .3 * abs(v) + 3: f["v"] = v if abs(v - f["v"]) > .3 * abs(v) else .5 * v + .5 * f["v"]; f["speed"] = abs(f["v"]) if abs(v) > .8 * f["speed"] else f["speed"]
        for o in foes: o.vs, o.va = f["v"], 0.0
        return f
    def turns(self, f, v, va=0.0, dt=.2):
        f["dropping"] = va < -5 and abs(va) > .5 * abs(v)
        if va < -3: f["down"] += -va * dt; f["pause"] = f.get("pause", 0) + (dt if abs(v) < .5 * f["speed"] else 0)
        side = (v > 5) - (v < -5)
        if side and f["side"] and side != f["side"]:                # it has just turned
            edge = f["right"] if side < 0 else f["left"]; k = -side; seen = max(f.get("max", edge), edge) if k > 0 else min(f.get("min", edge), edge)
            self.turn[k] = seen; f.pop("max", None); f.pop("min", None)
            if f["down"] > 0: self.step_a = f["down"]; self.step_t = f["down"] / max(20, f["speed"]) if f.get("pause", 0) > 0 else 0.0
            f["down"] = 0.0; f["pause"] = 0
        if side: f["side"] = side
        f["max"], f["min"] = max(f.get("max", -1e9), f["right"]), min(f.get("min", 1e9), f["left"])
    def march(self, T):
        """How far the formation will have moved after each time in T: (side, ahead)."""
        f = self.form; T = np.asarray(T, float); L, D = self.frame(); v = f["speed"]; way = 1 if f["v"] > 0 else -1
        if v < 5: return np.zeros_like(T), np.zeros_like(T)
        hi, lo = self.turn[1], self.turn[-1]; hi = hi if hi is not None else L - lo if lo is not None else self.hi.get(0, L - 8); lo = lo if lo is not None else L - hi
        hi, lo = max(hi, f["right"]), min(lo, f["left"]); span = max(1.0, (hi - lo) - (f["right"] - f["left"])); first = (hi - f["right"] if way > 0 else f["left"] - lo) / v; wait = self.step_t
        if f.get("dropping"):                                        # it is between two runs now
            rest = max(0.0, wait - f["down"] / max(20, v)); way = -way if f["side"] == way and (first < .4 * span / v) else way; S = way * v * np.maximum(0, T - rest); return np.clip(S, lo - f["left"], hi - f["right"]), -np.minimum(T, rest) * v
        S, A = way * v * np.minimum(T, first), np.zeros_like(T); t = T - first; lap = span / v; at = way * v * first
        for _ in range(4):
            if not (t > 0).any(): break
            A = A - self.step_a * np.clip(t / wait if wait > 0 else (t > 0) * 1.0, 0, 1); way = -way; run = np.clip(t - wait, 0, lap); S = np.where(t > 0, at + way * v * run, S); at += way * v * lap; t = t - wait - lap
        return S, A

    # ---- the plan
    def places(self, os, T):
        """Where each thing will be at each time, and how unsure that is for a bending path: tables, things by times."""
        T = np.asarray(T, float); T = T if T.ndim == 2 else np.tile(T, (len(os), 1)); g = lambda k: np.array([getattr(o, k) for o in os])[:, None]
        bent = (np.abs(g("cs")) + np.abs(g("ca")) > 40) & (g("age") > 2) & (g("kind") != "theirs"); bend = .25 * np.minimum(T, 1.2) ** 2; cs, ca = (np.where(bent, g(k), 0) for k in ("cs", "ca"))
        S, A = (g(p) + np.where(bent, g(u) + .1 * c, g(v)) * T + c * bend for p, u, v, c in (("s", "us", "vs", cs), ("a", "ua", "va", ca))); cs, ca = cs * bend, ca * bend
        if self.form is not None:
            m = np.array([o.kind == "foe" and o.still < 8 and not o.alone for o in os])
            if m.any(): ds, da = self.march(T[m].ravel()); S[m] = g("s")[m] + ds.reshape(-1, T.shape[1]); A[m] = g("a")[m] + da.reshape(-1, T.shape[1]); cs[m] = ca[m] = 0
        return S, A, np.abs(cs), np.abs(ca)

    def decide(self, me, foes, threats, blocks):
        L, D = self.frame(); v = self.speed or .2 * L; h = .1 if self.free else .05; K = 16 if self.free else 38; T = LOOK + h * np.arange(1, K + 1); g = v * h
        run = np.sum(self.plan, 0) * .05 * v; lo, hi = self.lo.get(0, me.w / 2), self.hi.get(0, L - me.w / 2); p0 = float(np.clip(me.s + run[0], lo, hi))
        side = p0 + g * np.arange(-int((p0 - lo) / g + .01), int((hi - p0) / g + .01) + 1); i0 = int(round((p0 - side[0]) / g))
        if self.free:
            la, ha = self.lo.get(1, me.d / 2), min(self.hi.get(1, D), .6 * D); q0 = float(np.clip(me.a + run[1], la, max(la, ha))); ahead = q0 + g * np.arange(-int((q0 - la) / g + .01), int((ha - q0) / g + .01) + 1); j0 = int(round((q0 - ahead[0]) / g))
        else: ahead, j0 = np.array([me.a]), 0
        cost = np.zeros((K, len(side), len(ahead)))
        if threats:                                                   # how much each place overlaps each danger, softly at the rim
            S, A, us, ua = self.places(threats, T); vs, va = np.abs([o.vs for o in threats]), np.abs([o.va for o in threats])
            def over(P, C, half, soft): return np.clip((half.T[:, :, None] + soft - np.abs(P[:, None, :] - C.T[:, :, None])) / soft, 0, 1)      # times, things, places
            half_s = us + ((np.array([o.w for o in threats]) + me.w) / 2 + vs * h / 2 + 1)[:, None]; half_a = ua + ((np.array([o.d for o in threats]) + me.d) / 2 + va * h / 2 + 1)[:, None]; loose = np.array([.4 * me.w if o.kind != "theirs" and self.form is None else 0 for o in threats]); soft = (4 + 9 * (T - LOOK))[:, None, None] + loose[None, :, None]
            X = over(np.tile(side, (K, 1)), S, half_s, soft); Y = over(np.tile(ahead, (K, 1)), A, half_a, 6 + loose[None, :, None])
            X = np.where(X >= 1, 1.0, .25 * X * X); cost += HIT_COST * np.minimum(1.5, np.matmul(X.transpose(0, 2, 1), Y)) / max(1, .25 / h)
        gain = self.chances(me, foes, blocks, side, T, h)
        cost -= 3 * h * gain[:, :, None]
        if self.free: home = .18 * D if self.face in ("right", "left") else .15 * D; cost += .15 * h * (np.abs(ahead - home) / (.2 * D))[None, None] + .1 * h * (np.abs(side - L / 2) / L)[None, :, None]
        # backwards through time: the value of each place is its own cost plus the best that can follow
        late = gain[-6:].mean(0); end = (late[None] - 1.2 * np.abs(side[:, None] - side[None]) / v).max(1); V = np.repeat(-2.0 * end[:, None], len(ahead), 1); moves = [(0, 0), (-1, 0), (1, 0)] + ([(0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] if self.free else [])
        best = np.zeros((K, *V.shape), np.int8); n, m = V.shape
        for k in range(K - 1, -1, -1):
            U = np.full((n + 2, m + 2), 1e6); U[1:-1, 1:-1] = V + cost[k]; Q = np.stack([U[1 + a:n + 1 + a, 1 + b:m + 1 + b] + .004 * (abs(a) + abs(b)) for a, b in moves]); best[k] = Q.argmin(0); V = Q.min(0)
        out = []; i, j = i0, j0; self.path = []
        for k in range(K):
            a, b = moves[int(best[k, i, j])]; i += a; j += b; self.path.append((side[i], ahead[j]))
            if len(out) < 4: out += [(a, b)] * (2 if self.free else 1)
        self.risk = float(V[i0, j0]); return out[:4]

    def chances(self, me, foes, blocks, side, T, h):
        """For every moment and place: what a shot fired there and then would hit, counted in targets."""
        if not foes: return np.zeros((len(T), len(side)))
        L, D = self.frame(); sv = self.shot_v or .5 * D; tip = me.a + me.d / 2; foes = sorted(foes, key=lambda o: o.a)
        ours = sorted([o for o in [*self.things, *self.ghosts] if o.kind == "ours"], key=lambda o: -o.a); dead = set()
        fa, fd, fw, fva = (np.array([getattr(o, k) for o in foes]) for k in ("a", "d", "w", "va"))
        for r in ours:                                                # shots on their way will remove some targets: don't aim at those again
            tt = np.maximum(0, (fa - r.a) / (sv - np.minimum(0, fva))); S = self.places(foes, tt[:, None])[0][:, 0]
            hit = np.flatnonzero((fa >= r.a - fd / 2) & (np.abs(S - (r.s + r.vs * tt)) < fw / 2 + .5))
            q = next((int(q) for q in hit if int(q) not in dead), None)
            if q is not None: dead.add(q)
        live = [o for q, o in enumerate(foes) if q not in dead]
        if not live: return np.zeros((len(T), len(side)))
        everything = sorted(live + blocks, key=lambda o: o.a); a = np.array([o.a - o.d / 2 for o in everything]); va = np.array([o.va for o in everything]); w = np.array([o.w for o in everything])
        TT = np.repeat(T[::2], 1); fly = np.stack([np.clip((a + va * t - tip) / np.maximum(.3 * sv, sv - va), 0, 6) for t in TT], 1)      # things by times
        S0 = self.places(everything, TT[None] + fly)[0]
        gap = np.abs(S0[:, :, None] - side[None, None]); half = (w / 2)[:, None, None]; hit = np.clip(1 - (gap / (half + 1.5)) ** 2, 0, 1) * (a > tip)[:, None, None]
        worth = np.array([self.worth(o, live, tip, D) if o.kind == "foe" and o.still < 25 else .03 for o in everything]); free = np.cumprod(1 - hit, 0); free = np.concatenate([np.ones((1, *free.shape[1:])), free[:-1]])
        G = (hit * free * worth[:, None, None]).sum(0); return np.repeat(G, 2, 0)[:len(T)]
    def worth(self, o, live, tip, D):
        """Outer columns first: a narrower formation turns less often and has fewer guns. But those that will soon reach our line come before all."""
        c = getattr(self, "_mid", None); f = self.form
        if c is None or c[0] is not live:
            ss = [q.s for q in live]; rate = 0.0
            if f and self.step_a and f["speed"] > 5 and None not in self.turn.values(): rate = self.step_a / (max(10, self.turn[1] - self.turn[-1] - f["right"] + f["left"]) / f["speed"] + self.step_t)      # how fast they come closer
            c = self._mid = (live, (min(ss) + max(ss)) / 2, max(1.0, (max(ss) - min(ss)) / 2), rate)
        near = (o.a - o.d / 2 - tip) / c[3] / 30 if c[3] else 9
        return 1 + (.6 * abs(o.s - c[1]) / c[2] if f else 0) + max(0, 1 - (o.a - tip) / (.3 * D)) + 4 * min(1, max(0, 1 - near))

    # ---- one reply
    def step(self):
        e = self.eye; dt = max(.05, min(.6, e.t - self.t0)) if self.t0 is not None else .2; self.t0 = e.t; self.ran, self.joined = self.running, ()
        if e.prev is not None and not e.diff.any():               # not one pixel has changed: a pause, or no new picture. There is nothing to learn from it
            self.frozen += 1; self.probe += 1; d = 1 if self.probe % 4 < 2 else -1; plan = [(d, 0)] * 4; self.running, self.plan = self.plan, plan; self.why = "the picture stands still"
            if self.frozen == 3: self.things, self.ghosts, self.last_foes, self.miss = [], [], np.zeros((0, 3)), 3      # when it goes on, everything will have moved
            return self.keys(plan)
        self.frozen = 0; new = self.cut(self.find()); self.match(new, dt); old = self.me; me = self.mine(dt)
        if self.doubt > 3: self.doubt = 0; self.restart_measuring(); me = None      # it does not do what we say: that was not us
        if me is not None:
            me.kind = "me"
            if old is not None and self.miss == 0: self.learn(me, old, dt)
            else: self.moved = 0.0
            self.me, self.miss = me, 0
        else: self.miss += 1; self.moved = 0.0
        if self.look_w is None or self.me is None or self.miss > 4: return self.search()
        self.lost_long = False
        if me is None: me = Thing(self.me.s + self.moved_by(self.ran), self.me.a, self.me.w, self.me.d, 1, self.me.col); me.kind = "me"; self.me = me
        near = lambda o: abs(o.s - me.s) < .4 * (me.w + o.w) and abs(o.a - me.a) < .4 * (me.d + o.d)
        things = [o for o in self.things if o is not me and not (self.miss and near(o))]; foes = [o for o in things if o.kind == "foe" and o.a > me.a + .3 * me.d]
        moving = [o for o in foes if o.still < 8]; f = self.formation(self.ranks(moving), dt); blocks = [o for o in foes if o.still >= 8]
        behind = [o for o in things if o.kind in ("foe", "new") and o.still < 8]; threats = [o for o in things if o.kind == "theirs" and o.still < 8] + [o for o in self.ghosts if o.kind == "theirs"] + behind
        threats = [o for o in threats if o.a > me.a - me.d - 40 or self.free][:120]
        plan = self.decide(me, moving, threats, blocks); self.running, self.plan = self.plan, plan
        self.why = f"{len(moving)} targets, {len(threats) - len(behind)} shots at us, {'formation' if f else 'loose'}"; self.trigger(len(moving) > 0); return self.keys(plan)
    def search(self):
        """Ship not found: push one way, then the other, and see what follows. It may also be a menu or a pause between waves."""
        self.probe += 1; d = 1 if self.probe % 6 < 3 else -1; plan = [(d, 0)] * 4; self.running, self.plan = self.plan, plan; self.why = "looking for my ship"; self.form = None
        self.lost_long = self.miss % 60 > 30
        p = self.keys(plan)
        if self.miss > 5 and self.miss % 5 == 0 and self.b.start and self.b.start[0] != self.fire: p = self.prog().tap(self.b.start[0], 100, 100)
        return p
    def trigger(self, busy):
        """Hold the fire key, or tap it? Try both for a while and keep what gave more shots."""
        if self.tried is None or not busy: return
        self.tried[self.tapping] += 1; n = self.tried
        if min(n) >= 50: self.tapping = int(self.fired[1] / n[1] > 1.1 * self.fired[0] / n[0]); self.tried = None
        elif n[self.tapping] % 25 == 0: self.tapping = 1 - self.tapping
    def keys(self, plan):
        f = self.face or "up"; b = self.b.dirs; sides = ("left", "right") if f in ("up", "down") else ("up", "down"); ahead = {"up": ("down", "up"), "down": ("up", "down"), "right": ("left", "right"), "left": ("right", "left")}[f]; p = self.prog()
        for i, (s, a) in enumerate(plan): p.hold([b.get(sides[s > 0]) if s else None, b.get(ahead[a > 0]) if a and self.free else None, self.fire if i % 2 == 0 or i == 1 and not self.tapping else None], 50)
        return p
    def marks(self):
        c = {"foe": (0, 255, 0), "theirs": (0, 0, 255), "ours": (255, 255, 0), "me": (255, 0, 255), "new": (0, 160, 255)}; return [(*self.screen(o.s, o.a), c[o.kind]) for o in self.things if o.kind in c]
