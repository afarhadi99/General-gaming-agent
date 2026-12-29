"""One small controller per kind of play. A skill sees the agent's eye and brief, and returns a Program (or None to wait)."""
class Skill:
    name = "skill"
    def __init__(self, a): self.a, self.eye, self.b, self.rng, self.p = a, a.eye, a.brief, a.rng, a.params
    def prog(self): return self.a.prog()

class Wander(Skill):
    """No idea what this is: keep moving, keep firing, change direction now and then or when nothing happens."""
    name = "wander"
    def __init__(self, a): super().__init__(a); self.dir, self.until = None, 0
    def step(self):
        b, t, p = self.b, self.eye.t, self.prog()
        if t >= self.until or self.eye.change < .0005:
            ways = [d for d in b.dirs if d != self.dir] or [None]; self.dir = self.rng.choice(ways); self.until = t + self.p["turn_every_s"] * self.rng.uniform(.5, 1.6)
        keys = [b.dirs.get(self.dir)]; act = b.act; self.n = getattr(self, "n", 0) + 1
        at = btn = None
        if b.clicks_act and (not b.dirs or self.n % 3 == 0): at, btn = (self.rng.uniform(.1, .9) * self.eye.W, self.rng.uniform(.1, .9) * self.eye.H), "left"
        p.hold(keys + [act], 100, at, btn).hold(keys, 100, at)
        return p

class Me:
    """Finds which object on screen is ours: the one that moves the way we push."""
    def __init__(self): self.score, self.blob, self.speed = {}, None, None
    def update(self, eye, push, axis):
        """push: the (x, y) direction chosen last time, each -1, 0 or 1. A choice takes effect one decision later, so the
        movement we can see now came from the choice BEFORE that one."""
        push, self.before = getattr(self, "before", (0, 0)), push
        best = None
        for b in eye.tracks:
            k = (round(b.w / 12), round(b.h / 12), round((b.y if axis == "x" else b.x) / 24) if axis != "xy" else 0)
            along = b.vx * push[0] + b.vy * push[1]; off = abs(b.vx) * (not push[0]) + abs(b.vy) * (not push[1])
            if b.age and any(push): self.score[k] = .9 * self.score.get(k, 0) + (1 if along > 25 else -.6 if along < -25 else -.15) - (.4 if off > 60 else 0)
            s = self.score.get(k, 0)
            if s > .8 and (best is None or s > best[0]): best = (s, b)
        if best: self.blob = best[1]
        return self.blob if best else None

class Paddle(Skill):
    """Keep a ball in play: work out where it will cross our line and be there first."""
    name = "paddle"
    def __init__(self, a): super().__init__(a); self.me, self.push, self.speed, self.last, self.lo, self.hi, self.probe = Me(), 0, None, None, None, None, 0
    def step(self):
        e, b, t = self.eye, self.b, self.eye.t; ax = "y" if b.axis == "y" else "x"; i = 0 if ax == "x" else 1
        neg, pos = (b.dirs.get("left"), b.dirs.get("right")) if ax == "x" else (b.dirs.get("up"), b.dirs.get("down"))
        e.track(); L = e.W if ax == "x" else e.H; get = lambda o: (o.x, o.y)[i]; cross = lambda o: (o.x, o.y)[1 - i]; size = lambda o: (o.w, o.h)[i]; thick = lambda o: (o.w, o.h)[1 - i]
        bars = [o for o in e.tracks if size(o) > 2 * thick(o) and .03 * L < size(o) < .4 * L]; keep = e.tracks; e.tracks = bars
        me = self.me.update(e, (self.push, 0) if ax == "x" else (0, self.push), ax); e.tracks = keep
        if me is None or self.probe < 4:                                   # wiggle to learn which bar is ours and how fast it goes
            self.probe += 1; d = 1 if self.probe % 4 < 2 else -1; self.why = "finding my paddle"; self.push = d
            if me and self.last is not None: self.learn(get(me))
            self.last = get(me) if me else None; return self.prog().hold(pos if d > 0 else neg, 200)
        p = get(me); self.learn(p); v = self.speed or L * .5
        balls = [o for o in e.tracks if o is not me and o.age and max(o.w, o.h) < max(size(me) * .7, 14) and .4 < o.w / o.h < 2.5 and abs(o.vx) + abs(o.vy) > .08 * L]
        line = cross(me); target = None; vel = lambda o: ((o.vx, o.vy)[i], (o.vx, o.vy)[1 - i]); old = getattr(self, "ball", None)
        def fold(x):
            lo, hi = (self.lo, self.hi) if self.lo is not None and self.hi - self.lo > .5 * L else (0, L); span = max(1, hi - lo); x = (x - lo) % (2 * span); return lo + (x if x <= span else 2 * span - x)
        if old: old = (fold(old[0] + old[2] * e.dt), old[1] + old[3] * e.dt, old[2], old[3], old[4] + e.dt)      # where the last ball should be by now
        if balls:
            o = min(balls, key=lambda o: abs(get(o) - old[0]) + abs(cross(o) - old[1]) if old and old[4] < 1 else -o.age); va, vc = vel(o); self.ball = (get(o), cross(o), va, vc, 0.0)
            self.lo = get(o) if self.lo is None else min(self.lo, get(o)); self.hi = get(o) if self.hi is None else max(self.hi, get(o))
        elif old and old[4] < 1.6: self.ball = old                             # hidden behind something for a moment: trust the last path
        else: self.ball = None
        if self.ball:
            a0, c0, va, vc, lost = self.ball; tt = (line - c0) / vc if abs(vc) > 20 else 9
            if 0 < tt < 6: target = fold(a0 + va * tt); self.why = f"ball lands in {tt:.1f}s" + (" (hidden)" if lost else "")
            else: target = (a0 + (self.lo + self.hi) / 2) / 2; self.why = "ball is going away"
        if target is None: target = L / 2 if self.lo is None else (self.lo + self.hi) / 2; self.why = "no ball seen"
        here = p + self.push * v * .2                                       # where we will be when this reply takes effect
        d = target - here; ms = min(200, 50 * round(abs(d) / v * 20)) if abs(d) > max(6, .12 * size(me)) else 0
        self.last = p; q = self.prog(); full = ms / 200; self.push = full * (1 if d > 0 else -1) if ms else 0
        if ms: q.hold(pos if d > 0 else neg, ms)
        return q.hold((), 200 - ms) if ms < 200 else q
    def learn(self, p):
        act, self.acted = getattr(self, "acted", 0), self.push
        if self.last is not None and abs(act) == 1:
            s = abs(p - self.last) / self.eye.dt
            if s > 40: self.speed = s if self.speed is None else max(.8 * self.speed + .2 * s, s * .9)

class Race(Skill):
    """Hold the accelerator and steer toward the middle of the road ahead, around anything on it."""
    name = "race"
    def step(self):
        import cv2, numpy as np
        e, b = self.eye, self.b; g = cv2.cvtColor(e.img, cv2.COLOR_BGR2LAB).astype(np.int16); H, W = g.shape[:2]; c = W // 2; best = None
        rows = [int(H * f) for f in (.62, .66, .70, .74)]; xs, blocked = [], False
        for y in rows:
            for x0 in (c, c - W // 9, c + W // 9):
                near = np.median(g[y - 2:y + 3, x0 - 4:x0 + 5].reshape(-1, 3), 0); m = np.abs(g[y] - near).max(1) < 14
                if m.mean() > .2: break
            if m.mean() > .15:
                idx = np.flatnonzero(m); lo, hi = np.percentile(idx, [4, 96]); xs.append((lo + hi) / 2)
        err = (sum(xs) / len(xs) - c) / W if xs else 0; self.why = f"road is {err:+.2f} from centre"
        last = getattr(self, "err", err); self.err = err; u = err * self.p["steer_gain"] + (err - last) * self.p["steer_damp"]
        ms = min(200, 50 * round(abs(u) * 20)); p = self.prog(); gas = b.gas or b.dirs.get("up")
        if ms: p.hold([gas, b.dirs.get("right" if u > 0 else "left")], ms)
        return p.hold(gas, 400 - ms)

class Slide(Skill):
    """Sliding tiles: keep the big ones in one corner. Move away from it only when nothing else moves."""
    name = "slide"
    def __init__(self, a): super().__init__(a); self.miss = 0
    def step(self):
        d = self.b.dirs; self.miss = 0 if self.eye.change > .002 else self.miss + 1; p = self.prog(); self.why = "corner strategy"
        order = [("down", "left"), ("down", "left"), ("right", "down"), ("up", "down")][min(self.miss, 3)]
        for k in order: p.tap(d.get(k), 50, 50)
        return p

def scenery_free(eye, long=.12):
    """Foreground with long straight lines (floors, borders) removed, so things standing on a floor come apart from it."""
    import cv2, numpy as np
    m = eye.background().copy(); H, W = m.shape
    lines = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, max(9, int(W * long))), np.uint8))
    m[lines > 0] = 0; return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))

class Runner(Skill):
    """Something runs toward us from the right: jump so that we are at the top when it passes under."""
    name = "runner"
    def __init__(self, a): super().__init__(a); self.speed, self.me_x, self.jumped, self.floor, self.rows = None, None, -9, None, []
    def step(self):
        e, t = self.eye, self.eye.t; bs = [b for b in e.track(e.blobs(scenery_free(e), 10)) if b.h > .04 * e.H and b.w < .3 * e.W]
        fast = [b for b in bs if b.age and b.vx < -.15 * e.W]
        for b in fast:                                        # a mismatched pair gives a wild speed, so use the middle of the last nine
            self.seen = (getattr(self, "seen", []) + [-b.vx])[-9:]; self.speed = sorted(self.seen)[len(self.seen) // 2]
        still = [b for b in bs if b.age >= 2 and abs(b.vx) < 20 and b.x < .4 * e.W]
        if still: m = max(still, key=lambda b: b.h * min(b.w, b.h * 1.5)); self.rows = self.rows[-14:] + [(m.right, m.bottom, m.h)]; self.me_x, self.floor, self.size = (sorted(r[i] for r in self.rows)[len(self.rows) // 2] for i in range(3))
        if self.me_x is None: self.me_x, self.floor, self.size = .14 * e.W, .85 * e.H, .2 * e.H
        v = self.speed or .6 * e.W; p = self.prog(); self.why = f"nothing coming, speed {v:.0f}"
        ahead = sorted((b for b in bs if b.left > self.me_x + 2 and b.bottom > self.floor - .75 * self.size and b not in still), key=lambda b: b.left)
        for b in ahead:
            eta = (b.left - self.me_x) / v - .2; lead = self.p["jump_lead_s"] - .5 * b.w / v                      # seconds from when this reply lands
            wait = eta - lead
            if wait > .2: break
            if t - self.jumped > .35:
                self.jumped = t + .2 + max(0, wait); self.why = f"jump, contact in {eta:.2f}s"; wait = max(0, 50 * round(wait * 20))
                p.hold((), wait).hold(self.b.jump or self.b.fire or "Space", 200); p.commit = True; return p
        return p.hold((), 200)

class Flap(Skill):
    """Stay in the air: learn how hard a flap lifts and how fast we fall, then flap to meet the next gap."""
    name = "flap"
    PLANS = [(None, None)] + [(a, None) for a in (.2, .3, .4, .5, .6, .7)] + [(a, b) for a in (.2, .3, .4, .5, .6) for b in (.5, .7, .9) if b - a > .15]
    def marks(self): return [(self.x or 0, self.y or 0, (0, 0, 255))] + [(x, z[2], (255, 0, 0)) for z in getattr(self, "gaps", []) for x in z[:2]]
    def __init__(self, a): super().__init__(a); self.y = None; self.v = 0; self.flaps = []; self.gap = None; self.g, self.up = None, None; self.x = None; self.t0 = 0; self.votes = {}; self.spread = {}; self.ys = []; self.look = None
    def learn(self, t, y, H):
        """Measure gravity and lift from our own flight. Free fall: the bend of three sightings in a row is gravity.
        After a flap: the speed left over tells how hard it lifted."""
        S = self.path = (getattr(self, "path", []) + [(t, y)])[-3:] if y is not None and self.look is not None else []
        F = self.all_flaps = [f for f in getattr(self, "all_flaps", []) if f > t - 3] + [f for f in self.flaps if f not in getattr(self, "all_flaps", [])]
        if len(S) < 3 or abs(S[2][0] - S[0][0] - .4) > .02: return
        (t0, y0), (t1, y1), (t2, y2) = S; flew = [f for f in F if t0 - .02 < f < t2 + .02]; self.G, self.U = getattr(self, "G", []), getattr(self, "U", [])
        if not flew:
            g = (y2 - 2 * y1 + y0) / .04
            if .8 * H < g < 3 * H: self.G = (self.G + [g])[-25:]
        elif len(flew) == 1 and flew[0] < t1 - .02:
            v1 = (y2 - y1) / .2 - self.g * .1; up = self.g * (t1 - flew[0]) - v1
            if .25 * H < up < .9 * H: self.U = (self.U + [up])[-25:]
        mix = lambda guess, seen: guess + (sorted(seen)[len(seen) // 2] - guess) * len(seen) / (len(seen) + 15) if seen else guess      # a few shaky readings must not outweigh a sensible first guess
        self.g, self.up = mix(self.p["fall_g"] * H, self.G), mix(self.p["flap_v"] * H, self.U)
    def find(self, e):
        """We are the small thing that bobs up and down at one x: vote for columns where something small keeps moving."""
        import cv2, numpy as np
        lo, hi, k = self.lo_y, self.hi_y, e.k; ok = lambda b: .012 * e.H < b.h < .16 * e.H and .015 * e.W < b.w < .16 * e.W and .05 * e.W < b.x < .55 * e.W and lo < b.y < hi - .02 * e.H
        look = getattr(self, "look", None)
        if look is None and getattr(self, "sure", None): self.look, self.x = look, _ = self.sure; self.ys = []        # after a crash we still know what we look like and where we fly
        if look is not None:                                                   # we know what we look like: search our own column for it
            x0 = max(0, int(self.x / k - look.shape[1] * 1.1)); strip = e.img[int(lo / k):int(hi / k) + 1, x0:x0 + int(look.shape[1] * 2.2) + 1]
            if strip.shape[0] > look.shape[0] and strip.shape[1] >= look.shape[1]:
                if getattr(self, "turned_of", None) is not look:                          # many flyers tilt as they rise and fall
                    h, w = look.shape[:2]; self.turned_of = look; self.turned = [cv2.warpAffine(look, cv2.getRotationMatrix2D((w / 2, h / 2), -q, 1), (w, h), borderMode=cv2.BORDER_REPLICATE) for q in (0, 25, 50, 80, -25)]
                v, at = max((cv2.minMaxLoc(cv2.matchTemplate(strip, z, cv2.TM_CCOEFF_NORMED))[1::2] for z in self.turned), key=lambda q: q[0])
                if v > .62:
                    from vision import Blob; h, w = look.shape[:2]; self.ys = self.ys[-7:] + [at[1]]
                    self.proof = getattr(self, "proof", 0) + (len(self.ys) > 1 and .004 * e.H < abs(self.ys[-1] - self.ys[-2]) * k < .3 * e.H)
                    if len(self.ys) > 3 and max(self.ys[-4:]) - min(self.ys[-4:]) >= 3: self.alive = e.t       # we can see ourselves move, so the game is running
                    if self.proof > 15: self.sure = (look, self.x)                                             # it has bobbed for three seconds: this is certainly us
                    if len(self.ys) == 8 and max(self.ys) - min(self.ys) < 2: self.proof = 0; self.look = None; self.votes = {round(self.x / 12) + i: -30 for i in (-1, 0, 1)}; self.x = None; return None      # it never moves, so it is not us
                    return Blob((x0 + at[0] + w / 2) * k, (lo / k + at[1] + h / 2) * k, w * k, h * k, w * h * k * k, (0, 0, 0))
        self.born = getattr(self, "born", e.t); small = [b for b in e.movers() if ok(b)] if e.t > self.born + 1.2 else []      # titles fade out in the first second
        for q in self.votes: self.votes[q] *= .97
        for b in small: q = round(b.x / 12); self.votes[q] = self.votes.get(q, 0) + 1; self.spread.setdefault(q, []).append(b.y)
        s = lambda b: sum(self.votes.get(round(b.x / 12) + i, 0) for i in (-1, 0, 1)) - (abs(b.y - self.y) / e.H * 8 if self.y is not None else 0)
        if not small: return None
        m = max(small, key=s); self.x = m.x if self.x is None else .85 * self.x + .15 * m.x
        moved = sum((self.spread.get(round(m.x / 12) + i, [])[-8:] for i in (-1, 0, 1)), [])
        if s(m) > 4 and len(moved) > 5 and np.std(moved) > .012 * e.H and .6 < m.w / m.h < 2.4 and m.top > lo + .05 * e.H and m.bottom < hi - .1 * e.H:
            y, x, h, w = int(m.y / k), int(m.x / k), int(m.h / k / 2) + 1, int(m.w / k / 2) + 1; patch = e.img[y - h:y + h, max(0, x - w):x + w]
            if patch.size and patch.std(axis=(0, 1)).max() > 22: self.look = patch.copy(); self.x = m.x        # a patch of plain sky would match everywhere
        return m
    def step(self):
        import numpy as np
        e, t = self.eye, self.eye.t; H, W = e.H, e.W; k = e.k; self.g = self.g or self.p["fall_g"] * H; self.up = self.up or self.p["flap_v"] * H
        fg = e.background(); h, w = fg.shape; full = fg.mean(1) > .7; bands, s = [], None                    # rows that are not floor or ceiling
        for i, f in enumerate(list(full) + [True]):
            if not f and s is None: s = i
            elif f and s is not None: bands.append((i - s, s)); s = None
        size, r0 = max(bands) if bands else (h, 0); col = fg[r0:r0 + size].mean(0) > .4                        # columns something tall stands in
        self.g = self.g or self.p["fall_g"] * H; self.up = self.up or self.p["flap_v"] * H; self.lo_y, self.hi_y = r0 * k, (r0 + size) * k; me = self.find(e); seen = me.y if me else None
        if self.look is None:                                                  # not sure which one is us: hover, so that we bob in place and stand out
            self.y = None; beat = 2 * self.up / self.g; p = self.prog(); self.why = "hovering until I know which one is me"; nxt = max(getattr(self, "beat", 0), t + .2)
            if nxt < t + .4 - 1e-6: w = 50 * round((nxt - t - .2) * 20); self.beat = nxt + beat; self.flaps = [t + .2 + w / 1000]; return p.hold((), w).hold(self.b.jump or "Space", 50).hold((), 150 - w)
            self.beat = nxt; return p.hold((), 200)
        me_x = self.x or .25 * W; gaps = []; edge = np.flatnonzero(np.diff(np.concatenate([[0], col.astype(int), [0]])))     # every opening on screen: left, right, middle, size
        for a, z in zip(edge[::2], edge[1::2]):
            if z - a < .025 * w: continue
            free = fg[r0:r0 + size, a + (z - a) // 4:max(a + (z - a) // 4 + 1, z - (z - a) // 4)].mean(1) < .4; best = (0, 0); s = None
            for i, f in enumerate(list(free) + [False]):
                if f and s is None: s = i
                elif not f and s is not None: best = max(best, (i - s, s)); s = None
            if best[0] > .08 * h: gaps.append((a * k, z * k, (r0 + best[1] + best[0] / 2) * k, best[0] * k))
        for a in gaps:                                                         # how fast they come at us
            for z in getattr(self, "gaps", []):
                if abs(a[2] - z[2]) < .012 * H and a[0] > 2 * k and 0 < z[0] - a[0] < .3 * W and e.dt < .3: self.pace = (getattr(self, "pace", []) + [(z[0] - a[0]) / e.dt])[-15:]
        self.gaps = gaps; pace = sorted(self.pace)[len(self.pace) // 2] if getattr(self, "pace", None) else .25 * W
        ours = (self.look.shape[1] * k if self.look is not None else .06 * W) / 2; tail = me_x - ours - self.p["flap_tail"] * W; todo = [z for z in gaps if z[1] > tail]; self.gap = (todo[0][2], todo[0][3]) if todo else None
        rest = (self.lo_y + self.hi_y) / 2; aim = todo[0][2] + self.p["gap_low"] * todo[0][3] if todo else rest
        # carry the last estimate forward to now, correct it with what we see, then search for the best flap times
        def sim(y, v, flaps, T0, T1):
            tt, path = T0, []
            while tt < T1 - 1e-6:
                if any(abs(f - tt) < .024 for f in flaps): v = -self.up
                v += self.g * .05; y += v * .05; tt += .05; path.append((tt, y, v))
            return path
        self.learn(t, seen, H); P = sim(self.y, self.v, self.flaps, self.t0, t) if self.y is not None else [(t, .45 * H, 0)]; y, v = (P[-1][1], P[-1][2]) if P else (self.y, self.v)
        self.off = seen - y if seen is not None else None
        if seen is not None: err = seen - y; y += .7 * err; v += .8 * err / max(.2, e.dt)
        v = max(-self.up, min(1.1 * H, v)); self.y, self.v, self.t0 = y, v, t
        path = sim(y, v, self.flaps, t, t + .2); y1, v1 = path[-1][1], path[-1][2]; best = None
        def cost(P):
            c = 0
            for tt, q, _ in P:
                gone = pace * (tt - t); z = next((z for z in todo if z[1] - gone > tail), None); c += 40 if q < self.lo_y + .03 * H or q > self.hi_y - .03 * H else 0
                if z is None: c += .3 * abs(q - rest) / H; continue
                c += abs(q - z[2] - self.p["gap_low"] * z[3]) / H
                if z[0] - gone < me_x + ours + self.p["flap_nose"] * W: out = max(z[2] - z[3] / 2 + self.p["flap_edge"] * H - q, q - z[2] - z[3] / 2 + self.p["flap_edge"] * H, 0) / H; c += out * 60 + (self.p["flap_fear"] if out else 0)      # beside an opening its edges are walls
            return c
        for f1 in (None, 0, .05, .1, .15):
            for f2, f3 in self.PLANS:
                fl = [t + .2 + f for f in (f1, f2, f3) if f is not None]; c = cost(sim(y1, v1, fl, t + .2, t + 1.4))
                if best is None or c < best[0]: best = (c, f1)
        f1 = best[1]; self.flaps = [f for f in self.flaps if f > t - .1] + ([t + .2 + f1] if f1 is not None else [])
        self.why = f"height {y:.0f}, aim {aim:.0f}, gravity {self.g / H:.2f}, lift {self.up / H:.2f}" + ("" if self.gap else ", no gap seen"); p = self.prog()
        if f1 is None: return p.hold((), 200)
        return p.hold((), f1 * 1000).hold(self.b.jump or "Space", 50).hold((), 150 - f1 * 1000)

class Shooter(Skill):
    """Ship on a line, targets above: line up with the lowest target, keep firing, step out from under anything falling."""
    name = "shooter"
    def __init__(self, a): super().__init__(a); self.me, self.push = Me(), 0
    def step(self):
        e, b = self.eye, self.b; e.track(); me = self.me.update(e, (self.push, 0), "x"); self.speed = getattr(self, "speed", .3 * e.W); fire = b.fire or "Space"; L, R = b.dirs.get("left"), b.dirs.get("right")
        low = [o for o in e.tracks if o.y > .6 * e.H and o.w < .2 * e.W]
        if me is None and low and not self.me.score: me = max(low, key=lambda o: o.y)
        d = 0
        if me is None: self.why = "finding my ship"; d = 1 if int(self.eye.t / .4) % 2 else -1
        else:
            if self.push and me.age: self.speed = .7 * self.speed + .3 * max(30, abs(me.vx))
            x = me.x + self.push * self.speed * .2; danger = [o for o in e.tracks if o is not me and o.vy > .05 * e.H and o.y < me.y and o.area < me.area * 1.5 and abs(o.x + o.vx * .3 - x) < me.w * .8 + o.w and (me.y - o.y) / max(1, o.vy) < 1.1]
            if danger: o = min(danger, key=lambda o: me.y - o.y); d = 1 if o.x <= x else -1; d = -d if not .08 * e.W < x + d * me.w < .92 * e.W else d; self.why = "dodging"
            else:
                foes = [o for o in e.tracks if o is not me and o.bottom < me.top - .05 * e.H and .3 * me.w < o.w < 4 * me.w and o.h > .3 * me.h]
                if foes:
                    o = min(foes, key=lambda o: abs(o.x + o.vx * .6 - x) - .3 * o.y); tx = o.x + o.vx * (.2 + (me.y - o.y) / (1.0 * e.H)); self.why = f"aiming at {len(foes)} targets"
                    d = 0 if abs(tx - x) < .35 * me.w else (1 if tx > x else -1)
                else: self.why = "no targets"; d = 1 if int(e.t) % 4 < 2 else -1
        self.push = d; k = R if d > 0 else L if d < 0 else None
        return self.prog().hold([k, fire], 100).hold(k, 50).hold([k, fire], 50)

class Aim(Skill):
    """Mouse shooter: point at the nearest threat, lead it, hold fire, and back away from the crowd."""
    name = "aim"
    def __init__(self, a): super().__init__(a); self.me, self.push, self.pos = Me(), (0, 0), None
    def step(self):
        e, b = self.eye, self.b; e.track(); me = self.me.update(e, self.push, "xy")
        if me: self.pos = (me.x, me.y)
        x, y = self.pos or (e.W / 2, e.H / 2); foes = [o for o in e.tracks if o is not me and o.age >= 1 and .0002 * e.W * e.H < o.area < .03 * e.W * e.H and (abs(o.vx) + abs(o.vy)) > .02 * e.W and abs(o.x - x) + abs(o.y - y) > .05 * e.W and .06 * e.H < o.y < .95 * e.H]
        p = self.prog(); keys = []; self.push = (0, 0)
        if foes:
            o = min(foes, key=lambda o: (o.x - x) ** 2 + (o.y - y) ** 2); at = (o.x + o.vx * .3, o.y + o.vy * .3); ax = sum((x - q.x) / max(900, (x - q.x) ** 2 + (y - q.y) ** 2) for q in foes); ay = sum((y - q.y) / max(900, (x - q.x) ** 2 + (y - q.y) ** 2) for q in foes)
            ax += (e.W / 2 - x) / e.W ** 2 * 6; ay += (e.H / 2 - y) / e.H ** 2 * 6; n = max(abs(ax), abs(ay), 1e-9)
            self.push = (round(ax / n), round(ay / n)); self.why = f"{len(foes)} targets"
        else:
            import math
            at = (x + .3 * e.W * math.cos(e.t * 3), y + .3 * e.H * math.sin(e.t * 3)); self.why = "sweeping"; self.push = (1 if math.sin(e.t * .7) > 0 else -1, 0)
        d = b.dirs
        if self.push[0]: keys.append(d.get("right" if self.push[0] > 0 else "left"))
        if self.push[1]: keys.append(d.get("down" if self.push[1] > 0 else "up"))
        return p.hold(keys, 300, at, "left")

class Drop(Skill):
    """Something swings or slides and we choose the moment: press when it will be over the middle. If we can steer it, steer, press, wait."""
    name = "drop"
    def __init__(self, a): super().__init__(a); self.last = -9; self.xs = []; self.n = 0
    def press(self, p): return p.tap(self.a.brief.start[0] if self.a.brief.start else "Space", 100, 50) if not self.b.click_start and self.b.dirs else p.click(self.eye.W / 2, self.eye.H * .55)
    def step(self):
        e, t = self.eye, self.eye.t; p = self.prog()
        if self.b.dirs:                                                        # steerable: try different places, then let it finish
            if t < self.last + .4: return p.hold((), 200)
            if e.change > .004 and t - self.last < 4: self.why = "waiting for it to finish"; return p.hold((), 200)
            self.n += 1; self.last = t; way = self.b.dirs.get("right" if self.n % 3 else "left"); self.why = f"attempt {self.n}"
            p.hold(way, self.rng.choice([150, 300, 450, 700, 1000])); self.press(p); p.commit = True; return p
        up = [b for b in e.movers(20) if b.y < .6 * e.H and .06 * e.W < b.w < .5 * e.W]
        if up and e.change < .5: o = max(up, key=lambda b: b.area); self.xs = [q for q in self.xs if q[0] > t - 3] + [(t, o.x)]
        fit = self.swing(t); self.why = "watching the swing"; self.seen_swing = t if fit else getattr(self, "seen_swing", t); self.lost = t - self.seen_swing > 5
        if fit and t - self.last > .8:
            c, x_at, amp = fit; best = min(range(4), key=lambda i: abs(x_at(t + .25 + .05 * i) - c)); miss = abs(x_at(t + .25 + .05 * best) - c); self.why = f"swing of {amp:.0f}px, off by {miss:.0f}"
            if miss < max(4, .12 * amp): self.last = t; self.xs = []; p.hold((), 50 * best); self.press(p); p.commit = True; return p
        elif t - self.last > 7: self.last = t; self.xs = []; return self.press(p)
        return p.hold((), 200)
    def swing(self, t):
        """Fit x = c + a sin(wt) + b cos(wt) to the last few seconds. Nothing to go on yet, or a bad fit, gives None."""
        import numpy as np
        if len(self.xs) < 7: return None
        T = np.array([q[0] - t for q in self.xs]); X = np.array([q[1] for q in self.xs]); best = None
        for w in np.arange(1.2, 13, .2):
            M = np.stack([np.ones_like(T), np.sin(w * T), np.cos(w * T)], 1); s, *_ = np.linalg.lstsq(M, X, rcond=None); r = float(np.abs(M @ s - X).mean())
            if best is None or r < best[0] - 1e-6: best = (r, w, s)
        r, w, s = best; amp = float(np.hypot(s[1], s[2]))
        if amp < .02 * self.eye.W or amp > .6 * self.eye.W or r > .25 * amp: return None
        return float(s[0]), (lambda q: float(s[0] + s[1] * np.sin(w * (q - t)) + s[2] * np.cos(w * (q - t)))), amp

class Self:
    """Keeps hold of our own character: the moving thing whose moves match our keys. It stays where it was while it stands still."""
    def __init__(self, eye): self.e, self.pos, self.size, self.votes, self.old, self.color, self.sure, self.moved, self.move = eye, None, None, {}, [], None, 0, -9.0, {}
    def key(self, b): return tuple((c + 32) // 64 for c in b.color)
    def probe(self, n):
        """Who are we? Pick a moving thing and push against its heading: if it is us, it turns round."""
        live = [(self.votes.get(k, 0), k, m) for k, m in self.move.items() if self.e.t - m[2] < .5]
        if not live: return None
        live.sort(key=lambda q: -q[0]); _, _, (dx, dy, _) = live[(n // 3) % min(4, len(live))]
        return ("left" if dx > 0 else "right") if abs(dx) > abs(dy) else ("up" if dy > 0 else "down")
    def update(self, push):
        import numpy as np
        push, self.before = getattr(self, "before", (0, 0)), push           # what we see now came from the choice before last
        e = self.e; now = [b for b in e.movers(6) if b.w < .16 * e.W and b.h < .2 * e.H]; hit = None
        spots = self.spots = {q: ts for q, ts in getattr(self, "spots", {}).items() if ts[-1] > e.t - 6}; keep = []
        for b in now:                                                            # something that keeps changing in one place is blinking, not moving
            q = (round(b.x / 5), round(b.y / 5)); ts = spots.setdefault(q, []); ts.append(e.t); near = [t for i in (-1, 0, 1) for j in (-1, 0, 1) for t in spots.get((q[0] + i, q[1] + j), []) if t > e.t - 6]
            if len(near) < 4 or self.pos and abs(b.x - self.pos[0]) + abs(b.y - self.pos[1]) < 8 and self.moved > e.t - 2: keep.append(b)
        now = keep
        for b in now:
            b.color = None
            y0, x0 = max(0, int(b.top / e.k) - 5), max(0, int(b.left / e.k) - 5); pad = e.img[y0:int(b.bottom / e.k) + 6, x0:int(b.right / e.k) + 6].reshape(-1, 3).astype(int)      # its main colour, told apart from the floor by looking just outside it
            if len(pad):
                q = (pad >> 5) @ np.array([64, 8, 1]); v, c = np.unique(q, return_counts=True); own = pad[(np.abs(pad - np.median(pad[q == v[c.argmax()]], 0)).max(1) > 45)]
                if len(own) > 3: q = (own >> 5) @ np.array([64, 8, 1]); v, c = np.unique(q, return_counts=True); b.color = tuple(int(z) for z in np.median(own[q == v[c.argmax()]], 0))
            if b.color is None: continue
            near = [o for o in self.old if self.key(o) == self.key(b) and abs(o.x - b.x) + abs(o.y - b.y) < .12 * e.W]
            if not near: continue
            o = min(near, key=lambda o: abs(o.x - b.x) + abs(o.y - b.y)); dx, dy = b.x - o.x, b.y - o.y; n = abs(dx) + abs(dy)
            if n < 2: continue
            k = self.key(b); was = self.move.get(k); self.move[k] = (dx / n, dy / n, e.t)
            if not any(push): continue
            fit = (dx * push[0] + dy * push[1]) / n; turned = was and e.t - was[2] < .7 and (was[0] * dx + was[1] * dy) / n < -.6      # it was going the other way until we pushed
            self.votes[k] = .94 * self.votes.get(k, 0) + ((1.6 if turned else .7) if fit > .8 else -.35)
        now = [b for b in now if b.color is not None]; good = [b for b in now if self.votes.get(self.key(b), 0) > 1]
        if self.pos: good = [b for b in good if abs(b.x - self.pos[0]) + abs(b.y - self.pos[1]) < .15 * e.W] or ([] if self.sure < 8 else good)
        self.sure = 0 if good else self.sure + 1
        if good:
            hit = max(good, key=lambda b: self.votes[self.key(b)] - (abs(b.x - self.pos[0]) + abs(b.y - self.pos[1])) / e.W * 10 if self.pos else self.votes[self.key(b)])
            if self.pos and abs(hit.x - self.pos[0]) + abs(hit.y - self.pos[1]) > 4: self.moved = e.t
            self.pos = (hit.x, hit.y); s = max(hit.w, hit.h); self.size = s if self.size is None else .9 * self.size + .1 * s
        elif self.sure > 40: self.pos = None; self.votes = {}; self.sure = 0
        self.old = now; return hit

class Explore(Skill):
    """Mazes and dungeons. Learn which colours stop us and which let us through, then walk the shortest way to the nearest
    place we have not been, or thing worth picking up."""
    name = "explore"
    BACK = {"left": "right", "right": "left", "up": "down", "down": "up"}; VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
    def __init__(self, a): super().__init__(a); self.me = Self(a.eye); self.dir = None; self.seen = {}; self.bad = {}; self.ox = self.oy = 0.0; self.was = None; self.ahead = None; self.stay = 0; self.n = 0
    def marks(self): return [(*self.me.pos, (0, 0, 255))] if self.me.pos else []
    def scroll(self):
        """How far the camera moved since the last frame, from the shift that best lines the two frames up."""
        import cv2, numpy as np
        e = self.eye
        if e.prev is None or e.change < .06: return 0, 0                      # a moving camera changes most of the picture
        (dx, dy), r = cv2.phaseCorrelate(np.float32(e.prev), np.float32(e.gray)); return (dx * e.k, dy * e.k) if r > .12 and abs(dx) + abs(dy) > .8 else (0, 0)
    def step(self):
        e, b, t = self.eye, self.b, self.eye.t; dirs = [d for d in self.VEC if b.dirs.get(d)]; dx, dy = self.scroll(); self.ox += dx; self.oy += dy; self.n += 1
        push = self.VEC.get(self.dir, (0, 0)); self.me.update(push); self.size = self.me.size or .05 * e.W; c = self.size
        x, y = self.me.pos or (e.W / 2, e.H / 2); wx, wy = x - self.ox, y - self.oy; cell = lambda i, j: (int(i // c), int(j // c)); here = cell(wx, wy); self.seen[here] = self.seen.get(here, 0) + 1
        step = abs(wx - self.was[0]) + abs(wy - self.was[1]) if self.was else 99; moved = step > .004 * e.W or (self.me.pos is None and e.change > .004); self.was = (wx, wy)
        acted, self.acted = getattr(self, "acted", None), self.dir
        if acted and not moved: self.stay += 1; self.bad[(here, acted)] = t
        else: self.stay = 0
        if not dirs: return self.prog().hold((), 200)
        loot = [o for o in e.objects() if o.w < 1.2 * c and o.h < 1.2 * c and o.area > 6 and abs(o.x - x) + abs(o.y - y) > .6 * c] if self.me.pos else []
        def worth(d):
            vx, vy = self.VEC[d]; s = sum(-self.seen.get(cell(wx + vx * c * i, wy + vy * c * i), 0) * .35 / i for i in (1, 2, 3, 4))
            for o in loot:
                f = (o.x - x) * vx + (o.y - y) * vy; side = abs((o.x - x) * vy) + abs((o.y - y) * vx)
                if f > 0 and side < .5 * c: s += 1.6 * c / (f + c)
            if t - self.bad.get((here, d), -99) < self.p["blocked_memory_s"]: s -= 8
            if d == self.BACK.get(self.dir): s -= self.p["turn_back_cost"]
            if d == self.dir and moved: s += 1.0
            return s + self.rng.random() * .5
        ranked = sorted(dirs, key=worth, reverse=True); best = ranked[0]
        if self.me.pos is None: d = self.me.probe(self.n); best = self.dir if self.n % 3 and self.dir in dirs else d if d in dirs else dirs[(self.n // 2) % len(dirs)]                              # try each way in turn and watch what follows
        elif self.stay >= 3 and self.stay % 3 == 0: best = self.rng.choice(dirs)                     # nothing we believe in works, so shake things up
        self.why = f"{'moving' if moved else 'blocked'}, going {best}" + ("" if self.me.pos else " (looking for myself)"); self.dir = best; p = self.prog(); keys = [b.dirs.get(best)]
        if b.fire and self.n % 3 == 0: return p.hold(keys + [b.fire], 150).hold(keys, 50)
        return p.hold(keys, 300)

class Platform(Skill):
    """Side-on world: keep going one way, jump often, turn round when we stop making progress."""
    name = "platform"
    def __init__(self, a): super().__init__(a); self.dir, self.since, self.j = "right", 0, 0
    def step(self):
        t, b = self.eye.t, self.b; me = getattr(self, "me", None) or Me(); self.me = me; self.eye.track(); m = me.update(self.eye, (1 if self.dir == "right" else -1, 0), "x")
        x = m.x if m else None; hist = self.hist = [h for h in getattr(self, "hist", []) if h[0] > t - 1.4] + ([(t, x)] if x is not None else [])
        stuck = len(hist) > 4 and hist[-1][0] - hist[0][0] > 1 and abs(hist[-1][1] - hist[0][1]) < .03 * self.eye.W
        if t - self.since > self.p["one_way_s"] * self.rng.uniform(.6, 1.4) or stuck: self.dir = "left" if self.dir == "right" else "right"; self.since = t; self.hist = []
        k = b.dirs.get(self.dir); self.j += 1; self.why = f"heading {self.dir}"; p = self.prog()
        return p.hold([k, b.jump], 200) if self.j % 5 < 3 else p.hold(k, 200)

class Fight(Skill):
    """Walk up to whoever is nearest and strike in rhythm. Every few seconds use each other control too: tutorials wait for that."""
    name = "fight"
    def __init__(self, a): super().__init__(a); self.me, self.push, self.n, self.k = Self(a.eye), (0, 0), 0, 0; self.extra = [k for k in self.b.other if k not in (self.b.fire,)]
    def step(self):
        e, b, d = self.eye, self.b, self.b.dirs; self.me.update(self.push); x, y = self.me.pos or (e.W / 2, e.H / 2); self.n += 1; p = self.prog()
        foes = [o for o in self.me.old if o.h > .03 * e.H and .05 * e.W < abs(o.x - x) + abs(o.y - y) < .5 * e.W and o.area < .06 * e.W * e.H]; keys = []; at = (x + .2 * e.W, y); self.push = (1, 0)
        if foes:
            o = max(foes, key=lambda o: o.area / (abs(o.x - x) + abs(o.y - y) + 40)); at = (o.x, o.y); dx, dy = o.x - x, o.y - y; self.why = f"{len(foes)} moving things near"; self.push = (int(dx > .05 * e.W) - int(dx < -.05 * e.W), int(dy > .05 * e.H) - int(dy < -.05 * e.H))
        else: self.why = "advancing"
        if self.push[0]: keys.append(d.get("right" if self.push[0] > 0 else "left"))
        if self.push[1]: keys.append(d.get("down" if self.push[1] > 0 else "up"))
        if self.n % 8 == 0:                                                      # go round the other controls
            uses = [("key", k) for k in self.extra] + ([("long", None), ("right", None)] if b.mouse else []); how, k = uses[self.k % len(uses)] if uses else ("key", None); self.k += 1; self.why = f"trying {k or how + ' click'}"; p.commit = True
            if how == "key": return p.hold(keys + [k], 150, at).hold(keys, 150, at)
            if how == "long": return p.hold(keys, 1300, at, "left").hold(keys, 100, at)
            return p.hold((), 500, at, "right").hold((), 100, at)
        if b.fire: return p.hold(keys + [b.fire], 100, at).hold(keys, 100, at)
        return p.hold(keys, 100, at, "left").hold(keys, 100, at)

def route():
    import maze, puzzles
    import dig, dungeon
    return {"dungeon": dungeon.Dungeon, "dig": dig.Dig, "paddle": Paddle, "race": Race, "slide": puzzles.Tiles, "runner": Runner, "flap": Flap, "shooter": Shooter, "aim": Aim, "drop": Drop, "maze": maze.Maze, "snake": puzzles.Snake, "defense": puzzles.Poke, "platform": Platform, "fight": Fight, "falling": puzzles.Falling, "mines": puzzles.Mines}
