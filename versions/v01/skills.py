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
        keys = [b.dirs.get(self.dir)]; act = b.fire or b.jump
        at = btn = None
        if b.clicks_act: at, btn = (self.rng.uniform(.1, .9) * self.eye.W, self.rng.uniform(.1, .9) * self.eye.H), "left"
        p.hold(keys + [act], 100, at, btn).hold(keys, 100, at)
        return p

class Me:
    """Finds which object on screen is ours: the one that moves the way we push."""
    def __init__(self): self.score, self.blob, self.speed = {}, None, None
    def update(self, eye, push, axis):
        """push: (x, y) direction held since the last frame, each -1, 0 or 1."""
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
        if self.last is not None and abs(self.push) == 1:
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
    def __init__(self, a): super().__init__(a); self.y = None; self.v = 0; self.flaps = []; self.gap = None; self.g, self.up = None, None; self.x = None; self.t0 = 0; self.votes = {}
    def find(self, e):
        """We are the small thing that bobs up and down at one x: vote for columns where something small keeps moving."""
        ok = lambda b: .012 * e.H < b.h < .16 * e.H and .015 * e.W < b.w < .16 * e.W and .05 * e.W < b.x < .55 * e.W and .02 * e.H < b.y < .9 * e.H
        small = [b for b in e.movers() if ok(b)]
        for k in self.votes: self.votes[k] *= .97
        for b in small: k = round(b.x / 12); self.votes[k] = self.votes.get(k, 0) + 1
        s = lambda b: sum(self.votes.get(round(b.x / 12) + i, 0) for i in (-1, 0, 1)) - (abs(b.y - self.y) / e.H * 8 if self.y is not None else 0)
        near = small or ([b for b in e.objects() if ok(b) and self.x and abs(b.x - self.x) < .05 * e.W and abs(b.y - self.y) < .1 * e.H] if self.y is not None else [])
        if not near: return None
        m = max(near, key=s); self.x = m.x if self.x is None else .85 * self.x + .15 * m.x; return m
    def step(self):
        import numpy as np
        e, t = self.eye, self.eye.t; H, W = e.H, e.W; k = e.k; self.g = self.g or self.p["fall_g"] * H; self.up = self.up or self.p["flap_v"] * H
        fg = e.background(); h, w = fg.shape; full = fg.mean(1) > .7; bands, s = [], None                    # rows that are not floor or ceiling
        for i, f in enumerate(list(full) + [True]):
            if not f and s is None: s = i
            elif f and s is not None: bands.append((i - s, s)); s = None
        size, r0 = max(bands) if bands else (h, 0); col = fg[r0:r0 + size].mean(0) > .4                        # columns something tall stands in
        me = self.find(e); seen = me.y if me else None
        x0 = int((self.x or .25 * W) / k); self.gap = None
        cols = np.flatnonzero(col[max(0, x0 - int(.09 * w)):]) + max(0, x0 - int(.09 * w))
        if len(cols):
            run = [cols[0]]
            for c in cols[1:]:
                if c - run[-1] > 3: break
                run.append(c)
            if len(run) > .04 * w or run[-1] >= w - 2:
                q = len(run) // 4; free = fg[r0:r0 + size, run[q]:max(run[q] + 1, run[-1 - q])].mean(1) < .4; best = (0, 0); s = None
                for i, f in enumerate(list(free) + [False]):
                    if f and s is None: s = i
                    elif not f and s is not None: best = max(best, (i - s, s)); s = None
                if best[0] > .08 * h: self.gap = ((r0 + best[1] + best[0] / 2) * k, best[0] * k)
        self.lo_y, self.hi_y = r0 * k, (r0 + size) * k; aim = self.gap[0] + self.p["gap_low"] * self.gap[1] if self.gap else (self.lo_y + self.hi_y) / 2
        # carry the last estimate forward to now, correct it with what we see, then search for the best flap times
        def sim(y, v, flaps, T0, T1):
            tt, path = T0, []
            while tt < T1 - 1e-6:
                if any(abs(f - tt) < .024 for f in flaps): v = -self.up
                v += self.g * .05; y += v * .05; tt += .05; path.append((tt, y, v))
            return path
        P = sim(self.y, self.v, self.flaps, self.t0, t) if self.y is not None else [(t, .45 * H, 0)]; y, v = (P[-1][1], P[-1][2]) if P else (self.y, self.v)
        if seen is not None: err = seen - y; y += .7 * err; v += .8 * err / max(.2, e.dt)
        v = max(-self.up, min(1.1 * H, v)); self.y, self.v, self.t0 = y, v, t
        path = sim(y, v, self.flaps, t, t + .2); y1, v1 = path[-1][1], path[-1][2]; best = None
        for f1 in (None, 0, .05, .1, .15):
            for f2 in (None, .2, .25, .3, .35, .4, .5, .6):
                fl = [t + .2 + f for f in (f1, f2) if f is not None]; P = sim(y1, v1, fl, t + .2, t + 1.0); cost = sum(abs(q[1] - aim) ** 1.5 for q in P) + 4000 * sum(q[1] < self.lo_y + .03 * H or q[1] > self.hi_y - .03 * H for q in P)
                if best is None or cost < best[0]: best = (cost, f1)
        f1 = best[1]; self.flaps = [f for f in self.flaps if f > t - .1] + ([t + .2 + f1] if f1 is not None else [])
        self.why = f"height {y:.0f}, aim {aim:.0f}" + ("" if self.gap else ", no gap seen"); p = self.prog()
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
        up = [b for b in e.track(e.movers(20)) if b.y < .6 * e.H and b.w > .06 * e.W]
        if up and e.change < .5:
            o = max(up, key=lambda b: b.area); self.xs = [q for q in self.xs if q[0] > t - 1.2] + [(t, o.x)]
        if len(self.xs) >= 2 and t - self.last > .8:
            (t0, x0), (t1, x1) = self.xs[-2:]; v = (x1 - x0) / max(.05, t1 - t0); eta = (e.W / 2 - x1) / v if abs(v) > 20 else 9; self.why = f"over the middle in {eta:.2f}s"
            if .2 <= eta < .45: self.last = t; self.xs = []; p.hold((), 50 * round((eta - .2) * 20)); self.press(p); p.commit = True; return p
        elif t - self.last > 6: self.last = t; return self.press(p)
        return p.hold((), 200)

class Explore(Skill):
    """Mazes and dungeons: walk on until blocked, prefer ways we have been least, and lean toward small things worth picking up."""
    name = "explore"
    BACK = {"left": "right", "right": "left", "up": "down", "down": "up"}; VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
    def __init__(self, a): super().__init__(a); self.me = Me(); self.dir = None; self.seen = {}; self.bad = {}; self.pos = None; self.ox = self.oy = 0.0; self.turned = 0; self.was = None
    def scroll(self):
        """How far the camera moved since the last frame, from the shift that best lines the two frames up."""
        import cv2, numpy as np
        e = self.eye
        if e.prev is None: return 0, 0
        (dx, dy), r = cv2.phaseCorrelate(np.float32(e.prev), np.float32(e.gray)); return (dx * e.k, dy * e.k) if r > .12 and abs(dx) + abs(dy) > .8 else (0, 0)
    def cell(self, x, y): c = self.size; return int((x - self.ox) // c), int((y - self.oy) // c)
    def step(self):
        e, b, t = self.eye, self.b, self.eye.t; dirs = [d for d in self.VEC if b.dirs.get(d)]; e.track(e.movers() if self.pos is None else None)
        dx, dy = self.scroll(); self.ox += dx; self.oy += dy; push = self.VEC.get(self.dir, (0, 0)); me = self.me.update(e, push, "xy")
        if me: self.pos = (me.x, me.y); self.size = max(me.w, me.h, .03 * e.W)
        elif self.pos is None: self.size = .05 * e.W
        x, y = self.pos or (e.W / 2, e.H / 2); here = self.cell(x, y); self.seen[here] = self.seen.get(here, 0) + 1
        moved = self.was is None or abs(x - self.ox - self.was[0]) + abs(y - self.oy - self.was[1]) > .012 * e.W; self.was = (x - self.ox, y - self.oy)
        if self.dir and not moved: self.bad[(here, self.dir)] = t
        loot = [o for o in e.tracks if o.w < 1.1 * self.size and o.h < 1.1 * self.size and o.area > 8 and o is not me] if self.pos else []
        def worth(d):
            vx, vy = self.VEC[d]; s = 0.0
            for i in (1, 2, 3): s -= self.seen.get((here[0] + vx * i, here[1] + vy * i), 0) * (.5 / i)
            for o in loot:
                f = (o.x - x) * vx + (o.y - y) * vy; side = abs((o.x - x) * vy) + abs((o.y - y) * vx)
                if f > 0 and side < .6 * self.size: s += 2.0 * self.size / (f + self.size)
            if t - self.bad.get((here, d), -99) < self.p["blocked_memory_s"]: s -= 6
            if d == self.BACK.get(self.dir): s -= self.p["turn_back_cost"]
            if d == self.dir and moved: s += .8
            return s + self.rng.random() * .4
        best = max(dirs, key=worth) if dirs else None; self.why = f"{'moving' if moved else 'blocked'}, going {best}"; p = self.prog(); old, self.dir = self.dir, best
        keys = [b.dirs.get(best)]
        if b.fire and (int(t * 5) % 2 or any(o.age and abs(o.vx) + abs(o.vy) > 30 for o in loot)): return p.hold(keys + [b.fire], 150).hold(keys, 50)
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
    """Walk up to whoever is nearest, strike in rhythm, step back between blows."""
    name = "fight"
    def __init__(self, a): super().__init__(a); self.me, self.push, self.pos, self.n = Me(), (0, 0), None, 0
    def step(self):
        e, b, d = self.eye, self.b, self.b.dirs; e.track(e.movers(12)); me = self.me.update(e, self.push, "xy")
        if me: self.pos = (me.x, me.y)
        x, y = self.pos or (e.W / 2, e.H / 2); foes = [o for o in e.tracks if o is not me and o.h > .03 * e.H and abs(o.x - x) + abs(o.y - y) > .06 * e.W and o.area < .08 * e.W * e.H]
        self.n += 1; keys = []; at = (x + .2 * e.W, y); self.push = (1, 0)
        if foes:
            o = min(foes, key=lambda o: abs(o.x - x) + abs(o.y - y)); at = (o.x, o.y); dx, dy = o.x - x, o.y - y; self.why = f"{len(foes)} moving things near"; self.push = ((dx > .05 * e.W) - (dx < -.05 * e.W), (dy > .05 * e.H) - (dy < -.05 * e.H))
        else: self.why = "advancing"
        if self.push[0]: keys.append(d.get("right" if self.push[0] > 0 else "left"))
        if self.push[1]: keys.append(d.get("down" if self.push[1] > 0 else "up"))
        p = self.prog()
        if b.fire: return p.hold(keys + [b.fire], 100, at).hold(keys, 100, at)
        return p.hold(keys, 100, at, "left").hold(keys, 100, at)

def route():
    import puzzles
    return {"paddle": Paddle, "race": Race, "slide": Slide, "runner": Runner, "flap": Flap, "shooter": Shooter, "aim": Aim, "drop": Drop, "maze": Explore, "snake": Explore, "platform": Platform, "fight": Fight, "falling": puzzles.Falling, "mines": puzzles.Mines}
