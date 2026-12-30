"""Steer with keys, aim with the mouse, shoot what fights back. Nothing about a game is assumed: which thing is ours, how it flies, how
fast shots travel, what can be shot down and what is only scenery are all learned from the picture while playing."""
import cv2, numpy as np
from skills import Skill
STEP, SUB = .2, .05                                       # a decision, and the small steps used when looking ahead
WAYS = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)], float)

class Kind:
    """Things that look alike. Remembers what happened when they were shot, and how fast they go."""
    def __init__(s, hist, size, small): s.hist, s.size, s.small, s.n, s.hits, s.passes, s.speeds, s.mine, s.moved, s.safe, s.fires = hist, size, small, 1, 0.0, 0.0, {}, 0.0, 0.0, 0, 0.0
    @property
    def foe(s): return (s.hits + 1.2) / (s.hits + s.passes + 2)            # how sure we are that shooting it does something
    def saw_speed(s, v):                                                   # a slowly fading tally of speeds: true matches agree, false ones do not
        s.speeds = {q: n * .97 for q, n in s.speeds.items() if n > .05}
        for q, w in ((v, 1.0), (v - 1, .5), (v + 1, .5)): s.speeds[q] = s.speeds.get(q, 0) + w
    def speed(s, unit): q = max(s.speeds, key=s.speeds.get, default=None); return None if q is None or s.speeds[q] < 1.4 else q * unit

class Thing:
    n = 0
    def __init__(s, b, t): Thing.n += 1; s.id, s.kind, s.pts, s.x, s.y, s.w, s.h, s.area, s.vx, s.vy, s.ax, s.ay, s.born, s.seen, s.age, s.sent = Thing.n, b.kind, [(t, b.x, b.y)], b.x, b.y, b.w, b.h, b.area, 0.0, 0.0, 0.0, 0.0, t, t, 0, []; s.x0, s.y0, s.range, s.edge, s.lane, s.trail, s.obeyed = b.x, b.y, 0.0, b.edge, None, [(t, b.x, b.y)], []
    def at(s, q):
        if s.lane is not None: w, L = s.lane; q = np.asarray(q, float); m = q <= L[-1, 0]; x, y = s.plain(q); X, Y = np.interp(q, L[:, 0], L[:, 1]), np.interp(q, L[:, 0], L[:, 2]); return np.where(m, w * X + (1 - w) * x, X + s.vx * (q - L[-1, 0]))[()], np.where(m, w * Y + (1 - w) * y, Y + s.vy * (q - L[-1, 0]))[()]      # [()]: one moment gives plain numbers
        return s.plain(q)
    def plain(s, q): q = np.minimum(q, 1.2); return s.x + s.vx * q + .5 * s.ax * q * q, s.y + s.vy * q + .5 * s.ay * q * q
    def saw(s, b, t):
        s.trail = s.trail[-14:] + [(t, b.x, b.y)]; s.pts = [p for p in s.pts if p[0] > t - 1.05][-6:] + [(t, b.x, b.y)]; s.x, s.y, s.edge = b.x, b.y, b.edge; s.seen = t; s.age += 1; s.range = max(s.range, abs(b.x - s.x0) + abs(b.y - s.y0))
        if not b.edge: s.w, s.h, s.area = b.w, b.h, b.area
        P = np.array(s.pts); q = P[:, 0] - t; n = len(q)                    # a curve through the last second of its path
        if n >= 5: M = np.stack([np.ones(n), q, q * q / 2], 1); w = np.linspace(.6, 1, n)[:, None]; c = np.linalg.lstsq(M * w, P[:, 1:] * w, rcond=None)[0]; (s.vx, s.vy), (s.ax, s.ay) = c[1], c[2]
        elif n >= 2: s.vx, s.vy = (P[-1, 1:] - P[max(0, n - 3), 1:]) / max(.05, q[-1] - q[max(0, n - 3)]); s.ax = s.ay = 0.0

class Flight:
    """How our ship answers the keys. Several guesses run side by side and the one that predicts best is used."""
    def __init__(s, top): s.top, s.guess, s.err, s.seen = top, [(a, d, sq) for a in (2.0, 5.0, 12.0, 60.0) for d in (0.0, .5, 2.0, 8.0, 40.0) for sq in (False, True)], None, []; s.err = np.array([.001 * (abs(g[0] - 12) / 60 + abs(g[1] - 8) / 40) + .001 * g[2] for g in s.guess])
    def fly(s, v, push, n, g=None):
        """Velocities after each of n small steps, for one push or an array of pushes (one per small step on the first axis)."""
        a, d, sq = g or s.guess[int(s.err.argmin())]; out = []; v = np.array(v, float)
        for i in range(n):
            p = push[i] if isinstance(push, list) else push; on = np.abs(p).sum(-1, keepdims=True) > 0
            v = v * np.where(on, 1, max(0, 1 - d * SUB)) + a * s.top * SUB * p
            v = np.clip(v, -s.top, s.top) if sq else v * np.minimum(1, s.top / np.maximum(1e-6, np.linalg.norm(v, axis=-1, keepdims=True))); out.append(v)
        return out
    def learn(s, v0, push, moved, dt):
        """v0: our speed a decision ago. moved: how far we really went since, with that push held."""
        if dt > .3: return
        sp = float(np.linalg.norm(moved)) / dt; s.seen = (s.seen + [sp])[-60:]
        if len(s.seen) > 8: s.top += .15 * (max(20.0, float(np.percentile(s.seen, 85))) - s.top)
        A, D, Q = (np.array(c)[:, None] for c in zip(*s.guess)); p = np.array(push, float); on = bool(np.abs(p).sum()); v = np.repeat(np.array(v0, float)[None], len(s.guess), 0); far = 0      # all guesses at once
        for _ in range(4):
            v = v * (1 if on else np.maximum(0, 1 - D * SUB)) + A * s.top * SUB * p
            v = np.where(Q, np.clip(v, -s.top, s.top), v * np.minimum(1, s.top / np.maximum(1e-6, np.linalg.norm(v, axis=1, keepdims=True)))); far = far + v * SUB
        s.err = .97 * s.err + np.minimum(1, np.linalg.norm(far - moved, axis=1) / max(1, s.top * dt))

class Dogfight(Skill):
    name = "dogfight"
    def __init__(self, a):
        super().__init__(a); self.kinds, self.things, self.shots, self.push, self.before = [], [], [], (0, 0), (0, 0); self.aims = [None, None]; self.odd = 0; self.good, self.pressed = None, []; self.id = None; self.pos = None; self.vel = np.zeros(2); self.look = []; self.size = None
        self.trust, self.seen_me, self.aim, self.lost, self.fly, self.shot_v, self.target, self.tried, self.clicks, self.last_click, self.box, self.foe_v = {}, -9.0, None, False, None, None, None, None, 0, -9.0, None, None
    # ---- seeing
    def blobs(self):
        """Everything that stands out from the background, with what it looks like."""
        e = self.eye; full = e.full; k = self.k = max(1.0, e.W / 800); img = cv2.resize(full, (round(e.W / k), round(e.H / k)), interpolation=cv2.INTER_AREA) if k > 1 else full
        few = img[::5, ::5].reshape(-1, 3).astype(int); q = (few >> 4) @ np.array([256, 16, 1]); few = few[q == np.bincount(q).argmax()]; bg = np.median(few, 0)      # the background: the commonest colour
        m = cv2.bitwise_not(cv2.inRange(img, tuple(np.maximum(bg - 44, 0)), tuple(np.minimum(bg + 44, 255)))) >> 7
        n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8); H, W = m.shape; out, todo = [], []; dull, least = self.dull()
        for i in np.argsort(-st[1:, 4])[:70] + 1:
            x, y, w, h, area = (int(v) for v in st[i])
            if area < 7: break
            if area > .06 * m.size or w > .45 * W or h > .45 * H: continue
            part = lab[y:y + h, x:x + w] == i; c4 = img[y:y + h, x:x + w] >> 6; cs = c4[..., 0] * 16 + c4[..., 1] * 4 + c4[..., 2]; todo.append((x, y, w, h, area, part, cs, ce[i]))
            if dull is not None and area > .5 * least:                     # a ship in front of scenery: cut the scenery away and keep the ship as well
                share = dull[cs[part]].mean()
                if .15 < share < .9:
                    rest = cv2.morphologyEx((part & ~dull[cs]).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n2, l2, s2, c2 = cv2.connectedComponentsWithStats(rest, connectivity=8)
                    got = [(int(s2[j][0]) + x, int(s2[j][1]) + y, int(s2[j][2]), int(s2[j][3]), int(s2[j][4]), l2[s2[j][1]:s2[j][1] + s2[j][3], s2[j][0]:s2[j][0] + s2[j][2]] == j, cs[s2[j][1]:s2[j][1] + s2[j][3], s2[j][0]:s2[j][0] + s2[j][2]], c2[j] + (x, y)) for j in range(1, n2) if s2[j][4] > .35 * least]
                    if got: todo.pop(); todo += got
        for x, y, w, h, area, part, cs, mid in todo:
            hist = np.bincount(cs[part], minlength=64) / area
            b = Blob(); b.x, b.y, b.w, b.h, b.area, b.hist = mid[0] * k, mid[1] * k, w * k, h * k, area * k * k, hist; b.edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
            b.axis = None
            if area < 400:
                yy, xx = np.nonzero(part); c = np.cov(np.stack([xx, yy]).astype(float)) + np.eye(2) * .08; l, vec = np.linalg.eigh(c)
                if l[1] > 5 * l[0]: b.axis = vec[:, 1]
            out.append(b)
        return out
    def dull(self):
        """Which colours belong to scenery and to nothing we shoot or steer, and how small the things we shoot can be."""
        flat = [q for q in self.kinds if not q.small and q.passes >= 3 and q.foe < .35]; live = [q for q in self.kinds if q in self.look or not q.small and q.hits >= 3 and q.foe > .6]
        if not flat or len(live) < 2: return None, 0
        return (np.max([q.hist for q in flat], 0) > .1) & (np.max([q.hist for q in live], 0) < .06), min(q.size for q in live) / self.k ** 2
    def classify(self, b, small):
        pool = [q for q in self.kinds if q.small == small]; best = None
        if pool:
            d = np.abs(np.stack([q.hist for q in pool]) - b.hist).sum(1) + (0 if b.edge else .35 * np.abs(np.log(b.area / np.array([q.size for q in pool])))); i = int(d.argmin()); best = pool[i] if d[i] < .75 else None
        if best is None:
            best = Kind(b.hist, b.area, small)
            if len(self.kinds) >= 40: self.kinds.remove(min((q for q in self.kinds if q not in self.look), key=lambda q: (q.last, q.n)))
            self.kinds.append(best)
        elif not b.edge: best.n += 1; best.hist = .95 * best.hist + .05 * b.hist; best.size *= (b.area / best.size) ** .05
        best.last = self.eye.t; return best
    def track(self, big, t):
        """Give each big thing its past: match by where it should be by now and by what it looks like."""
        old = self.things; dt = self.dt; new = []; pairs = []; count = [{}, {}]
        for c, group in zip(count, (old, big)):
            for o in group: c.setdefault(o.kind, []).append(o)
        for i, o in enumerate(old):
            px, py = o.at(t - o.seen) if o.id != self.id or self.fly is None else self.guess
            if o.age == 0:                                                 # just met: guess that it moves like its neighbours of the same kind
                near = [q for q in old if q.kind is o.kind and q.age > 1]
                if near: q = min(near, key=lambda q: abs(q.x - o.x) + abs(q.y - o.y)); px, py = o.x + q.vx * dt, o.y + q.vy * dt
            for j, b in enumerate(big):
                d = np.hypot(px - b.x, py - b.y)
                if not self.look and any(self.before): f = (self.fly.top if self.fly else .25 * self.W) * dt / np.hypot(*self.before); d = min(d, .005 * self.W + np.hypot(o.x + self.before[0] * f - b.x, o.y + self.before[1] * f - b.y), .01 * self.W + np.hypot(o.x + self.before[0] * f / 2 - b.x, o.y + self.before[1] * f / 2 - b.y))      # or it is ours, and went where we pushed
                d += (0 if b.kind is o.kind else .03 * self.W) + (.04 * self.W if o.seen < t - 1.5 * dt else 0) - (.03 * self.W if o.id == self.id else 0)
                only = b.kind is o.kind and len(count[0].get(b.kind, ())) == len(count[1].get(b.kind, ())) == 1                      # the one and only: it can hardly be another
                if d < (.17 if only else .07) * self.W + .15 * max(o.w, o.h) and np.hypot(o.x - b.x, o.y - b.y) < .16 * self.W: pairs.append((d, i, j))
        for i, o in enumerate(old):                                        # what has not stirred is matched first: labels and bars do not trade places
            for j, b in enumerate(big):
                if abs(o.x - b.x) + abs(o.y - b.y) < .003 * self.W and abs(o.w - b.w) + abs(o.h - b.h) < .005 * self.W and o.seen > t - 1.5 * dt: pairs.append((-1, i, j))
        pairs.sort(); ui, uj = set(), set()
        for d, i, j in pairs:
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j); o = old[i]; b = big[j]; o.flash = b.kind is not o.kind; o.odd = getattr(o, "odd", 0) + 1 if o.flash else 0
            if o.odd >= 3: o.kind, o.odd = b.kind, 0
            o.saw(b, t); new.append(o)
        self.gone = [o for i, o in enumerate(old) if i not in ui]
        for j, b in enumerate(big):
            if j not in uj: new.append(Thing(b, t))
        for o in self.gone:                                                # hidden behind something, or blinking: keep it for a moment
            o.flash = False
            if t - o.seen < .5 and o.age > 2 and .02 * self.W < o.at(t - o.seen)[0] < .98 * self.W: new.append(o)
        self.things = new[:80]
        for o in new:
            if o.age > 2: o.kind.moved += .1 * ((np.hypot(o.vx, o.vy) > .02 * self.W) - o.kind.moved)
    def lanes(self, t):
        """Things often fly in a line, each along the path of the one before. If another of its kind came by here going the same way,
        expect this one to go where that one went."""
        roads, tol = {}, .008 * self.W
        for o in getattr(self, "past", []):
            if len(o.trail) >= 4: P = np.array(o.trail); roads.setdefault(o.kind, []).append((P, np.concatenate([P[:-1], P[1:], np.full((len(P) - 1, 1), P[-1, 0]), np.arange(len(P) - 1)[:, None], np.full((len(P) - 1, 1), len(roads.get(o.kind, ())))], 1)))
        every = {k: np.concatenate([q[1] for q in v]) for k, v in roads.items()}
        for o in self.things:
            o.lane = None
            if o.age < 2 or o.id == self.id or o.kind not in every or np.hypot(o.vx, o.vy) < .03 * self.W: continue
            S = every[o.kind]; v = np.array((o.vx, o.vy)); p = np.array((o.x, o.y)); S = S[np.abs(S[:, 1:3] - p).max(1) < .15 * self.W]
            if not len(S): continue
            A = S[:, 1:3]; d = S[:, 4:6] - A; span = S[:, 3] - S[:, 0]; u = np.clip(((p - A) * d).sum(1) / ((d * d).sum(1) + 1e-6), 0, 1); C = A + u[:, None] * d; miss = np.hypot(*(C - p).T); when = S[:, 0] + u * span; ahead = S[:, 6] - when
            ok = (miss < tol) & (when < t - .15) & (ahead > .3) & (np.hypot(*(d / span[:, None] - v).T) < .25 * np.hypot(*v) + .02 * self.W)
            if not ok.any(): continue
            j = int(np.where(ok, np.minimum(ahead, 1.4) - 40 * miss / self.W, -9).argmax()); P = roads[o.kind][int(S[j, 8])][0][int(S[j, 7]) + 1:]; Q = np.concatenate([[(0, *C[j])], P - (when[j], 0, 0)]); Q[:, 1:] += p - C[j]; o.lane = (1.0, Q)
        self.past = [o for o in getattr(self, "past", []) if o.trail[-1][0] > t - 3 and not any(q is o for q in self.things)][-40:] + [o for o in self.things if o.range > .03 * self.W and o.id != self.id]
    def follow_shots(self, small, t, was):
        """Match small fast things by the line they fly along; how fast they go is learned for each kind by vote."""
        unit = self.W / 60; new = []; free = list(small); me = self.pos
        for s in self.shots:                                               # those whose speed is known: they should be right there
            s.hit = None
            if s.v is None: continue
            p = s.p + s.v * self.dt; near = [b for b in free if b.kind is s.kind and np.hypot(*(p - (b.x, b.y))) < .012 * self.W + .12 * np.linalg.norm(s.v) * self.dt]
            if near: b = min(near, key=lambda b: np.hypot(*(p - (b.x, b.y)))); free.remove(b); q = np.array((b.x, b.y)); s.last, s.p = (s.p if not s.miss else s.solid), q; s.solid = q; s.v = .5 * s.v + .5 * (q - s.last) / (self.dt * (1 + s.miss)) if s.age < 3 else s.v; s.age += 1; new.append(s); s.hit = False; s.was_hidden, s.miss = s.miss, 0
            else:
                s.miss += 1; s.end = p; s.hit = True
                if s.miss < 4 and 0 < p[0] < self.W and 0 < p[1] < self.H: s.p = p; new.append(s)      # perhaps it is only flying over something
        self.ended = [s for s in self.shots if s.hit and s.miss == 1]; old = [s for s in self.shots if s.v is None]
        for b in free:
            q = np.array((b.x, b.y)); s = Shot(); s.kind, s.p, s.last, s.v, s.age, s.b, s.hit, s.miss, s.was_hidden, s.solid = b.kind, q, q, None, 0, b, False, 0, 0, q; s.src = None; way = b.axis
            for o in old + new:                                            # vote on how far this kind flies between two pictures
                if o.kind is not b.kind or o.age > 1 or o.p is s.p: continue
                d = q - (o.p if o.v is None else o.last); r = np.linalg.norm(d)
                if r < .015 * self.W or r > .3 * self.W or way is not None and abs(way @ d) < .97 * r: continue
                if b.kind.mine > .5 and me is not None and d @ (q - me) < .9 * r * np.linalg.norm(q - me): continue
                b.kind.saw_speed(round(r / self.dt / unit))
            v = b.kind.speed(unit); src = me if b.kind.mine > .5 else None
            if src is None:                                                # not ours: it came from the nearest big thing, or it is coming for us
                far = [o for o in self.things if o.id != self.id and np.hypot(o.x - b.x, o.y - b.y) < .14 * self.W]
                if far: o = min(far, key=lambda o: np.hypot(o.x - b.x, o.y - b.y)); src = np.array((o.x, o.y)); s.src = o.kind
                elif me is not None: src = 2 * q - me
            if v and src is not None:
                way = (q - src) / max(1, np.linalg.norm(q - src)) if way is None else way * (1 if way @ (q - src) > 0 else -1); s.v = way * v
            new.append(s)
            if me is not None and self.fired and np.linalg.norm(q - me) < .22 * self.W:      # is it one of ours? ours leave us towards the mouse
                fits = 0
                for m in (me, was, (me + was) / 2) if was is not None else (me,): a = self.aimed - m; d = q - m; fits = max(fits, a @ d / max(1, np.linalg.norm(a) * np.linalg.norm(d)))
                b.kind.mine += .12 * ((fits > .96) - b.kind.mine)
        self.shots = new[:90]; ours = max((q for q in self.kinds if q.small and q.mine > .5 and (q.speed(unit) or 0) > .15 * self.W), key=lambda q: q.n, default=None); sp = [np.linalg.norm(s.v) for s in self.shots if s.kind is ours and s.v is not None and s.age > 1 and not s.miss]
        for s in self.shots:
            if s.kind.mine < .3 and s.v is not None and s.age == 2 and not s.miss and s.hit is False:
                v = float(np.linalg.norm(s.v)); self.foe_v = v if self.foe_v is None else .9 * self.foe_v + .1 * v
                if s.src is not None: s.src.fires = min(6.0, s.src.fires + 1)
        if sp: v = float(np.median(sp)); self.shot_v = v if self.shot_v is None else .9 * self.shot_v + .1 * v
    def judge(self, t):
        """Shots that end at a thing say it can be hit; shots that fly on through it say it is scenery."""
        for s in [s for s in self.shots if not s.miss] + self.ended:
            if s.kind.mine < .5 or s.v is None or s.age < 1: continue
            if s.hit and not (.04 * self.W < s.end[0] < .96 * self.W and .04 * self.W < s.end[1] < self.H - .04 * self.W): continue                       # it left the picture
            a, b = (s.solid, s.end) if s.hit else (s.last, s.p); d = b - a; L = max(1e-6, d @ d)
            for o in self.things + self.gone:
                if o.id == self.id or o.age < 2 or o.edge: continue
                u = float(np.clip(((o.x, o.y) - a) @ d / L, 0, 1)); r = np.hypot(*(a + u * d - (o.x, o.y))); size = min(o.w, o.h)
                if s.hit and r < .9 * size and (o.flash or o in self.gone): o.kind.hits += 1; o.struck = t
                elif not s.hit and r < .3 * size and .1 < u < .9 and not o.flash and o.seen == t and np.hypot(*(b - (o.x, o.y))) > .5 * size: o.kind.passes += 1
    # ---- who are we
    def find_me(self, t):
        push = np.array(self.before, float); n = np.linalg.norm(push); stuck = False
        if self.pos is not None and self.id in {o.id for o in self.things if o.seen == t}:                                       # pushing without moving, near the rim of the picture: that is as far as it goes
            o = next(o for o in self.things if o.id == self.id)
            for i, (p, lim) in enumerate(((o.x, self.W), (o.y, self.H))):
                if push[i] < 0 and p < .18 * lim and self.pos[i] - p < .003 * self.W: self.box[i] = p; stuck = True
                if push[i] > 0 and p > .82 * lim and p - self.pos[i] < .003 * self.W: self.box[i + 2] = p; stuck = True
                self.box[i] = min(self.box[i], p); self.box[i + 2] = max(self.box[i + 2], p)
        for o in self.things:
            if o.seen < t or o.age < 1 or stuck and o.id == self.id: continue
            d = np.array((o.x - o.pts[-2][1], o.y - o.pts[-2][2])) if len(o.pts) > 1 else np.zeros(2); r = np.linalg.norm(d); k = o.id
            steps = np.diff(np.array(o.pts)[:, 1:], axis=0); steady = len(steps) >= 2 and r > 0 and np.hypot(*(steps - steps.mean(0)).T).max() < .15 * r      # drifting along evenly is no sign of obeying
            if n and not steady and r > .004 * self.W and d @ push > .8 * n * r and all(d @ u < .6 * r for u in o.obeyed): o.obeyed.append(d / r)               # going our way once proves nothing: it has to follow us round a corner
            if n and not (steady and d @ push > .8 * n * r): self.trust[k] = .93 * self.trust.get(k, 0) + ((1 if d @ push > .8 * n * r else -.7) if r > .004 * self.W else -.12)
        live = {o.id: o for o in self.things}; self.trust = {k: v for k, v in self.trust.items() if k in live}; me = live.get(self.id)
        if me is not None and self.trust.get(me.id, 0) < -4: me = None; self.look = []
        rival = max((q for q in self.trust if len(live[q].obeyed) > 1 and live[q].seen == t and live[q].kind.hits < 3), key=self.trust.get, default=None)
        if me is not None and rival is not None and self.trust[rival] > max(3.5, self.trust.get(me.id, 0) + 3): me = live[rival]; self.look = []                                       # another thing obeys much better
        self.odd = self.odd + 1 if me is not None and self.look and me.kind not in self.look else 0
        if me is None or me.seen < t or self.odd > 5:                                      # out of sight: the thing that looks like us, or the one that obeys best
            alike = [o for o in self.things if o.kind in self.look and o.seen == t and .7 < max(o.w, o.h) / self.size < 1.4 and (o.range > .02 * self.W or t - o.born < 1) and (t - self.seen_me > .6 or np.hypot(o.x - self.pos[0], o.y - self.pos[1]) < .15 * self.W)] if self.size else []
            if self.pos is not None and self.size and t - self.seen_me < 1 and (near := [o for o in self.things if o.seen == t and o.id != self.id and .75 < max(o.w, o.h) / self.size < 1.33 and np.hypot(o.x - self.guess[0], o.y - self.guess[1]) < (.08 if t - o.born < .5 else .04) * self.W]):
                me = min(near, key=lambda o: np.hypot(o.x - self.guess[0], o.y - self.guess[1])); self.trust[me.id] = max(-2.0, self.trust.get(me.id, 0))      # it changed its looks but it is where we should be
            elif alike: me = min(alike, key=lambda o: np.hypot(o.x - self.pos[0], o.y - self.pos[1]) - 100 * self.trust.get(o.id, 0))
            else:
                if t - self.seen_me > 6: self.look = []
                best = max((q for q in self.trust if len(live[q].obeyed) > 1), key=self.trust.get, default=None)
                if best is not None and self.trust[best] > (5 if self.look else 2) and live[best].seen == t: me = live[best]
        if me is not None and me.seen == t:
            p = np.array((me.x, me.y))
            if self.fly is None: self.fly = Flight(.25 * self.W)
            if self.pos is not None and me.id == self.id and self.seen_me == self.was and not stuck: self.fly.learn(self.v0, self.before, p - self.pos, self.dt)
            jump = self.pos is None or me.id != self.id; self.id = me.id
            if jump: v = np.array((me.vx, me.vy))
            elif stuck: v = (p - self.pos) / self.dt
            else: v = self.fly.fly(self.v0, push, 4)[-1]; v = v + .5 * ((p - self.pos) / self.dt - sum(self.fly.fly(self.v0, push, 4)) / 4)
            self.pos, self.vel, self.seen_me, self.clicks = p, v, t, 0
            if self.pressed and self.trust.get(me.id, 0) > 5: self.good = self.pressed[-1]; self.pressed = []
            if self.trust.get(me.id, 0) > 3 and me.kind.hits < 3 and len(me.obeyed) > 1: self.look = [q for q in self.look if q is not me.kind][-3:] + [me.kind]; self.sizes = (getattr(self, 'sizes', []) + [max(me.w, me.h)])[-40:]; self.size = float(np.median(self.sizes))
        elif self.pos is not None:                                         # not in the picture: where we should be by now
            vs = self.fly.fly(self.vel, push, 4); self.pos = np.clip(self.pos + sum(vs) * SUB, self.box[:2], self.box[2:]); self.vel = vs[-1]
        self.v0 = self.vel; self.was = t
        if self.fly is not None and self.pos is not None: self.guess = np.clip(self.pos + sum(self.fly.fly(self.vel, np.array(self.push, float), 4)) * SUB, self.box[:2], self.box[2:])      # where we will be in the next picture
    # ---- deciding
    def step(self):
        e, t = self.eye, self.eye.t; self.W, self.H = e.W, e.H; self.dt = min(.6, max(.05, t - getattr(self, "last_t", t - .2))); self.last_t = t; self.was = getattr(self, "was", -9)
        self.box = np.array((.03 * e.W, .03 * e.W, .97 * e.W, e.H - .03 * e.W)) if self.box is None else self.box; blobs = self.blobs(); mean = (self.size or .05 * e.W) ** 2; big, small = [], []
        for b in blobs: s = b.area < .075 * mean or b.axis is not None and b.area < .35 * mean; b.kind = self.classify(b, s); (small if s else big).append(b)
        big = [b for b in big if not any(o is not b and b.area < .5 * o.area and abs(o.x - b.x) < .4 * o.w and abs(o.y - b.y) < .4 * o.h for o in big)]                       # the core of a ring belongs to the ring
        spots, self.spots = getattr(self, "spots", None), np.array([(b.x, b.y) for b in small] or [(-99.0, -99.0)])                     # small things that stand still are lamps and letters, not shots
        if spots is not None: small = [b for b in small if np.abs(spots - (b.x, b.y)).sum(1).min() > .003 * self.W]
        self.aims = [self.aims[1], self.aim]; self.fired = self.aims[0] is not None; self.aimed = self.aims[0]
        was = self.pos; self.track(big, t); self.find_me(t); self.follow_shots(small, t, was); self.judge(t); self.lanes(t)
        p = self.prog(); self.begin = getattr(self, 'begin', t); self.lost = t - self.seen_me > (2.6 if self.look else 1.6) and t > self.begin + 4
        if self.lost and t - self.last_click > min(3, 1 + .4 * self.clicks): return self.again(p, t)
        if self.pos is None or not self.look: return self.explore(p, t)
        self.first = getattr(self, 'first', t)
        foes = self.targets(t); way = self.steer(foes, t); at = self.shoot(foes, way, t); self.before, self.push = self.push, tuple(WAYS[way])
        keys = [self.b.dirs.get("right" if self.push[0] > 0 else "left") if self.push[0] else None, self.b.dirs.get("down" if self.push[1] > 0 else "up") if self.push[1] else None]; self.aim = np.array(at)
        self.why = f"{len(foes)} targets, shots {self.shot_v or 0:.0f}, top {self.fly.top:.0f}, risk {self.risk:.2f}"
        return p.hold(keys, 300, at, "left")
    def explore(self, p, t):
        """Not sure which thing is ours: fly a little pattern, long enough each way to see what follows."""
        i = [1, 3, 2, 4, 5, 8, 6, 7][int(t / .6) % 8]; self.before, self.push = self.push, tuple(WAYS[i]); c = self.pos if self.pos is not None else np.array((.5 * self.W, .55 * self.H)); foes = [o for o in self.things if o.range > .02 * self.W and o.id != self.id]
        foes = [o for o in foes if o.kind.foe > .35 and .08 * self.H < o.y] or foes; at = min(foes, key=lambda o: np.hypot(o.x - c[0], o.y - c[1])).at(.45) if foes else (.8 * self.W, .5 * self.H); self.aim = np.array(at); self.why = "finding my ship"
        keys = [self.b.dirs.get("right" if self.push[0] > 0 else "left") if self.push[0] else None, self.b.dirs.get("down" if self.push[1] > 0 else "up") if self.push[1] else None]
        return p.hold(keys, 300, at, None if self.lost else "left")      # in a menu a stray shot is a click
    def again(self, p, t):
        """Our ship has been gone too long: probably a menu. Press what started the game last time, then anything like a button."""
        near = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1]) < 20; first = self.good or (self.a.spot if getattr(self.a, "how", "") == "click" else None); found = self.eye.buttons()[:4]
        col = sorted((b for b in found if found and abs(b[0] - found[0][0]) < .02 * self.W), key=lambda b: b[1])      # buttons in a column are evenly spaced, and the faintest is easily missed: try one place above the first
        if len(col) > 1 and .03 * self.H < col[1][1] - col[0][1] < .2 * self.H: found = [(col[0][0], 2 * col[0][1] - col[1][1])] + found
        spots = ([first] if first else []) + [b for b in found if not first or not near(b, first)] or [(self.W / 2, self.H / 2)]
        self.before = self.push = (0, 0); self.aim = None; self.last_click = t; self.clicks += 1; self.why = "my ship is gone: looking for a way to play again"
        s = min(spots, key=lambda q: sum(near(q, c) for c in self.pressed)); self.pressed = self.pressed[-30:] + [s]; p.click(*s).hold((), 200); return p      # the one pressed least
    def targets(self, t):
        out = []
        for o in self.things:
            still = o.range < .012 * self.W or o.age > 4 and np.ptp([q[1] for q in o.pts]) + np.ptp([q[2] for q in o.pts]) < .004 * self.W
            if o.id == self.id or o.kind in self.look or o.age < 1 or still and (not (self.box[0] <= o.x <= self.box[2] and self.box[1] <= o.y <= self.box[3]) or o.kind.hits < 2 and (o.born < getattr(self, 'first', t) + 5 or o.kind.passes >= 1)): continue                 # lives and scores along the rim, and what was there from the start, are not targets
            o.foe = o.kind.foe * (.4 if still and o.kind.hits < 2 else .6 if still else 1)
            if o.kind.passes >= 2 and o.foe < .35: continue
            out.append(o)
        return out
    def gifts(self, t):
        """Small things that turned up during play and keep still are often there to be taken. Touch one; if that costs us our ship, never again."""
        out = []; m = self.size or .04 * self.W; when, kind = getattr(self, 'touched', (-9, None))
        if kind and .3 < t - when < 1.2 and t - self.seen_me > .3: kind.bad = True
        for o in self.things:
            if o.id == self.id or o.range > .012 * self.W or o.age < 3 or o.born < self.first + 5 or getattr(o, "dud", 0) > 2 or getattr(o.kind, 'bad', False) or not .05 * m * m < o.area < 1.5 * m * m or o.kind.small: continue
            if not (self.box[0] < o.x < self.box[2] and self.box[1] < o.y < self.box[3]): continue
            if np.hypot(o.x - self.pos[0], o.y - self.pos[1]) < .5 * m: o.dud = getattr(o, "dud", 0) + 1; self.touched = (t, o.kind)
            if o.age >= 8 and o.kind.hits < 2: out.append(o)
        return out
    def steer(self, foes, t):
        """Try every way to go now and a little later, and take the one that stays clear of trouble and in a good place to shoot from."""
        n = 24; v = self.fly.fly(self.vel, np.array(self.push, float), 4); start = self.pos + sum(v) * SUB; A, B = np.repeat(np.arange(9), 9), np.tile(np.arange(9), 9)
        vs = self.fly.fly(np.repeat(v[-1][None], 81, 0), [WAYS[A] if i < 8 else WAYS[B] for i in range(n)], n); m = .5 * (self.size or .04 * self.W); P = start + np.cumsum(np.stack(vs), 0) * SUB; P = np.clip(P, self.box[:2], self.box[2:]); q = STEP + SUB * (1 + np.arange(n))
        X, Y, R, G = [], [], [], []
        gifts = self.gifts(t)
        for o in foes:
            if o in gifts: continue
            x, y = o.at(q); X.append(x); Y.append(y); R.append(np.full(n, .42 * m * 2 + .42 * min(o.w, o.h)) + .02 * self.W * q); G.append(min(1, o.foe * 2))
        for s in self.shots:
            if s.kind.mine > .5 or s.miss > 1: continue
            if s.v is None or np.linalg.norm(s.v) < .12 * self.W: continue
            u = s.v; X.append(s.p[0] + u[0] * q); Y.append(s.p[1] + u[1] * q); R.append(np.full(n, .5 * m * 2 + .006 * self.W)); G.append(1.0)
        shy = [o for o in foes if o.kind.fires >= 2 and o.seen > t - .3] if self.foe_v else []
        for o in sorted(shy, key=lambda o: np.hypot(o.x - start[0], o.y - start[1]))[:6]:         # it may fire at where we are at any moment: do not be there when that arrives
            u = start - (o.x, o.y); r = np.linalg.norm(u); u = u / max(1, r) * self.foe_v
            X.append(o.x + u[0] * (q - STEP)); Y.append(o.y + u[1] * (q - STEP)); R.append(np.full(n, .5 * m * 2 + .006 * self.W)); G.append(self.p["dog_guess"])
        cost = np.zeros(81)
        if X:
            X, Y, R, G = np.stack(X), np.stack(Y), np.stack(R), np.array(G); d = np.hypot(P[None, ..., 0] - X[..., None], P[None, ..., 1] - Y[..., None]) / R[..., None]
            hit = (np.clip(1.9 - d, 0, .9) / .9) ** 2 * .35 + (d < 1); hit = hit * (.97 ** np.arange(n))[None, :, None]; cost += (hit.max(1) * G[:, None]).sum(0) * 10
        self.risk = float(cost.min()); end = P[[7, 15, 23]].mean(0); lo, hi = self.box[:2], self.box[2:]; u = (end - lo) / (hi - lo); cost += 6 * np.clip(.1 - np.minimum(u, 1 - u).min(1), 0, 1)
        cost += .6 * np.hypot(*(u - .5).T)
        real = [o for o in foes if o.foe > .3]
        for o in gifts[:3]: cost += 4 * np.minimum(.4, np.hypot(P[..., 0] - o.x, P[..., 1] - o.y) / self.W).mean(0)
        if real: g = np.min([np.abs(np.hypot(end[:, 0] - o.at(.8)[0], end[:, 1] - o.at(.8)[1]) - .3 * self.W) for o in real], 0) / self.W; cost += 2 * g
        if shy:                                                             # stay so far from what shoots that a shot can be seen and dodged
            near = np.min([np.hypot(end[:, 0] - o.at(.8)[0], end[:, 1] - o.at(.8)[1]) for o in shy], 0); cost += self.p["dog_shy"] * np.clip(1 - near / (self.p["dog_room"] * self.foe_v), 0, 1)
        cost += .05 * (A == 0) - .04 * (WAYS[A] == np.array(self.push)).all(1); return int(A[cost.argmin()])
    def shoot(self, foes, way, t):
        """Where to point: at the thing we are most likely to hit soon, where it will be when the shot gets there."""
        v = self.fly.fly(self.vel, np.array(self.push, float), 4); me = self.pos + sum(v) * SUB; w = self.fly.fly(v[-1], WAYS[way], 4); me = me + (w[0] + w[1]) * SUB; wait = STEP + .1; sv = self.shot_v or .5 * self.W; best = None
        for o in foes:
            q = wait
            for _ in range(4): x, y = o.at(q); q = wait + np.hypot(x - me[0], y - me[1]) / sv
            x, y = o.at(q)
            if not (0 < x < self.W and 0 < y < self.H): continue
            f = q - wait; o.sent = [s for s in o.sent if s > t - .1]; err = .008 * self.W + (.12 * self.W if o.age < 3 else .02 * self.W if o.lane is not None else .02 * self.W + .25 * np.hypot(o.ax, o.ay)) * f; p = min(1, .5 * min(o.w, o.h) / err)
            worth = o.foe ** 2 * p / (.35 + f) * (1.25 if o is self.target else 1) / (1 + .25 * len(o.sent))
            if best is None or worth > best[0]: best = (worth, o, (x, y), f)
        if best is None: self.target = None; return tuple(self.aim) if self.aim is not None else (self.W * .75, self.H / 2)
        _, o, at, f = best; self.target = o; o.sent.append(t + wait + f); d = np.array(at) - me; r = np.linalg.norm(d); at = me + d * max(1, .12 * self.W / max(1, r)); return tuple(np.clip(at, 1, (self.W - 2, self.H - 2)))

class Blob: pass
class Shot: pass
