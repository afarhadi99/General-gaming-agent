"""Keep a ball in play, and make each return count.

The ball is followed through its bounces off walls and bricks by a small simulation, so we know early where it lands. What our paddle does
to the ball is not assumed: a few simple laws (it mirrors, the place it lands on sets the angle, a moving paddle adds spin) are compared
with the returns seen so far, and the best one is used to try out every return we could make. Against bricks the return that clears the
most per second wins; against an opponent, the one that lands furthest out of their reach.

Everything is measured along the paddle's line (a) and away from it into the court (d), so all four sides of a screen are the same."""
import math
import cv2, numpy as np
from skills import Skill, Me
from between import chain, spots, straight

LAWS = ("mirror", "place", "angle", "nudge", "spin", "drag")
def law(name, k, va, vd, off, m):
    """Speed along the line after a hit, for a ball coming in at (va, -vd) that lands at off (-1 to 1) on a paddle moving m (-1, 0, 1)."""
    s = math.hypot(va, vd)
    if name == "place": return k * off * s
    if name == "angle": return vd * math.tan(max(-1.3, min(1.3, k * off)))
    if name == "nudge": return va + k * off * s
    if name == "spin": return va - k * m * abs(va)
    if name == "drag": return va + k * m * s
    return va

def gap(a, b):
    """How different two pictures are, by the channel that differs most."""
    x, y, z = cv2.split(cv2.absdiff(a, b)); return cv2.max(cv2.max(x, y), z)

class Rally(Skill):
    name = "paddle"; peeks = True
    LAG = .2                                                       # a reply takes effect one decision later
    def __init__(self, a):
        super().__init__(a); self.deaf = {1: 0, -1: 0}; self.notme = None; b = self.b; self.mice = not b.dirs and b.mouse; self.me = [Me(), Me()]; self.push = (0, 0); self.probe = 0
        self.i = {"x": 0, "y": 1}.get(b.axis); self.bar = self.opp = None; self.speed = self.oppspeed = None; self.plan = {}; self.mouse = None; self.slip = 0.0
        self.old = self.back = None; self.balls = []; self.look = None; self.hits = []; self.pend = None; self.bricks = np.zeros((0, 4)); self.pace = 1.0; self.known = []; self.doubt = set(); self.votes = []; self.real = []; self.ghosts = []; self.taken = []
        self.lo = self.hi = self.far = None; self.lines = None; self.walls_seen = {}; self.n = 0; self.quiet = 0.0; self.lost_since = None; self.lost_long = False; self.oppseen = {}; self.want = None; self.alive = -9.0; self.keep = []

    # ---- seeing -------------------------------------------------------------------------------------------------------------------
    def picture(self):
        f = self.eye.full; self.z = z = 2 if f.shape[1] > 1100 else 1
        img = cv2.resize(f, (f.shape[1] // z, f.shape[0] // z), interpolation=cv2.INTER_AREA) if z > 1 else f
        if self.old is None or self.old.shape != img.shape: self.old = self.back = img.copy(); self.age = np.zeros(img.shape[:2], np.uint8); self.heat = np.zeros(img.shape[:2], np.float32)
        _, calm = cv2.threshold(gap(img, self.old), 13, 255, cv2.THRESH_BINARY_INV); self.age = cv2.bitwise_and(cv2.add(self.age, 1), calm)
        cv2.copyTo(img, cv2.compare(self.age, 3, cv2.CMP_GE), self.back); cv2.accumulateWeighted(cv2.bitwise_not(calm), self.heat, .08); self.prev, self.old, self.img = self.old, img, img

    def find(self, bar, im=None):
        """Where this paddle is now along its line, or None."""
        i, z = self.i, 1; t = bar["pic"]; x0 = int(bar["at"]); im = self.img if im is None else im
        strip = im[max(0, x0):x0 + t.shape[0], :] if i == 0 else im[:, max(0, x0):x0 + t.shape[1]]
        if strip.shape[0] < t.shape[0] or strip.shape[1] < t.shape[1]: return None
        r = cv2.matchTemplate(strip, t, cv2.TM_SQDIFF).ravel(); k = int(r.argmin()); err = math.sqrt(max(0, r[k]) / t.size)
        if err > 45: return None
        sub = 0.0
        if 0 < k < len(r) - 1 and r[k - 1] + r[k + 1] > 2 * r[k]: sub = .5 * (r[k - 1] - r[k + 1]) / (r[k - 1] + r[k + 1] - 2 * r[k])
        return k + sub + t.shape[1 - i] / 2

    def make_bar(self, o):
        i, z = self.i, self.z; x, y, w, h = o.left / z, o.top / z, o.w / z, o.h / z; H, W = self.img.shape[:2]; pad = 3
        # its exact edges: the blob was measured on a smaller picture
        x0, y0, x1, y1 = [int(v) for v in (max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad))]
        pic = self.img[y0:y1, x0:x1].copy(); c = pic[pic.shape[0] // 2, pic.shape[1] // 2].astype(int); m = np.abs(pic.astype(int) - c).max(2) < 60
        ys, xs = np.flatnonzero(m.mean(1) > .4), np.flatnonzero(m.mean(0) > .4)
        if not len(ys) or not len(xs): return None
        a, b, e, f = x0 + xs[0], x0 + xs[-1] + 1, y0 + ys[0], y0 + ys[-1] + 1
        p, q, u, v = max(0, a - 2), min(W, b + 2), e, f
        if i == 1: p, q, u, v = a, b, max(0, e - 2), min(H, f + 2)
        return {"pic": self.img[u:v, p:q].copy(), "at": u if i == 0 else p, "size": (b - a, f - e)[i], "face": ((e, f), (a, b))[i], "pos": ((a + b) / 2, (e + f) / 2)[i], "missed": 0}

    def seek_me(self):
        """Wiggle, and see which bar follows. Returns a Program until we know."""
        e = self.eye; e.track(); keep = e.tracks; L = (e.W, e.H); got = None
        for i in ((0, 1) if self.i is None else (self.i,)):
            e.tracks = [o for o in keep if (o.w, o.h)[i] > 1.8 * (o.w, o.h)[1 - i] and .03 * L[i] < (o.w, o.h)[i] < .4 * L[i] and not (self.notme and self.notme[0] == i and abs((o.y, o.x)[i] - self.notme[1]) < .05 * L[1 - i])]
            m = self.me[i].update(e, self.push if self.mice else (self.push[0] * (i == 0), self.push[1] * (i == 1)), "xy"[i])
            if m is not None: got = (i, m)
        e.tracks = keep; self.probe += 1
        if got and self.probe > 4 and got[1] in keep:
            was, self.i = self.i, got[0]; self.bar = self.make_bar(got[1])
            if self.bar:
                c = sum(self.bar["face"]) / 2; self.side = 1 if c < (e.H, e.W)[self.i] / self.z / 2 else -1; self.line = self.bar["face"][1 if self.side > 0 else 0]      # the edge the ball meets
                self.speed = 9e3 if self.mice else self.speed or .5 * L[self.i] / self.z; self.last = None; self.lost_since = None; self.lost_long = False; self.survey(); return None
            self.i = was
        if self.lost_since and e.t - self.lost_since > 4: self.notme = None
        self.lost_since = e.t if self.lost_since is None else self.lost_since; self.lost_long = e.t - self.lost_since > 5; d = 1 if self.probe % 4 < 2 else -1; self.push = (d, d); self.why = "finding my paddle"
        p = self.prog()
        if self.mice: return p.hold((), 200, ((.5 + .12 * d) * e.W, (.5 + .12 * d) * e.H))
        ds = self.b.dirs; return p.hold(ds.get("right" if d > 0 else "left") if self.i != 1 else ds.get("down" if d > 0 else "up"), 200)

    def to_ad(self, x, y): return ((x, (y - self.line) * self.side) if self.i == 0 else (y, (x - self.line) * self.side))

    def survey(self):
        """Bricks and walls. Bricks: plain rectangles that come in sets. Walls: long straight edges around the court."""
        im = self.back; self.ref = im.copy(); g = np.zeros(im.shape[:2], bool); dx, dy = gap(im[:, 1:], im[:, :-1]) > 26, gap(im[1:], im[:-1]) > 26
        g[:, 1:] |= dx; g[1:] |= dy; g[:, :-1] |= dx; g[:-1] |= dy; n, lab, st, _ = cv2.connectedComponentsWithStats((~g).astype(np.uint8), connectivity=4); P = self.bar["size"]; out = []
        for x, y, w, h, area in st[1:]:
            if w < 5 or h < 5 or area < .8 * w * h or w > 1.6 * P and h > .5 * P or w > 3 * P or h > 1.6 * P or w * h > 1.5 * P * P: continue
            c = im[y + h // 2, x + w // 2].astype(int); inner = im[y + 1:y + h - 1, x + 1:x + w - 1].reshape(-1, 3)
            if inner.std(0).max() > 16: continue
            out.append((x - 1, y - 1, x + w + 1, y + h + 1, *c))
        sizes = {}
        for r in out: sizes.setdefault((r[3] - r[1]) if self.i == 0 else (r[2] - r[0]), []).append(r)
        R, face = [], self.bar["face"]
        for k, rs in sizes.items():
            near = sum(len(v) for q, v in sizes.items() if abs(q - k) <= 1)
            for r in rs:
                a = [self.to_ad(r[0], r[1]), self.to_ad(r[2], r[3])]; d0, d1 = sorted((a[0][1], a[1][1])); a0, a1 = sorted((a[0][0], a[1][0]))
                known = any(self.same(r, q) for q in self.known)
                if near >= 3 and not known and len(self.known) < 60: self.known.append((r[2] - r[0], r[3] - r[1], *r[4:7]))      # the last one of a set is still a brick
                if (near >= 3 or known) and d0 > 1.5 * (face[1] - face[0]) and not any(self.same(r, q) for q in self.ghosts): R.append((a0, a1, d0, d1, *r))
        self.bricks = np.array([] if self.opp else R, float).reshape(-1, 11)      # against an opponent, what looks like bricks is decoration
        # walls
        h, w = im.shape[:2]; need = max(2.5 * P, .15 * min(h, w)); E = []
        for axis, D in ((0, dy), (1, dx)):                         # 0: horizontal edges, found row by row
            M = D.astype(np.uint8) if axis == 0 else D.T.astype(np.uint8).copy(); M = M.copy()
            for b in self.bricks:
                x0, y0, x1, y1 = [int(v) for v in b[4:8]]; q = (y0 + 3, y1 - 3, x0 + 3, x1 - 3) if axis == 0 else (x0 + 3, x1 - 3, y0 + 3, y1 - 3); M[max(0, q[0]):q[1], max(0, q[2]):q[3]] = 0
            M = cv2.morphologyEx(cv2.dilate(M, np.ones((2, 1), np.uint8)), cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8)); M = cv2.erode(M, np.ones((1, int(need)), np.uint8))
            rows = M.any(1); E.append([(j, *np.flatnonzero(M[j])[[0, -1]]) for j in np.flatnonzero(rows)])
        self.edges = {"a": E[1 - self.i], "d": E[self.i]}; self.lines = None

    def same(self, r, q): return abs((r[2] - r[0]) - q[0]) < 3 and abs((r[3] - r[1]) - q[1]) < 3 and max(abs(r[4 + k] - q[2 + k]) for k in range(3)) < 30

    def walls(self, a, d, r):
        """The walls nearest to the ball, from the edges we saw; corrected later by real bounces."""
        c = lambda v: (v - self.line) * self.side                   # an across coordinate as a distance
        A = [j + .5 for j, p, q in self.edges["a"]]; half = max(2.0, r)
        if len(self.bricks): u, v = self.bricks[:, 0].min() + 6, self.bricks[:, 1].max() - 6; A = [x for x in A if not u < x < v]
        lo = [x for x in A if x < a - half + 2]; hi = [x for x in A if x > a + half - 2]; D = [c(j + .5) for j, p, q in self.edges["d"]]; top = max([b[3] for b in self.bricks], default=0)
        self.lo = max(lo, default=None); self.hi = min(hi, default=None); self.far = min([x for x in D if x > max(d + half, top, .5 * self.bar["size"])], default=None); H = self.img.shape[1 - self.i]; W = self.img.shape[self.i]
        self.lo = (self.lo if self.lo is not None else 0) + r; self.hi = (self.hi if self.hi is not None else W) - r
        self.far = (self.far if self.far is not None else (H - self.line if self.side > 0 else self.line)) - r

    def sweep(self, wide=False):
        """Small things that are not part of the still picture: (a, d, size, colour)."""
        b = self.bar; H, W = self.img.shape[:2]; x0, y0, x1, y1 = 0, 0, W, H
        if self.look and not wide:                                  # only the court
            q = [int(v) for v in (max(0, self.lo - 12), self.hi + 12)]; c = sorted(int(max(0, self.line + self.side * v)) for v in (-1.5 * b["size"], self.far + 12)); x0, x1, y0, y1 = (*q, *c) if self.i == 0 else (*c, *q)
        im = self.img[y0:y1, x0:x1]; D = np.zeros((H, W), np.uint8); D[y0:y1, x0:x1] = m = cv2.compare(gap(im, self.back[y0:y1, x0:x1]), 28, cv2.CMP_GT)
        if self.look: c = self.look[1]; D[y0:y1, x0:x1] = cv2.bitwise_and(m, cv2.inRange(im, tuple(v - 95 for v in c), tuple(v + 95 for v in c)))
        for q in (b, self.opp) if self.opp else (b,):
            z = int(q["pos"] - q["size"] / 2) - 1, int(q["pos"] + q["size"] / 2) + 2; f = q["face"]
            if self.i == 0: D[f[0]:f[1], max(0, z[0]):z[1]] = 0
            else: D[max(0, z[0]):z[1], f[0]:f[1]] = 0
        D = cv2.bitwise_and(D, cv2.compare(self.heat, 75.0, cv2.CMP_LT))[y0:y1, x0:x1]      # a counter that flickers all the time is not a ball
        n, _, st, ce = cv2.connectedComponentsWithStats(D, connectivity=8); out = []; P = b["size"]
        for (x, y, w, h, area), (cx, cy) in zip(st[1:], ce[1:]):
            if area < 6 or max(w, h) > max(.8 * P, 14) or not .4 < w / h < 2.5: continue
            if self.look and not .45 * self.look[0] < (w + h) / 2 < 1.7 * self.look[0]: continue
            cx += x0; cy += y0; a, d = self.to_ad(cx + .5, cy + .5)
            if float((gap(self.img[y0 + y:y0 + y + h, x0 + x:x0 + x + w], self.prev[y0 + y:y0 + y + h, x0 + x:x0 + x + w]) > 20).mean()) < .25: continue      # it has not moved
            if self.look and (self.lo - 9 < a < self.hi + 9 and d < self.far + 9) == wide: continue      # wide: only what lies outside
            out.append((a, d, (w + h) / 2, self.img[int(cy), int(cx)]))
        return out[:40]

    # ---- the ball -----------------------------------------------------------------------------------------------------------------
    def fly(self, a, d, va, vd, tmax=9.0, ghost=False, gone=(), home=True):
        """Follow a ball until it reaches our line (or the opponent's, or the time is up). Returns a, d, va, vd, time, bricks hit, how it ended."""
        t, hit = 0.0, list(gone); B = self.bricks; r = self.r; lo, hi, far = self.lo, self.hi, self.far; use = len(B) > 0 and not ghost
        if use: A0, A1, D0, D1 = B[:, 0] - r, B[:, 1] + r, B[:, 2] - r, B[:, 3] + r; alive = np.ones(len(B), bool); alive[hit] = False
        for _ in range(24):
            te, what = tmax - t, "time"
            if va > 1e-6 and (hi - a) / va < te: te, what = max(0, (hi - a) / va), "a"
            elif va < -1e-6 and (lo - a) / va < te: te, what = max(0, (lo - a) / va), "a"
            if vd > 1e-6 and (far - d) / vd < te: te, what = max(0, (far - d) / vd), "far"
            elif vd < -1e-6 and -d / vd < te and home: te, what = max(0, -d / vd), "home"
            if use:
                ia, id_ = 1 / (va if abs(va) > 1e-6 else 1e-6), 1 / (vd if abs(vd) > 1e-6 else 1e-6); t0, t1, u0, u1 = (A0 - a) * ia, (A1 - a) * ia, (D0 - d) * id_, (D1 - d) * id_
                ea, ed = np.minimum(t0, t1), np.minimum(u0, u1); enter = np.maximum(ea, ed); ok = alive & (enter < np.minimum(np.maximum(t0, t1), np.maximum(u0, u1))) & (enter > -1e-3) & (enter < te)
                if ok.any(): k = int(np.where(ok, enter, 1e9).argmin()); te, what = max(0.0, float(enter[k])), ("ba" if ea[k] > ed[k] else "bd"); alive[k] = False; hit.append(k)
            a += va * te; d += vd * te; t += te
            if what in ("time", "home"): break
            if what == "far" and self.opp: break
            if what in ("a", "ba"): va = -va
            else: vd = -vd
        return a, d, va, vd, t, hit[len(gone):], what

    def ahead(self, b, dt):
        """Where a ball is after dt, our own return included. Also says when and where it met our line, if it did."""
        r = self.fly(b["a"], b["d"], b["va"], b["vd"], dt)
        if r[6] != "home" or b["d"] < 0: return (r, None) if r[6] != "home" else (self.fly(b["a"], b["d"], b["va"], b["vd"], dt, home=False), None)
        t = self.eye.t - dt + r[4]; p = self.where[-2][1] if len(self.where) > 1 else self.bar["pos"]; p += (self.bar["pos"] - p) * r[4] / dt; off = (r[0] - p) / (self.bar["size"] / 2)
        if abs(off) > 1.25: return self.fly(b["a"], b["d"], b["va"], b["vd"], dt, home=False), None
        q = self.fly(r[0], 0.01, *self.out(r[2], -r[3], off, self.moving(t)), dt - r[4], gone=r[5]); return (*q[:4], dt, r[5] + q[5], q[6]), (r[4], r[0])

    def follow(self, t):
        """Match what we see now to the balls we know, and measure their speed between bounces."""
        dt = self.eye.dt; seen = self.sweep(); near = lambda q: next((b for b in self.balls if math.hypot(q[0] - b["a0"], q[1] - b["d0"]) < 1.2 * b["s"] * dt * (1 + b["miss"]) + 8), None)
        if self.balls and not any(near(q) for q in seen): seen += [q for q in self.sweep(True) if near(q)]      # gone: perhaps we took something else for the wall
        used = set(); keep = []
        for b in self.balls:
            r, way = self.ahead(b, dt); g = self.fly(b["a"], b["d"], b["va"], b["vd"], dt, True, home=False) if r[5] else r
            best = None; alone = len(seen) == 1 and len(self.balls) == 1; reach = (1.15 if b["sure"] > 1 else 1.7) * b["s"] * dt * (1 + b["miss"]) + 8
            for j, s in enumerate(seen):
                if j in used: continue
                e = min(math.hypot(s[0] - q[0], s[1] - q[1]) for q in (r, g)); far = math.hypot(s[0] - b["a0"], s[1] - b["d0"])
                if (e < 12 + .3 * b["s"] * dt or far < reach or alone) and (best is None or e < best[0]): best = (e, j)
            if best is None:                                        # out of sight: trust the path for a while
                if b["miss"] < min(7, b["n"] // 2): b.update(a=r[0], d=r[1], va=r[2], vd=r[3], miss=b["miss"] + 1, sure=0); keep.append(b) if r[1] > -.6 * self.bar["size"] else None
                continue
            used.add(best[1]); s = seen[best[1]]; eg, er = (math.hypot(s[0] - q[0], s[1] - q[1]) for q in (g, r)); before = (b["va"], b["vd"]); raw = ((s[0] - b["a"]) / dt, (s[1] - b["d"]) / dt); tol = 5 + .1 * b["s"] * dt
            if r[5] and eg < er and eg < 8 and er > 12:             # it flew straight through something we took for a brick
                q = self.bricks[r[5][0]]; kind = (q[6] - q[4], q[7] - q[5], *q[8:11]); r, er = g, eg
                self.votes = self.votes[-40:] + [kind]
                if not any(self.same(q[4:], k) for k in self.real) and sum(self.same(q[4:], k) for k in self.votes) >= (4 if self.real else 1): self.ghosts.append(kind); self.bricks = self.bricks[[not self.same(x[4:], kind) for x in self.bricks]]
            elif r[5] and er < tol and eg < er + 4 and len(r[5]) == 1 and not self.taken: r, er = g, eg            # not there yet: that brick still stands
            elif not r[5] and er < tol and self.taken:              # a brick went while we thought we had not touched it
                q = min(self.taken, key=lambda q: abs((q[0] + q[1]) / 2 - s[0]) + abs((q[2] + q[3]) / 2 - s[1])); side = max(q[0] - s[0], s[0] - q[1]) > max(q[2] - s[1], s[1] - q[3])
                if max(q[0] - s[0], s[0] - q[1], q[2] - s[1], s[1] - q[3]) < self.r + .5 * b["s"] * dt: b.update(va=-b["va"] if side else b["va"], vd=b["vd"] if side else -b["vd"]); r = (r[0], r[1], b["va"], b["vd"])
            last, b["raw"] = b.get("raw"), raw if b["miss"] == 0 else None
            if er >= tol and last and b["miss"] == 0 and math.hypot(raw[0] - last[0], raw[1] - last[1]) < .15 * math.hypot(*raw) and math.hypot(*raw) > 40: b.update(va=raw[0], vd=raw[1], s=math.hypot(*raw), sure=1)      # twice the same step: that is how it moves
            elif er < tol and b["miss"] < 3: f = (.45 if b["sure"] > 1 else .7) / (1 + b["miss"]); f = f if r[4:] else 0; b.update(va=r[2] + f * (s[0] - r[0]) / dt, vd=r[3] + f * (s[1] - r[1]) / dt, sure=b["sure"] + 1)
            elif way and b["miss"] == 0 and s[1] > 0 and dt - way[0] > .05: b.update(va=(s[0] - way[1]) / (dt - way[0]), vd=s[1] / (dt - way[0]), sure=0)      # off our paddle, not as we thought
            elif b["miss"] == 0 and b["sure"] < 2 and (.35 if self.opp else .75) < math.hypot(*raw) / b["s"] < 3: b.update(va=raw[0], vd=raw[1], s=max(20.0, math.hypot(*raw)), sure=1)
            elif b["miss"] == 0:                                    # a bounce we did not foresee: turn the direction that came up short
                k = 6 + .12 * b["s"] * dt; b.update(va=b["va"] if abs(raw[0] - b["va"]) * dt < k else -b["va"], vd=b["vd"] if abs(raw[1] - b["vd"]) * dt < k else -b["vd"], sure=0)
            else: b.update(va=math.copysign(b["va"], s[0] - b["a0"]), vd=math.copysign(b["vd"], s[1] - b["d0"]), sure=0)
            b["odd"] = b.get("odd", 0) + 1 if b["sure"] == 0 else 0
            b["stuck"] = b.get("stuck", 0) + 1 if math.hypot(*raw) < .2 * b["s"] else 0
            if b["stuck"] > 2: continue
            if er < tol and b["sure"] > 2: self.touch(b, s, before, dt)
            b.update(a=s[0], d=s[1], a0=s[0], d0=s[1], miss=0, t=t, n=b["n"] + 1)
            if b["sure"] > 1: b["s"] = max(20.0, math.hypot(b["va"], b["vd"]))
            keep.append(b)
        for b in keep: self.refine(b, t)
        keep.sort(key=lambda b: -min(b["n"], 20) + 4 * b["miss"]); self.balls = keep; free = [s for j, s in enumerate(seen) if j not in used]
        chains = []
        for s in free:                                              # a new ball: steps of the same length, three of them for the very first
            mine = []
            for p, links in self.keep:
                v = (s[0] - p[0]) / dt, (s[1] - p[1]) / dt; sp = math.hypot(*v)
                if not .06 * self.img.shape[self.i] < sp < 2.5 * self.img.shape[self.i] or abs(s[2] - p[2]) > 2 + .3 * s[2]: continue
                mine.append((v, 1 + max([n for u, n in links if abs(math.hypot(*u) / sp - 1) < .15 and (abs(u[0] - v[0]) + abs(u[1] - v[1]) < .3 * sp or self.look)], default=0)))
            chains.append((s, mine)); good = max(mine, key=lambda q: q[1], default=((0, 0), 0)); v = good[0]; sp = math.hypot(*v)
            quick = self.glide(s, t) if not self.balls and s[1] > 0 else None      # the pictures in between show it moving steadily: no need to wait
            if quick: v = quick; sp = math.hypot(*v); good = v, 9
            sole = self.look and not self.balls and good[1] and .55 < sp / self.pace < 1.5
            if good[1] < (2 if self.look else 3) and not sole or len(self.balls) > 3 or s[1] < 0 or abs(v[1]) < .08 * sp or self.balls and not .7 < sp / self.balls[0]["s"] < 1.4: continue
            if not self.look: self.look = (s[2], tuple(int(c) for c in s[3])); self.r = max(1.5, s[2] / 2 - .8); self.walls(s[0], s[1], self.r)
            self.balls.append(dict(a=s[0], d=s[1], a0=s[0], d0=s[1], va=v[0], vd=v[1], s=sp, sure=1, miss=0, t=t, n=2))
        self.keep = chains
        if self.balls: self.saw = t; self.pace = self.balls[0]["s"]
        elif self.look and t - self.saw > 4: self.look = None; self.keep = []; self.saw = t       # perhaps it never was a ball

    def glide(self, s, t):
        """The speed of a thing that came here in a straight line, a steady step per picture, since the last decision. None if it did not."""
        size, col = self.look or (s[2], tuple(int(c) for c in s[3])); L = self.img.shape[self.i]; P = [(t, s[0], s[1])]; pics = [q for q in self.eye.between(half=self.z > 1) if q[1].shape == self.img.shape]
        if len(pics) < 3: return None
        for n, (u, im) in enumerate(reversed(pics)):
            h = P[-1][0] - u
            if n == 0: m, c = 2.5 * L * h, P[0][1:]
            else: q = P[-2]; k = h / (q[0] - P[-1][0]); c = [P[-1][j] + k * (P[-1][j] - q[j]) for j in (1, 2)]; m = 3 + .12 * math.hypot(c[0] - P[-1][1], c[1] - P[-1][2])
            e = sorted((self.line + self.side * (c[1] - m - size), self.line + self.side * (c[1] + m + size))); a = c[0] - m - size, c[0] + m + size
            got = [self.to_ad(x, y) for x, y in spots(im, self.back, (a[0], e[0], a[1], e[1]) if self.i == 0 else (e[0], a[0], e[1], a[1]), size, col)]; got = [g for g in got if math.hypot(g[0] - c[0], g[1] - c[1]) <= m and (n or math.hypot(g[0] - c[0], g[1] - c[1]) > .06 * L * h)]
            if not got or n == 0 and len(got) > 1: return None      # several alike: we cannot tell which is which
            P.append((u, *min(got, key=lambda g: math.hypot(g[0] - c[0], g[1] - c[1]))))
        P = P[::-1]; fit = straight(P, 1.2)
        if fit is None or fit[0] < len(P): return None
        v = fit[3], fit[4]; T = self.eye.dt
        if not self.look and not any(math.hypot(p[0] - s[0] + v[0] * T, p[1] - s[1] + v[1] * T) < 5 for p, _ in self.keep): return None      # the very first one: it was on this line at the last decision too
        return v
    def refine(self, b, t):
        """Find the ball in the pictures since the last decision. Its last straight piece says how it moves now, also just after a bounce."""
        if b["miss"]: b["P"] = []; return
        P = b.setdefault("P", []); now = (t, float(b["a0"]), float(b["d0"])); pics = self.eye.between(half=self.z > 1)
        if P and pics and self.look:
            q = P[-1]; far = math.hypot(now[1] - q[1], now[2] - q[2]); m = max(0, 1.15 * b["s"] * (t - q[0]) - far) / 2 + self.look[0] + 4; lo, hi = [min(q[k], now[k]) - m for k in (1, 2)], [max(q[k], now[k]) + m for k in (1, 2)]; sets = []
            e = sorted((self.line + self.side * lo[1], self.line + self.side * hi[1])); box = (lo[0], e[0], hi[0], e[1]) if self.i == 0 else (e[0], lo[0], e[1], hi[0])
            for u, im in pics:
                im = im[:self.img.shape[0], :self.img.shape[1]]
                if u <= q[0] + .01 or im.shape != self.img.shape: continue
                hide = []
                for bar in (self.bar, self.opp):
                    if bar is None or not (e[0] < bar["face"][1] and e[1] > bar["face"][0]): continue
                    p = self.find(bar, im)
                    if p is not None: f, g = bar["face"], (p - bar["size"] / 2 - 1, p + bar["size"] / 2 + 2); hide.append((g[0], f[0], g[1], f[1]) if self.i == 0 else (f[0], g[0], f[1], g[1]))
                sets.append([(u, *self.to_ad(x, y)) for x, y in spots(im, self.back, box, self.look[0], self.look[1], hide)])
            P += chain(q, sets, now, b["s"])
        P.append(now); del P[:-12]
        fit = straight(P, 1.7) if pics else None
        if fit is None: return
        last = t - P[-2][0]; pre = straight(P[:-1], 1.7) if last < .06 else None
        if pre and pre[0] > 2:                                      # did the last step fall short of a straight line? Then it turned within that step
            e = now[1] - pre[1] - pre[3] * last, now[2] - pre[2] - pre[4] * last; v = pre[3], pre[4]; lim = 2.5 if self.touching(now, math.hypot(*v) * last) else 4.5; flip = [abs(e[k]) > lim and e[k] * v[k] < 0 for k in (0, 1)]
            if any(flip) and all(abs(e[k]) < (2 * abs(v[k]) * last + 2 if flip[k] else 2) for k in (0, 1)):
                if flip[1] and v[1] < 0 and now[2] < 1.2 * abs(v[1]) * last: return      # off our paddle: how we hit it decides where it goes
                v = [-v[k] if flip[k] else v[k] for k in (0, 1)]; b.update(va=v[0], vd=v[1], s=max(20.0, math.hypot(*v)), sure=1); return
        n, a, d, va, vd = fit; s = math.hypot(va, vd); h = t - P[-n][0]
        if h < .09 and (h < .04 or not .88 < s / b["s"] < 1.15 or b["sure"] > 1) or s < 20: return      # one short step says too little
        old = b.get("sharp"); near = 2.0 / h + .02 * s
        if old and n < 5:                                           # just after a bounce: most walls only turn one of the two directions
            f = min(((x * old[0], y * old[1]) for x in (1, -1) for y in (1, -1)), key=lambda f: math.hypot(f[0] - va, f[1] - vd))
            if math.hypot(f[0] - va, f[1] - vd) < near: va, vd = f
        if n > 4: b["sharp"] = (va, vd)
        b.update(a=a, d=d, va=va, vd=vd, s=max(20.0, math.hypot(va, vd)), sure=max(b["sure"], 2 if n > 3 else 1))

    def touching(self, p, reach):
        """Is there a wall or a brick, perhaps just broken, that a ball here can have met within its last step?"""
        _, a, d = p; m = reach + 4
        if a < self.lo + m or a > self.hi - m or d > self.far - m: return True
        return any(q[0] - self.r - m < a < q[1] + self.r + m and q[2] - self.r - m < d < q[3] + self.r + m for q in [*self.taken, *self.bricks])
    def touch(self, b, s, v, dt):
        """A clean bounce off a side wall shows exactly where the wall is."""
        a, va, want = b["a"], v[0], b["a"] + v[0] * dt
        if want > self.hi + 5: w = (a + s[0] + va * dt) / 2; self.hi += .4 * (w - self.hi) if abs(w - self.hi) < 6 else 0
        elif want < self.lo - 5: w = (a + s[0] + va * dt) / 2; self.lo += .4 * (w - self.lo) if abs(w - self.lo) < 6 else 0

    def standing(self):
        """Which bricks still look as they did: the middle has another colour now, or changed a little together with the outline."""
        B = self.bricks[:, 4:8].astype(int); D = gap(self.img, self.ref); a, b = cv2.integral(D), cv2.integral(cv2.compare(D, 20, cv2.CMP_GT)); H, W = D.shape
        def mean(I, m): x0, y0, x1, y1 = np.clip(B[:, 0] + m, 0, W - 1), np.clip(B[:, 1] + m, 0, H - 1), np.clip(B[:, 2] - m, 1, W), np.clip(B[:, 3] - m, 1, H); return (I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]) / np.maximum(1, (x1 - x0) * (y1 - y0))
        inner = mean(a, 3); self.faint = inner < 38; return ~((inner > 38) | (inner > 8) & (mean(b, 0) > 32))

    def tidy(self):
        """Drop bricks that are gone, look for new ones now and then."""
        self.taken = []
        if len(self.bricks):
            ok = self.standing(); B = self.bricks; near = np.zeros(len(B), bool); was, self.doubt = self.doubt, {(q[4], q[5]) for q in B[~ok]}
            for s in self.balls:
                q = np.maximum(np.maximum(B[:, 0] - s["a"], s["a"] - B[:, 1]), np.maximum(B[:, 2] - s["d"], s["d"] - B[:, 3])); near |= (q < 1.2 * s["s"] * self.dt + 2 * self.r) & ~(self.faint & (q < self.r + 8))
            ok |= ~near & np.array([(q[4], q[5]) not in was for q in B], bool)      # far from every ball: look twice before believing it
            self.taken = list(self.bricks[~ok]); self.bricks = self.bricks[ok]
            for q in self.taken if self.balls else ():
                if not any(self.same(q[4:], k) for k in self.real) and len(self.real) < 60: self.real.append((q[6] - q[4], q[7] - q[5], *q[8:11]))      # a kind that does break; self.bricks = B[ok]
        if self.n % 12 == 0 or (self.n % 4 == 0 and not len(self.bricks) and not self.opp):
            self.survey()
            if len(self.bricks): self.bricks = self.bricks[self.standing()]

    # ---- our returns --------------------------------------------------------------------------------------------------------------
    def moving(self, t):
        """Which way we were pushing at that moment."""
        return self.plan.get(round((t - 1e-6) // .05), 0)
    def learn(self, t):
        """Compare each ball before and after it met our paddle."""
        for b in self.balls:
            if b["vd"] < 0 and b["miss"] == 0 and b["sure"] > 1: b["in"] = (t, b["a"], b["d"], b["va"], b["vd"])
            elif b["vd"] > 0 and b.get("in") and b["sure"] > 1:
                t0, a, d, va, vd = b.pop("in"); T = -d / vd; r = self.fly(a, d, va, vd, 3.0)
                if t - t0 > 1.3 or r[6] != "home" or r[5]: continue
                th = t0 + r[4]; ps = [p for p in self.where if p[0] <= th]; qs = [p for p in self.where if p[0] > th]
                if not ps or not qs: continue
                (ta, pa), (tb, pb) = ps[-1], qs[0]; p = pa + (pb - pa) * (th - ta) / (tb - ta); m = self.moving(th); off = (r[0] - p) / (self.bar["size"] / 2)
                if self.moving(th - .034) != self.moving(th + .034): continue            # too close to call
                # the way out may have met a wall already: use its direction now, unless it did
                q = self.fly(b["a"], b["d"], -b["va"], -b["vd"], 3.0, True)
                if q[6] == "home": self.hits.append((r[2], -r[3], off, m, -q[2], b["vd"])); self.hits = self.hits[-24:]; self.fit()
    def fit(self):
        H = self.hits; best = (9e9, "mirror", 0.0)
        for name in LAWS:
            for k in ([0.0] if name == "mirror" else [x / 10 for x in range(-16, 17) if x]):
                e = sorted(min(.5, abs(math.atan2(law(name, k, va, vd, off, m), vd) - math.atan2(oa, od))) for va, vd, off, m, oa, od in H); e = e[:len(e) - len(e) // 4]      # some are always measured wrong
                e = sum(e) / len(e) + (0 if name == "mirror" else .03 / len(H) ** .5 + .01 * abs(k))
                if e < best[0]: best = (e, name, k)
        self.rule = best; sp = [abs(math.hypot(oa, od) / math.hypot(va, vd) - 1) for va, vd, _, _, oa, od in H]; ac = [abs(od / vd - 1) for _, vd, _, _, _, od in H]; self.whole = sum(sp) <= sum(ac)      # does a hit keep the speed, or only the speed across?

    def out(self, va, vd, off, m):
        """The ball after our hit, by the best law so far."""
        name, k = getattr(self, "rule", (0, "mirror", 0))[1:]; x = law(name, k, va, vd, max(-1, min(1, off)), m); y = vd
        if getattr(self, "whole", False): f = math.hypot(va, vd) / math.hypot(x, y); x, y = x * f, y * f
        return x, y

    def choose(self, land, T, va, vd, here):
        """The best place on the paddle to take the ball with, and which way to be moving."""
        half, L = self.bar["size"] / 2, self.hi - self.lo; name = getattr(self, "rule", (0, "mirror", 0))[1]; n = len(self.hits); lo, hi = self.lo - self.r + half, self.hi + self.r - half
        spin = name in ("spin", "drag"); place = name in ("place", "angle", "nudge"); opts = []
        tame = self.opp and not self.mice and n > 1 and sum(h[3] != 0 for h in self.hits) < 4 and not place      # does our own movement matter?
        if n < 2 or n < 5 and not (place and self.rule[0] < .1) or tame:                         # we do not know yet what our paddle does: try different things
            off, m = [(.45, 0), (0, 1), (-.45, 0), (0, -1), (.3, 0)][min(n, 4)]
            if tame: off, m = 0, (1 if va > 0 else -1) if abs(va) > vd or n % 2 else (-1 if va > 0 else 1)
            c = land - off * half
            if self.mice: off, m = (.5, 0) if n % 2 else (-.5, 0)
            if abs(min(hi, max(lo, land - off * half)) - here) < self.speed * max(0, T - .3): return off, m, "trying"
            return 0, 0, "trying"
        offs = [x / 10 for x in range(-8, 9)] if place else [0.0]; ms = (0, -1, 1) if spin and not self.mice else (0,); res = []
        for m in ms:
            for off in offs:
                c = land - off * half; c = min(hi, max(lo, c)); o = (land - c) / half
                if abs(o) > .92: continue
                late = max(0, abs(c - here) - self.speed * max(0, T - self.LAG)); x, y = self.out(va, vd, o, m); r = self.fly(land, 0.01, x, y, 7.0); res.append([self.worth(r, land, T) - 6 * late / half - (.02 if T > .7 else .3) * abs(o) - 1.5 * max(0, abs(o) - .6) - .01 * abs(m), o, m, r, late])
        if not res: return 0, 0, "no choice"
        if place and len(res) > 2: v = [q[0] for q in res]; [q.__setitem__(0, .5 * v[j] + .25 * v[max(0, j - 1)] + .25 * v[min(len(v) - 1, j + 1)]) for j, q in enumerate(res)]      # we never hit exactly where we meant to
        if len(self.bricks) and place:                               # think one return further for the best few
            for q in sorted(res, key=lambda q: -q[0])[:4]:
                r = q[3]
                if r[6] != "home": continue
                nxt = max(self.worth(self.fly(r[0], .01, *self.out(r[2], -r[3], o, 0), 7.0, gone=r[5]), r[0], .1) for o in (-.7, -.35, 0, .35, .7)); q[0] += .5 * nxt + 2
        for q in res:
            if self.want and abs(q[1] - self.want[0]) < .11 and q[2] == self.want[1]: q[0] += .08      # do not dither
        b = max(res, key=lambda q: q[0]); return b[1], b[2], f"{b[0]:.2f}"

    def worth(self, r, land, T):
        L = self.hi - self.lo; half = self.bar["size"] / 2
        if self.opp:                                                # how far out of reach, in court lengths
            if r[6] != "far": return -3
            steep = abs(r[2] / max(1, abs(r[3]))); return (abs(r[0] - self.opp["pos"]) - self.opp["size"] / 2 - (self.oppspeed or .3 * L) * r[4]) / L - .4 * max(0, steep - 1.2)
        if r[6] != "home": return -.5
        top = max(1.0, float(self.bricks[:, 3].max())) if len(self.bricks) else 1; gain = sum(1 + .3 * self.bricks[k, 3] / top for k in r[5]); far = max(0, abs(r[0] - land) - .6 * half - .9 * self.speed * max(0, r[4] - .25)) / half
        return gain / (T + r[4] + .3) - min(3, 2 * far) - (.3 if abs(r[2]) < .02 * abs(r[3]) and not r[5] else 0)

    def step(self):
        e, t = self.eye, self.eye.t; self.picture(); self.n += 1; self.dt = e.dt
        if self.bar is not None:
            p = self.find(self.bar)
            if p is None:
                self.bar["missed"] += 1
                if self.bar["missed"] > 4: self.bar = None; self.me = [Me(), Me()]; self.probe = 0; self.balls = []
            else: self.bar.update(pos=p, missed=0)
        if self.bar is None:
            p = self.seek_me()
            if p: return p
        b = self.bar; p = b["pos"]; self.where = getattr(self, "where", [])[-9:] + [(t, p)]
        if self.last is not None and not self.mice:                 # how fast do we go?
            q = [self.plan.get(round((t - .2) / .05) + j, 0) for j in range(4)]
            if abs(sum(q)) == 4 and e.dt < .25:
                s = abs(p - self.last) / e.dt; d = 1 if q[0] > 0 else -1
                if (p - self.last) * d > .03 * self.img.shape[self.i] * e.dt: self.deaf = {k: max(0, n - 2) for k, n in self.deaf.items()}
                else: self.deaf[d] += 1
                if min(self.deaf.values()) > 2:                     # it ignores us both ways, so it is not at the end of its track: this is somebody else's paddle
                    i, c = self.i, sum(b["face"]) / 2 * self.z; [self.__dict__.pop(k, None) for k in ("where", "speeds", "set", "rule", "whole", "sent")]; self.__init__(self.a); self.notme = i, c; return self.seek_me()
                if s > .06 * self.img.shape[self.i]: self.speeds = getattr(self, "speeds", [])[-14:] + [s]; self.speed = sorted(self.speeds)[int(.7 * len(self.speeds))]
        self.last = p; self.spot_opponent(); self.tidy(); self.follow(t)
        if self.look: self.check_walls(); self.learn(t)
        return self.move(t, p)

    def spot_opponent(self):
        if self.opp:
            q = self.find(self.opp)
            if q is not None:
                s = abs(q - self.opp["pos"]) / self.dt; self.opp["pos"] = q
                if s < 1.5 * self.img.shape[self.i]: self.oppspeed = max(self.oppspeed or 0, s)
            return
        if self.n > 600 or self.n % 3 and self.n > 150: return
        i = self.i; self.eye.track()
        for o in self.eye.tracks:                                    # a bar like ours, across the court, that slides the same way
            w = (o.w, o.h)[i] / self.z; v = (o.vx, o.vy)[i]; u = (o.vx, o.vy)[1 - i]; a, d = self.to_ad(o.x / self.z, o.y / self.z)
            if o.age and .5 < w / self.bar["size"] < 2 and (o.w, o.h)[i] > 1.8 * (o.w, o.h)[1 - i] and abs(u) < 10 and 25 < abs(v) and d > 2.5 * self.bar["size"]:
                k = round(d / 6); self.oppseen[k] = self.oppseen.get(k, 0) + 1
                if self.oppseen[k] >= 3:
                    self.opp = self.make_bar(o)
                    if self.opp: self.bricks = self.bricks[:0]; self.oppline = min((f - self.line) * self.side for f in self.opp["face"]); return

    def check_walls(self):
        if self.opp: self.far = self.oppline - self.r
        for b in self.balls:                                         # it cannot be beyond a wall
            if b["miss"] or b["n"] < 3: continue
            if b["a"] < self.lo - 4: self.lo = b["a"]
            if b["a"] > self.hi + 4: self.hi = b["a"]
            if b["d"] > self.far + 6 and not self.opp: self.far = b["d"]

    def move(self, t, p):
        half = self.bar["size"] / 2; here = p + sum(self.plan.get(round(t / .05) + j, 0) for j in range(4)) * self.speed * .05; aim = None; m = 0; T = 9; self.pressing = getattr(self, "pressing", -9)
        if self.balls:
            self.alive = t; self.quiet = t; arr = []
            for b in self.balls:
                r = self.fly(b["a"], b["d"], b["va"], b["vd"], 7.0)
                if r[6] == "home": arr.append((r[4], r))
                elif r[6] == "far": arr.append((r[4] + self.far / max(30, abs(r[3])), None, r))
            arr.sort(key=lambda q: q[0])
            if arr and arr[0][1] is not None:
                T, r = arr[0]; old = getattr(self, "set", None)
                if old and T < .45 and T < old[0] and abs(r[0] - old[1]) < .4 * half: off, m, say = old[2], old[3], "set"      # too late to change our mind
                else: off, m, say = self.choose(r[0], T, r[2], -r[3], here)
                self.set = (T, r[0], off, m); self.want = (off, m); aim = r[0] - off * half; self.why = f"lands in {T:.1f}s, {getattr(self, 'rule', (0, 'mirror', 0))[1]} {off:+.1f} {m:+d} {say}"
            elif arr: r = arr[0][2]; back = self.fly(r[0], r[1] - .5, r[2], -r[3], 7.0); aim = .5 * (self.lo + self.hi) + .35 * (back[0] - .5 * (self.lo + self.hi)); self.why = "they have it"
        q = self.prog()
        if aim is None:
            self.why = "no ball seen"; aim = .5 * (self.lo + self.hi) if self.look else here; key = (self.b.start or [self.b.act])[0]
            if t - self.quiet > .7 and t - self.pressing > 1.3:     # a ball that waits for us: the brief's start key, or a click
                self.pressing = t; self.why = "serve"
                return q.hold(key, 100).hold((), 100) if key else q.click(e.W / 2, e.H / 2) if (e := self.eye) and self.b.mouse else q
        L = self.img.shape[self.i]; lo, hi = (self.lo - self.r + half, self.hi + self.r - half) if self.look else (half, L - half); aim = min(max(lo, hi), max(lo, aim)); base = round(t / .05) + 4
        if self.mice:
            if self.mouse is not None and abs(p - getattr(self, "last2", -99)) < 1: self.slip = .5 * self.slip + .5 * (p - self.mouse)
            self.last2 = p; self.mouse, x = self.sent if hasattr(self, "sent") else None, aim - self.slip; self.sent = x; x *= self.z; o = (self.line * self.z); return q.hold((), 200, (x, o) if self.i == 0 else (o, x))
        run = min(.14, .7 * half / self.speed); before = min(run, max(0, (aim - lo if m > 0 else hi - aim) / self.speed)); step = self.speed * .05; x = here; ds = self.b.dirs; neg, pos = (ds.get("left"), ds.get("right")) if self.i == 0 else (ds.get("up"), ds.get("down")); seq = []
        for j in range(4):
            end = .2 + .05 * (j + 1); s = end - T                    # time after the ball lands
            goal = aim + m * self.speed * max(-before, min(run, s)) if m else aim      # at the end of the court there is less room for a run-up
            if m and -before < s - .05 and s < run + .06: d = m
            else: d = 1 if goal - x > .5 * step else -1 if x - goal > .5 * step else 0
            seq.append(d); x += d * step; self.plan[base + j] = d
        for k in [k for k in self.plan if k < base - 60]: del self.plan[k]
        j = 0
        while j < 4:
            n = 1
            while j + n < 4 and seq[j + n] == seq[j]: n += 1
            q.hold(pos if seq[j] > 0 else neg if seq[j] < 0 else (), 50 * n); j += n
        return q
