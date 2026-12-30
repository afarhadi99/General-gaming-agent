"""Runners seen from behind: a road that runs to the horizon, a few lanes, and things that come at us. Change lanes, jump over what fills the road.

  road      the edges of the road and its lanes meet at the horizon. That one point turns every place on the road into a lane and a distance
  things    what differs from the usual picture of the last seconds. Seen from the horizon point, distance falls evenly, so two or three
            sightings tell when it arrives
  worth     gold is good and the rest is bad until we know better: a touch that shakes the picture is bad, one that does nothing is not
  plan      a small table over (moment, lane), filled backwards, gives the lane changes that meet the good things and miss the bad ones"""
import cv2, numpy as np
from skills import Skill

STEP, N = .1, 26                                                               # the table's time step, and how many of them
class Lanes(Skill):
    name = "lanes"; own_start = False
    def __init__(self, a):
        super().__init__(a); b = self.b; self.left, self.right = b.dirs.get("left", "ArrowLeft"), b.dirs.get("right", "ArrowRight"); self.up = b.jump or b.dirs.get("up"); self.down = b.dirs.get("down") if b.has(r"\bslid|\bduck|\broll|\bcrouch|\bdown\b") else None
        self.n, self.lane = 3, 1; self.old = []; self.med = None; self.k = 0; self.eyeline = None; self.me = None; self.tracks = []; self.rate = None; self.kind = {}; self.todo = None; self.jumps = []; self.met = []; self.calm = []; self.quiet = 0.; self.tap = -9.; self.moves = []; self.before = None; self.gap = None; self.sync = 0; self.air = .7
        self.greedy = b.has(r"\b(?:collect|catch|grab|pick|gather|eat)\w*\b|\b(?:coins?|stars?|gems?) (?:are|give|earn)")
    def marks(self): return [(q["x"] * self.eye.k, q["y"] * self.eye.k, (0, 0, 255)) for q in self.tracks]
    def game_over(self): self.tracks = []; self.sync = 0; self.quiet = self.eye.t

    # ---- the road
    def horizon(self):
        """Where the long slanting lines of the usual picture meet."""
        g = self.med; h, w = g.shape; e = cv2.Canny(g, 40, 110); L = cv2.HoughLinesP(e, 1, np.pi / 180, 40, minLineLength=int(.18 * h), maxLineGap=6)
        if L is None: return
        L = L.reshape(-1, 4).astype(float); L = L[np.abs(L[:, 3] - L[:, 1]) > .12 * h]; L = L[np.maximum(L[:, 1], L[:, 3]) > .55 * h][:40]; P = []
        if len(L) < 2: return
        a = L[:, 3] - L[:, 1]; b = L[:, 0] - L[:, 2]; c = a * L[:, 0] + b * L[:, 1]; n = np.hypot(a, b); a, b, c = a / n, b / n, c / n
        for i in range(len(L)):
            for j in range(i):
                d = a[i] * b[j] - a[j] * b[i]
                if abs(d) < .15: continue
                x, y = (c[i] * b[j] - c[j] * b[i]) / d, (a[i] * c[j] - a[j] * c[i]) / d
                if .2 * w < x < .8 * w and -.1 * h < y < .6 * h: P.append((int((np.abs(a * x + b * y - c) < 3).sum()), x, y))
        if P:
            best = max(p[0] for p in P); Q = [p[1:] for p in P if p[0] == best]; x, y = np.median(Q, 0); self.eyeline = (float(x), float(y)) if self.eyeline is None else tuple(.8 * u + .2 * v for u, v in zip(self.eyeline, (x, y)))
    def find_me(self):
        """A lane change moves us sideways and nothing else does that: compare the picture before the tap with the one after."""
        g = self.eye.gray; h, w = g.shape; m = (cv2.absdiff(g, self.before) > 25).astype(np.uint8); m[:int(.45 * h)] = 0; n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))); B = [tuple(map(int, s)) for s in st[1:] if .05 * h < s[3] < .45 * h and .02 * w < s[2] < .4 * w]; best = None
        for p in B:
            for q in B:
                dx = abs(q[0] + q[2] / 2 - p[0] - p[2] / 2)
                if p[0] < q[0] and .06 * w < dx < .4 * w and abs(p[1] + p[3] - q[1] - q[3]) < .07 * h and abs(p[3] - q[3]) < .4 * max(p[3], q[3]) and (best is None or p[4] + q[4] > best[0]): best = (p[4] + q[4], dx, (p[1] + p[3] + q[1] + q[3]) / 2, (p[3] + q[3]) / 2)
        if best: self.me = self.me or []; self.me.append(best[1:])
    def size(self):
        """(width of a lane at our feet, row of our feet, our height)"""
        h, w = self.eye.gray.shape
        return tuple(np.median(self.me[-9:], 0)) if self.me else (.17 * w, .8 * h, .2 * h)

    # ---- the things on it
    def look(self):
        e = self.eye; g = e.gray; h, w = g.shape; vx, vy = self.eyeline; L, foot, tall = self.size(); y1 = int(foot - tall); y0 = int(vy) + 2
        far = (cv2.absdiff(g, self.med) > 22).astype(np.uint8); far[:y0] = 0; far[max(y0, y1):] = 0; Y, X = np.mgrid[0:h, 0:w]; road = np.abs(X - vx) < (self.n / 2 + .3) * L * np.maximum(Y - vy, 1) / (foot - vy) + 2; far &= road.astype(np.uint8); raw = far
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(far, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))); out = []
        places = (X - vx) * (foot - vy) / (L * np.maximum(Y - vy, 1)) + (self.n - 1) / 2; parts = []
        for i in range(1, n):
            x, y, bw, bh, a = map(int, st[i]); m = lab[y:y + bh, x:x + bw] == i; low = y + bh
            if a < 8 or low - vy < 3 or low >= y1 - 1: continue
            if bw > 1.2 * L * (low - vy) / (foot - vy):                        # wide: one thing across the road, or a near one in front of a far one?
                at = places[y:y + bh, x:x + bw]; ends = []
                for l in range(self.n): r = np.flatnonzero((m & (np.abs(at - l) < .4)).any(1)); ends.append(int(r[-1]) + 1 if len(r) else 0)
                full = [z for z in ends if z]; top = max(full, default=0); near = [l for l, z in enumerate(ends) if z and z > top - max(2, .1 * (low - vy))]
                if full and len(near) < len(full):
                    for g in (near, [l for l, z in enumerate(ends) if z and l not in near]): q = m & (np.abs(at - np.mean(g)) < len(g) / 2); parts.append((x, y, q))
                    continue
            parts.append((x, y, m))
        for x, y, m in parts:
            c = np.flatnonzero(m.any(0)); r = np.flatnonzero(m.any(1))
            if len(c) < 2: continue
            m = m[r[0]:r[-1] + 1, c[0]:c[-1] + 1]; x, y, bh, bw = x + int(c[0]), y + int(r[0]), *m.shape; low = y + bh
            if low - vy < 3: continue
            u = (low - vy) / (foot - vy); wide = bw / (L * u); at = (x + bw / 2 - vx) / (L * u) + (self.n - 1) / 2
            if wide < .25 or not -.45 < at < self.n - .55: continue
            m = m & (raw[y:low, x:x + bw] > 0); m = m if m.any() else np.ones_like(m); hsv = cv2.cvtColor(e.img[y:low, x:x + bw][m].reshape(1, -1, 3), cv2.COLOR_BGR2HSV)[0]; s = hsv[hsv[:, 1] > 70]; hue = int(np.median(s[:, 0])) // 15 if len(s) > .65 * len(hsv) else 20      # one colour all over, or a mixture
            out.append(dict(x=x + bw / 2, y=float(low), r=1 / u, at=at, wide=wide, hue=hue, t=e.t, n=1, seen=[(e.t, 1 / u)], met=False))
        used = set()
        for q in out:                                                          # the same thing a moment later is nearer, in the same lane
            best = None
            for i, o in enumerate(self.tracks):
                if i in used or abs(o["at"] - q["at"]) > .6 or abs(o["wide"] - q["wide"]) > .5 * max(o["wide"], q["wide"]) + .2: continue
                want = o["r"] - (self.rate or 0) * (q["t"] - o["t"]); d = abs(want - q["r"])
                if (self.rate and d > .25 * o["r"] + .3) or q["r"] > o["r"] * 1.03: continue
                if best is None or d < best[0]: best = (d, i)
            if best: used.add(best[1]); o = self.tracks[best[1]]; q["seen"] = o["seen"][-5:] + q["seen"]; q["n"] = o["n"] + 1; q["hue"] = o["hue"] if o["n"] > 2 else q["hue"]; q["wide"] = .5 * (o["wide"] + q["wide"])
        for q in out:
            if q["n"] >= 3: a = np.array(q["seen"]); v = -np.polyfit(a[:, 0], a[:, 1], 1)[0]; self.rate = (v if v > .5 else None) if self.rate is None else self.rate if v < .3 else self.rate + .15 * (v - self.rate)
        for i, o in enumerate(self.tracks):                                    # nearly here, and hidden behind us
            if i not in used and self.rate and o["n"] > 1 and e.t - o["t"] < 1.2 and not any(abs(q["at"] - o["at"]) < .7 and abs(self.eta(q) - self.eta(o)) < .4 for q in out): out.append(o)
        self.tracks = out
    def eta(self, q): return (q["r"] - 1) / max(.5, self.rate or 3) - (self.eye.t - q["t"])
    def value(self, q):
        k = self.kind.get((q["hue"], q["wide"] > 1.5), 0); return -1 if k <= -1 else (1 if self.greedy else 0) if k > 0 and q["wide"] < 1.5 else 0 if k > 0 else .8 if q["hue"] in (1, 2) and self.greedy and q["wide"] < 1.5 else -1
    def learn(self):
        """What happened when something reached us?"""
        e = self.eye; t = e.t; self.calm = self.calm[-40:] + [e.change]; usual = float(np.median(self.calm)); hurt = e.change > max(.08, 2.2 * usual); lanes = {self.lane, *(l for T, l in self.moves if T > t - .5)}
        for q in self.tracks:
            if not q["met"] and self.eta(q) < .08 and q["n"] > 1:
                q["met"] = True; up = any(-.1 < t - j < self.air + .1 for j in self.jumps)
                if (len(lanes) == 1 and abs(q["at"] - self.lane) < .4 or q["wide"] > 1.5) and not up: self.met.append((t, (q["hue"], q["wide"] > 1.5)))
        if hurt:                                                               # blame what we know least good of. A thing that proved good twice is never blamed: other things can shake the picture too
            near = [k for T, k in self.met if t - T < .7]; proof = lambda k: self.kind.get(k, .5 * (k[0] in (1, 2))); k = min(near, key=proof, default=None)
            if k is not None and proof(k) < 2: self.kind[k] = min(0, self.kind.get(k, 0)) - (.4 if k[0] in (1, 2) else 1)
            self.met = [m for m in self.met if t - m[0] >= .7]
        for T, k in [m for m in self.met if t - m[0] >= .7]: v = self.kind.get(k, 0); self.kind[k] = max(-3, min(3, v + (1 if v >= 0 else .34))); self.met.remove((T, k))

    def plan(self):
        """Lanes for the next moments, starting when this reply lands."""
        n = self.n; C = np.zeros((N + 1, n)); need = []; body = .16
        for q in self.tracks:
            T = self.eta(q) - .2; v = self.value(q)
            if v == 0 or T < -.15: continue
            if q["wide"] > 1.5:
                if v < 0: need.append(T)
                continue
            l = q["at"]; j0, j1 = int(np.floor((T - body) / STEP)), int(np.ceil((T + body * .6) / STEP))
            for i in range(n):
                far = abs(l - i); bad = 20 if far < .5 * min(q["wide"], 1.1) + .05 else 3 if far < .5 * q["wide"] + .27 else 0      # far off, the lane is not certain yet, so what is near counts for more
                if bad and v < 0: C[max(0, j0):max(0, min(N, j1) + 1), i] += bad * .86 ** max(0, j0)
                elif abs(l - i) < .5 and v > 0 and 0 <= round(T / STEP) <= N: C[round(T / STEP), i] -= v
        V = C[N].copy(); go = np.zeros((N, n), int)
        for j in range(N - 1, -1, -1):
            W = np.full(n, 1e9)
            for i in range(n):
                for k in (i, i - 1, i + 1):
                    if 0 <= k < n:                                             # a change takes one step, and touches both lanes
                        c = V[k] + (0 if k == i else .06 + max(0, C[j, k]) + .002 * abs(k - (n - 1) / 2))
                        if c < W[i] - 1e-9: W[i] = c; go[j, i] = k
            V = W + C[j]
        path = []; l = self.lane
        for j in range(2): k = int(go[j, l]); path.append(k); l = k
        return path, need, float(V[self.lane])

    def step(self):
        e = self.eye; t = e.t; g = e.gray; self.k += 1; p = self.prog()
        if self.k % 2 or len(self.old) < 5: self.old = [o for o in self.old if o.shape == g.shape][-10:] + [g]
        if self.k % 2 == 0 or self.med is None or self.med.shape != g.shape: a = np.stack(self.old); self.med = np.partition(a, len(a) // 2, 0)[len(a) // 2]
        if self.k % 10 == 6: self.horizon()
        if self.before is not None and self.todo is not None and t >= self.todo: self.find_me(); self.before = self.todo = None
        if self.eyeline is None or not self.me and self.sync < 24:             # tap from side to side: that shows us who we are and how wide a lane is
            self.why = "looking for the road and for myself"; self.sync += 1; beat = self.sync % 4
            if beat == 1: key = (self.left, self.right)[(self.sync // 4) % 2]; self.before, self.todo = g.copy(), t + .55; self.lane = max(0, min(2, self.lane + (1 if key == self.right else -1))); return p.hold((), 50).hold(key, 50).hold((), 100)
            return p.hold((), 200)
        self.look(); self.learn(); live = any(q["n"] > 2 and q["seen"][0][1] - q["r"] > .15 * q["seen"][0][1] and q["t"] == t for q in self.tracks)
        if live: self.quiet = t
        self.alive = t if t - self.quiet < 2.5 else -9.
        if t - self.quiet > 2.5 and t - self.tap > 1.1:                        # nothing comes any more: the run is over
            self.tap = t; self.why = "nothing comes: start again"; self.synced = False; keys = [k for how, k in self.b.again if how == "key"]; self.k2 = getattr(self, "k2", 0) + 1
            return p.hold(keys[self.k2 % len(keys)], 100).hold((), 100) if keys and self.k2 % 2 else p.click(e.W / 2, e.H * (.5 if self.k2 % 3 else .7))
        if not getattr(self, "synced", False) and live:                        # all the way left and one back: now we know our lane for sure
            self.synced = True; self.lane = 1; self.moves += [(t + .2, l) for l in range(3)]; self.why = "to the middle"; return p.hold(self.left, 50).hold((), 50).hold(self.left, 50).hold((), 50).hold(self.right, 50).hold((), 50) if self.keep(p) else p
        path, need, cost = self.plan(); self.moves = [m for m in self.moves if m[0] > t - 1]; slots = [[], [], [], []]; l = self.lane
        for j, k in enumerate(path):
            if k != l: slots[2 * j] = [self.right if k > l else self.left]; self.moves += [(t + .2, l), (t + .2, k)]; l = k
        self.lane = l; lead = .5 * self.air; flying = any(t + .2 - j < self.air for j in self.jumps)
        if self.up and not flying and (any(-.05 < T < lead + .15 for T in need) or cost > 15):
            T = min([T for T in need if T > -.05], default=0); at = max(0, min(3, int((T - lead) / .05))); self.jumps = self.jumps[-3:] + [t + .2 + at * .05]
            for i in range(at, 4): slots[i] = slots[i] + [self.up]
        self.why = f"lane {l}, {len(self.tracks)} things, rate {self.rate or 0:.1f}, cost {cost:.1f}, {len(need)} to jump"
        for s in slots: p.hold(s, 50)
        return p
    def keep(self, p): p.commit = True; return True
