"""A wheel in the middle that we turn, and coloured blocks that fall on it from all sides.

The wheel's edge tells how far it is turned. Along the middle of every side we read the blocks that already stick to it and those
still on their way, then try every turn for the next few arrivals in the head and take the best."""
import math, re, cv2, numpy as np
from skills import Skill
SIDES = {"triang": 3, "square": 4, "pentagon": 5, "hexagon": 6, "octagon": 8}

class Spin(Skill):
    name = "spin"
    def __init__(self, a):
        super().__init__(a); t = self.b.text.lower(); self.K = next((n for w, n in SIDES.items() if w in t), 6); self.hub = None; self.hues = []; self.len = []; self.edges = []; self.was_h = (0, 0), 0.0; self.v = None; self.old = {}; self.ready = -9.0; self.rest = None; self.sign = 1; self.vote = 0; self.want = None; self.S = None; self.air = []
        self.keys = self.b.dirs.get("left") or "ArrowLeft", self.b.dirs.get("right") or "ArrowRight"
        m = re.search(r"\b(down|up|space)\b[^.;]*\b(?:faster|quicker|speeds? up|drops?)\b", t); self.haste = {"down": "ArrowDown", "up": "ArrowUp", "space": "Space"}[m[1]] if m else None      # a key that hurries the blocks along
        self.rate = 3.0; self.rates = []; self.rush = (-9.0, -9.0)
    def marks(self):
        out = []
        if self.hub:
            for i, s in enumerate(self.S or []): out += [(*self.at(i, self.hub[2] + (j + .5) * self.h), (0, 0, 0)) for j in range(len(s))]
            out += [(*self.at(i, r + self.h / 2), (255, 0, 255)) for i, r, _ in self.air]
        return out
    @property
    def h(self):
        """The thickness of a block: first a guess from the wheel, then the commonest length seen in the air, then the step that best
        fits the places where one colour changes into another on the wheel."""
        if len(self.len) < 3: return self.hub[2] * .27
        key = (len(self.len), len(self.edges))
        if key != self.was_h[0]:
            n = np.convolve(np.bincount(self.len, minlength=4), [1, 1, 1], "same"); k = int(n.argmax()); near = [v for v in self.len if abs(v - k) < 2]; h = sum(near) / len(near)
            if len(self.edges) > 5: E = np.array(self.edges); c = np.linspace(.85 * h, 1.1 * h, 60); f = np.abs(E[:, None] / c - np.round(E[:, None] / c)).mean(0) + .15 * np.abs(c / h - .97); h = float(c[f.argmin()])
            self.was_h = key, h
        return self.was_h[1]
    def at(self, i, r): a = 2 * math.pi * i / self.K + self.rest; return self.hub[0] + r * math.sin(a), self.hub[1] - r * math.cos(a)

    def find(self, im):
        """The wheel: the largest patch of one plain colour round the middle of the picture. Gives its centre, the distance to its sides and its turn."""
        H, W = im.shape[:2]; k = H // 9; mid = im[H // 2 - k:H // 2 + k, W // 2 - k:W // 2 + k].reshape(-1, 3) >> 3
        code = (mid[:, 0].astype(int) << 10) | (mid[:, 1].astype(int) << 5) | mid[:, 2]; m = int(np.bincount(code).argmax()); c = np.array([(m >> 10) * 8 + 4, (m >> 5 & 31) * 8 + 4, (m & 31) * 8 + 4])
        mask = (np.abs(im.astype(np.int16) - c).max(2) < 26).astype(np.uint8); n, lab, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        if n < 2: return None
        best = max(range(1, n), key=lambda i: st[i, 4] if abs(st[i, 0] + st[i, 2] / 2 - W / 2) < .1 * W and abs(st[i, 1] + st[i, 3] / 2 - H / 2) < .1 * H else 0); x, y, w, h, a = st[best]
        if not (.06 * H < h < .5 * H and .8 < w / h < 1.25): return None
        cs, _ = cv2.findContours((lab == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); hull = cv2.convexHull(max(cs, key=len)); M = cv2.moments(hull); cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        q = max(cs, key=len)[:, 0].astype(float); ang = np.arctan2(q[:, 0] - cx, cy - q[:, 1]); d = np.hypot(q[:, 0] - cx, q[:, 1] - cy); turn = np.angle(-((d - d.mean()) * np.exp(1j * ang * self.K)).sum()) / self.K       # sides are nearest in their middle
        return cx, cy, float(math.sqrt(M["m00"] / (self.K * math.tan(math.pi / self.K))) + .5), float(turn)

    def ray(self, hsv, i, r0, r1):
        """Colours outwards along the middle of side i: the number of a colour, or -1, for every pixel."""
        a = 2 * math.pi * i / self.K + self.rest; r = np.arange(r0, r1); x = np.round(self.hub[0] + r * math.sin(a)).astype(int); y = np.round(self.hub[1] - r * math.cos(a)).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < hsv.shape[1]) & (y < hsv.shape[0]); p = hsv[y[ok], x[ok]].astype(int); out = np.full(len(r), -1); vivid = p[:, 1] * p[:, 2] / 255 > 48
        if vivid.any():
            hue = p[:, 0]; lab = np.full(len(p), -1)
            for n, u in enumerate(self.hues): lab[vivid & (np.abs((hue - u + 90) % 180 - 90) < 9)] = n
            new = vivid & (lab < 0)
            for q in np.split(np.where(new)[0], np.where(np.diff(np.where(new)[0]) > 1)[0] + 1) if new.sum() >= 8 and len(self.hues) < 8 else ():
                if len(q) >= 8 and np.ptp(hue[q[2:-2]]) < 5: self.hues.append(int(np.median(hue[q]))); break
            out[ok] = lab
        return out

    def read(self, im):
        """Blocks on the wheel, per side from the inside out, and blocks in the air as (side, distance, colour)."""
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); H, W = im.shape[:2]; r0 = int(round(self.hub[2])) + 2; S, air = [], []; low = r0 - self.hub[2]
        for i in range(self.K):
            v = self.ray(hsv, i, r0, int(.72 * max(H, W))); runs, j = [], 0
            while j < len(v):
                k = j
                while k < len(v) and v[k] == v[j]: k += 1
                if v[j] >= 0 and k - j >= 3: runs.append((j, k, int(v[j])))
                j = k
            h = self.h; st = []; top = 0.0
            while True:                                                       # one block after another, as long as there is no gap
                p = v[max(0, int((len(st) + .25) * h - low)):max(0, int((len(st) + .75) * h - low))]
                if not len(p): break
                n = np.bincount(p[p >= 0], minlength=1) if (p >= 0).any() else None
                if n is None or n.max() < .6 * len(p): break
                st.append(int(n.argmax()))
            top = len(st) * h - low; S.append(st)
            for (a, b, c), nx in zip(runs, runs[1:] + [(9999, 0, 0)]):                  # edges on the wheel itself, for the thickness
                if a > top + .3 * h or nx[0] - b > 2 or len(self.edges) >= 60: break
                if (b + nx[0]) / 2 + low > 1.5 * h: self.edges.append((b + nx[0]) / 2 + low)
            for a, b, c in runs:
                if a > top + .3 * h and b - a > .55 * h: air.append((i, r0 + a, c))
                if a > top + .3 * h and 7 < b - a < .6 * self.hub[2] and len(self.len) < 40: self.len.append(b - a)
        return S, air

    def land(self, S, i, c):
        """Put a block on side i and clear what matches. Returns points."""
        S[i].append(c); check = [(i, len(S[i]) - 1)]; pts = 0; n = 0
        while check:
            i, j = check.pop()
            if j >= len(S[i]): continue
            c = S[i][j]; seen, todo = {(i, j)}, [(i, j)]
            while todo:
                a, b = todo.pop()
                for q in ((a, b + 1), (a, b - 1), ((a + 1) % self.K, b), ((a - 1) % self.K, b)):
                    if q not in seen and 0 <= q[1] < len(S[q[0]]) and S[q[0]][q[1]] == c: seen.add(q); todo.append(q)
            if len(seen) >= 3:
                n += 1; pts += len(seen) ** 2 * n + 8; low = {}
                for a, b in sorted(seen, reverse=True): del S[a][b]; low[a] = b
                check = [(a, b) for a, l in low.items() for b in range(l, len(S[a]))]
        return pts
    STEEP, HIGH, PAIR = .7, 30.0, 5.0
    def shape(self, S):
        """How good a wheel is that nothing is falling on: low stacks, and neighbours of one colour."""
        v = 0.0
        for i, s in enumerate(S):
            n = len(s); v -= self.STEEP * n * n + (self.HIGH if n > 5 else 0) + (200 if n > 7 else 0); o = S[(i + 1) % self.K]
            for j, c in enumerate(s):
                if j + 1 < n and s[j + 1] == c: v += self.PAIR
                if j < len(o) and o[j] == c: v += self.PAIR
        return v
    def plan(self, S, waves, turn, free, depth=0):
        """Best (value, turn) for the coming arrivals. A wave is a list of (seconds until it would touch the bare wheel, seconds per block
        of height, side, colour). free: when the hand is free."""
        if not waves or depth > 2: return self.shape(S), turn
        best = None; K = self.K
        for d in sorted(range(-(K // 2) + (K % 2 == 0), K // 2 + 1), key=abs):
            U = [q[:] for q in S]; eta = sorted((T - len(S[(i - turn - d) % K]) * u, (i - turn - d) % K, c) for T, u, i, c in waves[0])
            if d and free + .1 * abs(d) + .03 > min(eta[0][0], min(T - len(S[(i - turn) % K]) * u for T, u, i, c in waves[0])): continue
            g = sum(self.land(U, i, c) for _, i, c in eta); v, _ = self.plan(U, waves[1:], turn + d, max(eta[-1][0], free + .1 * abs(d)), depth + 1); v = .95 * v + g - .3 * abs(d)
            if best is None or v > best[0] + 1e-9: best = (v, turn + d)
        return best[0], best[1] if depth == 0 else turn

    SPARE, FULL = 1.2, 3
    def hurry(self, t, eta, S):
        """The next arrival is where we want it: let time run faster, unless the one after it (eta seconds away) would then come too soon."""
        if not self.haste or len(self.rates) > 7 and self.rate < 1.4 or max(map(len, S)) > self.FULL: return None
        far = self.eye.H * .3 / max(self.v or 1e9, 1.0)                        # what we cannot see yet needs time as well
        if min(eta, far + .4) - .2 - .2 * self.rate < self.SPARE: return None
        self.rush = (t + .2 if t > self.rush[1] + .01 else self.rush[0], t + .4); self.why += ", hurry"; return self.prog().hold(self.haste, 200)

    def step(self):
        e, t = self.eye, self.eye.t; im = e.full; f = self.find(im); self.lost = f is None
        if f is None: self.why = "looking for the wheel"; return None
        if self.hub is None: self.rest = f[3]
        self.hub = f[:3] if self.hub is None else tuple(.9 * a + .1 * b for a, b in zip(self.hub, f[:3])); off = (f[3] - self.rest + math.pi / self.K) % (2 * math.pi / self.K) - math.pi / self.K
        if t < self.ready or abs(off) > .12: self.why = "turning"; return None
        S, air = self.read(im)
        if self.want is not None:                                              # did it turn the way we meant?
            was, n = self.want; self.want = None; like = lambda d: sum(S[(i + d) % self.K][:len(s)] == s for i, s in enumerate(was) if s)
            a, b = like(n), like(-n); self.vote = max(-4, min(4, self.vote + (a > b) - (b > a)))
            if self.vote <= -2: self.sign = -self.sign; self.vote = 0
        a, b = self.rush; over = lambda u: max(0.0, min(t, b) - max(u, a))       # how long blocks were hurried since time u
        now, come, h, r0 = {}, [], self.h, self.hub[2]
        for i, r, c in air:                                                    # how fast each block falls: they differ
            q = [o for o in self.old.get((i, c), []) if 0 < o[0] - r < 1.2 * e.H * (t - o[1]) * (3 if over(o[1]) else 1) and t - o[1] < .7]; v = None
            if q:
                o = min(q); f = over(o[1]); v = (o[0] - r) / (t - o[1] + (self.rate - 1) * f)
                if f > .15 and o[2]: self.rates = self.rates[-14:] + [((o[0] - r) / o[2] - (t - o[1] - f)) / f]; self.rate = min(8.0, max(1.0, float(np.median(self.rates)))); v = o[2]
                self.v = v if self.v is None else .8 * self.v + .2 * v
                if o[2]: v = .6 * o[2] + .4 * v
            now.setdefault((i, c), []).append((r, t, v)); w = max(20.0, v or self.v or .13 * e.H); come.append(((r - r0) / w, h / w, i, c))
        self.old = now; self.S, self.air = S, air; waves = []
        for q in sorted(come):
            if q[0] - len(S[q[2]]) * q[1] < .22: self.land(S, q[2], q[3])      # too late to change: it lands where it lands
            elif waves and q[0] - waves[-1][0][0] < .15: waves[-1].append(q)
            else: waves.append([q])
        if not waves: self.why = "nothing coming"; return self.hurry(t, 9.0, S)
        val, d = self.plan(S, waves[:3], 0, .2); self.why = f"{sum(map(len, S))} on the wheel, {len(air)} coming, turn {d}"
        if not d: return self.hurry(t, waves[1][0][0] - max(map(len, S)) * waves[1][0][1] if len(waves) > 1 else 9.0, S)
        p = self.prog(); key = self.keys[1 if d * self.sign > 0 else 0]
        for _ in range(abs(d)): p.tap(key, 50, 50)
        self.want = ([q[:] for q in S], d); self.ready = t + .19 + p.ms / 1000 + .1; return p
