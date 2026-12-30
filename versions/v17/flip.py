"""Runners where the key turns gravity over: we fall up or down, and walls with openings or things on the floor and ceiling come toward us.

Finding ourselves and the walls is the same work as in flap.py. Only the way we move differs: after a flip we start at one speed in the new
direction, gain speed, and stop gaining at a top speed. These three numbers are fitted to what we see between two pictures."""
import cv2, numpy as np
from flap import Flap, SLOT

TICKS, N, M = 3, 40, 26                                                        # model ticks in a key slot, slots ahead, slots since the flip that we tell apart
class Flip(Flap):
    name = "flip"; turned_of = None
    def __init__(self, a): super().__init__(a); self.par = np.array([.5, 2.4, 1.4]); self.way = 0; self.hist = []; self.pull = np.random.default_rng(1); self.rests = 0; self.edge_ok = False; self.noses = {}; self.live = None; self.then = -9.; self.off = 1.
    def speed(self, P, age): return np.minimum(P[..., 2:3], P[..., 0:1] + P[..., 1:2] * age)      # in screen heights a second
    def fell(self, t0, t1, way, P):
        """How far we went from t0 to t1, for every guess in P, when we fell toward way at t0."""
        dt = SLOT / TICKS; T = t0 + (np.arange(round((t1 - t0) / dt)) + .5) * dt; F = [f for f in self.flaps if f <= t1]; before = max([f for f in F if f <= t0 + 1e-6], default=t0 - 1); age = np.zeros(len(T)); sign = np.full(len(T), way, float); last = before
        for f in [None] + [f for f in F if f > t0 + 1e-6]:
            if f is not None: last = f; sign[T > f] *= -1
            age[T > last] = T[T > last] - last
        return (self.speed(P, age[None]) * sign[None]).sum(1) * dt, sign[-1] if len(sign) else way
    def learn(self, y):
        t, H = self.eye.t, self.eye.H; self.hist = [h for h in self.hist if h[0] > t - 12] + [(t, y / H, self.way)]
        if len(self.hist) < 2 or self.way == 0: return
        Q = np.maximum(.05, self.par[None] * np.exp(self.pull.normal(0, .12, (60, 3)))); Q[0] = self.par; Q[1:, 1] = np.minimum(12, Q[1:, 1]); err = 1e-5 * (np.log(Q / self.par) ** 2).sum(1); k = 0
        for (a, ya, w), (b, yb, _) in list(zip(self.hist, self.hist[1:]))[-16:]:
            if w and .1 < b - a < .5 and abs(yb - ya) > .004: err += np.minimum(np.abs(self.fell(a, b, w, Q)[0] - (yb - ya)), .05) ** 2; k += 1
        if k > 3: i = int(err.argmin()); self.par = Q[i]; self.off = float(np.sqrt(err[i] / k))
    def table(self, y, way, age, bw, bh, lo, hi):
        """Best flips for the four slots after this reply lands, from a table over (moment, slots since the flip, direction, height)."""
        H = self.eye.H; st = H / 200; Y = np.arange(lo, hi + st, st); L = len(Y); C = self.danger(.2 + np.arange(1, 2 * N + 1) * SLOT / 2, Y, bw, bh, lo, hi); dt = SLOT / TICKS
        if self.edge_ok: C = np.minimum(C, 100 * (C > 90)); e = np.maximum(lo + bh - Y, Y - hi + bh) > -.015 * H; C[:, e] = np.where(C[:, e] < 1e4, 0, C[:, e])
        ages = (np.arange(M)[:, None] * TICKS + np.arange(TICKS) + .5) * dt; go = self.speed(self.par[None], ages.reshape(1, -1)).reshape(M, TICKS).sum(1) * dt * H / st; V = np.zeros((2, M, L)); act = np.zeros((N, 2, M, L), bool); older = np.minimum(np.arange(M) + 1, M - 1); base = np.arange(L)[None]
        for j in range(N - 1, -1, -1):
            c = C[2 * j + 1] + C[2 * j]; keep = np.empty_like(V)
            for w in (0, 1): at = np.clip(base + (go if w else -go)[:, None], 0, L - 1); i = at.astype(int); f = at - i; E = (V[w] + c[None])[older]; r = np.arange(M)[:, None]; keep[w] = E[r, i] * (1 - f) + E[r, np.minimum(i + 1, L - 1)] * f
            turn = keep[::-1, :1] + .03; V = keep.copy(); act[j, :, 2:] = np.broadcast_to(turn, keep.shape)[:, 2:] + 1e-6 < keep[:, 2:]; V[:, 2:] = np.minimum(V[:, 2:], np.broadcast_to(turn, V.shape)[:, 2:])
        keys = []; w, n, q = int(way > 0), min(M - 1, age), (y - lo) / st; self.worth = float(V[w, n, int(np.clip(q, 0, L - 1))])
        for j in range(4):
            f = bool(act[j, w, n, int(np.clip(round(q), 0, L - 1))]); keys.append(f)
            if f: w, n = 1 - w, 0
            q += go[n] if w else -go[n]; n = min(M - 1, n + 1)
        return keys
    def nose(self):
        """Who are we? We may drag a trail behind us, so look at front ends: ours keeps its place while it goes up and down."""
        e = self.eye; img = e.img; h, w = img.shape[:2]; k = e.k; usual = np.median(img[:, ::5], axis=1).astype(np.uint8)[:, None]; fg = (cv2.absdiff(img, np.repeat(usual, w, 1)).max(2) > 45).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
        for i in range(1, n):
            x, y, bw, bh, a = map(int, st[i]); z = x + bw
            if a < 30 or not .06 * w < z < .5 * w or bh > .5 * h or bw > .4 * w: continue
            front = np.flatnonzero((lab[y:y + bh, max(x, z - max(4, w // 40)):z] == i).any(1)); tall = int(front[-1] - front[0]) + 1; mid = y + (front[0] + front[-1]) / 2; q = self.noses.setdefault(round(z / 4), []); q.append((e.t, mid, tall, z)); del q[:-14]
        for q in self.noses.values():
            q = [v for v in q if v[0] > e.t - 3.5]
            if len(q) > 8 and q[-1][0] == e.t and np.std([v[1] for v in q]) > .04 * h and np.mean(np.abs(np.diff([v[1] for v in q])) > .01 * h) > .6:
                tall = int(max(.04 * h, min(.14 * h, 1.4 * np.median([v[2] for v in q])))); z, mid = int(q[-1][3]), int(q[-1][1]); x0 = max(0, z - int(1.3 * tall)); patch = img[max(0, mid - tall // 2):mid + tall // 2 + 1, x0:z + 1]
                if patch.size and patch.std(axis=(0, 1)).max() > 15: self.look = patch.copy(); self.x = (x0 + z) / 2 * k; self.ys = []; self.noses = {}; return
    def step(self):
        e, t = self.eye, self.eye.t; H, k = e.H, e.k; rows = (e.diff > 18).mean(1); self.live = rows if self.live is None or len(self.live) != len(rows) else np.maximum(.995 * self.live, rows); on = np.flatnonzero(self.live > .01); lo, hi = (float(on[0]) * k, float(on[-1] + 1) * k) if len(on) > .4 * len(rows) else (0., float(H))      # the rows where anything ever moves
        if self.look is None: self.nose()
        for f in self.flaps: self.way = -self.way if self.then < f <= t - 1e-6 else self.way      # our own flips since the last picture
        self.then = t; last = self.hist[-1] if self.hist else None; guess = None
        if last and last[2] and t - last[0] < .45 and self.off < .02: guess = last[1] * H + float(self.fell(last[0], t, last[2], self.par[None])[0][0]) * H; guess = min(hi, max(lo, guess))
        if self.look is not None and self.turned_of is not self.look:          # upside down when gravity points up, and tilted a little either way
            z = self.look; self.turned_of = z; h, w = z.shape[:2]; self.turned = [cv2.warpAffine(v, cv2.getRotationMatrix2D((w / 2, h / 2), -q, 1), (w, h), borderMode=cv2.BORDER_REPLICATE) for v in (z, z[::-1].copy()) for q in (0, 20, -20)]
        me = self.find(lo, hi, guess) if self.look is not None else None; self.saw = me.y if me and self.look is not None else None; self.watch(lo, hi)
        if self.saw is not None:
            quiet = not any(t - .3 < f < t for f in self.flaps); d = self.saw - last[1] * H if last and t - last[0] < .3 else 0
            if quiet and abs(d) > .012 * H: self.way = 1 if d > 0 else -1      # which way we fall is what we see
            elif self.way == 0 and abs(d) > .012 * H: self.way = 1 if d > 0 else -1
            self.rests = self.rests + 1 if quiet and last and abs(d) < .002 * H else 0; self.edge_ok |= self.rests > 3; self.learn(self.saw)
        if self.saw is None or not self.way:                                   # turn over in rhythm, so that we stay in the middle and stand out
            self.why = "turning over in rhythm until I know myself"; last = max(self.flaps, default=-9); keys = []
            for i in range(4): at = t + .2 + i * SLOT; keys.append(at - last >= .5 - SLOT / 2); last = at if keys[-1] else last
            return self.press(keys)
        far, way = self.fell(t, t + .2, self.way, self.par[None]); y = min(hi, max(lo, self.saw + float(far[0]) * H)); h, w = self.look.shape[:2]; age = round((t + .2 - max(self.flaps, default=t - 1)) / SLOT); keys = self.table(y, way, age, w * k / 2, h * k / 2 + self.p["flap_edge"] * H, lo, hi)
        self.why = f"height {self.saw:.0f}, falling {'down' if way > 0 else 'up'}, {len(self.walls)} walls, risk {self.worth:.1f}, moves {self.par.round(2)}"
        return self.press(keys)
