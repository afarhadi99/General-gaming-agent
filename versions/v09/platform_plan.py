"""Side-on platform games whose whole level is on screen: work out the ledges, measure how we run and jump, then plan jumps.

1. Look: anything of one colour is a piece. Big still pieces are solid ground, small ones are things to collect, or creatures if they move.
2. Who are we? The piece that answers the keys.
3. Physics: seven numbers (speed, grip, gravity, jump...). They start as a guess, and are corrected whenever we land somewhere else than predicted.
4. Map: from every standing place, try a few runs and jumps in the model. That gives the time from anywhere to every goal, and a good order for them.
5. Act: five times a second, play a few hundred short key plans forward in the model, with the creatures moving too, and use the best one.

If it cannot make sense of the picture (a level that scrolls, busy scenery) the simple skill takes over. All work is counted in steps, never timed, so the same pictures always give the same keys."""
import re
import cv2, numpy as np
import skills

DT, SLOT, REPLY = 1 / 60, 3, 12                          # one model tick; ticks in a 50 ms key slot; ticks between two decisions
GUESS = dict(speed=14., run=35., stop=70., air=20., drift=40., g=62., jump=23.)      # in our own widths and seconds: only until we have measured them
# speed: fastest run. run, stop: grip on the ground when pushing and when not. air, drift: the same in the air. g: gravity. jump: speed when leaving the ground.
# An eighth number is added later: how many seconds the picture runs ahead of the game (or behind it)
MOST = 16                                                # goals planned at once: the order is worked out exactly

# ---- the model ------------------------------------------------------------------------------------------------------------------
class Ground:
    """Where our top left corner may be. Solid ground is made bigger by our size, which turns us into a point."""
    def __init__(self, solid, w, h, lip=0):
        H, W = solid.shape; self.W, self.H, self.w, self.h, self.lip = W, H, w, h, lip; self.solid = solid
        s = np.zeros((H + h + 1, W + w + 1), np.int32); s[1:H + 1, 1:W + 1] = solid; s = s.cumsum(0).cumsum(1)
        x0, x1 = np.arange(W) + 1, np.arange(W) + w - 1; y = np.arange(H); y0, y1 = y, np.minimum(y + h, H)      # a pixel of play at the sides
        C = (s[y1][:, x1] - s[y0][:, x1] - s[y1][:, x0] + s[y0][:, x0]) > 0; C[:, 0] = C[:, W - w:] = True
        ys = np.repeat(np.arange(H, dtype=np.int16)[:, None], W, 1); xs = np.repeat(np.arange(W, dtype=np.int16)[None], H, 0)
        up = np.maximum.accumulate(np.where(C, np.int16(-1), ys), 0); dn = np.minimum.accumulate(np.where(C, np.int16(H), ys)[::-1], 0)[::-1]
        lf = np.maximum.accumulate(np.where(C, np.int16(-1), xs), 1); rt = np.minimum.accumulate(np.where(C, np.int16(W), xs)[:, ::-1], 1)[:, ::-1]
        self.C, (self.up, self.dn, self.lf, self.rt) = C.ravel(), (a.ravel().astype(np.int64) for a in (up, dn, lf, rt))
        st = np.zeros_like(C); st[:-1] = ~C[:-1] & C[1:]; st[H - h - 1:] = False; self.stand = st
    def tick(self, P, x, y, vx, vy, gr, d, j):
        """One tick for many bodies at once. d: -1, 0, 1. j: jump pressed."""
        speed, run, stop, air, drift, g, jump = P[:7]; W = self.W; sg = np.sign(vx)
        nx, ny = x + vx * DT, y + vy * DT
        nv = vx + (d * np.where(gr, run, air) - sg * np.where(gr, stop, drift) * (d != sg)) * DT
        nv = np.where((d != sg) & (sg * nv < 0), 0, nv); vx = np.minimum(np.maximum(nv, -speed), speed)
        vy = np.where(gr, np.where(j, g * DT - jump, 0), vy + g * DT)
        iy = np.minimum(np.maximum(np.rint(ny), 0), self.H - 2).astype(np.int64) * W; ix = np.minimum(np.maximum(np.rint(nx), 0), W - 1).astype(np.int64)
        hit = np.nonzero(self.C[iy + ix])[0]
        if len(hit):                                                                # only the few that touch something need the careful part
            bx, by, ax, vh, iyh, ixh = nx[hit], ny[hit], x[hit], vy[hit], iy[hit], ix[hit]; vxh = vx[hit]
            ox = np.minimum(np.maximum(np.rint(ax), 0), W - 1).astype(np.int64); k = iyh + ox; v = self.C[k]
            fixed = np.where(vh >= 0, self.up[k], self.dn[k]); by = np.where(v, fixed, by); vh = np.where(v, 0, vh); iyh = np.where(v, np.minimum(np.maximum(fixed, 0), self.H - 2) * W, iyh)
            k = iyh + ixh; s = self.C[k]
            if self.lip:                                                            # some games settle up and down first: a corner we clip lifts us onto the ledge when we fall, and stops us under it when we rise
                near = np.where(vh > 0, self.up[k], self.dn[k]); on = s & (vh != 0) & (np.abs(near * W - iyh) <= self.lip * W) & (near >= 0); by = np.where(on, near, by); vh = np.where(on, 0, vh); iyh = np.where(on, near * W, iyh); s = s & ~on; k = iyh + ixh
            bx = np.where(s, np.where(bx > ax, self.lf[k], self.rt[k]), bx); far = s & (np.abs(bx - ax) > self.w); bx = np.where(far, ax, bx); vxh = np.where(s, 0, vxh)
            nx[hit], ny[hit], vy[hit], vx[hit], iy[hit] = bx, by, vh, vxh, iyh; ix[hit] = np.minimum(np.maximum(np.rint(bx), 0), W - 1).astype(np.int64)
        gr = (vy >= 0) & self.C[iy + W + ix]; vy = np.where(gr, 0, vy)
        return nx, ny, vx, vy, gr

class Goals:
    """Things to collect and creatures to land on, with where they will be for the next few seconds."""
    def __init__(self, X, Y, w, h, foe, kill): self.X, self.Y, self.w, self.h, self.foe, self.kill = X, Y, w, h, foe, kill      # X, Y: ticks x goals; Y never changes

# a key plan: before the jump go d0 for n0 ticks and then d1; jump at the first footing from tick jn; after it go d2 for n2 ticks, then d3
def plans(rows): return np.array(rows, np.int64).reshape(-1, 8).T
def key_plans():
    INF = 999; D = (-1, 0, 1); rest = lambda d: [e for e in D if e != d]
    after = lambda ns: [(d, INF, d) for d in D] + [(d, n, e) for d in D for n in ns for e in rest(d)]
    walk = [(d, INF, d, 0, 0, 0, 0, 0) for d in D] + [(d, n, e, 0, 0, 0, 0, 0) for d in D for n in (3, 6, 9) for e in rest(d)]
    full = walk + [(d, INF, d, 1, n, *a) for d in D for n in (0, 3, 6, 9, 12, 18) for a in after((9, 18, 27) if n < 12 else (18,))]
    fall = [(d, INF, d, 0, 0, 0, 0, 0) for d in D] + [(d, n, e, 0, 0, 0, 0, 0) for d in D for n in (3, 6, 9, 12, 18, 27, 39) for e in rest(d)]
    fall += [(d, n, e, 1, 0, a, INF, a) for d in D for n, es in ((INF, (d,)), (9, rest(d))) for e in es for a in D]
    second = walk[:3] + [(d, INF, d, 1, n, *a) for d in D for n in (0, 6, 12) for a in after((18,))]
    chart = walk[:3] + [(-1, 12, 1, 0, 0, 0, 0, 0), (1, 12, -1, 0, 0, 0, 0, 0)] + [(0, INF, 0, 1, 0, *a) for a in [(-1, INF, -1), (1, INF, 1), (0, INF, 0), (0, 18, 1), (0, 18, -1), (0, 15, 1), (0, 15, -1), (1, 6, -1), (-1, 6, 1)] + [(d, n, e) for d in (-1, 1) for n in (12, 24) for e in rest(d)]]
    return [plans(r) for r in (full, fall, second, chart)]
FULL, FALL, SECOND, CHART = key_plans()

def play(G, P, S, K, goals=None, start=0, longest=108, taken=None):
    """Play plan K[:, i] from state S[i] until it lands. Returns the end state, ticks used, the jump tick, goals reached and who died."""
    n = K.shape[1]; x, y, vx, vy, gr = (np.broadcast_to(np.asarray(s), n).copy() for s in S); d0, n0, d1, J, jn, d2, n2, d3 = K; J = J > 0
    out = dict(x=np.zeros(n), y=np.zeros(n), vx=np.zeros(n), t=np.full(n, longest + 30.), jt=np.full(n, 999), dead=np.zeros(n, bool), landed=np.zeros(n, bool)); m = goals.X.shape[1] if goals else 0
    if m: live = np.nonzero(goals.X[0] > -1e5)[0]; GX, GY, foe, kill = goals.X[:, live], goals.Y[0, live], goals.foe[live], goals.kill[live]      # creatures walk on the level, so heights stay
    got = np.full((n, m), 9999, np.int32); free = np.ones((n, m), bool) if taken is None else ~taken; start = np.broadcast_to(np.asarray(start), n).copy(); at = np.arange(n); jt = np.full(n, 999); on = np.ones(n, bool)
    if m: big, small, high = goals.w[live] + .25 * G.w, goals.w[live] - .25 * G.w, goals.h[live]; m = len(live); top = goals.X.shape[0] - 1
    for i in range(longest):
        up = jt < 999; j = J & ~up & gr & (i >= jn) if i % SLOT == 0 else np.zeros(len(x), bool); jt[j] = i; up = up | j
        x, y, vx, vy, gr = G.tick(P, x, y, vx, vy, gr, np.where(up, np.where(i < jt + n2, d2, d3), np.where(i < n0, d0, d1)), j)
        dead = y > G.H - G.h - 1
        if m:
            dy = GY - y[:, None]; r, c = np.nonzero(np.abs(dy) < high)
            if len(r):
                q = at[r]; dx = np.abs(x[r] - GX[np.minimum(start[r] + i, top), c]); k = (dx < big[c]) & on[r] & (got[q, live[c]] > 9998) & free[q, live[c]]
                if k.any():
                    r, c, dx = r[k], c[k], dx[k]; above = (vy[r] > 0) & (dy[r, c] > .5 * G.h) & kill[c]; dead[r[foe[c] & ~above]] = True
                    k = (dx < small[c]) & (~foe[c] | above); got[at[r[k]], live[c[k]]] = i + 1
        end = (gr & (i + 1 >= REPLY) & (~J | (up & (i >= jt + 6)))) | dead | (i == longest - 1)
        end &= on
        if end.any():
            e = at[end]; out["x"][e], out["y"][e], out["vx"][e], out["t"][e], out["jt"][e], out["dead"][e], out["landed"][e] = x[end], y[end], vx[end], i + 1, jt[end], dead[end], gr[end]
            on &= ~end; k = on; left = np.count_nonzero(k)
            if not left: break
            if left > .75 * len(k): continue                                        # dropping the finished ones costs time too
            x, y, vx, vy, gr, d0, n0, d1, J, jn, d2, n2, d3, at, jt, start, on = (a[k] for a in (x, y, vx, vy, gr, d0, n0, d1, J, jn, d2, n2, d3, at, jt, start, on))
    out["got"] = got; return out

# ---- the map --------------------------------------------------------------------------------------------------------------------
class Chart:
    """Standing places half our width apart, each with three speeds, and the time the best key plans take between them."""
    WIDE = 1300
    def __init__(self, G, P, goals, zones, room):
        """goals: where the goals are now. zones: for a creature, the stretch it walks (x from, x to, y); None for a still thing."""
        self.G, self.P, self.goals, self.zones, self.done = G, P, goals, zones, False; self.s = s = max(2, round(G.w / 2))
        at = (G.stand & room)[:, ::s]; self.id = np.full(at.shape, -1); ys, xs = np.nonzero(at); self.id[ys, xs] = np.arange(len(ys)); self.y, self.x = ys, xs * s; self.n = len(ys)
        self.work = self.build()
    def node(self, x, y, vx):
        """The nearest standing place, or -1."""
        iy = np.clip(np.rint(y), 0, self.G.H - 2).astype(int); f = np.asarray(x) / self.s; a = np.clip(np.rint(f), 0, self.id.shape[1] - 1).astype(int); b = np.clip(np.where(f > a, a + 1, a - 1), 0, self.id.shape[1] - 1)
        k = self.id[iy, a]; k = np.where(k < 0, self.id[iy, b], k); return np.where(k < 0, -1, k * 3 + 1 + np.rint(np.clip(np.asarray(vx) / self.P[0], -1, 1)).astype(int))
    def build(self):
        G, P, m = self.G, self.P, self.goals.X.shape[1]; N = self.n * 3; T = np.full((N, m), 99., np.float32); E = []
        q = CHART.shape[1]; still = ~self.goals.foe; step = self.WIDE // q
        for a in range(0, N, step):
            now = np.arange(a, min(N, a + step)); u = np.repeat(now, q); K = np.tile(CHART, len(now))
            o = play(G, P, (self.x[u // 3] * 1., self.y[u // 3] * 1., (u % 3 - 1) * P[0] * 1., 0., True), K, self.goals, 0, 84)
            v = np.where(o["landed"] & ~o["dead"], self.node(o["x"], o["y"], o["vx"]), -1)
            r, c = np.nonzero(o["got"] < 9000); r, c = r[still[c]], c[still[c]]; np.minimum.at(T, (u[r], c), o["got"][r, c] * DT)
            ok = v >= 0; E.append((u[ok], v[ok], o["t"][ok] * DT)); yield
        for c, z in enumerate(self.zones):                                          # a creature is reached by getting to where it walks
            if z: on = (self.x >= z[0] - 2 * G.w) & (self.x <= z[1] + 2 * G.w) & (np.abs(self.y - z[2]) < .6 * G.h); T[np.repeat(on, 3), c] = .35
        if E:
            u, v, t = (np.concatenate(e) for e in zip(*E)); o = np.argsort(u, kind="stable"); u, v, t = u[o], v[o], t[o].astype(np.float32)[:, None]; head, first = np.unique(u, return_index=True)
            for i in range(60):
                new = np.minimum(T[head], np.minimum.reduceat(T[v] + t, first, 0)); same = np.array_equal(new, T[head]); T[head] = new
                if same: break
                if i % 6 == 5: yield
        yield
        T = np.minimum(T, 60); D = np.zeros((m, m), np.float32)                       # from goal to goal
        for i in range(m):
            x, y = (self.goals.X[0, i], self.goals.Y[0, i]) if not self.zones[i] else (sum(self.zones[i][:2]) / 2, self.zones[i][2])
            far = np.abs(self.x - x) + np.where(self.y >= y - .6 * G.h, self.y - y, 1e6) * 2; D[i] = T[int(far.argmin()) * 3 + 1] if self.n else 60
        M = 1 << m; f = np.zeros((M, m), np.float32); size = np.array([bin(a).count("1") for a in range(M)]); masks = np.arange(M); yield
        for k in range(1, m + 1):                                                  # the shortest way to visit every set of goals, small sets first
            now = masks[size == k]; best = np.full((len(now), m), 1e9, np.float32)
            for j in range(m):
                has = (now >> j & 1) > 0; sub = now[has]; best[has] = np.minimum(best[has], D[:, j][None] + f[sub ^ (1 << j), j][:, None])
            f[now] = best
        self.T, self.f, self.D, self.edges, self.done = T, f, D, sum(len(e[0]) for e in E), True

# ---- the eyes -------------------------------------------------------------------------------------------------------------------
class Piece:
    """One small thing of one colour. x, y: its top left corner."""
    __slots__ = ("x", "y", "w", "h", "color")
    def __init__(s, x, y, w, h, color): s.x, s.y, s.w, s.h, s.color = x, y, w, h, color
def alike(a, b, tol=60): return max(abs(int(p) - int(q)) for p, q in zip(a, b)) < tol
top3 = lambda d: cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2])

class Look:
    """Cuts the picture into pieces of one colour."""
    def __init__(self, eye): eye.background(); img = eye.full; b = eye.bg; near = (np.abs(img[::3, ::3].astype(int) - b).max(2) < 14); self.bg = np.median(img[::3, ::3][near], 0) if near.any() else b
    box = None                                                                      # the part worth looking at, once the level is known
    def see(self, img, lo, hi):
        x0, y0, x1, y1 = self.box or (0, 0, img.shape[1], img.shape[0]); whole = img.shape[:2]; img = img[y0:y1, x0:x1]
        d = cv2.absdiff(img, tuple(float(int(v)) for v in self.bg) + (0.,)); big = top3(d); fg = big > 22; s = fg.copy()
        firm = fg & ((cv2.absdiff(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), float(self.bg @ (.114, .587, .299))) > 10) | (big > 90))              # colour bleeds a pixel in a JPEG, brightness does not
        self.fg, self.firm = np.zeros(whole, bool), np.zeros(whole, bool); self.fg[y0:y1, x0:x1] = fg; self.firm[y0:y1, x0:x1] = firm
        s[:-1] &= top3(cv2.absdiff(img[1:], img[:-1])) <= 32; s[:, :-1] &= top3(cv2.absdiff(img[:, 1:], img[:, :-1])) <= 32
        _, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(s.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), connectivity=4)
        st = st[1:]; w, h = st[:, 2] + 1, st[:, 3] + 1; st = st[(w >= lo) & (h >= lo) & (w <= hi) & (h <= hi) & (st[:, 4] > .6 * st[:, 2] * st[:, 3])][:80]
        return [Piece(float(x + x0), float(y + y0), float(a + 1), float(b + 1), tuple(int(v) for v in img[y + b // 2, x + a // 2])) for x, y, a, b, _ in st]

class Foe:
    """A creature that walks to and fro: where it is, how fast, and where it turns round."""
    def __init__(self, p): self.x, self.y, self.w, self.h, self.color, self.v, self.dir, self.miss, self.speeds, self.lo, self.hi, self.alive, self.foe = p.x, p.y, p.w, p.h, p.color, 0., 0, 0, [], None, None, True, True
    def pace(self, G):
        """The stretch of floor it stands on."""
        y, x = int(np.clip(round(self.y + self.h - G.h), 0, G.H - 2)), int(np.clip(round(self.x), 0, G.W - 1)); row = (~G.C[y * G.W:(y + 1) * G.W]) & (G.C[(y + 1) * G.W:(y + 2) * G.W])
        if not row[x]: self.lo, self.hi = self.x, self.x; return
        off = np.nonzero(~row)[0]; a, b = off[off < x], off[off > x]; self.lo = float(a[-1] + G.w if len(a) and not G.C[y * G.W + a[-1]] else a[-1] + 1 if len(a) else 0); self.hi = float(b[0] - G.w if len(b) and not G.C[y * G.W + b[0]] else b[0] - 1 if len(b) else G.W)
        if self.lo > self.hi: self.lo = self.hi = self.x
    def ahead(self, secs):
        """Where it will be after each of these times. Some creatures need a moment to get going again after each turn."""
        L = max(1e-3, self.hi - self.lo); v = max(self.v, 1e-3); T = Foe.ramp; d = np.clip(self.x - self.lo if self.dir >= 0 else self.hi - self.x, 0, L); slow = v * T / 2; half = L / v + T / 2 if L > slow else (2 * L * T / v) ** .5
        now = (d / v + T / 2 if d > slow else (2 * d * T / v) ** .5) + (0 if self.dir >= 0 else half); u = (now + secs) % (2 * half); back = u >= half; u = np.where(back, u - half, u)
        d = np.minimum(np.where(u < T, .5 * v * u * u / max(T, 1e-3), v * (u - T / 2)), L); return np.where(back, self.hi - d, self.lo + d) if self.v else np.full(np.shape(secs), self.x)
    ramp = 0.
    def seen(self, p, dt, ramps):
        d = p.x - self.x; x0 = self.x; self.x, self.y, self.miss, self.alive = p.x, p.y, 0, True; self.lo, self.hi = min(self.lo, p.x), max(self.hi, p.x)
        v = abs(d) / dt; way = int(np.sign(d)) if abs(d) > .5 else self.dir
        if way == self.dir and len(self.speeds) > 3:                                # just turned: how long does it need to reach its speed again?
            a = x0 - self.lo if way > 0 else self.hi - x0; b = a + abs(d)
            if 0 <= a < .25 * self.v * dt + 2 or v < .8 * self.v and a < .5 * self.v: ramps.append(0. if v > .85 * self.v else min(1., dt * dt * self.v / (2 * (b ** .5 - max(0, a) ** .5) ** 2 + 1e-6))); Foe.ramp = float(np.median(ramps[-9:]))
        if self.dir in (0, way) and v > 1: self.speeds = (self.speeds + [v])[-9:]; self.v = float(np.percentile(self.speeds, 75))
        self.dir = way

class Thing:
    foe = False
    def __init__(self, p): self.x, self.y, self.w, self.h, self.alive, self.touched = p.x, p.y, p.w, p.h, True, 0

class Planner(skills.Skill):
    name = "platform"
    def __init__(self, a):
        super().__init__(a); self.old = skills.Platform(a); self.off = False; self.resets = 0; b = self.b
        self.keys = {-1: b.dirs.get("left", "ArrowLeft"), 1: b.dirs.get("right", "ArrowRight")}; self.jump = b.jump or b.dirs.get("up") or "Space"
        self.kill = bool(re.search(r"\b(?:jump|land|leap|bounce|drop)\w* (?:\w+ )?on\b|\bstomp", b.text.lower())); self.phys = None; self.look = None; self.ramps = []; Foe.ramp = 0.; self.forget()
    def forget(self):
        if self.look: self.look.box = None
        self.me = None; self.film = []; self.pushes = []; self.tracks = []; self.G = self.chart = self.making = None; self.goals = []; self.log = []; self.useful = []; self.broken = -1; self.since = self.eye.t; self.lost = 0; self.odd = 0; self.held = 0; self.news = {}; self.plan = None
    def quit(self, why): self.off = True; self.gave = why      # from here on the simple skill plays
    def marks(self):
        m = [(self.me[0], self.me[1], (0, 0, 255))] if self.me else []
        return m + [(g.x, g.y, (0, 255, 0) if g.foe else (255, 0, 255)) for g in self.goals if g.alive]
    def step(self):
        if not self.off:
            try: p = self.think()
            except (ValueError, IndexError, ArithmeticError) as err: self.quit(type(err).__name__); p = None
            if p: return p
        p = self.old.step(); self.why = f"simple: {self.old.why}"; return p

    def think(self):
        e = self.eye
        if self.look is None: self.look = Look(e)
        size = max(self.w, self.h) if self.me else 0; W = e.W; lo, hi = (max(4, .35 * size), 1.7 * size) if size else (max(4, .005 * W), .08 * W)
        now = self.look.see(e.full, lo, hi)
        if self.me is None: return self.find(now)
        self.follow(now); self.ground(now)
        if self.off: return None
        if self.me is None: return self.find(now)
        self.creatures(now); self.measure(); return self.decide()

    # ---- who are we ----
    def find(self, now):
        """Push one way, then the other, and see which piece obeys. What we choose now shows up two pictures later."""
        e = self.eye; self.film = (self.film + [(self.look.firm.copy(), now)])[-8:]; k = len(self.pushes); push = self.pushes[k - 2] if k > 1 else 0; new = []; tiny = max(1, .001 * e.W)
        for p in now:
            near = [q for q in self.tracks if alike(q[0].color, p.color) and abs(q[0].w - p.w) < 4 and abs(q[0].h - p.h) < 4]; q = min(near, key=lambda q: abs(q[0].x - p.x) + abs(q[0].y - p.y), default=None)
            if q is None or abs(q[0].x - p.x) + abs(q[0].y - p.y) > .1 * e.W: new.append((p, 0.)); continue
            dx = p.x - q[0].x; new.append((p, .9 * q[1] + ((1 if dx * push > tiny else -1 if dx * push < -tiny else -.5) if push else (.3 if abs(dx) <= tiny else -1))))
        self.tracks = new; best = sorted(new, key=lambda q: -q[1])[:2]
        if k > 1 and best and best[0][1] >= 1.1 and (len(best) < 2 or best[0][1] - best[1][1] > .8):
            p = best[0][0]; self.w, self.h, self.color = int(p.w), int(p.h), p.color; self.sizes = [(p.w, p.h)]; self.phys = self.phys or [v * self.w for v in GUESS.values()] + [0.]
            self.me = (p.x, p.y, push * self.phys[1] * .15, 0., True); self.sent = [(self.pushes[-1], False)] * 4; self.film = [(f, [q for q in ps if q.w <= 1.7 * self.w and q.h <= 1.7 * self.h]) for f, ps in self.film]
            self.saw = (p.x, p.y); self.last = p.x; self.survey(); return None if self.off else self.decide()
        if e.t - self.since > 4: self.quit("cannot find myself"); return None
        d = (1, -1, -1, 1)[k % 4]; self.pushes.append(d); self.why = "which one am I?"; return self.prog().hold(self.keys[d], 200)

    def follow(self, now):
        """Compare the picture with what the model expected, and correct our position and speed."""
        x, y, vx, vy, gr = self.expect; mine = [p for p in now if alike(p.color, self.color, 70) and abs(p.w - self.w) < .4 * self.w and abs(p.h - self.h) < .4 * self.h]
        p = min(mine, key=lambda p: abs(p.x - x) + abs(p.y - y), default=None); self.jumpy = True; self.saw = (p.x, p.y) if p else (x, y)
        if p is None:
            self.lost += 1; self.me = self.expect
            if self.lost > 8: self.forget()
            return
        self.lost = 0; self.sizes = self.sizes[-20:] + [(p.w, p.h)]
        if abs(p.x - x) + abs(p.y - y) > 3 * self.w + 3 * self.h: self.me = (p.x, p.y, 0., 0., True); self.held = 0; self.plan = None; self.last = p.x; return      # sent back to the start
        fast = abs(p.x - self.last) / (REPLY * DT); self.last = p.x; self.fastest = max(self.fastest, min(fast, 3 * self.phys[0]))
        if len(self.log) > 40: self.phys[0] = min(self.phys[0], 1.1 * self.fastest)      # after a while, what we never reached is not possible
        if 1.05 * self.phys[0] < fast < 3 * self.phys[0]: self.phys[0] = fast                 # we have just been seen going faster than we thought possible
        lead = self.phys[7]; ax, ay = vx * lead, (0 if gr else vy * lead); rx, ry, dt = p.x - ax - x, p.y - ay - y, REPLY * DT; self.corners(p); self.miss = (abs(rx) + abs(ry)) / self.w
        if abs(rx) > 1: x = p.x - ax; vx = float(np.clip(vx + .5 * rx / dt, -self.phys[0], self.phys[0]))
        G = self.G; iy = lambda v: int(np.clip(round(v), 0, G.H - 2)); ix = int(np.clip(round(x), 0, G.W - 1)); floor, over = next(((v, q) for q in (0, -1, 1, -2, 2) for v in (p.y, p.y - 1, p.y + 1) if G.stand[iy(v), np.clip(ix + q, 0, G.W - 1)]), (None, 0))
        if floor is not None and (gr or vy >= 0 or ry > 2) and (gr or abs(ry) < .6 * self.h): y, vy, gr = float(iy(floor)), 0., True; x = float(ix + over) if over else x      # on the very edge
        else:
            if gr: vy = ry / dt; gr = False
            elif abs(ry) > 1: vy += .5 * ry / dt
            y = p.y - ay if abs(ry) > 1 else y
        self.me = (x, y, vx, vy, gr); self.jumpy = False

    def corners(self, p):
        """We are not where the model says. If another way to treat corners explains it, this game treats them so."""
        x, y, vx, vy, gr = self.expect; lead = self.phys[7]; far = lambda x, y, vx, vy: abs(x + vx * lead - p.x) + abs(y + vy * lead - p.y); now = far(x, y, vx, vy)
        if now < .4 * self.w or not self.before: return
        G = self.G; old = G.lip; best = (now, old)
        for lip in (0, .25, .5, .75, 1.):
            G.lip = lip * self.h; s = [np.array([v]) for v in self.before[0]]
            for i in range(REPLY): d, j = self.before[1][i // SLOT]; s = G.tick(self.phys, *s, np.array([d]), np.array([j]))
            best = min(best, (far(*(v[0] for v in s[:4])), G.lip))
        G.lip = old
        if best[0] < .25 * self.w and best[0] < .5 * now: self.lip = G.lip = best[1]; self.redraw()
    def redraw(self): self.drawn = [1e-9] * 3; self.wait = 0
    lip = 0; before = None

    # ---- what is solid, what is worth having ----
    def survey(self):
        """Solid is what is always there and never one of the small things."""
        fg = np.logical_and.reduce([f for f, _ in self.film]); small = np.zeros_like(fg); H, W = fg.shape
        for _, ps in self.film:
            for p in ps: small[int(p.y):int(p.y + p.h), int(p.x):int(p.x + p.w)] = True
        solid = cv2.morphologyEx((fg & ~small).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0; share = solid.mean(); G = self.G = Ground(solid, self.w, self.h, self.lip); self.chart = self.making = None
        x, y = int(self.me[0]), int(self.me[1]); under = G.stand[max(0, y - 2):, x].any()
        if not .004 < share < .75 or not under: self.quit("no ground here"); return
        _, lab = cv2.connectedComponents((~G.C.reshape(H, W)).astype(np.uint8), connectivity=4); home = next((lab[q, x] for q in (y, y - 1, y - 2, y + 1) if 0 <= q < H and lab[q, x]), 0); self.room = lab == home
        if not home: self.quit("I seem to be inside a wall"); return
        old = self.goals; self.goals = []; last = self.film[-1][1]
        for i, (_, ps) in enumerate(self.film):
            for p in ps:
                if self.mine(p) or not self.open(p) or any(abs(g.x - p.x) < 3 and abs(g.y - p.y) < 4 for g in self.goals): continue
                twins = [j for j, (_, qs) in enumerate(self.film) if j != i and any(abs(q.x - p.x) < 2.5 and abs(q.y - p.y) < 2.5 for q in qs)]
                if twins: self.goals.append(Thing(p))
        for p in last:
            if not self.mine(p) and self.open(p) and not self.known(p): self.add_foe(p)
    def mine(self, p): return alike(p.color, self.color, 40) and abs(p.w - self.w) < .3 * self.w and abs(p.h - self.h) < .3 * self.h and abs(p.x - self.me[0]) + abs(p.y - self.me[1]) < 6 * self.w
    def open(self, p): y, x = int(p.y + p.h - self.h), int(p.x + (p.w - self.w) / 2); return bool(self.room[max(0, y - 3):y + 3, max(0, x - 3):x + 4].any())
    def known(self, p): return any(not g.foe and g.alive and abs(g.x + g.w / 2 - p.x - p.w / 2) < 5 and abs(g.y + g.h - p.y - p.h) < 5 for g in self.goals)
    def add_foe(self, p): f = Foe(p); f.pace(self.G); self.goals.append(f); return f
    def ground(self, now):
        """Keep checking the ground: the first pictures can hide part of it, and a new level replaces all of it."""
        if len(self.film) < 9:
            self.film.append((self.look.firm.copy(), now)); n = len(self.film)
            if n in (5, 9):
                self.w, self.h = (int(max(q[i] for q in self.sizes)) for i in (0, 1))      # the edge of a moving thing is blurred, which hides a pixel
                keep = self.goals; self.survey()
                if n == 9 and not self.off: ys, xs = np.nonzero(self.room); m = 2 * max(self.w, self.h); self.look.box = (max(0, int(xs.min()) - m), max(0, int(ys.min()) - m), int(xs.max()) + self.w + m, int(ys.max()) + self.h + m)
                still = [g for g in self.goals if not g.foe]; self.goals = [g for g in keep if g.foe and not any(abs(g.x - q.x) < 3 and abs(g.y - q.y) < 5 for q in still)] + [next((k for k in keep if not k.foe and abs(g.x - k.x) < 4 and abs(g.y - k.y) < 5), g) for g in still] if keep else self.goals
            return
        x0, y0, x1, y1 = self.look.box or (0, 0, self.G.W, self.G.H); cut = slice(y0, y1, 3), slice(x0, x1, 3); s = self.G.solid[cut]; gone = (s & ~self.look.firm[cut]).sum() / max(1, s.sum()); self.odd = self.odd + 1 if gone > .1 else 0
        if self.odd > 2:
            self.resets += 1; self.forget()
            if self.resets > 2: self.quit("the ground keeps moving")
    def creatures(self, now):
        dt = self.eye.dt; x, y = self.me[:2]; left = [p for p in now if not self.mine(p)]; fg = self.look.fg
        for g in self.goals:
            if g.foe or not g.alive: continue
            box = fg[int(g.y + g.h * .3):int(g.y + g.h * .8) + 1, int(g.x + g.w * .25):int(g.x + g.w * .75) + 1]; over = abs(g.x - x) < .7 * self.w and abs(g.y + g.h - y - self.h) < .7 * self.h; g.touched += over
            if box.mean() < .3 or g.touched > 6: g.alive = False
        left = [p for p in left if not self.known(p) and self.open(p)]
        for f in [g for g in self.goals if g.foe and g.alive]:
            tx = float(f.ahead(dt)); near = [p for p in left if abs(p.y + p.h - f.y - f.h) < .8 * self.h and alike(p.color, f.color, 70)]; p = min(near, key=lambda p: abs(p.x - tx), default=None)
            if p and abs(p.x - tx) < (1.6 if f.speeds else 3.) * self.w: left.remove(p); f.seen(p, dt, self.ramps); continue
            f.miss += 1; close = abs(f.x - x) + abs(f.y - y) < 5 * self.w; f.x = tx
            if f.miss > (1 if close else 5): f.alive = False
        news = {}
        for p in left:                                                              # something we have not met
            back = next((g for g in self.goals if g.foe and not g.alive and alike(g.color, p.color) and abs(g.y - p.y) < 3 and abs(g.x - p.x) < 4 * self.w and g.lo - 2 <= p.x <= g.hi + 2), None); k = (round(p.x / 3), round(p.y / 3)); n, x0 = self.news.get(k, (0, p.x)); news[k] = (n + 1, x0)
            foot = self.G.stand[max(0, int(p.y + p.h - self.h) - 2):int(p.y + p.h - self.h) + 3, int(np.clip(p.x, 0, self.G.W - 1))].any()
            if back: back.x, back.miss, back.alive = p.x, 0, True
            elif n >= 5 and foot and len(self.goals) < 60: self.goals.append(Thing(p)); self.redraw()
            elif foot and k not in self.news and len(self.goals) < 60 and any(abs(p.x - q[0]) > 1 and abs(p.x - q[0]) < 2 * self.w and abs(p.y - q[1]) < 2 for q in self.strays): self.add_foe(p); self.redraw()
        self.news = news; self.strays = [(p.x, p.y) for p in left]
    strays = ()

    # ---- physics ----
    def measure(self):
        """Replay the last moves in the model with each number a little changed, and move the numbers to where the replay fits what we saw."""
        L = 4; self.log.append(((*self.saw, *self.me[2:]), self.sent)); k = len(self.log) - 1; self.broken = k if self.jumpy else self.broken
        if k - self.broken > L and any(abs(a[0][i] - b[0][i]) > 1 for a, b in zip(self.log[k - L:k], self.log[k - L + 1:]) for i in (0, 1)): self.useful = (self.useful + [k - L])[-40:]      # standing still teaches nothing
        n = len(self.useful)
        if n < 2 or len(self.goals) == 0 or self.settled > 12 and self.miss < .15: return
        base = self.useful[0]; S = np.array([[float(v) for v in m] for m, _ in self.log[base:]]); keys = np.array([k for _, k in self.log[base:]]).reshape(len(S), REPLY // SLOT, 2); at = np.array(self.useful) - base; T = REPLY * DT
        def run(P):
            """Each stretch starts from what we saw. The place is put right after every reply, the speed only half, so a wrong number keeps showing."""
            V = len(P); P = np.repeat(np.array(P), n, 0).T; lead = P[7]; r = []; v = None; look = lambda q: [np.tile(S[at + q, i], V) for i in range(5)]
            x, y, vx, vy, gr = look(0); gr = gr > 0; x = x - vx * lead; y = y - vy * lead
            for q in range(L):
                for i in range(REPLY): k = keys[at + q, i // SLOT]; x, y, vx, vy, gr = self.G.tick(P, x, y, vx, vy, gr, np.tile(k[:, 0], V), np.tile(k[:, 1] > 0, V))
                sx, sy, _, wy, on = look(q + 1); on = on > 0; rx, ry = sx - x - vx * lead, sy - y - vy * lead; r += [rx.reshape(V, n), ry.reshape(V, n)]
                vx = vx + .5 * rx / T; vy = np.where(on, 0, np.where(gr, wy, vy + .5 * ry / T)); gr = on; x = sx - vx * lead; y = sy - vy * lead
                if q == 1: v = vx.reshape(V, n), vy.reshape(V, n)
            return np.clip(np.concatenate(r, 1) / self.w, -1, 1), v
        def moved(P, step): Q = P * np.exp(np.append(step[:7], 0)); Q[7] = np.clip(P[7] + .1 * step[7], -.034, .034); return Q
        P = np.array(self.phys); E = np.eye(8) * .04; R, _ = run([P] + [moved(P, d) for d in E]); J = (R[1:] - R[0]).T / .04; sure = 1 / (1 + (R[0] / .25) ** 2)      # surprises (a bump, a blow) count for little
        step = np.clip(-np.linalg.solve((J.T * sure) @ J + .003 * n * np.eye(8), (J.T * sure) @ R[0]), -.25, .25)
        tries = [P, moved(P, .3 * step), moved(P, step)] + [P * np.where(np.arange(8) == i, f, 1) for i in range(5) for f in (.7, 1.45)]; R, v = run(tries); cost = (R ** 2 / (1 + (R / .25) ** 2)).sum(1) * np.where(np.arange(len(tries)) < 3, 1, 1.05); k = int(cost.argmin()); self.phys = [float(q) for q in tries[k]]; self.cost = float(cost[k] / n)
        for i, a in enumerate(self.useful): m, q = self.log[a + 2]; self.log[a + 2] = ((m[0], m[1], float(v[0][k, i]), float(v[1][k, i]), m[4]), q)      # better numbers give better speeds, and those better numbers
        self.settled = self.settled + 1 if k == 0 or np.abs(step).max() < .02 else 0
    fastest = 0.; settled = 0; miss = 9.; jumped = False; hope = 0.; stuck = 0; wait = 0; calm = 0; spot = (0, 0); cost = 9.; sent = (); jumpy = True

    # ---- the next move ----
    def scene(self):
        T = np.arange(330) * DT + REPLY * DT; gs = self.goals; m = len(gs); X = np.zeros((330, m)); Y = np.zeros((330, m))
        X[:] = -1e6                                                                 # what is gone cannot be hit
        for i, g in ((i, g) for i, g in enumerate(gs) if g.alive): X[:, i] = g.x + (g.w - self.w) / 2 if not g.foe else g.ahead(T) + (g.w - self.w) / 2; Y[:, i] = g.y + g.h - self.h if g.foe else g.y + (g.h - self.h) / 2
        w = np.array([(g.w + self.w) / 2 for g in gs]); h = np.array([(g.h + self.h) / 2 for g in gs]); foe = np.array([g.foe for g in gs], bool)
        return Goals(X, Y, w, h, foe, foe & self.kill)
    def draw(self, scene):
        """Bring the map up to date, a fixed amount of work at a time."""
        self.wait -= 1
        if len(self.film) < 9 or not self.jumped: return                             # not before we know the ground and how we jump
        if self.making is None and (self.chart is None or self.wait <= 0 and max(abs(b / a - 1) for a, b in zip([self.phys[0], self.phys[6] ** 2 / self.phys[5], self.phys[6] / self.phys[5]], self.drawn)) > .025):
            self.drawn = [self.phys[0], self.phys[6] ** 2 / self.phys[5], self.phys[6] / self.phys[5]]; self.wait = 25; x, y = self.me[:2]; far = [(not g.alive or g.foe and not self.kill, abs(g.x - x) + 2 * abs(g.y - y), i) for i, g in enumerate(self.goals)]
            use = sorted(i for d, _, i in sorted(far)[:MOST] if not d); q = Goals(scene.X[:, use], scene.Y[:, use], scene.w[use], scene.h[use], scene.foe[use], scene.kill[use])
            zones = [(self.goals[i].lo, self.goals[i].hi, self.goals[i].y + self.goals[i].h - self.h) if self.goals[i].foe else None for i in use]
            self.making = Chart(self.G, self.phys[:6] + [self.phys[6] * (1 + self.hope)], q, zones, self.room); self.making.use = use
        if self.making is not None:
            for _ in range(2 if self.chart else 3):
                if next(self.making.work, 0) == 0 and self.making.done: self.chart, self.making = self.making, None; break
    def cost_left(self, o, got, when=0):
        """Seconds still needed after each plan, from where it ends."""
        live = np.array([g.alive and (not g.foe or self.kill) for g in self.goals]); n = len(o["x"]); c = self.chart
        if c is None:
            s = self.scene_now; d = (np.abs(o["x"][:, None] - s.X[0]) + 1.7 * np.abs(o["y"][:, None] - s.Y[0])) / self.phys[0] * 1.3 + np.where(got | ~live, 1e3, 0); return np.minimum(d.min(1, initial=60), 60) + 2. * (live & ~got).sum(1), np.zeros(n, int)
        bits = np.zeros(n, int); all_ = 0; k = c.node(o["x"], o["y"], o["vx"]); g = self.scene_now; q = np.minimum(when + o["t"], len(g.X) - 1).astype(int); late = np.zeros((n, len(c.use)))
        for b, i in enumerate(c.use):
            if live[i]: all_ |= 1 << b; bits |= got[:, i].astype(int) << b
            if g.foe[i]: late[:, b] = np.where(np.abs(o["y"] - g.Y[0, i]) < .6 * self.h, np.minimum(np.abs(o["x"] - g.X[q, i]) / self.phys[0], 4.), .7)      # a creature must be met, not only its floor
        left = np.zeros(n)
        for b in np.unique(bits):
            m = all_ & ~int(b); js = [j for j in range(len(c.use)) if m >> j & 1]; q = np.nonzero(bits == b)[0]
            if js: t = c.T[k[q]][:, js]; left[q] = (t + 1000 * (t > 59) + late[q][:, js] + np.array([c.f[m ^ (1 << j), j] for j in js])).min(1)
        return np.where(k < 0, left.max(initial=0) + 1, left), k
    def decide(self):
        G = self.G; P = self.phys = list(self.phys); s = [np.array([v]) for v in self.me]
        for i in range(REPLY): d, j = self.sent[i // SLOT]; s = G.tick(P, *s, np.array([d]), np.array([j]))      # the keys already on their way
        self.before = self.me, self.sent; S = tuple(v[0].item() for v in s); self.expect = S; self.scene_now = g = self.scene()
        if not any(q.alive for q in self.goals): self.old.eye = self.eye; self.sent = [(0, False)] * 4; return self.wander()
        self.draw(g)
        P = P[:6] + [P[6] * (1 + self.hope), P[7]]; K = FULL if S[4] else FALL
        if S[4] and not self.jumped: K = FULL[:, (FULL[3] > 0) & (FULL[4] < 6)]; self.plan = None      # measure a jump first: every plan needs to know how high we go
        if self.plan is not None: K = np.concatenate([K, self.plan[:, None]], 1)
        # A goal in hand is worth a second more than one still promised. Without that, waiting beside one can look as good as taking it
        o = play(G, P, S, K, g); got = o["got"] < 9000; m = got.shape[1]; left, node = self.cost_left(o, got); score = o["t"] * DT + left - 1.2 * got.sum(1) + 25 * o["dead"] + 2 * (~o["landed"] & ~o["dead"])
        if self.plan is not None: score[-1] -= .06
        order = np.argsort(score, kind="stable"); picks, met = [], set()
        for i in order[:200]:
            key = (int(node[i]), got[i].tobytes())
            if key in met: continue
            met.add(key); picks.append(i)
            if len(picks) == 12: break
        picks = np.array(picks); n = len(picks); twice = np.concatenate([picks, picks]); off = np.repeat([-.15 * self.w, .15 * self.w], n)      # would it still work from a little to the left or right?
        o3 = play(G, P, (S[0] + off, *S[1:]), K[:, twice], g); risk = np.zeros(K.shape[1]); np.add.at(risk, twice, np.where(o3["dead"] & ~o["dead"][twice], 3., .7 * (np.abs(o3["y"] - o["y"][twice]) > .5 * self.h)))
        r = np.repeat(picks, SECOND.shape[1]); K2 = np.tile(SECOND, len(picks))
        o2 = play(G, P, (o["x"][r], o["y"][r], o["vx"][r], 0., True), K2, g, o["t"][r].astype(int), 84, got[r]); got2 = got[r] | (o2["got"] < 9000); left2, _ = self.cost_left(o2, got2, o["t"][r])
        total = (o["t"][r] + o2["t"]) * DT + left2 - .8 * got2.sum(1) - .4 * got[r].sum(1) + 25 * (o["dead"][r] | o2["dead"]) + 2 * (~o2["landed"] & ~o2["dead"]) + 2 * (~o["landed"][r]) + risk[r]; total -= .06 * (r == len(score) - 1) * (self.plan is not None)
        best = int(r[int(total.argmin())]); self.calm = self.calm + 1 if abs(S[0] - self.spot[0]) + abs(S[1] - self.spot[1]) < self.w else 0
        if not self.calm: self.spot = S[:2]
        if self.calm > 9 and S[4]:                                                  # waiting here leads nowhere: go somewhere else and look again
            far = np.nonzero(~o["dead"] & o["landed"] & (np.abs(o["x"] - S[0]) + np.abs(o["y"] - S[1]) > 3 * self.w))[0]; best = int(self.rng.choice(list(far))) if len(far) else best
        k, jt = K[:, best], int(o["jt"][best]); slots = []
        for q in range(8):
            i = q * SLOT; d = (k[5] if i < jt + k[6] else k[7]) if i >= jt else (k[0] if i < k[1] else k[2]); slots.append((int(d), jt <= i < jt + 15 or i < self.held))
        self.jumped |= jt < REPLY; self.held = max(self.held, jt + 15 if jt < REPLY else 0) - REPLY; self.sent = slots[:4]
        if jt < REPLY: self.plan = np.array([k[5], jt + k[6] - REPLY, k[7], 0, 0, 0, 0, 0])
        else: self.plan = np.array([k[0], k[1] - REPLY, k[2], k[3], max(0, k[4] - REPLY), k[5], k[6], k[7]])
        self.stuck = self.stuck + 1 if self.chart and total.min() > 1000 else 0
        if self.stuck > 8 and self.hope < .1: self.hope += .02; self.stuck = self.wait = 0; self.chart = None if self.making is None else self.chart      # no goal in reach: perhaps we jump a little higher than we think
        ready = "" if self.chart else ", drawing the map"; self.why = f"{sum(q.alive for q in self.goals)} goals, about {total.min():.0f}s, off by {self.miss:.2f}{ready}"
        return self.press(slots)
    def wander(self): p = self.old.step(); self.why = "nothing left to get: looking around"; self.me = None; self.forget(); return p
    def press(self, slots):
        p = self.prog(); i = 0
        while i < len(slots):
            n = i
            while n < len(slots) and slots[n] == slots[i]: n += 1
            d, j = slots[i]; p.hold([self.keys.get(d), self.jump if j else None], 50 * (n - i)); i = n
        return p
