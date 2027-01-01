"""Roll a ball through a maze of blocks seen from above, while the camera follows it.

1. Find the grid once, on a still picture: how wide a block is, and how much smaller the floor looks than the block tops above it.
2. Follow the camera by lining each picture up with the last one, and the ball by its colour. Together they give our place in the maze.
3. A block we can see floor in is open for good. A block fully in view that shows no floor is a wall.
4. Plan the cheapest way to the far corner, treating what we have not seen yet as passable but dear.
5. Try out thousands of ways to push over the next second, with the ball's momentum, and send the first part of the best one."""
import heapq
import cv2, numpy as np
from skills import Explore

N0 = 64                                                        # the map holds 128 x 128 blocks; we start in the middle
FINE = 12                                                      # points per block when steering
STEER = np.array([(x, y) for x in (0, -1, 1) for y in (0, -1, 1)], np.float32)
SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))

def plan(K, me, toward, size=0, link=2.5, room=1.5, post=8, rim=20):
    """The cheapest way from our block to the way out if we can see one, or else to where the far corner should be. K holds 0 for a
    block we have not seen, 1 open, 2 wall; unseen blocks can be crossed, at a price. Also returns the size of the maze if known."""
    o = (K == 1).astype(np.uint8); two = np.ones((2, 2), np.uint8); wide = cv2.dilate(cv2.erode(o, two, anchor=(0, 0), borderValue=0), two, anchor=(1, 1))      # open ground two blocks across is outside the maze
    wide[me[1], me[0]] = 0; ys, xs = np.nonzero(K == 2)
    if not len(xs): return [], size, "nothing to see"
    walls, known = [], []
    for a, m in ((0, xs), (1, ys)):                                              # the outer walls: the last ones we saw, if there is open ground behind them
        line = np.nonzero(wide.any(a))[0]; lo, hi = int(m.min()), int(m.max()); sure = (bool((line < lo).any()), bool((line > hi).any())); walls.append([lo, hi]); known.append(sure)
    size = max([size] + [w[1] - w[0] for w, k in zip(walls, known) if all(k)]); goal = []
    for w, k, s in zip(walls, known, toward):                                    # mazes are often as wide as they are high, and the next is seldom smaller
        if not k[s > 0]: w[s > 0] = max(w[1] + 2, w[0] + size) if s > 0 else min(w[0] - 2, w[1] - size)
        goal.append(w[s > 0] - s)
    goal = tuple(goal); x0, y0, x1, y1 = max(1, walls[0][0] - 2), max(1, walls[1][0] - 2), min(K.shape[1] - 2, walls[0][1] + 2), min(K.shape[0] - 2, walls[1][1] + 2)      # never off our map
    cost = {me: 0.0}; back = {}; heap = [(0.0, me)]; edge = hit = None
    def price(x, y):
        if K[y, x] == 1: return 1
        for v, w, k, s in zip((x, y), walls, known, toward):                     # an unseen piece of the outer wall is seldom a way out, least of all on the side we came from
            for i in (0, 1):
                if k[i] and v == w[i]: return rim if i == (s > 0) else 10 * rim
        return (post, link, room)[(x % 2 == goal[0] % 2) + (y % 2 == goal[1] % 2)]
    while heap:
        c, q = heapq.heappop(heap)
        if c > cost[q]: continue
        x, y = q; new = K[y, x] == 1 and any(K[y + b, x + a] == 0 for a, b in SIDES)
        if wide[y, x] or (q == goal and (new or K[y, x] == 0)): hit = q; break
        if edge is None and new and q != me: edge = q                            # the nearest place next to something we have not seen
        for a, b in SIDES:
            z = (x + a, y + b)
            if not (x0 <= z[0] <= x1 and y0 <= z[1] <= y1) or K[z[1], z[0]] == 2: continue
            d = c + price(*z)
            if d < cost.get(z, 1e9): cost[z] = d; back[z] = q; heapq.heappush(heap, (d, z))
    hit = hit or edge
    if hit is None: return [], size, "nowhere to go"
    out = [hit]
    while out[-1] in back: out.append(back[out[-1]])
    out = out[::-1]; why = f"{'out' if wide[hit[1], hit[0]] else 'exploring'}, {len(out) - 1} blocks to go"
    if len(out) > 1: out.append((2 * out[-1][0] - out[-2][0], 2 * out[-1][1] - out[-2][1]))      # roll on through the end, do not brake for it
    return out, size, why

class Roll(Explore):
    name = "ballmaze"
    def __init__(self, a): super().__init__(a); self.pitch = None; self.bright = None; self.told = None; self.r = None; self.size = 0; self.words = self.still = None; self.moves = 0; self.toward = None; self.sees_ball = True; self.fresh()
    def fresh(self):
        """A new maze: forget the map, keep what we know about the ball and the blocks."""
        self.cam = self.pos = None; self.vel = np.zeros(2); self.sent = [(0, 0)] * 4; self.last = None; self.free = np.zeros((2 * N0, 2 * N0), np.float32); self.shut = np.zeros_like(self.free); self.path = []; self.spot = None; self.rest = 0

    # ---- seeing
    def solid(self):
        """Everything that is not bare floor. Floor is plain and has its own tint; blocks have a pattern and a different tint."""
        a = self.eye.img.astype(np.float32); b = cv2.GaussianBlur(a, (0, 0), 2.5); s, rb, gg = cv2.split(cv2.transform(b, np.float32([[1, 1, 1], [-1, 0, 1], [-1, 2, -1]])))
        g = cv2.transform(a, np.float32([[1 / 3] * 3])); var = cv2.subtract(cv2.GaussianBlur(cv2.multiply(g, g), (0, 0), 2.5), cv2.multiply(s, s, scale=1 / 9)); tint = cv2.add(cv2.absdiff(rb, 0), cv2.absdiff(gg, 0))
        return cv2.erode(((tint > .02 * s + .3) | (var > (s / 30 + .5) ** 2)).astype(np.uint8), np.ones((7, 7), np.uint8))      # the blur made everything 3 pixels fatter
    def pattern(self):
        g = self.eye.gray.astype(np.float32); m = cv2.GaussianBlur(g, (0, 0), 4); var = cv2.subtract(cv2.GaussianBlur(cv2.multiply(g, g), (0, 0), 4), cv2.multiply(m, m)); return cv2.divide(cv2.subtract(g, m), cv2.sqrt(cv2.max(var, 0)) + 2)
    def edges(self, solid):
        """How much edge there is along each column and each row: far edges of blocks, then near edges, seen from the middle."""
        lines = []
        for A in (solid, cv2.transpose(solid)):
            up, down = [cv2.reduce(cv2.subtract(p, q), 0, cv2.REDUCE_SUM, dtype=cv2.CV_32F)[0] for p, q in ((A[:, 1:], A[:, :-1]), (A[:, :-1], A[:, 1:]))]; x = np.arange(len(up)) + 1.0 - A.shape[1] / 2; out = x > 0      # 0 minus 1 gives 0 here
            lines.append((x, np.where(out, down, up), np.where(out, up, down)))
        return lines
    def settle(self, solid, reach=.2):
        """Lining pictures up leaves a small error each time. Block edges lie on the grid, so nudge the camera until they do."""
        for a, (x, far, _) in enumerate(self.edges(solid)):
            z = ((x / self.pitch + self.cam[a]) % 1) - .5; near = np.abs(z) < reach; w = far * near
            if w.sum() < .15 * solid.shape[a]: continue
            h = np.bincount(((z[near] + reach) * 100).astype(int), far[near], int(200 * reach) + 1); h = np.convolve(h, (.3, .6, 1, .6, .3), "same"); k = int(h.argmax()); q = np.abs(z - (k + .5) / 100 + reach) < .05
            self.cam[a] -= .5 * float((z * far * q).sum() / max(1e-6, (far * q).sum()))

    def find_grid(self, solid):
        """The block size, and where the grid lies. Going outwards from the middle, a block's far edge is the edge of its top, and
        its near edge is where it meets the floor, which is further from the camera and so drawn smaller."""
        W = solid.shape[1]; lines = self.edges(solid)
        def fit(x, e, p):
            """How much of the edge falls on lines p apart, for each place the lines could start."""
            n = int(round(p)); h = np.bincount(np.floor((x % p) / p * n).astype(int) % n, e, n) / (e.sum() + 1e-6); return np.convolve(np.concatenate((h[-2:], h, h[:2])), (.5, 1, 1, 1, .5), "valid") - 4 / n
        def tries(sizes, shrinks):
            for p in sizes:
                far = [fit(x, f, p) for x, f, _ in lines]
                for s in shrinks:
                    n = [fit(x, r, p * s) for x, _, r in lines]; T = [f + n0[(np.arange(len(f)) * len(n0) / len(f)).astype(int)] for f, n0 in zip(far, n)]
                    yield T[0].max() + T[1].max(), float(p), s, (T[0].argmax() + .5) / len(far[0]), (T[1].argmax() + .5) / len(far[1])
        if self.pitch: found = list(tries([self.pitch], [self.shrink]))
        else: found = sorted(tries(np.arange(2.2 * self.r, .36 * W, 2.0), (1, .9, .8, .7, .6)), reverse=True)[:6]; found = [t for f in found for t in tries((f[1] - 1, f[1], f[1] + 1), (f[2], f[2] - .05, f[2] + .05))]      # roughly, then finer round the best
        best = max(found)
        if best[0] < 1.2: return None
        def off(p):                                                              # how far edges lie from the nearest line, to get the size to a fraction of a pixel
            return sum((np.minimum(.1, np.abs((x / p - f + .5) % 1 - .5)) * e).sum() / (e.sum() + 1e-6) for (x, e, _), f in zip(lines, (round(2 * best[3]) / 2, round(2 * best[4]) / 2)))
        return best[0], float(min(np.arange(best[1] - 1.5, best[1] + 1.55, .1), key=off)), *best[2:]

    def writing(self, solid, shift):
        """Words and counters drawn over the game stay where they are while the maze slides past. They hide what is under them."""
        H, W = solid.shape; e = self.eye
        if self.words is None: self.words = np.zeros((H, W), bool); self.words[:H // 16] = self.words[-(H // 16):] = True; self.still = np.zeros((H, W), np.float32)      # usually along the edges, until we know better
        if e.prev is not None and np.hypot(*shift) * self.pitch > 8:
            sharp = cv2.absdiff(e.gray, cv2.blur(e.gray, (9, 9))) > 25; self.still = (self.still + 1) * ((e.diff < 20) & sharp); self.moves += 1
            if self.moves == 12: self.words[:] = False
            if self.moves >= 12: self.words |= cv2.dilate((self.still >= 10).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0

    def begin(self, solid):
        """The first picture of a maze. The ball rests in the middle of the screen."""
        H, W = solid.shape; img = self.eye.img; b = max(3, H // 16)
        if self.told is None:
            n, lab, st, ce = cv2.connectedComponentsWithStats(solid); i = lab[H // 2, W // 2]
            if not i or max(st[i][2], st[i][3]) > .2 * H: return False
            self.r = float(np.sqrt(st[i][4] / np.pi)); yy, xx = np.mgrid[:H, :W]; ball = np.hypot(xx - ce[i][0], yy - ce[i][1]) < .85 * self.r; code = self.tint(img)
            mine = np.bincount(code[ball], minlength=4096) / ball.sum(); rest = np.bincount(code[~ball], minlength=4096) / (~ball).sum(); self.told = (mine / (mine + 12 * rest + 1e-4) > .5).astype(np.float32)
        s = solid.copy(); cv2.circle(s, (W // 2, H // 2), int(1.25 * self.r), 0, -1); s[:b] = s[b]; s[-b:] = s[-b - 1]      # words are usually written along the edges
        got = self.find_grid(s)
        if got is None: return False
        _, p, self.shrink, fx, fy = got
        self.pitch = p if self.pitch is None else self.pitch; self.lift = 1 + .75 * (1 / self.shrink - 1)      # the ball lies lower than the tops, so its movement looks smaller
        self.cam = np.array([(.5 - fx + .5) % 1 - .5, (.5 - fy + .5) % 1 - .5]); self.pos = self.cam.copy(); self.vel = np.zeros(2)
        m = cv2.moments(s, True); self.toward = self.toward or (1 if m["m10"] / m["m00"] > W / 2 else -1, 1 if m["m01"] / m["m00"] > H / 2 else -1); return True      # we start in a corner, so the maze lies on the other side
    def tint(self, img): a = cv2.GaussianBlur(img, (0, 0), 1.5).astype(np.int32); _, g, r = cv2.split(a); s = cv2.transform(a, np.ones((1, 3), np.float64)) + 1; return (r * 63 // s << 6) | (g * 63 // s)

    def follow(self, pat, solid, guess):
        """Where the ball is on screen, and from the shift since the last picture, where the camera is."""
        H, W = pat.shape; c = np.array([W / 2, H / 2]); k = 2 * int(self.r) + 1; lim = int(1.3 * self.pitch) + k
        y0, x0 = max(0, H // 2 - lim), max(0, W // 2 - lim); f = self.told[self.tint(self.eye.img[y0:H // 2 + lim, x0:W // 2 + lim])]; _, v, _, at = cv2.minMaxLoc(cv2.boxFilter(f, -1, (k, k))); self.sees_ball = v > .3
        if self.sees_ball:
            X, Y = at; q = f[max(0, Y - k):Y + k, max(0, X - k):X + k]; m = cv2.moments(q); self.off = (np.array([m["m10"] / m["m00"] + max(0, X - k) + x0, m["m01"] / m["m00"] + max(0, Y - k) + y0]) - c + .5) * self.lift / self.pitch
        want = (guess - self.off - self.cam) * self.pitch; mx, my = int(min(1.3 * self.pitch, W / 3)), int(min(1.3 * self.pitch, H / 3)); reach = .55 * self.pitch
        lo = [int(max(0, z - u - reach)) for z, u in zip((mx, my), want)]; hi = [int(min(2 * z, z - u + reach)) + 1 for z, u in zip((mx, my), want)]
        lo = [min(a, 2 * z - 8) for a, z in zip(lo, (mx, my))]; hi = [max(a + 8, b) for a, b in zip(lo, hi)]
        r = cv2.matchTemplate(pat[lo[1]:hi[1] + H - 2 * my, lo[0]:hi[0] + W - 2 * mx], self.last[my:H - my, mx:W - mx], cv2.TM_CCOEFF_NORMED); yy, xx = np.ogrid[:r.shape[0], :r.shape[1]]; r = r - .5 * ((xx + lo[0] - mx + want[0]) ** 2 + (yy + lo[1] - my + want[1]) ** 2) / self.pitch ** 2      # blocks all look alike: prefer the shift we expect
        _, v, _, at = cv2.minMaxLoc(r); d = []
        for i, n in ((0, r.shape[1]), (1, r.shape[0])):                          # the peak, to a fraction of a pixel
            j = at[i]; g = (lambda q: float(r[at[1], q])) if i == 0 else (lambda q: float(r[q, at[0]])); z = (g(j - 1) - g(j + 1)) / (2 * (g(j - 1) - 2 * v + g(j + 1)) - 1e-9) if 0 < j < n - 1 else 0; d.append((mx, my)[i] - lo[i] - j - z)
        self.match = v
        if v > .25: self.cam = self.cam + np.array(d) / self.pitch
        else: self.cam = guess - self.off
        self.settle(solid)
        return self.cam + self.off

    def look(self, solid):
        """Mark each block in view as open or shut. If a block were open, we know which part of its floor would show past the
        tops around it: look only there. Bare floor there means open, anything else means shut."""
        H, W = solid.shape; p = self.pitch; K = 12; u = (np.arange(K) + .5) / K - .5; parts = []
        for a, L in ((0, W), (1, H)):
            i0, n = int(np.floor(self.cam[a] - L / 2 / p)), int(L / p) + 3; own = np.repeat(np.arange(n) + i0, K); q = own + np.tile(u, n) - self.cam[a]; X = np.round(q * p + L / 2).astype(int)
            shows = (np.abs(q / self.shrink + self.cam[a] - own) < .5 + 1e-6) & (np.abs(np.tile(u, n)) < .38) & (X >= 2) & (X < L - 2); parts.append((i0, n, np.clip(X, 0, L - 1), shows))
        (i0, nx, X, sx), (j0, ny, Y, sy) = parts; E = sy[:, None] & sx[None] & ~self.words[Y][:, X]; S = (solid[Y][:, X] == 0) & E; count = lambda M: M.reshape(ny, K, nx, K).sum((1, 3)); n = count(E); f = count(S) / np.maximum(1, n)
        A = (slice(j0 + N0, j0 + N0 + ny), slice(i0 + N0, i0 + N0 + nx)); w = np.minimum(1, n / 40) * (n >= 8); self.free[A] += w * (f > .6); self.shut[A] += w * (f < .15)
        me = (int(round(self.pos[1])) + N0, int(round(self.pos[0])) + N0); self.kind = np.where(self.free > self.shut, 1, np.where(self.shut > 0, 2, 0)); self.kind[me] = 1

    # ---- planning
    def plan(self):
        me = tuple(int(round(v)) + N0 for v in self.pos); out, size, why = plan(self.kind, me, self.toward, self.size)
        if len(out) < 2: out, size, why = plan(np.where((self.kind == 2) & (self.shut < 2), 0, self.kind), me, self.toward, self.size)      # we must have taken something for a wall: doubt those we hardly saw
        self.size, self.why = size, why; return out

    # ---- steering
    def terrain(self, path):
        """A fine map around us: where the ball's middle can be, and how far each point is from the end of the visible way."""
        way = path[:9]; X, Y = [w[0] for w in way], [w[1] for w in way]; x0, y0, x1, y1 = min(X) - 2, min(Y) - 2, max(X) + 3, max(Y) + 3; shut = (self.kind[y0:y1, x0:x1] != 1).astype(np.uint8)
        for a, b in way: shut[b - y0, a - x0] = 0
        big = cv2.copyMakeBorder(np.repeat(np.repeat(shut, FINE, 0), FINE, 1), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1); rad = self.r * self.lift / self.pitch * FINE; go = (cv2.distanceTransform(1 - big, cv2.DIST_L2, 5) > rad)[1:-1, 1:-1].astype(np.uint8)
        front = np.zeros_like(go); g = lambda q: (int((q[1] - y0 + .5) * FINE), int((q[0] - x0 + .5) * FINE)); front[g(way[-1])] = 1; far = np.zeros(go.shape, np.uint16)
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)); box = np.ones((3, 3), np.uint8)
        for i in range(10 * FINE):
            front = cv2.min(cv2.dilate(front, cross if i % 3 else box), go); far += (front == 0)
        self.at0 = np.array([x0 - N0 - .5, y0 - N0 - .5]); return go, far.astype(np.float32) / FINE

    def roll(self, p, v, push, go, ticks, h):
        """Move balls on by some ticks of 1/60 s. They bounce a little off walls."""
        keep, add = np.exp(-self.p["roll_drag"] * h / 60), self.p["roll_push"] * h / 60; top, side = go.shape[0] - 1, go.shape[1] - 1; col = lambda q: np.clip((q * FINE).astype(np.int32), 0, side); row = lambda q: np.clip((q * FINE).astype(np.int32), 0, top); x, y, vx, vy = p[0], p[1], v[0], v[1]; s = h / 60
        for _ in range(ticks):
            vx = vx * keep + push[0] * add; vy = vy * keep + push[1] * add; a = x + vx * s; ok = go[row(y), col(a)] > 0; x = np.where(ok, a, x); vx = np.where(ok, vx, -.25 * vx)
            b = y + vy * s; ok = go[row(b), col(x)] > 0; y = np.where(ok, b, y); vy = np.where(ok, vy, -.25 * vy)
        return (x, y), (vx, vy)

    DEPTH, KEEP = 6, 150                                       # tenths of a second to look ahead, and how many ways to keep
    def steer(self, go, far):
        """Search over pushes that change every tenth of a second. Keep the few hundred most promising and different ones."""
        P, V = self.simulate(go); x, y, vx, vy = (np.array([q], np.float32) for q in (*(P - self.at0), *V)); first = np.zeros((1, 2), np.int64); value = lambda x, y: far[np.clip((y * FINE).astype(int), 0, far.shape[0] - 1), np.clip((x * FINE).astype(int), 0, far.shape[1] - 1)]
        for d in range(self.DEPTH):
            n = len(x); u = np.repeat(np.arange(9), n); x, y, vx, vy = (np.tile(q, 9) for q in (x, y, vx, vy)); first = np.tile(first, (9, 1))
            if d < 2: first[:, d] = u
            (x, y), (vx, vy) = self.roll((x, y), (vx, vy), (STEER[u, 0], STEER[u, 1]), go, 3, 2); (cx, cy), _ = self.roll((x, y), (vx, vy), (0, 0), go, 3, 5); cost = value(cx, cy) + .02 * (u > 0)
            order = np.argsort(cost, kind="stable")[:6 * self.KEEP]; key = (((np.round(x * 10) * 400 + np.round(y * 10)) * 40 + np.round(vx * 2)) * 40 + np.round(vy * 2))[order]; _, i = np.unique(key, return_index=True); order = order[np.sort(i)[:self.KEEP]]; x, y, vx, vy, first = x[order], y[order], vx[order], vy[order], first[order]
        return [tuple(int(z) for z in STEER[k]) for k in first[0]]
    def simulate(self, go):
        """Where the ball will be when this reply takes effect: what we sent last time plays out first."""
        p, v = self.pos - self.at0, self.vel
        for u in self.sent: p, v = self.roll((np.array([p[0]]), np.array([p[1]])), (np.array([v[0]]), np.array([v[1]])), u, go, 3, 1); p, v = np.array([p[0][0], p[1][0]]), np.array([v[0][0], v[1][0]])
        return p + self.at0, v

    def step(self):
        e = self.eye; b = self.b; light = float(np.percentile(e.gray, 60)); self.bright = light if self.bright is None else self.bright
        if self.pitch and light < .55 * self.bright: self.fresh(); self.toward = None; self.alive = e.t; self.why = "dark: a new maze is coming"; return self.prog().hold((), 200)
        solid = self.solid(); pat = self.pattern()
        if self.rest: self.rest -= 1; self.alive = e.t; self.why = "lost: stop, and start the map again"; return self.prog().hold((), 200)
        if self.cam is None:
            if self.pitch and light < .6 * self.bright: self.alive = e.t; self.why = "waiting for the light"; return self.prog().hold((), 200)
            old = None
            if not self.begin(solid): p = super().step(); self.why = "no grid yet, " + getattr(self, "why", ""); return p
        else:
            old = self.cam.copy(); guess = self.next[0]; at = self.follow(pat, solid, guess); miss = at - guess
            self.vel = self.next[1] + self.p["roll_trust"] * miss / e.dt; self.pos = at
            if np.abs(self.pos).max() > N0 - 14: self.fresh(); self.rest = 4; self.why = "lost"; return self.prog().hold((), 200)      # off our map
        if self.sees_ball: self.alive = e.t
        self.last = pat; self.bright += .1 * (light - self.bright)
        if self.spot is None or np.hypot(*(self.pos - self.spot[1])) > .8: self.spot = (e.t, self.pos.copy())
        self.writing(solid, (0, 0) if old is None else self.cam - old); self.look(solid); path = self.plan()
        if len(path) < 2 or e.t - self.spot[0] > 3: self.fresh(); self.rest = 4; self.why = "lost"; return self.prog().hold((), 200)      # the map must be wrong
        go, far = self.terrain(path); me = self.pos - self.at0; i, j = np.clip((me * FINE).astype(int), 0, (go.shape[1] - 1, go.shape[0] - 1)); self.path = path
        if not go[j, i]:                                                        # a small error put us inside a wall: use the nearest place that fits
            ys, xs = np.nonzero(go); k = np.argmin((xs - i) ** 2 + (ys - j) ** 2); self.pos = np.array([xs[k] + .5, ys[k] + .5]) / FINE + self.at0
        self.next = self.simulate(go); u = self.steer(go, far); p = self.prog()
        for x, y in u: p.hold([b.dirs.get("right" if x > 0 else "left") if x else None, b.dirs.get("down" if y > 0 else "up") if y else None], 100)
        self.sent = [u[0], u[0], u[1], u[1]]; return p
    def marks(self):
        """What it believes, drawn on the picture by lab/offline.py: walls red, open blocks green, the way in blue."""
        if self.cam is None: return []
        e = self.eye; at = lambda x, y: ((x - N0 - self.cam[0]) * self.pitch * e.k + e.W / 2, (y - N0 - self.cam[1]) * self.pitch * e.k + e.H / 2); out = []
        for y, x in zip(*np.nonzero(self.kind)): out.append((*at(x, y), (0, 0, 255) if self.kind[y, x] == 2 else (0, 255, 0)))
        out += [(*at(x, y), (255, 128, 0)) for x, y in self.path]; return [m for m in out if 0 <= m[0] < e.W and 0 <= m[1] < e.H]
