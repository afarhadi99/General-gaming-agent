"""Worlds made of square tiles that we dig, push and collect our way through."""
import heapq
import cv2, numpy as np
import skills

class Dig(skills.Skill):
    """Find the tile size, sort the tiles by look, find ourselves by the trail we leave, then take the cheapest way to the rare
    tiles. What can be entered and what cannot is learned by trying."""
    name = "dig"
    VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
    def __init__(self, a): super().__init__(a); self.grid = None; self.kinds = []; self.me = None; self.dir = None; self.old = None; self.solid = {}; self.open = {}; self.gone = {}; self.sent = []; self.age = 0; self.tired = {}
    def marks(self):
        if not self.grid or not self.me: return []
        X, Y, s, _, _ = self.grid; at = lambda c: ((X + (c[0] + .5) * s) * self.eye.kf, (Y + (c[1] + .5) * s) * self.eye.kf); return [(*at(self.me), (0, 0, 255))] + [(*at(c), (255, 0, 0)) for c in getattr(self, "way", [])]
    def find(self):
        """The tile size is the step at which the picture's edges repeat, both across and down."""
        g = cv2.cvtColor(self.eye.full, cv2.COLOR_BGR2GRAY).astype(np.float32); H, W = g.shape; best = None; found = []; self.eye.kf = self.eye.W / W
        gx, gy = np.abs(np.diff(g, axis=1)).mean(0), np.abs(np.diff(g, axis=0)).mean(1); gx, gy = gx - cv2.blur(gx.reshape(1, -1), (61, 1)).ravel(), gy - cv2.blur(gy.reshape(1, -1), (61, 1)).ravel()
        def fold(v, s): n = len(v) // s * s; return v[:n].reshape(-1, s).mean(0)
        for s in range(max(12, W // 80), W // 12):
            q = sum(fold(v, s).max() / (v.std() + 1e-6) * np.sqrt(len(v) // s) / np.sqrt(np.log(s)) for v in (gx, gy)); found.append((q, s))
        def pictures(X, Y, s, share):
            self.grid = X, Y, s, (W - X) // s, (H - Y) // s; T = self.tiles()[::2]; todo = np.ones(len(T), bool); n = 0
            while todo.mean() > share and n < 40: n += 1; k = T[np.flatnonzero(todo)[todo.sum() // 2]]; todo &= np.abs(T - k).mean(1) >= 17
            return n + float(todo.mean())
        for q, s in sorted(found, reverse=True)[:7]:                          # the right size explains the board with the fewest different pictures
            X, Y = ((int(fold(v, s).argmax()) + 1) % s for v in (gx, gy)); n = pictures(X, Y, s, .15)
            if best is None or n < best[0]: best = (n, X, Y, s)
        _, X, Y, s = best                                                      # and so does the right position
        X = min({X} | {(int(q) + 1) % s for q in fold(gx, s).argsort()[-5:]}, key=lambda q: pictures(q, Y, s, .08)); Y = min({Y} | {(int(q) + 1) % s for q in fold(gy, s).argsort()[-6:]}, key=lambda q: pictures(X, q, s, .08))
        self.grid = X, Y, s, (W - X) // s, (H - Y) // s
    def tiles(self):
        X, Y, s, n, m = self.grid; f = cv2.resize(self.eye.full[Y:Y + m * s, X:X + n * s], (n * 6, m * 6), interpolation=cv2.INTER_AREA).astype(np.float32); return f.reshape(m, 6, n, 6, 3).transpose(0, 2, 1, 3, 4).reshape(m * n, -1)
    def read(self):
        T = self.tiles(); out = np.full(len(T), -1)
        for i, k in enumerate(self.kinds):
            left = np.flatnonzero(out < 0)
            if len(left): out[left[np.abs(T[left] - k).mean(1) < 17]] = i
        while (out < 0).any() and len(self.kinds) < 60:
            left = np.flatnonzero(out < 0); k = T[left[0]].copy(); self.kinds.append(k); out[left[np.abs(T[left] - k).mean(1) < 17]] = len(self.kinds) - 1
        return out.reshape(self.grid[4], self.grid[3])
    def locate(self, now):
        """We are where the board changed the way we pushed: an ordinary tile became unusual next to one that became empty."""
        if self.old is None: return
        ch = np.argwhere(now != self.old); share = np.bincount(now[now >= 0].ravel(), minlength=len(self.kinds)); c = [(int(x), int(y)) for y, x in ch]
        if self.me:
            near = [q for q in c if abs(q[0] - self.me[0]) + abs(q[1] - self.me[1]) <= 4 and share[now[q[1], q[0]]] <= 3]
            v = self.VEC.get(self.dir, (0, 0))
            if near: new = max(near, key=lambda q: ((q[0] - self.me[0]) * v[0] + (q[1] - self.me[1]) * v[1], -abs(q[0] - self.me[0]) - abs(q[1] - self.me[1]))); self.me = new; self.lost = 0; return
            self.lost = getattr(self, "lost", 0) + 1
            if self.lost > 12: self.me = None
            return
        self.votes = getattr(self, "votes", {}); v = self.VEC.get(self.dir)
        for q in c if v else ():                                                # something rare moved the way we pushed: it carries its score along
            for far in (1, 2, 3):
                b = (q[0] - v[0] * far, q[1] - v[1] * far)
                if b in c and share[now[q[1], q[0]]] <= 2 and share[now[b[1], b[0]]] > 2: self.votes[q] = max(self.votes.get(q, 0), self.votes.get(b, 0) + 1); break
        if self.votes:
            q = max(self.votes, key=self.votes.get)
            if self.votes[q] >= 2: self.me = q; self.votes = {}; self.lost = 0
    def step(self):
        p = self.prog(); b = self.b; self.age += 1
        if self.grid is None or (self.me is None and self.age % 40 == 0): self.find(); self.kinds = []; self.old = None
        now = self.read(); was = self.me; self.locate(now); before, self.old = self.old, now; m, n = now.shape; count = np.bincount(now[now >= 0].ravel(), minlength=len(self.kinds))
        if self.me is None:
            if self.age % 3 == 1: self.dir = self.rng.choice(list(b.dirs) or [None])
            self.why = "finding out which tile is me"; return p.hold(b.dirs.get(self.dir), 100).hold((), 100)
        for at in [q for q in self.gone if self.gone[q] < self.eye.t]: del self.gone[at]
        if was and before is not None and self.dir and len(self.sent) > 1 and self.sent[-1] == self.sent[-2]:      # did the last push get us anywhere?
            v = self.VEC[self.dir]; q = (was[0] + v[0], was[1] + v[1])
            if 0 <= q[0] < n and 0 <= q[1] < m:
                k = int(before[q[1], q[0]])
                if self.me == was: self.solid[k] = self.solid.get(k, 0) + 1; self.gone[q] = self.eye.t + 4
                else: self.open[k] = self.open.get(k, 0) + 1
        flat = [float(k.reshape(36, 3).std(0).max()) for k in self.kinds]; soil = int(count.argmax()); shut = {k for k, c in self.solid.items() if c > 1.5 * self.open.get(k, 0)}
        rare = {k for k in range(len(self.kinds)) if 3 <= count[k] <= .05 * m * n and k not in shut and flat[k] > 12 and not self.open.get(k, 0) > 8}
        easy = {soil} | {k for k in range(len(self.kinds)) if flat[k] < 6 and count[k] > 2} | {k for k, c in self.open.items() if c > 1.5 * self.solid.get(k, 0)}
        heavy = {k for k in range(len(self.kinds)) if count[k] > .03 * m * n and k not in easy} | shut
        goal = min(rare, key=lambda k: (-(self.open.get(k, 0) > 0), count[k]), default=None); v = self.VEC.get(self.dir, (0, 0)); start = self.me
        ahead = (start[0] + v[0], start[1] + v[1])
        if self.sent and self.sent[-1] == self.dir and self.dir and 0 <= ahead[0] < n and 0 <= ahead[1] < m and int(now[ahead[1], ahead[0]]) in easy: start = ahead       # the push already on its way
        best, back, heap, win = {start: 0.0}, {}, [(0.0, start)], None
        while heap:
            c, q = heapq.heappop(heap)
            if c > best[q]: continue
            if q != start and int(now[q[1], q[0]]) in rare and q not in self.gone: win = q; break
            for d, w in self.VEC.items():
                a = (q[0] + w[0], q[1] + w[1])
                if not (0 <= a[0] < n and 0 <= a[1] < m) or a in self.gone: continue
                k = int(now[a[1], a[0]])
                if k not in easy and k not in rare: continue
                over = int(now[a[1] - 1, a[0]]) in heavy if a[1] else False; z = c + 1 + (3 if over else 0) + (12 if over and d == "down" else 0)      # what hangs above a hole comes down
                if z < best.get(a, 1e9): best[a] = z; back[a] = q; heapq.heappush(heap, (z, a))
        self.way = []
        if win is None:
            self.why = "no way to anything rare: digging on"; ways = [d for d, w in self.VEC.items() if 0 <= self.me[0] + w[0] < n and 0 <= self.me[1] + w[1] < m and int(now[self.me[1] + w[1], self.me[0] + w[0]]) in easy and (self.me[0] + w[0], self.me[1] + w[1]) not in self.gone]
            if self.dir not in ways or self.rng.random() < .1: self.dir = self.rng.choice(ways or list(self.VEC))
            self.sent = (self.sent + [self.dir])[-4:]; return p.hold(b.dirs.get(self.dir), 200)
        q = win
        while q != start: self.way.append(q); q = back[q]
        self.way.reverse(); a = self.way[0]; self.dir = next(d for d, w in self.VEC.items() if (a[0] - start[0], a[1] - start[1]) == w); self.sent = (self.sent + [self.dir])[-4:]
        self.why = f"{len(self.way)} steps to something rare, going {self.dir}"; two = len(self.way) > 1 and (self.way[1][0] - a[0], self.way[1][1] - a[1]) == self.VEC[self.dir]
        return p.hold(b.dirs.get(self.dir), 200) if two else p.hold(b.dirs.get(self.dir), 100).hold((), 100)
