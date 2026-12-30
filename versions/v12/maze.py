"""Mazes with walls you can see: read the walls as a map, plan the cheapest way to the nearest thing worth taking,
keep clear of whatever else moves, and send the turns ahead of time because a reply lands 200 ms late."""
import heapq
import cv2, numpy as np
from skills import Explore

class Maze(Explore):
    name = "maze"
    def __init__(self, a): super().__init__(a); self.speed, self.last, self.plan_dirs, self.fail, self.view, self.goal = None, None, [], 0, None, None; self.hot, self.decoys, self.body = None, {}, None
    def marks(self):
        out = [(*self.me.pos, (0, 0, 255))] if self.me.pos else []
        if self.view: out += [(x, y, (255, 128, 0)) for x, y in self.view[0][::4]] + [(x, y, (0, 255, 0)) for x, y in self.view[1]]
        return out

    def locate(self):
        """Once we are sure which thing is ours, follow it by colour. That works when it stands still, passes over a dot, or
        comes back to life somewhere else. Look-alikes that were already there (icons for lives left) are remembered and ignored."""
        e, me = self.eye, self.me; hit = me.update(self.VEC.get(self.dir, (0, 0))); k = e.k
        if hit is not None and me.votes.get(me.key(hit), 0) > 1.8:
            if self.hot is None: self.decoys = {}
            self.hot = np.array(hit.color); self.body = me.size
        if self.hot is None: return
        m = (np.abs(e.img.astype(np.int16) - self.hot).max(2) < 60).astype(np.uint8); n, _, st, ce = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((3, 3), np.uint8))); s = self.body / k; c = []
        for i in range(1, n):
            w, h = st[i][2], st[i][3]
            if st[i][4] > .15 * s * s and max(w, h) < 2.2 * s and max(w, h) > .5 * s: c.append((ce[i][0] * k, ce[i][1] * k, max(w, h) / s))
        near = [q for q in c if me.pos and abs(q[0] - me.pos[0]) + abs(q[1] - me.pos[1]) < 3.5 * self.body]
        if near:
            q = min(near, key=lambda q: abs(q[0] - me.pos[0]) + abs(q[1] - me.pos[1])); me.pos = q[:2]; me.sure = 0
            for z in c:
                if abs(z[0] - q[0]) + abs(z[1] - q[1]) > 2 * self.body: o = (round(z[0] / 12), round(z[1] / 12)); self.decoys[o] = self.decoys.get(o, 0) + 1
        else:
            old = lambda z: sum(self.decoys.get((round(z[0] / 12) + i, round(z[1] / 12) + j), 0) for i in (-1, 0, 1) for j in (-1, 0, 1)) > 4
            new = [z for z in c if not old(z) and .7 < z[2] < 1.6]
            if len(new) == 1: me.pos = new[0][:2]; me.size = self.body; me.sure = 0; self.last = None
            else: me.pos = None
        if me.pos is None: self.trail = []; return
        self.trail = (getattr(self, "trail", []) + [me.pos])[-30:]
        if len(self.trail) == 30 and max(abs(p[0] - me.pos[0]) + abs(p[1] - me.pos[1]) for p in self.trail) < .3 * self.body: me.votes[me.key(type("C", (), {"color": tuple(self.hot)}))] = -3; me.pos = self.hot = None; self.trail = []      # it never moves, so it is not us

    def read(self):
        """Split what differs from the floor around us into walls (big), loot (small and still) and others (moving)."""
        e, k = self.eye, self.eye.k; s = self.me.size / k; x, y = self.me.pos[0] / k, self.me.pos[1] / k; R = int(5 * s); H, W = e.gray.shape
        near = e.img[max(0, int(y) - R):int(y) + R, max(0, int(x) - R):int(x) + R].reshape(-1, 3); q = (near >> 4).astype(int); code = q[:, 0] << 8 | q[:, 1] << 4 | q[:, 2]; v, c = np.unique(code, return_counts=True); f = int(v[c.argmax()]); floor = np.array([(f >> 8 & 15) * 16 + 8, (f >> 4 & 15) * 16 + 8, (f & 15) * 16 + 8])
        if c.max() < .3 * len(code): return None
        fg = (np.abs(e.img.astype(np.int16) - floor).max(2) > 38).astype(np.uint8); n, lab, st, ce = cv2.connectedComponentsWithStats(fg, connectivity=8); walls = np.zeros_like(fg); loot = []; others = []
        big = (st[:, 2] > 1.7 * s) | (st[:, 3] > 1.7 * s); big[0] = False; walls = big[lab].astype(np.uint8)
        was = getattr(self, "seen_moving", []); self.seen_moving = [(b.x / k, b.y / k, b.color) for b in self.me.old if b.color is not None]; self.heading = {}
        for a, b, c0 in self.seen_moving:                                      # which way each of them is going
            o = [(abs(a - p) + abs(b - q), a - p, b - q) for p, q, c1 in was if self.me.key(type("C", (), {"color": c0})) == self.me.key(type("C", (), {"color": c1}))]
            if o and min(o)[0] < 4 * s: self.heading[round(a), round(b)] = min(o)[1:]
        moving = [(b.x / k, b.y / k) for b in self.me.old if abs(b.x / k - x) + abs(b.y / k - y) > 1.1 * s and .35 * s < max(b.w, b.h) / k < 2.4 * s]
        for i in range(1, n):
            if big[i] or st[i][4] < 2: continue
            cx, cy = ce[i]
            if abs(cx - x) + abs(cy - y) < .8 * s: continue
            if any(abs(cx - a) + abs(cy - b) < s for a, b in moving): continue
            if max(st[i][2], st[i][3]) < .9 * s: loot.append((cx, cy))
            else: others.append((cx, cy))
        return walls, loot, moving + others, s, x, y

    def step(self):
        e, t = self.eye, self.eye.t; self.locate()
        if self.me.pos is None or self.me.size is None or self.hot is None: return self.fallback("lost")
        got = self.read()
        if got is None: return self.fallback("no floor")
        walls, loot, others, s, x, y = got
        if self.last and self.dir:
            d = (abs(x - self.last[0]) + abs(y - self.last[1])) / e.dt
            if .8 * s < d < 25 * s: self.speeds = (getattr(self, "speeds", []) + [d])[-12:]; self.speed = sorted(self.speeds)[len(self.speeds) * 3 // 4]
            self.fail = self.fail + 1 if d < .3 * s else 0
        self.last = (x, y); v = self.speed or 5 * s; g = max(2, int(s / 4)); r = max(1, int(self.p["maze_body"] * s)); fat = cv2.dilate(walls, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        free = cv2.resize(fat, (fat.shape[1] // g, fat.shape[0] // g), interpolation=cv2.INTER_AREA) == 0; gh, gw = free.shape; cost = np.ones((gh, gw), np.float32)
        foes = []
        for a, b in others:
            h = self.heading.get((round(a), round(b))); q = self.snap(free, int(a / g), int(b / g), int(.8 * s / g))
            if h is not None and q: foes.append((q, h))
            i0, j0, q = int(b / g), int(a / g), int(self.p["danger_cells"] * s / g); ys, xs = np.ogrid[max(0, i0 - q):min(gh, i0 + q + 1), max(0, j0 - q):min(gw, j0 + q + 1)]; dd = np.abs(ys - i0) + np.abs(xs - j0); cost[max(0, i0 - q):i0 + q + 1, max(0, j0 - q):j0 + q + 1] += np.maximum(0, self.p["danger_cost"] * (1 - dd / q))
        here = self.snap(free, int(x / g), int(y / g), int(1.2 * s / g))
        if here is None or not loot: return self.fallback("in a wall" if here is None else "nothing to take")
        here = self.coast(free, here, v * .2 / g)                                 # where we will be when this reply takes effect
        if foes and self.p["race_cost"]:                                         # a place is only safe if we get there before any of them can
            far = int(self.p["race_cells"] * s / g); theirs = self.spread(free, [(q, h) for q, h in foes], far); ours = self.spread(free, [(here, None)], far + int(4 * s / g)); late = {q: n for q, n in theirs.items() if n < ours.get(q, 0) + self.p["race_margin"] * s / g}
            for (a, b), n in late.items(): cost[b, a] += self.p["race_cost"] * (1 - n / far)
        goals = {}
        for a, b in loot:
            q = self.snap(free, int(a / g), int(b / g), int(.8 * s / g))
            if q: goals[q] = 0 if self.goal and abs(a - self.goal[0]) + abs(b - self.goal[1]) < .8 * s else self.p["keep_goal"] * s / g      # changing our mind costs something
        path = self.cheapest(free, cost, here, goals)
        if not path or self.fail >= 4: why = "no way" if not path else "not getting anywhere"; self.fail = 0 if self.fail > 7 else self.fail; return self.fallback(why)
        self.goal = (path[-1][0] * g + g / 2, path[-1][1] * g + g / 2); self.view = ([(c * g * e.k, d * g * e.k) for c, d in path], [(a * e.k, b * e.k) for a, b in loot[:60]])
        p = self.prog(); segs = []; left = v * .4 / g
        for (a, b), (c, d) in zip(path, path[1:]):
            w = "right" if c > a else "left" if c < a else "down" if d > b else "up"
            if segs and segs[-1][0] == w: segs[-1][1] += 1
            else: segs.append([w, 1])
            left -= 1
            if left <= 0: break
        if not segs: return self.fallback("already there")
        self.dir = segs[0][0]; self.why = f"{len(loot)} things to collect, {len(others)} to avoid, going {self.dir}"; T = 0
        for i, (w, n) in enumerate(segs[:4]):
            ms = max(50, 1000 * n * g / v); ms = ms - 50 if i == 0 and len(segs) > 1 else ms; p.hold(self.b.dirs.get(w), max(50, ms)); T += ms
            if T < 200: self.dir = w
        return p.hold(self.b.dirs.get(segs[min(len(segs), 4) - 1][0]), 200)

    def fallback(self, why): self.view = None; p = super().step(); self.why = f"feeling the way ({why}), going {self.dir}"; return p
    def snap(self, free, i, j, r):
        gh, gw = free.shape
        for q in range(0, max(1, r) + 1):
            for dj in range(-q, q + 1):
                for di in (-q, q) if abs(dj) != q else range(-q, q + 1):
                    if 0 <= i + di < gw and 0 <= j + dj < gh and free[j + dj, i + di]: return i + di, j + dj
        return None
    def coast(self, free, at, n):
        v = self.VEC.get(self.dir); i, j = at
        for _ in range(int(round(n))):
            if not v or not (0 <= i + v[0] < free.shape[1] and 0 <= j + v[1] < free.shape[0] and free[j + v[1], i + v[0]]): break
            i += v[0]; j += v[1]
        return i, j
    def spread(self, free, starts, far):
        """Steps needed to reach each place, along open ways, from the nearest start. A mover is assumed not to turn straight back."""
        from collections import deque
        gh, gw = free.shape; n = {}; q = deque()
        for at, h in starts:
            n[at] = 0; back = None if h is None or max(map(abs, h)) < .5 else ((-1 if h[0] > 0 else 1, 0) if abs(h[0]) >= abs(h[1]) else (0, -1 if h[1] > 0 else 1)); q.append((at, back))
        while q:
            (x, y), back = q.popleft(); d = n[x, y] + 1
            if d > far: continue
            for v in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p = (x + v[0], y + v[1])
                if v != back and p not in n and 0 <= p[0] < gw and 0 <= p[1] < gh and free[p[1], p[0]]: n[p] = d; q.append((p, (-v[0], -v[1])))
        return n
    def cheapest(self, free, cost, start, goals):
        gh, gw = free.shape; best = {start: 0.0}; back = {}; heap = [(0.0, start)]; n = 0; win = None
        while heap and n < 9000:
            c, q = heapq.heappop(heap)
            if win and c >= win[0]: break
            if c > best[q]: continue
            n += 1
            if q in goals and q != start and (win is None or c + goals[q] < win[0]): win = (c + goals[q], q)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = q[0] + dx, q[1] + dy
                if 0 <= a < gw and 0 <= b < gh and free[b, a]:
                    turn = .6 if q in back and (q[0] - back[q][0], q[1] - back[q][1]) != (dx, dy) else 0; d = c + float(cost[b, a]) + turn
                    if d < best.get((a, b), 1e9): best[a, b] = d; back[a, b] = q; heapq.heappush(heap, (d, (a, b)))
        if win is None: return None
        q = win[1]; out = [q]
        while q in back: q = back[q]; out.append(q)
        return out[::-1]
