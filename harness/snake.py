"""A growing line we steer over a board of cells.

The size of the cells and the time a step takes are measured from the picture, so a turn can be pressed in just the right moment. The way to
the food is searched with the knowledge that our own tail moves on, and it is only taken when we can still reach our tail afterwards: a line
that can follow its own tail is never shut in. When no food is safe to take, it wanders the long way round behind the tail."""
import re
import cv2, numpy as np
import puzzles
from skills import Skill

VEC = {"left": (0, -1), "right": (0, 1), "up": (-1, 0), "down": (1, 0)}; BACK = {"left": "right", "right": "left", "up": "down", "down": "up"}; NAMES = list(VEC)

class Clock:
    """When does the next step come? Fits step times to how far we had got in each picture."""
    def __init__(self, tau=None): self.log = []; self.tau = None; self.t0 = 0.0; self.old = tau      # old: the time a step took in the last game
    def add(self, t, n):
        self.log = self.log[-60:] + [(t, n)]
        if len(self.log) < (2 if self.old else 4) or self.log[-1][1] - self.log[0][1] < (1 if self.old else 3): return
        for tries in (0, 1):
            T, N = np.array(self.log).T; span = T[-1] - T[0]; k = N[-1] - N[0]; tau = (np.linspace(.97, 1.03, 21) * self.old if self.old else np.linspace(span / (k + 1.2), span / max(.5, k - 1.2), 160))[:, None]
            hi, lo = (T - N * tau).min(1), (T - (N + 1) * tau).max(1); good = hi - lo; i = int(good.argmax()); ok = np.flatnonzero(good > good[i] - .004)
            if self.old and (good[i] < -.03 or len(self.log) > 9): self.old = None; return self.add(*self.log.pop()) if len(self.log) > 4 else None
            if good[i] > -.025 or len(self.log) < 9: break
            self.log = self.log[-7:]                                           # the speed changed
        i = int(ok[len(ok) // 2]); self.tau, self.t0 = float(tau[i, 0]), float((hi[i] + lo[i]) / 2)
    def steps(self, t): return int(np.floor((t - self.t0) / self.tau))
    def at(self, n): return self.t0 + n * self.tau

class Snake(Skill):
    name = "snake"
    def __init__(self, a):
        super().__init__(a); self.plain = puzzles.Snake(a); self.grid = None; self.prev = None; self.floor = None; self.samples = []; self.boards = []; self.looks = 0; self.pick = None; self.wrap = bool(re.search(r"\bwraps?\b|other side|opposite side|through (?:the )?(?:walls?|edges?)", self.b.text.lower()))
        self.grown = 6; self.taus = []; self.tau = None; self.bad = []; self.fails = 0; self.tries = 0; self.blind = 0; self.began = None; self.reset(); self.lost_long = False
    def reset(self):
        self.body = None; self.dir = None; self.clock = Clock(self.tau); self.count = 0; self.queue = []; self.sent = []; self.still = 0; self.foods = []; self.was = None; self.eaten = {}; self.debt = 0; self.full = 0; self.stuck = None; self.eat_len = None; self.cluster_age = {}; self.left = []; self.hard = None
    def marks(self):
        if not self.grid or not self.body: return []
        X, Y, s, R, C = self.grid; at = lambda q: (X + (q[1] + .5) * s, Y + (q[0] + .5) * s); return [(*at(self.body[0]), (0, 0, 255))] + [(*at(q), (0, 200, 0)) for f in self.foods for q in list(f)[:1]] + [(*at(q), (255, 0, 0)) for q in getattr(self, "route", [])]

    # ---- the board
    def solid(self, img):
        """Everything that is not plain floor."""
        m = None
        for c in self.floor: q = cv2.inRange(img, np.clip(c - 24., 0, 255), np.clip(c + 24., 0, 255)); m = q if m is None else m | q
        return m == 0
    def find_board(self):
        """From the first pictures in which something moves: the floor around it, the board, and a cell size that fits the board and every move."""
        e = self.eye; full, old = e.full, self.prev; H, W = full.shape[:2]
        if old is None or old.shape != full.shape: return False
        z2 = 2 if W > 1000 else 1; full, old = full[::z2, ::z2], old[::z2, ::z2]; full, old = np.ascontiguousarray(full), np.ascontiguousarray(old); H, W = full.shape[:2]      # half the pixels are plenty on a big screen
        ch = (cv2.absdiff(full, old).max(2) > 40).astype(np.uint8); ch = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, _, st, ce = cv2.connectedComponentsWithStats(ch); st = [(s, c) for s, c in zip(st[1:], ce[1:]) if s[4] >= 9 and max(s[2], s[3]) < .3 * W and min(s[2], s[3]) >= 4]
        if not st or len(st) > 30: return False
        s, c = max(st, key=lambda q: q[0][4]); r = int(max(.08 * W, 3 * max(s[2], s[3]))); x, y = int(c[0]), int(c[1]); q = full[max(0, y - r):y + r:2, max(0, x - r):x + r:2].reshape(-1, 3); code = (q >> 4).astype(int) @ np.array([256, 16, 1]); v, k = np.unique(code, return_counts=True); o = np.argsort(-k); floor = [np.median(q[code == v[o[0]]], 0)]
        for j in o[1:4]:                                                       # floors are often a chessboard of two shades
            c2 = np.median(q[code == v[j]], 0); side = full[max(0, y - r):y + r:2, max(0, x - r):x + r:2]; n, _, z, _ = cv2.connectedComponentsWithStats((np.abs(side - c2).max(2) < 12).astype(np.uint8), connectivity=4); z = z[1:, 4]
            if k[j] > .4 * k[o[0]] and np.abs(c2 - floor[0]).max() < 70 and (z > .1 * z.max()).sum() >= 5: floor.append(c2)
        self.floor = floor; now, was = self.solid(full), self.solid(old); box = None
        for join in (0, 5):                                                    # lines between the cells may cut the floor into pieces: close them if they do
            open_ = (~now).astype(np.uint8); open_ = cv2.morphologyEx(open_, cv2.MORPH_CLOSE, np.ones((join, join), np.uint8)) if join else open_
            n, lab, sb, _ = cv2.connectedComponentsWithStats(open_); near = lab[max(0, y - r // 2):y + r // 2, max(0, x - r // 2):x + r // 2]; near = near[near > 0]
            if not len(near): continue
            box = tuple(int(z) for z in sb[np.bincount(near).argmax()][:4])
            if box[2] > .2 * W and box[3] > .2 * H: break
        if box is None: return False
        for kind, m in ((0, now & ~was), (1, was & ~now)):
            n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
            for s in st[1:]:
                if s[4] >= 9 and min(s[2], s[3]) >= 3 and max(s[2], s[3]) < .3 * W: self.samples.append((min(s[2], s[3]), max(s[2], s[3]), box, kind, *map(int, s[:4])))
        X, Y, BW, BH = box; k = min(1.0, 400 / BW); self.boards = [b for b in self.boards if b[0] == box][-3:] + [(box, cv2.resize(now[Y:Y + BH, X:X + BW].astype(np.float32), (max(8, int(BW * k)), max(8, int(BH * k))), interpolation=cv2.INTER_AREA))]
        if len(self.samples) < 6: return False
        self.samples = self.samples[-24:]; boxes = [q[2] for q in self.samples]; X, Y, BW, BH = max(set(boxes), key=boxes.count); found = [q for q in self.samples if q[2] == (X, Y, BW, BH)]
        if len(found) < 5 + 3 * self.fails: return False                      # something else may be moving too, such as a counter beside the board
        lo, hi = np.percentile([q[0] for q in found], [50, 90]); sizes = []
        for n in range(7, 121):
            size = BW / n; m = BH / size
            if lo / size < .45 or hi / size > 2 or size < 4 or abs(m - round(m)) * size > 3.5 or round(m) < 5: continue
            runs = [q[1] / size for q in found if q[1] > 1.6 * q[0]]; miss = np.mean([min(abs(z - round(z)), .5) for z in runs]) if runs else .25
            sizes.append((.5 * self.beat(found, size) + .3 * miss + .1 * max(0, abs(m - round(m)) * size - 1) + .3 * max(0, np.log(lo * .95 / size), np.log(size / hi / 1.05)), size, round(m), n))
        part = [b[1] for b in self.boards if b[0] == (X, Y, BW, BH)]; best = min(((fit + self.muddle(part, m, n), size, m, n) for fit, size, m, n in sorted(sizes)[:30]), default=None)
        self.looks += 1
        last, self.pick = self.pick, best and best[2:]
        if best is None or (best[0] > .1 or last != self.pick) and self.looks < 30: return False      # it must fit well, twice in a row
        self.looks = 0
        self.grid = (X * z2, Y * z2, best[1] * z2, best[2], best[3]); return True
    def beat(self, found, size):
        """A line moves by whole cells, so its two ends always stop at the same place within a cell. 0: they do, 1: they stop anywhere."""
        out = []
        for kind in (0, 1):
            for axis in (0, 1):
                q = [f for f in found if f[3] == kind and f[6 + axis] > 1.3 * f[7 - axis]]
                if len(q) < 3: continue
                for ends in ([f[4 + axis] for f in q], [f[4 + axis] + f[6 + axis] for f in q]):
                    if max(ends) - min(ends) > 2 * size: out.append(1 - abs(np.exp(2j * np.pi * np.array(ends) / size).mean()))
        return float(np.mean(out)) if out else .3
    def muddle(self, boards, R, C):
        """How badly things fit into the cells, also compared with cells moved by half their size: things that lie in cells make a big difference."""
        def odd(b, y, x):
            f = cv2.resize(b[y:len(b) - y, x:b.shape[1] - x], (C - (x > 0), R - (y > 0)), interpolation=cv2.INTER_AREA); f = f[f > .06]; return float(1 - np.abs(2 * f - 1).mean()) if len(f) > 1 else 1.0
        return float(np.mean([2 * odd(b, 0, 0) - odd(b, int(round(len(b) / R / 2)), int(round(b.shape[1] / C / 2))) for b in boards]))
    def read(self):
        """Which cells have something in their middle."""
        X, Y, s, R, C = self.grid; f = cv2.resize(self.solid(self.eye.full[Y:Y + int(round(R * s)), X:X + int(round(C * s))]).astype(np.float32), (C * 4, R * 4), interpolation=cv2.INTER_AREA); return f.reshape(R, 4, C, 4)[:, 1:3, :, 1:3].mean((1, 3)) > .55
    def go(self, q, d):
        r, c = q[0] + VEC[d][0], q[1] + VEC[d][1]; R, C = self.grid[3:]
        if self.wrap: return r % R, c % C
        return (r, c) if 0 <= r < R and 0 <= c < C else None

    # ---- where are we?
    def catch(self, F):
        """Find our line: cells that filled up since the last picture, at the end of a line."""
        if self.was is None: return False
        new, gone = F & ~self.was, self.was & ~F
        if not 1 <= new.sum() <= 12: return False
        best = None; cells = {tuple(q) for q in np.argwhere(new)}
        for q in cells:                                                        # from the first new cell to the last
            for d in NAMES:
                b = self.go(q, BACK[d])
                if b is None or b in cells or not F[b]: continue
                path = [q]
                while True:
                    n = [(g, self.go(path[-1], g)) for g in [d] + [z for z in NAMES if z not in (d, BACK[d])]]; n = [(g, z) for g, z in n if z in cells and z not in path]
                    if not n: break
                    d2, z = n[0]; path.append(z); d = d2
                line = path[::-1]; at = b; back = BACK[d]                       # and back along the line to its tail
                while at is not None and at not in line and F[at] and len(line) < F.size:
                    if len(line) > 1.2 * F.sum() or len(line) > 400: break
                    line.append(at); prev = line[-2]; n = [z for z in (self.go(at, g) for g in NAMES) if z is not None and z not in line and F[z]]; run = (2 * at[0] - prev[0], 2 * at[1] - prev[1]); at = run if run in n else n[0] if n else None
                if best is None or len(line) > len(best[0]): best = (line, d, len(path))
        if best is None or len(best[0]) > .4 * F.size: return False
        near = [z for q in np.argwhere(gone) for z in [abs(q - np.array(best[0][-1])).sum()]]
        if best[2] > 6 or len(best[0]) > 3 and near and min(near) > 6: return False
        self.body, self.dir = best[0], best[1]; 
        if self.clock.tau: self.count = self.clock.steps(self.eye.t)
        else: self.count = 0; self.clock = Clock(self.tau); self.clock.add(self.eye.t, 0)
        return True
    def follow(self, F, was, keys):
        """Move our head on along the way we steered. Returns how many steps we saw, or None if we are not where we should be."""
        most = 9 if self.clock.tau is None else int(np.ceil(self.eye.dt / self.clock.tau)) + 2; own = set(self.body[:-most]) if len(self.body) > most else {self.body[0]}; best = None;  ways = self.left + [k for k in keys if k]
        guess = None if self.clock.tau is None else self.clock.steps(self.eye.t) - self.count
        edge = 0 if guess is None else abs((self.eye.t - self.clock.t0) / self.clock.tau % 1 - .5) * self.clock.tau; trust = 1.3 if guess is not None and .5 * self.clock.tau - edge > .012 and len(self.clock.log) > 7 else .3      # the clock can only be wrong right around a step
        def walk(at, d, left, path, k):
            nonlocal best
            blind = bool(path) and was[path[-1]]; score = len(path) - (.0 if guess is None else 1.5 * max(0, abs(len(path) - guess) - (not blind)) + trust * abs(len(path) - guess)) - (.6 if blind and guess is None else 0) - .1 * len(left)      # blind: something lay there before, so seeing something proves nothing
            if best is None or score > best[0]: best = (score, list(path), d, left)
            if k >= most: return
            for turn in ([left[0]] if left else []) + [None]:
                g = turn or d
                if g == BACK[d]: continue
                n = self.go(at, g)
                if n is None or not F[n] or n in own or n in path or self.hard is not None and self.hard[n] >= 3: continue
                walk(n, g, left[1:] if turn else left, path + [n], k + 1)
        timed = self.on_time(F, was, keys, own) if guess is not None and len(self.clock.log) > 3 else None
        if timed: best = timed
        else: walk(self.body[0], self.dir, ways, [], 0)
        _, path, d, left = best; late = [g for i, g in enumerate(keys) if g and .2 - .05 * i < 1.15 * (self.clock.tau or .1)]; self.left = [g for g in left[-2:] if g in late and g not in (d, BACK[d])]       # pressed just now, and not followed yet
        self.sure = not any(was[q] for q in path)
        if path:
            cut = next((i for i, q in enumerate(self.body) if q in path), None)      # our tail has left the cells we enter
            self.dir = d; self.body = path[::-1] + (self.body[:cut] if cut else self.body)
        return len(path)

    def mend(self, F):
        """Near food we may have believed the wrong corner. If a part of our line turns out to be empty, find the way round that is filled."""
        b = self.body; i = next((i for i in range(1, min(24, len(b) - 3)) if not F[b[i]]), None)
        if i is None: return
        j = next((j for j in range(i + 1, min(i + 6, len(b) - 1)) if F[b[j]]), None)
        if j is None: return
        own = set(b); a = max(0, i - 2); z = min(len(b) - 1, j + 1)
        for lo, hi in ((i - 1, j), (a, j), (i - 1, z), (a, z)):
            free = own - set(b[lo + 1:hi]); ways = [[b[lo]]]
            for _ in range(hi - lo - 1): ways = [w + [n] for w in ways for n in (self.go(w[-1], g) for g in NAMES) if n is not None and F[n] and n not in free and n not in w][:200]
            good = next((w for w in ways if any(self.go(w[-1], g) == b[hi] for g in NAMES)), None)
            if good: self.body = b[:lo] + good + b[hi:]; return

    def on_time(self, F, was, keys, own):
        """The way we must have gone if the clock is right, or a few hundredths of a second off: the one that explains the new cells best."""
        t1 = self.eye.t; tau = self.clock.tau; found = None; seen = set()
        spots = [f[0] for f in self.foods] + [q for q, v in self.eaten.items() if t1 - v[0] < 1.6]; proof = lambda q: not was[q] and all(max(abs(q[0] - z[0]), abs(q[1] - z[1])) > 3 for z in spots)      # near food new cells prove nothing: sparks
        for off in (0, .01, -.01, .02, -.02, .03, -.03, .04, -.04):
            if abs(off) > .55 * tau: continue
            press = [(t1 - .21, g) for g in self.left] + [(t1 - .2 + .05 * i, g) for i, g in enumerate(keys) if g]; at, d, path, n, ok = self.body[0], self.dir, [], self.count + 1, True
            while self.clock.at(n) + off <= t1 + 1e-6 and len(path) < 40:
                if press and press[0][0] < self.clock.at(n) + off:
                    g = press.pop(0)[1]; d = g if g != BACK[d] else d
                at = self.go(at, d); n += 1
                if at is None or not F[at] or at in own or at in path or self.hard is not None and self.hard[at] >= 3: ok = False; break
                path.append(at)
            if not ok or tuple(path) in seen: continue
            seen.add(tuple(path)); more = self.go(at, press[0][1] if press and press[0][1] != BACK[d] else d); more = more is not None and F[more] and proof(more)
            score = sum(1 for q in path if proof(q)) - 25 * abs(off) - .8 * more
            if found is None or score > found[0]: found = (score, path, d, [g for _, g in press])
        return found

    def things(self, F):
        """What lies on the board apart from us: small separate things are food, the rest is wall."""
        R, C = F.shape; own = np.zeros_like(F)
        for q in self.body: own[q] = True
        rest = F & ~own; foods = []; t = self.eye.t; ages = {}; X, Y, s = self.grid[:3]; n, lab, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
        if n > 1 and (st[1:, 2:4].max(1) > 3).any():                           # food that touches a wall: a few cells of another colour
            look = cv2.resize(self.eye.full[Y:Y + int(round(R * s)), X:X + int(round(C * s))], (C, R), interpolation=cv2.INTER_AREA).astype(int); odd = np.zeros_like(F)
            for i in range(1, n):
                if max(st[i][2:4]) <= 3: continue
                m = lab == i; far = (m & (np.abs(look - np.median(look[m], 0)).max(2) > 60)).astype(np.uint8); _, _, bits, _ = cv2.connectedComponentsWithStats(far, connectivity=8)
                if far.sum() < .5 * m.sum() and len(bits) < 9 and bits[1:, 2:4].max(initial=0) <= 3: odd |= far > 0
            if odd.any():
                n, lab, st, _ = cv2.connectedComponentsWithStats((rest & ~odd).astype(np.uint8), connectivity=8); n2, lab2, st2, _ = cv2.connectedComponentsWithStats(odd.astype(np.uint8), connectivity=8)
                lab = np.where(lab2 > 0, lab2 + n - 1, lab); st = np.vstack([st, st2[1:]]); n += n2 - 1
        for i in range(1, n):
            x, y, w, h, a = st[i]; cells = [tuple(int(z) for z in q) for q in np.argwhere(lab[y:y + h, x:x + w] == i) + (y, x)]; k = (int(x), int(y), int(w), int(h)); ages[k] = self.cluster_age.get(k, 0) + 1
            if max(w, h) > 3 or a < .5 * w * h: continue
            if a == 1 and any(abs(p[0] - y) + abs(p[1] - x) == 1 and abs(q[0] - y) + abs(q[1] - x) == 1 for p, q in zip(self.body, self.body[2:])): continue      # a corner of ours that we took the other way round
            if any(t - self.eaten.get(q, (-9, 0))[0] < 1.6 or self.eaten.get(q, (0, 0))[1] > 2 for q in cells): 
                for q in cells: rest[q] = False
                continue
            if ages[k] < 2: 
                for q in cells: rest[q] = False
                continue
            cy, cx = y + h / 2, x + w / 2; col = np.median(self.eye.full[int(Y + (cy - .3) * s):int(Y + (cy + .3) * s) + 1, int(X + (cx - .3) * s):int(X + (cx + .3) * s) + 1].reshape(-1, 3), 0)
            if any(np.abs(col - b).max() < 40 for b in self.bad): continue
            foods.append(cells)
            for q in cells: rest[q] = False
        self.cluster_age = ages; self.foods = foods; ate = [q for q, v in self.eaten.items() if t - v[0] < 1.6]
        self.hard = np.where(rest, 3, 0) if self.hard is None else np.where(rest, self.hard + 1, 0)      # looks in a row that something lay there
        if ate: cy, cx = np.mean(ate, 0); y, x = np.ogrid[:R, :C]; rest &= (self.hard > 8) | (np.maximum(abs(y - cy), abs(x - cx)) > 9)      # sparks fly where something was eaten: they stop nobody
        return rest

    # ---- the way
    def flood(self, start, free, first=None):
        """Shortest ways from start when cell q opens after free[q] steps. first: the only way we can't go at once (back). Returns {cell: (steps, from)}."""
        near = self.near; dist = {start: (0, None)}; edge = [start]; n = 0; back = self.go(start, BACK[first]) if first else None
        while edge:
            n += 1; nxt = []
            for q in edge:
                for z in near[q]:
                    if z in dist or free.get(z, 0) >= n or n == 1 and z == back: continue
                    dist[z] = (n, q); nxt.append(z)
            edge = nxt
        return dist
    def opens(self, body, debt, wall): 
        L = len(body); f = {q: L - i + debt for i, q in enumerate(body)}; f.update(wall); return f
    @staticmethod
    def back(dist, q):
        out = [q]
        while dist[out[-1]][1] is not None: out.append(dist[out[-1]][1])
        return out[::-1]
    def safe(self, body, debt, wall, d):
        """Can we get back to our own tail from here, with room to spare?"""
        dist = self.flood(body[0], self.opens(body, debt, wall), d); tail = body[-1]; reach = tail in dist or any(z in dist for z in self.near[tail]); return reach, len(dist)
    def plan(self, body, debt, wall, d):
        """The cells to go to next, first one first."""
        free = self.opens(body, debt, wall); dist = self.flood(body[0], free, d); goals = sorted((dist[q][0], q) for f in self.foods for q in f if q in dist and q != body[0]); seen = 0
        for n, q in goals:
            if seen >= 4: break
            seen += 1; path = self.back(dist, q)[1:]; after = (path[::-1] + body)[:len(body) + min(debt, len(path)) + 0]; left = max(0, debt - len(path)) + self.grown
            way = next((g for g in NAMES if self.go(path[-2] if len(path) > 1 else body[0], g) == path[-1]), d); ok, room = self.safe(after, left, wall, way)
            if ok and room > min(len(after) * .5, 40):
                self.why = f"food in {n} steps, {len(body)} long"; return path + (self.wander(after, left, wall, way, 7 - len(path)) if len(path) < 7 else [])       # and what comes after it
        path = self.wander(body, debt, wall, d, 5); self.why = f"no safe food, following the tail, {len(body)} long"; return path
    def wander(self, body, debt, wall, d, steps):
        """Stay away from our tail as long as we can while still being able to reach it."""
        path = []; at = list(body); owe = debt; dd = d; crowded = len(body) > .25 * len(self.near)
        for _ in range(steps):
            best = None
            for g in NAMES:
                z = self.go(at[0], g)
                if g == BACK[dd] or z is None: continue
                if self.opens(at, owe, wall).get(z, 0) >= 1: continue
                nb = [z] + (at if owe else at[:-1]); ds = self.flood(z, self.opens(nb, max(0, owe - 1), wall), g); tail = min((ds[y][0] for y in [nb[-1]] + self.near[nb[-1]] if y in ds), default=None); shut = sum(1 for y in self.near[z] if y in wall or y in at)
                score = (tail is not None, len(ds) if tail is None else (tail or 0) * .5 + shut * .6 + (g == dd) * .3 if crowded else (g == dd) * 3 - shut)
                if best is None or score > best[0]: best = (score, z, g, nb)
            if best is None: break
            path.append(best[1]); at = best[3]; dd = best[2]; owe = max(0, owe - 1)
        return path

    # ---- each look
    def step(self):
        e = self.eye; p = self.act(); self.prev = e.full; return p
    def act(self):
        e, t = self.eye, self.eye.t; self.began = t if self.began is None else self.began
        if self.grid is None:
            if self.find_board(): self.near = None
            else:
                p = self.plain.step(); self.lost_long = self.plain.lost_long; self.why = "measuring: " + getattr(self.plain, "why", ""); return p
        if self.near is None: R, C = self.grid[3:]; self.near = {(r, c): [z for z in (self.go((r, c), d) for d in NAMES) if z is not None] for r in range(R) for c in range(C)}
        F = self.read(); p = None
        if self.body is None:
            if F.mean() < .75 and self.catch(F): self.still = 0; self.tries = 0; self.blind = 0
            elif e.change > .0002: self.blind += 1
            if self.blind > 12 and self.tau is None: self.grid = None; self.samples = []; self.boards = []; self.blind = 0; self.fails = min(3, self.fails + 1); self.was = None; return self.prog().hold((), 200)      # things move, but no line of ours: we measured something else
            busy = self.was is not None and 0 < (F != self.was).sum() < 40; self.was = F
            if self.body is None: return self.wake(busy)
        else:
            was, self.was = self.was, F; n = self.follow(F, was, self.sent); found = False
            if not n and (self.still or not any(t - v[0] < 1.6 for v in self.eaten.values()) and self.clock.tau and self.clock.steps(t) - self.count > 1): self.was = was; found = self.catch(F); self.was = F      # not where we thought: look for the line again
            if not found:
                self.count += n
                if (n or self.clock.tau is None or self.clock.steps(t) <= self.count) and self.still < 3 and self.sure: self.clock.add(t, self.count)
            self.still = 0 if n or found else self.still + 1; 
            if len(self.clock.log) > 8 and self.clock.tau: self.taus = self.taus[-60:] + [self.clock.tau]; self.tau = float(np.median(self.taus))
            self.mend(F)
            while len(self.body) > 2 and not F[self.body[-1]]: self.body.pop()
            cut = next((i for i in range(2, len(self.body) - 1) if not F[self.body[i]] and not F[self.body[i + 1]]), None); self.body = self.body[:cut] if cut else self.body      # the tail went by here
            if self.still * .2 > max(.5, 3 * (self.clock.tau or .2)) or not F[self.body[0]] and self.still > 1 or F.mean() > .97: self.die(F); return self.wake()
        for q in self.body[:6]:
            for f in self.foods:
                if q in f:
                    for z in f: self.eaten[z] = (t, self.eaten.get(z, (0, 0))[1] + 1)
                    if self.eat_len: self.grown = max(1, min(30, round(.5 * self.grown + .5 * max(1, len(self.body) - self.eat_len) + .3)))
                    self.eat_len = len(self.body); self.foods = [g for g in self.foods if g is not f]; break
        self.debt = max(0, (self.eat_len or 0) + self.grown - len(self.body)) if self.eat_len and t - max((v[0] for v in self.eaten.values()), default=-9) < 3 else 0
        self.lost_long = False; wall = {tuple(int(z) for z in q): 99999 for q in np.argwhere(self.things(F))}; self.sent = self.queue; self.queue = []
        if self.clock.tau is None: self.why = "measuring my speed"; return self.careful(wall)
        # where shall we be when this reply takes effect?
        tau = self.clock.tau; body = list(self.body); d = self.dir; first = self.count + 1; n = first
        presses = [(t - .01, g) for g in self.left] + [(t + .05 * i, g) for i, g in enumerate(self.sent) if g]; debt = self.debt
        while self.clock.at(n) <= t + .2 + 1e-6:
            if presses and presses[0][0] < self.clock.at(n):
                g = presses.pop(0)[1]; d = g if g != BACK[d] else d
            z = self.go(body[0], d)
            if z is None: break
            body = [z] + (body if debt else body[:-1]); debt = max(0, debt - 1); n += 1
        if presses: g = presses[-1][1]; pend = g if g not in (d, BACK[d]) else None
        else: pend = None
        path = [self.go(body[0], pend)] + [None] if pend else None
        if pend and path[0] is not None and path[0] not in wall and path[0] not in body[:-1]:
            rest = self.plan([path[0]] + body[:-1], max(0, debt - 1), wall, pend); path = [path[0]] + rest
        else: path = self.plan(body, debt, wall, d)
        self.route = path; frames = [None] * 4; at = body[0]; now = d; low = 0
        for i, z in enumerate(path or []):
            g = next((g for g in NAMES if self.go(at, g) == z), None)
            if g is None: break
            a, b = self.clock.at(n + i - 1), self.clock.at(n + i)               # the turn must come between these two steps
            if a > t + .4: break
            if g != now and not (i == 0 and pend == g):
                fr = [f for f in range(low, 4) if t + .2 + .05 * f > a + .001 and t + .2 + .05 * f < b - .001] or ([f for f in range(low, 4) if t + .2 + .05 * f > a] [:1] if a >= t + .2 else [low] if low < 4 else [])
                if not fr: break
                mid = (a + b) / 2; f = min(fr, key=lambda f: abs(t + .2 + .05 * f - mid)); frames[f] = g; low = f + 1
            at, now = z, g
        self.queue = frames; p = self.prog()
        for g in frames: p.hold(self.b.dirs.get(g) if g else (), 50)
        return p
    def careful(self, wall):
        """Before the speed is known: only keep out of trouble."""
        def room(d):
            n, q = 0, self.body[0]
            while True:
                q = self.go(q, d)
                if q is None or q in wall or q in self.body or n > 40: return n
                n += 1
        if room(self.dir) > 9: return self.prog().hold((), 200)
        d = max((g for g in NAMES if g not in (self.dir, BACK[self.dir])), key=room); self.queue = [d, None, None, None]; return self.prog().hold(self.b.dirs.get(d), 100).hold((), 100)
    def die(self, F):
        z = self.go(self.body[0], self.dir); X, Y, s = self.grid[:3]
        for f in self.foods:
            if z in f and len(self.bad) < 6: cy, cx = np.mean(f, 0) + .5; self.bad.append(np.median(self.prev[int(Y + (cy - .3) * s):int(Y + (cy + .3) * s) + 1, int(X + (cx - .3) * s):int(X + (cx + .3) * s) + 1].reshape(-1, 3), 0))
        self.reset(); self.tries = 0; self.idle = self.eye.t
    def wake(self, busy=False):
        """Nothing of ours moves: press what starts a game, one key at a time, and look."""
        t = self.eye.t; self.idle = getattr(self, "idle", t); p = self.prog(); b = self.b
        if self.tries == 0 and t - self.idle < (1.1 if busy else .39): self.why = "looking for myself"; return p.hold((), 200)
        if self.tries >= 10: self.lost_long = True; self.why = "cannot find myself"; self.fails = min(3, self.fails + 1); self.tries = 0; self.idle = t; self.reset(); self.alive = -9; self.grid = None; self.samples = []; self.boards = []; return p.hold((), 200)
        if t < getattr(self, "again", -9): return p.hold((), 200)
        keys = list(b.start[:2]) or ["Space", "Enter"]; ds = [b.dirs.get(d) for d in ("up", "right", "down", "left") if b.dirs.get(d)]; order = keys * 2 if b.start else keys + ds[:1] + keys + ds[1:2]      # in a menu an arrow key would choose something else
        k = order[self.tries % len(order)]; self.tries += 1; self.again = t + .59; self.alive = t; self.why = f"starting again with {k}"; return p.tap(k, 100, 100)
