"""Turn-based worlds of square tiles, one step per key press: roguelikes and their relatives. The whole floor is on screen.
Find the tiles, know ourselves by what answers our keys, learn by touching what each kind of thing does, and spend a limited
number of moves on the best round of pick-ups that still reaches the stairs."""
import cv2, numpy as np
from counter import Counter
from skills import Skill

VEC = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}; WAYS = list(VEC)
Q = 8                                                                          # a tile is remembered as Q x Q pixels

class Look:
    """One tile picture, and whether tiles that look like this let us through."""
    def __init__(s, patch): s.patch = patch; px = patch.reshape(-1, 3); s.tone = np.concatenate([px.mean(0), px.std(0)]); s.open = s.shut = 0.0; s.ground = False

class Kind:
    """Things of one colour and size, and what happened when we touched them."""
    def __init__(s, tone, area): s.tone, s.area = tone, area; s.moved = s.turns = 0.0; s.gain = []; s.exit = s.taken = s.stuck = s.flat = s.points = 0; s.push = 0.0; s.tries = 0
    @property
    def rate(s): return s.moved / s.turns if s.turns > 3 else 0.0
    @property
    def known(s): return bool(s.exit or s.taken)
    @property
    def dull(s): return s.flat > s.taken + s.exit or s.stuck > 1 + s.taken + s.exit or s.tries > 5 and not s.known
    def worth(s, guess):
        """Fuel it gives. A full tank hides part of it, so the best we ever saw is the closest."""
        return max(s.gain) if s.gain else guess

class Floor:
    """The cells we can walk on, how far apart they are, and how long it takes to catch something that wanders about."""
    def __init__(s, cells, out, rate):
        s.cells = cells; s.ix = {c: i for i, c in enumerate(cells)}; n = len(cells); s.nb = np.tile(np.arange(n)[:, None], (1, 4)); s.rate = rate; s.done = 0
        for i, (x, y) in enumerate(cells):
            for k, d in enumerate(WAYS): s.nb[i, k] = s.ix.get((x + VEC[d][0], y + VEC[d][1]), i)
        D = np.full((n, n), 200, np.float32); D[np.arange(n), np.arange(n)] = 0
        for _ in range(120):
            E = np.minimum(D, D[s.nb].min(1) + 1)
            if (E == D).all(): break
            D = E
        s.D = D; free = s.nb != np.arange(n)[:, None]; s.share = (free / np.maximum(1, free.sum(1, keepdims=True))).astype(np.float32); s.wall = ~free.all(1); s.C = D * 1.4 + 1; s.next = s.C
        s.X = np.full(n, 200.0); near = [s.ix[c] for c in ((o[0] + v[0], o[1] + v[1]) for o in out for v in VEC.values()) if c in s.ix]
        if near: s.X = D[:, near].min(1) + 1
    def think(s, turns):
        """Expected moves until caught, if it takes a random step each turn. Two bodies that both step can pass each other for ever, so
        wasting a move against a wall is sometimes the quickest way: that is counted too."""
        for _ in range(turns):
            if s.done > 80: return
            s.done += 1; E = sum(s.C[:, s.nb[:, k]] * s.share[:, k] for k in range(4)); E = s.rate * E + (1 - s.rate) * s.C; s.next = E
            C = np.minimum(E[s.nb].min(1), np.where(s.wall[:, None], E, 1e6)) + 1; C[s.D == 1] = 1; s.C = np.minimum(C, 400)

class Crawl(Skill):
    name, own_start = "crawl", True
    def __init__(self, a):
        super().__init__(a); self.grid = None; self.looks = []; self.kinds = []; self.me_kinds = set(); self.me = None; self.read_no = Counter(); self.until = 0.0; self.tried = 0; self.empty = 0; self.fuel = None; self.cap = None
        self.used = 0; self.plan = []; self.floors = 0; self.pace, self.due, self.want, self.slow = 150, None, None, 0; self.halfway = False; self.waited = self.extra = self.fine = 0; self.asked = 0.0; self.spare = None; self.since = None; self.trust = 0; self.wide = {}; self.first = True; self.field = None; self.seen_at = {}; self.ref = None; self.clear()
    def clear(self):
        self.lab = None; self.things = {}; self.sent = None; self.floor = None; self.shape = None; self.box = None; self.jam = {}; self.under = None; self.still = {}; self.idle = 0; self.last_dir = None
    def marks(self):
        if self.spare: return self.spare.marks()
        if not self.grid: return []
        X, Y, p, _, _ = self.grid; at = lambda c, col: (X + (c[0] + .5) * p, Y + (c[1] + .5) * p, col); out = [at(c, (255, 0, 255)) for c in self.things]
        return out + [at(c, (0, 255, 255)) for c in self.plan] + ([at(self.me, (0, 0, 255))] if self.me else [])

    # ---- the grid ------------------------------------------------------------------------------------------------------------
    def find(self, size=None):
        """Tiles repeat, so the picture matches itself best when shifted by one tile, two tiles and so on. The size need not be whole."""
        full = self.eye.full; g = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY); H, W = g.shape; k = 2 if W > 900 else 1; h = cv2.resize(g, (W // k, H // k), interpolation=cv2.INTER_AREA).astype(np.float32); h -= cv2.blur(h, (31, 31)); s = []
        for a in (h, h.T): n = a.shape[1]; F = np.fft.rfft(a, 2 * n, axis=1); c = np.fft.irfft((np.abs(F) ** 2).sum(0))[:n]; s.append(c / (c[0] + 1e-6) * n / (n - np.arange(n)))
        n = min(map(len, s)) * 2 // 3; s = (s[0][:n] + s[1][:n]) / 2; ix = np.arange(n); fine = .05 / k; ps = np.arange(12 / k, min(h.shape) / 5, fine); fit = []
        for p in ps: q = np.arange(1, int((n - 1) / p) + 1) * p; fit.append(np.interp(q, ix, s).mean() - np.interp(q - p / 2, ix, s).mean())
        fit = np.array(fit)
        if fit.max() < .05 and not size: return False
        i = int(np.flatnonzero(fit > .8 * fit.max())[0]) if not size else int(np.abs(ps * k - size * .97).argmin()); p = float(ps[i + int(fit[i:i + max(3, int(.06 * ps[i] / fine))].argmax())]) * k
        small = cv2.resize(full, (W // k, H // k), interpolation=cv2.INTER_AREA)
        def pictures(X, Y):                                                     # in the right place the board needs the fewest different pictures
            self.grid = X, Y, p, int((W - X) / p + .02), int((H - Y) / p + .02); T = self.tiles(small, k)[::3]; todo = np.ones(len(T), bool); n = 0
            while todo.sum() > .04 * len(T) and n < 50: n += 1; one = T[np.flatnonzero(todo)[todo.sum() // 2]]; todo &= np.abs(T - one).mean(1) >= 14
            return n + float(todo.mean())
        N = 12; X = Y = 0.0
        def middle(v):                                                          # the middle of the run of places that are about as good as the best
            v = np.array(v); ok = v <= v.min() + 1.05; best = (0, 0)
            for i in range(N):
                L = 0
                while L < N and ok[(i + L) % N]: L += 1
                if L > best[0]: best = (L, i)
            return ((best[1] + (best[0] - 1) / 2) % N) * p / N
        X = middle([pictures(i * p / N, Y) for i in range(N)]); Y = middle([pictures(X, i * p / N) for i in range(N)]); X = middle([pictures(i * p / N, Y) for i in range(N)])
        self.grid = X, Y, p, int((W - X) / p + .02), int((H - Y) / p + .02); self.looks = []; self.kinds = []; self.me_kinds = set(); self.old_T = None; return True
    def tiles(self, img=None, k=1):
        X, Y, p, n, m = self.grid; X, Y, p = X / k, Y / k, p / k; f = cv2.resize((self.eye.full if img is None else img)[round(Y):round(Y + m * p), round(X):round(X + n * p)], (n * Q, m * Q), interpolation=cv2.INTER_AREA).astype(np.float32); return f.reshape(m, Q, n, Q, 3).transpose(0, 2, 1, 3, 4).reshape(m * n, -1)
    def sort_tiles(self):
        """Which known picture is each tile? Only tiles that changed are looked at again."""
        T = self.tiles(); n, m = self.grid[3:]; out = np.full(len(T), -1) if self.old_T is None else self.old_lab.copy()
        if self.old_T is not None: out[np.abs(T - self.old_T).mean(1) > 2] = -1
        for i, k in enumerate(self.looks):
            left = np.flatnonzero(out < 0)
            if len(left): out[left[np.abs(T[left] - k.patch).mean(1) < 14]] = i
        while (out < 0).any() and len(self.looks) < 160:
            left = np.flatnonzero(out < 0); k = Look(T[left[0]].copy()); self.looks.append(k); out[left[np.abs(T[left] - k.patch).mean(1) < 14]] = len(self.looks) - 1
        if len(self.looks) >= 160: self.tidy(out)
        self.old_T, self.old_lab = T, out; return out.reshape(m, n)
    def tidy(self, out):
        """Memory must not grow: forget pictures that taught us nothing and are not on screen."""
        keep = [i for i, k in enumerate(self.looks) if k.ground or k.open or k.shut or (out == i).any()]; to = {i: j for j, i in enumerate(keep)}; self.looks = [self.looks[i] for i in keep][:150]
        for i in range(len(out)): out[i] = to.get(int(out[i]), -1); out[i] = out[i] if out[i] < 150 else -1

    # ---- what is where ---------------------------------------------------------------------------------------------------------
    def enter(self, lab):
        """A floor we have not seen: where is the board, and which pictures are ground or wall?"""
        self.clear(); n, m = self.grid[3:]; edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]); v, c = np.unique(edge[edge >= 0], return_counts=True); x0, y0, x1, y1 = 0, 0, n, m
        blank = [int(i) for i, q in zip(v, c) if q > .1 * len(edge) and self.looks[int(i)].tone[3:].max() < 4]
        if blank:                                                               # an empty margin around the board is not part of it
            on = ~np.isin(lab, blank); rows, cols = np.flatnonzero(on.mean(1) > .4), np.flatnonzero(on.mean(0) > .4)
            if len(rows) > 3 and len(cols) > 3: x0, y0, x1, y1 = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
        self.box = x0, y0, x1, y1; b = lab[y0:y1, x0:x1]; v, c = np.unique(b[b >= 0], return_counts=True)
        for i, q in zip(v, c):
            if q > max(8, .012 * b.size): self.looks[int(i)].ground = True
        rim = np.concatenate([b[0], b[-1], b[:, 0], b[:, -1]]); v, c = np.unique(rim[rim >= 0], return_counts=True)
        for i, q in zip(v, c):
            if q > .08 * len(rim): self.looks[int(i)].shut = max(self.looks[int(i)].shut, .5)       # worlds are usually walled in
        X, Y, p, _, _ = self.grid; w, h = x1 - x0, y1 - y0; f = cv2.resize(self.eye.full[round(Y + y0 * p):round(Y + y1 * p), round(X + x0 * p):round(X + x1 * p)], (w * 12, h * 12), interpolation=cv2.INTER_NEAREST)
        px = f.reshape(h, 12, w, 12, 3).transpose(0, 2, 1, 3, 4).reshape(h * w, -1, 3).astype(np.float32); q = (px.astype(int) >> 4) @ np.array([256, 16, 1])
        if self.ref is None or float(((np.abs(px - self.ref).max(2) < 14).mean(1) > .15).mean()) < .2:                     # the colour found in the most tiles is what things stand on. It is kept while it is still about, so that things keep their look
            v, c = np.unique(q, return_counts=True); v = v[np.argsort(-c)[:40]]; share = [float(((q == i).mean(1) > .15).mean()) for i in v]; self.ref = np.median(px[q == v[int(np.argmax(share))]], 0)
        self.shape = lab.copy()
    def walkable(self):
        """Judge each picture by our own steps and bumps on it, or else by the most similar pictures we have tried."""
        t = np.array([k.tone for k in self.looks]); op, sh = (np.array([getattr(k, a) for k in self.looks]) for a in ("open", "shut")); near = np.exp(-np.abs(t[:, None] - t[None]).mean(2) / 6); near[np.arange(len(t)), np.arange(len(t))] = 20; return near @ op > near @ sh
    def kind_of(self, c):
        """Things are told apart by the colour that sticks out from the ground, and how much of it there is."""
        X, Y, p, _, _ = self.grid; px = self.eye.full[round(Y + (c[1] + .06) * p):round(Y + (c[1] + .94) * p), round(X + (c[0] + .06) * p):round(X + (c[0] + .94) * p)].reshape(-1, 3).astype(np.float32); d = np.abs(px - self.ref).max(1); w = np.where(d > 45, d, 0) ** 3.0; area = float((d > 45).mean())
        if area < .03: return None
        tone = (px * w[:, None]).sum(0) / w.sum(); best = min(((float(np.abs(k.tone - tone).max()) + 50 * abs(k.area - area), i) for i, k in enumerate(self.kinds)), default=(99, -1))
        if best[0] < 34: k = self.kinds[best[1]]; k.tone = .9 * k.tone + .1 * tone; k.area = .9 * k.area + .1 * area; return best[1]
        if len(self.kinds) > 60: return None
        self.kinds.append(Kind(tone, area)); return len(self.kinds) - 1
    def survey(self, lab):
        """Cells holding something that is neither ground nor wall, with the kind of thing it is."""
        x0, y0, x1, y1 = self.box; out = {}
        for y in range(y0, y1):
            for x in range(x0, x1):
                i = lab[y, x]
                if i >= 0 and self.looks[i].ground: continue
                k = self.kind_of((x, y))
                if k is not None: out[(x, y)] = k
                if len(out) > 80: return out
        return out

    # ---- learning --------------------------------------------------------------------------------------------------------------
    def learn(self, lab, now, new_floor, numbers):
        """What did the last press do? Returns whether a turn passed."""
        d, at, target, kind, before, fuel, _ = self.sent; v = VEC[d]; at_new = self.me; K = self.kinds
        moved = at_new is not None and at is not None and at_new != at
        if new_floor:
            if kind is not None: K[kind].exit += 1
            return True
        for i in set(before.values()) - self.me_kinds:                          # does this kind wander about?
            a, b = {c for c, k in before.items() if k == i}, {c for c, k in now.items() if k == i} - {at, at_new}      # what we stepped off did not move, we only uncovered it
            if self.turned: K[i].turns = .98 * K[i].turns + len(b); K[i].moved = .98 * K[i].moved + len(b - a)
        if at is None: return True
        if self.turned or moved:                                                # do we still believe this is us?
            self.trust = min(4, self.trust + 1) if at_new == target else self.trust - .5
            if self.trust < -4:
                self.trust = 0; self.me_kinds = set(); self.me = None
                for k in K: k.push = 0.0
                return True
        gone = kind is not None and now.get(target) != kind and (at_new == target or sum(k == kind for k in now.values()) < sum(k == kind for k in before.values()))
        if kind is not None:
            k = K[kind]; k.tries += 1
            if gone:
                k.taken += 1; k.stuck = 0
                k.points += any(v > self.nums.get(q, v) for q, v in numbers.items() if q != self.read_no.fuel)
                if fuel is not None and self.fuel is not None: k.gain = (k.gain + [self.fuel - fuel + 1])[-12:]
            elif not moved and self.turned and target in now: k.stuck += 1; self.floor = None
        elif not moved and target is not None and at_new == at:                 # we ran into something
            i = lab[target[1], target[0]] if 0 <= target[1] < lab.shape[0] and 0 <= target[0] < lab.shape[1] else -1
            if i >= 0 and (self.turned or self.jam.get(target, 0)): self.looks[i].shut += 1; self.floor = None
            self.jam[target] = self.jam.get(target, 0) + 1
        if moved and at_new == target and target is not None:
            i, old = lab[at[1], at[0]], self.under
            if old is not None and now.get(at) == old and K[old].rate < .3:     # we stood on it and it is still there: only a mark on the ground
                self.looks[i].ground = True; K[old].taken -= 1; K[old].flat += 1; K[old].gain = K[old].gain[:-1]; del now[at]
            self.under = kind
            if i >= 0 and at not in now: self.looks[i].open += 1; self.floor = None if self.looks[i].open < 2 else self.floor
        return moved or self.turned
    def find_me(self, now):
        mine = [c for c, k in now.items() if k in self.me_kinds]
        if mine:
            near = self.me or mine[0]; self.me = min(mine, key=lambda c: abs(c[0] - near[0]) + abs(c[1] - near[1])); return
        if self.me_kinds and self.me and self.sent:                             # we may look different after a step
            for c in (self.sent[2], self.sent[1]):
                if c in now and self.sent[4].get(c) != now[c] and not self.kinds[now[c]].known: self.me_kinds.add(now[c]); self.me = c; return
        self.me = None
        if self.me_kinds or not self.sent: return
        v = VEC[self.sent[0]]; before = self.sent[4]                             # not found yet: which kind goes where we push?
        for i in set(before.values()) & set(now.values()):
            a, b = {c for c, k in before.items() if k == i}, {c for c, k in now.items() if k == i}; went = {c for c in a - b if (c[0] + v[0], c[1] + v[1]) in b - a}
            self.kinds[i].push += 1.0 / len(b) if went and len(a - b) == len(went) else -.6 if a != b else -.1
            for far in (2, 3):                                                  # it moves two or three tiles at a time: the tiles are really that much bigger
                if a != b and {(c[0] + v[0] * far, c[1] + v[1] * far) for c in a - b} <= b and len(b) <= 9: self.wide[far] = self.wide.get(far, 0) + 1
            if self.kinds[i].push > 1.5: self.me_kinds = {i}; self.me = next(iter(b)); return

    # ---- choosing --------------------------------------------------------------------------------------------------------------
    def tank(self):
        """Moves left. If no counter could be read, guess, until we have clearly outlived the guess."""
        return self.fuel if self.fuel is not None else 60 - self.used if self.used < 50 else 99
    def choose(self, now):
        ok = self.walkable(); K = self.kinds; x0, y0, x1, y1 = self.box; lab = self.lab; out = [c for c, k in now.items() if K[k].exit]
        good = {c: k for c, k in now.items() if k not in self.me_kinds and not K[k].exit and not K[k].dull and self.seen_at.get(c, 0) < 3 and (self.still.get(c, (0, 0))[1] >= 1 or K[k].known and self.first) or K[k].rate > .3 and k not in self.me_kinds and not K[k].dull}
        solid = {c for c, k in now.items() if K[k].dull and not K[k].flat}
        if self.floor is None or self.me not in self.floor.ix:
            seen, todo = {self.me}, [self.me]
            while todo:
                c = todo.pop()
                for v in VEC.values():
                    a = (c[0] + v[0], c[1] + v[1])
                    if a in seen or a in out or a in solid or not (x0 <= a[0] < x1 and y0 <= a[1] < y1) or self.jam.get(a, 0) > 1: continue
                    if a in now or lab[a[1], a[0]] >= 0 and ok[lab[a[1], a[0]]]: seen.add(a); todo.append(a)
            if len(seen) > 700: near = sorted(seen, key=lambda c: abs(c[0] - self.me[0]) + abs(c[1] - self.me[1])); seen = set(near[:700])
            rates = [K[k].rate for k in set(now.values()) - self.me_kinds if K[k].rate > .3]; self.floor = Floor(sorted(seen), out, min(1.0, max(rates, default=1.0))); self.floor.think(6)
        f = self.floor; me = f.ix[self.me]; cap = self.cap or 99; items = []
        for c, k in good.items():
            if c not in f.ix: continue
            i = f.ix[c]; far = float((f.C if K[k].rate > .3 else f.D)[me, i])
            if far < 150: items.append((far, i, K[k].rate > .3, K[k].worth(8.0 if K[k].tries < 3 or self.read_no.fuel is None else 1.0), 6.0 if not K[k].known or K[k].points and K[k].worth(0) < 2 else 0.0, K[k].taken > K[k].exit))
        items.sort(); items = items[:6]; best = [-1e9, None]; leave = bool(out) and f.X[me] < 150; budget = [4000]
        def go(at, fuel, left, bonus, first, steps):
            budget[0] -= 1; d = float(f.X[at]) if leave else 0.0
            v = fuel - d + bonus if leave and fuel - d >= 0 else bonus - .3 * steps + (0 if not leave else -500)
            if v > best[0]: best[:] = [v, first]
            if budget[0] < 0: return
            for j, (far, i, roams, worth, new, _) in enumerate(left):
                d = float((f.C if roams else f.D)[at, i])
                if fuel - d < 0 or d > 150: continue
                go(i, min(cap - 1, fuel - d + worth), left[:j] + left[j + 1:], bonus + new + (.5 if leave else 10 + worth), first or (i, roams), steps + d)
        go(me, float(self.tank()), items, 0.0, None, 0.0); target = best[1]; ways = [(k, int(f.nb[me, k])) for k in range(4)]
        if target:
            i, roams = target; self.field = f.D[:, i]; self.plan = [f.cells[i]]; self.why = f"{'chasing' if roams else 'fetching'} something {float((f.C if roams else f.D)[me, i]):.0f} moves away"
            if f.D[me, i] == 1: return next(WAYS[k] for k, j in ways if j == i)
            field = f.next if roams else f.D; order = [(float(field[j, i]) + (.01 if j != me else 0), k) for k, j in ways if j != me or roams]
            if order: return WAYS[min(order)[1]]
        if leave:
            self.field = f.X; self.plan = out[:1]; self.why = f"to the way out, {float(f.X[me]):.0f} moves"
            for k, d in enumerate(WAYS):
                if (self.me[0] + VEC[d][0], self.me[1] + VEC[d][1]) in out: return d
            return WAYS[min((float(f.X[j]), k) for k, j in ways if j != me)[1]]
        self.field = None; self.plan = []; self.why = "nothing in reach: looking around"; fresh = []                # try the least known ground, or whatever stops us
        for k, d in enumerate(WAYS):
            c = (self.me[0] + VEC[d][0], self.me[1] + VEC[d][1]); fresh.append((self.seen_at.get(c, 0) + 3 * self.jam.get(c, 0) + (4 if int(f.nb[me, k]) == me else 0) + self.rng.random(), d))
        return min(fresh)[1]

    def march(self, d, now):
        """Several steps in one reply, while the way is plain and nothing that wanders can get to us before we look again."""
        f = self.floor; at = f.nb[f.ix[self.me], WAYS.index(d)]; out = [d]
        if self.field is None or self.read_no.fuel is None and self.used < 30 or self.pace > 300 or f.cells[at] in now: return out
        near = min((abs(c[0] - self.me[0]) + abs(c[1] - self.me[1]) for c, k in now.items() if k not in self.me_kinds and (self.kinds[k].rate > .2 or not self.kinds[k].known)), default=99); n = min(5, (near - 1) // 2, int(self.field[at]) - 1)
        while len(out) < n:
            best = min((float(self.field[j]), k) for k, j in enumerate(f.nb[at]) if j != at)
            if best[0] >= self.field[at]: break
            at = f.nb[at, best[1]]
            if f.cells[at] in now: break
            out.append(WAYS[best[1]])
        return out
    # ---- one decision ------------------------------------------------------------------------------------------------------------
    def push(self, d, more=()):
        wait = .4 + .2 * int(np.ceil(len(more) * self.pace / 200)) + .2 * self.extra
        if more:                                                                # nothing to learn from these: only where we end up
            p = self.prog(); at = self.me
            for q in (d, *more): p.hold(self.b.dirs.get(q), 100).hold((), self.pace - 100); at = (at[0] + VEC[q][0], at[1] + VEC[q][1])
            self.until = self.eye.t + wait; self.sent = None; self.asked = self.eye.t; self.used += 1 + len(more); self.due = at; self.why += f", {1 + len(more)} steps at once"; return p
        self.until = self.eye.t + wait; c = self.me; to = (c[0] + VEC[d][0], c[1] + VEC[d][1]) if c else None; self.sent = (d, c, to, self.things.get(to), dict(self.things), self.fuel, self.eye.t); self.used += 1; return self.prog().hold(self.b.dirs.get(d), 100).hold((), 50)
    def other_key(self):
        """No turn passes any more, or we are nowhere to be seen: a menu, or the end of a run."""
        b = self.b; start = [k for k in b.start if not k.isdigit()] or b.start; keys = (start or ["Space", "Enter"]) + [None] + (["click"] if b.click_start else []) + ([] if start else ["r"]); k = keys[self.tried % len(keys)]; self.tried += 1; self.until = self.eye.t + .8; self.sent = None; p = self.prog(); self.why = f"not playing: pressing {k or 'an arrow'}"
        if self.tried % 25 == 0: self.grid = None
        if k is None: k = b.dirs.get(self.rng.choice(WAYS))
        spots = self.eye.buttons() if k == "click" else []
        return p.click(*(spots[0] if spots else (self.eye.W / 2, self.eye.H / 2))) if k == "click" else p.tap(k, 100, 50)
    def outside(self):
        X, Y, p, n, m = self.grid; x0, y0, x1, y1 = self.box or (0, 0, n, m); W, H = self.eye.W, self.eye.H; a, b, c, d = (int(round(v)) for v in (X + x0 * p, Y + y0 * p, X + x1 * p, Y + y1 * p))
        return [r for r in ((0, 0, W, max(0, b)), (0, min(H, d), W, H), (0, b, max(0, a), d), (min(W, c), b, W, d)) if r[2] - r[0] > 8 and r[3] - r[1] > 8]
    def step(self):
        t = self.eye.t; steady = self.eye.change < .02
        if self.spare: p = self.spare.step(); self.why = getattr(self.spare, "why", ""); return p
        self.since = t if self.since is None or self.me_kinds else self.since
        if t - self.since > 40:                                                 # nothing here answers as one body on a still board: perhaps the view follows us
            import dungeon; self.spare = dungeon.Dungeon(self.a); return self.spare.step()
        self.alive = t
        if t < self.until - .01 or not steady and t < self.until + 4:
            if self.floor: self.floor.think(5 if len(self.floor.cells) < 350 else 2)
            return None
        if self.grid is None and not self.find(): return self.other_key()
        lab = self.sort_tiles(); new = self.shape is None or float((lab != self.shape).mean()) > .1
        gray = cv2.cvtColor(self.eye.full, cv2.COLOR_BGR2GRAY)
        if new:
            sent = self.sent; self.enter(lab); self.sent = sent; self.floors += 1
        self.first = new
        self.lab = lab; now = self.survey(lab); boxes = self.outside(); text = [gray[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]; old = getattr(self, "text", None)
        self.turned = bool(old and len(old) == len(text) and any(a.shape == b.shape and int((cv2.absdiff(a, b) > 60).sum()) > 5 for a, b in zip(old, text)))
        wander = self.sent and any(self.kinds[k].rate > .3 and c not in self.sent[4] for c, k in now.items()); self.turned = self.turned or bool(wander)
        mine = [c for c, k in now.items() if k in self.me_kinds]
        counts = self.read_no.fuel is not None; asked = self.sent[6] if self.sent else self.asked if self.due else None          # a counter that ticks every turn tells us for certain whether a step has been taken
        if self.sent: slow = not self.turned and (self.sent[1] in mine or not self.me_kinds and now == self.sent[4])
        else: slow = bool(self.due) and self.due not in mine and counts and self.want is not None and (self.read_no.see(gray, boxes, False).get(self.read_no.fuel) or 0) > self.want
        if asked is not None and not new and slow and t < self.until + (.59 if counts else .19): self.waited += 1; return None      # nothing has happened yet: the key may have come late
        if asked is not None:                                                   # do our keys usually come late? Then look later, and now and then try sooner again
            self.fine = 0 if self.waited else self.fine + 1; self.extra = min(3, self.extra + 1) if self.waited and not slow else self.extra - 1 if self.extra and self.fine > 12 else self.extra; self.fine *= self.fine <= 12
        self.waited = 0
        self.text = text
        if len(mine) == 2 and abs(mine[0][0] - mine[1][0]) + abs(mine[0][1] - mine[1][1]) == 1 and not self.halfway: self.halfway = True; self.until = t + .2; return None      # between two tiles: the step is not over yet
        self.halfway = False; self.find_me(now); plain = bool(self.sent and self.sent[3] is None and not new and self.turned)
        self.nums = self.read_no.now or {}; numbers = self.read_no.see(gray, boxes, plain); fuel = numbers.get(self.read_no.fuel)
        if fuel is not None:
            row, j, n = self.read_no.fuel; top = numbers.get((row, j + 1, n)); self.most = max(getattr(self, "most", 0), fuel)
            if self.cap is None: self.guess = fuel + self.used
            self.cap = top if top and self.most <= top < 1000 else max(self.guess, self.most)      # "46 / 50": the number beside it is the size of the tank
        self.fuel = fuel if fuel is not None else (self.fuel - 1 if self.fuel and self.sent else self.fuel)
        if self.sent:
            passed = self.learn(lab, now, new and self.me is not None, numbers); self.idle = 0 if passed or new else self.idle + 1
        self.still = {c: (k, self.still[c][1] + 1 if self.still.get(c, (None, 0))[0] == k else 0) for c, k in now.items()}; self.things = now; self.sent = None; self.shape = lab.copy() if new else self.shape
        if self.me is None:
            self.empty += 1; far = max(self.wide, key=self.wide.get, default=0)
            if far and self.wide[far] >= 4: self.wide = {}; self.find(self.grid[2] * far); self.clear(); return None
            if self.me_kinds or not now or self.empty % 9 == 8: self.used = 0; return self.other_key()
            self.why = "finding out which thing is me"; return self.push(WAYS[(self.empty // 2 * 3 + self.empty // 8) % 4])
        self.empty = 0; self.seen_at[self.me] = self.seen_at.get(self.me, 0) + 1
        if new: self.seen_at = {}
        if self.idle >= 3 or self.fuel == 0:
            if self.idle % 3 == 0: self.idle += 1; self.used = 0; return self.other_key()
        if self.due:                                                            # did every step of a march count? If not, they came too fast
            if self.due != self.me and not new and (self.fuel is None or self.want is not None and self.fuel > self.want): self.slow += 1; self.pace += 50 if self.slow % 2 == 0 else 0
            self.due = None
        self.tried = 0; d = self.choose(now); way = self.march(d, now); self.want = None if self.fuel is None else self.fuel - len(way); return self.push(d, way[1:])
