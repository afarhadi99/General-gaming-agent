"""Worlds made of square tiles that we dig, push and collect our way through while things fall.

Dig reads the tiles (tileboard.py), learns what each kind of tile does by watching and trying, finds itself by the way it moves, and
plans a few steps ahead in a small copy of the world in which loose things fall as we dig."""
import heapq
import numpy as np
import skills
from tileboard import Board

VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
EMPTY, SOIL, WALL, HEAVY, DROP, LOOT, LOOTDROP, DOOR, FOE = range(9)      # what a tile is to the planner; DROP and LOOTDROP are falling now
FALLING = (DROP, LOOTDROP)
ROUND = (WALL, HEAVY, LOOT)                                                 # loose things roll off these, until we see that they don't

class World:
    """What happens next. A state is (tiles, places that may move, us, things collected). One step: we move, loose things fall one tile."""
    def __init__(self, n, round=ROUND): self.n = n; self.round = round; self.d = {None: 0, "left": -1, "right": 1, "up": -n, "down": n}; self.ring = (-n, 1, n, -1)
    def loose(self, w):
        """Heavy things that are not at rest."""
        n, out = self.n, set()
        for p, k in enumerate(w):
            if HEAVY <= k <= LOOTDROP and p + n < len(w):
                u = w[p + n]
                if k in (DROP, LOOTDROP) or u == EMPTY or u in self.round and (w[p - 1] == EMPTY == w[p + n - 1] or w[p + 1] == EMPTY == w[p + n + 1]): out.add(p)
        return frozenset(out)
    def fly(self, w, foe, me):
        """Something alive follows the wall: it turns to its own side if it can, else goes on, else turns the other way on the spot."""
        p, d, side = foe; a = (d + side) % 4; q = p + self.ring[a]
        if w[q] == EMPTY and q != me: return q, a, side
        q = p + self.ring[d]
        return (q, d, side) if w[q] == EMPTY and q != me else (p, (d - side) % 4, side)
    def step(self, w, act, me, way, foes=()):
        """Returns tiles, loose places, us (None: dead), what we got (0 nothing, 1 loot, 2 the door, 3 pushed, -1 blocked) and what is alive."""
        n = self.n; w = bytearray(w); new = set(); got = 0; end = len(w) - n; was = me; to = me + self.d[way]; busy = sorted(act); moved = way is None; i = 0; done = set(); boom = None      # what has moved does not move twice
        while i < len(busy) or not moved:
            if not moved and (i >= len(busy) or busy[i] > me):
                moved = True; k = w[to]
                if k <= SOIL or k == LOOT or k == DOOR: got = 1 if k == LOOT else 2 if k == DOOR else 0
                elif k == HEAVY and way in ("left", "right") and w[to + self.d[way]] == EMPTY: b = to + self.d[way]; w[b] = HEAVY; new.add(b); done.add(b); got = 3
                else: got = -1; continue
                w[me] = w[to] = EMPTY; new.update((me - n, me - 1, me + 1, me - n - 1, me - n + 1)); me = to; continue
            p = busy[i]; i += 1; k = w[p]
            if not HEAVY <= k <= LOOTDROP or p >= end or p in done: continue
            u = p + n; falls = k in FALLING; rest = HEAVY if k <= DROP else LOOT; f = rest + 1
            if u == me:
                if falls: return w, frozenset(), None, got, foes
            elif w[u] == EMPTY:
                if falls:
                    w[p] = EMPTY; w[u] = f; done.add(u); new.add(u); new.update((p - n, p - 1, p + 1, p - n - 1, p - n + 1))
                    if foes and any(q[0] == u for q in foes): boom = u
                else: w[p] = f; new.add(p)
            elif w[u] in self.round:
                for a in (-1, 1):
                    if w[p + a] == EMPTY == w[u + a] and me != p + a and me != u + a: w[p] = EMPTY; w[p + a] = f; done.add(p + a); new.add(p + a); new.update((p - n, p - 1, p + 1, p - n - 1, p - n + 1)); break
                else:
                    if falls: w[p] = rest; new.add(p)
            elif falls: w[p] = rest; new.add(p)
        if foes:
            out = []
            for f in foes:
                p = f[0]; near = abs(p - (was if p < me else me))
                if near in (0, 1, n): return w, frozenset(), None, got, foes
                if boom is not None and p == boom:
                    if abs(me % n - p % n) <= 1 and abs(me // n - p // n) <= 1: return w, frozenset(), None, got, foes
                    continue
                out.append(self.fly(w, f, me))
            foes = tuple(out)
        return w, frozenset(new), me, got, foes

class Pulse:
    """When does the world take its steps? Tile worlds move at a fixed beat, which we work out from where our keys took us.
    Time is counted in 60ths of a second; keys can change every 3 of them, and a picture comes every 12."""
    KEY, LOOK = 3, 12
    def __init__(self):
        self.ideas = [(n, f, late) for n in (6, 9, 8, 7, 10, 12, 5, 4, 3, 11, 14, 15, 16, 18, 20, 24, 30) for f in range(n) for late in ((0, 2) if n < 12 else (0,))]      # steps every n, the first at f, seen `late` afterwards
        self.score = [0.0] * len(self.ideas); self.best = 0; self.line = {}; self.taps = False; self.held = 0      # taps: every step needs a new key press
    def steps(self, a, b, idea=None):
        """The times of the steps after a, up to b."""
        n, f, _ = idea or self.ideas[self.best]; return range(a + 1 + (f - a - 1) % n, b + 1, n)
    def way(self, tick): return self.line.get((tick - 1) // self.KEY)
    def seen(self, now, idea=None):
        """The ways we were going in the steps that this picture shows for the first time."""
        idea = idea or self.ideas[self.best]; return tuple(self.way(q) for q in self.steps(now - self.LOOK - idea[2], now - idea[2], idea))
    def coming(self, now):
        """The ways of the steps already decided but not seen yet."""
        return [self.way(q) for q in self.steps(now - self.ideas[self.best][2], now + self.LOOK)]
    def learn(self, now, walk, arrived):
        """walk(ways) says where those steps would have taken us, and whether that is certain."""
        ends = {}; right = []
        for i in self.ideas:
            w = self.seen(now, i)
            if w not in ends: ends[w] = walk(w)      # (where, whether we would have pushed something)
            right.append(ends[w])
        if len(set(ends.values())) < 2 or arrived not in [w for w, _ in ends.values()]: return
        self.score = [.97 * s + (r[0] == arrived) * (1 if r[1] else .6) for s, r in zip(self.score, right)]; k = max(range(len(right)), key=lambda i: self.score[i])
        if self.score[k] > self.score[self.best] + .1: self.best = k
    def send(self, now, plan):
        """Writes the plan into the four key slots of the next decision; returns the way for each."""
        a = now + self.LOOK; q = list(self.steps(a, a + 60)); out = []; done = q[0] - self.ideas[self.best][0]; slow = self.ideas[self.best][0] > 8
        for s in range(a // self.KEY, a // self.KEY + self.LOOK // self.KEY):
            i = next((i for i, x in enumerate(q) if x > s * self.KEY), 0); last = q[i - 1] if i else done
            out.append(None if self.taps and s % 2 else self.line.get(s - 1) if slow and last > s * self.KEY - self.KEY and q[i] > (s + 2) * self.KEY else plan[i] if i < len(plan) else None); self.line[s] = out[-1]      # slow steps: hold the key a little longer than needed
        for s in [s for s in self.line if s < now // self.KEY - 20]: del self.line[s]
        return out

class Dig(skills.Skill):
    name = "dig"
    THINK, DEEP = 260, 60                                                      # states looked at for one decision; the longest plan
    def __init__(self, a): super().__init__(a); self.board = Board(); self.age = 0; self.stat = {}; self.thing = []; self.mine = set(); self.flips = {}; self.seen = {}; self.pulse = Pulse(); self.rolls = [[1, 0], [1, 0]]; self.new_level(); self.old = None; self.me = None; self.sides = {}; self.heave = 4.0; self.level = self.odd = self.first = 0; self.count = -1; self.born = {}; self.shapes = {}
    def new_level(self): self.me = None; self.ban = {}; self.bans = {}; self.blink = {}; self.doors = {}; self.stay = 0; self.since = self.eye.t; self.lost = 0; self.votes = {}; self.C = self.calm = None; self.poised = []; self.trail = []; self.brave = 0; self.plan = []; self.fresh = None; self.way = []; self.foes = {}; self.few = None; self.gain = self.doubt = self.eye.t; self.doubts = 0; self.shun = {}
    def marks(self):
        if not self.board.grid or not self.me: return []
        return [(*self.board.at(self.me), (0, 0, 255))] + [(*self.board.at(c), (255, 0, 0)) for c in self.way]

    # ---- what the tiles are ------------------------------------------------------------------------------------------------------
    def of(self, k): return self.stat.setdefault(int(k), {"in": 0, "no": 0, "fell": 0, "hung": 0, "push": 0, "alive": 0, "empty": 0})
    def learn_looks(self):
        """New looks start as their own thing."""
        for k in self.board.fresh:
            self.count += 1
            if k < len(self.thing):                                            # the reader forgot an old look and uses its number again
                self.thing[k] = self.count; self.mine.discard(k); self.shapes.pop(k, None); self.seen.pop(k, None); self.flips = {q: f for q, f in self.flips.items() if k not in q}
            else: self.thing.append(self.count)
            self.born[k] = self.count
            if self.board.flat(k) >= 6:
                self.shapes[k] = self.board.shape(k)
                if self.level: self.repainted(k, self.first)
    def repainted(self, k, first):
        """On a new level a thing we know may only have other colours: its shape gives it away."""
        s = self.shapes[k]; q = max((q for q in self.shapes if self.born[q] <= first), key=lambda q: float(self.shapes[q] @ s), default=None)
        if q is None or float(self.shapes[q] @ s) < .88: return
        if q in self.mine: self.mine.add(k)
        else: self.thing[k] = self.thing[q]
    def merge(self, a, b):
        a, b = self.thing[a], self.thing[b]
        if a == b: return
        sa, sb = self.of(a), self.of(b)
        for q in sa: sa[q] += sb[q]
        self.stat.pop(b, None); self.thing = [a if k == b else k for k in self.thing]
    def watch(self, now, old, T, O):
        """Learn from everything that changed by itself."""
        n = now.shape[1]; me = self.me; ch = np.argwhere(now != old); E = self.isempty
        for k, c in zip(*np.unique(old, return_counts=True)): self.seen[int(k)] = self.seen.get(int(k), 0) + int(c)
        for y, x in ch[:200]:
            y, x = int(y), int(x); a, b = int(old[y, x]), int(now[y, x])
            if me and abs(x - me[0]) + abs(y - me[1]) <= 3 or a in self.mine or b in self.mine: continue
            if E(a) == E(b) == False:                                         # it changed its look without moving
                f = self.flips[a, b] = self.flips.get((a, b), 0) + 1; f += self.flips.get((b, a), 0)
                if f >= 4 and self.thing[a] != self.thing[b] and min(self.flips.get((a, b), 0) / self.seen[a], self.flips.get((b, a), 0) / max(1, self.seen.get(b, 0))) > .2: self.merge(a, b)
                elif T[y, x] != O[y, x] and max(np.count_nonzero(T == T[y, x]), np.count_nonzero(T == O[y, x])) > .04 * T.size: self.blink[x, y] = self.blink.get((x, y), []) + [(self.eye.t, a, b)]
            elif E(a) and not E(b):                                           # something came here
                k = T[y, x]; few = np.count_nonzero(T == k)
                if few <= 6 and not (O[max(0, y - 3):y + 4, max(0, x - 3):x + 4] == k).any():      # it may change its look as it moves
                    Y0, X0 = max(0, y - 3), max(0, x - 3); g = old[Y0:y + 4, X0:x + 4]; left = {int(q) for q in np.unique(g[~self.voids[g] & self.voids[now[Y0:y + 4, X0:x + 4]]])} - self.mine
                    if len(left) == 1:
                        a = left.pop(); f = self.flips[a, b] = self.flips.get((a, b), 0) + 1
                        if np.count_nonzero(O == self.thing[a]) <= 6 and f + self.flips.get((b, a), 0) >= 3 and self.flips.get((b, a), 0): self.merge(a, b)
                        continue
                for d in (1, 2, 3):
                    if y >= d and O[y - d, x] == k and now[y - d, x] != old[y - d, x] and all(E(old[y - i, x]) for i in range(1, d)): self.of(k)["fell"] += 1; break
                else:
                    Y0, X0 = max(0, y - 3), max(0, x - 3); G = np.argwhere(O[Y0:y + 4, X0:x + 4] == k)
                    if len(G) == 1:                                           # exactly one of its kind was near, and it went up or far sideways: alive
                        dy, dx = y - Y0 - int(G[0][0]), x - X0 - int(G[0][1])
                        if T[y - dy, x - dx] != k and (dy < 0 or dy == 0): self.of(k)["alive"] += 1 if dy or abs(dx) > 1 else .5
        rest = np.argwhere((now[:-1] == old[:-1]) & (T[1:] == O[1:]) & self.voids[now[1:]] & ~self.voids[now[:-1]])      # hanging over nothing
        if len(rest) < 200:
            for k in np.unique(T[:-1][rest[:, 0], rest[:, 1]]): self.of(k)["hung"] += 1
    def isempty(self, k): return bool(self.voids[k])
    def classes(self, now, T):
        """What every tile is to the planner."""
        m, n = now.shape; ids, count = np.unique(T, return_counts=True); kind = np.full(self.count + 2, WALL, np.uint8); self.unknown = set(); void = {self.thing[q] for q in np.flatnonzero(self.voids)}; common = next((k for k, c in zip(ids, count) if c > .04 * m * n and self.of(k)["in"] > 1.5 * self.of(k)["no"] and not self.of(k)["fell"]), None)
        for k, c in sorted(zip(ids.tolist(), count.tolist()), key=lambda q: -q[1]):
            s = self.of(k)
            if k in void: kind[k] = EMPTY; continue
            if s["alive"] > 1 and s["alive"] > .5 * s["fell"]: kind[k] = FOE; continue
            shut = s["no"] > 1.5 * s["in"] + 1
            if s["in"] > 0 and not shut: kind[k] = LOOT if c <= .06 * m * n and k != common else SOIL
            elif s["fell"] > s["hung"] / 3: kind[k] = HEAVY if shut or c > .06 * m * n or s["push"] else LOOT
            elif shut: kind[k] = WALL
            elif common is None and s["no"] == 0 and c > .05 * m * n: kind[k] = SOIL
            elif c <= 2: kind[k] = DOOR if s["no"] == s["alive"] == 0 else WALL; self.unknown.add(k)
            elif s["hung"] > 2: kind[k] = WALL
            elif c <= .05 * m * n and c >= 3: kind[k] = LOOT; self.unknown.add(k)
            else: kind[k] = WALL; self.unknown.add(k)
            if kind[k] == SOIL and common is None: common = k
        C = kind[T].copy(); C[0] = C[-1] = WALL; C[:, 0] = C[:, -1] = WALL
        return C

    # ---- where we are ------------------------------------------------------------------------------------------------------------
    def locate(self, now, old, T):
        m, n = now.shape; count = np.bincount(now.ravel(), minlength=len(self.thing)); self.moved = None
        if self.me:
            x, y = self.me; guess = self.guess; near = []; ways = {VEC[d] for d in (self.pulse.way(q) for q in range(self.tick - 14, self.tick + 1)) if d}
            for j in range(max(0, y - 3), min(m, y + 4)):
                for i in range(max(0, x - 3), min(n, x + 4)):
                    d = abs(i - x) + abs(j - y); k = int(now[j, i])
                    if d > 4 or self.voids[k]: continue
                    if k in self.mine and count[k] <= 2: near.append((0, min(abs(i - q[0]) + abs(j - q[1]) for q in guess[-1:]), i, j))
                    elif count[k] <= 2 and k not in self.known and (old is None or now[j, i] != old[j, i]) and (i == x or ((i > x) - (i < x), 0) in ways) and (j == y or (0, (j > y) - (j < y)) in ways): near.append((1, abs(i - guess[-1][0]) + abs(j - guess[-1][1]), i, j))
            if near:
                _, _, i, j = min(near); self.moved = (i - x, j - y); self.me = (i, j); self.mine.add(int(now[j, i])); self.lost = 0; return
            self.lost += 1
            if self.lost > 4: self.me = None; self.plan = []; self.gone = self.eye.t
            return
        k = [k for k in self.mine if k < len(count) and count[k] == 1]
        if k: y, x = np.argwhere(now == k[0])[0]; self.me = (int(x), int(y)); self.lost = 0; self.votes = {}; self.stay = 0; return
        way = self.pulse.way(self.tick - 5); solid = ~self.voids[now]
        if old is None or self.calm is None: self.calm = solid.astype(int); return
        was, self.calm = self.calm, np.where(solid & ~self.voids[old], self.calm + 1, 0)
        if not way: return
        v = VEC[way]; votes = {q: s for q, s in self.votes.items() if not self.voids[now[q[1], q[0]]]}
        for y, x in np.argwhere(now != old):                                   # something rare moved the way we pushed and left nothing behind
            y, x = int(y), int(x)
            if self.voids[now[y, x]] or count[now[y, x]] > 2: continue
            for far in (1, 2, 3):
                b = (x - v[0] * far, y - v[1] * far)
                if 0 <= b[0] < n and 0 <= b[1] < m and now[b[1], b[0]] != old[b[1], b[0]] and self.voids[now[b[1], b[0]]] and not self.voids[old[b[1], b[0]]] and np.count_nonzero(old == old[b[1], b[0]]) <= 2:
                    s = votes[x, y] = self.votes.get(b, []) + [way]
                    if len(s) >= 3 and len(set(s)) >= 2 or v[1] <= 0 and was[b[1], b[0]] > 4:      # it stood still until we pushed, or it did as told again and again
                        self.me = (x, y); self.mine |= {int(now[y, x]), int(old[b[1], b[0]])}; self.votes = {}; self.lost = 0; self.stay = 0; return
                    break
        self.votes = votes

    def step(self):
        p, b, t, B = self.prog(), self.b, self.eye.t, self.board; self.age += 1; self.way = []; self.why = ""
        if B.grid is None or (self.me is None and not self.mine and not self.doubts and self.age % 40 == 0): B.find(self.eye.full); self.thing = []; self.count = -1; self.stat = {}; self.old = None; self.shapes = {}; self.flips = {}; self.seen = {}; self.born = {}
        seen = self.count; now = B.read(self.eye.full).copy(); old = self.old; self.tick = round(t * 60)
        if old is not None and self.odd == 0 and (now != old).mean() > .25: self.first = seen
        self.learn_looks(); self.voids = np.array([B.flat(k) < 6 or self.of(self.thing[k])["empty"] > 2 for k in range(len(self.thing))]); self.known = {k for k in range(len(self.thing)) if any(self.of(self.thing[k])[q] for q in ("in", "no", "fell", "hung", "alive"))}
        # a whole new board, or only a flash?
        if old is not None and (now != old).mean() > .25:
            self.odd += 1; self.why = "everything changed"
            if self.odd < 3: return None
            self.new_level(); self.level += 1; old = None
            for k in range(len(self.thing)):
                if k in self.shapes and self.born[k] > self.first: self.repainted(k, self.first)
        self.odd = 0; th = np.array(self.thing); T = th[now]; self.old = now
        return self.play(p, now, old, T, th)

    def play(self, p, now, old, T, th):
        t, b, n = self.eye.t, self.b, now.shape[1]; before, beat = self.me, self.pulse; self.ran = beat.seen(self.tick); self.rate = max(1, len(self.ran))
        if before: self.guess = [before]; self.walk(before, self.ran, self.guess)
        self.locate(now, old, T)
        if before and self.me and self.lost == 0 and self.stay < 3 and self.C is not None: beat.learn(self.tick, lambda ways: self.walk(before, ways), self.me)
        if self.me is None:
            if old is not None: self.watch(now, old, T, th[old])
            if self.mine and (t - getattr(self, "gone", -99) < 6 or self.blink and t - self.since < 4): self.dir = None; self.why = "waiting to come back"; return None
            ways = [d for d in ("right", "up", "left", "down") if b.dirs.get(d)] or [None]; self.dir = ways[(self.age // 2 + self.age // 14) % len(ways)]
            self.why = "finding out which tile is me"; return self.press(p, [self.dir] * 9)
        x, y = self.me
        if before and old is not None and self.lost == 0: self.judge(now, old, T, th[old], before)
        if old is not None: self.watch(now, old, T, th[old])
        C = self.classes(now, T); C[y, x] = EMPTY; foes = self.track(C, T); self.C = C
        for q in list(self.ban):
            if self.ban[q] < t: del self.ban[q]
            elif C[q[1], q[0]] != EMPTY: C[q[1], q[0]] = WALL if C[q[1], q[0]] != HEAVY else HEAVY
        for q, h in list(self.blink.items()):                                  # a wall that began to blink is a door that opened
            h = self.blink[q] = [e for e in h if e[0] > t - 4]
            if not h: del self.blink[q]; continue
            if len(h) >= 4 and h[-1][0] - h[0][0] > .7 and abs(q[0] - x) + abs(q[1] - y) > 1: self.doors[q] = t
        self.sure = set()
        for q, s in list(self.doors.items()):
            if s < t - 3 or q == self.me: del self.doors[q]
            elif q not in self.ban: C[q[1], q[0]] = DOOR; self.sure.add(q[1] * n + q[0])
        # things that arrived here since the last picture are still falling
        if old is not None:
            O = th[old]; f = (T != O) & np.isin(C, (HEAVY, LOOT)) & self.voids[old]; C[f] += 1
        W = World(n, tuple(k for k in ROUND if self.rolls[k == WALL][0] * 3 >= self.rolls[k == WALL][1])); w = bytearray(C.tobytes()); me = y * n + x; act = W.loose(w)
        if self.ran:                                                           # do things really roll off a heap, or off a wall?
            for q, k in self.poised: self.rolls[w[q + n] == WALL][int(T.flat[q] == k)] += 1
            self.poised = [(q, int(T.flat[q])) for q in range(n, len(w) - n) if w[q] in (HEAVY, LOOT) and w[q + n] in ROUND and (w[q - 1] == EMPTY == w[q + n - 1] or w[q + 1] == EMPTY == w[q + n + 1]) and abs(q % n - x) + abs(q // n - y) > 3 and (q, int(T.flat[q])) not in self.poised][:20]
        for d in beat.coming(self.tick):                                        # what is already on its way
            k = W.step(w, act, me, d, foes)
            if k[2] is None: break
            w, act, me, _, foes = k
        left = sum(k in (LOOT, LOOTDROP) for k in w)
        if self.few is None or left < self.few: self.few = left; self.gain = self.doubt = t; self.doubts = 0
        if t - self.doubt > 15:                                                # nothing collected for long: is that tile really me? Can that thing be reached at all? In the end, start over
            self.doubt = t; self.doubts += 1
            if self.doubts % 2: self.mine = set(); self.me = None; self.gone = -99; self.votes = {}; self.calm = None; self.plan = []; self.why = "am I really there?"; return None
            self.shun[self.goal] = t + 40
            keys = [k for g, k in b.again + b.first if g == "key"]
            if self.doubts >= 6 and keys: self.new_level(); self.old = None; self.why = "stuck: starting over"; return p.tap(keys[0], 100, 100)
        self.trail = (self.trail + [(x, y)])[-20:]
        if len(self.trail) == 20 and t > self.brave + 4 and len(set(self.trail)) < 5 and self.stay < 6: self.brave = t      # going round in circles: be less careful for a while
        self.plan = self.think(W, w, act, me, foes)
        q = (me % n, me // n); self.goal = None
        for d in self.plan:
            q = (q[0] + VEC[d][0], q[1] + VEC[d][1]) if d else q
            if 0 <= q[1] * n + q[0] < len(w) and w[q[1] * n + q[0]] in (LOOT, LOOTDROP, DOOR): self.goal = q
        q = (me % n, me // n)
        for d in self.plan: q = (q[0] + VEC[d][0], q[1] + VEC[d][1]) if d else q; self.way.append(q)
        if not self.plan and self.stay > 8:                                    # nothing to do: poke around, but never into death
            ways = [d for d in VEC if b.dirs.get(d) and W.step(w, act, me, d, foes)[2] is not None]
            if ways: d = ways[int(t) % len(ways)]; self.why = "nothing to do: trying " + d; return self.press(p, [d] * 9)
        return self.press(p, self.plan)
    def press(self, p, plan):
        out = self.pulse.send(self.tick, plan); self.dir = next((d for d in reversed(out) if d), None)
        for d in out: p.hold(self.b.dirs.get(d) if d else (), 50)
        return p
    def walk(self, c, ways, path=None):
        """Where these steps lead from c in the world of the last picture, and whether that is certain: a push may or may not work."""
        sure = True
        for d in ways:
            if not d: continue
            q = (c[0] + VEC[d][0], c[1] + VEC[d][1]); k = WALL if self.C is None or not (0 <= q[0] < self.C.shape[1] and 0 <= q[1] < self.C.shape[0]) else self.C[q[1], q[0]]
            if k in (HEAVY, DROP): sure = False
            if k != WALL and (path is not None or k not in (HEAVY, DROP)): c = q; path is not None and path.append(q)
        return c, sure

    def track(self, C, T):
        """Which way things that are alive are heading: every idea that explains the last picture is kept. Returns the ideas near us, for the planner."""
        m, n = C.shape; W = World(n); F = {int(p) for p in np.flatnonzero(C == FOE)}; new = {}; old = bytes(bytearray(self.C.tobytes()).replace(bytes([FOE]), bytes([EMPTY]))) if self.C is not None and self.foes else None
        for p, ideas in self.foes.items() if old else ():
            good = set(); near = [q for q in F if abs(q % n - p % n) + abs(q // n - p // n) <= self.rate]
            for f in ideas:
                f = (p, *f)
                for _ in range(self.rate): f = W.fly(old, f, -1)
                if f[0] in F: good.add(f)
            if len(near) == 1 and len(ideas) < 8:
                k = int(T.flat[near[0]])
                for s in {i[1] for i in ideas}: self.sides[k, s] = .9 * self.sides.get((k, s), .5) + .1 * any(f[2] == s for f in good)
            for f in good: new.setdefault(f[0], set()).add(f[1:])
        every = {(d, s) for d in range(4) for s in (-1, 1)}; out = []; x, y = self.me; self.wild = []
        for p in F:
            k = int(T.flat[p]); a = {s: self.sides.get((k, s), .5) for s in (-1, 1)}; ideas = {i for i in new.get(p) or every if a[i[1]] > .3 or a[-i[1]] < .45}; self.foes[p] = ideas = ideas or every
            if len(ideas) <= 3 and max(a.values()) > .4:
                C[p // n, p % n] = EMPTY
                if abs(p % n - x) + abs(p // n - y) <= 14: out += [(p, *i) for i in sorted(ideas)]
            else: self.wild.append(p)
        self.foes = {p: self.foes[p] for p in F}; return tuple(out[:12])

    def judge(self, now, old, T, O, before):
        """What did our last steps teach us?"""
        beat = self.pulse; hold = {beat.way(q) for q in range(self.tick - 16, self.tick + 1)}
        x, y = self.me; dx, dy = x - before[0], y - before[1]; m, n = now.shape; far = abs(dx) + abs(dy)
        if far:
            beat.held = max(0, beat.held - (1 if hold <= {next(iter(hold))} else 0)); tried, self.stay = self.stay, 0; sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0); path = []
            if dx == 0 or dy == 0: path = [(before[0] + sx * i, before[1] + sy * i) for i in range(1, far + 1)]
            elif far == 2: path = [q for q in ((before[0] + sx, before[1]), (before[0], before[1] + sy), self.me) if q == self.me or self.voids[now[q[1], q[0]]]][-2:]
            for q in path:
                k = int(O[q[1], q[0]])
                if self.voids[old[q[1], q[0]]] or q in self.doors: continue
                f = (self.me[0] + sx, self.me[1])
                if sx and 0 <= f[0] < n and T[f[1], f[0]] == k and O[f[1], f[0]] != k and self.voids[old[f[1], f[0]]]: self.of(k)["push"] += 1; self.heave = .7 * self.heave + .3 * min(12, 1 + tried * self.rate)      # steps a push takes
                elif np.count_nonzero(T == k) < np.count_nonzero(O == k): self.of(k)["in"] += 1      # it is gone, and has not just moved
            k = int(now[before[1], before[0]])
            if self.moved and not self.voids[k] and k not in self.known and k not in self.mine: self.of(self.thing[k])["empty"] += 1
            return
        mv = self.ran; self.stay += 1
        if mv and mv[0] and (hold == {mv[0]} or beat.taps and hold == {mv[0], None}):
            v = VEC[mv[0]]; q = (x + v[0], y + v[1])
            if not (0 <= q[0] < n and 0 <= q[1] < m): return
            k = int(T[q[1], q[0]]); s = self.of(k); C = self.C
            if self.voids[now[q[1], q[0]]] or s["in"] > 5 and s["in"] > 3 * s["no"]:      # nothing is in the way: does every step need a new press?
                beat.held += self.stay > 3 and (beat.taps or max(beat.score) < 4)
                if beat.held > 2: beat.taps = not beat.taps; beat.held = 0; beat.score = [0.0] * len(beat.ideas); beat.best = beat.ideas.index((6, 1, 0))
                if self.voids[now[q[1], q[0]]]: return
            h = self.bans[q] = self.bans.get(q, 0) + 1
            pushing = v[0] and C is not None and C[q[1], q[0]] == HEAVY and 0 <= q[0] + v[0] < n and self.voids[now[q[1], q[0] + v[0]]]
            if not pushing and np.count_nonzero(T == k) > 2: s["no"] += 1                  # one of its kind may be a door that opens later
            if h >= (14 if pushing else 2): self.ban[q] = self.eye.t + (3 if pushing else 2) * min(h, 14); self.bans[q] = 0 if pushing else h

    # ---- where to go -------------------------------------------------------------------------------------------------------------
    def field(self, w, n):
        """Steps from everywhere to the nearest thing we want. Loose things in the way can sometimes be pushed or dropped, at a price."""
        INF = 1e9; dist = [INF] * len(w); heap = []; t = self.eye.t; busy = t - self.since; loot = [p for p, k in enumerate(w) if k in (LOOT, LOOTDROP) and self.shun.get((p % n, p // n), 0) < t]; doors = [p for p in self.sure if w[p] == DOOR]; maybe = [p for p, k in enumerate(w) if k == DOOR and p not in self.sure]
        for p in loot: dist[p] = 0.0 if not doors or busy < 90 else 60.0; heap.append((dist[p], p))
        for p in doors: dist[p] = 30.0 if busy < 90 else 0.0; heap.append((dist[p], p))
        for p in maybe: dist[p] = 90.0; heap.append((90.0, p))
        heapq.heapify(heap); price = (1, 1, 1e9, 14, 14, 1, 1, 90, 1e9); pop, push = heapq.heappop, heapq.heappush; fear = self.fear
        while heap:
            c, p = pop(heap)
            if c > dist[p]: continue
            c += (price[w[p]] if c or w[p] != DOOR else 1) + fear.get(p, 0)
            if c > 1e8: continue
            for q in (p - 1, p + 1, p - n, p + n):
                if 0 <= q < len(w) and w[q] != WALL and w[q] != FOE and c < dist[q]: dist[q] = c; push(heap, (c, q))
        return dist
    def think(self, W, w, act, me, foes):
        """Best first through the small copy of the world: the quickest way to something we want that leaves us alive."""
        n, t = W.n, self.eye.t; self.fear = {}; near = [(p, 0) for p, k in enumerate(w) if k == FOE]; seen = {p for p, _ in near}
        for p, d in near:                                                       # open space around something alive
            self.fear[p] = 40 / (1 + d)
            if d < 6:
                for q in (p - 1, p + 1, p - n, p + n):
                    if 0 <= q < len(w) and q not in seen and (w[q] == EMPTY or d == 0): seen.add(q); near.append((q, d + 1))
                    elif 0 <= q < len(w) and q not in seen: self.fear[q] = max(self.fear.get(q, 0), 30 / (1 + d))
        H = self.field(w, n); wait = max(0, round(self.heave) - 1); fear = self.fear; count = 0; start = (bytes(w), act, me, 0, foes); heap = [(H[me], 0, start, 0, 0, ())]; done = {}; best = None; i = 0
        while heap and count < self.THINK:
            f, _, (w0, a0, m0, won, z0), g, after, path = heapq.heappop(heap)
            key = (m0, w0, won > 0, z0)
            if key in done and done[key] <= g: continue
            done[key] = g; count += 1; h = H[m0] if not won else 0
            score = (won > 0 and (after >= 4 or won == 2), -h if len(path) >= 3 or won else -h - 50, -g)      # a plan that is not finished: as near as we get, but alive
            if best is None or score > best[0]: best = (score, path, won)
            if score[0]: break
            if len(path) >= self.DEEP: continue
            for d in ("left", "right", "up", "down", None):
                w1, a1, m1, got, z1 = W.step(w0, a0, m0, d, z0); long = (d,)
                if m1 is None or got == -1: continue
                if got == 3 and wait:                                           # it may take several tries, and the world goes on meanwhile
                    w1, a1, m1, z1 = w0, a0, m0, z0
                    for _ in range(wait):
                        w1, a1, m1, got, z1 = W.step(w1, a1, m1, None, z1)
                        if m1 is None: break
                    else: w1, a1, m1, got, z1 = W.step(w1, a1, m1, d, z1); long = (d,) * (wait + 1)
                    if m1 is None or got != 3: continue
                over = w1[m1 - n]; c = len(long) + fear.get(m1, 0) + (.1 if t < self.brave + 2 else 1) * (8 if over in FALLING else 3 if over == EMPTY and m1 >= 2 * n and w1[m1 - 2 * n] in FALLING else 0) + (.3 if d is None else 0) + (6 if z1 and any(abs(q[0] % n - m1 % n) + abs(q[0] // n - m1 // n) <= 2 for q in z1) else 0); z = won or (got if got in (1, 2) else 0); i += 1
                h1 = 0 if z else H[m1]
                if h1 >= 1e8: h1 = 500
                heapq.heappush(heap, (g + c + 1.2 * h1, i, (bytes(w1), a1, m1, z, z1), g + c, after + 1 if won else 0, path + long))
        path = list(best[1]) if best else []; self.why = f"{'plan' if best and best[2] else 'part of a plan'} of {len(path)}, {count} thoughts"
        return path
