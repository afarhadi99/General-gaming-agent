"""Rules and searches for board games, without any pictures. Every search does a fixed amount of work per call and carries on at the next one."""
import heapq
import numpy as np

class Stop(Exception): pass
class Search:
    """Alpha-beta, one level deeper each time. What was found is kept, so a search that was cut off soon gets back to where it was."""
    def __init__(self, rules): self.rules = rules; self.kept = {}; self.depth = 0; self.best = None; self.value = 0.0; self.sure = False; self.left = 0
    def work(self, nodes):
        self.left = nodes
        try:
            while not self.sure and self.depth < 40: v = self.look(self.rules.start, self.depth + 1, -1e9, 1e9, 0); self.depth += 1; self.value = v; self.best = self.kept[self.rules.start][3]; self.sure = abs(v) > 9e5 or self.depth >= self.rules.empty
        except Stop: pass
        if self.best is None: got = self.kept.get(self.rules.start); self.best = got[3] if got else None
    def look(self, s, d, a, b, ply):
        self.left -= 1
        if self.left < 0: raise Stop
        old = self.kept.get(s); first = None
        if old:
            if old[0] >= d and (old[1] == 0 or old[1] > 0 and old[2] >= b or old[1] < 0 and old[2] <= a): return old[2]
            first = old[3]
        end = self.rules.end(s)
        if end is not None: return end - ply if end > 0 else end + ply if end < 0 else 0.0
        if d <= 0: return self.rules.worth(s)
        moves = self.rules.moves(s); a0 = a; best = -1e9; good = None
        if not moves: return -self.look((s[1], s[0]), d - 1, -b, -a, ply + 1)      # pass
        if first in moves: moves.remove(first); moves.insert(0, first)
        for m in moves:
            v = -self.look(self.rules.play(s, m), d - 1, -b, -a, ply + 1)
            if v > best: best, good = v, m
            a = max(a, v)
            if a >= b: break
        if len(self.kept) < 200000: self.kept[s] = (d, 0 if a0 < best < b else 1 if best >= b else -1, best, good)
        return best

class Lines:
    """k in a row on an R x C board, with or without falling. A position is (stones of the side to move, stones of the other)."""
    def __init__(self, B, k, fall):
        R, C = B.shape; self.R, self.C, self.k, self.fall = R, C, k, fall; self.W = C + 1; bit = lambda r, c: 1 << (r * self.W + c); self.full = sum(bit(r, c) for r in range(R) for c in range(C)); self.empty = int((B == 0).sum())
        self.start = tuple(sum(bit(int(r), int(c)) for r, c in np.argwhere(B == v)) for v in (1, 2)); mid = lambda q: abs(q[1] - (C - 1) / 2) + (0 if fall else abs(q[0] - (R - 1) / 2)); self.cells = sorted(((r, c) for r in range(R) for c in range(C)), key=mid); self.cols = sorted(range(C), key=lambda c: abs(c - (C - 1) / 2)); self.bit = {q: bit(*q) for q in self.cells}
        self.ways = (1, self.W, self.W + 1, self.W - 1); self.ring = [self.W - 1, self.W, self.W + 1, 1]
        self.col = {c: [(r, self.bit[r, c]) for r in range(R - 1, -1, -1)] for c in range(C)}
    def line(self, b):
        for w in self.ways:
            m = b
            for i in range(1, self.k): m &= b >> (w * i)
            if m: return True
        return False
    def won(self): return self.line(self.start[0]) or self.line(self.start[1])
    def end(self, s): return -1e6 if self.line(s[1]) else 0.0 if s[0] | s[1] == self.full else None
    def threats(self, b, free):
        """Free cells that would complete a line of b."""
        out = 0; k = self.k
        for w in self.ways:
            for gap in range(k):                                                # the cell at place `gap` of the line is missing
                m = -1
                for i in range(k):
                    if i != gap: m &= (b >> (w * (i - gap)) if i > gap else b << (w * (gap - i)))
                out |= m & free
        return out
    def worth(self, s):
        """Lines still open to each side, counted by how many stones they have, and cells that would win."""
        free = self.full & ~(s[0] | s[1]); v = 0.0
        for b, sign in ((s[0], 1), (s[1], -1)):
            t = self.threats(b, free); v += sign * 12 * bin(t).count("1"); room = b | free
            for w in self.ways:
                m = room
                for i in range(1, self.k): m &= room >> (w * i)
                pair = b & (b >> w); v += sign * (.4 * bin(m).count("1") + 1.5 * bin(pair & (m | m << w | m << 2 * w)).count("1"))
        return v
    def moves(self, s):
        taken = s[0] | s[1]
        if self.fall:
            out = []
            for c in self.cols:
                for r, b in self.col[c]:
                    if not taken & b: out.append((r, c)); break
        else:
            out = [q for q in self.cells if not taken & self.bit[q]]
            if len(out) > 20 and taken:                                         # on a big board only cells near a stone matter
                near = taken
                for _ in range(1): near |= near << 1 | near >> 1; near |= near << self.W | near >> self.W
                out = [q for q in out if near & self.bit[q]] or out
        free = self.full & ~taken; win = self.threats(s[0], free); must = self.threats(s[1], free); now = [q for q in out if win & self.bit[q]] or [q for q in out if must & self.bit[q]]
        return now or out
    def play(self, s, m): return s[1], s[0] | self.bit[m]

class Discs:
    """Discs caught in a straight line between two of the other side change colour. A position is (discs of the side to move, discs of the other)."""
    def __init__(self, B):
        R, C = B.shape; self.R, self.C = R, C; W = self.W = C + 1; self.bit = {(r, c): 1 << (r * W + c) for r in range(R) for c in range(C)}; self.cellof = {b: q for q, b in self.bit.items()}; self.full = sum(self.bit.values()); self.start = tuple(sum(self.bit[tuple(int(v) for v in q)] for q in np.argwhere(B == v)) for v in (1, 2)); self.empty = int((B == 0).sum()); self.ways = (1, W, W + 1, W - 1)
        k = [(r, c) for r in (0, R - 1) for c in (0, C - 1)]; self.corner = sum(self.bit[q] for q in k); self.near = [(self.bit[r, c], sum(self.bit[q] for q in ((r, abs(c - 1)), (abs(r - 1), c), (abs(r - 1), abs(c - 1))))) for r, c in k]; self.edge = sum(b for (r, c), b in self.bit.items() if r in (0, R - 1) or c in (0, C - 1)) & ~self.corner
    def able(self, a, b):
        """Cells where side a may place a disc."""
        free = self.full & ~(a | b); out = 0
        for w in self.ways:
            x = b & a << w; y = b & a >> w
            for _ in range(max(self.R, self.C) - 3): x |= b & x << w; y |= b & y >> w
            out |= x << w | y >> w
        return out & free
    def end(self, s):
        if self.able(*s) or self.able(s[1], s[0]): return None
        d = bin(s[0]).count("1") - bin(s[1]).count("1"); return 1e6 + 100 * d if d > 0 else -1e6 + 100 * d if d < 0 else 0.0
    def moves(self, s):
        m = self.able(*s); out = []
        while m: b = m & -m; m ^= b; out.append(b)
        out.sort(key=lambda b: 0 if b & self.corner else 3 if any(b & n and not c & (s[0] | s[1]) for c, n in self.near) else 1 if b & self.edge else 2); return [self.cellof[b] for b in out]
    def play(self, s, m):
        a, b = s; p = self.bit[m]; got = 0
        for w in self.ways:
            for up in (True, False):
                x = p; run = 0
                while True:
                    x = x << w if up else x >> w
                    if not x & b: break
                    run |= x
                if run and x & a: got |= run
        return b & ~got, a | p | got
    def worth(self, s):
        a, b = s; n = lambda v: bin(v).count("1"); full = n(a | b) / (self.R * self.C); v = 90 * (n(a & self.corner) - n(b & self.corner)) + 7 * (n(self.able(a, b)) - n(self.able(b, a))) + 6 * (n(a & self.edge) - n(b & self.edge)) + (12 * full ** 3 - 1) * (n(a) - n(b))
        for c, near in self.near:
            if not c & (a | b): v -= 22 * (n(a & near) - n(b & near))
        return v

class Pushes:
    """The way to push every box onto a goal: best first over pushes, with the figure's own walking filled in afterwards.
    A set of cells is one whole number with a bit for each cell, so that flooding the room takes a few steps however large it is."""
    WAY = {"left": (0, -1), "right": (0, 1), "up": (-1, 0), "down": (1, 0)}
    def __init__(self, shape, wall, goals, boxes, me):
        self.shape = shape; R, C = shape; W = self.W = C + 2; self.bit = lambda q: 1 << ((q[0] + 1) * W + q[1] + 1); self.cell = lambda b: (lambda i: (i // W - 1, i % W - 1))(b.bit_length() - 1); bits = lambda qs: sum(map(self.bit, qs))
        self.floor = {(r, c) for r in range(R) for c in range(C)} - set(wall); self.room = bits(self.floor); self.goal = bits(set(goals) & self.floor); self.boxes, self.me = frozenset(boxes), me; self.path = None; self.step = {"left": -1, "right": 1, "up": -W, "down": W}; self.far = []
        for g in goals:                                                          # how many pushes from every cell to this goal, if nothing else stood there
            d = {g: 0}; todo = [g]
            for q in todo:
                for dr, dc in self.WAY.values():
                    a, b = (q[0] - dr, q[1] - dc), (q[0] - 2 * dr, q[1] - 2 * dc)
                    if a in self.floor and b in self.floor and a not in d: d[a] = d[q] + 1; todo.append(a)
            self.far.append((self.bit(g), {self.bit(q): v for q, v in d.items()}))
        self.live = 0
        for _, d in self.far:
            for q in d: self.live |= q
        self.near = {}
        for q in self.floor: self.near[self.bit(q)] = sorted((d[self.bit(q)], g) for g, d in self.far if self.bit(q) in d)
        box = bits(boxes); at = self.bit(me); s = (box, self.first(self.flood(self.room & ~box, at))); self.seen = {s: None}; self.n = self.load = 0; self.heap = [(self.guess(box), 0, 0, s, at)]
    @staticmethod
    def first(m): return m & -m
    def flood(self, free, at):
        W = self.W
        while True:
            n = at | (at << 1 | at >> 1 | at << W | at >> W) & free
            if n == at: return at
            at = n
    def guess(self, boxes):
        """Each box to a goal of its own, nearest pairs first."""
        pairs = []
        while boxes: b = boxes & -boxes; boxes ^= b; pairs += [(d, b, g) for d, g in self.near[b]]
        pairs.sort(); used = taken = total = 0
        for d, b, g in pairs:
            if not used & b and not taken & g: used |= b; taken |= g; total += d
        return total
    def jammed(self, z, boxes):
        """A square of four walls and boxes can never move again."""
        W = self.W; solid = ~self.room | boxes
        for i in (1, -1):
            for j in (W, -W):
                four = z | (z << 1 if i > 0 else z >> 1); four |= four << W if j > 0 else four >> W
                if solid & four == four and boxes & four & ~self.goal: return True
        return False
    def work(self, positions):
        """True when a way is found, or when there is none. The limit counts the positions looked at, new or not."""
        self.load = 0; push = [(w, k) for w, k in self.step.items()]
        while self.heap and self.load < positions:
            _, _, g, s, me = heapq.heappop(self.heap); box = s[0]
            if not box & ~self.goal: self.trace(s, me); return True
            near = self.flood(self.room & ~box, me); left = box
            while left:
                b = left & -left; left ^= b
                for w, k in push:
                    a, z = (b >> k, b << k) if k > 0 else (b << -k, b >> -k)
                    if not a & near or not z & self.live or z & box: continue
                    new = box ^ b | z; self.load += 1
                    if self.jammed(z, new): continue
                    n = (new, self.first(self.flood(self.room & ~new, b)))
                    if n in self.seen: continue
                    self.seen[n] = (s, me, b, w); self.n += 1; heapq.heappush(self.heap, (g + 1 + 2.5 * self.guess(new), self.n, g + 1, n, b))
            if len(self.seen) > 300000: self.heap = []
        return not self.heap
    def walk(self, box, me):
        seen = {me: None}; todo = [me]; free = self.room & ~box
        for q in todo:
            for w, k in self.step.items():
                a = q << k if k > 0 else q >> -k
                if a & free and a not in seen: seen[a] = (q, w); todo.append(a)
        return seen
    def trace(self, s, me):
        out = []
        while self.seen[s] is not None:
            old, stood, b, w = self.seen[s]; k = self.step[w]; q = b >> k if k > 0 else b << -k; near = self.walk(old[0], stood); steps = [w]
            while near[q] is not None: q, way = near[q]; steps.append(way)
            out = steps[::-1] + out; s = old
        self.path = out

class Slides:
    """Numbered tiles and a gap (0). `path` lists the cells to move into the gap, one after another."""
    def __init__(self, R, C, B):
        self.R, self.C, self.first = R, C, tuple(B); self.goal = tuple(list(range(1, R * C)) + [0]); self.path = None; self.n = 0; self.next = [[j for j in (i - C, i + C, i - 1 if i % C else -1, i + 1 if i % C < C - 1 else -1) if 0 <= j < R * C] for i in range(R * C)]; self.home = [(R * C - 1 if v == 0 else v - 1) for v in range(R * C)]; self.seen = {self.first: None}; self.heap = [(self.guess(self.first), 0, 0, self.first)]
        if not self.possible(): self.heap = []
    def possible(self):
        b = [v for v in self.first if v]; turns = sum(b[i] > b[j] for i in range(len(b)) for j in range(i + 1, len(b))); row = self.R - 1 - self.first.index(0) // self.C; return (turns + (row if self.C % 2 == 0 else 0)) % 2 == 0
    def guess(self, s):
        C = self.C; d = 0
        for i, v in enumerate(s):
            if v: h = v - 1; d += abs(i // C - h // C) + abs(i % C - h % C)
        for r in range(self.R):
            row = [s[r * C + c] for c in range(C)]; mine = [v for v in row if v and (v - 1) // C == r]; d += 2 * sum(any(a > b for b in mine[i + 1:]) for i, a in enumerate(mine))
        return d
    def work(self, nodes):
        while self.heap and nodes > 0:
            _, _, g, s = heapq.heappop(self.heap); nodes -= 1
            if s == self.goal:
                out = []
                while self.seen[s] is not None: s, c = self.seen[s]; out.append(c)
                self.path = out[::-1]; return True
            z = s.index(0)
            for j in self.next[z]:
                b = list(s); b[z], b[j] = b[j], 0; b = tuple(b)
                if b in self.seen: continue
                self.seen[b] = (s, j); self.n += 1; heapq.heappush(self.heap, (g + 1 + 3 * self.guess(b), self.n, g + 1, b))
            if len(self.seen) > 400000: self.heap = []
        return not self.heap
