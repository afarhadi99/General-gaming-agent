"""Coloured water in tubes, balls in bottles: sort the colours by pouring from one to another.

The eye finds even blocks of one width that stand on each other; those are the filled tubes. Empty ones stand in the same rows, at the same
distance, and have the same walls. The mind is a search that likes few changes of colour. What really happens after a pour is compared
with what we expected: that teaches whether one piece moves or all of the same colour, and which tubes are locked."""
import heapq, itertools
import cv2, numpy as np
from desk import Desk

def pour(state, a, b, cap, single):
    """The tubes after pouring a into b, or None if that is not allowed. A tube is a tuple of colours, bottom first."""
    A, B = state[a], state[b]
    if a == b or not A or len(B) >= cap or B and B[-1] != A[-1]: return None
    n = 1
    while not single and n < len(A) and A[-1 - n] == A[-1] and len(B) + n < cap: n += 1
    s = list(state); s[a] = A[:-n]; s[b] = B + A[-1:] * n; return tuple(s)
def solved(state, cap): return all(not t or len(t) == cap and len(set(t)) == 1 for t in state)
class Pours:
    """Best-first search in small portions. Tubes with the same content are the same, whichever they are."""
    def __init__(self, state, cap, single=False, shut=()):
        self.cap, self.single, self.shut = cap, single, shut; self.n = itertools.count(); self.seen = {self.key(state)}; self.heap = [(0, 0, next(self.n), state, None)]; self.path = None; self.dead = False; self.best = None; self.done = 0
    def key(self, s): return tuple(sorted(t for i, t in enumerate(s) if i not in self.shut)) + tuple(s[i] for i in self.shut)
    def cost(self, s): return sum(1 + sum(a != b for a, b in zip(t, t[1:])) for t in s if t) - len({c for t in s for c in t})
    def work(self, n):
        """Look at n more positions. True once there is a way, or none at all."""
        for _ in range(n):
            if not self.heap: self.dead = True; return True
            f, g, _, s, back = heapq.heappop(self.heap); self.done += 1
            for a, A in enumerate(s):
                if not A or a in self.shut: continue
                same = len(set(A)) == 1; empty = False
                if same and len(A) == self.cap: continue
                for b, B in enumerate(s):
                    if b in self.shut or not B and (same or empty): continue
                    q = pour(s, a, b, self.cap, self.single)
                    if q is None: continue
                    empty |= not B; k = self.key(q)
                    if k in self.seen: continue
                    self.seen.add(k); link = ((a, b), back); h = self.cost(q)
                    if solved(q, self.cap): self.path = self.walk(link); return True
                    if self.best is None or h < self.best[0]: self.best = (h, link)
                    heapq.heappush(self.heap, (g + 1 + 2.5 * h, g + 1, next(self.n), q, link))
        return False
    @staticmethod
    def walk(link):
        out = []
        while link: out.append(link[0]); link = link[1]
        return out[::-1]

class Tubes(Desk):
    name = "tubes"
    def __init__(self, a): super().__init__(a); self.unit = None; self.cap = None; self.single = False; self.many = 3; self.put = False; self.fresh(); self.none = 0; self.colours = []
    def fresh(self): self.spots = None; self.plan = None; self.path = []; self.sent = None; self.shut = {}; self.bad = 0; self.clean = 0; self.odd = 0
    def marks(self): return [(x, y1, (0, 0, 255)) for x, y0, y1 in self.spots or ()]

    # -- the eye
    def blocks(self):
        """Even blocks that could be a piece in a tube: (middle x, top, width, height, colour)."""
        f = self.eye.full; H, W = f.shape[:2]; flat = (cv2.morphologyEx(f, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(2) < 22).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4); out = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if not (.012 * W < w < .16 * W and 8 <= h < .6 * H and a > .6 * w * h): continue
            c = np.median(f[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i], 0); out.append((x + w / 2, float(y), float(w), float(h), c))
        return out
    def tubes(self):
        """All tubes as (x, inner top, inner bottom), and the height of one piece."""
        all_ = self.blocks(); vivid = [b for b in all_ if b[4].max() - b[4].min() > 45]; best = None
        for b in vivid:                                                         # the width that most of the coloured blocks share
            like = [q for q in vivid if .7 < q[2] / b[2] < 1.12]; v = sum(q[3] for q in like) * b[2] ** .5
            if len(like) >= 2 and (best is None or v > best[0]): best = (v, like)
        if not best: return None
        w = max(q[2] for q in best[1]); near = lambda q: any(abs(q[0] - v[0]) < .3 * w for v in best[1]); f = self.eye.full; plain = [b for b in all_ if b[4].max() - b[4].min() <= 45 and .65 * w < b[2] < 1.15 * w]
        air = [b[4] for b in plain if not near(b)] + [np.median(f[:, :4].reshape(-1, 3), 0)]                                  # grey may be a colour as well, unless empty tubes or the page look like it
        best = best[0], best[1] + [b for b in plain if near(b) and all(np.abs(b[4] - a).max() > 24 for a in air) and any(abs(b[0] - v[0]) < .3 * w and min(abs(b[1] + b[3] - v[1]), abs(v[1] + v[3] - b[1])) < .2 * w for v in best[1])]
        stacks = []; wide = float(max(q[2] for q in best[1]))      # a line of light may cut a piece off
        for q in sorted(best[1], key=lambda q: q[1]):
            s = next((s for s in stacks if abs(s[-1][0] - q[0]) < .3 * wide and -4 < q[1] - s[-1][1] - s[-1][3] < .15 * wide), None)
            if s: s.append(q)
            else: stacks.append([q])
        tall = [((min(q[0] - q[2] / 2 for q in s) + max(q[0] + q[2] / 2 for q in s)) / 2, s[0][1], s[-1][1] + s[-1][3], s) for s in stacks]; full = max(t[2] - t[1] for t in tall)
        tall = [t for t in tall if t[2] - t[1] > .15 * full]; run = lambda t: next((r for r in self.runs(t[0], wide) if min(r[1], t[2]) - max(r[0], t[1]) > .6 * (t[2] - t[1])), None)
        whole = [(t, r) for t in tall if t[2] - t[1] > .95 * full for r in [run(t)] if r]
        if whole:                                                               # white water runs into a white wall: then the walls say where the tube ends
            up, long = float(np.median([t[1] - r[0] for t, r in whole])), float(np.median([r[1] - r[0] for t, r in whole])); fix = []
            for t in tall:
                r = run(t) if t[2] - t[1] < .95 * full else None
                fix.append((t[0], max(t[1], r[0] + up), r[0] + up + full, t[3]) if r and abs((r[1] - r[0]) / long - 1) < .1 else t)
            tall = fix
        rows = []
        for t in sorted(tall, key=lambda t: t[2]):
            if rows and abs(rows[-1][-1][2] - t[2]) < .2 * full: rows[-1].append(t)
            else: rows.append([t])
        if self.unit and .85 < full / (self.unit * self.cap) < 1.15: self.unit = full / self.cap      # another level may be drawn a little larger or smaller
        else:      # full tubes tell how high a tube is, single pieces how high a piece is
            hs = sorted(q[3] for q in best[1]); low = [h for h in hs if h > .12 * full]
            if not low: return None
            u = float(np.median([h for h in low if h < 1.35 * low[len(low) // 8]])); self.cap = max(2, round(full / (u * 1.02))); self.unit = full / self.cap
        rows = [r for r in ([t for t in r if t[2] - t[1] > .75 * self.unit and t[2] - self.cap * self.unit > -.1 * self.unit] for r in rows) if r]      # a coloured badge is no tube
        out = []; pitch = min([b[0] - a[0] for r in rows for r_ in [sorted(r)] for a, b in zip(r_, r_[1:])] or [0])
        for r in rows:
            r = sorted(r); y1 = float(np.median([t[2] for t in r])); y0 = y1 - self.cap * self.unit; xs = [t[0] for t in r]
            if pitch > 1.05 * wide:
                walls = [self.wall(x, wide, y0, y1) for x in xs]; ref = float(np.median(walls)); x = xs[0]
                for side in (-1, 1):
                    x = xs[0] if side < 0 else max(xs); k = 1
                    while k < 8 and wide / 2 < x + side * k * pitch < self.eye.W - wide / 2 and self.wall(x + side * k * pitch, wide, y0, y1) > .3 * ref: xs.append(x + side * k * pitch); k += 1
                for a, b in zip(sorted(xs), sorted(xs)[1:]):
                    for k in range(1, round((b - a) / pitch)):
                        if self.wall(a + k * pitch, wide, y0, y1) > .3 * ref: xs.append(a + k * pitch)
            out += [(x, y0, y1) for x in sorted(xs)]
        out += self.bare(out, wide, pitch)
        self.wide = wide; free = [f[int(y1 - .7 * self.unit):int(y1 - .3 * self.unit), int(x):int(x + .25 * wide)].reshape(-1, 3) for x, y0, y1 in out if not any(abs(q[0] - x) < .3 * wide and y0 - 5 < q[1] < y1 for q in best[1])]
        self.air = np.median(np.concatenate(free), 0) if free else None; return out
    def runs(self, x, w):
        """Stretches of the picture, from top to bottom, where two upright walls stand at a tube's width around x: (top, bottom)."""
        f = self.eye.full; W = f.shape[1]; m = None
        for side in (-1, 1):
            c = x + side * w / 2; q = f[:, int(max(0, c - .16 * w)):int(min(W, c + .16 * w + 2))].astype(np.int16)
            if q.shape[1] < 3: return []
            e = np.abs(np.diff(q, axis=1)).max(2).max(1); m = e if m is None else np.minimum(m, e)
        on = np.convolve(m > 28, np.ones(5) / 5, "same") > .5; d = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2])]
    def bare(self, known, wide, pitch):
        """Rows of empty tubes only, above or below the others: the same walls, of the same height."""
        if not known: return []
        x, y0, y1 = known[0]; own = [r for r in self.runs(x, wide) if min(r[1], y1) - max(r[0], y0) > .5 * (y1 - y0)]
        if not own: return []
        a, b = own[0]; step = (pitch or 1.2 * wide) / 2; out = []; xs = [k[0] for k in known]; mid = (min(xs) + max(xs)) / 2
        for i in range(-16, 17):
            c = mid + i * step
            if not wide / 2 < c < self.eye.W - wide / 2: continue
            for r in self.runs(c, wide):
                top = r[0] - a + y0
                if abs((r[1] - r[0]) / (b - a) - 1) < .08 and all(abs(c - k[0]) > .7 * wide or abs(top - k[1]) > .7 * (y1 - y0) for k in known + out): out.append((c, top, top + y1 - y0))
        return out
    def wall(self, x, w, y0, y1):
        """How clearly two upright walls stand at a tube's width around x."""
        g = self.eye.full; H, W = g.shape[:2]; a, b = int(max(0, y0 + .1 * (y1 - y0))), int(y1 - .15 * (y1 - y0)); out = []
        for side in (-1, 1):
            c = x + side * w / 2; q = g[a:b, int(max(0, c - .16 * w)):int(min(W, c + .16 * w + 2))].astype(np.int16)
            if q.shape[0] < 5 or q.shape[1] < 3: return 0.0
            out.append(float(np.percentile(np.abs(np.diff(q, axis=1)).max(2).max(1), 30)))
        return min(out)
    def read(self):
        """What is in every tube, bottom first. None if something is in the way."""
        f = self.eye.full; out = []; u = self.unit
        for x, y0, y1 in self.spots:
            t = []
            for i in range(self.cap):
                y = y1 - (i + .5) * u; q = f[int(y - .22 * u):int(y + .22 * u) + 1, int(x - .08 * self.wide):int(x + .3 * self.wide)].reshape(-1, 3)
                if not len(q): return None
                c = np.median(q, 0); even = float(np.abs(q - c).max(1).mean()); t.append((c, even))
            out.append(t)
        air = getattr(self, "air", None)
        if air is None:                                                         # what an empty place looks like: the commonest look above the pieces
            tops = [t[-1][0] for t in out if t[-1][0].max() - t[-1][0].min() < 45]
            if not tops: tops = [t[-1][0] for t in out][-1:]
            air = self.air = np.median(tops, 0)
        res = []
        for t in out:
            r = []; gone = False
            for c, even in t:
                if np.abs(c - air).max() < 22 or max(np.ptp(c), np.ptp(air)) < 30 and np.abs(c - air).max() < 45: gone = True; continue      # a shine on an empty tube
                if gone or even > 24: return None
                k = next((k for k, o in enumerate(self.colours) if np.abs(o - c).max() < 26), None)
                if k is None: k = len(self.colours); self.colours.append(c)
                r.append(k)
            res.append(tuple(r))
        return tuple(res)

    # -- the hand
    def play(self):
        if not self.calm and not (self.sent and self.spots and self.read() == self.sent[2]): return None      # done as planned: no need to wait for sparkles
        if self.spots is None:
            self.air = None; self.spots = self.tubes()
            if not self.spots or len(self.spots) < 3: self.spots = None; self.none += 1; self.why = "looking for the tubes"; return self.onward("no tubes in sight") if self.none > 2 else None
            self.count(); self.tops = [self.top(k) for k in range(len(self.spots))]
        s = self.read()
        if s is None or not self.fair(s):
            self.odd += 1; self.why = "the tubes are not clear"
            if self.sent and self.odd > 1 and solved(self.sent[2], self.cap): self.fresh(); self.colours = []; return self.onward("all sorted")
            if self.odd > 3: self.fresh(); self.none += 1; return self.onward("the tubes are not clear") if self.none > 1 else None
            return None
        self.odd = self.none = 0
        if solved(s, self.cap):
            self.clean += 1; self.why = "all sorted"; self.path = []; self.plan = None
            if self.clean > 2: self.colours = []; self.spots = None; self.sent = None; self.shut = {}; return self.onward("all sorted")
            return None
        self.clean = 0
        if self.sent and s != self.sent[2]:
            k = self.lifted()
            if k is not None and not self.put: self.put = True; self.path = []; self.plan = None; self.many = 1; self.sent = None; self.why = f"putting {k + 1} down"; x, y0, y1 = self.spots[k]; return self.go(self.prog().click(x, (y0 + 2 * y1) / 3).hold((), 50, (3, 3)))
        self.put = False
        if self.sent:
            was, moves, hope, ways = self.sent; self.sent = None; move = moves[0]
            if s != hope and len(moves) > 1: self.many = 1; self.turn = 0; self.path = []; self.plan = None; self.led()      # it does one pour at a time
            elif s == was:
                self.bad += 1; self.path = []; self.plan = None
                if self.bad > 1: [self.shut.__setitem__(k, sum(len(set(q)) == 1 for q in s)) for k in (move if self.bad > 2 else move[:1])]      # it will not pour: locked, perhaps
                if self.bad > 6: self.fresh(); return self.onward("nothing pours")
            else:
                self.bad = 0; self.led()
                if s != hope:
                    self.path = []; self.plan = None
                    if pour(was, *move, self.cap, True) == s and pour(was, *move, self.cap, False) != s: self.single = True
        ones = sum(len(set(q)) == 1 for q in s); self.shut = {k: v for k, v in self.shut.items() if v >= ones}      # more finished tubes may open a lock
        if not self.path:
            if self.plan is None: self.plan = Pours(s, self.cap, self.single, tuple(sorted(self.shut))); self.turn = 0
            self.turn += 1
            if not self.plan.work(260) and self.turn < 60: self.why = f"planning, {self.plan.done} positions"; return None
            if self.plan.path: self.path = self.plan.path
            elif self.shut: self.path = Pours.walk(self.plan.best[1])[:1] if self.plan.best else []; self.shut = {} if not self.path else self.shut
            elif self.plan.best: self.path = Pours.walk(self.plan.best[1])
            self.plan = None
            if not self.path: self.fresh(); return self.restart()
        moves, ways, hope, p = [], [], s, self.prog(); at = lambda k: (self.spots[k][0], (self.spots[k][1] + 2 * self.spots[k][2]) / 3)
        while self.path and len(moves) < self.many and not {*self.path[0]} & {k for m in moves for k in m}:      # pours that do not touch each other can run at the same time
            a, b = self.path[0]; q = pour(hope, a, b, self.cap, self.single)
            if q is None: break
            self.path.pop(0)
            if moves: ways.append(hope)
            hope = q; moves.append((a, b))
            if "drag" in self.b.point and "click" not in self.b.point: p.drag(at(a), at(b), 300)
            else: p.click(*at(a)).click(*at(b))
        if not moves: self.path = []; return None
        p.hold((), 50, (3, 3)); self.sent = (s, moves, hope, ways); self.why = f"{', '.join(f'{a + 1} into {b + 1}' for a, b in moves)}, {len(self.path)} more"; return self.go(p)
    def count(self):
        """How many pieces fill a tube? If the colours do not come out even, one more or one less may be right."""
        n, high = self.cap, self.unit * self.cap
        for c in (n, n - 1, n + 1):
            if c < 2: continue
            self.cap, self.unit, self.colours = c, high / c, []; s = self.read()
            if s and self.fair(s) and any(s): return
        self.cap, self.unit, self.colours = n, high / n, []
    def top(self, k):
        x, y0, y1 = self.spots[k]; r = [q for q in self.runs(x, self.wide) if min(q[1], y1) - max(q[0], y0) > .5 * (y1 - y0)]; return r[0][0] if r else None
    def lifted(self):
        """The tube we hold: it stands higher than at the beginning of the level."""
        for k, t in enumerate(self.tops):
            now = self.top(k)
            if t is not None and now is not None and .02 < (t - now) / (self.unit * self.cap) < .4: return k
        return None
    def fair(self, s):
        """Every colour fills a whole number of tubes, or we have misread something."""
        n = {}
        for t in s:
            for c in t: n[c] = n.get(c, 0) + 1
        return bool(n) and all(v % self.cap == 0 for v in n.values())
    def restart(self):
        """No way out: start this level again."""
        for n in ("Restart", "Reset", "Undo", "Retry"):
            q = self.find(n)
            if q: self.why = f"stuck: {n}"; return self.go(self.prog().click(*q[1:]), .5)
        k = next((k for g, k in self.b.again if g == "key"), None); self.why = "stuck"; return self.go(self.prog().tap(k), .5) if k else self.onward("stuck")
