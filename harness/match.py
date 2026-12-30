"""Boards of coloured pieces: swap two neighbours, click a group, or shoot a ball at a cluster.

One pair of eyes for all of them (Board): it finds the lattice the pieces sit on, straight or shifted every other row, and
sorts the pieces by look. What a click does comes from the brief and is checked against what the board then does."""
import re, cv2, numpy as np
import labels, popplan, puzzles, spin
from skills import Skill

def boxes(mask, lo, hi):
    n, _, st, ce = cv2.connectedComponentsWithStats(mask, connectivity=4)
    s = st[1:]; w, h, a = s[:, 2], s[:, 3], s[:, 4]
    ok = (w >= lo) & (h >= lo) & (w <= hi) & (h <= hi) & (w < 1.7 * h) & (h < 1.7 * w) & (a > .4 * w * h)
    s = s[ok].astype(float); return np.stack([s[:, 0] + (s[:, 2] - 1) / 2, s[:, 1] + (s[:, 3] - 1) / 2, s[:, 2], s[:, 3]], 1)

def lattice(b):
    """The regular pattern that most of these boxes sit on: (score, x0, y0, px, py, shift, rows, cols, size, cells) or None. shift is the
    sideways step of every other row as a share of px: 0 for a square grid, about .5 for packed balls."""
    if len(b) < 8: return None
    s = np.sqrt(b[:, 2] * b[:, 3]); best = None; order = np.sort(s)
    lo = max(order, key=lambda v: ((order >= v) & (order <= v * 1.3)).sum()); b = b[(s >= lo) & (s <= lo * 1.3)]; size = float(np.median(np.sqrt(b[:, 2] * b[:, 3])))
    if len(b) < 8: return None
    x, y = b[:, 0], b[:, 1]; dx = x[None] - x[:, None]; dy = y[None] - y[:, None]
    near = np.where((np.abs(dy) < .25 * size) & (dx > .6 * size), dx, 1e9).min(1); near = near[near < 2.6 * size]
    if len(near) < 4: return None
    px = np.sort(near)[len(near) // 3]; px = float(np.median(near[np.abs(near - px) < .15 * px]))
    ys = np.sort(y); cuts = np.split(ys, np.where(np.diff(ys) > .3 * size)[0] + 1); lines = np.array([c.mean() for c in cuts if len(c) >= 2])
    if len(lines) < 3: return None
    gap = np.diff(lines); gap = gap[gap < 2.2 * size]
    if len(gap) < 2: return None
    py = float(np.median(gap[gap < 1.3 * gap.min()]))
    if not (.6 < px / py < 1.7): return None
    for _ in range(2):                                             # line up, then measure the steps again over the whole width
        ph = lambda v, p: float(np.angle(np.exp(2j * np.pi * v / p).mean()) / (2 * np.pi) * p)
        y0 = ph(y, py); r = np.round((y - y0) / py)
        if np.ptp(r) >= 2: py, y0 = (float(q) for q in np.polyfit(r, y, 1)); r = np.round((y - y0) / py)
        e, o = r % 2 == 0, r % 2 == 1
        if not e.any() or not o.any(): return None
        a0, a1 = ph(x[e], px), ph(x[o], px); shift = ((a1 - a0) / px) % 1; shift = .5 if .3 < shift < .7 else 0.0
        x0 = ph(x - np.where(o, shift * px, 0), px); q = x - x0 - np.where(o, shift * px, 0); c = np.round(q / px)
        if np.ptp(c) >= 2: k, m = np.polyfit(c, x - np.where(o, shift * px, 0), 1); px, x0 = float(k), float(m)
        c = np.round((x - x0 - np.where(o, shift * px, 0)) / px)
    fit = (np.abs(x - x0 - np.where(o, shift * px, 0) - c * px) < .16 * px) & (np.abs(y - y0 - r * py) < .16 * py)
    if fit.sum() < 8 or fit.mean() < .5: return None
    c, r = c[fit].astype(int), r[fit].astype(int)
    keepr = [v for v in range(r.min(), r.max() + 1) if (r == v).sum() >= 2]; keepc = [v for v in range(c.min(), c.max() + 1) if (c == v).sum() >= 1 + (len(keepr) > 4)]
    if len(keepr) < 3 or len(keepc) < 3: return None
    r0, c0, R, C = keepr[0], keepc[0], keepr[-1] - keepr[0] + 1, keepc[-1] - keepc[0] + 1
    n = len({(i, j) for i, j in zip(r, c) if r0 <= i < r0 + R and c0 <= j < c0 + C})
    if shift and r0 % 2: x0 += shift * px; shift = -shift
    return n * (n / (R * C)) ** .5, x0 + c0 * px, y0 + r0 * py, px, py, shift, R, C, size, {(int(i - r0), int(j - c0)) for i, j in zip(r, c) if r0 <= i < r0 + R and c0 <= j < c0 + C}

class Board:
    """Finds the lattice and reads it. grid[r, c] is the number of a look, or -1 when a cell looks like nothing seen before."""
    SAME = 8.0
    def __init__(self): self.at = None; self.looks = np.zeros((0, 48), np.float32); self.fresh = {}; self.part = 0; self.best = None; self.like = np.zeros(0, int); self.merge = False; self.hold = 1

    @staticmethod
    def masks(im, ways=(0, 1, 2, 3, 4)):
        """Ways to cut a picture into pieces: flat patches, what differs from one of the three commonest colours, and outlines filled in."""
        g = cv2.morphologyEx(im, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(2) if 0 in ways or 4 in ways else None
        if 0 in ways: yield (g < 24).astype(np.uint8)
        if ways != (0,):
            q = im.reshape(-1, 3) >> 4; n = np.bincount((q[:, 0].astype(np.int32) << 8) | (q[:, 1].astype(np.int32) << 4) | q[:, 2], minlength=4096); top = np.argsort(-n, kind="stable")[:3]
            for w in ways:
                if 1 <= w <= 3: m = int(top[w - 1]); bg = np.array([(m >> 8 & 15) * 16 + 8, (m >> 4 & 15) * 16 + 8, (m & 15) * 16 + 8], np.uint8); yield (cv2.absdiff(im, np.full_like(im, bg)).max(2) > 34).astype(np.uint8)
        if 4 in ways:
            e = cv2.morphologyEx((g > 40).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); cs, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            yield cv2.drawContours(np.zeros_like(e), cs, -1, 1, -1)
        if 5 in ways:                                                 # strong colours on a pale picture, and what differs from its surroundings: for shaded pieces on a painted background
            v = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1]; v = cv2.absdiff(v, np.full_like(v, int(np.median(v)))); yield (v > 90).astype(np.uint8); yield (v > 50).astype(np.uint8)
            yield (cv2.absdiff(im, cv2.blur(im, (61, 61))).max(2) > 60).astype(np.uint8)

    def find(self, full):
        """Keeps the cut that makes the largest, fullest lattice. The work is shared between three pictures, unless an early one
        already shows a board without a hole. If all three find nothing, a fourth tries other cuts."""
        k = max(1.0, full.shape[1] / 800); im = cv2.resize(full, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else full
        hi = min(im.shape[:2]) / 4; best = self.best if self.part else None
        for m in self.masks(im, ((0,), (1, 2), (3, 4), (5,))[self.part]):
            for e in (0, 1, 3, 5):
                f = lattice(boxes(cv2.erode(m, np.ones((2 * e + 1, 2 * e + 1), np.uint8)) if e else m, 9, hi))
                if f and (best is None or f[0] > best[0] * 1.05): best = f
        self.best = best; self.part = (self.part + 1) % (4 if best is None or self.part == 3 else 3)
        if best is None or self.part and not (best[6] * best[7] >= 36 and best[0] > .94 * best[6] * best[7]): return False
        self.part = 0
        s, x0, y0, px, py, sh, R, C, size, self.cells = best; new = (x0 * k, y0 * k, px * k, py * k, sh, R, C)
        self.at = new; self.size = size * k; self.fresh = {}; return True

    def xy(self, r, c): x0, y0, px, py, sh, _, _ = self.at; return x0 + (c + (sh if r % 2 else 0)) * px, y0 + r * py

    def patches(self, full, R=None, C=None):
        """A small colour picture of the middle of every cell."""
        x0, y0, px, py, sh, R0, C0 = self.at; R, C = R or R0, C or C0; out = np.zeros((R, C, 4, 4, 3), np.float32)
        for r in range(R):
            M = np.float32([[px * .62 / 4, 0, x0 + (sh * px if r % 2 else 0)], [0, py * .62 / 4, y0 + r * py]])
            for c in range(C):
                x, y = M[0, 2] + c * px, M[1, 2]; a, b = px * .31, py * .31
                p = full[max(0, int(y - b)):int(y + b) + 1, max(0, int(x - a)):int(x + a) + 1]
                if p.size: out[r, c] = cv2.resize(p, (4, 4), interpolation=cv2.INTER_AREA)
        return out

    def read(self, full, learn=True):
        p = self.patches(full); R, C = p.shape[:2]; d = self.code(p); g = self.sort(d)
        if learn and (g < 0).any():                                 # a look is learnt when it holds still: two pictures at first, longer once the board is known (flashes and bars drawn over a line are no pieces)
            new = {}
            for i in np.where(g < 0)[0]:
                old, n = self.fresh.get(int(i), (None, 0)); n = n + 1 if old is not None and np.abs(old - d[i]).mean() < 3 else 0; new[int(i)] = d[i], n
                if g[i] < 0 and n >= self.hold and len(self.looks) < 40: self.learn(d[i]); g = self.sort(d)
            self.fresh = {i: q for i, q in new.items() if g[i] < 0}
        else: self.fresh = {}
        self.raw = d; return g.reshape(R, C)

    def learn(self, d):
        """With merge set, a look that is clearly nearest to one known piece is that piece on another background."""
        n = len(self.looks); to = n
        if self.merge and n > 2:
            e = np.abs(self.looks - d).mean(1); j = int(e.argmin()); rest = e[self.like != self.like[j]]
            if e[j] < 22 and len(rest) and rest.min() > 1.7 * e[j]: to = int(self.like[j])
        self.looks = np.vstack([self.looks, d[None]]); self.like = np.append(self.like, to)
    def grow(self, full):
        """Adds rows and columns at the edges that the search missed but that hold pieces we know."""
        H, W = full.shape[:2]
        for _ in range(3):
            x0, y0, px, py, sh, R, C = old = self.at; more = False
            for x, y, r, c, cut in ((x0 - px, y0, R, C + 1, np.s_[:, 0]), (x0, y0, R, C + 1, np.s_[:, -1]), (x0, y0 - py, R + 1, C, np.s_[0]), (x0, y0, R + 1, C, np.s_[-1])):
                if sh or x < .3 * px or y < .3 * py or x + (c - .7) * px > W or y + (r - .7) * py > H: continue
                self.at = (x, y, px, py, sh, r, c); g = self.sort(self.code(self.patches(full))).reshape(r, c)
                if (g[cut] >= 0).mean() >= .6 and len(np.unique(g[cut])) > 1: more = True; break
                self.at = old
            if not more: return

    @staticmethod
    def code(p): return (cv2.cvtColor(p.reshape(-1, 4, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32) * np.float32([1, 1.2, 1.2])).reshape(-1, 48)
    def spot(self, full, x, y):
        """The look of a piece that is not on the lattice."""
        a, b = self.at[2] * .31, self.at[3] * .31; p = full[max(0, int(y - b)):int(y + b) + 1, max(0, int(x - a)):int(x + a) + 1]
        return int(self.sort(self.code(cv2.resize(p, (4, 4), interpolation=cv2.INTER_AREA)))[0]) if p.size else -1

    def sort(self, d):
        if not len(self.looks): return np.full(len(d), -1)
        e = np.abs(d[:, None] - self.looks[None]).mean(2); j = e.argmin(1); return np.where(e[np.arange(len(d)), j] < self.SAME, self.like[j], -1)

def pieces(a):
    """Which skill the brief describes: these three with the mouse, or blocks that fall."""
    t = a.brief.text.lower()
    if not a.brief.mouse: return spin.Spin(a) if re.search(r"\b(?:turn|rotat|spin)\w*\b.{0,30}\b(?:hexagon|octagon|pentagon|wheel|ring|cent(?:er|re))\b", t) else __import__("stack").Falling(a)
    if re.search(r"\b(?:shoot|fire|launch|aim)\w*\b", t) and re.search(r"\b(?:bubbles?|balls?|orbs?|marbles?)\b", t): return Shots(a)
    if re.search(r"\b(?:swap|switch|exchange|trade)\w*\b", t): return Swaps(a)
    return Groups(a)

class Pieces(Skill):
    """What the three have in common: finding the board, knowing when it is still, and starting again when no move is left."""
    own_start = True; name = "pieces"; GROW = True
    def __init__(self, a): super().__init__(a); self.b_ = Board(); self.reset(); self.since = None; self.good = None; self.doors = []; self.asked = -9.0; self.blind = self.grown = self.young = self.rounds = self.dim = 0; self.vivid = None; self.names = labels.names(self.b.text)
    def reset(self): self.old = self.grid = None; self.sent = self.ready = -9.0; self.hope = None
    def marks(self):
        if self.b_.at is None: return []
        cs = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 220, 220), (200, 0, 200), (200, 200, 0), (120, 120, 120), (0, 120, 255)]
        return [(*self.b_.xy(r, c), cs[v % 8] if v >= 0 else (255, 255, 255)) for r, row in enumerate(self.grid if self.grid is not None else []) for c, v in enumerate(row)]
    def park(self):
        """Somewhere off the board, so that nothing is lit up under the mouse."""
        x0, y0, px, py, _, R, C = self.b_.at; e = self.eye; x1, y1 = x0 + (C - .5) * px, y0 + (R - .5) * py; xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        gap = [(x0 - px / 2, (x0 - px / 2) / 2, ym), (e.W - x1, (x1 + e.W) / 2, ym), (y0 - py / 2, xm, (y0 - py / 2) / 2), (e.H - y1, xm, (y1 + e.H) / 2)]; g = max(gap); return g[1], g[2]
    def look(self):
        """The board now, and whether it holds still. None while there is no board."""
        b, e = self.b_, self.eye
        if b.at is None:
            if not b.find(e.full): return None, False
            self.found(); self.grown = 0; b.hold = 1
        if self.veiled(): return (self.grid if self.grid is not None else np.zeros((1, 1), int)), False
        g = b.read(e.full)
        if not self.grown:                                                       # the first time we know the pieces: is there more of the board?
            self.young += 1
            if self.young > 25: self.young = 0; b.at = None; return None, False   # it never became clear: look again
            if (g >= 0).mean() < .9: return g, False
            if self.GROW: b.grow(e.full)
            self.young = 0; self.grown = 1; g = b.read(e.full); b.hold = self.HOLD
        self.old, self.grid = self.grid, g; still = self.old is not None and self.old.shape == g.shape and bool((self.old == g).all())
        return g, still
    def found(self): pass
    SHEET = False; HOLD = 1
    def contrast(self):
        """How much the cells differ from each other. A half transparent sheet over the board ("Game over") makes it drop."""
        x0, y0, px, py, sh, R, C = self.b_.at; im = self.eye.full; r, c = np.mgrid[0:R, 0:C]; x = np.clip(x0 + (c + sh * (r % 2)) * px, 0, im.shape[1] - 1).astype(int); y = np.clip(y0 + r * py, 0, im.shape[0] - 1).astype(int)
        return float(im[y, x].reshape(-1, 3).astype(float).std(0).sum())
    def veiled(self): self.dim = self.dim + 1 if self.SHEET and self.vivid and self.contrast() < .62 * self.vivid else 0; return self.dim > 0
    def again(self, why):
        """No move left: press what could start a new game, one thing at a time, and watch whether the board comes back."""
        e, t = self.eye, self.eye.t
        if t < self.asked + 1.2: return None
        self.asked = t; self.why = why
        if not self.doors:
            self.rounds += 1; x0, y0, px, py, _, R, C = self.b_.at or (e.W / 2, e.H / 2, 1, 1, 0, 1, 1); mid = (x0 + (C - 1) / 2 * px, y0 + (R - 1) / 2 * py)
            spots = [s for s in e.buttons()] + self.bars(); inside = [s for s in spots if abs(s[0] - mid[0]) < C * px / 2 and abs(s[1] - mid[1]) < R * py / 2]
            out = [s for s in spots if s not in inside]; keys = [("key", k) for k in self.b.start[:1]]; like = labels.best(e.full, spots, self.names) if self.names else {}
            sure = []
            for s in sorted((s for s in like if like[s] > .62), key=lambda s: (s not in inside, -like[s])):      # a panel over the board comes first: what lies beside it may be out of reach
                if all(abs(s[0] - q[0]) + abs(s[1] - q[1]) > 24 for q in sure): sure.append(s)
            if sure: self.doors = keys + sure[:3] + [mid]                          # the brief names a button and here it is: leave all others alone, they may do anything
            elif self.names: near = sorted((s for s in like if like[s] > (.42 if self.rounds < 3 else .25)), key=lambda s: -like[s])[:2]; self.doors = keys + near + [s for s in inside[:3] if s not in near] + [mid]
            else: self.doors = ([self.good] if self.good else []) + keys + inside[:3] + [mid] + out[:7]
        d = self.doors.pop(0); self.trying = d; self.reset(); p = self.prog()
        return p.tap(d[1]) if d[0] == "key" else p.click(*d).hold((), 50, self.park() if self.b_.at else d)
    def bars(self):
        """Thin bars along the edge of the board: some games keep their buttons there."""
        if self.b_.at is None: return []
        im = self.eye.full; x0, y0, px, py, _, R, C = self.b_.at; g = cv2.morphologyEx(im, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)).max(2); m = (g < 14).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4); out = []
        for x, y, w, h, a in st[1:]:
            if 1.5 * h < w < C * px * .7 and .4 * py < h < 2.5 * py and w > 1.5 * px and a > .35 * w * h: out.append((x + w / 2, y + h / 2))
        return sorted(out, key=lambda s: (round(s[1] / 20), s[0]))[:6]
    def step(self):
        self.a.still_since = self.alive = self.eye.t; g, still = self.look()
        if g is None:
            self.blind += 1; self.why = "looking for the board"
            if self.blind > 7: return self.again("no board in sight: try the buttons")       # there may be a menu in front of it
            return None
        self.blind = 0; return self.play(g, still)
    def lost(self, bad):
        """The board has not made sense for a while: look for it again."""
        self.odd = getattr(self, "odd", 0) + 1 if bad else 0
        if self.odd > 12: self.odd = 0; self.b_.at = None; self.reset(); return True
        return False

class Swaps(Pieces):
    """Swap two neighbours to make lines. Every swap is played through in the head, chains included. A swap that leaves more
    swaps for later is worth more, because these games end when none is left."""
    name = "swaps"; SHEET = True; HOLD = 5
    def __init__(self, a):
        super().__init__(a); self.b_.merge = True; t = self.b.text.lower(); self.drag = bool(re.search(r"\bdrags?\b|\bswipe", t)); self.fails = self.duds = 0; self.never = {}; self.changed = 0.0
        self.short = bool(re.search(r"\b\d+ (?:moves|swaps|turns)\b|\blimited (?:number of )?(?:moves|swaps)\b", t))     # a game of so many moves cannot run dry
    @staticmethod
    def runs(B):
        """Cells in lines of three or more, and what the lines are worth."""
        R, C = B.shape; hit = np.zeros((R, C), bool); worth = 0.0
        for A, H in ((B, hit), (B.T, hit.T)):
            same = (A[:, 1:] == A[:, :-1]) & (A[:, 1:] >= 0)
            for i in np.where((same[:, 1:] & same[:, :-1]).any(1))[0]:
                j, row, n = 0, same[i], same.shape[1]
                while j < n:
                    k = j
                    while k < n and row[k]: k += 1
                    if k - j >= 2: H[i, j:k + 1] = True; worth += (k - j - 1) * (1 + .15 * (k - j - 2))
                    j = k + 1
        return hit, worth
    @classmethod
    def settle(cls, B):
        """Clear, drop, repeat. What comes in from the top is unknown, so each new cell matches nothing."""
        B = B.copy(); total = 0.0; free = -2; k = 0
        while True:
            hit, w = cls.runs(B)
            if not w: return B, total
            total += w * (1 + .1 * k); k += 1
            for c in np.where(hit.any(0))[0]:
                keep = B[~hit[:, c], c]; n = len(B) - len(keep); B[:, c] = np.concatenate([np.arange(free, free - n, -1), keep]); free -= n
    @staticmethod
    def legal(B):
        """Swaps that make a line, as (r, c, r2, c2)."""
        R, C = B.shape; P = np.full((R + 6, C + 6), -99); P[3:-3, 3:-3] = np.where(B >= 0, B, -99); out = []
        def lines(dr, dc):
            """for every cell and its neighbour at (dr, dc): does the cell's piece make a line on the neighbour's place?"""
            v = P[3:-3, 3:-3]; at = lambda a, b: P[3 + a:3 + a + R, 3 + b:3 + b + C] == v; ok = np.zeros((R, C), bool); s = (dc, dr)
            ok |= at(2 * dr, 2 * dc) & at(3 * dr, 3 * dc)
            for a, b in ((-2, -1), (-1, 1), (1, 2)): ok |= at(dr + a * s[0], dc + a * s[1]) & at(dr + b * s[0], dc + b * s[1])
            return ok & (v >= 0)
        for dr, dc in ((0, 1), (1, 0)):
            f, b = lines(dr, dc), lines(-dr, -dc)
            for r, c in zip(*np.where(f[:R - dr, :C - dc] | b[dr:, dc:])):
                if B[r, c] != B[r + dr, c + dc] and B[r, c] >= 0 and B[r + dr, c + dc] >= 0: out.append((int(r), int(c), int(r + dr), int(c + dc)))
        return out
    LEFT = (9.0, 1.5, .6, .15)                                                  # what it costs to leave 0, 1, 2 or 3 swaps
    def after(self, B, m):
        """The board after a swap, what the swap is worth, and the swaps that are left."""
        D = B.copy(); r, c, r2, c2 = m; D[r, c], D[r2, c2] = D[r2, c2], D[r, c]; D, p = self.settle(D); L = self.legal(D); n = len(L); w = .1 if self.short else 1.5
        return p + w * min(n, 8) - (w / 1.5 * self.LEFT[n] if n < 4 else 0), D, L
    def choose(self, B, ban=()):
        """The best swap as (value, swap, board): four promising ones are followed one swap further."""
        first = sorted(((*self.after(B, m), m) for m in self.legal(B) if m not in ban), key=lambda q: -q[0])[:int(self.WIDTH) if self.short else 4]; w = self.NEXT if self.short else .5
        return max(((v + w * max((self.after(D, q)[0] for q in L[:14]), default=0), m, D) for v, D, L, m in first), key=lambda q: q[0], default=None)
    WIDTH, NEXT = 14, .8                                                        # for a game of so many moves
    def play(self, g, still):
        t = self.eye.t
        if self.dim: return self.again("something lies over the board: start again") if self.dim > 2 and t > self.sent + 1 else None
        known = g >= 0
        if self.lost(known.mean() < .7): return None
        if t < self.ready: return None                                           # the hand is still moving
        if not still: self.changed = t
        calm = known.all() and not self.runs(g)[1]; rest = t - self.changed > .95       # a line still on the board is about to go
        if self.hope is not None:                                                # did the last swap do anything?
            was, m = self.hope
            if not (rest or calm): return None
            if (was == g).all():
                if t < self.sent + 1.3: self.why = "waiting for the swap"; return None
                self.never[m] = self.never.get(m, 0) + 1; self.fails += 1; self.duds += 1
                if self.fails >= 2: self.drag = not self.drag; self.fails = 0; self.never = {}
            else:
                self.never = {}; self.fails = self.duds = self.rounds = 0
                if getattr(self, "trying", None): self.good, self.trying, self.doors = self.trying, None, []
            self.hope = None
            if self.duds > 5: self.duds = 3; return self.again("no swap does anything: start again")
        if not (calm or rest and known.mean() > .8): return None
        best = self.choose(g, {m for m, n in self.never.items() if n > 1})
        if best is None:
            if self.never: self.never = {}; return None
            if not still or t < self.sent + 2: return None                       # some games shuffle by themselves
            return self.again("no swap left: start again")
        if calm and not self.duds: v = self.contrast(); self.vivid = v if self.vivid is None else .8 * self.vivid + .2 * v
        r, c, r2, c2 = best[1]; a, b = self.b_.xy(r, c), self.b_.xy(r2, c2); self.why = f"swap {best[1]} worth {best[0]:.1f}"; self.sent = t; self.hope = (g.copy(), best[1]); p = self.prog()
        if self.drag: p.hold((), 50, a).hold((), 50, a, "left").hold((), 50, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), "left").hold((), 50, b, "left").hold((), 50, b)
        else: p.click(*a).click(*b)
        self.ready = t + .19 + p.ms / 1000; return p

class Groups(Pieces):
    """Click a group of touching pieces of one colour. The whole game is planned ahead, and the plan improves while it is played."""
    name = "groups"; TRIES = 60
    def __init__(self, a):
        super().__init__(a); t = self.b.text.lower(); self.plan = None; self.kinds = None; self.twice = False; self.fails = 0; self.void = set(); self.close = True; self.least = 3 if re.search(r"\b(?:three|3) or more\b", t) and not re.search(r"\b(?:two|2) or more\b", t) else 2; self.refill = False
        m = re.search(r"\bn ?[-–] ?([12])\)?", t); k = int(m[1]) if m else 1; self.worth = lambda n: (n - k) ** 2
        m = re.search(r"clear\w* (?:the |all |every)[^.]*?\b(\d{2,5})\b", t); self.bonus = float(m[1]) if m else 200.0; self.games = 0; self.sum = self.top = 0.0; self.refused = None; self.pick = bool(re.search(r"\bbest (?:game|board|round|run)\b|\bone game\b", t))
    def columns(self, g):
        """The board as columns from the bottom up, or None when it is not a pile of pieces standing on the floor."""
        out = []
        for c in range(g.shape[1]):
            col = [int(v) for v in g[::-1, c]]; n = next((i for i, v in enumerate(col) if v in self.void), len(col))
            if any(v not in self.void for v in col[n:]) or any(v < 0 for v in col[:n]): return None
            out.append(col[:n])
        while out and not out[-1]: out.pop()
        return out
    def play(self, g, still):
        t = self.eye.t
        if self.plan and t < self.sent + .39: self.plan.think(self.TRIES); return None
        quick = self.hope is not None and not (g < 0).any() and self.kinds is not None and self.columns(g) == self.hope[1]      # just what we expected: no need to wait
        if not (still or quick) or (g < 0).any():
            if self.plan: self.plan.think(self.TRIES)
            self.lost((g < 0).mean() > .3); return None
        if self.kinds is None: self.kinds = {int(v) for v in np.unique(g)}        # the first full board shows every colour there is
        self.void |= {int(v) for v in np.unique(g)} - self.kinds                 # whatever turns up later is an empty place
        B = self.columns(g)
        if B is None: self.why = "the pieces do not stand on the floor"; self.lost(True); return None
        want = self.hope
        if want is not None:
            before, after, m = want
            if B == before:                                                      # nothing happened
                if t < self.sent + 1.2: self.plan.think(self.TRIES); return None
                self.fails += 1; self.twice = self.fails % 2 == 1; self.sent = t
                return self.click(g, m) if self.fails < 6 else self.drop()
            elif B == after: self.fails = 0; self.hope = None
            else:                                                                 # it fell another way than expected, or new pieces came in
                self.refill = sum(map(len, B)) > sum(map(len, after)); self.close = self.close and all(B); self.plan = self.hope = None
        if not popplan.groups(B, self.least):
            self.plan = None
            if t < self.sent + 1.4: return None
            return self.again("no group left: start again")
        if self.plan is None or self.plan.states[0] != B:
            if getattr(self, "trying", None): self.good, self.trying, self.doors = self.trying, None, []
            self.plan = popplan.Plan(B, self.worth, self.bonus, self.close, self.games, self.least); self.games += 1; self.sum = 0.0
            n = sum(map(len, B)); self.until = t + min(6.0, self.a.length / 30) * min(1.0, n / 150) * (not self.refill)
        self.plan.think(self.TRIES)
        if t < self.until or not self.plan.moves: self.why = f"planning: {self.plan.total:.0f} points in {len(self.plan.moves)} moves"; return None
        if self.pick and self.good and not self.sum and self.plan.total < self.top and B != self.refused and t < self.a.length - 40:      # only the best game counts, and this one will not be it
            self.plan = None; self.refused = B; return self.again("deal again")
        cells = popplan.flood(self.plan.states[0], *self.plan.moves[0]); before = self.plan.states[0]; left = self.plan.total; c, r = self.plan.step(); after = self.plan.states[0]; self.sum += self.worth(len(cells)) + (0 if any(after) else self.bonus); self.top = max(self.top, self.sum)
        self.sent = t; self.hope = (before, after, (r, c)); self.why = f"take {len(cells)}, {left:.0f} points to come"; return self.click(g, (r, c))
    def drop(self): self.plan = self.hope = None; self.fails = 0; return None
    def click(self, g, m):
        x, y = self.b_.xy(g.shape[0] - 1 - m[0], m[1]); p = self.prog().hold((), 50, (x, y)).hold((), 50, (x, y), "left").hold((), 50, (x, y))
        if self.twice: p.hold((), 50, (x, y), "left").hold((), 50, (x, y))
        return p.hold((), 50, self.park())

class Shots(Pieces):
    """Aim and fire coloured balls. Every angle is followed in the head, walls included, to the place where the ball would stick;
    then the best place wins: groups of three or more, whatever hangs from them, and otherwise a neighbour of the same colour."""
    name = "shots"; GROW = False; STOCK = 30
    def __init__(self, a):
        super().__init__(a); self.kinds = None; self.gun = None; self.calm = 0; self.reach = 1.0; self.none = 0; self.then_F = None
        self.linger = bool(re.search(r"over when[^.]*\b(?:all gone|all cleared|none (?:is|are) left|(?:is|are) cleared|no \w+ (?:is|are) left)", self.b.text.lower()))      # an empty board ends the game, so do not hurry there
    def found(self):
        x0, y0, px, py, sh, R, C = self.b_.at; self.top = max(r for r, c in self.b_.cells); self.b_.at = (x0, y0, px, py, sh, max(R, int((self.eye.H - y0) / py + .5)), C); self.near = {}; self.kinds = self.gun = None
        xs = [self.b_.xy(r, c)[0] for r, c in self.b_.cells]; self.walls = min(xs), max(xs)
    def flip(self):
        """A new row at the top can turn the shifted rows into the straight ones."""
        x0, y0, px, py, sh, R, C = self.b_.at
        if not sh: return False
        old = self.b_.at; was = (self.b_.read(self.eye.full, False)[:self.field] < 0).sum(); self.b_.at = (x0 + sh * px, y0, px, py, -sh, R, C); now = (self.b_.read(self.eye.full, False)[:self.field] < 0).sum()
        if now < was: self.near = {}; return True
        self.b_.at = old; return False
    def balls(self):
        """Balls below the pack: the one in the gun and those waiting."""
        b, im = self.b_, self.eye.full; y0 = b.xy(self.top, 0)[1] + .9 * b.at[3]; s = b.size; got = []
        for m in b.masks(im):
            for e in (0, 1, 3, 5):
                for x, y, w, h in boxes(cv2.erode(m, np.ones((2 * e + 1, 2 * e + 1), np.uint8)) if e else m, .4 * s, 1.5 * s):
                    if y > y0 and b.spot(im, x, y) in self.kinds and all(abs(x - q[0]) + abs(y - q[1]) > .5 * s for q in got): got.append((float(x), float(y)))
        return got
    def around(self, r, c):
        if (r, c) not in self.near:
            x, y = self.b_.xy(r, c); px, py = self.b_.at[2:4]; R, C = self.field, self.b_.at[6]; lim = 1.25 * max(px, py) if self.b_.at[4] else 1.1 * max(px, py); out = []
            for i in range(max(0, r - 1), min(R, r + 2)):
                for j in range(max(0, c - 1), min(C, c + 2)):
                    if (i, j) != (r, c):
                        u, v = self.b_.xy(i, j)
                        if (u - x) ** 2 + (v - y) ** 2 < lim ** 2: out.append((i, j))
            self.near[(r, c)] = out
        return self.near[(r, c)]
    def group(self, F, r, c, v):
        seen, todo = {(r, c)}, [(r, c)]
        while todo:
            for q in self.around(*todo.pop()):
                if q not in seen and F.get(q) == v: seen.add(q); todo.append(q)
        return seen
    def loose(self, F):
        seen = {q for q in F if q[0] == 0}; todo = list(seen)
        while todo:
            for q in self.around(*todo.pop()):
                if q in F and q not in seen: seen.add(q); todo.append(q)
        return [q for q in F if q not in seen]
    def worth(self, F, cell, v, after):
        g = self.group(F, *cell, v)
        if len(g) < 3: 
            o = sum(F.get(q, v) != v for q in self.around(*cell)); return -8 + 4 * (len(g) - 1) - .6 * cell[0] - .4 * o
        G = {q: u for q, u in F.items() if q not in g}; fall = self.loose(G)
        for q in fall: del G[q]
        s = 10 * (len(g) - 1) + 12 * len(fall) + .5 * sum(q[0] for q in fall) + .3 * cell[0]
        if after in self.kinds: s += 3 * min(4, max((len(self.group(G, *q, after)) for q in G if G[q] == after and len(self.around(*q)) > sum(n in G for n in self.around(*q))), default=0))
        if self.linger and self.eye.t < self.a.length - 25 and len(G) < self.STOCK: return -30 - s        # better let new rows come first
        return s + (60 if not G else 0)
    def flights(self, F):
        """Where a ball fired at each angle sticks: angles and cells."""
        px, py = self.b_.at[2:4]; x, y = self.gun; lo, hi = self.walls; ang = np.radians(np.arange(9, 171.5, .75)); ds = .22 * px; n = int(2.6 * (y - self.b_.at[1]) / ds) + 4; s = np.arange(1, n) * ds
        X = x + np.cos(ang)[:, None] * s; Y = y - np.sin(ang)[:, None] * s; w = max(1.0, hi - lo); X = (X - lo) % (2 * w); X = lo + np.where(X > w, 2 * w - X, X)
        edge = [q for q in F if any(n not in F for n in self.around(*q))]; P = np.array([self.b_.xy(*q) for q in edge]) if edge else np.zeros((0, 2)); hit = Y <= self.b_.at[1]
        if len(P):
            lim = (self.reach * px) ** 2
            for a, b in P: hit |= (X - a) ** 2 + (Y - b) ** 2 < lim
        i = hit.argmax(1); ok = hit.any(1); k = np.arange(len(ang)); hx, hy = X[k, i], Y[k, i]
        free = {q for q in ((r, c) for r in range(self.field) for c in range(self.b_.at[6])) if q not in F and lo - .3 * px <= self.b_.xy(*q)[0] <= hi + .3 * px and (q[0] == 0 or any(n in F for n in self.around(*q)))}
        free = sorted(free); Q = np.array([self.b_.xy(*q) for q in free]); d = (hx[:, None] - Q[None, :, 0]) ** 2 + (hy[:, None] - Q[None, :, 1]) ** 2; j = d.argmin(1)
        return ang, [free[j[a]] if ok[a] else None for a in range(len(ang))]
    def play(self, g, still):
        t, e, b = self.eye.t, self.eye, self.b_
        if t < self.sent + .39: return None
        if self.kinds is None:
            if not still: return None
            self.kinds = {int(g[q]) for q in b.cells if g[q] >= 0}; got = self.balls(); mid = sum(self.walls) / 2
            if not got: self.kinds = None; self.none += 1; self.why = "looking for the gun"; return self.again("no gun in sight") if self.none > 8 else None
            self.none = 0; self.gun = min(got, key=lambda q: abs(q[0] - mid) - .2 * q[1]); rest = [q for q in got if q != self.gun]; self.then = min(rest, key=lambda q: abs(q[0] - self.gun[0]) + abs(q[1] - self.gun[1])) if rest else None
            self.field = max(3, min(b.at[5], int((self.gun[1] - b.at[1]) / b.at[3] - .7) + 1)); self.near = {}
        G = g[:self.field]
        if (G < 0).sum() > 2 and self.flip(): g = b.read(e.full); G = g[:self.field]; self.grid = None; self.calm = 0
        v = b.spot(e.full, *self.gun); same = self.old is not None and self.old.shape == g.shape and (self.old[:self.field] == G).all(); self.calm = self.calm + 1 if same else 0
        F = {(int(r), int(c)): int(G[r, c]) for r, c in zip(*np.where(np.isin(G, list(self.kinds))))}
        if v not in self.kinds or not (self.calm or F == self.then_F):
            self.none += 1; self.why = "waiting for the next ball"
            if self.none > 14: self.none = 6; return self.again("nothing to shoot with: start again")
            return None
        for q in self.loose(F): del F[q]                                          # drawn elsewhere, not part of the pack
        if not F:                                                                 # all gone: a new game or level should come
            self.none += 1
            if self.none > 30: b.at = None; self.reset(); self.none = 0
            elif self.none > 10: return self.again("the pack is gone")
            return None
        if self.none and getattr(self, "trying", None): self.good, self.trying, self.doors = self.trying, None, []
        self.none = 0; after = b.spot(e.full, *self.then) if self.then else -1; ang, cells = self.flights(F); val = {}
        for q in set(cells) - {None}: val[q] = self.worth({**F, q: v}, q, v, after)
        s = np.array([val[q] if q else -40.0 for q in cells]); pad = np.pad(s, 1, mode="edge"); s = .5 * s + .25 * (pad[:-2] + pad[2:]) - .4 * np.abs(np.cos(ang)); i = int(s.argmax()); L = .3 * e.H
        self.then_F = None
        if cells[i]:                                                              # what the pack should look like afterwards
            H = {**F, cells[i]: v}; q = self.group(H, *cells[i], v)
            if len(q) >= 3: H = {k: u for k, u in H.items() if k not in q}; fall = set(self.loose(H)); H = {k: u for k, u in H.items() if k not in fall}
            self.then_F = H
        self.sent = t; self.aimed = cells[i]; self.why = f"shoot at {cells[i]} worth {s[i]:.0f}"; x, y = self.gun; k = min(L, (x - 3) / max(1e-6, -np.cos(ang[i])) if np.cos(ang[i]) < 0 else (e.W - 4 - x) / max(1e-6, np.cos(ang[i])))
        return self.prog().click(x + k * np.cos(ang[i]), y - k * np.sin(ang[i]))
