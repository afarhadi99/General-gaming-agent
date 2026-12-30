"""Sliding tiles that merge in pairs (powers of two). Three parts: fast board arithmetic on whole arrays of boards, a search that
looks as deep as a fixed amount of work allows, and a tracker that keeps every board that could be true and lets the picture choose."""
import cv2, numpy as np
from puzzles import Digits, rects
from skills import Skill

BITS = 4                                       # a cell is 4 bits: 0 is empty, 1 is the smallest tile, 2 is what two of those make

def unpack(code, n): return (code[..., None] >> (BITS * np.arange(n - 1, -1, -1))) & 15
def pack(cells): return (cells.astype(np.int64) << (BITS * np.arange(cells.shape[-1] - 1, -1, -1))).sum(-1)

def push(c):
    """Rows of cells (any number of rows) pushed to the left, equal pairs merged once."""
    c = c.astype(np.int64); m, n = c.shape; out = np.zeros((m, n + 1), np.int64); at = np.zeros(m, np.int64); fresh = np.zeros(m, bool); row = np.arange(m)
    for j in range(n):                         # `at` is where the next tile goes; `fresh` says that the tile before it was not made by a merge just now
        v = c[:, j]; last = out[row, at - 1]; join = (v > 0) & fresh & (at > 0) & (last == v); lay = (v > 0) & ~join
        out[row[join], at[join] - 1] = np.minimum(15, v[join] + 1); out[row[lay], at[lay]] = v[lay]; at += lay; fresh = np.where(join, False, np.where(lay, True, fresh))
    return out[:, :n]

def worth(c):
    """How healthy rows are: free cells, pairs ready to merge, and sizes that only rise or only fall towards one end."""
    v = c.astype(np.float64); p = v ** 4; d = p[:, :-1] - p[:, 1:]; near = np.zeros(len(c)); prev = np.zeros(len(c))
    for j in range(c.shape[1]): x = c[:, j]; near += (x > 0) & (x == prev); prev = np.where(x > 0, x, prev)
    return (200000 + 270 * (c == 0).sum(1) + 700 * near - 47 * np.minimum(np.maximum(d, 0).sum(1), np.maximum(-d, 0).sum(1)) - 11 * (v ** 3.5).sum(1)).astype(np.float32)

class Rows:
    """Everything about one row of n cells, looked up in tables when they fit in memory and worked out on the spot when not."""
    kept = {}
    def __new__(cls, n):
        if n not in cls.kept:
            s = super().__new__(cls); s.n = n; s.small = n <= 5
            if s.small: c = unpack(np.arange(1 << (BITS * n), dtype=np.int64), n); s.L = pack(push(c)); s.R = pack(push(c[:, ::-1])[:, ::-1]); s.V = worth(c)
            cls.kept[n] = s
        return cls.kept[n]
    def left(s, r): return s.L[r] if s.small else pack(push(unpack(r.ravel(), s.n))).reshape(r.shape)
    def right(s, r): return s.R[r] if s.small else pack(push(unpack(r.ravel(), s.n)[:, ::-1])[:, ::-1]).reshape(r.shape)
    def value(s, r): return s.V[r].sum(1) if s.small else worth(unpack(r.ravel(), s.n)).reshape(r.shape).sum(1)

WAYS = ("left", "right", "up", "down")

class Boards:
    """Arithmetic on arrays of boards. A board is `h` row codes of `w` cells."""
    def __init__(self, h, w): self.h, self.w, self.row, self.col = h, w, Rows(w), Rows(h); self.mix = np.array([0x9E3779B97F4A7C15 * (2 * i + 1) * (i * i + 3) | 1 for i in range(h)], dtype=object); self.mix = np.array([int(v) % (1 << 63) | 1 for v in self.mix], np.int64)
    def turn(self, B, back=False):
        """Rows to columns, or back again."""
        n, m = (self.h, self.w) if not back else (self.w, self.h); out = np.empty((len(B), m), np.int64)
        for j in range(m):
            s = BITS * (m - 1 - j); a = (B[:, 0] >> s) & 15
            for i in range(1, n): a = (a << BITS) | ((B[:, i] >> s) & 15)
            out[:, j] = a
        return out
    def moves(self, B):
        """The four boards that follow, in the order of WAYS, and which of them are really different."""
        T = self.turn(B); N = np.stack([self.row.left(B), self.row.right(B), self.turn(self.col.left(T), True), self.turn(self.col.right(T), True)], 1); return N, (N != B[:, None]).any(2)
    def value(self, B): return self.row.value(B) + self.col.value(self.turn(B))
    def cells(self, B): return unpack(B, self.w)
    def one(self, B):
        """Each board once, and where each went."""
        _, first, where = np.unique((B * self.mix).sum(1), return_index=True, return_inverse=True); return B[first], where
    def spawn(self, B, fours=True):
        """Every board with one new tile: (boards, index of the board it came from, its chance, the cell it appeared in)."""
        i, y, x = np.nonzero(self.cells(B) == 0); free = np.bincount(i, minlength=len(B)); N = B[i]; s = BITS * (self.w - 1 - x); k = np.arange(len(i)); p = 1 / free[i]; at = y * self.w + x
        A = N.copy(); A[k, y] |= np.int64(1) << s
        if not fours: return A, i, p, at
        N[k, y] |= np.int64(2) << s; return np.r_[A, N], np.r_[i, i], np.r_[.9 * p, .1 * p], np.r_[at, at]

    def search(self, B, w, work=60000):
        """The value of each move when the board is one of B, with chances w: a move, a new tile, a move, a new tile and so on. It goes one
        step deeper as long as that costs at most `work` boards. The amount of thinking is fixed, never timed, so a busy computer plays the same game."""
        layers = []; roots = len(B); X = B
        while True:
            N, ok = self.moves(X); i, d = np.nonzero(ok); A, back = self.one(N[i, d]) if len(i) else (N[:0, 0], np.zeros(0, np.int64)); free = (self.cells(A) == 0).sum((1, 2)); layer = [len(X), i, d, back, len(A)]; layers.append(layer)
            fours = len(layers) < 3; grow = int(free.sum()) * (2 if fours else 1)
            if not len(A) or len(layers) > 1 and grow * 3.4 > work or len(layers) >= 6: break
            S, j, p, _ = self.spawn(A, fours); X, there = self.one(S); layer += [j, p, there]
        val = self.value(A).astype(np.float64) if len(A) else np.zeros(0)
        for k in range(len(layers) - 1, -1, -1):
            n, i, d, back, m, *new = layers[k]
            if new: j, p, there = new; val = np.bincount(j, weights=p * best[there], minlength=m)       # average over where the new tile appears
            Q = np.zeros((n, 4)); Q[i, d] = val[back]; best = Q.max(1)                                      # and the best move after it; a board without moves is worth nothing
        n, i, d, *_ = layers[0]; can = np.zeros((n, 4), bool); can[i, d] = True; return np.where(can, Q, Q.max(1, keepdims=True) - IDLE), can
IDLE = 100.0                                   # a move that turns out to do nothing costs only the time, it does not lose the game

class Tiles(Skill):
    """Sliding tiles. We know what every move does, except where the next tile appears. So we keep a list of all boards that could be
    true now, push each of them the way we pushed the real one, and drop those that don't look like the picture. The looks of tiles
    are learned on the way, so no number has to be read more than once. Each move is chosen for all boards that could be there when it lands."""
    name = "slide"; PX = 12; UNSEEN = 7.0
    def __init__(self, a): super().__init__(a); self.grid = None; self.G = None; self.looks = {}; self.dig = Digits(); self.n = self.swap = self.hush = 0; self.fresh()
    def fresh(self): self.B = None; self.w = None; self.sent = self.landed = None; self.bad = self.idle = 0; self.end = 0; self.tried = []; self.dead = 0; self.last = None; self.moved = self.open = True; self.pressed = self.resumed = 0
    def marks(self): return []

    def find(self):
        """Three to eight rows and columns of equal squares. Kept in real screen pixels."""
        k = self.eye.k; g = self.eye.gray; rs = [r for r in rects(g, .035, .32) + rects(cv2.createCLAHE(4.0, (6, 6)).apply(g), .035, .32) if .85 < r[2] / r[3] < 1.18]      # again with more contrast: empty cells can be faint
        for side in sorted({r[2] for r in rs}, reverse=True):
            g = [r for r in rs if abs(r[2] - side) < .12 * side]
            if len(g) < 7: continue
            def axis(v):
                v = sorted(v); out = [[v[0]]]
                for q in v[1:]: out[-1].append(q) if q - out[-1][-1] < .4 * side else out.append([q])
                out = [float(np.mean(o)) for o in out]; gap = float(np.median(np.diff(out))) if len(out) > 1 else 0
                return [out[0] + i * gap for i in range(round((out[-1] - out[0]) / gap) + 1)] if gap else out
            X, Y = axis([r[0] + r[2] / 2 for r in g]), axis([r[1] + r[3] / 2 for r in g])
            if 3 <= len(X) <= 8 and 3 <= len(Y) <= 8 and abs(len(X) - len(Y)) < 3 and len(g) >= .5 * len(X) * len(Y) and abs((X[1] - X[0]) / (Y[1] - Y[0]) - 1) < .15:
                self.grid = [x * k for x in X], [y * k for y in Y], float(side * k); self.G = Boards(len(Y), len(X)); return

    def look(self):
        """Small pictures of all cells."""
        X, Y, side = self.grid; a = side * .36; f = self.eye.full
        return np.stack([cv2.resize(f[max(0, int(y - a)):int(y + a) + 1, max(0, int(x - a)):int(x + a) + 1], (self.PX, self.PX), interpolation=cv2.INTER_AREA) for y in Y for x in X]).astype(np.float32)
    def far(self, P):
        """How different each cell is from each tile we know: cells x 16, with a middling number for tiles we have not met."""
        D = np.full((len(P), 16), self.UNSEEN)
        for r, q in self.looks.items(): D[:, r] = np.abs(P - q).mean((1, 2, 3))
        return D

    def number(self, i):
        """The power of two written on cell i, or None."""
        X, Y, side = self.grid; x, y, a = X[i % len(X)], Y[i // len(X)], side * .44; f = self.eye.full[max(0, int(y - a)):int(y + a) + 1, max(0, int(x - a)):int(x + a) + 1]
        f = cv2.resize(f, (120, 120), interpolation=cv2.INTER_CUBIC); f = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.int16)[12:-12]; far = np.abs(f - np.median(f[:, 12:-12].reshape(-1, 3), 0)).max(2); m = far > max(25, .5 * np.percentile(far[:, 12:-12], 99))
        n, lab, st = cv2.connectedComponentsWithStats(m.astype(np.uint8))[:3]; ch = sorted((int(st[j][0]), j) for j in range(1, n) if st[j][3] > 14 and st[j][4] > 25 and st[j][0] > 0 and st[j][0] + st[j][2] < 120 and st[j][3] < 90)
        if not ch: return None
        tall = max(st[j][3] for _, j in ch); ch = [(x, j) for x, j in ch if st[j][3] > .6 * tall]
        fits = [(float(np.mean([self.dig.read(lab == j, (int(c),))[1] for (_, j), c in zip(ch, str(2 ** r))])), 2 ** r) for r in range(1, 16) if len(str(2 ** r)) == len(ch)]      # of the powers of two with this many digits, the likeliest
        return max(fits)[1] if fits and max(fits)[0] > .65 else None

    def begin(self, P):
        """Read a board from scratch: from the tiles we know, else from the numbers on them, else by guessing that the commonest tiles are the smallest."""
        D = self.far(P); near = D.argmin(1); out = [int(r) if D[i, r] < 5 and r in self.looks else None for i, r in enumerate(near)]
        if 0 not in self.looks:                                                       # the empty cell: plain, and the commonest
            plain = P.std((1, 2)).max(1); same = np.array([(np.abs(P - q).mean((1, 2, 3)) < 5).sum() if plain[i] < 9 else 0 for i, q in enumerate(P)])
            if same.max() < 2: return False
            e = int(same.argmax()); self.looks[0] = P[e]; out = [0 if np.abs(q - P[e]).mean() < 5 else None for q in P]
        new = []
        for i, r in enumerate(out):
            if r is not None: continue
            v = self.number(i); r = v.bit_length() - 1 if v else None
            if r is None:
                r = next((q for look, q in new if np.abs(look - P[i]).mean() < 5), None)
                if r is None: free = [q for q in range(1, 16) if q not in self.looks and q not in [z for _, z in new]]; r = free[min(len(free) - 1, self.swap % 2)]
            new.append((P[i], r)); out[i] = r
        for look, r in new: self.looks.setdefault(r, look)
        self.B = pack(np.array(out).reshape(1, self.G.h, self.G.w)); self.w = np.ones(1); return True

    def watch(self, P):
        """What the picture says about the boards that could be true. Returns how badly the best one fits."""
        G = self.G; D = np.minimum(self.far(P), 30); n = len(P); A, w, new, stay = self.B, self.w, np.full(len(self.B), -1), np.zeros(len(self.B), bool)
        if self.landed is not None:
            N, ok = G.moves(self.B); go = np.nonzero(ok[:, self.landed])[0]; S, i, p, at = G.spawn(N[go, self.landed])
            A = np.concatenate([S, self.B]); w = np.r_[self.w[go][i] * p, self.w * np.where(ok[:, self.landed], .01, 1)]; new = np.r_[at, new]; stay = np.r_[np.zeros(len(S), bool), ~stay]      # or the key was missed
        c = G.cells(A).reshape(len(A), n); fit = D[np.arange(n)[None], c]
        k = np.nonzero(new >= 0)[0]; fit[k, new[k]] = np.where(D[new[k], 0] > 6, 0, 14)              # a tile that is just growing looks like nothing we know: enough that the cell is not empty
        if 0 in self.looks: hole = np.minimum(D[:, 0], 30) < 3; fit = fit + 12 * (hole[None] & (c > 0) & (np.arange(n)[None] != new[:, None]))
        loss = fit.sum(1) / 2; s = np.log(w + 1e-12) - loss; s -= s.max(); w = np.exp(s); o = np.argsort(-w, kind="stable"); o = o[w[o] > 1e-4][:48]; best = int(o[0]); self.moved = not stay[best]
        A, w, cb = A[o], w[o], c[best]; B, where = G.one(A); w = np.bincount(where, weights=w); self.B, self.w = B, w / w.sum(); worst = np.sort(fit[best])[::-1]
        sure = np.where((self.w[:, None] * (G.cells(B).reshape(len(B), n) == cb)).sum(0) > .97, cb, -1)       # cells that are the same on every board that is still possible
        for i in np.nonzero((sure == self.last) & (sure >= 0))[0] if self.last is not None else ():       # learn how tiles that did not change look
            r = int(cb[i])
            if r not in self.looks: self.looks[r] = P[i].copy()
            elif np.abs(P[i] - self.looks[r]).mean() < 4: self.looks[r] += .1 * (P[i] - self.looks[r])
        self.last = sure
        return float((fit[best] > 12).sum())

    WORK = 20000; ASK = 400.0                  # boards looked at for one move; how much a better informed move must be worth before we wait to see the new tile
    def step(self):
        p = self.prog(); b, e, G = self.b, self.eye, self.G
        if self.grid is None: self.find(); G = self.G; self.n += 1
        if self.grid is None:
            self.why = "looking for the board"; self.lost_long = self.n > 25; self.hush = 3; [p.tap(b.dirs.get(k), 50, 50) for k in (("down", "left") if self.n % 5 else ("right", "up"))] if self.n % 3 == 0 and len(b.dirs) == 4 else p.hold((), 200); return p
        self.alive = e.t; self.lost_long = False; P = self.look()                              # a board that waits for our key is not a frozen screen
        if self.end: return self.again(p, P)
        if self.B is None:
            if self.hush > 0: self.hush -= 1; self.why = "letting the board settle"; return p.hold((), 200)      # keys pressed while looking are still landing
            if not self.begin(P): self.why = "waiting for a readable board"; self.end = 1; return p.hold((), 200)
            self.last = None
        n = len(P); wrong = self.watch(P); tried = self.landed is not None; self.bad = self.bad + 1 if wrong > max(2, n / 5) else 0; self.idle = (0 if self.moved else self.idle + 1) if tried else self.idle
        if tried and self.moved and wrong < 2: self.resumed = 0; self.tried = []
        if self.bad >= 4 or self.idle >= 4 or self.dead >= 4: self.end = 1; self.pressed = 0; self.open = bool(G.moves(self.B)[1].any()); return self.again(p, P)
        B, w = self.B, self.w; coming = self.sent
        if coming is not None:                                                                  # the move that is landing now: we shall not see its new tile before the next one must be chosen
            N, ok = G.moves(B); go = ok[:, coming]; S, i, q, _ = G.spawn(N[go, coming]); B = np.concatenate([S, B[~go]]); w = np.r_[w[go][i] * q, w[~go]]; B, at = G.one(B); w = np.bincount(at, weights=w)
            if len(B) > 60: o = np.argsort(-w, kind="stable")[:60]; B, w = B[o], w[o]
            w = w / w.sum()
        Q, can = G.search(B, w, self.WORK if max(G.h, G.w) < 6 else self.WORK // 3); E = (Q * w[:, None]).sum(0); E[~can.any(0)] = -1e18; d = int(E.argmax()); self.landed = coming; top = 2 ** int(G.cells(self.B[:1]).max())
        if not can.any(): self.sent = None; self.dead += coming is None; self.why = "no move left"; return p.hold((), 200)
        self.dead = 0; more = float((w * (Q.max(1) - Q[:, d])).sum())
        if coming is not None and more > self.ASK: self.sent = None; self.why = f"waiting to see the new tile, biggest is {top}"; return p.hold((), 200)
        self.sent = d; self.why = f"{WAYS[d]}, biggest is {top}, {len(self.B)} boards possible"; return self.push(p, d)

    def push(self, p, d):
        """The key for this way, or a drag across the board when the brief names no keys."""
        if len(self.b.dirs) == 4: return p.tap(self.b.dirs[WAYS[d]], 50, 150)
        X, Y, side = self.grid; x, y = float(np.mean(X)), float(np.mean(Y)); dx, dy = ((-side, 0), (side, 0), (0, -side), (0, side))[d]; return p.hold((), 50, (x - dx / 2, y - dy / 2)).hold((), 50, None, "left").hold((), 50, (x + dx, y + dy), "left").hold((), 50)

    def again(self, p, P):
        """The board has stopped: lost, won, or we lost track of it. When it can be read again, go on. Otherwise look for something to press.
        If there were moves left, the game stopped to say that we have won, and then "go on" usually comes before "start again"."""
        e = self.eye; self.end += 1; p.commit = True; X, Y, side = self.grid; self.sent = self.landed = None; self.bad = self.idle = self.dead = 0
        if self.pressed or self.resumed < 2 and self.end == 4:
            if self.resumed and not self.pressed: self.looks = {}; self.B = None                    # what we believe led nowhere: read everything afresh
            same = self.B is not None and self.open and self.watch(P) <= 2
            if not same and (not self.looks or (self.far(P).min(1) < 4.5).mean() > .85): self.B = None; self.last = None; same = self.begin(P) and bool(self.G.moves(self.B)[1].any())
            if same: self.end = self.pressed = 0; self.resumed += 1; self.why = "the board can be read again"; p.commit = False; return p.hold((), 200)
        if self.end < 4: self.why = "the board has stopped"; return p.hold((), 1000)                       # messages often fade in
        inside = lambda q: X[0] - side < q[0] < X[-1] + side and Y[0] - side < q[1] < Y[-1] + side; bs = e.buttons(); a = sorted((q for q in bs if inside(q)), key=lambda q: (round(q[1] / 40), q[0])); out = [q for q in bs if not inside(q)]
        ways = [("click", q) for q in a] + [("key", k) for k in self.b.start] + [("click", q) for q in out] + [("click", (e.W / 2, float(np.mean(Y))))] + [("key", k) for k in ("Enter", "Space", "r")]
        for w in ways:
            q = (w[0], w[1] if w[0] == "key" else (round(w[1][0] / 12), round(w[1][1] / 12)))
            if q in self.tried: continue
            self.tried.append(q); self.pressed += 1; self.why = f"trying {w[0]} {q[1]} to go on"; p.tap(w[1], 100, 50) if w[0] == "key" else p.click(*w[1]); return p.hold((), 600)
        self.tried = []; self.end = 1; self.grid = None; self.swap += 1; self.n = 0; self.looks = {}; self.fresh(); self.why = "starting over with nothing known"; return p.hold((), 200)
