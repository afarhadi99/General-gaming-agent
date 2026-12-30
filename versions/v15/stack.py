"""Falling pieces: measure the well, read it as cells, and drop every piece where it leaves the best stack.

Nothing about one game is assumed. The well's size in cells comes from the pieces, the preview is found by checking which small picture
beside the well keeps announcing the next piece, and how a turn shifts a piece, how fast pieces fall and what the down key does are measured.
A place is only chosen when the way there is free, also if the piece falls a little faster than expected."""
import re
import cv2, numpy as np
from puzzles import rects
from skills import Skill

SHAPES = [np.array(s, bool) for s in ([[1, 1, 1, 1]], [[1, 1], [1, 1]], [[1, 1, 1], [0, 1, 0]], [[1, 1, 0], [0, 1, 1]], [[0, 1, 1], [1, 1, 0]], [[1, 1, 1], [1, 0, 0]], [[1, 1, 1], [0, 0, 1]])]
def key(q): return q.shape, q.tobytes()
def turns(q):
    """The different ways a piece can lie, each a quarter turn to the right of the one before."""
    out = [q]
    for _ in range(3):
        n = np.rot90(out[-1], -1)
        if any(key(n) == key(o) for o in out): break
        out.append(n)
    return out
KNOWN = {key(t) for s in SHAPES for t in turns(s)}

# what makes a stack bad (found by random search in a simulated well, on random pieces)
WEIGHTS = np.array([.42, 5.0, .37, .74, 3.96, 1.04, -1.31, .07, 4.22, 4.54, 1.83, -12.05])
HASTE = np.array([.45, 4.0, .45, 1.04, 3.21, 1.29, -1.03, .23, 3.75, 3.65, .88, -4.73, .13])      # the same for pieces that fall ten rows a second, and the last one is `calm`
def cost(B, land, lines, w=WEIGHTS, calm=.4):
    """One number per board: B is (n, rows, columns), land how high the last piece came to rest, lines how many rows it cleared.
    calm: up to which part of the well a stack is nothing to worry about."""
    n, R, C = B.shape; up = R - np.arange(R)[None, :, None]; H = (B * up).max(1); seen = np.maximum.accumulate(B, 1); hole = seen & ~B
    holes = hole.sum((1, 2)); deep = (hole.any(2) * 1).sum(1)
    P = np.pad(B, ((0, 0), (0, 0), (1, 1)), constant_values=True); rowt = (P[:, :, 1:] != P[:, :, :-1]).sum(2); rowt = (rowt * (R - np.arange(R)[None] <= H.max(1)[:, None])).sum(1)
    colt = (B[:, 1:] != B[:, :-1]).sum((1, 2)) + (~B[:, -1]).sum(1)
    E = np.pad(H, ((0, 0), (1, 1)), constant_values=99); well = np.clip(np.minimum(E[:, :-2], E[:, 2:]) - H, 0, None); one = well.max(1); rest = (well * (well + 1) // 2).sum(1) - one * (one + 1) // 2
    top = H.max(1); F = np.stack([land, holes, deep, rowt * .5, colt * .5, rest * .5, np.minimum(one, 4), np.clip(top - R * calm, 0, None) ** 2, lines == 1, lines == 2, lines == 3, lines >= 4], 1).astype(np.float32)
    return F @ w.astype(np.float32)[:12] + 1000 * (top > R - 2)

def drop(B, q):
    """Every column where piece q can fall straight down, on every board: which board, column, row, the new boards and the rows cleared."""
    n, R, C = B.shape; h, w = q.shape
    if w > C: return None
    top = np.where(B.any(1), B.argmax(1), R); low = h - 1 - q[::-1].argmax(0); K = C - w + 1
    r = np.min([top[:, j:j + K] - 1 - low[j] for j in range(w)], 0); i, c = np.nonzero(r >= 0); r = r[i, c]
    if not len(i): return None
    N = B[i].copy()
    for y, x in np.argwhere(q): N[np.arange(len(i)), r + y, c + x] = True
    full = N.all(2); lines = full.sum(1); hit = np.flatnonzero(lines)
    if len(hit): order = np.argsort(~full[hit], axis=1, kind="stable"); M = np.take_along_axis(N[hit], order[:, :, None], 1); M[np.arange(R)[None] < lines[hit][:, None]] = False; N[hit] = M
    return i, c, r, N, lines, R - r - (h - 1) / 2

def search(S, ways, after=None, w=WEIGHTS, keep=10, calm=.4, start=None, fall=0.0):
    """ways: (shape, columns allowed or None, extra cost). after: the next piece if it is known.
    start: columns where new pieces appear, fall: rows they fall while they move one column. Returns (cost, index of the way, column, row), best first."""
    out = []; boards = []
    for k, (q, cols, extra) in enumerate(ways):
        d = drop(S[None], q)
        if d is None: continue
        i, c, r, N, lines, land = d; ok = np.ones(len(c), bool) if cols is None else np.isin(c, list(cols))
        if not ok.any(): continue
        f = cost(N[ok], land[ok], lines[ok], w, calm) + extra; out += [[float(a), k, int(b), int(e)] for a, b, e in zip(f, c[ok], r[ok])]; boards.append(N[ok]); last = cost(N[ok], 0 * land[ok], 0 * lines[ok], w, calm); [o.append(float(v)) for o, v in zip(out[-len(f):], last)]
    if not out: return []
    N = np.concatenate(boards); order = sorted(range(len(out)), key=lambda j: out[j][0]); order = order[:keep if after is None else 40]; best = {}; nexts = [(after, 1.0)] if after is not None else [(s, 1 / 7) for s in SHAPES]
    total = np.zeros(len(order))
    for s, p in nexts:                                                         # what the piece after this one could do on each of these boards
        lows = [np.full(len(order), 400.0) for _ in start or [0]]
        for q in turns(s):
            d = drop(N[order], q)
            if d is None: continue
            i, c, r, M, lines, land = d; f = cost(M, land, lines, w, calm)
            for low, c0 in zip(lows, start or [None]):                         # only places the next piece can get to before it lands
                ok = slice(None) if c0 is None else r >= fall * (4 + np.abs(c - min(c0, S.shape[1] - q.shape[1]))); np.minimum.at(low, i[ok], f[ok])
        total += p * np.mean(lows, 0)
    res = [(out[j][0] - out[j][4] + total[n], out[j][1], out[j][2], out[j][3]) for n, j in enumerate(order)]
    return sorted(res)

def buttons(brief):
    """Which key turns a piece, and which one drops it to the bottom at once, if the brief tells."""
    turn, slam = None, None
    for c in re.split(r"[.;]|, (?:and )?|\band\b(?= (?:the )?(?:up|down|space|enter|[A-Z]\b))", brief.controls):
        low = c.lower(); ks = [k for k in brief._keys(c) if k not in ("Enter", "Escape", "Tab")]
        if not ks: ks = [k for w, k in (("up", "ArrowUp"), ("down", "ArrowDown")) if re.search(rf"\b{w}\b", low)]
        if not ks: continue
        if turn is None and re.search(r"\brotat|\bturns?\b|\bspins?\b|\bflips?\b", low): turn = "ArrowUp" if "ArrowUp" in ks else ks[0]
        elif slam is None and re.search(r"hard[- ]?drop|\bslams?\b|\bdrops?\b.*\b(?:instantly|at once|immediately|bottom|all the way|straight)|\binstant(?:ly)?\b.*\bdrop", low) and ks[0] != brief.dirs.get("down"): slam = ks[0]
    return turn or brief.dirs.get("up") or brief.act, slam

class Falling(Skill):
    name = "falling"
    def __init__(self, a):
        super().__init__(a); d = self.b.dirs; self.turn, self.slam = buttons(self.b); self.left, self.right, self.down = d.get("left", "ArrowLeft"), d.get("right", "ArrowRight"), d.get("down", "ArrowDown")
        self.well = self.size = self.empty = None; self.votes = {}; self.seen = None; self.colors = []; self.windows = []; self.shift = {}; self.births = []; self.falls = []; self.holds = None; self.fast = 0.0; self.tap = 1.0       # rows for holding `down` 200 ms, and for one tap
        self.rate = .5                                                         # seconds a row takes on its own
        self.sent = []; self.old = []; self.last = None; self.S = None; self.target = None; self.none_since = None; self.lost_long = False; self.after = None

    # ---- the picture
    def find_well(self):
        e = self.eye; H, W = e.gray.shape; best = [r for r in rects(e.gray, .08, .85) if 1.45 < r[3] / r[2] < 2.7 and r[3] > .4 * H]
        if best:
            x, y, w, h = max(best, key=lambda r: r[2] * r[3]); g = e.img[y:y + h, x:x + w].astype(int); mid = np.median(g.reshape(-1, 3), 0)          # trim borders and shadows off the edges
            cols, rows = np.abs(np.median(g, 0) - mid).max(1) > 28, np.abs(np.median(g, 1) - mid).max(1) > 28; a = b = c = d = 0
            while a < .06 * w and cols[a]: a += 1
            while b < .06 * w and cols[-1 - b]: b += 1
            while c < .06 * h and rows[c]: c += 1
            while d < .06 * h and rows[-1 - d]: d += 1
            self.well = (x + a, y + c, w - a - b, h - c - d); self.size = None; self.votes = {}
        else:                                                                  # no frame around it: everything the pieces touched while we moved them about
            self.seen = np.zeros((H, W), np.uint8) if self.seen is None or self.seen.shape != (H, W) else self.seen; self.seen[e.diff > 25] = 1; self.looks = getattr(self, "looks", 0) + 1
            if self.looks > 60 and self.looks % 20 == 0:
                n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(self.seen, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))); st = [s for s in st[1:] if 1.45 < s[3] / s[2] < 2.7 and s[3] > .4 * H]
                if st: x, y, w, h, _ = max(st, key=lambda s: s[4]); self.well = (int(x), int(y), int(w), int(h)); self.size = None; self.votes = {}
    def measure(self):
        """How many cells the well has: the size at which the falling piece is made of four whole cells."""
        x, y, w, h = self.well; g = self.eye.img[y:y + h, x:x + w].astype(np.int16); m = (np.abs(g - np.median(g.reshape(-1, 3), 0)).max(2) > self.p["cell_contrast"]).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m); st = [s for s in st[1:] if s[4] > .002 * w * h and s[2] < .75 * w and s[3] < .5 * h]
        if not st: return
        px, py, pw, ph, pa = min(st, key=lambda s: s[1])
        for C in range(6, 17):
            s = w / C; R = round(h / s)
            if not 10 <= R <= 30 or abs(h / s - R) > .3: continue
            a, b = pw / s, ph / s; miss = abs(a - round(a)) + abs(b - round(b)) + abs(pa / s / s - 4) * .3 + (.0 if C == 10 else .1)
            if (round(a), round(b)) in ((4, 1), (1, 4), (3, 2), (2, 3), (2, 2)) and miss < .8: self.votes[(R, C)] = self.votes.get((R, C), 0) + 1 - miss
        if self.votes and max(self.votes.values()) > .9: self.size = max(self.votes, key=self.votes.get)
    def cells(self):
        x, y, w, h = self.well; R, C = self.size; img = self.eye.img; out = np.zeros((R, C, 3), np.float32)
        for r in range(R):
            y0, y1 = int(y + (r + .3) * h / R), int(y + (r + .7) * h / R) + 1
            for c in range(C): x0, x1 = int(x + (c + .3) * w / C), int(x + (c + .7) * w / C) + 1; out[r, c] = np.median(img[y0:y1, x0:x1].reshape(-1, 3), 0)
        if self.empty is None: self.empty = np.median(out.reshape(-1, 3), 0)
        B = np.abs(out - self.empty).max(2) > self.p["cell_contrast"]
        if B.mean() > .85: self.empty = np.median(out[:R // 2].reshape(-1, 3), 0); B = np.abs(out - self.empty).max(2) > self.p["cell_contrast"]      # the well was repainted
        elif (~B).any(): self.empty = .95 * self.empty + .05 * np.median(out[~B], 0)
        return B, out
    def piece(self, B, look):
        """The falling piece as (row, column, shape), and the stack without it."""
        n, lab = cv2.connectedComponents(B.astype(np.uint8), connectivity=4); best = None; R = len(B); new = B if self.S is None else B & ~self.S
        if any(0 < (new & (lab == i)).sum() < 4 and (lab == i).sum() < 4 and (lab[0] == i).any() for i in range(1, n)): return None, B      # it is still coming in at the top
        for i in range(1, n):
            q = np.argwhere(lab == i)
            if len(q) != 4 or self.S is not None and self.S[tuple(q.T)].all(): continue
            if best is None or q[:, 0].min() < best[:, 0].min(): best = q
        if best is None and self.S is not None:                                # it touches the stack: take away what was there before
            q = np.argwhere(B & ~self.S); best = q if len(q) == 4 else None
        if best is None: return None, B
        r, c = best.min(0); q = np.zeros(best.max(0) - (r, c) + 1, bool); q[tuple((best - (r, c)).T)] = True
        if key(q) not in KNOWN: return None, B
        S = B.copy(); S[tuple(best.T)] = False
        for d in range(1, R - r - q.shape[0] + 1):                             # a pale copy may show where it will land: that is not a part of the stack
            g = best + (d, 0)
            if not S[tuple(g.T)].all(): continue
            T = S.copy(); T[tuple(g.T)] = False; f = drop(T[None], q); at = {int(k): int(v) for k, v in zip(f[1], f[2])} if f else {}
            new = self.S is not None and not self.S[tuple(g.T)].any(); pale = np.abs(look[tuple(g.T)] - look[tuple(best.T)]).max() > 25 and np.abs(look[tuple(g.T)] - look[tuple(g[0])]).max() < 20
            if at.get(int(c)) == r + d and (new or pale and self.S is None): S = T; break
        return (int(r), int(c), q), S
    def previews(self):
        """Small pictures of pieces beside the well, in the colours pieces have. Returns (x, y, shape)."""
        x, y, w, h = self.well; img = self.eye.img; cell = w / self.size[1]; out = []; pad = int(cell / 2)
        for c in self.colors:
            m = cv2.inRange(img, np.clip(c - 22, 0, 255), np.clip(c + 22, 0, 255)); m[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = 0; join = max(3, int(.3 * cell) | 1); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((join, join), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(m)      # join the cells over the lines between them
            for i in range(1, min(n, 60)):
                a, b, u, v, s = st[i]
                if s < 40 or max(u, v) > 5 * cell or max(u, v) < 1.15 * cell: continue      # one cell alone is no piece
                for q in ALL:
                    qh, qw = q.shape; su, sv = u / qw, v / qh
                    if abs(su - sv) > .16 * max(su, sv): continue
                    f = cv2.resize((lab[b:b + v, a:a + u] == i).astype(np.float32), (qw, qh), interpolation=cv2.INTER_AREA)
                    if f[q].min() > .6 and (q.all() or f[~q].max() < .3): out.append((a + u / 2, b + v / 2, q)); break
        return out
    def learn_preview(self, q):
        """A new piece came: which of the small pictures had announced it?"""
        for w in self.windows:
            if w[2] is not None: w[3] = .8 * w[3] + .2 * any(key(q) == key(t) for t in turns(w[2])); w[4] += 1
    def next_piece(self):
        cell = self.well[2] / self.size[1]; found = self.previews()
        for w in self.windows: w[2] = None
        for x, y, q in found:
            w = min(self.windows, key=lambda w: abs(w[0] - x) + abs(w[1] - y), default=None)
            if w is None or abs(w[0] - x) + abs(w[1] - y) > 1.6 * cell:
                if len(self.windows) > 12: continue
                w = [x, y, None, .5, 0]; self.windows.append(w)
            w[2] = q
        good = [w for w in self.windows if w[4] >= 2 and w[3] > .6]; w = max(good, key=lambda w: w[3], default=None); return w[2] if w else None

    # ---- the plan
    def chain(self, q, c):
        """What one, two and three turns make of the piece: (shape, column, sure)."""
        out = [(q, c, True)]
        for _ in range(3):
            q, c, sure = out[-1]; n = self.shift.get(key(q)); n = n or (np.rot90(q, -1), 0, False); out.append((n[0], c + n[1], sure and n[2]))
        return out
    def ways(self, S, r, c, q, late):
        """Every way of lying and every column we can get to in time. late: how many rows further down it may already be."""
        R, C = S.shape; links = self.chain(q, c); out = []; P = np.ones((R + 14, C + 8), bool); P[4:R + 4, 4:C + 4] = S; P[:4, 4:C + 4] = False; g = .1 / self.rate
        def free(q, r0, r1, c):
            if c < -3 or c + q.shape[1] > C + 4: return False
            return not any((P[k + 4:k + 4 + q.shape[0], c + 4:c + 4 + q.shape[1]] & q).any() for k in range(r0, min(r1, R - 1) + 1))
        if not free(q, r, r, c): return out
        for k, (t, c1, sure) in enumerate(links):
            if k and any(key(t) == key(o[0]) and c1 == o[1] for o in links[:k]): continue
            if k and not self.turn: break
            for way in ((-1, 1) if k == 0 or sure or True else ()):
                for m in range(0 if way < 0 else 1, C):
                    if not 0 <= c1 + way * m <= C - t.shape[1]: break
                    done = None
                    for style in ("both", "turn", "move") if k and m else ("both",):
                        ok = True; n = max(k, m) if style == "both" else k + m
                        for i in range(1, n + 1):
                            a, b = (min(i, k), min(i, m)) if style == "both" else (min(i, k), max(0, i - k)) if style == "turn" else (max(0, i - m), min(i, m)); hi = r + late + int(np.ceil(i * g))
                            mid = [(a, b)] if style != "both" else [(a, b), (max(a - (i <= k), 0), b), (a, b - (i <= m))]
                            if not all(free(links[u][0], r, hi, links[u][1] + way * v) for u, v in mid): ok = False; break
                        if ok: done = style; break
                    if done is None: break
                    out.append((k, way, m, done, t, c1 + way * m, r + late + int(np.ceil(n * g))))
        return out
    def choose(self, S, r, c, q, late):
        ways = self.ways(S, r, c, q, late)
        if not ways: return None
        by = {}
        for w in ways:
            o = by.setdefault((key(w[4])), {}); n = w[0] * 1.01 + w[2]
            if w[5] not in o or n < o[w[5]][0]: o[w[5]] = (n, w)
        # the faster pieces fall, the less far they can go before they land: then a low stack is worth more than many rows at once
        x = float(np.clip(np.log(.3 / self.rate) / np.log(3), 0, 1)); self.w = (1 - x) * WEIGHTS + x * HASTE[:12]; self.calm = (1 - x) * .4 + x * HASTE[12]
        items = list(by.values()); found = search(S, [(next(iter(o.values()))[1][4], set(o), 0) for o in items], self.after, self.w, calm=self.calm, start=self.starts(), fall=.1 / self.rate)
        for f, k, col, row in found:
            w = items[k][col][1]
            if row >= w[6] - (w[0] + w[2] == 0) * 3: return w[4], col                 # it must not land before we are over the place
        return (items[found[0][1]][found[0][2]][1][4], found[0][2]) if found else None

    def starts(self):
        """Where new pieces appear: always in one place, or anywhere."""
        if len(self.births) < 4: return None
        b = self.births[-9:]; C = self.size[1]; return [round(sum(b) / len(b))] if max(b) - min(b) <= 2 else [0, C // 2 - 1, C - 1]
    def step(self):
        e, p = self.eye, self.prog()
        if self.well is None:
            self.find_well()
            if self.well is None:
                self.why = "looking for the well"; n = int(e.t / 4) % 4
                return p.tap({0: self.left, 1: self.right}.get(n, self.down), 50, 50).tap({0: self.left, 1: self.right}.get(n, self.down), 50, 50)
        if self.size is None:
            self.measure()
            if self.size is None:
                self.why = "measuring the pieces"; self.none_since = e.t if self.none_since is None else self.none_since
                if e.t - self.none_since > 12: self.well = None; self.none_since = None; self.seen = None
                return p.hold((), 200)
        B, look = self.cells(); got, S = self.piece(B, look); was, done, sent = self.last, self.old, self.sent; self.old, self.sent = sent, []      # `done` led to this picture, `sent` is at work now
        if got is None:
            if self.none_since is None: self.none_since = e.t
            idle = e.t - self.none_since; self.why = f"waiting for a whole piece, {int(B.sum())} cells filled"; self.last = None if idle > .5 else self.last
            if idle > 1.6: self.S = None
            self.lost_long = idle > 1.2 and B[:4].any() or idle > 4
            return p.hold((), 200) if idle < 2 else p.tap(self.down, 50, 150)
        self.none_since = None; self.lost_long = False; r, c, q = got
        same = was is not None and self.S is not None and r >= was[0] - 2 * (key(q) != key(was[2]) and any(self.turn in f for f in done)) and (S == self.S).all() and e.dt < .3; col = tuple(look[r + int(np.flatnonzero(q[:, 0])[0]), c]); col = np.array(col)
        if all(np.abs(col - k).max() > 18 for k in self.colors) and len(self.colors) < 14: self.colors.append(col)
        if same: self.learn(was, got, done)
        else:
            self.learn_preview(q); self.births = self.births[-20:] + [c]; self.target = None; self.after = self.next_piece()
        self.S, self.last = S, got
        if self.slam and any(self.slam in f for f in sent): self.why = "dropped, waiting for the next one"; return self.send([()])       # a second press would drop the next piece too
        # where will it be when this reply takes effect?
        n = {k: sum(k in f and k not in g for g, f in zip([()] + sent, sent)) for k in (self.left, self.right, self.turn, self.down)}
        links = self.chain(q, c); t, c1, sure = links[min(3, n.get(self.turn, 0))]; c1 += n.get(self.right, 0) - n.get(self.left, 0); c1 = max(0, min(S.shape[1] - t.shape[1], c1)); held = sum(self.down in f for f in sent)
        quick = self.fast * held / 4 if self.holds else self.tap * n[self.down]; late = int(np.ceil(.2 / self.rate) + np.ceil(quick * 1.2 - .3)); r1 = r + int(.2 / self.rate) + int(quick * .8 + .3)
        f = drop(S[None], t); floor = {int(x): int(y) for x, y in zip(f[1], f[2])}.get(c1) if f else None
        if (n[self.down] or self.target is not None) and floor is not None and r1 >= floor and r <= floor and not n.get(self.turn):      # the keys at work already bring it down
            self.why = "landing"; return self.send([(self.down,)] if r + quick + .2 / self.rate < floor + 1 else [()])
        def path(goal): return [w for w in self.ways(S, r1, c1, t, late - (r1 - r)) if key(w[4]) == key(goal[0]) and w[5] == goal[1]]
        way = path(self.target) if self.target else []
        if not way: self.target = self.choose(S, r1, c1, t, late - (r1 - r)); way = path(self.target) if self.target else []
        if not way: self.why = "no way anywhere"; return self.send([(self.down,), (), (self.down,), ()])
        k, side, m, style = min(way, key=lambda w: w[0] + w[2])[:4]; self.why = f"to column {self.target[1]}, {k} turns, {m} steps" + (", next known" if self.after is not None else ""); side = self.right if side > 0 else self.left; frames = [set(), set(), set(), set()]
        if k and not all(x[2] for x in self.chain(t, c1)[:k + 1]): frames[0].add(self.turn)                      # a turn we have not seen yet: do one and look
        if frames[0] or n.get(self.turn) and not sure:
            if not self.holds and (floor or 0) - r1 > 8 + 2 * self.tap and self.tap < 2: frames[2].add(self.down)
            return self.send(frames)
        kk, mm = k, m
        for f in (0, 2):
            if style == "both": a, b = kk > 0, mm > 0
            elif style == "turn": a, b = kk > 0, mm > 0 and kk == 0
            else: a, b = kk > 0 and mm == 0, mm > 0
            if a: frames[f].add(self.turn); kk -= 1
            if b: frames[f].add(side); mm -= 1
        f = drop(S[None], self.target[0]); land = {int(x): int(y) for x, y in zip(f[1], f[2])}.get(self.target[1], r1) if f else r1; need = land - r1 + 1
        if not k and not m:
            if self.slam: frames[0].add(self.slam); return self.send(frames)
            if self.holds is None and need > 10 and not n[self.down]: frames = [{self.down}] * 4
            elif self.holds and need > 0: frames = [{self.down}] * min(4, int(np.ceil(4 * need / max(1, self.fast)))) + [()] * 3; frames = frames[:4]
            else:
                for f in (0, 2):
                    if need > 0: frames[f].add(self.down); need -= int(self.tap)
        else:                                                                  # slide and fall together while nothing is near
            lo, hi = min(c1, self.target[1]) - 1, max(c1, self.target[1]) + max(q.shape) + 1; col = S[:, max(0, lo):hi]; top = int(np.argmax(col.any(1))) if col.any() else len(S); room = top - (r + late + max(q.shape)) - int(np.ceil(.1 * max(k, m) / self.rate)) - 2
            if not self.holds:
                for f in (0, 2):
                    if room > 0: frames[f].add(self.down); room -= 1 + int(np.ceil(self.tap))
        return self.send(frames)
    def send(self, frames):
        self.sent = [tuple(k for k in (self.turn, self.left, self.right, self.down, self.slam) if k and k in f) for f in frames]; p = self.prog()
        for f in self.sent: p.hold(f, 50)
        return p
    def learn(self, was, now, sent):
        """Compare what the keys did with what we expected of them."""
        prior = sent; n = lambda k: sum(k in f and k not in g for g, f in zip([()] + prior, prior)); fell = now[0] - was[0]; d = n(self.down); held = sum(self.down in f for f in prior)
        if n(self.turn) == 1 and not n(self.left) and not n(self.right) and key(now[2]) != key(was[2]):
            if 0 < was[1] and was[1] + was[2].shape[1] < self.size[1] or key(was[2]) not in self.shift: self.shift[key(was[2])] = (now[2], now[1] - was[1], True)
        q = now[2]; f = drop(self.S[None], q); rest = {int(x): int(y) for x, y in zip(f[1], f[2])}.get(now[1]) if f else None; free = fell - .2 / self.rate       # rows that the keys added
        if n(self.turn) or rest == now[0]: return                              # it has landed: it would have gone further
        if held == 4 and self.holds is None: self.holds = free >= 2 * self.tap + 1; self.fast = float(fell)
        elif held == 4: self.fast = max(self.fast, float(fell))
        elif not held: self.pace(fell)
        elif held == d:
            self.tap = max(1.0, .8 * self.tap + .2 * free / d)
            if self.tap < 1.3: self.pace(max(0, fell - d))
    def pace(self, rows):
        """How long a row takes on its own: the last few looks together, because one look sees only whole rows."""
        self.falls = self.falls[-19:] + [rows]; self.rate = min(2.0, (.2 * len(self.falls) + .3) / (sum(self.falls) + .6))
ALL = [t for s in SHAPES for t in turns(s)]
