"""Minefields. The chance of a mine under every covered square is counted exactly: every way to lay mines that fits the numbers,
weighed by how many ways the rest of the field can hold what is left."""
from math import comb, lgamma
import cv2, numpy as np
from puzzles import Digits, rects
from skills import Skill

def split(cover, rules):
    """Covered squares that touch the same numbers belong together: [(squares, the rules they are in)], in groups of linked rules."""
    touch = {}
    for i, (cs, _) in enumerate(rules):
        for c in cs: touch.setdefault(c, []).append(i)
    same = {}
    for c in sorted(touch): same.setdefault(tuple(touch[c]), []).append(c)
    links = {}
    for k in same:
        for i in k: links.setdefault(i, []).append(k)
    left = dict.fromkeys(same); parts = []
    while left:
        queue = [next(iter(left))]; del left[queue[0]]; part = []
        while queue:
            k = queue.pop(0); part.append(k)
            for i in k:
                for q in links[i]:
                    if q in left: del left[q]; queue.append(q)
        parts.append([(same[k], k) for k in part])
    return parts

def count(part, need, most=4000):
    """All ways to lay mines in one linked part. Returns Z, where Z[m] is the number of ways with m mines, and for each group of squares
    the same sum with every way multiplied by the share of the group that is mined. None when nothing fits, or when it is too much work."""
    K = sum(len(cs) for cs, _ in part) + 1; ids = sorted({i for _, k in part for i in k}); pos = {i: j for j, i in enumerate(ids)}; room = np.zeros((len(part) + 1, len(ids)), int)
    for g in range(len(part) - 1, -1, -1):
        room[g] = room[g + 1]
        for i in part[g][1]: room[g][pos[i]] += len(part[g][0])
    def after(s, g, v):
        t = list(s)
        for i in part[g][1]: t[pos[i]] -= v
        return tuple(t) if all(0 <= a <= b for a, b in zip(t, room[g + 1])) else None
    start = tuple(need[i] for i in ids); F = [{start: np.eye(1, K)[0]}]; steps = []; work = 0
    if any(a > b for a, b in zip(start, room[0])): return None
    for g, (cs, k) in enumerate(part):
        nxt = {}; go = []
        for s, z in F[-1].items():
            for v in range(min([len(cs)] + [s[pos[i]] for i in k]) + 1):
                t = after(s, g, v)
                if t is None: continue
                add = np.zeros(K); add[v:] = z[:K - v] * comb(len(cs), v); nxt[t] = nxt[t] + add if t in nxt else add; go.append((s, v, t)); work += 1
        if not nxt or work > most: return None
        F.append(nxt); steps.append(go)
    B = {tuple([0] * len(ids)): np.eye(1, K)[0]}; share = [None] * len(part)
    for g in range(len(part) - 1, -1, -1):
        n = len(part[g][0]); new = {}; e = np.zeros(K)
        for s, v, t in steps[g]:
            if t not in B: continue
            z = np.zeros(K); z[v:] = B[t][:K - v] * comb(n, v); new[s] = new[s] + z if s in new else z
            if v: e += np.convolve(F[g][s], z)[:K] * v / n
        share[g] = e; B = new
    return B[start], share

def chances(cover, rules, mines=None, density=.18):
    """The chance of a mine under each covered square. `rules` are (squares, mines among them). `mines` is how many there are in all, if known."""
    rules = [(frozenset(cs), v) for cs, v in rules if cs]; parts = []; loose = set(cover)
    for part in split(cover, rules):
        need = {i: rules[i][1] for _, k in part for i in k}; got = count(part, need)
        if got is None or not got[0].any():                    # a number was misread, or the game counts oddly: find one rule to do without
            for i in need:
                less = [(cs, tuple(j for j in k if j != i)) for cs, k in part]; less = [q for q in less if q[1]]
                got = count(less, need) if less and len(need) < 30 else None
                if got is not None and got[0].any(): part = less; break
            else: continue
        parts.append((part, *got)); loose -= {c for cs, _ in part for c in cs}
    U = len(loose); out = {}; total = 0
    for known in ((True, False) if mines is not None else (False,)):
        Zs = [z for _, z, _ in parts]; before = [np.ones(1)]
        for z in Zs: before.append(np.convolve(before[-1], z))
        behind = [np.ones(1)]
        for z in Zs[::-1]: behind.append(np.convolve(behind[-1], z))
        n = len(before[-1]); t = np.arange(n)
        if known: w = np.array([lgamma(U + 1) - lgamma(mines - a + 1) - lgamma(U - mines + a + 1) if 0 <= mines - a <= U else -np.inf for a in t])
        else: w = t * np.log(density / (1 - density))
        ok = before[-1] > 0
        if not np.isfinite(w[ok]).any(): continue
        w = np.where(np.isfinite(w), np.exp(w - w[ok].max()), 0); total = float((before[-1] * w).sum())
        if total > 0: break
    if total <= 0: return dict.fromkeys(cover, density)
    for a, (part, z, share) in enumerate(parts):
        rest = np.convolve(before[a], behind[len(parts) - 1 - a])
        for (cs, _), e in zip(part, share):
            q = np.convolve(rest, e)[:n]; p = float((q * w[:len(q)]).sum() / total)
            for c in cs: out[c] = 0.0 if not q[w[:len(q)] > 0].any() else p
    base = float((before[-1] * w * (mines - t)).sum() / total / U) if known and U else density
    for c in loose: out[c] = max(0.0, base)
    return out


class Mines(Skill):
    """Find the grid, read the numbers, and click what they prove safe. When nothing is proven, click where a mine is least likely,
    and rather where it may open a whole area. After a loss, look for a way to start again."""
    name = "mines"; PX = 16
    def __init__(self, a): super().__init__(a); self.grid = None; self.dig = Digits(); self.n = 0; self.total = None; self.looks = []; self.fresh(); self.tried = []; self.lost = False; self.lives = 0
    def fresh(self): self.doubted = False; self.clicked = {}; self.since = {}; self.over = 0
    def marks(self): return [(self.X[c[0]], self.Y[c[1]], (0, 0, 255)) for c, p in getattr(self, "P", {}).items() if p > .999] + [(self.X[c[0]], self.Y[c[1]], (0, 200, 0)) for c, p in getattr(self, "P", {}).items() if p < 1e-9]

    def find(self, gray, k):
        """Many equal squares in rows and columns. Everything kept is in real screen pixels."""
        rs = rects(gray, .012, .3)
        if len(rs) < 20: return
        side = np.median([r[2] for r in rs]); rs = [r for r in rs if abs(r[2] - side) < .2 * side and abs(r[3] - side) < .2 * side]
        if len(rs) < 20: return
        def lattice(v):
            u = np.sort(v); groups = [[u[0]]]
            for q in u[1:]:
                if q - groups[-1][-1] > .4 * side: groups.append([q])
                else: groups[-1].append(q)
            return [float(np.mean(z)) for z in groups if len(z) >= 2]
        X, Y = lattice(np.array([r[0] + r[2] / 2 for r in rs])), lattice(np.array([r[1] + r[3] / 2 for r in rs]))
        if len(X) < 4 or len(Y) < 4: return
        step = (np.median(np.diff(X)) + np.median(np.diff(Y))) / 2; n, m = round((X[-1] - X[0]) / step) + 1, round((Y[-1] - Y[0]) / step) + 1
        if n > 60 or m > 60 or len(rs) < .5 * n * m: return
        sx, sy = (X[-1] - X[0]) / (n - 1), (Y[-1] - Y[0]) / (m - 1); self.found([(X[0] + i * sx) * k for i in range(n)], [(Y[0] + j * sy) * k for j in range(m)], step * k)

    def find_lines(self):
        """The same without outlines: squares that differ only a little in colour still meet along straight, evenly spaced lines."""
        f = cv2.GaussianBlur(self.eye.full, (3, 3), 0).astype(np.int16); gx, gy = np.abs(f[:, 4:] - f[:, :-4]).max(2) > 5, np.abs(f[4:] - f[:-4]).max(2) > 5
        def comb(q):
            """The longest run of evenly spaced peaks: (first, spacing, how many)."""
            v = q.mean(0); v = np.convolve(v, np.ones(5) / 5, "same"); at = [i for i in range(2, len(v) - 2) if v[i] > .12 and v[i] == v[i - 2:i + 3].max() and v[i] > 1.5 * np.median(v[max(0, i - 40):i + 40]) and v[i - 1] < v[i]]; best = (0, 0, 0)
            for i, a in enumerate(at[:80]):
                for b in at[i + 1:i + 12]:
                    d = b - a; n = 1; last = a
                    if d < 12 or d > .2 * len(v): continue
                    while n < 62:
                        c = min(at, key=lambda z: abs(z - last - d))
                        if abs(c - last - d) > .1 * d + 1: break
                        last = c; n += 1
                    if n > best[2]: best = (a, (last - a) / max(1, n - 1), n)
            return best
        ax, dx, nx = comb(gx)
        if nx < 5: return
        ay, dy, ny = comb(gy[:, max(0, int(ax)):int(ax + dx * (nx - 1))].T)
        if ny < 5: return
        ax, dx, nx = comb(gx[max(0, int(ay)):int(ay + dy * (ny - 1))])                               # once more, looking only at the rows of the board
        if nx < 5 or abs(dx / dy - 1) > .06: return
        self.found([ax + 2 + dx * (i + .5) for i in range(nx - 1)], [ay + 2 + dy * (j + .5) for j in range(ny - 1)], (dx + dy) / 2)
    def found(self, X, Y, s):
        """Trim rows and columns at the edges that look different from the others, add ones that were missed, and remember how covered squares look."""
        def row(u, along, down):
            a = int(s * .35); f = self.eye.full.astype(np.int16) if not down else self.eye.full.astype(np.int16).transpose(1, 0, 2); q = [f[int(u) - a:int(u) + a, int(v) - a:int(v) + a] for v in along]; return np.stack(q) if u - s / 2 >= 0 and u + s / 2 <= f.shape[0] and all(z.shape == (2 * a, 2 * a, 3) for z in q) else None
        def same(u, v, along, down): p, q = row(u, along, down), row(v, along, down); return p is not None and q is not None and float(np.median(np.abs(p - q).mean((1, 2, 3)))) < 7      # two apart: boards can be chequered
        size = None
        while size != (len(X), len(Y)) and max(len(X), len(Y)) < 62:
            size = len(X), len(Y)
            for V, along, down in ((Y, X, False), (X, Y, True)):
                d = (V[-1] - V[0]) / (len(V) - 1)
                if len(V) > 5 and not same(V[0], V[2], along, down) and same(V[1], V[3], along, down): del V[0]
                elif same(V[0] - d, V[1], along, down): V.insert(0, V[0] - d)
                if len(V) > 5 and not same(V[-1], V[-3], along, down) and same(V[-2], V[-4], along, down): del V[-1]
                elif same(V[-1] + d, V[-2], along, down): V.append(V[-1] + d)
        self.grid = len(X), len(Y); self.X, self.Y, self.s = X, Y, float(s); self.before = None; self.shown = {}; self.hidden = self.look(); self.total = self.number()

    def look(self):
        """Every square of the board as a small picture, without its edges: rows x columns x PX x PX x 3."""
        n, m = self.grid; P = self.PX + 4; x, y, s = self.X[0] - self.s / 2, self.Y[0] - self.s / 2, self.s; f = self.eye.full; w, h = self.X[-1] + s / 2 - x, self.Y[-1] + s / 2 - y
        M = np.float32([[w / (n * P), 0, x], [0, h / (m * P), y]]); k = s / P; f = cv2.blur(f, (int(k + .5),) * 2) if k > 1.5 else f
        q = cv2.warpAffine(f, M, (n * P, m * P), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        return q.reshape(m, P, n, P, 3).transpose(0, 2, 1, 3, 4)[:, :, 2:-2, 2:-2]
    def read(self):
        """What each square shows: None when it is still covered, else its number, or -1 for something else."""
        now = self.look(); shut = np.abs(now - self.hidden).mean((2, 3, 4)) < 5; same = np.abs(now - self.before).mean((2, 3, 4)) < 2 if self.before is not None else np.zeros_like(shut); out = {}
        for j in range(self.grid[1]):
            for i in range(self.grid[0]): out[i, j] = None if shut[j, i] else self.shown[i, j] if same[j, i] and self.shown.get((i, j)) is not None else self.kind((i, j), now[j, i])
        self.before, self.shown = now, out; return out

    def number(self):
        """The number of mines, if it is written next to the board: a number that would be a sensible share of the squares."""
        f = self.eye.full; g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.int16); s = self.s; n, m = self.grid; g[max(0, int(self.Y[0] - s * .6)):int(self.Y[-1] + s * .6), max(0, int(self.X[0] - s * .6)):int(self.X[-1] + s * .6)] = np.median(g)
        far = np.abs(g - cv2.medianBlur(g.astype(np.uint8), 51)) > 60; c, lab, st = cv2.connectedComponentsWithStats(far.astype(np.uint8))[:3]; H = self.eye.H; found = set()
        ch = sorted((tuple(int(v) for v in st[i][:4]) + (i,) for i in range(1, min(c, 600)) if 8 <= st[i][3] < .12 * H and st[i][2] < 1.3 * st[i][3]), key=lambda q: q[0]); used = set()
        for q in ch:
            if q[4] in used: continue
            word = [q]
            for r in ch:
                last = word[-1]
                if r[0] > last[0] and r[0] - last[0] - last[2] < .45 * q[3] and min(r[1] + r[3], q[1] + q[3]) - max(r[1], q[1]) > .5 * q[3] and r[0] + r[2] > last[0] + last[2]: word.append(r)
            used |= {w[4] for w in word}
            gaps = [b[0] - a[0] - a[2] for a, b in zip(word, word[1:])]
            if len(word) > 3 and max(gaps) > 1.6 * np.median(gaps) + 1: word = word[int(np.argmax(gaps)) + 1:]                    # "Mines 10" written close together
            if len(word) > 4: continue
            ds = [self.dig.read(lab[w[1]:w[1] + w[3], w[0]:w[0] + w[2]] == w[4]) for w in word]
            if all(d is not None and sure > .82 for d, sure in ds): v = int("".join(str(d) for d, _ in ds)); found |= {v} if .06 * n * m <= v <= .3 * n * m else set()
        return found.pop() if len(found) == 1 else None

    def kind(self, c, small):
        """What an opened square shows: 0 to 8, or -1 for anything that is not a number. The same look always gets the same answer."""
        for look, d in self.looks:
            if np.abs(look - small).mean() < 5: return d
        x, y, a = self.X[c[0]], self.Y[c[1]], int(self.s * .36); f = cv2.cvtColor(self.eye.full[max(0, int(y) - a):int(y) + a + 1, max(0, int(x) - a):int(x) + a + 1], cv2.COLOR_BGR2LAB).astype(np.int16); bg = np.median(f.reshape(-1, 3), 0); far = np.abs(f - bg).max(2); m = far > max(28, .5 * np.percentile(far, 99))
        if far.max() < 28 or m.mean() < .015: d = 0
        else: d = max((self.digit(f, far > max(20, t * np.percentile(far, 99))) for t in (.5, .35, .65)), key=lambda z: z[1])[0]      # a pale digit is only whole at the right contrast
        self.looks = (self.looks + [(small, d)])[-60:]; return d

    def digit(self, f, m):
        """(1 to 8, how sure), or (-1, 0) if it is no digit: too solid, of many colours, or like two digits at once."""
        ys, xs = np.where(m)
        if len(ys) < 6: return -1, 0
        ink = f[m]; mixed = float(np.median(np.abs(ink - np.median(ink, 0)).max(1))); solid = len(ys) / ((np.ptp(ys) + 1) * (np.ptp(xs) + 1)); holes = cv2.connectedComponents((~np.pad(m, 1)).astype(np.uint8), connectivity=4)[0] - 2
        if solid >= .72 or mixed >= 26: return -1, 0
        d, q = self.dig.read(m, range(1, 9)); rival = self.dig.read(m, [k for k in range(1, 9) if k != d])[1]
        return (d, q) if (q > .72 or q > .6 and q - rival > .08) and (d != 8 or holes > 0) else (-1, 0)

    def near(self, c): n, m = self.grid; return [(c[0] + a, c[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and 0 <= c[0] + a < n and 0 <= c[1] + b < m]
    def press(self, p, c): self.clicked[c] = self.clicked.get(c, 0) + 1; return p.click(self.X[c[0]], self.Y[c[1]])
    def aside(self, p): return p.hold((), 50, (self.X[0] - .9 * self.s, self.Y[0] - .9 * self.s))      # a square under the mouse may light up

    def step(self):
        p = self.prog(); e = self.eye; self.n += 1
        if self.grid is None:
            self.find(e.gray, e.k)
            if self.grid is None: self.find_lines()
            if self.grid is None and e.k > 1 and self.n % 3 == 0: self.find(cv2.cvtColor(e.full, cv2.COLOR_BGR2GRAY), 1.0)
            if self.grid is None: self.why = "looking for the grid"; self.lost_long = self.n > 25; return p.hold((), 200)
            self.lost_long = False
        state = self.read(); odd = [c for c, v in state.items() if v == -1]; opened = [c for c, v in state.items() if v is not None]
        if self.lost or not self.doubted and (len(odd) >= 3 or any(c in self.clicked for c in odd)): return self.again(p, state)
        self.alive = e.t                                                                                      # a board that waits for our click is not a frozen screen
        cover = [c for c, v in state.items() if v is None]; rules = []; doubt = set()
        for c in opened:
            hood = [q for q in self.near(c) if state[q] is None]
            if not hood or state[c] < 0: continue
            self.since[c] = self.since.get(c, 0) + 1
            if state[c] == 0 and self.since[c] > 6: doubt |= set(hood)                                        # an empty square opens all its neighbours by itself. This one did not, so perhaps its number is wrong
            else: rules.append((hood, state[c]))
        if not cover: self.why = "every square is open"; return p.hold((), 200)
        P = self.P = chances(cover, rules, self.total); free = [c for c in cover if self.clicked.get(c, 0) < 3 and P[c] < .999]
        safe = [c for c in free if P[c] < 1e-9 and c not in doubt]
        if safe:
            for c in safe[:6]: self.press(p, c)
            self.why = f"{len(safe)} squares proven safe"; self.aside(p); p.commit = True; return p
        if not free: self.why = "nothing left to click"; return p.hold((), 200)
        if opened and len(free) <= len(doubt) and all(c in doubt for c in free) and self.total is not None and len(cover) <= self.total: self.why = "only mines are left"; return p.hold((), 200)
        def cost(c):
            hood = self.near(c); clear = (1 - P[c]) * float(np.prod([1 - P.get(q, 0) for q in hood])) if not any(state[q] == 0 for q in hood) else 0      # the chance that it opens a whole area
            return c in doubt and len(free) > len(doubt) and P[c] < 1e-9, round(P[c] - .1 * clear, 6), c
        c = min(free, key=cost); self.why = f"guess, {P[c]:.0%} risk"; self.press(p, c); self.aside(p); p.commit = True; return p

    def again(self, p, state):
        """The game is lost. Try, in turn, whatever might start a new one, until the board is covered again."""
        e = self.eye; self.P = {}; self.over += 1; p.commit = True
        if not self.lost: self.lost = True; self.tried = []; self.why = "lost"; return self.aside(p).hold((), 800)
        if sum(v is None for v in state.values()) > .97 * len(state): self.lost = False; self.lives += 1; self.fresh(); self.why = "a new board"; return p.hold((), 200)
        x0, x1, y0, y1 = self.X[0] - self.s * .6, self.X[-1] + self.s * .6, self.Y[0] - self.s * .6, self.Y[-1] + self.s * .6; mid = (x0 + x1) / 2
        out = [b for b in e.buttons() + [((x + w / 2) * e.k, (y + h / 2) * e.k) for x, y, w, h in rects(e.gray, .02, .4) if .6 < w / h < 8] if not (x0 < b[0] < x1 and y0 < b[1] < y1)]; out.sort(key=lambda b: abs(b[0] - mid) + (0 if b[1] < y0 else e.H))
        ways = [("key", k) for k in self.b.start] + [("click", b) for b in out] + [("click", (mid, (y0 + y1) / 2)), ("key", "r"), ("key", "Enter"), ("key", "Space")]
        for w in ways:
            q = (w[0], w[1] if w[0] == "key" else (round(w[1][0] / 12), round(w[1][1] / 12)))
            if q in self.tried: continue
            self.tried.append(q); self.why = f"lost: trying {w[0]} {q[1]} for a new game"; p.tap(w[1], 100, 50) if w[0] == "key" else self.aside(p.click(*w[1])); return p.hold((), 800)
        self.alive = e.t; self.why = "lost, and nothing starts a new game"
        if not self.doubted and any(v is None for v in state.values()): self.lost = False; self.doubted = True; self.why = "perhaps it was not lost: playing on"; return p.hold((), 200)
        if self.over % 60 == 0: self.tried = []                                                                # once in a while try everything again
        p.commit = False; return p.hold((), 200)
