"""Collecting things in a maze while others hunt us. Once the things lie on a regular grid we know the maze exactly: which places join up,
what is left, where everybody is and which way they go. Then we can look ahead: guess where each hunter may be over the next seconds
(from how hunters have behaved at junctions so far), and pick the walk that collects most for the least chance of being caught.
Until such a grid is found, or when it is lost, the plain Maze skill plays."""
import cv2, numpy as np
from maze import Maze

VEC = ((1, 0), (-1, 0), (0, 1), (0, -1)); NAME = ("right", "left", "down", "up"); BACK = (1, 0, 3, 2)
TICKS, DEEP, BEAM, SIDE = 46, 22, 110, 16      # how far ahead we look (in half cells), steps of the plan, plans kept, pixels per cell

class Grid:
    """The maze as cells and the ways between them."""
    def __init__(s, floor, dot, size, px, py, ox, oy, cols, rows, shape):
        s.floor, s.dot, s.dot_size, s.px, s.py, s.ox, s.oy, s.cols, s.rows = floor, dot, size, px, py, ox, oy, cols, rows
        s.k = max(1.0, max(px, py) / SIDE); H, W = shape[:2]; s.x0, s.y0 = max(0, int(ox - px)), max(0, int(oy - py)); s.x1, s.y1 = min(W, int(ox + cols * px)), min(H, int(oy + rows * py))
        s.size = (max(8, round((s.x1 - s.x0) / s.k)), max(8, round((s.y1 - s.y0) / s.k))); s.p = max(px, py) / s.k; s.old = 0
        cx = (ox + np.arange(cols) * px - s.x0) / s.k; cy = (oy + np.arange(rows) * py - s.y0) / s.k; s.cx, s.cy = cx, cy; f = np.linspace(0, 1, 9); w = np.array([-.16, 0, .16])
        X = cx[None, :, None, None] + 0 * cy[:, None, None, None]; Y = cy[:, None, None, None] + 0 * cx[None, :, None, None]
        s.right = s.spots(X + f[:, None] * px / s.k, Y + w * py / s.k); s.down = s.spots(X + w * px / s.k, Y + f[:, None] * py / s.k)
    def spots(s, X, Y): X, Y = np.broadcast_arrays(X, Y); W, H = s.size; ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H); return np.clip(Y, 0, H - 1).astype(int) * W + np.clip(X, 0, W - 1).astype(int), ~ok
    def look(s, full):
        im = full[s.y0:s.y1, s.x0:s.x1]; im = cv2.resize(im, s.size, interpolation=cv2.INTER_AREA) if s.k > 1 else im
        return im, (cv2.absdiff(im, np.full_like(im, s.floor)).max(2) > 38).astype(np.uint8)
    def ways(s, wall):
        """Which neighbours have nothing solid between them: (rows, cols, 2) for right and down."""
        w = wall.ravel(); return np.stack([~(w[i].astype(bool) | bad).any((2, 3)) for i, bad in (s.right, s.down)], 2)
    def full(s, x, y): return s.x0 + x * s.k, s.y0 + y * s.k

def find_grid(full):
    """Look for many small equal things in rows and columns, on any of the common colours."""
    H, W = full.shape[:2]; q = (full[::2, ::2] >> 4).astype(np.int32); v, c = np.unique((q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2], return_counts=True); best = None
    for f in v[np.argsort(-c)[:3]]:
        floor = np.array([(f >> 8 & 15) * 16 + 8, (f >> 4 & 15) * 16 + 8, (f & 15) * 16 + 8], np.uint8); fg = (cv2.absdiff(full, np.full_like(full, floor)).max(2) > 38).astype(np.uint8)
        n, _, st, ce = cv2.connectedComponentsWithStats(fg, connectivity=8); m = max(W, H); big = np.maximum(st[:, 2], st[:, 3]); ok = (st[:, 4] >= 3) & (big < .03 * m) & (np.minimum(st[:, 2], st[:, 3]) > .4 * big); ok[0] = False
        if ok.sum() < 20: continue
        size = np.median(big[ok]); ok &= abs(big - size) <= 1 + .3 * size; P = ce[ok]
        if len(P) < 20 or len(P) > 1500: continue
        def pitch(a, b):
            """The usual gap between neighbours in a row, then the grid that fits best."""
            o = np.lexsort((a, np.round(b / max(2, size)))); d = np.diff(a[o]); same = abs(np.diff(b[o])) < 2; d = d[same & (d > 1.5 * size)]
            if len(d) < 8: return None
            h = np.bincount(np.round(d).astype(int)); g = int((h + np.r_[h[1:], 0] + np.r_[0, h[:-1]]).argmax()); near = d[abs(d - g) <= 1.5]
            if len(near) < .4 * len(d): return None
            g = near.mean(); a0 = np.median(a); a0 = a[abs(a - a0).argmin()]
            for _ in range(3): i = np.round((a - a0) / g); g, a0 = np.polyfit(i, a, 1)
            return g, a0 + g * round((a.min() - a0) / g), abs(a - a0 - np.round((a - a0) / g) * g) < .2 * g
        gx, gy = pitch(P[:, 0], P[:, 1]), pitch(P[:, 1], P[:, 0])
        if gx is None or gy is None: continue
        fit = gx[2] & gy[2]
        if fit.mean() < .8 or fit.sum() < 20 or not .5 < gx[0] / gy[0] < 2: continue
        if best is None or fit.sum() > best[0]:
            P = P[fit]; dot = np.median(full[P[:, 1].round().astype(int).clip(0, H - 1), P[:, 0].round().astype(int).clip(0, W - 1)], 0); px, x, _ = gx; py, y, _ = gy; more = 3
            best = int(fit.sum()), Grid(floor, dot, size, px, py, x - more * px, y - more * py, int(round((P[:, 0].max() - x) / px)) + 1 + 2 * more, int(round((P[:, 1].max() - y) / py)) + 1 + 2 * more, full.shape)
    return best[1] if best else None

class Other:
    """Somebody else in the maze."""
    def __init__(s, x, y, color, t): s.x, s.y, s.color, s.t, s.born, s.v, s.d, s.still, s.at, s.dark = x, y, color, t, t, None, None, 0, None, None; s.me, s.was, s.old, s.s = 0.0, None, None, 1.0; s.lone = False; s.went = 0.0

class Chase(Maze):
    name = "chase"
    def __init__(self, a):
        super().__init__(a); self.g = None; self.tries = 0; self.odd = 0; self.others = []; self.home = {}; self.maybe = {}; self.first = None; self.power_t = -99.0; self.power_len = 6.0; self.lasts = []; self.wakes = []; self.power_ok = None; self.turns = {}; self.toward = [1.0, 1.0]
        self.pace = {}; self.v = None; self.vs = []; self.route = None; self.blocked = {}; self.pos = None; self.lead = .35; self.was_at = None; self.idle = 0; self.gone = 0; self.scared = False; self.plan_view = []; self.fed = -99.0; self.revive = 2.5; self.expect = None; self.sent = []; self.was_near = False; self.adrift = 0; self.waits = True; self.jams = 0; self.asks = []; self.drawn = -9.0; self.redraws = 0; self.held = self.pressed = None; self.im_was = None; self.alive = -9.0; self.here = None; self.body = None
    def marks(self): return self.plan_view if self.g else super().marks()

    # ---- the maze
    def learn(self):
        """Read the maze from this picture. True when there is one."""
        e = self.eye; self.tries += 1
        if self.tries > 12 and self.tries % 15: return False
        g = find_grid(e.full)
        if g is None: return False
        im, fg = g.look(e.full); n, lab, st, ce = cv2.connectedComponentsWithStats(fg, connectivity=8); big = np.maximum(st[:, 2], st[:, 3]) > 1.6 * g.p; big[0] = False; big[self.no_text(st, g.p)] = False; wall = big[lab]
        g.wall = wall.astype(np.uint8); g.open = g.ways(g.wall); g.score = np.where(g.open, 10, 5)
        loot, size = self.loot_seen(g, im, st, ce, big)
        if loot.sum() < 12: return False
        g.loot = loot; g.ever = loot.copy(); g.count = loot.astype(int); g.large = (loot & (size > max(1.6 * g.dot_size, g.dot_size + 2))).astype(int); g.seen0 = np.zeros(loot.shape, int); g.seen1 = np.zeros(loot.shape, int); self.close = np.zeros(loot.shape, bool)
        self.wall_color(g, im, wall, loot); small = np.array([not big[i] and st[i][4] > 3 and max(st[i][2], st[i][3]) > .5 * g.p and self.like_wall(g, im[lab == i]) for i in range(n)]) if n < 1500 else big      # short pieces of wall
        if small.any(): wall |= small[lab]; g.wall = wall.astype(np.uint8); g.open = g.ways(g.wall); g.score = np.where(g.open, 10, 5)
        self.g = g; self.build(); self.odd = 0; self.others = []; self.route = None; return self.g is not None
    def like_wall(self, g, px): return g.wall_color is not None and len(px) > 0 and np.abs(self.main_color(g, px) - g.wall_color).max() < 50
    def main_color(self, g, px): d = np.abs(px.astype(int) - g.floor.astype(int)).max(1); return np.median(px[d >= .8 * np.percentile(d, 90)], 0)      # the middle of a thin line, not its soft edges
    def wall_color(self, g, im, wall, loot):
        W, H = g.size; X = np.clip(g.cx, 0, W - 1).astype(int); Y = np.clip(g.cy, 0, H - 1).astype(int); r, c = np.nonzero(loot); a, b, d, f = r.min(), r.max() + 1, c.min(), c.max() + 1      # the colour of what stands between cells
        m = wall.copy(); m[:Y[a]] = 0; m[Y[b - 1]:] = 0; m[:, :X[d]] = 0; m[:, X[f - 1]:] = 0; g.wall_color = None
        if m.any(): g.wall_color = self.main_color(g, im[m])

    def loot_seen(self, g, im, st, ce, big):
        """Small things sitting in the middle of a cell, in the colour of the many."""
        out = np.zeros((g.rows, g.cols), bool); size = np.zeros((g.rows, g.cols)); W, H = g.size
        for i in range(1, len(st)):
            w, h = st[i][2], st[i][3]
            if big[i] or max(w, h) > .75 * g.p or min(w, h) < .45 * max(w, h): continue
            x, y = ce[i]; c = (x - g.cx[0]) / (g.px / g.k); r = (y - g.cy[0]) / (g.py / g.k); j, l = int(round(r)), int(round(c))
            if not (0 <= j < g.rows and 0 <= l < g.cols) or abs(r - j) > .17 or abs(c - l) > .17: continue
            if np.abs(im[int(y), int(x)].astype(int) - g.dot).max() > 110: continue
            out[j, l] = True; size[j, l] = max(w, h) * g.k
        return out, size

    def build(self):
        """Cells, half-way points between them, and tables for the look-ahead."""
        g = self.g; R, C = g.rows, g.cols; op = g.open; adj = {}
        def join(a, b, d): adj.setdefault(a, {})[d] = b; adj.setdefault(b, {})[BACK[d]] = a
        for r, c in np.argwhere(op[..., 0]): join((r, c), (r, c + 1), 0) if c + 1 < C else None
        for r, c in np.argwhere(op[..., 1]): join((r, c), (r + 1, c), 2) if r + 1 < R else None
        adj = {(int(a), int(b)): {d: (int(q[0]), int(q[1])) for d, q in v.items()} for (a, b), v in adj.items()}; ever = {(int(a), int(b)) for a, b in np.argwhere(g.ever)}
        cs = [c for r, c in adj]; rs = [r for r, c in adj]; lo, hi, top, bot = min(cs), max(cs), min(rs), max(rs); self.span = (hi - lo + 2, bot - top + 2); pic = self.im0(g)
        def out(cell, d):
            """Can we walk off the picture here? Only when no wall stands in the way."""
            v = VEC[d]; W, H = g.size
            edge = False
            for f in np.linspace(.2, 1.4, 16):
                x, y = g.cx[cell[1]] + v[0] * f * g.px / g.k, g.cy[cell[0]] + v[1] * f * g.py / g.k
                if not (0 <= x < W and 0 <= y < H): return True
                if g.wall[int(y), int(x)]:
                    edge = True
                    if g.wall_color is None or np.abs(pic[int(y), int(x)].astype(int) - g.wall_color).max() < 60: return False
            return edge
        for r in range(R):                                                       # a way out on one side that comes back on the other
            a, b = (r, lo), (r, hi)
            if a in adj and b in adj and hi - lo > 4 and out(a, 1) and out(b, 0): v = (r, -9); adj[v] = {0: a, 1: b}; adj[a][1] = v; adj[b][0] = v
        for c in range(C):
            a, b = (top, c), (bot, c)
            if a in adj and b in adj and bot - top > 4 and out(a, 3) and out(b, 2): v = (-9, c); adj[v] = {2: a, 3: b}; adj[a][3] = v; adj[b][2] = v
        part, seen = [], set()                                                   # keep the part of the maze that holds the loot
        for s in ever:
            if s in seen or s not in adj: continue
            st, comp = [s], {s}
            while st:
                q = st.pop()
                for n in adj[q].values():
                    if n not in comp: comp.add(n); st.append(n)
            seen |= comp; part.append((len(comp & ever), sorted(comp)))
        if not part: self.g = None; return
        keep = set(max(part)[1]); done = set()
        for s in sorted(keep):                                                   # a pocket with nothing in it and one way in is not for us (the hunters' home, say)
            if s in ever or s in done or s not in keep: continue
            st, comp, doors = [s], {s}, 0
            while st:
                q = st.pop()
                for n in adj[q].values():
                    if n in ever: doors += 1
                    elif n not in comp and n in keep: comp.add(n); st.append(n)
            done |= comp
            if doors <= 1: keep -= comp
        self.cells = sorted(keep); self.idx = {c: i for i, c in enumerate(self.cells)}; n = len(self.cells); self.nb = np.full((n, 4), -1)
        for c, i in self.idx.items():
            for d, q in adj[c].items():
                if q in self.idx: self.nb[i, d] = self.idx[q]
        A = np.zeros((n, n), np.float32); I, D = np.nonzero(self.nb >= 0); A[I, self.nb[I, D]] = 1; self.dist = np.full((n, n), 99, np.int16); now = np.eye(n, dtype=bool); k = 0      # steps between all pairs
        while now.any() and k < 99: self.dist[now] = k; k += 1; now = ((now @ A) > 0) & (self.dist == 99)
        half = {}; self.mid = np.full((n, 4), -1)                                # half-way points get numbers after the cells
        for i, d in zip(I, D):
            q = self.nb[i, d]; key = (min(i, q), max(i, q), d // 2)
            self.mid[i, d] = half.setdefault(key, n + len(half))
        N = self.N = n + len(half); xy = np.zeros((N, 2))
        for i, (r, c) in enumerate(self.cells): xy[i] = (lo - 1 if c == -9 else c, top - 1 if r == -9 else r)
        for i, d in zip(I, D): xy[self.mid[i, d]] = xy[i] + np.array(VEC[d]) * .5 if self.cells[i][0] >= 0 and self.cells[i][1] >= 0 else xy[self.mid[i, d]]
        self.xy = xy
        # someone walking: a state is "on the way out of this cell in this direction"; at the next cell it chooses again
        S = self.S = {(int(i), int(d)): e for e, (i, d) in enumerate(zip(I, D))}; self.M = len(S); links = []; self.kinds = []
        for (i, d), e in S.items():
            q = int(self.nb[i, d]); sides = sum(self.nb[q, x] >= 0 for x in range(4) if x // 2 != d // 2)
            for w in range(4):
                if self.nb[q, w] >= 0: links.append((e, S[q, w], self.nb[q, w], q)); self.kinds.append((bool(self.nb[q, d] >= 0), sides, 0 if w == d else 2 if w == BACK[d] else 1))
        self.lf, self.lt, self.cto, self.cfrom = np.array(links, int).T; self.pred = np.full((self.M, 4), -1); self.on = np.full((N, 4), self.M); fill = np.zeros(self.M, int)      # pred: ways into a state; on: states that end on a cell, or pass a half-way point
        for j, z in enumerate(self.lt): self.pred[z, fill[z]] = j; fill[z] += 1
        for (i, d), e in S.items(): self.on[self.nb[i, d], d] = e; self.on[self.mid[i, d], d] = e
        self.kern = None; self.body_r = None

    def im0(self, g): return g.look(self.eye.full)[0]

    def near_table(self):
        """How likely two bodies touch when one is on point a and the other on point b."""
        g = self.g; r = float(np.clip((self.body or g.px) / g.px, .7, 1.8))
        if self.kern is not None and abs(r - self.body_r) < .15: return
        d = np.abs(self.xy[:, None] - self.xy[None]); d = np.minimum(d, np.abs(np.array(self.span) - d)); e = np.hypot(d[..., 0], d[..., 1]); n = len(self.cells)
        G = np.full((self.N, self.N), 99.0); G[:n, :n] = self.dist * 2                                                # walking distance in half cells: a wall between us keeps us safe
        for i, dd in np.argwhere(self.mid >= 0): h = self.mid[i, dd]; G[h, :n] = np.minimum(G[h, :n], G[i, :n] + 1)
        G[:n, n:] = G[n:, :n].T
        for i, dd in np.argwhere(self.mid >= 0): h = self.mid[i, dd]; G[h, n:] = np.minimum(G[h, n:], G[i, n:] + 1)
        G[range(self.N), range(self.N)] = 0
        k = np.where(e < .95 * r, 1.0, np.where(e < 1.05 * r, self.p["chase_edge"], np.where(e < 1.55 * r, self.p["chase_shell"], 0))); k[G > 2 * r + 1.5] = 0; self.kern = k.astype(np.float32); self.body_r = r

    def watch(self):
        """Keep the maze and what is left up to date, and find everybody in it. False when the picture no longer fits."""
        g, e = self.g, self.eye; im, fg = g.look(e.full); solid = cv2.dilate(g.wall, np.ones((3, 3), np.uint8)); n, lab, st, ce = cv2.connectedComponentsWithStats(fg, connectivity=8); size = np.maximum(st[:, 2], st[:, 3]); big = size > 1.6 * g.p; g.wall &= fg; n_in = np.bincount(lab.ravel(), g.wall.ravel(), n); huge = size > 3.2 * g.p; big = huge | (n_in > .6 * st[:, 4]) & (size > .5 * g.p); big[0] = False; big[self.no_text(st, g.p)] = False; wall = big[lab].astype(np.uint8); now = g.ways(wall); r, c = np.array([q for q in self.cells if min(q) >= 0]).T; want = np.zeros(g.loot.shape, bool); want[r, c] = True
        was = g.open[want]; odd = float((now[want] != was).mean()); self.odd = self.odd + 1 if odd > .2 else 0
        if self.odd >= 5: self.g = None; self.tries = 0; return False
        if odd <= .2:
            g.score = np.clip(g.score + np.where(now, 2, -1), 0, 14); new = np.where(g.score >= 9, True, np.where(g.score <= 1, False, g.open)); self.changed = getattr(self, "changed", 0) + 1 if (new != g.open)[cv2.dilate(want.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0].any() else 0
            if self.changed: g.open = new; g.wall = wall if odd == 0 else g.wall; self.build(); self.route = None
            if self.g is None: return False
        seen, size2 = self.loot_seen(g, im, st, ce, big); g.count += seen; g.large += seen & (size2 > max(1.6 * g.dot_size, g.dot_size + 2)); g.seen1 = np.where(seen, g.seen1 + 1, 0); g.seen0 = np.where(seen, 0, g.seen0 + 1)
        lost = (g.seen1 == 4) & ~want                                            # a thing to collect where we thought there was no way: draw the map again
        if lost.any() and self.redraws < 12 and self.eye.t - self.drawn > 3: self.drawn = self.eye.t; self.redraws += 1; g.ever |= lost; self.build(); self.route = self.expect = None
        if self.g is None: return False
        if self.gone and self.gone < 100 and self.im_was is not None and self.im_was.shape == im.shape:            # between lives: a countdown means wait. Things to collect that pulse don't count
            d = (cv2.absdiff(im, self.im_was).max(2) > 40).astype(np.uint8); j, l = np.nonzero(g.ever); h = int(.5 * g.p) + 1
            for x, y in zip(g.cx[l].astype(int), g.cy[j].astype(int)): d[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1] *= not self.strong_was[int(round((y - g.cy[0]) / (g.py / g.k))), int(round((x - g.cx[0]) / (g.px / g.k)))]
            if d.sum() > 5: self.alive = self.eye.t
        self.im_was, self.strong_was = im, self.strong()
        rest = fg & (1 - solid); n, lab, st, ce = cv2.connectedComponentsWithStats(rest, connectivity=8); me = None; found = []; st[self.no_text(st, g.p), 2:] = 0
        ghostly = self.dim(g, im, solid); parts = [(lab, st, i) for i in range(1, n)] + ([(ghostly[0], ghostly[1], i) for i in range(1, len(ghostly[1]))] if ghostly else [])
        for lab, st, i in parts:
            x, y, w, h, a = st[i]
            if ghostly and st is not ghostly[1] and any(q[2] and q[0] - 2 <= x + w / 2 <= q[0] + q[2] + 2 and q[1] - 2 <= y + h / 2 <= q[1] + q[3] + 2 for q in ghostly[1][1:]): continue        # the eyes of a shadow
            if max(w, h) < .5 * g.p or a < .16 * g.p * g.p or max(w, h) > 3.2 * g.p: continue
            box = im[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i]; 
            if self.hot is not None:
                mine = np.abs(box.astype(np.int16) - self.hot).max(1) < 60
                if mine.mean() > .25: 
                    ys, xs = np.nonzero((lab[y:y + h, x:x + w] == i)); xs, ys = xs[mine] + x, ys[mine] + y; m = mine.sum(); bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
                    if max(bw, bh) < 1.7 * g.p and m > .1 * g.p * g.p: found.append((m, (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2, max(bw, bh)))
                    if mine.mean() > .6: continue
                    box = box[~mine]; keep = ~mine; ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i); xs, ys = xs[keep] + x, ys[keep] + y
                    if keep.sum() < .16 * g.p * g.p: continue
                    x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            code = (box >> 5).astype(int) @ np.array([64, 8, 1]); v, c = np.unique(code, return_counts=True); lum = [cc * (1.6 if (max(q >> 6, q >> 3 & 7, q & 7) - min(q >> 6, q >> 3 & 7, q & 7)) > 1 else 1) for q, cc in zip(v, c)]; col = np.median(box[code == v[int(np.argmax(lum))]], 0)
            if self.hot is not None:                                               # our own soft edge is not somebody else
                q, r_ = col - g.floor, self.hot - g.floor.astype(int); z = float(q @ r_) / max(1.0, float(r_ @ r_))
                if .1 < z < .92 and np.abs(q).max() > 50 and np.abs(q - z * r_).max() < 35: continue
            if max(w, h) < .8 * g.p:                                               # a big thing to collect, lying still in its cell
                j, l = int(round((y + h / 2 - g.cy[0]) / (g.py / g.k))), int(round((x + w / 2 - g.cx[0]) / (g.px / g.k)))
                if 0 <= j < g.rows and 0 <= l < g.cols and seen[j, l]: continue
            me = me or []; me.append([x + w / 2, y + h / 2, max(w, h) / g.p, col])
        near = [q for q in found if self.on_grid(q[1], q[2]) is not None and (self.pos is not None or not self.body or q[3] * g.k > .65 * self.body)]; self.mine = near; self.bodies = [q for q in me or [] if self.on_grid(q[0], q[1], 1.0) is not None]      # when we come back we come back whole: letters of a message are smaller
        return True

    def no_text(self, st, p):
        """Small things side by side in a long row, all about as tall, are letters: nobody is there."""
        i = 1 + np.flatnonzero((st[1:, 3] > .3 * p) & (st[1:, 3] < .85 * p) & (st[1:, 2] < 6 * p)); q = sorted((int(st[j, 1] + st[j, 3]), int(st[j, 0]), int(st[j, 2]), int(st[j, 3]), int(j)) for j in i); text = []; k = 0
        while k < len(q):                                                    # one line of writing at a time: everything that ends at the same height
            line = [z for z in q[k:k + 60] if z[0] - q[k][0] < .25 * p]; k += len(line); run = []
            for z in sorted(line, key=lambda z: z[1]) + [(0, 1e9, 0, 1, 0)]:
                if run and (z[1] - run[-1][1] - run[-1][2] >= .6 * p or not .6 < z[3] / run[0][3] < 1.7):
                    if len(run) >= 5 or len(run) >= 3 and run[-1][1] + run[-1][2] - run[0][1] > 4.5 * p: text += [u[4] for u in run]
                    run = []
                run.append(z)
        return text
    def dim(self, g, im, solid):
        """Hunters we have eaten may go on as a shadow that is hardly darker or lighter than the floor. Look for one only after a meal."""
        if self.eye.t - max(self.fed, self.power_t) > 20: return None
        d = cv2.absdiff(im, np.full_like(im, g.floor)).max(2); m = ((d > 14) & (solid == 0)).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if st[i][4] < .25 * g.p * g.p or np.median(d[lab == i]) > 60: st[i][2:] = 0
        return lab, st

    def lives(self):
        """Many games draw our spare lives beside the maze. If exactly one of those in the maze has a twin outside it, that is us."""
        g, e = self.g, self.eye; here = [b for b in self.bodies if self.on_grid(b[0], b[1]) is not None and .6 < b[2] < 1.7]; twins = []
        if len(here) < 2: return
        r, c = np.nonzero(g.ever); k = e.k; img = e.img.astype(np.int16).copy(); x0, x1, y0, y1 = [int(v / k) for v in (g.ox + (c.min() - .6) * g.px, g.ox + (c.max() + .6) * g.px, g.oy + (r.min() - .6) * g.py, g.oy + (r.max() + .6) * g.py)]; p = g.p * g.k / k
        for b in here:
            m = (np.abs(img - b[3].astype(np.int16)).max(2) < 50).astype(np.uint8); m[max(0, y0):y1, max(0, x0):x1] = 0; n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); s = b[2] * p
            twins.append(any(.6 * s < max(q[2], q[3]) < 1.4 * s and min(q[2], q[3]) > .5 * s and q[4] > .3 * s * s for q in st[1:]))
        if sum(twins) == 1: b = here[twins.index(True)]; self.hot = b[3].astype(np.int16); self.body = b[2] * g.p * g.k; self.pos = None; self.watch()

    def on_grid(self, x, y, far=.75):
        """Nearest cell (its number), or None when that is far away."""
        g = self.g; c, r = (x - g.cx[0]) / (g.px / g.k), (y - g.cy[0]) / (g.py / g.k); best = None
        for i in {int(np.floor(c)), int(np.ceil(c))}:
            for j in {int(np.floor(r)), int(np.ceil(r))}:
                q = self.idx.get((j, i))
                if q is not None and (best is None or abs(c - i) + abs(r - j) < best[0]): best = (abs(c - i) + abs(r - j), q)
        return best[1] if best and best[0] < far + .3 else None

    def place(self, x, y, d=None):
        """Where on the maze this is: (cell it comes from, direction, how far along 0..1). d: the direction it is thought to go."""
        g = self.g; i = self.on_grid(x, y, 1.1)
        if i is None: return None
        r, c = self.cells[i]; a, b = (x - g.cx[0]) / (g.px / g.k) - c, (y - g.cy[0]) / (g.py / g.k) - r
        if max(abs(a), abs(b)) < .12: return i, d if d is not None and self.nb[i, d] >= 0 else None, 0.0
        w = (0 if a > 0 else 1) if abs(a) >= abs(b) else (2 if b > 0 else 3); f = min(1, abs(a if w < 2 else b))
        if self.nb[i, w] < 0: return i, d if d is not None and self.nb[i, d] >= 0 else None, 0.0
        if d is not None and d == BACK[w]: return int(self.nb[i, w]), d, 1 - f       # coming toward this cell
        return i, w, f

    # ---- everybody else
    def follow(self):
        g, t = self.g, self.eye.t; old = self.others; new = []; dt = self.eye.dt; pairs = []; P = g.p
        for i, o in enumerate(old):
            v = (o.v or 0) * P * (t - o.t); d = VEC[o.d] if o.d is not None else (0, 0)
            for j, (x, y, s, col) in enumerate(self.bodies):
                far = abs(x - o.x) + abs(y - o.y); miss = min(abs(x - o.x - d[0] * v) + abs(y - o.y - d[1] * v), far + .3 * P); same = np.abs(col - o.color).max() < 50
                if far < (3.2 if same else 2.6) * P * max(1, (t - o.t) / .2) ** .5: pairs.append((miss / P + (0 if same else 1.0), i, j))
        used, taken = {}, set(); turned = []
        for c, i, j in sorted(pairs):
            if i not in used and j not in taken: used[i] = j; taken.add(j)
        for i, o in enumerate(old):
            if i in used:
                x, y, s, col = self.bodies[used[i]]; dx, dy = x - o.x, y - o.y; gap = t - o.t; far = abs(dx) + abs(dy); before = o.at
                if far > .25 * P: o.lone = False
                if far > .25 * P: d = (0 if dx > 0 else 1) if abs(dx) > abs(dy) else (2 if dy > 0 else 3)
                else: d = o.d
                at = self.place(x, y, d)
                if at and far > .25 * P and at[1] is not None and at[1] // 2 != d // 2:                                       # it turned a corner: which way along the new corridor?
                    w = (0 if dx > 0 else 1) if at[1] < 2 else (2 if dy > 0 else 3); at = self.place(x, y, w) if abs(dx if w < 2 else dy) > .1 * P else at
                if at: d = at[1] if at[1] is not None else d
                kind = self.kind(col, t)
                if gap < .3 and .3 * P < far < 3 * P: self.pace.setdefault(kind, []).append(far / P / gap); self.pace[kind] = self.pace[kind][-60:]
                o.went = far / P
                if gap < .3: o.still = o.still + 1 if far < .1 * P else 0
                if gap < .3 and before and at: self.study(before, at, far / P)
                if np.abs(col - o.color).max() > 90 and kind != "shadow" and o.kind == "usual" and gap < .3 and not o.lone and self.pos is not None: turned.append(col)
                if kind == "shadow" and o.kind != "shadow": self.fed = o.dark = t
                if kind != "shadow" and o.kind == "shadow" and o.dark: self.wakes = (self.wakes + [t - o.dark])[-3:]; self.revive = min(self.wakes); o.dark = None
                if kind == "usual" and o.kind == "scared" and gap < .3 and 1 < t - self.power_t < 15: self.lasts = (self.lasts + [t - self.power_t - .1])[-3:]; self.power_len = min(self.lasts)          # how long fear lasts, seen on one of them
                o.x, o.y, o.color, o.t, o.at, o.d, o.kind, o.s = x, y, col, t, at, d, kind, s
                p = self.pace.get(kind, []); o.v = float(np.percentile(p, 60)) if len(p) > 4 else (self.v or 5.0); new.append(o)
            elif o.kind == "scared" and self.pos and abs(o.x - self.pos[0]) + abs(o.y - self.pos[1]) < 2 * P: self.fed = t
            elif t - o.t < 1.3 and o.kind != "shadow": new.append(o)
        for i, o in enumerate(old):                                          # gone round the edge of the maze: it comes back where its walk leads
            if i in used or not o.at or o.at[1] is None or not .1 < t - o.t < 1.5: continue
            q = self.walk(o.at, o.at[1], (o.v or 5.0) * (t - o.t)); u = self.spot(q)
            for j, (x, y, s, col) in enumerate(self.bodies):
                if j in taken or abs((x - g.cx[0]) / (g.px / g.k) - u[0]) + abs((y - g.cy[0]) / (g.py / g.k) - u[1]) > 1.6 or np.abs(col - o.color).max() > 90 or self.on_grid(x, y) is None: continue
                d = q[1] if q[1] is not None else o.at[1]; at = self.place(x, y, d)
                if at: o.x, o.y, o.t, o.at, o.d, o.s = x, y, t, (at[0], d, at[2]) if at[1] == d else at, d, s; o.lone = False; used[i] = j; taken.add(j); new = [z for z in new if z is not o] + [o]; break
        for j, (x, y, s, col) in enumerate(self.bodies):
            if j in taken or self.on_grid(x, y) is None: continue
            if self.pos and s < .75 and abs(x - self.pos[0]) + abs(y - self.pos[1]) < P: continue
            o = Other(x, y, col, t); o.s = s; o.lone = True; o.kind = self.kind(col, t); o.at = self.place(x, y); o.dark = self.fed if o.kind == "shadow" and t - self.fed < 6 else None; p = self.pace.get(o.kind, []); o.v = float(np.percentile(p, 60)) if len(p) > 4 else (self.v or 5.0); new.append(o)
        self.others = new[:10]
        if len(turned) >= 2 and len(turned) >= .6 * sum(o.t == t for o in self.others) and max(np.abs(c - turned[0]).max() for c in turned) < 60 and t - self.power_t > 1:              # several change to one colour at once: the hunt has turned
            self.power_t = t - .1; self.scared = False; self.ends = 0
            for o in self.others: o.kind = self.kind(o.color, t)
        worn = {tuple(int(c) // 32 for c in o.color) for o in self.others if o.t == t and o.kind == "usual"} if t - self.power_t > max(12, self.power_len + 2) else ()
        if worn and self.first is None: self.first = t
        for k in worn:                                                       # colours they wear when nothing special is going on: those of the first seconds, and any other that lasts
            self.home[k] = self.home.get(k, 0) + 1 if t - self.first < 5 or k in self.home else self.maybe.get(k, 0) // 60; self.maybe[k] = self.maybe.get(k, 0) + 1
            if not self.home[k]: del self.home[k]
        now = [o for o in self.others if o.t == t]; sc = [o for o in now if o.kind == "scared"]
        if t - self.power_t > .5 and self.power_t > 0 and not self.scared and t - self.power_t < 1.5 and now:
            if sc: self.scared = True; self.power_ok = True
            elif t - self.power_t > 1.2 and self.power_ok is None: self.power_ok = False
        if self.scared and now and not sc and any(o.kind == "usual" for o in now): 
            self.ends = getattr(self, "ends", 0) + 1
            if self.ends >= 2: self.scared = False; self.ends = 0
        elif sc: self.ends = 0; self.last_scared = t
    def kind(self, col, t):
        if np.abs(np.array(col) - self.g.floor).max() < 60 and self.power_t > 0: return "shadow"
        if t - self.power_t > 15 or not self.home: return "usual"
        k = np.array(col) / 32 - .5; top = max(self.home.values()); return "usual" if any(n >= min(3, top) and np.abs(np.array(h) - k).max() < 1.6 for h, n in self.home.items()) else "scared"
    def study(self, a, b, far):
        """Learn how they choose at junctions."""
        if a[1] is None or b[1] is None or not .3 < far < 2.6: return
        c = int(self.nb[a[0], a[1]]); 
        if c < 0 or (a[0], a[1]) == (b[0], b[1]) or c != b[0] or b[2] < .1: return
        d, w = a[1], b[1]; sides = [x for x in range(4) if x // 2 != d // 2 and self.nb[c, x] >= 0]; straight = self.nb[c, d] >= 0
        if not sides or (not straight and len(sides) == 1): return
        q = self.turns.setdefault((bool(straight), len(sides)), [1.0, 1.0 * len(sides), .1]); q[0 if w == d else 2 if w == BACK[d] else 1] += 1
        if self.pos is not None and self.here is not None:
            D = self.dist[self.here]; opts = [x for x in sides + ([d] if straight else [])]
            if w in opts and len({int(D[self.nb[c, x]]) for x in opts}) > 1: best = min(opts, key=lambda x: D[self.nb[c, x]]); self.toward[0] += w == best; self.toward[1] += 1 / len(opts)

    def guess(self, here, start):
        """Chance that each of them touches each point, for every half step from the moment our reply lands."""
        n = len(self.cells); G = len(self.others)
        if not G: return np.zeros((TICKS, 0, self.N), np.float32)
        pull = np.clip(self.toward[0] / self.toward[1], .6, 3.0) if self.toward[1] > 12 else 1.15; D = self.dist[here]; v = max(1.0, self.v); t = self.eye.t; table = {}; w = np.empty(len(self.kinds), np.float32)
        for j, key in enumerate(self.kinds):
            if key not in table: straight, sides, k = key; q = self.turns.get((straight, sides), [1.0, 1.0 * sides, .1]); table[key] = max(1e-4, q[k] / sum(q) / (max(1, sides) if k == 1 else 1))
            w[j] = table[key]
        w = w * np.where(D[self.cto] < D[self.cfrom], pull, 1.0); w = np.append(w / np.bincount(self.lf, w, self.M)[self.lf], 0).astype(np.float32); W, F = w[self.pred], np.append(self.lf, 0)[self.pred]
        p = np.zeros((G, self.M + 1), np.float32); off = np.zeros(G); speed = np.zeros(G); first = np.zeros(G, int)
        for i, o in enumerate(self.others):
            if not o.at: off[i] = 1; continue
            a, d, f = o.at; h = f * 2; first[i] = a
            if d is None or self.nb[a, d] < 0 or f < .02:                      # standing on a cell: it chooses there, knowing where it came from if we do
                b = -1 if d is None else int(self.nb[a, BACK[d]])
                if b >= 0: p[i, self.S[b, d]] = 1; h = 2.0
                else:
                    ws = [x for x in range(4) if self.nb[a, x] >= 0]
                    for x in ws: p[i, self.S[a, x]] = 1 / len(ws)
                    h = 0.0
            else:
                p[i, self.S[a, d]] = 1
                if o.lone: p[i, self.S[a, d]] = .5; p[i, self.S[int(self.nb[a, d]), BACK[d]]] = .5                            # just turned up: it may be going either way
            speed[i] = 0 if o.still > 6 else (o.v or v) * 2; off[i] = h + (t - o.t) * speed[i]
        J = np.floor(off + (start + np.arange(TICKS)[:, None] * .5 / v) * speed + .5).astype(int); m = np.maximum(0, (J - 1) // 2); P = [p]      # half steps walked by each at each moment
        for _ in range(int(m.max())): q = np.zeros_like(p); q[:, :-1] = (P[-1][:, F] * W).sum(2); P.append(q)
        Z = np.stack(P)[:, :, self.on].sum(3); cell, half = Z[..., :n] @ self.kern[:n], Z[..., n:] @ self.kern[n:]; g = np.arange(G)
        return np.minimum(np.where((J == 0)[..., None], self.kern[first], np.where((J % 2 == 1)[..., None], half[m, g], cell[m, g])), 1)

    # ---- the plan
    def step(self):
        e, t = self.eye, self.eye.t
        if self.g is None and not self.learn(): return super().step()
        if not self.watch(): return super().step()
        g = self.g; P = g.p
        if self.hot is None: self.lives()
        if self.hot is None or self.gone > 60:
            if self.gone > 60: self.hot = self.pos = self.route = None; self.gone = 0; self.others = []
            if not self.whoami(): return self.probe()
        last = self.pos; pick = None
        if self.mine:
            pick = min(self.mine, key=lambda q: abs(q[1] - last[0]) + abs(q[2] - last[1]) - .02 * q[0]) if last else max(self.mine)
            if last and abs(pick[1] - last[0]) + abs(pick[2] - last[1]) > 3.5 * P: pick = max(self.mine); last = None
        if pick is None:
            self.gone += 1; self.why = "waiting to come back"; self.sweep(); self.follow() if self.gone < 4 else setattr(self, "others", [])
            if self.gone < 3 and self.route: return self.prog().hold(self.b.dirs.get(self.dir), 400)                          # hidden for a moment, or on the way round the edge
            self.pos = None; self.route = None; self.expect = None; self.sent = []; self.was_near = False; return self.prog().hold((), 200)
        back = self.gone > 2 or last is None; self.gone = 0; x, y = pick[1], pick[2]; self.pos = (x, y); fx, fy = g.full(x, y); self.me.pos = (fx, fy); self.me.sure = 0; self.body = .95 * self.body + .05 * pick[3] * g.k if self.body else pick[3] * g.k; self.near_table()
        i = self.on_grid(x, y, 1.1)
        if i is None: self.why = "off the map"; return super().step()
        self.here = i; moved = (abs(x - last[0]) + abs(y - last[1])) / P if last else None; self.eat(x, y, last); self.follow(); lively = any(o.t == t and o.went > .2 for o in self.others)
        if moved is not None and self.route and .15 < e.dt < .3:
            if moved > .3: self.vs = (self.vs + [moved / e.dt])[-25:]; self.v = sorted(self.vs)[int(len(self.vs) * .7)]; self.idle = 0
            elif moved < .12: self.idle += 1
        if back: self.idle = 0
        v = self.v = self.v or 5.0; at, d, f = self.landing(x, y, last, v)
        q = self.place(x, y); key = self.held
        if q and q[1] is not None and .15 < q[2] < .85 and key is not None and key // 2 != q[1] // 2 and moved is not None and (lively or moved > .3):      # we asked for a turn before the corner: did that stop us?
            self.jams = self.jams + 1 if moved < .12 else max(-3, self.jams - 1)
            if self.waits and self.jams >= 2: self.waits = False; self.lead = 0.0; self.blocked = {}
            elif not self.waits and self.jams < 0: self.waits = True; self.lead = .35
        self.held = self.pressed
        if self.idle >= 3 and lively:                                                                       # we keep pushing and nothing gives: that way is shut
            a = self.route[0] if self.route and len(self.route) > 1 else None; want = self.route_dir(0) if a is not None else None
            q = self.on_grid(x, y, .3)
            if q is not None:
                w = self.pressed
                if w is not None: self.blocked[q, w] = t + 20
            self.idle = 0; at, d, f = self.place(x, y); fresh = True; self.expect = None
        else: fresh = back or self.idle >= 1
        if self.adrift > 15: self.adrift = 0; self.waits = True; self.jams = 0; self.asks = []; self.held = self.pressed = None; self.im_was = None; self.alive = -9.0; self.here = None; self.hot = None; self.me.votes = {}; self.me.pos = self.pos = self.route = None; self.why = "that was not me"; return self.prog().hold((), 200)      # it does not go where we send it
        plan = self.think(at, d, f, v)
        if not plan: self.why = "no plan"; return super().step()
        return self.press(plan, d, f, v, fresh)

    def whoami(self):
        """Everything that moves is followed; the one that goes where we push is us."""
        self.sweep(); self.follow(); g, t, P = self.g, self.eye.t, self.g.p; key = self.asks[-2] if len(self.asks) > 1 else None
        for o in self.others:
            was, o.was = o.was, (o.x, o.y, t)
            if o.t != t or key is None or was is None or t - was[2] > .3: continue
            a = self.place(was[0], was[1]); dx, dy = o.x - was[0], o.y - was[1]; far = (abs(dx) + abs(dy)) / P; d = (0 if dx > 0 else 1) if abs(dx) > abs(dy) else (2 if dy > 0 else 3)
            if not a: continue
            free = a[1] // 2 == key // 2 if a[1] is not None and .25 < a[2] < .75 else self.nb[a[0], key] >= 0
            o.me += (2.0 if o.old != key else .8) if far > .25 and d == key else -2.0 if far > .25 and free else -1.0 if free else .3 if far < .1 else -.3
            if far > .25: o.old = d
        top = sorted((o for o in self.others if o.t == t), key=lambda o: -o.me)
        if top and top[0].me > 2.5 and (len(top) == 1 or top[0].me - top[1].me > 2): o = top[0]; self.hot = o.color.astype(np.int16); self.body = o.s * P * g.k; self.others = []; self.pos = None; self.gone = 0; self.watch(); return True
        return False
    def probe(self):
        """Push where the likeliest one could go but is not going, and see who follows."""
        t = self.eye.t; top = max((o for o in self.others if o.t == t), key=lambda o: o.me, default=None); n = len(self.asks); self.why = f"finding myself among {len(self.others)}"
        if n % 3 and self.asks[-1] is not None: w = self.asks[-1]
        else:
            ways = [w for w in range(4) if top is None or self.nb[self.place(top.x, top.y)[0] if self.place(top.x, top.y) else 0, w] >= 0]; ways = [w for w in ways if top is None or w != top.old] or ways or [0]; w = ways[(n // 3) % len(ways)]
        self.asks = (self.asks + [w])[-60:] if n < 60 else self.asks[-30:] + [w]; self.dir = NAME[w]; return self.prog().hold(self.b.dirs.get(NAME[w]), 300)

    def sweep(self): g = self.g; g.loot = g.loot & ~((g.seen0 >= 2) & self.close); g.loot = np.where(g.seen1 >= 2, True, np.where(g.seen0 > 12, False, g.loot)); g.ever |= g.loot & (g.seen1 >= 3)
    def eat(self, x, y, last):
        """What we pass over is gone. A few things are bigger than the rest: those may turn the hunt around."""
        g, t = self.g, self.eye.t; before = g.loot.copy(); c, r = (x - g.cx[0]) / (g.px / g.k), (y - g.cy[0]) / (g.py / g.k); pts = [(c, r)]; near = np.abs(np.arange(g.cols) - c)[None] + np.abs(np.arange(g.rows) - r)[:, None] < 1.3; self.close = near | self.was_near; self.was_near = near; self.sweep()
        if last: c0, r0 = (last[0] - g.cx[0]) / (g.px / g.k), (last[1] - g.cy[0]) / (g.py / g.k); pts += [(c0 + (c - c0) * q, r0 + (r - r0) * q) for q in (.33, .67)] if min(abs(c - c0), abs(r - r0)) < .2 else [(c, r0), (c0, r)]
        for a, b in pts:
            i, j = int(round(a)), int(round(b))
            if 0 <= i < g.cols and 0 <= j < g.rows and abs(a - i) < .45 and abs(b - j) < .45 and g.loot[j, i]:
                if g.seen1[j, i] == 0: g.loot[j, i] = False
        hit = before & ~g.loot; strong = self.strong()
        if (hit & strong).any(): self.power_t = t; self.scared = False; self.ends = 0
    def strong(self):
        """The few that are bigger than the rest, at least most of the time (they may pulse)."""
        g = self.g; big = g.ever & (g.large >= np.minimum(3, g.count)) & (g.large > .3 * g.count); return big if g.ever.sum() > 5 * big.sum() else big & False

    def route_dir(self, k):
        a, b = self.route[k], self.route[k + 1]; w = np.flatnonzero(self.nb[a] == b); return int(w[0]) if len(w) else None
    def walk(self, at, key, far):
        """Walk 'far' cells from 'at' with a key held down. A turn waits until there is a way; turning right back does not."""
        a, w, f = at; key = w if key is None else key
        for _ in range(12):
            if w is not None and f > 0 and key == BACK[w]: a, w, f = int(self.nb[a, w]), key, 1 - f
            if not self.waits and w is not None and .1 <= f and key // 2 != w // 2: return a, w, f                                  # in some games a turn asked for too early just stops us
            if w is None or f < .1:
                w = key if key is not None and self.nb[a, key] >= 0 else w
                if w is None or self.nb[a, w] < 0: return a, None, 0.0
            if far < 1 - f: return a, w, f + far
            far -= 1 - f; a, f = int(self.nb[a, w]), 0.0
        return a, w, f
    def spot(self, at): a, w, f = at; q = self.xy[a]; return (q[0], q[1]) if w is None else (q[0] + VEC[w][0] * f, q[1] + VEC[w][1] * f)
    def landing(self, x, y, last, v):
        """Where we will be when this reply takes effect: the keys we already sent go on until then."""
        g = self.g; c, r = (x - g.cx[0]) / (g.px / g.k), (y - g.cy[0]) / (g.py / g.k); way = None; off = 9
        if self.expect is not None: e = self.spot(self.expect); off = abs(e[0] - c) + abs(e[1] - r); way = self.expect[1] if off < .4 else None; self.adrift = max(0, self.adrift - 1) if off < 1 else self.adrift + 1
        if way is None and last is not None:
            dx, dy = x - last[0], y - last[1]; q = self.place(x, y)
            if q and abs(dx) + abs(dy) > .15 * g.p: w = q[1]; w = w if w is not None else 0 if abs(dx) > abs(dy) else 2; way = (0 if dx > 0 else 1) if w < 2 else (2 if dy > 0 else 3)
        at = self.place(x, y, way); at = (at[0], way if at[1] is None and way is not None and self.nb[at[0], way] >= 0 else at[1], at[2]); left = .2
        for key, sec in self.sent:
            go = min(left, sec); at = self.walk(at, key, go * v); left -= go
            if left <= 1e-6: break
        self.expect = at; a, w, f = at
        return (a, w, f) if w is not None and .1 < f < .97 else (int(self.nb[a, w]), w, 0.0) if w is not None and f >= .97 else (a, w, 0.0)

    def think(self, at, d, f, v):
        """Grow many walks step by step, keep the most promising, return the best one as a list of cells."""
        p = self.p; g, t = self.g, self.eye.t; n = len(self.cells); near = self.guess(self.here, .2); G = len(self.others); scared = np.array([o.kind == "scared" for o in self.others], bool); left = max(.5, self.power_t + self.power_len - t) - .5; tick = .5 / v
        T = np.arange(TICKS); fade = p["chase_fade"] ** T; safe_until = np.array([left / tick if o.kind == "scared" else (self.revive - (t - o.dark) - .4) / tick if o.kind == "shadow" and o.dark else -1 for o in self.others]).reshape(-1)      # hunters that flee are prey until it wears off
        danger = near * (T[:, None] >= safe_until[None, :])[..., None]; prey = near * ((T[:, None] < safe_until[None, :] - 1) & scared[None])[..., None]
        risk = (-np.log1p(-np.minimum(.97, danger)) * p["chase_double"]).sum(1) * fade[:, None]
        loot = np.zeros(n); strong = np.zeros(n, bool); S = self.strong()
        for i, (r, c) in enumerate(self.cells):
            if min(r, c) >= 0 and g.loot[r, c]: loot[i] = 1; strong[i] = S[r, c]
        # the last few are worth more: a new maze full of things waits behind them
        many = loot.sum(); dear = 1 + p["chase_last"] / max(1, many); loot *= dear; alive = [o for o in self.others if o.kind == "usual" and o.at]; gain = np.zeros(n)
        if strong.any():
            crowd = sum((np.maximum(0, 1 - self.dist[o.at[0]] / p["chase_reach"]) for o in alive), np.zeros(n)); worth = p["chase_prey"] * .8 * crowd if self.power_ok is not False else 0 * crowd
            wait = p["chase_prey"] * p["chase_wait"] * min(1.0, (many - strong.sum()) / 25) if self.power_ok is not False else 0; gain = np.where(strong, worth - wait, 0)
        L = p["chase_life"]; shut = np.zeros((n, 4), bool)
        for (a, w), until in list(self.blocked.items()):
            if until > t and a < n: shut[a, w] = True
            elif until <= t: del self.blocked[a, w]
        nb = np.where(shut, -1, self.nb); reach = self.dist.astype(np.float32); decay = p["chase_near"] ** reach
        # first steps: go on, or turn back
        roots = []
        if d is None or f < .02: roots.append((-1, at, 0, 0.0))
        else:
            b = int(self.nb[at, d]); roots.append((at, b, int(round((1 - f) * 2)), 0.0)); roots.append((b, at, int(round(f * 2)) + 0, p["chase_back"]))
        B = len(roots); prev = np.array([r[0] for r in roots]); node = np.array([r[1] for r in roots]); k = np.array([r[2] for r in roots]); val = -np.array([r[3] for r in roots]); logs = np.zeros(B); power = np.full(B, -1.0); rem = np.ones((B, G)); walk = np.full((B, DEEP + 1), -1); took = np.zeros((B, DEEP + 1)); trust = 0.0 if self.power_ok else .3 if self.power_ok is None else 1.0
        left_ = np.flatnonzero(loot); apart = np.zeros(n)                       # how far each thing lies from the next one: taking it saves that walk, or we would never leave the last but one
        if len(left_) > 1: q = reach[np.ix_(left_, left_)] + 99 * np.eye(len(left_)); apart[left_] = np.minimum(q.min(1), 40) * p["chase_far"]
        base = p["chase_rich"] * (decay @ loot); prey_on = bool(scared.any()); soft = np.log(p["chase_near"]); hurry = p["chase_hurry"] ** np.arange(TICKS + 4); late = .97 ** np.arange(TICKS + 4) * p["chase_prey"]
        def visit(val, logs, power, rem, k, spot):
            kk = np.minimum(k, TICKS - 1); logs = logs + risk[kk, spot] * np.where(kk < power, trust, 1.0)
            if prey_on: hit = prey[kk, :, spot]; val = val + (rem * hit).sum(1) * np.exp(-logs) * late[k]; rem = rem * (1 - hit)
            return val, logs, rem
        def take(val, logs, power, k, node, new): return val + new * (1 + apart[node] + gain[node] / dear) * np.exp(-logs) * hurry[k], np.where((new > 0) & strong[node] & (self.power_ok is not False), k + self.power_len / tick * .85, power)
        if roots[0][0] >= 0 and k[0] >= 2: logs[0] += risk[0, self.mid[at, d]] * .5                                # the point half way along, if we have yet to pass it
        val, logs, rem = visit(val, logs, power, rem, k, node); new = loot[node]; val, power = take(val, logs, power, k, node, new); walk[:, 0] = node; took[:, 0] = new
        for depth in range(1, DEEP + 1):
            nxt = nb[node]; ok = nxt >= 0
            if depth == 1: ok &= ~((nxt == prev[:, None]) & (prev[:, None] >= 0) & (ok.sum(1) > 1)[:, None])
            I, W = np.nonzero(ok)
            if not len(I): break
            to = nxt[I, W]; k1 = k[I] + 1; w0 = walk[I, :depth]; t0 = took[I, :depth]; pw = power[I]; val2, logs2, rem2 = visit(val[I] - (to == prev[I]) * p["chase_back"], logs[I], pw, rem[I], k1, self.mid[node[I], W]); val2, logs2, rem2 = visit(val2, logs2, pw, rem2, k1 + 1, to)
            new = loot[to] * ~(w0 == to[:, None]).any(1); val2, pw = take(val2, logs2, pw, k1 + 1, to, new)
            pot = np.maximum(base[to] - p["chase_rich"] * ((t0 * decay[to[:, None], w0]).sum(1) + new), 0); far = np.where(pot > 1e-7, np.maximum(0, np.log(np.maximum(pot, 1e-7) / p["chase_rich"] / dear) / soft), 0)      # how much is near the end of this walk, and roughly how far the nearest of it is
            tot = val2 + np.exp(-logs2) * (pot - p["chase_far"] * dear * far) - L * (1 - np.exp(-logs2)); order = np.argsort(-tot, kind="stable"); key = (to * n + node[I])[order]; many_ = np.argsort(key, kind="stable"); sk = key[many_]; first = np.r_[True, sk[1:] != sk[:-1]]; rank = np.arange(len(sk)) - np.maximum.accumulate(np.where(first, np.arange(len(sk)), 0)); ok_ = np.empty(len(sk), bool); ok_[many_] = rank < 5      # not too many that stand in the same place
            K = order[ok_][:BEAM]; prev = node[I[K]]; node = to[K]; walk = walk[I[K]]; walk[:, depth] = node; took = took[I[K]]; took[:, depth] = new[K]; k = k1[K] + 1; val, logs, power, rem = val2[K], logs2[K], pw[K], rem2[K]
            if k.min() >= TICKS - 2: break
        if not len(node): return None
        b = 0; self.risk = 1 - float(np.exp(-logs[b])); self.why = f"{int(many)} left, {G} others ({int(scared.sum())} fleeing), risk {self.risk:.2f}"
        path = [int(q) for q in walk[b] if q >= 0]; r0 = [r for r in roots if r[1] == path[0]]; first = r0[0][0]
        self.plan_view = [(*g.full(g.cx[self.cells[q][1]], g.cy[self.cells[q][0]]), (0, 200, 0)) for q in path if min(self.cells[q]) >= 0] + [(*g.full(o.x, o.y), (0, 0, 255) if o.kind == "usual" else (255, 0, 255)) for o in self.others] + ([(*g.full(*self.pos), (0, 255, 255))] if self.pos else [])
        return ([first] if first >= 0 else []) + path

    def press(self, plan, d, f, v, fresh):
        """Turn the walk into keys, pressing each turn a little before the corner."""
        p = self.prog(); self.route = plan; legs = [self.route_dir(k) for k in range(len(plan) - 1)]
        if not legs: self.why += ", nowhere to go"; return p.hold((), 200)
        T = 0.0; at = 0.0 if d is None or f < .02 else ((1 - f) if legs[0] == d else f) - 1 ; now = 0; keys = []        # 'at': cells walked when the current leg began
        for i, w in enumerate(legs):
            back = i + 1 < len(legs) and legs[i + 1] == BACK[w]; end = at + i + 1; stop = max(0.0, (end - (0 if back else self.lead)) / v)
            if not self.waits and not back and i + 1 < len(legs) and self.nb[plan[i + 1], w] < 0: stop += .05                    # the corner itself will line us up
            if i + 1 < len(legs) and legs[i + 1] == w: continue
            # a turn right back has to be pressed, however short the way
            ms = int(round(stop * 20)) * 50; ms = max(ms, 50) if i == 0 and d is not None and f >= .02 and w == BACK[d] else ms; keys.append((w, ms)); 
            if ms > 700: break
        self.dir = NAME[legs[0]]; self.sent = []
        if fresh: p.hold((), 50); now = 50; self.sent.append((None, .05))
        for w, ms in keys + [(keys[-1][0], max(keys[-1][1], now) + 800)]:
            if ms > now:
                p.hold(self.b.dirs.get(NAME[w]), ms - now); self.sent.append((w, (ms - now) / 1000))
                if now < 200: self.dir = NAME[w]; self.pressed = w
                now = ms
        return p
