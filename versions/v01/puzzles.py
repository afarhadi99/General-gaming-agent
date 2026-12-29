"""Skills for board games: read the board into cells, search for the best move, play it, look again."""
import cv2, numpy as np
from skills import Skill

def rects(gray, lo=.02, hi=.98):
    """Axis-aligned rectangles in the picture, as (x, y, w, h) in small-image pixels."""
    e = cv2.dilate(cv2.Canny(gray, 30, 90), np.ones((2, 2), np.uint8)); cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE); H, W = gray.shape; out = []
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        if w > lo * W and h > lo * H and w < hi * W and cv2.contourArea(c) > .8 * w * h: out.append((x, y, w, h))
    return out

class Falling(Skill):
    """Falling pieces: find the well (twice as tall as wide), read it as 10 columns, and drop each piece where it leaves the flattest, least holed stack."""
    name = "falling"
    def __init__(self, a): super().__init__(a); self.well = None; self.empty = None; self.turns = 0; self.shape = None
    def find_well(self):
        best = [r for r in rects(self.eye.gray, .1, .8) if 1.75 < r[3] / r[2] < 2.25 and r[3] > .45 * self.eye.gray.shape[0]]
        if best: self.well = max(best, key=lambda r: r[2] * r[3])
    def board(self):
        x, y, w, h = self.well; img = cv2.cvtColor(self.eye.img, cv2.COLOR_BGR2HSV).astype(np.int16); s = np.zeros((20, 10), bool); C = np.zeros((20, 10, 3))
        for r in range(20):
            for c in range(10):
                x0, x1 = int(x + (c + .3) * w / 10), int(x + (c + .7) * w / 10) + 1; y0, y1 = int(y + (r + .3) * h / 20), int(y + (r + .7) * h / 20) + 1; C[r, c] = np.median(self.eye.img[y0:y1, x0:x1].reshape(-1, 3), 0)
        if self.empty is None or self.fresh: self.empty = np.median(C[2:18].reshape(-1, 3), 0); self.fresh = False
        return np.abs(C - self.empty).max(2) > self.p["cell_contrast"]
    fresh = True
    def step(self):
        d = self.b.dirs; p = self.prog()
        if self.well is None: self.find_well()
        if self.well is None: self.why = "looking for the well"; return p.tap(d.get("down"), 50, 50)
        B = self.board(); n, lab = cv2.connectedComponents(B.astype(np.uint8), connectivity=4); piece = None
        for i in range(1, n):
            cells = np.argwhere(lab == i); r1 = cells[:, 0].max()
            if len(cells) <= 4 and r1 < 19 and (piece is None or cells[:, 0].min() < piece[:, 0].min()): piece = cells
        if piece is None or len(piece) < 4: self.why = f"waiting for a whole piece, {int(B.sum())} cells filled"; return p.tap(d.get("down"), 50, 50)
        S = B.copy(); S[tuple(piece.T)] = False; r0, c0 = piece.min(0); shape = np.zeros(piece.max(0) - (r0, c0) + 1, bool); shape[tuple((piece - (r0, c0)).T)] = True; best = None
        for rot in range(4):
            q = np.rot90(shape, -rot)
            if rot and any(q.shape == np.rot90(shape, -k).shape and (q == np.rot90(shape, -k)).all() for k in range(rot)): continue
            for c in range(11 - q.shape[1]):
                r = 0
                while r + q.shape[0] < 20 and not (S[r + 1:r + 1 + q.shape[0], c:c + q.shape[1]] & q).any(): r += 1
                T = S.copy(); T[r:r + q.shape[0], c:c + q.shape[1]] |= q; full = T.all(1); lines = int(full.sum()); T = np.vstack([np.zeros((lines, 10), bool), T[~full]])
                top = np.where(T.any(0), T.argmax(0), 20); hgt = 20 - top; holes = int(sum((~T[top[k]:, k]).sum() for k in range(10) if top[k] < 20))
                cost = .51 * hgt.sum() - .76 * lines * 1.6 + .55 * holes * 1.6 + .18 * np.abs(np.diff(hgt)).sum() + (50 if hgt.max() > 18 else 0) + .05 * rot
                if best is None or cost < best[0] - 1e-9: best = (cost, rot, c)
        _, rot, c = best; p.commit = True
        if rot and self.turns < 4: self.turns += 1; self.why = "turning the piece"; p.tap(d.get("up"), 50, 50); return p
        self.turns = 0; gap = c - c0; self.why = f"to column {c}"
        for _ in range(abs(gap)): p.tap(d.get("right" if gap > 0 else "left"), 50, 50)
        fall = 18 - r0 - int(20 - (np.where(S.any(0), S.argmax(0), 20)).min())
        for _ in range(max(2, min(fall, 6 if gap else 14))): p.tap(d.get("down"), 50, 50)
        return p

class Digits:
    """Reads single digits by shape. Templates come from OpenCV's built-in fonts, so no game's font is stored here."""
    def __init__(self):
        self.t = []
        for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX):
            for thick in (2, 4):
                for d in range(10):
                    im = np.zeros((90, 70), np.uint8); cv2.putText(im, str(d), (10, 70), font, 2, 255, thick); self.t.append((d, self.norm(im > 90)))
    @staticmethod
    def norm(m):
        ys, xs = np.where(m)
        if len(ys) < 6: return None
        c = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255; h, w = c.shape; k = 20 / max(h, w); r = cv2.resize(c, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
        out = np.zeros((20, 20), np.float32); y, x = (20 - r.shape[0]) // 2, (20 - r.shape[1]) // 2; out[y:y + r.shape[0], x:x + r.shape[1]] = r / 255; return cv2.GaussianBlur(out, (3, 3), 0)
    def read(self, mask, only=range(10)):
        q = self.norm(mask)
        if q is None: return None, 0
        return max(((d, float((q * t).sum() / (np.linalg.norm(q) * np.linalg.norm(t) + 1e-6))) for d, t in self.t if d in only), key=lambda z: z[1])

class Mines(Skill):
    """Minefield: find the grid, read the numbers, and click only squares the numbers prove safe. Guess the least risky one otherwise."""
    name = "mines"
    def __init__(self, a): super().__init__(a); self.grid = None; self.clicked = set(); self.dig = Digits(); self.wait = 0
    def find(self):
        rs = rects(self.eye.gray, .015, .3)
        if len(rs) < 20: return
        side = np.median([r[2] for r in rs]); rs = [r for r in rs if abs(r[2] - side) < .2 * side and abs(r[3] - side) < .2 * side]
        if len(rs) < 20: return
        cx = np.array([r[0] + r[2] / 2 for r in rs]); cy = np.array([r[1] + r[3] / 2 for r in rs])
        def lattice(v):
            u = np.sort(v); g = [u[0]]; groups = [[u[0]]]
            for q in u[1:]:
                if q - groups[-1][-1] > .4 * side: groups.append([q])
                else: groups[-1].append(q)
            m = [float(np.mean(z)) for z in groups if len(z) >= 2]; return m
        X, Y = lattice(cx), lattice(cy)
        if len(X) < 4 or len(Y) < 4: return
        step = (np.median(np.diff(X)) + np.median(np.diff(Y))) / 2; n, m = round((X[-1] - X[0]) / step) + 1, round((Y[-1] - Y[0]) / step) + 1
        self.grid = [X[0] + i * step for i in range(n)], [Y[0] + j * step for j in range(m)], step; self.hidden = self.look()
    def look(self):
        X, Y, s = self.grid; g = self.eye.img.astype(np.float32); out = {}
        for j, y in enumerate(Y):
            for i, x in enumerate(X): a = int(s * .42); out[i, j] = g[int(y) - a:int(y) + a + 1, int(x) - a:int(x) + a + 1]
        return out
    def step(self):
        p = self.prog(); k = self.eye.k
        if self.grid is None: self.find()
        if self.grid is None: self.why = "looking for the grid"; return p.hold((), 200)
        X, Y, s = self.grid; now = self.look(); state = {}
        for c, im in now.items():
            if np.abs(im - self.hidden[c]).mean() < 6: state[c] = None; continue
            y, x = Y[c[1]] * k, X[c[0]] * k; a = int(s * k * .34); f = cv2.cvtColor(self.eye.full[int(y) - a:int(y) + a, int(x) - a:int(x) + a], cv2.COLOR_BGR2LAB).astype(np.int16); bg = np.median(f.reshape(-1, 3), 0); m = np.abs(f - bg).max(2) > 40
            if m.mean() < .02: state[c] = 0
            else: d, q = self.dig.read(m, range(1, 9)); state[c] = d if q > .6 else -1
        nb = lambda c: [(c[0] + dx, c[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and (c[0] + dx, c[1] + dy) in state]
        rules = [(frozenset(q for q in nb(c) if state[q] is None), v) for c, v in state.items() if v and v > 0]; rules = [r for r in rules if r[0]]; safe, mine = set(), set()
        for _ in range(4):
            new = []
            for cs, v in rules:
                cs, v = cs - mine - safe, v - len(cs & mine)
                if v == 0: safe |= cs
                elif v == len(cs): mine |= cs
                elif 0 < v < len(cs): new.append((cs, v))
            extra = [(b - a, vb - va) for a, va in new for b, vb in new if a < b and vb >= va]; rules = list(set(new + extra))[:400]
        todo = [c for c in safe if state[c] is None and c not in self.clicked]
        if todo:
            for c in todo[:4]: self.clicked.add(c); p.click(X[c[0]] * k, Y[c[1]] * k)
            self.why = f"{len(todo)} squares proven safe"; p.commit = True; return p
        free = [c for c, v in state.items() if v is None and c not in mine and c not in self.clicked]
        if not free: self.why = "nothing left to click"; return p.hold((), 200)
        base = .2; risk = {c: base for c in free}
        for cs, v in rules:
            for c in cs:
                if c in risk: risk[c] = max(risk[c] if risk[c] != base else 0, v / len(cs))
        corner = lambda c: (c[0] in (0, len(X) - 1)) + (c[1] in (0, len(Y) - 1)); c = min(free, key=lambda c: (round(risk[c], 2), -corner(c), self.rng.random()))
        self.clicked.add(c); self.why = f"guess, {risk[c]:.0%} risk"; p.click(X[c[0]] * k, Y[c[1]] * k).hold((), 200); p.commit = True; return p
