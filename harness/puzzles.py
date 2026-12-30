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
    def marks(self):
        if self.well is None or getattr(self, "last_B", None) is None: return []
        x, y, w, h = self.well; k = self.eye.k; return [((x + (c + .5) * w / 10) * k, (y + (r + .5) * h / 20) * k, (0, 0, 255) if (r, c) not in self.last_piece else (0, 200, 0)) for r in range(20) for c in range(10) if self.last_B[r, c]]
    def __init__(self, a): super().__init__(a); self.well = None; self.empty = None; self.turned = False; self.shape = None
    def find_well(self):
        best = [r for r in rects(self.eye.gray, .1, .8) if 1.75 < r[3] / r[2] < 2.25 and r[3] > .45 * self.eye.gray.shape[0]]
        if not best: return
        x, y, w, h = max(best, key=lambda r: r[2] * r[3]); g = self.eye.img[y:y + h, x:x + w].astype(int); mid = np.median(g.reshape(-1, 3), 0)      # trim borders and shadows off the edges
        cols, rows = np.abs(np.median(g, 0) - mid).max(1) > 28, np.abs(np.median(g, 1) - mid).max(1) > 28; a = b = c = d = 0
        while a < .06 * w and cols[a]: a += 1
        while b < .06 * w and cols[-1 - b]: b += 1
        while c < .06 * h and rows[c]: c += 1
        while d < .06 * h and rows[-1 - d]: d += 1
        self.well = (x + a, y + c, w - a - b, h - c - d)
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
        self.last_B, self.last_piece = B, set() if piece is None else {tuple(q) for q in piece}
        if piece is None or len(piece) < 4: self.why = f"waiting for a whole piece, {int(B.sum())} cells filled"; return p.tap(d.get("down"), 50, 50)
        S = B.copy(); S[tuple(piece.T)] = False; r0, c0 = piece.min(0); shape = np.zeros(piece.max(0) - (r0, c0) + 1, bool); shape[tuple((piece - (r0, c0)).T)] = True; best = None
        for rot in range(1 if self.turned else 4):                              # turned already: only choose where to put it
            q = np.rot90(shape, -rot)
            if rot and any(q.shape == np.rot90(shape, -k).shape and (q == np.rot90(shape, -k)).all() for k in range(rot)): continue
            for c in range(11 - q.shape[1]):
                r = 0
                while r + q.shape[0] < 20 and not (S[r + 1:r + 1 + q.shape[0], c:c + q.shape[1]] & q).any(): r += 1
                T = S.copy(); T[r:r + q.shape[0], c:c + q.shape[1]] |= q; full = T.all(1); lines = int(full.sum()); T = np.vstack([np.zeros((lines, 10), bool), T[~full]])
                top = np.where(T.any(0), T.argmax(0), 20); hgt = 20 - top; holes = int(sum((~T[top[k]:, k]).sum() for k in range(10) if top[k] < 20))
                cost = .51 * hgt.sum() - .76 * lines * 1.6 + .55 * holes * 1.6 + .18 * np.abs(np.diff(hgt)).sum() + (50 if hgt.max() > 18 else 0) + .05 * rot
                if best is None or cost < best[0] - 1e-9: best = (cost, rot, c)
        _, rot, c = best; p.commit = True; down = d.get("down")
        if rot:                                                                # turn first, then wait until the turn can be seen: it may also shift the piece
            self.turned = True; self.why = "turning the piece"
            for _ in range(rot): p.tap(d.get("up"), 50, 50)
            return p.hold((), 200)
        self.turned = False; gap = c - c0; self.why = f"to column {c}"; tops = np.where(S.any(0), S.argmax(0), 20); r = r0
        while r + shape.shape[0] < 20 and not (S[r + 1:r + 1 + shape.shape[0], c:c + shape.shape[1]] & shape).any(): r += 1
        fall = r - r0; lo, hi = min(c, c0), max(c, c0) + shape.shape[1]; clear = max(0, int(tops[lo:hi].min()) - int(piece[:, 0].max()) - 2); side = d.get("right" if gap > 0 else "left")
        for n in range(abs(gap)):                                              # slide and fall together while nothing is in the way
            if clear > 0: p.hold((side, down), 50).hold((), 50); clear -= 1; fall -= 1
            else: p.tap(side, 50, 50)
        for _ in range(max(0, fall) + 1): p.tap(down, 50, 50)
        return p.hold((), 150)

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

class Poke(Skill):
    """Games run by clicking: click a place, see what appears, click that too, and remember what kind of place did something."""
    name = "poke"; own_start = True      # finding the button that starts the action is part of playing
    def __init__(self, a): super().__init__(a); self.before = None; self.spot = None; self.good, self.dead, self.tried_buttons, self.menu_open = [], set(), set(), 0
    def sig(self, x, y, img=None):
        g = self.eye.img if img is None else img; k = self.eye.k; r = max(3, g.shape[1] // 60); x, y = int(x / k), int(y / k); q = g[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3).astype(float); return np.r_[q.mean(0), q.std(0)]
    def step(self):
        e, p = self.eye, self.prog(); p.commit = True; self.trail = getattr(self, "trail", [])      # where things walk by themselves
        for b in e.track(e.movers(8)):
            if b.age >= 3 and .004 * e.W < np.hypot(b.vx, b.vy) < .4 * e.W and max(b.w, b.h) < .06 * e.W and .1 * e.H < b.y < .92 * e.H: self.trail = (self.trail + [(b.x, b.y)])[-400:]
        if not self.trail and 0 < getattr(self, "pressed", -9) > e.t - 2.5: self.why = "watching what the button did"; return p.hold((), 200)
        if self.before is not None and self.before.shape == e.img.shape:
            m = (np.abs(e.img.astype(int) - self.before.astype(int)).max(2) > 30).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            new = [b for b in e.blobs(m, 30) if .012 * e.W < b.w < .25 * e.W and abs(b.x - self.spot[0]) + abs(b.y - self.spot[1]) < .3 * e.W]; share = float(m.mean())
            key = (round(self.spot[0] / 16), round(self.spot[1] / 16))
            if new and share < .3 and self.menu_open < 2:                       # something opened: choose one of the new things
                self.menu_open += 1; vivid = lambda b: max(b.color) - min(b.color); bright = [b for b in new if vivid(b) > 60 and .6 < b.w / b.h < 1.7]; b = self.rng.choice(bright or new); self.good.append(self.last_sig) if self.menu_open == 1 else None; self.good = self.good[-40:]
                self.why = f"{len(new)} new things appeared, clicking one"; return self.go(p, b.x, b.y)
            if share >= .0005: self.useful = e.t
            if share < .0005: self.dead.add(key)
        if e.t - getattr(self, "useful", e.t - 5) < 12: self.alive = e.t                                  # a board that waits for our click is not a frozen screen
        self.menu_open = 0; self.n = getattr(self, "n", 0) + 1; bs = [b for b in e.buttons() + self.bars() if (round(b[0] / 24), round(b[1] / 24)) not in self.tried_buttons]
        eager = not self.trail and len(self.tried_buttons) < 4                         # start the action first and watch where things walk: that is where to build
        if eager: bs = [b for b in self.bars() if (round(b[0] / 24), round(b[1] / 24)) not in self.tried_buttons] or bs
        if bs and (self.n % 4 == 0 and not self.trail or eager): x, y = bs[0]; self.tried_buttons.add((round(x / 24), round(y / 24))); self.why = "trying a button"; self.pressed = e.t if eager else -9; return self.go(p, x, y)
        best = None; g = cv2.createCLAHE(4.0, (6, 6)).apply(e.gray); busy = cv2.blur((cv2.Canny(g, 40, 120) > 0).astype(np.float32), (max(3, g.shape[1] // 8),) * 2); busy /= max(1e-6, float(busy.max()))      # good places are beside the path, where many edges meet
        for _ in range(40):
            x, y = self.rng.uniform(.04, .96) * e.W, self.rng.uniform(.06, .94) * e.H
            if (round(x / 16), round(y / 16)) in self.dead: continue
            s = self.sig(x, y); d = min((float(np.abs(s - g).mean()) for g in self.good), default=0) + self.rng.random() * 6 - 8 * float(busy[min(busy.shape[0] - 1, int(y / e.k)), min(busy.shape[1] - 1, int(x / e.k))])
            if self.trail: near = min(np.hypot(x - a, y - b) for a, b in self.trail[::7]) / e.W; d += 40 * max(0, near - .06) + (8 if near < .03 else 0)      # beside the road, not on it
            if best is None or d < best[0]: best = (d, x, y)
        self.why = f"clicking a likely place, {len(self.good)} have worked"; return self.go(p, *(best[1:] if best else (e.W / 2, e.H / 2)))
    def bars(self):
        """Wide boxes along the top and bottom edges: that is where strategy games keep "start the next wave"."""
        g = cv2.createCLAHE(4.0, (6, 6)).apply(self.eye.gray); H, W = g.shape; k = self.eye.k; out = [(x + w / 2, y + h / 2, w) for x, y, w, h in rects(g, .02, .5) if (y < .12 * H or y + h > .88 * H) and h < .12 * H and w > .05 * W]
        out.sort(key=lambda b: -b[2]); return [(x * k, y * k) for x, y, _ in out[:10]]
    def go(self, p, x, y): self.before, self.spot, self.last_sig = self.eye.img.copy(), (x, y), self.sig(x, y); return p.click(x, y).hold((), 100, (x, y))

class Snake(Skill):
    """A growing line we steer. Its head is where the line appears on what was empty board a moment ago. Search the board for a
    clear way to the food, look one reply ahead, and never step into a wall or ourselves."""
    name = "snake"
    VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}; BACK = {"left": "right", "right": "left", "up": "down", "down": "up"}
    def __init__(self, a): super().__init__(a); self.head = None; self.dir = None; self.cell = None; self.speeds = []; self.idle = 0; self.foods = []; self.boardc = None
    def marks(self): return ([(*self.head, (0, 0, 255))] if self.head else []) + [(x, y, (0, 200, 0)) for x, y in self.foods] + [(x, y, (255, 0, 0)) for x, y in getattr(self, "route", [])]
    def lost(self, p):
        self.idle += 1; self.why = "looking for the head"; self.lost_long = self.idle > 14
        if self.idle > 5: self.head = self.dir = None
        d = list(self.b.dirs.values()); return p.tap(d[(self.idle // 6) % len(d)], 100, 100) if self.idle % 6 == 0 and d and not self.b.start else p.hold((), 200)
    def step(self):
        e, b, p = self.eye, self.b, self.prog(); k = e.k; H, W = e.gray.shape; mv = [m for m in e.movers(4) if m.area < .1 * e.W * e.H and min(m.w, m.h) > 2 * k]
        if e.prev_img is None or not mv: return self.lost(p)
        m = max(mv, key=lambda m: m.area) if not self.head else min(mv, key=lambda m: max(0, abs(m.x - self.head[0]) - m.w / 2) + max(0, abs(m.y - self.head[1]) - m.h / 2)); r = int(.12 * W); x, y = int(m.x / k), int(m.y / k); q = (e.img[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3) >> 4).astype(int); code = q[:, 0] << 8 | q[:, 1] << 4 | q[:, 2]; v, c = np.unique(code, return_counts=True); f = int(v[c.argmax()]); B = np.array([(f >> 8 & 15) * 16 + 8, (f >> 4 & 15) * 16 + 8, (f & 15) * 16 + 8])
        empty = lambda im: np.abs(im.astype(np.int16) - B).max(2) < 34
        now, was = empty(e.img), empty(e.prev_img); fresh = cv2.morphologyEx((~now & was).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, _, st, ce = cv2.connectedComponentsWithStats(fresh); c = [(st[i], ce[i]) for i in range(1, n) if st[i][4] >= 6 and max(st[i][2], st[i][3]) < .2 * W]
        if not c: return self.lost(p)
        old = self.head; s, at = min(c, key=lambda z: abs(z[1][0] * k - old[0]) + abs(z[1][1] * k - old[1])) if old else max(c, key=lambda z: z[0][4]); thick = float(min(s[2], s[3])); self.cell = thick if self.cell is None else .85 * self.cell + .15 * thick; self.idle = 0; self.lost_long = False; long = max(s[2], s[3])
        d = None
        if old:
            dx, dy = at[0] * k - old[0], at[1] * k - old[1]
            if 3 < abs(dx) + abs(dy) < .3 * e.W: d = ("right" if dx > 0 else "left") if abs(dx) > abs(dy) else ("down" if dy > 0 else "up")
        self.dir = d or self.dir; tip = [at[0], at[1]]
        if self.dir: v = self.VEC[self.dir]; tip = [at[0] + v[0] * s[2] / 2, at[1] + v[1] * s[3] / 2]                     # the leading edge of the new part
        if e.dt < .3: self.speeds = (self.speeds + [long / e.dt])[-9:]
        self.head = (tip[0] * k, tip[1] * k); speed = sorted(self.speeds)[len(self.speeds) // 2] if self.speeds else 0
        # the board: the connected empty area we are in, cut into cells as wide as we are
        nb, lab, sb, _ = cv2.connectedComponentsWithStats(now.astype(np.uint8)); near = lab[max(0, int(at[1]) - 12):int(at[1]) + 13, max(0, int(at[0]) - 12):int(at[0]) + 13]; near = near[near > 0]
        if not len(near): return self.lost(p)
        X, Y, BW, BH, _ = sb[np.bincount(near).argmax()]; size = max(3.0, self.cell); gw, gh = max(3, round(BW / size)), max(3, round(BH / size)); full = cv2.resize((~now[Y:Y + BH, X:X + BW]).astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > .22
        cx, cy = lambda x: int(min(gw - 1, max(0, (x - X) / BW * gw))), lambda y: int(min(gh - 1, max(0, (y - Y) / BH * gh))); hx, hy = cx(tip[0]), cy(tip[1]); still = cv2.connectedComponentsWithStats((~now[Y:Y + BH, X:X + BW] & ~was[Y:Y + BH, X:X + BW]).astype(np.uint8)); foods = []; self.foods = []
        for i in range(1, still[0]):
            sx, sy, sw, sh, sa = still[2][i]; fx, fy = still[3][i][0] + X, still[3][i][1] + Y
            if .5 * size < max(sw, sh) < 4.5 * size and max(sw, sh) < 2.2 * min(sw, sh) and sa > .3 * size * size and abs(fx - tip[0]) + abs(fy - tip[1]) > 2.5 * size: foods.append((cx(fx), cy(fy), sw, sh)); self.foods.append((fx * k, fy * k))
        wall = full.copy(); goals = set()
        for fx, fy, sw, sh in foods: a, b2 = int(sw / size / 2 + .8), int(sh / size / 2 + .8); wall[max(0, fy - b2):fy + b2 + 1, max(0, fx - a):fx + a + 1] = False; goals.add((fx, fy))
        steps = speed * .2 / size; v = self.VEC.get(self.dir, (0, 0)); wall[max(0, hy - 1):hy + 2, max(0, hx - 1):hx + 2] = False
        for _ in range(int(round(steps))):                                      # where the head will be when this reply takes effect
            if 0 <= hx + v[0] < gw and 0 <= hy + v[1] < gh: hx += v[0]; hy += v[1]
        path = self.search(wall, (hx, hy), goals); self.route = [((X + (a + .5) * BW / gw) * k, (Y + (c2 + .5) * BH / gh) * k) for a, c2 in path or []]
        if path and len(path) > 1:
            way = lambda a, c2: next(d for d, v in self.VEC.items() if v == (c2[0] - a[0], c2[1] - a[1])); first = way(path[0], path[1]); run = 1; self.why = f"food in sight, going {first}"
            while run + 1 < len(path) and way(path[run], path[run + 1]) == first: run += 1
            if first != self.dir: return p.hold(self.b.dirs.get(first), 100).hold((), 100)
            wait = 50 * round(run * size / max(1, speed) * 20)
            if run + 1 < len(path) and wait < 200: return p.hold((), wait).hold(self.b.dirs.get(way(path[run], path[run + 1])), 100).hold((), 100)
            return p.hold((), 200)
        choice = max((d for d in self.VEC if d != self.BACK.get(self.dir)), key=lambda d: self.room(wall, hx, hy, d) + (1.5 if d == self.dir else 0)); self.why = "no clear way to food, going where there is room"
        return p.hold((), 200) if choice == self.dir else p.hold(self.b.dirs.get(choice), 100).hold((), 100)
    def room(self, wall, x, y, d):
        vx, vy = self.VEC[d]; n = 0
        while 0 <= x + vx < wall.shape[1] and 0 <= y + vy < wall.shape[0] and not wall[y + vy, x + vx]: x += vx; y += vy; n += 1
        return n
    def search(self, wall, start, goals):
        from collections import deque
        if not goals: return None
        q = deque([start]); back = {start: None}; b0 = self.VEC.get(self.BACK.get(self.dir), None)
        while q:
            at = q.popleft()
            if at in goals and at != start:
                out = [at]
                while back[out[-1]] is not None: out.append(back[out[-1]])
                return out[::-1]
            for v in ([self.VEC[self.dir]] if self.dir else []) + [v for v in self.VEC.values() if v != self.VEC.get(self.dir)]:
                n = (at[0] + v[0], at[1] + v[1])
                if at == start and v == b0: continue
                if 0 <= n[0] < wall.shape[1] and 0 <= n[1] < wall.shape[0] and n not in back and not wall[n[1], n[0]]: back[n] = at; q.append(n)
        return None
