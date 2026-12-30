"""Turn-based thinking games on a board of cells: pairs of cards, lights to switch off, boxes to push, lines and flipping discs against
the computer, numbered tiles to slide. Nothing here knows a particular game.

One pair of eyes for all (Cells): it finds equal cells in rows and columns and compares how they look. The brief tells the family of rules,
trying things out tells the rest: which piece is ours, what a click switches, whether pieces fall, what can be pushed. Then a search that fits
the family. A search is spread over several replies, each with a fixed amount of work."""
import heapq, re
from collections import Counter
import cv2, numpy as np
import duel, match
from puzzles import Digits

RULES = {   # first match wins; `family` below turns it into a skill
    "push": r"\b(?:crates?|box(?:es)?|barrels?|stones?|blocks?)\b[^.]*\b(?:can|must|has to|have to|to) be (?:pushed|shoved)\b|\b(?:push|move|shove)\w*\b[^.]*\b(?:box(?:es)?|crates?|barrels?|blocks?|boulders?|stones?)\b[^.]*\b(?:goals?|targets?|spots?|mark(?:s|ed)?|storage|places?|holes?|squares?)\b",
    "lights": r"\b(?:switch\w*|press\w*|click\w*|tap\w*|window|lamp|light)\b[^.]*\bchang\w*\b[^.]*\b(?:around|next to|neighbou?rs?|adjacent|beside)\b|\b(?:lights?|lamps?|bulbs?|lanterns?)\b[^.]*\b(?:out|off|dark)\b|\b(?:toggles?|switch(?:es)?|flips?|inverts?)\b[^.]*\bneighbou?rs?\b",
    "pairs": r"\b(?:cards?|tiles?|pictures?)\b.*\bpairs?\b|\bpairs?\b.*\b(?:cards?|tiles?|pictures?)\b|\bmatching (?:cards?|pictures?)\b|\b(?:cards?|tiles?)\b[^.]*\bface down\b.*\b(?:twice|equal|same|match\w*|alike)\b",
    "flip": r"\b(?:flip|outflank|turn(?:s|ed)? over|trap|captur|enclos|sandwich)\w*\b[^.]*\b(?:dis[ck]s?|pieces?|stones?|counters?)\b|\b(?:dis[ck]s?|pieces?|stones?|counters?)\b[^.]*\b(?:flip|outflank|turn(?:s|ed)? over|enclos|sandwich)\w*\b|\bmore dis[ck]s\b|\bturns? over to you\b|\bbetween two of yours\b",
    "line": r"\bnoughts and crosses\b|\btic[- ]?tac[- ]?toe\b|\b(?:three|four|five|3|4|5)(?: \w+){0,4} in a (?:row|line)\b|\b(?:line|row) of (?:three|four|five|3|4|5)\b|\b(?:three|four|five|3|4|5)(?: \w+){0,4} in an (?:unbroken |uninterrupted )?(?:row|line)\b",
    "order": r"\b(?:numbers?|numbered)\b.{0,160}\b(?:order|sorted|sequence)\b"}
def family(b):
    low = b.text.lower(); steer = {"left", "right", "up", "down"} <= set(b.dirs); click = "click" in b.point
    for k, p in RULES.items():
        if not re.search(p, low): continue
        if k == "push" and steer and not b.jump and not b.fire or k in ("lights", "pairs") and click: return k
        if k in ("flip", "line") and click and re.search(r"\bcomputer\b|\bopponent\b|\bagainst\b|\bai\b|\bother player\b|\b(?:the|a) machine\b|\bagainst (?:white|black)\b", low) and not re.search(r"\bswap\b|\bgems?\b|\bchess\b|\bcheckmate|\bking\b|\bbishops?\b", low): return k
        if k == "order" and (click or steer) and re.search(r"\b(?:slid\w*|empty|gap|blank|free)\b", low) and "merg" not in low: return k
    return None
def pick(a): return {"push": Push, "lights": Lights, "pairs": Pairs, "flip": Flip, "line": Line, "order": Order}[family(a.brief) or "pairs"](a)

LIFT = (255 * (np.arange(256) / 255) ** .5).astype(np.uint8)
class Cells:
    """Finds the lattice of equal cells. `at` is (first x, first y, step x, step y, 0, rows, columns), the way the boards of pieces have it."""
    N = 10
    def __init__(self): self.at = None; self.box = None; self.seen = None
    def xy(self, r, c): x0, y0, px, py, _, _, _ = self.at; return x0 + c * px, y0 + r * py
    @staticmethod
    def boxes(im, faint=False):
        """Everything of a cell's size that has an outline or one even colour, as rows of (middle x, middle y, width, height)."""
        H, W = im.shape[:2]
        if faint: im = LIFT[im]                                                  # dark boards have lines that are hardly there
        g = cv2.GaussianBlur(im, (3, 3), 0); e = np.zeros((H, W), np.uint8)
        for c in range(3): e |= cv2.Canny(g[:, :, c], *((12, 32) if faint else (25, 70)))
        out = []; cs, _ = cv2.findContours(cv2.dilate(e, np.ones((2, 2), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE); out += [cv2.boundingRect(c) for c in cs]
        flat = (cv2.morphologyEx(im, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)).max(2) < (6 if faint else 13)).astype(np.uint8); n, _, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4); st = st[1:]; out += [tuple(s[:4]) for s in st[st[:, 4] > .35 * st[:, 2] * st[:, 3]]]
        b = np.array(out, float).reshape(-1, 4); ok = (b[:, 2] >= 16) & (b[:, 3] >= 16) & (b[:, 2] < .36 * W) & (b[:, 3] < .36 * H) & (b[:, 2] < 1.8 * b[:, 3]) & (b[:, 3] < 1.8 * b[:, 2]); b = b[ok]
        b[:, 0] += b[:, 2] / 2; b[:, 1] += b[:, 3] / 2; return b
    def find(self, full, loose=False, least=(3, 3), faint=False):
        """`loose`: only some of the cells need an outline, for example the walls around a room."""
        k = max(1.0, full.shape[1] / 900); im = cv2.resize(full, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else full; b = self.boxes(im, faint); best = None; used = np.zeros(len(b), bool)
        for i in np.argsort(-b[:, 2] * b[:, 3])[:400]:
            if used[i]: continue
            like = (np.abs(b[:, 2] / b[i, 2] - 1) < .12) & (np.abs(b[:, 3] / b[i, 3] - 1) < .12); used |= like & (np.abs(b[:, 2] / b[i, 2] - 1) < .04) & (np.abs(b[:, 3] / b[i, 3] - 1) < .04)
            if like.sum() < least[0] * least[1] * (.5 if loose else .6): continue
            got = self.fit(b[like], loose, least)
            if got and (best is None or got[0] > best[0] * 1.02): best = got
        if best is None: return False
        _, x0, y0, px, py, R, C, w, h, seen = best; self.at = (x0 * k, y0 * k, px * k, py * k, 0, R, C); self.box = (w * k, h * k); self.seen = seen; return True
    @staticmethod
    def fit(q, loose, least):
        x, y = q[:, 0], q[:, 1]; w, h = np.median(q[:, 2]), np.median(q[:, 3]); dx, dy = np.abs(x[:, None] - x[None]), np.abs(y[:, None] - y[None])
        nx = np.where((dy < .2 * h) & (dx > .7 * w), dx, 1e9).min(1); ny = np.where((dx < .2 * w) & (dy > .7 * h), dy, 1e9).min(1); nx, ny = nx[nx < 2.6 * w], ny[ny < 2.6 * h]
        if len(nx) < 2 or len(ny) < 2: return None
        px, py = np.median(nx[nx < 1.3 * nx.min()]), np.median(ny[ny < 1.3 * ny.min()])
        if loose and not .9 < px / py < 1.1: return None
        def phase(v, p):
            for _ in range(3): a = np.exp(2j * np.pi * v / p).mean(); o = (np.angle(a) / 2 / np.pi) % 1 * p; n = np.round((v - o) / p); ok = np.abs(v - o - n * p) < .15 * p; f = np.polyfit(n[ok], v[ok], 1) if len(set(n[ok])) > 1 else (p, o); p = f[0]
            return p, f[1]
        px, x0 = phase(x, px); py, y0 = phase(y, py); c, r = np.round((x - x0) / px).astype(int), np.round((y - y0) / py).astype(int); ok = (np.abs(x - x0 - c * px) < .15 * px) & (np.abs(y - y0 - r * py) < .15 * py); cells = set(zip(r[ok].tolist(), c[ok].tolist())); parts = []
        while cells:                                                            # what hangs together, with gaps of one cell at most
            todo = [cells.pop()]; part = []
            while todo:
                a = todo.pop(); part.append(a); near = [(a[0] + i, a[1] + j) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) < 3 and (a[0] + i, a[1] + j) in cells]; cells.difference_update(near); todo += near
            parts.append(part)
        if not parts: return None
        part = max(parts, key=len); r0, c0 = min(a[0] for a in part), min(a[1] for a in part); R, C = max(a[0] for a in part) - r0 + 1, max(a[1] for a in part) - c0 + 1; n = len(part)
        if R < least[0] or C < least[1] or R > 40 or C > 40 or n < (.25 if loose else .6) * R * C: return None
        seen = np.zeros((R, C), bool)
        for a in part: seen[a[0] - r0, a[1] - c0] = True
        return n * (1 if loose else n / (R * C)) * (w * h) ** .1, x0 + c0 * px, y0 + r0 * py, px, py, R, C, w, h, seen
    def settle(self, full):
        """Tiles that fill a room without gaps: put the lattice where the picture has its edges, and add rows and columns that are not plain."""
        x0, y0, px, py, _, R, C = self.at; g = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY).astype(np.float32); H, W = g.shape
        def slide(v, first, step, n):
            """`v` is how much edge there is along a line, `first` the border before the first cell."""
            at = lambda o: sum(v[min(len(v) - 1, max(0, round(first + o + i * step)))] for i in range(n + 1)); old = at(0) + 1e-6; best = max(np.arange(-.5, .5, 1 / step) * step, key=at); return best if at(best) > 1.25 * old else 0.0
        a, b, c, d = (int(max(0, v)) for v in (y0 - py / 2, y0 + (R - .5) * py, x0 - px / 2, x0 + (C - .5) * px)); gx = np.abs(np.diff(g[a:b, :], axis=1)).mean(0); gy = np.abs(np.diff(g[:, c:d], axis=0)).mean(1); gx, gy = (np.convolve(v, np.ones(3) / 3, "same") for v in (gx, gy))
        x0 += slide(gx, x0 - px / 2, px, C); y0 += slide(gy, y0 - py / 2, py, R)
        def busy(x, y, w, h, side):
            """How many cells of a strip next to the board are tiles: not plain, and coloured like the outermost cells we have."""
            if x < 0 or y < 0 or x + w > W + 1 or y + h > H + 1: return 0
            q = full[int(y):int(y + h), int(x):int(x + w)]; n = max(1, round(max(w / px, h / py))); parts = np.array_split(q, n, axis=1 if w > h else 0); i, j = ((0, py), (0, -py), (px, 0), (-px, 0))[side]; own = [z.reshape(-1, 3).mean(0) for z in np.array_split(full[int(y + j):int(y + j + h), int(x + i):int(x + i + w)], n, axis=1 if w > h else 0) if z.size and z.reshape(-1, 3).std(0).max() > 5]
            return sum(z.size > 0 and z.reshape(-1, 3).std(0).max() > 5 and any(np.abs(z.reshape(-1, 3).mean(0) - o).max() < 12 for o in own) for z in parts)
        for _ in range(4):
            grown = False
            for side in range(4):
                X, Y = x0 - px / 2, y0 - py / 2; strip = ((X, Y - py, C * px, py), (X, Y + R * py, C * px, py), (X - px, Y, px, R * py), (X + C * px, Y, px, R * py))[side]
                if busy(*strip, side) >= max(3, .2 * (C if side < 2 else R)) and R + C < 60: grown = True; y0 -= py * (side == 0); x0 -= px * (side == 2); R += side < 2; C += side > 1
            if not grown: break
        self.at = (x0, y0, px, py, 0, R, C)
    def look(self, full, part=.84, whole=False):
        """Every cell as a small picture: rows x columns x N x N x 3."""
        x0, y0, px, py, _, R, C = self.at; w, h = (px, py) if whole else self.box; a, b = w * part / 2, h * part / 2; n = self.N; H, W = full.shape[:2]; out = np.zeros((R, C, n, n, 3), np.float32)
        for r in range(R):
            for c in range(C):
                x, y = x0 + c * px, y0 + r * py; q = full[max(0, round(y - b)):max(0, round(y + b)), max(0, round(x - a)):max(0, round(x + a))]
                if q.size: out[r, c] = cv2.resize(q, (n, n), interpolation=cv2.INTER_AREA)
        return out
def gap(a, b): return np.abs(a - b).mean((-3, -2, -1))

class Table(match.Pieces):
    """What all board games share: find the board, wait until it stands still, and go on when a game or level is over."""
    own_start = True; name = "board"; LOOSE = False; LEAST = (3, 3); WHOLE = False; PART = .84
    def __init__(self, a):
        super().__init__(a); self.b_ = Cells(); self.wait = 0.0; self.dud = 0; self.calm = 0; self.changed = -9.0; self.pressed_ = self.shut = 0; self.known = None; self.used = []; self.rest = 0.0
        self.onward = [("key", k) for k in dict.fromkeys(u[1] for u in self.b.uses if u[0] in ("tap", "hold") and u[2] & {"skip", "confirm"} and "avoid" not in u[2])]      # keys that lead to the next level
    def reset(self): self.grid = self.old = None; self.calm = 0; self.fresh()
    def fresh(self): "Forget this game, but not what was learned about how it works."
    def marks(self): return [(*self.b_.xy(r, c), (0, 0, 255)) for r in range(self.b_.at[5]) for c in range(self.b_.at[6])] if self.b_.at else []
    def step(self):
        e = self.eye; t = e.t; self.a.still_since = self.alive = t
        if t < self.wait: return None
        if self.b_.at is None:
            if not self.b_.find(e.full, self.LOOSE, self.LEAST, self.blind % 2 == 1):
                self.blind += 1; self.why = "looking for the board"; return self.again("no board in sight: try the buttons") if self.blind > 5 else None
            self.old = None; self.calm = 0; self.found()
        P = self.b_.look(e.full, self.PART, self.WHOLE); self.calm = self.calm + 1 if self.old is not None and self.old.shape == P.shape and gap(P, self.old).max() < 3 else 0; self.old = P
        if self.calm: self.rest = t
        else:
            self.changed = t
            if t - self.rest > 5: self.calm = 1; self.rest = t - 4                 # something keeps blinking, the winning line perhaps: go on all the same
        self.blind = 0; return self.play(P)
    def go(self, p, more=0): p.commit = True; self.wait = self.eye.t + .2 + p.ms / 1000 + more; self.calm = 0; return p
    def tap(self, p, c, quick=False):
        x, y = self.b_.xy(*c); return p.hold((), 50, (x, y)).hold((), 50, (x, y), "left") if quick else p.click(x, y)
    def away(self, p): return p.hold((), 50, self.park())
    def small(self):
        """Buttons too small for the eye's own list: outlined boxes, wider than high."""
        im = LIFT[self.eye.full]; H, W = im.shape[:2]; cs, _ = cv2.findContours(cv2.dilate(cv2.Canny(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 10, 28), np.ones((2, 2), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE); out = []
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if .03 * W < w < .4 * W and .018 * H < h < .1 * H and w > 1.3 * h and cv2.contourArea(c) > .8 * w * h and all(abs(x + w / 2 - q[0]) + abs(y + h / 2 - q[1]) > 20 for q in out): out.append((x + w / 2, y + h / 2))
        return out[:16]
    def led(self):
        """The game answers: whatever we pressed last was the right thing."""
        if self.shut: self.known = getattr(self, "trying", None); self.shut = 0; self.doors = []
        self.used = []
    def next(self, why, on=False):
        """This game is over: press what goes on, and look for the board afresh."""
        t = self.eye.t
        if not self.doors and t > self.asked + 1.2:
            self.shut += 1
            if self.known and self.shut < 2: self.doors = [self.known]             # what led on the last time
            elif self.shut > (2 if self.known else 1):                                                   # none of the likely ones: go through all the others, once each
                x, y = self.b_.at[:2] if self.b_.at else (0, 0); rest = [s for s in self.eye.buttons() + self.bars() + self.small() if (round(s[0] / 20), round(s[1] / 20)) not in self.used]
                self.doors = rest[:4]; self.used += [(round(s[0] / 20), round(s[1] / 20)) for s in rest[:4]]
                if not rest: self.used = []; self.shut = 0
        if on and not self.doors and self.onward and self.pressed_ < 3 and self.eye.t > self.asked + 1.2: self.doors = list(self.onward); self.pressed_ += 1
        q = self.again(why)
        if q is not None: self.b_.at = None; self.blind = 0; self.dud = 0
        return q

class Pairs(Table):
    """Turn over two cards at a time and remember every card seen."""
    name = "pairs"; SAME = 8
    def __init__(self, a): super().__init__(a); self.hide = 2.0
    def fresh(self): self.back = None; self.mem = {}; self.done = set(); self.up = []; self.at_ = -9.0; self.asked_ = None; self.none = 0
    def play(self, P):
        t = self.eye.t; R, C = P.shape[:2]; cells = [(r, c) for r in range(R) for c in range(C)]
        if not self.calm: return None
        if self.back is None:
            Q = P.reshape(R * C, -1); D = np.abs(Q[:, None] - Q[None]).mean(2) < self.SAME; k = int(D.sum(1).argmax())
            if D[k].mean() < .5:
                self.none += 1; return self.next("no covered cards: go on") if self.none > 4 else None
            self.back = P[cells[k]].copy()
        shut = gap(P, self.back) < self.SAME; new = [c for c in cells if not shut[c] and c not in self.done]; self.done -= {c for c in self.done if shut[c]}
        if new and self.asked_: self.led()
        for c in new:
            if c not in self.mem: self.mem[c] = P[c].copy()
        if new != self.up: self.up = new; self.at_ = t
        left = [c for c in cells if shut[c]]; same = lambda a, b: gap(self.mem[a], self.mem[b]) < self.SAME; p = self.prog()
        if len(new) >= 2:
            if len(new) == 2 and (gap(P[new[0]], P[new[1]]) < self.SAME or same(*new)) or t - self.at_ > self.hide + .5: self.done |= set(new); self.up = new = []; self.why = "a pair"
            else: self.closing = self.at_; self.why = "not a pair: wait until they close"; return None
        elif getattr(self, "closing", None) is not None: self.hide = min(self.hide, max(.4, t - self.closing)); self.closing = None
        if not left and not new: return self.next("all pairs found")
        if self.asked_ and t < self.asked_[1] + .5 and shut[self.asked_[0]]: return None
        self.dud = self.dud + 1 if self.asked_ and shut[self.asked_[0]] and len(new) == self.asked_[2] else 0
        if self.dud > 5: return self.next("the cards do not answer")
        blank = [c for c in left if c not in self.mem]
        if new: q = next((c for c in left if c in self.mem and same(c, new[0])), None) or (blank or left)[0]; self.why = "the second card"
        else:
            two = next(((a, b) for i, a in enumerate(left) if a in self.mem for b in left[i + 1:] if b in self.mem and same(a, b)), None)
            if two: self.why = "a pair we know"; self.asked_ = (two[1], t + .3, 1); return self.go(self.away(self.tap(self.tap(p, two[0]), two[1])))
            q = (blank or left)[0]; self.why = f"the first card, {len(blank)} not seen yet"
        self.asked_ = (q, t, len(new)); return self.go(self.away(self.tap(p, q)))

class Lights(Table):
    """Two looks, on and off. A click switches a pattern of cells, learned by clicking; which cells to click is a sum in arithmetic modulo two."""
    name = "lights"; LEAST = (2, 2)
    def __init__(self, a): super().__init__(a); self.two = None; self.goal = 0; self.effect = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)); self.sure = False; self.won = self.none = self.idle = 0; self.solved = False
    def fresh(self): self.tried = None; self.same = 0
    @staticmethod
    def solve(R, C, effect, want):
        """The fewest clicks that switch exactly the cells in `want`, or None."""
        n = R * C; rows = [0] * n
        for r in range(R):
            for c in range(C):
                for i, j in effect:
                    if 0 <= r + i < R and 0 <= c + j < C: rows[(r + i) * C + c + j] |= 1 << (r * C + c)
        rows = [v | (int(want[i // C, i % C]) << n) for i, v in enumerate(rows)]; at = 0; lead = []
        for k in range(n):
            j = next((j for j in range(at, n) if rows[j] >> k & 1), None)
            if j is None: continue
            rows[at], rows[j] = rows[j], rows[at]
            for j in range(n):
                if j != at and rows[j] >> k & 1: rows[j] ^= rows[at]
            lead.append(k); at += 1
        if any(rows[j] >> n & 1 for j in range(at, n)): return None
        one = sum(1 << k for j, k in enumerate(lead) if rows[j] >> n & 1); free = [k for k in range(n) if k not in lead]; null = [(1 << f) | sum(1 << k for j, k in enumerate(lead) if rows[j] >> f & 1) for f in free][:8]; best = one
        for m in range(1 << len(null)):
            v = one
            for i, z in enumerate(null):
                if m >> i & 1: v ^= z
            if bin(v).count("1") < bin(best).count("1"): best = v
        return [divmod(k, C) for k in range(n) if best >> k & 1]
    def play(self, P):
        if not self.calm: return None
        t = self.eye.t; R, C = P.shape[:2]; Q = P.reshape(R * C, -1)
        if self.two is None:
            a = Q[int(np.abs(Q - Q.mean(0)).mean(1).argmax())]; b = Q[int(np.abs(Q - a).mean(1).argmax())]
            for _ in range(4): m = np.abs(Q - a).mean(1) < np.abs(Q - b).mean(1); a, b = (Q[m].mean(0) if m.any() else a), (Q[~m].mean(0) if (~m).any() else b)
            if np.abs(a - b).mean() < 9:
                self.same += 1; self.why = "all cells look the same"
                if self.same > 8: self.same = 0; return self.next("nothing to switch")
                return None
            lit = lambda v: float((lambda q: q.max(1).mean() + (q.max(1) - q.min(1)).mean())(v.reshape(-1, 3))); self.two = (a, b) if lit(a) < lit(b) else (b, a)      # off, on
        d = [np.abs(Q - v).mean(1) for v in self.two]; on = (d[1] < d[0]).reshape(R, C)
        if np.minimum(*d).max() > .8 * np.abs(self.two[0] - self.two[1]).mean() + 6:
            self.dud += 1; self.why = "something covers the board"; return self.next("something covers the board") if self.dud > 4 else None
        self.dud = 0
        if self.tried is not None and self.tried[0].shape == on.shape:
            was, c, many = self.tried; self.tried = None; diff = was ^ on; hit = tuple((int(r) - c[0], int(k) - c[1]) for r, k in np.argwhere(diff))
            if not hit:
                self.none += 1; self.sure = self.sure and self.none < 2
                if self.none > 2: self.none = 0; return self.next("the cells do not answer")
            else:
                self.none = 0; self.led()
                if not many:
                    expect = {(i, j) for i, j in self.effect if 0 <= c[0] + i < R and 0 <= c[1] + j < C}
                    if set(hit) == expect: self.sure = True
                    elif len(hit) < .8 * R * C: self.effect = hit
        want = on if self.goal == 0 else ~on
        if not want.any():
            self.same += 1; self.solved = True; self.why = "solved: waiting for the next one"
            if self.same > 8:
                self.same = 0; self.idle += 1
                if not self.won and self.idle % 3 == 0: self.goal ^= 1; return None      # no button leads on: perhaps all of them must be on
                return self.next("solved: go on")
            return None
        if self.solved: self.won += 1; self.solved = False
        self.same = 0
        s = self.solve(R, C, self.effect, want); p = self.prog()
        if s is None:
            s = self.solve(R, C, self.effect, ~want) if not self.sure else None
            if s is None: self.sure = False; s = [(R // 2, C // 2)]; self.why = "trying what a click does"
        s.sort(key=lambda c: abs(c[0] - (R - 1) / 2) + abs(c[1] - (C - 1) / 2)); s = s[:16] if self.sure else s[:1]; self.why = f"{len(s)} clicks to go"
        for c in s: self.tap(p, c, True)
        self.tried = (on, s[0], len(s) > 1); return self.go(self.away(p), .1)

class Duel(Table):
    """Two players take turns on one board. Which look is ours is seen after our first move; `duel.py` has the rules and the search."""
    THINK = 9
    def __init__(self, a): super().__init__(a); self.look_ = {}; self.blank = None; self.missed = 0; self.placed = False; self.shot = self.spot_ = None
    def fresh(self): self.empty = None; self.mind = None; self.sent = None; self.stuck = 0; self.bad = Counter()
    def read(self, P):
        """0 empty, 1 ours, 2 theirs, 3 a look we don't know."""
        names = [0] + [k for k in (1, 2) if k in self.look_]; m = P[:, :, 2:-2, 2:-2]; D = np.stack([gap(m, self.empty[2:-2, 2:-2])] + [gap(m, self.look_[k][2:-2, 2:-2]) for k in names[1:]]); near = D.argmin(0); out = np.array(names)[near]; out[D.min(0) > (22 if len(names) == 3 else 7)] = 3; return out      # until both sides are known, anything that is not empty is news
    def first(self, P):
        """How an empty cell looks: the commonest look the first time, and remembered for the next games."""
        if self.blank is not None and self.missed < 4: self.empty = self.blank; return
        R, C = P.shape[:2]; Q = P.reshape(R * C, -1); D = np.abs(Q[:, None] - Q[None]).mean(2) < 9; self.empty = P[divmod(int(D.sum(1).argmax()), C)].copy() if D.sum(1).max() >= .5 * R * C else None
        if self.missed >= 4: self.missed = 0; self.look_ = {}
        self.blank = self.empty
    def play(self, P):
        t = self.eye.t
        if self.calm < 1: return None
        if self.empty is None:
            self.first(P)
            if self.empty is None: self.stuck += 1; self.why = "the board is not clear yet"; return self.next("not a new board: go on") if self.stuck > 5 else None
        if self.spot_: q, self.spot_ = self.spot_, None; self.look_[1] = P[q].copy() if gap(P[q], self.empty) > 7 else None; self.look_ = {k: v for k, v in self.look_.items() if v is not None}
        B = self.read(P); self.grid = B
        if self.sent:
            B0, c, since = self.sent; new = [tuple(int(v) for v in q) for q in np.argwhere((B != B0))]; came = [q for q in new if B0[q] == 0]
            if not came:
                if t - since < 1.6: return None
                self.sent = None; self.dud += 1; self.why = "that move was not allowed"
                if not self.elsewhere(): self.bad[c] += 1
                if self.dud > 3: return self.next("the board does not answer")
            else:
                self.dud = self.missed = 0; self.led()
                if not self.placed and self.crossings(c): return None
                mine = self.landed(c, came)
                if 1 not in self.look_ and mine is not None: self.look_[1] = P[mine].copy()
                if len(came) > 1 and 2 not in self.look_: other = max((q for q in came if q != mine), key=lambda q: gap(P[q], self.empty)); self.look_[2] = P[other].copy() if gap(P[other], P[mine]) > 12 else None; self.look_ = {k: v for k, v in self.look_.items() if v is not None}
                if len(came) < 2 and t - since < 5 and not self.finished(self.read(P)): self.why = "waiting for the other player"; return None
                self.sent = None; self.bad.clear(); B = self.read(P)
        elif 2 not in self.look_ and 1 in self.look_ and (B == 3).any(): q = max(map(tuple, np.argwhere(B == 3)), key=lambda q: gap(P[q], self.empty)); self.look_[2] = P[q].copy(); B = self.read(P)
        if (B == 3).mean() > .3: self.stuck += 1; self.missed += self.stuck == 6; return self.next("something covers the board") if self.stuck > 5 else None
        if self.finished(B): self.stuck += 1; self.why = "the game is over"; return self.next("the game is over: a new one") if self.stuck > 4 else None
        self.stuck = 0; key = B.tobytes()
        if self.mind is None or self.mind[0] != key: self.mind = [key, duel.Search(self.rules(B)), 0]
        s = self.mind[1]; moves = [m for m in s.rules.moves(s.rules.start) if not self.bad[self.cell(m)]]
        if not moves:
            if self.changed < t - 4: return self.next("no move left")
            self.why = "no move: waiting"; return None
        if len(moves) > 1 and self.mind[2] < self.THINK and not s.sure: self.mind[2] += 1; s.work(self.WORK if B.size < 100 else self.WORK // 2); self.why = f"thinking, {s.depth} moves deep, {s.value:.0f}"; return None
        m = s.best if s.best in moves else moves[0]; c = self.cell(m); self.sent = (B.copy(), c, t); self.why = f"move {c}, {s.depth} deep, {s.value:.0f}"; self.mind = None; self.shot = self.eye.full.copy() if not self.placed else None
        return self.go(self.away(self.tap(self.prog(), c)), .2)
    def landed(self, c, came): return c if c in came else came[0]
    def crossings(self, c):
        """Where did our first piece land? On some boards pieces stand where the lines cross, half a cell from the middle of the squares."""
        self.placed = True
        if self.shot is None or self.shot.shape != self.eye.full.shape: return False
        x, y = self.b_.xy(*c); x0, y0, px, py, _, R, C = self.b_.at; a, b = max(0, int(x - .95 * px)), max(0, int(y - .95 * py)); q = lambda f: f[b:int(y + .95 * py), a:int(x + .95 * px)].astype(np.int16); d = np.abs(q(self.eye.full) - q(self.shot)).max(2) > 40; n, _, st, ce = cv2.connectedComponentsWithStats(d.astype(np.uint8))
        if n < 2: return False
        k = 1 + int(st[1:, 4].argmax()); dx, dy = (ce[k][0] + a - x) / px, (ce[k][1] + b - y) / py
        if not (.3 < abs(dx) < .7 and .3 < abs(dy) < .7): return False
        self.b_.at = (x0 - px / 2, y0 - py / 2, px, py, 0, R + 1, C + 1); self.fresh(); self.old = None; self.blank = None; self.look_ = {}; self.calm = 0; r, k = round((y + dy * py - y0 + py / 2) / py), round((x + dx * px - x0 + px / 2) / px); self.spot_ = (r, k); return True
    def elsewhere(self): "Is there another place to click for the same move?"

class Line(Duel):
    """So many in a row wins. Pieces may fall to the lowest free cell of a column."""
    name = "line"
    WORK = 1800
    def __init__(self, a):
        super().__init__(a); low = self.b.text.lower(); m = re.search(r"\b(three|four|five|3|4|5)(?: \w+){0,4} in an? (?:unbroken |uninterrupted )?(?:row|line)\b|\b(?:line|row) of (three|four|five|3|4|5)\b", low); w = m and (m[1] or m[2]); self.k = {"three": 3, "four": 4, "five": 5}.get(w) or int(w or 3)
        self.aim = 0; self.fall = bool(re.search(r"\bcolumns?\b|\bfalls?\b|\bdrops?\b", low))
    def landed(self, c, came):
        if c in came and not self.fall: return c
        mine = [q for q in came if q[1] == c[1]]
        if c not in came and mine: self.fall = True
        return max(mine or came)
    def elsewhere(self):
        """Some games want the click above the column, or on the cell where the piece will land."""
        if not self.fall or 1 in self.look_: return False
        self.aim += 1; return self.aim < 6
    def rules(self, B): return duel.Lines(B, self.k, self.fall)
    def finished(self, B): return (B != 0).all() or duel.Lines(B, self.k, self.fall).won()
    def cell(self, m): return ((0, -1, m[0])[self.aim % 3], m[1]) if self.fall else m

class Flip(Duel):
    """Discs caught between two of the other colour change sides."""
    name = "flip"; LEAST = (4, 4); WORK = 700
    def first(self, P):
        super().first(P)
        if self.empty is None: return
        D = gap(P, self.empty); on = [q for q in map(tuple, np.argwhere(D > 20))]
        if len(on) < 4 or 1 in self.look_ and 2 in self.look_: return
        a = P[on[0]]; b = P[max(on, key=lambda q: gap(P[q], a))]
        if gap(a, b) > 20: dark, light = sorted((a, b), key=lambda v: float(v.mean())); w = re.search(r"\b(?:you|we)(?: \w+){0,2} (black|dark|white|light)\b", self.b.text.lower()); self.look_ = {1: dark.copy(), 2: light.copy()} if not w or w[1] in ("black", "dark") else {1: light.copy(), 2: dark.copy()}
    def play(self, P):
        if self.dud > 2 and len(self.look_) == 2 and not getattr(self, "swapped", False): self.swapped = True; self.dud = 0; self.look_ = {1: self.look_[2], 2: self.look_[1]}; self.mind = None; self.bad.clear()      # perhaps we are the other colour
        return super().play(P)
    def rules(self, B): return duel.Discs(B)
    def finished(self, B): r = duel.Discs(B); s = r.start; return not r.moves(s) and not r.moves((s[1], s[0]))
    def cell(self, m): return m

class Push(Table):
    """A figure walks and pushes boxes onto marked places. Walk a step to see who we are, sort the cells by how much floor they show, then plan pushes."""
    name = "push"; LOOSE = True; WHOLE = True; PART = .8; NEAR = 6; WAY = {"left": (0, -1), "right": (0, 1), "up": (-1, 0), "down": (1, 0)}
    def __init__(self, a): super().__init__(a); self.old_plans = []; self.plan = self.base_ = None; self.looks = []; self.use = []; self.seen_ = None; self.role = {}; self.slow = self.fails = self.starts = self.good_ = self.floor_ = 0; self.eased = False
    def fresh(self): self.me = self.origin = None; self.test = None; self.asks = 0; self.drop(); self.map = None; self.over = 0; self.expect = None
    def drop(self):
        """Letting go of a big search at once takes long, so it is taken apart a little in every reply."""
        if getattr(self, "plan", None) is not None: self.old_plans.append(self.plan.seen); self.old_plans.append(self.plan.heap)
        self.plan = None
    def step(self):
        for _ in range(4000):
            if not self.old_plans: break
            q = self.old_plans[-1]
            if not q: self.old_plans.pop()
            elif isinstance(q, dict): q.popitem()
            else: q.pop()
        return super().step()
    def found(self): self.b_.settle(self.eye.full)
    def sort(self, P):
        """The number of every cell's look. A thin ring is a small part of a cell, but clear where it is, so the largest difference counts as well."""
        Q = P.reshape(-1, *P.shape[2:]); N = np.full(len(Q), -1); tried = 0; spare = None; tint = Q.mean((1, 2))
        if self.seen_ is not None and self.seen_[0].shape == P.shape: same = np.abs(P - self.seen_[0]).max((2, 3, 4)).ravel() < 3; N[same] = self.seen_[1].ravel()[same]
        while (N < 0).any():
            left = np.flatnonzero(N < 0)
            if tried < len(self.looks):
                L = np.stack(self.looks[tried:]); far = np.abs(tint[left][:, None] - L.mean((1, 2))[None]).max(-1); m = np.full(far.shape, 99.0); i, j = np.nonzero(far < self.NEAR)      # average colours that differ rule a pair out at once
                if len(i): d = np.abs(Q[left[i]] - L[j]).max(-1); m[i, j] = d.mean((1, 2)) + 99 * (d.max((1, 2)) > 30)
                k = m.argmin(1); ok = m[np.arange(len(left)), k] < self.NEAR; N[left[ok]] = k[ok] + tried; tried = len(self.looks); left = left[~ok]
                if not len(left): break
            if len(self.looks) < 160: self.looks.append(Q[left[0]].copy()); N[left[0]] = len(self.looks) - 1; self.use.append(0); continue
            if spare is None: here = set(N[N >= 0].tolist()); spare = iter(sorted((k for k in range(160) if k not in here), key=lambda k: (k in self.role and self.role[k] != "wall", self.use[k])))
            k = next(spare, None)
            if k is None: N[left] = 0; break
            self.role.pop(k, None); self.looks[k] = Q[left[0]].copy(); self.use[k] = self.eye.t; N[left[0]] = k; left = left[np.abs(tint[left] - tint[left[0]]).max(-1) < 12]; N[left[np.abs(Q[left] - self.looks[k]).max(-1).max((1, 2)) < 12]] = k      # full: forget the one not seen for longest
        for k in np.unique(N): self.use[k] = self.eye.t
        self.seen_ = P, N.reshape(P.shape[:2]); return self.seen_[1]
    def walk(self, p, ways, ms=50):
        for w in ways: p.tap(self.b.dirs[w], ms + 50 * self.slow, 50 + 50 * self.slow)
        return p
    def cover(self, v):
        """The share of a cell that is not floor. A floor with a pattern allows for more difference."""
        floors = [self.looks[k] for k, z in self.role.items() if z == "floor"]; key = tuple(map(id, floors))
        if not floors: return 1.0
        if self.base_ is None or self.base_[0] != key: f = [q.reshape(-1, 3) for q in floors]; self.base_ = key, np.stack([q.mean(0) for q in f]), max(22.0, 2.2 * max(float(np.percentile(np.abs(q - q.mean(0)).max(1), 85)) for q in f)), floors
        _, mean, far, _ = self.base_; return float((np.abs(v.reshape(1, -1, 3) - mean[:, None]).max(2) > far).mean(1).min())
    def understand(self, N, me):
        """Give every look a role: floor, goal, box, box on a goal or wall. Walls are what stands at the edge, and what has the colour of that."""
        if (N == N[me]).sum() == 1: self.role.setdefault(int(N[me]), "me")        # there is only one of us
        R, C = N.shape; edge = {int(N[r, c]) for r in range(R) for c in range(C) if r in (0, R - 1) or c in (0, C - 1)}; new = [int(k) for k in np.unique(N) if int(k) not in self.role]; tint = lambda k: self.looks[k].reshape(-1, 3).mean(0)
        for k in new:
            if self.cover(self.looks[k]) < .06: self.role[k] = "floor"
            elif k in edge: self.role[k] = "wall"
        base = [self.looks[k] for k, z in self.role.items() if z == "floor"]; walls = [tint(k) for k, z in self.role.items() if z == "wall"]
        for k in new:                                                              # chequered floors: plain, and nearly the same colour
            v = self.looks[k]
            if k not in self.role and v.reshape(-1, 3).std(0).max() < 9 and np.ptp(v, axis=(0, 1)).max() < 25 and min(float(np.abs(v - q).mean()) for q in base) < 25: self.role[k] = "floor"
        for k in new:
            if k in self.role: continue
            n = self.cover(self.looks[k]); self.role[k] = "floor" if n < .06 else "goal" if n < .45 else "wall" if walls and min(np.abs(tint(k) - w).max() for w in walls) < 26 else "box"
        boxes = [k for k in new if self.role[k] == "box"]; old = [tint(k) for k, z in self.role.items() if z == "box" and k not in new]; count = Counter(int(v) for v in N.ravel()); boxes.sort(key=lambda k: -count[k])
        for k in boxes:                                                            # another colour of box: one that is already in place
            if old and min(np.abs(tint(k) - o).max() for o in old) > 26: self.role[k] = "boxon"
            else: old.append(tint(k))
        here = {self.role.get(int(k)) for k in np.unique(N)}
        if "goal" in here and "box" not in here:                                   # with a free goal in sight, some box must still be loose
            for k in new: self.role[k] = "box" if self.role[k] == "boxon" else self.role[k]
    def board(self, N, me):
        z = np.array([[self.role.get(int(v), "wall") for v in row] for row in N]); boxes = frozenset(map(tuple, np.argwhere((z == "box") | (z == "boxon")).tolist())); goals = frozenset(map(tuple, np.argwhere((z == "goal") | (z == "boxon") | (z == "meon")).tolist())); wall = {tuple(q) for q in np.argwhere(z == "wall").tolist()} - {me}; room = {me}; todo = [me]
        for q in todo:                                                             # only what lies in the same room as we do
            for i, j in self.WAY.values():
                a = (q[0] + i, q[1] + j)
                if a not in room and a not in wall and 0 <= a[0] < z.shape[0] and 0 <= a[1] < z.shape[1]: room.add(a); todo.append(a)
        return {(r, c) for r in range(z.shape[0]) for c in range(z.shape[1])} - room, boxes & room, goals & room
    def play(self, P):
        t = self.eye.t; ways = [w for w in self.WAY if w in self.b.dirs]; p = self.prog()
        if self.calm < 1: return None
        N = self.sort(P)
        if self.expect is not None and self.me is not None: return self.check(P, N)
        if self.me is None:
            if self.test is None:
                known = [tuple(q) for q in np.argwhere(np.isin(N, [k for k, z in self.role.items() if z in ("me", "meon")])).tolist()]
                if len(known) != 1:                                                # a little different from before, looking another way perhaps
                    us = [self.looks[k] for k, z in self.role.items() if z in ("me", "meon")]; known = [(r, c) for r in range(N.shape[0]) for c in range(N.shape[1]) if self.role.get(int(N[r, c])) not in ("floor", "wall", "goal", "box", "boxon") and any(np.abs(P[r, c] - u).mean() < 16 for u in us)]
                if len(known) == 1 and any(z == "floor" for z in self.role.values()): self.me = self.origin = known[0]; return self.think(P, N)
                if self.asks > 7: self.fails += 1; self.role = {}; return self.next("nothing here obeys the keys")
                w = ways[self.asks % len(ways)]; self.asks += 1; self.test = (P, N, w); self.why = f"who are we? try {w}"; return self.go(self.walk(p, [w], 100), .15)
            P0, N0, w = self.test; self.test = None; dr, dc = self.WAY[w]
            if P0.shape != P.shape: return None
            D = {tuple(q) for q in np.argwhere(gap(P, P0) > 4).tolist()}; tail = [a for a in D if (a[0] - dr, a[1] - dc) not in D]
            if len(D) not in (2, 3) or len(tail) != 1: return None
            a = tail[0]; b = (a[0] + dr, a[1] + dc); c = (b[0] + dr, b[1] + dc)
            if b not in D or len(D) == 3 and c not in D: return None
            if self.role.get(int(N0[a])) in ("floor", "wall", "goal", "box", "boxon"): return None      # that was something else moving
            if (N0 == N0[a]).sum() > 1 or (N == N[b]).sum() > 1: return None
            learn = lambda k, what: self.role.setdefault(int(k), what); looks = self.looks; bare = any(z == "floor" for z in self.role.values())
            if not bare or self.cover(looks[int(N[a])]) < .06: learn(N[a], "floor")
            elif self.cover(looks[int(N[a])]) < .45: learn(N[a], "goal")            # we were standing on one
            if len(D) == 3 and self.cover(looks[int(N0[b])]) > .4: learn(N0[b], "box")
            elif len(D) == 2: learn(N0[b], "floor" if self.cover(looks[int(N0[b])]) < .06 else "goal")
            on = lambda k: "meon" if self.role.get(int(k)) == "goal" else "me"; learn(N0[a], on(N[a])); learn(N[b], on(N0[b])); self.me = b; self.origin = a
        return self.think(P, N)
    def think(self, P, N):
        if self.plan is None:
            self.understand(N, self.me); wall, boxes, goals = self.board(N, self.me)
            if self.role.get(int(N[self.me])) == "meon": goals |= {self.me}
            if self.map is not None and self.map[1] and len(self.map[1]) >= len(boxes): goals = self.map[1]; wall = self.map[0]
            if not boxes or boxes <= goals:
                self.over += 1; self.why = "every box is in place"; return self.next("level done: go on", True) if self.over > 2 else None
            if len(goals) == len(boxes) - 1 and self.origin not in goals: goals = goals | {self.origin}      # one is missing: it must be under our feet
            if len(goals) < len(boxes): self.over += 1; self.why = f"{len(boxes)} boxes but {len(goals)} goals"; return self.restart() if self.over > 3 else None
            self.pressed_ = 0; self.led(); self.map = (wall, goals); self.plan = duel.Pushes(P.shape[:2], wall, goals, boxes, self.me); self.turns = 0; self.why = "the room is clear: plan"; return None
        s = self.plan; self.turns += 1; done = s.work(5000)
        if not done and self.turns < 350: self.why = f"planning, {len(s.seen)} positions"; return None
        if not s.path: self.fails += 1; self.why = "no way to solve it from here"; return self.restart()
        self.moves = s.path; self.box = s.boxes; return self.act()
    def restart(self):
        """Begin the level again, by the key or button the brief gives for it. If that has not helped, forget what the looks mean."""
        if self.fails > 2: self.role = {}; self.looks = []; self.use = []; self.seen_ = None; self.fails = 0
        self.starts += 1
        if self.starts % 5 == 0: return self.next("another level, perhaps")
        keys = [m[1] for m in self.b.again if m[0] == "key"] or [k for k in self.b.start if len(k) == 1]; self.fresh(); self.why = "start this level again"
        return self.go(self.prog().tap(keys[0], 100, 100), .5) if keys else self.next("start this level again")
    def act(self):
        q = self.moves[:24]; self.moves = self.moves[24:]; me, box = self.me, set(self.box)
        for w in q:
            d = self.WAY[w]; me = (me[0] + d[0], me[1] + d[1])
            if me in box: box.remove(me); box.add((me[0] + d[0], me[1] + d[1]))
        self.expect = (me, frozenset(box), q[-1]); self.why = f"{len(q)} steps, {len(self.moves)} more"; return self.go(self.walk(self.prog(), q), .15)
    def check(self, P, N):
        """Did the steps do what we thought? What stands where we expect ourselves or a box teaches how those look."""
        me, box, _ = self.expect; wall, goals = self.map; self.expect = None; ok = N.shape == self.plan.shape
        if ok:
            now, then = {tuple(q) for q in np.argwhere(np.isin(N, [k for k, z in self.role.items() if z in ("box", "boxon")])).tolist()}, box
            for c in then - now:
                k = int(N[c]); n = self.role.get(k)
                if n is None and self.cover(self.looks[k]) > .4: n = self.role[k] = "boxon" if c in goals else "box"
                if n in ("box", "boxon"): now.add(c)
            ok = now == set(then) and self.role.get(int(N[me])) not in ("floor", "goal", "box", "boxon")
            ok = ok and int((N == N[me]).sum()) == 1
            if ok and self.role.get(int(N[me])) == "wall": del self.role[int(N[me])]
            if ok and int(N[me]) not in self.role: self.role[int(N[me])] = "meon" if me in goals else "me"
        if ok:
            self.me, self.box = me, box
            if box <= goals: self.over += 1; self.expect = (me, box, None); self.fails = 0; self.why = "level done"; return self.next("level done: go on", True) if self.over > 2 else None
            self.good_ += 1
            if self.good_ > 3 and self.slow > self.floor_: self.slow -= 1; self.good_ = 0; self.eased = True
            if self.moves: return self.act()
        elif box <= goals: self.fails = 0; q = self.next("level done: go on", True) if self.onward else None; return q or self.again_look()
        if self.eased: self.floor_ = self.slow + 1
        self.eased = False; self.good_ = 0; self.slow = min(3, self.slow + 1); old = self.map; self.fresh(); self.map = old if N.shape == self.plan_shape(old) else None; self.why = "that went differently: look again"; return None
    def plan_shape(self, m): return self.b_.at[5], self.b_.at[6]
    def again_look(self): self.pressed_ = 0; self.fresh(); self.b_.at = None; self.why = "a new level"; return None

class Order(Table):
    """Numbered tiles and one gap: read the numbers, then search with a distance that never forgets which tiles block each other."""
    name = "order"; LEAST = (3, 3)
    def __init__(self, a): super().__init__(a); self.dig = Digits()
    def fresh(self): self.path = None; self.plan = None; self.hope = None; self.over = 0
    def numbers(self, P):
        """The number on every cell, 0 for the gap, or None. Each number is used once, so the best fit for all together wins."""
        x0, y0, px, py, _, R, C = self.b_.at; w, h = self.b_.box; f = cv2.cvtColor(self.eye.full, cv2.COLOR_BGR2GRAY).astype(np.int16); n = R * C; S = np.full((n, n), -.5); ink = []
        for i in range(n):
            x, y = self.b_.xy(*divmod(i, C)); q = f[int(y - .36 * h):int(y + .36 * h), int(x - .4 * w):int(x + .4 * w)]
            if not q.size: return None
            d = np.abs(q - np.median(q)); m = (d > max(30, .5 * d.max())).astype(np.uint8); k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); parts = sorted((int(st[j][0]), j) for j in range(1, k) if st[j][3] > .22 * h and st[j][4] > 12); ink.append(len(parts))
            if not parts: S[i, 0] = 1; continue
            if len(parts) > 2: continue
            fits = [{v: self.dig.read(lab == j, (v,))[1] for v in range(10)} for _, j in parts]
            for v in range(1, n):
                s = str(v)
                if len(s) == len(parts): S[i, v] = float(np.mean([fits[a][int(ch)] for a, ch in enumerate(s)]))
        if ink.count(0) != 1: return None
        B = [-1] * n
        for i, v in sorted(((i, v) for i in range(n) for v in range(n)), key=lambda q: -S[q]):
            if B[i] < 0 and v not in B: B[i] = v
        return tuple(B)
    def play(self, P):
        if not self.calm: return None
        R, C = P.shape[:2]; B = self.numbers(P)
        if B is None: self.over += 1; self.why = "cannot read the tiles"; return self.next("cannot read the tiles") if self.over > 6 else None
        if B == tuple(list(range(1, R * C)) + [0]): self.over += 1; self.why = "all in order"; return self.next("all in order: go on") if self.over > 2 else None
        self.over = 0
        if self.path and B != self.hope: self.path = None; self.plan = None
        if not self.path:
            if self.plan is None or self.plan.first != B: self.led(); self.plan = duel.Slides(R, C, B); self.turns = 0
            self.turns += 1
            if not self.plan.work(1500) and self.turns < 300: self.why = f"planning, {len(self.plan.seen)} positions"; return None
            if not self.plan.path: return self.next("this order cannot be solved")
            self.path = list(self.plan.path)
        p = self.prog(); b = list(B)
        for c in self.path[:10]:
            g = b.index(0); b[g], b[c] = b[c], 0
            if "click" in self.b.point: self.tap(p, divmod(c, C), True).hold((), 100)
            else: d = c - g; p.tap(self.b.dirs["left" if d == 1 else "right" if d == -1 else "up" if d > 0 else "down"], 50, 100)
        self.path = self.path[10:]; self.hope = tuple(b); return self.go(self.away(p) if "click" in self.b.point else p, .2)
