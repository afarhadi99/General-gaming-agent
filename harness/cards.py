"""Playing cards on a table: solitaire in columns, with a deck to go through or with free cells.

The eye finds white cards of one width and reads the corner of each: the rank by its letter or number, the suit by its colour and shape.
The mind plays out moves in its head. Where all cards lie open it looks for a way to the end; where some are hidden it looks for the
moves that turn over the most, and goes through the deck when nothing else helps."""
import functools, re
import cv2, numpy as np
import labels, patience, reader
from board import Cells
from desk import Desk

RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
RED = lambda c: c[1] in "hd"
@functools.lru_cache(1)
def suits():
    """The four signs, drawn once."""
    out = {}
    for s in "hdsc":
        for fat in (0, 1):
            m = np.zeros((130, 130), np.uint8)
            if s == "d": w = 38 + 8 * fat; cv2.fillPoly(m, [np.array([(65, 12), (65 + w, 65), (65, 118), (65 - w, 65)])], 255)
            elif s in "hs":
                r = 24 + 3 * fat; cv2.circle(m, (65 - r + 2, 42), r, 255, -1); cv2.circle(m, (65 + r - 2, 42), r, 255, -1); cv2.fillPoly(m, [np.array([(65 - 2 * r + 5, 54), (65 + 2 * r - 5, 54), (65, 112)])], 255)
                if s == "s": m = m[::-1].copy(); cv2.fillPoly(m, [np.array([(65, 70), (80, 120), (50, 120)])], 255)
            else:
                r = 22 + 3 * fat; cv2.circle(m, (65, 36), r, 255, -1); cv2.circle(m, (40, 72), r, 255, -1); cv2.circle(m, (90, 72), r, 255, -1); cv2.fillPoly(m, [np.array([(65, 50), (80, 118), (50, 118)])], 255)
            y, x = np.where(m); out.setdefault(s, []).append(labels.shape(m[y.min():y.max() + 1, x.min():x.max() + 1]))
    return out
@functools.lru_cache(1)
def tens():
    """"10" as one mark, for corners where the two digits touch."""
    cs, vs, ws = labels.letters(); out = []
    for i in np.where(cs == "1")[0]:
        j = next((j for j in range(i, len(cs)) if cs[j] == "0"), None)
        if j is not None: a, b = vs[i].reshape(30, 22)[3:27, 3:19], vs[j].reshape(30, 22)[3:27, 3:19]; a = cv2.resize(a, (7, 24)); m = np.hstack([a, np.full((24, 3), min(a.min(), b.min()), np.float32), b]); m = m - m.min(); out.append(labels.shape(m))
    return np.array(out)
def assign(S):
    """One card for each place, so that the sum of S is as high as possible (the Hungarian method)."""
    n = len(S); C = -S; u, v = np.zeros(n + 1), np.zeros(n + 1); match = np.zeros(n + 1, int); way = np.zeros(n + 1, int)
    for i in range(1, n + 1):
        match[0] = i; j = 0; low = np.full(n + 1, 1e9); used = np.zeros(n + 1, bool)
        while True:
            used[j] = True; k = match[j]; cur = C[k - 1] - u[k] - v[1:]; better = ~used[1:] & (cur < low[1:]); low[1:][better] = cur[better]; way[1:][better] = j; free = np.where(used, 1e9, low); free[0] = 1e9; j2 = int(free.argmin()); d = free[j2]; u[match[used]] += d; v[used] -= d; low[~used] -= d; j = j2
            if match[j] == 0: break
        while j: match[j] = match[way[j]]; j = way[j]
    out = np.zeros(n, int); out[match[1:] - 1] = np.arange(n); return out
suits(); tens(); reader.net(); NET = .15
# how much ink a spade has more than a club: in 16 rows from top to bottom, then the same for the outer parts only. Fitted to the signs of 40 fonts
MORE = np.array([-1.69, -3.24, -2.84, .09, 1.41, -.45, .4, 1.0, .02, .08, .01, .38, -.03, -.5, -.47, -.58, .68, .11, -.52, 1.36, 2.08, -.55, -.21, .75, -.12, -.1, -.49, -.13, .17, -.02, .27, .65])
def club_or_spade(g):
    """Above 0 for a spade, below 0 for a club."""
    g = g * (g > 60) / max(1.0, float(g.max())); r = cv2.resize(g.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA if g.shape[0] > 16 else cv2.INTER_LINEAR); return float(np.r_[r.sum(1) / 16, (r[:, :5].sum(1) + r[:, 11:].sum(1)) / 10] @ MORE) + .28

class Table:
    """Reads the cards. All sizes are in card widths."""
    def __init__(self): self.w = None; self.reader = labels.Letters(); self.art = False
    def white(self, f): b, g, r = cv2.split(f); low, top = cv2.min(cv2.min(b, g), r), cv2.max(cv2.max(b, g), r); return ((low > 205) & (cv2.subtract(top, low) < 32)).astype(np.uint8)
    def size(self, f):
        """The width of a card: many white things of the same width, higher than wide."""
        m = cv2.morphologyEx(self.white(f), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4); H, W = m.shape; b = [tuple(int(v) for v in s) for s in st[1:] if .025 * W < s[2] < .25 * W and s[3] > 1.2 * s[2] and s[4] > .35 * s[2] * s[3]]; best = None
        for s in b:
            k = sum(abs(q[2] - s[2]) <= max(2, .05 * s[2]) for q in b)
            if best is None or (k, s[2]) > best: best = (k, s[2])
        return best[1] if best and best[0] >= 2 else None
    def look(self, f):
        """Every white stretch of a card's width: (x, top, bottom, [(y of the card, rank, suit, sure)])."""
        w = self.size(f) or self.w; self.detail = {}; self.blank = []
        if not w: return []
        if self.w is None or abs(w - self.w) > .04 * self.w: self.w = w
        w = self.w; m = cv2.morphologyEx(self.white(f), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4); out = []
        for x, y, a, h, area in st[1:]:
            if not (.93 * w < a < 1.9 * w) or h < 1.15 * w and y + h < m.shape[0] - 3 or h < .18 * w or area < .3 * a * h: continue
            if a > 1.08 * w: x = x + a - w                                      # a fan: only the card on the right is free
            cards = self.corners(f, int(x), int(y), int(h))
            if cards: out.append((float(x), float(y), float(y + h), cards))
            elif h > 1.2 * w: self.blank.append((float(x), float(y), float(y + h)))      # a card we cannot read
        return out
    def corners(self, f, x, y, h):
        z = 2 if self.w < 100 else 1; w = self.w * z; q = f[y:y + h, x:x + int(.7 * self.w)]      # small print is read better from a larger copy
        if z > 1: q = cv2.resize(q, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        q = q.astype(np.int16); dark = 255 - q.min(2); m = (dark > 90).astype(np.uint8); long, high = max(9, int(.32 * w)), max(8, int(.22 * w)); line = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((high, 1), np.uint8)); line[:, :int(.115 * w)] = 0; m[cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, long), np.uint8)) | line > 0] = 0      # the frame around a picture
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); marks = []
        for i in range(1, n):
            a, b, c, d, area = (int(v) for v in st[i])
            if 0 < a < .13 * w and d > .2 * w and d > 1.5 * c and d < .4 * w:   # the rank and the sign under it touch: cut where there is least ink
                ink = (lab[b:b + d, a:a + c] == i).sum(1); r = int(.4 * d) + int(ink[int(.4 * d):int(.75 * d)].argmin()); low = lab[b + r:b + d, a:a + c]; low[low == i] = n + i
                for i2, b2, d2 in ((i, b, r), (n + i, b + r, d - r)):
                    xs = np.flatnonzero((lab[b2:b2 + d2, a:a + c] == i2).any(0)); ys = np.flatnonzero((lab[b2:b2 + d2, a:a + c] == i2).any(1))
                    if len(xs): marks.append((a + int(xs[0]), b2 + int(ys[0]), int(xs[-1] - xs[0]) + 1, int(ys[-1] - ys[0]) + 1, i2))
                continue
            if a < 1 or not .06 * w <= d <= .32 * w or c > .34 * w or a + c >= q.shape[1] - 1 or area < 8: continue
            marks.append((a, b, c, d, i))
        left = [k for k in marks if k[0] < .13 * w and (dark[max(0, k[1] - 1):k[1] + k[3] + 1, max(0, k[0] - max(2, int(.02 * w))):k[0]] < 75).mean() > .6]                              # what stands right at the edge, on white
        if not left: return []
        out = []; used = set(); left.sort(key=lambda k: (k[1], k[0]))
        for k in left:
            if k in used or out and y + k[1] / z - out[-1][0] < .7 * k[3] / z: continue
            mates = [k] + [o for o in marks if o != k and o not in used and 0 < o[0] - k[0] < .3 * w and abs(o[1] - k[1]) < .25 * k[3] and .75 < o[3] / k[3] < 1.33 and o[0] - k[0] - k[2] < .1 * w]; mates.sort()
            rank, sure, all_ = self.rank(dark, lab, mates[:2])
            if rank != "10": mates = mates[:1]
            sign = max(self.suit(q, dark, lab, k).values())
            if sure < .6 or sign > sure + .02 or sign > .8 and sign > sure - .06 and not (rank == "A" and sure > .75): continue
            a = min(o[0] for o in mates); b = max(o[0] + o[2] for o in mates); low = max(o[1] + o[3] for o in mates); near = []
            for o in marks:                                                      # the suit stands under the rank, or beside it
                if o in mates: continue
                under = -.05 * w < o[1] - low < .16 * w and abs(o[0] + o[2] / 2 - (a + b) / 2) < .1 * w; beside = 0 <= o[0] - b < .16 * w and abs(o[1] + o[3] / 2 - (k[1] + low) / 2) < .1 * w
                if under or beside: near.append((max(self.suit(q, dark, lab, o).values()) + .05 * under, o))
            if not near:                                                        # squeezed so tightly that the small sign is covered: the large one, or at least the colour
                if sure < .72: continue
                big = [(max(v.values()), i, v) for i, o in enumerate(marks) if o not in mates and o not in used and a + .08 * w < o[0] < .4 * w and k[1] - .05 * w < o[1] < k[1] + .15 * w and o[3] > .08 * w for v in [self.suit(q, dark, lab, o)]]; own = self.suit(q, dark, lab, k); v = max(big)[2] if big and max(big)[0] > .6 else {r: .3 for r in own}
                best = max(v, key=v.get); used |= {*mates}; out.append((float(y + k[1] / z), rank, best, min(sure, .5 * v[best]), all_, v)); continue
            s, o = max(near); used |= {*mates, o}; small = self.suit(q, dark, lab, o); v = small; pair = tuple(small); big = [g for g in marks if g not in used and g[2] * g[3] > 1.4 * o[2] * o[3] and g[3] < .3 * w and k[1] - .05 * w < g[1] < k[1] + .22 * w and tuple(self.suit(q, dark, lab, g)) == pair]
            big = [(max(a.values()), i, a) for i, g in enumerate(big) for a in [self.suit(q, dark, lab, g)]]
            if big and max(big)[0] > .8: v = max(big)[2]                        # the large sign on the card is easier to read than the small one
            best = max(v, key=v.get); out.append((float(y + k[1] / z), rank, best, min(sure, v[best]), all_, v))
        ys = [o[0] for o in out] + [y + h]; art = [self.picture(f, x, a, min(b - a, 1.2 * w)) for a, b in zip(ys, ys[1:])]; self.art |= any(art)
        for i, (o, a) in enumerate(zip(out, art)):
            if self.art and a is not None: v = {r: q for r, q in o[4].items() if (r in "JQK") == a}; r = max(v, key=v.get); out[i] = (o[0], r, o[2], o[3], v, o[5])
        for o in out: self.detail[x, round(o[0])] = o[4:]
        return [o[:4] for o in out]
    def picture(self, f, x, y, h):
        """Does this strip of a card show a king, queen or jack in colours?"""
        w = self.w; q = f[int(y + .06 * w):int(y + h), int(x + .24 * w):int(x + .8 * w)].astype(int)
        if q.size < 60: return None
        b, g, r = q[:, :, 0], q[:, :, 1], q[:, :, 2]; return float(((r - b > 60) & (g - b > 45) | (b - r > 45)).mean()) > .03
    def cut(self, dark, lab, k): a, b, c, d, i = k; return np.where(lab[b:b + d, a:a + c] == i, dark[b:b + d, a:a + c], 0).astype(np.uint8)
    def rank(self, dark, lab, mates):
        L = labels; T = self.reader.table([self.cut(dark, lab, k) for k in mates]); one = {r: T[0][L.AT[r]] for r in RANKS if r != "10"}; best = max(one, key=one.get); sure = one[best]
        if len(mates) > 1 and mates[0][2] < .62 * mates[0][3] and T[1][L.AT["0"]] > .75 and max(T[0][L.AT["1"]], T[0][L.AT["I"]], T[0][L.AT["l"]]) > .7: return "10", float(T[1][L.AT["0"]]), {**one, "10": 1.0}
        a, b, c, d, i = mates[0]; v = L.shape(self.cut(dark, lab, mates[0])); one["10"] = float((tens() @ v).max()) if c > .7 * d else 0.0; net = reader.classify([reader.picture(self.cut(dark, lab, mates[0]))])[0]; one = {r: x + NET * (float(net[reader.CODE[r]]) if r != "10" else 0) for r, x in one.items()}; 
        if c > .55 * d:
            ink = self.cut(dark, lab, mates[0]).sum(0) / 255 / d; i, j = max(1, int(.15 * c)), int(.55 * c) + 1
            if len(ink[i:j]) and ink[i:j].min() < .16 and ink[:i + 1].max() > .3: one["10"] = max(one["10"], .75) + .25      # a gap after a first stroke: two digits
        best = max(one, key=one.get); return best, float(min(1.0, one[best])), one
    def suit(self, q, dark, lab, k):
        a, b, c, d, i = k; own = lab[b:b + d, a:a + c] == i; p = q[b:b + d, a:a + c][own]; deep = p[p.min(1) < np.percentile(p.min(1), 40) + 1]; red = float((deep[:, 2] - deep[:, :2].max(1)).mean()) > 45; v = labels.shape(self.cut(dark, lab, k)); g = self.cut(dark, lab, k)
        if not .55 < c / d < 1.5: return {z: 0.0 for z in ("hd" if red else "sc")}
        out = {z: max(float(v @ t) for t in suits()[z]) for z in ("hd" if red else "sc")}
        if not red: p = max(-1.0, min(1.0, club_or_spade(g))); m = max(out.values()); out = {"s": m + .12 * min(0, p), "c": m - .12 * max(0, p)}      # a spade and a club look much alike when they are small
        return out

class Patience(Desk):
    """Solitaire: columns, four piles to fill, and a deck or free cells."""
    name = "solitaire"
    def __init__(self, a):
        super().__init__(a); b = self.b; self.eyes = Table(); self.no = set(); self.last_home = None; self.deck = b.has(r"\b(?:deck|stock|draw pile|turn over a card)\b"); n = re.search(r"\b(\w+) (?:\w+ )?(?:free ?cells?|cells?)\b", b.text.lower()); self.cells = 0 if not b.has(r"\bcells?\b") else {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8}.get(n[1] if n else "", 4)
        build = "suit" if b.has(r"\b(?:down|built|build)\b[^.]*\b(?:by|in|same|one) suit\b") else "any" if b.has(r"\bregardless of (?:suit|colou?r)\b") else "turn"; self.R = patience.Rules(build, not b.has(r"\bany card\b[^.]*\bempty\b|\bempty\b[^.]*\bany card\b") and (self.deck or b.has(r"\bonly (?:a )?kings?\b")))
        self.left = b.has(r"\b(?:piles?|foundations?)\b[^.]*\btop left\b"); self.drag = "drag" in b.point; self.over = False; self.none = 0; self.slots = None; self.fresh()
    def fresh(self): self.grid = None; self.sent = None; self.plan = None; self.path = []; self.bad = 0; self.banned = set(); self.waste, self.stock, self.whole, self.turns = [], [], False, 0; self.odd = 0; self.dull = 0; self.home_at = {}; self.last = []; self.been = set(); self.did = {}
    def marks(self): return [(x + self.eyes.w / 2, self.ytab, (0, 0, 255)) for x in self.grid or ()]

    # -- the table
    def lay(self, seen):
        """At the start of a deal: where the columns are."""
        w = self.eyes.w; low = [s for s in seen if sum(o[1] >= s[2] - .1 * w for o in seen) < 4]
        if len(low) < (4 if not self.deck else 6): return False
        self.ytab = min(s[3][0][0] for s in low); self.off = float(np.median([s[3][0][0] - s[1] for s in low if len(s[3])])); xs = []
        for s in sorted(low):
            if not xs or s[0] - xs[-1] > .6 * w: xs.append(s[0])
        self.grid = xs; d = sorted(s[3][0][0] - self.ytab for s in low); d = [b - a for a, b in zip(d, d[1:]) if b - a > .04 * w]; self.down = min(d) if d and self.deck else .15 * w; self.first = None; self.slots = self.places(); return True
    def places(self):
        """Outlined places of a card's size above the columns, from left to right."""
        w = self.eyes.w; im = self.eye.full; H = max(int(self.ytab - .05 * w), 10); out = []
        for x, y, a, h in sorted(map(tuple, np.concatenate([Cells.boxes(im[:H]) if H > 40 else np.zeros((0, 4)), self.outlines(im[:H])]))):
            if .88 * w < a < 1.12 * w and 1.2 * w < h < 1.65 * w and all(abs(x - o[0]) > .5 * w for o in out): out.append((float(x), float(y)))
        return out
    @staticmethod
    def outlines(im):
        g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (3, 3), 0); out = []
        for lo, hi in ((10, 25), (25, 60)):
            cs, _ = cv2.findContours(cv2.dilate(cv2.Canny(g, lo, hi), np.ones((3, 3), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE); out += [(x + a / 2, y + h / 2, a, h) for x, y, a, h in map(cv2.boundingRect, cs) if a > 20 and h > 24]
        return np.array(out, float).reshape(-1, 4)
    def read(self):
        """(position for the head, the card that lies open beside the deck), or None if the table is not clear."""
        seen = self.eyes.look(self.eye.full)
        if not seen: return None
        w = self.eyes.w
        if self.grid is None and not self.lay(seen): return None
        if not self.deck: return self.read_open(seen)
        cols = [None] * len(self.grid); self.ys = [[] for _ in self.grid]; home = [0] * 4; cells = [None] * self.cells; beside = None; tops = []; every = []; sure = {}
        for x, y0, y1, cards in sorted(seen):
            cs = [patience.card(RANKS.index(r) + 1, s) for _, r, s, _ in cards]
            if cards[0][0] < self.ytab - .3 * w: tops.append((x, (y0 + y1) / 2, cs[-1])); continue
            i = min(range(len(self.grid)), key=lambda i: abs(self.grid[i] - x))
            if abs(self.grid[i] - x) > .3 * w or cols[i]: return None
            if self.deck and self.R.build == "turn": cards = self.run(cards, y0); cs = [patience.card(RANKS.index(r) + 1, s) for _, r, s, _ in cards]
            k = (cards[0][0] - self.ytab) / self.down; cols[i] = (0 if k < .4 else max(1, round(k)), tuple(cs)); self.ys[i] = [c[0] - self.off for c in cards]; sure[i] = [c[3] for c in cards]
        mid = (self.grid[0] + self.grid[-1]) / 2 + (0 if not self.deck else -.1 * w); self.tops = tops; free = []
        for x, y, c in tops:
            if (x > mid) != self.left: home[c & 3] = max(home[c & 3], c >> 2); self.home_at[c & 3] = (x + w / 2, y)
            elif self.deck: beside = c
            else: free.append((x, y, c))
        cols = self.mend([c or (0, ()) for c in cols], sure, {c for _, _, c in tops}); every += [c for h, o in cols for c in o]
        if self.cells:
            at = self.cell_spots()
            for x, y, c in free: i = min(range(len(at)), key=lambda i: abs(at[i][0] - x - w / 2)); cells[i] = c
            every += [c for c in cells if c is not None]
        double = len(every) - len(set(every)) + sum(c >> 2 <= home[c & 3] for c in every)
        if double > 2 * self.deck: return None
        if not self.deck and len(every) + sum(home) != 52: return None
        self.last = cols; return (tuple(cols), tuple(cells), tuple(home)), beside
    def run(self, cards, top):
        """With a deck, the open cards of a column always follow each other. Their places tell which are missing, and most of them together what the others are."""
        ys = [c[0] for c in cards]; n = len(ys)
        if n < 2: return cards
        gaps = np.diff(ys); step = float(np.median(gaps)); step = step if step > .1 * self.eyes.w else float(max(gaps)); at = [round((y - ys[0]) / step) for y in ys]; above = max(0, int((ys[0] - top - self.off) / step + .35)); first, warm = {}, 0.0
        for (y, r, s, sure), i in zip(cards, at): v = RANKS.index(r) + 1 + i; first[v] = first.get(v, 0) + sure; warm += sure * (1 if (s in "hd") == (i % 2 == 0) else -1)
        r0 = max(first, key=first.get); have = dict(zip(at, cards)); out = []
        if first[r0] < .5 * sum(first.values()): return cards
        for i in range(-above, at[-1] + 1):
            r = r0 - i
            if not 1 <= r <= 13: continue
            red = (warm > 0) == (i % 2 == 0); c = have.get(i); s = c[2] if c and (c[2] in "hd") == red else "h" if red else "s"
            out.append((ys[0] + i * step if c is None else c[0], RANKS[r - 1], s, c[3] if c and c[1] == RANKS[r - 1] and c[2] == s else .01))
        return out
    def mend(self, cols, sure, away):
        """What we read earlier, when more of the card was in sight, counts. Then no card can be there twice: the less certain one is its twin."""
        old = self.last if len(self.last) == len(cols) else [(0, ())] * len(cols); out = []
        for (h, o), (h0, p) in zip(cols, old):
            n = min(len(o), len(p))
            if n and all(a >> 2 == b >> 2 and patience.red(a) == patience.red(b) for a, b in zip(o[:n], p)): o = p[:n] + o[n:]
            out.append([h, list(o)])
        at = {}
        for i, (h, o) in enumerate(out):
            for k, c in enumerate(o): at.setdefault(c, []).append((sure.get(i, [1] * 99)[k], i, k))
        for c, l in list(at.items()):
            extra = sorted(l)[:len(l) - (c not in away)]
            for _, i, k in extra:
                if c ^ 1 not in at and c ^ 1 not in away: out[i][1][k] = c ^ 1; at[c ^ 1] = [(0, i, k)]
        if not self.deck:                                                        # all 52 are in sight: what is read twice must be one of those that are missing
            flat = [(sure.get(i, [1] * 99)[k], i, k, c) for i, (h, o) in enumerate(out) for k, c in enumerate(o)]; low = {}
            for c in away: low[c & 3] = max(low.get(c & 3, 0), c >> 2)
            seen = {c for _, _, _, c in flat} | away; twice = [q for q in sorted(flat) if sum(z[3] == q[3] for z in flat) + (q[3] in away) > 1]; gone = [r * 4 + s for r in range(1, 14) for s in range(4) if r * 4 + s not in seen]
            for q in twice:
                if sum(z == q[3] for h, o in out for z in o) + (q[3] in away) < 2 or not gone: continue
                g = min(gone, key=lambda g: (g >> 2 != q[3] >> 2) + 2 * (patience.red(g) != patience.red(q[3])))
                if g >> 2 == q[3] >> 2 or len(gone) <= 2 and patience.red(g) == patience.red(q[3]): out[q[1]][1][q[2]] = g; gone.remove(g)
        return [(h, tuple(o)) for h, o in out]
    def read_open(self, seen):
        """All cards are in sight. Find the places first, then the best way to give each place another card."""
        w = self.eyes.w; high = float(np.median([y1 - c[-1][0] for x, y0, y1, c in seen])); places = [[] for _ in self.grid]; self.ys = [[] for _ in self.grid]; home = [0] * 4; self.tops = []; cells = {}; mid = (self.grid[0] + self.grid[-1]) / 2; free = []
        for x, y0, y1, cards in sorted(seen):
            look = [(c[0], self.eyes.detail.get((int(x), round(c[0])))) for c in cards]
            if cards[0][0] < self.ytab - .3 * w:
                c = patience.card(RANKS.index(cards[-1][1]) + 1, cards[-1][2]); self.tops.append((x, (y0 + y1) / 2, c))
                if (x > mid) != self.left:                                      # a pile keeps its suit, and no two have the same
                    k = c & 3; was = next((q for q, v in self.home_at.items() if abs(v[0] - x - w / 2) < .3 * w), None); k = was if was is not None else k if not home[k] and k not in self.home_at else k ^ 1; home[k] = c >> 2; self.home_at[k] = (x + w / 2, (y0 + y1) / 2)
                else: free.append((x, look[-1][1]))
                continue
            i = min(range(len(self.grid)), key=lambda i: abs(self.grid[i] - x))
            if abs(self.grid[i] - x) > .3 * w or places[i]: return None
            ys = [y for y, _ in look]; step = float(np.median(np.diff(ys))) if len(ys) > 1 else .35 * w; first = self.ytab if ys[0] - self.ytab > .6 * step else ys[0]; last = max(ys[-1], y1 - high if y1 < self.eye.H - 4 else 0) if y1 - high - ys[-1] > .6 * step else ys[-1]; n = round((last - first) / step) + 1 if step > .1 * w else len(ys); at = {round((y - first) / step): d for y, d in look}
            places[i] = [at.get(k) for k in range(n)]; self.ys[i] = [first + k * (last - first) / max(1, n - 1) - self.off for k in range(n)]
        for x, y0, y1 in self.eyes.blank:
            if y0 < self.ytab - .3 * w:
                if (x > mid) == self.left: free.append((x, None))
            else:
                i = min(range(len(self.grid)), key=lambda i: abs(self.grid[i] - x))
                if abs(self.grid[i] - x) < .3 * w and not places[i]: places[i] = [None]; self.ys[i] = [y0]
        spots = self.cell_spots()
        for x, d in free: cells[min(range(len(spots)), key=lambda i: abs(spots[i][0] - x - w / 2))] = d
        left = [r * 4 + s for r in range(1, 14) for s in range(4) if r > home[s]]; where = [(i, k, d) for i, p in enumerate(places) for k, d in enumerate(p)] + [(-1, i, d) for i, d in cells.items()]
        if len(left) != len(where): self.why = f"{len(where)} places for {len(left)} cards"; return None
        hope = getattr(self, "hope", None) if self.path or self.sent else None; S = np.zeros((len(where), len(left)))
        if hope and hope[2] == tuple(home) and [len(o) for _, o in hope[0]] == [len(p) for p in places] and [c is not None for c in hope[1]] == [i in cells for i in range(self.cells)]: return hope, None      # as planned: no need to read the cards again
        for a, (i, k, d) in enumerate(where):
            old = (self.last[i][1][k] if i >= 0 and self.last and i < len(self.last) and k < len(self.last[i][1]) else None)
            for b, c in enumerate(left):
                if d: S[a, b] = d[0].get(RANKS[(c >> 2) - 1], 0) + d[1].get(patience.SUITS[c & 3], -.4)
                S[a, b] += .5 * (c == old)
        got = assign(S); cols = [[None] * len(p) for p in places]; cell = [None] * self.cells
        for (i, k, d), b in zip(where, got):
            if i < 0: cell[k] = left[b]
            else: cols[i][k] = left[b]
        self.last = [(0, tuple(c)) for c in cols]; return (tuple(self.last), tuple(cell), tuple(home)), None
    def side(self, right):
        mid = (self.grid[0] + self.grid[-1] + self.eyes.w) / 2; return sorted(s for s in self.slots if (s[0] > mid) == right)
    @property
    def ytop(self): return float(np.median([s[1] for s in self.slots])) if self.slots else self.tops[0][1] if getattr(self, "tops", None) else self.ytab - self.off - .95 * self.eyes.w
    def cell_spots(self):
        s = self.side(self.left); w = self.eyes.w
        return s[:self.cells] if len(s) >= self.cells else [((self.grid[i] if not self.left else self.grid[-self.cells + i]) + w / 2, self.ytop) for i in range(self.cells)]
    def home_spots(self):
        s = self.side(not self.left); w = self.eyes.w; return s[-4:] if len(s) >= 4 else [((self.grid[-4 + i] if not self.left else self.grid[i]) + w / 2, self.ytop) for i in range(4)]
    def deck_spot(self): s = self.side(self.left); return s[0] if s and s[0][0] < self.grid[0] + self.eyes.w else (self.grid[0] + self.eyes.w / 2, self.ytop)

    # -- the hand
    def at(self, place, n=1, to=False):
        """Where to take hold of a card, or where to put one down."""
        (kind, i), w = place, self.eyes.w
        if kind == "col":
            y = self.ys[i]
            if to: return self.grid[i] + w / 2, (y[-1] + .6 * w if y else self.ytab - self.off + .6 * w)
            return self.grid[i] + .5 * w, y[-n] + (.6 * w if n == 1 else max(.08 * w, .4 * (y[1 - n] - y[-n])))
        if kind == "cell": return self.cell_spots()[i]
        if kind == "home":
            if i in self.home_at: return self.home_at[i]
            spots = self.home_spots(); used = {round(v[0] / w) for v in self.home_at.values()}; free = [s for s in spots if round(s[0] / w) not in used and (i, round(s[0] / w)) not in self.no] or spots; self.last_home = (i, round(free[0][0] / w)); return free[0]
        return next(((x + w / 2, y) for x, y, c in self.tops if (x < (self.grid[0] + self.grid[-1]) / 2) != self.left), self.deck_spot())
    def carry(self, m):
        a, b = self.at(m[0], m[1]), self.at(m[2], to=True); p = self.prog()
        if self.drag: p.drag(a, b, 100, rest=50)
        else: p.click(*a).hold((), 100).click(*b)
        return p.hold((), 50, (3, 3))
    def play(self):
        t = self.eye.t
        got = self.read() if self.calm or self.sent else None
        if not self.calm:                                                       # what we hoped for is there: no need to wait
            if not self.sent or got is None or self.over: return None
            was, m, card, had = self.sent
            if not (got[1] is not None and got[1] != had if m == "deck" else got[0] == patience.play(was, m)): return None
        if got is None:
            self.odd += 1; self.why = "the cards are not clear"
            if self.odd > (7 if self.grid is None or self.over else 30): self.odd = 3; self.grid = None; self.none += 1; return self.onward("the cards are not clear") if self.none > 1 else None
            return self.onward("a new deal") if self.over and self.odd > 1 else None      # a question lies over the cards
        self.odd = self.none = 0; s, beside = got
        if self.over:
            if s == self.end or sum(s[2]) > 8: return self.onward("a new deal")
            self.led(); self.over = False; self.fresh(); return None
        if sum(s[2]) == 52: self.finish(s); return None
        if self.deck and beside is not None and beside >> 2 <= s[2][beside & 3]: beside = None
        if self.sent:
            was, m, card, had = self.sent; self.sent = None
            if (s, beside) == (was, had) and m != "deck":
                self.bad += 1; self.path = []; self.plan = None; self.no |= {self.last_home} if m[2][0] == "home" and m[2][1] not in self.home_at else set()
                if self.bad > (1 if m[2][0] != "home" or m[2][1] in self.home_at else 4): self.banned.add((m, was)); self.bad = 0
                self.dull += 1
                if self.dull > 12: self.finish(s); return None
            elif m != "deck": self.bad = self.dull = 0; self.turns = 0
            if m != "deck" and m[0][0] == "deck" and beside != had:
                for l in (self.waste, self.stock):
                    if card in l: l.remove(card)
        return self.with_deck(s, beside) if self.deck else self.open(s)
    def finish(self, s): self.over = True; self.end = s; self.grid_ = self.grid; self.tried = []
    @staticmethod
    def what(s, m): return s[0][m[0][1]][1][-m[1]] if m[0][0] == "col" else s[1][m[0][1]] if m[0][0] == "cell" else m[0][1]
    def send(self, s, m, beside, why):
        card = self.what(s, m); self.did[card, m[2]] = self.did.get((card, m[2]), 0) + 1; word = lambda c: RANKS[(c >> 2) - 1] + patience.SUITS[c & 3]; self.why = f"{word(card)} to {m[2][0]} {m[2][1] + 1}, {why}"; self.sent = (s, m, card, beside); return self.go(self.carry(m))
    def open(self, s):
        """Everything lies open: find the whole way, then walk it."""
        if self.path and self.hope != s: self.path = []; self.plan = None
        if not self.path:
            if self.plan is None or self.plan.first != s: self.plan = patience.Open(s, self.R); self.plan.first = s; self.turns = 0
            self.turns += 1
            if not self.plan.work(220) and self.turns < 80: self.why = f"planning, {self.plan.done} positions"; return None
            self.path = self.plan.path or []; self.plan = None
            if not self.path: self.finish(s); return None
        m = self.path.pop(0); self.hope = patience.play(s, m); return self.send(s, m, None, f"{len(self.path)} more")
    def with_deck(self, s, beside):
        """Some cards are hidden: the best moves with what we know, or the next card of the deck."""
        if beside is not None:                                                  # keep track of the order in the deck
            if beside in self.stock: i = self.stock.index(beside); self.waste += self.stock[:i + 1]; self.stock = self.stock[i + 1:]
            elif beside in self.waste: i = self.waste.index(beside); self.stock = self.waste[i + 1:] + self.stock; self.waste = self.waste[:i + 1]
            else: self.waste.append(beside)
        elif self.waste: self.stock = self.waste + self.stock; self.waste = []; self.whole = True
        gone = {c for h, o in s[0] for c in o} | {c for c in self.waste + self.stock if c >> 2 <= s[2][c & 3]}; self.waste = [c for c in self.waste if c not in gone]; self.stock = [c for c in self.stock if c not in gone]; known = self.waste + self.stock
        if self.plan is None or self.plan.first != (s, tuple(known)): self.plan = patience.Hidden(s, self.R, known); self.plan.first = (s, tuple(known)); self.turn = 0; self.plan.seen |= {(k, len(known)) for k in self.been}; self.plan.seen |= {(patience.key(patience.play(s, m)), len(known) - (m[0][0] == "deck")) for m, w in self.banned if w == s} | {(patience.key(patience.play(s, m)), len(known) - (m[0][0] == "deck")) for m in patience.moves(s, self.R, known) if self.did.get((self.what(s, m), m[2]), 0) > 1}
        self.been.add(patience.key(s)); self.turn += 1                          # never back to where we were
        if not self.plan.work(200) and self.turn < 4: self.why = "thinking"; return None
        path = self.plan.path; way = self.plan.best[0] - self.plan.base; x, y = self.deck_spot()
        if path:
            m = path[0]
            if m[0][0] != "deck" or m[0][1] == beside: return self.send(s, m, beside, f"{way:.0f} better")
            c = m[0][1]; n = self.stock.index(c) + 1 if c in self.stock else len(self.stock) + 2 + self.waste.index(c) if self.whole else 1; self.why = f"{n} cards on in the deck"
        elif self.whole and known or self.whole: self.finish(s); return None
        else: n = 1; self.why = f"a new card from the deck, {len(known)} known"
        self.turns += 1
        if self.turns > 60: self.finish(s); return None
        p = self.prog()
        for _ in range(min(n, 8)): p.click(x, y)
        p.hold((), 50, (3, 3)); self.sent = (s, "deck", None, beside); return self.go(p)
