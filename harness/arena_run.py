"""Open fields seen from above, where we go anywhere: collect or eat what is good, stay clear of what is bigger or comes for us.
Nothing about a game is assumed. Which thing is ours is learned from what answers the controls (also when the view follows us and we stay in the
middle), how we move is fitted while playing, and what may be touched is learned from what happens when we touch it."""
import re
import cv2, numpy as np
from skills import Skill
WAYS = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)], float)
ROUND = np.array([(np.cos(a), np.sin(a)) for a in np.arange(16) * np.pi / 8])
SEE, DT = .2, .1                                          # a decision, and a step when looking ahead

class Kind:
    """Things that look alike, and what came of touching them."""
    def __init__(s, color, size): s.color, s.size, s.good, s.bad, s.dud, s.moved, s.n, s.last, s.hint, s.far = color, size, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0

class Thing:
    def __init__(s, b, n): s.kind, s.pts, s.n, s.v, s.age, s.born, s.toward, s.miss, s.touch, s.boxes, s.u = None, [b.p], n, np.zeros(2), 0, n, 0.0, 0, 0, [], np.zeros(2); s.long = np.zeros(2); s.hunt = 0.0; s.rim = b.edge; s.first = b.p; s.take(b)
    def take(s, b):
        s.b, s.p = b, b.p; s.color = b.color if not hasattr(s, "color") else .7 * s.color + .3 * b.color
        if not b.edge or not s.boxes: s.boxes = s.boxes[-9:] + [(b.size, b.r, b.big)]
        s.size, s.r = np.percentile(s.boxes, 60, 0)[:2]; s.big = np.percentile([q[2] for q in s.boxes], 65)

class Blob: pass

class Roam(Skill):
    name = "roam"
    def __init__(self, a):
        super().__init__(a); self.eye.WIDE = 640; b = self.b; low = b.text.lower(); self.n = 0; self.cam = np.zeros(2); self.sent = [np.zeros(2)] * 4; self.things, self.kinds = [], []; self.bg = None; self.rect = None; self.stir = None; self.rects = []
        self.by_mouse = bool(re.search(r"\b(?:mouse|cursor|pointer)\b(?! button)(?! aims)[^.;,]*\b(?:steer|mov|guid|control|lead|direct)|\b(?:follow|toward|steer|mov|guid|control|turn)\w*[^.;]*\b(?:mouse|cursor|pointer)\b(?! button)", low)) and not re.search(r"wasd|arrow keys?[^.;]* mov|mouse aims|aims? with", low) or not b.dirs
        self.snaky = bool(re.search(r"\b(?:snake|worm|always mov\w+|keeps? moving|turns? toward)", low)); self.last_boxes = []; self.why_queue = False; self.sizes = bool(re.search(r"\b(?:small|big|larg)(?:er)?\b[^.;]*\b(?:eat|avoid|grow|touch|than|swallow|absorb)|\b(?:eat|swallow|absorb|consume)\w*\b[^.;]*\b(?:small|big|larg)", low)); self.limit = .93
        self.shoots = bool(re.search(r"\b(?:mouse aims|aim|shoot|fire)\w*\b", b.controls.lower())); self.ways = ROUND if self.by_mouse else np.array([w for w in WAYS if (w[0] == 0 or {"left", "right"} <= set(b.dirs)) and (w[1] == 0 or {"up", "down"} <= set(b.dirs))])
        from follow import BAD, GOOD, colour_words
        self.words = colour_words(b.text); self.wary = bool(re.search(BAD, low)) and not re.search(GOOD, low); self.under = []; self.risky = bool(re.search(BAD, low) or re.search(r"\benem|\bmonster|\bzombie|\bhorde", low)); self.took = None; self.catch = bool(re.search(r"\bcatch\w*\b|\b(?:collect|grab|eat|pick|gather)\w*\b[^.;]*\b(?:falling|flying|moving|dropping|swimming)\b|\b(?:falling|flying|dropping)\b[^.;]*\b(?:collect|grab|eat|pick|gather)", low)); self.pool = {False: [0.0, 0.0], True: [0.0, 0.0]}      # a brief that names only dangers: touch nothing unknown
        self.pos = self.look = self.size = None; self.lost = 0; self.mid = 0.0; self.moves = [[np.diag([.02, 1e-4, 1e-4]), np.zeros(3), 0.0] for _ in range(2)]; self.gone = np.zeros(2); self.speeds = []; self.turns = []; self.rim = 0.0
        self.trail, self.camtrail = [], []; self.scrolls = 0.0; self.idle = 0; self.queue, self.pressed, self.good, self.wait = [], None, None, 0; self.blocks = []; self.near = []; self.spread = {}; self.page = []; self.push = np.zeros(2); self.found = 0; self.fixed = self.swung = 0; self.bump = [0] * 4; self.bound = [(0.0, -1)] * 4; self.shape = None; self.n0 = 0; self.doubt = 0.0; self.known = None; self.seen_cards = None; self.refused = []; self.sides = 1.0 if re.search(r"\b(?:edges?|walls?|borders?|sides?)\b[^.;]*\b(?:ends?|kill|die|los\w+|crash|hurts?|deadly)|\b(?:hit|touch|leav|crash)\w*[^.;]*\b(?:edges?|walls?|borders?)\b", low) else .1; self.fast = 0.0; self.hunt = .2 if re.search(r"\b(?:chas|stalk|hunt|pursu)\w*|\bafter you\b|\b(?:come|comes|coming) (?:at|for) you\b", low) else .12 if self.sizes else 0.0; self.count = 0; self.enter = 0.0; self.path_back = []; self.old_mask = None; self.boxes = []; self.alive = 0.0

    # ---- seeing ------------------------------------------------------------------------------------------------------------
    def learn_ground(self, inside=False):
        """The ground is made of the colours that are found all over the field, however patterned it is."""
        x0, y0, x1, y1 = (int(v) for v in self.rect) if inside else (0, 0, self.W, self.H); img = self.eye.img[y0:y1:2, x0:x1:2]; h, w = img.shape[:2]; q = img >> 4; code = q[..., 0].astype(np.int32) * 256 + q[..., 1].astype(np.int32) * 16 + q[..., 2]; cell = (np.arange(h) * 8 // h)[:, None] * 12 + np.arange(w) * 12 // w
        n = np.bincount((cell * 4096 + code).ravel(), minlength=96 * 4096).reshape(96, 4096); wide, share = (n > .03 * h * w / 96).mean(0), n.sum(0) / code.size; old = self.spread.get(inside)
        if old is not None: wide, share = .7 * old[0] + .3 * wide, .7 * old[1] + .3 * share
        self.spread[inside] = (wide, share); left = share.copy(); cols = []; grid = np.stack([np.arange(4096) >> 8, np.arange(4096) >> 4 & 15, np.arange(4096) & 15], 1) * 16 + 8
        for i in range(6):
            j = int((left * (wide > (.0 if not i else .45 if inside else .25))).argmax())
            if left[j] < (.0 if not i else .03): break
            m = code == j; c = np.median(img[m], 0) if m.sum() > 5 else grid[j].astype(float); own = i and inside and self.look is not None and self.lost == 0 and np.abs(c - self.look).max() < 30; own or cols.append(c); left[np.abs(grid - c).max(1) < 22] = 0
        return cols
    def view(self):
        """The part of the picture that is the field: where one of the commonest colours lies in a full rectangle, and where things move."""
        img = self.eye.img; tries = [(0, 0, img.shape[1], img.shape[0])]
        for c in self.page[:4]:
            m = cv2.inRange(img, tuple(np.maximum(c - 9, 0)), tuple(np.minimum(c + 9, 255))) > 0; r, q = m.mean(1), m.mean(0)
            if m.mean() < .04: continue
            R, C = np.flatnonzero(r > .3 * np.percentile(r, 90)), np.flatnonzero(q > .3 * np.percentile(q, 90))
            if len(R) > 40 and len(C) > 40 and m[R[0]:R[-1] + 1, C[0]:C[-1] + 1].mean() > .3: tries.append((int(C[0]), int(R[0]), int(C[-1]) + 1, int(R[-1]) + 1))
        z = self.stir; total = float(z.sum()) + 1e-6; ok = [q for q in tries if z[q[1]:q[3], q[0]:q[2]].sum() > .93 * total] if total > 3 else tries[:2][::-1]
        best = min(ok or tries, key=lambda q: (q[2] - q[0]) * (q[3] - q[1])); self.rects = self.rects[-2:] + [best]; self.rect = np.median(self.rects, 0)
    def blobs(self):
        img = self.eye.img; H, W = img.shape[:2]; m = np.zeros((H, W), np.uint8)
        for c in self.bg: m |= cv2.inRange(img, tuple(np.maximum(c - 25, 0)), tuple(np.minimum(c + 25, 255)))
        m = cv2.morphologyEx(cv2.bitwise_not(m), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)); x0, y0, x1, y1 = (int(v) for v in self.rect); m[:y0 + 1] = 0; m[y1 - 1:] = 0; m[:, :x0 + 1] = 0; m[:, x1 - 1:] = 0
        self.old_mask = getattr(self, 'mask', None); self.mask = m; n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8); out = []; self.lab = lab; area = (x1 - x0) * (y1 - y0)
        for i in np.argsort(-st[1:, 4])[:70] + 1:
            x, y, w, h, a = (int(v) for v in st[i])
            if a < 5: break
            if a > .3 * area: continue
            part = lab[y:y + h, x:x + w] == i; px = img[y:y + h, x:x + w][part]
            if a > 60 and not self.sizes:                                                      # a fading trail is not part of the thing: keep the bright end of it
                far = np.min([np.abs(px.astype(np.int16) - g.astype(np.int16)).max(1) for g in self.bg], 0); top = np.percentile(far, 85); core = far > .72 * top
                if .25 < core.mean() < .8 and top > 60:
                    z = np.zeros((h, w), np.uint8); z[part] = core; n2, l2, s2, c2 = cv2.connectedComponentsWithStats(cv2.morphologyEx(z, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))); k2 = 1 + int(s2[1:, 4].argmax()) if n2 > 1 else 0
                    if k2 and s2[k2][4] > .7 * core.sum() and s2[k2][4] > .7 * s2[k2][2] * s2[k2][3]: part = l2 == k2; ce[i] = c2[k2] + (x, y); x, y, w, h, a = x + int(s2[k2][0]), y + int(s2[k2][1]), int(s2[k2][2]), int(s2[k2][3]), int(s2[k2][4]); part = part[y - int(st[i][1]):y - int(st[i][1]) + h, x - int(st[i][0]):x - int(st[i][0]) + w]; px = img[y:y + h, x:x + w][part]
            b = Blob(); b.i, b.x, b.y, b.w, b.h, b.area = i, float(ce[i][0]), float(ce[i][1]), w, h, a; b.color = np.median(px[:: max(1, len(px) // 150)], 0).astype(float); b.edge = x <= x0 + 2 or y <= y0 + 2 or x + w >= x1 - 2 or y + h >= y1 - 2
            b.size = max(1.1 * np.sqrt(a), .85 * max(w, h)) if max(w, h) < 2.6 * min(w, h) else min(w, h) * 1.3; b.big = b.size; b.fill = 1.0
            if self.sizes: self.measure(b, x, y, w, h, m)
            b.r = .5 * np.sqrt(w * h) if max(w, h) < 2 * min(w, h) else .5 * min(w, h); b.box = (x, y, w, h); b.p = np.array((b.x, b.y)) + self.cam; b.parts = None
            unit = max(8.0, .9 * (self.size or 12))
            if max(w, h) > 2.2 * unit:                                      # large or long: what counts is where it really is, not its middle
                k = int(max(unit, .27 * min(w, h), .1 * max(w, h))); ny, nx = h // k + 1, w // k + 1; cells = [(part[j * k:(j + 1) * k, i2 * k:(i2 + 1) * k], i2, j) for j in range(ny) for i2 in range(nx)]
                b.parts = np.array([(x + (i2 + .5) * k, y + (j + .5) * k) for c, i2, j in cells if c.size and c.sum() > .2 * k * k][:40] or [(b.x, b.y)]) + self.cam; b.r = .6 * k
            out.append(b)
        slid = getattr(self, "slid", np.zeros(2)); moved = np.hypot(*slid) > 4; old = np.array([q[:4] for q in self.last_boxes]) if self.last_boxes else np.zeros((0, 4)); new, keep = [], []      # what stays put on the glass while the world slides by
        for b in out:
            q = (b.x, b.y, b.w, b.h); c = 0
            if len(old): z = np.abs(old - q).max(1); i = int(z.argmin()); c = self.last_boxes[i][4] + moved if z[i] < 2 else 0
            new.append((*q, c)); keep += [b] if c < 2 or self.pos is not None and np.hypot(*(b.p - self.pos - slid)) < 1.2 * (self.size or 10) + max(b.w, b.h) / 2 or self.pos is None and abs(b.x - (x0 + x1) / 2) + abs(b.y - (y0 + y1) / 2) < .2 * self.W else []
        self.last_boxes = new; return keep
    def measure(self, b, x, y, w, h, m):
        """How big a thing is when size decides who eats whom: the width of its body without tails and fins, finer than one pixel."""
        k = self.eye.k
        if max(w, h) < 45:
            f = self.eye.full; g = int(round(3 * k)); X0, Y0, X1, Y1 = max(0, int(x * k) - g), max(0, int(y * k) - g), int((x + w) * k) + g, int((y + h) * k) + g; c = f[Y0:Y1, X0:X1].astype(np.int16); far = np.min([np.abs(c - q.astype(np.int16)).max(2) for q in self.bg], 0).astype(np.float32)
            far = cv2.resize(far, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR); top = np.percentile(far[far > .3 * far.max()], 70) if far.max() > 0 else 1; d = 2 * float(cv2.distanceTransform((far > .5 * top).astype(np.uint8), cv2.DIST_L2, 5).max()) / (2 * k)
        else: d = 2 * float(cv2.distanceTransform(m[y:y + h, x:x + w], cv2.DIST_L2, 5).max())
        b.size = max(d, 1.0); b.fill = min(1.5, .785 * b.size ** 2 / b.area); like = getattr(self, "fill", None); b.big = max(b.size, .95 * max(w, h)) if like is not None and abs(b.fill - like) > .18 else b.size
    def scroll(self):
        """How far the picture slid since the last one, by comparing the outlines at every likely shift."""
        e = self.eye; f = cv2.resize(e.gray, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32); f = f - cv2.blur(f, (9, 9)); F = np.fft.rfft2(f); old, self.fft = getattr(self, "fft", None), F
        if e.prev is None or old is None or old.shape != F.shape or e.change < .008 or self.fixed > 10 + 3 * self.swung and self.mid < .5: return np.zeros(2)
        X = F * np.conj(old); q = np.fft.irfft2(X / (np.abs(X) + 1e-3 * np.abs(X).max()), s=f.shape); R = 44; q = np.concatenate([q[-R:], q[:R + 1]]); q = np.concatenate([q[:, -R:], q[:, :R + 1]], 1); q[R - 1:R + 2, R - 1:R + 2] = -1; tries = []
        for _ in range(6): j, i = np.unravel_index(q.argmax(), q.shape); tries.append(((i - R) * 2, (j - R) * 2)); q[max(0, j - 2):j + 3, max(0, i - 2):i + 3] = -1
        i, keep, pull = getattr(self, "model", (1, 0.0, 0.0)); g = self.drive(self.gone, self.sent[-2]) if pull > 2 else np.zeros(2)
        if np.hypot(*g) > 2: tries.append((-int(round(g[0])), -int(round(g[1]))))
        was = getattr(self, "slid", np.zeros(2)); was.any() and tries.append((-int(round(was[0])), -int(round(was[1]))))
        x0, y0, x1, y1 = (int(v) for v in self.rect); P, C = e.prev, e.gray; mg = 4; grad = cv2.morphologyEx(P, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)); tex = cv2.dilate((grad > 12).astype(np.uint8), np.ones((3, 3), np.uint8)); nx, ny = 15, 10
        moved = cv2.dilate((cv2.absdiff(P, C) > 9).astype(np.uint8), np.ones((3, 3), np.uint8)) & tex      # only what changed needs explaining: letters on the glass stay out of it
        def off(dx, dy, tex=tex):
            """How badly each part of the picture fits if it slid this far."""
            t = np.zeros_like(tex); a0, a1, b0, b1 = max(x0 + mg, x0 - dx, -dx), min(x1 - mg, x1 - dx, self.W - dx), max(y0 + mg, y0 - dy, -dy), min(y1 - mg, y1 - dy, self.H - dy)
            if a1 - a0 < 60 or b1 - b0 < 40: return np.zeros((ny, nx)), np.zeros((ny, nx))
            t[b0:b1, a0:a1] = tex[b0:b1, a0:a1]; d = np.zeros_like(P); d[b0:b1, a0:a1] = cv2.min(cv2.absdiff(P[b0:b1, a0:a1], C[b0 + dy:b1 + dy, a0 + dx:a1 + dx]), 40); d = cv2.multiply(d, t)
            return tuple(np.diff(np.diff(cv2.integral(z)[gy][:, gx], axis=0), axis=1) / cell for z in (d, t))
        gx, gy = np.linspace(x0 + mg, x1 - mg, nx + 1).astype(int), np.linspace(y0 + mg, y1 - mg, ny + 1).astype(int); cell = np.outer(np.diff(gy), np.diff(gx)) + 1e-6
        if x1 - x0 < 100 or y1 - y0 < 80: return np.zeros(2)
        # A grid on the ground fits at many shifts, so first ask the strongest outlines, a little blurred, which shift is right
        bold = (grad > 45).astype(np.uint8); bold &= moved; Pb, Cb = cv2.blur(P, (3, 3)), cv2.blur(C, (3, 3)); seen = {}
        def rough(dx, dy):
            a0, a1, b0, b1 = max(x0 + mg, x0 - dx, -dx), min(x1 - mg, x1 - dx, self.W - dx), max(y0 + mg, y0 - dy, -dy), min(y1 - mg, y1 - dy, self.H - dy)
            if a1 - a0 < 60 or b1 - b0 < 40: return 99.0
            t = bold[b0:b1, a0:a1]; k = cv2.countNonZero(t); return 1 - cv2.countNonZero(cv2.min(cv2.threshold(cv2.absdiff(Pb[b0:b1, a0:a1], Cb[b0 + dy:b1 + dy, a0 + dx:a1 + dx]), 14, 1, cv2.THRESH_BINARY_INV)[1], t)) / k if k > 60 else 99.0      # how much of it finds its like
        def fit(dx, dy):
            if (dx, dy) not in seen: d, n = off(dx, dy, moved); seen[dx, dy] = float(d.sum() / (n.sum() + 1e-6)) if n.any() else 99.0
            return seen[dx, dy]
        s = min(dict.fromkeys((int(a), int(b)) for a, b in tries), key=lambda q: rough(*q))
        for _ in range(3):
            near = min(((s[0] + i, s[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)), key=lambda q: fit(*q))
            if near == s: break
            s = near
        z, zn = off(0, 0); glass = getattr(self, "glass", None); glass = np.zeros((ny, nx)) if glass is None else glass; d, n = off(*s); use = (zn > .03) & (n > .03); a, b = z / (zn + 1e-6), d / (n + 1e-6)
        went = use & (b < .6 * a) & (a > 3); stay = use & (a < .6 * b) & (b > 3); yes, no = int(went.sum()), int((stay & (glass < (1.5 if self.swung > 3 else 9))).sum()); ys, xs = np.nonzero(went)
        if self.pos is not None and self.mid < .5:                          # we moved, and that is no reason to think that the world did
            u, v = ((self.pos - self.cam - (x0, y0)) / (x1 - x0, y1 - y0) * (nx, ny)); far = np.maximum(np.abs(xs + .5 - u), np.abs(ys + .5 - v)) > 2; xs, ys = xs[far], ys[far]
        if len(xs) < 4 or yes < .8 * no or np.ptp(xs) < .4 * nx or np.ptp(ys) < .4 * ny: return np.zeros(2)
        self.glass = np.clip(glass + .5 * stay - 1.0 * went, 0, 4)
        def miss(dx, dy): d, n = off(dx, dy); return float(d[went].sum() / (n[went].sum() + 1e-6))
        m0 = miss(*s)
        def sub(a, b): d = a + b - 2 * m0; return float(np.clip(.5 * (a - b) / d, -.5, .5)) if d > 1e-6 else 0.0
        return np.array((s[0] + sub(miss(s[0] - 1, s[1]), miss(s[0] + 1, s[1])), s[1] + sub(miss(s[0], s[1] - 1), miss(s[0], s[1] + 1))))

    # ---- keeping track -----------------------------------------------------------------------------------------------------
    def sort(self, b):
        best, d = None, 1e9
        for k in self.kinds:
            q = np.abs(k.color - b.color).max() + 30 * abs(np.log(b.size / k.size))
            if q < d: best, d = k, q
        if d > 34:
            if len(self.kinds) >= 40: self.kinds.remove(min(self.kinds, key=lambda k: (k.good + k.bad + k.dud > 0, k.last)))
            best = Kind(b.color.copy(), b.size); best.hint = self.hinted(b.color); self.kinds.append(best)
        best.n += 1; best.last = self.n; return best
    def hinted(self, c):
        """+1 or -1 when the brief names this colour as good or bad."""
        if not self.words.get("good") and not self.words.get("bad"): return 0
        from follow import paint
        hsv = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2HSV); plain = {"white", "black", "grey", "gray", "silver", "brown"}
        if not plain & set(self.words["good"] + self.words["bad"]) and (hsv[0, 0, 1] < 90 or hsv[0, 0, 2] < 110): return 0      # a dark or pale thing is not what a colour word means
        return -1 if paint(hsv, self.words["bad"]).any() else 1 if paint(hsv, self.words["good"]).any() else 0
    def track(self, blobs):
        old, dt = self.things, self.eye.dt; new = []; used = set()
        if old and blobs:
            P = np.array([o.p + o.v * dt * (1 + o.miss) for o in old]); Q = np.array([b.p for b in blobs]); L = np.array([o.p for o in old]); d = np.minimum(np.hypot(*(P[:, None] - Q[None]).transpose(2, 0, 1)), 4 + np.hypot(*(L[:, None] - Q[None]).transpose(2, 0, 1)))
            c = np.abs(np.array([o.color for o in old])[:, None] - np.array([b.color for b in blobs])[None]).max(2); s = np.abs(np.log(np.array([o.size for o in old])[:, None] / np.array([b.size for b in blobs])[None])); age = np.array([o.age for o in old])[:, None]
            reach = np.where(age < 1, .1 * self.W, .05 * self.W + .9 * np.hypot(*np.array([o.v for o in old]).T)[:, None] * dt); cost = d + .25 * c + 14 * s; cost[(d > reach) | (c > 75)] = 1e9
            taken = set()
            for f in np.argsort(cost, axis=None)[:4 * len(old) + 40]:
                i, j = divmod(int(f), len(blobs))
                if cost[i, j] > 1e8: break
                if i in taken or j in used: continue
                taken.add(i); used.add(j); o = old[i]; o.take(blobs[j]); o.pts = o.pts[-9:] + [o.p]; o.age += 1; o.miss = 0; m = min(4, len(o.pts)); v = (o.pts[-1] - o.pts[-m]) / ((m - 1) * dt)
                last = (o.pts[-1] - o.pts[-2]) / dt; o.v = .5 * v + .5 * last if m > 2 else v; o.u = last; o.long = (o.pts[-1] - o.pts[0]) / ((len(o.pts) - 1) * dt) if len(o.pts) > 4 else o.v; new.append(o)
            lost = [o for i, o in enumerate(old) if i not in taken]
        else: lost = old
        for j, b in enumerate(blobs):
            if j not in used: self.count += 1; new.append(Thing(b, self.n)); new[-1].n = self.count
        self.vanished = [o for o in lost if o.miss == 0]
        for o in lost:
            o.miss += 1
            if o.miss < 3 and o.age > 1: o.p = o.p + o.v * dt; o.pts = o.pts[-9:] + [o.p]; new.append(o)
        self.things = new
        for o in new:
            if o.miss: continue
            if o.kind is None or o.age in (2, 6) or o.age % 20 == 0: o.kind = self.sort(o)
            o.kind.last = self.n; go = np.hypot(*o.v)
            if o.age == 8 and o.rim and go > .02 * self.W: self.enter = min(8, self.enter + 1)                        # they come in over the rim
            if o.age > 2:
                o.kind.moved += .05 * ((go > .025 * self.W) - o.kind.moved)
                if self.pos is not None and self.lost == 0 and go > .02 * self.W and len(self.trail) > 1:      # does it bend towards us? Compare: straight on, or turning to where we were
                    a = o.pts[-3]; d1, d2 = o.pts[-2] - a, o.p - o.pts[-2]; u = self.trail[-2] - o.pts[-2]; sp = max(np.hypot(*d1), 1.0); e1 = np.hypot(*(d2 - d1)); u = u / max(np.hypot(*u), 1e-6); e2 = min(np.hypot(*(d2 - d1 - .45 * (u * q - d1))) for q in (sp, max(sp, .9 * self.speed()))); z = (e1 - e2) / (e1 + e2 + 1.5)
                    if abs(e1 - e2) > 2: o.hunt += .3 * (z - o.hunt); self.hunt += .04 * (z - self.hunt)      # straight at us while we rest proves nothing
                if self.pos is not None and go > .02 * self.W: u = self.pos - o.p; o.toward += max(.25, 1 / (o.age - 1)) * (float(o.v @ u) / (go * np.hypot(*u) + 1e-6) - o.toward); self.fast += .02 * (o.toward > .4 and o.age > 4) * (min(1.2 * go, 2 * self.W) - self.fast) if go > .8 * self.fast else 0

    def fronts(self):
        """Long things that crawl: only the front end goes anywhere, the rest follows where the front has been."""
        long = [o for o in self.things if not o.miss and o.b.parts is not None and o.age > 0 and (max(o.b.w, o.b.h) > 2.6 * min(o.b.w, o.b.h) or o.b.area < .55 * o.b.w * o.b.h)]
        if not long or self.fresh is None: return
        fresh = self.fresh
        for o in long:
            x, y, w, h = o.b.box; ys, xs = np.nonzero(fresh[y:y + h, x:x + w] & (self.lab[y:y + h, x:x + w] == o.b.i))
            if len(xs) < 5: o.front = None; continue
            q = np.array((x + xs.mean(), y + ys.mean())) + self.cam
            if np.hypot(xs - xs.mean(), ys - ys.mean()).mean() > 1.6 * o.b.r + 3: o.front = None; continue      # it swells or sways: no clear front
            was = getattr(o, "front", None); v = (q - was[0]) / self.eye.dt if was is not None and np.hypot(*(q - was[0])) < .12 * self.W else None; o.front = (q, v)

    # ---- which one is ours ---------------------------------------------------------------------------------------------------
    def answers(self, pts):
        """How much better a path is explained when our pushes are taken into account: 0 not at all, 1 completely."""
        k = min(len(pts) - 1, len(self.sent) - 3, 14)
        if k < 5: return 0.0
        D = np.diff(np.array(pts[-k - 1:]), axis=0); A = np.array(self.sent)[-k - 1:-1] if k + 1 <= len(self.sent) else None; B = np.array(self.sent)[-k - 2:-2]
        Y = D[1:].ravel(); X0 = D[:-1].ravel(); X1, X2 = A[1:].ravel(), B[1:].ravel()
        if np.abs(D).max() < 1.5 or np.abs(D).sum() < 12 or len({tuple(np.round(a, 1)) for a in A[1:]}) < 2 or np.abs(self.ways).max(0).all() and not np.abs(A).max(0).all(): return 0.0      # a push along each axis, or swaying weeds would pass for us
        s0 = Y - X0 * np.clip((X0 @ Y) / (X0 @ X0 + 1e-6), 0, 1); M = np.stack([X0, X1, X2], 1); c = np.linalg.solve(M.T @ M + np.diag([1, .02, .02]), M.T @ Y); s1 = Y - M @ c; s0, s1 = min(s0 @ s0, ((Y - Y.mean()) ** 2).sum() + 1e-6), s1 @ s1
        return float(np.clip((s0 - s1) / (s0 + 1.5 * len(Y) * .15), 0, 1)) if c[1] + c[2] > .8 and c[1] > -.5 * abs(c[2]) else 0.0
    def seek(self, blobs):
        """Nobody known to be ours yet: the thing, or the view itself, that answers our pushes."""
        if self.known is not None and self.n - self.n0 < 40:               # but we know what we look like
            alike = [b for b in blobs if np.abs(b.color - self.known).max() < 22 and b.parts is None and not b.edge]
            if len(alike) == 1: self.own(alike[0], alike[0].p); return
        if self.scrolls > .15:
            s = self.answers(self.camtrail)
            if s > .6 or self.mid > .6:
                c = np.array(((self.rect[0] + self.rect[2]) / 2, (self.rect[1] + self.rect[3]) / 2)); near = [b for b in blobs if np.hypot(b.x - c[0], b.y - c[1]) < .12 * self.W and b.area > 12]; self.mid = max(self.mid, s)
                b = min(near, key=lambda b: np.hypot(b.x - c[0], b.y - c[1]) - .5 * b.r, default=None); self.own(b, c + self.cam if b is None or b.parts is not None else b.p); return
        for o in self.things: s = self.answers(o.pts) if not o.miss and o.age > 4 else 0; o.obey = .5 * getattr(o, "obey", 0) + s
        o = max(self.things, key=lambda o: getattr(o, "obey", 0), default=None)
        if o is not None and o.obey > .95: self.things.remove(o); self.trail = list(o.pts); self.own(o.b, o.p)
    def own(self, b, p):
        self.pos = np.array(p, float); self.lost = 0; self.found = self.n; self.gone = np.zeros(2)
        self.shape = (b.w, b.h) if b is not None and b.area > .7 * b.w * b.h and max(b.w, b.h) < 5 * min(b.w, b.h) else None
        if b is not None: self.look = b.color.copy(); self.boxes = [(b.size, b.r)]; self.size, self.rad = b.size, b.r
        elif self.size is None: self.size, self.rad = .035 * self.W, .018 * self.W; self.boxes = [(self.size, self.rad)]
        if self.pressed: self.good, self.pressed = self.pressed, None
        self.queue = []; self.idle = 0
    def follow_me(self, blobs):
        """Find ourselves again: near where we should be and looking as we did."""
        a = self.drive(self.gone, self.sent[-2]); guess = self.pos + a; mid = None
        if self.mid > .5 and self.scrolls > .05: mid = self.pos + self.slid; guess = mid if np.hypot(*self.slid) > .4 * np.hypot(*a) else guess
        for b in blobs:                                                     # we are one solid piece, if a wide one
            if b.parts is not None and self.shape and b.area > .7 * b.w * b.h and abs(b.w - self.shape[0]) < .25 * b.w + 3 and abs(b.h - self.shape[1]) < .25 * b.h + 3 and np.abs(b.color - self.look).max() < 40: b.parts = None; b.r = .5 * np.sqrt(b.w * b.h)
        best = None; known = np.array([(*o.p, o.size) for o in self.things if o.age > 4 and not o.miss and np.hypot(*o.v) < .01 * self.W] or [(-1e6, 0, 1)])      # what has lain there all along is not us
        for b in blobs:
            if b.parts is None and (np.hypot(*(known[:, :2] - b.p).T) + 20 * np.abs(np.log(known[:, 2] / b.size))).min() < 4 and (self.known is None or np.abs(b.color - self.known).max() > 20): continue
            c = np.abs(b.color - self.look).max() if self.look is not None else 0; p = b.p; z = abs(np.log(b.size / self.size)) if self.look is not None else 0
            if b.parts is not None: j = np.hypot(*(b.parts - guess).T).argmin(); p = b.parts[j]; z = min(z, .3)
            d = np.hypot(*(p - guess)); wide = self.lost > 2
            if c > (30 if wide else 60) or z > (.5 if wide and self.lost < 6 else .9 if not wide else 3) or d > (.09 * self.W + 1.2 * self.size if not wide else 9e9): continue
            q = d + .4 * c + 20 * z
            if best is None or q < best[0]: best = (q, b, p)
        if mid is not None and self.mid > .6 and (self.slid.any() or best is None and self.lost < 3):
            c = mid - self.cam; b = next((b for b in blobs if b.box[0] - 2 <= c[0] <= b.box[0] + b.box[2] + 2 and b.box[1] - 2 <= c[1] <= b.box[1] + b.box[3] + 2 and (b.parts is None or np.hypot(*(b.parts - mid).T).min() < 1.5 * self.size + 4)), None)
            if b is not None and self.look is None: self.look = b.color.copy()
            if b is not None:
                q = b.p if b.parts is None else self.tip(b, guess if np.hypot(*(guess - mid)) < .1 * self.W else mid)
                for x in (0, 1):                                            # the view stops at the edge of the world, and we do not
                    if abs(a[x]) > .3 * self.speed() and abs(self.slid[x]) < .3 * abs(a[x]): mid[x] = q[x]
            if b is not None and b.parts is None: blobs.remove(b)
            elif b is not None: self.mine_out(b, mid, blobs)
            if self.slid.any() or b is not None: self.step_me(mid, b if b is not None and b.parts is None else None); return
        if best is None: self.lost += 1; self.pos = np.clip(guess, self.rect[:2] + self.cam, self.rect[2:] + self.cam) if self.lost < 4 else self.pos; self.trail = []; return
        _, b, p = best
        if self.lost > 2: self.trail = []; self.gone = np.zeros(2); self.pos = np.array(p); self.pressed and setattr(self, "good", self.pressed); self.pressed = None; self.queue = []; self.idle = 0
        if b.parts is not None:                                              # part of something long, or touching something: trust the forecast and the pixels
            p = self.tip(b, guess)
            self.mine_out(b, p, blobs); self.step_me(p, None); return
        blobs.remove(b); self.step_me(b.p, b)
    def covered(self):
        """Where there is something now and was nothing before, allowing for the view having moved."""
        if self.old_mask is None or self.old_mask.shape != self.mask.shape: self.fresh = None; return
        H, W = self.mask.shape; old = cv2.warpAffine(self.old_mask, np.float32([[1, 0, -self.slid[0]], [0, 1, -self.slid[1]]]), (W, H), flags=cv2.INTER_NEAREST); self.fresh = (self.mask > 0) & (cv2.dilate(old, np.ones((3, 3), np.uint8)) == 0)
    def tip(self, b, guess):
        """The front of our own long body: where it now covers ground that it did not cover before."""
        if self.fresh is None: return guess
        c = guess - self.cam; r = int(1.6 * self.size + 6); x, y = int(c[0]), int(c[1]); x0, y0 = max(0, x - r), max(0, y - r); ys, xs = np.nonzero(self.fresh[y0:y + r, x0:x + r] & (self.lab[y0:y + r, x0:x + r] == b.i))
        return np.array((x0 + xs.mean(), y0 + ys.mean())) + self.cam if len(xs) > 6 else guess
    def mine_out(self, b, p, blobs):
        """Take our own body, which lies where we have just been, out of a long shape. What is left is somebody else."""
        gap = 0; keep = np.ones(len(b.parts), bool)
        c = p - self.cam; x, y = int(c[0]), int(c[1]); q = int(1.2 * self.size + 2); patch = self.mask[max(0, y - q):y + q, max(0, x - q):x + q]
        if patch.size and patch.any(): w = 2 * float(cv2.distanceTransform(patch, cv2.DIST_L2, 3).max()); self.boxes = self.boxes[-6:] + [(w, .5 * w)]; self.size, self.rad = np.median(self.boxes, 0)
        for t in [p] + self.path_back[::-1]:
            a = t - self.cam; i, j = int(a[1]), int(a[0])
            if 0 <= i < self.H and 0 <= j < self.W: gap = 0 if self.mask[i, j] else gap + 1
            if gap > 2: break
            keep &= np.hypot(*(b.parts - t).T) > 1.1 * self.size + 3
        blobs.remove(b)
        if keep.sum() > 1: b.parts = b.parts[keep]; b.p = b.parts.mean(0); blobs.append(b)
    def step_me(self, p, b):
        self.path_back = (self.path_back + [np.array(p, float)])[-120:]
        jump = self.lost > 0; d = p - self.pos; on = np.hypot(*(d - self.slid)); self.fixed += on > 2 and not self.slid.any() and not jump; self.swung += self.slid.any() and on < .3 * np.hypot(*self.slid) + 1; b = b if self.look is not None else None; self.pos = np.array(p, float); self.lost = 0; self.trail = (self.trail + [self.pos])[-15:]
        if b is not None and not b.edge: self.fill = .9 * getattr(self, 'fill', b.fill) + .1 * b.fill; self.boxes = self.boxes[-6 if self.sizes else -40:] + [(b.size, b.r)]; self.size, self.rad = np.median(self.boxes, 0) if self.sizes else np.percentile(self.boxes, 35, 0); self.look = .95 * self.look + .05 * b.color
        a = self.drive(self.gone, self.sent[-2])
        if not jump and self.sent[-2].any() and np.hypot(*a) > max(3, .3 * self.speed()) and len(self.speeds) > 8: self.doubt += .05 * (min(1, np.hypot(*(d - a)) / np.hypot(*a)) - self.doubt)
        if self.n - self.found > 25 and self.doubt < .35 and self.look is not None and self.lost == 0: self.known = self.look.copy()
        if not jump and np.hypot(*d) < .25 * self.W: self.learn_move(self.gone, d); self.gone = d
        else: self.gone = np.zeros(2)

    # ---- how we move ---------------------------------------------------------------------------------------------------------
    def learn_move(self, before, d):
        """Fit: this step = keep * last step + pull * push. One fit takes diagonal pushes at full length, one shortened."""
        a, b = self.sent[-2], self.sent[-3]; blocked = np.abs(a).sum() and np.hypot(*d) < .25 * np.hypot(*self.drive(before, a)) and self.speed() > 2
        want = self.drive(before, a)
        for x in (0, 1):                                                    # an edge of the world that shows only when we push against it
            i = x + 2 * (want[x] > 0); self.bump[i] = self.bump[i] + 1 if abs(want[x]) > max(3, .4 * self.speed()) and abs(d[x]) < .15 * abs(want[x]) else 0
            if self.bump[i] == 2: self.bound[i] = (self.pos[x] + (-4 if i < 2 else 4), self.n + 150)
        if blocked: self.blocks = [q for q in self.blocks if q[2] > self.n][-12:] + [(*(self.pos + a / np.hypot(*a) * (self.rad + 3)), self.n + 15)]; return
        if not a.any() and not b.any() and np.hypot(*before) < 1 and np.hypot(*d) < 1: return      # resting teaches nothing, and must not make us forget how to move
        for i, m in enumerate(self.moves):
            f = lambda v: v / max(1, np.hypot(*v)) if i else v; X = np.stack([before, f(a), f(b)], 1); e = d - X @ self.coef(i); m[2] = .97 * m[2] + float(e @ e); m[0] = .985 * m[0] + .015 * np.diag([.3, .003, .003]) + X.T @ X; m[1] = .985 * m[1] + X.T @ d
        r = np.hypot(*d); self.speeds = (self.speeds + [r])[-50:] if a.any() or r > .5 * self.speed() else self.speeds
        if self.by_mouse and r > 1.5 and np.hypot(*before) > 1.5 and a.any():
            t = np.angle(complex(*d) / complex(*before)); left = np.angle(complex(*a) / complex(*before))
            if abs(left) > .5: self.turns = (self.turns + [abs(t)])[-30:]
    def coef(self, i): m = self.moves[i]; c = np.linalg.solve(m[0], m[1]); return np.array((np.clip(c[0], 0, 1), c[1], c[2]))
    def best(self): i = int(self.moves[1][2] < self.moves[0][2] * 1.02); c = self.coef(i); return i, c[0], max(c[1] + c[2], .0)
    def speed(self): return max(.006 * self.W, float(np.percentile(self.speeds, 90))) if len(self.speeds) > 2 else .04 * self.W
    def glides(self):
        """Always moving, only turning, like a snake or a plane."""
        s = self.speeds[-30:]; return self.by_mouse and len(s) < 13 and self.snaky or self.by_mouse and len(s) > 12 and np.std(s) < .22 * np.mean(s) and len(self.turns) > 4 and self.bend() < 1.2
    def bend(self): return float(np.percentile(self.turns, 80)) if len(self.turns) > 4 else .4
    def drive(self, v, push):
        i, keep, pull = self.model if hasattr(self, "model") else (1, 0.0, .04 * self.W); p = push / max(1, np.hypot(*push)) if i else push
        if self.glides() and np.hypot(*v) > 1: t = self.bend(); g = np.clip(np.angle(complex(*push) / complex(*v)), -t, t) if push.any() else 0; z = complex(*v) * np.exp(1j * g); return np.array((z.real, z.imag))
        d = keep * v + pull * p; c = (1.15 if keep < .8 else 3) * self.speed(); r = np.hypot(*d); return d * min(1, c / max(r, 1e-6))
    def roll(self, v, plans):
        """Where each plan takes us: plans is steps x ways x 2, one push for each short step."""
        i, keep, pull = self.model; n, m = plans.shape[:2]; v = np.repeat(np.asarray(v, float)[None], m, 0) / 2; out = []; cap = (1.15 if keep < .8 else 3) * self.speed() / 2; k = np.sqrt(keep); g = pull / (2 * (1 + k)); glide = self.glides() and np.hypot(*v[0]) > .5
        if glide: z = v[:, 0] + 1j * v[:, 1]; t = self.bend() / 2; w = plans[..., 0] + 1j * plans[..., 1]
        if i: plans = plans / np.maximum(1, np.linalg.norm(plans, axis=2, keepdims=True))
        for s in range(n):
            if glide: z = z * np.exp(1j * np.clip(np.angle(w[s] / z), -t, t)); out.append(np.stack([z.real, z.imag], 1)); continue
            v = k * v + g * plans[s]; v = v * np.minimum(1, cap / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)); out.append(v)
        return np.cumsum(np.stack(out), 0)

    def pursue(self, start, v, g, W, t):
        """Paths that home in on each thing, one brisk and one gentle. Returns them and the way each one starts."""
        i, keep, pull = self.model; q = len(g); g = np.concatenate([g, g]); near = np.repeat((3.0, 7.0), q)[:, None]; k = np.sqrt(keep); f = pull / (2 * (1 + k)); cap = (1.15 if keep < .8 else 3) * self.speed() / 2; p = np.repeat(start[None], 2 * q, 0); v = np.repeat(v[None] / 2, 2 * q, 0); out = []; way = np.zeros(2 * q, int); first = None
        for s in range(len(t)):
            if s % 2 == 0:                                                  # a choice holds for two short steps: take the one that brings our speed closest to what is needed
                want = (g[:, :2] + g[:, 2:4] * t[s] - p) / near; want = want * np.minimum(1, cap / np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-6)); U = W / np.maximum(1, np.linalg.norm(W, axis=1, keepdims=True)) if i else W; way = np.linalg.norm(k * k * v[:, None] + f * (1 + k) * U[None] - want[:, None], axis=2).argmin(1); first = way if first is None else first
            v = k * v + f * U[way]; v = v * np.minimum(1, cap / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)); p = p + v; out.append(p)
        return np.stack(out), first

    # ---- what touching does ----------------------------------------------------------------------------------------------------
    def met(self, o):
        """How far apart the outlines of a thing and of us came at the closest, on its way until now."""
        t = np.linspace(0, 1, 5)[:, None]; d = o.p + o.v * .2 * t - self.pos
        if self.shape and max(self.shape) > 1.6 * min(self.shape): return float(np.hypot(*np.maximum(np.abs(d) - .5 * np.array(self.shape), 0).T).min()) - o.r
        return float(np.hypot(*d.T).min()) - self.rad - o.r
    def judge(self):
        """Things that vanish as we touch them were taken. Whatever was closest when we vanished is to blame."""
        if self.lost == 0 and self.n - self.found > 3:
            for o in self.vanished:
                d = self.met(o); v = np.hypot(*o.v)
                if o.age > 2 and not o.b.edge and d > .5 * (self.rad + o.r) + .05 * self.W: o.kind.far += 1      # it can end without us: more likely shot than taken
                if d < 3 - (.2 * (self.rad + o.r) if self.sizes else -.1 * (self.rad + o.r)) and o.age > 0 and not o.b.edge:
                    fast = v > .02 * self.W; self.took = (o.kind, self.n); w = (1 if self.sizes or self.catch or not fast or not self.risky else .1) * (.2 if self.wary else 1)
                    if fast: o.kind.good += w; self.pool[True][0] += w
                    else: self.under = self.under[-30:] + [(o.kind, o.p, o.r, self.n, w)]                                # taken, or only hidden under us? See when we have moved on
                    if self.sizes and o.b.parts is None and .3 < o.big / self.size < 1.1: self.limit = min(1.0, max(self.limit, min(self.limit + .01, o.big / self.size)))
            wait = []
            for q in self.under:
                k, at, wide, n, w = q
                if np.hypot(*(at - self.pos)) < 1.7 * (self.rad + wide) + 8: wait += [q] if self.n - n < 40 else []; continue
                back = any(np.hypot(*(o.p - at)) < 5 and not o.miss and np.abs(o.color - k.color).max() < 45 for o in self.things); k.dud += back; k.good += w * (not back); self.pool[False][0] += w * (not back)
            self.under = wait
            for o in self.things:
                if o.miss: continue
                q = o.p if o.b.parts is None else o.b.parts[np.hypot(*(o.b.parts - self.pos).T).argmin()]
                if np.hypot(*(q - self.pos)) < .7 * (self.rad + o.r) or o.touch == 1: o.touch += 1; o.kind.dud += .5 * (o.touch == 2) * (np.hypot(*o.v) < .02 * self.W)
            self.near = [(o, np.hypot(*((o.p if o.b.parts is None else o.b.parts[np.hypot(*(o.b.parts - self.pos).T).argmin()]) - self.pos)) - self.rad - o.r) for o in self.things if o.age > 0]
        if self.lost == 4 and self.near:                                    # we are really gone
            o, d = min(self.near, key=lambda q: q[1]); x0, y0, x1, y1 = self.rect; s = self.pos - self.cam; w = min(s[0] - x0, x1 - s[0], s[1] - y0, y1 - s[1]) - self.rad
            if d < .06 * self.W and d < w + 4:
                o.kind.bad += 1; self.pool[bool(np.hypot(*o.v) > .02 * self.W)][1] += 1
                if self.sizes and o.big / self.size > .7: self.limit = max(.8, self.limit - .03 * (o.big / self.size < self.limit))
            elif w < .04 * self.W and self.scrolls < .1: self.rim = min(.04 * self.W, self.rim + .006 * self.W); self.sides += .4
            self.near = []
    def worth(self, o):
        """(how bad, how good) it is to touch this thing, each 0 to 1."""
        k = o.kind; v = np.hypot(*o.v); moving = v > .02 * self.W or k.moved > .5
        if k.hint < 0: return 1.0, 0.0
        if k.hint and o.b.parts is None and not k.bad and not (moving and o.toward > .4 and self.size and o.size > .4 * self.size) and (self.size is None or o.size < 1.4 * self.size): return 0.0, 1.0 if not k.dud else max(0, 1 - k.dud / (.5 + k.good))
        if self.sizes and self.size and (moving or np.hypot(*(o.p - o.first)) > .02 * self.W or k.dud < .4):
            r = o.big / self.size; bad = 1 / (1 + np.exp(-(r - self.limit) / .035)); bad = max(bad, .8) if o.b.edge and r > .4 or o.age < 1 and r > .5 else bad
            return bad, (1 - bad) ** 3 * min(1, .3 + r)
        a, b = (.25, 2.5) if moving and o.toward > .5 and o.hunt + self.hunt > .08 or moving and o.b.parts is not None else (1.0, .5) if moving and self.catch else (.15, 1.5) if moving and (self.wary or self.risky) else (.4, 1.2) if moving else (.1, 1.0) if self.wary else (.6, .25); g, h = self.pool[bool(moving)]; g, h = g * min(1, 3 / (g + h + 1e-6)), h * min(1, 3 / (g + h + 1e-6)); a, b = a + .5 * g, b + .7 * h; sure = k.good / (k.good + k.far + .01) if moving else 1; good, bad = k.good * sure + a, 2.0 * k.bad + b; share = bad / (good + bad)
        if not moving and not k.dud and not k.bad and not self.wary and not o.rim and o.born > self.found + 10 and o.age > 1: return 0.0, .8      # it turned up during play: somebody left it for us
        if not moving: return share if k.bad or self.wary or h > g + 1 else 0.0, (0 if self.sizes and not k.good or self.wary and not k.good else .3 if self.words["good"] and not k.good else 1) * (1 - share) * (.5 + .5 * min(1, k.good)) * max(0, 1 - 1.0 * min(1, k.dud / (.5 + k.good))) * (o.touch < 3)
        return share, max(0, 1 - 1.6 * share)

    # ---- deciding -------------------------------------------------------------------------------------------------------------
    def step(self):
        e = self.eye; self.n += 1; self.H, self.W = e.gray.shape; self.vanished = []
        self.own_start = True; m = (e.diff > 18).astype(np.float32) * (e.change < .2 and self.lost == 0); self.stir = m if self.stir is None or self.stir.shape != m.shape else .97 * self.stir + m
        if self.bg is None or self.n < 6 or self.n % 15 == 0:
            self.page = self.learn_ground(); was = self.rect; self.view()
            if was is None or np.abs(was - self.rect).max() > 6: self.spread.pop(True, None)
            self.bg = self.learn_ground(True)
        s = self.scroll(); self.slid = -s; self.cam = self.cam - s; self.camtrail = (self.camtrail + [self.cam.copy()])[-15:]; self.scrolls += .06 * (bool(s.any()) - self.scrolls); blobs = self.blobs(); self.model = self.best()
        if e.change > .35 or bool(self.queue) and self.why_queue != (self.lost > 5): self.queue = []
        self.covered()
        if self.pos is not None: self.follow_me(blobs)
        self.track(blobs)
        if self.pos is None and self.by_mouse and self.found == 0 and blobs:                     # games steered with the mouse usually keep us in the middle: believe it until something else answers better
            c = np.array(((self.rect[0] + self.rect[2]) / 2, (self.rect[1] + self.rect[3]) / 2)); self.mid = .7; self.own(None, c + self.cam)
        self.fronts()
        if self.pos is None: self.seek(blobs)
        else:
            c = np.array(((self.rect[0] + self.rect[2]) / 2, (self.rect[1] + self.rect[3]) / 2)); away = self.slid.any() and np.hypot(*(self.pos - self.cam - c)) > .15 * self.W and self.answers(self.camtrail) > .55      # the view answers us, so it is us it follows
            self.wrong = getattr(self, "wrong", 0) + 1 if away else 0
            if self.wrong > 2: self.pos = self.look = self.size = None; self.trail = []; self.seek(blobs)
            else: self.judge()
        if self.pos is not None and self.scrolls > .15 and self.n % 5 == 0: self.mid = .7 * self.mid + .3 * (self.answers(self.camtrail) > .5) if self.answers(self.camtrail) else self.mid
        if self.pos is not None and self.lost > 25: self.pos = None; self.trail = []; self.lost = 0; self.n0 = self.n; self.mid = 0.0
        still = self.lost == 0 and self.pos is not None and np.hypot(*self.gone) < .15 * self.speed(); self.idle = self.idle + 1 if still and self.sent[-2].any() or e.news < .0002 else 0 if np.hypot(*self.gone) > 1 or not still else max(0, self.idle - 1); p = self.prog(); self.alive = e.t
        if self.wait > 0: self.wait -= 1; return self.send(p, np.zeros(2))
        if self.lost > 5 or self.idle > 7 or self.pos is None and self.n - self.n0 > 45 and (self.n - self.n0) % 45 < 12 or self.doubt > .75: return self.press(p)
        if self.n % 4 == 0 and self.choice(): return self.press(p)
        if self.pos is None: self.why = "finding myself"; k = len(self.ways); return self.send(p, self.ways[(12 + self.n // 3 * 5) % k] if self.by_mouse else self.ways[([1, 3, 2, 4, 5, 6, 8, 7][self.n // 3 % 8]) % k])
        return self.send(p, self.plan())
    def press(self, p):
        """Nothing answers: a menu, a choice or the end of a game. Try what worked before, the keys the brief names, then whatever looks like a button."""
        if not self.queue:
            self.why_queue = self.lost > 5
            if self.took and abs(self.n - max(self.idle, self.lost) - self.took[1]) < 4 and not self.sizes: self.took[0].bad += 1.5; self.took[0].good *= .3      # the last thing we took ended the game
            if self.catch and not any(k.moved > .5 and k.good + 1 > 2 * k.bad + .5 for k in self.kinds if self.n - k.last < 40):
                for k in self.kinds: k.bad *= .5 if not self.took or k is not self.took[0] else 1      # everything seems bad, which cannot be: try again
            self.took = None
            c = self.cards(); k = [("key", q) for q in self.b.start[:2]]; b = [("click", q) for q in self.eye.buttons()[:3]]; mid = [("click", (self.eye.W / 2, self.eye.H / 2))]
            if self.doubt > .75: self.doubt = .3; self.pos = None; self.lost = 0; self.n0 = self.n; self.trail = []      # what we thought was us does not do as we say
            self.queue = ([self.good] if self.good and self.lost > 5 else []) + (c + k if self.idle > 7 else k + c) + b + mid
        self.pressed = self.queue.pop(0); how, what = self.pressed; self.wait = 2; self.push = np.zeros(2); self.sent = (self.sent + [self.push])[-18:]; self.why = f"nothing answers: {how} {what if how == 'key' else tuple(int(v) for v in what)}"
        return p.tap(what, 100, 50) if how == "key" else p.click(*what)
    def choice(self):
        """A choice can pop up while confetti keeps falling. The boxes stand still for a moment, so press one. If that changes nothing, they are only decoration."""
        c = self.cards(); at = c[0][1] if c else None; same = at is not None and self.seen_cards is not None and np.hypot(at[0] - self.seen_cards[0], at[1] - self.seen_cards[1]) < .02 * self.eye.W; self.seen_cards = at
        if not same or any(np.hypot(at[0] - x, at[1] - y) < .03 * self.eye.W and n >= 4 for x, y, n in self.refused): return False
        old = next((q for q in self.refused if np.hypot(at[0] - q[0], at[1] - q[1]) < .03 * self.eye.W), None)
        if old is None: old = [*at, 0]; self.refused = self.refused[-20:] + [old]
        old[2] += 1 if self.n - getattr(self, "chose", -99) < 15 else 1 - old[2]; self.chose = self.n; self.queue = c; return True
    def cards(self):
        """Two or more boxes of the same size in a row or a column are a choice. Take the middle one."""
        g = self.eye.gray; H, W = g.shape; e = cv2.dilate(cv2.Canny(g, 30, 90), np.ones((3, 3), np.uint8)); cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE); out = []
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if .07 * W < w < .45 * W and .08 * H < h < .75 * H and all(abs(x - q[0]) + abs(y - q[1]) > 12 for q in out): out.append((x, y, w, h))
        best = []
        for a in out:
            for i in (0, 1): row = [q for q in out if abs(q[2] - a[2]) < .08 * a[2] and abs(q[3] - a[3]) < .08 * a[3] and abs(q[i] - a[i]) < 5]; best = max(best, row, key=lambda r: (len(r) > 1) * (len(r) + r[0][2] * r[0][3] / W / H) if r else 0)
        if len(best) < 2: return []
        best = sorted(best); q = best[len(best) // 2]; k = self.eye.k; return [("click", ((q[0] + q[2] / 2) * k, (q[1] + q[3] / 2) * k))]
    def send(self, p, push):
        self.push = np.asarray(push, float); self.sent = (self.sent + [self.push])[-18:]; k = self.eye.k; at = None; fire = None; me = (self.pos if self.pos is not None and self.lost < 4 else np.array(((self.rect[0] + self.rect[2]) / 2, (self.rect[1] + self.rect[3]) / 2)) + self.cam) - self.cam
        if self.by_mouse: at = np.clip(me + self.push * .3 * min(self.W, self.H), (self.rect[0] + 2, self.rect[1] + 2), (self.rect[2] - 3, self.rect[3] - 3)) * k; return p.hold((), 300, at)
        x, y = self.push; keys = [self.b.dirs.get("right" if x > 0 else "left") if x else None, self.b.dirs.get("down" if y > 0 else "up") if y else None]
        if self.shoots and self.pos is not None:
            foes = [o for o in self.things if o.age > 1 and self.worth(o)[0] > .5]; keys.append(self.b.fire)
            if foes and self.b.mouse: o = min(foes, key=lambda o: np.hypot(*(o.p - self.pos))); at, fire = np.clip(o.p + o.v * .35 - self.cam, 1, (self.W - 2, self.H - 2)) * k, "left"
        return p.hold(keys, 100, at, fire).hold((), 200, at, fire) if .1 < np.abs(self.push).max() < .7 else p.hold(keys, 300, at, fire)
    def plan(self):
        """Try every way to go now and another way a little later. Take the one that collects most and stays clear of trouble."""
        W = self.ways; k = len(W); N = 18; few = sum(1 if o.b.parts is None else len(o.b.parts) for o in self.things if np.hypot(*(o.p - self.pos)) < .45 * self.W and self.worth(o)[0] > .12) < 15 and k < 12
        line = k == 3; first = W                                            # on a line there are few ways to go, so look at more moments to turn, and at half steps
        if line:
            first = np.concatenate([W, .5 * W[1:]]) if self.model[1] < .3 else W; A, B, C, T = (g.ravel() for g in np.meshgrid(np.arange(len(first)), np.arange(3), np.arange(3), (4, 6, 9, 13), indexing="ij")); s = np.arange(N)[:, None, None]; half = np.abs(first[A]).max(1) == .5
            plans = np.where(s < 2, np.where(half[None, :, None], first[A][None] * 2 * (s < 1), first[A][None]), np.where(s < T[None, :, None], W[B][None], W[C][None]))
        elif few: A, B, C = (g.ravel() for g in np.meshgrid(np.arange(k), np.arange(k), np.arange(k), indexing="ij")); s = np.arange(N)[:, None, None]; plans = np.where(s < 2, W[A][None], np.where(s < 6, W[B][None], W[C][None]))
        else: A = np.repeat(np.arange(k), k); B = np.tile(np.arange(k), k); turn = (2, 5) if k < 12 else (4,); plans = np.concatenate([np.where((np.arange(N) < c)[:, None, None], W[A][None], W[B][None]) for c in turn], 1); A = np.tile(A, len(turn))
        lag = self.drive(self.gone, self.sent[-1]); start = self.pos + lag; path = start + self.roll(lag, plans); t = SEE + DT * (1 + np.arange(N)); bads, goods = [], []; me = self.rad; me = max(me, .5 * self.shape[int(np.abs(W[1][1]) > 0)]) if line and self.shape else me
        for o in self.things:
            if o.age < 6 and np.hypot(*(o.p - self.pos)) < .8 * me and o.born > self.found + 1 and not self.sizes: continue      # sparks of our own
            bad, good = self.worth(o)
            if not self.sizes and (self.catch or not self.risky) and good > .2 and bad < .5: bad = 0          # worth a try, and trying is how we learn
            if bad > .12: bads += [(*(q), *(o.u if o.hunt + self.hunt > .08 and o.age > 2 else o.v), o.r, bad, float(o.hunt + self.hunt > .08), o.age, o.n, 1 if o.b.parts is None else len(o.b.parts), *o.long, 0) for q in (o.b.parts if o.b.parts is not None else [o.p])]
            f = getattr(o, "front", None)
            if bad > .12 and f is not None and f[1] is not None:
                for i, z in enumerate(bads):
                    if z[8] == o.n: bads[i] = (*z[:2], 0.0, 0.0, *z[4:10], 0.0, 0.0, 0)
                bads.append((*(f[0] + f[1] * .05), *f[1], .6 * o.b.r + .3 * me, bad, 0.0, o.age, o.n, 1, *f[1], 1))
            if good > .05 and o.b.parts is None and o.age > 0: goods.append((*o.p, *o.v, o.r, good))
        if goods and not line and not (self.glides() and np.hypot(*lag) > .5):      # and for each thing worth having: steer for where it will be, slowing down in time
            g = np.array(goods); g = g[np.argsort(np.hypot(*(g[:, :2] - start).T) / (g[:, 5] + .1))[:9]]; extra, first_way = self.pursue(start, lag, g, W, t); path = np.concatenate([path, extra], 1); A = np.concatenate([A, first_way])
        m = path.shape[1]; cost = np.zeros(m); self.risk = 0.0
        if bads:
            b = np.array(bads); d0 = np.hypot(*(b[:, :2] - self.pos).T); b = b[np.argsort(d0)[:16 if few else 44]]; b = b[np.argsort(b[:, 8], kind='stable')]; new = np.flatnonzero(np.r_[True, np.diff(b[:, 8]) > 0]); v = b[:, 2:4].copy(); calm = np.clip(1 - np.hypot(*(v - b[:, 10:12]).T) / (.05 * self.W), 0, 1)[:, None] * (b[:, 6:7] < .3); v = v + calm * (b[:, 10:12] - v); q = b[:, :2].copy(); hunts = b[:, 6] > .3; sp = np.hypot(*v.T); sp[hunts] = np.maximum(sp[hunts], np.clip(self.fast, .8 * self.speed() / SEE, 1.3 * self.speed() / SEE)); w = 1.0; grow = .012 * self.W + .10 * sp * (1 + (b[:, 7] < 3) + 2.5 * b[:, 12]);  worst = np.zeros((m, len(b)))
            for f in (0, .5, 1.0):                                           # until our answer lands
                if hunts.any(): u = self.pos + lag * f - q[hunts]; v[hunts] += .28 * w * (u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6) * sp[hunts][:, None] - v[hunts])
                q = q + v * DT * (f > 0)
            was = (q - start)[None]; Q = np.repeat(q[None], m, 0); V = np.repeat(v[None], m, 0); long = b[:, 10:12]
            for i in range(N):
                if hunts.any(): u = path[i][:, None] - Q[:, hunts]; u = u / np.maximum(np.linalg.norm(u, axis=2, keepdims=True), 1e-6) * sp[hunts][:, None]; V[:, hunts] += .28 * w * (u - V[:, hunts])
                V[:, ~hunts] += .22 * (long[~hunts] - V[:, ~hunts])          # in a while it will do what it has done on average
                Q = Q + V * DT; now = Q - path[i][:, None]; go = now - was; f = np.clip(-(was * go).sum(2) / np.maximum((go * go).sum(2), 1e-6), 0, 1); gap = np.linalg.norm(was + go * f[..., None], axis=2) - me - b[:, 4]; was = now; soft = 3 + .25 * self.size + grow * t[i]; worst = np.maximum(worst, ((gap < 1) * 1.0 + .5 * np.clip(1 - gap / soft, 0, 1) ** 2) * (1 - .5 * i / N))
            cost += 12 * np.maximum.reduceat(worst * b[:, 5], new, axis=1).sum(1); far = np.linalg.norm(Q - path[-1][:, None], axis=2); cost += .8 * (b[:, 5] * np.exp(-far / (.12 * self.W)) / b[:, 9]).sum(1)
        gain = np.zeros(m); free = np.abs(W).max(0) > 0
        if goods and not free.all():                                        # we move along one line only: what counts is where things will cross it, and when
            g = np.array(goods); a = int(free[0]); away = start[a] - g[:, a]; cross = away / np.where(np.abs(g[:, 2 + a]) < 5, 1e-9, g[:, 2 + a]); come = (cross > 0) & (cross < 5) | (np.abs(away) < me); g = g[come]; cross = np.clip(cross[come], 0, 5); goods = list(g)
            if len(g): x = g[:, 1 - a] + g[:, 3 - a] * cross; gain += 1.6 * (g[:, 5] / (1 + np.abs(path[-1][:, None, 1 - a] - x) / (.05 * self.W)) * np.exp(-cross / 1.5)).max(1)
        if goods:
            g = np.array(goods); d0 = np.hypot(*(g[:, :2] - start).T); g = g[np.argsort(d0 / (g[:, 5] + .1))[:30]]; Q = g[None, :, :2] + g[None, :, 2:4] * t[:, None, None]; d = np.linalg.norm(path[:, :, None] - Q[:, None], axis=3); reach = .8 * me + .6 * g[:, 4] + 1; hit = d < reach; when = np.where(hit.any(0), hit.argmax(0), N + 9)
            gain += (g[:, 5] * (when < N) * (1 - .035 * when)).sum(1) * 4; end = np.where(when < N, 9e9, d[-1]); near = 1 / (1 + end / (.1 * self.W)) * free.all(); gain += 4 * (g[:, 5] * near).max(1) + .25 * free.all() * (g[:, 5] * np.exp(-end / (.2 * self.W))).sum(1)
        if self.scrolls < .1:                                               # the picture is the whole field: keep off its rim, and out of its corners
            lo, hi = self.rect[:2] + self.cam + me + self.rim, self.rect[2:] + self.cam - me - self.rim; gap = np.where(np.abs(W).max(0) > 0, np.minimum(path - lo, hi - path), 1e3); cost += 3 * (np.clip(1 - gap / (.12 * self.W), 0, 1) ** 2).sum(2).mean(0) * min(1, self.enter / 4); cost += 9 * (np.clip(1 - gap / (.035 * self.W), 0, 1.6) ** 2).sum(2).max(0); cost += 14 * min(1, self.sides) * (gap.min((0, 2)) < 2); cost += .5 * (np.abs((path[-1] - lo) / np.maximum(hi - lo, 1) - .5) ** 2).sum(1)
        for i, (at, till) in enumerate(self.bound):
            if till > self.n: over = at - path[..., i % 2] if i < 2 else path[..., i % 2] - at; cost += 3 * np.clip(1 + over / (.04 * self.W), 0, 1.5).max(0) + .5 * np.clip(1 + over[-1] / (.25 * self.W), 0, 1)
        i, keep, pull = self.model
        if keep > .7 and pull > .5: last = path[-1] - path[-3]; cost += 1.2 * np.maximum(0, np.hypot(*last.T) / pull - 1) ** 2                                # we cannot stop at once: never go faster than we can brake
        for x, y, till in self.blocks:
            if till > self.n: cost += 1.5 * (np.linalg.norm(path - (x, y), axis=2).min(0) < me + 2)
        W = first; sticky = np.abs(W[A] - self.push).sum(1); total = cost + .1 * sticky + .8 * (self.idle > 1) * (~W[A].any(1)) + .15 * (self.idle > 3) * self.rng.random() * (A != getattr(self, 'last_a', 0)) - gain - .06 * (W[A] == self.push).all(1); j = int(total.argmin()); self.dbg = (round(float(cost[j]), 1), round(float(gain[j]), 1), [(round(float(g[0] - self.cam[0])), round(float(g[1] - self.cam[1])), round(g[5], 1)) for g in goods[:6]]); self.risk = float(cost[j]); self.why = f"{'mid ' if self.mid > .5 else ''}{len(bads)} bad, {len(goods)} good, risk {self.risk:.1f}, limit {self.limit:.2f}, size {self.size:.0f}, speed {self.speed():.1f}"
        self.last_a = int(A[j]); return W[A[j]]
    def marks(self):
        k = self.eye.k; out = []
        for o in self.things: b, g = self.worth(o) if o.kind else (0, 0); q = (o.p - self.cam) * k; out.append((*q, (0, 0, 255) if b > .5 else (0, 220, 0) if g > .3 else (200, 200, 0)))
        if self.pos is not None: q = (self.pos - self.cam) * k; out.append((*q, (255, 0, 255)))
        return out
