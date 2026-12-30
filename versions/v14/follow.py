"""Staying on a line, path or road that comes towards us, seen from above, while collecting good things and avoiding bad ones.

Everything is measured from the picture while we play:
  the line       the long thin thing that runs through most of the picture. The brief's colour helps to choose it but is not needed,
                 because games often repaint it while we are off it
  ourselves      the thing that moves sideways when we push. Its next place is predicted from our keys, so it is not lost in a crowd
  good and bad   the brief's colour words, sorted by the words around them, and turned into colours on the screen
  the speed      how far things of one colour moved between two pictures. Anything that did not come from where it should have been
                 (sparks, numbers, scenery) is ignored
Then a table over (moment, place) is filled backwards from the horizon with the best that can still be earned: time on the line,
things picked up, hits taken. The keys for the next 200 ms are read out of it. The work is the same for every picture.
A line that runs sideways is handled by turning the picture, so the code below always sees one that runs up and down."""
import re, cv2, numpy as np
from brief import ARROWS
from skills import Race, Skill, Wander

STEP, REPLY, AHEAD = .05, .2, 30                                               # seconds a key is held at least, seconds until a reply lands, steps looked ahead
# colour word: hue ranges in degrees, least saturation, darkest and brightest value
HUES = {"red": ([(0, 16), (340, 360)], 90, 90, 255), "orange": ([(14, 48)], 110, 140, 255), "yellow": ([(44, 70)], 80, 130, 255), "gold": ([(36, 62)], 80, 120, 255),
        "brown": ([(8, 45)], 60, 40, 190), "green": ([(65, 175)], 50, 50, 255), "lime": ([(65, 150)], 80, 100, 255), "teal": ([(160, 200)], 60, 50, 255), "cyan": ([(165, 205)], 60, 100, 255),
        "turquoise": ([(160, 200)], 60, 90, 255), "blue": ([(185, 256)], 70, 60, 255), "purple": ([(245, 315)], 50, 50, 255), "violet": ([(245, 315)], 50, 50, 255),
        "magenta": ([(285, 335)], 80, 90, 255), "pink": ([(290, 360)], 30, 150, 255), "white": ([(0, 360)], 0, 215, 255), "black": ([(0, 360)], 0, 0, 60),
        "grey": ([(0, 360)], 0, 60, 214), "gray": ([(0, 360)], 0, 60, 214), "silver": ([(0, 360)], 0, 130, 235)}
PLAIN = {"white": 45, "black": 255, "grey": 45, "gray": 45, "silver": 45}      # colours without a hue: most saturation allowed
GOOD = r"\b(?:collect|pick|gather|grab|eat|catch|take|get|heal|restor|refill|bonus|earn|worth|give|reward|gain)"
BAD = r"\b(?:avoid|dodg|evad|don'?t|do not|never|without|hurt|damag|kill|deadly|drain|lose|loses|crash|away from|steer clear|hit)"
ROUTE = r"\b(?:line|path|trail|ribbon|lane|strip|road|track|rope|beam|route)\b"

def colour_words(text):
    """Colour names in the brief, each sorted into the line, good things or bad things by the words in the same part of the sentence."""
    out = {"line": [], "good": [], "bad": []}
    for part in re.split(r"[.;,:]|\band\b|\bbut\b|\bwhile\b", text.lower()):
        found = [w for w in re.findall(r"[a-z]+", part) if w in HUES]
        for w in found:
            kind = "line" if re.search(rf"\b{w}\b(?: \w+)? {ROUTE[2:]}", part) else "bad" if re.search(BAD, part) else "good" if re.search(GOOD, part) else None
            if kind and w not in out[kind]: out[kind].append(w)
    return out

def paint(hsv, words):
    """Which pixels have one of these colours."""
    m = np.zeros(hsv.shape[:2], np.uint8)
    for w in words:
        spans, s, lo, hi = HUES[w]
        for a, b in spans: m |= cv2.inRange(hsv, (a / 2, s, lo), (b / 2, PLAIN.get(w, 255), hi))
    return m

def boxes(mask, small):
    """(x, y, w, h) of each separate thing, middle and size, biggest first."""
    found = [(*cv2.boundingRect(c), cv2.contourArea(c)) for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]; found.sort(key=lambda b: -b[2] * b[3])
    return [(x + w / 2, y + h / 2, float(w), float(h)) for x, y, w, h, a in found[:40] if w >= small and h >= small and a > .45 * (w - 1) * (h - 1)]

class Follow(Skill):
    name = "follow"
    def __init__(self, a):
        super().__init__(a); self.words = colour_words(self.b.text); self.dirs = self.b.dirs or ARROWS; self.missing = self.blind = 0; self.lost = False; self.other = (Race if re.search(r"\broad|\btrack", self.b.text.lower()) else Wander)(a)
        low = self.b.text.lower(); self.nice = not self.words["good"] + self.words["bad"] and bool(re.search(GOOD, low)) and not re.search(BAD, low)      # nothing to fear in this brief
        self.turn = None; self.votes = {False: 0, True: 0}
        self.feeds = bool(re.search(r"\bheal|\bhealth|\benergy|\bfuel|\blife\b|\blives\b", self.b.text.lower()))      # good things mend us, so they are worth nothing while we are whole
        self.size = self.home = self.cell = None; self.late, self.fits = 0.0, []; self.fresh()

    def fresh(self):
        """A new life: the places are new, but our size, our speed and the keys are still true."""
        self.me = None; self.line0 = self.line = self.v = self.old = self.still = None; self.gone = self.lost_line = self.harm = self.probe = 0; self.sent = [(0, 0)] * 8; self.cands = []; self.trust = 0

    # --- what is in the picture ---
    def look(self):
        """Cut out the playfield, find the line and what is left when the line is taken away."""
        e = self.eye; self.k = max(1.0, max(e.W, e.H) / 800); img = e.full if self.k == 1 else cv2.resize(e.full, (round(e.W / self.k), round(e.H / self.k)), interpolation=cv2.INTER_AREA)
        q = (img[::2, ::2] >> 5).astype(np.int32); code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]; count = np.bincount(code.ravel(), minlength=512)
        bg = np.array([np.median(c) for c in img[::2, ::2][code == int(count.argmax())][::5].T]); flat = cv2.inRange(img, tuple(np.maximum(0, bg - 32)), tuple(np.minimum(255, bg + 32)))
        cols, rows = (np.flatnonzero(cv2.reduce(flat, i, cv2.REDUCE_AVG) > 90) for i in (0, 1))      # the ground covers the playfield; borders have another colour
        if len(cols) < 50 or len(rows) < 50: return False
        x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1; img, fg = img[y0:y1, x0:x1].copy(), cv2.bitwise_not(flat[y0:y1, x0:x1])
        best = None
        for turn in ((False, True) if self.turn is None else (self.turn,)):
            got = self.find_line(*(cv2.transpose(m) if turn else m for m in (img, fg)))
            if got and (best is None or got[0] > best[0]): best = got + (turn,)
        if best is None: return False
        _, self.centre, self.half, ink, turn = best
        if self.turn is None:
            self.votes[turn] += 1
            if self.votes[turn] >= 4: self.turn = turn
        self.turned = turn; img, fg = (cv2.transpose(img), cv2.transpose(fg)) if turn else (img, fg); self.H, self.W = fg.shape
        # take the line away, but only where it is itself: things lying on it stay whole
        r = np.arange(self.H); near = np.abs(np.arange(self.W)[None] - self.centre[:, None]) <= self.half + 3; own = ink[r, np.clip(self.centre.astype(int), 0, self.W - 1)] > 0
        gone = near & own[:, None] if self.half < 5 else near & (cv2.dilate(ink, np.ones((3, 3), np.uint8)) > 0)      # a thin one is smeared by the picture's compression
        self.fg = fg; self.fg[gone] = 0; self.hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); return True

    def find_line(self, img, fg):
        """The colour that forms one narrow unbroken band through most rows: (score, middle of every row, half width, its pixels)."""
        H, W = fg.shape; rare = img[::2][fg[::2] > 0]; q = (rare >> 5).astype(np.int32); c = (q[:, 0] << 6) | (q[:, 1] << 3) | q[:, 2]; count = np.bincount(c, minlength=512); best = None
        for i in np.argsort(-count, kind="stable")[:7]:
            if count[i] < .3 * H: break
            colour = np.median(rare[c == i][::1 + count[i] // 300], 0); ink = cv2.inRange(img, tuple(np.maximum(0, colour - 40)), tuple(np.minimum(255, colour + 40))) & fg
            n = cv2.reduce(ink, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel() // 255; has = n > 0
            if has.mean() < .6: continue
            on = ink > 0; a, b = on.argmax(1), W - on[:, ::-1].argmax(1); wide = np.median(n[has]); ok = has & (b - a <= 1.5 * wide + 3) & (n >= .5 * wide)
            if ok.mean() < .5 or wide > .4 * W: continue
            y = np.flatnonzero(ok); mid = ((a + b - 1) / 2)[ok]
            if np.median(np.abs(np.diff(mid))) > 3: continue
            calm = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(mid, 20, mode="edge"), 41)[:, ::4], 1); keep = np.abs(mid - calm) <= wide + 4; y, mid = y[keep], mid[keep]      # smears of passing things
            hsv = cv2.cvtColor(np.uint8([[colour]]), cv2.COLOR_BGR2HSV); centre = np.interp(np.arange(H), y, mid)
            s = ok.mean() + .3 * bool(paint(hsv, self.words["line"]).any()) + (.3 * (np.median(np.abs(centre - self.line)) < .1 * W) if self.line is not None and len(self.line) == H else 0)
            if best is None or s > best[0]: best = (s, centre, (wide - 1) / 2, ink)
        return best

    def things(self):
        """Good, bad and unknown things, without sparks, numbers and scenery."""
        o = max(3, int(.013 * self.W)); fg = cv2.morphologyEx(self.fg, cv2.MORPH_OPEN, np.ones((o, o), np.uint8)); w = self.words
        good = cv2.morphologyEx(fg & paint(self.hsv, w["good"]), cv2.MORPH_OPEN, np.ones((o, o), np.uint8)) if w["good"] else np.zeros_like(fg)
        bad = cv2.morphologyEx(fg & paint(self.hsv, w["bad"]), cv2.MORPH_OPEN, np.ones((o, o), np.uint8)) if w["bad"] else fg & ~good if w["good"] else fg.copy()
        if self.nice: good, bad = fg.copy(), np.zeros_like(fg)
        return fg, good, bad

    # --- ourselves ---
    def find_me(self, fg, bad):
        """Follow ourselves by prediction; at first, push and see what answers."""
        small = max(6, .015 * self.W); clear = boxes(fg & ~bad if self.words["bad"] else fg, small); carry = self.sent[-2]      # the push seen now was sent two pictures ago
        if self.me is None:
            if self.size and self.home:                                        # a later life starts where the first one did
                c = [b for b in clear if self.alike(b) and abs(b[0] - self.home[0]) + abs(b[1] - self.home[1]) < .25 * self.W]
                if c: self.me = min(c, key=lambda b: abs(b[0] - self.home[0]) + abs(b[1] - self.home[1]))[:2]; self.gone = 0; return True
            for b in clear:
                for old in self.cands:
                    if abs(old[2] - b[2]) < 4 and abs(old[3] - b[3]) < 4 and abs(old[1] - b[1]) < 4 and carry[0] * (b[0] - old[0]) > .012 * self.W and abs(b[0] - old[0]) < .3 * self.W:
                        self.me, self.size, self.gone = b[:2], b[2:], 0; self.home = self.home or (b[0] - (b[0] - old[0]), b[1]); return True
            self.cands = clear; return False
        guess = self.predict(self.me, [carry], [self.sent[-3]]); c = [b for b in clear if self.alike(b) and abs(b[0] - guess[0]) + abs(b[1] - guess[1]) < (.15 * self.W if len(self.fits) < 6 else max(.02 * self.W, 2.5 * (self.cell or 0)) * min(4, 1 + .5 * self.gone))]      # a shower of sparks can look like us
        if c:
            b = min(c, key=lambda b: abs(b[0] - guess[0]) + abs(b[1] - guess[1])); self.learn(b[0] - self.me[0], b[1] - self.me[1]) if not self.gone else None
            self.off = (b[0] - guess[0], b[1] - guess[1]); self.me, self.gone = b[:2], 0
        else: self.me = guess; self.gone += 1                                  # covered by something: trust the keys
        if self.gone > 10: self.me = None; self.size = self.home = None; self.cands = []; return False
        return True
    def alike(self, b): return abs(b[2] - self.size[0]) <= .3 * self.size[0] + 2 and abs(b[3] - self.size[1]) <= .3 * self.size[1] + 2
    def predict(self, at, pushes, before=()):
        """Where these pushes take us. If we coast, part of each push only shows during the next one."""
        x, y = at; s = self.cell or .02 * self.W; w, h = self.size
        pushes = [(px * (1 - self.late / s) + qx * self.late / s, py * (1 - self.late / s) + qy * self.late / s) for (px, py), (qx, qy) in zip(pushes, before)] if self.late else pushes
        for px, py in pushes: x = min(max(x + px * s, w / 2), self.W - w / 2); y = min(max(y + py * s, h / 2), self.H - h / 2)
        return x, y
    def learn(self, dx, dy):
        """Our speed, and how much of a push arrives late (momentum): a straight-line fit over the last pushes away from the walls."""
        (px, py), (qx, qy) = self.sent[-2], self.sent[-3]; w, h = self.size; x, y = self.me
        for d, p, q, room in ((dx, px, qx, min(x - w / 2, self.W - w / 2 - x)), (dy, py, qy, min(y - h / 2, self.H - h / 2 - y))):
            if (p or q) and room > abs(d) + 6: self.fits = (self.fits + [(p, q, d)])[-40:]
        f = np.array([t for t in self.fits if abs(t[0]) >= 2]).reshape(-1, 3)
        if len(f) < 1: return
        one = float(np.median(f[:, 2] / f[:, 0])); self.late = 0.0
        if len(self.fits) > 12:                                                # is a line with "the push before" much closer? Then we coast
            f = np.array(self.fits); two = np.linalg.solve(f[:, :2].T @ f[:, :2] + .5 * np.eye(2), f[:, :2].T @ f[:, 2]); miss = lambda a, b: float(np.median(np.abs(f[:, 2] - f[:, 0] * a - f[:, 1] * b)))
            if two[1] > .1 * two[0] > 0 and miss(*two) < .6 * miss(one, 0): one, self.late = float(two.sum()), float(two[1])
        if one > .002 * self.W: self.cell = float(np.clip(one, .004 * self.W, .12 * self.W))

    # --- how things come ---
    def pace(self, found):
        """Pixels a second at which things come down the picture (up if negative), from pairs of alike things in two pictures."""
        old, self.old = self.old, found; dt = self.eye.dt; H = self.H; d = self.bend()
        if d is not None:                                                      # the line's own bends came down this far: the surest measure
            self.v = d / dt if self.trust < 2 or abs(d / dt - self.v) > .2 * abs(self.v) else self.v + .5 * (d / dt - self.v); self.trust = 6; return
        if not old: return
        votes = []
        for kind, x, y, w, h in found:
            for kind2, x2, y2, w2, h2 in old:
                if kind != kind2 or abs(x - x2) > 3 or abs(w - w2) > 3: continue
                low, low2, top, top2 = y + h / 2, y2 + h2 / 2, y - h / 2, y2 - h2 / 2
                d = low - low2 if low < H - 2 else top - top2 if top2 > 2 else None      # something half in or out of the picture has only one true edge
                if d is not None and abs(d) > 2 and (abs(h - h2) <= 3 or top2 <= 2 or low2 >= H - 2 or low >= H - 2 or top <= 2): votes.append(d / dt)
        if not votes: return
        if self.trust >= 2:
            n = min(votes, key=lambda v: abs(v - self.v))
            if abs(n - self.v) < .25 * abs(self.v) + 20: self.v += .5 * (n - self.v); self.trust = min(6, self.trust + 1)
            else: self.trust -= 1
            return
        like = lambda v: sum(abs(v - u) < 30 for u in votes) + (abs(v - self.v) < 40 if self.v is not None else 0); n = max(votes, key=lambda v: (like(v), -abs(v)))
        self.trust = self.trust + 1 if self.v is not None and abs(n - self.v) < 40 or like(n) > 2 else 1; self.v = n
    def bend(self):
        """How far the shape of a winding line has moved down since the last picture, if that is clear."""
        now, was = self.line, self.line0; H = self.H
        if was is None or len(was) != H or np.std(now) < .01 * self.W: return None
        now, was = now[::3], was[::3]; n = len(now); far = int(.55 * n); cost = {}
        for d in range(-far, far + 1): cost[d] = float(np.abs(now[max(0, d):n + min(0, d)] - was[max(0, -d):n - max(0, d)]).mean())
        d = min(cost, key=lambda d: (cost[d], abs(d)))
        if d == 0 or abs(d) == far or cost[d] > max(1.5, .004 * self.W) or cost[d] > .3 * cost[0]: return None
        a, b, c = cost[d - 1], cost[d], cost[d + 1]; return 3 * (d + .5 * (a - c) / max(1e-6, a + c - 2 * b))
    def genuine(self, mask, last):
        """Keep only what was one step further up in the last picture, or has just come in at the edge."""
        if self.trust < 2 or last is None or last.shape != mask.shape: return mask
        d = self.v * self.eye.dt; M = np.float32([[1, 0, 0], [0, 1, d]]); was = cv2.warpAffine(cv2.dilate(last, np.ones((13, 9), np.uint8)), M, (self.W, self.H)); edge = int(abs(d)) + 8
        if d > 0: was[:edge] = 255
        else: was[-edge:] = 255
        return mask & was

    def step(self):
        e, b = self.eye, self.b; p = self.prog(); dt = e.dt
        if not self.look():                                                    # no line: a menu, or we have just died
            self.lost_line += 1; self.sent = (self.sent + [(0, 0)])[-8:]; self.why = "no line to follow"
            if self.lost_line > 1: self.fresh_after()
            self.missing += 1; self.lost = self.lost_line > 1
            if self.missing > 40 and self.missing % 50 > 5: return self.other.step()      # we never see one: play as if we knew nothing, and look again now and then
            return p.tap(b.start[0], 100, 100) if b.start and self.lost_line % 3 == 2 else p.hold((), 200)
        self.lost_line, self.lost = 0, False; self.missing = max(0, self.missing - 3)
        if self.line is not None and self.line.shape != self.centre.shape: self.fresh()
        self.line0, self.line = self.line, self.centre; fg, good, bad = self.things()
        # what never moves is scenery (a score, a border), except ourselves
        self.still = np.zeros(fg.shape, np.float32) if self.still is None or self.still.shape != fg.shape else self.still; cv2.accumulateWeighted((fg > 0).astype(np.float32), self.still, .15); self.still[self.still < .001] = 0
        found = self.find_me(fg, bad); fixed = (cv2.dilate(self.still, np.ones((9, 9))) > .7).astype(np.uint8) * 255
        if found:
            (x, y), (w, h) = self.me, self.size; r = np.s_[max(0, int(y - h / 2 - 2)):int(y + h / 2 + 3), max(0, int(x - w / 2 - 2)):int(x + w / 2 + 3)]; self.still[r] = 0
            good[r] = 0; bad[r] = 0
        good &= ~fixed; bad &= ~fixed; small = max(5, .013 * self.W)
        raw = [("g", *t) for t in boxes(good, small)] + [("b", *t) for t in boxes(bad, small)]; self.pace(raw)
        g1, b1 = self.genuine(good, getattr(self, "good0", None)), self.genuine(bad, getattr(self, "bad0", None)); self.good0, self.bad0 = good, bad
        self.blind = 0 if found else self.blind + 1
        if not found: return self.other.step() if self.blind > 40 and self.blind % 50 > 12 else self.wiggle(p)
        self.items = [b[1:] for b in raw if b[0] == "g" and g1[int(b[2] - b[4] / 2):int(b[2] + b[4] / 2) + 1, int(b[1] - b[3] / 2):int(b[1] + b[3] / 2) + 1].mean() > 128]; return self.drive(p, b1)
    def fresh_after(self):
        if self.me is not None or self.line is not None: self.fresh()

    def key(self, dx, dy):
        if self.turned: dx, dy = dy, dx
        return self.dirs.get("left" if dx < 0 else "right" if dx > 0 else "up" if dy < 0 else "down") if dx or dy else None
    def wiggle(self, p):
        """Push one way and back until something answers."""
        self.probe += 1; d = (0, 1, 0, 0, -1, 0)[self.probe % 6]; self.why = "finding myself"; self.sent = (self.sent + [(2 * d, 0)])[-8:]
        return p.hold(self.key(d, 0), 100).hold((), 100)

    # --- the plan ---
    def drive(self, p, bad):
        P, W, H = self.p, self.W, self.H; mw, mh = self.size; cell = self.cell or .02 * W; v = self.v if self.trust >= 2 else 0.0
        x, y = self.predict(self.me, [self.sent[-1], (0, 0)], [self.sent[-2], self.sent[-1]]) if self.late else self.predict(self.me, [self.sent[-1]])                          # where we are when this reply lands: the last one is still being played
        grid = lambda c, half, full: c + cell * np.arange(-min(AHEAD, int(max(0, c - half) // cell)), min(AHEAD, int(max(0, full - half - c) // cell)) + 1)      # every place we could get to
        xs, ys = grid(x, mw / 2, W), grid(y, mh / 2, H); i0, j0 = int(np.abs(xs - x).argmin()), int(np.abs(ys - y).argmin()); nx, ny = len(xs), len(ys); X, Y = np.clip(xs.round().astype(int), 0, W - 1), ys
        touch = cv2.dilate(bad, np.ones((max(1, int(mh) | 1), max(1, int(mw) | 1)), np.uint8)); close = cv2.dilate(touch, np.ones((13, 13), np.uint8))
        cost = np.vstack([.85 * (touch[:, X] > 0) + .15 * (close[:, X] > 0), np.zeros((1, nx))]).astype(np.float32)
        def at(M, rows): r = np.rint(rows).astype(int); r[(r < 0) | (r >= H)] = H; return M[r]
        thin = 2 * self.half < mw; reach = self.half + mw / 2 - 3 if thin else max(3.0, self.half - .25 * mw)
        gain, meet, hits = [], [], []
        for i in range(AHEAD):
            t = REPLY + i * STEP; hurt = sum(at(cost, Y - v * (t + f * STEP)) for f in (.17, .5, .83)) / 3
            mid = self.line[np.minimum(np.maximum(np.rint(Y - v * (t + STEP)), 0), H - 1).astype(int)]; d = np.abs(xs[None] - mid[:, None]); on = d < reach
            gain.append(P["follow_on"] * on + .1 * np.maximum(0, 1 - d / max(1, reach)) - P["follow_hit"] * hurt)
            hits.append((hurt, on)); K = np.zeros((ny, nx), np.float32)
            for ix, iy, iw, ih in self.items:
                a, z = sorted((iy + v * t, iy + v * (t + STEP))); K += ((Y > a - (mh + ih) / 2 + 2) & (Y < z + (mh + ih) / 2 - 2))[:, None] * (np.abs(xs - ix) < (mw + iw) / 2 - 2)[None]
            meet.append(K)
        prize = P["follow_item"] * (min(1.0, .05 + self.harm / P["follow_mend"]) if self.feeds else 1.0)
        far = np.maximum(0, d - reach) / cell; best = -(P["follow_on"] * far).astype(np.float32); ways = [(0, 0)] + [m for m in ((-1, 0), (1, 0), (0, -1), (0, 1)) if self.key(*m)]; plan = []
        ix, jy = np.arange(nx), np.arange(ny); to = [(np.clip(jy + my, 0, ny - 1), np.clip(ix + mx, 0, nx - 1)) for mx, my in ways]; ahead = np.sign(v) * (Y - H / 2)[:, None] / H * .1
        for i in range(AHEAD - 1, -1, -1):
            total = best + gain[i] + ahead; pick = np.zeros((ny, nx), np.int8); top = None; was = meet[i - 1] if i else np.zeros((ny, nx), np.float32)
            for n, (J, I) in enumerate(to):
                q = total[J][:, I] - (.03 if n else 0)
                if self.items: q = q + prize * np.maximum(0, meet[i][J][:, I] - was)
                if top is None: top = q
                else: m = q > top; pick[m] = n; top = np.where(m, q, top)
            best = top; plan.append(pick)
        plan.reverse(); todo = []
        for i in range(round(REPLY / STEP)):
            m = ways[plan[i][j0, i0]]; todo.append(m); was = meet[i - 1][j0, i0] if i else 0; i0, j0 = min(max(i0 + m[0], 0), nx - 1), min(max(j0 + m[1], 0), ny - 1)
            self.harm = max(0.0, self.harm + STEP * (float(hits[i][0][j0, i0]) + .2 * (not hits[i][1][j0, i0])) - P["follow_mend"] * max(0, float(meet[i][j0, i0] - was)))      # what this will cost or mend
        self.sent = (self.sent + [(sum(m[0] for m in todo), sum(m[1] for m in todo))])[-8:]
        self.why = f"speed {v:.0f}, mine {cell / STEP:.0f}, off by {self.me[0] - self.line[int(np.clip(self.me[1], 0, H - 1))]:+.0f}, {len(self.items)} good, harm {self.harm:.1f}" + (", hidden" if self.gone else "") + (f", coasting {self.late / cell:.2f}" if self.late else "")
        for m in todo: p.hold(self.key(*m), 50)
        return p.hold((), 50)                                                  # let go if the next reply is late
