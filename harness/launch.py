"""Aim, choose the power, let go: mini golf, slingshots, cannons, basketball shots.

Nothing is known in advance about the size of a pixel, gravity or friction. A shot is a direction and a pull (drag length or hold
time). The first shots show what a pull does; every flight is fitted with a small physical model, and the next shot is planned with it.
What we shoot with and what we shoot at are guesses from looks, corrected by what happens."""
import math, re
import cv2, numpy as np
from skills import Skill

WORDS = {"white": (245, 245, 245), "black": (20, 20, 20), "red": (40, 40, 220), "green": (60, 180, 60), "blue": (220, 90, 40), "yellow": (50, 220, 240), "orange": (30, 140, 240), "pink": (180, 120, 250), "purple": (170, 60, 140), "brown": (40, 80, 130), "grey": (128, 128, 128), "gray": (128, 128, 128)}
def top(d): b, g, r = cv2.split(d); return cv2.max(cv2.max(b, g), r)          # the largest of the three colour differences
def near_colour(img, c, tol): c = np.asarray(c, float); return cv2.inRange(img, np.clip(c - tol, 0, 255), np.clip(c + tol, 0, 255)) // 255
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi

class Part:
    """Something in the picture that could be the ball or a target. flat: one plain colour inside an outline; otherwise a whole figure."""
    __slots__ = ("x", "y", "w", "h", "col", "flat", "round", "text", "edge", "area")
    def __init__(s, x, y, w, h, col, flat, round_): s.x, s.y, s.w, s.h, s.col, s.flat, s.round, s.text, s.edge, s.area = x, y, w, h, col, flat, round_, 0, 0.0, w * h
    @property
    def r(s): return math.sqrt(s.w * s.h) / 2
    def like(s, o):
        """0 to 1: could this be another one of those?"""
        if s.flat != o.flat: return 0.0
        d = (math.log(s.w / o.w) ** 2 + math.log(s.h / o.h) ** 2) / .12 + sum((float(a) - float(b)) ** 2 for a, b in zip(s.col, o.col)) / 2400
        return math.exp(-d)

def parts(full):
    H, W = full.shape[:2]; k = max(1.0, W / 1000); im = cv2.resize(full, (round(W / k), round(H / k)), interpolation=cv2.INTER_AREA) if k > 1 else full; out = []
    g = top(cv2.morphologyEx(im, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))); n, lab, st, ce = cv2.connectedComponentsWithStats((g < 34).astype(np.uint8), connectivity=4)
    size = im.shape[0] * im.shape[1]; keep = [i for i in np.argsort(-st[:, 4])[:400] if 12 <= st[i, 4] < .02 * size and i]
    for i in keep:
        x, y, w, h, a = (int(v) for v in st[i]); cx, cy = ce[i]
        if max(w, h) > 5 * min(w, h): continue
        m = lab[y:y + h, x:x + w] == i; c = im[y:y + h, x:x + w][m]; fill = a / (w * h); like_disc = max(0.0, 1 - abs(fill - .785) * 5) * min(w, h) / max(w, h)
        mid = im[min(int(cy), im.shape[0] - 1), min(int(cx), im.shape[1] - 1)]
        out.append(Part(cx * k, cy * k, (w + 2) * k, (h + 2) * k, tuple(int(v) for v in np.median(c, 0)) if a < 4000 else tuple(int(v) for v in mid), True, like_disc)); out[-1].area = a * k * k
    for wide, part in ((320, 9), (160, 2.6)):                                                          # whole figures: what stands out from its surroundings, small things and then large ones
        s = max(1.0, W / wide); sm = cv2.resize(full, (round(W / s), round(H / s)), interpolation=cv2.INTER_AREA); far = top(cv2.absdiff(sm, cv2.medianBlur(sm, 2 * int(min(sm.shape[:2]) / part) + 1))) > 26
        n, lab, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(far.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8)
        for i in np.argsort(-st[:, 4])[:60]:
            x, y, w, h, a = (int(v) for v in st[i])
            if not i or a < 6 or a > .06 * lab.size or max(w, h) > 5 * min(w, h): continue
            twin = [q for q in out if not q.flat and abs(q.x - (x + w / 2) * s) + abs(q.y - (y + h / 2) * s) < 6 * s and .7 < q.w / (w * s) < 1.4]; disc = max(0.0, 1 - abs(a / (w * h) - .785) * 5) * (min(w, h) / max(w, h)) ** 2
            if twin and disc < twin[0].round + .2: continue
            for q in twin: out.remove(q)
            c = np.median(sm[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i], 0); out.append(Part((x + w / 2) * s, (y + h / 2) * s, w * s, h * s, tuple(int(v) for v in c), False, disc))
    for p in out:
        p.text = sum(1 for q in out if q is not p and q.flat == p.flat and abs(q.y - p.y) < .5 * p.h and .5 < q.h / p.h < 2 and abs(q.x - p.x) < 2.2 * max(p.w, q.w)) if p.h < .06 * H else 0
        p.edge = float(p.y < .09 * H or p.x - p.w / 2 < .012 * W or p.x + p.w / 2 > .988 * W or p.y + p.h / 2 > H - .012 * W)
    return out

class Launch(Skill):
    name = "launch"; own_start = True
    def __init__(self, a):
        super().__init__(a); low = self.b.text.lower(); self.low = low
        self.how = "drag" if re.search(r"\bdrag|\bpull", low) or not re.search(r"\bhold", low) else "mouse" if re.search(r"mouse (?:to )?aims?\b|aim with the mouse|move the mouse|point", low) else "keys" if self.b.dirs else "mouse"
        self.golf = bool(re.search(r"\bgolf|\bputt|\bpool\b|billiard|\bcurling|from above", low)) and not re.search(r"\bhills?\b|\bgravity|\bfl(?:y|ight)\b|\bjump", low)
        self.sign = 1 if self.how != "drag" or re.search(r"drag (?:toward|in the direction)", low) else -1; self.sure = 0          # does the ball fly with the drag, or against it?
        self.tap = bool(re.search(r"(?:click|tap) (?:\w+ )?to (?:try again|continue|go on)|after a (?:launch|shot|throw), click", low)); self.taps = [0, 0]
        self.speeds = []; self.turn = []; self.acc = []; self.drags = []; self.good, self.bad, self.ball_like = [], [], []          # what the flights taught us
        self.phase, self.ball, self.fails, self.duds, self.blocked, self.nudge = "look", None, 0, {}, [], (0.0, 0.0)
        self.turns, self.anywhere, self.shots, self.quiet, self.since, self.tried, self.phi, self.rate = False, None, 0, 0, 0.0, [], None, None; self.pressed = {}; self.targets = []; self.path = []; self.wall, self.done, self.soft, self.seen_long, self.floors, self.wall_cols, self.path_new = None, [], 0.0, 0, [], [], False; self.often = None; self.need_tap, self.story, self.film = True, "", []; self.intro = 5 if not self.tap and any(re.search(r"\b(?:click|press|tap|hit)\b.*\b(?:ok|start|play|begin)\b", c) and not re.search(r"\b(?:again|after)\b", c) for c in re.split(r"[.;]", low)) else 0; self.intro_img = None; self.scene = 0; self.grip, self.flown, self.raw = (0.0, 0.0), [], (0, 0); self.lag, self.lags, self.lag_cost = 0.0, (0.0, .02, .04, .06, .08, .1), np.array([0, 4, 6, 8, 12, 16.0]); self.home, self.absent, self.good_button, self.last_button = None, 0, None, None; self.last_parts, self.hops, self.found, self.claim, self.sure = [], [], False, None, []; self.hover, self.menus, self.menu_helps, self.result0 = None, 0, False, ""; self.boxes, self.result = 0, ""; self.told = self.golf or bool(re.search(r"\bhills?\b|\bgravity|\bfl(?:y|ies|ight)\b|\bjump|\bwind\b|\bthrow|\bcannon|slingshot|catapult|\bhoop|basket", low)); self.gusts = 0; self.sizes = []; self.portrait, self.fr, self.goal, self.sunk, self.lay = None, None, None, None, None; self.stone, self.rescue, self.spot, self.putts, self.base, self.tapped = 0, 0, None, 0, None, None; self.fresh, self.tone, self.fading = [], 0.0, 0; self.scenery, self.there, self.idle = False, False, 0; self.windy = bool(re.search(r'\bwind', low)); self.carry, self.org = [], (0.0, 0.0)      # does the ball come along with the mouse and start from where we let go?

    # ---- the loop: look, shoot, watch, learn
    def step(self):
        e, t = self.eye, self.eye.t; self.alive = t
        moved = e.diff > 18                                                                          # windmills and waving flags never stop: places that move again and again do not count
        if self.often is None or self.often.shape != moved.shape: self.often, self.lately, self.steady, self.last_moved = np.zeros(moved.shape, np.float32), np.zeros(moved.shape, np.float32), np.zeros(moved.shape, np.float32), np.full(moved.shape, -9, np.float32)
        again = (moved & (t - self.last_moved > .5)).astype(np.float32)
        if self.phase == "watch": self.lately += again; again = np.where(self.lately == 2, 2 * again, 0)      # our own shot passes a place once; a windmill comes back
        else: self.lately = np.zeros(moved.shape, np.float32)
        self.often = .985 * self.often + again;  self.last_moved[moved] = t; self.steady = .8 * self.steady + .2 * moved; self.rest = cv2.dilate(((self.often > 1.7) | (self.steady > .5)).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        self.quiet = 0 if int((moved & self.rest).sum()) > 5 else self.quiet + 1
        if self.phase == "watch":
            done = self.watch(t)
            if not done: return None
            self.learn(); self.phase, self.since, self.need_tap = "look", t, True; self.story = (self.story + ("F" if self.fails else "S"))[-7:]; self.tap |= self.story.endswith("SFSFSFS")
        if self.hover is not None: return self.menu()
        if self.intro and self.quiet >= 1:                                                            # the brief speaks of screens to click through first
            same = self.intro_img is not None and self.intro_img.shape == e.gray.shape and float((cv2.absdiff(self.intro_img, e.gray) > 25).mean()) < .12; self.intro = 0 if same else self.intro - 1; self.intro_img = e.gray.copy()
            if self.intro: return self.start_screen()
        if self.quiet < 2 and t - self.since < (6 if self.golf else 3.5): self.why = f"waiting for things to stop"; return None
        if self.stone >= 4 or self.fails >= 14 and self.fails % 5 == 0:                                                  # nothing works any more: the keys that games restart with
            ks = self.b.start + ["r", "Backspace", "Enter"]; k = ks[self.rescue % len(ks)]; self.rescue += 1; self.fails += 1; self.ball_like, self.ball, self.home, self.duds, self.portrait, self.carry = [], None, None, {}, None, []; self.stone = 0 if self.rescue % len(ks) == 0 else 3; self.boxes = 0; self.since, self.quiet = t, 0; self.why = f"stuck: trying {k}"; p = self.prog().tap(k, 100, 700); p.commit = True; return p
        if self.fails >= 3 and self.fails % 4 == 3 or self.fails == 1 and self.menu_helps and self.result0 == "hit": return self.menu()
        if self.tap and self.need_tap: self.need_tap = False; self.since = t; self.quiet = 0; self.why = "a click to go on"; p = self.prog().click(*(self.ball or (e.W / 2, .6 * e.H))).hold((), 200); p.commit = True; return p
        return self.shoot(t)

    # ---- what is in the picture
    def look(self):
        e = self.eye; W, H = e.W, e.H; ps = parts(e.full); low = self.low; self.parts = ps
        hint = next((WORDS[m[1]] for m in re.finditer(r"\b(\w+) (?:\w+ ?)?(?:ball|bomb|stone|arrow|puck|dart)\b", low) if m[1] in WORDS), None)
        if hint is None: hint = (40, 115, 235) if re.search(r"\bbasketball|\bhoop", low) else (245, 245, 245) if self.golf else None
        m = re.search(r"\byour?\b[^.;]*\bon the (left|right)\b", low); side = m[1] if m else None
        named = self.golf or re.search(r"\b(?:ball|bomb|stone|rock|arrow|puck|dart|disc|basketball|cannonball|shot)s?\b", low)      # otherwise it is a figure: large, with many colours
        def ball(p):
            if p.r > (.09 if p.flat else .17) * min(W, H): return -9
            s = 1.2 * p.round + (.4 if p.flat else .3 * (p.round > .6)) + (0 if self.golf else .4 * p.y / H) + .5 * min(1, p.r / (.006 * W)) - .5 * min(2, p.text) - .7 * p.edge + max([2 * p.like(q) for q in self.ball_like], default=0) + sum(p.col) / 2500
            if not named: x, y, r = int(p.x / e.k), int(p.y / e.k), int(p.r / e.k) + 1; box = e.img[max(0, y - r):y + r, max(0, x - r):x + r]; s += (0 if p.flat else 1.0) * min(1.0, p.r / (.02 * W)) + min(1.0, float(box.std(axis=(0, 1)).mean()) / 60) if box.size and p.y > .1 * H else -1
            if not self.golf: s += (1.0 if side else .25) * ((p.x < W / 2) == (side != "right"))
            if (n := sum(1 for q in ps if p.like(q) > .4)) > 3: s -= .7 if self.ball_like or n < 5 else 1.4                          # one of many: a window, a letter, a tile
            if self.golf and len(self.sizes) > 2: s -= 1.5 * min(2, abs(math.log(p.r / float(np.median(self.sizes)))))      # seen from above it always has the same size
            if hint: s += (1.6 if self.golf else .8) * math.exp(-sum((a - b) ** 2 for a, b in zip(p.col, hint)) / 9000)
            if self.ball: s += 2.2 * math.exp(-((p.x - self.ball[0]) ** 2 + (p.y - self.ball[1]) ** 2) / (2 * p.r + .02 * W) ** 2)
            return s - .8 * self.duds.get((round(p.x / 16), round(p.y / 16)), 0)
        near = [p for p in ps if math.hypot(p.x - self.home[0], p.y - self.home[1]) < .15 * W] if self.home and not self.golf else ps      # where it flew from last time; somewhere else it may be an opponent's
        best = max(near, key=ball, default=None); known = self.ball
        if best is None or known and ball(best) < 2 and not self.golf and self.shots: self.at = known or (.5 * W if self.golf else .2 * W, .75 * H); self.r = getattr(self, "r", .01 * W)
        else: self.at = (best.x, best.y); self.r = best.r; self.me = best
        if known and self.home and not self.golf and self.ball_like and math.hypot(self.at[0] - known[0], self.at[1] - known[1]) > 3 * self.r + .01 * W and not (best and max(best.like(q) for q in self.ball_like) > .6): self.at, self.me = known, None
        if self.last_parts:                                                                          # what stands somewhere else after every shot is what we are meant to hit; the scenery stays
            for p in ps:
                if p.r > .01 * W and not p.edge and not p.text and math.hypot(p.x - self.at[0], p.y - self.at[1]) > 3 * self.r + p.r:
                    twins = [math.hypot(p.x - q.x, p.y - q.y) for q in self.last_parts if p.like(q) > .4]
                    if twins and min(twins) > .03 * W + p.r and sum(p.like(q) > .4 for q in ps) < 3: self.hops = [q for q in self.hops if q.like(p) < .5][-5:] + [p]
        self.last_parts = ps if not self.golf else []
        self.gone = bool(self.ball_like) and max([(p.round if max(q.round for q in self.ball_like) > .5 else 1.0) * max(p.like(q) for q in self.ball_like) for p in ps if math.hypot(p.x - self.at[0], p.y - self.at[1]) < 2 * self.r], default=0) < .15
        if self.claim is not None and not self.gone and not self.box(e):                                                                   # a thing we hit does not stand there unchanged afterwards
            c, shot = self.claim; self.claim = None; other = self.before.shape == e.img.shape and float((top(cv2.absdiff(e.img, self.before)) > 30).mean()) > .2      # a new scene: it may stand at the same place there
            if not other and any(p.like(c) > .5 and math.hypot(p.x - c.x, p.y - c.y) < .3 * c.r + 4 for p in ps): self.good = [q for q in self.good if q.like(c) < .3]; self.bad = (self.bad + [c])[-12:]; self.done = (self.done + [shot])[-12:]
            else: self.sure = [q for q in self.sure if q.like(c) < .5][-5:] + [c]
        m = re.search(r"(?:target|enem\w+|opponent|hit|other)\b[^.;]*\bon the (left|right)\b", low); right = m[1] if m else {"left": "right", "right": "left"}.get(side); self.targets = []
        ours = [p for p in ps if not self.golf and 2 * self.r < p.r and math.hypot(p.x - self.at[0], p.y - self.at[1]) < p.r + 6 * self.r]          # who is throwing? someone just like that further away is the opponent
        for p in ps:
            far = math.hypot(p.x - self.at[0], p.y - self.at[1])
            if far < min(3 * self.r, max(self.r, .06 * W)) + p.r + (0 if self.golf else .05 * W) or p.r > .12 * min(W, H) or p.r < min(.7 * self.r, .012 * W) and not self.good: continue
            if not self.golf and named and self.ball_like and max(p.like(q) for q in self.ball_like) > .4: continue      # another ball
            s = (.9 * p.round if p.flat else .0 if self.golf else .55) - .5 * min(2, p.text) - .6 * p.edge + .4 * min(1, p.r / (.012 * W))
            if self.golf and p.flat: s += .8 * (1.1 < p.r / self.r < 4.5) * (p.round > .5)
            if p.flat and not self.golf and p.r > .012 * W: s += .5 * min(1.0, p.area / (float(near_colour(e.img, p.col, 10).sum()) * e.k * e.k + 1))      # a colour of its own
            if any(p.like(q) > .35 and far > .2 * W for q in ours): s += .9
            s += max([1.1 * p.like(q) for q in self.hops], default=0)
            if right: s += .5 * ((p.x > W / 2) == (right == "right"))
            s += max([3.5 * p.like(q) for q in self.good], default=0) - .6 * min(4, sum(p.like(q) for q in self.bad)); same = sum(1 for q in ps if q is not p and p.like(q) > .4)
            if same > 5 and not self.good: s -= .5
            self.targets.append((s, p))
        known = self.sure
        if known and not self.golf and not any(p.like(q) > .3 for _, p in self.targets for q in known): self.targets = []           # what we are after is not in the picture
        self.targets = sorted(self.targets, key=lambda q: -q[0])[:14]; peak = self.targets[0][0] if self.targets else 0
        self.targets = [(math.exp(2.5 * (s - peak)), p) for s, p in self.targets if s > peak - 1.4]

    # ---- the model: pull -> speed, direction of the pull -> direction of flight, then gravity or friction
    def tops(self): return {"drag": (.6 if self.golf else .42) * min(self.eye.W, self.eye.H), "mouse": 1500, "keys": 1500}[self.how]
    def speed(self, m):
        """Speed (pixels a second) for each pull in the array m: a straight line that may stop rising at some point."""
        m = np.asarray(m, float)
        if not self.speeds: return m * (2.2 if self.golf else 4.5) * (1 if self.how == "drag" else .3)
        a, b, top = self.curve; return np.minimum(a + b * m, top)
    def fit_speed(self):
        """Weighted by how much of each flight was seen. A plain proportion, unless an offset or a limit explains the flights much better."""
        x, y, w = np.array(self.speeds[-24:], float).T; w = np.minimum(w, 8) ** 2; w = w / w.sum(); found = []
        def slope(x, y, w): q = y / x; o = np.argsort(q); return float(q[o][min(len(q) - 1, int(np.searchsorted(np.cumsum(w[o]), .5 * w.sum())))])
        def err(a, b, top): e = np.abs(np.minimum(a + b * x, top) - y) / y; return float((w * np.minimum(e, .2)).sum())
        found.append((err(0, slope(x, y, w), 1e9), (0.0, slope(x, y, w), 1e9)))
        for top in np.unique(y.round(-1)):
            use = y < top * .97
            if use.any() and len(y) - use.sum() > 1 and np.ptp(x[~use]) > .1 * x.max(): b = slope(x[use], y[use], w[use]); found.append((err(0, b, top) + .03, (0.0, b, float(top))))
        if len(x) > 1 and np.ptp(x) > .25 * x.max():
            v = w
            for _ in range(3 if len(x) > 3 else 1):                                                  # straight line, each time without the worst ones
                line = np.polyfit(x, y, 1, w=np.sqrt(v)); v = w * (np.abs(np.polyval(line, x) - y) < .15 * y)
                if (v > 0).sum() < 4: break
            b, a = (float(q) for q in line)
            if b > 0 and a > 0: found.append((err(a, b, 1e9) + (.02 if len(x) > 3 else .05), (a, b, 1e9)))
        self.curve = min(found)[1]
    def fit_pull(self):
        """Where is the pull measured from? Usually from where we press, sometimes from a fixed point of the figure: the one that makes all flights follow the line of the pull."""
        F = np.array(self.flown, float); L = F[F[:, 4] > 1]
        if self.how == "drag" and not self.golf and len(L) > 4 and np.ptp(np.unwrap(L[:, 2])) > .12:
            g = np.arange(-5, 6) * .012 * self.eye.W; cx, cy = np.meshgrid(g, g); e = wrap(L[:, 2] - np.arctan2(L[:, 1] - cy[..., None], L[:, 0] - cx[..., None])); e = np.minimum(np.abs(e), math.pi - np.abs(e)); cost = np.minimum(e * e, .06).mean(-1) + 3e-4 * (cx ** 2 + cy ** 2) / g[-1] ** 2
            i = np.unravel_index(cost.argmin(), cost.shape); self.grip = (float(cx[i]), float(cy[i])) if cost[i] < .2 * cost[5, 5] and cost[5, 5] > 4e-3 and math.hypot(cx[i], cy[i]) < .35 * float(np.median(np.hypot(L[:, 0], L[:, 1]))) else (0.0, 0.0)
        x, y = F[:, 0] - self.grip[0], F[:, 1] - self.grip[1]; self.speeds = [(float(a), v, l) for a, v, l in zip(np.hypot(x, y), F[:, 3], F[:, 4])]; self.turn = [float(wrap(f - q)) for f, q in zip(F[:, 2], np.arctan2(y, x))]; self.fit_speed()
    def off(self):
        """How the flight is turned against the pull."""
        base = 0.0 if self.sign > 0 else math.pi
        if not self.turn: return base
        c = np.array(self.turn[-9:]); m = math.atan2(np.median(np.sin(c)), np.median(np.cos(c))); return next((q for q in (0.0, math.pi) if abs(wrap(m - q)) < (.12 if self.seen_long > 3 else .6)), m)      # nearly always exactly with it or against it
    def grav(self):
        """Gravity stays the same; wind may change from one round to the next."""
        if not self.acc: return 0.0, 1.0 * self.eye.H
        A = np.array(self.acc[-24:]); W = np.minimum(A[:, 3], 8) ** 2; now = A[:, 2] == self.scene
        def mid(v, w): o = np.argsort(v); return float(v[o][int(np.searchsorted(np.cumsum(w[o]), .5 * w.sum()))])
        gy = mid(A[-12:, 1], W[-12:]); rounds = [mid(A[A[:, 2] == q][:, 0], W[A[:, 2] == q]) for q in np.unique(A[:, 2])]
        return 0.0 if not self.windy else mid(A[now][-7:, 0], W[now][-7:]) if now.any() else float(np.median(rounds)) if max(rounds) - min(rounds) < .12 * abs(gy) and (len(rounds) > 1 or abs(rounds[0]) < .12 * abs(gy)) else 0.0, gy
    def carried(self): return float(np.median(self.carry[-5:])) if self.carry and not self.golf else 0.0
    def drag_k(self): return float(np.median(self.drags[-9:])) if self.drags else 1.0

    # ---- planning
    def pulls(self):
        lo = .03 * min(self.eye.W, self.eye.H) + 6 if self.how == "drag" else 100; hi = self.tops(); return np.linspace(lo, hi, 26) if self.how == "drag" else np.arange(lo, hi + 1, 50)
    def room(self, ang, m):
        """Can the mouse go that far in that direction (of flight) without leaving the window?"""
        if self.how != "drag" or self.anywhere: return np.ones(np.broadcast(ang, m).shape)
        u = ang - self.off(); x, y = self.at[0] + self.grip[0] + m * np.cos(u), self.at[1] + self.grip[1] + m * np.sin(u); return np.where((x > 3) & (y > 3) & (x < self.eye.W - 4) & (y < self.eye.H - 4), 1.0, .7 if self.anywhere is None else 0.0)
    def plan_flight(self):
        e = self.eye; W, H = e.W, e.H; gx, gy = self.grav(); x0, y0 = self.at; m = self.pulls(); v = self.speed(m); T = np.arange(1, 71) * .06; bx, by = self.nudge
        if not self.targets:                                                                        # nothing to aim at: try the distance
            a = math.radians(-self.rng.uniform(35, 55)) if x0 < .5 * W else math.radians(-180 + self.rng.uniform(35, 55)); f = self.room(a, m); return a, float(self.rng.choice([q for q, o in zip(m[len(m) // 3:], f[len(m) // 3:]) if o > .5] or [m[0]]))
        solid = self.wall
        if self.blocked:
            solid = np.zeros(e.img.shape[:2], np.uint8) if solid is None else solid.copy()
            for cx, cy, cr in self.blocked: cv2.circle(solid, (int(cx / e.k), int(cy / e.k)), int(cr / e.k), 1, -1)
        near = .05 if self.seen_long < 4 else .01; lob = .25 if not self.wall_cols and self.seen_long < 4 else .1          # something may stand in the way that we do not know yet: rather over it
        def score(A, M, V, T=T, force=False):
            c = self.carried(); sx, sy = x0 + c * (self.grip[0] + M * np.cos(A - self.off())), y0 + c * (self.grip[1] + M * np.sin(A - self.off()))
            X = sx[..., None] + V[..., None] * np.cos(A)[..., None] * T + gx * T * T / 2; Y = sy[..., None] + V[..., None] * np.sin(A)[..., None] * T + gy * T * T / 2
            dead = (Y > H) | (X < -.3 * W) | (X > 1.3 * W); on = ~dead & (Y > 0) & (X >= 0) & (X < W)
            if solid is not None: q = solid[np.clip((Y / e.k).astype(int), 0, solid.shape[0] - 1), np.clip((X / e.k).astype(int), 0, solid.shape[1] - 1)]; into = on & (q > 0); dead |= into & (not force)
            alive = np.cumsum(dead, -1) == 0; tot = np.zeros(A.shape); dx, dy = np.diff(X, axis=-1, prepend=sx[..., None]), np.diff(Y, axis=-1, prepend=sy[..., None]); L2 = dx * dx + dy * dy + 1e-6
            for w, p in self.targets[:7]:
                px, py = p.x - bx - X, p.y - by - Y; f = np.clip(-(px * dx + py * dy) / L2, 0, 1); d = np.hypot(px + f * dx, py + f * dy); d = np.where(alive, d, 1e4); near_i = d.argmin(-1) if force else None; d = d.min(-1); R = .5 * p.r + .5 * min(self.r, self.fr or 1e9) + 2
                part = w * (np.exp(-(d / R) ** 2 / 2) + .02 * np.exp(-d / (.25 * W)))
                if force and solid is not None: part = part * (1.0001 - np.take_along_axis(np.cumsum(into, -1), near_i[..., None], -1)[..., 0] / (near_i + 1)) ** 2      # through as little wall as possible
                tot += part
            for a1, m1 in self.done: tot = tot * (1 - .995 * np.exp(-((A - a1) / near) ** 2 - ((M - m1) / (near * m[-1])) ** 2))
            tot = tot * np.where((Y < 0).any(-1), .45 if self.seen_long < 4 else .85, 1.0)                                           # out of sight we learn nothing
            return tot * (1 - lob * np.abs(np.abs(wrap(A + math.pi / 2)) / (math.pi / 4) - 1) + 1e-4 * np.minimum(1, M / m[-1]))
        ang = np.radians(np.arange(-178, 60, 4.0)); A, M = np.meshgrid(ang, m, indexing="ij"); V = np.broadcast_to(v, A.shape); S = self.room(A, M) * score(A, M, V)
        
        force = solid is not None and S.max() < .06
        if force: S = self.room(A, M) * score(A, M, V, force=True)
        i, j = np.unravel_index(S.argmax(), S.shape); a, mm = ang[i], m[j]; da, dm = math.radians(4), m[1] - m[0]
        for _ in range(3):
            aa = a + np.linspace(-1, 1, 13) * da; mg = np.clip(mm + np.linspace(-1, 1, 9) * dm, m[0], m[-1])
            A, M = np.meshgrid(aa, mg, indexing="ij"); S = self.room(A, M) * score(A, M, self.speed(M), np.arange(1, 121) * .035, force); i, j = np.unravel_index(S.argmax(), S.shape); a, mm = aa[i], mg[j]; da /= 4; dm /= 3
        if self.how == "drag":                                                               # the mouse stops on whole pixels: which of those near the end is best?
            o = self.off(); gx_, gy_ = self.grip; dx, dy = np.meshgrid(np.round(mm * np.cos(a - o) + gx_) + np.arange(-2, 3) - gx_, np.round(mm * np.sin(a - o) + gy_) + np.arange(-2, 3) - gy_); A, M = np.arctan2(dy, dx) + o, np.hypot(dx, dy); i = np.unravel_index(score(A, M, self.speed(M), np.arange(1, 121) * .035, force).argmax(), A.shape); a, mm = A[i], M[i]
        return float(a), float(mm)

    def ground(self):
        """Seen from above: where can the ball roll? The colours around it and those it has rolled over are floor."""
        e = self.eye; img = e.img.astype(np.int16); k = e.k; h, w = img.shape[:2]; bx, by, r = self.at[0] / k, self.at[1] / k, max(2.0, self.r / k); cols = []
        for i in range(24):
            for f in (2.2, 3.2, 5): x, y = int(bx + f * r * math.cos(i * .262)), int(by + f * r * math.sin(i * .262)); cols += [img[y, x]] if 0 <= x < w and 0 <= y < h else []
        keep = []
        for c in cols:
            for q in keep:
                if np.abs(q[0] - c).max() < 14: q[1] += 1; break
            else: keep.append([c, 1])
        floor = [c for c, n in keep if n >= 6] or [keep[0][0]] if keep else []; free = np.zeros((h, w), np.uint8)
        for q in self.path: x, y = int(q[0] / k), int(q[1] / k); floor += [img[y, x]] if 0 <= x < w and 0 <= y < h and np.hypot(q[0] - self.at[0], q[1] - self.at[1]) > 3 * self.r and len(floor) < 30 else []
        def broad_(c): return any(np.abs(c - o).max() < 9 for o in self.floors) or float(cv2.erode(near_colour(e.img, c, 17), np.ones((7, 7), np.uint8)).mean()) > .002      # the thin line of a wall is no floor, even if the ball once lay on it
        floor = [c for i, c in enumerate(floor) if broad_(c)] or floor[:1]
        for c in floor: self.floors = ([] if any(np.abs(c - o).max() < 9 for o in self.floors) else [c]) + self.floors
        self.floors = self.floors[:7]
        for c in floor + self.floors: free |= near_colour(e.img, c, 17)
        cv2.circle(free, (round(bx), round(by)), int(1.5 * r + 4), 1, -1)
        for wt, p in self.targets[:3]: cv2.circle(free, (round(p.x / k), round(p.y / k)), int(1.3 * p.r / k + 4), 1, -1)
        # a thin line or an outlined area is a wall to bounce off; a broad plain area without an outline is water, sand or a drop
        solid = 1 - free; n, lab, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8); solid = np.where(st[:, 4][lab] < 8, 0, solid).astype(np.uint8)      # specks are no walls: crossing grid lines, blades of grass
        plain = solid & (top(cv2.morphologyEx(e.img, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))) < 40).astype(np.uint8); n = int(max(7, 3 * r)); broad = cv2.dilate(cv2.morphologyEx(plain, cv2.MORPH_OPEN, np.ones((n, n), np.uint8)), np.ones((3, 3), np.uint8)) & solid
        return cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1,) * 2)), solid + broad

    def plan_roll(self):
        e = self.eye; k = e.k; solid, kind = self.ground(); h, w = solid.shape; cv2.circle(solid, (round(self.at[0] / k), round(self.at[1] / k)), int(self.r / k + 2), 0, -1)
        fric = self.drag_k(); m = self.pulls(); reach = self.speed(m) / fric / k; far = float(reach.max()); goal = self.targets[0][1] if self.targets else None
        if goal is None: return self.rng.uniform(-math.pi, math.pi), float(m[len(m) // 3])
        near = self.goal and math.hypot(self.goal[0] - goal.x, self.goal[1] - goal.y) < 6; self.putts = self.putts + 1 if near else 1; self.doubt = np.array([self.rng.uniform(0, 4) for _ in m])      # the longer it takes, the more we vary
        gx, gy = (goal.x - self.nudge[0]) / k, (goal.y - self.nudge[1]) / k; gr = max(1.5, .8 * goal.r / k); cv2.circle(solid, (round(gx), round(gy)), int(gr + 2), 0, -1)
        # how far is every place from the hole, going around walls
        q = 4; sm = cv2.resize(solid.astype(np.float32), (w // q, h // q), interpolation=cv2.INTER_AREA) > .4; dist = np.full(sm.shape, 1e4, np.float32); gy0, gx0 = min(sm.shape[0] - 1, int(gy / q)), min(sm.shape[1] - 1, int(gx / q)); seen = np.zeros(sm.shape, np.uint8); seen[gy0, gx0] = 1; open_ = (~sm).astype(np.uint8); cross, box = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), np.ones((3, 3), np.uint8)
        for i in range(400):
            new = cv2.dilate(seen, box if i % 5 in (1, 3) else cross) & open_; fresh = new > seen
            if not fresh.any(): break
            dist[fresh] = i + 1; seen = new
        def roll(ang):
            n = len(ang); x, y = np.full(n, self.at[0] / k), np.full(n, self.at[1] / k); vx, vy = np.cos(ang), np.sin(ang); st = 2.0; N = int(min(far, 2.2 * (w + h)) / st) + 1; PX, PY, B, D = np.empty((N, n)), np.empty((N, n)), np.empty((N, n)), np.empty((N, n), bool); b = np.zeros(n); dead = np.zeros(n, bool)
            pick = lambda g, x, y: g[np.clip(y.astype(int), 0, h - 1), np.clip(x.astype(int), 0, w - 1)]; at = lambda g, x, y: pick(g, x, y) > 0; rr = self.r / k
            def first_met(x, y, vx, vy):
                out = np.zeros(len(x), np.uint8)
                for o in (0, .5 * rr, rr, rr + 1, rr + 2): out = np.where(out == 0, pick(kind, x + o * vx, y + o * vy), out)
                return out
            for i in range(N):
                nx, ny = x + vx * st, y + vy * st; hit = at(solid, nx, ny) | (nx < 0) | (ny < 0) | (nx >= w) | (ny >= h); 
                if hit.any():
                    w_ = np.flatnonzero(hit); into = np.zeros(n, bool); into[w_] = first_met(nx[w_], ny[w_], vx[w_], vy[w_]) == 2; dead |= into; hit &= ~into & ~dead
                    hx, hy = at(solid, nx, y), at(solid, x, ny); both = hx == hy; fx, fy = hit & (hx | both), hit & (hy | both); vx = np.where(fx, -vx, vx); vy = np.where(fy, -vy, vy); b += hit; nx, ny = np.where(hit, x, nx), np.where(hit, y, ny)
                x, y = np.where(dead, x, nx), np.where(dead, y, ny); PX[i], PY[i], B[i], D[i] = x, y, b, dead
            return PX, PY, B, D, st
        def judge(ang):
            PX, PY, B, D, st = roll(ang); s = (np.arange(len(PX)) + 1)[:, None] * st; d = np.hypot(PX - gx, PY - gy); ok = (d < gr) & ~D; first = np.where(ok.any(0), ok.argmax(0), -1); best = []; bump = np.where((B > 0).any(0), (B > 0).argmax(0), len(PX)) * st; knock = lambda h: 30 * h ** 2 + 200 * np.maximum(0, h - .5); hard = lambda go, a: float(knock(max(0.0, float(go) - float(bump[a])) / far))      # a hard knock against a wall can throw the ball anywhere
            stop = np.clip((reach / st).astype(int) - 1, 0, len(PX) - 1); G = dist[np.clip((PY[stop] / q).astype(int), 0, sm.shape[0] - 1), np.clip((PX[stop] / q).astype(int), 0, sm.shape[1] - 1)] + 60 * D[stop] + 10 * B[stop] + self.doubt[:, None] * min(8, max(0, self.putts - 2)) + knock(np.maximum(0, reach[:, None] - bump) / far); wide = self.room(ang[None, :], m[:, None]); G = np.where(wide > 0, G + 40 * (1 - wide), 9e3)
            for a in range(len(ang)):
                f = first[a]
                if f >= 0:
                    need = st * (f + 1) * (1.12 + .25 * self.soft) + 4 + 14 * (1 - self.soft); j = int(np.searchsorted(reach, need)); near = float(d[max(0, f - 3):f + 8, a].min())
                    if j < len(m) and wide[j, a]: best.append((-80 - 20 * wide[j, a] + 14 * B[f, a] + .03 * st * f + 6 * near / gr + hard(need, a), a, float(np.interp(need, reach, m)), (gx, gy))); continue
                j = int(G[:, a].argmin()); best.append((float(G[j, a]), a, float(m[j]), (PX[stop[j], a], PY[stop[j], a])))
            return min(best, key=lambda b: b[:2])
        ang = np.radians(np.arange(0, 360, 1.5)); c, a, mm, end = judge(ang)
        if c < -20: fine = ang[a] + np.radians(np.linspace(-1.4, 1.4, 15)); c, a, mm, end = judge(fine); self.expect = (end[0] * k, end[1] * k); return float(fine[a]), mm
        self.expect = (end[0] * k, end[1] * k); self.why2 = f"no straight way, {c:.0f}"; return float(ang[a]), mm

    def between(self, path): return [np.asarray(a) + (np.asarray(b) - a) * f for a, b in zip(path[:-1], path[1:]) for f in (0, .25, .5, .75)] + [np.asarray(q) for q in path[-1:]]
    def known_walls(self):
        """Colours that stopped a flight before are solid in the next level too, until something flies through them."""
        e = self.eye; img = e.img.astype(np.int16); k = e.k; h, w = img.shape[:2]
        for q in self.between(self.path[:-1]):
            c = img[min(h - 1, max(0, int(q[1] / k))), min(w - 1, max(0, int(q[0] / k)))]
            if self.path_new: self.wall_cols = [o for o in self.wall_cols if np.abs(o - c).max() > 12]
        self.path_new = False
        for c in self.wall_cols:
            m = cv2.morphologyEx(near_colour(e.img, c, 12), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if m.mean() > .45: continue
            m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1 + int(self.r / k)); cv2.circle(m, (int(self.at[0] / k), int(self.at[1] / k)), int(3 * self.r / k) + 3, 0, -1)
            for _, p in self.targets[:3]: cv2.circle(m, (int(p.x / k), int(p.y / k)), int(p.r / k) + 1, 0, -1)
            self.wall = m if self.wall is None or self.wall.shape != m.shape else self.wall | m

    # ---- acting
    def shoot(self, t):
        e = self.eye; self.look()
        if self.golf and t - self.since < 9:                                                         # a slow ball hardly changes the picture: is it really lying still?
            old, self.lay = self.lay, (*self.at, t)
            if old is None or t - old[2] > .45 or math.hypot(old[0] - self.at[0], old[1] - self.at[1]) > 1.2 * e.k ** .5: self.why = "still rolling"; return None
        if self.box(e):
            tone = float(e.gray.mean()); fading = abs(tone - self.tone) > .12; self.tone = tone
            if fading and self.fading < 15: self.fading += 1; self.why = "a message is coming up"; return None
            self.fading = 0; self.boxes += 1; self.hover = None; self.why = "a message came up"; return self.menu()
        if self.gone and self.portrait is not None and not self.golf:                                # other scenery behind it? Look for the middle of it, in colour
            m = cv2.matchTemplate(e.img, self.portrait, cv2.TM_CCOEFF_NORMED); _, v, _, q = cv2.minMaxLoc(m)
            if v > .7: n = self.portrait.shape[0] / 2; self.at = ((q[0] + n) * e.k, (q[1] + n) * e.k); self.r, self.me, self.gone = self.face_r, None, False
        if self.gone and not self.golf and self.ball_like and t - self.since > 2.5:                    # it may lie somewhere else now, but not on the other side: that is an opponent's
            home = self.home or self.at; z = [p for p in self.parts if not p.edge and max(p.like(q) for q in self.ball_like) > .6 and math.hypot(p.x - home[0], p.y - home[1]) < .25 * e.W]
            if z: p = min(z, key=lambda p: math.hypot(p.x - home[0], p.y - home[1])); self.at, self.r, self.me, self.ball, self.gone = (p.x, p.y), p.r, p, None, False
        if self.gone and self.absent < 3:
            if t - self.since < (2 if self.result == "hit" or self.golf or self.tap else 7): self.why = "the ball is not back yet"; return None
            self.absent += 1; return self.menu() if not self.golf else None
        if self.golf and self.goal and t - self.since < 3 and math.hypot(self.at[0] - self.goal[0], self.at[1] - self.goal[1]) < self.goal[2] + self.r: self.why = "it is in"; self.sunk = self.goal[3]; return None
        if self.sunk is not None:                                                                    # it went in and the next one is somewhere else: now we know what a hole looks like
            c, self.sunk = self.sunk, None
            if not any(p.like(c) > .5 and math.hypot(p.x - c.x, p.y - c.y) < 4 for p in self.parts): self.good = [q for q in self.good if q.like(c) < .5][-3:] + [c]
        if self.golf and not self.targets and t - self.since < 5: self.why = "no hole yet"; return None      # the next one is still appearing
        self.absent = 0
        if not self.golf: self.known_walls()
        a, m = self.plan_roll() if self.golf else self.plan_flight(); p = self.prog(); m = m if self.speeds or not self.shots else max(float(self.pulls()[0]), m * max(.3, .75 ** self.shots)); far = lambda x, y: (max(2, min(e.W - 3, x)), max(2, min(e.H - 3, y)))
        self.goal = (self.targets[0][1].x, self.targets[0][1].y, self.targets[0][1].r, self.targets[0][1]) if self.targets else None; self.anchors = self.landmarks(); self.turned, self.big = None, False; self.org = self.at; self.picture = self.cut_out(*self.at, max(self.r, 4 * e.k)); self.picture = self.picture if self.picture and self.r > 5 * e.k and self.alone(self.picture, e.gray) else None; self.shift, self.lost_camera, self.pan = (0.0, 0.0), False, (0.0, 0.0)
        self.film, self.first, self.t_big = [], None, None; self.before_gray = e.gray.copy(); self.before = self.behind = e.img.copy(); self.idle = 0; self.base = self.before if self.fails == 0 or self.base is None or self.base.shape != e.img.shape else self.base; self.want, self.m, self.obs, self.still = a, m, [], 0; u = a - self.off(); self.test = False
        if self.how == "drag":
            s = (round(self.at[0]), round(self.at[1])); end = (s[0] + self.grip[0] + m * math.cos(u), s[1] + self.grip[1] + m * math.sin(u)); inside = far(*end)
            if abs(inside[0] - end[0]) + abs(inside[1] - end[1]) > 2: self.test = True; s = (s[0] + inside[0] - end[0], s[1] + inside[1] - end[1]); end = inside      # no room: does it also work when the drag starts beside the ball?
            s, end = (round(s[0]), round(s[1])), (round(end[0]), round(end[1])); self.raw = (end[0] - s[0], end[1] - s[1]); u = math.atan2(self.raw[1] - self.grip[1], self.raw[0] - self.grip[0]); self.m = math.hypot(self.raw[0] - self.grip[0], self.raw[1] - self.grip[1])
            n = max(3, int(math.ceil(math.hypot(*self.raw) / (.05 * min(e.W, e.H) + 6)))); p.hold((), 50, s).hold((), 50, s, "left")
            for i in range(1, n + 1): p.hold((), 50, (s[0] + (end[0] - s[0]) * i / n, s[1] + (end[1] - s[1]) * i / n), "left")
            p.hold((), 50 if self.golf else 150, end, "left")
        elif self.how == "mouse":
            d = .3 * min(e.W, e.H); s = far(self.at[0] + d * math.cos(u), self.at[1] + d * math.sin(u)); p.hold((), 100, s).hold((), m, s, "left"); self.m = round(m / 50) * 50
        else:
            inc = self.b.dirs.get("up") or self.b.dirs.get("right"); dec = self.b.dirs.get("down") or self.b.dirs.get("left"); ms = 0
            if self.phi is not None: ms = 300 if self.rate is None else max(-3000, min(3000, 50 * round(wrap(a - self.phi) / self.rate / 50)))
            self.rot = ms; p.hold(inc if ms > 0 else dec, abs(ms)).hold((), 50).hold(self.b.fire or self.b.act or "Space", m); self.m = round(m / 50) * 50
            self.want = self.phi + self.rate * ms if self.rate is not None and self.phi is not None else a
        if self.how != "drag": self.raw = (self.m * math.cos(u), self.m * math.sin(u))
        self.u = u; self.t_rel = t + .2 + p.ms / 1000; p.hold((), 50); p.commit = True; self.phase = "watch"; self.shots += 1; self.why = f"shot {self.shots}: {math.degrees(-self.want):.0f} deg, pull {self.m:.0f}, {len(self.targets)} targets"
        return p

    def box(self, e):
        """Is there a button in the middle of something large that was not there when we last shot?"""
        self.fresh = []; t, self.tapped = self.tapped, None
        if t is not None:
            if t.shape != e.img.shape or float((top(cv2.absdiff(e.img, t)) > 30).mean()) > .2: self.base = None      # the last press did bring up something new: play on
            else:
                self.idle += 1                                                                       # it did nothing: after a few of those it was no message
                if self.idle >= (4 if self.gone else 2): self.base = None
        if self.base is None or self.boxes > (7 if self.gone else 2) or self.base.shape != e.img.shape: return False
        new = (top(cv2.absdiff(e.img, self.base)) > 30).astype(np.float32); share = float(new.mean())
        if not .08 < share < .7: return False
        near = cv2.blur(new, (e.img.shape[1] // 10, e.img.shape[0] // 12)); self.fresh = [(x, y) for x, y in e.buttons() if near[min(near.shape[0] - 1, int(y / e.k)), min(near.shape[1] - 1, int(x / e.k))] > .75]; return bool(self.fresh)

    def watch(self, t):
        """Note everything that moves after we let go, until it is quiet."""
        e = self.eye; tau = t - self.t_rel
        if tau < .04 or e.prev_img is None: return False
        if self.first is None:
            self.first = e.img.copy(); q = self.cut_out(*self.at, max(self.r, 4 * e.k), True); h = q[2].shape[0] // 2 if q else 0
            self.there = bool(q) and float(cv2.matchTemplate(e.gray[q[1] - h:q[1] + h + 1, q[0] - h:q[0] + h + 1], q[2], cv2.TM_CCOEFF_NORMED)[0, 0]) > .9      # it is still in its place
            c = self.came_along(e.prev) if self.how == "drag" and not self.golf else None
            if c is not None: self.carry = self.carry[-8:] + [c]
            c = self.carried() if c is None else c; self.org = (self.at[0] + c * self.raw[0], self.at[1] + c * self.raw[1])
            if c > .3 and e.prev_img.shape == self.before.shape:                                      # the ball was away from its place then: that is what lies behind it
                m = np.zeros(e.gray.shape, np.uint8); k = e.k; cv2.circle(m, (int(self.at[0] / k), int(self.at[1] / k)), int(1.3 * self.r / k) + 2, 1, -1); cv2.circle(m, (int(self.org[0] / k), int(self.org[1] / k)), int(1.2 * self.r / k) + 1, 0, -1); self.behind = np.where(m[..., None] > 0, e.prev_img, self.before)
        d = (top(cv2.absdiff(e.img, e.prev_img)) > 26); m = d & (top(cv2.absdiff(e.img, self.behind)) > 26) & self.rest; lively = int((d & self.rest).sum()); share = float(m.mean())
        bs = e.blobs(cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)), 6)[:14] if share < .3 else []
        x, y, seen = self.find_turned(e.gray) if self.picture is not None else (0, 0, 0); away = math.hypot(x * e.k - self.at[0], y * e.k - self.at[1]) > 2 * self.r      # still at the start: the next ball may lie there already
        pts = ([(b.x, b.y, math.sqrt(b.w * b.h)) for b in bs] if seen < (.65 if self.big else .8) or not away or self.golf else []) + ([(x * e.k, y * e.k, 2 * self.r)] if seen > (.5 if self.big else .6) and away else [])
        self.follow_camera(); pts = np.array(pts, float).reshape(-1, 3); pts[:, 0] -= self.shift[0]; pts[:, 1] -= self.shift[1]
        if self.t_big is None and float((top(cv2.absdiff(e.img, self.before)) > 30).mean()) > .1: self.t_big = tau
        if len(self.film) < 2 and share > 0: self.film.append((tau, e.gray.copy()))
        if len(self.obs) < 60 and not self.lost_camera: self.obs.append((tau, pts[:, :2], share, pts[:, 2]))
        self.still = self.still + 1 if lively < 5 else 0; self.why = f"watching, {len(bs)} things move"
        if self.still >= 2 and tau > .5 and not self.golf and self.speeds and tau < 6:                       # quiet, but it may be above the top of the picture
            v = float(self.speed(self.m)); g = self.grav()[1]; y = self.at[1] + v * math.sin(self.want) * tau + g * tau * tau / 2
            if y < .02 * e.H: self.why = "it is above the picture"; return False
        if tau > 1.2 and not self.golf and not self.seen_long and self.carry[-1:] == [0.0]:             # the thing we pulled at has not moved at all: no use waiting
            c = self.cut_out(*self.at, max(self.r, 4 * e.k), True)
            if c and float(cv2.matchTemplate(e.gray[c[1] - c[2].shape[0] // 2:c[1] + c[2].shape[0] // 2 + 1, c[0] - c[2].shape[0] // 2:c[0] + c[2].shape[0] // 2 + 1], c[2], cv2.TM_CCOEFF_NORMED)[0, 0]) > .95: return True
        return self.still >= 2 and tau > .5 or tau > (9 if self.golf else 7)

    def cut_out(self, x, y, r, from_before=False):
        """A small picture of the thing at (x, y), to find it again."""
        k = self.eye.k; g = self.eye.gray; r = max(4, int(r / k) + 1); x, y = int(x / k), int(y / k)
        g = self.before_gray if from_before else g
        return None if x - r < 0 or y - r < 0 or x + r >= g.shape[1] or y + r >= g.shape[0] or r > .12 * g.shape[0] or g[y - r:y + r + 1, x - r:x + r + 1].std() < 6 else (x, y, g[y - r:y + r + 1, x - r:x + r + 1].copy())
    def find(self, cut, g, near):
        x, y, T = cut; r = T.shape[0] // 2; h, w = g.shape; x0, x1, y0, y1 = 0, w, 0, h
        if near is not None: x0, x1, y0, y1 = max(0, int(near[0] - .22 * w)), min(w, int(near[0] + .22 * w)), max(0, int(near[1] - .1 * h) - r), min(h, int(near[1] + .1 * h) + r)
        if x1 - x0 < 2 * r + 1 or y1 - y0 < 2 * r + 1: return 0, 0, 0.0
        m = cv2.matchTemplate(g[y0:y1, x0:x1], T, cv2.TM_CCOEFF_NORMED); _, v, _, p = cv2.minMaxLoc(m); return p[0] + x0 + r, p[1] + y0 + r, float(v)
    def find_turned(self, g):
        """Find the thing we shot in the whole picture. A large one may turn as it flies, so look for it at several angles, in a smaller copy."""
        x, y, T = self.picture; self.big = T.shape[0] >= 17
        if not self.big: return self.find(self.picture, g, None)
        if self.turned is None:
            t = cv2.resize(T, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); n = t.shape[0]
            self.turned = [cv2.warpAffine(t, cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), a, 1), (n, n), borderMode=cv2.BORDER_REPLICATE) for a in range(-60, 61, 15)]
        half = cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); best = (0, 0, -1.0)
        for t in self.turned: _, v, _, q = cv2.minMaxLoc(cv2.matchTemplate(half, t, cv2.TM_CCOEFF_NORMED)); best = max(best, (2 * q[0] + t.shape[0], 2 * q[1] + t.shape[0], float(v)), key=lambda b: b[2])
        return best
    def alone(self, cut, g):
        """Nothing else in the picture looks like it."""
        x, y, T = cut; r = T.shape[0] // 2; m = cv2.matchTemplate(g, T, cv2.TM_CCOEFF_NORMED); m[max(0, y - 2 * r):y + 1, max(0, x - 2 * r):x + 1] = -1; return float(m.max()) < .75
    def landmarks(self):
        """A few things that nothing else looks like, targets first."""
        out = []
        if self.golf: return out
        rest = sorted((p for p in self.parts if not p.text and not p.edge and p.r > .012 * self.eye.W and math.hypot(p.x - self.at[0], p.y - self.at[1]) > 2 * self.r + p.r), key=lambda p: -p.r)
        for p in ([q for _, q in self.targets[:3]] + rest)[:7]:
            c = self.cut_out(p.x, p.y, p.r)
            if c and all(abs(c[0] - o[0]) + abs(c[1] - o[1]) > c[2].shape[0] // 2 for o in out) and self.alone(c, self.eye.gray): out.append(c)
            if len(out) == 4: break
        return out
    def follow_camera(self):
        """If the things we aim at slide across the picture while the ball flies, it is the camera that moves."""
        k = self.eye.k; g = self.eye.gray; offs = []; sx, sy = (self.shift[0] + self.pan[0]) / k, (self.shift[1] + self.pan[1]) / k; old = self.shift      # it goes on moving as it did
        for c in self.anchors:
            x, y, T = c; r = T.shape[0] // 2
            if float(cv2.matchTemplate(g[y - r:y + r + 1, x - r:x + r + 1], T, cv2.TM_CCOEFF_NORMED)[0, 0]) > .7: offs.append((0.0, 0.0)); continue
            X, Y, v = self.find(c, g, (x + sx, y + sy))
            if v > .75: offs.append(((X - x) * k, (Y - y) * k))
        if offs: self.shift = (0.0, 0.0) if 2 * offs.count((0.0, 0.0)) >= len(offs) else max(offs, key=lambda o: math.hypot(*o)); self.lost_camera = False; self.pan = (self.shift[0] - old[0], self.shift[1] - old[1])
        elif self.shift != (0.0, 0.0): self.lost_camera = True                                      # it went out of the picture: positions mean nothing from here on

    def came_along(self, g):
        """Just before we let go: did the ball come along with the mouse? The share of the pull it made, 0 if it stayed."""
        c = self.cut_out(*self.at, max(self.r, 4 * self.eye.k), True)
        if c is None or g is None or g.shape != self.before_gray.shape: return None
        x, y, T = c; r = T.shape[0] // 2; m = cv2.dilate(cv2.matchTemplate(g, T, cv2.TM_CCOEFF_NORMED), np.ones((3, 3), np.uint8)); f = np.arange(0, 1.21, .02); X, Y = (x - r + f * self.raw[0] / self.eye.k).round().astype(int), (y - r + f * self.raw[1] / self.eye.k).round().astype(int)
        v = np.where((X >= 0) & (Y >= 0) & (X < m.shape[1]) & (Y < m.shape[0]), m[np.clip(Y, 0, m.shape[0] - 1), np.clip(X, 0, m.shape[1] - 1)], -1); i = int(v.argmax())
        return 0.0 if v[0] > .8 else float(f[i]) if v[i] > .6 else None

    def fit(self, golf):
        """The flight that explains the most pictures in a row from the start. Returns (pictures, v, extra, path, last time) or None."""
        seen = [o for o in self.obs if len(o[1]) and o[0] - self.lag > .03]; obs = [(o[0] - self.lag, o[1]) for o in seen][:20]; sizes = [o[3] for o in seen]; H, W = self.eye.H, self.eye.W; b = np.array(self.org)
        if not obs: return None
        P = [(i, q, x - b) for i, (q, ps) in enumerate(obs[:5]) for x in ps[:10]]; far = [(i, q, x - b) for i, (q, ps) in enumerate(obs) for x in ps[:4]]; hyp = []; fastest = 6 * max(W, H)
        if golf:
            for i, q, r in P:
                for k in (.0, .3, .6, .9, 1.3, 1.8, 2.5, 3.5, 5.0): f = (1 - math.exp(-k * q)) / k if k else q; hyp.append((r[0] / f, r[1] / f, k, 0.0))
        else:
            g0 = self.grav()
            for i, q, r in P:
                g = g0; hyp.append((r[0] / q - g[0] * q / 2, r[1] / q - g[1] * q / 2, *g))
                for j, s, z in far if len(P) * len(far) < 3000 else P:
                    if j > i: a1, a2 = r / q, z / s; g = 2 * (a2 - a1) / (s - q); hyp += [(*(a1 - g * q / 2), *g)] if (-.1 * H < g[1] < 6 * H if len(self.acc) < 3 else abs(g[1] - g0[1]) < .35 * abs(g0[1])) and abs(g[0]) < (.5 if self.windy else .06) * abs(g[1]) + (.1 if self.windy else .02) * W else []
        hyp = [h for h in hyp if .06 * W < math.hypot(h[0], h[1]) < fastest]
        if not hyp: return None
        h = np.array(hyp); run, live, cost = np.zeros(len(h)), np.ones(len(h), bool), np.zeros(len(h)); slack = np.ones(len(h)); hole, holes = np.zeros(len(h)), np.zeros(len(h))
        def at(h, q):
            if golf: k = np.maximum(h[..., 2], 1e-6); f = (1 - np.exp(-k * q)) / k; return np.stack([h[..., 0] * f, h[..., 1] * f], -1)
            return np.stack([h[..., 0] * q + h[..., 2] * q * q / 2, h[..., 1] * q + h[..., 3] * q * q / 2], -1)
        tol = 4 + 1.2 * self.r + .006 * W; near = []
        for q, ps in obs:
            d = np.linalg.norm(at(h, q)[:, None] - (ps - b)[None], axis=2); j = d.argmin(1); d = d.min(1); ok = d < tol; near.append(np.where(ok, j, -1)); above = at(h, q)[:, 1] + b[1] < .02 * H; live &= ok | above | (slack > 0); slack -= ~ok & ~above; run += live & ok; holes += np.where(live & ok, hole, 0); hole = np.where(ok, 0, ~above); cost += np.where(live & ok, d, 0)
        dev = np.abs(wrap(np.arctan2(h[:, 1], h[:, 0]) - self.want)); known = self.seen_long > 1                    # it flies along the line of the pull, one way or the other: anything else is a bounce or another thing
        if self.how != "keys" or known: run = np.where((dev < .3) | (not known) & (run > 2) & (dev > math.pi - .3), run, 0)
        run = np.where((run < 2) & (np.hypot(h[:, 0], h[:, 1]) > 3 * max(H, W)), 0, run)                          # something seen once and very fast: more likely another thing
        rank = run - .5 * cost / np.maximum(run, 1) / tol - .6 * holes; i = int(rank.argmax()); n = int(run[i]); need = 1
        if n < need: return None
        T, X, Z, miss, gap = [], [], [], 0, 0
        for (q, ps), j in zip(obs, near):
            if j[i] < 0:
                if at(h[i], q)[1] + b[1] < .02 * H: gap += 1; continue                                # above the picture
                miss += 1
                if miss > 1: break
                continue
            T.append(q); X.append(ps[j[i]] - b); Z.append(sizes[len(T) - 1 + miss + gap][j[i]]); big = Z[-1] / (2 * self.r + 2 * self.eye.k)
        while len(T) > 2 and np.hypot(*(X[-1] - X[-2])) < 3 + .05 * self.r: T.pop(); X.pop()
        if len(T) < 2 and (not .4 < big < 2.2): return None                                       # seen once, and not the size of the ball
        self.size = max(.3 * self.r, float(np.median(Z)) / 2 - self.eye.k); T, X = np.array(T), np.array(X); par = list(h[i])
        if golf:
            s = np.linalg.norm(X, axis=1); best = min((float(np.abs(s - (f := (1 - np.exp(-k * T)) / k) * (s @ f) / (f @ f)).mean()), k, float((s @ f) / (f @ f))) for k in np.arange(.1, 6, .1)); c = X.sum(0); a = math.atan2(c[1], c[0]); par = [best[2] * math.cos(a), best[2] * math.sin(a), best[1] if len(T) > 2 else self.drag_k(), 0.0]
        else:                                                                                        # least squares, leaning on what earlier flights said about gravity (firmly) and wind (loosely)
            gx, gy = self.grav(); m = len({q[2] for q in self.acc}); firm = (.5 if m < 1 else .15, 9.0 if not self.acc else .06 if len(self.acc) > 2 else .2); par = []; here = any(q[2] == self.scene for q in self.acc)
            for i, (g, sd) in enumerate(((gx, .02 if not self.windy else .1 if here else firm[0]), (gy, firm[1]))): A = np.r_[np.c_[T, T * T / 2] / 4, [[0, 1 / (sd * abs(gy) + 1)]]]; par.append(np.linalg.lstsq(A, np.r_[X[:, i] / 4, g / (sd * abs(gy) + 1)], rcond=None)[0])
            par = [par[0][0], par[1][0], par[0][1], par[1][1]]
        return n, par, at, X + b, T

    def who_moved(self):
        """We may be wrong about what we shoot with. Which thing in the picture was gone from its place just after the shot, and stood further along the line of the pull?"""
        e = self.eye; k = e.k; seen, lost, g = [], [], self.film[0][1]
        if g.shape != self.before_gray.shape: return None
        def gone(c): x, y, T = c; r = T.shape[0] // 2; return float(cv2.matchTemplate(g[y - r:y + r + 1, x - r:x + r + 1], T, cv2.TM_CCOEFF_NORMED)[0, 0]) < .5
        mine = self.cut_out(*self.at, max(self.r, 4 * k), True); left = bool(mine) and self.r > .012 * e.W and gone(mine)
        for p in sorted(self.parts, key=lambda p: -p.r)[:40]:
            c = self.cut_out(p.x, p.y, max(p.r, 4 * k), True) if p.edge < 1 else None
            if c is None or not gone(c): continue
            X, Y, v = self.find(c, g, None); X, Y = X - c[0], Y - c[1]
            if v < .72: lost.append(p)
            elif math.hypot(X, Y) >= 4: seen.append((math.hypot(X, Y), p, X, Y, c))
        camera = lambda X, Y, p: any(math.hypot(X - q[2], Y - q[3]) < 5 and math.hypot(p.x - q[1].x, p.y - q[1].y) > 1.5 * (p.r + q[1].r) for q in seen)             # several things moved by just as much: that is the camera
        us = next((q for q in seen if math.hypot(q[1].x - self.at[0], q[1].y - self.at[1]) < .5 * self.r), None)
        self.scenery = scenery = us is not None and not self.seen_long and camera(us[2], us[3], us[1])
        if left and not scenery: return None                                                        # what we took for it did leave its place: nothing to correct
        if scenery: key = (round(self.at[0] / 16), round(self.at[1] / 16)); self.duds[key] = self.duds.get(key, 0) + 2
        good = [q for q in seen if not camera(q[2], q[3], q[1]) and min(abs(wrap(math.atan2(q[3], q[2]) - self.u)), math.pi - abs(wrap(math.atan2(q[3], q[2]) - self.u))) <= .45]
        for q in sorted(good, key=lambda q: q[0]):
            if self.alone(q[4], self.before_gray): return q[1]                                       # one of several alike says nothing: the others are still there
        return max((p for p in lost if .02 * e.W < p.r < .12 * e.W and not p.text), key=lambda p: p.r, default=None) if scenery else None      # it turns in the air, so we did not recognise it

    def learn(self):
        e = self.eye; W, H = e.W, e.H
        if self.seen_long < 2 and self.film and not self.golf and not (self.carry and self.carry[-1] > .05):
            self.scenery = False; p = self.who_moved()
            if p is not None and math.hypot(p.x - self.at[0], p.y - self.at[1]) > (2 * max(p.r, self.r) + .04 * W if self.found else p.r): self.found = True; self.at, self.r, self.me = (p.x, p.y), p.r, p; self.ball_like = [p]; self.duds = {}; self.fails = 0; self.ball = self.at; self.seen_long = 0; self.result = "found what moves"; self.shots = 0; return
        if self.scenery and not self.golf: self.scenery = False; self.fails += 1; self.ball = None; self.ball_like = [q for q in self.ball_like if q.like(self.me) < .5] if getattr(self, 'me', None) else []; self.result = "that was scenery"; self.path = []; return
        f = self.fit(self.golf); other = self.fit(not self.golf) if self.shots < 4 or f is None else None; self.path = []
        if other and other[0] >= max(4, (f[0] if f else 0) + 2) and not self.speeds and not self.told: self.golf = not self.golf; f = other; self.speeds, self.turn, self.flown = [], [], []
        cut = float((top(cv2.absdiff(e.img, self.before)) > 30).mean()) if e.img.shape == self.before.shape else 1; key = (round(self.at[0] / 16), round(self.at[1] / 16)); self.result0 = getattr(self, "result", "") if self.fails == 0 else self.result0; self.result = "nothing moved"
        stayed = self.there and not (self.carry and self.carry[-1] > .05) and not self.seen_long and not self.golf           # it did not follow the mouse, and no flight was ever seen: probably not the ball
        if stayed and f and len(f[4]) < (2 if self.how == "drag" else 4): f = None
        if not self.golf and not self.windy and self.shift == (0.0, 0.0):                             # wind that nobody told us about: does it explain much more of the flight, twice?
            self.windy = True; g = self.fit(False); self.windy = False
            if g and g[0] >= (f[0] if f else 0) + 3 and abs(g[1][2]) > .12 * abs(g[1][3]): self.gusts += 1; self.windy = self.gusts > 1; f = g
            elif f: self.fit(False)
        self.stone = self.stone + 1 if f is None and self.spot and math.hypot(self.spot[0] - self.at[0], self.spot[1] - self.at[1]) < 3 and not any(len(o[1]) for o in self.obs) else 0; self.spot = self.at
        if f is None:
            self.fails += 1; self.done = (self.done + [(self.want, self.m)])[-12:]
            if self.carry and self.carry[-1] > .05 and not self.golf:                                  # it came along with the mouse, so it is the ball, even if we lost sight of the flight
                self.home = self.ball = self.at
                if getattr(self, "me", None) and all(self.me.like(q) < .6 for q in self.ball_like): self.ball_like = (self.ball_like + [self.me])[-6:]
                self.result = "flight not seen"
                if not self.turn and self.fails % 2 == 0: self.sign = -self.sign                      # perhaps it flew into the ground: pull the other way
                return
            if stayed: self.duds[key] = self.duds.get(key, 0) + 1
            if self.test: self.anywhere = False
            elif not self.turn and self.fails % 2 and not stayed and self.how == "drag": self.sign = -self.sign          # perhaps it flew into the ground: pull the other way
            elif max((s for _, _, s, _ in self.obs), default=0) < .004: self.duds[key] = self.duds.get(key, 0) + 1
            if sum(len(q) > 0 for _, q, *_ in self.obs) > 2 and any(len(o[1]) and o[0] < .45 for o in self.obs) and self.seen_long and cut < .3: self.fails = 0; self.result = "moved, path unclear"; self.done = (self.done + [(self.want, self.m)])[-12:]; self.path = []; self.ball = tuple(self.obs_end()) if self.golf else self.at
            return
        self.home, self.boxes = self.at, 0
        if self.r <= 9 * e.k: self.portrait = None
        else: n, x, y = int(.6 * self.r / e.k), int(self.at[0] / e.k), int(self.at[1] / e.k); c = self.before[max(0, y - n):y + n, max(0, x - n):x + n]; self.portrait, self.face_r = (c.copy(), self.r) if c.shape[0] == c.shape[1] == 2 * n else (self.portrait, self.face_r) if self.portrait is not None else (None, self.r)
        if self.menus: self.menu_helps, self.menus, self.good_button, self.pressed = True, 0, self.last_button, {}
        n, par, at, path, T = f; v = math.hypot(par[0], par[1]); self.path = path; self.path_new = True; self.fails = 0; self.duds = {}
        if len(T) > 3: self.fr = self.size if self.fr is None else .7 * self.fr + .3 * self.size
        if self.test: self.anywhere = True
        long = len(T) > 2; self.seen_long += long
        if not self.golf and len(T) > 4:                                                             # does it leave at once, or a moment after we let go? The delay that fits all flights best
            for i, d in enumerate(self.lags): A = np.c_[T + self.lag - d, (T + self.lag - d) ** 2 / 2]; r = path - np.array(self.org); self.lag_cost[i] += float(np.minimum(((A @ np.linalg.lstsq(A, r, rcond=None)[0] - r) ** 2).mean(), 40))
            self.lag = self.lags[int(np.argmin(self.lag_cost))]
        if long and len(self.sizes) < 9: self.sizes.append(self.r)
        if long or self.seen_long < 2: self.flown = (self.flown + [(*self.raw, math.atan2(par[1], par[0]), v, len(T) if long else .5)])[-24:]; self.fit_pull()      # one or two sightings are weak evidence
        if long: (self.drags if self.golf else self.acc).append(par[2] if self.golf else (par[2], par[3], self.scene, len(T)))
        if self.how == "keys":
            phi = math.atan2(par[1], par[0]); self.turn = [0.0]
            if self.phi is not None and abs(self.rot) >= 100 and abs(wrap(phi - self.phi)) > .02: r = wrap(phi - self.phi) / self.rot; self.rate = r if self.rate is None else .6 * self.rate + .4 * r
            self.phi = phi
        if getattr(self, "me", None) and all(self.me.like(q) < .6 for q in self.ball_like): self.ball_like = (self.ball_like + [self.me])[-6:]
        # what did it pass, and did anything change there?
        end = path[-1]; q = np.arange(1, 81) * .05; q = q[q <= T[-1] + .25]; X = at(np.array(par), q[:, None])[:, 0] if False else np.array([at(np.array(par), s) for s in q]) + np.array(self.org); near = []
        if self.golf: X = np.vstack([p[:1] for _, p, *_ in self.obs if len(p)] or [X])
        for w, p in self.targets:
            d = np.hypot(X[:, 0] - p.x, X[:, 1] - p.y); i = int(d.argmin()); near.append((float(d[i]), w, p, X[i] - (p.x, p.y)))
        k = e.k; hit = False; last = X[-1] if self.golf else X[-6:]
        if cut > .3 and near: near = [min(near, key=lambda q: float(np.hypot(*(last - (q[2].x, q[2].y)).T).min()) / (q[2].r + self.r))]      # everything changed: whatever it reached last did that
        stopped = lambda p, more: float(np.hypot(*(np.atleast_2d(last) - (p.x, p.y)).T).min()) < p.r + 2 * self.r + more * W; message = .1 < cut <= .5 and not self.golf; shot = (self.want, self.m); hits = []
        changed = lambda img, box: float((top(cv2.absdiff(img[box], self.before[box])) > 30).mean()) > .3
        if message and self.t_big: last = np.array([at(np.array(par), q) for q in np.arange(max(0, self.t_big - self.lag - .3), self.t_big - self.lag + .01, .05)]) + np.array(self.org); near = [(stopped(p, 0) * -1.0, w, p, None) for _, w, p, _ in near]      # where it was when the message came up
        stay = [o[1] for o in self.obs[-3:]]                                                         # it stopped in mid-air and stays there: on something
        rest = not self.golf and len(stay) == 3 and all(len(q) for q in stay) and math.hypot(*(np.array(path[-1]) - self.at)) > 3 * self.r * (.6 if self.r > .03 * W else 1) and max(min(float(math.hypot(*(x - path[-1]))) for x in q) for q in stay) < .5 * self.r + 4
        for d, w, p, _ in near:
            if d >= p.r + 2 * self.r + .02 * W: continue
            x, y, r = int(p.x / k), int(p.y / k), int(p.r / k) + 2; box = np.s_[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            if message: gone = stopped(p, .02)                                                         # it flew into the target and a message came up
            elif self.shift != (0.0, 0.0) or self.lost_camera: gone = (T[-1] > .3 or rest) and float(np.hypot(*(np.array(path[-1]) - (p.x, p.y)))) < p.r + 2 * self.r + .03 * W      # the camera moved, so look at where the flight stopped
            else: gone = cut > .5 or changed(e.img, box) and not (self.first is not None and changed(self.first, box))      # and it was still there just after we let go
            if gone: hits.append((w, p))
            elif not self.golf and min(math.hypot(x - p.x, y - p.y) for x, y in path) < .8 * p.r and all(p.like(q) < .4 for q in self.sure): self.bad = (self.bad + [p])[-12:]
        if not near or not hits and not self.good and not self.golf:
            if rest: hits = sorted(((1.0, p) for p in self.parts if not p.edge and not p.text and p.r > .3 * self.r and p.r > .01 * W and math.hypot(p.x - self.at[0], p.y - self.at[1]) > 2 * self.r and math.hypot(p.x - path[-1][0], p.y - path[-1][1]) < p.r + self.r), key=lambda q: math.hypot(q[1].x - path[-1][0], q[1].y - path[-1][1]))[:1]
        if message and hits: hits = [max(hits, key=lambda q: q[0])]
        for w, p in hits:
            hit = True; self.good = [q for q in self.good if q.like(p) < .5][-5:] + [p]; self.bad = [q for q in self.bad if q.like(p) < .3]
            self.claim = (p, shot) if not self.golf else None
        self.result = "hit" if hit else "miss"
        if not self.golf and near and len(T) > 3 and near[0][3] is not None:                                               # what the model still gets wrong for a shot like this one, at the time it passed the target
            p = min(near, key=lambda c: c[0] / c[1])[2]; F = np.array([at(np.array(par), s) for s in np.arange(1, 81) * .05]) + np.array(self.org); i = int(np.hypot(F[:, 0] - p.x, F[:, 1] - p.y).argmin()); s = .05 * (i + 1); v0, g = float(self.speed(self.m)), self.grav(); a = self.u + self.off()
            self.nudge = (float(F[i, 0] - self.org[0] - v0 * math.cos(a) * s - g[0] * s * s / 2), float(F[i, 1] - self.org[1] - v0 * math.sin(a) * s - g[1] * s * s / 2))
        if cut > .3: self.home = None
        if cut > .3 or hit: self.new_scene(); self.ball = None if self.golf else self.at
        else: self.ball = tuple(self.obs_end()) if self.golf else self.at
        if not hit: self.done = (self.done + [(self.want, self.m)])[-12:]                    # the same shot would miss again
        else: self.done = []
        if not self.golf and not hit and self.shift == (0.0, 0.0) and any(q > T[-1] + .15 for q, *_ in self.obs): self.wall_at(np.array(par), at, T[-1])

    def wall_at(self, par, at, last):
        """The flight ended in mid-air: something solid is there. If it has a colour of its own, all of that colour around it is solid."""
        img, k = self.before, self.eye.k; h, w = img.shape[:2]; P = [np.array(at(par, last + d)) + np.array(self.org) for d in (.04, .08, .12, .16, .2, .25)]; P = [q for q in P if 0 < q[0] < self.eye.W and 0 < q[1] < .97 * self.eye.H]
        if not P: return
        q = P[1 if len(P) > 1 else 0]
        for _, p in self.targets[:3]:                                                                # it ended on something we aimed at, and nothing happened to that: it is in the way
            if math.hypot(q[0] - p.x, q[1] - p.y) < p.r + self.r and all(p.like(o) < .4 for o in self.sure): self.bad = (self.bad + [p, p])[-12:]
        at_ = lambda q: img[min(h - 1, max(0, int(q[1] / k))), min(w - 1, max(0, int(q[0] / k)))].astype(int); air = [at_(q) for q in self.between(self.path[:-1])] + [at_(at(par, last * f) + np.array(self.org)) for f in (.6, .8, .95)]
        stop = next((q for q in P if min(np.abs(at_(q) - c).max() for c in air) > 30), None); q = P[min(2, len(P) - 1)] if stop is None else stop; self.blocked = (self.blocked + [(float(q[0]), float(q[1]), 2 * self.r + .01 * self.eye.W)])[-14:]
        if stop is None: return
        for q in P:                                                                                  # the first broad thing on the way: not a window or a letter
            c = at_(q)
            if min(np.abs(c - o).max() for o in air) <= 30: continue
            m = np.zeros((h + 2, w + 2), np.uint8); cv2.floodFill(img.copy(), m, (min(w - 1, int(q[0] / k)), min(h - 1, int(q[1] / k))), 0, (14,) * 3, (14,) * 3, 4 | (1 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE); m = m[1:-1, 1:-1]
            if not .004 < m.mean() < .3: continue
            self.wall_cols = [o for o in self.wall_cols if np.abs(o - c).max() > 12][-3:] + [c]
            m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1 + int(self.r / k)); cv2.circle(m, (int(self.at[0] / k), int(self.at[1] / k)), int(2 * self.r / k) + 3, 0, -1); self.wall = m if self.wall is None or self.wall.shape != m.shape else self.wall | m; break

    def new_scene(self): self.scene += 1; self.blocked, self.done, self.wall, self.nudge = [], [], None, (0.0, 0.0)

    def obs_end(self):
        """Where the rolling ball was last seen moving."""
        x = self.path[-1] if len(self.path) else self.at
        for q, ps, *_ in self.obs:
            if len(ps): d = np.hypot(ps[:, 0] - x[0], ps[:, 1] - x[1]); x = ps[d.argmin()] if d.min() < .25 * self.eye.W else x
        return x

    def start_screen(self):
        e = self.eye; p = self.prog(); p.commit = True; self.why = "getting past the start screen"
        if self.b.start and self.intro % 2: return p.tap(self.b.start[0], 100, 500)
        at = (e.buttons() or [(e.W / 2, e.H / 2)])[0]; return p.click(*at).hold((), 600)

    def menu(self):
        """Shots do nothing: perhaps a message is waiting. Point at a button, see whether that opens a list, then click."""
        e = self.eye; p = self.prog(); p.commit = True; self.since = e.t; self.why = "nothing to shoot with: " + ("clicking" if self.hover else "pointing at a button")
        if self.hover is not None:
            at, old = self.hover; self.tapped = e.img.copy(); self.hover = self.home = None; self.new_scene(); self.fails += 1; self.menus += 1
            if old.shape == e.gray.shape:
                new = cv2.dilate((cv2.absdiff(e.gray, old) > 25).astype(np.uint8), np.ones((3, 9), np.uint8)); bs = [b for b in e.blobs(new, 20, .4) if b.w > .02 * e.W and b.y > at[1] + .012 * e.H and abs(b.x - at[0]) < .2 * e.W and b.top < at[1] + .15 * e.H]
                if bs: b = min(bs, key=lambda b: b.top); at = (b.x, b.y if b.h < .06 * e.H else b.top + .03 * e.H)      # a list opened under the button: take its first line
            return p.hold((), 100, at).click(*at).hold((), 500)
        spots = sorted(self.fresh or e.buttons(), key=lambda b: (self.pressed.get((round(b[0] / 20), round(b[1] / 20)), 0), -round(b[1] / 20) if self.fresh else 0, b[0] if self.fresh else 0))      # the button of a message is at its bottom
        if self.good_button and self.menus < 2: spots.sort(key=lambda b: math.hypot(b[0] - self.good_button[0], b[1] - self.good_button[1]))      # the one that worked last time
        at = spots[0] if spots else (e.W / 2, e.H / 2); self.last_button = at; k = (round(at[0] / 20), round(at[1] / 20)); self.pressed[k] = self.pressed.get(k, 0) + 1
        self.hover = (at, e.gray.copy()); return p.hold((), 500, at)

    def marks(self):
        out = [(*self.at, (255, 0, 255))] if getattr(self, "at", None) else []; return out + [(p.x, p.y, (0, 200, 255)) for w, p in self.targets[:3]] + [(x, y, (0, 0, 255)) for x, y in self.path]
