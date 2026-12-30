"""Rooms and arenas seen from above where one set of keys walks and another set (or the mouse) shoots. Learn what the empty room looks
like, know ourselves by what goes where our keys push, keep moving while we shoot, and leave through the sides once nothing is left."""
import heapq, re
import cv2, numpy as np
from skills import Skill, Wander

WAYS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)); SIDES = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
NAMES = {(-1, 0): ("left",), (1, 0): ("right",), (0, -1): ("up",), (0, 1): ("down",), (-1, -1): ("left", "up"), (1, -1): ("right", "up"), (-1, 1): ("left", "down"), (1, 1): ("right", "down"), (0, 0): ()}
BOX = np.ones((3, 3), np.uint8); SIDE = 400                         # the map is SIDE x SIDE cells

class Mover:
    """Something that is not part of the empty room."""
    __slots__ = ("x", "y", "w", "h", "vx", "vy", "seen", "still", "missed", "far", "mine", "x0", "y0", "obeyed", "near", "live")
    def __init__(s, x, y, w, h): s.x, s.y, s.w, s.h, s.vx, s.vy, s.seen, s.still, s.missed, s.far, s.mine, s.x0, s.y0, s.obeyed, s.near, s.live = x, y, w, h, 0.0, 0.0, 0, 0, 0, 0.0, False, x, y, 0, None, False

class Finder:
    """Which part of the picture goes where we push, by any distance? Whoever does so in several directions is us."""
    def __init__(self): self.guesses = []
    def look(self, e, push, slid, n):
        if not any(push) or e.prev is None: return None
        H, W = e.gray.shape; s = H // 11; prev = e.prev if not any(slid) else cv2.warpAffine(e.prev, np.float32([[1, 0, slid[0]], [0, 1, slid[1]]]), (W, H)); g, p = cv2.blur(e.gray, (3, 3)).astype(np.int16), cv2.blur(prev, (3, 3)).astype(np.int16); was = np.minimum(np.abs(g - p), 60).astype(np.float32); best = []
        for v in range(3, max(18, H // 9), 2):
            dx, dy = push[0] * v, push[1] * v; M = np.zeros((H, W), np.float32); x0, x1, y0, y1 = max(0, dx), min(W, W + dx), max(0, dy), min(H, H + dy)
            now = np.minimum(np.abs(g[y0:y1, x0:x1] - p[y0 - dy:y1 - dy, x0 - dx:x1 - dx]), 60).astype(np.float32); M[y0:y1, x0:x1] = was[y0:y1, x0:x1] - 1.5 * now      # here now, not here before, and there before
            M = cv2.blur(M, (s, s))
            for _ in (0, 1): j, i = np.unravel_index(M.argmax(), M.shape); best.append((float(M[j, i]), int(i), int(j), v)); M[max(0, j - s):j + s, max(0, i - s):i + s] = 0
        best.sort(reverse=True); top = []
        for q, i, j, v in best:
            if q > 3 and all(abs(i - o[1]) + abs(j - o[2]) > s for o in top): top.append((q, i, j, v))
            if len(top) == 4: break
        for q, i, j, v in top:
            fits = [g for g in self.guesses if abs(g["x"] - i) + abs(g["y"] - j) < 1.1 * s + v + 6 * (n - g["n"])]; g = max(fits, key=lambda g: g["q"], default=None)
            if g is None: g = {"q": 0.0, "dirs": set(), "hits": 0}; self.guesses.append(g)
            g.update(x=i, y=j, n=n); g["q"] += min(q, 12) / 12; g["dirs"].add(push); g["hits"] += 1
        self.guesses = [g for g in self.guesses if g["n"] > n - 12]; g = max(self.guesses, key=lambda g: g["q"] * len(g["dirs"]), default=None)
        if g and g["n"] == n and (len(g["dirs"]) > 2 or g["hits"] > 5): self.guesses = []; return float(g["x"]), float(g["y"])
        return None

def named(b, what):
    """The key that the brief names for this."""
    m = re.search(rf"\b(Enter|Shift|Space|[A-Z])\b(?: key)?(?: to)?(?: \w+){{0,3}} (?:{what})", b.controls); k = m and (m[1] if len(m[1]) > 1 else m[1].lower()); return k if k and k != b.fire and k not in b.dirs.values() else None

def lamplight(e):
    """Did a good part of the ground just get brighter or darker while keeping its colour? Then a lamp goes with us through the dark."""
    if e.prev_img is None or e.prev_img.shape != e.img.shape: return False
    a, b = e.img.max(2).astype(np.float32) + 1, e.prev_img.max(2).astype(np.float32) + 1; k = a / b; lit = np.maximum(a, b) > 30; m = ((k > .5) & (k < .94) | (k > 1.06) & (k < 2)) & lit & (np.abs(e.img - k[..., None] * e.prev_img).max(2) < 8)
    return cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)).sum() > .025 * max(1, lit.sum())

class Rooms(Skill):
    name = "rooms"
    def __init__(self, a):
        super().__init__(a); self.n = 0; self.sent = [(0, 0)] * 4; self.shots = [None] * 4; self.faces, self.size, self.speed, self.pace = [], None, None, []
        self.mouse = not self.b.fire_dirs and bool(self.b.point & {"click", "hold", "move"}); self.one = not self.b.fire_dirs and not self.mouse      # one set of keys: we shoot the way we face
        self.taps = not any(how == "hold" and k == self.b.fire and "fire" in roles for how, k, roles, _ in self.b.uses); self.reload, self.use = named(self.b, "reload") or ("@right-click" if self.b.has(r"\bright[- ]?(?:mouse )?(?:click\w*|button)\b[^.;,]*\breload") else None), named(self.b, "pick|grab|collect|take|open|interact|enter|use"); self.rounds = self.idle = 0; self.c = 0
        self.pos = None; self.trust = 0; self.lost_for = 0; self.t0 = None; self.found_at = -99.0; self.floor = []; self.at = (0, 0); self.map = {}; self.trying = None; self.last_t = None
        self.other = None; self.other_until = 0.0; self.good_at = None; self.kills = 0; self.moved_at = self.asked = -99.0; self.calm = 0; self.alien = 0; self.strange = []; self.flew = 0; self.heading = None; self.rolled = -99; self.rolls = 0.0; self.gaze = self.was = None; self.slid = (0, 0); self.part = self.next_part = 1.0; self.stay = 0; self.batter = None; self.proving = 0; self.hud = None;  self.hint = None; self.centred = 0; self.finder = Finder(); self.new_room()
    def new_room(self):
        self.bg = None; self.things = []; self.drops = []; self.solid = {}; self.since = self.n; self.quiet = 0; self.goal = None; self.goal_n = self.pushing = 0; self.bumps = 0; self.cells = None; self.trail = []; self.nests = []; self.done = []; self.spots = []; self.kick = (0, (0, 0)); self.shot_at = []; self.fetches = 0; self.fetching = -9; self.battle = 0; self.hush = -9; self.learned = False; self.ox = self.oy = 0; self.land = np.zeros((SIDE, SIDE), np.float32); self.tint = np.zeros((SIDE, SIDE), np.int16); self.went = np.zeros((SIDE, SIDE), np.uint8); self.fresh = False; self.tried = []; self.target = None; self.dim = 0.0; self.most = 0
    def marks(self):
        k = self.eye.k; out = [((o.x) * k, (o.y) * k, (0, 255, 0) if o.mine else (255, 0, 255)) for o in self.things]
        if self.pos: out.append((self.pos[0] * k, self.pos[1] * k, (0, 0, 255)))
        if self.goal: out.append((self.goal[0] * k, self.goal[1] * k, (0, 255, 255)))
        return out
    @property
    def lost_long(self): return self.t0 is not None and self.other is None and self.eye.t - max(self.found_at, self.t0) > 7 and self.n % 40 == 0
    def body(self): return self.size or self.eye.gray.shape[0] / 11
    def game_over(self): self.map = {}; self.at = (0, 0); self.trying = None; self.new_room(); self.pos = None; self.t0 = self.eye.t

    # ---- seeing
    def slide(self):
        """How far the whole picture moved: a view that follows us."""
        e = self.eye
        if e.prev is None or e.change < (.04 if self.dim < .3 else .012): return 0, 0
        H, W = e.gray.shape; m = max(12, H // 7); A, B = (np.clip(g.astype(np.float32) - cv2.blur(g, (31, 31)), -40, 40) for g in (e.prev, e.gray)); a, b = cv2.resize(A, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.resize(B, (W // 2, H // 2), interpolation=cv2.INTER_AREA)      # without the broad light and shade, which may not move along
        m //= 2; t = a[2 * m:-2 * m, 2 * m:-2 * m]
        q = cv2.matchTemplate(b[m:-m, m:-m], t, cv2.TM_SQDIFF).astype(np.float32) / t.size; j, i = np.unravel_index(q.argmin(), q.shape); here = q[m, m]
        if q[j, i] > .7 * here or here < 5: return 0, 0
        dx, dy = int(i - m) * 2, int(j - m) * 2; m = 4 * m; q = cv2.matchTemplate(B[m + dy - 2:H - m + dy + 2, m + dx - 2:W - m + dx + 2], A[m:H - m, m:W - m], cv2.TM_SQDIFF); j, i = np.unravel_index(q.argmin(), q.shape); return dx + int(i) - 2, dy + int(j) - 2      # to the pixel, or the map drifts
    def elsewhere(self):
        """Is this another place altogether?"""
        e = self.eye; off = cv2.absdiff(e.img, self.bg).max(2) > 34
        if self.follows and self.n - self.rolled < 10: self.alien = self.alien + 1 if off.mean() > .4 else 0; return self.alien > 2                      # a view that slides about changes a lot all the time
        if e.change > .22 or off.mean() > .4: return True
        return self.dim > .3 and self.lost_for > 1 and off.sum() > .45 * np.count_nonzero((e.gray > 14) | (self.bg.max(2) > 14))
    def learn_room(self):
        """The empty room: whatever has stood still for a while. We ourselves are never part of it."""
        e = self.eye; img = e.img
        if self.bg is None or self.bg.shape != img.shape: self.bg = img.copy(); self.age = np.zeros(img.shape[:2], np.int16); self.sure = np.zeros(img.shape[:2], bool); return np.zeros(img.shape[:2], np.uint8)
        same = cv2.absdiff(img, e.prev_img).max(2) < 14 if e.prev_img is not None and e.prev_img.shape == img.shape else np.zeros(img.shape[:2], bool)
        self.age = np.where(same, self.age + 1, 0); ready = self.age >= np.where(self.sure, 7, 2)
        if self.pos is not None: s = self.body(); x, y = self.pos; ready[max(0, int(y - .8 * s)):int(y + .8 * s) + 1, max(0, int(x - .7 * s)):int(x + .7 * s) + 1] = False
        off = cv2.absdiff(img, self.bg).max(2)
        if any(self.slid) or self.n - self.rolled < 4:                           # the view just moved: things may be a little off, so a pixel only counts if nothing like it was close by
            self.rolled = self.n if any(self.slid) else self.rolled; k = np.ones((5, 5), np.uint8); off = np.maximum(cv2.subtract(img, cv2.dilate(self.bg, k)), cv2.subtract(cv2.erode(self.bg, k), img)).max(2) + (off > 20) * np.uint8(8)
        if self.dim > .3:                                                         # by lamplight: ground that only got brighter or darker is no news
            I, B = img.max(2).astype(np.float32) + 1, self.bg.max(2).astype(np.float32) + 1; k = I / B; shade = (k > .5) & (k < 2) & (cv2.blur((np.abs(img - k[..., None] * self.bg).max(2) < 12).astype(np.float32), (3, 3)) > .8) | (B < 15) | (I < 15); shade &= off > 8
            if self.pos is not None: s = self.body(); x, y = self.pos; shade[max(0, int(y - .8 * s)):int(y + .8 * s) + 1, max(0, int(x - .7 * s)):int(x + .7 * s) + 1] = False
            shade &= I > 14; self.bg[shade] = img[shade]; off[shade | (I < 15)] = 0
        elif (off > 34).mean() > .03: off, shaken = self.steady(off); ready &= not shaken
        if self.hud is not None: off[cv2.dilate((self.hud > 4).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
        fresh = ready & self.sure & (off > 40)
        if fresh.any(): self.settled(cv2.morphologyEx(fresh.astype(np.uint8), cv2.MORPH_OPEN, BOX))
        self.bg[ready] = img[ready]; self.sure |= ready
        return cv2.morphologyEx(((off > 34) & (self.sure | ~same)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    def steady(self, off):
        """The whole picture shakes for a moment when something hits: compare with the empty room shifted along."""
        e = self.eye; H, W = off.shape; m = 6; a = cv2.cvtColor(self.bg, cv2.COLOR_BGR2GRAY); q = cv2.matchTemplate(e.gray[H // 8:-H // 8, W // 8:-W // 8], a[H // 8 + m:-H // 8 - m, W // 8 + m:-W // 8 - m], cv2.TM_SQDIFF); j, i = np.unravel_index(q.argmin(), q.shape); dx, dy = int(i - m), int(j - m)
        if not (dx or dy) or q[j, i] > .7 * q[m, m]: return off, False
        return cv2.absdiff(e.img, cv2.warpAffine(self.bg, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)).max(2), True
    def settled(self, mask):
        """Something new lies still: a prize, or an opening that was not there before. If it looks like the floor, somebody only walked away."""
        s = self.body(); n, _, st, ce = cv2.connectedComponentsWithStats(cv2.dilate(mask, BOX))
        for i in range(1, min(n, 20)):
            x, y, w, h, a = st[i]
            if a > .1 * s * s: self.nests = [q for q in self.nests if abs(q[0] - ce[i][0]) + abs(q[1] - ce[i][1]) > s]      # whatever sat here is gone
            if .3 * s < max(w, h) < 3 * s and a > .12 * s * s and not self.like_floor(self.eye.img[y:y + h, x:x + w].reshape(-1, 3).mean(0), 14): self.prize(float(ce[i][0]), float(ce[i][1]))
    def like_floor(self, c, far=22): return bool(self.floor) and float(np.abs(np.array(self.floor) - c).max(1).min()) < far

    def follow(self, mask):
        """Join what we see now to what we saw before."""
        e, s = self.eye, self.body(); mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, BOX)
        n, _, st, ce = cv2.connectedComponentsWithStats(mask, connectivity=8); now = []; H, W = mask.shape
        for i in np.argsort(-st[1:, 4])[:50] + 1:
            x, y, w, h, a = st[i]
            if a < max(4, (.012 if self.dim < .3 else .06) * s * s): break
            if w > .5 * W or h > .5 * H or a > 12 * s * s: continue
            if self.pos and abs(ce[i][0] - self.pos[0]) < .55 * s and abs(ce[i][1] - self.pos[1]) < .7 * s: continue
            if self.mouse and self.a.cursor and max(w, h) < s and abs(ce[i][0] - self.a.cursor[0] / e.k) + abs(ce[i][1] - self.a.cursor[1] / e.k) < s: continue      # the sight we aim with
            now.append(Mover(float(ce[i][0]), float(ce[i][1]), float(w), float(h))); now[-1].live = float((e.diff[y:y + h, x:x + w] > 12).mean()) > .08
        if self.n - self.rolled < 4 and len(now) > 22: now = [b for b in now if max(b.w, b.h) > .6 * s]      # so many at once: only the ground, not quite in its place
        pairs = sorted((np.hypot(o.x + o.vx * e.dt - b.x, o.y + o.vy * e.dt - b.y) + .4 * abs(o.w - b.w), i, j) for i, o in enumerate(self.things) for j, b in enumerate(now)); ui, uj = set(), set()
        ours = [(o.x, o.y) for o in self.things if o.mine]
        for d, i, j in pairs:
            o, b = self.things[i], now[j]
            if i in ui or j in uj or d > (1.6 * s if max(o.w, o.h) > .5 * s else 3 * s): continue
            ui.add(i); uj.add(j); vx, vy = (b.x - o.x) / e.dt, (b.y - o.y) / e.dt; k = .6 if o.seen > 1 else 1.0; b.vx, b.vy = o.vx + k * (vx - o.vx), o.vy + k * (vy - o.vy); b.seen = o.seen + 1; b.mine = o.mine; b.obeyed = o.obeyed; b.near = o.near; b.x0, b.y0 = o.x0, o.y0; b.far = max(o.far, np.hypot(b.x - o.x0, b.y - o.y0)); b.still = o.still + 1 if np.hypot(vx, vy) * e.dt < .08 * s else 0
            if o.near and b.seen < 4 and vx * o.near[0] + vy * o.near[1] > 1.2 * (self.speed or 5 * s) and abs(vx * o.near[1] - vy * o.near[0]) < .5 * abs(vx * o.near[0] + vy * o.near[1]): b.mine = True      # it left us the way we fired
        fired = next((q for q in self.shots[-2:-4:-1] if q), None)
        for j, b in enumerate(now):
            if j in uj: continue
            if fired and self.pos and np.hypot(b.x - self.pos[0], b.y - self.pos[1]) < 4.5 * s: b.near = fired
            if fired and self.pos and max(b.w, b.h) < .7 * s:                      # new, small, and in the line of our fire: ours
                dx, dy = b.x - self.pos[0], b.y - self.pos[1]; along, off = dx * fired[0] + dy * fired[1], abs(dx * fired[1] - dy * fired[0]); b.mine = along > 0 and off < .5 * s + .12 * along; self.flew = self.n if b.mine else self.flew
        for j, b in enumerate(now):                                                # what stirs without leaving its place, or sends things out, is a foe that does not walk
            if b.live and not b.mine and .1 * W < b.x < .9 * W and .1 * H < b.y < .9 * H and (j in uj and b.far < .4 * s and max(b.w, b.h) > .35 * s or j not in uj and max(b.w, b.h) < .5 * s and not any(abs(x - b.x) + abs(y - b.y) < 2 * s for x, y in ours) and not (self.pos and np.hypot(b.x - self.pos[0], b.y - self.pos[1]) < 1.5 * s)): self.nest(b.x, b.y)
        for i, o in enumerate(self.things):
            if i in ui: continue
            if o.seen > 3 and not o.mine and max(o.w, o.h) > .45 * s and o.missed == 0 and self.pos and .12 * W < o.x < .88 * W: self.kills += .5; self.good_at = e.t
            if o.missed < 2 and o.seen > 2 and not o.mine: o.missed += 1; o.x += o.vx * e.dt; o.y += o.vy * e.dt; now.append(o)
        self.things = now

    def seen_to(self, x, y): return any(abs(a - x) + abs(b - y) < self.body() for a, b in self.done)
    def prize(self, x, y):
        s = self.body()
        if not self.seen_to(x, y) and (self.pos is None or not self.c or float(self.price(x, y)) < 6 or self.dim < .3): self.drops = [d for d in self.drops if abs(d[0] - x) + abs(d[1] - y) > s][-7:] + [[x, y, 0]]
    def nest(self, x, y):
        if self.seen_to(x, y) or self.dim > .3: return                           # lamplight flickers on the walls
        s = self.body(); q = min(self.nests, key=lambda q: abs(q[0] - x) + abs(q[1] - y), default=None)
        if q and abs(q[0] - x) + abs(q[1] - y) < 1.2 * s: q[0] += .2 * (x - q[0]); q[1] += .2 * (y - q[1]); q[2] += 1; q[3] = self.n
        else: self.nests = self.nests[-11:] + [[x, y, 1, self.n, 0]]
    def sitting(self):
        """Foes that stay where they are, as long as something shows that they are still there."""
        s = self.body(); out = []; self.nests = [q for q in self.nests if self.n - q[3] < (50 if q[4] < 16 else 200)]
        for x, y, n, _, shots in self.nests:
            if n > 3 and shots < 16: o = Mover(x, y, .8 * s, .8 * s); o.seen = 9; out.append(o)
        return out

    # ---- ourselves
    def who(self):
        got = self.finder.look(self.eye, self.sent[-2], (0, 0), self.n)            # the scrolling is already taken out of the last picture
        if got: self.land[:] = 0; self.went[:] = 0; self.solid = {}; self.target = None; self.learned = False; self.pos = got; self.faces = [self.patch(*self.pos)]; self.trust = 2; self.lost_for = 0; self.found_at = self.eye.t; self.size = self.size or self.body(); self.centred = 0
    def camera(self, put, dx, dy):
        """The view goes along with our keys: then we are what stays in the middle of it while the ground slides past."""
        H, W = put.shape; p, q = self.sent[-2:-4:-1]
        if max(-(dx * p[0] + dy * p[1]), -(dx * q[0] + dy * q[1])) < 3: return
        if self.gaze is None or self.gaze[0].shape != put.shape: self.gaze = [np.zeros(put.shape, np.float32), 0, 0]
        self.gaze[0] += put; self.gaze[1] += 1; self.gaze[2] = self.n; m = self.gaze[0]
        if self.gaze[1] < 3: return
        y0, x0 = int(.25 * H), int(.5 * W - .25 * H); q = cv2.morphologyEx((m[y0:H - y0, x0:W - x0] > .6 * self.gaze[1]).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(q, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))); best = None
        for i in range(1, n):
            x, y, w, h, a = st[i]; far = np.hypot(x + x0 + w / 2 - W / 2, y + y0 + h / 2 - H / 2)
            if .025 * H < max(w, h) < .2 * H and a > .3 * w * h and (best is None or a - far > best[0]): best = (a - far, x + x0 + w / 2, y + y0 + h / 2, (w * h) ** .5)
        self.gaze = None if self.gaze[1] > 7 or best else self.gaze
        if best: self.size = max(8.0, best[3]); self.pos = best[1:3]; self.faces = [self.patch(*self.pos)]; self.trust = 4; self.centred = 3; self.lost_for = 0; self.found_at = self.eye.t
    @property
    def follows(self): return self.rolls > 4                                      # a view that goes along with us, not one that flips from room to room
    @property
    def in_game(self): return self.pos is not None and self.trust > 1
    def centre(self, mask):
        """The first guess is often a little off. Once the empty room is known, what stands out where we are is us: take its middle and its size."""
        if self.pos is None or self.centred > 2 or not any(self.sent[-2]): return
        s = self.body(); n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, BOX)); best = None
        for i in range(1, n):
            x, y, w, h, a = st[i]; d = np.hypot(max(0, x - self.pos[0], self.pos[0] - x - w), max(0, y - self.pos[1], self.pos[1] - y - h))
            if d < .8 * s and .3 * s < max(w, h) < 2.6 * s and a > .3 * w * h and (best is None or a > best[0]) and (lab[y:y + h, x:x + w] == i)[self.eye.diff[y:y + h, x:x + w] > 12].sum() > .1 * a: best = (a, x + w / 2, y + h / 2, (w * h) ** .5)
        if best is None: return
        ok = self.centred and abs(best[3] - self.size) < .25 * self.size; self.size = .6 * self.size + .4 * best[3] if ok else best[3] if not self.centred else max(self.size, best[3]); self.pos = best[1:3]; self.faces = [self.patch(*self.pos)]; self.centred = self.centred + 1 if ok else 1; self.sized = True
    def patch(self, x, y):
        r = int(.5 * self.body()); img = cv2.copyMakeBorder(self.eye.img, r, r, r, r, cv2.BORDER_REPLICATE); return img[int(y):int(y) + 2 * r + 1, int(x):int(x) + 2 * r + 1].copy()
    def seek(self, wide=False):
        """Where are we now? Look for what we looked like near where we should be."""
        e, s = self.eye, self.body(); H, W = e.gray.shape; push = self.sent[-2]; v = (self.speed or 5 * s) * e.dt; r = self.faces[0].shape[0] // 2
        if self.was is None or not any(self.slid): self.was = self.pos or (-999, -999)
        if self.pos is None: wide = True; gx, gy = self.hint or (W / 2, H / 2)
        else: gx, gy = self.pos[0] + push[0] * v * .7, self.pos[1] + push[1] * v * .7
        far = int((.9 + .5 * min(self.lost_for, 4)) * s + .5 * v) if not wide else max(H, W); x0, x1, y0, y1 = max(0, int(gx) - far), min(W, int(gx) + far + 1), max(0, int(gy) - far), min(H, int(gy) + far + 1)
        area = cv2.copyMakeBorder(e.img, r, r, r, r, cv2.BORDER_REPLICATE)[y0:y1 + 2 * r, x0:x1 + 2 * r]; best = None
        if x1 - x0 < 3 or y1 - y0 < 3 or area.shape[0] <= 2 * r + 1 or area.shape[1] <= 2 * r + 1: return None
        ys, xs = np.mgrid[y0:y1, x0:x1]; near = (.4 * np.hypot(xs - gx, ys - gy) / W if self.hint else 0) if wide else .25 * np.minimum(np.hypot(xs - gx, ys - gy), np.hypot(xs - self.was[0], ys - self.was[1])) / far
        still = 0 if self.bg is None or wide else .35 * (cv2.blur((cv2.absdiff(e.img, self.bg).max(2) > 30).astype(np.float32), (2 * r + 1, 2 * r + 1))[y0:y1, x0:x1] < .12)      # empty floor is not us
        for f in self.faces:
            q = cv2.matchTemplate(area, f, cv2.TM_CCOEFF_NORMED)[:y1 - y0, :x1 - x0]; far_off = np.sqrt(np.maximum(0, cv2.matchTemplate(area, f, cv2.TM_SQDIFF)[:y1 - y0, :x1 - x0]) / f.size); z = q - near - still - far_off / 100 - (far_off > 62); j, i = np.unravel_index(z.argmax(), z.shape)
            if best is None or z[j, i] > best[0]: best = (float(z[j, i]), float(q[j, i]), float(i + x0), float(j + y0))
        return best
    def find_me(self):
        if not self.faces: return self.who() if self.gaze is None or self.gaze[1] < 2 or self.gaze[2] < self.n - 15 else None      # the view follows us: camera() will tell
        e, s = self.eye, self.body(); push = self.sent[-2]; got = self.seek(self.pos is None or self.lost_for > 8)
        if got and got[1] > (.55 if self.pos and self.lost_for < 5 else .68):
            was = self.pos; self.pos = got[2:]; self.lost_for = 0; self.hint = None; self.found_at = e.t
            if self.bumps: pass                                                   # pushed against something, perhaps half hidden: not the moment to learn how we look
            elif got[1] > .85: k = max(range(len(self.faces)), key=lambda i: float(cv2.matchTemplate(self.patch(*self.pos), self.faces[i], cv2.TM_CCOEFF_NORMED)[0, 0])); self.faces[k] = cv2.addWeighted(self.faces[k], .9, self.patch(*self.pos), .1, 0)
            elif got[1] < .75 and len(self.faces) < 7 and self.trust > 5: self.faces.append(self.patch(*self.pos))
            if was:
                dx, dy = self.pos[0] - was[0], self.pos[1] - was[1]; d = np.hypot(dx, dy); self.stay = 0 if d > .25 * s else self.stay + (any(push) and d < .1 * s)
                if any(push) and self.sent[-3] == push:
                    along = (dx * push[0] + dy * push[1]) / np.hypot(*push)
                    if along > .25 * s and abs(dx * push[1] - dy * push[0]) < .5 * along: self.trust = min(12, self.trust + 1); self.pace = (self.pace + [d / e.dt])[-20:]; self.speed = float(np.median(self.pace)); self.bumps = 0; self.moved_at = e.t
                    elif d > .3 * s: self.trust -= 1
                    else: self.trust -= .25 if self.trust > 3 else .5; self.bumps += 1; self.bump(push) if self.bumps > 1 else None
                if self.trust < -2 or self.stay > (16 if self.trust < 6 else 40): self.stay = 0; self.faces = []; self.pos = None; self.trust = 0
        else:
            self.lost_for += 1
            if self.pos and self.lost_for < 4: v = (self.speed or 0) * e.dt * .7; H, W = e.gray.shape; self.pos = (min(W - 1, max(0, self.pos[0] + push[0] * v)), min(H - 1, max(0, self.pos[1] + push[1] * v)))
            if self.lost_for > 12: self.pos = None
            if self.lost_for > 40: self.faces = []; self.lost_for = 0; self.trust = 0
    def double(self):
        """We are stuck, and somebody else goes wherever we push: then that is us."""
        push = self.sent[-2]; s = self.body(); n = np.hypot(*push) or 1; v = self.speed or 5 * s
        for o in self.things:
            along, off = (o.vx * push[0] + o.vy * push[1]) / n, abs(o.vx * push[1] - o.vy * push[0]) / n
            if any(push) and .5 * v < along < 1.5 * v and off < .35 * along and .4 * s < max(o.w, o.h) < 2 * s: o.obeyed += 1
            elif any(push): o.obeyed = max(0, o.obeyed - 1)
            if o.obeyed > 2 and self.stay > 2: self.pos = (o.x, o.y); self.faces = [self.patch(*self.pos)]; self.bumps = self.stay = 0; self.trust = 2; self.centred = 0; self.things = [q for q in self.things if q is not o]; return
    def cell(self): return max(5, int(self.body() / 2.5))
    def bump(self, push):
        """We pushed and stayed put: something solid is there."""
        c, s = self.c or self.cell(), self.body()
        for d in ((push[0], 0), (0, push[1])) if push[0] and push[1] else (push,):
            if not any(d): continue
            x, y = self.pos[0] + d[0] * (.45 * s + .5 * c), self.pos[1] + d[1] * (.45 * s + .5 * c)
            for k in (-1, 0, 1): self.solid[self.cell_at(x + d[1] * k * c * .7, y + d[0] * k * c * .7)] = self.n

    # ---- the ground
    def cell_at(self, x, y): return int((x - self.ox) // self.c) + SIDE // 2, int((y - self.oy) // self.c) + SIDE // 2
    def middle(self, q): return (q[0] - SIDE // 2 + .5) * self.c + self.ox, (q[1] - SIDE // 2 + .5) * self.c + self.oy
    def ground(self):
        """What it costs to walk over each cell: cheap where it looks like ground we have walked on, dear where we were stopped. The map
        keeps what is out of the picture, or dark, by now. Ground in the shade has the same colour, only darker; what is too dark to tell from a wall stays unknown."""
        if self.c != self.cell(): self.c = self.cell(); self.land[:] = 0; self.went[:] = 0; self.solid = {}; self.trail = []; self.target = None; self.tried = []
        c = self.c; H, W = self.eye.gray.shape; look = self.bg if self.bg is not None else self.eye.img; X, Y = self.ox % c, self.oy % c; nx, ny = (W - X) // c, (H - Y) // c; I, J = self.cell_at(X, Y); s = self.body()
        if I < 0 or J < 0 or I + nx > SIDE or J + ny > SIDE: self.land[:] = 0; self.went[:] = 0; self.ox, self.oy = X, Y; self.solid = {}; self.target = None; I, J = self.cell_at(X, Y)
        small = cv2.resize(look[Y:Y + ny * c, X:X + nx * c], (nx, ny), interpolation=cv2.INTER_AREA).astype(np.float32); light = small.max(2); self.dim = float((light < 14).mean())
        if self.pos and self.trust > 3:
            i, j = self.cell_at(self.pos[0], self.pos[1] + .35 * s); self.trail = self.trail[-12:] + [(i, j)]; i, j = self.trail[0][0] - I, self.trail[0][1] - J; x, y = self.middle(self.trail[0])
            if len(self.trail) > 6 and self.trail[0] != self.trail[-1] and 0 <= i < nx and 0 <= j < ny and self.sure[min(H - 1, int(y)), min(W - 1, int(x))] and not self.like_floor(small[j, i], 9) and (self.dim < .3 or light[j, i] > .62 * light[max(0, j - 5):j + 6, max(0, i - 5):i + 6].max()):
                self.strange = (self.strange + [(self.trail[0], small[j, i].copy())])[-3:] if not self.strange or self.strange[-1][0] != self.trail[0] else self.strange      # new ground counts once we have crossed a few cells of it: one cell may be the foot of a wall
                if not self.floor or len(self.strange) > 2 and max(float(np.abs(a[1] - b[1]).max()) for a in self.strange for b in self.strange) < 16: self.floor = self.floor[-23:] + [small[j, i].copy()]; self.strange = []
        if self.floor and not self.learned: self.learned = True; self.land[:] = 0; self.went[:] = 0; self.target = None      # until now everything counted as ground
        now = np.full((ny, nx), 2.0, np.float32); ys, xs = np.ogrid[:ny, :nx]; x, y = self.pos or (W / 2, H / 2); far = np.hypot((xs + .5) * c + X - x, (ys + .5) * c + Y - y)
        if self.floor:
            F = np.array(self.floor, np.float32)[:, None, None]; k = np.clip((small * F).sum(3) / np.maximum(1, (F * F).sum(3)), .55, 1.15)[..., None]; d = np.abs(small - k * F).max(3).min(0); now = 1 + 7 * np.clip((d - 12) / 30, 0, 1); self.bright = float(np.median(F.max(3)))
            if self.dim > .3: now[(light < .5 * self.bright) & (d > 4)] = 8
        else: self.bright = 60.0; now[light < 14] = 8
        part = self.land[J:J + ny, I:I + nx]; tell = (light > 14) & ((light > .5 * self.bright) | (far < 3.2 * s)) if self.dim > .3 else np.ones_like(light, bool)
        if self.hud is not None: part[(q := cv2.resize(cv2.dilate((self.hud[Y:Y + ny * c, X:X + nx * c] > 4).astype(np.float32), np.ones((9, 9), np.uint8)), (nx, ny), interpolation=cv2.INTER_AREA) > .3)] = 0; tell &= ~q
        if self.pos is None: tell[:] = False                                      # it may be a message, or a place we have not entered yet
        part[tell] = now[tell]
        q = (small[..., 0] // 24).astype(np.int16) * 121 + (small[..., 1] // 24).astype(np.int16) * 11 + (small[..., 2] // 24).astype(np.int16); self.tint[J:J + ny, I:I + nx][tell] = q[tell]
        self.solid = {q: n for q, n in self.solid.items() if n > self.n - 60}; self.ways = None; self.box = (I, J, nx, ny)
        view = np.where(part > 0, part, 4.9)
        for (i, j) in self.solid:
            if 0 <= j - J < ny and 0 <= i - I < nx: view[j - J, i - I] = 60
        self.cost = view.astype(np.float32); self.cost_at = (X, Y); return self.cost
    def price(self, x, y):
        """What the ground costs at a place in the picture (or an array of places); outside it is a wall."""
        G = self.cost; X, Y = self.cost_at; i, j = np.floor((np.asarray(x) - X) / self.c).astype(int), np.floor((np.asarray(y) - Y) / self.c).astype(int); ok = (i >= 0) & (j >= 0) & (i < G.shape[1]) & (j < G.shape[0]); return np.where(ok, G[np.clip(j, 0, G.shape[0] - 1), np.clip(i, 0, G.shape[1] - 1)], 60.0)
    def spread(self):
        """How dear it is to get to every cell around, and by which cell one gets there."""
        if self.ways is not None: return self.ways
        x, y = self.soon(); a = self.cell_at(x, y) if float(self.price(x, y)) < 5 else self.cell_at(*self.pos); known = np.nonzero(self.land.any(0))[0], np.nonzero(self.land.any(1))[0]; i0, i1, j0, j1 = max(a[0] - 60, int(known[0][0]) - 1, 0), min(a[0] + 60, int(known[0][-1]) + 2, SIDE), max(a[1] - 45, int(known[1][0]) - 1, 0), min(a[1] + 45, int(known[1][-1]) + 2, SIDE)
        G = self.land[j0:j1, i0:i1].copy(); none = G == 0; G[none] = 8
        for (i, j) in self.solid:
            if i0 <= i < i1 and j0 <= j < j1: G[j - j0, i - i0] = 60
        G = cv2.dilate(G, BOX) * .7 + G * .3; G[none] += 12; h, w = G.shape; L = G.tolist(); q = (min(w - 1, max(0, a[0] - i0)), min(h - 1, max(0, a[1] - j0))); best = {q: 0.0}; todo = [(0.0, q)]; back = {}; done = 0
        while todo and done < 3500:
            d, q = heapq.heappop(todo)
            if d > best[q]: continue
            i, j = q; done += 1
            for u, v in WAYS[1:]:
                x, y = i + u, j + v
                if not (0 <= x < w and 0 <= y < h): continue
                n = d + L[y][x] * (1.42 if u and v else 1)
                if n < best.get((x, y), 1e9): best[x, y] = n; back[x, y] = q; heapq.heappush(todo, (n, (x, y)))
        D = np.full((h, w), 9e5, np.float32)
        for (i, j), d in best.items(): D[j, i] = d
        self.ways = D, back, (i0, j0); return self.ways
    def way(self, goal):
        """The cheapest way there; returns the point to head for next."""
        D, back, (i0, j0) = self.spread(); b = self.cell_at(*goal); h, w = D.shape; q = (min(w - 1, max(0, b[0] - i0)), min(h - 1, max(0, b[1] - j0))); path = [q]
        while q in back: q = back[q]; path.append(q)
        x, y = self.middle((path[max(0, len(path) - 8)][0] + i0, path[max(0, len(path) - 8)][1] + j0)); x, y = x - self.pos[0], y - self.pos[1]; self.heading = (int(np.sign(x)), 0) if abs(x) > abs(y) else (0, int(np.sign(y)))
        far = max(3, int(np.ceil(1.2 * (self.speed or 5 * self.body()) * .2 / self.c)))
        if len(path) < far + 2: return goal
        q = path[-1 - far]; return self.middle((q[0] + i0, q[1] + j0))
    def explore(self):
        """Somewhere we have not been: first the nearest edge of what we know, then the odd bits in the walls. Push against those, use them, shoot at them."""
        D, back, (i0, j0) = self.spread(); h, w = D.shape; s, c = self.body(), self.c; a, b = self.cell_at(*self.pos); k = int(2.2 * s / c); self.went[max(0, b - k):b + k + 1, max(0, a - k):a + k + 1] = 1; L = self.land[j0:j0 + h, i0:i0 + w]; I, J, nx, ny = self.box
        self.tried = [z for z in self.tried if z[2] > self.n - 300]              # a door may have opened since
        if self.target is None:
            open_ = (L > 0) & (L < 4); score = np.full((h, w), 9e5, np.float32); edge = open_ & (cv2.dilate(cv2.morphologyEx((L == 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8), borderValue=1), BOX) > 0); score[edge] = D[edge]
            new = cv2.morphologyEx((open_ & (self.went[j0:j0 + h, i0:i0 + w] == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0; score[new] = D[new] - 200      # ground that we see and have never been near comes first
            wall = (L >= 5) & ~new & (cv2.dilate(open_.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            if wall.any(): t = self.tint[j0:j0 + h, i0:i0 + w]; n = np.bincount(t[wall], minlength=1400) / wall.sum(); near = cv2.erode(D, BOX); score[wall] = 60 + near[wall] + 400 * n[t[wall]]
            for (i, j), n, _ in self.tried: r = int(1.5 * s / c) + 1; score[max(0, j - j0 - r):max(0, j - j0 + r + 1), max(0, i - i0 - r):max(0, i - i0 + r + 1)] += 300 * n
            j, i = np.unravel_index(score.argmin(), score.shape)
            if score[j, i] > 5e5: return None
            self.target = [(int(i + i0), int(j + j0)), bool(wall[j, i]), 0, 0, float(D[j, i])]; self.fresh = bool(new[j, i])
        q, wall, at, n, _ = self.target; x, y = self.middle(q); self.target[3] += 1; dx, dy = x - self.pos[0], y - self.pos[1]; close = np.hypot(dx, dy) < (1.25 if wall else .8) * s; self.goal = (x, y); self.why = "to an odd bit of wall" if wall else "to ground we have not been near" if self.fresh else "to the edge of what we know"
        seen = self.land[q[1], q[0]]; gone = self.fresh and self.went[q[1], q[0]] or not self.fresh and not wall and not (self.land[q[1] - 1:q[1] + 2, q[0] - 1:q[0] + 2] == 0).any() or not self.fresh and wall and 0 < seen < 4
        if close: self.target[2] += 1
        if gone or self.target[2] > (11 if wall else 2) or n > 12 + .8 * self.target[4]:
            old = next((t for t in self.tried if t[0] == q), None); self.tried = [t for t in self.tried if t is not old][-40:] + ([(q, (old[1] if old else 0) + 1, self.n)] if not gone else []); self.target = None; return (0, 0) if gone else self.explore() if n else (0, 0)
        if close and wall:
            d = (int(np.sign(dx)), 0) if abs(dx) > abs(dy) else (0, int(np.sign(dy)))
            if at in (5, 6) and self.b.fire: self.target[2] += 1; return (-d[0], -d[1])
            if at > 6 and self.b.fire: self.batter = d
            elif at < 3 and min(abs(dx), abs(dy)) > .2 * s: return (0, int(np.sign(dy))) if d[0] else (int(np.sign(dx)), 0)      # line up with it first
            return d
        return self.walk((x, y))

    # ---- choosing
    def soon(self): v = (self.speed or 5 * self.body()) * .2 * self.part; p = self.sent[-1]; n = max(1, np.hypot(*p)); return self.pos[0] + p[0] * v / n, self.pos[1] + p[1] * v / n
    def foes(self):
        s = self.body(); return [o for o in self.things if not o.mine and o.seen > 1 and max(o.w, o.h) > .38 * s and max(o.w, o.h) < 6 * s and o.far > .5 * s and o.still < 25 and (self.dim < .3 or o.seen > 2 and o.live and min(o.w, o.h) > .4 * s)] + [q for q in self.sitting() if all(np.hypot(o.x - q.x, o.y - q.y) > s for o in self.things if o.far > .5 * s)]
    def dangers(self): return [o for o in self.things if not o.mine and (o.live or o.far > .3 * self.body()) and (o.seen > 0 or max(o.w, o.h) > .5 * self.body())]
    def fight(self, foes):
        """Try each way to go for the next moment: away from what will hit us, in line with what we can hit, not into a corner."""
        s = self.body(); H, W = self.eye.gray.shape; x, y = self.soon(); v = self.speed or 5 * s; bad = self.dangers(); T = np.array([.15, .3, .5, .75]); best = None
        for w in WAYS:
            n = max(1, np.hypot(*w)); X, Y = x + w[0] / n * v * T, y + w[1] / n * v * T; q = 0.0
            for k, t in enumerate(T):
                g = float(self.price(X[k], Y[k]))
                if g > 30: X[k:], Y[k:] = X[max(0, k - 1)], Y[max(0, k - 1)]; q += .5; break
                q += .04 * (g - 1)
            for o in bad:
                lag = .2; gap = np.hypot(o.x + o.vx * (T + lag) - X, o.y + o.vy * (T + lag) - Y) / s - .35 - .35 * max(o.w, o.h) / s; q += float((np.array([1.2, 1, .8, .5]) / (np.maximum(gap, .12) ** 1.5)).sum()) * (.5 if max(o.w, o.h) < .4 * s else 1) * .25
            for o in foes:
                dx, dy = o.x + o.vx * .6 - X[2], o.y + o.vy * .6 - Y[2]; far = np.hypot(dx, dy) / s; off = 0 if self.mouse else min(abs(dx), abs(dy)) / s; q += (min(2.5, off) * .5 + .25 * max(0, far - 5)) / len(foes) * (1.5 if o is self.prey else .7) + (.7 * self.hidden(X[2], Y[2], o.x, o.y) if o is self.prey else 0)
            q += .5 * max(0, 1 - min(X[-1], W - X[-1]) / (2.2 * s)) + .5 * max(0, 1 - min(Y[-1], H - Y[-1]) / (2.2 * s)) - (.12 if w == self.sent[-1] else 0)
            if best is None or q < best[0]: best = (q, w)
        return best[1]
    def hidden(self, x, y, a, b):
        """How much of the way from here to there looks like something shots would hit."""
        n = int(np.hypot(a - x, b - y) / self.c); t = np.linspace(0, 1, n + 2)[2:-2] if n > 4 else ()
        return min(1.0, float((self.price(x + (a - x) * t, y + (b - y) * t) > 5).sum()) / 2) if len(t) else 0.0
    def aim(self, foes):
        """Which way to shoot: at the one most nearly in line with us, where it will be."""
        s = self.body(); x, y = self.soon(); best = None
        for o in foes:
            dx, dy = o.x - x, o.y - y; t = .1 + np.hypot(dx, dy) / (9 * s) ; dx, dy = dx + o.vx * t, dy + o.vy * t; far = np.hypot(dx, dy) / s; off = 0 if self.mouse else max(0, min(abs(dx), abs(dy)) / s - .35 * max(o.w, o.h) / s); q = far * .3 + 2.5 * off + 1.5 * self.hidden(x, y, o.x, o.y)
            if best is None or q < best[0]: best = (q, o, dx, dy, off)
        if best is None: self.prey = None; return None
        for q in self.nests:                                                   # it does not mind being shot: then it is not a foe, and may be a prize
            if best[1].seen == 9 and best[1].x == q[0] and best[1].y == q[1] and best[4] <= .5: q[4] += 1; self.prize(q[0], q[1]) if q[4] == 16 else None
        _, self.prey, dx, dy, off = best; self.spot = (x + dx, y + dy)
        if off > .5: return None
        return (int(np.sign(dx)), 0) if abs(dx) > abs(dy) else (0, int(np.sign(dy)))
    def leave(self):
        """Nobody left: pick up what was dropped, then try the sides, those that lead somewhere new first."""
        s = self.body(); H, W = self.eye.gray.shape; x, y = self.pos; room = self.map.setdefault(self.at, {}); self.goal_n += 1
        todo = [d for d in self.drops if d[2] < 25] if self.fetches < 5 + (self.n - self.since) // 200 or self.fetching == self.n - 1 else []
        if self.dim > .3 or self.follows: todo = [d for d in todo if np.hypot(d[0] - x, d[1] - y) < 4.5 * s and float(self.price(d[0], d[1])) < 5]
        if todo:
            self.fetches += self.fetching != self.n - 1; self.fetching = self.n
            d = min(todo, key=lambda d: abs(d[0] - x) + abs(d[1] - y)); d[2] += 1 + 2 * (self.dim > .3) + 5 * (abs(d[0] - x) + abs(d[1] - y) < .6 * s); self.done += [(d[0], d[1])] * int(d[2] >= 25); self.goal = (d[0], d[1]); self.trying = None; self.why = "fetching something new"; return self.walk(self.goal)
        if self.dim > .3 or self.follows or self.one and min(room.get(q, 0) for q in SIDES) > 0:      # dark, or no way out at the sides: look for one
            push = self.explore()
            if push is not None: return push
        if self.trying is None or self.goal_n > self.limit or self.pushing > 5:
            if self.trying: room[self.trying] = room.get(self.trying, 0) + 1
            top = max(1.0, max(q for _, q in self.openings().values()))
            def dull(side):
                d = SIDES[side]; there = (self.at[0] + d[0], self.at[1] + d[1]); return 6 * room.get(side, 0) + (1 + .7 * min(6, self.map[there].get("been", 0)) if there in self.map else 0) + 1.6 * (1 - self.openings()[side][1] / top) + (abs(x - W / 2 - d[0] * W / 2) + abs(y - H / 2 - d[1] * H / 2)) / (W + H)
            self.trying = min(SIDES, key=dull); self.goal_n = self.pushing = 0; self.limit = 25 + int(5 * W / max(1, self.speed or 5 * s))
        # most ways out are in the middle of a side; if not, whatever breaks the pattern of the wall
        d = SIDES[self.trying]; mid = self.openings()[self.trying][0] if room.get(self.trying, 0) % 2 else (W / 2 if d[1] else H / 2)
        self.goal = (W / 2 + d[0] * W * .5, mid) if d[0] else (mid, H / 2 + d[1] * H * .5); self.why = f"trying the way {self.trying}"
        off = abs(y - mid) if d[0] else abs(x - mid); near = abs(self.goal[0] - x) if d[0] else abs(self.goal[1] - y)
        if off < .35 * s and near < 3.5 * s: self.pushing += self.bumps > 0; return d
        if near < 3.5 * s: return (0, int(np.sign(mid - y))) if d[0] else (int(np.sign(mid - x)), 0)
        return self.walk((self.goal[0] - d[0] * 3 * s, mid) if d[0] else (mid, self.goal[1] - d[1] * 3 * s))
    def openings(self):
        """Along each side of the picture, the stretch near the middle that breaks the pattern of the wall."""
        if self.cells is not None and self.cells[0] > self.n - 10: return self.cells[1]
        img = (self.bg if self.bg is not None else self.eye.img).astype(np.float32); H, W = img.shape[:2]; s = self.body(); d = int(1.5 * s); out = {}
        for side, strip in (("left", img[:, :d]), ("right", img[:, -d:]), ("up", img[:d].transpose(1, 0, 2)), ("down", img[-d:].transpose(1, 0, 2))):
            n = len(strip); q = np.abs(strip - np.median(strip, 0)).max(2).mean(1); k = max(3, int(s)); q = cv2.blur(q.reshape(-1, 1), (1, k)).ravel(); a = int(.15 * n); z = q - .6 * q.max() * np.abs(np.arange(n) / n - .5); i = a + int(z[a:n - a].argmax()); lo = max(0, i - int(1.6 * s)); hot = np.nonzero(q[lo:i + int(1.6 * s)] > .6 * q[i])[0]; m = lo + float(hot.mean() if len(hot) else i - lo)
            c = slice(int(n / 2 - .6 * s), int(n / 2 + .6 * s)); out[side] = (n / 2 if abs(m - n / 2) < .8 * s else m, float(q[c].mean() - np.median(q)))
        self.cells = (self.n, out); return out
    def walk(self, goal):
        tx, ty = self.way(goal); x, y = self.soon(); s = self.body(); dx, dy = tx - x, ty - y; m = max(abs(dx), abs(dy), 1e-6)
        if m < .12 * s: return (0, 0)
        self.next_part = min(1.0, max(.25, m / max(1e-6, (self.speed or 5 * s) * .2)))      # do not overshoot
        return (int(np.sign(dx)) if abs(dx) > .4 * m else 0, int(np.sign(dy)) if abs(dy) > .4 * m else 0)

    def go(self, push, shot=None):
        self.part, self.next_part = self.next_part, 1.0; ms = int(np.ceil(self.part * 4)) * 50; self.part = ms / 200; hit, self.batter = self.batter, None; p = self.prog(); d, f = self.b.dirs, self.b.fire_dirs
        if self.reload and (self.rounds > 8 or self.rounds > 2 and self.n - self.flew > 3):      # out of shots, or nothing flies any more
            self.rounds = 0; self.flew = self.n; self.sent = self.sent[-5:] + [(0, 0)]; self.shots = self.shots[-5:] + [None]; return p.tap(self.reload, 100, 100)
        if self.one and (shot or hit) and (self.b.fire or self.b.act):              # face it and shoot. Some guns fire once for each press
            shot = shot or hit; way = [d.get(k) for k in NAMES[shot]]; key = self.b.fire or self.b.act; self.sent = self.sent[-5:] + [(0, 0)]; self.shots = self.shots[-5:] + [shot]; self.rounds += 1; self.idle = 0
            for on in (1, 0, 1, 0) if self.taps else (1, 1, 1, 1): p.hold(way + [key] * on, 50)
            return p
        shot = shot or hit if not self.one else None; self.idle += 1
        if self.reload and self.rounds and self.idle > 3: self.rounds = 0; self.sent = self.sent[-5:] + [(0, 0)]; self.shots = self.shots[-5:] + [None]; return p.tap(self.reload, 100, 100)
        keys = [d.get(k) for k in NAMES[push]]; k = self.eye.k; self.sent = self.sent[-5:] + [push]; self.shots = self.shots[-5:] + [shot]
        if shot: self.rounds += 1; self.idle = 0
        if self.mouse and shot is not None:
            at = (self.spot[0] * k, self.spot[1] * k); 
            if self.b.fire and self.b.fire[0] != "@": return p.hold(keys + [self.b.fire], 150, at).hold(keys, 50, at)
            return p.hold(keys, 150, at, "left").hold(keys, 50, at)
        if self.use: return p.hold(keys + [self.use], min(ms, 100)).hold(keys, ms - 100).hold((), 200 - ms)
        return p.hold(keys + ([f.get(NAMES[shot][0])] if shot and f else []), ms).hold([f.get(NAMES[shot][0])] if shot and f else (), 200 - ms)

    def step(self):
        e = self.eye; self.n += 1; t = e.t
        if self.t0 is None: self.t0 = self.good_at = t
        if self.last_t is not None and t - self.last_t > .65: self.new_room(); self.pos = None; self.sent = [(0, 0)] * 4; self.good_at = t
        self.last_t = t
        if self.other is not None:                                                # this was getting us nowhere: let the all-rounder have a go
            if t < self.other_until: self.why = "letting somebody else try"; return self.other.step()
            self.other = None; self.good_at = t; self.new_room(); self.pos = None; self.faces = []; self.floor = []
        if t - self.good_at > 75 or t - max(self.found_at, self.t0) > 25: self.other = Wander(self.a); self.other_until = t + 25; return self.other.step()
        dx, dy = self.slid = self.slide(); self.rolls = .98 * self.rolls + (abs(dx) + abs(dy) > 0); H, W = e.gray.shape
        if (dx or dy) and self.bg is not None:
            moved = cv2.absdiff(e.gray, cv2.warpAffine(e.prev, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)) > 20; stayed = (e.diff < 8) & (cv2.morphologyEx(e.gray, cv2.MORPH_GRADIENT, BOX) > 30)      # what stays put while the view moves is a frame or a counter, not part of the place
            if self.hud is None or self.hud.shape != moved.shape: self.hud = np.zeros(moved.shape, np.float32)
            if self.pos is None or self.trust < 3: k = np.ones((9, 9), np.uint8); self.camera(moved & (e.gray <= cv2.add(cv2.dilate(e.prev, k), 6)) & (e.gray >= cv2.subtract(cv2.erode(e.prev, k), 6)), dx, dy)      # it may lag a little
            ys, xs = np.ogrid[:H, :W]; x, y = self.pos or (W / 2, H / 2); moved &= np.maximum(np.abs(xs - x), np.abs(ys - y)) > 4 * self.body(); self.hud += (moved & stayed) - 1.0 * (moved & (e.diff > 20)); np.clip(self.hud, 0, 9, self.hud)
            M = np.float32([[1, 0, dx], [0, 1, dy]]); self.bg = cv2.warpAffine(self.bg, M, (W, H)); self.sure = cv2.warpAffine(self.sure.astype(np.uint8), M, (W, H)) > 0; e.prev_img = cv2.warpAffine(e.prev_img, M, (W, H)); e.prev = cv2.warpAffine(e.prev, M, (W, H), borderMode=cv2.BORDER_REPLICATE); e.diff = cv2.absdiff(e.gray, e.prev); self.age = cv2.warpAffine(self.age, M, (W, H)); self.ox += dx; self.oy += dy
            self.was = self.pos or (-999, -999)                                    # a view that follows us keeps us where we are in the picture
            if self.pos: self.pos = (self.pos[0] + dx, self.pos[1] + dy)
            for o in self.things: o.x += dx; o.y += dy; o.x0 += dx; o.y0 += dy
            self.drops = [[d[0] + dx, d[1] + dy, d[2]] for d in self.drops]; self.nests = [[q[0] + dx, q[1] + dy, *q[2:]] for q in self.nests]; self.done = [(a + dx, b + dy) for a, b in self.done]; self.good_at = max(self.good_at, t - 40)
        elif self.bg is not None and self.n - self.since > 4 and self.elsewhere():      # another room
            if self.trying and e.change > .1: d = SIDES[self.trying]; self.map.setdefault(self.at, {}).update({self.trying: 0}); self.at = (self.at[0] + d[0], self.at[1] + d[1]); self.good_at = t; self.hint = (W - self.pos[0] if d[0] else self.pos[0], H - self.pos[1] if d[1] else self.pos[1]) if self.pos else None; self.trust = min(4, self.trust); self.pos = None; room = self.map.setdefault(self.at, {}); room["been"] = room.get("been", 0) + 1
            elif self.drops or self.dim > .3: self.map = {}; self.at = (0, 0); self.pos = None; self.good_at = t
            self.floor = [] if self.follows else self.floor; self.alien = 0; self.trying = None; self.new_room(); self.why = "a new room"; return self.go((0, 0))
        if self.bg is None and e.change > .1 and self.n - self.since < 8: self.why = "waiting for the picture to settle"; return self.go((0, 0))
        if self.in_game and self.lost_for == 0 and t - self.moved_at < 12: self.alive = t      # pushing at a door is not a frozen screen
        mask = self.learn_room(); self.find_me(); self.centre(mask); self.follow(mask); self.double() if self.pos else None; self.ground()
        self.calm = self.calm + 1 if e.change < .0005 else 0
        if self.pos is None and self.n % 10 == 9 and t - self.found_at > 1.5 or self.calm > 3:       # perhaps a message is waiting to be read
            self.why = "maybe a message to dismiss"; self.sent = self.sent[-5:] + [(0, 0)]; self.shots = self.shots[-5:] + [None]
            self.calm = 0; return self.prog().click(e.W * .5, e.H * .4) if self.mouse else self.prog().tap(self.b.fire or self.b.act or "Space", 100, 100)
        if self.pos is None:
            self.why = "who am I?"; probe = ((1, 0), (0, 1), (-1, 0), (0, -1)); return self.go(probe[self.n // 3 % 4])
        if t - max(self.moved_at, self.asked) > 4 and self.lost_for == 0: self.asked = t; self.trust = min(self.trust, 1); self.proving = 0      # nothing has obeyed us for a while: perhaps we follow the wrong one
        if self.trust < 4 and self.lost_for == 0 and self.n - self.since > 0 and self.proving < 14:      # a few plain steps first: does it follow?
            self.proving += 1; open_ = [w for w in WAYS[1:5] if float(self.price(self.pos[0] + w[0] * 1.3 * self.body(), self.pos[1] + w[1] * 1.3 * self.body())) < 5] or WAYS[1:5]; self.why = "is that really me?"; return self.go(open_[self.n // 3 % len(open_)])
        if self.trust >= 4: self.proving = 0
        foes = self.foes()
        if self.follows or self.dim > .3: x, y = self.pos; foes = [o for o in foes if np.hypot(o.x - x, o.y - y) < 9 * self.body() and self.hidden(x, y, o.x, o.y) < 1]      # in a larger place, those out of sight can wait
        self.battle = self.battle + 1 if foes else max(0, self.battle - 2)
        if self.battle > 45 and (self.follows or self.dim > .3): self.battle = 0; self.hush = self.n + 50      # so long, and still not over: perhaps there is nobody
        if self.n < self.hush: foes = [o for o in foes if np.hypot(o.x - self.pos[0], o.y - self.pos[1]) < 2.5 * self.body()]
        shot = self.aim(foes)
        close = any((o.seen > 0 if self.dim < .3 else o.far > .6 * self.body()) and np.hypot(o.vx, o.vy) > self.body() and np.hypot(o.x + .3 * o.vx - self.pos[0], o.y + .3 * o.vy - self.pos[1]) < 2.2 * self.body() for o in self.dangers())
        if foes or close: self.quiet = 0 if foes else self.quiet; self.trying = self.trying if not foes else None; push = shot if self.one and shot else self.fight(foes); shot = shot if shot or not self.one else None; self.why = f"{len(foes)} foes, {len(self.things)} moving"; self.goal = None; return self.go(push, shot)
        self.quiet += 1; known = int(np.count_nonzero(self.land)) if self.n % 5 == 0 else 0
        if known > self.most + 25: self.most = known; self.good_at = t
        if self.quiet < 4: self.why = "looking round"; return self.go(self.fight([]))
        n, w = self.kick; self.spots = self.spots[-9:] + [self.pos]
        if n > 13: self.kick = (n - 1, w); self.why = "stuck: a step back first"; return self.go((-w[0], -w[1]))      # too close, and we hit ourselves
        if n > 9: self.kick = (n - 1 if n > 10 else 0, w); self.batter = w; self.why = "stuck: shoot at whatever it is"; return self.go(w)
        if n: self.kick = (n - 1, w); self.why = "stuck: another way"; return self.go(w)
        push = self.leave()
        if len(self.spots) > 9 and np.ptp([q[0] for q in self.spots]) + np.ptp([q[1] for q in self.spots]) < .6 * self.body():      # walking on the spot
            x, y = self.pos; q = tuple(v // 3 for v in self.cell_at(x, y)) + push
            if self.heading and any(self.heading) and self.trying is None: push = self.heading      # where the way goes on, not the last sidestep
            q = q[:2] + push
            if any(push) and not any(z == q and n > self.n - 100 for z, n in self.shot_at) and (self.b.fire or self.b.fire_dirs): self.shot_at = self.shot_at[-30:] + [(q, self.n)]; self.kick = (15, push if not (push[0] and push[1]) else (push[0], 0)); self.spots = []; return self.go(push)
            self.solid.update({self.cell_at(x + push[0] * r * self.c, y + push[1] * r * self.c): self.n for r in (2, 3)}); self.target = None if self.rng.random() < .3 else self.target; self.kick = (3, self.rng.choice(WAYS[1:])); self.spots = []
        return self.go(push)
