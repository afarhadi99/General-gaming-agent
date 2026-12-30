"""Rooms and arenas seen from above where one set of keys walks and another set (or the mouse) shoots. Learn what the empty room looks
like, know ourselves by what goes where our keys push, keep moving while we shoot, and leave through the sides once nothing is left."""
import heapq
import cv2, numpy as np
from skills import Skill, Wander

WAYS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)); SIDES = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
NAMES = {(-1, 0): ("left",), (1, 0): ("right",), (0, -1): ("up",), (0, 1): ("down",), (-1, -1): ("left", "up"), (1, -1): ("right", "up"), (-1, 1): ("left", "down"), (1, 1): ("right", "down"), (0, 0): ()}
BOX = np.ones((3, 3), np.uint8)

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
        if g and g["n"] == n and len(g["dirs"]) > 1 and g["hits"] >= 4: self.guesses = []; return float(g["x"]), float(g["y"])
        return None

class Tracker:
    """Keeps hold of us by what we look like, for places where we are hard to cut out from what is around us."""
    def __init__(self, e, x, y, w, h): self.w, self.h = int(w) // 2 + 2, int(h) // 2 + 2; self.faces = [self.patch(e, x, y)]; self.pos = (x, y); self.lost = 0; self.good = 0
    def patch(self, e, x, y): w, h = self.w, self.h; img = cv2.copyMakeBorder(e.img, h, h, w, w, cv2.BORDER_REPLICATE); return img[int(y):int(y) + 2 * h + 1, int(x):int(x) + 2 * w + 1].copy()
    def update(self, e, step, slid):
        """step: how far our keys should have taken us. A wall may have stopped us, so standing still is as likely."""
        H, W = e.gray.shape; w, h = self.w, self.h; s = w + h; x, y = self.pos[0] + slid[0], self.pos[1] + slid[1]; gx, gy = x + step[0], y + step[1]; far = int(np.hypot(*step) + (.6 + .4 * min(self.lost, 6)) * s)
        x0, x1, y0, y1 = max(0, int(x) - far), min(W, int(x) + far + 1), max(0, int(y) - far), min(H, int(y) + far + 1)
        if x1 - x0 < 4 or y1 - y0 < 4: self.lost += 1; return None
        area = cv2.copyMakeBorder(e.img, h, h, w, w, cv2.BORDER_REPLICATE)[y0:y1 + 2 * h, x0:x1 + 2 * w]; ys, xs = np.mgrid[y0:y1, x0:x1]; off = .2 * np.minimum(np.hypot(xs - gx, ys - gy), np.hypot(xs - x, ys - y)) / far; best = None
        for f in self.faces:
            q = cv2.matchTemplate(area, f, cv2.TM_CCOEFF_NORMED)[:y1 - y0, :x1 - x0]; z = q - off; j, i = np.unravel_index(z.argmax(), z.shape)
            if best is None or z[j, i] > best[0]: best = (float(z[j, i]), float(q[j, i]), float(i + x0), float(j + y0))
        if best[1] < (.5 if self.lost < 4 else .65): self.lost += 1; self.good = 0; return None
        self.pos = best[2:]; self.lost = 0; self.good += 1; now = self.patch(e, *self.pos)
        if best[1] > .85: k = max(range(len(self.faces)), key=lambda i: float(cv2.matchTemplate(now, self.faces[i], cv2.TM_CCOEFF_NORMED)[0, 0])); self.faces[k] = cv2.addWeighted(self.faces[k], .9, now, .1, 0)
        elif best[1] < .72 and self.good > 3 and np.hypot(self.pos[0] - x, self.pos[1] - y) > .1 * s and len(self.faces) < 8: self.faces.append(now)      # another side of us
        return self.pos

class Rooms(Skill):
    name = "rooms"
    def __init__(self, a):
        super().__init__(a); self.n = 0; self.sent = [(0, 0)] * 4; self.shots = [None] * 4; self.faces, self.size, self.speed, self.pace = [], None, None, []
        self.mouse = not self.b.fire_dirs; self.pos = None; self.trust = 0; self.lost_for = 0; self.t0 = None; self.found_at = -99.0; self.floor = []; self.at = (0, 0); self.map = {}; self.trying = None; self.last_t = None
        self.other = None; self.other_until = 0.0; self.good_at = None; self.kills = 0; self.hint = None; self.centred = 0; self.finder = Finder(); self.new_room()
    def new_room(self):
        self.bg = None; self.things = []; self.drops = []; self.solid = {}; self.since = self.n; self.quiet = 0; self.goal = None; self.goal_n = self.pushing = 0; self.bumps = 0; self.cells = None; self.trail = []; self.nests = []; self.done = []; self.spots = []; self.kick = (0, (0, 0))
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
        if e.prev is None or e.change < .04: return 0, 0
        H, W = e.gray.shape; m = max(12, H // 10); a, b = cv2.resize(e.prev, (W // 2, H // 2)), cv2.resize(e.gray, (W // 2, H // 2)); m //= 2; t = a[2 * m:-2 * m, 2 * m:-2 * m]
        q = cv2.matchTemplate(b[m:-m, m:-m], t, cv2.TM_SQDIFF).astype(np.float32) / t.size; j, i = np.unravel_index(q.argmin(), q.shape); here = q[m, m]
        return (0, 0) if q[j, i] > .5 * here or here < 20 else (int(i - m) * 2, int(j - m) * 2)
    def learn_room(self):
        """The empty room: whatever has stood still for a while. We ourselves are never part of it."""
        e = self.eye; img = e.img
        if self.bg is None or self.bg.shape != img.shape: self.bg = img.copy(); self.age = np.zeros(img.shape[:2], np.int16); self.sure = np.zeros(img.shape[:2], bool); return np.zeros(img.shape[:2], np.uint8)
        same = cv2.absdiff(img, e.prev_img).max(2) < 14 if e.prev_img is not None and e.prev_img.shape == img.shape else np.zeros(img.shape[:2], bool)
        self.age = np.where(same, self.age + 1, 0); ready = self.age >= np.where(self.sure, 7, 2)
        if self.pos is not None: s = self.body(); x, y = self.pos; ready[max(0, int(y - .8 * s)):int(y + .8 * s) + 1, max(0, int(x - .7 * s)):int(x + .7 * s) + 1] = False
        off = cv2.absdiff(img, self.bg).max(2)
        if (off > 34).mean() > .03: off, shaken = self.steady(off); ready &= not shaken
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
            if a < max(4, .012 * s * s): break
            if w > .5 * W or h > .5 * H or a > 12 * s * s: continue
            if self.pos and abs(ce[i][0] - self.pos[0]) < .55 * s and abs(ce[i][1] - self.pos[1]) < .7 * s: continue
            now.append(Mover(float(ce[i][0]), float(ce[i][1]), float(w), float(h))); now[-1].live = float((e.diff[y:y + h, x:x + w] > 12).mean()) > .08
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
                dx, dy = b.x - self.pos[0], b.y - self.pos[1]; along, off = dx * fired[0] + dy * fired[1], abs(dx * fired[1] - dy * fired[0]); b.mine = along > 0 and off < .5 * s + .12 * along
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
        if not self.seen_to(x, y): self.drops = [d for d in self.drops if abs(d[0] - x) + abs(d[1] - y) > s][-7:] + [[x, y, 0]]
    def nest(self, x, y):
        if self.seen_to(x, y): return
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
        if got: self.pos = got; self.faces = [self.patch(*self.pos)]; self.trust = 2; self.lost_for = 0; self.found_at = self.eye.t; self.size = self.size or self.body(); self.centred = 0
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
        ok = self.centred and abs(best[3] - self.size) < .25 * self.size; self.size = best[3] if not ok else .6 * self.size + .4 * best[3]; self.pos = best[1:3]; self.faces = [self.patch(*self.pos)]; self.centred = self.centred + 1 if ok else 1; self.sized = True
    def patch(self, x, y):
        r = int(.5 * self.body()); img = cv2.copyMakeBorder(self.eye.img, r, r, r, r, cv2.BORDER_REPLICATE); return img[int(y):int(y) + 2 * r + 1, int(x):int(x) + 2 * r + 1].copy()
    def seek(self, wide=False):
        """Where are we now? Look for what we looked like near where we should be."""
        e, s = self.eye, self.body(); H, W = e.gray.shape; push = self.sent[-2]; v = (self.speed or 5 * s) * e.dt; r = self.faces[0].shape[0] // 2
        if self.pos is None: wide = True; gx, gy = self.hint or (W / 2, H / 2)
        else: gx, gy = self.pos[0] + push[0] * v * .7, self.pos[1] + push[1] * v * .7
        far = int((.9 + .5 * min(self.lost_for, 4)) * s + .5 * v) if not wide else max(H, W); x0, x1, y0, y1 = max(0, int(gx) - far), min(W, int(gx) + far + 1), max(0, int(gy) - far), min(H, int(gy) + far + 1)
        area = cv2.copyMakeBorder(e.img, r, r, r, r, cv2.BORDER_REPLICATE)[y0:y1 + 2 * r, x0:x1 + 2 * r]; best = None
        if area.shape[0] <= 2 * r + 1 or area.shape[1] <= 2 * r + 1: return None
        ys, xs = np.mgrid[y0:y1, x0:x1]; near = (.4 * np.hypot(xs - gx, ys - gy) / W if self.hint else 0) if wide else .25 * np.hypot(xs - gx, ys - gy) / far
        still = 0 if self.bg is None or wide else .35 * (cv2.blur((cv2.absdiff(e.img, self.bg).max(2) > 30).astype(np.float32), (2 * r + 1, 2 * r + 1))[y0:y1, x0:x1] < .12)      # empty floor is not us
        for f in self.faces:
            q = cv2.matchTemplate(area, f, cv2.TM_CCOEFF_NORMED)[:y1 - y0, :x1 - x0]; z = q - near - still; j, i = np.unravel_index(z.argmax(), z.shape)
            if best is None or z[j, i] > best[0]: best = (float(z[j, i]), float(q[j, i]), float(i + x0), float(j + y0))
        return best
    def find_me(self):
        if not self.faces: return self.who()
        e, s = self.eye, self.body(); push = self.sent[-2]; got = self.seek(self.pos is None or self.lost_for > 8)
        if got and got[1] > (.55 if self.pos and self.lost_for < 5 else .68):
            was = self.pos; self.pos = got[2:]; self.lost_for = 0; self.hint = None; self.found_at = e.t
            if self.bumps: pass                                                   # pushed against something, perhaps half hidden: not the moment to learn how we look
            elif got[1] > .85: k = max(range(len(self.faces)), key=lambda i: float(cv2.matchTemplate(self.patch(*self.pos), self.faces[i], cv2.TM_CCOEFF_NORMED)[0, 0])); self.faces[k] = cv2.addWeighted(self.faces[k], .9, self.patch(*self.pos), .1, 0)
            elif got[1] < .75 and len(self.faces) < 7 and self.trust > 5: self.faces.append(self.patch(*self.pos))
            if was:
                dx, dy = self.pos[0] - was[0], self.pos[1] - was[1]; d = np.hypot(dx, dy)
                if any(push) and self.sent[-3] == push:
                    along = (dx * push[0] + dy * push[1]) / np.hypot(*push)
                    if along > .25 * s and abs(dx * push[1] - dy * push[0]) < .5 * along: self.trust = min(12, self.trust + 1); self.pace = (self.pace + [d / e.dt])[-20:]; self.speed = float(np.median(self.pace)); self.bumps = 0; self.alive = e.t
                    elif d > .3 * s: self.trust -= 1
                    else: self.trust -= .25 if self.trust > 3 else .5; self.bumps += 1; self.bump(push) if self.bumps > 1 else None
                if self.trust < -2: self.faces = []; self.pos = None; self.trust = 0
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
            if o.obeyed > 2 and self.bumps > 2: self.pos = (o.x, o.y); self.faces = [self.patch(*self.pos)]; self.bumps = 0; self.trust = 2; self.centred = 0; self.things = [q for q in self.things if q is not o]; return
    def cell(self): return max(5, int(self.body() / 2.5))
    def bump(self, push):
        """We pushed and stayed put: something solid is there."""
        c, s = self.cell(), self.body()
        for d in ((push[0], 0), (0, push[1])) if push[0] and push[1] else (push,):
            if not any(d): continue
            x, y = self.pos[0] + d[0] * (.45 * s + .5 * c), self.pos[1] + d[1] * (.45 * s + .5 * c)
            for k in (-1, 0, 1): q = (int((x + d[1] * k * c * .7) // c), int((y + d[0] * k * c * .7) // c)); self.solid[q] = self.n

    # ---- the ground
    def ground(self):
        """What it costs to walk over each cell: cheap where it looks like ground we have walked on, dear where we were stopped."""
        c = self.cell(); H, W = self.eye.gray.shape; look = self.bg if self.bg is not None else self.eye.img; small = cv2.resize(look, (W // c, H // c), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self.pos and self.trust > 3:
            i, j = int(self.pos[0] // c), int(self.pos[1] // c); self.trail = self.trail[-12:] + [(i, j)]; i, j = self.trail[0]
            if len(self.trail) > 6 and (i, j) != self.trail[-1] and 0 <= j < small.shape[0] and 0 <= i < small.shape[1] and self.sure[min(H - 1, j * c + c // 2), min(W - 1, i * c + c // 2)] and not self.like_floor(small[j, i], 9): self.floor = self.floor[-23:] + [small[j, i].copy()]
        cost = np.full(small.shape[:2], 2.0, np.float32)
        if len(self.floor) > 2: d = np.min([np.abs(small - f).max(2) for f in self.floor], 0); cost = 1 + 7 * np.clip((d - 12) / 30, 0, 1)
        self.solid = {q: n for q, n in self.solid.items() if n > self.n - 150}
        for (i, j) in self.solid:
            if 0 <= j < cost.shape[0] and 0 <= i < cost.shape[1]: cost[j, i] = 60
        self.cost = cost.astype(np.float32); return self.cost
    def way(self, goal):
        """The cheapest way there; returns the point to head for next."""
        c = self.cell(); G = cv2.dilate(self.cost, BOX) * .7 + self.cost * .3; h, w = G.shape; clip = lambda x, y: (min(w - 1, max(0, int(x // c))), min(h - 1, max(0, int(y // c)))); a, b = clip(*self.pos), clip(*goal)
        if a == b: return goal
        G = G.tolist(); best = {b: 0.0}; todo = [(0.0, b)]; back = {}
        while todo:
            d, q = heapq.heappop(todo)
            if q == a: break
            if d > best[q]: continue
            i, j = q
            for u, v in WAYS[1:]:
                x, y = i + u, j + v
                if not (0 <= x < w and 0 <= y < h): continue
                n = d + G[y][x] * (1.42 if u and v else 1)
                if n < best.get((x, y), 1e9): best[x, y] = n; back[x, y] = q; heapq.heappush(todo, (n, (x, y)))
        q = a
        for _ in range(3): q = back.get(q, q)
        return goal if q == b else ((q[0] + .5) * c, (q[1] + .5) * c)

    # ---- choosing
    def soon(self): v = (self.speed or 5 * self.body()) * .2; p = self.sent[-1]; n = max(1, np.hypot(*p)); return self.pos[0] + p[0] * v / n, self.pos[1] + p[1] * v / n
    def foes(self):
        s = self.body(); return [o for o in self.things if not o.mine and o.seen > 1 and max(o.w, o.h) > .38 * s and max(o.w, o.h) < 6 * s and o.far > .5 * s and o.still < 25] + [q for q in self.sitting() if all(np.hypot(o.x - q.x, o.y - q.y) > s for o in self.things if o.far > .5 * s)]
    def dangers(self): return [o for o in self.things if not o.mine and (o.live or o.far > .3 * self.body()) and (o.seen > 0 or max(o.w, o.h) > .5 * self.body())]
    def fight(self, foes):
        """Try each way to go for the next moment: away from what will hit us, in line with what we can hit, not into a corner."""
        s = self.body(); H, W = self.eye.gray.shape; x, y = self.soon(); v = self.speed or 5 * s; bad = self.dangers(); T = np.array([.15, .3, .5, .75]); best = None; c = self.cell(); G = self.cost
        for w in WAYS:
            n = max(1, np.hypot(*w)); X, Y = x + w[0] / n * v * T, y + w[1] / n * v * T; q = 0.0
            for k, t in enumerate(T):
                i, j = int(X[k] // c), int(Y[k] // c)
                if not (0 <= i < G.shape[1] and 0 <= j < G.shape[0]) or G[j, i] > 30: X[k:], Y[k:] = X[max(0, k - 1)], Y[max(0, k - 1)]; q += .5; break
                q += .04 * (G[j, i] - 1)
            for o in bad:
                lag = .2; gap = np.hypot(o.x + o.vx * (T + lag) - X, o.y + o.vy * (T + lag) - Y) / s - .35 - .35 * max(o.w, o.h) / s; q += float((np.array([1.2, 1, .8, .5]) / (np.maximum(gap, .12) ** 1.5)).sum()) * (.5 if max(o.w, o.h) < .4 * s else 1) * .25
            for o in foes:
                dx, dy = o.x + o.vx * .6 - X[2], o.y + o.vy * .6 - Y[2]; far = np.hypot(dx, dy) / s; off = 0 if self.mouse else min(abs(dx), abs(dy)) / s; q += (min(2.5, off) * .5 + .25 * max(0, far - 5)) / len(foes) * (1.5 if o is self.prey else .7) + (.7 * self.hidden(X[2], Y[2], o.x, o.y) if o is self.prey else 0)
            q += .5 * max(0, 1 - min(X[-1], W - X[-1]) / (2.2 * s)) + .5 * max(0, 1 - min(Y[-1], H - Y[-1]) / (2.2 * s)) - (.12 if w == self.sent[-1] else 0)
            if best is None or q < best[0]: best = (q, w)
        return best[1]
    def hidden(self, x, y, a, b):
        """How much of the way from here to there looks like something shots would hit."""
        c, G, s = self.cell(), self.cost, self.body(); n = int(np.hypot(a - x, b - y) / c); t = np.linspace(0, 1, n + 2)[2:-2] if n > 4 else ()
        if not len(t): return 0.0
        i, j = np.clip(((x + (a - x) * t) // c).astype(int), 0, G.shape[1] - 1), np.clip(((y + (b - y) * t) // c).astype(int), 0, G.shape[0] - 1); return min(1.0, float((G[j, i] > 5).sum()) / 2)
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
        todo = [d for d in self.drops if d[2] < 25]
        if todo:
            d = min(todo, key=lambda d: abs(d[0] - x) + abs(d[1] - y)); d[2] += 1 + 5 * (abs(d[0] - x) + abs(d[1] - y) < .6 * s); self.done += [(d[0], d[1])] * int(d[2] >= 25); self.goal = (d[0], d[1]); self.trying = None; self.why = "fetching something new"; return self.walk(self.goal)
        if self.trying is None or self.goal_n > self.limit or self.pushing > 5:
            if self.trying: room[self.trying] = room.get(self.trying, 0) + 1
            top = max(1.0, max(q for _, q in self.openings().values()))
            def dull(side):
                d = SIDES[side]; there = (self.at[0] + d[0], self.at[1] + d[1]); return 3 * room.get(side, 0) + (2 + 2 * self.map[there].get("been", 0) if there in self.map else 0) + 1.6 * (1 - self.openings()[side][1] / top) + (abs(x - W / 2 - d[0] * W / 2) + abs(y - H / 2 - d[1] * H / 2)) / (W + H)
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
            n = len(strip); q = np.abs(strip - np.median(strip, 0)).max(2).mean(1); k = max(3, int(s)); q = cv2.blur(q.reshape(-1, 1), (1, k)).ravel(); a = int(.15 * n); z = q - .6 * q.max() * np.abs(np.arange(n) / n - .5); i = a + int(z[a:n - a].argmax()); lo = max(0, i - int(1.6 * s)); hot = np.nonzero(q[lo:i + int(1.6 * s)] > .6 * q[i])[0]; m = lo + float(hot.mean())
            c = slice(int(n / 2 - .6 * s), int(n / 2 + .6 * s)); out[side] = (n / 2 if abs(m - n / 2) < .8 * s else m, float(q[c].mean() - np.median(q)))
        self.cells = (self.n, out); return out
    def walk(self, goal):
        tx, ty = self.way(goal); x, y = self.soon(); s = self.body(); dx, dy = tx - x, ty - y; m = max(abs(dx), abs(dy), 1e-6)
        if m < .12 * s: return (0, 0)
        return (int(np.sign(dx)) if abs(dx) > .4 * m else 0, int(np.sign(dy)) if abs(dy) > .4 * m else 0)

    def go(self, push, shot=None, ms=200):
        p = self.prog(); d, f = self.b.dirs, self.b.fire_dirs; keys = [d.get(k) for k in NAMES[push]]; k = self.eye.k; self.sent = self.sent[-5:] + [push]; self.shots = self.shots[-5:] + [shot]
        if self.mouse and shot is not None:
            at = (self.spot[0] * k, self.spot[1] * k); 
            if self.b.fire and self.b.fire[0] != "@": return p.hold(keys + [self.b.fire], 150, at).hold(keys, 50, at)
            return p.hold(keys, 150, at, "left").hold(keys, 50, at)
        return p.hold(keys + ([f.get(NAMES[shot][0])] if shot and f else []), ms)

    def step(self):
        e = self.eye; self.n += 1; t = e.t
        if self.t0 is None: self.t0 = self.good_at = t
        if self.last_t is not None and t - self.last_t > .65: self.new_room(); self.pos = None; self.sent = [(0, 0)] * 4; self.good_at = t
        self.last_t = t
        if self.other is not None:                                                # this was getting us nowhere: let the all-rounder have a go
            if t < self.other_until: self.why = "letting somebody else try"; return self.other.step()
            self.other = None; self.good_at = t; self.new_room(); self.pos = None; self.faces = []; self.floor = []
        if t - self.good_at > 75 or t - max(self.found_at, self.t0) > 25: self.other = Wander(self.a); self.other_until = t + 25; return self.other.step()
        dx, dy = self.slide(); H, W = e.gray.shape
        if (dx or dy) and self.bg is not None:
            M = np.float32([[1, 0, dx], [0, 1, dy]]); self.bg = cv2.warpAffine(self.bg, M, (W, H)); self.sure = cv2.warpAffine(self.sure.astype(np.uint8), M, (W, H)) > 0; e.prev_img = cv2.warpAffine(e.prev_img, M, (W, H)); self.age = cv2.warpAffine(self.age, M, (W, H)); c = self.cell(); self.solid = {}
            if self.pos: self.pos = (self.pos[0] + dx, self.pos[1] + dy)
            for o in self.things: o.x += dx; o.y += dy; o.x0 += dx; o.y0 += dy
            self.drops = [[d[0] + dx, d[1] + dy, d[2]] for d in self.drops]; self.good_at = max(self.good_at, t - 40)
        elif self.bg is not None and self.n - self.since > 4 and (e.change > .22 or float((cv2.absdiff(e.img, self.bg).max(2) > 34).mean()) > .4):      # another room
            if self.trying and e.change > .1: d = SIDES[self.trying]; self.map.setdefault(self.at, {}).update({self.trying: 0}); self.at = (self.at[0] + d[0], self.at[1] + d[1]); self.good_at = t; self.hint = (W - self.pos[0] if d[0] else self.pos[0], H - self.pos[1] if d[1] else self.pos[1]) if self.pos else None; self.trust = min(1, self.trust); self.pos = None; room = self.map.setdefault(self.at, {}); room["been"] = room.get("been", 0) + 1
            elif self.drops: self.map = {}; self.at = (0, 0); self.pos = None; self.good_at = t
            self.trying = None; self.new_room(); self.why = "a new room"; return self.go((0, 0))
        if self.bg is None and e.change > .1 and self.n - self.since < 8: self.why = "waiting for the picture to settle"; return self.go((0, 0))
        mask = self.learn_room(); self.find_me(); self.centre(mask); self.follow(mask); self.double() if self.pos else None; self.ground()
        if self.pos is None:
            self.why = "who am I?"; probe = ((1, 0), (0, 1), (-1, 0), (0, -1)); return self.go(probe[self.n // 3 % 4])
        foes = self.foes(); shot = self.aim(foes)
        close = any(o.seen > 0 and np.hypot(o.vx, o.vy) > self.body() and np.hypot(o.x + .3 * o.vx - self.pos[0], o.y + .3 * o.vy - self.pos[1]) < 2.2 * self.body() for o in self.dangers())
        if foes or close: self.quiet = 0 if foes else self.quiet; self.trying = self.trying if not foes else None; push = self.fight(foes); self.why = f"{len(foes)} foes, {len(self.things)} moving"; self.goal = None; return self.go(push, shot)
        self.quiet += 1
        if self.quiet < 4: self.why = "looking round"; return self.go(self.fight([]))
        n, w = self.kick; self.spots = self.spots[-9:] + [self.pos]
        if n: self.kick = (n - 1, w); self.why = "stuck: another way"; return self.go(w)
        push = self.leave()
        if len(self.spots) > 9 and np.ptp([q[0] for q in self.spots]) + np.ptp([q[1] for q in self.spots]) < .6 * self.body():      # walking on the spot
            c = self.cell(); x, y = self.pos; self.solid.update({(int((x + push[0] * r * c) // c), int((y + push[1] * r * c) // c)): self.n for r in (2, 3)}); self.kick = (3, self.rng.choice(WAYS[1:])); self.spots = []
        return self.go(push)
