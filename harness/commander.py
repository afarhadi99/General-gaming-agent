"""Build-and-defend games played with one unit that matters: a click sends it somewhere, another click digs, keys build on the spot under the mouse.

Nothing about the game is known in advance. What the ground looks like is learned by walking on it, which blocks can be dug by digging them, and
where one can build by pressing the build keys and watching the place change. The unit itself is the thing that goes where we send it. While all is
calm it digs and builds; anything unfamiliar on open ground is taken for an enemy, and the unit keeps away from it, on the side the brief says is safe."""
import heapq, re
import cv2, numpy as np
from skills import Skill
P = 12                                              # pixels a cell is resampled to
MID = 90                                            # grid index of the cell our unit started in
SIDES = {"east": (1, 0), "right": (1, 0), "west": (-1, 0), "left": (-1, 0), "north": (0, -1), "top": (0, -1), "south": (0, 1), "bottom": (0, 1)}
NEAR4 = ((1, 0), (0, 1), (-1, 0), (0, -1))
NEAR8 = NEAR4 + ((1, 1), (-1, 1), (-1, -1), (1, -1))

class Commander(Skill):
    name = "commander"
    def __init__(self, a):
        super().__init__(a); low = self.b.text.lower()
        self.in_game = False; self.scrolls = bool(re.search(r"arrow[^.;]*\bscroll|\bscroll[^.;]*arrow", low)) and self.b.dirs
        self.keys = next((self.b._keys(c) for c in re.split(r"[.;]", self.b.controls) if re.search(r"\bpress\b.*\bbuild", c)), [])[:4]; self.keys = [k for k in self.keys if len(k) == 1]
        m = re.search(r"from the (east|west|north|south|left|right|top|bottom)\b", low); self.side = SIDES.get(m[1]) if m else (0, 0)
        self.clean()
    def clean(self):
        """Forget the battle, keep nothing: the next one has another map."""
        n = 2 * MID; self.sig = np.zeros((n, n, 3), np.float32); self.seen = np.zeros((n, n), bool); self.open = np.zeros((n, n), bool); self.busy = np.full((n, n), -99.0, np.float32); self.stamp = self.busy.copy()
        self.cam = np.zeros(2); self.size = None; self.org = None; self.hud = (0, None); self.me = None; self.tpl = self.big = None; self.twins, self.watch = [], 0.0; self.lost = self.strange = 0
        self.ground, self.solid = [], []; self.foes, self.marks = [], []; self.stage, self.wait, self.tested = "scroll", 0.0, []
        self.rate = None; self.edge = {}; self.pushed = None; self.slid = np.zeros(2); self.job = None; self.stats = {}; self.spots, self.kinds = {}, []; self.trail = []; self.goal = None; self.dry = 0; self.ordered = -9.0; self.rest = -9.0; self.nudge = 0; self.probe = -9.0; self.born = self.eye.t; self.friends, self.aliens, self.gifts = [], [], []; self.testing = None; self.dull = []; self.home = None; self.hold, self.free = {}, {}; self.recall = None; self.under = False; self.spent = -9.0; self.wild = []      # wild: kinds of ground first met on the enemy's side

    # --- where things are -------------------------------------------------------------------------------------------------------------
    def cell(self, w): return int(np.floor((w[0] - self.org[0]) / self.size + .5)) + MID, int(np.floor((w[1] - self.org[1]) / self.size + .5)) + MID
    def spot(self, c): return np.array([self.org[0] + (c[0] - MID) * self.size, self.org[1] + (c[1] - MID) * self.size])       # middle of a cell, in map units
    def shows(self, w, margin=0.0):
        """Is this place on the map in the picture, clear of the edges and of the status bar?"""
        x, y = w - self.cam; h, wd = self.eye.gray.shape; m = margin + 6
        return m < x < wd - m and self.hud[0] + m < y < (self.hud[1] or h) - m
    def look(self):
        """Follow the camera, then our unit, then everything else."""
        e = self.eye; h, w = e.gray.shape; top, end = self.hud[0], self.hud[1] or h; self.shift = np.zeros(2)
        if e.prev is not None and (self.pushed or e.change > .25):
            a, b = np.float32(e.prev[top:end]), np.float32(e.gray[top:end]); (dx, dy), r = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((w, end - top), cv2.CV_32F))
            if r > .08 and abs(dx) + abs(dy) > .7: self.shift = np.array([-dx, -dy]); self.cam += self.shift; self.slid += self.shift
    def crop(self, p, T=None):
        """The picture in full sharpness around a place in the small picture. With T: how much like T it looks there, from -1 to 1."""
        e = self.eye; r = max(4, int(.36 * self.size * e.k)) if T is None else T.shape[0] // 2; pad = 0 if T is None else int(e.k) + 3; x, y = int((p[0] + .5) * e.k), int((p[1] + .5) * e.k); g = e.full; h, w = g.shape[:2]; a = r + pad
        if T is None: return g[y - r:y + r + 1, x - r:x + r + 1].copy() if r <= x < w - r and r <= y < h - r else None
        q = g[max(0, y - a):y + a + 1, max(0, x - a):x + a + 1]; return float(cv2.matchTemplate(q, T, cv2.TM_CCOEFF_NORMED).max()) if min(q.shape[:2]) > 2 * r else -1.0
    def alike(self, x0, y0, x1, y1, need, most=4):
        """Places in this part of the small picture that look like our unit, best first: (score, x, y)."""
        r = self.tpl.shape[0] // 2; g = self.eye.img; h, w = g.shape[:2]; x0, y0, x1, y1 = int(max(0, x0)), int(max(self.hud[0], y0)), int(min(w, x1)), int(min(self.hud[1] or h, y1)); out = []
        if x1 - x0 < 2 * r + 2 or y1 - y0 < 2 * r + 2: return out
        m = cv2.matchTemplate(g[y0:y1, x0:x1], self.tpl, cv2.TM_CCOEFF_NORMED)
        for _ in range(most):
            _, v, _, (px, py) = cv2.minMaxLoc(m)
            if v < need: break
            out.append((v, x0 + px + r, y0 + py + r)); m[max(0, py - r):py + r + 1, max(0, px - r):px + r + 1] = -1
        return out
    def track(self):
        """Find our unit again. Others may look nearly the same in the small picture, so the sharp one decides between them, and those that only look like it are remembered.
        Messages and passing helpers cover it now and then: near where it was, a rough likeness is enough, as long as it is not more like somebody else."""
        e = self.eye; h, w = e.img.shape[:2]; x, y = self.me - self.cam; r = self.tpl.shape[0] // 2; s = (1.6 + min(6, .35 * self.lost)) * self.size + r      # it may have walked on while we did not see it
        def pick(found, sure, slack):
            best = None
            for v, a, b in found:
                own = self.crop((a, b), self.big) if self.big is not None else v
                if self.twins and own < max(self.crop((a, b), T) for T in self.twins) - slack: continue     # that is somebody else
                n = own - .06 * np.hypot(a - x, b - y) / self.size
                if own >= sure and (best is None or n > best[3]): best = (own, a, b, n)
            return best
        q = pick(self.alike(x - s, y - s, x + s, y + s, .5), .5 if self.twins else -1, .03) or pick(self.alike(0, 0, w, h, .6), .74 if self.twins else -1, 0)
        if not q:                                                                                  # is somebody else standing right on top of it?
            self.lost += 1; z = .8 * self.size + r; self.under = any(self.crop((a, b), T) > .75 for v, a, b in self.alike(x - z, y - z, x + z, y + z, .5) for T in self.twins); return
        self.me = np.array([q[1] + .5, q[2] + .5]) + self.cam; self.lost = 0; self.alive = e.t
        if self.big is not None and q[0] > .85 and e.t > self.watch:                                 # who else is there that could be taken for us?
            self.watch = e.t + 1
            for v, a, b in self.alike(0, 0, w, h, .6, 5):
                if abs(a - q[1]) + abs(b - q[2]) < 1.2 * self.size: continue
                own = self.crop((a, b), self.big)
                if .35 < own < .88 and not any(self.crop((a, b), T) > .88 for T in self.twins):
                    T = self.crop((a, b)); self.twins = (self.twins + [T])[-4:] if T is not None and T.shape == self.big.shape else self.twins
    def survey(self):
        """Read the colour of every cell in the picture, and find the things that stand on open ground."""
        e = self.eye; s = self.size; h, w = e.gray.shape; top, end = self.hud[0], self.hud[1] or h
        c0 = self.cell(self.cam + (0, top)); c1 = self.cell(self.cam + (w - 1, end - 1)); x0, y0 = c0[0] + 1, c0[1] + 1; x1, y1 = c1[0], c1[1]; nx, ny = x1 - x0, y1 - y0
        if nx < 3 or ny < 3 or x0 < 1 or y0 < 1 or x1 > 2 * MID - 1 or y1 > 2 * MID - 1: return
        a = self.spot((x0, y0)) - s / 2 - self.cam; M = np.float32([[s / P, 0, a[0] + s / P / 2 - .5], [0, s / P, a[1] + s / P / 2 - .5]])
        img = cv2.warpAffine(e.img, M, (nx * P, ny * P), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP); lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
        q = lab.reshape(ny, P, nx, P, 3).transpose(0, 2, 1, 3, 4)[:, :, 1:-1, 1:-1].reshape(ny, nx, -1, 3); med = np.median(q[:, :, ::2], 2).astype(np.float32)
        view = (slice(y0, y1), slice(x0, x1)); known = self.seen[view]
        if known.sum() > 60:                                             # is this still the map we know? A page of text over it means that the battle is over
            same = float((np.abs(self.sig[view] - med).max(2) < 14)[known].mean()); self.strange = self.strange + 1 if same < .25 else 0
            if self.strange: return
        hidden = np.zeros((ny, nx), bool); t = e.t; self.marks = [m for m in self.marks if m[2] > t - 2.4]
        for mx, my, _ in self.marks: hidden[max(0, my - y0 - 4):max(0, my - y0), max(0, mx - x0 - 3):max(0, mx - x0 + 4)] = True      # words float up from where we clicked
        if self.me is not None: u, v = (self.me - self.cam - a) / s; hidden[max(0, int(v - .3)):max(0, int(v + 1.3)), max(0, int(u - .3)):max(0, int(u + 1.3))] |= False; mu, mv = u, v
        keep = hidden; old = self.sig[view]; new = ~self.seen[view] | ~keep; old[new] = med[new]; self.seen[view] |= True; self.stamp[view][new] = t
        if self.ground: self.open[view] = self.like(self.sig[view], self.ground, 6.5)
        for c in self.spots: self.open[c[1], c[0]] = self.spots[c]["built"] is None
        ok = self.open[view]; base = np.repeat(np.repeat(self.sig[view], P, 0), P, 1); odd = (np.abs(lab - base).max(2) > 22) & np.repeat(np.repeat(ok & ~hidden, P, 0), P, 1)
        if self.me is not None:
            yy, xx = int(mv * P), int(mu * P); odd[max(0, yy - P):max(0, yy + P), max(0, xx - P):max(0, xx + P)] = False
        odd = cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, _, st, ce = cv2.connectedComponentsWithStats(odd, connectivity=8); found = []
        for i in range(1, n):
            bx, by, bw, bh, ar = st[i]
            if ar < 9 or min(bw, bh) < 3 or max(bw, bh) > 2.2 * P: continue
            pix = lab[by:by + bh, bx:bx + bw][_[by:by + bh, bx:bx + bw] == i]; found.append((x0 + ce[i][0] / P - .5, y0 + ce[i][1] / P - .5, max(bw, bh) / P, np.r_[pix.mean(0), pix.std(0)]))
        self.remember(found, (x0, y0, x1, y1), hidden)
    def like(self, s, group, tol): return np.min([np.sqrt(((s - g) ** 2).sum(-1)) for g in group], 0) < tol
    def remember(self, found, box, hidden):
        """Things seen before keep their identity. One that is out of the picture is still where we last saw it; one missing from where it should be has gone."""
        t = self.eye.t; x0, y0, x1, y1 = box; left = list(found)
        for f in self.foes:
            best = min(left, key=lambda q: (q[0] - f["x"]) ** 2 + (q[1] - f["y"]) ** 2, default=None)
            if best and (best[0] - f["x"]) ** 2 + (best[1] - f["y"]) ** 2 < 1.4:
                left.remove(best); f["path"] = (f["path"] + [(t, best[0], best[1])])[-6:]; f["size"] = max(.9 * f["size"], best[2]); f["x"], f["y"], f["miss"], f["last"] = best[0], best[1], 0, t; f["n"] += 1
                if abs(best[0] - f["ox"]) + abs(best[1] - f["oy"]) > .8 and .6 < best[2] / max(.1, f["size"]) < 1.7: f["walks"] = True
                if f["walks"] and f["n"] >= 6 and not f["kept"]: f["kept"] = True; group = self.friends if f["ours"] else self.aliens; group.append(best[3]); del group[:-24]
            elif x0 <= f["x"] < x1 - 1 and y0 <= f["y"] < y1 - 1: f["miss"] += 4 if t - f["last"] > 1.4 else not hidden[int(f["y"] + .5) - y0, int(f["x"] + .5) - x0]
        self.foes = [f for f in self.foes if f["miss"] < 4 and (t - f["last"] < 45 or not f["walks"])]
        for q in left:
            look = q[3]; near = lambda group: min((float(np.abs(look - f).max()) for f in group), default=99)      # what first shows up on our side is ours, unless it looks like what came from theirs
            ours = bool(self.out(q) <= 6 and not (near(self.aliens) < 16 and near(self.aliens) < near(self.friends)))
            self.foes.append(dict(ours=ours, x=q[0], y=q[1], ox=q[0], oy=q[1], size=q[2], miss=0, n=1, walks=False, path=[(t, q[0], q[1])], first=t, last=t, kept=False, look=look))
        self.foes = sorted(self.foes, key=lambda f: -f["n"])[:160]

    def out(self, q): return np.hypot(q[0] - MID, q[1] - MID) if self.side == (0, 0) else (q[0] - MID) * self.side[0] + (q[1] - MID) * self.side[1]                       # how far on the enemy's side a place is
    def threats(self): return [f for f in self.foes if f["n"] >= 3 and not f["ours"] and (f["walks"] or self.out((f["x"], f["y"])) > 6)]
    # --- moves ------------------------------------------------------------------------------------------------------------------------
    def park(self, p):
        """Rest the mouse where it hides nothing, and never quite still, so that no help bubble opens over the map."""
        self.nudge ^= 1; h = self.eye.H; y = (self.hud[1] * self.eye.k + h) / 2 if self.hud[1] else .97 * h; return p.hold((), 100, (.5 * self.eye.W + 30 * self.nudge, y)).hold((), 100, (.5 * self.eye.W + 60 + 30 * self.nudge, y))
    def click_at(self, c, button):
        x, y = (self.spot(c) - self.cam) * self.eye.k; self.marks.append((c[0], c[1], self.eye.t)); return self.prog().click(x, y, button)
    def go(self, c): self.goal, self.ordered = c, self.eye.t; return self.click_at(c, "right")
    def scroll(self, d, ms): self.pushed = (d, ms, self.eye.t); self.slid = np.zeros(2); p = self.prog(); return p.hold(self.b.dirs[d], ms, (.5 * self.eye.W, .5 * self.eye.H)).hold((), 200 - ms)
    def frame_up(self, want=None):
        """Keep our unit away from the rim of the picture. Remember where the map ends."""
        if not self.scrolls or not self.rate or self.pushed: return None                   # one push at a time: what we do shows up late
        h, w = self.eye.gray.shape; top, end = self.hud[0], self.hud[1] or h; x, y = (self.me if want is None else want) - self.cam; mid = (top + end) / 2
        for d, off, room in (("up", mid - y, .17 * (end - top)), ("down", y - mid, .17 * (end - top)), ("left", .3 * w - x, .12 * w), ("right", x - .62 * w, .1 * w)):
            ax = 1 if d in ("up", "down") else 0; lim = self.edge.get(d)
            if off < room or not self.b.dirs.get(d) or (lim is not None and (self.cam[ax] <= lim + 2 if d in ("up", "left") else self.cam[ax] >= lim - 2)): continue
            return self.scroll(d, int(np.clip(50 * round(off / self.rate / 50), 50, 200)))
        return None

    # --- step -------------------------------------------------------------------------------------------------------------------------
    def step(self):
        e = self.eye; t = e.t; self.look()
        if self.stage != "play": return self.learn()
        if self.pushed and np.abs(self.shift).sum() < .7 and (np.abs(self.slid).sum() > 1 or t >= self.pushed[2] + .95):      # it moved and has come to rest, or never moved: that is the end of the map
            d = self.pushed[0]; ax = 1 if d in ("up", "down") else 0
            if np.abs(self.slid).sum() < .4 * self.rate * self.pushed[1]: self.edge[d] = self.cam[ax]
            self.pushed = None
        self.track()
        if self.lost > self.GIVE_UP: self.clean(); self.why = "lost my unit: starting afresh"; return self.park(self.prog())
        self.survey()
        if self.strange:
            if self.strange > 5: self.clean(); self.in_game = False; self.alive = -9.0; self.why = "the map is gone"
            return self.park(self.prog())
        self.learn_ground(); here = self.cell(self.me); self.here = here
        self.field()
        if self.lost and not (self.under and 2 < self.lost < 25): self.job = None if self.lost > 10 else self.job; q = self.flee() if self.lost <= 10 else self.call(); self.why = self.why if q else "looking for my unit"; return q or self.park(self.prog())      # keep running from what hunts us, also blind. When a helper hides it, carry on: the next order brings it out
        self.recall = None if not self.lost else self.recall
        p = self.flee()
        if p: self.job = None; return p
        p = self.frame_up()
        if p: self.why += " (moving the view)"; return p
        if self.pushed: return self.park(self.prog())
        return self.work() or self.park(self.prog())

    GIVE_UP = 200                                        # pictures without our unit before we forget the map as well
    def call(self):
        """Our unit has been out of sight for long. The map still holds, so order it somewhere near where it was and see what goes there."""
        e = self.eye; t = e.t; h, w = e.gray.shape; top, end = self.hud[0], self.hud[1] or h
        if self.lost < 10 or self.pushed: return None
        if not self.shows(self.me, 2 * self.size): return self.frame_up()                  # look where it must be first
        if self.recall and t < self.recall[2]: return None
        if self.recall:
            old, to, _ = self.recall; self.recall = None; hit = self.who_moved(old, to) if old.shape == e.img.shape and np.abs(self.cam - self.recall_cam).max() < 1 else None
            if hit is not None and not (self.twins and self.big is not None and max(self.crop(hit, T) for T in self.twins) > max(.85, self.crop(hit, self.big))): self.me = hit + self.cam; self.lost = 0; self.alive = t; self.why = "found my unit again"; return None
        self.calls = getattr(self, "calls", 0) + 1; hx, hy = self.here; near = [(a, b) for a in range(hx - 5, hx + 6) for b in range(hy - 5, hy + 6) if 2 <= max(abs(a - hx), abs(b - hy)) and self.open[b, a] and self.shows(self.spot((a, b)), self.size)]
        if not near: return None
        near.sort(key=lambda c: 20 * float(self.L[c[1] - self.y0, c[0] - self.x0]) + np.hypot(c[0] - hx, c[1] - hy)); c = near[self.calls * 5 % min(12, len(near))]; self.recall = (e.img.copy(), self.spot(c) - self.cam, t + 2.6); self.recall_cam = self.cam.copy(); self.why = "calling my unit"; return self.click_at(c, "right")
    def learn(self):
        """The first seconds: what scrolls, how big a cell is, and which thing goes where we send it."""
        e, t = self.eye, self.eye.t; h, w = e.gray.shape
        if t < self.wait: return self.park(self.prog())
        if self.stage == "scroll":
            if self.pushed:                                              # what we do shows up two pictures later
                moving = np.abs(self.shift).sum() > .7
                if moving:
                    d = np.abs(e.gray.astype(int) - e.prev).mean(1); b = h
                    while b > .6 * h and d[b - 1] < 1.2: b -= 1
                    a = 0
                    while a < .3 * h and d[a] < 1.2: a += 1
                    self.hud = (a if a > 3 else 0, b if b < h - 3 else None)
                if moving or t < self.pushed[2] + .7: return self.park(self.prog())
                if np.abs(self.slid).sum() > 3: self.rate = float(np.abs(self.slid).sum()) / self.pushed[1]; self.in_game = True; self.stage = "size"
                self.pushed = None
            if self.stage == "scroll":
                if not self.scrolls or len(self.tested) >= 8: self.stage = "size"
                else: d = ("down", "up", "left", "right")[len(self.tested) % 4]; self.tested.append(d); self.why = "seeing what scrolls"; return self.scroll(d, 100)
        if self.stage == "size": self.size = self.cell_size(); self.stage = "unit"; self.tested = []; self.before = None
        if self.stage == "unit":
            end = self.hud[1] or h
            if self.before is not None:
                hit = self.who_moved(self.before, self.target)
                if hit is not None:
                    self.me = hit + self.cam; self.org = self.me.copy(); r = int(round(.36 * self.size)); x, y = int(hit[0]), int(hit[1]); self.tpl = e.img[y - r:y + r + 1, x - r:x + r + 1].copy(); self.big = self.crop((x, y)); self.twins, self.watch = [], t; self.stage, self.born = "play", t; self.why = "found my unit"; self.trail = [(self.cell(self.start_at + self.cam), t)]; return self.park(self.prog())
                self.before = None
            i = len(self.tested); self.tested.append(i); ways = [NEAR4[j] for j in (2, 0, 1, 3)]; safe = [d for d in ways if d != self.side]; far = i // 4 % 3      # not towards the enemy, unless nothing else works
            if len(safe) == 3 and i < 9: ways, far = safe, i // 3
            dx, dy = ways[i % len(ways)]; r = (2.5, 4, 6)[far] * self.size; self.target = np.array([w / 2 + dx * r, (self.hud[0] + end) / 2 + dy * r - (self.cam[1] if i % 2 else 0)])
            if i > 24: self.clean(); self.wait = t + 1; return self.park(self.prog())
            self.before = e.img.copy(); self.wait = t + 2.6; self.why = "sending my unit somewhere to see which one it is"; return self.prog().click(*(self.target * e.k), "right")
        return self.park(self.prog())
    def cell_size(self):
        """Blocks repeat: the distance at which the picture best matches itself."""
        g = self.eye.gray[self.hud[0]:self.hud[1]].astype(np.float32); n = min(g.shape); votes = []
        for x in np.linspace(0, g.shape[1] - n, 4).astype(int):                      # several windows, so that one text box can't spoil it
            for q in (g[:, x:x + n], g[:, x:x + n].T):
                d = np.minimum(np.abs(np.diff(q, axis=1)), 40).sum(0); d = d - cv2.blur(d.reshape(1, -1), (41, 1)).ravel(); votes.append([float((d[:-k] * d[k:]).mean() / max(1e-6, (d * d).mean())) for k in range(6, 121)])
        tot = np.sort(votes, 0)[-4:].mean(0) + np.median(votes, 0); s = lambda k: np.interp(k, np.arange(6, 121), tot); ks = np.arange(9, 40, .25); v = [s(k) + s(2 * k) + s(3 * k) for k in ks]
        self.fit = max(v); k = int(np.argmax(np.array(v) > .6 * self.fit))
        while k + 1 < len(v) and v[k + 1] > v[k]: k += 1                                   # the smallest that fits, not a multiple of it
        return float(ks[k]) if self.fit > .5 else 16.0
    def who_moved(self, old, to):
        """The thing that is no longer where it was and is now where we clicked."""
        e = self.eye; s = self.size; d = (cv2.absdiff(old, e.img).max(2) > 25).astype(np.uint8); d[self.hud[1] or 9999:] = 0; d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, _, st, ce = cv2.connectedComponentsWithStats(d); best = None; r = int(round(.3 * s)); h, w = d.shape
        for i in range(1, n):
            if st[i][4] < 12 or max(st[i][2], st[i][3]) > 2.5 * s: continue
            x, y = int(st[i][0] + st[i][2] / 2), int(st[i][1] + st[i][3] / 2)
            if not (r < x < w - r - 1 and r < y < h - r - 1): continue
            patch = old[y - r:y + r + 1, x - r:x + r + 1]
            if patch.std() < 8: continue
            m = cv2.matchTemplate(e.img, patch, cv2.TM_CCOEFF_NORMED); m[max(0, y - r - int(.7 * s)):y - r + int(.7 * s), max(0, x - r - int(.7 * s)):x - r + int(.7 * s)] = -1; _, v, _, (px, py) = cv2.minMaxLoc(m); q = (px + r, py + r); gone = float(np.abs(old[y - r:y + r + 1, x - r:x + r + 1].astype(int) - e.img[y - r:y + r + 1, x - r:x + r + 1]).mean()); was = float(np.abs(old[max(0, q[1] - r):q[1] + r + 1, max(0, q[0] - r):q[0] + r + 1].astype(int) - e.img[max(0, q[1] - r):q[1] + r + 1, max(0, q[0] - r):q[0] + r + 1]).mean())
            closer = np.hypot(x - to[0], y - to[1]) - np.hypot(q[0] - to[0], q[1] - to[1])
            if v > .7 and gone > 8 and was > 8 and closer > -2 * s and (best is None or v + .1 * closer / s > best[0]): best = (v + .1 * closer / s, q, (x, y))
        if best is None: return None
        self.start_at = np.array(best[2], float); return np.array(best[1], float) + .5

    def learn_ground(self):
        """Ground is what our unit has walked on. Then try the commonest other surface that touches it: if the unit gets there, that is ground too."""
        t = self.eye.t; here = self.cell(self.me)
        if (not self.trail or self.trail[-1][0] != here) and np.abs((self.me - self.spot(here)) / self.size).max() < .3: self.trail = (self.trail + [(here, t)])[-40:]
        for c, when in self.trail[:-1]:
            if max(abs(c[0] - here[0]), abs(c[1] - here[1])) >= 2 and self.seen[c[1], c[0]] and self.stamp[c[1], c[0]] > when + .4:
                s = self.sig[c[1], c[0]]
                if c not in self.spots and not (self.ground and self.like(s, self.ground, 5)): self.add_ground(s)
    def add_ground(self, s):
        """Keep the sixteen kinds of ground that cover the most of what we have seen."""
        self.ground.append(s.copy())
        if len(self.ground) > 16: all_ = self.sig[self.seen]; self.ground.pop(int(np.argmin([self.like(all_, [g], 6).sum() for g in self.ground[:-1]])))
    def field(self):
        """How dangerous every place is, from the things we have seen: small ones bite when close, big ones reach further."""
        r = 26; hx, hy = self.here; self.x0, self.y0 = max(0, hx - r), max(0, hy - r); X, Y = np.meshgrid(np.arange(self.x0, min(2 * MID, hx + r + 1)), np.arange(self.y0, min(2 * MID, hy + r + 1))); D = np.zeros(X.shape, np.float32); L = D.copy(); mx, my = (self.me - self.org) / self.size + MID
        self.bad = self.threats()
        for f in self.bad:
            big = f["size"] > .95 and not f["walks"]; near, far = (4.0, 8.5) if big else (1.8, 5.5); d = np.hypot(X - f["x"], Y - f["y"]); D += np.clip((far - d) / (far - near), 0, 1) ** 1.5 + 4 * (d < near)
            ux, uy = mx - f["x"], my - f["y"]; n = np.hypot(ux, uy); go = 0 if big else min(2.5, n) / max(n, .1); d = np.hypot(X - f["x"] - ux * go, Y - f["y"] - uy * go); L += np.clip((far - d) / (far - near), 0, 1) ** 1.5 + 4 * (d < near)
        self.D, self.L = D, L
    LEASH = .25
    def outside(self):
        """Which places around us are the enemy's kind of ground: known, but no place to run to."""
        return self.like(self.sig[self.y0:self.y0 + self.D.shape[0], self.x0:self.x0 + self.D.shape[1]], self.wild, 6.5) if self.wild else np.zeros(self.D.shape, bool)
    def flee(self):
        t = self.eye.t; hx, hy = self.here; ok = self.open[self.y0:self.y0 + self.D.shape[0], self.x0:self.x0 + self.D.shape[1]].copy(); i, j = hy - self.y0, hx - self.x0; ok[i, j] = True
        room = cv2.blur(ok.astype(np.float32), (7, 7), borderType=cv2.BORDER_CONSTANT); self.room = room; tight = room[i, j] < .4; now = float(self.D[i, j]); soon = float(self.L[i, j])
        near = min((np.hypot(f["x"] - hx, f["y"] - hy) for f in self.bad if f["walks"] or f["size"] < .95), default=99); self.near = near
        danger = soon > .12 or tight and near < 9
        self.why = f"calm, nearest {near:.0f}"
        if not danger: return None
        if t - self.ordered < .55 or self.pushed: self.why = f"getting away, danger {now:.1f}"; return self.frame_up() or self.build(4) or self.park(self.prog())
        wild = self.outside(); cost, prev = self.paths(ok, (i, j)); best = None; sx, sy = self.side; H, W = ok.shape; ys, xs = np.nonzero(np.isfinite(cost))
        lean = .12 * ((xs - j) * sx + (ys - i) * sy) + self.LEASH * np.maximum(0, np.hypot(xs + self.x0 - MID, ys + self.y0 - MID) - 9);       # where we began, our buildings stand: do not run far from there
        S = .30 * cost[ys, xs] + 7 * self.L[ys, xs] + 5 * np.clip(.6 - room[ys, xs], 0, 1) + lean + 4 * wild[ys, xs]
        k = int(np.argmin(S)); goal = (int(ys[k]), int(xs[k]))
        if self.goal and self.fleeing(t):                                                     # keep to the plan unless a new one is clearly better
            gy, gx = self.goal_far[1] - self.y0, self.goal_far[0] - self.x0
            if 0 <= gy < H and 0 <= gx < W and np.isfinite(cost[gy, gx]):
                s = .30 * cost[gy, gx] + 7 * self.L[gy, gx] + 5 * max(0, .6 - room[gy, gx]) + .12 * ((gx - j) * sx + (gy - i) * sy) + self.LEASH * max(0, np.hypot(gx + self.x0 - MID, gy + self.y0 - MID) - 9) + 4 * wild[gy, gx]
                if s < S[k] + 2: goal = (gy, gx)
        self.goal_far = (goal[1] + self.x0, goal[0] + self.y0); self.fled = t; c = self.toward(prev, (i, j), goal, ok)
        self.why = f"getting away, danger {now:.1f} soon {soon:.1f}, {len(self.bad)} seen"
        if c == self.here or c == self.goal and t - self.ordered < 1.6: return self.frame_up() or self.build(4) or self.park(self.prog())      # building needs only the mouse, so go on with it while we keep away
        return self.go(c)
    def toward(self, prev, start, goal, ok):
        """The furthest point of the way that lies in a straight line from us, so that the unit walks our way and not the game's own."""
        path = [goal]; i, j = start
        while path[-1] != start and prev.get(path[-1]) is not None: path.append(prev[path[-1]])
        step = start
        for q in path[::-1][1:7]:
            n = max(abs(q[0] - i), abs(q[1] - j)); line = [(round(i + (q[0] - i) * f / n), round(j + (q[1] - j) * f / n)) for f in range(n + 1)]
            if not all(ok[c] for c in line) and n > 1: break
            if self.shows(self.spot((q[1] + self.x0, q[0] + self.y0))): step = q
        return step[1] + self.x0, step[0] + self.y0
    def fleeing(self, t): return t - getattr(self, "fled", -9) < 1.6
    def paths(self, ok, start):
        """Cheapest way from here to every open cell, where cells near an enemy cost more."""
        H, W = ok.shape; cost = np.full((H, W), np.inf); prev = {start: None}; cost[start] = 0; q = [(0.0, start)]; D = self.D
        while q:
            c, (y, x) = heapq.heappop(q)
            if c > cost[y, x] or c > 90: continue
            for dx, dy in NEAR8:
                b, a = y + dy, x + dx
                if not (0 <= b < H and 0 <= a < W) or not ok[b, a] or dx and dy and not (ok[y, a] and ok[b, x]): continue
                n = c + (1.41 if dx and dy else 1) * (1 + 3 * float(D[b, a]))
                if n < cost[b, a]: cost[b, a] = n; prev[(b, a)] = (y, x); heapq.heappush(q, (n, (b, a)))
        return cost, prev

    # --- digging and building -----------------------------------------------------------------------------------------------------------
    def kind(self, s):
        """Surfaces of the same colour are one kind."""
        for i, k in enumerate(self.kinds):
            if float(np.sqrt(((s - k) ** 2).sum())) < 10: return i
        self.kinds.append(s.copy()); self.stats[len(self.kinds) - 1] = [0, 0, 0]; return len(self.kinds) - 1
    def work(self):
        t = self.eye.t; hx, hy = self.here
        for g in [g for g in self.gifts if t > g[2] + 2.8]:                                       # did something of ours come out of that block?
            self.gifts.remove(g); self.stats[g[1]][2] += any(f["ours"] and f["walks"] and f["first"] > g[2] - .5 and np.hypot(f["ox"] - g[0][0], f["oy"] - g[0][1]) < 3 for f in self.foes)
        if self.job: return self.follow()                                      # one thing at a time: whoever builds while digging spends everything at once, and then nothing can be dug
        if self.ground and t > self.probe and self.near > 12:                       # not while somebody hunts us
            p = self.try_surface()
            if p: return p
        p = self.build()
        if p: return p
        if t < self.rest or not self.ground: return None
        ok = self.open[self.y0:self.y0 + self.D.shape[0], self.x0:self.x0 + self.D.shape[1]].copy(); i, j = hy - self.y0, hx - self.x0; ok[i, j] = True; cost, prev = self.paths(ok, (i, j)); best = None
        ys, xs = np.nonzero(np.isfinite(cost) & ~self.outside()); pop = {}
        if not len(ys): self.why = "nowhere to work"; return None
        for y, x in zip(ys, xs):
            if cost[y, x] > 30 or self.L[y, x] > .05: continue
            for dx, dy in NEAR4:
                a, b = x + dx + self.x0, y + dy + self.y0
                if not (0 < a < 2 * MID and 0 < b < 2 * MID) or self.open[b, a] or not self.seen[b, a] or t < self.busy[b, a] or (a, b) in self.spots or not self.shows(self.spot((a, b))): continue
                k = self.kind(self.sig[b, a]); tr, won, gift = self.stats[k]
                if k not in pop: pop[k] = int(self.like(self.sig[self.seen], [self.kinds[k]], 10).sum())
                v = 2 * (won + 1) / (tr + 1) + 2 * (gift + 1) / (tr + 1) - .3 * np.log(pop[k]) - .07 * cost[y, x] - .05 * np.clip(self.out((a, b)), -10, 10)      # what could be dug before, what gave us something, the unusual before the common, the near before the far, our side before theirs
                if t < self.hold.get(k, 0): continue
                if self.dry: v += 1.5 * self.free.get(k, 0)                               # short of something: blocks that could still be dug then
                if best is None or v > best[0]: best = (v, (a, b), k, cost[y, x])
        if best is None:
            self.why = "nothing to dig"
            if self.home and max(abs(self.home[0] - hx), abs(self.home[1] - hy)) > 3 and t - self.ordered > 1.5:      # walk back to where the work is
                k = int(np.argmin([np.hypot(x + self.x0 - self.home[0], y + self.y0 - self.home[1]) + 20 * float(self.L[y, x]) for y, x in zip(ys, xs)])); c = self.toward(prev, (i, j), (int(ys[k]), int(xs[k])), ok)
                if c != self.here: self.why = "going back to work"; return self.go(c)
            return None
        _, c, k, far = best; self.home = c; self.stats[k][0] += 1; self.job = dict(cell=c, kind=k, was=self.sig[c[1], c[0]].copy(), until=t + 1.8 + .6 * far); self.why = f"digging a block of kind {k}"; return self.click_at(c, "left")
    def follow(self):
        t = self.eye.t; j = self.job; c = j["cell"]; now = self.sig[c[1], c[0]]; self.why = f"waiting for kind {j['kind']} to be dug"
        if j.get("probe"):
            d = max(abs(self.here[0] - c[0]), abs(self.here[1] - c[1]))
            if d == 0: self.add_ground(j["was"]); self.wild += [j["was"]] * (self.out(c) >= 4); self.job = None; self.rest = t + .4
            elif t > j["until"]: self.solid.append(j["was"]); self.job = None
            return None
        if float(np.abs(now - j["was"]).sum()) > 10:
            k = j["kind"]; self.stats[k][1] += 1; self.job = None; self.free[k] = self.free.get(k, 0) + (self.dry > 0); self.hold.pop(k, None); self.dry = max(0, self.dry - 1); self.gifts.append((c, j["kind"], t)); self.marks.append((c[0], c[1], t))
            if not self.like(now, self.ground, 6.5): self.spots[c] = dict(empty=now.copy(), built=None, kind=j["kind"], look=now.copy(), n=0, next=t + 2.5, real=False if len(self.dull) > 1 and self.like(now, self.dull, 6) else None)
            return None
        if t > j["until"]:
            self.job = None; self.busy[c[1], c[0]] = t + 25; self.dry = min(4, self.dry + 1); tr, won, _ = self.stats[j["kind"]]; self.hold[j["kind"]] = t + (12 if won else 12 * 2 ** min(tr, 5))      # never dug so far: try it ever less often
            if self.dry >= 4: self.rest = t + 4                                                  # nothing works any more: probably out of something, so save up
        return None
    def try_surface(self):
        """Send the unit onto the commonest surface next to the ground we know. One test per surface."""
        s = self.sig[self.seen]; hx, hy = self.here; t = self.eye.t; best = None; self.probe = t + 15; tried = []
        near = cv2.dilate(self.open.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; ys, xs = np.nonzero(near & self.seen & ~self.open)
        for b, a in sorted(zip(ys, xs), key=lambda q: abs(q[1] - hx) + abs(q[0] - hy)):
            q = self.sig[b, a]
            if max(abs(a - hx), abs(b - hy)) > 14 or not self.shows(self.spot((a, b))) or (self.solid + tried) and self.like(q, self.solid + tried, 6): continue
            tried.append(q.copy()); n = int(self.like(s, [q], 6).sum()); v = min(n, 80) + 30 * np.sign(self.out((a, b)) - self.out((hx, hy)))      # the enemy walks somewhere: his side first
            if n > 25 and (best is None or v > best[0]): best = (v, (int(a), int(b)), q.copy())
        if best is None: return None
        self.probe = t + 1
        c = best[1]; self.job = dict(cell=c, kind=-1, was=best[2], until=t + 3 + .6 * (abs(c[0] - hx) + abs(c[1] - hy)), probe=True); self.why = "trying to walk on a new surface"; return self.go(c) if self.shows(self.spot(c)) else None
    def build(self, pause=0):
        """Press the build keys over places that look like nothing else we dug, one key after the other, and see whether something appears."""
        t = self.eye.t
        if not self.keys: return None
        if self.testing:                                                    # the first press over a new place: if the game answers with anything at all, one can build there
            c, was, since = self.testing
            if t < since + .5: self.why = "seeing whether one can build here"; return self.park(self.prog())
            now = self.above(c); self.testing = None; s = self.spots[c]; s["real"] = was is not None and now is not None and was.shape == now.shape and float((np.abs(now - was) > 12).mean()) > .12
            if s["real"]: self.stats[s["kind"]][2] += 1.5
            else: self.dull = (self.dull + [s["look"]])[-12:]
        if t < self.spent + pause: return None                              # while we keep away there is time to build, but not to press the keys all the time
        for c, s in self.spots.items():
            if s.get("asked") and t > s["asked"] + .9:
                s["asked"] = None; now = self.sig[c[1], c[0]]
                if s["real"] and float(np.abs(now - s["look"]).sum()) > 12: s["built"] = s["key"] if s["built"] is None else s["built"]; s["look"] = now.copy(); s["n"] = 0
            if s["built"] is not None and self.stamp[c[1], c[0]] > t - .3:       # does it look empty again? Then what stood here was destroyed
                bare = float(np.sqrt(((self.sig[c[1], c[0]] - s["empty"]) ** 2).sum())) < 6; s["bare"] = s.get("bare", 0) + 1 if bare else 0
                if s["bare"] > 8: s["built"], s["next"], s["look"], s["bare"] = None, t + 8, self.sig[c[1], c[0]].copy(), 0
        for c, s in sorted(self.spots.items(), key=lambda q: q[1]["real"] is not None):      # untried places first
            if s["real"] is False or s.get("asked") or t < s["next"] or not self.shows(self.spot(c)) or self.pushed: continue
            done = sum(q["built"] is not None for q in self.spots.values()); like = done % 2 if done > 1 else 0            # the first keys usually make money, so two of those first, then in turn
            key = self.keys[((like + (s["n"] % 4 == 3)) % min(2, len(self.keys))) if s["built"] is None else s["n"] % len(self.keys)]; s["n"] += 1; s["key"] = key; s["asked"] = self.spent = t; s["look"] = self.sig[c[1], c[0]].copy(); s["next"] = t + (2 if s["built"] is None and s["n"] < 4 else 6 if s["built"] is None else 9 if s["n"] < 5 else 40); self.why = f"pressing {key} on a building spot"
            if s["real"] is None and any(abs(m[0] - c[0]) < 5 and abs(m[1] - c[1]) < 4 and m[2] > t - 2.4 for m in self.marks) and t < s.setdefault("since", t) + 3:
                s["n"] -= 1; s["asked"] = None; s["next"] = 0; self.why = "letting old messages fade"; return self.park(self.prog())      # so that an answer can be told from them
            if s["real"] is None: self.testing = (c, self.above(c), t)
            x, y = (self.spot(c) - self.cam) * self.eye.k; self.marks.append((c[0], c[1], t - .8)); return self.prog().hold((), 50, (x, y)).hold(key, 100, (x, y)).hold((), 50, (x, y))
        return None
    def above(self, c):
        x, y = self.spot(c) - self.cam; s = self.size; g = self.eye.gray; return g[int(max(0, y - 2.6 * s)):int(max(1, y - .7 * s)), int(max(0, x - 1.5 * s)):int(x + 1.5 * s)].astype(int)
