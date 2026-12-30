"""Arena fighting on foot. Lessons first: many of these games will not begin until each control has been used a few times."""
import re
import cv2, numpy as np
from movers import Stage
from skills import Skill

VERBS = {"guard": r"\bblock|\bguard|\bshield|\bparr|\bdefend", "dodge": r"\broll|\bdodg|\bdash|\bevade", "strike": r"\bstrike|\battack|\bhit|\bslash|\bswing|\bpunch|\bkick|\bfight|\bfire"}

def controls(b):
    """What the brief says we can do, in the order it says it: (how, what, verb). Moving is one entry; 'or' gives two ways of doing one thing."""
    out = []
    for c in re.split(r"[.;,]", b.controls):
        low = c.lower(); verb = next((v for v, p in VERBS.items() if re.search(p, low)), "")
        if re.search(r"\bmoves?\b|\bwalks?\b", low) and b.dirs: out.append(("move", None, "move"))
        long = bool(re.search(r"\bhold", low)) or verb == "guard"; found = []
        for m in re.finditer(r"\b(left|right)?[ -]?(?:mouse )?(?:click\w*|button)\b", low): found.append((m.start(), "right" if m[1] == "right" else "left", "mouse"))
        for k in b._keys(c):
            if k not in b.dirs.values() and k not in b.start and k not in ("w", "a", "s", "d", "Escape", "Tab", "p", "m") and "Arrow" not in k: found.append((low.find(k.lower()), k, "key"))
        out += [("hold" if long else "tap", (kind, what), verb) for _, what, kind in sorted(found)]
    return out or [("tap", ("key", b.act or "Space"), "strike")]

class Lesson:
    """A line of light text on a dark strip, telling us what to do. It is not read, only watched: did it change, tick on, or go away?"""
    def __init__(self): self.shape = None; self.since = self.ticked = self.gone = -9.0; self.on = self.done = False; self.lines = self.odd = self.fulls = self.miss = 0
    def find(self, e):
        c1, c2, c3 = cv2.split(e.full); hi, lo = cv2.max(cv2.max(c1, c2), c3), cv2.min(cv2.min(c1, c2), c3); g = cv2.cvtColor(e.full, cv2.COLOR_BGR2GRAY); H, W = g.shape
        light = cv2.min(cv2.threshold(g, 185, 1, cv2.THRESH_BINARY)[1], cv2.threshold(cv2.subtract(hi, lo), 39, 1, cv2.THRESH_BINARY_INV)[1]); small = cv2.dilate(light, np.ones((2, 2), np.uint8))[::2, ::2]
        joined = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((1, W // 80), np.uint8)); n, _, st, _ = cv2.connectedComponentsWithStats(joined, connectivity=8); st = st[(st[:, 2] > .05 * W)] * 2 if n > 1 else st[:0]; out = []
        for x, y, w, h, a in st:
            if not (.1 * W < w < .9 * W and .012 * H < h < .06 * H and w > 6 * h): continue
            y0, y1, x0, x1 = max(0, y - 2), y + h + 2, x, x + w; box, li = g[y0:y1, x0:x1], light[y0:y1, x0:x1]; ink = li.mean()
            if not (.06 < ink < .6 and np.percentile(box, 25) < 100): continue
            y0, y1, x0, x1 = max(0, y - 2), y + h + 2, max(0, x - 3), x + w + 3; box = g[y0:y1, x0:x1]; inside = (np.median(box, 1) < 120)[:, None] & (np.median(box, 0) < 135)[None]; ys, xs = np.nonzero((box > 150) & inside)      # the whole line, its thin strokes too, but nothing beyond the strip
            if len(xs) < 20: continue
            out.append((x0 + int(xs.min()), y0 + int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1, box[ys.min():ys.max() + 1, xs.min():xs.max() + 1]))
        return out
    @staticmethod
    def full(g):
        """How alike the two numbers of a counter such as (2/3) at the end of the line are: about 1 means it has counted to the end."""
        g = cv2.resize(g[:, -4 * g.shape[0]:], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC).astype(np.float32); h, w = g.shape; best = -1.0
        for n in (1, 2):
            d = round(.42 * h * n); r = w - round(.33 * h); a = g[:, r - d:r]; a = a - a.mean()
            for o in range(round((.29 + .47 * n) * h), round((.42 + .55 * n) * h)):
                if r - d - o < 0: break
                b = g[:, r - d - o:r - o]; b = b - b.mean(); best = max(best, float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1)))
        return best
    def look(self, e, t):
        """'' nothing new, 'new' another line, 'tick' the same line with its end changed (a counter), 'gone'."""
        ls = self.find(e); self.lines = len(ls)
        if self.on and len(ls) > 1: ls = [z for z in ls if abs(z[1] - self.y) < .01 * e.H][:1]
        if len(ls) != 1:
            self.miss += 1; self.done = False
            if self.on and self.miss > 1: self.on = False; self.gone = t; return "gone"
            return ""
        self.miss = 0; x, y, w, h, g = ls[0]; self.y = y; self.box = (x, y, w, h); self.fulls = self.fulls + 1 if self.full(g) > .89 else 0; self.done = self.fulls > 1; ink = cv2.subtract(g, 135); old, self.shape = self.shape, (w, cv2.resize(ink, (360, 16), interpolation=cv2.INTER_AREA).astype(np.float32), cv2.resize(ink, (w, 16)).astype(np.float32)); was, self.on = self.on, True
        if was and old is not None:
            a, b = self.shape[1], old[1]
            def alike(u, v):
                u, v = u - u.mean(), v - v.mean(); return float((u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1))
            def best(lo, hi): return max(alike(a[:, lo + 4:hi - 4], b[:, lo + 4 + s:hi - 4 + s]) for s in range(-4, 5))
            head, tail = best(0, 290), best(316, 360); u, v = self.shape[2], old[2]; m = int(.7 * min(u.shape[1], v.shape[1])); tail = tail if head > .5 else 0.0
            fit, k = max((alike(u[:, 14:m - 14], v[:, 14 + k:m - 14 + k]), k) for k in range(-14, 15)); wide = abs(w - old[0]) > .035 * w
            if fit > .9:                                                                            # same size: compare the ends in place. A counter that grows a digit shifts the rest
                end = v.shape[1] - k; lo = end - 46; piece = u[:, max(0, lo):end]; tail = alike(piece, v[:, lo + k:lo + k + piece.shape[1]]) if lo > 0 and piece.shape[1] > 30 else 0.0; wide = False
            head = max(head, fit)
            self.sim = (round(head, 2), round(tail, 2), int(w), int(old[0]))
            if head > .5:
                self.odd = 0
                if not wide and tail > .96: return ""
                again = t - self.ticked < .35; self.ticked = t; return "" if again else "tick"           # some lines swell for a moment when they change
            self.odd += 1
            if self.odd < 3 or self.fulls: self.shape = old; return ""
        self.odd = 0; self.since = self.ticked = t; return "new"

class Crowd:
    """Everything whose colour this place has hardly shown before: people, and pointers to people out of sight."""
    def __init__(self): self.seen, self.mine = np.zeros(512), np.zeros(512); self.bright = 0.0; self.foes = []; self.me = None; self.lag = np.zeros(2); self.quiet = True; self.settle = False; self.night = self.dim = 0
    def look(self, e, walk, text=None):
        img, (H, W) = e.img, e.gray.shape; m = float(e.gray.mean()); self.bright = max(self.bright, m); self.dim = self.dim + 1 if m < .75 * self.bright else 0
        if self.dim > 20 and m > .35 * self.bright: self.bright = m / .8; self.dim = 0                               # it stays like this: a shady place, not a fade
        self.dark = self.dim > 0
        cx, cy = W / 2, H * .54; self.lag += (np.array(walk, float) * .078 * W - self.lag) * .45
        self.night = max(0, self.night) + 1 if self.dark else -12 if self.night >= 16 else min(0, self.night + 1) if self.night < 0 else 0      # a long dark spell ends in another place
        if self.dark: self.foes = []; self.me = (cx * e.k, cy * e.k); return []
        q = (img >> 5).astype(np.int32); code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]; bx, by = int(.09 * W), int(.17 * H); out = code.copy(); out[int(cy) - by:int(cy) + by, int(cx) - bx:int(cx) + bx] = -1
        share = np.bincount(out[out >= 0], minlength=512) / out.size; self.seen[share > .012] = 999
        edge = int(.07 * W); inner = np.bincount(code[int(.1 * H):-edge, edge:-edge].ravel(), minlength=512) / out.size
        if self.quiet: self.seen += inner > .0001                                    # what only ever shows at the edge points to someone out of sight
        if text: x, y, w, h = (int(v / e.k) for v in text); ink = np.bincount(code[y:y + h + 1, x:x + w].ravel(), minlength=512); self.seen[int(np.nonzero(ink > 6)[0].max(initial=511))] = 999      # writing is not a person
        if self.settle or self.night < 0: self.seen[share > .0001] = 999; self.settle = False                      # from now on only newcomers count
        new = (self.seen < 25)[code].astype(np.uint8); new = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)); new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8)); self.mask = new
        # our own colours: often in the middle of the picture, hardly anywhere else
        if self.quiet: mid = np.bincount(code[int(cy - .1 * H):int(cy + .08 * H), int(cx - .035 * W):int(cx + .035 * W)].ravel(), minlength=512); self.mine += np.where((mid > 12) & (share < .0004), 1.0, np.where(share > .001, -1.0, 0.0))
        k = e.k; at = ((cx + self.lag[0]) * k, (cy + self.lag[1]) * k); old = self.me or at; own = (self.mine > 4)[code].astype(np.uint8); own[:, :int(.25 * W)] = 0; own[:, int(.75 * W):] = 0
        ms = e.blobs(own, 8, .02); r = .045 * e.W; best = None                    # head, shield and blade: the heap of our colours that is biggest and nearest to where we should be
        for b in ms:
            near = [o for o in ms if abs(o.x - b.x) < r and abs(o.y - b.y) < 1.3 * r]; m = sum(o.area for o in near); x, y = sum(o.x * o.area for o in near) / m, sum(o.y * o.area for o in near) / m
            d = min(np.hypot(x - at[0], y - at[1]), np.hypot(x - old[0], y - old[1])); v = min(m, .0025 * e.W * e.H) * max(0, 1 - d / (.17 * e.W))
            if v > 0 and (best is None or v > best[0]): best = (v, x, y)
        self.me = best[1:] if best else at
        bs = [b for b in e.blobs(new, 25, .02) if b.w < .12 * e.W and b.h < .22 * e.H and .02 * e.H < b.h and b.w < 1.7 * b.h]
        self.foes = [b for b in bs if b.area > max(90, .3 * b.w * b.h) and np.hypot(b.x - self.me[0], b.y - self.me[1]) > .025 * e.W and not (b.left < self.me[0] < b.right and b.top < self.me[1] < b.bottom)]
        return self.foes

class Warning:
    """Many games paint a red ring or patch around somebody about to strike. Sudden strong red close to us, much more than there usually is."""
    def __init__(self): self.usual = []
    def look(self, e, me):
        """Where the red is (screen pixels), or None."""
        k, img = e.k, e.img; x, y, R = int(me[0] / k), int(me[1] / k), int(.15 * e.W / k); y0, x0 = max(int(.16 * img.shape[0]), y - R), max(0, x - R); p = img[y0:max(y0 + 1, y + R), x0:x + R].astype(np.int16)
        m = (p[..., 2] > 165) & (p[..., 1] < 105) & (p[..., 2] - p[..., 1] > 85) & (p[..., 2] - p[..., 0] > 85); n = int(m.sum()); usual = float(np.median(self.usual)) if self.usual else 0.0; self.usual = self.usual[-24:] + [n]
        if n < max(.0004 * img.shape[0] * img.shape[1], 2.5 * usual): return None
        ys, xs = np.nonzero(m); return (float(np.median(xs)) + x0) * k, (float(np.median(ys)) + y0) * k
class Spot:
    """Somebody to fight, in real screen pixels."""
    def __init__(s, x, y, w, h): s.x, s.y, s.w, s.h = x, y, w, h
class Arena(Skill):
    """Follow the lessons a game gives, each with the control the brief names next, then hunt: run at the nearest foe and strike without pause."""
    name = "fight"; PATIENCE = {"move": 2.0, "tap": 2.0, "hold": 4.5}; CHARGE = 1.7
    def __init__(self, a):
        super().__init__(a); self.lesson, self.crowd, self.uses, self.stage = Lesson(), Crowd(), controls(self.b), Stage(False); self.own = self.looks = None; self.warning, self.warned = Warning(), -9.0; self.cover = next((u[1] for u in self.uses if u[2] == 'guard' and u[1][0] == 'key'), next((u[1] for u in self.uses if u[2] == 'guard'), None)); self.signs = []; self.size = .05 * self.eye.W if hasattr(self.eye, 'W') else 40.0; self.points = []; self.i = 0; self.begun = self.passed = self.last = self.far = self.over = False; self.idle = 0; self.back = None; self.home = (0, 0); self.pushed = self.detour = 0; self.braced = -9.0; self.step_to, self.gap = (1, 0), 0.0; self.before = (0, 0); self.good = self.heading = None; self.close = 1e9; self.headed = -9.0
        self.since = self.worked = -9.0; self.down = None; self.walked = 0.0; self.side = 1; self.aim = None; self.aims = []; self.tried = []; self.walk = (0, 0); self.calm = 0.0; self.last_foe = -9.0; self.dodges = []; self.foe = None
        self.strike = next((u[1] for u in self.uses if u[2] == "strike" and u[0] == "tap"), next((u[1] for u in self.uses if u[2] == "strike"), None)) or (("mouse", "left") if self.b.mouse else ("key", self.b.act or "Space"))
        self.dodge = next((u[1] for u in self.uses if u[2] == "dodge"), None)
    def marks(self): return [(*self.crowd.me, (255, 0, 0))] + [(f.x, f.y, (0, 0, 255)) for f in self.crowd.foes[:6]] if self.crowd.me else []
    def walkers(self):
        """Whoever moves by himself is a foe, whatever his colour. It beats going by colours, once there are real fights."""
        e, C, S = self.eye, self.crowd, self.stage; bs = S.look(e, 0); k = S.k
        if C.dark or not bs or not self.over: return                                          # in a lesson the targets may be dummies that never move
        ax, ay = (.5 * e.W + C.lag[0] * e.k, .54 * e.H + C.lag[1] * e.k)      # the camera keeps us about here
        off = lambda b: float(np.hypot(b.x * k - ax, b.y * k - ay)); now = [b for b in bs if b.t == e.t and off(b) < .2 * e.W and max(b.w, b.h) * k < .22 * e.W]
        if self.own not in bs or e.t - self.own.t > .35: self.own = None
        like = lambda b: .5 if self.looks is None or b.look is None else float(b.look @ self.looks) / float(np.linalg.norm(self.looks) + 1e-6)
        worth = lambda b: min(b.e + 5, 40) * max(0, 1 - off(b) / (.17 * e.W)) * (.25 + like(b)) * (1.6 if b is self.own else 1); self.own = max(now, key=worth, default=self.own)
        if self.own and worth(self.own) <= 0: self.own = None
        if self.own and self.own.look is not None and off(self.own) < .07 * e.W: self.looks = self.own.look.copy() if self.looks is None else .97 * self.looks + .03 * self.own.look
        if self.own: C.me = (self.own.x * k, self.own.y * k)
        x, y = C.me
        if self.own and self.own.hits > 4 and self.own.h * k < .2 * e.H: self.size += .05 * (max(self.own.w, .8 * self.own.h) * k - self.size)
        self.points = self.points[-3:] + [self.a.cursor or (-99, -99)]; big = 1.9 * max(self.size, .03 * e.W); out = []
        for b in bs:
            bx, by = b.x * k, b.y * k; n = float(np.hypot(bx - x, by - y))
            if b.hits == 1: b.near = n < .11 * e.W                                             # born beside us: more likely our own blade than a person
            if b is self.own or b.hits < (9 if getattr(b, "near", True) else 4) or e.t - b.t > .25 or b.stuck > 3 or b.w > 1.8 * b.h or b.h * k < .5 * self.size or b.w * b.h * k * k < .2 * self.size ** 2 or max(b.w, .8 * b.h) * k > big: continue
            if n < .02 * e.W or b.went < 5 or by < .16 * e.H and abs(bx - e.W / 2) < .22 * e.W or any(np.hypot(bx - u, by - v) < .035 * e.W for u, v in self.points): continue      # ourselves, what only trembles, the bars at the top, our own pointer
            out.append(Spot(bx, by, b.w * k, b.h * k))
        edge = lambda f: min(f.x, e.W - f.x) < .08 * e.W or min(f.y, e.H - f.y) < .12 * e.H; cand = [f for f in C.foes if all(np.hypot(f.x - u, f.y - v) > .025 * e.W for u, v in self.points)]; old, self.signs = self.signs, []
        for f in cand:                                                                         # a mark that stays at the edge while the place goes by points to somebody
            if edge(f): self.signs.append((f.x, f.y, 1 + max([n for a, b, n in old if np.hypot(a - f.x, b - f.y) < .07 * e.W], default=0)))
        C.foes = out or [f for f in cand if not self.over or edge(f) and any(n > 5 and (a, b) == (f.x, f.y) for a, b, n in self.signs)]
    # -- small helpers
    def keys(self, v):
        self.pushed = self.pushed + 1 if any(v) and any(self.before) and self.eye.change < .05 else 0; self.before = v      # we walk but the picture stands still: something is in the way
        if self.pushed > 2: self.pushed = 0; self.detour = 3
        if self.detour > 0 and any(v): self.detour -= 1; v = (v[0] or 1, v[1] or 1) if not all(v) else (v[0], 0)
        d = self.b.dirs; self.walk = v; self.home = (self.home[0] + v[0], self.home[1] + v[1]); return [k for k in (d.get("right" if v[0] > 0 else "left") if v[0] else None, d.get("down" if v[1] > 0 else "up") if v[1] else None) if k]
    def press(self, p, what, ms, keys=(), at=None): return p.hold(list(keys) + [what[1]], ms, at) if what[0] == "key" else p.hold(keys, ms, at, what[1])
    def away(self, foe):
        """Direction to a foe, as steps for the keys, how far it is, and a far point that way to aim at."""
        x, y = self.crowd.me; dx, dy = foe.x - x, foe.y - y; n = float(np.hypot(dx, dy)) or 1.0
        if n > .05 * self.eye.W or not self.heading or self.eye.t - self.headed > .5: self.heading, self.headed = (dx / n, dy / n), self.eye.t      # toe to toe the two are hard to tell apart: keep swinging the same way
        ux, uy = self.heading; dx, dy = ux * n, uy * n; W, H = self.eye.W, self.eye.H
        far = max(n, min([.3 * W] + [((W - 5 if u > 0 else 5) - x) / u if i else ((H - 5 if u > 0 else 5) - y) / u for i, u in ((1, ux), (0, uy)) if abs(u) > .05]))                 # as far as fits in the picture
        return (int(dx > .38 * n) - int(dx < -.38 * n), int(dy > .38 * n) - int(dy < -.38 * n)), n, (x + dx / n * far, y + dy / n * far)
    def step(self):
        e, t = self.eye, self.eye.t; ev = self.lesson.look(e, t); self.crowd.look(e, self.walk, self.lesson.box if self.lesson.on else None); self.walk = (0, 0); L = self.lesson
        if self.crowd.night < 0 and 2 * self.i >= len(self.uses): self.over = True               # the lessons were in another place
        self.idle = 0 if ev == "tick" else self.idle + (self.begun and L.on)
        if self.idle > 5 * 4 * sum(self.PATIENCE[u[0]] for u in self.uses): self.over = True                 # nothing we can do changes this line: it is only a hint
        self.walkers(); p = self.study(t, ev) if not self.over and (self.begun or L.on or ev or t < 3) else None
        return p or self.hunt(t)
    # -- lessons
    def study(self, t, ev):
        L = self.lesson; us = self.uses
        if not self.begun:
            if ev == "gone": self.begun = True; self.since = t; self.i = 0
            else: self.why = "getting past the title"; return self.press(self.prog(), self.strike, 50, (), (self.eye.W / 2, self.eye.H / 2)).hold((), 50)
        if ev == "new": self.since = t; self.down = self.down if us[min(self.i, len(us) - 1)][0] == "hold" else None; self.aims = [(b.x, b.y) for b in sorted(self.eye.movers(30), key=lambda b: -b.area)[:3]]; self.tried = []
        live = L.on and not self.passed
        if ev == "tick":
            self.worked = t; self.far = False; self.back = None
        elif self.good and live and t - max(self.worked, self.since) > 2.6: self.good = None; self.since = t; self.close = 1e9      # that swing hit nothing: aim afresh
        over = L.on and L.done and self.worked >= self.since                                    # the counter is full: get ready for what comes next
        if (over or ev == "gone") and not self.passed:
            if (self.worked >= self.since or t - self.since > .5) and self.i < len(us):
                v = us[self.i]; self.i += 1; self.passed = True; self.since = t
                while self.i < len(us) and us[self.i][0] == v[0] and us[self.i][2] == v[2]: self.i += 1                 # another way of doing the same
            if self.i < len(us) and us[self.i][2] == 'guard' and not self.last: self.crowd.settle = True
            self.down = None; self.walked = 0.0
        if ev == "new": self.passed = False
        live = L.on and not self.passed
        if self.i >= len(us) and not L.on and t - L.gone < 2.5 or self.i >= len(us) and self.passed: self.i = len(us) - 1; self.last = True      # all learnt: stay ready until it says go
        if self.i >= len(us) or self.last and (L.on and not self.passed or not L.on and t - L.gone > 2.5) or not (L.on or t - L.gone < 4): return None
        if live and t - max(self.since, self.worked) > self.PATIENCE[us[self.i][0]] * (1 + (us[self.i][2] == "guard")): self.i = (self.i + 1) % len(us); self.since = t; self.down = None; self.aim = None
        self.alive = t; how, what, verb = us[self.i]; self.crowd.quiet = verb in ('move', 'dodge'); self.why = f"lesson: {verb} {how} {what[1] if what else ''}"; p = self.prog(); here = self.aim or (self.eye.W * .7, self.eye.H * .5)
        if how == "move":
            if not live and self.walked > 1.0: self.i = min(self.i + 1, len(us) - 1); self.why = "waiting"; return p.hold((), 200)
            self.walked += .2; return p.hold(self.keys((1, 0)), 400)
        if how == "tap":
            if not live: return p.hold((), 200, here)
            if verb != "strike":                                                              # there and back, so as not to wander off
                self.side = -self.side; self.press(p, what, 150, self.keys((self.side, 0))).hold(self.keys((self.side, 0)), 250); p.commit = True; return p
            f = self.near(); at = self.away(f)[2] if f and (live or not self.aims) else self.target(); self.tried.append(at); self.aim = at; self.good = None; self.close = 1e9
            return self.press(self.press(p, what, 50, (), at).hold((), 50), what, 50, (), at).hold((), 50)
        f = self.near()
        if f:
            _, n, at = self.away(f)
            if verb != "strike": self.aim = here = at
            elif n < self.close: self.close = n; self.good = self.aim = at                       # charging: pick the closest and stay on it
        if verb == "strike" and self.good: here = self.good
        if self.down is None: self.down = t
        if verb == "guard":
            W = self.eye.W
            if f: self.step_to, self.gap = self.away(f)[:2]
            elif t - self.last_foe > 1.5: return self.press(p, what, 400, (), here)
            step, n = self.step_to, self.gap
            if self.worked > self.since and 0 <= t - self.worked < 1.4 and not self.far: step = self.back = self.back or self.retreat(step); self.far = n > .29 * W; self.why += ": it struck, step back"; return p.hold(self.keys(step), 200, here)       # draws it into its next attack sooner
            if n < .13 * W and self.worked < t - 1.4: self.braced = t
            if n > .15 * W and t - self.braced > .9: return p.hold(self.keys(step), 200, here)            # once it is close, keep the guard up until its blow has landed
            return self.press(p, what, 400, self.keys(step) if .06 * W < n < .2 * W else (), here)
        left = max(0, int(round((self.down + self.CHARGE - t) * 20)) * 50)                       # let go the moment it is charged, and start the next one at once
        if left < 200 and live: self.down = t + (left + 50) / 1000; return self.press(self.press(p, what, left, (), here).hold((), 50, here), what, 350, (), here)
        return self.press(p, what, 400, (), here)
    def retreat(self, step):
        """Away from a foe, and of those ways the one that leads back to where we started."""
        ways = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x or y) and (x * step[0] + y * step[1]) / np.hypot(x, y) / (np.hypot(*step) or 1) < -.6] or [(-step[0], -step[1])]
        return min(ways, key=lambda v: np.hypot(self.home[0] + 4 * v[0], self.home[1] + 4 * v[1]))
    def near(self):
        """The nearest foe, but rather the one we are already busy with."""
        W, was = self.eye.W, self.foe if self.eye.t - self.last_foe < .5 else None; fs = self.crowd.foes
        if not fs: return None
        f = min(fs, key=lambda f: np.hypot(f.x - self.crowd.me[0], f.y - self.crowd.me[1]) - (.2 * W if was and np.hypot(f.x - was[0], f.y - was[1]) < .08 * W else 0)); self.foe, self.last_foe = (f.x, f.y), self.eye.t; return f
    def target(self):
        """Where to swing when nobody stands out: at whatever just appeared, then all round."""
        W = self.eye.W; x, y = self.crowd.me; n = len(self.tried); a = n * np.pi / 2 + .4; dx, dy = np.cos(a), np.sin(a)
        if n < len(self.aims): dx, dy = self.aims[n][0] - x, self.aims[n][1] - y
        r = float(np.hypot(dx, dy)) or 1.0; return (x + dx / r * .25 * W, y + dy / r * .25 * W)
    # -- fighting
    def hunt(self, t):
        e, p = self.eye, self.prog(); W, H = e.W, e.H
        if self.crowd.dark: self.why = "waiting for the picture"; self.calm = 0.0; self.alive = t; return p.hold((), 200)
        fs = self.crowd.foes; self.crowd.quiet = not fs; red = self.warning.look(e, self.crowd.me)
        if red:                                                                                # a blow is coming. Our own hits stop whoever we are hitting, but not the others
            far = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1])); busy = self.foe and t - self.last_foe < .5 and far(self.foe, red) < .06 * W and far(self.foe, self.crowd.me) < .1 * W
            if not (busy and sum(far((f.x, f.y), self.crowd.me) < .16 * W for f in fs) < 2): self.warned, self.threat = t, red
        if t - self.warned < .45:
            self.last_foe = max(self.last_foe, t - .3)
            if self.cover: self.why = "a blow is coming: guard"; return self.press(p, self.cover, 200, (), self.threat)
            if self.dodge and t == self.warned: self.why = "a blow is coming: dodge"; x, y = self.crowd.me; v = self.keys((1 if self.threat[0] < x else -1, int(self.threat[1] < y - .05 * H) - int(self.threat[1] > y + .05 * H))); return self.press(p, self.dodge, 150, v).hold(v, 50)
        if fs:
            f = self.near(); step, n, at = self.away(f); self.aim = at; self.calm = 0.0; keys = self.keys(step); self.why = f"foe at {n:.0f}px of {len(fs)}"
            if n > .2 * W: return p.hold(keys, 200, at)
        elif t - self.last_foe < .6 and self.aim: at = self.aim; keys = (); self.why = "still swinging"
        else:
            self.calm += .2; self.why = "nobody here: moving on"; keys = self.keys((1, 0))
            self.dodges = [d for d in self.dodges if d > t - 5]
            if self.dodge and self.calm > 2.4 and len(self.dodges) < 6: self.dodges.append(t); return self.press(p, self.dodge, 150, keys, (.75 * W, H / 2)).hold(keys, 150)
            return p.hold(keys, 200, (.75 * W, H / 2))
        s = self.strike; return self.press(self.press(p, s, 50, keys, at).hold(keys, 50), s, 50, keys, at).hold(keys, 50)
