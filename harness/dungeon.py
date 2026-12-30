"""Dungeons seen from above, larger than the screen: keep a map while the view scrolls, know ourselves by what answers our keys,
shoot what lines up with us, pick up what lies still, and otherwise walk to the nearest edge of what we have seen."""
import re
import cv2, numpy as np
from skills import Skill
from rooms import Finder, Tracker

WAYS = {(-1, 0): ("left",), (1, 0): ("right",), (0, -1): ("up",), (0, 1): ("down",), (-1, -1): ("left", "up"), (1, -1): ("right", "up"), (-1, 1): ("left", "down"), (1, 1): ("right", "down")}
BOX = np.ones((3, 3), np.uint8)
SIDE = 480                                                                  # the map is SIDE x SIDE cells, a third of a body each

class Thing:
    __slots__ = ("x", "y", "w", "h", "look", "wx", "wy", "vx", "vy", "seen", "rest", "kind", "ours", "dirs", "part", "trail", "live")
    def __init__(s, x, y, w, h, look): s.x, s.y, s.w, s.h, s.look, s.vx, s.vy, s.seen, s.rest, s.kind, s.ours, s.dirs, s.part, s.trail, s.live = x, y, w, h, look, 0.0, 0.0, 0, 0, None, 0.0, frozenset(), False, (), False

class Kind:
    """Everything that looks alike. What one of them does tells us about the others."""
    def __init__(s, look): s.look, s.moved, s.still, s.solid, s.taken, s.lane, s.free = look, 0.0, 0.0, 0, 0, 0, 0
    @property
    def alive(s): return s.moved > 2 and s.moved > .2 * s.still
    @property
    def shot(s): return s.lane > 3 and s.lane > 3 * s.free                          # seen only where we have just fired: our own shots and their sparks
    @property
    def bars(s): return s.solid > 1 and s.solid > 2 * s.taken and not s.alive      # it stops us and stays: a door, most likely

class Dungeon(Skill):
    name = "dungeon"
    def __init__(self, a):
        super().__init__(a); self.n = 0; self.sent = [((0, 0), False)] * 3; self.size = None; self.rect = None; self.me_look = None; self.exit_look = None; self.speed = None; self.calm = 0; self.pace = []; self.refloor = False; self.blind = self.nowhere = 0; self.last_t = None; self.taken = 0; self.doors = np.zeros(512); self.lanes = []; self.trust = 0; self.proven = False; self.known = []; self.moved_at = -99; self.boom = -99; self.duds = self.crowd = 0
        def named(what):
            """The key that the brief names for this."""
            m = re.search(rf"\b(Enter|Shift|Space|[A-Z])\b(?: key)?(?: to)?(?: \w+){{0,3}} (?:{what})", self.b.controls); k = m and (m[1] if len(m[1]) > 1 else m[1].lower()); return k if k and k != self.b.fire and k not in self.b.dirs.values() else None
        self.special = named("potion|bomb|magic|spell|special|nuke"); self.reload = named("reload"); k = named("pick|grab|collect|take|open|interact|enter|use"); self.use = k if k not in (self.special, self.reload) else None; self.rounds = 0
        self.taps = bool(self.b.fire) and self.b.fire[0] != "@" and not any(how == "hold" and k == self.b.fire and "fire" in roles for how, k, roles, _ in self.b.uses); self.idle = 0; self.fog = False; self.flips = 0      # unless the brief says to hold it, some guns fire once for each press
        offers = [k for k in self.b.start if k.isdigit()]                        # a choice of heroes: which one plays best cannot be read from the brief, so it is a setting
        if len(offers) > 1: k = offers[min(len(offers) - 1, int(self.p["dungeon_pick"]))]; self.b.start = [k] + [q for q in self.b.start if q != k]
        self.finder = Finder(); self.hint = None; self.tracker = None; self.useless = 0
        self.fresh()
    def fresh(self):
        """A new place: forget the map, keep what we know about ourselves and about how things look."""
        self.ox = self.oy = 0; self.grid = np.zeros((SIDE, SIDE), np.uint8); self.night = None; self.unseen = None; self.battered = {}; self.open_before = 0; self.been = np.zeros((SIDE, SIDE), np.uint8); self.box = None; self.things, self.loot, self.tried, self.fails = [], {}, {}, {}; self.pos = None; self.floor = None; self.walls = np.zeros(512); self.kinds = getattr(self, "kinds", [])
        self.goal = None; self.lost_for = 0; self.stuck = 0; self.last_touch = None; self.path = []; self.dull = {}; self.jam = -99; self.shut = []; self.since = self.n; self.gates = []; self.volley = {}; self.no_fire = {}; self.away = 0; self.shape = None; self.trail = self.walked = []; self.fixed = -9; self.braced = self.backed = 0; self.post = None; self.retreat = (0, (0, 0)); self.hush = -9; self.trust, self.proven = min(1, getattr(self, "trust", 0)), False
    def marks(self):
        k = self.eye.k; s = self.size or 10; out = [((o.x) * k, (o.y) * k, (255, 0, 255) if o.kind and o.live else (255, 200, 0)) for o in self.things]
        c = self.cell(); out += [((i * c + self.ox) * k, (j * c + self.oy) * k, (0, 255, 0)) for i, j in self.path[::3]]
        if self.pos: out.append((self.pos[0] * k, self.pos[1] * k, (0, 0, 255)))
        if self.goal: out.append(((self.goal[0] * c + self.ox) * k, (self.goal[1] * c + self.oy) * k, (0, 255, 255)))
        if self.rect: x0, y0, x1, y1 = self.rect; out += [(x * k, y * k, (255, 255, 255)) for x in (x0, x1) for y in (y0, y1)]
        return out

    # ---- seeing -------------------------------------------------------------------------------------------------------------
    def body(self): return self.size or self.eye.gray.shape[1] / 48
    def cell(self): return max(2, int(self.body() / 3))
    def scroll(self):
        """How far the picture slid since the last one. Returns None if this is a different place altogether."""
        e = self.eye
        push, fired = self.sent[-2]; going = any(push) and not fired
        if e.prev is None or e.change < (.001 if going else .04): return 0, 0      # a floor of equal tiles can slide by one tile and look almost the same
        H, W = e.gray.shape; x0, y0, x1, y1 = self.rect or (0, 0, W, H); m = int(3.2 * self.body())
        if x1 - x0 < 4 * m or y1 - y0 < 4 * m: return 0, 0
        a = np.float32(e.prev[y0 + m:y1 - m, x0 + m:x1 - m]); q = cv2.matchTemplate(np.float32(e.gray[y0:y1, x0:x1]), a, cv2.TM_SQDIFF) / a.size
        v = (self.speed or 6 * self.body()) * e.dt; ys, xs = np.mgrid[-m:q.shape[0] - m, -m:q.shape[1] - m]; still = moved = 0
        if going and self.pos and self.lost_for == 0 and e.prev_img is not None:   # if we are still in the same spot of the picture although we walked, the picture went with us
            b = self.body(); x, y = self.pos; here = [i[max(0, int(y - b / 2)):int(y + b / 2) + 1, max(0, int(x - b / 2)):int(x + b / 2) + 1].reshape(-1, 3) >> 5 for i in (e.prev_img, e.img)]
            if len(here[0]) and len(here[0]) == len(here[1]): same = self.alike(*(np.bincount(h @ np.array([64, 8, 1]), minlength=512) / len(h) for h in here)); still, moved = (.5 * b, 0) if same > .6 else (0, .5 * b)
        far = np.minimum(np.abs(xs) + still * bool(push[0]), np.abs(xs + push[0] * v) + moved * bool(push[0])) + np.minimum(np.abs(ys) + still * bool(push[1]), np.abs(ys + push[1] * v) + moved * bool(push[1]))      # we either went where we pushed or stood still
        q = q + far * .02 * a.var() / self.body(); j, i = np.unravel_index(q.argmin(), q.shape)
        if q[j, i] > .55 * a.var() and e.change > .15: return None
        return int(i - m), int(j - m)

    def same_place(self):
        """The picture changed a lot. If the walls still fit, it was only an explosion or a flash."""
        old = self.shape
        if old is None or self.floor is None or self.rect is None: return None
        keep = self.rect; ox, oy = self.ox, self.oy; got = self.look(); x0, y0, x1, y1 = keep; m = int(2.2 * self.body()); self.rect = keep
        if got is None or old.shape != got[0].shape or x1 - x0 < 4 * m or y1 - y0 < 4 * m: return None
        a = np.float32(old[y0 + m:y1 - m, x0 + m:x1 - m])
        if a.var() < .02: return None
        q = cv2.matchTemplate(np.float32(got[0][y0:y1, x0:x1]), a, cv2.TM_SQDIFF) / a.size; j, i = np.unravel_index(q.argmin(), q.shape)
        return (int(i - m), int(j - m)) if q[j, i] < .3 * a.var() else None
    def trod(self, near, shape):
        """The ground we have walked over and left."""
        s = self.body(); m = np.zeros(shape, bool); r = .35 * s
        for wx, wy in self.trail:
            x, y = wx + self.ox, wy + self.oy
            if max(abs(x - near[0]), abs(y - near[1])) > 1.2 * s: m[max(0, int(y - r)):max(0, int(y + r) + 1), max(0, int(x - r)):max(0, int(x + r) + 1)] = True
        return m
    def learn_floor(self, lab, near=None):
        """The floor is what most of the lit picture is made of, or, once we know where we stand, what surrounds us."""
        L, a, b = (lab[..., i].astype(int) for i in range(3)); m = L > 35; s = self.body(); code = (a >> 3) * 32 + (b >> 3)
        def share(m): n = np.bincount(code[m], minlength=1024).reshape(32, 32).astype(np.float32); return cv2.blur(n, (2, 2), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT) / max(1, m.sum())
        if near is not None:
            trod = self.trod(near, L.shape) & m
            if trod.sum() > 40: m, wide = trod, 1                                  # where we have just walked is floor, for certain
            else:                                                                  # next to us, and common in the wider view as well: we may be standing by a wall
                H, W = L.shape; ys, xs = np.ogrid[:H, :W]; d = np.maximum(np.abs(xs - near[0]), np.abs(ys - near[1])); wide = share(m & (d < 9 * s)); m = m & (d < 1.6 * s) & (d > .65 * s)
        if m.sum() < 30: return
        n = share(m) * (wide if near is not None else 1); i, j = np.unravel_index(n.argmax(), n.shape)
        w = m & (np.abs((a >> 3) - i - .5) < 1) & (np.abs((b >> 3) - j - .5) < 1); self.floor = (float(np.median(L[w])), float(np.median(a[w])), float(np.median(b[w])))

    def look(self):
        """Split the picture into floor, walls and things standing on the floor."""
        e = self.eye; lab = cv2.cvtColor(cv2.blur(e.img, (3, 3)), cv2.COLOR_BGR2LAB); s = self.body()
        if self.floor is None: self.learn_floor(lab)
        if self.floor is None: return None
        L, a, b = self.floor; d = lab.astype(np.int16); low = .5 if self.fog else .3; floor = ((np.abs(d[..., 1] - a) < 8) & (np.abs(d[..., 2] - b) < 8) & (d[..., 0] > low * L) & (d[..., 0] < 1.45 * L)).astype(np.uint8)
        floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, BOX); dark = d[..., 0] < (.14 * L if self.fog else 26); self.unseen = self.dim(floor, d[..., 0], L) if self.fog else None
        # the window onto the dungeon: as far as floor has ever been seen, plus the wall around it
        n, lb, st, _ = cv2.connectedComponentsWithStats(floor); big = [i for i in range(1, n) if st[i][4] > 6 * s * s]
        if not big: return None
        x0, y0 = min(st[i][0] for i in big), min(st[i][1] for i in big); x1, y1 = max(st[i][0] + st[i][2] for i in big), max(st[i][1] + st[i][3] for i in big); lit = ~dark; H, W = dark.shape
        if self.rect: r = self.rect; x0, y0, x1, y1 = min(x0, r[0]), min(y0, r[1]), max(x1, r[2]), max(y1, r[3])
        for _ in range(int(2.2 * s)):
            if x0 > 0 and lit[y0:y1, x0 - 1].mean() > .08: x0 -= 1
            if x1 < W and lit[y0:y1, x1].mean() > .08: x1 += 1
            if y0 > 0 and lit[y0 - 1, x0:x1].mean() > .08: y0 -= 1
            if y1 < H and lit[y1, x0:x1].mean() > .08: y1 += 1
        self.rect = (x0, y0, x1, y1)
        code = (e.img[..., 0] >> 5).astype(np.int32) * 64 + (e.img[..., 1] >> 5) * 8 + (e.img[..., 2] >> 5); inside = np.zeros_like(floor); inside[y0:y1, x0:x1] = 1
        rest = ((floor == 0) & ~dark).astype(np.uint8) & inside; k = int(3.5 * s); line = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((3, k), np.uint8)) | cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((k, 3), np.uint8))
        c = code[line > 0]
        if len(c): self.walls = .97 * self.walls + np.bincount(c, minlength=512) / len(c)
        wall_code = self.walls > .03 * max(1e-9, self.walls.sum()); wall = (wall_code[code] & (floor == 0) & (d[..., 0] > .3 * L)).astype(np.uint8)
        thing = ((floor == 0) & (wall == 0)).astype(np.uint8) & inside; thing = cv2.morphologyEx(thing, cv2.MORPH_OPEN, BOX); k = int(1.6 * s) + 1; pit = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) & inside; thing &= 1 - pit
        # a thin straight bar across the floor is a door; learn its colours where nothing leans against it
        k = int(1.8 * s); across, down = np.ones((1, k), np.uint8), np.ones((k, 1), np.uint8); q = int(.75 * s) + 1; thin = thing & (1 - cv2.dilate(cv2.morphologyEx(thing, cv2.MORPH_OPEN, np.ones((q, q), np.uint8)), BOX))
        no = wall | pit | dark.astype(np.uint8); m = max(3, int(.45 * s)); self.bars = []
        def sides(x, y, w, h):
            """How much floor, and how much wall or nothing, lies along either side."""
            two = ((slice(max(0, y - m), y), slice(x, x + w)), (slice(y + h, y + h + m), slice(x, x + w))) if w > h else ((slice(y, y + h), slice(max(0, x - m), x)), (slice(y, y + h), slice(x + w, x + w + m)))
            return sorted((float(floor[z].mean()) if floor[z].size else 0.0, float(no[z].mean()) if no[z].size else 1.0) for z in two)
        def rows(mask):
            for kern in (across, down):
                n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern))
                for i in range(1, min(n, 40)):
                    x, y, w, h = (int(v) for v in st[i][:4])
                    if min(w, h) < .8 * s: yield x, y, w, h, code[y:y + h, x:x + w][lb[y:y + h, x:x + w] == i]
        for x, y, w, h, z in rows(thin):
            if sides(x, y, w, h)[0][0] > .6: self.doors = .97 * self.doors + np.bincount(z, minlength=512) / len(z)
        if self.doors.sum() > 2:
            for x, y, w, h, _ in rows(cv2.morphologyEx(thing & (self.doors > .04 * self.doors.sum())[code].astype(np.uint8), cv2.MORPH_CLOSE, BOX)):
                (_, n0), (f1, n1) = sides(x, y, w, h)
                if f1 > .5 and max(n0, n1) < .5: x0_, y0_ = max(0, x - (w < h)), max(0, y - (w > h)); self.bars.append((x0_, y0_, w + 2 * (w < h), h + 2 * (w > h)))
            for x, y, w, h in self.bars: thing[y:y + h, x:x + w] = 0
        n, lb, st, ce = cv2.connectedComponentsWithStats(thing, connectivity=4); void = np.zeros(n, bool); out = []
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area > 5 * s * s and dark[y:y + h, x:x + w][lb[y:y + h, x:x + w] == i].mean() > .8: void[i] = True; continue      # solid black: nothing there
            if area < .12 * s * s: continue
            if max(w, h) < 1.7 * s: out.append(self.thing(code, x, y, w, h, ce[i][0], ce[i][1], lb[y:y + h, x:x + w] == i)); continue
            if self.fog: void[i] = True; continue                                                                     # in the dark a crowd is unlikely: a piece of wall
            nx, ny = max(1, round(w / s)), max(1, round(h / s))                                                       # a crowd: cut it into body-sized pieces
            for gy in range(ny):
                for gx in range(nx):
                    X, Y, X1, Y1 = x + w * gx // nx, y + h * gy // ny, x + w * (gx + 1) // nx, y + h * (gy + 1) // ny; p = lb[Y:Y1, X:X1] == i
                    if p.sum() > .3 * s * s: out.append(self.thing(code, X, Y, X1 - X, Y1 - Y, (X + X1) / 2, (Y + Y1) / 2, p)); out[-1].part = True
        blocked = wall | void[lb].astype(np.uint8) | pit
        if self.unseen is not None: blocked = (blocked | (d[..., 0] < .5 * L) & (floor == 0)).astype(np.uint8); out = [o for o in out if not self.unseen[min(H - 1, int(o.y)), min(W - 1, int(o.x))]]
        if len(out) > 140: x, y = self.pos or ((x0 + x1) / 2, (y0 + y1) / 2); out.sort(key=lambda o: (max(abs(o.x - x), abs(o.y - y)) > 3 * s, o.part, abs(o.x - x) + abs(o.y - y)))      # too many to follow: those near us and those that stand alone matter most
        return blocked, out[:140], lab
    def dim(self, floor, light, L):
        """With a lamp and darkness around us, only what is near enough can be judged: beyond, a wall and dark floor look the same."""
        H, W = floor.shape; x, y = self.pos or (W / 2, H / 2); ys, xs = np.ogrid[:H, :W]; far = np.hypot(xs - x, ys - y); s = self.body(); _, lb = cv2.connectedComponents(floor); near = np.where(floor > 0, far, 1e9); i = int(near.argmin()); mine = lb == lb.flat[i] if near.flat[i] < 1.5 * s else np.zeros((H, W), bool)
        self.reach = max(2.5 * s, float(np.percentile(far[mine], 97))) if mine.sum() > 50 else 3 * s; return (light < .14 * L) | (far > .85 * self.reach) & (floor == 0) | (far > 1.2 * self.reach)
    def lamp(self, floor, blocked):
        """Does the ground grow darker as we leave and lighter as we come? Then black means unknown here, not empty."""
        L = self.floor[0]; c = self.cell(); x0, y0, x1, y1 = self.rect; i0, j0 = -((self.ox - x0) // c), -((self.oy - y0) // c); X, Y = i0 * c + self.ox, j0 * c + self.oy; nx, ny = (x1 - X) // c, (y1 - Y) // c; h = SIDE // 2
        if nx < 3 or ny < 3 or i0 + h < 1 or j0 + h < 1 or i0 + h + nx >= SIDE or j0 + h + ny >= SIDE: return
        g = floor[Y:Y + ny * c, X:X + nx * c].astype(np.float32).reshape(ny, c, nx, c).mean((1, 3)); g[(blocked[Y:Y + ny * c, X:X + nx * c].reshape(ny, c, nx, c).mean((1, 3)) > .2)] = 0
        if self.night is None or max(abs(self.night[3][0] - self.wpos[0]), abs(self.night[3][1] - self.wpos[1])) > 1.4 * self.body():
            if self.night is not None:                                              # the same ground from two places: has its brightness changed?
                q, i1, j1, _ = self.night; a, b = max(i0, i1), max(j0, j1); u, v = min(i0 + nx, i1 + q.shape[1]), min(j0 + ny, j1 + q.shape[0])
                if u > a and v > b:
                    A, B = g[b - j0:v - j0, a - i0:u - i0], q[b - j1:v - j1, a - i1:u - i1]; m = (A > .15 * L) & (B > .15 * L) & (np.maximum(A, B) > .5 * L); n = np.count_nonzero(m)
                    if n > 30:                                                  # in lamplight it has, and what is nearer to us now is what got brighter
                        ys, xs = np.mgrid[b:v, a:u] * c; far = lambda p: np.hypot(xs - p[0], ys - p[1]); odd = m & (np.abs(A - B) > .06 * L); z = np.count_nonzero(odd) / n; fits = float(((A > B) == (far(self.wpos) < far(self.night[3])))[odd].mean()) if z else 0.0
                        self.flips = max(0, self.flips + (1 if z > .2 and fits > .8 else -.5))
            self.night = (g, i0, j0, self.wpos)
        if self.flips >= 2: self.fog = True; self.tracker = self.tracker or Tracker(self.eye, *self.pos, .8 * self.size, 1.2 * self.size); self.why = "it is dark: only what is near counts"; self.grid[:] = 0; self.box = None; self.loot = {}; self.gates = []; self.walls[:] = 0; self.doors[:] = 0
    def thing(self, code, x, y, w, h, cx, cy, p):
        q = np.bincount(code[y:y + h, x:x + w][p], minlength=512).astype(np.float32); return Thing(float(cx), float(cy), float(w), float(h), q / q.sum())

    @staticmethod
    def alike(a, b): return float(np.minimum(a, b).sum())
    def sort(self, now):
        """Match things with the last picture's and learn, for each kind, whether it moves by itself."""
        s, old = self.body(), list(self.things); all_ = np.array([k.look for k in self.kinds], np.float32).reshape(-1, 512)
        for o in now:
            o.wx, o.wy = o.x - self.ox, o.y - self.oy; fit = np.minimum(all_, o.look).sum(1); i = int(fit.argmax()) if len(fit) else -1
            if i < 0 or fit[i] < (.25 if o.part and len(fit) > 9 else .5):      # a piece of a crowd teaches us little about looks
                if len(self.kinds) > 60: self.kinds.sort(key=lambda k: -(k.moved + k.still)); self.kinds.pop()
                best = Kind(o.look.copy()); self.kinds.append(best); all_ = np.array([k.look for k in self.kinds], np.float32)
            elif o.part: best = self.kinds[i]
            else: best = self.kinds[i]; best.look = .95 * best.look + .05 * o.look; all_[i] = best.look
            o.kind = best; near = [(abs(p.wx - o.wx) + abs(p.wy - o.wy), i) for i, p in enumerate(old) if abs(p.wx - o.wx) < 2.2 * s and abs(p.wx - o.wx) + abs(p.wy - o.wy) < 2.2 * s and (p.kind is best or self.alike(p.look, o.look) > (.3 if self.me_look is None else .45))]
            o.live = best.alive
            if not near: continue
            d, i = min(near); p = old.pop(i); o.vx, o.vy = (o.wx - p.wx) / self.eye.dt, (o.wy - p.wy) / self.eye.dt; o.seen = p.seen + 1; o.ours, o.dirs = p.ours, p.dirs; o.trail = (p.trail + ((p.wx, p.wy),))[-8:]; o.rest = p.rest + 1 if d < .2 * s else 0
            o.live |= not o.part and len(o.trail) > 2 and np.hypot(o.wx - o.trail[0][0], o.wy - o.trail[0][1]) > 1.2 * s      # this one has walked, whatever others that look like it do
            if o.rest > 12: o.live = False                                         # it may be of a lively kind, but it is no danger now
            sure = 0 if o.part or p.part else 1                                  # pieces of a crowd shift about as it grows and shrinks
            if d > .25 * s and o.seen > 1: best.moved += sure * min(1, d / s)
            elif d < .15 * s: best.still += sure * (.1 if o.seen < 5 else .05)
        self.things = now

    # ---- ourselves ----------------------------------------------------------------------------------------------------------
    def find_me(self):
        s, (push, fired) = self.body(), self.sent[-2]; v = (self.speed or 6 * s) * self.eye.dt
        for o in self.things if any(push) and not fired else ():                       # who does what our keys say?
            if not o.seen or o.part: continue
            along = (o.vx * push[0] + o.vy * push[1]) * self.eye.dt / s; off = (abs(o.vx * push[1]) + abs(o.vy * push[0])) * self.eye.dt / s
            if along > .4 and off < .5: o.ours += 1; o.dirs = o.dirs | {push}
            else: o.ours -= .8 if along < -.25 or off > .25 else .15                      # a wall can stop us, but nothing moves us the wrong way
        unsure = self.me_look is None or self.trust < 2; like = lambda o: max((self.alike(o.look, m) for m in self.known), default=0)      # what we looked like when we were sure
        best = max((o for o in self.things if not o.part), key=lambda o: o.ours + len(o.dirs) + 3 * like(o), default=None) if unsure else None
        if self.me_look is not None and self.trust < 2 and best and best.ours > 3.2 and len(best.dirs) > 2 and not (self.pos and abs(best.x - self.pos[0]) + abs(best.y - self.pos[1]) < s): self.me_look = None      # somebody else answers to our keys, and we do not
        if self.me_look is None and self.n - self.since > 8:                    # not found by following things: ask which part of the picture goes where we push
            spot = self.finder.look(self.eye, push if not fired else (0, 0), self.slid, self.n); self.tracker = None; self.hint = (self.n, spot) if spot else self.hint
            if self.hint and self.n - self.hint[0] < 9:                            # that is only a rough place: wait until something stands out clearly there
                near = [o for o in self.things if not o.part and .3 * s < max(o.w, o.h) < 1.2 * self.eye.gray.shape[0] / 11 and max(o.w, o.h) < 3 * min(o.w, o.h) and np.hypot(o.x - self.hint[1][0], o.y - self.hint[1][1]) < .7 * self.eye.gray.shape[0] / 11 + (self.n - self.hint[0]) * 4]
                if near: o = min(near, key=lambda o: abs(o.x - self.hint[1][0]) + abs(o.y - self.hint[1][1])); self.hint = None; self.track(o); return
        if self.me_look is None:
            sure = sorted(((like(o), i) for i, o in enumerate(self.things) if not o.part and max(o.w, o.h) < 1.5 * s), reverse=True) if self.known else []
            if sure and sure[0][0] > .5 and (len(sure) == 1 or sure[0][0] - sure[1][0] > .08): best = self.things[sure[0][1]]                                       # there we are, plain to see; the steps that follow will prove it
            elif best is None or best.ours < (1 if like(best) > .5 else 2.2) or len(best.dirs) < (1 if like(best) > .5 else 3): return
            o = best; self.me_look = [o.look.copy()]; self.trail = list(o.trail); self.pos = (o.x, o.y); self.size = max(8.0, .5 * (o.w + o.h)); self.kinds = [k for k in self.kinds if k is not o.kind]; self.refloor = True; self.trust = 0; self.proven = False; return
        if self.tracker:
            got = self.tracker.update(self.eye, (0, 0) if fired else (push[0] * v, push[1] * v), self.slid); self.lost_for = self.tracker.lost
            if got: self.pos = got
            elif self.lost_for > 12: self.pos = None; self.tracker = None; self.me_look = None
            if self.pos: x, y = self.pos; self.things = [o for o in self.things if o.part and self.lost_for == 0 and max(abs(o.x - x), abs(o.y - y)) > .8 * s or not (abs(o.x - x) < .5 * s and abs(o.y - y) < .7 * s)]
            return
        guess = None
        if self.pos:
            wx, wy = self.wpos; guess = (wx + self.ox + (0 if fired else push[0] * v), wy + self.oy + (0 if fired else push[1] * v)); stay = (wx + self.ox, wy + self.oy)
            if self.walled(stay, guess): guess = stay                              # a wall stopped us
            if self.lost_for and any(self.slid): guess = stay = tuple((self.rect[i] + self.rect[i + 2]) / 2 if self.slid[i] else guess[i] for i in (0, 1))      # a view that follows us keeps us in its middle
        best = None
        for o in self.things:
            if guess and min(abs(o.x - guess[0]) + abs(o.y - guess[1]), abs(o.x - stay[0]) + abs(o.y - stay[1])) > (1.6 + self.lost_for) * s: continue
            fit = max(self.alike(o.look, m) for m in self.me_look)
            if fit < .3: continue
            d = min(abs(o.x - guess[0]) + abs(o.y - guess[1]), abs(o.x - stay[0]) + abs(o.y - stay[1])) / s if guess else (abs(o.x - (self.rect[0] + self.rect[2]) / 2) + abs(o.y - (self.rect[1] + self.rect[3]) / 2)) / s * .02
            if guess and self.lost_for < 9 and self.walled(stay, (o.x, o.y)): continue      # we do not go through walls
            if guess and not o.part and o.seen > self.lost_for + 3: continue       # what we have been following apart from ourselves is somebody else
            q = fit - (.25 if self.lost_for < 2 else .1) * d - (.35 if guess and o.seen > self.lost_for + 1 else 0)
            if (guess is None and fit > .45 or guess and d < 1.6 + self.lost_for) and (best is None or q > best[0]): best = (q, o, fit)
        if best: o = best[1]; self.pos = (o.x, o.y); self.look_again(o, best[2]); self.things.remove(o); self.lost_for = 0
        else:
            self.lost_for += 1
            if self.pos: self.pos = guess if self.lost_for < 3 else stay
            if self.lost_for > (12 if not self.pos or sum(o.live and abs(o.x - self.pos[0]) + abs(o.y - self.pos[1]) < 3 * s for o in self.things) < 3 else 25): self.pos = None      # in a crowd we are hard to see

    def track(self, o):
        """From here on we know ourselves by our picture."""
        self.me_look = [o.look.copy()]; self.trail = list(o.trail); self.pos = (o.x, o.y); self.size = max(8.0, .5 * (o.w + o.h)); self.tracker = Tracker(self.eye, o.x, o.y, o.w, o.h); self.kinds = [k for k in self.kinds if k is not o.kind]; self.refloor = True; self.trust = 0; self.proven = False; self.lost_for = 0
    def walled(self, a, b):
        """Is there a wall between two places on the picture?"""
        h = SIDE // 2; n = int(2 * max(abs(a[0] - b[0]), abs(a[1] - b[1])) / self.cell()) + 1; hit = 0
        for k in range(1, n):
            i, j = self.at(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n); hit += 0 <= i + h < SIDE and 0 <= j + h < SIDE and self.grid[j + h, i + h] == 2
        return hit > 2
    def look_again(self, o, fit):
        """We look different from each side, so keep a few pictures of ourselves."""
        if o.part or fit < .4 or max(o.w, o.h) > 1.5 * self.body(): return       # somebody leans on us
        if fit < .6 and self.lost_for == 0 and len(self.me_look) < 8: self.me_look.append(o.look.copy())
        else: m = max(self.me_look, key=lambda m: self.alike(o.look, m)); m *= .95; m += .05 * o.look

    def own_shots(self):
        """What shows up only in the line of our fire is our own doing."""
        s = self.body(); push, fired = self.sent[-2]; x, y = self.pos; self.lanes = [q for q in self.lanes if q[0] > self.n - 5]
        if fired and any(push): self.lanes.append((self.n, x - self.ox, y - self.oy, push))
        for o in self.things:
            if o.part: continue
            for _, X, Y, d in self.lanes:
                n = np.hypot(*d); dx, dy = o.wx - X, o.wy - Y
                if (dx * d[0] + dy * d[1]) / n > -.5 * s and abs(dx * d[1] - dy * d[0]) / n < .8 * s: o.kind.lane += 1; break
            else: o.kind.free += 1

    # ---- doors --------------------------------------------------------------------------------------------------------------
    def tint(self, x, y, w, h):
        """Which colours a piece of the picture has."""
        H, W = self.eye.gray.shape; p = self.eye.img[max(0, int(y)):max(0, min(H, int(np.ceil(y + h)))), max(0, int(x)):max(0, min(W, int(np.ceil(x + w))))].reshape(-1, 3) >> 5
        return np.bincount(p @ np.array([64, 8, 1]), minlength=512).astype(np.float32) / max(1, len(p))
    def add_gate(self, o):
        """Something that lies still and stops us. It stays closed on our map until it is gone from the picture."""
        s = self.body(); x, y = o.x - o.w / 2, o.y - o.h / 2
        if not any(abs(g["x"] - x + self.ox) + abs(g["y"] - y + self.oy) < .6 * s for g in self.gates): self.gates.append({"x": x - self.ox, "y": y - self.oy, "w": o.w, "h": o.h, "look": self.tint(x, y, o.w, o.h), "gone": 0, "tried": -1, "push": 0}); self.gates = self.gates[-60:]
    def bar(self, blocked):
        r = self.rect; s = self.body(); wall = blocked.copy()
        for x, y, w, h in self.bars:
            x, y = x - self.ox, y - self.oy; g = next((g for g in self.gates if x < g["x"] + g["w"] + .5 * s and g["x"] < x + w + .5 * s and y < g["y"] + g["h"] + .5 * s and g["y"] < y + h + .5 * s and (w > h) == (g["w"] > g["h"])), None)
            if g is None: self.gates = self.gates[-60:] + [{"x": x, "y": y, "w": w, "h": h, "look": self.tint(x + self.ox, y + self.oy, w, h), "gone": 0, "tried": -1, "push": 0}]; continue
            g["gone"] = 0; X, Y = max(g["x"] + g["w"], x + w), max(g["y"] + g["h"], y + h); g["x"], g["y"] = min(g["x"], x), min(g["y"], y); g["w"], g["h"] = X - g["x"], Y - g["y"]
        for o in self.things:
            if o.kind.bars and o.rest > 3 and r[0] + 2 < o.x - o.w / 2 and r[1] + 2 < o.y - o.h / 2 and o.x + o.w / 2 < r[2] - 2 and o.y + o.h / 2 < r[3] - 2: self.add_gate(o)
        for g in list(self.gates):
            x, y = g["x"] + self.ox, g["y"] + self.oy
            z = wall[max(0, int(y)):max(0, int(y + g["h"])), max(0, int(x)):max(0, int(x + g["w"]))]
            if z.size and z.mean() > .2: self.gates.remove(g); continue            # two doors and the wall between them: look again
            X, Y, X1, Y1 = max(x, r[0]), max(y, r[1]), min(x + g["w"], r[2]), min(y + g["h"], r[3])
            if X1 > X and Y1 > Y and (X1 - X) * (Y1 - Y) > .5 * g["w"] * g["h"]:
                g["gone"] = 0 if self.alike(self.tint(X, Y, X1 - X, Y1 - Y), g["look"]) > .55 else g["gone"] + 1
                if g["gone"] > 4: self.gates.remove(g); continue
            blocked[max(0, int(y)):max(0, int(y + g["h"]) + 1), max(0, int(x)):max(0, int(x + g["w"]) + 1)] = 1
    def bump(self, push):
        """We pushed and got nowhere. What is in the way?"""
        s = self.body(); best = None
        for o in self.things:
            if o.live or o.rest < 2: continue
            gx, gy = abs(o.x - self.pos[0]) - (o.w + s) / 2, abs(o.y - self.pos[1]) - (o.h + s) / 2; ahead = (o.x - self.pos[0]) * push[0] + (o.y - self.pos[1]) * push[1]
            if ahead > 0 and gx < .3 * s and gy < .3 * s and (best is None or max(gx, gy) < best[0]): best = (max(gx, gy), o)
        if best: best[1].kind.solid += 1; self.add_gate(best[1])
        return best is not None

    # ---- the map ------------------------------------------------------------------------------------------------------------
    def draw(self, blocked):
        """Copy what the window shows into the map: 1 open, 2 closed, 0 never seen."""
        c = self.cell(); x0, y0, x1, y1 = self.rect; i0, j0 = -((self.ox - x0) // c), -((self.oy - y0) // c); X, Y = i0 * c + self.ox, j0 * c + self.oy; nx, ny = (x1 - X) // c, (y1 - Y) // c; h = SIDE // 2
        if nx < 3 or ny < 3 or i0 + h < 1 or j0 + h < 1 or i0 + h + nx >= SIDE or j0 + h + ny >= SIDE: return
        shut = blocked[Y:Y + ny * c, X:X + nx * c].reshape(ny, c, nx, c).mean((1, 3)) > .5
        if self.unseen is not None:                                              # keep what we knew of the places that are dark now
            hid = self.unseen[Y:Y + ny * c, X:X + nx * c].reshape(ny, c, nx, c).mean((1, 3)) > .5; z = self.grid[j0 + h:j0 + h + ny, i0 + h:i0 + h + nx]; z[~hid] = (1 + shut)[~hid]
        else:
            if self.realign(shut, i0 + h, j0 + h): return self.draw(blocked)
            self.grid[j0 + h:j0 + h + ny, i0 + h:i0 + h + nx] = 1 + shut
        b = self.box; self.box = (i0, j0, i0 + nx, j0 + ny) if b is None else (min(b[0], i0), min(b[1], j0), max(b[2], i0 + nx), max(b[3], j0 + ny))
    def realign(self, shut, I, J):
        """If the walls we see do not fit the map, but fit when shifted a little, we have lost count of our steps: correct it."""
        ny, nx = shut.shape; w = 5; now = 1 + shut.astype(np.uint8)
        if self.n - self.fixed < 3 or I < w or J < w or I + nx + w >= SIDE or J + ny + w >= SIDE: return False
        def off(i, j): g = self.grid[J + j:J + j + ny, I + i:I + i + nx]; k = g > 0; n = np.count_nonzero(k); return np.count_nonzero((g != now) & k) / n if n > .4 * nx * ny else 1.0
        here = off(0, 0)
        if here < .05 or here == 1.0: return False
        best, i, j = min((off(i, j) + .001 * (abs(i) + abs(j)), i, j) for i in range(-w, w + 1) for j in range(-w, w + 1))
        if best > .45 * here: return False
        self.fixed = self.n; self.ox -= i * self.cell(); self.oy -= j * self.cell()
        if self.pos: self.wpos = (self.pos[0] - self.ox, self.pos[1] - self.oy)
        return True
    def at(self, x, y): c = self.cell(); return int((x - self.ox) // c), int((y - self.oy) // c)
    def clear(self, x, y, d, n):
        """Is the straight way open for n bodies?"""
        s, h = self.body(), SIDE // 2
        for i in range(1, int(n * 5) + 1):                                         # small steps: a door is thin
            a, b = self.at(x + d[0] * i * s / 5, y + d[1] * i * s / 5)
            if not (0 <= a + h < SIDE and 0 <= b + h < SIDE) or self.grid[b + h, a + h] != 1: return False
        return True

    def route(self):
        """The way to the best place we can get to; if there is none, try again with less distance from the walls."""
        return self.search() or self.search(True)
    def search(self, tight=False):
        """Spread out from where we stand, one ring at a time, until every place worth going to nearby has been reached."""
        if self.box is None: return None
        b, h, c, s = self.box, SIDE // 2, self.cell(), self.body(); i0, j0 = b[0] - 1, b[1] - 1; G = self.grid[j0 + h:b[3] + 1 + h, i0 + h:b[2] + 1 + h]; shut = (G == 2).astype(np.uint8)
        self.shut = [z for z in self.shut if z[1] > self.n - 60]
        for (x, y), _ in self.shut: shut[max(0, y - j0):y - j0 + 1, max(0, x - i0):x - i0 + 1] = 1
        free = (((shut if tight else cv2.dilate(shut, BOX)) == 0) & (G == 1)).astype(np.uint8); roomy = free & (cv2.dilate(shut, np.ones((5, 5), np.uint8)) == 0); H, W = G.shape; self.free, self.free_at = free, (i0, j0)
        x, y = self.next_pos(); a, q = self.at(x, y); a -= i0; q -= j0; here = None; _, part, size, _ = cv2.connectedComponentsWithStats(free); free[size[part, 4] < 40] = 0      # scraps cut off from the rest lead nowhere
        for r in range(0, 5):
            z = [(abs(i - a) + abs(j - q), i, j) for i in range(max(0, a - r), min(W, a + r + 1)) for j in range(max(0, q - r), min(H, q + r + 1)) if free[j, i]]
            if z: _, *here = min(z); break
        if here is None: return None
        near = int(1.25 * s / c); worth = np.full((H, W), 9999, np.int32); edge = cv2.dilate((G == 0).astype(np.uint8), BOX) & free; worth[edge > 0] = int(self.p["dungeon_edge"] * 3)
        far = (self.been[j0 + h:j0 + h + H, i0 + h:i0 + h + W] == 0) & (free > 0); worth[far] = np.minimum(worth[far], int(self.p["dungeon_far"] * 3))      # seen from afar only: worth a look when nothing better is left
        for (wx, wy), o in self.loot.items():
            if o["n"] < 2 or self.tried.get((wx, wy), 0) > self.n: continue
            i, j = int(wx * s / 2 // c) - i0, int(wy * s / 2 // c) - j0; bonus = -300 if self.exit_look is not None and self.alike(o["look"], self.exit_look) > .55 else -280 if self.exit_look is not None and o["kind"].taken > 1 and o["n"] > 3 else 0 if o["n"] > (9 if o["kind"].moved > .5 else 3) else 25            # not sure yet that it is there to stay
            if not (0 <= i < W and 0 <= j < H): continue
            ys, xs = np.ogrid[max(0, j - near):j + near + 1, max(0, i - near):i + near + 1]; z = worth[max(0, j - near):j + near + 1, max(0, i - near):i + near + 1]
            self.offer(z, shut[max(0, j - near):j + near + 1, max(0, i - near):i + near + 1], i - max(0, i - near), j - max(0, j - near), bonus)      # beside it is nearly as good: things can sit in a nook
        for g in self.gates:                                                      # a door is worth another try once we have picked something up; when nothing else is left, try it anyway
            i, j = int((g["x"] + g["w"] / 2) // c) - i0, int((g["y"] + g["h"] / 2) // c) - j0; far_ = near + int(max(g["w"], g["h"]) / 2 / c)
            if 0 <= i < W and 0 <= j < H: z = worth[max(0, j - far_):j + far_ + 1, max(0, i - far_):i + far_ + 1]; z[:] = np.minimum(z, 30 if g["tried"] < self.taken else 900 + 300 * g["push"])
        if self.goal:
            i, j = self.goal[0] - i0, self.goal[1] - j0
            if 0 <= i < W and 0 <= j < H: z = worth[max(0, j - 2):j + 3, max(0, i - 2):i + 3]; z[z < 9999] -= 5
        edge = edge | far; dist = np.full((H, W), -1, np.int32); front = np.zeros((H, W), np.uint8); front[here[1], here[0]] = 1; done = front.copy(); dist[here[1], here[0]] = 0; best = None; quiet = 0; cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for n in range(1, 900):
            grow = done | cv2.dilate(done, cross if n % 2 else BOX) & (roomy if n % 3 else free); new = grow > done
            if not new.any():
                quiet += 1
                if quiet > 3: break
                continue
            quiet = 0
            dist[new] = n; m = worth[new].min() + n; done = grow
            if best is None or m < best[0]:
                ys, xs = np.nonzero(new & (worth + n == m))
                if len(xs) and m < 9000: best = (int(m), int(xs[0]), int(ys[0]))
            if best and n - 300 > best[0] or best and self.exit_look is None and n > best[0]: break
        if best is None: return None
        i, j = best[1:]; X, Y = (i + i0 + .5) * c, (j + j0 + .5) * c; self.what = "the unknown"; self.prize = self.gate = None
        if not edge[j, i]:
            near_loot = [(abs(q[0] * s / 2 - X) + abs(q[1] * s / 2 - Y), q) for q in self.loot if self.tried.get(q, 0) <= self.n]; near_loot = [z for z in near_loot if z[0] < 3 * s and not self.walled((X + self.ox, Y + self.oy), (z[1][0] * s / 2 + self.ox, z[1][1] * s / 2 + self.oy))] or near_loot; near_gate = [(max(0, g["x"] - X, X - g["x"] - g["w"]) + max(0, g["y"] - Y, Y - g["y"] - g["h"]), k) for k, g in enumerate(self.gates)]
            loot, gate = min(near_loot, default=(9e9, None)), min(near_gate, default=(9e9, None))
            if loot[0] < 2.6 * s and (gate[0] > 2.6 * s or best[0] - dist[j, i] < 30): self.prize, self.what = loot[1], "a thing"
            elif gate[0] < 9e9: self.gate, self.what = self.gates[gate[1]], "a door"
        path = [(i + i0, j + j0)]
        while dist[j, i] > 0:
            z = [(dist[j + v, i + u] , abs(u) + abs(v), i + u, j + v) for u in (-1, 0, 1) for v in (-1, 0, 1) if (u or v) and 0 <= i + u < W and 0 <= j + v < H and 0 <= dist[j + v, i + u] < dist[j, i] and (not (u and v) or free[j, i + u] and free[j + v, i])]
            if not z: break
            _, _, i, j = min(z); path.append((i + i0, j + j0))
        return path[::-1]
    @staticmethod
    def offer(z, shut, i, j, bonus):
        """Mark the cells around a thing as good places to stand, but not those behind a wall."""
        H, W = shut.shape; ys, xs = np.ogrid[:H, :W]
        m = np.zeros((H, W), np.uint8); m[j, i] = 1; ok = (shut == 0).astype(np.uint8)
        if not ok[j, i]: ok[max(0, j - 1):j + 2, max(0, i - 1):i + 2] = 1
        for _ in range(max(H, W)): m = cv2.dilate(m, BOX) & ok
        d = bonus + np.maximum(np.abs(ys - j), np.abs(xs - i)); z[:] = np.where(m > 0, np.minimum(z, d), z)
    def next_pos(self):
        """Where we will be when this reply takes effect."""
        push, fired = self.sent[-1]; v = 0 if fired else (self.speed or 6 * self.body()) * .2; return self.pos[0] + push[0] * v, self.pos[1] + push[1] * v

    def remember(self):
        """Things that lie still are worth a visit; a visit that changes nothing is not worth repeating."""
        s = self.body(); r = self.rect; seen = set()
        for o in self.things:
            if o.kind.alive and o.rest < (30 if o.part else 6) or o.kind.shot or max(o.w, o.h) > 1.7 * s or max(o.w, o.h) < .4 * s: continue
            if o.x - o.w / 2 < r[0] + 2 or o.y - o.h / 2 < r[1] + 2 or o.x + o.w / 2 > r[2] - 2 or o.y + o.h / 2 > r[3] - 2: continue      # cut off by the edge of the view
            q = (round(o.wx / s * 2), round(o.wy / s * 2)); hit = next((z for z in ((q[0] + i, q[1] + j) for i in (0, -1, 1) for j in (0, -1, 1)) if z in self.loot), None)
            if hit is None: hit = q; self.loot[q] = {"n": 0, "gone": 0, "look": o.look, "kind": o.kind, "near": 0}
            z = self.loot[hit]; z["n"] += 1; z["gone"] = 0; seen.add(hit)
        for q, z in list(self.loot.items()):
            x, y = q[0] * s / 2 + self.ox, q[1] * s / 2 + self.oy
            if q not in seen and r[0] + 2 < x < r[2] - 2 and r[1] + 2 < y < r[3] - 2: z["gone"] += 1
            if any(g["x"] - .3 * s < x - self.ox < g["x"] + g["w"] + .3 * s and g["y"] - .3 * s < y - self.oy < g["y"] + g["h"] + .3 * s for g in self.gates): del self.loot[q]; continue      # that was a piece of a door
            if self.pos and abs(x - self.pos[0]) < 1.15 * s and abs(y - self.pos[1]) < 1.15 * s: z["near"] += 1; self.last_touch = (z["look"], self.n) if z["n"] > 5 else self.last_touch
            if z["near"] > 6: self.give_up(q)
            if z["gone"] > 4:
                if z["near"] and z["n"] > 5: self.taken += 1; z["kind"].taken += 1              # ours now: perhaps it opens something
                del self.loot[q]

    def give_up(self, q):
        """It did not come with us. Leave it for a while, longer each time."""
        self.fails[q] = self.fails.get(q, 0) + 1; self.tried[q] = self.n + 60 * 2 ** min(6, self.fails[q]); self.loot[q]["near"] = 0

    # ---- acting -------------------------------------------------------------------------------------------------------------
    def shoot(self):
        """The direction with most in it that moves by itself, lines up with us, and has nothing in the way."""
        x, y = self.next_pos(); best = self.lined_up(x, y); s = self.body()
        if best:                                                               # firing on and on from one spot while the crowd does not get smaller: something is in the way
            q = (round((x - self.ox) / s), round((y - self.oy) / s), best[1]); many = sum(o.live for o in self.things); v = self.volley.get(q)
            if v is None or self.n - v[2] > 25: v = self.volley[q] = [0, many, self.n]
            v[0] += 1; v[2] = self.n
            if v[0] > 14:
                if many > v[1] - 3: 
                    self.no_fire[q] = self.n + 60; self.hush = self.n + 12; self.trust, self.proven = min(self.trust, 1), False; d = best[1]; n = np.hypot(*d)
                    for o in self.things:
                        a = ((o.x - x) * d[0] + (o.y - y) * d[1]) / n / s
                        if not o.live and o.rest > 5 and 0 < a < 4 and abs((o.x - x) * d[1] - (o.y - y) * d[0]) / n / s < .6: o.kind.solid += 1; break
                del self.volley[q]
        for q in best[2] if best else ():                                      # shots that change nothing are not worth repeating
            c, last = self.dull.get(q, (0, self.n)); self.dull[q] = (c + 1 if self.n - last < 40 else 1, self.n)
        return best
    def lined_up(self, x, y):
        """Standing here, which way would we fire, and how good is it?"""
        if self.n < self.hush: return None
        s = self.body(); best = None; reach = self.p["dungeon_reach"]; at = (round((x - self.ox) / s), round((y - self.oy) / s))
        for d in WAYS:
            n = np.hypot(*d); w = 0; aim = []
            if any(self.no_fire.get((at[0] + i, at[1] + j, d), 0) > self.n for i in (-1, 0, 1) for j in (-1, 0, 1)): continue
            for o in self.things:
                if not o.live or o.kind.shot: continue
                dx, dy = o.x + o.vx * .3 - x, o.y + o.vy * .3 - y; along = (dx * d[0] + dy * d[1]) / n / s; off = abs(dx * d[1] - dy * d[0]) / n / s
                if not .2 < along < reach or off > .55: continue
                q = (round(o.wx / s), round(o.wy / s)); c = self.dull.get(q, (0, -99))
                if along > 2.5 and (o.rest > 9 and not o.part or c[0] > 8 and self.n - c[1] < 40): continue
                if self.clear(x, y, d, min(along / n, along / n - .5)): w += (1 - off) / (1 + along); aim.append(q)
            if w and (best is None or w > best[0]): best = (w, d, aim)
        return best
    def brace(self, flee=False):
        """Something is close but not in line. Step to where it will be, or away from it, instead of walking into it."""
        s = self.body(); x, y = self.next_pos(); near = [o for o in self.things if o.live and not o.kind.shot and np.hypot(o.x - x, o.y - y) < self.p["dungeon_near"] * s and not self.walled((x, y), (o.x, o.y))]
        if not near or self.n < self.hush or any(v > self.n and abs(q[0] - (x - self.ox) / s) < 2 and abs(q[1] - (y - self.oy) / s) < 2 for q, v in self.no_fire.items()): return None
        v = (self.speed or 6 * s) * .2; best = None
        for w in [(0, 0), *WAYS]:
            X, Y = x + w[0] * v, y + w[1] * v
            if any(w) and not self.clear(x, y, w, v / s + .4): continue
            shot = None if flee else self.lined_up(X, Y); q = (2 * shot[0] if shot else 0) - sum(.6 / max(.3, np.hypot(o.x + o.vx * .4 - X, o.y + o.vy * .4 - Y) / s) ** 2 for o in near)
            if best is None or q > best[0]: best = (q, w)
        return best and best[1]

    def go(self, ways, fire=False, ms=200):
        p = self.prog(); d = self.b.dirs
        if self.use and not fire and len(ways) == 1: ways = ways * 2                 # a key for picking up and opening: press it as we go along
        if fire and self.taps:
            way = [d.get(k) for k in WAYS.get(ways[0], ())]; [p.hold(way + ([self.b.fire] if on else []), 50) for on in (1, 0, 1, 0)]; self.sent = self.sent[-4:] + [(ways[0], fire)]; return p
        for i, w in enumerate(ways): p.hold([d.get(k) for k in WAYS.get(w, ())] + ([self.b.fire or self.b.act] if fire else [self.use] if self.use and i == 0 else []), ms // len(ways))
        self.sent = self.sent[-4:] + [(ways[0], fire)]; return p

    def batter(self, q, to):
        """It stops us and does not come with us. Some doors give way when shot at: try each one once, and give up on the idea if that never helps."""
        if not self.b.fire or self.stuck < 2 and self.battered.get(q, 0) in (0, 6) or self.battered.get(q, 0) >= 6 or self.useless > 3: return None
        n = self.battered[q] = self.battered.get(q, 0) + 1; known = np.count_nonzero(self.grid == 1); self.useless += n == 1
        if n == 1: self.open_before = known
        if n == 6 and known > self.open_before + 40: self.useless = -4
        self.path = []; self.why = "shooting at what is in the way"; w = (int(np.sign(to[0])), 0) if abs(to[0]) > abs(to[1]) else (0, int(np.sign(to[1]))); return self.go([w], True)
    def let_go(self, why):
        """Press and release every key once. A game that was loading when we let go of a key still thinks we hold it."""
        p = self.prog(); keys = [k for k in (*self.b.dirs.values(), self.b.fire) if k]
        for k in keys: p.hold(k, 50)
        p.hold((), 50); p.commit = True; self.why = why; self.walked = []; self.sent = self.sent[-4:] + [((0, 0), True)] * 2; return p

    def step(self):
        e, s = self.eye, self.body(); self.n += 1
        gap = self.last_t is not None and e.t - self.last_t > .65; self.last_t = e.t      # somebody else was at the keys: perhaps this is a new game
        move = None if gap else self.scroll()
        if move is None: move = self.same_place()
        if gap and move is None: self.rect = None
        if move is None:
            if self.last_touch and self.n - self.last_touch[1] < 25: self.exit_look = self.last_touch[0]
            self.fresh()
        else: self.ox += move[0]; self.oy += move[1]
        self.slid = move or (0, 0)
        self.calm = self.calm + 1 if e.change < .0008 else 0
        if self.calm >= 3 and self.calm % 3 == 0: self.why = "nothing moves: press on"; p = self.prog().tap(self.b.fire or self.b.act, 100, 100); self.sent = self.sent[-4:] + [((0, 0), True)]; return p
        if self.n - self.since in (1, 4, 7) or self.me_look is None and self.n % (4 if self.n - self.since < 9 else 13) == 0: self.why = "maybe a message to dismiss"; self.sent = self.sent[-4:] + [((0, 0), True)]; self.look(); return self.prog().tap(self.b.fire or self.b.act, 100, 100)
        if self.n - self.since == 9 and self.me_look is not None: self.look(); return self.let_go("new place: let go of every key")
        got = self.look()
        if got is None:                                                        # a title, or a fade to black: learn the floor again, and offer to start
            self.why = "no floor in sight"; self.blind += 1; self.floor = self.rect = None
            if self.blind % 5 == 0 and self.b.start: self.sent = self.sent[-4:] + [((0, 0), True)]; return self.prog().tap(self.b.start[0], 100, 100)
            return self.go([list(WAYS)[self.n // 2 % 4]])
        self.blind = 0
        blocked, now, lab = got; self.shape = blocked.copy(); was = self.wpos if self.pos else None; self.sort(now); self.find_me(); self.wpos = (self.pos[0] - self.ox, self.pos[1] - self.oy) if self.pos else None
        if self.refloor: self.refloor = False; self.learn_floor(lab, self.pos); self.grid[:] = 0; self.box = None; self.loot = {}; self.gates = []; self.why = "that is me"; return self.go([(0, 0)])
        if self.pos: self.own_shots()
        if not self.fog and self.pos and self.proven and self.lost_for == 0: self.lamp(lab[..., 0], blocked)
        self.bar(blocked); self.draw(blocked)
        self.away = 0 if self.pos else self.away + 1
        if self.pos and self.lost_for == 0:
            if not self.trail or np.hypot(self.wpos[0] - self.trail[-1][0], self.wpos[1] - self.trail[-1][1]) > .5 * s: self.trail = (self.trail + [self.wpos])[-14:]
            if self.n % 10 == 0:                                                   # the ground behind us must look like floor; if not, we have it wrong
                q = self.trod(self.pos, blocked.shape); L, a, b = self.floor
                if q.sum() > 60 and (np.abs(lab[q][:, 1:].astype(int) - (a, b)).max(1) < 8).mean() < .3: self.refloor = True; self.walls[:] = 0; self.doors[:] = 0; self.shape = None
        if self.pos is None:
            if self.away % 12 == 0: self.floor = self.rect = None; self.grid[:] = 0; self.box = None; self.loot = {}; self.gates = []      # perhaps we took something else for the floor
            if self.away % 60 == 0: self.me_look = None                          # or we look different now
            if self.away % 10 == 5 and self.away > 12 and self.b.start: self.sent = self.sent[-4:] + [((0, 0), True)]; self.why = "lost: offer to start"; return self.prog().tap(self.b.start[0], 100, 100)
            self.why = "who am I?" if self.me_look is None else "lost"; probe = [(1, 0), (-1, 0), (0, 1), (0, -1)] if self.n - self.since < 9 or self.me_look is not None else [(1, 0), (0, 1), (-1, 0), (0, -1)]; return self.go([probe[self.n // 3 % 4]])
        i, j = self.at(*self.pos); q = int(6 * s / self.cell()); i += SIDE // 2; j += SIDE // 2; self.been[max(0, j - q):j + q + 1, max(0, i - q):i + q + 1] = 1; self.remember(); push, fired = self.sent[-2]
        if was and any(push) and not fired:                                    # did we get anywhere?
            d = np.hypot(self.wpos[0] - was[0], self.wpos[1] - was[1])
            if d > .3 * s and self.lost_for == 0: self.moved_at = e.t
            if d > .4 * s and not (push[0] and push[1]) and self.lost_for == 0: self.pace = (self.pace + [d / e.dt])[-15:]; self.speed = float(np.percentile(self.pace, 70))
            self.stuck = self.stuck + 1 if d < .12 * s else 0
            if self.lost_for == 0:                                             # is this really us? We never move across or against our keys for long
                along = ((self.wpos[0] - was[0]) * push[0] + (self.wpos[1] - was[1]) * push[1]) / np.hypot(*push); went = -(self.slid[0] * push[0] + self.slid[1] * push[1]) > .3 * s
                self.trust = min(10, self.trust + (1 if along > .3 * s else -1.5 if d > .3 * s or went else -.15 if self.proven else -.3))      # and when the view goes along with the keys while we stay behind, it is following somebody else
                if self.trust < (-5 if self.proven else -1.4): self.me_look = self.pos = None; self.trust = 0; self.why = "that was not me"; return self.go([(0, 0)])
        for o in self.things:                                                      # however long it has waited: nothing stands between us now
            if o.kind.alive and not o.live and not o.kind.taken and max(abs(o.x - self.pos[0]), abs(o.y - self.pos[1])) < 3.5 * s and not self.walled(self.pos, (o.x, o.y)): o.live = True
        near = sum(o.live and not o.kind.shot and abs(o.x - self.pos[0]) + abs(o.y - self.pos[1]) < 5 * s for o in self.things)
        if self.n - self.boom == 5: self.duds = self.duds + 1 if near > .6 * self.crowd else 0      # did it help?
        if self.special and near > 5 and self.n - self.boom > 20 * 2 ** min(self.duds, 4): self.boom, self.crowd = self.n, near; self.why = f"{near} around us: use the special key"; self.sent = self.sent[-4:] + [((0, 0), True)]; return self.prog().tap(self.special, 100, 100)
        if self.trust >= 3 and not self.proven: self.proven = True; self.known = self.known or [m.copy() for m in self.me_look]
        if not self.proven and self.lost_for == 0:                               # a few plain steps before we fire: does it follow?
            self.path = []; self.why = "is that really me?"; open_ = [w for w in WAYS if not (w[0] and w[1]) and self.clear(*self.next_pos(), w, 1.6)] or [w for w in WAYS if not (w[0] and w[1])]
            return self.go([open_[self.n // 2 % len(open_)]])
        if e.t - self.moved_at < 10: self.alive = e.t                          # an empty room is not a frozen screen
        if self.retreat[0] and self.stuck < 2: self.retreat = (self.retreat[0] - 1, self.retreat[1]); self.path = []; self.why = "stepping back from the door"; return self.go([self.retreat[1]])
        self.retreat = (0, (0, 0)); pressed = sum(o.live and not o.kind.shot and np.hypot(o.x - self.pos[0], o.y - self.pos[1]) < 1.7 * s for o in self.things) > 1
        if pressed and self.backed < self.p["dungeon_back"] and self.stuck < 2:       # they are upon us: fall back a few steps, then turn and fire
            step = self.brace(True)
            if step and any(step): self.backed += 1; self.path = []; self.why = "falling back"; return self.go([step])
        shot = self.shoot()
        if shot:                                                               # rooted to one spot and firing for long: whatever it is, it is not working
            self.rounds += 1
            if self.reload and self.rounds > 5: self.rounds = 0; self.why = "reloading"; self.sent = self.sent[-4:] + [((0, 0), True)]; return self.prog().tap(self.reload, 100, 100)
            self.backed = max(0, self.backed - .5); at = self.wpos
            if self.post is None or np.hypot(at[0] - self.post[0], at[1] - self.post[1]) > 2 * s: self.post = (*at, 0)
            self.post = (*self.post[:2], self.post[2] + 1)
            if self.post[2] > self.p["dungeon_patience"]: self.post = None; self.hush = self.n + 15; self.trust, self.proven = min(self.trust, 1), False; shot = None
        self.idle = 0 if shot else self.idle + 1
        if self.reload and self.rounds and self.idle == 6: self.rounds = 0; self.why = "reloading"; self.sent = self.sent[-4:] + [((0, 0), True)]; return self.prog().tap(self.reload, 100, 100)
        if shot: self.path = []; self.why = f"firing {'+'.join(WAYS[shot[1]])}"; return self.go([shot[1]], True)
        step = self.brace() if self.stuck < 3 and self.braced < 8 else None
        self.braced = self.braced + 1 if step else 0
        if step: self.path = []; self.why = "making room"; return self.go([step])
        path = self.route()
        if self.stuck >= 4:
            self.stuck = 0; self.why = "stuck: clear the way"; i, j = self.at(self.pos[0] + push[0] * s * .8, self.pos[1] + push[1] * s * .8)
            if self.n - self.jam < 15 and any(push) and not self.bump(push): self.shut = self.shut + [((i, j), self.n)]                # firing did not help: go another way
            self.jam = self.n; return self.go([push if any(push) else (1, 0)], True)
        near_by = int(1.25 * s / self.cell()) + 2
        if path and self.prize and len(path) < near_by:                                # the last stretch: straight at it, whatever the map says
            dx, dy = self.prize[0] * s / 2 + self.ox - self.next_pos()[0], self.prize[1] * s / 2 + self.oy - self.next_pos()[1]; self.path = path; self.goal = path[-1]; self.why = "reaching for a thing"
            self.loot[self.prize]["near"] += .5
            if self.loot[self.prize]["near"] > 6: self.give_up(self.prize)
            q = self.batter(self.prize, (dx, dy))
            if q: return q
            return self.go([(int(np.sign(dx)) if abs(dx) > .2 * s else 0, int(np.sign(dy)) if abs(dy) > .2 * s else 0)])
        if path and self.gate and len(path) < near_by:
            g = self.gate; x, y = self.next_pos(); X, Y = g["x"] + self.ox, g["y"] + self.oy; mx, my = min(.6 * s, g["w"] / 2), min(.6 * s, g["h"] / 2); dx, dy = np.clip(x, X + mx, X + g["w"] - mx) - x, np.clip(y, Y + my, Y + g["h"] - my) - y
            if g["w"] > g["h"]: dy = dy if abs(dx) < .5 * s else 0                 # line up with it first, away from its posts
            else: dx = dx if abs(dy) < .5 * s else 0
            self.path = path; self.goal = path[-1]; self.why = "trying a door"
            for q in self.gates:
                if abs(q["x"] - g["x"]) + abs(q["y"] - g["y"]) < 4 * s: q["at"] = q.get("at", 0) + 1
            if g["at"] % 8 == 0:
                for q in self.gates:
                    if abs(q["x"] - g["x"]) + abs(q["y"] - g["y"]) < 4 * s: q["tried"] = self.taken; q["push"] += 1
            q = self.batter((int(g["x"] // s), int(g["y"] // s)), (X + g["w"] / 2 - x, Y + g["h"] / 2 - y))
            if q: return q
            way = (int(np.sign(dx)) if abs(dx) > .2 * s else 0, int(np.sign(dy)) if abs(dy) > .2 * s else 0); gap = max(0, Y - y, y - Y - g["h"]) if g["w"] > g["h"] else max(0, X - x, x - X - g["w"])
            if any(way) and gap < 1.1 * s and sum((o.part or o.kind.alive) and max(abs(o.x - x), abs(o.y - y)) < 5 * s for o in self.things) > 3: self.retreat = (3, (-way[0], -way[1]))      # a crowd waits behind it: touch it, step back, and let them come
            return self.go([way])
        if not path or len(path) < 2:
            self.tried = self.tried if path else {}; self.why = "nowhere to go"; self.path = []; self.nowhere += 1
            if self.nowhere % 12 == 0: self.refloor = True; self.floor = None if self.nowhere % 24 == 0 else self.floor; self.walls[:] = 0; self.doors[:] = 0      # perhaps we took a wall for the floor
            return self.go([list(WAYS)[self.rng.randrange(8)]])
        self.nowhere = 0; self.path = path; self.goal = path[-1]; c = self.cell(); self.walked = [q for q in self.walked if q[0] > self.n - 14] + [(self.n, *self.wpos)]
        if len(self.walked) > 9 and max(np.ptp([q[1] for q in self.walked]), np.ptp([q[2] for q in self.walked])) < 1.2 * s:
            if self.n - self.jam < 40: self.shut = self.shut + [(path[min(len(path) - 1, 4)], self.n)]
            self.jam = self.n
            if sum(o.live and abs(o.x - self.pos[0]) + abs(o.y - self.pos[1]) < 3 * s for o in self.things) < 2: self.trust, self.proven = min(self.trust, 0), False      # nobody holds us up, so perhaps this is not us
            return self.let_go("walking on the spot: let go of every key")
        step = max(.5, (self.speed or 6 * s) * .05 / c); ways = []; k = 0.0
        x, y = self.next_pos()
        F, (i0, j0) = self.free, self.free_at; ok = lambda x, y: 0 <= (i := self.at(x, y)[0] - i0) < F.shape[1] and 0 <= (j := self.at(x, y)[1] - j0) < F.shape[0] and F[j, i] > 0; last = None
        for _ in range(4):
            q = path[min(len(path) - 1, int(k) + 2)] if ok(x, y) else path[0]; tx, ty = (q[0] + .5) * c + self.ox, (q[1] + .5) * c + self.oy; inside = ok(x, y)      # off the map's open ground: get back onto it first
            w = min(WAYS, key=lambda w: np.hypot(tx - x - w[0] * step * c, ty - y - w[1] * step * c) + (0 if not inside or ok(x + w[0] * step * c, y + w[1] * step * c) else 2 * c) - (.2 if w == last else 0)); last = w
            ways.append(w); x += w[0] * step * c; y += w[1] * step * c; k += step
        self.why = f"walking {len(path)} cells to {self.what}, {len(self.loot)} things, {sum(o.live for o in self.things)} alive"
        return self.go(ways)
