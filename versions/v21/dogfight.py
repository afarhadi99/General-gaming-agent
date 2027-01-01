"""Steer with keys, aim with the mouse, shoot what fights back. Nothing about a game is assumed: which thing is ours, how it flies, how
fast shots travel, what can be shot down and what is only scenery are all learned from the picture while playing."""
import cv2, numpy as np
from brief import WASD
from skills import Skill
STEP, SUB = .2, .05                                       # a decision, and the small steps used when looking ahead
WAYS = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)], float)

class Kind:
    """Things that look alike. Remembers what happened when they were shot, and how fast they go."""
    def __init__(s, hist, size, small): s.hist, s.size, s.small, s.n, s.hits, s.passes, s.speeds, s.mine, s.moved, s.hunts, s.fires = hist, size, small, 1, 0.0, 0.0, {}, 0.0, 0.0, 0.0, 0.0
    @property
    def foe(s): return (s.hits + 1.2) / (s.hits + s.passes + 2)            # how sure we are that shooting it does something
    def saw_speed(s, v):                                                   # a slowly fading tally of speeds: true matches agree, false ones do not
        s.speeds = {q: n * .97 for q, n in s.speeds.items() if n > .05}
        for q, w in ((v, 1.0), (v - 1, .5), (v + 1, .5)): s.speeds[q] = s.speeds.get(q, 0) + w
    def speed(s, unit): q = max(s.speeds, key=s.speeds.get, default=None); return None if q is None or s.speeds[q] < 1.4 else q * unit

class Thing:
    n = 0
    def __init__(s, b, t): Thing.n += 1; s.id, s.kind, s.pts, s.x, s.y, s.w, s.h, s.area, s.vx, s.vy, s.ax, s.ay, s.born, s.seen, s.age, s.sent = Thing.n, b.kind, [(t, b.x, b.y)], b.x, b.y, b.w, b.h, b.area, 0.0, 0.0, 0.0, 0.0, t, t, 0, []; s.x0, s.y0, s.range, s.edge, s.lane, s.trail, s.obeyed, s.glass, s.now = b.x, b.y, 0.0, b.edge, None, [(t, b.x, b.y)], [], [(t, b.sx, b.sy)], b
    def at(s, q):
        if s.lane is not None: w, L = s.lane; q = np.asarray(q, float); m = q <= L[-1, 0]; x, y = s.plain(q); X, Y = np.interp(q, L[:, 0], L[:, 1]), np.interp(q, L[:, 0], L[:, 2]); return np.where(m, w * X + (1 - w) * x, X + s.vx * (q - L[-1, 0]))[()], np.where(m, w * Y + (1 - w) * y, Y + s.vy * (q - L[-1, 0]))[()]      # [()]: one moment gives plain numbers
        return s.plain(q)
    def plain(s, q): q = np.minimum(q, 1.2); return s.x + s.vx * q + .5 * s.ax * q * q, s.y + s.vy * q + .5 * s.ay * q * q
    def saw(s, b, t):
        s.glass = s.glass[-9:] + [(t, b.sx, b.sy)]; s.trail = s.trail[-14:] + [(t, b.x, b.y)]; s.pts = [p for p in s.pts if p[0] > t - 1.05][-6:] + [(t, b.x, b.y)]; s.x, s.y, s.edge, s.now = b.x, b.y, b.edge, b; s.seen = t; s.age += 1; s.range = max(s.range, abs(b.x - s.x0) + abs(b.y - s.y0))
        if not b.edge: s.w, s.h, s.area = b.w, b.h, b.area
        P = np.array(s.pts); q = P[:, 0] - t; n = len(q)                    # a curve through the last second of its path
        if n >= 5: M = np.stack([np.ones(n), q, q * q / 2], 1); w = np.linspace(.6, 1, n)[:, None]; c = np.linalg.lstsq(M * w, P[:, 1:] * w, rcond=None)[0]; (s.vx, s.vy), (s.ax, s.ay) = c[1], c[2]
        elif n >= 2: s.vx, s.vy = (P[-1, 1:] - P[max(0, n - 3), 1:]) / max(.05, q[-1] - q[max(0, n - 3)]); s.ax = s.ay = 0.0

class Flight:
    """How our ship answers the keys. Several guesses run side by side and the one that predicts best is used."""
    def __init__(s, top): s.top, s.guess, s.err, s.seen = top, [(a, d, sq) for a in (2.0, 5.0, 12.0, 60.0) for d in (0.0, .5, 2.0, 8.0, 40.0) for sq in (False, True)], None, []; s.err = np.array([.001 * (abs(g[0] - 12) / 60 + abs(g[1] - 8) / 40) + .001 * g[2] for g in s.guess])
    def fly(s, v, push, n, g=None):
        """Velocities after each of n small steps, for one push or an array of pushes (one per small step on the first axis)."""
        a, d, sq = g or s.guess[int(s.err.argmin())]; out = []; v = np.array(v, float)
        for i in range(n):
            p = push[i] if isinstance(push, list) else push; on = np.abs(p).sum(-1, keepdims=True) > 0
            v = v * np.where(on, 1, max(0, 1 - d * SUB)) + a * s.top * SUB * p
            v = np.clip(v, -s.top, s.top) if sq else v * np.minimum(1, s.top / np.maximum(1e-6, np.linalg.norm(v, axis=-1, keepdims=True))); out.append(v)
        return out
    def learn(s, v0, push, moved, dt):
        """v0: our speed a decision ago. moved: how far we really went since, with that push held."""
        if dt > .3: return
        sp = float(np.linalg.norm(moved)) / dt; s.seen = (s.seen + [sp])[-60:]
        if len(s.seen) > 8: s.top += .15 * (max(20.0, float(np.percentile(s.seen, 85))) - s.top)
        A, D, Q = (np.array(c)[:, None] for c in zip(*s.guess)); p = np.array(push, float); on = bool(np.abs(p).sum()); v = np.repeat(np.array(v0, float)[None], len(s.guess), 0); far = 0      # all guesses at once
        for _ in range(4):
            v = v * (1 if on else np.maximum(0, 1 - D * SUB)) + A * s.top * SUB * p
            v = np.where(Q, np.clip(v, -s.top, s.top), v * np.minimum(1, s.top / np.maximum(1e-6, np.linalg.norm(v, axis=1, keepdims=True)))); far = far + v * SUB
        s.err = .97 * s.err + np.minimum(1, np.linalg.norm(far - moved, axis=1) / max(1, s.top * dt))

class Dogfight(Skill):
    name = "dogfight"
    def __init__(self, a):
        super().__init__(a); self.kinds, self.things, self.shots, self.push, self.before = [], [], [], (0, 0), (0, 0); self.aims = [None, None]; self.odd = 0; self.good, self.pressed = None, []; self.id = None; self.pos = None; self.vel = np.zeros(2); self.look = []; self.size = None
        self.new_world(); self.scrolls, self.depth, self.proof = 0, 1.0, []; self.slip, self.past_far = np.zeros(2), []; self.shape, self.shapes, self.births, self.in_game = None, [], [], False; self.falls = []; self.let_go, self.shot_at, self.back_at, self.obeyed_at, self.page_at, self.touching = -9.0, -9.0, -9.0, 0.0, 0.0, []; self.ghost, self.glass, self.rounds, self.last_hit, self.nudged, self.paused, self.nudges = None, None, 0, None, -99.0, False, 0; self.drift, self.drifts, self.was_at = np.zeros(2), [], []
        self.keys = dict(WASD) if self.b.has(r"\bwasd\b") and self.b.dirs else self.b.dirs      # arrow keys can scroll the page under the game, letters never do
        self.trust, self.seen_me, self.aim, self.lost, self.fly, self.shot_v, self.target, self.tried, self.clicks, self.last_click, self.box, self.foe_v = {}, -9.0, None, False, None, None, None, None, 0, -9.0, None, None
    # ---- a view that moves
    def new_world(self): self.ghost = None; self.cam, self.pan, self.seen_lo, self.seen_hi, self.ends = np.zeros(2), np.zeros(2), np.zeros(2), None, [None] * 4
    def on_screen(self, x, y, rim=0.0):
        x, y = x - self.cam[0], y - self.cam[1]; return rim * self.W < x < (1 - rim) * self.W and rim * self.W < y < self.H - rim * self.W
    def backdrop(self):
        """How far the background moved since the last picture. It may be a starfield far behind the action that moves only a tenth as much as the view."""
        e = self.eye; k = max(1.0, e.W / 800); g = cv2.cvtColor(e.full, cv2.COLOR_BGR2GRAY); H, W = g.shape; g = g[int(.1 * H):int(.9 * H), int(.18 * W):int(.82 * W)]
        g = cv2.resize(g, (round(g.shape[1] / k / 16) * 16, round(g.shape[0] / k / 16) * 16), interpolation=cv2.INTER_AREA) if k > 1 else g; g = cv2.blur(g.astype(np.float32), (1, 2)); q = g - cv2.blur(g, (21, 21))
        loud = cv2.dilate((np.abs(q) > 30).astype(np.uint8), np.ones((9, 9), np.uint8)); q = np.clip(q, -8, 8); q[loud > 0] = 0; last, self.ground = getattr(self, "ground", None), q      # what stands out is not background
        if last is None or last.shape != q.shape or q.std() < .3 or last.std() < .3: return np.zeros(2)
        if getattr(self, "window", None) is None or self.window.shape != q.shape: self.window = cv2.createHanningWindow(q.shape[::-1], cv2.CV_32F)
        return np.array(cv2.phaseCorrelate(last, q, self.window)[0]) * k
    def follow_view(self, big, blobs, t):
        """In a world bigger than the screen the view moves. The background shows that, but not by how much, as it can be far away: how many times
        further the things in front of it move is learned from how they all speed up and slow down together. As long as they do not, the view stands still."""
        slip = self.slip = self.backdrop(); last = self.was_at; known = self.scrolls >= 3; old = [o for o in self.things if o.age >= 2 and o.seen > t - 1.5 * self.dt and o.id != self.id]; shift = np.zeros(2)
        if known:
            shift = self.pan * self.dt; far = -slip / self.depth; turns = []
            for o in old:                                                  # things fly straight on, so where all of them bend at once it was the view that turned
                (_, x0, y0), (_, x1, y1) = o.glass[-2:]; near = [b for b in big if b.kind is o.kind and abs(b.sx - 2 * x1 + x0) + abs(b.sy - 2 * y1 + y0) < .05 * self.W and abs(np.log(b.area / o.area)) < .5]
                if len(near) == 1 and abs(x1 - x0) + abs(y1 - y0) + abs(near[0].sx - x1) + abs(near[0].sy - y1) > .004 * self.W: turns.append((2 * x1 - x0 - near[0].sx, 2 * y1 - y0 - near[0].sy))
            if len(turns) >= 2: shift = shift + np.median(turns, 0)
            self.past_far = (self.past_far + [(far, shift)])[-3:]; d = np.mean([f - q for f, q in self.past_far], 0) if len(turns) >= 2 else far - shift; r = np.hypot(*d) / (.04 * self.W)
            shift = shift + (.5 if len(turns) >= 2 else .7) * d / (1 + r * r); self.past_far[-1] = (far, shift)      # explosions shake the background: large differences count for less
        self.drift = self.drift + slip; self.drifts = [q for q in self.drifts if q[0] > t - 3] + [(t, *self.drift)]
        for o in old:                                                      # each thing says: do my swerves on the screen follow the background's?
            if o.age % 4 or len(o.glass) < 9: continue
            G = np.array(o.glass[-10:]); D = np.array(self.drifts); D = D[np.searchsorted(D[:, 0], G[:, 0]).clip(0, len(D) - 1)]; line = np.stack([np.ones(len(G)), G[:, 0] - t], 1); still = np.ptp(G[:, 1:], 0).max() < .04 * self.W
            x, c = (q - line @ np.linalg.lstsq(line, q, rcond=None)[0] for q in (G[:, 1:], D[:, 1:])); cc = float((c * c).sum())
            if still or cc < len(G) * (.0015 * self.W) ** 2: continue      # labels keep their place on the glass and say nothing
            xc, xx = float((x * c).sum()), float((x * x).sum()) + 1e-6; self.proof = self.proof[-150:] + [(xc / cc, xc * abs(xc) / (xx * cc))]
        if len(self.proof) >= 5:
            m = np.median(np.array(self.proof), 0)
            if m[1] > .5 and m[0] > .7: self.scrolls = 3; self.depth = float(np.clip(m[1] ** .5 / m[0], .04, 1.2))
            elif known and len(self.proof) > 100 and m[1] < .04: self.scrolls, self.proof = 0, []      # hard to take back: explosions shake the background too
        self.cam = self.cam + shift; self.pan = shift / self.dt
        if np.hypot(*shift) > .004 * self.W and self.scrolls >= 3:            # what keeps its place on the glass while the view moves is a label or a bar, not a thing
            now = self.coarse(); self.rounds += 1; self.glass = now if self.glass is None else self.glass + max(.03, 1 / self.rounds) * (now - self.glass)
        self.was_at = [(b.sx, b.sy) for b in blobs]
        lo, hi = self.cam, self.cam + (self.W, self.H); self.seen_lo = np.minimum(self.seen_lo + .002 * (lo - self.seen_lo), lo); self.seen_hi = hi.copy() if self.seen_hi is None else np.maximum(self.seen_hi + .002 * (hi - self.seen_hi), hi)      # slowly forgotten, as our reckoning drifts
        if self.scrolls >= 3 and self.pos is not None and self.seen_me > t - .5:
            for a in (0, 1):                                              # we are near the rim and the view has stopped following: the world ends there
                lim = (self.W, self.H)[a]; r = (self.pos[a] - self.cam[a]) / lim
                if abs(self.pan[a]) < .012 * self.W:
                    if r < .3: self.wall(a, float(lo[a]), t)
                    if r > .7: self.wall(a + 2, float(hi[a]), t)
            more = .2 * self.W; m = .02 * self.W; e = [None if q is None or t - q[1] > 60 or (self.pos[i % 2] - q[0]) * (1 if i < 2 else -1) < -.02 * self.W else q for i, q in enumerate(self.ends)]; self.ends = e; e = [q and q[0] for q in e]      # old ones, and those we are beyond, are wrong
            self.box = np.array([(e[a] + m if e[a] is not None else self.seen_lo[a] - more) for a in (0, 1)] + [(e[a + 2] - m if e[a + 2] is not None else self.seen_hi[a] + more) for a in (0, 1)])
    def wall(self, i, at, t):
        far = self.ends[(i + 2) % 4]; self.ends[i] = (at, t)
        if far is not None and (far[0] - at) * (1 if i < 2 else -1) < .98 * (self.W, self.H)[i % 2]: self.ends[(i + 2) % 4] = None; self.seen_lo, self.seen_hi = self.cam.copy(), self.cam + (self.W, self.H)      # a world smaller than the view: the other one is out of date
    def coarse(self): return (cv2.resize(self.mask * 255, (100, round(100 * self.H / self.W)), interpolation=cv2.INTER_AREA) > 8).astype(np.float32)
    def on_glass(self, b, now):
        if self.rounds < 8: return False
        k = 100 / self.W; x0, x1, y0, y1 = int((b.sx - b.w / 2) * k), int((b.sx + b.w / 2) * k) + 1, int((b.sy - b.h / 2) * k), int((b.sy + b.h / 2) * k) + 1; at = slice(max(0, y0), y1), slice(max(0, x0), x1); n = now[at]; return n.sum() > 0 and float((n * (self.glass[at] > .45)).sum()) > .6 * n.sum()
    def labels(self):
        """Lines of large letters that stand in a column: the words on a menu's buttons, however faint the buttons themselves are. Largest letters first, top to bottom."""
        e = self.eye; g = cv2.cvtColor(e.full, cv2.COLOR_BGR2GRAY); k = max(1.0, e.W / 800); g = cv2.resize(g, (round(e.W / k), round(e.H / k)), interpolation=cv2.INTER_AREA) if k > 1 else g; H, W = g.shape
        m = (cv2.absdiff(g, cv2.blur(g, (61, 61))) > 45).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); ok = (st[:, 4] >= 12) & (st[:, 3] > .012 * H) & (st[:, 3] < .1 * H) & (st[:, 2] < .12 * W); ok[0] = False
        rows = []
        for x, y, w, h, _ in sorted(map(tuple, st[ok].tolist()), key=lambda q: q[0])[:400]:
            r = next((r for r in rows if abs(r[1] - y) < .3 * h and abs(r[3] - y - h) < .3 * h and x - r[2] < 1.6 * h), None)
            if r: r[2] = max(r[2], x + w); r[4] += 1
            else: rows.append([x, y, x + w, y + h, 1])
        rows = [((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, r[3] - r[1]) for r in rows if (r[4] >= 3 or r[2] - r[0] > 2.2 * (r[3] - r[1])) and r[2] - r[0] < .6 * W]; out = []
        for x, y, h in rows:
            col = [r for r in rows if abs(r[0] - x) < .015 * W and abs(r[2] - h) <= max(1.5, .15 * h)]
            if len(col) >= 2: out.append((-round(h / 4), y, x))
        return [(x * k, y * k) for _, y, x in sorted(out)]
    def menu_spots(self):
        """Places worth clicking in a menu, likeliest first."""
        out = []
        for q in self.labels()[:4] + self.eye.buttons():
            if all(abs(q[0] - o[0]) > .1 * self.eye.W or abs(q[1] - o[1]) > .035 * self.eye.H for o in out): out.append(q)
        return out
    # ---- seeing
    def blobs(self):
        """Everything that stands out from the background, with what it looks like."""
        e = self.eye; full = e.full; k = self.k = max(1.0, e.W / 800); img = cv2.resize(full, (round(e.W / k), round(e.H / k)), interpolation=cv2.INTER_AREA) if k > 1 else full
        few = img[::5, ::5].reshape(-1, 3).astype(int); q = (few >> 4) @ np.array([256, 16, 1]); few = few[q == np.bincount(q).argmax()]; bg = np.median(few, 0)      # the background: the commonest colour
        m = cv2.bitwise_not(cv2.inRange(img, tuple(np.maximum(bg - 44, 0)), tuple(np.minimum(bg + 44, 255)))) >> 7
        glow = cv2.blur(cv2.max(cv2.max(img[..., 0], img[..., 1]), img[..., 2]) if bg.mean() < 128 else cv2.bitwise_not(cv2.min(cv2.min(img[..., 0], img[..., 1]), img[..., 2])), (1, 2)); faint = (cv2.subtract(glow, cv2.blur(glow, (31, 31))) > 11).astype(np.uint8) & (1 - m)      # thin or dim outlines: only a little brighter than what is around them
        if self.scrolls >= 3 and 0 < cv2.countNonZero(faint) < .04 * m.size: m = m | faint             # more than that is a pattern on the ground
        self.mask = m; n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8); H, W = m.shape; out, todo = [], []; dull, least = self.dull()
        for i in np.argsort(-st[1:, 4])[:70] + 1:
            x, y, w, h, area = (int(v) for v in st[i])
            if area < 7: break
            if area > .06 * m.size or w > .45 * W or h > .45 * H: continue
            part = lab[y:y + h, x:x + w] == i; c4 = img[y:y + h, x:x + w] >> 6; cs = c4[..., 0] * 16 + c4[..., 1] * 4 + c4[..., 2]; todo.append((x, y, w, h, area, part, cs, ce[i]))
            if dull is not None and area > .5 * least:                     # a ship in front of scenery: cut the scenery away and keep the ship as well
                share = dull[cs[part]].mean()
                if .15 < share < .9:
                    rest = cv2.morphologyEx((part & ~dull[cs]).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n2, l2, s2, c2 = cv2.connectedComponentsWithStats(rest, connectivity=8)
                    got = [(int(s2[j][0]) + x, int(s2[j][1]) + y, int(s2[j][2]), int(s2[j][3]), int(s2[j][4]), l2[s2[j][1]:s2[j][1] + s2[j][3], s2[j][0]:s2[j][0] + s2[j][2]] == j, cs[s2[j][1]:s2[j][1] + s2[j][3], s2[j][0]:s2[j][0] + s2[j][2]], c2[j] + (x, y)) for j in range(1, n2) if s2[j][4] > .35 * least]
                    if got: todo.pop(); todo += got
        for x, y, w, h, area, part, cs, mid in todo:
            hist = np.bincount(cs[part], minlength=64) / area
            b = Blob(); b.x, b.y, b.w, b.h, b.area, b.hist = mid[0] * k, mid[1] * k, w * k, h * k, area * k * k, hist; b.sx, b.sy = b.x, b.y; b.edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
            b.axis = None
            if area < 400:
                yy, xx = np.nonzero(part); c = np.cov(np.stack([xx, yy]).astype(float)) + np.eye(2) * .08; l, vec = np.linalg.eigh(c)
                if l[1] > 5 * l[0]: b.axis = vec[:, 1]
            out.append(b)
        return out
    def dull(self):
        """Which colours belong to scenery and to nothing we shoot or steer, and how small the things we shoot can be."""
        flat = [q for q in self.kinds if not q.small and q.passes >= 3 and q.foe < .35]; live = [q for q in self.kinds if q in self.look or not q.small and q.hits >= 3 and q.foe > .6]
        if not flat or len(live) < 2: return None, 0
        return (np.max([q.hist for q in flat], 0) > .1) & (np.max([q.hist for q in live], 0) < .06), min(q.size for q in live) / self.k ** 2
    def classify(self, b, small):
        pool = [q for q in self.kinds if q.small == small]; best = None
        if pool:
            d = np.abs(np.stack([q.hist for q in pool]) - b.hist).sum(1) + (0 if b.edge else .35 * np.abs(np.log(b.area / np.array([q.size for q in pool])))); i = int(d.argmin()); best = pool[i] if d[i] < .75 else None
        if best is None:
            best = Kind(b.hist, b.area, small)
            if len(self.kinds) >= 40: self.kinds.remove(min((q for q in self.kinds if q not in self.look), key=lambda q: (getattr(q, 'good', False), q.last, q.n)))      # what is good to have is never forgotten
            self.kinds.append(best)
        elif not b.edge: best.n += 1; best.hist = .95 * best.hist + .05 * b.hist; best.size *= (b.area / best.size) ** .05
        best.last = self.eye.t; return best
    def track(self, big, t):
        """Give each big thing its past: match by where it should be by now and by what it looks like."""
        old = self.things; dt = self.dt; new = []; pairs = []; count = [{}, {}]
        for c, group in zip(count, (old, big)):
            for o in group: c.setdefault(o.kind, []).append(o)
        for i, o in enumerate(old):
            px, py = o.at(t - o.seen) if o.id != self.id or self.fly is None else self.guess
            if o.age == 0:                                                 # just met: guess that it moves like its neighbours of the same kind
                near = [q for q in old if q.kind is o.kind and q.age > 1]
                if near: q = min(near, key=lambda q: abs(q.x - o.x) + abs(q.y - o.y)); px, py = o.x + q.vx * dt, o.y + q.vy * dt
            for j, b in enumerate(big):
                d = np.hypot(px - b.x, py - b.y)
                if not self.look and any(self.before): f = (self.fly.top if self.fly else .25 * self.W) * dt / np.hypot(*self.before); d = min(d, .005 * self.W + np.hypot(o.x + self.before[0] * f - b.x, o.y + self.before[1] * f - b.y), .01 * self.W + np.hypot(o.x + self.before[0] * f / 2 - b.x, o.y + self.before[1] * f / 2 - b.y))      # or it is ours, and went where we pushed
                d += (0 if b.kind is o.kind else .03 * self.W) + (.04 * self.W if o.seen < t - 1.5 * dt else 0) - (.03 * self.W if o.id == self.id else 0) + (.05 * self.W if o.id == self.id and self.shape and not self.like_me(b) else 0)
                only = b.kind is o.kind and len(count[0].get(b.kind, ())) == len(count[1].get(b.kind, ())) == 1                      # the one and only: it can hardly be another
                if d < (.17 if only else .07) * self.W + .15 * max(o.w, o.h) and np.hypot(o.x - b.x, o.y - b.y) < .16 * self.W: pairs.append((d, i, j))
        for i, o in enumerate(old):                                        # what has not stirred is matched first: labels and bars do not trade places
            for j, b in enumerate(big):
                if abs(o.x - b.x) + abs(o.y - b.y) < .003 * self.W and abs(o.w - b.w) + abs(o.h - b.h) < .005 * self.W and o.seen > t - 1.5 * dt: pairs.append((-1, i, j))
        pairs.sort(); ui, uj = set(), set()
        for d, i, j in pairs:
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j); o = old[i]; b = big[j]; o.flash = b.kind is not o.kind; o.odd = getattr(o, "odd", 0) + 1 if o.flash else 0
            if o.odd >= 3: o.kind, o.odd = b.kind, 0
            o.saw(b, t); new.append(o)
        self.gone = [o for i, o in enumerate(old) if i not in ui]; there = [i for i, o in enumerate(old) if o.seen > t - 1.5 * dt and o.age > 2]
        if len(there) >= 6 and sum(i in ui for i in there) < .25 * len(there): self.ends, self.seen_lo, self.seen_hi, self.ghost = [None] * 4, self.cam.copy(), self.cam + (self.W, self.H), None      # everything changed at once: another scene
        for j, b in enumerate(big):
            if j not in uj: new.append(Thing(b, t))
        for o in self.gone:                                                # hidden behind something, or blinking: keep it for a moment
            o.flash = False
            if t - o.seen < .5 and o.age > 2 and .02 * self.W < o.at(t - o.seen)[0] - self.cam[0] < .98 * self.W: new.append(o)
        self.things = new[:80]
        for o in new:
            if o.age > 2: o.kind.moved += .1 * ((np.hypot(o.vx, o.vy) > .02 * self.W) - o.kind.moved)
    def lanes(self, t):
        """Things often fly in a line, each along the path of the one before. If another of its kind came by here going the same way,
        expect this one to go where that one went."""
        roads, tol = {}, .008 * self.W
        for o in getattr(self, "past", []):
            if len(o.trail) >= 4: P = np.array(o.trail); roads.setdefault(o.kind, []).append((P, np.concatenate([P[:-1], P[1:], np.full((len(P) - 1, 1), P[-1, 0]), np.arange(len(P) - 1)[:, None], np.full((len(P) - 1, 1), len(roads.get(o.kind, ())))], 1)))
        every = {k: np.concatenate([q[1] for q in v]) for k, v in roads.items()}
        for o in self.things:
            o.lane = None
            if o.age < 2 or o.id == self.id or o.kind not in every or np.hypot(o.vx, o.vy) < .03 * self.W: continue
            S = every[o.kind]; v = np.array((o.vx, o.vy)); p = np.array((o.x, o.y)); S = S[np.abs(S[:, 1:3] - p).max(1) < .15 * self.W]
            if not len(S): continue
            A = S[:, 1:3]; d = S[:, 4:6] - A; span = S[:, 3] - S[:, 0]; u = np.clip(((p - A) * d).sum(1) / ((d * d).sum(1) + 1e-6), 0, 1); C = A + u[:, None] * d; miss = np.hypot(*(C - p).T); when = S[:, 0] + u * span; ahead = S[:, 6] - when
            ok = (miss < tol) & (when < t - .15) & (ahead > .3) & (np.hypot(*(d / span[:, None] - v).T) < .25 * np.hypot(*v) + .02 * self.W)
            if not ok.any(): continue
            j = int(np.where(ok, np.minimum(ahead, 1.4) - 40 * miss / self.W, -9).argmax()); P = roads[o.kind][int(S[j, 8])][0][int(S[j, 7]) + 1:]; Q = np.concatenate([[(0, *C[j])], P - (when[j], 0, 0)]); Q[:, 1:] += p - C[j]; o.lane = (1.0, Q)
        self.past = [o for o in getattr(self, "past", []) if o.trail[-1][0] > t - 3 and not any(q is o for q in self.things)][-40:] + [o for o in self.things if o.range > .03 * self.W and o.id != self.id]
    def follow_shots(self, small, t, was):
        """Match small fast things by the line they fly along; how fast they go is learned for each kind by vote."""
        unit = self.W / 60; new = []; free = list(small); me = self.pos
        for s in self.shots:                                               # those whose speed is known: they should be right there
            s.hit = None
            if s.v is None: continue
            p = s.p + s.v * self.dt; near = [b for b in free if b.kind is s.kind and np.hypot(*(p - (b.x, b.y))) < .012 * self.W + .12 * np.linalg.norm(s.v) * self.dt]
            if near: b = min(near, key=lambda b: np.hypot(*(p - (b.x, b.y)))); free.remove(b); q = np.array((b.x, b.y)); s.last, s.p = (s.p if not s.miss else s.solid), q; s.solid = q; s.v = .5 * s.v + .5 * (q - s.last) / (self.dt * (1 + s.miss)) if s.age < 3 else s.v; s.age += 1; new.append(s); s.hit = False; s.was_hidden, s.miss = s.miss, 0
            else:
                s.miss += 1; s.end = p; s.hit = True
                if s.miss < 4 and self.on_screen(*p): s.p = p; new.append(s)      # perhaps it is only flying over something
        self.ended = [s for s in self.shots if s.hit and s.miss == 1]; old = [s for s in self.shots if s.v is None]
        for b in free:
            q = np.array((b.x, b.y)); s = Shot(); s.kind, s.p, s.last, s.v, s.age, s.b, s.hit, s.miss, s.was_hidden, s.solid = b.kind, q, q, None, 0, b, False, 0, 0, q; s.src = None; way = b.axis
            for o in old + new:                                            # vote on how far this kind flies between two pictures
                if o.kind is not b.kind or o.age > 1 or o.p is s.p: continue
                d = q - (o.p if o.v is None else o.last); r = np.linalg.norm(d)
                if r < .015 * self.W or r > .3 * self.W or way is not None and abs(way @ d) < .97 * r: continue
                if b.kind.mine > .5 and me is not None and d @ (q - me) < .9 * r * np.linalg.norm(q - me): continue
                b.kind.saw_speed(round(r / self.dt / unit))
            v = b.kind.speed(unit); src = me if b.kind.mine > .5 else None
            if src is None:                                                # not ours: it came from the nearest big thing, or it is coming for us
                far = [o for o in self.things if o.id != self.id and np.hypot(o.x - b.x, o.y - b.y) < .14 * self.W]
                if far: o = min(far, key=lambda o: np.hypot(o.x - b.x, o.y - b.y)); src = np.array((o.x, o.y)); s.src = o.kind
                elif me is not None: src = 2 * q - me
            if v and src is not None:
                way = (q - src) / max(1, np.linalg.norm(q - src)) if way is None else way * (1 if way @ (q - src) > 0 else -1); s.v = way * v
            new.append(s)
            if me is not None and self.fired and np.linalg.norm(q - me) < .22 * self.W:      # is it one of ours? ours leave us towards the mouse
                fits = 0
                for m in (me, was, (me + was) / 2) if was is not None else (me,): a = self.aimed - m; d = q - m; fits = max(fits, a @ d / max(1, np.linalg.norm(a) * np.linalg.norm(d)))
                b.kind.mine += .12 * ((fits > .96) - b.kind.mine)
        self.shots = new[:90]; ours = max((q for q in self.kinds if q.small and q.mine > .5 and (q.speed(unit) or 0) > .15 * self.W), key=lambda q: q.n, default=None); sp = [np.linalg.norm(s.v) for s in self.shots if s.kind is ours and s.v is not None and s.age > 1 and not s.miss]
        for s in self.shots:
            if s.kind.mine < .3 and s.v is not None and s.age == 2 and not s.miss and s.hit is False:
                v = float(np.linalg.norm(s.v)); self.foe_v = v if self.foe_v is None else .9 * self.foe_v + .1 * v
                if s.src is not None: s.src.fires = min(6.0, s.src.fires + 1)
        if sp: v = float(np.median(sp)); self.shot_v = v if self.shot_v is None else .9 * self.shot_v + .1 * v
    def judge(self, t):
        """Shots that end at a thing say it can be hit; shots that fly on through it say it is scenery."""
        for s in [s for s in self.shots if not s.miss] + self.ended:
            if s.kind.mine < .5 or s.v is None or s.age < 1: continue
            if s.hit and not self.on_screen(*s.end, .04): continue                       # it left the picture
            a, b = (s.solid, s.end) if s.hit else (s.last, s.p); d = b - a; L = max(1e-6, d @ d)
            for o in self.things + self.gone:
                if o.id == self.id or o.age < 2 or o.edge: continue
                u = float(np.clip(((o.x, o.y) - a) @ d / L, 0, 1)); r = np.hypot(*(a + u * d - (o.x, o.y))); size = min(o.w, o.h)
                if s.hit and r < .9 * size and (o.flash or o in self.gone): o.kind.hits += 1; o.struck = t; self.last_hit = t; self.falls = [q for q in self.falls if q[0] > t - 2] + ([(t, o.x, o.y)] if o in self.gone else [])
                elif not s.hit and np.hypot((a[0] + u * d[0] - o.x) / o.w, (a[1] + u * d[1] - o.y) / o.h) < .3 and .1 < u < .9 and not o.flash and o.seen == t and np.hypot(*(b - (o.x, o.y))) > .5 * size: o.kind.passes += 1
    # ---- who are we
    def like_me(self, o):
        """Our size and how solid we are stay the same when we flash or change colour."""
        a, f = self.shape; b = getattr(o, 'now', o); return .72 < b.area / a < 1.4 and abs(b.area / (b.w * b.h) - f) < .16 and .7 < max(b.w, b.h) / self.size < 1.4
    def touch(self, o, t):
        near = [q for q in self.things if q.id != self.id and q.age > 2 and np.hypot(q.x - self.guess[0], q.y - self.guess[1]) < 2 * self.size + .5 * max(q.w, q.h)]; q = min(near, key=lambda q: np.hypot(q.x - self.guess[0], q.y - self.guess[1]), default=None)
        self.touching = self.touching[-3:] + [t]
        if self.ghost is None and q is not None and len(self.touching) > 1 and self.touching[-2] > t - 1.5 * self.dt: self.ghost = np.array((q.x, q.y, np.clip(np.hypot(q.vx, q.vy), .1 * self.W, .5 * self.fly.top), min(.46 * min(q.w, q.h), .06 * self.W), t), float)      # it lasts, so it clings to us. A brush with sparks does not
        if self.ghost is not None: self.ghost[4] = t
    def inside(self, o):
        """Our outline has run into another. Our body is the densest patch about our size in there, not far from where we were going."""
        k = self.k; n = max(3, round(.8 * self.size / k)); a, b = o.now.w / 2 / k, o.now.h / 2 / k; cx, cy = o.now.sx / k, o.now.sy / k; x0, y0 = max(0, int(cx - a - 1)), max(0, int(cy - b - 1)); m = self.mask[y0:int(cy + b) + 2, x0:int(cx + a) + 2].astype(np.float32); q = np.maximum(0, .5 * np.array((o.now.w, o.now.h)) - .4 * self.size); c = np.array((o.x, o.y)); g = np.clip(self.guess, c - q, c + q)
        if min(m.shape) < n: return g
        full = cv2.blur(m, (n, n), borderType=cv2.BORDER_CONSTANT); yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]; far = np.hypot((xx + x0) * k + self.cam[0] - self.guess[0], (yy + y0) * k + self.cam[1] - self.guess[1]); s = full - .25 * far / self.size; i = np.unravel_index(int(s.argmax()), s.shape)
        return np.array(((i[1] + x0) * k + self.cam[0], (i[0] + y0) * k + self.cam[1])) if full[i] > .6 else g
    def find_me(self, t):
        push = np.array(self.before, float); n = np.linalg.norm(push); stuck = False
        if self.pos is not None and self.id in {o.id for o in self.things if o.seen == t}:                                       # pushing without moving, near the rim of the picture: that is as far as it goes
            o = next(o for o in self.things if o.id == self.id)
            for i, (p, lim) in enumerate(((o.x, self.W), (o.y, self.H))):
                r = p - self.cam[i]
                if push[i] < 0 and r < .18 * lim and self.pos[i] - p < .003 * self.W: self.box[i] = p; stuck = True; self.wall(i, p - .02 * self.W, t) if self.scrolls >= 3 else None
                if push[i] > 0 and r > .82 * lim and p - self.pos[i] < .003 * self.W: self.box[i + 2] = p; stuck = True; self.wall(i + 2, p + .02 * self.W, t) if self.scrolls >= 3 else None
                self.box[i] = min(self.box[i], p); self.box[i + 2] = max(self.box[i + 2], p)
        for o in self.things:
            if o.seen < t or o.age < 1 or stuck and o.id == self.id: continue
            d = np.array((o.x - o.pts[-2][1], o.y - o.pts[-2][2])) if len(o.pts) > 1 else np.zeros(2); r = np.linalg.norm(d); k = o.id
            steps = np.diff(np.array(o.pts)[:, 1:], axis=0); steady = len(steps) >= 2 and r > 0 and np.hypot(*(steps - steps.mean(0)).T).max() < .15 * r      # drifting along evenly is no sign of obeying
            if o.id == self.id and (not n or r > .004 * self.W and d @ push > .6 * n * r): self.obeyed_at = t
            if n and not steady and r > .004 * self.W and d @ push > .8 * n * r and all(u is None or d @ u < .6 * r for u in o.obeyed): o.obeyed.append(d / r)               # going our way once proves nothing: it has to follow us round a corner
            if n and not (steady and d @ push > .8 * n * r): self.trust[k] = .93 * self.trust.get(k, 0) + ((1 if d @ push > .8 * n * r else -.7) if r > .004 * self.W else -.12)
        live = {o.id: o for o in self.things}; self.trust = {k: v for k, v in self.trust.items() if k in live}; me = live.get(self.id)
        if me is not None and self.trust.get(me.id, 0) < -4: me = None; self.look = []
        rival = max((q for q in self.trust if len(live[q].obeyed) > 1 and live[q].seen == t and live[q].kind.hits < 3), key=self.trust.get, default=None)
        if me is not None and rival is not None and self.trust[rival] > max(3.5, self.trust.get(me.id, 0) + 3): me = live[rival]; self.look = []                                       # another thing obeys much better
        blur = False
        if me is not None and me.seen == t and self.shape and self.pos is not None and not self.like_me(me):      # that does not look like us: we changed places with something, or two things have merged
            near = [o for o in self.things if o.seen == t and o is not me and self.like_me(o) and np.hypot(o.x - self.guess[0], o.y - self.guess[1]) < .05 * self.W]
            if near: me = min(near, key=lambda o: np.hypot(o.x - self.guess[0], o.y - self.guess[1])); self.trust[me.id] = max(0.0, self.trust.get(me.id, 0), self.trust.get(self.id, 0) - 1); me.obeyed = me.obeyed or [None]
            elif me.now.area > 1.4 * self.shape[0]: blur = True
        elif self.shape and self.pos is not None and (me is None or me.seen < t) and t - self.seen_me < 1.5 and not any(o.seen == t and self.like_me(o) and np.hypot(o.x - self.guess[0], o.y - self.guess[1]) < .1 * self.W for o in self.things):
            over = [(max(abs(o.x - self.guess[0]) - o.now.w / 2, abs(o.y - self.guess[1]) - o.now.h / 2), o) for o in self.things if o.seen == t and o.now.area > 1.1 * self.shape[0] and max(o.now.w, o.now.h) > 1.2 * self.size]; gap, o = min(over, key=lambda q: q[0], default=(1e9, None))
            if gap < .03 * self.W:                                         # something swallowed our outline: we are still in there, most likely on the side we were heading for
                self.touch(o, t); self.pos = self.inside(o); self.vel = self.fly.fly(self.vel, push, 4)[-1]; self.seen_me = t - .19; self.v0, self.was = self.vel, t; self.guess = np.clip(self.pos + sum(self.fly.fly(self.vel, np.array(self.push, float), 4)) * SUB, self.box[:2], self.box[2:]); return
        self.odd = self.odd + 1 if me is not None and self.look and me.kind not in self.look else 0
        if me is None or me.seen < t or self.odd > 5:                                      # out of sight: the thing that looks like us, or the one that obeys best
            alike = [o for o in self.things if o.kind in self.look and o.seen == t and .7 < max(o.w, o.h) / self.size < 1.4 and (o.range > .02 * self.W or t - o.born < 1) and (t - self.seen_me > .6 or np.hypot(o.x - self.pos[0], o.y - self.pos[1]) < .15 * self.W)] if self.size else []
            if self.pos is not None and self.size and t - self.seen_me < 1 and not self.shape and (near := [o for o in self.things if o.seen == t and o.id != self.id and .75 < max(o.w, o.h) / self.size < 1.33 and np.hypot(o.x - self.guess[0], o.y - self.guess[1]) < (.08 if t - o.born < .5 else .04) * self.W]):
                me = min(near, key=lambda o: np.hypot(o.x - self.guess[0], o.y - self.guess[1])); self.trust[me.id] = max(-2.0, self.trust.get(me.id, 0))      # it changed its looks but it is where we should be
            elif self.shape and self.pos is not None and (same := [o for o in self.things if o.seen == t and self.like_me(o) and np.hypot(o.x - self.guess[0], o.y - self.guess[1]) < .06 * self.W + .8 * self.fly.top * (t - self.seen_me)]): me = min(same, key=lambda o: np.hypot(o.x - self.guess[0], o.y - self.guess[1])); self.trust[me.id] = max(0.0, self.trust.get(me.id, 0))
            elif alike and self.pos is not None: me = min(alike, key=lambda o: np.hypot(o.x - self.pos[0], o.y - self.pos[1]) - 100 * self.trust.get(o.id, 0))
            else:
                same = [o for o in self.things if o.seen == t and o.age >= 1 and not o.edge and self.like_me(o)] if self.shape and self.pos is None and t - self.last_click > .3 else []
                if t - self.seen_me > 6: self.look = []
                best = max((q for q in self.trust if len(live[q].obeyed) > 1), key=self.trust.get, default=None)
                if best is not None and self.trust[best] > (5 if self.look else 2) and live[best].seen == t: me = live[best]
                elif len(same) == 1: me = same[0]; self.trust[me.id] = 0.0      # a new round, and just one thing there looks like us
        if me is not None and me.seen == t:
            p = np.array((me.x, me.y))
            if blur: self.touch(None, t); p = self.inside(me)
            if self.fly is None: self.fly = Flight(.25 * self.W)
            if self.pos is not None and me.id == self.id and self.seen_me == self.was and not stuck and not blur: self.fly.learn(self.v0, self.before, p - self.pos, self.dt)
            jump = self.pos is None or me.id != self.id; self.obeyed_at = t if self.pos is None else self.obeyed_at; self.id = me.id
            if jump: v = np.array((me.vx, me.vy))
            elif stuck: v = (p - self.pos) / self.dt
            else: v = self.fly.fly(self.v0, push, 4)[-1]; v = v + .5 * ((p - self.pos) / self.dt - sum(self.fly.fly(self.v0, push, 4)) / 4)
            self.pos, self.vel, self.seen_me, self.clicks = p, v, t, 0
            if self.pressed and self.trust.get(me.id, 0) > 5: self.good = self.pressed[-1]; self.pressed = []
            if not blur and not me.edge and self.trust.get(me.id, 0) > 2 and me.kind.hits < 3 and len(me.obeyed) > 1: self.look = [q for q in self.look if q is not me.kind][-3:] + [me.kind]; self.sizes = (getattr(self, 'sizes', []) + [max(me.w, me.h)])[-40:]; self.size = float(np.median(self.sizes)); self.shapes = (self.shapes + [(me.now.area, me.now.area / (me.now.w * me.now.h))])[-40:]; self.shape = tuple(np.median(self.shapes, 0)) if len(self.shapes) > 5 else None; self.in_game = True      # from now on we find our own way through menus
        elif self.pos is not None:                                         # not in the picture: where we should be by now
            vs = self.fly.fly(self.vel, push, 4); self.pos = np.clip(self.pos + sum(vs) * SUB, self.box[:2], self.box[2:]); self.vel = vs[-1]
        self.v0 = self.vel; self.was = t
        if self.fly is not None and self.pos is not None: self.guess = np.clip(self.pos + sum(self.fly.fly(self.vel, np.array(self.push, float), 4)) * SUB, self.box[:2], self.box[2:])      # where we will be in the next picture
    # ---- deciding
    def step(self):
        e, t = self.eye, self.eye.t; self.W, self.H = e.W, e.H; self.dt = min(.6, max(.05, t - getattr(self, "last_t", t - .2))); self.last_t = t; self.was = getattr(self, "was", -9)
        self.box = np.array((.03 * e.W, .03 * e.W, .97 * e.W, e.H - .03 * e.W)) if self.box is None else self.box; blobs = self.blobs(); now = self.coarse() if self.glass is not None else None; blobs = [b for b in blobs if now is None or not self.on_glass(b, now)]; mean = (self.size or .05 * e.W) ** 2; big, small = [], []
        for b in blobs: s = b.area < .075 * mean or b.axis is not None and b.area < .35 * mean; b.kind = self.classify(b, s); (small if s else big).append(b)
        big = [b for b in big if not any(o is not b and b.area < .5 * o.area and abs(o.x - b.x) < .4 * o.w and abs(o.y - b.y) < .4 * o.h for o in big)]                       # the core of a ring belongs to the ring
        self.follow_view(big, blobs, t)
        for b in blobs: b.x, b.y = b.sx + self.cam[0], b.sy + self.cam[1]
        spots, self.dots = getattr(self, "dots", None), np.array([(b.sx, b.sy) for b in small] or [(-99.0, -99.0)])                     # small things that stand still are lamps and letters, not shots
        if spots is not None: small = [b for b in small if np.abs(spots - (b.sx, b.sy)).sum(1).min() > .003 * self.W]
        self.aims = [self.aims[1], self.aim]; self.fired = self.aims[0] is not None; self.aimed = self.aims[0]
        was = self.pos; self.track(big, t); self.find_me(t); self.follow_shots(small, t, was); self.judge(t); self.lanes(t)
        p = self.prog(); self.begin = getattr(self, 'begin', t); was = self.lost; self.lost = t - self.seen_me > (2.6 if self.look else 1.6) and t > self.begin + 4
        if self.in_game and not self.lost and t - self.obeyed_at > 1.6 and t - self.page_at > .5:      # it no longer does as it is told, and there are buttons: this is a page, and what we follow only drifts about behind it
            self.page_at = t
            if len(self.labels()) >= 2: self.lost = True; self.seen_me = -9.0; self.id, self.pos, self.trust, self.clicks, self.last_click = None, None, {}, 0, -9.0
        if self.lost and not was: self.last_hit = None
        if was and not self.lost: self.back_at = t
        if self.lost and not was and self.scrolls >= 3: self.new_world(); self.things, self.shots, self.past, self.box, self.pos = [], [], [], None, None      # the next game starts somewhere else
        if self.lost and t - self.last_click > min(3, 1 + .4 * self.clicks): return self.again(p, t)
        if self.pos is None or not self.look: return self.explore(p, t)
        self.first = getattr(self, 'first', t)
        if self.paused and .5 < t - self.nudged < 4 and self.eye.change < .0005: self.paused = False; s = (self.menu_spots() or [(self.W / 2, self.H / 2)])[0]; p.click(*s).hold((), 200); self.why = "paused: go on"; return p
        if self.last_hit is not None and any(o.kind.hits >= 1 and o.age > 2 and o.range > .03 * self.W and abs(o.glass[0][1] - o.glass[-1][1]) + abs(o.glass[0][2] - o.glass[-1][2]) > .012 * self.W for o in self.things): self.last_hit, self.nudges = t, 0
        if self.last_hit is not None and t - max(self.last_hit, self.nudged) > (15, 6, 6, 30)[min(3, self.nudges)]: self.nudged, self.paused, self.nudges = t, True, self.nudges + 1; self.why = "nothing left to fight: pause and go on"; return p.tap("p").hold((), 250)      # an empty arena may be stuck
        foes = self.targets(t); way = self.steer(foes, t); aims = self.shoot(foes, way, t); at = aims[1]; self.before, self.push = self.push, tuple(WAYS[way])
        keys = [self.keys.get("right" if self.push[0] > 0 else "left") if self.push[0] else None, self.keys.get("down" if self.push[1] > 0 else "up") if self.push[1] else None]; self.aim = np.array(at)
        self.why = f"{len(foes)} targets, shots {self.shot_v or 0:.0f}, top {self.fly.top:.0f}, risk {self.risk:.2f}, gifts {self.n_gifts}, view {self.pan[0]:.0f} {self.pan[1]:.0f}"
        if any(s.kind.mine > .5 and s.v is not None and not s.miss for s in self.shots): self.shot_at = t
        quiet = self.shot_v is not None and t - self.shot_at > 1                # we know our shots, and none are flying
        fresh = t - self.let_go > (.5 if quiet or t - self.back_at < 2 else .9); self.let_go = t if fresh else self.let_go      # a new round may have missed that the button is down: let go for a moment and press it anew
        for i in range(6): p.hold(keys, 50, self.to_glass(aims[i], STEP + (i + .5) * SUB), None if fresh and i == 0 else "left")
        return p
    def to_glass(self, at, q): return tuple(np.clip(np.array(at) - self.cam - self.pan * q, 1, (self.W - 2, self.H - 2)))      # where a place in the world will be on the screen
    def explore(self, p, t):
        """Not sure which thing is ours: fly a little pattern, long enough each way to see what follows."""
        i = [1, 3, 2, 4, 5, 8, 6, 7][int(t / .6) % 8]; self.before, self.push = self.push, tuple(WAYS[i]); c = self.pos if self.pos is not None else np.array((.5 * self.W, .55 * self.H)); foes = [o for o in self.things if o.range > .02 * self.W and o.id != self.id]
        foes = [o for o in foes if o.kind.foe > .35 and .08 * self.H < o.y] or foes; at = min(foes, key=lambda o: np.hypot(o.x - c[0], o.y - c[1])).at(.45) if foes else (.8 * self.W, .5 * self.H); self.aim = np.array(at); self.why = "finding my ship"
        keys = [self.keys.get("right" if self.push[0] > 0 else "left") if self.push[0] else None, self.keys.get("down" if self.push[1] > 0 else "up") if self.push[1] else None]
        return p.hold(keys, 300, self.to_glass(at, .3), None if self.lost else "left")      # in a menu a stray shot is a click
    def again(self, p, t):
        """Our ship has been gone too long: probably a menu. Press what started the game last time, then anything like a button."""
        near = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1]) < .025 * self.W; first = self.good or (self.a.spot if getattr(self.a, "how", "") == "click" else None); found = self.menu_spots()[:5]
        col = sorted((b for b in found if found and abs(b[0] - found[0][0]) < .02 * self.W), key=lambda b: b[1])      # buttons in a column are evenly spaced, and the faintest is easily missed: try one place above the first
        if len(col) > 1 and .03 * self.H < col[1][1] - col[0][1] < .2 * self.H: found = [(col[0][0], 2 * col[0][1] - col[1][1])] + found
        known = [b for b in found if first and near(b, first)]; spots = known + [b for b in found if b not in known] + ([first] if first and not known else []) or [(self.W / 2, self.H / 2)]      # what worked before, if it is there again; else from the top
        self.before = self.push = (0, 0); self.aim = None; self.last_click = t; self.clicks += 1; self.why = "my ship is gone: looking for a way to play again"
        s = min(spots, key=lambda q: sum(near(q, c) for c in self.pressed)); self.pressed = self.pressed[-30:] + [s]; p.click(*s).hold((), 200); return p      # the one pressed least
    def display(self, o, t):
        """Digits and labels keep turning up anew in the same place. A thing that keeps still where several did before is one of them."""
        if o.range > .012 * self.W: return False
        if not hasattr(o, 'again'):
            x, y = o.x0 - self.cam[0], o.y0 - self.cam[1]; self.births = [q for q in self.births if t - q[0] < 60][-250:]; o.again = sum(abs(q[1] - x) < .025 * self.W and abs(q[2] - y) < .025 * self.W for q in self.births); self.births.append((t, x, y))
        return o.again >= 3
    def targets(self, t):
        out = []
        for o in self.things:
            if o.age >= 1 and self.display(o, t): continue
            still = o.range < .012 * self.W or o.age > 4 and np.ptp([q[1] for q in o.pts]) + np.ptp([q[2] for q in o.pts]) < .004 * self.W
            if self.prized(o): continue
            if o.id == self.id or o.kind in self.look or o.age < 1 or still and (not (self.box[0] <= o.x <= self.box[2] and self.box[1] <= o.y <= self.box[3]) or o.kind.hits < 2 and (o.born < getattr(self, 'first', t) + 5 or o.kind.passes >= 1)): continue                 # lives and scores along the rim, and what was there from the start, are not targets
            o.foe = o.kind.foe * (.4 if still and o.kind.hits < 2 else .6 if still else 1)
            if o.kind.hits >= 3 and o.kind.hits > .1 * o.kind.passes: o.foe = max(o.foe, .5 if still else .8)      # shots that go through what they hit are no proof of scenery
            elif o.kind.passes >= 2 and o.foe < .35: continue
            out.append(o)
        return out
    def prized(self, o):
        """Of a kind we took before without harm, and of the same measures: colours alone can mislead."""
        return getattr(o.kind, 'good', False) and o.kind.hits < 3 * o.kind.passes + 4 and any(abs(o.w - w) < .25 * w and abs(o.h - h) < .25 * h for w, h in o.kind.forms)
    def gifts(self, t):
        """Things there to be taken: they turned up during play and keep still, or were left behind by something we shot and let our shots fly through.
        Touch one. If it is gone and we are not, that kind is good to have; if it costs us our ship, never again."""
        out = []; m = self.size or .04 * self.W; when, kind, one, form = getattr(self, 'touched', (-9, None, 0, None))
        if kind and .3 < t - when < 1.2 and t - self.seen_me > .3: kind.bad = True
        elif kind and .5 < t - when < 1.2 and not any(o.id == one.id for o in self.things) and not getattr(kind, 'bad', False) and (self.scrolls >= 3 or getattr(one, 'struck', -9) < when - 1 and kind.hits < 3): kind.good, kind.forms, self.touched = True, (getattr(kind, 'forms', []) + [form])[-6:], (-9, None, 0, None)
        for o in self.things:
            if o.id == self.id or o.kind.small or getattr(o.kind, 'bad', False) or getattr(o, 'again', 0) >= 3: continue
            if not hasattr(o, 'left'): o.left = o.born > self.first + 2 and self.on_screen(o.x, o.y, .08)      # it did not come in from outside
            if not hasattr(o, 'dropped'): o.dropped = any(np.hypot(o.x0 - x, o.y0 - y) < .1 * self.W for _, x, y in self.falls)      # it appeared where something we shot has just died
            good = self.prized(o); left = (good or (self.scrolls >= 3 or o.dropped) and (o.left or o.kind.passes >= 3) and o.kind.passes >= max(1, 3 * o.kind.hits)) and o.age >= (2 if good else 4) and np.hypot(o.vx, o.vy) < .2 * self.W and .2 * m * m < o.w * o.h < 6 * m * m
            still = o.kind.hits < 2 and o.range < .012 * self.W and o.age >= 3 and o.born > self.first + 5 and .05 * m * m < o.area < 1.5 * m * m
            if not (left or still) or getattr(o, 'dud', 0) > 2 or not (self.box[0] < o.x < self.box[2] and self.box[1] < o.y < self.box[3]): continue
            if abs(o.x - self.pos[0]) < .5 * m + .5 * o.w * left and abs(o.y - self.pos[1]) < .5 * m + .5 * o.h * left: o.dud = getattr(o, 'dud', 0) + 1; self.touched = (t, o.kind, o, (o.w, o.h))
            if (left or o.age >= 8) and sum(q is not o and abs(q.y - o.y) < .4 * o.h and abs(q.h - o.h) < .4 * o.h and abs(q.x - o.x) < 4 * o.h for q in self.things) < 2: out.append(o)      # three in a row are letters
        out.sort(key=lambda o: np.hypot(o.x - self.pos[0], o.y - self.pos[1]))
        for o in out[:1]:
            o.wish = getattr(o, 'wish', 0) + 1
            if o.wish > 15: o.dud = 9                                      # out of reach
        return out
    def steer(self, foes, t):
        """Try every way to go now and a little later, and take the one that stays clear of trouble and in a good place to shoot from."""
        n = 30; v = self.fly.fly(self.vel, np.array(self.push, float), 4); start = self.pos + sum(v) * SUB; A, B = np.repeat(np.arange(9), 9), np.tile(np.arange(9), 9)
        vs = self.fly.fly(np.repeat(v[-1][None], 81, 0), [WAYS[A] if i < 8 else WAYS[B] for i in range(n)], n); m = .5 * (self.size or .04 * self.W); P = start + np.cumsum(np.stack(vs), 0) * SUB; P = np.clip(P, self.box[:2], self.box[2:]); q = STEP + SUB * (1 + np.arange(n))
        X, Y, R, G, chase = [], [], [], [], []
        gifts = self.gifts(t); self.n_gifts = len(gifts)
        for o in foes:
            if o in gifts: continue
            d = self.pos - (o.x, o.y); r = np.hypot(*d); c = np.hypot(o.vx, o.vy)
            if o.age > 4 and r > .06 * self.W:                             # does it always fly towards us, all in all?
                (t0, x0, y0), (t1, x1, y1) = o.trail[-min(7, len(o.trail))], o.trail[-1]; e = np.array((x1 - x0, y1 - y0)); c = np.hypot(*e) / max(.2, t1 - t0); yes = c > .03 * self.W and e @ d > .88 * r * np.hypot(*e); o.kind.hunts += .06 * (yes - o.kind.hunts); o.hunts = getattr(o, 'hunts', .3); o.hunts += .15 * (yes - o.hunts)
            size = .46 * m * 2 + .46 * min(o.w, o.h)
            if max(getattr(o, 'hunts', 0), o.kind.hunts) > .6 and o.age > 3: chase.append((*o.at(STEP), c, size, min(1, o.foe * 2))); continue
            x, y = o.at(q); X.append(x); Y.append(y); R.append(np.full(n, size) + .02 * self.W * q); G.append(min(1, o.foe * 2))
        for s in self.shots:
            if s.kind.mine > .5 or s.miss > 1: continue
            if s.v is None or np.linalg.norm(s.v) < .12 * self.W: continue
            u = s.v; X.append(s.p[0] + u[0] * q); Y.append(s.p[1] + u[1] * q); R.append(np.full(n, .5 * m * 2 + .006 * self.W)); G.append(1.0)
        shy = [o for o in foes if o.kind.fires >= 2 and o.seen > t - .3] if self.foe_v else []
        for o in sorted(shy, key=lambda o: np.hypot(o.x - start[0], o.y - start[1]))[:6]:         # it may fire at where we are at any moment: do not be there when that arrives
            u = start - (o.x, o.y); r = np.linalg.norm(u); u = u / max(1, r) * self.foe_v
            X.append(o.x + u[0] * (q - STEP)); Y.append(o.y + u[1] * (q - STEP)); R.append(np.full(n, .5 * m * 2 + .006 * self.W)); G.append(self.p["dog_guess"])
        cost = np.zeros(81)
        if X:
            X, Y, R, G = np.stack(X), np.stack(Y), np.stack(R), np.array(G); d = np.hypot(P[None, ..., 0] - X[..., None], P[None, ..., 1] - Y[..., None]) / R[..., None]
            hit = (np.clip(1.9 - d, 0, .9) / .9) ** 2 * .35 + (d < 1); hit = hit * (.97 ** np.arange(n))[None, :, None]; cost += (hit.max(1) * G[:, None]).sum(0) * 10
        g = self.ghost
        if g is not None:                                                  # what touched us hides under us and comes after us: run from where it must be
            d = self.pos - g[:2]; r = np.hypot(*d); g[:2] += d * min(1, g[2] * self.dt / max(1, r)); chase.append((g[0], g[1], g[2], .46 * m * 2 + g[3], 1.0))
            if t - g[4] > 1: self.ghost = None
        near = np.zeros(81)
        if len(X): near += (G[:, None] * np.clip(1 - np.hypot(P[-1, :, 0] - X[:, -1:], P[-1, :, 1] - Y[:, -1:]) / (.25 * self.W), 0, 1) ** 2).sum(0)
        if chase:                                                          # hunters turn as we turn: fly their pursuit of each of our paths
            H = np.array(chase, float).T[..., None]; x, y = np.repeat(H[0], 81, 1), np.repeat(H[1], 81, 1); go = H[2] * SUB; hit = np.zeros(x.shape)
            for i in range(n):
                dx, dy = P[i, :, 0] - x, P[i, :, 1] - y; r = np.hypot(dx, dy) + 1e-3; f = np.minimum(1, go / r); x += dx * f; y += dy * f; d = r / (H[3] + .01 * self.W * q[i]); hit = np.maximum(hit, ((np.clip(1.9 - d, 0, .9) / .9) ** 2 * .35 + (d < 1)) * .97 ** i)
            cost += (hit * H[4]).sum(0) * 10; near += (H[4] * np.clip(1 - np.hypot(P[-1, :, 0] - x, P[-1, :, 1] - y) / (.25 * self.W), 0, 1) ** 2).sum(0)
        cost += 1.0 * near                                                 # and end up in open space
        self.risk = float(cost.min()); end = P[[7, 15, 23]].mean(0); lo, hi = self.box[:2], self.box[2:]; u = (end - lo) / (hi - lo); cost += 6 * np.clip(.1 - np.minimum(u, 1 - u).min(1), 0, 1)
        cost += .6 * np.hypot(*(u - .5).T)
        if chase: cost += 1.2 * (np.clip(2 * np.abs(u - .5), 0, 1.2) ** 5).sum(1)      # hunters win in corners
        real = [o for o in foes if o.foe > .3]
        for o in gifts[:3]: x, y = o.at(q); cost += (8 if self.prized(o) else 4) * np.minimum(.4, np.hypot(P[..., 0] - x[:, None], P[..., 1] - y[:, None]) / self.W).mean(0)
        if real: g = np.min([np.abs(np.hypot(end[:, 0] - o.at(.8)[0], end[:, 1] - o.at(.8)[1]) - .3 * self.W) for o in real], 0) / self.W; cost += 2 * g
        if shy:                                                             # stay so far from what shoots that a shot can be seen and dodged
            near = np.min([np.hypot(end[:, 0] - o.at(.8)[0], end[:, 1] - o.at(.8)[1]) for o in shy], 0); cost += self.p["dog_shy"] * np.clip(1 - near / (self.p["dog_room"] * self.foe_v), 0, 1)
        cost += .05 * (A == 0) - .04 * (WAYS[A] == np.array(self.push)).all(1); return int(A[cost.argmin()])
    def shoot(self, foes, way, t):
        """Where to point in each of the next six twentieths of a second: at the thing we are most likely to hit soon, where it will be when the shot gets there."""
        v = self.fly.fly(self.vel, np.array(self.push, float), 4); me = self.pos + sum(v) * SUB; w = self.fly.fly(v[-1], WAYS[way], 4); me = me + (w[0] + w[1]) * SUB; wait = STEP + .1; sv = self.shot_v or .5 * self.W; best = None
        for o in foes:
            q = wait
            for _ in range(4): x, y = o.at(q); q = wait + np.hypot(x - me[0], y - me[1]) / sv
            x, y = o.at(q)
            if not self.on_screen(x - self.pan[0] * STEP, y - self.pan[1] * STEP): continue
            f = q - wait; o.sent = [s for s in o.sent if s > t - .1]; err = .008 * self.W + (.12 * self.W if o.age < 3 else .02 * self.W if o.lane is not None else .02 * self.W + .25 * np.hypot(o.ax, o.ay)) * f; p = min(1, .5 * min(o.w, o.h) / err)
            d = me - (o.x, o.y); gap = max(1.0, np.hypot(*d) - .5 * min(o.w, o.h) - .5 * (self.size or .04 * self.W)); soon = gap / max(.02 * self.W, (d @ (o.vx, o.vy)) / max(1.0, np.hypot(*d)))      # seconds until it is upon us
            worth = o.foe ** 2 * p * (1 + 1.5 * np.exp(-soon / .7)) / (.35 + f) * (1.25 if o is self.target else 1) * (3 if o.age > 4 and o.kind.hits + o.kind.passes < 1 else 1) / (1 + .25 * len(o.sent))
            if best is None or worth > best[0]: best = (worth, o, (x, y), f)
        if best is None: self.target = None; return [np.array(self.aim) if self.aim is not None else self.cam + (self.W * .75, self.H / 2)] * 6
        _, o, _, f = best; self.target = o; o.sent.append(t + wait + f); at = self.pos + sum(v) * SUB; out = []; w = self.fly.fly(v[-1], WAYS[way], 6)
        for i in range(6):                                                 # we fly on while the button is held, so each twentieth of a second has its own aim
            gun = at + w[i] * SUB / 2; at = at + w[i] * SUB; now = STEP + (i + .5) * SUB; q = now + f
            for _ in range(3): x, y = o.at(q); q = now + np.hypot(x - gun[0], y - gun[1]) / sv
            d = np.array((float(x), float(y))) - gun; out.append(gun + d * max(1, .12 * self.W / max(1, np.linalg.norm(d))))
        return out

class Blob: pass
class Shot: pass
