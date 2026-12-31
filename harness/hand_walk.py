"""Walking: four directions, with or without a button. For any game where we steer a figure over a field, a maze or a map.

Nothing here knows a particular game. finder.py says where we are. The picture is cut into squares as big as our figure, and squares that look alike are
one kind. What a kind is worth is learned by stepping on it: could we get in, did points come, did the game end. Then we go where most is to be had for
the way there: known good things first, then things we have never touched, then places we have not been. Things that move are kept away from, or shot at
if there is something to shoot with."""
import heapq, math
import cv2, numpy as np
import finder
from skills import Wander
VEC = finder.VEC; WAYS = ("right", "down", "left", "up"); BACK = {"left": "right", "right": "left", "up": "down", "down": "up"}

class Kinds:
    """Squares of the picture that look alike, and what became of us on them."""
    MOST = 90
    def __init__(self): self.looks = np.zeros((0, 48), np.float32); self.seen = np.zeros(0); self.into, self.bump, self.won, self.died = {}, {}, {}, {}
    def sort(self, V):
        """The number of the kind of every row of V."""
        out = np.full(len(V), -1); far = np.full(len(V), 1e9, np.float32)
        if len(self.looks): D = (V ** 2).sum(1)[:, None] + (self.looks ** 2).sum(1)[None] - 2 * V @ self.looks.T; out = D.argmin(1); far = D[np.arange(len(V)), out]
        new = np.flatnonzero(far > 48 * 20 ** 2)
        for _ in range(10):
            if not len(new) or len(self.looks) >= self.MOST: break
            v = V[new[len(new) // 2]]; self.looks = np.vstack([self.looks, v]); self.seen = np.append(self.seen, 0.); d = ((V[new] - v) ** 2).sum(1); hit = d < 48 * 20 ** 2; out[new[hit]] = len(self.looks) - 1; new = new[~hit]
        if len(new): out[new] = -1
        n = np.bincount(out[out >= 0], minlength=len(self.looks)); self.seen = .97 * self.seen + .03 * n / max(1, len(V)); return out
    def note(self, what, k, v=1.):
        if k is not None and k >= 0: what[k] = what.get(k, 0) + v

class Hand(Wander):
    name = "walk"
    def __init__(self, a):
        super().__init__(a); self.find = finder.Finder(a.eye); self.kinds = Kinds(); self.active = all(self.b.dirs.get(w) for w in WAYS); self.fresh_start(); self.shift = np.zeros(2); self.beat = {False: [1., 2.], True: [1., 2.]}; self.steps_seen = []; self.harm = {}
        b = self.b; self.shot = b.fire or (b.act if b.act and b.act not in b.start and not str(b.act).isdigit() else None); self.wary = b.has(r"\bavoid|\bdodge|\bghosts?\b|\benem|\bmonster|\bguards?\b|\bchas|\bsurviv|\btouch(?:es|ing)?\b.{0,40}\b(?:ends|kills|dead)|\bzombie|\battack"); self.shoots = bool(b.fire); self.survive = b.has(r"\bdodge|\bsurviv|\bas long as\b|\bstay alive\b"); self.shots, self.dry, self.line = 0, {}, None
    def fresh_start(self): self.been, self.walls, self.track, self.maps, self.stuck, self.escape, self.probe_i, self.me_at, self.anchor, self.gone = {}, {}, [], [], 0, 0, 0, None, None, 0; self.cmd = (None, (0, 0)); self.vain, self.want, self.tries_left = {}, None, 0
    def game_over(self):
        """What was just ahead of us, and what moved close by, is to blame."""
        if self.active and self.me_at is not None and self.maps:
            w = self.cmd[0]
            if w: self.kinds.note(self.kinds.died, self.kind_at(self.me_at + np.array(VEC[w]) * self.cell, 2))
            for look, d in self.close: self.harm[look] = self.harm.get(look, 0) + 1
        self.find.forget(); self.fresh_start(); super().game_over()
    close = (); pause = -9.0
    def do(self):
        if not self.active: return super().do()
        at = self.find.look(finder.pushed(self.a)); f = self.find; e = self.eye; self.shift += np.array(f.scroll) / e.k      # how far the world has moved over the screen
        self.me.pos = at[:2] if at else None; m = f.moved
        if at and f.sure and m[0] * f.eff[0] + m[1] * f.eff[1] > 0: self.held = e.t
        self.settled = at is not None and f.sure and e.t - self.held < 4                            # nothing has obeyed for a while: let others look whether this is still the game
        if e.change > .3: self.pause = e.t + .7                                                     # another page: hands off until we know what it is
        if e.t < self.pause: self.why = "another page: waiting"; self.cmd = (None, (0, 0)); self.push = (0, 0); return self.prog().hold((), 200)
        if at is None: self.gone += 1; return self.search()
        self.gone = 0; p = self.walk(np.array(at[:2]) / e.k, max(6., (at[2] + at[3]) / 2 / e.k)); self.why += " @%d,%d" % at[:2]; return p

    # -- we do not know who we are: push one way after another and see what obeys
    def search(self):
        self.probe_i += 1; n = self.probe_i; r = self.rng
        if n % 3 == 1 or not getattr(self, "way", None): self.way = r.choice([w for w in WAYS if w != getattr(self, "way", None)])
        self.why = "who am I? pushing " + self.way; self.cmd = (self.way, (0, 0)); self.push = VEC[self.way]; p = self.prog(); keys = [self.b.dirs[self.way]] + ([self.shot] if self.shot and n % 10 == 9 else [])
        return p.hold(keys, 100).hold((), 100) if n // 3 % 3 == 2 else p.hold(keys, 400)

    # -- the squares around us
    def grid(self, me):
        """Cuts the picture into squares of our size. Across our way they line up with us, along it with the place where we last stopped or turned."""
        c = self.cell; img = self.eye.img; H, W = img.shape[:2]; ax, ay = self.anchor + self.shift; x0, y0 = ax % c - c / 2 - (c if ax % c > c / 2 else 0) + (0 if ax % c > c / 2 else 0), ay % c - c / 2 - (c if ay % c > c / 2 else 0)
        nx, ny = int(math.ceil((W - x0) / c)), int(math.ceil((H - y0) / c)); M = np.float32([[c / 4, 0, x0 + c / 8], [0, c / 4, y0 + c / 8]]); k = max(1, int(round(c / 4)))
        small = cv2.warpAffine(cv2.blur(img, (k, k)), M, (nx * 4, ny * 4), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        V = small.reshape(ny, 4, nx, 4, 3).transpose(0, 2, 1, 3, 4).reshape(ny * nx, 48); K = self.kinds.sort(V).reshape(ny, nx); return K, x0, y0
    def kind_at(self, p, ago=0):
        """What stood at this place of the picture, some looks ago."""
        if not self.maps: return None
        K, x0, y0, c, shift = self.maps[max(0, len(self.maps) - 1 - ago)]; x, y = np.array(p) - self.shift + shift; i, j = int((y - y0) // c), int((x - x0) // c); return int(K[i, j]) if 0 <= i < K.shape[0] and 0 <= j < K.shape[1] else None
    def spot(self, p): q = (np.array(p) - self.shift - self.anchor0) / self.cell; return int(round(q[0])), int(round(q[1]))

    def walk(self, me, size):
        f, e, b, t = self.find, self.eye, self.b, self.eye.t; went = np.array(f.moved) / e.k; way, planned = self.cmd; dist = float(np.hypot(*went)); H, W = e.gray.shape
        # how big is a step?
        if dist > 2: self.steps_seen = self.steps_seen[-20:] + [dist]
        s = float(np.median(self.steps_seen)) if len(self.steps_seen) > 3 else 0; want = s if 1.15 * size < s < 2.2 * size and np.std(self.steps_seen) < .15 * s else size; want = max(7., want)
        if not hasattr(self, "cell") or abs(want - self.cell) > .3 * self.cell: self.cell = want; self.been, self.walls, self.maps, self.anchor = {}, {}, [], None
        c = self.cell
        if self.anchor is None: self.anchor = me - self.shift; self.anchor0 = self.anchor.copy()
        world = me - self.shift
        if abs(went[0]) < 1: self.anchor[0] = world[0]
        if abs(went[1]) < 1: self.anchor[1] = world[1]
        old = self.me_at; self.me_at = me; K, x0, y0 = self.grid(me); self.maps = self.maps[-4:] + [(K, x0, y0, c, self.shift.copy())]; ks = self.kinds; ny, nx = K.shape; mi, mj = min(ny - 1, max(0, int((me[1] - y0) // c))), min(nx - 1, max(0, int((me[0] - x0) // c)))
        # what did the last step teach us?
        here = self.spot(me); n, _ = self.been.get(here, (0, 0)); self.been[here] = (n + (not self.track or self.track[-1] != here), t); entered = not self.track or self.track[-1] != here
        if entered:
            self.track = self.track[-30:] + [here]; k = self.kind_at(me, 2 if dist < c else 3); ks.note(ks.into, k); self.steps_on = getattr(self, "steps_on", [])[-2:] + [k]
        if self.got > 0 and self.a.watcher.sure:
            for k in getattr(self, "steps_on", [])[-2:]: ks.note(ks.won, k)
            self.steps_on = []
        before = getattr(self, "way_before", None)                                                   # what we see now came from the choice before the last one
        if before:
            tapped = self.tapped_before; q = self.beat[tapped]; free = dist > .12 * c; self.stuck = 0 if free else self.stuck + 1
            if self.gone == 0: q[0] = .97 * q[0] + free; q[1] = .97 * q[1] + 1
            if self.stuck == 2: self.walls[(here, before)] = t; ks.note(ks.bump, self.kind_at(me + np.array(VEC[before]) * c, 1))
            elif free and entered: self.walls.pop((self.track[-2] if len(self.track) > 1 else here, before), None)
        self.way_before, self.tapped_before = way, getattr(self, "tapped", False)
        foes = self.movers(me, size); self.close = [(q[4], q[5]) for q in foes if q[5] < 3 * size]
        if self.stuck > 7: self.escape, self.stuck = 4, 0
        if self.escape > 0: self.escape -= 1; w = self.way if getattr(self, "way", None) and self.escape != 3 else self.rng.choice([w for w in WAYS if w != way]); self.way = w; self.why = "stuck: trying " + w; return self.go(w, c, 3)
        shot = self.aim(me, size, foes)
        if shot: return shot
        # where will we be when this reply lands?
        si, sj = mi, mj
        if way and self.stuck == 0 and dist > .12 * c:
            ahead = me + np.array(VEC[way]) * min(dist, 2 * c); si, sj = min(ny - 1, max(0, int((ahead[1] - y0) // c))), min(nx - 1, max(0, int((ahead[0] - x0) // c)))
        w, far, goal = self.plan_way(K, x0, y0, si, sj, mi, mj, foes, t)
        if w is None: w = self.rng.choice(WAYS); self.why = "nowhere to go: " + w; return self.go(w, c, 1)
        self.why = f"{goal} {w} for {far}, size {c:.0f}, {len(foes)} moving"; return self.go(w, c, far)

    def go(self, w, c, far):
        """One reply: hold the key, or tap it where one press is one step."""
        d = self.b.dirs; p = self.prog(); hold, tap = (q[0] / q[1] for q in (self.beat[False], self.beat[True])); self.n_go = getattr(self, "n_go", 0) + 1
        taps = tap + .15 * bool(self.steps) > hold + .1 or self.n_go % 23 == 5
        self.tapped = taps; self.cmd = (w, VEC[w]); self.push = VEC[w]; self.way = w
        if taps: return p.hold(d[w], 100).hold((), 100)
        speed = self.find.pace / self.eye.k * .2
        if far <= 1 and speed > 1.6 * c: return p.hold(d[w], max(50, 50 * round(4 * c / speed))).hold((), 100)      # we are fast: one square takes less than a reply
        return p.hold(d[w], 400)

    # -- things that move
    def movers(self, me, size):
        """[(x, y, vx, vy, look, how far)] of what moves by itself, in pixels of the small picture and pixels a look."""
        out = []; f = self.find
        for t in f.things:
            if t is f.me or t.idle > 2 or t.gone or t.go is None or max(t.w, t.h) < .35 * size or max(t.w, t.h) > 6 * size: continue
            v = np.array(t.go); far = math.hypot(t.x - me[0], t.y - me[1])
            if far < .6 * size or np.hypot(*v) < .5: continue
            c = self.eye.img[min(self.eye.img.shape[0] - 1, int(t.y)), min(self.eye.img.shape[1] - 1, int(t.x))]; out.append((t.x, t.y, float(v[0]), float(v[1]), tuple(int(z) // 64 for z in c), far))
        return out
    def aim(self, me, size, foes):
        """Something in line with us, and we have a shot: turn to it and fire."""
        if not self.shoots or not foes: return None
        t = self.eye.t; best = None
        for x, y, vx, vy, look, far in foes:
            dx, dy = x + vx - me[0], y + vy - me[1]
            for w, a, o in (("right", dx, dy), ("left", -dx, dy), ("down", dy, dx), ("up", -dy, dx)):
                if a > .5 * size and abs(o) < .9 * size and a < .5 * self.eye.img.shape[1] and (best is None or a < best[0]): best = (a, w)
        if not best or t < self.dry.get(best[1], -1): return None
        self.shots = self.shots + 1 if self.line == best[1] and self.got <= 0 else 1; self.line = best[1]
        if self.shots > 14: self.dry[best[1]] = t + 8; return None                                  # it does no good
        self.why = f"shooting {best[1]}"; w = best[1]; self.cmd = (w, VEC[w]); self.push = VEC[w]; self.tapped = False; self.way = w
        return self.prog().hold(self.b.dirs[w], 50).hold([self.b.dirs[w], self.b.fire], 50).hold(self.b.fire, 100)

    # -- where to go
    def worth_of(self, k, share):
        """(cost of a step on this kind, worth of getting there)."""
        ks = self.kinds; i, u, won, died = ks.into.get(k, 0), ks.bump.get(k, 0), ks.won.get(k, 0), ks.died.get(k, 0); cost = 1.4 if not i else 1.
        if u: cost += 14 * u / (u + 2.5 * i)
        if died: cost += 30 * died / (died + .15 * i + .5)
        c = ks.looks[k].reshape(16, 3).mean(0); name = self.shade_of(c); good = min(1., won / (i + .5)) if i else 0.
        if self.b.likes and name in self.b.likes and name not in self.b.shuns: good = max(good, .6 if i < 3 else 0)
        if name in self.b.shuns and not won and share < .4: cost += 12
        if not i and share < .03 and not died: good = max(good, .22 / (1 + u))
        return cost, min(1.5, good)
    def shade_of(self, c):
        class O: pass
        o = O(); o.color = tuple(int(v) for v in c); return self.shade(o)
    def plan_way(self, K, x0, y0, si, sj, mi, mj, foes, t):
        ny, nx = K.shape; c = self.cell; n = len(self.kinds.looks); share = np.bincount(K[K >= 0], minlength=n) / K.size; table = [self.worth_of(k, share[k]) for k in range(n)] + [(1.6, .05)]
        cost = np.array([q[0] for q in table])[K]; worth = np.array([q[1] for q in table])[K]; ii, jj = np.mgrid[:ny, :nx]
        for x, y, vx, vy, look, far in foes:                                                         # keep away from what moves, most of all from where it is going
            bad = self.harm.get(look, 0) + (1.0 if self.wary else .3); X, Y = x + 1.5 * vx, y + 1.5 * vy; r = np.minimum(np.hypot(jj + .5 - (X - x0) / c, ii + .5 - (Y - y0) / c), np.hypot(jj + .5 - (x - x0) / c, ii + .5 - (y - y0) / c)); cost = cost + min(3, bad) * 10 * np.maximum(0, 1 - r / 3.5) ** 1.5; worth = worth - (r < 1.5) * .2
        for x, y, w, h in self.a.watcher.boxes(): a, b_ = int((y / self.eye.k - y0) // c), int((x / self.eye.k - x0) // c); worth[max(0, a - 1):a + 2, max(0, b_ - 2):b_ + 3] = 0      # words are no things
        ox, oy = self.spot((x0 + c * (mj + .5), y0 + c * (mi + .5))); ox -= mj; oy -= mi
        for (a, b_), (_, when) in self.been.items():
            i, j = b_ - oy, a - ox
            if 0 <= i < ny and 0 <= j < nx: worth[i, j] = min(worth[i, j], worth[i, j] * min(1, (t - when) / 12) + .05 * min(1, (t - when) / 30))
        fresh = np.ones((ny, nx), bool)
        for a, b_ in self.been:
            i, j = b_ - oy, a - ox
            if 0 <= i < ny and 0 <= j < nx: fresh[i, j] = False
        if self.survive:                                                                             # staying alive: away from the edges, no need to see everything
            u, v = (jj + .5) * c / self.eye.img.shape[1] + x0 / self.eye.img.shape[1] - .5, (ii + .5) * c / self.eye.img.shape[0] + y0 / self.eye.img.shape[0] - .5; edge = np.maximum(np.abs(u), np.abs(v)); worth = worth + .1 * (1 - 2 * edge); cost = cost + 25 * np.maximum(0, edge - .3)
        else: worth = worth + .07 * fresh
        shut = {(b_ - oy, a - ox, w) for ((a, b_), w), when in self.walls.items() if t - when < 20}
        if K[mi, mj] >= 0: worth[K == K[mi, mj]] = 0                                                 # looks like ourselves
        for (a, b_), when in list(self.vain.items()):
            i, j = b_ - oy, a - ox
            if t - when > 25: del self.vain[(a, b_)]
            elif 0 <= i < ny and 0 <= j < nx: worth[max(0, i - 1):i + 2, max(0, j - 1):j + 2] = 0
        cost = np.maximum(.5, cost); C = cost.tolist(); G = worth.tolist(); D = {(si, sj): (0., None, 0)}; heap = [(0., si, sj)]; best = (0, None); done = set(); back = self.cmd[0]
        while heap and len(done) < 1500:
            d, i, j = heapq.heappop(heap)
            if (i, j) in done: continue
            done.add((i, j)); first, n_ = D[(i, j)][1:]
            if first and G[i][j] > 0:
                u = G[i][j] / (d + 3)
                if u > best[0]: best = (u, (i, j))
            if d > 70: break
            for w in WAYS:
                a, b_ = i + VEC[w][1], j + VEC[w][0]
                if not (0 <= a < ny and 0 <= b_ < nx) or (a, b_) in done: continue
                q = d + C[a][b_] + (25 if (i, j, w) in shut else 0) + (.4 if not first and w != back else 0)
                if (a, b_) not in D or q < D[(a, b_)][0]: D[(a, b_)] = (q, first or w, (n_ + 1 if (first or w) == w and n_ >= 0 else -abs(n_)) if first else 1); heapq.heappush(heap, (q, a, b_))
        if not best[1]: return None, 0, ""
        i, j = best[1]; first, n_ = D[(i, j)][1:]; spot = (j + ox, i + oy); far = abs(i - si) + abs(j - sj)
        if spot == self.want: self.tries_left -= 1
        else: self.want = spot; self.tries_left = 12 + 3 * far
        if self.tries_left < 0: self.vain[spot] = t; self.want = None                               # long on the way and not there: leave it for a while
        self.goal = (x0 + c * (j + .5), y0 + c * (i + .5)); return first, abs(n_), "to %+d,%+d worth %.2f" % (j - sj, i - si, G[i][j])
    def marks(self): return [(*self.me.pos, (0, 0, 255))] if self.me.pos else []
