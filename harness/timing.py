"""Games about pressing at the right moment. Something swings or slides by itself: learn what it looks like, measure its path and
period, work out where it will be when a press lands, and press when that is over the target."""
import cv2, numpy as np
from skills import Skill

def edges(img, s):
    """Outline picture at 1/s size. Outlines stay the same when a thing changes colour or passes in front of something else."""
    g = cv2.cvtColor(cv2.resize(img, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) if s > 1 else img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(np.minimum(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)), 200), (3, 3), 0)

def peak(r):
    """The best match and its place, to a fraction of a pixel."""
    v = float(r.max()); i, j = np.unravel_index(r.argmax(), r.shape); d = []
    for a, k, n in ((r[:, j], i, r.shape[0]), (r[i], j, r.shape[1])):
        q = a[k - 1] + a[k + 1] - 2 * v if 0 < k < n - 1 else 0; d.append(float(.5 * (a[k - 1] - a[k + 1]) / q) if q < 0 else 0.)
    return v, j, i, d[1], d[0]

class Look:
    """What the moving thing looks like, learned from a few sightings, so that it and its copies can be found anywhere."""
    def __init__(self): self.t = self.first = None; self.seen = []; self.past = []; self.f1 = None; self.olds = []
    def small(self, eye): return max(1, round(eye.img.shape[1] / 240))
    def learn(self, eye, f, s):
        g = cv2.resize(eye.gray, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_AREA)
        if self.first is None:                                            # first guess: what differs from the usual picture, if it moves about
            self.past = [q for q in self.past if q.shape == g.shape and eye.change < .15][-8:] + [g]      # start again when the whole picture moves
            if len(self.past) < 3: self.box = None
            elif self.wide(f): self.f1 = f; return
            if len(self.past) < 6: self.olds = []; self.f1 = f; return
            m = (np.abs(g.astype(np.int16) - np.median(np.stack(self.past), 0)) > 18).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            H, W = g.shape; n, _, st, _ = cv2.connectedComponentsWithStats(m); now = [tuple(int(v) for v in q[:4]) for q in st[1:] if .008 * W < q[2] < .5 * W and .01 * H < q[3] < .45 * H and max(q[2], q[3]) > .08 * W and q[4] > .0004 * W * H]
            self.old = [o for q in self.olds for o in q]      # the last three pictures: a cloud drifts too slowly to count
            near = [(b[2] * b[3] * (abs(b[0] - o[0]) + abs(b[1] - o[1])), b) for b in now for o in self.old if abs(b[2] - o[2]) < 4 + .3 * o[2] and abs(b[3] - o[3]) < 4 + .5 * o[3] and b[2] * b[3] < 1.2 * o[2] * o[3] and abs(b[0] - o[0]) + abs(b[1] - o[1]) > .05 * W]
            self.olds = ([now] + self.olds)[:3]
            if near: _, (x, y, w, h) = max(near); self.first = f[y:y + h, x:x + w].copy(); self.seen = []
            self.f1 = f; return
        h, w = self.first.shape; r = cv2.matchTemplate(f, self.first, cv2.TM_CCOEFF_NORMED); v, j, i, _, _ = peak(r)
        if self.seen and abs(j - self.seen[-1][1]) + abs(i - self.seen[-1][2]) < 2: r[max(0, i - h // 2):i + h // 2 + 1, max(0, j - w // 2):j + w // 2 + 1] = -1; v, j, i, _, _ = peak(r)      # one that stays put is a copy, not the moving one
        a, b = 2 + h // 4, 2 + w // 4; self.seen.append((v, j, i, cv2.copyMakeBorder(f, a, a, b, b, cv2.BORDER_CONSTANT, value=0)[i:i + h + 2 * a, j:j + w + 2 * b].copy()))      # with a margin, in case the first guess was too small
        good = [q for q in self.seen if q[0] > .5]
        if len(self.seen) >= 14 or len(self.seen) == 4 and len(good) < 2: self.first = None; self.past = []; return
        if len(good) < 5 or max(q[1] for q in good) - min(q[1] for q in good) + max(q[2] for q in good) - min(q[2] for q in good) < max(.3 * w, .1 * min(f.shape)): return
        P = np.stack([q[3] for q in good]); m = P.mean(0); keep = (m > 35) & (P.std(0) < .5 * m)                # only what looks the same every time belongs to it
        cols, rows = np.flatnonzero(keep.sum(0) > .12 * h), np.flatnonzero(keep.sum(1) > .12 * w)
        if len(cols) < 4 or len(rows) < 3: self.first = None; self.past = []; return
        look = (m * keep)[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].astype(np.float32)
        fits = sorted(float(cv2.matchTemplate(q, look, cv2.TM_CCOEFF_NORMED).max()) for q in P); self.t = look if fits[len(fits) // 4] > .72 else None      # it has to look like that nearly every time
        self.first = None; self.past = []; self.seen = []
    def wide(self, f):
        """A long or slow thing hides the background behind it for too long. It lights up at both ends when two pictures are compared:
        where two such stretches in a row overlap is where it was in between."""
        ends = []
        for a, b in ((-3, -2), (-2, -1)):
            m = cv2.morphologyEx((cv2.absdiff(self.past[a], self.past[b]) > 18).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); _, _, st, _ = cv2.connectedComponentsWithStats(m); rows = []
            for x, y, w, h, n in sorted((q.tolist() for q in st[1:]), key=lambda q: -q[4])[:12]:
                if n < 8: continue
                for r in rows:
                    if min(y + h, r[3]) - max(y, r[1]) > .7 * max(h, r[3] - r[1]): r[0], r[2] = min(r[0], x), max(r[2], x + w); break
                else: rows.append([x, y, x + w, y + h])
            ends.append(rows)
        W, H = f.shape[1], f.shape[0]; best = None
        for a in ends[0]:
            for b in ends[1]:
                if min(a[3], b[3]) - max(a[1], b[1]) < .7 * max(a[3] - a[1], b[3] - b[1]) or abs(a[0] - b[0]) < 2 and abs(a[2] - b[2]) < 2: continue
                x, y, X, Y = max(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])
                if .03 * W < X - x < .6 * W and .01 * H < Y - y < .45 * H and (best is None or (X - x) * (Y - y) > best[0]): best = ((X - x) * (Y - y), x, y, X, Y)
        old, self.box = self.box, best and best[1:]
        if best and old and abs((X := best[3]) - (x := best[1]) - old[2] + old[0]) < 3 + .06 * (X - x) and abs(best[4] - best[2] - old[3] + old[1]) < 3 and abs(x - old[0]) > .02 * W:      # the same size twice, somewhere else
            _, x, y, X, Y = best; self.first = self.f1[max(0, y - 2):Y + 2, max(0, x - 2):X + 2].copy(); self.seen = []; return True
    def find(self, eye):
        """Every copy on screen, best first: (likeness, x, y) in screen pixels."""
        s = self.small(eye); f = edges(eye.img, s); k = s * eye.k
        if self.t is None: self.learn(eye, f, s)
        if self.t is None or f.shape[0] <= self.t.shape[0] or f.shape[1] <= self.t.shape[1]: return []
        h, w = self.t.shape; self.w, self.h = w * k, h * k; side = w // 2; out = []
        r = cv2.matchTemplate(cv2.copyMakeBorder(f, 0, 0, side, side, cv2.BORDER_CONSTANT, value=0), self.t, cv2.TM_CCOEFF_NORMED)      # it may be half off the screen
        for _ in range(7):
            v, j, i, dx, dy = peak(r)
            if v < .42: break
            out.append((v, (j + dx + w / 2 - side) * k, (i + dy + h / 2) * k)); r[max(0, i - int(.7 * h)):i + int(.7 * h) + 1, max(0, j - int(.7 * w)):j + int(.7 * w) + 1] = -1
        return out

class Path:
    """A back-and-forth movement, fitted to (time, place) samples: smooth like a pendulum, or steady with sharp turns."""
    def __init__(self): self.w = self.kind = self.arc = None; self.P = []
    def learn(self, S):
        """Something on a rope moves along a circle. Knowing the circle, its angle swings evenly even when it swings wide."""
        self.P = (self.P + [q[1:3] for q in S])[-160:]; Q = np.array(self.P); self.arc = None
        for _ in range(5):
            if len(Q) < 12 or np.ptp(Q[:, 1]) < 6: return
            m = Q.mean(0); D = Q - m; (a, b, c), *_ = np.linalg.lstsq(np.column_stack([2 * D, np.ones(len(D))]), (D ** 2).sum(1), rcond=None); R = (c + a * a + b * b) ** .5; r = np.abs(np.hypot(D[:, 0] - a, D[:, 1] - b) - R); ok = r < max(2., 2 * np.median(r)); Q = Q[ok]
        if R > .6 * np.ptp(Q[:, 0]) and np.median(r) < .012 * R: self.arc = (float(m[0] + a), float(R))
    def swing(self, T, X):
        """Fit the angle on the known circle. Few pictures are enough, also when it is out of sight half of the time."""
        c, R = self.arc; Z = (X - c) / R; ok = np.abs(Z) < .97; T, A = T[ok], np.arcsin(Z[ok]); n = len(T); best = None
        if n < 4: return None
        for W in ([np.linspace(.88 * self.w, 1.12 * self.w, 41)] if self.w else []) + ([np.arange(max(.8, 2.2 / -T[0]), 14, .3 / max(-T[0], 1.2))] if n > 6 else []):
            for lap in range(3):
                M = np.stack([np.sin(W[:, None] * T), np.cos(W[:, None] * T)], 2); G = np.linalg.solve(M.transpose(0, 2, 1) @ M + np.eye(2) * 1e-3, (M.transpose(0, 2, 1) @ A)[..., None]); E = ((M @ G)[..., 0] - A) ** 2; E = (E * np.cos(A) ** 2).sum(1); i = int(E.argmin())
                if lap < 2: d = W[1] - W[0]; W = np.linspace(max(.3, W[i] - d), W[i] + d, 13)
            w, (p, q) = float(W[i]), G[i, :, 0]; e = float((E[i] / max(1, n - 2)) ** .5) * R
            if best is None or e < .7 * best[0]: best = (e, w, lambda t, w=w, p=p, q=q: c + R * np.sin(np.clip(p * np.sin(w * t) + q * np.cos(w * t), -1.57, 1.57)))
            if e < 3: break
        return best
    def fit(self, S):
        """Returns (place at a time, middle, half the swing, error) or None."""
        T = np.array([q[0] for q in S]); X = np.array([q[1] for q in S]); t0 = T[-1]; T = T - t0; n = len(S)
        if self.arc and n > 3 and (got := self.swing(T, X)) and got[0] < .01 * self.arc[1] + 1:
            e, self.w, f = got; self.kind = None; V = f(np.linspace(-6.3 / self.w, 0, 60)); return (lambda q: float(f(np.array([q - t0]))[0])), float(V.min() + V.max()) / 2, float(np.ptp(V)) / 2, e
        if n < 6: return None
        span = -T[0]; amp0 = (X.max() - X.min()) / 2
        if amp0 < 1: return (lambda q: float(X.mean())), float(X.mean()), 0., 0.
        best = None; wide = np.arange(max(.8, 2.2 / span), 14, .35 / max(span, 1.2)); known = self.w if self.kind else None
        for kind, need in sorted((("smooth", 6), ("smooth3", 9), ("sharp", 7)), key=lambda q: q[0] != self.kind):
            if n < need: continue
            near = known and kind == self.kind; W = np.linspace(.9 * known, 1.1 * known, 21) if near else wide      # usually as fast as last time
            ph = np.arange(0, 2 * np.pi, np.pi / 24)
            for lap in range(3):
                r = self.score(kind, W, T, X, ph); i = int(r[0].argmin())
                if near and not lap and (r[0][i] / n) ** .5 > .06 * amp0: W = wide; r = self.score(kind, W, T, X, ph); i = int(r[0].argmin())
                if lap < 2:
                    d = W[1] - W[0]; W = np.linspace(max(.3, W[i] - d), W[i] + d, 13)
                    if r[2] is not None: d = ph[1] - ph[0]; ph = r[2][i] + np.linspace(-d, d, 17)
            e = (float(r[0][i]) / max(1, n - need + 1)) ** .5
            if best is None or e < .8 * best[0]: best = (e, kind, float(W[i]), r[1](i))
            if near and e < .003 * amp0 + .4: break
        if best is None: return None
        e, kind, w, f = best; self.w = w; self.kind = kind if e < .1 * amp0 else None; q = np.linspace(-6.3 / w, 0, 60); V = f(q); lo, hi = float(V.min()), float(V.max())
        return (lambda q: float(f(np.array([q - t0]))[0])), (lo + hi) / 2, (hi - lo) / 2, e
    def score(self, kind, W, T, X, ph):
        """Sum of squared errors for every speed in W, and how to get the curve of one of them."""
        n = len(T)
        if kind != "sharp":
            ks = (1,) if kind == "smooth" else (1, 3); cols = lambda w, q: [np.ones(np.broadcast(w, q).shape)] + [g(k * w * q) for k in ks for g in (np.sin, np.cos)]
            M = np.stack(cols(W[:, None], T[None, :]), 2); A = M.transpose(0, 2, 1) @ M; reg = np.diag([1e-6] + [1e-3 * n] * 2 + [.02 * n] * (2 * len(ks) - 2)); C = np.linalg.solve(A + reg, (M.transpose(0, 2, 1) @ X)[..., None])
            E = ((M @ C)[..., 0] - X) ** 2; return E.sum(1), lambda i: (lambda q, w=W[i], c=C[i, :, 0]: np.stack(cols(w, q), -1) @ c), None
        tri = lambda a: np.arcsin(np.clip(np.sin(a), -1, 1)) * 2 / np.pi
        B = tri(W[:, None, None] * T[None, None, :] + ph[None, :, None]); mb, mx = B.mean(2, keepdims=True), X.mean(); v = ((B - mb) ** 2).sum(2) + 1e-6; a = ((B - mb) * (X - mx)).sum(2) / v; E = ((a[..., None] * (B - mb) + mx - X) ** 2).sum(2); j = E.argmin(1)
        return E.min(1), lambda i: (lambda q, w=W[i], p=ph[j[i]], a=a[i, j[i]], c=mx - a[i, j[i]] * mb[i, j[i], 0]: a * tri(w * q + p) + c), ph[j]

class Swing(Skill):
    """Something swings by itself and we only choose the moment. The target is the last copy that landed; failing that, the middle."""
    name = "timing"
    def __init__(self, a):
        super().__init__(a); self.look, self.path, self.sway = Look(), Path(), Path(); self.S, self.G = [], []      # where it has been; where the target has been
        self.pressed = -9.; self.fly = None; self.fall = 1.0; self.falls = []; self.late = []; self.delay = 0.; self.low = None; self.why = ""; self.lost = False; self.moving = 0.; self.guess = None; self.bad = False; self.born = self.like = 0.; self.looks = 0; self.old = None; self.off = 99; self.wrong = 0; self.strip = []; self.since = None; self.after = None; self.idle = 0; self.good = 0.; self.tried = -9.; self.turn = 0; self.poor = 0; self.busy = self.fresh = 0.; self.right = 0
    def marks(self): return ([(self.S[-1][1], self.S[-1][2], (0, 0, 255))] if self.S else []) + ([(self.G[-1][1], self.G[-1][2], (0, 160, 0))] if self.G else [])
    def press(self, wait):
        p = self.prog(); b = self.b; at = (self.eye.W / 2, self.eye.H * .55); self.pressed = self.eye.t + .2 + wait; self.since = None; key = None if b.clicks_act or b.click_start else b.act or (b.start or ["Space"])[0]
        return p.hold((), 50 * round(wait * 20)).hold(key, 100).hold((), 50) if key else p.hold((), 50 * round(wait * 20), at).hold((), 100, at, "left").hold((), 50, at)
    def step(self):
        e, t = self.eye, self.eye.t; found = self.look.find(e) if e.change < .6 else []
        if e.change > .002: self.moving = t
        if e.change > .004: self.busy = t                                       # something big moves
        if (p := self.rescue(t)): return p
        if self.look.t is None: return self.blind()
        if t - max(self.S[-1][0] if self.S else 0, self.pressed, self.born) > 6 and t - self.moving < .5: self.low = None; self.forget(); return self.blind()      # it looks different now
        self.poor = 0 if found and found[0][0] > .7 else self.poor + 1
        if self.poor > 4 and not self.path.arc: self.poor = 0; self.low = None; self.forget(); self.old = None; return self.blind()      # a vague look fits everything
        w, h = self.look.w, self.look.h; self.watch(found, t, w, h); idle = t - max(self.pressed, self.S[-1][0] if self.S else -9)
        if t < self.pressed + .2: return None
        if len(self.S) < (4 if self.path.arc else 6):
            self.why = "waiting for the next one"
            if (idle > 4 or t - self.moving > 2.5) and t > self.pressed + 4: self.S = []; return self.press(0)
            return None
        fit = self.path.fit([(q[0], q[1]) for q in self.S])
        if fit is None: return None
        like = sorted(q[3] for q in self.S)[len(self.S) // 2]; self.like = max(like, self.like)
        if like < .9 * self.like and fit[3] > 2 + .03 * w and len(self.S) > 6 and self.looks < 60 and self.low is not None: self.looks += 1; self.why = "it changed shape"; self.forget(); return None      # trimmed or grown
        f, mid, amp, err = fit; self.bad = err > max(4., .12 * w, .06 * amp); self.wrong = self.wrong + 1 if self.bad else 0
        if self.wrong > 9: self.wrong = 0; self.path = Path(); self.low = None; self.forget(); self.old = None; return None      # it learned the look of something else
        X = [q[1] for q in self.S]; ends = (X[0], X[-1])
        if not self.good and self.S[-1][0] - self.S[0][0] > 1.5 and .1 * w < abs(X[-1] - X[0]) < .06 * self.eye.W * (self.S[-1][0] - self.S[0][0]) and (all(b > a - .5 for a, b in zip(X, X[1:])) or all(b < a + .5 for a, b in zip(X, X[1:]))): self.why = "only a cloud drifting by"; self.low = None; self.forget(); self.old = None; return None
        if not self.bad and err < .1 * w and self.idle < 2 and (min(X) < min(ends) - 2 or max(X) > max(ends) + 2): self.good = t      # it came back: a swing, not something drifting by
        self.off = off = 99 if not self.guess else abs(self.guess(t) - self.S[-1][1]) if self.S[-1][0] == t else self.off
        if self.S[-1][0] == t: self.right = self.right + 1 if self.guess and off < .08 * w + 3 else 0      # how often in a row we foresaw where it would be
        self.guess = f
        if err < .1 * w and amp > .2 * w: self.low = max(q[2] for q in self.S)                   # now we know where it swings
        self.wide = None; goal = self.goal(mid); self.since = self.S[0][0] if self.since is None else self.since; waited = t - self.since; tol = .05 * w + 2 if not self.looks else .015 * w + 1 + .4 * waited      # what overhangs is cut off: be exact
        if self.wide: tol = max(tol, .25 * self.wide[0])
        if amp < .2 * w:
            if waited < 2.5: return None
            self.why = "it hangs still"; self.forget(); self.old = None; return self.press(0)
        if self.falls and len(self.G) < 2 and waited < 9: self.why = "looking for the target"; return None
        lean = 0 if self.looks or self.wide or len(self.G) < 2 else max(-.025 * w, min(.025 * w, .03 * (mid - self.G[-1][1])))      # build back toward the middle, or the pile wanders off
        n = int(20 * min(3.5, 6.3 / self.path.w * 2)); cost = []
        for i in range(max(4, n)):
            q = t + .2 + .05 * i + self.delay; cost.append(abs(f(q) - goal(q + self.fall) - lean) + .002 * abs(f(q + .02) - f(q - .02)) / .04)
        i = int(np.argmin(cost[:4])); best = min(cost); slack = min(2.5, max(0, waited - 3) * .25); self.why = f"swing of {amp:.0f}px, off by {cost[i]:.0f}, fit {err:.1f}/{off:.0f}"
        sure = err < tol * (.5 + slack) and off < tol * (1.5 + slack) and self.right > 1 or waited > 14
        if sure and (cost[i] <= tol or waited > 6 and cost[i] <= best * 1.15 + 1 or waited > 12 and cost[i] < .3 * w):
            self.path.learn(self.S); q = t + .2 + .05 * i; self.fly = dict(x=f(q), v=(f(q + .02) - f(q - .02)) / .04, seen=[], goal=goal(q + self.fall), y=self.S[-1][2], rest=self.G[-1][1:] if self.G else None); self.S = []; self.guess = None; self.off = 99; self.right = 0; self.after = (f, q, 0); return self.press(.05 * i)
        return self.prog().hold((), 200, (e.W / 2, e.H * .55)) if self.b.mouse else None
    def rescue(self, t):
        """Nothing swings any more, or our presses change nothing: a menu or a game over. Try what looks like a button, one after the other."""
        if self.eye.change > .25 and t - max(self.tried, self.a.busy) < 2.5: turn, tried = self.turn, self.tried; self.__init__(self.a); self.turn, self.tried, self.fresh = turn, tried, t; return None      # another screen: start afresh
        if self.after:                                                         # did the last press do anything? If not, it swings on as before
            f, t0, n = self.after
            if t > t0 + 1: self.idle = self.idle + 1 if n > 1 else 0; self.after = None
            elif t > t0 + .3 and self.S and self.S[-1][0] > t - 1.5 * self.eye.dt: self.after = (f, t0, n + (abs(f(self.S[-1][0]) - self.S[-1][1]) < .1 * self.look.w))
        if self.idle < 2 and t - max(self.good, self.a.play_since, self.fresh) < (8 if self.good > self.fresh else 14 if self.a.watcher.mine is None or t - self.a.watcher.mine.seen > 2 else 30) or t - self.tried < 2.4: return None
        spots = self.eye.buttons()[:4] or [(self.eye.W / 2, self.eye.H / 2)]; x, y = spots[self.turn % len(spots)]; self.turn += 1; self.tried = t; self.why = "nothing to play with: trying a button"
        if self.turn % 4 == 0: self.good = t; self.idle = 0; self.forget(); self.old = None                      # and look afresh now and then
        p = self.prog().click(x, y); p.commit = True; return p
    def forget(self): self.old, self.look = self.look, Look(); self.S = []; self.like = 0.; self.born = self.eye.t
    def watch(self, found, t, w, h):
        """Which copy is the swinging one, which is falling, and which one is the target."""
        fly = self.fly; self.spots = [q for q in getattr(self, "spots", []) if q[0] > t - .7]
        still = lambda q: sum(abs(q[1] - x) + abs(q[2] - y) < 3 for _, x, y in self.spots) >= 2      # it was here the last few times too
        near = [q for q in found if q[0] > .5 and (self.low is None or q[2] < self.low + .5 * h)]; near = [q for q in near if q[0] > .75 * near[0][0]]; live = [q for q in near if not still(q)] or (near if self.low is not None else [])
        up = min(live, key=lambda q: q[2], default=None)
        if up: up = max((q for q in live if abs(q[1] - up[1]) < .4 * w and q[2] - up[2] < 1.6 * h), key=lambda q: q[0])      # its lower edge can look like a second one
        self.spots += [(t, x, y) for _, x, y in found]
        if fly and t > self.pressed:
            for v, x, y in found:                                        # the dropped one: below the swing, close to where we let go, going down
                last = fly["seen"][-1][2] if fly["seen"] else -9e9
                if abs(x - fly["x"]) < .5 * w and y > last + 1 and not (fly["rest"] and abs(x - fly["rest"][0]) + abs(y - fly["rest"][1]) < .3 * h) and (fly["seen"] or self.low is None or y < self.low + 3 * h): fly["seen"].append((t, x, y)); break
            if t > self.pressed + .1 and fly["seen"] and up and abs(up[1] - fly["seen"][-1][1]) < .3 * w and up[2] == fly["seen"][-1][2]: up = None
            if t > self.pressed + 1.8 or fly["seen"] and t - fly["seen"][-1][0] > .5: self.landed(fly)
        if up and t > self.pressed + .1 and not (self.fly and t < self.pressed + .3):
            if self.S and abs(up[1] - self.S[-1][1]) > 3000 * (t - self.S[-1][0]): self.S = []
            self.S = [q for q in self.S if t - q[0] < 8] + [(t, up[1], up[2], up[0])]
            if len(self.S) > 9 and self.bad: self.S = self.S[-6:]; self.bad = False
            y0 = int(up[2] / self.eye.k); self.strip = (self.strip + [self.eye.img[max(0, y0 - 2):y0 + 3].mean(0)])[-9:]
        rest = [q for q in found if self.low is not None and q[2] > self.low + .8 * h and not self.fly and sum(abs(q[1] - x) < .16 * w and abs(q[2] - y) < 3 for _, x, y in self.spots[:-len(found)]) >= 2]      # at rest, or swaying a little
        if rest:
            y = min(q[2] for q in rest); v, x, y = max(q for q in rest if q[2] < y + .75 * h)
            if self.G and (abs(y - self.G[-1][2]) > .1 * h or abs(x - self.G[-1][1]) > .3 * w): self.G = []
            self.G = [q for q in self.G if t - q[0] < 5] + [(t, x, y)]
        elif self.G and t - self.G[-1][0] > 3: self.G = []
    def landed(self, fly):
        self.fly = None
        if not fly["seen"]: return
        self.G = []; s = fly["seen"]
        T, Y = np.array([q[0] - self.pressed for q in s[:4]]), np.array([q[2] - fly["y"] for q in s[:4]]); end = fly["rest"][1] - self.look.h - fly["y"] if fly["rest"] else 0
        n = int((Y < end - 2).sum())                                      # how long it falls: carry its speeding up on to the top of the target
        if n >= 2:
            (a, b), *_ = np.linalg.lstsq(np.stack([T[:n], T[:n] ** 2], 1), Y[:n], rcond=None); D = a * a + 4 * b * end
            if D > 0 and abs(b) > 1: self.falls = (self.falls + [float(min(3., max(.1, (-a + D ** .5) / (2 * b))))])[-9:]; self.fall = sorted(self.falls)[len(self.falls) // 2]
        if abs(fly["v"]) > 60: self.late = (self.late + [(fly["v"], s[0][1] - fly["x"])])[-12:]; self.delay = self.delay if len(self.late) < 3 else max(-.06, min(.12, sum(a * b for a, b in self.late) / sum(a * a for a, _ in self.late)))
    def goal(self, mid):
        if len(self.G) >= 2:
            X = [q[1] for q in self.G]
            if len(X) >= 7 and max(X) - min(X) > 4:
                fit = self.sway.fit([(q[0], q[1]) for q in self.G])
                if fit and fit[3] < .3 * (max(X) - min(X)): return fit[0]
            m = float(np.median(X)); return lambda q: m
        self.wide = self.zone(); return lambda q: mid if self.wide is None else self.wide[1]
    def zone(self):
        """A marked stretch along the path, as on a meter: the narrowest one with something else on both sides. Gives its width and middle."""
        if len(self.strip) < 5: return None
        c = np.median(np.stack(self.strip), 0); k = self.eye.k; X = [q[1] / k for q in self.S]; lo, hi = int(max(0, min(X))), int(min(len(c), max(X) + 1)); L = hi - lo
        if L < 12: return None
        cut = [lo] + [x for x in range(lo + 2, hi - 2) if (d := np.abs(c[x + 1] - c[x - 2]).max()) > 40 and d >= max(np.abs(c[x + 1 + j] - c[x - 2 + j]).max() for j in (-1, 1) if 0 <= x - 2 + j and x + 1 + j < len(c))] + [hi]
        runs = [((b - a) * k, (a + b - 1) / 2 * k) for a, b in zip(cut[1:-1], cut[2:-1]) if .02 * L < b - a < .5 * L]
        return min(runs) if runs else None
    def blind(self):
        """It has not shown itself yet. The first one often hangs still, so press if nothing moves."""
        t = self.eye.t; self.why = "learning what moves"
        if self.old and t - self.moving < 1: self.pressed = max(self.pressed, t - 1)                      # we have played before: do not press blindly
        if self.old and self.old.t is not None and t - self.born > 5: self.look, self.old, self.born = self.old, None, t      # nothing better found
        if t - max(self.pressed, self.a.play_since) > (3 if t - self.moving > 1.5 else 6 if t - self.busy > 1.5 else 11): self.look = Look(); self.fresh, self.poked = self.fresh if getattr(self, "poked", False) else t, True; return self.press(0)                       # what moved before the press may be a hint, not the thing itself
        return None

class Grab(Skill):
    """We steer something along the top and then let it down: a claw, a crane, a hook. Learn which thing it is by moving it once, and
    whether clicking puts it there at once. Go where it reaches deepest with the most around it, wait until it hangs still, press."""
    name = "grab"
    def __init__(self, a):
        super().__init__(a); self.t0 = None; self.shape = self.jump = None; self.home = None; self.lo, self.hi = 0., 1e9; self.trial = None
        self.dropped = -9.; self.spots = []; self.tries = {}; self.away = None; self.pressed = -9.; self.mine = None; self.lost = False; self.ways = 0; self.moves = []; self.gone = None; self.steered = 0; self.want = 0.
    def marks(self): return [(self.mine[1], self.mine[2], (0, 0, 255))] if self.mine else []
    def view(self): g = cv2.resize(edges(self.eye.img, self.s), (48, 36), interpolation=cv2.INTER_AREA); return cv2.GaussianBlur(g, (5, 5), 0)
    def press(self, p): return p.tap(self.b.act or (self.b.start or ["Space"])[0], 100, 50)
    def step(self):
        e, t = self.eye, self.eye.t; self.s = max(1, round(e.img.shape[1] / 240)); v = self.view()
        if self.t0 is None: self.t0 = t; self.home = v
        like = float(cv2.matchTemplate(v, self.home, cv2.TM_CCOEFF_NORMED)[0, 0]); self.lost = False
        self.away = None if like > .6 else self.away or t
        if self.away and t - self.away > .5:                                 # another screen: results, a shop, game over. Move on
            self.why = f"between rounds ({like:.2f})"; self.trial = None; self.spots = []; self.tries = {}
            if t - self.away > 15: self.t0 = None; self.shape = None; self.away = None; self.lost = True; return None
            if e.news < .02 and t - self.pressed > .7: self.pressed = t; return self.press(self.prog())
            return None
        if self.shape is None: return self.probe(t)
        self.locate(t)
        if not self.ready(t): self.why = "waiting for it to come back"; return self.unstick(t)
        self.home = .9 * self.home + .1 * v; return self.aim(t)
    # which thing do we move, and how?
    def probe(self, t):
        """Move it once and compare before with after: one like shape is gone from here and has come up over there."""
        e = self.eye; self.why = "finding out what I move"
        if self.trial is None:
            ways = ["click", "right", "left"] if self.b.mouse else ["right", "left"]; way = ways[self.ways % len(ways)]; self.ways += 1
            x = e.W * (.3 if self.ways % 2 else .7); self.trial = (way, x, t, e.gray.copy()); p = self.prog()
            if way == "click": return p.hold((), 50, (x, .15 * e.H)).hold((), 100, (x, .15 * e.H), "left").hold((), 50)
            p.hold(self.b.dirs.get(way) or self.b.dirs.get("right"), 400); p.commit = True; return p
        way, x, t1, was = self.trial
        if t - t1 < (.7 if way == "click" else 2.4): return None
        self.trial = None; k = e.k; m = (cv2.absdiff(was, e.gray) > 40).astype(np.uint8); m[int(.62 * m.shape[0]):] = 0; m[:int(.07 * m.shape[0])] = 0
        n = max(3, round(m.shape[1] / 48)) | 1; m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((n, n), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); st = cv2.connectedComponentsWithStats(m)[2][1:]
        big = sorted((q.tolist() for q in st if q[2] > .03 * m.shape[1] and q[3] > .03 * m.shape[0]), key=lambda q: -q[4])[:6]
        pairs = [(a[4] + b[4], a, b) for a in big for b in big if a is not b and abs(a[2] - b[2]) < .35 * max(a[2], b[2]) and abs(a[3] - b[3]) < .35 * max(a[3], b[3]) and abs(a[1] - b[1]) < .3 * a[3]
                 and (abs((b[0] + b[2] / 2) * k - x) < .08 * e.W if way == "click" else (b[0] > a[0]) == (way == "right"))]
        if not pairs: self.why = "that moved nothing"; return None
        _, a, (X, Y, w, h, _) = max(pairs); s = self.s; f = edges(e.img, s); self.shape = f[max(0, Y // s - 1):(Y + h) // s + 1, max(0, X // s - 1):(X + w) // s + 1].copy()
        self.w, self.h, self.rest = w * k, h * k, (Y + h / 2) * k; self.jump = way == "click"; self.mine = (t, (X + w / 2) * k, self.rest)
        self.pressed = t; self.moves = [(.4, abs(X - a[0]) * k)] * 2 if not self.jump else []
        self.why = "found it" + (", it goes where I click" if self.jump else ""); return None
    def locate(self, t):
        e, s = self.eye, self.s; k = s * e.k; h, w = self.shape.shape; y0 = max(0, int((self.rest / k) - h)); f = cv2.copyMakeBorder(edges(e.img, s)[y0:y0 + 2 * h], 0, 0, w // 2, w // 2, cv2.BORDER_CONSTANT, value=0)
        v, j, i, dx, dy = peak(cv2.matchTemplate(f, self.shape, cv2.TM_CCOEFF_NORMED)); x, y = (j + dx + w / 2 - w // 2) * k, (y0 + i + dy + h / 2) * k
        self.seen = v; self.mine = (t, x, y) if v > .55 and abs(y - self.rest) < .2 * self.h else None; self.spots = [q for q in self.spots if q[0] > t - .7] + ([self.mine] if self.mine else [])
    def ready(self, t):
        """Back at the top and hanging still."""
        q = [r for r in self.spots if r[0] > t - .45]; return t > self.dropped + .8 and len(q) >= 3 and max(r[1] for r in q) - min(r[1] for r in q) < .06 * self.w and max(r[2] for r in q) - min(r[2] for r in q) < .06 * self.h
    def unstick(self, t):
        if t - max(self.dropped, self.pressed) > 12: self.shape = None; self.trial = None; self.pressed = t      # never came back: look again
        return None
    def far(self, s):
        """How far it goes when the key is held for s seconds: it glides on a little after we let go."""
        if not s: return 0.
        n = len(self.moves); T, D = sum(q[0] for q in self.moves) / n, sum(q[1] for q in self.moves) / n; v = (sum((a - T) * (b - D) for a, b in self.moves) + .01 * D / T) / (sum((a - T) ** 2 for a, _ in self.moves) + .01); return max(1., D + v * (s - T))
    # where to
    def pile(self):
        """How high things reach in each column, and how much there is. Thin lines do not count."""
        e = self.eye; k = e.k; m = e.background(); H, W = m.shape; y0 = int((self.rest + .8 * self.h) / k); full = np.flatnonzero(m[int(.5 * H):].mean(1) > .6); floor = int(.5 * H) + int(full[0]) if len(full) else H - 1
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))[y0:floor]; some = m.any(0); return np.where(some, m.argmax(0) + y0, floor), m, y0, floor
    def aim(self, t):
        e, k = self.eye, self.eye.k; x0 = self.mine[1]; top, m, y0, floor = self.pile(); W = len(top); w = self.w / k; r, lane = int(.72 * w), int(.4 * w); mass = np.concatenate([[0], np.cumsum(m[-int(.6 * w):].sum(0))])
        best = []
        for x in range(int(max(self.lo / k, .3 * w)), int(min(self.hi / k, W - .3 * w)), 2):
            a, b = max(0, x - r), min(W, x + r + 1); high = floor - top[max(0, x - lane):x + lane + 1].min(); near = self.tries.get(round(x * k / (.5 * self.w)), 0)
            best.append((float(mass[b] - mass[a]) / (w * w) / (1 + (high / (.75 * w)) ** 4) - .15 * near, x))
        if not best: return None
        v, _ = max(best); x = float(np.mean([q[1] for q in best if q[0] > .97 * v - .005 and abs(q[1] - max(best)[1]) < .2 * w])) * k; x = self.want if self.steered else x; self.want = x; self.why = f"best place {x:.0f}, worth {v:.2f}"; q = round(x / (.5 * self.w)); d = x - x0; p = self.prog()
        if self.jump: p.hold((), 50, (x, self.rest)).hold((), 100, (x, self.rest), "left").hold((), 100)
        else:                                                                   # steer there, then look again once it hangs still
            if self.gone:
                was, ms, way = self.gone; self.gone = None; self.moves = (self.moves + [(ms, max(0., (x0 - was) * way))])[-8:]
                if self.moves[-1][1] < .5 * self.far(ms): self.moves.pop(); self.lo, self.hi = (self.lo, x0 + 2 * k) if way > 0 else (x0 - 2 * k, self.hi)      # that is as far as it goes
            ms = min(range(0, 3050, 50), key=lambda m: abs(self.far(m / 1000) - abs(d)))
            if ms and self.steered < 4 and self.lo <= x <= self.hi: self.steered += 1; self.gone = (x0, ms / 1000, 1 if d > 0 else -1); self.spots = []; self.pressed = t; p.hold(self.b.dirs.get("right" if d > 0 else "left"), ms); p.commit = True; return p
            self.steered = 0
        self.tries[q] = self.tries.get(q, 0) + 1; self.dropped = t + p.ms / 1000; self.spots = []; self.press(p); p.commit = True; return p

def pick(a):
    """Can we steer the thing we drop, or only choose the moment?"""
    return Grab(a) if a.brief.dirs else Swing(a)
