"""Which thing in the picture are we? Works from what changes in the picture when we push, not from separate objects, so it also copes with patterned
floors, crowds, moves of a whole cell, walls, and a world that scrolls while we stay in the middle.

    f = finder.Finder(eye)                once for every game
    at = f.look(finder.pushed(agent))     once for every picture, after eye.see(): (x, y, w, h) of our figure in screen pixels, or None while we do not know
    f.seen        False while we only hold on to the place where it was last seen
    f.sure        True only once it has obeyed often, in three directions, and lately: silent more often, but seldom wrong
    f.pushes      the ways we have seen it obey, as a set of (dx, dy)
    f.guess       True if we only know that the camera follows us: then it is the middle of the moving part of the picture
    f.camera      True if the world scrolls when we walk;  f.scroll is how far the picture moved since the last one (screen pixels)
    f.pace        how fast we walk, in screen pixels a second;  f.moved: how far we went in the world since the last picture
    f.forget()    a new game has begun: who we are is open again, what we look like is remembered

How: whatever changed is searched for in the picture before, which gives a movement. A thing's own drift is taken off (falling pieces, a snake that never stops).
What remains must go the way we pushed, in at least two directions; going another way, or not at all, counts against a thing."""
import cv2, numpy as np
def apart(a, b):
    """The biggest difference of the three colours, for every pixel."""
    q = cv2.split(cv2.absdiff(a, b)); return cv2.max(cv2.max(q[0], q[1]), q[2])
VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}

def pushed(a):
    """The direction of the keys in the agent's last reply, whoever chose it."""
    if not a.sent: return (0, 0)
    by = {k: VEC[w] for w, k in a.brief.dirs.items() if w in VEC}; v = [by[k] for s in a.sent[0][:1] for k in s["keys"] if k in by]
    return (max(-1, min(1, sum(x for x, _ in v))), max(-1, min(1, sum(y for _, y in v))))

class Thing:
    """Something that moved. x, y, w, h are in pixels of the small picture."""
    def __init__(s, x, y, w, h): s.x, s.y, s.w, s.h = x, y, w, h; s.good, s.bad, s.drift, s.idle, s.go, s.seen = {}, 0.0, np.zeros(2), 0, None, 0; s.n = 0; s.hot = False; s.own = {}; s.pics, s.gone, s.tired, s.when = [], 0, 0.0, None      # when: the whole picture when it was last where we think it is
    @property
    def score(s): return sum(s.good.values()) - s.bad - min(.5, s.tired)

class Finder:
    REACH = 46                                       # how far a thing may go between two pictures, in pixels of the small picture
    def __init__(self, eye): self.e = eye; self.past = []; self.forget(); self.why = ""
    def forget(self):
        for t in getattr(self, 'things', []):
            if t.pics and t.score > 1.5: self.past = [(t.good, t.pics)] + self.past[:9]
        self.steps = {}; self.mid = None; self.span = 0.0; self.lurch = False; self.guess = False
        self.things, self.me, self.before, self.last, self.camera_votes, self.scroll, self.moved, self.pace, self.stay, self.quiet = [], None, (0, 0), (0, 0), {}, (0.0, 0.0), (0.0, 0.0), 0.0, None, 0; self.seen = self.sure = False; self.eff = np.zeros(2)
    @property
    def camera(self): return sum(v > 1.5 for v in self.camera_votes.values()) > 1
    @property
    def pushes(self): return {q for q, v in self.me.good.items() if v > 0} if self.me else set()

    def guesses(self, d, push):
        g = self.scrolled(d)
        if g is not None: yield g
        if d.mean() > .004 and self.wide(d, .2):
            if push in self.steps: yield self.steps[push]                                           # as far as the last time we went this way
            small = lambda z: cv2.resize(z, (z.shape[1] // 2, z.shape[0] // 2), interpolation=cv2.INTER_AREA).astype(np.float32); (x, y), sure = cv2.phaseCorrelate(small(self.e.prev), small(self.e.gray))
            if sure > .05 and max(abs(x), abs(y)) > .5: yield np.array([2 * x, 2 * y])

    def scrolled(self, moved):
        """How far the whole world moved since the last picture, or None if it did not."""
        e = self.e
        if moved.mean() < .004 or moved.mean() < .015 and not self.wide(moved, .2): return None
        a, b = e.prev, e.gray; near = cv2.dilate(moved.astype(np.uint8), np.ones((5, 5), np.uint8)); pts = cv2.goodFeaturesToTrack(a, 70, .02, 7, mask=near)
        if pts is None or len(pts) < 10: return None
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(13, 13), maxLevel=3); d = (q - pts)[ok.ravel() == 1].reshape(-1, 2); p = pts[ok.ravel() == 1].reshape(-1, 2)
        if len(d) < 8: return None
        near = np.abs(d[:, None] - d[None]).max(2) < 1.2; i = int(near.sum(1).argmax()); same = near[i]; g = d[same].mean(0)
        if np.abs(g).max() < .7 or same.sum() < max(7, .35 * len(d)): return None
        spread = p[same].max(0) - p[same].min(0)
        return g if spread[0] > .2 * a.shape[1] and spread[1] > .2 * a.shape[0] else None

    def wide(self, d, much=.4):
        """Is the change spread over most of the picture?"""
        q = cv2.resize(d.astype(np.float32), (12, 8), interpolation=cv2.INTER_AREA) > .02; return q.mean() > much

    def events(self, mask, prev, g):
        """[(x, y, w, h, vx, vy)] of what changed: where it is now and how it moved over the screen."""
        img = self.e.img; H, W = mask.shape; n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8); out = []; R = self.REACH
        mine = self.me; ids = np.flatnonzero((st[:, 4] >= 10) & (np.minimum(st[:, 2], st[:, 3]) >= 3) & (st[:, 2] < .3 * W) & (st[:, 3] < .35 * H)); ids = ids[ids > 0]; st = st[ids]
        if not len(st): return out
        cx, cy = st[:, 0] + st[:, 2] / 2, st[:, 1] + st[:, 3] / 2; rank = -np.minimum(st[:, 4], 150).astype(float)
        for t in self.things: rank -= (250 if t is mine else 60) * ((np.abs(cx - t.x) < t.w + 12) & (np.abs(cy - t.y) < t.h + 12))
        for i in np.argsort(rank, kind="stable")[:6 if mine and mine.score > 4 and not mine.gone else 11]:
            x, y, w, h, area = st[i]; q = 2 if min(w, h) >= 9 else 1; A, B = (prev, img) if q == 1 else self.halves(prev); hh, ww = A.shape[:2]
            x0, y0, x1, y1 = max(0, x - 1) // q, max(0, y - 1) // q, min(ww, -(-(x + w + 1) // q)), min(hh, -(-(y + h + 1) // q)); a0, b0, a1, b1 = max(0, x0 - R // q), max(0, y0 - R // q), min(ww, x1 + R // q), min(hh, y1 + R // q); T = B[y0:y1, x0:x1]
            rms = lambda P: np.sqrt(np.maximum(cv2.matchTemplate(P[b0:b1, a0:a1], T, cv2.TM_SQDIFF), 0) / (3 * T.shape[0] * T.shape[1])); err = rms(A); here = err[y0 - b0, x0 - a0]; now = rms(B) if err.min() < .6 * here else 0.
            err = np.where(now > np.maximum(1.5 * err, .35 * here), err, 99.)                      # where it came from it must be gone now: this keeps out the bare floor, which looks the same in many places
            yy, xx = np.ogrid[:err.shape[0], :err.shape[1]]; j = int((err + .06 * q * np.hypot(yy - (y0 - b0), xx - (x0 - a0))).argmin()); r, c = divmod(j, err.shape[1])
            vx, vy = float(x0 - (a0 + c)) * q, float(y0 - (b0 + r)) * q
            if err[r, c] > .6 * here or not (vx or vy): 
                u = self.eff; long, wide = (w, h) if abs(u[0]) > abs(u[1]) else (h, w); step = long - wide
                if (u[0] or u[1]) and not (u[0] and u[1]) and 3 < step <= R and wide > 3 and area > .3 * w * h:            # it looks different now, but the change is as long as a figure and one step our way
                    out.append((x + w / 2 + u[0] * step / 2, y + h / 2 + u[1] * step / 2, float(wide), float(wide), float(u[0] * step), float(u[1] * step), .5))
                else: out.append((x + w / 2, y + h / 2, float(w), float(h), None, None))
                continue
            fw, fh = max(4., w - abs(vx)), max(4., h - abs(vy))                                    # the change covers the old place and the new one: take the old one off
            if abs(vx) >= w * .8: fw = float(w)
            if abs(vy) >= h * .8: fh = float(h)
            X, Y = x + w - fw / 2 if vx > 0 else x + fw / 2, y + h - fh / 2 if vy > 0 else y + fh / 2; thick = max(5., area / max(w, h))
            if max(fw, fh) > 2.4 * thick:                                                         # long and thin, like a snake: we are its front end
                part = lab[y:y + h, x:x + w] == ids[i]; ys, xs = np.nonzero(part); far = xs * np.sign(vx) if abs(vx) >= abs(vy) else ys * np.sign(vy); tip = far > far.max() - thick
                X, Y = x + float(np.median(xs[tip])), y + float(np.median(ys[tip])); fw = fh = thick + 1
            out.append((X, Y, fw, fh, vx, vy))
        return self.no_floor(out)

    def halves(self, prev):
        if self.half is None or self.half[0] is not prev: small = lambda z: cv2.resize(z, (z.shape[1] // 2, z.shape[0] // 2), interpolation=cv2.INTER_AREA); self.half = (prev, small(prev), small(self.e.img))
        return self.half[1:]
    half = None

    def no_floor(self, ev):
        """When a thing jumps from A to B, the floor seems to jump from B to A. Of such a pair the floor is the one that looks like what is around it."""
        bad = set()
        for i, a in enumerate(ev):
            for b in ev[:i]:
                if a[4] is None or b[4] is None or abs(a[0] - a[4] - b[0]) + abs(a[1] - a[5] - b[1]) > 6 or abs(b[0] - b[4] - a[0]) + abs(b[1] - b[5] - a[1]) > 6: continue
                bad.add(id(a) if self.stands_out(a) < self.stands_out(b) else id(b))
        return [q for q in ev if id(q) not in bad]
    def stands_out(self, q):
        img = self.e.img; x, y, w, h = q[:4]; m = 4; cut = lambda r: img[max(0, int(y - h / 2 - r)):int(y + h / 2 + r) + 1, max(0, int(x - w / 2 - r)):int(x + w / 2 + r) + 1].reshape(-1, 3).astype(float)
        inner, outer = cut(-1 if min(w, h) > 5 else 0), cut(m); n = len(outer) - len(inner)
        if not len(inner) or n < 4: return 0.0
        ring = (outer.sum(0) - inner.sum(0)) / n; return float(np.abs(inner - ring).mean())

    def locked(self, g, prev_moved):
        """Things that stay where they are on the screen while the world scrolls by: the figure in the middle, but also numbers and frames."""
        e = self.e; still = (apart(e.img, e.prev_img) < 22) & prev_moved; self.stay = still.astype(np.float32) if self.stay is None or self.stay.shape != still.shape else .8 * self.stay + .2 * still
        return still

    def look(self, push):
        e = self.e; push, self.before = self.before, push; eff = np.array(push, float); n = np.hypot(*eff); eff = self.eff = eff / n if n else eff; self.scroll = self.moved = (0.0, 0.0); k = e.k
        if e.prev_img is None or e.prev_img.shape != e.img.shape: return self.tell()
        self.lurch = False; d = apart(e.img, e.prev_img) > 26; share = float(d.mean())
        if share > .85: self.things = []; self.me = None; return self.tell()                     # another page
        H, W = d.shape; ev = []; best = None
        for g in self.guesses(d, push):                                                             # the first movement of the whole picture that explains most of the change
            M = np.float32([[1, 0, g[0]], [0, 1, g[1]]]); was = cv2.warpAffine(e.prev_img, M, (W, H), borderMode=cv2.BORDER_REPLICATE); rest = apart(e.img, was) > 26
            left = float(rest[d].mean())
            if left < (.75 if best is None else best[0] - .1): best = (left, g, was, rest)
            if left < .4: break
        g = None
        if best: _, g, was, rest = best; self.steps[push] = g
        if g is not None:
            self.scroll = (float(g[0]) * k, float(g[1]) * k); along = -(g[0] * eff[0] + g[1] * eff[1]) / (np.hypot(*g) + 1e-6)
            if n: q = push; self.camera_votes[q] = max(-3, min(4, self.camera_votes.get(q, 0) + (1 if along > .8 else -.7)))
            ys, xs = np.nonzero(d); mid = ((np.percentile(xs, 3) + np.percentile(xs, 97)) / 2, (np.percentile(ys, 3) + np.percentile(ys, 97)) / 2); span = max(20., np.percentile(xs, 97) - np.percentile(xs, 3)); self.span = span; self.mid = mid if self.mid is None else tuple(.8 * a + .2 * b for a, b in zip(self.mid, mid))
            still = self.locked(g, rest & ~d); m = cv2.morphologyEx((self.stay > .3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); cnt, _, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, cnt):
                x, y, w, h, a = st[i]
                if a >= 8 and w < .25 * W and h < .3 * H and np.hypot(x + w / 2 - mid[0], y + h / 2 - mid[1]) < .3 * span: ev.append((x + w / 2, y + h / 2, float(w), float(h), 0.0, 0.0))
            ev += [q for q in self.events((rest & d).astype(np.uint8), was, g) if q[4] is not None]
        elif share > .06 and self.wide(d) or self.camera and share > .02 and self.wide(d, .25): self.lurch = True; ev = self.events(d.astype(np.uint8), e.prev_img, None) if self.me else []      # everything moved and we cannot tell how far: only follow ourselves
        else: ev = self.events(d.astype(np.uint8), e.prev_img, None)
        self.judge(ev, g, push, eff, n); self.last = push if n else self.last
        return self.tell()

    def judge(self, ev, g, push, eff, n):
        for t in self.things: t.hot = False
        e = self.e; g = np.zeros(2) if g is None else np.array(g, float); old = list(self.things); used = set(); hit = {}; obeyed = False
        pairs = []
        for i, (x, y, w, h, vx, vy, *faint) in enumerate(ev):
            fixed = g.any() and vx == 0 and vy == 0
            for j, t in enumerate(old):
                if vx is None: far = np.hypot(x - t.x, y - t.y)
                elif fixed: far = np.hypot(x - t.x, y - t.y)
                else: far = np.hypot(x - vx - t.x, y - vy - t.y)                                      # where it came from, on the screen (the world's own movement is already in it)
                if far < 5 + .5 * max(t.w, t.h, min(w, h)): pairs.append((far + (6 if vx is None else 0) + .3 * abs(w - t.w) + .3 * abs(h - t.h) - .6 * min(6, t.score) - 3 * (t is self.me), i, j))
        for _, i, j in sorted(pairs):
            if i in used or j in hit: continue
            used.add(i); hit[j] = i
        self.top = sorted(old, key=lambda t: -t.score)[:3]
        for j, t in enumerate(old):
            if j not in hit:
                t.n += 1
                if g.any(): t.x += g[0]; t.y += g[1]                                                   # part of the world
                if n and not g.any() and not self.lurch: t.tired += .1
                t.idle += 1; self.check(t, push, eff, n, g); continue
            x, y, w, h, vx, vy, *faint = ev[hit[j]]; t.seen = e.t; t.n += 1
            if vx is None:
                t.idle += 1; self.check(t, push, eff, n, g)
                continue                             # it only changed its looks
            fixed = g.any() and vx == 0 and vy == 0; v = (np.array([vx, vy]) if not fixed else np.zeros(2)) - (g if fixed else 0); s = min(1., 3. / (1 + t.n)); s = max(s, .25)
            t.x, t.y = x, y; t.w += s * (w - t.w); t.h += s * (h - t.h); t.idle = 0; t.gone = 0; t.tired = 0.0; self.credit(t, v, push, eff, n, .7 if faint else 1.); self.shoot(t)
            if t is self.me: self.went(v)
        m = self.me
        if m and m.gone:
            for x, y, w, h, vx, *_ in ev:
                if vx is not None or not (.6 * m.w - 2 < w < 1.35 * m.w + 3 and .6 * m.h - 2 < h < 1.35 * m.h + 3): continue
                if abs(x - m.x) < 3 + .2 * m.w and abs(y - m.y) < 3 + .2 * m.h: m.gone = 0; self.shoot(m); break      # turned round on the spot
                q = Thing(x, y, m.w, m.h); c = self.cut(q)
                if c is not None and min(self.differ(c, p) for p in m.pics) < 18: m.x, m.y, m.gone, m.idle, m.go = x, y, 0, 0, None; self.shoot(m); break      # back at another place
        for m in [q for q in ([m] if m else self.top) if q.gone and n == 1 and not g.any()]:                                                 # we do not look the same any more, but a change that touches us reaches one step ahead, our way
            for x, y, w, h, vx, *_ in ev:
                if vx is not None: continue
                ahead = (x - m.x) * eff[0] + (y - m.y) * eff[1] + (w if eff[0] else h) / 2 - (m.w if eff[0] else m.h) / 2; side = abs((x - m.x) * eff[1]) + abs((y - m.y) * eff[0]) - (h if eff[0] else w) / 2; back = abs((x - m.x) * eff[0] + (y - m.y) * eff[1]) - (w if eff[0] else h) / 2
                if 3 < ahead <= self.REACH and side < 2 and back < m.w / 2 + 2: m.x += eff[0] * ahead; m.y += eff[1] * ahead; m.idle = m.gone = 0; self.credit(m, eff * ahead, push, eff, n, .5); m is self.me and self.went(eff * ahead); self.shoot(m); break
        for i, (x, y, w, h, vx, vy, *faint) in enumerate(ev):
            if i in used or vx is None or self.lurch: continue
            fixed = g.any() and vx == 0 and vy == 0; t = Thing(x, y, w, h); t.seen = e.t; self.shoot(t); self.recall(t); self.credit(t, np.array([vx, vy]) if not fixed else -g, push, eff, n, .5 if faint else 1.); self.things.append(t)
        self.things.sort(key=lambda t: -t.score - 2 * (t is self.me)); keep = []
        for t in self.things:
            if all(abs(t.x - o.x) + abs(t.y - o.y) > 3 + .3 * min(t.w, t.h) for o in keep): keep.append(t)      # two records of one thing
        was = self.things; self.things = sorted([t for t in keep if t.gone < (25 if t is self.me else 4) and t.idle < 200 and t.score > -3 and (t is self.me or t.score > .3 or e.t - t.seen < 1.5) and 0 <= t.x < e.img.shape[1] and 0 <= t.y < e.img.shape[0]], key=lambda t: -t.score)[:24]
        for t in was:
            if t not in self.things and t in keep and t.pics and sum(t.good.values()) > 1: self.past = [(t.good, t.pics)] + [p for p in self.past if p[0] is not t.good][:9]
        m = self.me; others = [t for t in self.things if t is not m and t.hot]
        if m and n and m.idle and others: m.good = {q: .75 * v for q, v in m.good.items()}         # something else goes our way while we stand still: then that is us
        if self.me not in self.things or self.me.score < .8: self.me = None
        able = [t for t in self.things if sum(v > .5 for v in t.good.values()) > 1 and t.score > 2.2 and t.w * t.h >= 30]
        if self.camera and self.mid is not None:                                                    # a camera follows us, so what is far from the middle needs proof of its own
            near = lambda t: np.hypot(t.x - self.mid[0], t.y - self.mid[1]) < .22 * self.span; able = [t for t in able if near(t) or len(t.own) > 1]
            if self.me and not near(self.me) and (len(self.me.own) < 2 or self.me.gone > 5): self.me = None
        able = [t for t in able if t.gone == 0]
        m = self.me; best = next((t for t in able if t is not m and (m is None or self.may_replace(t, m))), None)
        if best and best is not m: self.me = best

    def went(self, v): e = self.e; self.moved = (float(v[0]) * e.k, float(v[1]) * e.k); sp = float(np.hypot(*v)) * e.k / e.dt; self.pace = sp if not self.pace else .8 * self.pace + .2 * sp
    def cut(self, t):
        img = self.e.img; w, h = max(6, int(.85 * t.w)), max(6, int(.85 * t.h)); x, y = int(round(t.x - w / 2)), int(round(t.y - h / 2)); return img[y:y + h, x:x + w].copy() if x >= 0 and y >= 0 and x + w <= img.shape[1] and y + h <= img.shape[0] else None
    def shoot(self, t):
        """Remember what it looks like now: a few pictures, for it may turn round or wave its arms."""
        q = self.cut(t); t.when = self.e.img
        if q is not None and q.std() > 4: t.pics = [q] + [p for p in t.pics if p.shape != q.shape or cv2.norm(p, q, cv2.NORM_L1) / q.size > 9][:3]
    def recall(self, t):
        """Something new. If it looks like a thing we lost, it has what that one had earned: figures come back at another place."""
        if not t.pics: return
        q = t.pics[0]; h, w = q.shape[:2]; best = None
        for good, pics in self.past + [(o.good, o.pics) for o in self.things if o.gone]:
            for p in pics:
                if abs(p.shape[0] - h) > 3 + .2 * h or abs(p.shape[1] - w) > 3 + .2 * w: continue
                d = self.differ(p, q)
                if d < 20 and (best is None or sum(good.values()) - .1 * d > best[0]): best = (sum(good.values()) - .1 * d, good)
        if best: t.good = {k: .6 * v for k, v in best[1].items()}
    def seek(self, t, reach):
        """Look for its picture nearby: (difference, x, y) of the best place, and the difference where we thought it was."""
        full = self.e.img; old = t.when if t.when is not None and t.when.shape == full.shape else self.e.prev_img; best = (99., t.x, t.y); here = 99.; q = 2 if min(p.shape[0] for p in t.pics) >= 14 and min(p.shape[1] for p in t.pics) >= 14 else 1; R = reach + 24
        X0, Y0, X1, Y1 = max(0, int(t.x - t.w) - R) // 2 * 2, max(0, int(t.y - t.h) - R) // 2 * 2, min(full.shape[1], int(t.x + t.w) + R) // 2 * 2, min(full.shape[0], int(t.y + t.h) + R) // 2 * 2
        if X1 - X0 < 8 or Y1 - Y0 < 8: return best, here
        less = lambda z: z if q == 1 else cv2.resize(z, (max(1, z.shape[1] // 2), max(1, z.shape[0] // 2)), interpolation=cv2.INTER_AREA); img, was = less(full[Y0:Y1, X0:X1]), less(old[Y0:Y1, X0:X1]); reach = max(2, reach // q); tx, ty = (t.x - X0) / q, (t.y - Y0) / q
        for p in t.pics:
            p = less(p); h, w = p.shape[:2]; x, y = int(round(tx - w / 2)), int(round(ty - h / 2)); x0, y0, x1, y1 = max(0, x - reach), max(0, y - reach), min(img.shape[1], x + w + reach), min(img.shape[0], y + h + reach)
            if x1 - x0 <= w or y1 - y0 <= h: continue
            rms = lambda P: np.sqrt(np.maximum(cv2.matchTemplate(P[y0:y1, x0:x1], p, cv2.TM_SQDIFF), 0) / (3 * w * h)); err = rms(img); a, b = max(0, min(err.shape[0] - 1, y - y0)), max(0, min(err.shape[1] - 1, x - x0)); here = min(here, float(err[max(0, a - 1):a + 2, max(0, b - 1):b + 2].min()))
            err = np.where(rms(was) > 1.5 * err + 4, err, 99.)                                     # something that looked like this when we were still elsewhere is not us
            i = int(err.argmin()); r, c = divmod(i, err.shape[1])
            if err[r, c] < best[0]: best = (float(err[r, c]), X0 + q * (x0 + c + w / 2), Y0 + q * (y0 + r + h / 2))
        return best, here
    def check(self, t, push, eff, n, g):
        """No movement was seen there. Is it still where it was? If not, look around for its picture."""
        if not t.pics or t is not self.me and (t.score < 1 or t.gone > 2): return
        y, x, h, w = int(t.y), int(t.x), int(t.h / 2) + 1, int(t.w / 2) + 1; calm = self.e.diff[max(0, y - h):y + h + 1, max(0, x - w):x + w + 1].max(initial=0) < 20
        if calm and t.gone == 0 and not g.any(): t.when = self.e.img; return                       # nothing changed there
        if t is not self.me and t not in self.top: t.gone += 1; return
        best, here = self.seek(t, int(self.REACH * (1 + .15 * min(5, t.gone))))
        if here < 24 and here < best[0] + 8: t.gone = 0; t.when = self.e.img; return
        if best[0] < 24 and best[0] < .6 * here:
            v = np.array([best[1] - t.x, best[2] - t.y]); t.x, t.y = best[1:]
            if t.gone < 2: self.credit(t, v + 0., push, eff, n); t is self.me and self.went(v)
            t.gone = t.idle = 0; t.tired = 0.0; t.when = self.e.img; return
        t.gone += 1

    def alike(self, a, b):
        if abs(a.w - b.w) > 3 + .35 * max(a.w, b.w) or abs(a.h - b.h) > 3 + .35 * max(a.h, b.h): return False
        return any(self.differ(p, q) < 24 for p in a.pics for q in b.pics)
    def differ(self, p, q):
        a, b = min(p.shape[0], q.shape[0]), min(p.shape[1], q.shape[1]); mid = lambda z: z[(z.shape[0] - a) // 2:(z.shape[0] - a) // 2 + a, (z.shape[1] - b) // 2:(z.shape[1] - b) // 2 + b]; return cv2.norm(mid(p), mid(q), cv2.NORM_L1) / (3 * a * b)
    def may_replace(self, t, m):
        """Is t us rather than m, whom we took for ourselves until now? What it earned itself counts, not what it was given for its looks."""
        proved = len(t.own) > 1 and sum(t.own.values()) > 2.4
        if m.gone: return m.gone > 1 and (self.alike(t, m) or m.gone > 7 and proved or m.gone > 20) or proved and sum(m.own.values()) < sum(t.own.values())
        return m.idle > 2 and proved and t.score > m.score + .5 or t.score > m.score + 2.5 and proved

    def credit(self, t, v, push, eff, n, weight=1.):
        if self.lurch: return
        own = v - t.drift; size = float(np.hypot(*own)); speed = float(np.hypot(*v)); turned = t.go is not None and speed > 0 and np.dot(v, t.go) < .5 * speed * np.hypot(*t.go)
        if n:
            along = float(np.dot(own, eff))
            if size > .8 and along > .75 * size and np.dot(v, eff) > .3 * speed: t.hot = True; t.own[push] = min(4., t.own.get(push, 0) + weight * (1.6 if turned else 1.)); t.good[push] = min(3., t.good.get(push, 0) + weight * (1.6 if turned else 1.)); t.bad = max(0, t.bad - .1)
            elif np.dot(v, eff) > .9 * speed: pass                                                    # it was going our way already: says nothing
            elif t.go is None or np.dot(v, t.go) > .9 * speed * np.hypot(*t.go): t.bad += .15 if self.last != push else .4      # it goes on as before: not turned yet, or it cannot turn back
            elif size > .8: t.bad += .7 if along > -.5 * size else 1.1
            side = v - np.dot(v, eff) * eff; t.drift = .7 * t.drift + .3 * side if along > .5 * size else .6 * t.drift + .4 * v
        else:
            if size > .8 and not np.dot(v, np.array(self.last, float)) > .8 * speed: t.bad += .5
            t.drift = .5 * t.drift + .5 * v
        t.go = v

    def tell(self):
        m = self.me; self.seen = m is not None and m.gone == 0; self.sure = self.seen and m.idle < 8 and len(m.own) > 2 and sum(m.own.values()) >= 8
        k = self.e.k; self.guess = False
        if (m is None or m.gone > 2) and self.camera and self.mid is not None: self.guess = True; z = .06 * self.e.img.shape[0] * k; return self.mid[0] * k, self.mid[1] * k, z, z      # we do not see ourselves, but the camera does
        if m is None or m.gone > 2: return None
        return m.x * k, m.y * k, m.w * k, m.h * k
