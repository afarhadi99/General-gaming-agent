"""Driving seen from above, where our car turns and drives round the screen: laps on a circuit, streets, off-road tracks.

1. The picture is a window on a flat world that may slide but never turns. Sliding is measured, and a map of the world without anything moving is kept.
2. What differs from the map moves. Our car is the one that turns the way we steer (or that the camera follows).
3. The road is the colour we start on. From the car a wave runs along it, forwards only: that tells how far along the road every place ahead is.
4. Try a few hundred ways of steering and braking for the next two seconds and take the one that gets furthest along without leaving the road.
How fast the car goes and turns is learned while driving. `Car` decides between this and the view from behind the car (drive.py).
"""
import re
import cv2, numpy as np
from skills import Skill
from drive import Drive, pedals
import lanes
DT = .1; T = 24; K3 = np.ones((3, 3), np.uint8)
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi

def codes(p): q = p >> np.array([4, 3, 3], np.uint8); return (q[..., 0].astype(np.int32) << 10) | (q[..., 1].astype(np.int32) << 5) | q[..., 2]

class Mover:
    """Something that moves over the map: place, speed and heading in the world, and how much it behaves like ours."""
    def __init__(s, x, y, size, t): s.x, s.y, s.L, s.B = x, y, *size; s.vx = s.vy = 0.; s.h = None; s.t = t; s.age = 0; s.vote = 0.; s.gone = 0.; s.v = 0.; s.turn = 0.; s.at = (x, y); s.odd = 0

class Circuit(Skill):
    name = "circuit"
    def __init__(self, a):
        super().__init__(a); self.keys = pedals(self.b); m = [c for c in re.split(r"[.;,]", self.b.controls) if re.search(r"\b(?:boost|turbo|nitro)", c, re.I)]; k = self.b._keys(m[0]) if m else []
        self.boost = k[0] if k and k[0] not in self.keys else None; self.wild = bool(re.search(r"\b(?:collect|pick up|gives?|hitting a coin|coins?)\b", self.b.text, re.I))
        self.hist = None; self.w = 2.6; self.top = None; self.fast = None; self.size = None; self.slides = False; self.bar = None; self.new_world()

    def new_world(self):
        self.M = None; self.movers = []; self.me = None; self.cmd = [(0., 0), (0., 0)]; self.stall = 0; self.back = 0; self.miss = 1.; self.shift = (0, 0); self.fresh = 0; self.why = "looking for our car"; self.path = []; self.trail = []; self.born = 0

    # ---- the map ----
    def start_map(self, I):
        H, W = I.shape[:2]; self.pad = P = int(1.5 * max(H, W)); self.M = np.zeros((H + 2 * P, W + 2 * P, 3), np.uint8); self.N = np.zeros(self.M.shape[:2], np.uint8); self.at = [P, P]; self.hud = np.zeros((H, W), np.float32); self.han = cv2.createHanningWindow((W // 2, H // 2), cv2.CV_32F)
        if self.bar is None or self.bar.shape != (H, W): self.bar = np.zeros((H, W), bool); self.lines = {}
        self.M[P:P + H, P:P + W] = np.where(self.bar[..., None], 0, I); self.N[P:P + H, P:P + W] = np.where(self.bar, 0, 6); self.miss = 0.; self.shift = (0, 0); self.fresh = 0; self.poor = 0

    def recentre(self, H, W):
        x, y = self.at; dx, dy = self.pad - x, self.pad - y; M, N = np.zeros_like(self.M), np.zeros_like(self.N); h, w = N.shape
        a, b, c, d = max(0, dx), max(0, dy), min(w, w + dx), min(h, h + dy); M[b:d, a:c] = self.M[b - dy:d - dy, a - dx:c - dx]; N[b:d, a:c] = self.N[b - dy:d - dy, a - dx:c - dx]; self.M, self.N = M, N; self.at = [self.pad, self.pad]
        self.trail = [(a + dx, b + dy, h) for a, b, h in self.trail]
        for o in self.movers: o.x += dx; o.y += dy; o.at = (o.at[0] + dx, o.at[1] + dy)

    def see(self):
        """Where the window is now, and what moves in it. Returns False after a cut to another picture."""
        e = self.eye; I = e.img; H, W = I.shape[:2]
        if self.M is None or self.hud.shape != (H, W): self.start_map(I); return False
        x, y = self.at; self.fresh += 1; self.born += 1; g = e.gray; ok = (self.hud < .5) & ~self.bar; still = e.diff < 8 if e.prev is not None else np.zeros((H, W), bool)
        def off(dx, dy, s=3):
            if min(x + dx, y + dy) < 0 or y + dy + H > self.M.shape[0] or x + dx + W > self.M.shape[1]: return 1.
            m = cv2.cvtColor(self.M[y + dy:y + dy + H, x + dx:x + dx + W][::s, ::s].copy(), cv2.COLOR_BGR2GRAY); k = (self.N[y + dy:y + dy + H, x + dx:x + dx + W][::s, ::s] > 0) & ok[::s, ::s]
            bad = (cv2.absdiff(m, g[::s, ::s].copy()) > 20) & k; n = max(1, k.sum())
            return float((bad & ~still[::s, ::s]).sum() + (.15 if dx or dy else 1) * (bad & still[::s, ::s]).sum()) / n + .3 * (k.mean() < .3)      # what stays put while all else slides belongs to the screen
        best = (off(0, 0), 0, 0)
        if best[0] > .012 and e.change > .003:
            lim = self.pad // 2
            for go in (0, 1):                                                        # as a moment ago, or else look everywhere
                for dx, dy in self.peaks(cv2.cvtColor(self.M[y:y + H, x:x + W], cv2.COLOR_BGR2GRAY), g, ok) if go else [self.shift]:
                    if (dx or dy) and abs(dx) < lim and abs(dy) < lim: q = min((off(dx + i, dy + j), dx + i, dy + j) for i, j in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2))); best = min(best, (q[0] + .004, *q[1:]))
                if best[0] < .025: break
            if best[1] or best[2]:                                                   # to the pixel, or lines double up in the map
                _, dx, dy = best; mv = (ok & ~still)[::2, ::2]
                def fine(dx, dy):
                    if off(dx, dy, 6) >= 1: return 1e9
                    m = cv2.cvtColor(self.M[y + dy:y + dy + H, x + dx:x + dx + W][::2, ::2].copy(), cv2.COLOR_BGR2GRAY); k = mv & (self.N[y + dy:y + dy + H, x + dx:x + dx + W][::2, ::2] > 0); return float(np.minimum(cv2.absdiff(m, g[::2, ::2].copy()), 50)[k].mean()) if k.sum() > 50 else 0.
                for step in (2, 1): dx, dy = min((fine(dx + i, dy + j) + .01 * (abs(i) + abs(j)), dx + i, dy + j) for i, j in ((0, 0), (step, 0), (-step, 0), (0, step), (0, -step), (step, step), (-step, -step), (step, -step), (-step, step)))[1:]
                best = (off(dx, dy), dx, dy)
        self.miss, dx, dy = best; self.shift = (dx, dy)
        if self.miss > .4: self.start_map(I); self.movers = []; self.me = None; self.trail = []; self.born = 0; return False
        self.poor = self.poor + 1 if self.miss > .06 else 0
        if self.poor > 2 or self.bars(g, still, dx, dy):                                                            # the map does not fit any more: begin a new one round our car
            ox, oy = self.pad - x - dx, self.pad - y - dy; self.start_map(I); self.trail = [(*self.trail[-1][:2], self.trail[-1][2])] if self.trail else []; self.movers = [self.me] if self.me else []
            self.trail = [(q[0] + ox, q[1] + oy, q[2]) for q in self.trail]
            for o in self.movers: o.x += ox; o.y += oy; o.at = (o.at[0] + ox, o.at[1] + oy)
            self.miss = .1; return True
        if dx or dy: self.slides = True
        self.at = [x + dx, y + dy]; x, y = self.at
        if not (H // 4 < y < self.M.shape[0] - H * 5 // 4 and W // 4 < x < self.M.shape[1] - W * 5 // 4): self.recentre(H, W); x, y = self.at
        M, N = self.M[y:y + H, x:x + W], self.N[y:y + H, x:x + W]; K = np.ones((3, 3), np.uint8); a, b, c = cv2.split(cv2.max(cv2.subtract(I, cv2.dilate(M, K)), cv2.subtract(cv2.erode(M, K), I))); diff = cv2.max(cv2.max(a, b), c) > 22; known = N > 0      # a pixel off is not a movement
        if abs(dx) + abs(dy) > 5 and e.prev is not None: self.hud += .12 * ((diff & known & (e.diff < 8)).astype(np.float32) * 1.6 - self.hud)      # it does not slide along: it belongs to the screen
        self.hud[int(.28 * H):int(.72 * H), int(.28 * W):int(.72 * W)] = 0                # but in the middle that is our car
        if self.me is not None: q, i, j = int(self.me.L) + 2, int(self.me.y) - y, int(self.me.x) - x; self.hud[max(0, i - q):max(0, i + q), max(0, j - q):max(0, j + q)] = 0
        ok = (self.hud < .5) & ~self.bar
        if abs(dx) + abs(dy) > 5: fixed = still & diff & known; fixed[int(.28 * H):int(.72 * H), int(.28 * W):int(.72 * W)] = False; ok &= ~fixed
        F = diff & known & ok; same = ~diff | ~known
        N[same & ok] = np.minimum(N[same & ok] + 1, 12); keep = F.copy()
        if self.me is not None: q, i, j = int(.8 * self.me.L) + 2, int(self.me.y) - y, int(self.me.x) - x; keep[max(0, i - q):max(0, i + q), max(0, j - q):max(0, j + q)] = False      # our car may stand still: it is not part of the map
        N[keep] -= 1; put = (~known | (N == 0)) & ok; M[put] = I[put]; N[put] = 6; self.F = F; self.find(cv2.morphologyEx(F.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), x, y)
        return True

    def bars(self, g, still, dx, dy):
        """A panel along the side of the screen hides the world: its straight border stays put while the world moves across it."""
        new = False
        for ax, moved in ((0, abs(dy) > 5), (1, abs(dx) > 5)):
            if not moved: continue
            q, st, b = (g, still, self.bar) if ax == 0 else (g.T, still.T, self.bar.T); n = len(q); edge = ((cv2.absdiff(q[2:].copy(), q[:-2].copy()) > 20) & st[2:] & st[:-2]).mean(1); on = np.flatnonzero(edge > .55) + 1
            for key, c in (((ax, 0), on[on < .25 * n]), ((ax, 1), on[on > .75 * n])):
                if not len(c): self.lines[key] = (0, 0); continue
                r = int(c.max() if key[1] == 0 else c.min()); r0, k = self.lines.get(key, (0, 0)); self.lines[key] = (r, k + 1 if abs(r - r0) < 2 else 1); part = slice(0, r + 2) if key[1] == 0 else slice(r - 1, n)
                if self.lines[key][1] >= 3 and not b[part].all(): b[part] = True; new = True
        return new

    def peaks(self, m, g, ok, n=5):
        """The likeliest slides between two pictures. Fences and dashes repeat, and bars on the screen stay put, so there are several."""
        h, w = self.han.shape; keep = cv2.resize(ok.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST); A, B = (np.fft.rfft2((lambda q: (q - q.mean()) * self.han * keep)(cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32))) for q in (g, m)); R = B * np.conj(A)
        r = cv2.GaussianBlur(np.fft.irfft2(R / (np.abs(R) + 1e-3 * np.abs(R).max() + 1e-6), (h, w)).astype(np.float32), (3, 3), 0); r[0, 0] = r[:2, :2].min(); out = []
        for _ in range(n):
            i, j = np.unravel_index(int(r.argmax()), r.shape); out.append((2 * int(j - w if j > w // 2 else j), 2 * int(i - h if i > h // 2 else i))); r[np.ix_(np.arange(i - 2, i + 3) % h, np.arange(j - 2, j + 3) % w)] = -1
        return out

    # ---- what moves ----
    def find(self, F, ox, oy):
        H, W = F.shape; n, lab, st, ce = cv2.connectedComponentsWithStats(F); t, dt = self.eye.t, self.eye.dt; seen = []
        for i in np.argsort(-st[1:, 4])[:14] + 1:
            a, b, w, h, area = st[i]
            if area < 9: break
            mask = lab[b:b + h, a:a + w] == i; b0, a0, b1, a1 = max(0, b - 2), max(0, a - 2), b + h + 2, a + w + 2; now, old = self.eye.img[b0:b1, a0:a1], self.M[oy:oy + H, ox:ox + W][b0:b1, a0:a1]      # edges now, or only in the map?
            rough = [float(cv2.absdiff(cv2.dilate(q, K3), cv2.erode(q, K3)).max(2)[2:-2, 2:-2].mean()) if min(q.shape[:2]) > 5 else 0. for q in (now, old)]
            if rough[1] > 1.6 * rough[0] + 6: self.M[oy + b:oy + b + h, ox + a:ox + a + w][mask] = self.eye.img[b:b + h, a:a + w][mask]; self.N[oy + b:oy + b + h, ox + a:ox + a + w][mask] = 6; continue      # what stood there has left: mend the map
            if area > .04 * H * W: continue
            m = cv2.moments(mask.astype(np.uint8), True); A = m["m00"]; sxx, syy, sxy = m["mu20"] / A, m["mu02"] / A, m["mu11"] / A; q = np.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2); l1, l2 = (sxx + syy) / 2 + q, max(.1, (sxx + syy) / 2 - q)
            seen.append((ox + ce[i][0], oy + ce[i][1], 3.46 * np.sqrt(l1), 3.46 * np.sqrt(l2), .5 * np.arctan2(2 * sxy, sxx - syy)))
        me, f = self.me, 1.
        if me is not None and self.boost and self.top and me.v > 5: f = self.top / me.v if self.cmd[0][1] != 3 and me.v > 1.3 * self.top else (self.fast or me.v) / me.v if self.cmd[0][1] == 3 else 1.      # boost comes and goes at once
        go = lambda o: f if o is me else 1.
        pairs = sorted((np.hypot(o.x + go(o) * o.vx * dt - s[0], o.y + go(o) * o.vy * dt - s[1]) + .5 * abs(o.L - s[2]) + (0 if o is me else 3 + (1.5 * me.L if me and o.age < 3 else 0)), j, k) for j, o in enumerate(self.movers) for k, s in enumerate(seen)); used, got = set(), set(); steer = self.cmd[0][0]
        for d, j, k in pairs:
            o = self.movers[j]
            if o is self.me and self.size and not .5 < seen[k][2] / self.size[0] < 1.8: continue
            if j in got or k in used or d > .7 * o.L + 14 + .6 * o.v * dt + (30 if o.age < 2 else 0) + 1.2 * max(0, t - o.t - dt) * max(self.top or 0, o.v, 100): continue
            got.add(j); used.add(k); x, y, L, B, ax = seen[k]; dd = max(dt, t - o.t); vx, vy = (x - o.x) / dd, (y - o.y) / dd; v = float(np.hypot(vx, vy)); to = np.arctan2(vy, vx); moved = v * dd; near = o.h
            if o is self.me: near = o.h + self.w * steer * dt * min(1, o.v / (.25 * (self.top or 1) + 1))
            if near is None: h = to if moved > 3 else None
            else:
                rev = o is self.me and self.back; h = near
                if L > 1.3 * B: h = near + .65 * wrap(2 * (ax - near)) / 2                                     # the long side shows the heading, up to a half turn
                if moved > .3 * L and not rev:
                    e_ = float(wrap(to + (self.w * steer * dt / 2 if o is self.me else 0) - h)); o.odd = o.odd + 1 if abs(e_) > 2 else 0; h += .35 * e_ if abs(e_) < 2 else e_ if o is not self.me or o.odd > 4 else 0      # going backwards for a moment is not turning round
            turn = float(wrap(h - o.h)) / dd if h is not None and o.h is not None else 0.
            if o.age > 2 and v > 15:
                o.vote = float(np.clip(.97 * o.vote + (np.clip(turn * steer, -2, 2) * .5 if abs(steer) == 1 else 0), -6, 8)); sl = float(np.hypot(*self.shift))
                if sl > 3 and dd < 1.5 * dt:                                                # the camera stays with us: along its way we go as far as it does. What stays put near the edge of the screen is a number
                    along = (vx * self.shift[0] + vy * self.shift[1]) * dd / sl; keeps = abs(along - sl) < 3 + .15 * moved; o.vote += (1.2 if abs(x - ox - W / 2) < .3 * W and abs(y - oy - H / 2) < .3 * H else -3) if keeps else -1.
            o.gone += moved; o.x, o.y, o.vx, o.vy, o.h, o.t, o.turn = float(x), float(y), vx, vy, h, t, turn; o.v = v if o.age < 2 else .4 * o.v + .6 * v; o.age += 1; o.L += .2 * (L - o.L); o.B += .2 * (B - o.B)
        for k, s in enumerate(seen):
            if k not in used and len(self.movers) < 24: self.movers.append(Mover(float(s[0]), float(s[1]), (s[2], s[3]), t))
        for j, o in enumerate(self.movers):
            if j not in got and o.t < t and o is self.me: o.x += f * o.vx * dt; o.y += f * o.vy * dt; o.vx *= f; o.vy *= f; o.v *= f
        self.movers = [o for o in self.movers if t - o.t < (.25 if o.age < 3 else 1.3 if o is self.me else .7)]
        if self.me is not None and self.me not in self.movers: self.me = None
        if self.me is not None and abs(self.shift[0]) + abs(self.shift[1]) > 5 and self.me.v < .15 * (self.top or 0): self.me.vote -= 1      # the camera moves on and this stays behind
        far = lambda o: np.hypot(o.x - o.at[0], o.y - o.at[1]); good = [o for o in self.movers if o.age >= 3 and o.h is not None and far(o) > .8 * o.L and o.L > 5]; quick = max((o.v for o in good), default=0); good = [o for o in good if o.v > .25 * quick or o is self.me]
        if good:
            cx, cy = ox + W / 2, oy + H / 2; val = lambda o: o.vote + .8 * (o is self.me) - .6 * np.hypot(o.x - cx, o.y - cy) / W + .4 * min(3, far(o) / o.L) - (1 if self.size and not .6 < o.L / self.size[0] < 1.6 else 0) - 8 * max(0, t - o.t - .1); o = max(good, key=val)
            if o is not self.me and (self.me is None or val(o) > val(self.me) + (1 if self.me.t < t else 2.5)): self.me = o; self.fresh_me = True

    # ---- how it drives ----
    def learn(self):
        o, (steer, how) = self.me, self.cmd[0]; e = self.eye
        if o.t < e.t or o.age < 3: return
        self.size = (o.L, o.B) if self.size is None else (self.size[0] + .1 * (o.L - self.size[0]), self.size[1] + .1 * (o.B - self.size[1])); lim = 4 * self.eye.img.shape[1]
        v = float(np.hypot(o.vx, o.vy)); hows, self.hows = self.hows, (self.hows + [how])[-3:]
        if v < lim and 3 in hows + [how]: self.fast = self.fast if hows[-2:] + [how] != [3, 3, 3] else v if self.fast is None else self.fast + .3 * (v - self.fast)
        elif v < lim: self.top = v if self.top is None else max(v * .3 + self.top * .7, self.top * .9995) if v < 1.5 * self.top else self.top * 1.3
        if abs(steer) == 1 and self.was == steer and o.v > .3 * (self.top or 1e9) and not self.back: q = o.turn * steer; self.w += .08 * (np.clip(q, .3, 9) - self.w) if q > 0 else 0
        self.was = steer
    was = 0; hows = [0, 0, 0]

    def road(self):
        """The part of the map around us as a grid: road, how far from its edge, and how far along it from the car."""
        o = self.me; L, B = self.size or (o.L, o.B); c = self.cell = int(max(2, min(5, round(B / 3)))); top = max(self.top or 0, o.v, 40); R = int(np.clip(2.2 * max(top, .6 * (self.fast or 0)) + 4 * L, 90, 90 * c)); h, w = self.N.shape
        x0, y0 = int(np.clip(o.x - R, 0, w - 2 * R - 1)), int(np.clip(o.y - R, 0, h - 2 * R - 1)); P = self.M[y0:y0 + 2 * R:c, x0:x0 + 2 * R:c]; N = self.N[y0:y0 + 2 * R:c, x0:x0 + 2 * R:c]; Q = codes(P); G = len(Q); gx, gy = (o.x - x0) / c, (o.y - y0) / c
        yy, xx = np.ogrid[:G, :G]; r = np.hypot(yy - gy, xx - gx) * c; ring = (r > .75 * L) & (r < 1.3 * L) & (N > 0); q = Q[ring]
        if self.fresh_me:                                                            # a start is always on the road: look at the ground where our car was first seen
            sx, sy, k = int(o.at[0]), int(o.at[1]), int(1.4 * L) + 1; ya, xa = max(0, sy - k), max(0, sx - k); q0, n0 = codes(self.M[ya:sy + k, xa:sx + k]), self.N[ya:sy + k, xa:sx + k]; yy, xx = np.ogrid[:q0.shape[0], :q0.shape[1]]; r0 = np.hypot(yy + ya - sy, xx + xa - sx); q0 = q0[(r0 > .7 * L) & (r0 < 1.3 * L) & (n0 > 0)]
            if len(q0) > 20:
                f = np.bincount(q0, minlength=16384).astype(np.float32) / len(q0)
                if self.hist is None or self.born < 25 and f[self.lut].sum() < .2: k = int(f.argmax()); self.hist = np.where(self.fat(np.arange(16384) == k), f, 0); self.hist[k] = 1.; self.lut = self.fat(self.hist > .03)
        if len(q) > 5 and self.hist is not None and self.fresh % 5 == 0:
            f = np.bincount(q, minlength=16384).astype(np.float32) / len(q)
            if f[self.lut].sum() > .9: self.hist += .04 * (f - self.hist); self.lut = self.fat(self.hist > .03)
        self.fresh_me = False
        if self.hist is None: return None
        blank = N == 0; road = (self.lut[Q] & ~blank).astype(np.uint8); body = r < .75 * L; n = int(round(.9 * B / c)) | 1; K = np.ones((max(3, n), max(3, n)), np.uint8); self.share = float(road[ring].mean()) if ring.any() else 1.
        road = cv2.morphologyEx(cv2.copyMakeBorder(road, 9, 9, 9, 9, cv2.BORDER_REPLICATE), cv2.MORPH_CLOSE, K)[9:-9, 9:-9]; road = cv2.morphologyEx(road, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if self.share > .4: road[body] = 1
        if self.wild:                                                                # the brief tells us to pick things up: what lies on the road is no hole in it
            n, lb, st, _ = cv2.connectedComponentsWithStats(1 - road, connectivity=4); road[(st[:, 4] < (1.3 * L / c) ** 2)[lb]] = 1
        q = Q[(road == 0) & ~blank]; side = np.bincount(q, minlength=16384) > .1 * len(q); wide = self.fat(side)[Q] | blank      # the usual ground beside the road; other things right across it are paint: a finishing line
        n = int(round(1.7 * L / c)) | 1; more = cv2.morphologyEx(cv2.copyMakeBorder(road, n, n, n, n, cv2.BORDER_REPLICATE), cv2.MORPH_CLOSE, np.ones((n, n), np.uint8))[n:-n, n:-n]; road = road | (more & ~wide)
        clear = np.minimum(cv2.distanceTransform(road | (blank & self.slides).astype(np.uint8), cv2.DIST_L2, 3), 999) * c; out, lab = cv2.distanceTransformWithLabels(1 - road, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        h = self.trail[-1][2] if self.trail else o.h; ux, uy = np.cos(h), np.sin(h); sx, sy = int(np.clip(gx, 0, G - 1)), int(np.clip(gy, 0, G - 1)); front = np.zeros((G, G), np.uint8)
        if not road[sy, sx]:                                                         # off the road: the way back on, a little ahead of the nearest place
            z = np.argwhere(road > 0)
            if not len(z): return None
            d = np.hypot(z[:, 0] - gy, z[:, 1] - gx) - .5 * np.clip((z[:, 0] - gy) * uy + (z[:, 1] - gx) * ux, -2 * L / c, 2 * L / c); sy, sx = (int(q) for q in z[int(d.argmin())])
        k = int(2.5 * L / c); a, b = max(0, sy - k), max(0, sx - k); q = clear[a:sy + k + 1, b:sx + k + 1] * (blank[a:sy + k + 1, b:sx + k + 1] == 0); q = q - .3 * c * np.hypot(np.arange(len(q))[:, None] + a - sy, np.arange(q.shape[1])[None] + b - sx); i, j = np.unravel_index(int(q.argmax()), q.shape); ex, ey, sx, sy = sx, sy, int(j) + b, int(i) + a      # the middle of the road there
        h = self.along(x0 + sx * c, y0 + sy * c, o, L); ux, uy = np.cos(h), np.sin(h); i = np.arange(1, int(12 * L / c)); a = np.arange(18) * np.pi / 18; ax, ay = np.cos(a), np.sin(a); arm = []      # the shortest way across the road shows how it runs
        for s in (1, -1):
            px, py = sx + s * np.outer(ax, i), sy + s * np.outer(ay, i); q = (px < 0) | (py < 0) | (px >= G) | (py >= G) | (road[np.clip(py, 0, G - 1).astype(int), np.clip(px, 0, G - 1).astype(int)] == 0); arm.append(np.where(q.any(1), q.argmax(1), len(i)))
        j = int((arm[0] + arm[1] - 1. * L / c * np.abs(-np.sin(a) * ux + np.cos(a) * uy)).argmin()); fx, fy = -ay[j], ax[j]
        if fx * ux + fy * uy < 0: fx, fy = -fx, -fy
        if not self.trail or np.hypot(self.trail[-1][0] - x0 - sx * c, self.trail[-1][1] - y0 - sy * c) > .4 * L: self.trail = self.trail[-2000:] + [(x0 + sx * c, y0 + sy * c, float(np.arctan2(fy, fx)))]
        self.fwd = float(np.arctan2(fy, fx)); free = road.copy(); bx, by = sx - fx * .8 * L / c, sy - fy * .8 * L / c; q = 1.5 * L / c      # a wall behind that place, right across the road
        for s, n in ((1, arm[0][j] + q), (-1, arm[1][j] + q)): cv2.line(free, (int(bx), int(by)), (int(bx + s * ax[j] * n), int(by + s * ay[j] * n)), 0, 3)
        free[sy, sx] = 1; sx, sy = (ex, ey) if free[ey, ex] and (ex - bx) * fx + (ey - by) * fy > 2 else (sx, sy)
        front[sy, sx] = 1; seen = front.copy(); far = np.zeros((G, G), np.float32); S, X = np.ones((3, 3), np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)); reach = int(min(2.6 * R, 2.7 * max(top, (self.fast or 2.2 * top) if self.boost else 0) + 4 * L) / c)      # no further than we can get: on a closed course the place behind us is the furthest of all
        for i in range(1, reach):
            front = cv2.dilate(front, S if i % 5 in (1, 3) else X) & free & (1 - seen)
            if i % 8 == 0 and not front.any(): break
            seen |= front; far += front * np.float32(i)
        m = road > 0; near = np.zeros(lab.max() + 1, np.float32); near[lab[m]] = far[m]; rim = np.zeros(len(near), bool); rim[lab[m & (cv2.dilate(blank.astype(np.uint8), K3) > 0)]] = True; free = blank & rim[lab] & self.slides      # where the road runs out of the picture it goes on
        self.grid = (x0, y0, c, G); return clear, np.where(free, 0, out) * c, np.where(m, far, near[lab]) * c

    def along(self, x, y, o, L):
        """Which way the course runs here: as it did a moment ago; after a jump, as it did when we were here before; at the start, the way the car stands."""
        if not self.trail: return float(o.h)
        q = np.array(self.trail); d = np.hypot(q[:, 0] - x, q[:, 1] - y); i = int(d.argmin()); return float(q[-1, 2] if d[-1] < 3 * L or d[i] > 4 * L else q[i, 2])

    def fat(self, m):
        m = m.reshape(16, 32, 32)
        for ax in range(3): m = m | np.roll(m, 1, ax) | np.roll(m, -1, ax)
        return m.ravel()

    def pace(self):
        """Full speed without the boost."""
        return max(self.top or 0, 40., self.me.v if not self.boost or not self.top else 0)

    def speeds(self):
        """Speed over the next steps for every way to use the pedals: (what to press, speeds)."""
        gas, brake = self.keys[:2]; v, top = self.me.v, self.pace(); t = np.arange(1, T + 1) * DT; out = []
        go = lambda v0, s: np.minimum(max(top, v0 * .98), v0 + .8 * top * s) if gas else np.full(len(s), top)
        out.append((0, go(v, t)))
        for how, cut, rate in ((1, .4, .45), (1, 1.2, .45), (2, .4, 1.5), (2, .9, 1.5)):
            if gas and v > (.15 if how == 1 else .4) * top: low = np.maximum(0, v - rate * top * t); at = max(0, v - rate * top * cut); out.append((how, np.where(t <= cut, low, go(at, np.maximum(0, t - cut)))))
        if self.boost and v > .5 * top and self.me.age > 8:
            fast = self.fast or 2.2 * top
            for cut in (.4, 1.): out.append((3, np.where(t <= cut, fast, top)))
        return out

    def plan(self, maps):
        o = self.me; clear, outd, far = maps; x0, y0, c, G = self.grid; L, B = self.size; top = max(self.top or 0, o.v, 40.); (s0, h0), modes = self.cmd[1], self.speeds(); top = self.pace(); now = o.v if not self.boost or not self.top else self.fast or 2.2 * top if h0 == 3 else min(o.v, top)
        turn = lambda v: self.w * np.minimum(1, v / (.25 * top)); v0 = modes[0][1][0] if h0 == 0 else o.v; x, y, h = o.x, o.y, o.h
        for _ in range(4): h += turn(now) * s0 * .05; x += np.cos(h) * now * .05; y += np.sin(h) * now * .05       # until this reply counts, the last one does
        A = np.array([(a, b) for a in (0, -1, 1, -.5, .5) for b in (9, 0, -1, 1)], float); n = len(A); A = np.tile(A, (len(modes), 1)); V = np.repeat(np.stack([v for _, v in modes]), n, 0); hows = np.repeat([h_ for h_, _ in modes], n); M = len(A)
        x, y, h = np.full(M, x), np.full(M, y), np.full(M, h); good = far - 2.5 * outd - 1.5 * np.maximum(0, .5 * B + .35 * L - clear); X, Y = np.zeros((M, T)), np.zeros((M, T)); cell = lambda u, u0: np.clip((u - u0) / c, 0, G - 1).astype(int)
        lost = abs(wrap(o.h - self.fwd)) > 1.3
        for i in range(T):
            v = V[:, i]; w = turn(v)
            if i < 2: s_ = A[:, 0]                                                     # the first moves are given, after them each try follows the road by itself
            else:
                q = np.maximum(1.2 * L, .45 * v); val = np.stack([good[cell(y + np.sin(h + k * w * .3) * q, y0), cell(x + np.cos(h + k * w * .3) * q, x0)] - (0 if k else -1) for k in (-1, 0, 1)]); s_ = val.argmax(0) - 1.
                if lost: e_ = wrap(self.fwd - h); s_ = np.where(np.abs(e_) > .7, np.sign(e_), s_)      # facing the wrong way: turn round first
                if i < 5: s_ = np.where(A[:, 1] == 9, s_, A[:, 1])
            h = h + s_ * w * DT; x = x + np.cos(h) * v * DT; y = y + np.sin(h) * v * DT; X[:, i], Y[:, i] = x, y
        i, j = cell(Y, y0), cell(X, x0); od, cl = outd[i, j], clear[i, j]; ded = (3 * (od > 0) + 2 * np.minimum(1.5, od / L) + 1. * np.clip(1 - cl / (.5 * B + .35 * L), 0, 1)) * np.linspace(1, .6, T)
        for m in self.movers:
            if m is o or m.age < 4 or m.h is None or not .4 * L < m.L < 3 * L or m.v > 3 * top or np.hypot(m.x - m.at[0], m.y - m.at[1]) < m.L or np.hypot(m.x - o.x, m.y - o.y) < .6 * L: continue
            tt = .2 + np.arange(1, T + 1) * DT; rx, ry = X - m.x - m.vx * tt, Y - m.y - m.vy * tt; cs, sn = np.cos(m.h), np.sin(m.h); dist = np.hypot((rx * cs + ry * sn) / (.5 * (L + m.L) + .3 * L), (ry * cs - rx * sn) / (.5 * (B + m.B) + .35 * B)); ded = ded + 3 * np.clip(2 * (1.3 - dist), 0, 1) * (tt < 1.4)      # an oval: there is room to pass beside it
        J = far[i[:, -1], j[:, -1]] + .5 * far[i[:, 14], j[:, 14]] - 1.5 * DT * (ded * np.maximum(top, V)).sum(1) + .3 * np.minimum(clear[i[:, 9], j[:, 9]], 1.2 * L) - .03 * top * (np.abs(A[:, 0]) + .5 * np.abs(A[:, 0] - s0)) - .02 * top * (hows > 0) + (1.5 * top * np.cos(h - self.fwd) if lost else 0); b = int(J.argmax())
        return float(J[b]), A[b], int(hows[b]), np.stack([X[b], Y[b]], 1), float(ded[b].sum())

    def step(self):
        self.see(); return self.drive()

    def drive(self):
        p = self.prog(); gas, brake, left, right = self.keys; o = self.me; side = lambda s: right if s > 0 else left if s < 0 else None
        def do(s, how, q): self.cmd = [self.cmd[1], (s, how)]; return q
        if o is None or o.h is None:
            self.why = "looking for our car"; self.stall += 1; self.path = []
            if gas and self.stall > 25 and self.stall % 20 < 6: return do(0., 2, p.hold(brake, 400))
            return do(0., 0, p.hold(gas, 400))
        self.learn(); maps = self.road()
        if maps is None or self.size is None: self.why = "looking for the road"; return do(0., 0, p.hold(gas, 400))
        slow = o.v < .06 * max(self.top or 0, 30) or self.eye.t - o.t > .5; self.stall = self.stall + 1 if slow and not self.back else 0
        if self.stall > 7 and not self.back: self.back = 7; self.turned = 1 if self.eye.t * 5 % 2 < 1 else -1; self.stall = 0
        J, A, how, self.path, ded = self.plan(maps)
        if self.back:
            self.back -= 1; self.why = "held up: backing off"; s = -np.sign(A[0]) or self.turned; return do(-s if brake else s, 2, p.hold([brake, side(s)], 400))
        self.why = f"speed {o.v:.0f}/{self.top or 0:.0f}, turns {self.w:.1f}, " + ("on the road", "easing off", "braking", "boosting")[how] + ("" if self.share > .4 else ", off the road")
        ped = [(gas,), (None,), (brake,), (gas, self.boost)][how]; s = float(A[0])
        for i in range(5):
            s_ = s if i < 3 or A[1] == 9 else float(A[1])
            if abs(s_) == .5: p.hold([*ped, side(s_)], 50).hold([*ped], 50)
            else: p.hold([*ped, side(s_)], 100)
        return do(s, how, p)

    def marks(self):
        if self.me is None or self.M is None: return []
        k = self.eye.k; ox, oy = self.at; f = lambda x, y, c: ((x - ox) * k, (y - oy) * k, c); out = [f(x, y, (0, 255, 255)) for x, y in self.path[::3]]; o = self.me
        if o.h is not None: out += [f(o.x + np.cos(o.h) * q, o.y + np.sin(o.h) * q, (255, 0, 255)) for q in (0, o.L)]
        return out + [f(m.x, m.y, (255, 0, 0)) for m in self.movers if m is not o]

class Car(Skill):
    """Which view is it? From behind (or a road that only scrolls down) is Drive's; a flat world our car turns in is Circuit's."""
    def __init__(self, a): super().__init__(a); self.drive = Drive(a); self.top = Circuit(a); self.now = lanes.Lanes(a) if lanes.wanted(a.brief) else self.drive; self.hop = self.now if self.now is not self.drive else None; self.yes = self.no = 0; self.sure = False; self.went = (0, 0); self.good = 0; self.tried = 0; self.wait = 0; self.down = 0; self.at_home = 0; self.alive_ = None; self.call = 0.; self.calls = 0
    def __getattr__(self, k): return getattr(self.__dict__["now"], k) if "now" in self.__dict__ else (_ for _ in ()).throw(AttributeError(k))
    def living(self):
        """How much of the page the game takes up: the box round all that ever moved."""
        d = self.eye.diff[::4, ::4] > 18; self.alive_ = d.copy() if self.alive_ is None or self.alive_.shape != d.shape else self.alive_ | d; r, q = np.flatnonzero(self.alive_.mean(1) > .02), np.flatnonzero(self.alive_.mean(0) > .02)
        return max(.1, (r[-1] - r[0] + 1) * (q[-1] - q[0] + 1) / d.size) if len(r) and len(q) else 1.

    def step(self):
        c, e = self.top, self.eye
        if self.now is self.hop:                                                       # the brief speaks of changing lanes: right if the road goes straight up the screen
            if self.hop.road is not None or self.hop.n < 25: return self.hop.step()
            self.now = self.drive; self.hop = None
        part = self.living() if self.now is c or not self.sure else 1.
        if self.now is c:
            c.see(); self.no = self.no + 1 if c.miss > .12 * part else max(0, self.no - .3)
            self.good = self.good + (c.miss < .04 * part and c.me is not None)
            if c.me is not None: self.a.next_look = e.t + 3                            # we are driving: there is no menu to click away
            self.since += 1; idle = self.since > 50 and (c.top or 0) < 10                   # nothing has driven for ten seconds: a mistake
            if self.no < 12 + min(self.good, 200) / 5 and not idle: return c.drive()
            self.now = self.drive; self.yes, self.no, self.went, self.good = -5, 0, (0, 0), 0; self.drive.__init__(self.a)
        elif not self.sure:
            ok = c.see(); dx, dy = c.shift; side_ = abs(dx) > 2
            if ok and c.miss < .04 * part and (dx or dy or .0003 < e.change < .02):          # judged on the living part of the page; with nothing sliding, only a car or two may move
                far = [o for o in c.movers if o.age >= 3 and o.h is not None and np.hypot(o.x - o.at[0], o.y - o.at[1]) > 1.3 * o.L and .012 * e.gray.shape[1] < o.L < .2 * e.gray.shape[1] and 1.2 * o.L < o.v < 3 * e.gray.shape[1] and (abs(o.x - o.at[0]) > .25 * abs(o.y - o.at[1]) or c.miss < .006 and e.change < .01 and abs(o.y - o.at[1]) > 4 * o.L)]      # straight up or down could be traffic on a road that scrolls
                self.went = self.went[0] + dx, self.went[1] + dy; side = (dx or dy) and (abs(self.went[0]) > max(.03 * e.gray.shape[1], .12 * abs(self.went[1])))      # a road that scrolls by only ever comes straight down, and its dashes look the same going up
                self.yes += 1 if side else 1 + any(np.hypot(o.x - o.at[0], o.y - o.at[1]) > 4 * o.L for o in far) if far and not (dx or dy) else 0
            elif e.change > .03 * part: self.no += 1; self.yes = max(0, self.yes - 2)
            if self.yes >= 3 + self.no / 3: self.now = c; self.no = self.since = 0; return c.drive()
            if ok and c.miss < .01 and len(c.movers) < 3 and abs(dy) > 2 and self.no < 3 and c.me is not None and c.me.L > .035 * e.gray.shape[1] and self.tried < 3 and self.at_home < 8:             # straight up so far: steer along the road and see whether the view turns with us
                q = c.drive(); self.tried += abs(c.cmd[1][0]); return q
            self.down += abs(dy) if ok and not side_ else 0
            if self.down > 2.5 * e.gray.shape[0] or self.at_home > 8: self.no = 99                                       # a road that scrolls by
            if self.no > 25: self.sure = True; c.new_world()                                     # nothing like a flat world: stop looking
            elif self.yes > 0 and self.wait < 12 and self.at_home < 8: self.wait += 1; self.drive.why = "which view is this?"; return self.prog().hold(self.drive.keys[0], 400)
        q, d = self.drive.step(), self.drive
        if d.deaf() and e.t > self.call:                                                 # the race is over: ask for the next one, with the key the brief names
            k = self.b.start[::-1] or ["Enter", "Space"]; self.calls += 1; self.call = e.t + min(60, 5 * self.calls); d.ear[:] = 0; d.why = "the car does not listen: asking for a new race"
            return self.prog().tap(k[(self.calls - 1) % len(k)], 100, 100).hold(d.keys[0], 200)
        d = self.drive; self.at_home = self.at_home + 1 if d.flat and d.me and not getattr(d, 'lost', True) else 0; return q      # the other skill knows its way
