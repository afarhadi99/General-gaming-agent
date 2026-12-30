"""Flying games with one button: a flap throws us up, gravity pulls us down, and walls with openings scroll toward us.

Three parts, each measured from the picture while we play:
  where we are   a small picture of ourselves is searched for near the height our own flaps predict
  how we fly     between two flaps the height is a parabola, so lift and gravity are one straight-line fit over all sightings
  what comes     every opening is followed from the edge of the screen, so it is well known long before we reach it
Then a table over (moment, time since the last flap, height) is filled backwards from the horizon. It holds the best that can still
be done from every state, so the flaps for the next 200 ms are read straight out of it. The work is the same for every frame."""
import cv2, numpy as np
from skills import Skill
from vision import Blob

SLOT = .05                                                                     # inputs change at most every 50 ms
class Flap(Skill):
    name = "flap"
    def __init__(self, a):
        super().__init__(a); self.flaps, self.seen, self.locked, self.bad, self.beat = [], [], False, 0, 0.0
        self.look = self.x = self.sure = self.y = None; self.votes, self.spread, self.ys, self.proof = {}, {}, [], 0
        self.walls, self.pace, self.floor = [], None, None
        self.A = np.diag([.003, .0005]); self.B = self.A @ np.array([self.p["flap_v"], self.p["fall_g"]]); self.up, self.g = self.p["flap_v"], self.p["fall_g"]      # in screen heights
    def marks(self): return [(self.x or 0, self.y or 0, (0, 0, 255))] + [(x, y, (255, 0, 0)) for w in self.walls for x in (w["x"], w["x"] + w["w"]) for y in (w["top"], w["bot"])]

    # ---- how we fly
    def flown(self, t):
        """(a, b) so that the height at t is start - lift * a + gravity * b. The start is the same for all t after the first flap."""
        F = [f for f in self.flaps if f <= t + 1e-6]
        if not F: return None
        return t - F[0], sum((z - a) ** 2 for a, z in zip(F, F[1:] + [t])) / 2
    def moved(self, t): f = self.flown(t); return None if f is None else (f[1] * self.g - f[0] * self.up) * self.eye.H
    def begun(self):
        """The start height that fits our latest sightings best, newest first."""
        t = self.eye.t; w = [.7 ** round((t - t0) * 5) for t0, _ in self.seen]; return sum((y - self.moved(t0)) * v for (t0, y), v in zip(self.seen, w)) / sum(w)
    def pairs(self, S, new):
        """Each rise or fall between two sightings is one equation for lift and gravity."""
        A, B = self.A.copy(), self.B.copy()
        for i, (t, y) in enumerate(S):
            for t0, y0 in S[:i] if i == len(S) - 1 or not new else ():
                if .3 < t - t0 < 1.1: p, q = self.flown(t0), self.flown(t); r = np.array([p[0] - q[0], q[1] - p[1]]); A += np.outer(r, r); B += r * (y - y0) / self.eye.H
        up, g = np.linalg.solve(A, B); return A, B, min(.9, max(.25, up)), min(3, max(.8, g))
    def lock(self):
        """Do the latest sightings fit our flaps? A few must fit the lift and gravity we believe in; with six or more those are measured afresh."""
        t, H, S = self.eye.t, self.eye.H, [s for s in self.seen if self.flown(s[0])]; old = self.A, self.B, self.up, self.g
        for n in range(len(S), 2, -1):
            Q = S[-n:]; self.A, self.B, self.up, self.g = self.pairs(Q, False) if n > 5 else old; off = [y - self.moved(t0) for t0, y in Q]
            if (n > 5 or Q[0][0] > t - .9) and max(off) - min(off) < .02 * H and max(y for _, y in Q) - min(y for _, y in Q) > .015 * H: self.safe, self.since, self.seen = old, t, Q; return True
        self.A, self.B, self.up, self.g = old; return False
    def place(self, y):
        """Take in a sighting. Returns our best height now, or None while sightings and flaps don't fit together."""
        t, H = self.eye.t, self.eye.H; m = self.moved(t)
        if m is None: return None
        if self.locked:
            if y is not None and abs(y - m - self.begun()) > .035 * H: self.bad += 1; y = None
            elif y is not None: self.bad = 0
            elif t - self.seen[-1][0] > 1: self.bad = 9
            if self.bad > 2:                                                   # we crashed, or that was not us
                if t - self.since < 1.5: self.A, self.B, self.up, self.g = self.safe      # it never really fitted, so forget what it taught us
                self.locked, self.bad, self.seen, self.walls = False, 0, [], []; return None
        if y is not None: self.seen = [s for s in self.seen if s[0] > t - 1.7] + [(t, y)]
        if not self.locked:
            self.locked = y is not None and self.lock()
            if not self.locked: return None
        elif y is not None: self.A, self.B, self.up, self.g = self.pairs(self.seen, True)
        return self.moved(t) + self.begun()

    # ---- where we are
    def find(self, lo, hi, guess):
        e = self.eye; k, H = e.k, e.H; look = self.look
        if look is None and self.sure: self.look, self.x = look, _ = self.sure; self.ys = []
        if look is not None:                                                   # we know what we look like: search our own column for it
            h, w = look.shape[:2]; top = max(lo, guess - .07 * H - h * k / 2) if guess is not None else lo; end = min(hi, guess + .07 * H + h * k / 2) if guess is not None else hi
            x0 = max(0, int(self.x / k - w * (1.1 if guess is None else .75))); y0 = max(0, int(top / k)); strip = e.img[y0:int(end / k) + 1, x0:x0 + int(w * (2.2 if guess is None else 1.5)) + 1]
            if strip.shape[0] > h and strip.shape[1] >= w:
                if getattr(self, "turned_of", None) is not look: self.turned_of = look; self.turned = [cv2.warpAffine(look, cv2.getRotationMatrix2D((w / 2, h / 2), -q, 1), (w, h), borderMode=cv2.BORDER_REPLICATE) for q in (0, 25, 50, 80, -25, -50, -80)]      # many flyers tilt as they rise and fall
                v, at = max((cv2.minMaxLoc(cv2.matchTemplate(strip, z, cv2.TM_CCOEFF_NORMED))[1::2] for z in self.turned), key=lambda q: q[0])
                if v > .62:
                    self.ys = self.ys[-7:] + [y0 + at[1]]; self.proof += len(self.ys) > 1 and .004 * H < abs(self.ys[-1] - self.ys[-2]) * k < .3 * H
                    if len(self.ys) > 3 and max(self.ys[-4:]) - min(self.ys[-4:]) >= 3: self.alive = e.t       # we can see ourselves move, so the game is running
                    if self.proof > 15: self.sure = (look, self.x)
                    if len(self.ys) == 8 and max(self.ys) - min(self.ys) < 2: self.proof = 0; self.look = None; self.votes = {round(self.x / 12) + i: -30 for i in (-1, 0, 1)}; self.x = None; return None      # it never moves, so it is not us
                    return Blob((x0 + at[0] + w / 2) * k, (y0 + at[1] + h / 2) * k, w * k, h * k, w * h * k * k, (0, 0, 0))
            return None
        # not known yet: we are the small thing that bobs up and down at one x, so vote for columns where something small keeps moving
        self.born = getattr(self, "born", e.t); ok = lambda b: .012 * H < b.h < .16 * H and .015 * e.W < b.w < .16 * e.W and .05 * e.W < b.x < .55 * e.W and lo < b.y < hi - .02 * H
        small = [b for b in e.movers() if ok(b)] if e.t > self.born + 1.2 else []                              # titles fade out in the first second
        for q in self.votes: self.votes[q] *= .97
        for b in small: q = round(b.x / 12); self.votes[q] = self.votes.get(q, 0) + 1; self.spread.setdefault(q, []).append(b.y)
        s = lambda b: sum(self.votes.get(round(b.x / 12) + i, 0) for i in (-1, 0, 1))
        if not small: return None
        m = max(small, key=s); self.x = m.x if self.x is None else .85 * self.x + .15 * m.x
        moved = sum((self.spread.get(round(m.x / 12) + i, [])[-8:] for i in (-1, 0, 1)), [])
        if s(m) > 4 and len(moved) > 5 and np.std(moved) > .012 * H and .6 < m.w / m.h < 2.4 and m.top > lo + .05 * H and m.bottom < hi - .1 * H:
            y, x, h, w = int(m.y / k), int(m.x / k), int(m.h / k / 2) + 1, int(m.w / k / 2) + 1; patch = e.img[y - h:y + h, max(0, x - w):x + w]
            if patch.size and patch.std(axis=(0, 1)).max() > 22: self.look = patch.copy(); self.x = m.x        # a patch of plain sky would match everywhere
        return m

    # ---- what comes
    def watch(self, lo, hi):
        """Follow every wall that has an opening. A wall differs from the usual colour of its rows, which also holds in front of hills and clouds."""
        e = self.eye; k, H, W, t = e.k, e.H, e.W, e.t; img = e.img; r0, r1 = int(lo / k), int(hi / k)
        h, w = img.shape[:2]; out = []
        usual = np.sort(img[:, ::6], axis=1)[:, w // 12:w // 12 + 1]; fg = cv2.inRange(cv2.absdiff(img, cv2.resize(usual, (w, h), interpolation=cv2.INTER_NEAREST)), (0, 0, 0), (30, 30, 30)) == 0
        col = fg[r0:r1].mean(0) > .45; edge = np.flatnonzero(np.diff(np.concatenate([[0], cv2.morphologyEx(col.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))[0], [0]])))
        for a, z in zip(edge[::2], edge[1::2]):
            if z - a < .02 * w or z - a > .4 * w: continue
            solid = (fg[:, a + (z - a) // 4:max(a + (z - a) // 4 + 1, z - (z - a) // 4)].mean(1) > .8).astype(np.uint8)[:, None]; n = max(3, h // 40)
            solid = cv2.morphologyEx(cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((n, 1), np.uint8))[:, 0]; on = np.flatnonzero(solid)
            if not len(on): continue
            cut = np.flatnonzero(np.diff(on) > .08 * h)
            if not len(cut): continue
            c = max(cut, key=lambda c: on[c + 1] - on[c]); out.append((a * k, z * k, (on[c] + 1) * k, on[c + 1] * k, (on[-1] + 1) * k))
        pace = self.pace or .25 * W; used = set()
        for u in self.walls:
            want = u["x"] - pace * (t - u["t"]); near = [(abs(q[0] - want), i) for i, q in enumerate(out) if i not in used and q[0] > 0 and q[0] < u["x"] + 3 * k and abs(q[2] - u["top"]) + abs(q[3] - u["bot"]) < .06 * H and abs(q[0] - want) < (.03 if self.pace else .15) * W]
            u["x"], u["t"] = want, t
            if near:
                _, i = min(near); used.add(i); q = out[i]; u["n"] += 1; u["x"] += (q[0] - want) * max(.25, 1 / u["n"]) if u["n"] > 1 else 0
                u["w"] = max(u["w"], q[1] - q[0]); u["tops"].append(q[2]); u["bots"].append(q[3]); u["top"], u["bot"] = float(np.median(u["tops"][-15:])), float(np.median(u["bots"][-15:]))
                u["last"] = (t, q[0])
                if u["n"] >= 4 and t - u["t0"] > .5: u["pace"] = (u["x0"] - q[0]) / (t - u["t0"])
        for i, q in enumerate(out):
            clear = q[0] > (self.x or .25 * W) + .05 * W                       # beside us we stand in the opening ourselves, and would misjudge it
            if i not in used and q[0] > 0 and clear and all(abs(q[0] - u["x"]) > .06 * W for u in self.walls): self.walls.append({"x": q[0], "x0": q[0], "t0": t, "t": t, "n": 1, "w": q[1] - q[0], "top": q[2], "bot": q[3], "tops": [q[2]], "bots": [q[3]], "last": (t, q[0])}); self.floor = q[4]
        P = [u["pace"] for u in self.walls if "pace" in u and u["pace"] > .03 * W]; self.pace = .7 * (self.pace or P[0]) + .3 * P[0] if P else self.pace
        wide = max((u["w"] for u in self.walls), default=0)
        self.walls = [dict(u, w=wide) if u["x"] + u["w"] > .97 * W else u for u in self.walls if u["x"] + u["w"] > (self.x or 0) - .12 * W and not (u["n"] < 3 and t - u["last"][0] > .5)]

    # ---- what to do
    def danger(self, T, Y, bw, bh, lo, hi):
        """How bad it is to be at each height Y at each moment T (seconds from now): one row per moment."""
        H, W = self.eye.H, self.eye.W; C = np.zeros((len(T), len(Y))); soft = self.p["flap_soft"] * H; aim = np.full(len(T), (lo + hi) / 2); todo = np.ones(len(T), bool); me = self.x
        for u in sorted(self.walls, key=lambda u: u["x"]):
            left = u["x"] - (self.pace or .25 * W) * T; right = left + u["w"]; tight = (left < me + bw + self.p["flap_nose"] * W) & (right > me - bw - self.p["flap_tail"] * W); wide = (left < me + bw + 2 * self.p["flap_nose"] * W + .01 * W) & (right > me - bw - 2 * self.p["flap_tail"] * W - .01 * W)
            room = (np.minimum(Y - u["top"], u["bot"] - Y) - bh)[None]; hit = room < 0; c = np.where(hit, 100 - 1500 * room / H, np.clip(1 - room / soft, 0, 1) ** 2 + 10 * np.clip(1 - room / (.2 * soft + 1e-9), 0, 1))
            C += c * (tight + .1 * (wide & ~tight))[:, None]; mine = todo & (right > me - bw); aim[mine] = (u["top"] + u["bot"]) / 2; todo &= ~mine
        C += .05 * np.abs(Y[None] - aim[:, None]) / H; edge = np.maximum(lo + bh - Y, Y - hi + bh); C += np.where(edge > -.015 * H, 100 + 1500 * np.maximum(0, edge) / H, 0)[None]; return C
    def plan(self, y, n, bw, bh, lo, hi):
        """Best flaps for the four slots that start 200 ms from now, by filling the table backwards from the horizon."""
        H = self.eye.H; N, M = 60, 25; step = H / 320; Y = np.arange(lo, hi + step, step); up, g = self.up * H, self.g * H; ns = np.arange(M)
        C = self.danger(.2 + np.arange(1, 2 * N + 1) * SLOT / 2, Y, bw, bh, lo, hi); v = -up + g * SLOT * ns; ys = np.arange(len(Y))[None]
        def shift(d): d = d / step; i = np.floor(d).astype(int); a = np.clip(ys + i[:, None], 0, len(Y) - 1); return a, np.minimum(a + 1, len(Y) - 1), (d - i)[:, None]
        half, whole = shift(v * SLOT / 2 + g * SLOT ** 2 / 8), shift(v * SLOT + g * SLOT ** 2 / 2); nxt = np.minimum(ns + 1, M - 1)[:, None]; V = np.zeros((M, len(Y))); go = [None] * N
        for j in range(N - 1, -1, -1):
            c, E = C[2 * j], V + C[2 * j + 1]; Q = c[half[0]] * (1 - half[2]) + c[half[1]] * half[2] + E[nxt, whole[0]] * (1 - whole[2]) + E[nxt, whole[1]] * whole[2]      # what each state leads to when we don't flap; row 0 has just flapped
            go[j] = Q; V = Q.copy(); V[2:] = np.minimum(Q[2:], Q[0] + .02)     # the key must come up before it can go down again
        keys = []; n = min(M - 1, n); self.worth = float(np.interp(y, Y, V[n]))
        for j in range(4):
            flap = n >= 2 and np.interp(y, Y, go[j][0]) + .02 < np.interp(y, Y, go[j][n]); n = 0 if flap else n; keys.append(flap); y += v[n] * SLOT + g * SLOT ** 2 / 2; n = min(M - 1, n + 1)
        return keys
    def press(self, keys):
        p, t = self.prog(), self.eye.t; self.flaps = [f for f in self.flaps if f > t - 6] + [t + .2 + i * SLOT for i, f in enumerate(keys) if f]
        for f in keys: p.hold(self.b.jump or "Space" if f else (), 50)
        return p
    def step(self):
        e, t = self.eye, self.eye.t; H, k = e.H, e.k; full = e.background().mean(1) > .7; bands, s = [], None      # rows that are not floor or ceiling
        for i, f in enumerate(list(full) + [True]):
            if not f and s is None: s = i
            elif f and s is not None: bands.append((i - s, s)); s = None
        size, r0 = max(bands) if bands else (len(full), 0); lo, hi = r0 * k, (r0 + size) * k
        if self.floor and self.floor > hi: hi = self.floor
        guess = self.moved(t) + self.begun() if self.locked else None
        me = self.find(lo, hi, guess); self.saw = me.y if me and self.look is not None else None; self.y = y = self.place(self.saw); self.watch(lo, hi)
        if self.x is not None and self.locked and self.saw is not None: self.x += .1 * (me.x - self.x)
        if y is None:                                                          # hover by the clock, faster when we look low, so that we bob in place and stand out. After a crash this also presses restart
            self.why = "hovering until I know how I fly"; keys = []; last = max(self.flaps, default=-9); beat = 2 * self.up / self.g * (1 if self.saw is None else .6 if self.saw > (lo + hi) / 2 else 1.3)
            for i in range(4):
                at = t + .2 + i * SLOT; keys.append(at - last >= beat - SLOT / 2); last = at if keys[-1] else last
            return self.press(keys)
        h, w = self.look.shape[:2]; bh, bw = h * k / 2 + self.p["flap_edge"] * H, w * k / 2
        y1 = y + self.moved(t + .2) - self.moved(t); n = round((t + .2 - max(f for f in self.flaps if f <= t + .2 + 1e-6)) / SLOT); keys = self.plan(y1, n, bw, bh, lo, hi)
        self.why = f"height {y:.0f}, {len(self.walls)} walls, gravity {self.g:.2f}, lift {self.up:.2f}, risk {self.worth:.1f}"; return self.press(keys)
