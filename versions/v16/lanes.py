"""A straight road from above where every press moves the car one lane over. Traffic comes from ahead or from behind.

The road is the widest band of columns that keep one colour from top to bottom. What differs from its column's colour is a car.
Ours stays at its height and jumps sideways when we press. Every lane gets a time until something hits us there; go where it is longest.
"""
import re
import cv2, numpy as np
from skills import Skill
from drive import pedals

def wanted(brief):
    """Does the brief say that a press changes lanes?"""
    return bool(re.search(r"(?:press|tap|switch|chang|hop|jump|mov|one|each)[^.]*\blanes?\b|\blanes?\b[^.]*(?:per press|each press|at a time)", brief.controls, re.I))

class Box:
    def __init__(s, x, y, w, h, t): s.x, s.y, s.w, s.h, s.t = x, y, w, h, t; s.vy = None; s.age = 0; s.vote = 0.

class Lanes(Skill):
    name = "lanes"
    def __init__(self, a):
        super().__init__(a); self.keys = pedals(self.b); self.road = None; self.boxes = []; self.me = None; self.width = None; self.n = self.blind = self.missing = 0; self.pressed = []; self.fast = {}; self.calm = 0; self.size = None; self.last = None; self.why = "looking for the road"

    def look(self):
        """The road's columns and the boxes on it."""
        I = self.eye.img; H, W = I.shape[:2]; S = I[::4]; mid = np.median(S, 0); same = (np.abs(S.astype(np.int16) - mid).max(2) < 24).mean(0); q = (mid.astype(np.int32) + 8) // 16 @ np.array([1024, 32, 1]); good = same > .55; best = None
        if good.any():
            for c in np.unique(q[good]):
                on = np.flatnonzero(good & (np.abs(mid - mid[good & (q == c)].mean(0)).max(1) < 14)); cut = np.flatnonzero(np.diff(on) > .05 * W); 
                for a, b in zip(on[np.r_[0, cut + 1]], on[np.r_[cut, len(on) - 1]]):
                    n = ((on >= a) & (on <= b)).sum(); s = n * (1 - .8 * abs((a + b) / 2 / W - .5)) * (0 if n < .12 * W or a < 3 and b > W - 4 else 1) * (.3 if mid[on[0]].min() > 235 else 1)
                    if s > 0 and (best is None or s > best[0]): best = (s, int(a), int(b))
        if best and (self.road is None or self.blind > 8 or abs(best[1] - self.road[0]) + abs(best[2] - self.road[1]) < .06 * W): self.road = best[1:]; self.mid = mid; self.blind = 0
        else: self.blind += 1
        if self.road is None: return False
        a, b = self.road; D = (np.abs(I[:, a:b + 1].astype(np.int16) - self.mid[None, a:b + 1]).max(2) > 40).astype(np.uint8); D = cv2.morphologyEx(D, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)); n, _, st, _ = cv2.connectedComponentsWithStats(D); t, dt = self.eye.t, self.eye.dt; seen = [(a + x + w / 2, y + h / 2, w, h) for x, y, w, h, s in st[1:] if w > .022 * W and h > .022 * W and s > .5 * w * h and w < .6 * (b - a)]
        old, new = list(self.boxes), []
        for x, y, w, h in sorted(seen, key=lambda s: -s[2] * s[3]):
            c = [(abs(o.y + (o.vy or 0) * dt - y) + .5 * abs(o.x - x), i) for i, o in enumerate(old) if abs(o.w - w) < 8 and abs(o.x - x) < (.3 * (b - a) if o is self.me else 1.2 * w) and abs(o.y + (o.vy or 0) * dt - y) < (12 if o is self.me else .12 * H if o.vy is not None else .4 * H)]
            if not c: new.append(Box(x, y, w, h, t)); continue
            o = old.pop(min(c)[1]); d = max(dt, t - o.t); cut_ = min(y - h / 2, o.y - o.h / 2) < 2 or max(y + h / 2, o.y + o.h / 2) > H - 3; vy = ((y + h / 2) - (o.y + o.h / 2) if y - h / 2 < 2 or o.y - o.h / 2 < 2 else (y - h / 2) - (o.y - o.h / 2)) / d
            if abs(x - o.x) > .5 * w and self.pressed and np.sign(x - o.x) == self.pressed[0][1] and abs(vy) < 40: o.vote += 4; self.width = abs(x - o.x) if self.width is None else .7 * self.width + .3 * abs(x - o.x) if abs(x - o.x) < 1.6 * self.width else self.width
            o.vote = min(6, .98 * o.vote + (.25 if abs(vy) < 6 else -.8)); o.vy = vy if o.vy is None else .4 * o.vy + .6 * vy; o.x, o.y, o.w, o.h, o.t = x, y, w, h, t; o.age += 1; new.append(o)
        self.boxes = new + [o for o in old if t - o.t < .35]; best = max((o for o in self.boxes if o.age >= 3), key=lambda o: o.vote, default=None)
        self.me = best if best is not None and best.vote > .7 else None
        return True

    def step(self):
        e, p = self.eye, self.prog(); gas, brake, left, right = self.keys; self.n += 1; t = e.t; known = self.look(); hold = lambda: p.hold(gas if self.n % 12 else None, 50).hold(gas, 350)      # let go now and then: some games only notice the press
        self.pressed = [q for q in self.pressed if t - q[0] < .75]; self.calm = self.calm + 1 if e.change < .001 else 0
        def go(s): self.pressed.append((t, s)); self.last = t; k = right if s > 0 else left; return p.hold([gas, k], 100).hold(gas, 300)
        if not known: self.why = "looking for the road"; return hold()
        a, b = self.road; H, W = e.gray.shape
        if self.me is None:
            self.missing += 1; self.why = "looking for our car"
            if self.missing % 7 == 5: k = self.missing // 7; turn = int(np.ceil((np.sqrt(8 * k + 9) - 1) / 2)); return go(-1 if turn % 2 else 1)      # one to the left, two to the right, three to the left ...
            return hold()
        self.missing = 0; m = self.me; step = self.width or 1.35 * m.w; seen = [o for o in self.boxes if o is not m and o.age >= 0]
        for o in seen:                                                                # how fast cars come in each lane, to know where there is least warning
            if o.vy is not None and o.age >= 2: k = int(round((o.x - a) / step - .5)); self.fast[k] = max(.985 * self.fast.get(k, 0), abs(o.vy))
        def until(x, t0=0., t1=9.):
            """When a car reaches us if we are at x between t0 and t1."""
            first = 9.
            for o in seen:
                if abs(o.x - x) > .5 * (o.w + m.w) + 2: continue
                gap = .5 * (o.h + m.h) + .02 * H; d = o.y - m.y; v = o.vy if o.vy is not None else (0 if abs(d) < gap else -np.sign(d) * self.fast.get(int(round((o.x - a) / step - .5)), .5 * H))      # a new one: as fast as the last one in its lane
                if abs(d) < gap: enter, leave = 0., 9. if abs(v) < 5 else (gap + d * np.sign(v)) / abs(v) if d * v > 0 else (gap + abs(d)) / abs(v)
                elif d * v >= 0: continue
                else: enter, leave = (abs(d) - gap) / abs(v), (abs(d) + gap) / abs(v)
                if leave > t0 and enter < t1: first = min(first, max(0., enter))
            return first
        def worth(x):
            k = int(round((x - a) / step - .5)); see = max(H - m.y, m.y) if not seen else H - m.y if np.mean([o.y > m.y for o in seen]) > .5 else m.y; warn = see / max(1, self.fast.get(k, 1)); return min(until(x), 3.) - 1.2 * max(0, 1.1 - warn)
        tries = [(worth(m.x) + .3, 0)]
        for s in (-1, 1):
            for n in (1, 2, 3):
                x = m.x + s * n * step
                if not a - 2 < x - m.w / 2 or not x + m.w / 2 < b + 3 or until(x, .1 + .2 * (n - 1), .45 + .2 * n) < .45 + .2 * n and until(x) < until(m.x) + .3: break
                tries.append((worth(x) - .12 * n, s))
        v, s = max(tries); self.why = f"{min(9, until(m.x)):.1f} s clear here, {len(seen)} cars, " + ("stay" if not s else "go right" if s > 0 else "go left")
        if s and not (self.pressed and t - self.pressed[-1][0] < .35): return go(s)      # wait until the last press has shown
        return hold()
    def marks(self):
        k = self.eye.k; f = lambda x, y, c: (x * k, y * k, c); H = self.eye.gray.shape[0]
        return ([f(x, y, (0, 0, 255)) for x in self.road for y in range(0, H, 20)] if self.road else []) + [f(o.x, o.y, (0, 255, 255) if o is self.me else (255, 0, 0)) for o in self.boxes]
