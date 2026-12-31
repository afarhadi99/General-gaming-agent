"""Driving, for any game with a vehicle and a gas pedal or steering: we stay where we are in the picture and the world comes towards us.
Nothing here knows a particular game: it holds the gas and heads for where the ground under us goes on."""
import math
import cv2, numpy as np
from skills import Wander

class Hand(Wander):
    name = "drive"
    def step(self): return self.drive_on(self.b.dirs) if self.b.gas and self.b.dirs else super().step()
    def ahead(self):
        """Where does the ground we stand on go on? From -1 (far left) to 1 (far right), or None if we cannot tell. Works for a road, a track or a lane."""
        g = cv2.resize(self.eye.img, (96, 60), interpolation=cv2.INTER_AREA).astype(np.int16); near = g[44:57, 26:70].reshape(-1, 3); q = near // 24; c, n = np.unique(q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2], return_counts=True)
        i = int(n.argmax())
        if n[i] < .12 * len(q): return None                                    # no colour covers the ground
        s = near[(q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]) == c[i]].mean(0); same = (np.abs(g - s).sum(2) < 60); out = []
        for y0, y1, w in ((22, 30, 1.0), (30, 38, 1.4), (38, 46, .8)):          # far, middle, close
            row = same[y0:y1].mean(0) > .5; xs = np.flatnonzero(row)
            if 4 < len(xs) < 80:                                                # ground all over says nothing
                runs = np.split(xs, np.flatnonzero(np.diff(xs) > 4) + 1); r = max(runs, key=lambda r: len(r) - .6 * abs(r.mean() - 47.5)); out.append((w, (r.mean() - 47.5) / 48))
        return sum(w * x for w, x in out) / sum(w for w, _ in out) if out else None
    def drive_on(self, d):
        """Hold the gas and steer for where the ground goes on. If the picture stands still we are stuck: back out and turn."""
        t, e, p = self.eye.t, self.eye, self.prog(); gas = self.b.gas; back = d.get("down"); x = self.ahead(); self.stuck = getattr(self, "stuck", 0) + 1 if e.change < .004 else 0; self.push = (0, 0)
        if self.stuck > 12: self.stuck = -8; self.flip = not getattr(self, "flip", False)
        if self.stuck < 0: self.why = "stuck: backing out"; return p.hold([k for k in (back, d.get("left" if self.flip else "right")) if k], 400)
        if x is None: x = .35 * math.sin(t / 1.7)                              # nothing to go by: weave
        self.bend = .5 * getattr(self, "bend", 0.0) + .5 * x; u = max(-1, min(1, 2.2 * self.bend)); ms = min(200, 50 * round(abs(u) * 4)); self.why = f"driving on, the way goes {x:+.2f}"
        if ms: p.hold([gas, d.get("right" if u > 0 else "left")], ms)
        return p.hold(gas, 400 - ms)
