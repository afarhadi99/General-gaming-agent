"""Builds a timed input program: each step is the whole input state for some milliseconds.

Skills think in keys. Where a brief gives the job of a key to the mouse, it names a made-up key instead, and this file turns
it into pointer work: "@click" and "@right-click" press a button, "@left", "@right", "@up" and "@down" slide the pointer that
way for as long as they are held, and "@swipe-left" and its sisters are one quick drag across the middle."""
import math
VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
class Program:
    GLIDE = .9                                                      # screen heights a second that a held "@left" moves the pointer
    def __init__(self, w, h, cursor=None): self.w, self.h, self.steps, self.pos, self.cursor = w, h, [], None, cursor or (w / 2, h / 2)
    def _xy(self, x, y): return dict(x=int(max(0, min(self.w - 1, round(x)))), y=int(max(0, min(self.h - 1, round(y)))))
    def hold(self, keys=(), ms=200, at=None, button=None):
        ms = int(round(ms / 50) * 50)
        if ms <= 0: return self
        keys = [k for k in ([keys] if isinstance(keys, str) else keys or ()) if k]
        made_up = [k[1:] for k in keys if k[0] == "@" and len(k) > 1]
        if made_up:
            keys = [k for k in keys if k[0] != "@" or len(k) == 1]; button = button or ("left" if "click" in made_up else "right" if "right-click" in made_up else None)
            swipe = next((k[6:] for k in made_up if k.startswith("swipe-")), None); ways = [VEC[k] for k in made_up if k in VEC]
            if swipe: return self.swipe(swipe, max(100, min(ms, 200)))
            if ways and at is None:
                n = ms // 50; x, y = (self.pos["x"], self.pos["y"]) if self.pos else self.cursor; g = self.GLIDE * self.h * .05
                for i in range(1, n + 1): self._step(keys, 50, (x + g * i * sum(v[0] for v in ways), y + g * i * sum(v[1] for v in ways)), button)
                return self
        return self._step(keys, ms, at, button)
    def _step(self, keys, ms, at=None, button=None):
        s = {"keys": list(dict.fromkeys(keys))[:8], "buttons": [button] if button else [], "duration_ms": min(ms, 10000)}
        if at is not None: self.pos = self._xy(*at)
        if self.pos: s.update(self.pos)
        self.steps.append(s); return self
    def tap(self, key, ms=100, gap=50): return self.hold(key, ms).hold((), gap)
    def click(self, x, y, button="left"): return self.hold((), 50, (x, y)).hold((), 100, (x, y), button).hold((), 50)
    def press(self, x, y, ms, button="left"):
        """Click and hold."""
        return self.hold((), 50, (x, y)).hold((), ms, (x, y), button).hold((), 50)
    def stroke(self, points, ms=300, button="left", rest=0):
        """Press at the first point, visit the others with the button down, stay a moment if asked, let go."""
        points = list(points); self.hold((), 50, points[0]).hold((), 50, points[0], button); lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])]; total = sum(lens) or 1; n = max(1, round(ms / 50)); i, gone = 0, 0.0
        for j in range(1, n + 1):
            want = total * j / n
            while i < len(lens) - 1 and gone + lens[i] < want - 1e-6: gone += lens[i]; i += 1
            f = min(1, (want - gone) / (lens[i] or 1)) if lens else 0; a, b = points[i], points[min(i + 1, len(points) - 1)]; self.hold((), 50, (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f), button)
        return self.hold((), rest, points[-1], button).hold((), 50, points[-1])
    def drag(self, a, b, ms=250, button="left", rest=0): return self.stroke([a, b], ms, button, rest)
    def swipe(self, way, ms=150, far=.35):
        dx, dy = VEC[way]; x, y = self.w / 2, self.h / 2; r = far * min(self.w, self.h); return self.drag((x - dx * r * .5, y - dy * r * .5), (x + dx * r * .5, y + dy * r * .5), ms)
    @property
    def ms(self): return sum(s["duration_ms"] for s in self.steps)
