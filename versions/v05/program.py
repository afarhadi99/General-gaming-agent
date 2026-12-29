"""Builds a timed input program: each step is the whole input state for some milliseconds."""
class Program:
    def __init__(self, w, h): self.w, self.h, self.steps, self.pos = w, h, [], None
    def _xy(self, x, y): return dict(x=int(max(0, min(self.w - 1, round(x)))), y=int(max(0, min(self.h - 1, round(y)))))
    def hold(self, keys=(), ms=200, at=None, button=None):
        ms = int(round(ms / 50) * 50)
        if ms <= 0: return self
        keys = [k for k in ([keys] if isinstance(keys, str) else keys or ()) if k]
        s = {"keys": list(dict.fromkeys(keys))[:8], "buttons": [button] if button else [], "duration_ms": min(ms, 10000)}
        if at is not None: self.pos = self._xy(*at)
        if self.pos: s.update(self.pos)
        self.steps.append(s); return self
    def tap(self, key, ms=100, gap=50): return self.hold(key, ms).hold((), gap)
    def click(self, x, y, button="left"): return self.hold((), 50, (x, y)).hold((), 100, (x, y), button).hold((), 50)
    @property
    def ms(self): return sum(s["duration_ms"] for s in self.steps)
