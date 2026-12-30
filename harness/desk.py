"""What thinking games without a grid share: the text on the page, waiting until it stands still, typing, and pressing whatever leads
to the next game. The brief often names a button ("Click Play Again"); we look for that very text on the page."""
import re
import cv2, numpy as np
import labels, reader
from skills import Skill
labels.letters(); reader.net()                                                                # draws the fonts now, not during the first reply
GO = r"^(?:new|play|try|start|next|continue|again|restart|retry|replay|begin|deal|ok|reset|go)\b"

class Line:
    """One line of writing: where it is, and its marks grouped into words."""
    def __init__(self, hat, sign, marks, k=1.0): self.k = k; self.sign = sign; self.marks = marks; self.x0, self.y0, self.x1, self.y1 = min(m[0] for m in marks), min(m[1] for m in marks), max(m[0] + m[2] for m in marks), max(m[1] + m[3] for m in marks); self.looks = [hat[y:y + h, x:x + w] for x, y, w, h, _ in marks]; self.h = float(np.median([m[3] for m in marks]))
    def words(self):
        """(first mark, one past the last) of every word."""
        out = []; i = 0
        for w in labels.words(self.marks): out.append((i, i + len(w))); i += len(w)
        return out
    def spot(self, i, j): m = self.marks[i:j]; return self.k * (m[0][0] + m[-1][0] + m[-1][2]) / 2, self.k * (min(q[1] for q in m) + max(q[1] + q[3] for q in m)) / 2

class Desk(Skill):
    own_start = True; name = "desk"; MOVED = 4e-4
    def __init__(self, a):
        super().__init__(a); self.wait = 0.0; self.calm = 0; self.old = None; self.reader = labels.Letters(); self.lines_ = self.words_ = None; self.good = None; self.tried = []; self.trying = None; self.asked = -9.0; self.rounds = 0
        said = re.findall(r"\b(?:[Cc]lick|[Pp]ress|[Tt]ap|[Hh]it|[Cc]hoose|[Ss]elect|or)(?:ing)? (?:on )?(?:the )?[\"'“]?([A-Z][\w']*(?: [\w']+){0,2})", self.b.text); self.names = []
        for s in said:                                                          # "Start quiz to", "Start quiz", "Start": the longest that is on the page counts
            w = s.split(); self.names += [" ".join(w[:n]) for n in range(len(w), 0, -1) if re.match(GO, " ".join(w[:n]).lower()) and " ".join(w[:n]) not in self.names]
        self.names = [n for n in self.names if n.lower() not in ("new", "play again after", "enter")]; self.keys = [k for k in self.b.start if k not in ("Escape",)]
    def step(self):
        e = self.eye; t = e.t; self.a.still_since = self.alive = t; self.lines_ = self.words_ = None
        if t < self.wait: return None
        self.calm = self.calm + 1 if self.old is not None and self.old.shape == e.gray.shape and float((cv2.absdiff(self.old, e.gray) > 18).mean()) < self.MOVED else 0; self.old = e.gray; return self.play()
    def go(self, p, more=0.0): p.commit = True; self.wait = self.eye.t + .2 + p.ms / 1000 + more; self.calm = 0; self.old = None; return p

    # -- the text on the page
    def lines(self):
        if self.lines_ is None: k = max(1.0, self.eye.W / 1100); g = cv2.cvtColor(self.eye.full, cv2.COLOR_BGR2GRAY); g = g if k == 1 else cv2.resize(g, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA); self.lines_ = [Line(hat, sign, m, k) for sign, hat, l in labels.marks(g) for m in [l] if m]
        return self.lines_
    def words(self):
        """Every word on the page, read by the small network of reader.py."""
        if self.words_ is None: e = self.eye; k = max(1.0, e.W / 960); g = cv2.cvtColor(e.full if k == 1 else cv2.resize(e.full, (round(e.W / k), round(e.H / k)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY); self.words_ = reader.read(g, k)
        return self.words_
    def find(self, name): return max(self.finds(name), default=None)
    def finds(self, name):
        """Everywhere a name of one or more words is written: (likeness, x, y). Words that stand alone, as on a button, are preferred."""
        parts = [re.sub(r"[^A-Z0-9]", "", q) for q in name.upper().split()]; rows = {}; out = {}
        for w in self.words(): rows.setdefault((w.row, w.light), []).append(w)
        for r in rows.values():
            for i in range(len(r)):
                for some in ([parts, ["".join(parts)]] if len(parts) > 1 else [parts]):
                    q = r[i:i + len(some)]
                    if len(q) < len(some) or any(b.x - a.x - (a.w + b.w) / 2 > 1.5 * a.h for a, b in zip(q, q[1:])): continue
                    s = [w.like(c) for w, c in zip(q, some)]; x0, x1 = q[0].x - q[0].w / 2, q[-1].x + q[-1].w / 2; near = sum(o not in q and (abs(o.x - o.w / 2 - x1) < o.h or abs(o.x + o.w / 2 - x0) < o.h) for o in r); v = min(s) - .1 * near
                    if min(s) > .6: k = round((x0 + x1) / 40), round(q[0].y / 20); out[k] = max(out.get(k, (0,)), (v, (x0 + x1) / 2, q[0].y))
        return list(out.values())

    # -- typing
    def type(self, p, text):
        """Fast typing: one frame for each letter, and a pause only between two equal ones."""
        old = None
        for c in text:
            if c == old: p.hold((), 50)
            p.hold(c, 50); old = c
        return p.hold((), 50)
    def erase(self, p, n):
        p.tap("End", 50, 50)                                                     # a click may have put the cursor in the middle
        for _ in range(n): p.tap("Backspace", 50, 50)
        return p
    def boxes(self):
        """Empty boxes one could type into: wider than high, one even colour inside, with an outline or a colour of their own."""
        im = self.eye.full; H, W = im.shape[:2]; g = cv2.morphologyEx(im, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(2); n, _, st, _ = cv2.connectedComponentsWithStats((g < 10).astype(np.uint8), connectivity=4); out = []
        for x, y, w, h, a in st[1:]:
            if .06 * W < w < .8 * W and 16 <= h < .14 * H and w > 1.8 * h and a > .9 * w * h: out.append((float(x + w / 2), float(y + h / 2), int(w), int(h)))
        return sorted(out, key=lambda b: -b[2] * b[3])

    # -- on to the next game
    def led(self):
        """The game goes on: what we pressed last was the right thing."""
        if self.trying: self.good = self.trying; self.trying = None
        self.tried = []; self.rounds = 0
    def onward(self, why):
        """Press what could start or go on: what worked before, a name from the brief that is on the page, the keys, any button."""
        t = self.eye.t; self.why = why
        if t < self.asked + .9: return None
        self.asked = t; todo = []; p = self.prog()
        for n in self.names:
            for s in sorted(self.finds(n), reverse=True): todo.append(("name", n, s[1:]))
        self.miss = 0 if todo else getattr(self, "miss", 0) + 1
        if self.names and not todo and not self.rounds and self.miss < (6 if self.good and self.good[0] == "name" else 3) and not self.keys: self.why = f"{why}: waiting for the button"; return None      # the button may come after some fireworks
        todo.sort(key=lambda q: -len(q[1])); todo += [("key", k, None) for k in self.keys]
        if self.rounds or not todo: todo += [("spot", (round(x / 20), round(y / 20)), (x, y)) for x, y in self.eye.buttons()] + [("key", "Enter", None)]
        if self.good and self.good[0] == "spot" and not self.rounds and all(q[:2] != self.good for q in todo):
            self.late = getattr(self, "late", 0) + 1
            if self.late < 5: self.why = f"{why}: waiting for the button"; return None      # the one that led on the last time will come
        self.late = 0
        if self.good: todo.sort(key=lambda q: q[:2] != self.good)
        mark = lambda q: q[:2] + ((round(q[2][0] / 20), round(q[2][1] / 20)) if q[2] else (),)      # the same words may be on a second button, in a question that opened
        q = next((q for q in todo if mark(q) not in (self.tried[-3:] if q[0] == "name" and len(self.tried) < 12 else self.tried)), None)      # a name from the brief gets another chance after some other tries
        if q is None: self.tried = []; self.rounds += 1; return self.go(p.tap("Home"))      # the page may have been scrolled
        self.tried.append(mark(q)); self.trying = q[:2]; self.why = f"{why}: {q[0]} {q[1]}"
        return self.go(p.tap(q[1]) if q[0] == "key" else p.click(*q[2]).hold((), 50, (3, 3)), .3)
