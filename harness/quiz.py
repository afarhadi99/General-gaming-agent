"""Sums on the screen: read them, work them out, type the answer or click it."""
import re
import numpy as np
from desk import Desk
from labels import ALL, DIGIT
CHARS = DIGIT + "+-×÷=/*?x"; OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a / b if b else None}

def solve(text):
    """The number a line of signs asks for: "12+7", "12+7=", "3*?=12". None if it is no sum."""
    s = re.sub(r"[=?]+$", "", text) if not re.search(r"\?.*=\s*\d", text) else text
    m = re.fullmatch(r"(-?\d+)((?:[-+*/]\d+)+)", s)
    if m:
        n = [float(m[1])]; ops = []
        for o, v in re.findall(r"([-+*/])(\d+)", m[2]):
            if o in "*/": n[-1] = OPS[o](n[-1], float(v))
            else: n.append(float(v) if o == "+" else -float(v))
            if n[-1] is None: return None
        return tidy(sum(n))
    m = re.fullmatch(r"(\d+|\?)([-+*/])(\d+|\?)=(\d+)", s)
    if not m or [m[1], m[3]].count("?") != 1: return None
    a, o, b, c = m[1], m[2], m[3], float(m[4]); v = float(b if a == "?" else a)
    if a == "?": r = {"+": c - v, "-": c + v, "*": c / v if v else None, "/": c * v}[o]
    else: r = {"+": c - v, "-": v - c, "*": c / v if v else None, "/": v / c if c else None}[o]
    return None if r is None else tidy(r)
def tidy(v): return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.2f}".rstrip("0")

class Quiz(Desk):
    name = "quiz"
    def __init__(self, a):
        super().__init__(a); self.asked_ = None; self.none = 0; self.dead = {}; self.same = 0; self.box = None; self.right = 0; self.choose = not self.b.types and "click" in self.b.point and not self.b.has(r"\b(?:type|write|enter) (?:the|your|an?|in)\b"); self.send = not self.b.has(r"\bwithout pressing enter\b") and not self.choose
    def sums(self):
        """Every sum on the page as (height of its digits, how sure, its text, line), the biggest first."""
        out = []
        for l in self.lines():
            n = len(l.marks)
            if not 3 <= n <= 24 or l.h < 8: continue
            plain = [c for c in self.reader.read(l.looks, ALL)[0]]
            for i, j in [(0, n), *self.cuts(l)]:
                if j - i < 3 or sum(c.isalpha() and c not in "OoIlSsZzBxX" for c in plain[i:j]) > .2 * (j - i): continue
                text, sure = self.reader.read(l.looks[i:j], CHARS); tall = max(m[3] for m in l.marks[i:j]); q = ""
                for m, c in zip(l.marks[i:j], text):                                # a flat bar is a minus, whatever it looks like
                    q += "-" if m[2] > 1.6 * m[3] and m[3] < .3 * tall else "*" if c in "x×" else "/" if c == "÷" else c
                if sure > .7 and sure > self.reader.read(l.looks[i:j], ALL)[1] - .05 and solve(q) is not None: out.append((tall, sure, q, l, i, j)); break
        return sorted(out, key=lambda s: (not re.search(r"[=?]", s[2]), -round(s[0] / 4), -s[1]))      # "3/15" may only count the questions
    @staticmethod
    def cuts(l):
        """Parts of a line that may hold the sum when there are words beside it: "Question: 3 + 4"."""
        w = l.words(); return [(w[k][0], w[-1][1]) for k in range(1, min(4, len(w)))] + ([(w[0][0], w[-2][1])] if len(w) > 2 else [])
    def play(self):
        t = self.eye.t; found = self.sums()
        if not found:
            self.none += 1; self.why = "no sum on the page"; return self.onward("no sum on the page") if self.none > 3 and self.calm else None
        self.none = 0; tall, sure, text, l, i, j = found[0]
        if self.dead.get(text, 0) > 1 and len(found) > 1: found = [f for f in found if self.dead.get(f[2], 0) < 2] or found; tall, sure, text, l, i, j = found[0]
        if self.asked_ and self.asked_[0] == text and t < self.asked_[1] + 1.6: return None      # the page still shows the sum we just answered
        if not self.asked_ or self.asked_[0] != text: self.right += 1; self.same = 0; self.led()
        else: self.same += 1
        if self.same > 3: self.dead[text] = 2; self.same = 0; self.asked_ = None; return self.onward("the page does not take the answer")
        ans = solve(text); p = self.prog(); self.why = f"{text} is {ans}"
        if self.choose:
            spot = self.answer(ans, l)
            if spot: self.asked_ = (text, t); return self.go(p.click(*spot))
            if self.same < 1 and not self.b.types: self.same += 1; return None
        if self.same % 2 and self.boxes(): x, y = self.boxes()[0][:2]; p.click(x, y)
        if self.same: self.erase(p, 6)
        self.type(p, ans)
        if self.send: p.tap("Enter", 50, 50)
        self.asked_ = (text, t + p.ms / 1000); return self.go(p)
    def answer(self, ans, q):
        """Where the answer is written among the choices."""
        best = None
        for l in self.lines():
            for i, j in l.words():
                if l is q or j - i != len(ans) or l.h < 7: continue
                text, sure = self.reader.read(l.looks[i:j], DIGIT + "-")
                if text == ans and sure > .7 and (best is None or sure > best[0]): best = (sure, *l.spot(i, j))
        return best and best[1:]
