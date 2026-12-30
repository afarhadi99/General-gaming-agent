"""Word games: guess a whole word from coloured answers, guess a word letter by letter, type words before they land."""
import re
import cv2, numpy as np
import wordbook
from board import Cells
from desk import Desk
from labels import AT
from reader import CODE
SPOTS = [CODE[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]

wordbook.book(); wordbook.pairs()
HUES = {"red": 0, "orange": 15, "gold": 23, "yellow": 28, "green": 60, "cyan": 90, "blue": 110, "purple": 140, "pink": 165}
NUMBER = {"three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
def pick(a):
    b = a.brief
    if b.has(r"\bfall(?:s|ing)?\b|\bbefore (?:it|they)\b|\btyp(?:e|ing) (?:the|each|every|as many) (?:\w+ )?words?\b|\bwords? (?:per|a) minute\b"): return Typing(a)
    if b.has(r"\bletter by letter\b|\bhangman\b|\b(?:guess|pick|choose) (?:a|one|the)? ?letters?\b|\bletter (?:that|which) is not\b") and not b.has(r"\b(?:right|correct|another|wrong) (?:place|spot|position)\b"): return Hang(a)
    return Guess(a)

class Guess(Desk):
    """A grid of letters. Every answer has a colour for the right place, one for another place and one for not in the word."""
    name = "guess a word"
    def __init__(self, a):
        super().__init__(a); low = self.b.text.lower(); m = re.search(r"\b(\w+)[- ]letter", low); self.n = NUMBER.get(m[1], 5) if m else 5; self.brain = wordbook.Guesser(self.n); self.cells = Cells(); self.sent = None; self.box = None; self.hue = {2: 60, 1: 28}; self.fresh()
        for part in re.split(r"[,.;]", low):                                    # which colour says what
            cs = [c for c in HUES if re.search(rf"\b{c}\b", part)]
            if len(cs) == 1 and re.search(r"\b(?:right|correct|exact) (?:place|spot|position)", part) and "not" not in part: self.hue[2] = HUES[cs[0]]
            elif len(cs) == 1 and re.search(r"\b(?:another|wrong|other|different|elsewhere|misplaced)\b", part): self.hue[1] = HUES[cs[0]]
    def fresh(self): self.brain.reset(); self.row = 0; self.sent = None; self.cells.at = None; self.none = 0; self.over = False; self.refused = 0
    def colours(self):
        """Hue, strength and brightness of the ground of every cell: what most of the cell is, not the letter on it."""
        x0, y0, px, py, _, R, C = self.cells.at; w, h = self.cells.box; f = self.eye.full; out = np.zeros((R, C, 3))
        for r in range(R):
            for c in range(C):
                x, y = self.cells.xy(r, c); q = f[int(y - .4 * h):int(y + .4 * h), int(x - .4 * w):int(x + .4 * w)].reshape(-1, 3)
                if not len(q): continue
                code = (q[:, 0].astype(int) >> 3 << 10) | (q[:, 1].astype(int) >> 3 << 5) | q[:, 2] >> 3; out[r, c] = np.median(q[code == np.bincount(code).argmax()], 0)
        return out
    def ink(self, r):
        """How much is written in each cell of a row."""
        w, h = self.cells.box; return np.array([float(self.eye.full[int(y - .3 * h):int(y + .3 * h), int(x - .3 * w):int(x + .3 * w)].max(2).std()) for x, y in (self.cells.xy(r, c) for c in range(self.n))])
    def mark(self, bgr):
        b, g, r = bgr; top, low = max(bgr), min(bgr)
        if top - low < 38 or top - low < .22 * top: return 0
        h = float(cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0, 0]); d = {k: min(abs(h - v), 180 - abs(h - v)) for k, v in self.hue.items()}; k = min(d, key=d.get); return k if d[k] < 24 else 0
    def play(self):
        t = self.eye.t
        if not self.calm: return None
        if self.over: return self.renew()
        if self.cells.at is None:
            if not self.cells.find(self.eye.full, least=(3, max(3, self.n - 1))) or self.cells.at[6] != self.n:
                self.cells.at = None; self.none += 1; self.why = "looking for the rows of letters"; return self.onward("no rows of letters") if self.none > 3 else None
            self.none = 0; self.blank = self.colours(); self.first = self.blank.copy()
        now = self.colours(); R = len(now)
        if self.sent:
            word, since = self.sent; new = np.abs(now[self.row] - self.blank[self.row]).max(1)
            marks = [self.mark(q) for q in now[self.row]]
            if (new > (6 if any(marks) else 12)).sum() >= self.n - 1 or self.box and (self.ink(self.row) > 20).all() or any(marks) and not any(self.mark(q) for q in self.blank[self.row]):
                self.sent = None; self.led(); self.brain.tell(word, marks); self.row += 1; self.refused = 0; self.why = f"{word}: {marks}, {int(self.brain.ok.sum())} words left"; self.blank = now
                if min(marks) == 2 or self.row >= R: self.over = True; self.won = min(marks) == 2
                return None
            if t < since + 1.2: return None
            self.sent = None; self.refused += 1; self.brain.refuse(word)
            if self.refused > 25: self.refused = 1; self.brain.no.clear(); self.brain.no_[:] = False      # it cannot refuse everything: something else is wrong, so try them again
        if self.row >= R: self.over = True; return None
        word = self.brain.next(self.row == R - 1)
        if word is None: self.over = True; return None
        p = self.prog()
        if self.refused or self.box is None:
            b = [q for q in self.boxes() if abs(q[1] - self.cells.xy(0, 0)[1]) > .5 * self.cells.box[1] and q[2] > 1.4 * self.cells.box[0]]      # a box to type in, if the page has one
            if self.refused > 1 and self.refused % 3 == 0 and b: self.box = b[(self.refused // 3) % len(b)]
            elif b and self.box is None and self.b.has(r"\b(?:box|field|input)\b"): self.box = b[0]
            if self.box: p.click(*self.box[:2])
        if self.refused: self.erase(p, self.n)
        self.type(p, word); p.hold((), 50).tap("Enter", 50, 50); self.sent = (word, t + .2 + p.ms / 1000); self.why = f"{word}, {int(self.brain.ok.sum())} words fit"; return self.go(p, .1)
    def renew(self):
        """This word is over. A new grid is as empty as the first one was."""
        if not self.cells.at: self.fresh(); return None
        now = self.colours()
        if np.abs(now - self.first).max() < 12: self.led(); self.fresh(); return None
        return self.onward("next word")

class Hang(Desk):
    """Places for letters, empty or filled. After each guess we look which places it fills."""
    name = "guess letters"
    def __init__(self, a): super().__init__(a); self.fresh(); self.none = 0; self.shut = self.bars = False
    def fresh(self): self.tried = []; self.said = []; self.sent = None; self.dud = 0; self.long = None; self.usual = None; self.band = None; self.was = None
    def places(self):
        """The places of the word in reading order: None if empty, or the letter in it. Only letters we have guessed can be there."""
        f = self.eye.full; k = max(1.0, f.shape[1] / 1000); f = f if k == 1 else cv2.resize(f, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA); H, W = f.shape[:2]; g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        e = np.zeros((H, W), np.uint8)
        for c in range(3): e |= cv2.Canny(f[:, :, c], 25, 70)
        cs, _ = cv2.findContours(cv2.dilate(e, np.ones((2, 2), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE); squares, bars = [], []
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if 8 <= w < .12 * W and h < max(9, .3 * w): bars.append((x, y, w, h))
        squares = [(int(x - w / 2), int(y - h / 2), int(w), int(h)) for x, y, w, h in Cells.boxes(f) if h < .16 * H and .55 * h < w < 1.6 * h]; best = None
        for kind, list_ in (("box", squares), ("bar", bars)):
            for q in self.even(list_):
                if self.band and self.said and abs(q[0][1] + q[0][3] / 2 - self.band[0]) > self.band[1]: continue      # a word stays where it is; other rows of letters may be a keyboard
                if kind == "bar" and self.usual is not None and not self.bars: continue
                v = [self.inside(g, s, kind) for s in q]
                step = [b[0] + b[2] / 2 - a[0] - a[2] / 2 for a, b in zip(q, q[1:]) if b[0] > a[0]]
                if any(a == "?" for a in v) or kind == "box" and step and max(step) > 1.5 * min(step): continue      # one of them was overlooked
                s = len(q) + (3 if kind == "box" else 0) + .5 * sum(a is not None for a in v)
                if best is None or s > best[0]: best = (s, v, q); found = kind == "bar"
        if best and self.usual is None: self.bars = found                       # boxes or lines: a game has one or the other
        return best and best[1:]
    def even(self, items):
        """Groups of things of one size on one line; lines right below each other belong together."""
        items = sorted(set(items)); keep = []
        for q in sorted(items, key=lambda q: (abs(q[2] - q[3]) > .06 * q[3] and q[3] > 12, -q[2] * q[3])):                      # an outline has an inside and an outside
            if all(abs(q[0] + q[2] / 2 - o[0] - o[2] / 2) > .5 * o[2] or abs(q[1] + q[3] / 2 - o[1] - o[3] / 2) > .5 * o[3] + 3 for o in keep): keep.append(q)
        lines = []
        for q in sorted(keep):
            for l in lines:
                p = l[-1]
                if abs(p[1] + p[3] / 2 - q[1] - q[3] / 2) < .25 * p[2] and .7 < q[2] / p[2] < 1.4 and -.1 * p[2] < q[0] - p[0] - p[2] < 2.2 * p[2]: l.append(q); break
            else: lines.append([q])
        lines = sorted(lines, key=lambda l: l[0][1]); out = []
        for l in lines:
            m = out[-1] if out else None
            if m and .7 < l[0][2] / m[-1][2] < 1.4 and 0 < l[0][1] - m[-1][1] < 1.6 * max(m[-1][3], m[-1][2]) and abs((l[0][0] + l[-1][0]) / 2 - (m[0][0] + m[-1][0]) / 2) < .7 * l[0][2]: m += l      # a long word on two lines
            else: out.append(list(l))
        return [l for l in out if 2 <= len(l) <= 20]
    def inside(self, g, s, kind):
        x, y, w, h = s; box = (x + 3, y + 3, x + w - 3, y + h - 3) if kind == "box" else (x - 2, y - int(1.5 * w), x + w + 2, y - 1); q = g[max(0, box[1]):box[3], max(0, box[0]):box[2]]
        if q.size < 40: return "?"
        d = cv2.absdiff(q, int(np.median(q))); m = (d > max(45, .45 * float(d.max()))).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); ok = [i for i in range(1, n) if st[i, 3] > .3 * min(h if kind == "box" else w, q.shape[0]) and st[i, 0] > 0 and st[i, 0] + st[i, 2] < q.shape[1]]
        if not ok: return None
        i = max(ok, key=lambda i: st[i, 4]); a, b, c, e = st[i, :4]
        if len(ok) > 2: return "?"
        look = np.where(lab[b:b + e, a:a + c] == i, d[b:b + e, a:a + c], 0).astype(np.uint8); T = self.reader.table([look])[0]; best = max("abcdefghijklmnopqrstuvwxyz", key=lambda k: max(T[AT[k]], T[AT[k.upper()]]) + (.25 if k in self.said else 0)); sure = max(T[AT[best]], T[AT[best.upper()]])
        return best if sure > .6 and best in self.said else "?"
    def play(self):
        t = self.eye.t
        if self.calm < 1: return None
        there = {n for n in self.names if self.find(n)}
        if self.said and self.usual is not None and there - self.usual: self.shut = True; self.said = []; self.sent = None; self.why = "the word is over"; return self.onward("the word is over")      # a button that was not there while we guessed
        got = self.places()
        if got and self.said and not self.shut and self.long and len(got[0]) != self.long: got = None      # something else on the page
        if not got or len(got[0]) < 3:
            self.none += 1; self.why = "looking for the word"
            if self.none > 2: self.shut = True; self.said = []; self.sent = None; return self.onward("the word is gone")
            return None
        self.none = 0; word, at = got; blank = not any(word)
        if self.sent:
            c, before, since = self.sent
            if word == before and c not in word and t < since + .35: return None
            self.sent = None
        if self.shut or blank and self.said and self.was and any(self.was): self.fresh(); self.shut = False; self.led()
        if all(word) or len(set(self.said)) > 25:
            self.dud += 1; self.why = "".join(q or "_" for q in word); self.was = word
            if self.dud > 2: self.fresh(); self.shut = True
            return self.onward("the word is found") if self.dud > 1 else None
        self.dud = 0; self.was = word; self.long = len(word); self.band = self.band or (at[0][1] + at[0][3] / 2, .7 * max(at[0][2], at[0][3])); self.usual = there if self.usual is None else self.usual; c, n = wordbook.letter(word, set(self.said))
        if c is None: self.fresh(); return self.onward("no letter left")
        self.said.append(c); self.sent = (c, word, t + .3); self.why = f"{''.join(q or '_' for q in word)}: {c}, {n} words fit"; return self.go(self.prog().tap(c, 50, 50))

class Typing(Desk):
    """Read words that move, type the one nearest to the ground."""
    name = "typing"
    def __init__(self, a): super().__init__(a); self.seen = []; self.typed = {}; self.last = -9.0; self.quiet = 0.0; self.enter = self.b.has(r"\b(?:enter|return|space)\b[^.]*\b(?:submit|send|confirm|after (?:each|every|a|the) word)"); self.last_word = ""; self.spot = None; self.unsure = False
    def play(self):
        t = self.eye.t; new, falls = [], []
        for w in self.words():
            if not 2 <= len(w.p) <= 16: continue
            o = next((q for q in self.seen if abs(q[0] - w.x) < .6 * w.h + 3 and 1.0 < w.y - q[1] < 60 and abs(q[2] - len(w.p)) < 2), None); new.append((w.x, w.y, len(w.p), o[3] + 1 if o else 0))
            if new[-1][3] >= 2: falls.append(w)
        self.seen = new
        if not falls:
            if t - self.last > 2.5: self.why = "no word is falling"; return self.onward("no word is falling")
            return None
        self.last = t; self.led(); best = None
        for w in falls:
            y = w.y; known, raw = wordbook.spell(w.p[:, SPOTS]); word = known if known[1] > raw[1] - .2 else raw
            if word[1] < .5: continue
            tries = self.typed.get(word[0], (0, -9))
            if t - tries[1] < 1.0: continue
            if tries[1] > t - 6 and tries[0] % 3 == 2 and raw[0] != word[0]: tries = self.typed.get(word[0]); word = raw       # twice it did not go away: perhaps not a word we know
            if best is None or y > best[0]: best = (y, word[0], tries); at = (w.x, w.y); unsure = raw[0].replace("l", "i") != word[0].replace("l", "i") or word[1] < .8
        if best is None: return None
        left = self.last_word if self.spot and any(abs(w.x - self.spot[0]) < .7 * w.h and 0 < w.y - self.spot[1] < .5 * self.eye.H for w in falls) else ""      # the word we typed still falls, so its letters still stand in the box
        if best[2][0] or self.unsure: left = left or self.last_word
        y, word, tries = best; self.typed[word] = ((tries[0] if t - tries[1] < 6 else 0) + 1, t); self.typed = {k: v for k, v in self.typed.items() if t - v[1] < 8}; p = self.prog()
        if left: self.erase(p, len(left) + 1)
        self.type(p, word)
        if self.enter: p.tap("Enter", 50, 50)
        self.last_word, self.spot, self.unsure = word, at, unsure; self.why = word; return self.go(p)
