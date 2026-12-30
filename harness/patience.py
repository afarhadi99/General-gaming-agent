"""Solitaire in the head. A card is (rank 1 to 13) * 4 + suit; suits 0 and 1 are red, 2 and 3 black.

A position is (columns, cells, home): a column is (how many cards lie face down, the open cards from top to bottom), cells hold one card
each, home has the highest rank put away for each suit. A move is (from, how many cards, to), where a place is ("col", i), ("cell", i),
("home", suit) or ("deck", card)."""
import heapq, itertools
SUITS = "hdsc"
def card(rank, suit): return rank * 4 + SUITS.index(suit)
red = lambda c: c & 3 < 2
class Rules:
    """How columns are built (colours in turn, one suit, or any), and what may go to an empty one."""
    def __init__(self, build="turn", king=True): self.build, self.king = build, king
    def on(self, c, d):
        """May c lie on d in a column?"""
        return c >> 2 == (d >> 2) - 1 and (self.build == "any" or (c & 3 == d & 3 if self.build == "suit" else red(c) != red(d)))
    def lift(self, col):
        """How many cards at the end of a column can move together."""
        n = min(1, len(col))
        while n < len(col) and self.on(col[-n], col[-n - 1]): n += 1
        return n
def safe(c, home):
    """No card still on the table can need this one."""
    r = c >> 2; other = (2, 3) if red(c) else (0, 1); return r <= 2 or all(home[s] >= r - 1 for s in other)
def moves(s, R, deck=()):
    cols, cells, home = s; free = sum(c is None for c in cells); empty = [i for i, (h, o) in enumerate(cols) if not h and not o]; out = []
    tops = [(("col", i), o[-1]) for i, (h, o) in enumerate(cols) if o] + [(("cell", i), c) for i, c in enumerate(cells) if c is not None] + [(("deck", c), c) for c in deck]
    for at, c in tops:
        if home[c & 3] == (c >> 2) - 1: out.append((at, 1, ("home", c & 3)))
    for j, (h, o) in enumerate(cols):
        if o:
            for i, (h2, q) in enumerate(cols):
                if i == j or not q: continue
                n = next((n for n in range(1, R.lift(q) + 1) if R.on(q[-n], o[-1])), 0)
                if n and (not cells or n <= (free + 1) << len(empty)): out.append((("col", i), n, ("col", j)))
            for at, c in tops:
                if at[0] != "col" and R.on(c, o[-1]): out.append((at, 1, ("col", j)))
    if empty:
        j = empty[0]
        for i, (h, q) in enumerate(cols):
            if not q: continue
            n = R.lift(q)
            if R.king:
                if n == len(q) and h and q[0] >> 2 == 13: out.append((("col", i), n, ("col", j)))
            else:
                most = (free + 1) << (len(empty) - 1) if cells else n
                for k in {n, min(n, most)}:
                    if k <= most and k < len(q) + h: out.append((("col", i), k, ("col", j)))
        for at, c in tops:
            if at[0] != "col" and (not R.king or c >> 2 == 13): out.append((at, 1, ("col", j)))
    if free:
        k = cells.index(None)
        for at, c in tops:
            if at[0] == "col": out.append((at, 1, ("cell", k)))
    return out
def play(s, m):
    """The position after a move. A hidden card that comes to light stays unknown: its column then has no open card."""
    cols, cells, home = list(s[0]), list(s[1]), list(s[2]); (a, i), n, (b, j) = m
    if a == "col": h, o = cols[i]; what = o[-n:]; cols[i] = (h, o[:-n])
    elif a == "cell": what = (cells[i],); cells[i] = None
    else: what = (i,)
    if b == "col": cols[j] = (cols[j][0], cols[j][1] + what)
    elif b == "cell": cells[j] = what[0]
    else: home[j] = what[0] >> 2
    return tuple(cols), tuple(cells), tuple(home)
def key(s): return tuple(sorted(s[0])), tuple(sorted(c or 0 for c in s[1])), s[2]
def walk(link):
    out = []
    while link: out.append(link[0]); link = link[1]
    return out[::-1]

class Open:
    """All cards lie open: look for a way to bring every one home. Cards that lie on lower ones of their suit are in the way."""
    def __init__(self, s, R): self.R = R; self.n = itertools.count(); self.heap = [(0, next(self.n), 0, s, None)]; self.seen = {key(s)}; self.path = None; self.dead = False; self.done = 0; self.best = None
    def cost(self, s):
        cols, cells, home = s; v = 4.0 * (52 - sum(home)) + 1.0 * sum(c is not None for c in cells) - 1.5 * sum(not o for h, o in cols)
        for h, o in cols:
            low = 99
            for i, c in enumerate(o):
                if i and not self.R.on(c, o[i - 1]): v += 1.0
                if c >> 2 > low: v += 1.0
                low = min(low, c >> 2)
        for k in range(4):                                                     # how deep the next card of each suit lies
            want = (home[k] + 1) * 4 + k
            for h, o in cols:
                if want in o: v += 1.2 * (len(o) - 1 - o.index(want))
        return v
    def work(self, n):
        for _ in range(n):
            if not self.heap: self.dead = True; return True
            f, _, g, s, back = heapq.heappop(self.heap); self.done += 1; ms = moves(s, self.R); sure = next((m for m in ms if m[2][0] == "home" and safe(self.top(s, m), s[2])), None)
            for m in [sure] if sure else ms:
                q = play(s, m); k = key(q)
                if k in self.seen: continue
                self.seen.add(k); link = (m, back); c = self.cost(q)
                if sum(q[2]) == 52: self.path = walk(link); return True
                if self.best is None or c < self.best[0]: self.best = (c, link)
                heapq.heappush(self.heap, (c + .15 * (g + 1), next(self.n), g + 1, q, link))
        return False
    @staticmethod
    def top(s, m): (a, i), _, _ = m; return s[0][i][1][-1] if a == "col" else s[1][i] if a == "cell" else i

class Hidden:
    W = dict(sure=5.0, risk=2.2, hid=7.0, bare=9.0, empty=3.0, deep=.3, deck=.9, step=.05, least=.1)
    """Some cards lie face down: look for the moves that turn over the most, using every card of the deck that we have seen."""
    def __init__(self, s, R, deck=(), now=None): self.R = R; self.n = itertools.count(); self.base = self.value(s); self.heap = [(-self.base, next(self.n), 0, s, tuple(deck), None)]; self.seen = {(key(s), len(deck))}; self.best = (self.base + self.W["least"], None); self.done = 0; self.now = now
    def value(self, s):
        cols, cells, home = s; v = 0.0; w = self.W
        for k, r in enumerate(home): v += sum(w["sure"] if safe(q * 4 + k, home) else w["risk"] for q in range(1, r + 1))
        for h, o in cols: v += -w["hid"] * h + (w["bare"] if h and not o else 0) + (w["empty"] if not h and not o else 0)      # a column of face-down cards only: one is turned over
        return v - w["deep"] * sum(h * h for h, o in cols)
    def work(self, n):
        """True when there is nothing more to look at."""
        for _ in range(n):
            if not self.heap or self.done > 1500: return True
            f, _, g, s, deck, back = heapq.heappop(self.heap); self.done += 1
            if g > 9 or any(h and not o for h, o in s[0]): continue             # what comes to light is anybody's guess
            for m in moves(s, self.R, deck):
                q = play(s, m); d = tuple(c for c in deck if c != m[0][1]) if m[0][0] == "deck" else deck; k = key(q), len(d)
                if k in self.seen: continue
                self.seen.add(k); link = (m, back); v = self.value(q) + (self.W["deck"] if m[0][0] == "deck" and m[2][0] == "col" else 0) - self.W["step"] * (g + 1); self.push(v, g + 1, q, d, link)
        return False
    def push(self, v, g, q, d, link):
        if v > self.best[0]: self.best = (v, link)
        heapq.heappush(self.heap, (-v, next(self.n), g, q, d, link))
    @property
    def path(self): return walk(self.best[1])
