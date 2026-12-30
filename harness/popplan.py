"""Plans a whole game of "remove groups of one colour": pieces fall down, and empty columns close up.

A board is a list of columns, each a list of colours from the bottom up. The planner keeps the best line of moves it knows and
keeps trying to improve it: it takes the position somewhere along that line and plays on at random from there."""
import random

def flood(B, c, r):
    v = B[c][r]; seen = {(c, r)}; todo = [(c, r)]; n = len(B)
    while todo:
        c, r = todo.pop(); col = B[c]
        if r + 1 < len(col) and col[r + 1] == v and (c, r + 1) not in seen: seen.add((c, r + 1)); todo.append((c, r + 1))
        if r and col[r - 1] == v and (c, r - 1) not in seen: seen.add((c, r - 1)); todo.append((c, r - 1))
        if c + 1 < n and r < len(B[c + 1]) and B[c + 1][r] == v and (c + 1, r) not in seen: seen.add((c + 1, r)); todo.append((c + 1, r))
        if c and r < len(B[c - 1]) and B[c - 1][r] == v and (c - 1, r) not in seen: seen.add((c - 1, r)); todo.append((c - 1, r))
    return seen

def remove(B, cells, close=True):
    """Takes the cells out of B itself. Columns that become empty disappear if close is set."""
    for c, r in sorted(cells, reverse=True): del B[c][r]
    if close and any(not B[c] for c in {q[0] for q in cells}): B[:] = [q for q in B if q]

def groups(B, least=2):
    seen, out = set(), []
    for c in range(len(B)):
        for r in range(len(B[c])):
            if (c, r) not in seen:
                g = flood(B, c, r); seen |= g
                if len(g) >= least: out.append(g)
    return out

class Plan:
    def __init__(self, B, worth, bonus=0, close=True, seed=0, least=2):
        self.worth, self.bonus, self.close, self.rng, self.least = worth, bonus, close, random.Random(seed), least
        self.states = [[c[:] for c in B]]; self.moves = []; self.gains = [0]; self.total = None

    def play(self, B, tabu):
        """Random play that leaves one colour alone as long as it can, so that it grows together. Returns moves, points."""
        rnd = self.rng.random; moves, pts, small = [], [], set()          # small: cells of groups that are too small to take
        while B:
            n = len(B); s = int(rnd() * n); hit = None
            for k in range(n):
                c = s + k - n if s + k >= n else s + k; col = B[c]; nx = B[c + 1] if c + 1 < n else (); m = len(nx); L = len(col); o = int(rnd() * L) if L else 0
                for j in range(L):
                    r = o + j - L if o + j >= L else o + j; v = col[r]
                    if v != tabu and ((r + 1 < L and col[r + 1] == v) or (r < m and nx[r] == v)) and (c, r) not in small: hit = (c, r); break
                if hit: break
            if not hit:
                if tabu is None: break
                tabu = None; continue
            g = flood(B, *hit)
            if len(g) < self.least: small |= g; continue
            small.clear(); moves.append(hit); pts.append(self.worth(len(g))); remove(B, g, self.close)
            if not self.close and not any(B): break
        return moves, pts, (0 if any(B) else self.bonus)

    def think(self, n):
        """n more tries. Each starts from a random position of the current line; a line that is as good replaces it."""
        rnd = self.rng.random
        for _ in range(n):
            if self.total is None: d = 0
            else: d = int(len(self.moves) * rnd() ** 1.3)
            S = [c[:] for c in self.states[d]]; count = {}
            for c in S:
                for v in c: count[v] = count.get(v, 0) + 1
            ks = sorted(count, key=lambda v: -count[v] * (.6 + .8 * rnd())); tabu = ks[0] if ks and rnd() < .9 else None
            mv, pts, extra = self.play([c[:] for c in S], tabu); tot = self.gains[d] + sum(pts) + extra
            if self.total is None or tot >= self.total:
                self.moves[d:] = mv; del self.states[d + 1:]; del self.gains[d + 1:]; B = S
                for (c, r), p in zip(mv, pts): B = [q[:] for q in B]; remove(B, flood(B, c, r), self.close); self.states.append(B); self.gains.append(self.gains[-1] + p)
                self.total = tot
        return self.total

    def step(self):
        """Take the first move of the line, and forget everything before it."""
        m = self.moves.pop(0); g = self.gains[1]; self.states.pop(0); self.gains = [q - g for q in self.gains[1:]]; self.total -= g; return m
