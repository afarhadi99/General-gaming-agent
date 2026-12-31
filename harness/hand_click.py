"""Clicking, for any game that is played with the pointer alone. Nothing here knows a particular game. It watches what the first clicks do and
plays accordingly, in this order:

    mash     clicking one place brings points time after time: click it as fast as we can, and look round for something to buy now and then
    reflex   things come and go by themselves: hit them where they will be, and learn which kinds pay and which cost (eyes from reaction.py)
    grid     equal cells in rows and columns that wait for us: click each kind, see what a click changes, and use that (see Grid)
    spots    everything else: Wander's way of trying things, with better places to try: what our last click made appear, and choices written as
             words. Settings, sound, links and the like are left alone"""
import cv2, numpy as np
import board, reaction
from skills import Luck, Wander

AWAY = ("SETTINGS", "OPTIONS", "SOUND", "MUSIC", "MUTE", "SHARE", "UNDO", "HELP", "TUTORIAL", "ABOUT", "CREDITS", "GITHUB", "SOURCE", "PAUSE", "MENU", "BACK", "QUIT", "EXIT", "LEVELS", "THEME", "LANGUAGE", "ENGLISH", "FULLSCREEN", "HOME", "RESET", "RESTART", "NEWGAME", "HTTP", "PRIVACY", "DONATE", "FACEBOOK", "TWITTER", "LEADERBOARD", "ACHIEVEMENTS", "ALLGAMES")      # words on things that are no part of playing

class Reflex(reaction.Targets):
    """Hits what appears. It counts what comes by itself, so that we know whether this is that kind of game at all."""
    def __init__(s, a): super().__init__(a); s.cut = False; s.came = []; s.hits = 0; s.paid = -9.0; s.off = -9.0
    def look(s, clicked, board):
        """clicked: (when, x, y) of our own last clicks. What shows up right after a click close to it does not count, and where there is a
        board, or something that settles, nothing right after a click does."""
        t, W = s.eye.t, s.eye.W; s.things = s.sense(); text = s.a.watcher.boxes()
        for o in s.things:
            if len(o.path) != 2 or o.lost or t - o.born > .5 or max(o.w, o.h) > .3 * W or t - s.scene.since < 1.2: continue
            if any(t - c[0] < 1.3 and (board and not s.lively or np.hypot(o.x - c[1], o.y - c[2]) < .12 * W) for c in clicked) or any(abs(o.x - x) < w and abs(o.y - y) < h for x, y, w, h in text): continue
            s.came = s.came[-30:] + [t]
        s.came = [q for q in s.came if t - q < 8]
        if s.wins > s.paid: s.paid = s.wins; s.hits = 0
        if s.hits > 25 and not (s.a.watcher.sure and t - s.a.watcher.changed < 8): s.off = t + 25; s.hits = 0          # we hit and hit, and nothing comes of it
    @property
    def lively(s): return len(s.came) >= 3 and s.eye.t > s.off
    def act(s):
        t = s.eye.t; todo = s.ready(); go = s.awake(any(o.born == t and s.worth(o.kind) > .12 for o in s.things) and not s.scene.new and t - s.scene.since > .5)
        if go: return go
        s.why = f"{len(todo)} of {len(s.things)} things"; s.hits += len(todo[:2]); return s.click(s.prog(), todo) if todo else None

class Grid:
    """Cells that wait for us. Every click is compared with the picture before it: which cells changed, and did points come? From that we learn
        - which kinds of cell, in how large a group of equals, are worth a click;
        - that cells show something and hide it again: then we remember what we saw, and turn over equal ones together;
        - that a click always switches the same pattern of cells around it: then we work out which clicks make the whole board alike."""
    SAME = 11
    def __init__(s, hand): s.h = hand; s.e = hand.eye; s.c = board.Cells(); s.looked = -9.0; s.kinds = []; s.worth = Luck(hand.rng, .35); s.forget()
    def forget(s): s.c.at = None; s.fresh()
    def fresh(s): s.old = None; s.calm = 0; s.last = None; s.flat = 0; s.tried = {}; s.stamps = []; s.face = {}; s.cover = None; s.hid = 0; s.pair = []; s.todo = []; s.sent = -9.0; s.rested = s.e.t; s.settled = 0
    def seek(s):
        """Look for the cells, now and then only, because it takes a while."""
        e = s.e
        if s.c.at is not None: return True
        if e.t - s.looked < 1.1 or e.change > .02: return False
        s.looked = e.t; s.tries = getattr(s, "tries", 0) + 1
        if not s.c.find(e.full, least=(3, 3), faint=s.tries % 3 == 0): return False
        x0, y0, px, py, _, R, C = s.c.at
        if R * C < 9 or R * C * px * py < .04 * e.W * e.H: s.c.at = None; return False
        s.fresh(); return True
    def kind(s, q):
        for i, k in enumerate(s.kinds):
            if board.gap(q, k) < s.SAME: return i
        if len(s.kinds) < 80: s.kinds.append(q.copy())
        return len(s.kinds) - 1
    def read(s, P): return np.array([[s.kind(P[r, c]) for c in range(P.shape[1])] for r in range(P.shape[0])])
    def groups(s, K):
        """How many equal cells hang together, for every cell."""
        R, C = K.shape; out = np.zeros((R, C), int); seen = np.zeros((R, C), bool)
        for r in range(R):
            for c in range(C):
                if seen[r, c]: continue
                todo, part = [(r, c)], []; seen[r, c] = True
                while todo:
                    a = todo.pop(); part.append(a)
                    for q in ((a[0] + 1, a[1]), (a[0] - 1, a[1]), (a[0], a[1] + 1), (a[0], a[1] - 1)):
                        if 0 <= q[0] < R and 0 <= q[1] < C and not seen[q] and K[q] == K[a]: seen[q] = True; todo.append(q)
                for a in part: out[a] = len(part)
        return out
    def step(s, gain):
        """gain: what the last seconds were worth. Returns a program, None to wait, or False if there is nothing here for us."""
        e, h = s.e, s.h; t = e.t
        if e.change > .3: s.fresh(); s.c.at = None; return None                                     # another page
        P = s.c.look(e.full); same = s.old is not None and s.old.shape == P.shape and float(board.gap(P, s.old).max()) < 3; s.old = P; s.calm = s.calm + 1 if same else 0
        if s.calm >= 1: s.rested = t
        if s.calm < 1 and t - max(s.rested, s.sent) < 2.4 or t - s.sent < .4: h.why = "grid: waiting for it to settle"; return None
        K = s.read(P); s.learn(K, P, gain)
        if s.flat in (3, 6) and t - s.sent < 2.6: h.why = "grid: no answer, so watch for a moment"; return None      # perhaps something comes by itself
        if s.flat > max(8, min(24, .3 * K.size)): return False
        c, h.why = s.choose(K)
        return False if c is None else s.click(K, c)
    def click(s, K, c):
        x, y = s.c.xy(*c); G = s.groups(K); s.last = (c, K.copy(), s.key(K, G, c)); s.sent = s.e.t + .2; s.calm = 0; return s.h.prog().click(x, y)
    def key(s, K, G, c): return int(K[c]), min(int(G[c]), 12)
    def learn(s, K, P, gain):
        if s.last is None: return
        c, B, key = s.last; s.last = None
        if B.shape != K.shape: return
        diff = K != B; n = int(diff.sum()); state = B.tobytes()
        if not n and gain <= 0: s.flat += 1; s.tried[state, c] = 1; s.worth.tell(key, 0.0); return
        s.flat = 0; s.h.useful = s.e.t; s.worth.tell(key, gain + .1 if s.h.a.watcher.sure else .15 + .03 * min(n, 5)); s.tried = {k: v for k, v in s.tried.items() if k[0] != state} if len(s.tried) > 500 else s.tried
        s.stamps = s.stamps[-9:] + [(c, frozenset((int(a) - c[0], int(b) - c[1]) for a, b in np.argwhere(diff)), len({*B[diff], *K[diff]}))]
        if s.cover is None:
            v, m = np.unique(B, return_counts=True)
            if m.max() > .6 * B.size and B[c] == v[m.argmax()] and n == 1: s.cover = int(v[m.argmax()])
        if s.cover is not None:
            if B[c] == s.cover and K[c] != s.cover: s.face[c] = int(K[c]); s.pair = (s.pair + [c])[-2:]
            s.hid += int(((B != s.cover) & (K == s.cover)).sum())
    def choose(s, K):
        R, C = K.shape; cells = [(r, c) for r in range(R) for c in range(C)]; state = K.tobytes()
        if s.hides(K): return s.recall(K)
        if s.todo: return s.todo.pop(0), "grid: one step of the solution"
        way = s.solve(K)
        if way: s.todo = way[1:]; return way[0], f"grid: {len(way)} clicks to go"
        G = s.groups(K); keys = {c: s.key(K, G, c) for c in cells if (state, c) not in s.tried}
        if not keys: return None, ""
        most = G.max(); best = s.worth.pick(sorted(set(keys.values())), lambda k: .15 * k[1] / most); ok = [c for c in cells if keys.get(c) == best]; return s.h.rng.choice(ok), f"grid: kind {best[0]} in groups of {best[1]}, {s.flat} duds"
    # -- cells that show something and hide it again
    def hides(s, K):
        if s.cover is None: return False
        if s.pair and s.hid == 0:                                                       # did what we turned over go back by itself?
            s.hid += sum(1 for c in s.pair if K[c] == s.cover)
        return s.hid > 0
    def recall(s, K):
        shut = [c for c in np.ndindex(*K.shape) if K[c] == s.cover]; up = [c for c in s.pair if K[c] != s.cover]
        if not shut: return None, ""
        if len(s.pair) == 2 or not up: s.pair = []; up = []
        fresh = [c for c in shut if c not in s.face]
        if up:
            twin = [c for c in shut if s.face.get(c) == int(K[up[0]])]
            return (twin or fresh or shut)[0], "grid: its twin" if twin else "grid: another new one"
        seen = {}
        for c in shut:
            f = s.face.get(c)
            if f in seen: return c, "grid: two that are alike"
            if f is not None: seen[f] = c
        return s.h.rng.choice(fresh or shut), "grid: something new"
    # -- cells that switch
    def solve(s, K):
        """If every click so far switched one and the same pattern between two kinds: which clicks make all cells alike?"""
        S = [q for q in s.stamps if q[2] == 2][-6:]; two = np.unique(K)
        if len(S) < 3 or len(S) < .8 * len(s.stamps[-6:]) or len(two) != 2: return None
        R, C = K.shape; whole = frozenset().union(*(q[1] for q in S)); inside = lambda c: frozenset(d for d in whole if 0 <= c[0] + d[0] < R and 0 <= c[1] + d[1] < C)
        if not 1 < len(whole) < 14 or any(q[1] != inside(q[0]) for q in S) or R * C > 200: return None
        light = [float(s.kinds[int(k)].mean()) for k in two]; order = np.argsort(light); b = s.h.b
        if not b.has(r"\b(?:off|out|dark\w*|black)\b"): order = order[::-1]
        for goal in order:
            rows = []                                                                    # one equation a cell: which clicks reach it, and must it switch? As bits of one number
            for r, c in np.ndindex(R, C):
                v = sum(1 << (int(r - d[0]) * C + int(c - d[1])) for d in whole if 0 <= r - d[0] < R and 0 <= c - d[1] < C); rows.append(v | (int(K[r, c] != two[goal]) << (R * C)))
            pivots = {}
            for v in rows:
                for p, q in pivots.items():
                    if v >> p & 1: v ^= q
                low = v & ((1 << (R * C)) - 1)
                if not low:
                    if v: break
                    continue
                p = low.bit_length() - 1
                for k in pivots:
                    if pivots[k] >> p & 1: pivots[k] ^= v
                pivots[p] = v
            else:
                way = [(p // C, p % C) for p, q in sorted(pivots.items()) if q >> (R * C) & 1]
                if way: return way
        return None

class Hand(Wander):
    name = "click"; own_start = True
    def __init__(self, a):
        super().__init__(a); self.reflex, self.grid = Reflex(a), Grid(self); self.begun = False; self.mine = []; self.pays = []; self.mash = None; self.won = 0.0; self.shopped = 0.0; self.new = []; self.dead = -9.0; self.useful = -99.0; self.settled = True; self.streak = {}; self.named = self.names()
    def sees(self): return self.grid.seek() or self.reflex.lively                                    # for the agent: is this the game already?
    def game_over(self): super().game_over(); self.reflex.game_over(); self.grid.fresh(); self.mash = None; self.settled = False
    def marks(self): return self.reflex.marks() if self.mode_ == "reflex" else []
    mode_ = ""
    def sent(self, x, y): self.mine = [q for q in self.mine if self.eye.t - q[0] < 2] + [(self.eye.t + .2, x, y)]
    def step(self):
        e, a = self.eye, self.a; t = e.t
        if not self.begun:                                                              # a game that lies open before us needs no menu
            self.begun = True
            if not self.grid.seek(): a.mode, a.tries = "start", 0; return a.start_try()
        return super().step()
    def do(self):
        e, t = self.eye, self.eye.t; self.won += self.got; self.reflex.look(self.mine, self.grid.c.at is not None); self.settled = False
        p = self.mashing()
        if p: self.mode_ = "mash"; self.settled = True; self.alive = t; return p
        if self.reflex.lively:
            self.mode_ = "reflex"; p = self.reflex.act(); self.settled = t - self.reflex.wins < 4
            if p:
                self.why = "reflex: " + self.reflex.why; self.last = None
                for z in self.reflex.blows[-2:]: self.sent(z[1], z[2])
                return p
            if self.settled: self.why = "reflex: nothing to hit"; return self.prog().hold((), 200)
        if t > self.dead and self.grid.seek():
            self.mode_ = "grid"; gain = self.won; p = self.grid.step(gain)
            if self.grid.last or p is None: self.won = 0.0 if p else self.won; self.last = None
            if p is not False:
                self.settled = t - max(self.useful, self.a.play_since) < 6; self.alive = t if t - max(self.useful, self.a.play_since) < 8 else getattr(self, "alive", -9)
                if p: self.sent(*self.a.cursor or (0, 0)); return p
                return None
            self.dead = t + 5; self.grid.forget(); self.why = "grid: nothing answers"
        self.mode_ = "spots"; return self.point()
    # -- one place that pays
    def judge(self):
        """Besides what Wander learns from it: does this place pay every time? And what has our click made appear?"""
        kind, spot, old = self.last; paid = self.gain > 0 and self.a.watcher.sure; k = (round(spot[0] / 30), round(spot[1] / 30)); self.new = []
        if kind[0] == "click":
            self.streak[k] = self.streak.get(k, 0) + 1 if paid else 0
            if self.streak[k] >= 3 and not self.mash: self.mash = [spot, self.eye.t, self.eye.t, self.a.watcher.points]
        if old.shape == self.eye.gray.shape:
            m = cv2.morphologyEx((cv2.absdiff(old, self.eye.gray) > 22).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            if .0004 < m.mean() < .4: self.new = [o for o in self.eye.blobs(m, 30) if abs(o.x - spot[0]) + abs(o.y - spot[1]) > .5 * max(o.w, o.h)][:8]
        super().judge()
    def mashing(self):
        """Click the same place as fast as we can, as long as it pays. Every few seconds see what else there is, a shop above all."""
        if not self.mash: return None
        spot, since, last, points = self.mash; t = self.eye.t; now = self.a.watcher.points
        if now > points: self.mash[2:] = [t, now]
        elif t - last > 2.5: self.mash = None; self.streak = {}; return None
        if (t - since) % 9 > 7 and (self.shop or t - since > 20): self.mash[2] = t; return None            # time to look round
        if self.last: self.last = None
        self.why = "mash: this place pays"; return self.prog().hold((), 50, spot, "left").hold((), 50, spot).hold((), 50, spot, "left").hold((), 50, spot)
    # -- places
    def names(self):
        """Buttons that the brief calls by name, such as "Click Deal": the word, and whether it only starts again."""
        import re
        out = {}
        for part in re.split(r"(?<=[.;!?])\s+", self.b.text):
            again = bool(re.search(r"\bagain\b|\bre(?:start|set|try|play)|\bnew game\b|\bafter\b|\bbegin|\bstart", part.lower()))
            for w in re.findall(r"\b(?:[Cc]lick|[Tt]ap|[Pp]ress|and|or|[Uu]se|[Cc]hoose) (?:on )?(?:the )?([A-Z][\w']+(?: [A-Z]\w+)?)", part): out["".join(c for c in w.upper() if c.isalnum())] = again
        return out
    def words(self):
        """Short pieces of writing that may be choices: (x, y, how good a sign). Things that are no part of playing come with -1."""
        from watcher import GO
        p = self.a.watcher.page; out = []
        if p is None: return out
        rows = {}
        for w in p.words: rows.setdefault(w.row, []).append(w)
        for ws in rows.values():
            ws.sort(key=lambda w: w.x); part = [ws[0]]; parts = []
            for a, b in zip(ws, ws[1:]):
                if b.x - b.w / 2 - a.x - a.w / 2 > 1.2 * b.h: parts.append(part); part = []
                part.append(b)
            for q in parts + [part]:
                if len(q) <= 4 and sum(len(w.p) for w in q) > 1: out.append([(q[0].x - q[0].w / 2 + q[-1].x + q[-1].w / 2) / 2, q[0].y, .1])
        for names, v in ((GO, .5), ([w for w, again in self.named.items() if not again], .5), ([w for w in AWAY if w not in self.named], -1)):
            for w in names:
                for hit, sure in p.find(w):
                    x, y = (hit[0].x - hit[0].w / 2 + hit[-1].x + hit[-1].w / 2) / 2, hit[0].y; near = [q for q in out if abs(q[0] - x) < .5 * sum(h.w for h in hit) + 8 and abs(q[1] - y) < hit[0].h]
                    if not near and v > 0: near = [[x, y, v]]; out += near
                    for q in near: q[2] = v
        return out
    def target(self, deed):
        """Wander's choice, with better places: what the last click made appear, and choices in writing. What is no part of the game is left out."""
        e, W, H = self.eye, self.eye.W, self.eye.H; words = self.words(); far = lambda q: not any(v < 0 and abs(q[0] - x) < .06 * W and abs(q[1] - y) < .035 * H for x, y, v in words)
        spots = [(o.x + o.vx * .3, o.y + o.vy * .3, max(o.w, o.h), .15) for o in e.track(e.things()) if o.area > .0003 * W * H and max(o.w / W, o.h / H) < .4][:40] + [(x, y, .05 * W, .15) for x, y in e.buttons()]
        spots += [(o.x, o.y, max(o.w, o.h), .4) for o in self.new] + [(x, y, .05 * W, v) for x, y, v in words if v > 0] + [(self.rng.uniform(.04, .96) * W, self.rng.uniform(.05, .95) * H, .06 * W, 0) for _ in range(6)]
        spots = [q for q in spots if 0 <= q[0] < W and 0 <= q[1] < H and far(q)] or [(W / 2, H / 2, .05 * W, 0)]; sure = self.a.watcher.sure; best = None
        for q in spots:
            v = self.spots.value((deed, self.look(*q[:2]))) - .5 * self.dud.get((round(q[0] / 24), round(q[1] / 24)), 0) + q[3] + .15 * min(1, q[2] / (.05 * W)) + self.rng.random() * (.2 if sure else .4)
            if best is None or v > best[0]: best = (v, q)
        return best[1][:3]
