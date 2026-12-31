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

TOWERS = r"\btowers? defen[cs]e|\bturrets?\b|\bwaves?\b|\bweapons?\b[^.]*\bbuild|\bbuild\b[^.]*\b(?:weapons?|towers)\b"

class Reflex(reaction.Targets):
    """Hits what appears. It counts what comes by itself, so that we know whether this is that kind of game at all."""
    def __init__(s, a): super().__init__(a); s.cut = False; s.came = []; s.off = -9.0; s.due = []; s.fell = []; s.proof = 0; s.won = 0; s.struck_ = -9.0; s.scored = False; s.idle = s.b.has(TOWERS)      # what walks about in a game of towers is for the towers to hit
    def look(s, clicked, board):
        """clicked: (when, x, y) of our own last clicks. What shows up right after a click close to it does not count, and where there is a
        board, or something that settles, nothing right after a click does."""
        t, W = s.eye.t, s.eye.W; s.things = s.sense(); text = s.a.watcher.boxes()
        for o in s.things:
            if len(o.path) != 2 or o.lost or t - o.born > .5 or max(o.w, o.h) > .3 * W or t - s.scene.since < 1.2: continue
            if any(t - c[0] < 1.3 and (s.proof < 2 and (board or max(map(abs, o.speed())) < .05 * W) or np.hypot(o.x - c[1], o.y - c[2]) < .12 * W) for c in clicked) or any(abs(o.x - x) < w and abs(o.y - y) < h for x, y, w, h in text): continue
            s.came = s.came[-30:] + [t]
        s.came = [q for q in s.came if t - q < 8]
        for q in s.due:                                                                  # did what we hit go away, or come to nothing?
            if t >= q[0]: s.fell = s.fell[-11:] + [q[1] not in s.things or q[1].lost > 0]
        s.due = [q for q in s.due if t < q[0]]; w = s.a.watcher
        if w.points > s.won and w.sure and t - s.struck_ < 1.8: s.proof += 1; s.scored = True                      # a number is believed only at the second look
        s.won = w.points
        if len(s.fell) > 9 and sum(s.fell) < .4 * len(s.fell) and t - w.changed > 6: s.off = t + 40; s.fell = []; s.came = []; s.proof = 0      # they do not mind being clicked: they only walk about
    @property
    def lively(s): return not s.idle and len(s.came) >= (1 if s.proof > 1 else 3) and s.eye.t > s.off
    def struck(s, o, t): super().struck(o, t); s.due.append((t + .8, o)); s.struck_ = t
    def act(s):
        t = s.eye.t; todo = s.ready(); go = s.scored and s.awake(any(o.born == t and s.worth(o.kind) > .12 for o in s.things) and not s.scene.new and t - s.scene.since > .5)
        if go: return go
        s.why = f"{len(todo)} of {len(s.things)} things"; return s.click(s.prog(), todo) if todo else None

class Grid:
    """Cells that wait for us. Every click is compared with the picture before it: which cells changed, and did points come? From that we learn
        - which kinds of cell, in how large a group of equals, are worth a click;
        - that cells show something and hide it again: then we remember what we saw, and turn over equal ones together;
        - that a click always switches the same pattern of cells around it: then we work out which clicks make the whole board alike."""
    SAME = 11
    def __init__(s, hand): s.h = hand; s.e = hand.eye; s.c = board.Cells(); s.looked = -9.0; s.kinds = []; s.size, s.sort, s.tool = Luck(hand.rng, .25), Luck(hand.rng, .25), Luck(hand.rng, .4); s.law = None; s.used = None; s.watched = -99.0; s.forget()
    def forget(s): s.c.at = None; s.fresh()
    def fresh(s): s.old = None; s.calm = 0; s.last = None; s.flat = 0; s.tried = {}; s.states = {}; s.stamps = []; s.face = {}; s.cover = None; s.hid = 0; s.pair = []; s.todo = []; s.sent = -9.0; s.rested = s.found = s.e.t; s.wrong = s.alone = 0; s.trail = []; s.fast = False; s.restless = 0; s.shelved = -9.0; s.stock = {}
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
        """The number of the kind that looks like this: alike on the whole, and no small mark on one of them."""
        if s.kinds:
            if s.stack is None or len(s.stack) != len(s.kinds): s.stack = np.stack(s.kinds)
            d = np.abs(s.stack - q).mean(3); ok = (d.mean((1, 2)) < s.SAME) & (d.reshape(-1, 5, 2, 5, 2).mean((2, 4)).max((1, 2)) < 36)
            if ok.any(): return int(ok.argmax())
        if len(s.kinds) < 80: s.kinds.append(q.copy())
        return len(s.kinds) - 1
    stack = seen = None
    def read(s, P):
        """The kind of every cell. Only cells that have changed since the last time are compared again."""
        if s.seen is None or s.seen[0].shape != P.shape: K = np.array([[s.kind(P[r, c]) for c in range(P.shape[1])] for r in range(P.shape[0])]); s.seen = [P.copy(), K]; return K.copy()
        old, K = s.seen
        for r, c in np.argwhere(board.gap(P, old) > 1.5): K[r, c] = s.kind(P[r, c]); old[r, c] = P[r, c]
        return K.copy()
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
        if e.change > .3 and e.t > s.sent + .1: s.fresh(); s.c.at = None; return None                                     # another page
        if s.todo: c = s.todo.pop(0); s.last = None; s.sent = t + .2; h.useful = t; s.calm = 0; h.why = "grid: one step of the solution"; return h.prog().click(*s.c.xy(*c))      # the order does not matter, so there is no need to wait
        P = s.c.look(e.full); same = s.old is not None and s.old.shape == P.shape and float(board.gap(P, s.old).max()) < 3; s.old = P; s.calm = s.calm + 1 if same else 0
        if s.calm >= 1: s.rested = t
        if t - s.found < 2.4 and s.last is None and not s.fast and P.shape[0] * P.shape[1] < 26:                 # few cells that nearly all look alike: holes, or cards. Holes show something without being asked
            if s.calm: K = s.read(P); s.fast = np.unique(K, return_counts=True)[1].max() < .75 * K.size
            if not s.fast: h.why = "grid: does something come by itself?"; return None
        if s.calm < 1 and t - max(s.rested, s.sent) < (.6 if s.restless > 2 else 2.4) or t - s.sent < .4: h.why = "grid: waiting for it to settle"; return None
        s.restless = 0 if s.calm else min(5, s.restless + 1)                                    # something moves here all the time: no use waiting for it to stop
        K = s.read(P); s.learn(K, P, gain)
        if s.flat == 3 and t - s.sent < 2.6 and t - s.watched > 30: h.why = "grid: no answer, so watch for a moment"; return None      # perhaps something comes by itself
        if s.flat == 3 and t - s.watched > 30: s.watched = t
        if s.flat > max(8, min(24, .3 * K.size)): return False
        c, h.why = s.choose(K)
        return False if c is None else s.click(K, c)
    def click(s, K, c):
        x, y = s.c.xy(*c); G = s.groups(K); s.last = (c, K.copy(), s.key(K, G, c)); s.sent = s.e.t + .2; s.calm = 0; p = s.h.prog()
        if s.used is not None: p.click(*s.stock[s.used]).hold((), 100); p.commit = True; s.sent += .3
        return p.hold((), 50, (x, y)).hold((), 50, (x, y), "left").hold((), 50, (x, y)).hold((), 50, s.aside())               # and out of the way: what lies under the pointer often looks different
    def aside(s):
        """The corner of the screen farthest from the board: a preview may follow the pointer to the board's edge."""
        x0, y0, px, py, _, R, C = s.c.at; W, H = s.e.W, s.e.H; x1, y1 = x0 + (C - 1) * px, y0 + (R - 1) * py
        return max([(4, 4), (W - 5, 4), (4, H - 5), (W - 5, H - 5)], key=lambda q: max(x0 - q[0], q[0] - x1, 0) + max(y0 - q[1], q[1] - y1, 0))
    def key(s, K, G, c): return int(K[c]), min(int(G[c]), 12)
    def tell(s, key, v, tool=0.0):
        s.sort.tell(key[0], v); s.size.tell(key[1], v)
        if s.h.picks: s.tool.tell(s.used, tool)
    def learn(s, K, P, gain):
        if s.last is None: return
        c, B, key = s.last; s.last = None
        if B.shape != K.shape: return
        diff = K != B; n = int(diff.sum()); state = B.tobytes()
        if s.hid and B[c] == s.cover == K[c]:
            s.wrong += 1
            if s.wrong > 2: s.cover = None; s.hid = 0; s.wrong = 0; s.face = {}; s.pair = []; s.flat = 2                       # no, they do not turn over when we click
        elif diff[c]: s.wrong = 0
        v, m = np.unique(K, return_counts=True); most = v[m.argmax()]
        s.trail = (s.trail + [c])[-4:]; gone = [q for q in np.argwhere(diff & (K == most) & (B != most)).tolist() if tuple(q) not in s.trail]
        if not diff[c] and gain <= 0 and gone and not s.h.towers and m.max() > .5 * K.size:
            s.alone += 1                                                                       # our click did nothing, and yet something went away: they come and go by themselves
            if s.alone > 1: f = s.h.reflex; f.came += [s.e.t] * 3; f.proof = max(2, f.proof); f.off = -9.0; s.h.dead = s.e.t + 20; s.alone = 0
        now = K.tobytes(); known = s.states.get(now, 0) if not s.hid and not s.law else 0; s.states[now] = known + 1
        if len(s.states) > 3000: s.states = {}
        if n and known and gain <= 0: n = 0                                                    # a board we have had before is no progress
        if not n and gain <= 0: s.flat += 1; s.tried[state, c, s.used] = 1; s.tell(key, 0.0); return
        s.flat = 0; s.h.useful = s.e.t; s.tell(key, gain + .1 * bool(diff[c]) if s.h.a.watcher.sure else (.15 + .03 * min(n, 5)) * (1 if diff[c] else .3), .6 * bool(diff[c]) + gain); s.tried = {k: v for k, v in s.tried.items() if k[0] != state} if len(s.tried) > 500 else s.tried
        s.stamps = s.stamps[-9:] + [(c, frozenset((int(a) - c[0], int(b) - c[1]) for a, b in np.argwhere(diff)), len({*B[diff], *K[diff]}))]
        if s.law and s.stamps[-1][1] != s.reach(c, *K.shape) and s.stamps[-1][2] == 2: s.law = None; s.todo = []
        if s.cover is None and not s.law:
            v, m = np.unique(B, return_counts=True)
            if m.max() > .6 * B.size and B[c] == v[m.argmax()] and n == 1: s.cover = int(v[m.argmax()])
        if s.cover is not None:
            if B[c] == s.cover and K[c] != s.cover: s.face[c] = int(K[c]); s.pair = (s.pair + [c])[-2:]
            s.hid += int(((B != s.cover) & (K == s.cover)).sum())
    def choose(s, K):
        R, C = K.shape; cells = [(r, c) for r in range(R) for c in range(C)]; state = K.tobytes()
        s.used = None
        if s.hides(K): return s.recall(K)
        way = s.solve(K)
        if way: s.todo = way[1:]; return way[0], f"grid: {len(way)} clicks to go"
        if s.h.picks and s.shelf(): s.used = s.tool.pick([None] + sorted(s.stock))                 # take something first, and use it on a cell
        G = s.groups(K); keys = {c: s.key(K, G, c) for c in cells if (state, c, s.used) not in s.tried}
        if not keys: return None, ""
        most = G.max(); near = s.h.busy(s) if s.used is not None else {}
        value = {k: s.sort.value(k[0]) + s.size.value(k[1]) + .4 * k[1] / most + (.25 if s.restless < 3 else 0) / (1 + s.sort.n.get(k[0], 0)) ** .5 + .15 / (1 + s.size.n.get(k[1], 0)) ** .5 for k in set(keys.values())}
        c = max(keys, key=lambda c: value[keys[c]] + near.get(c, 0) + .05 * s.h.rng.random()); return c, f"grid: kind {keys[c][0]} in groups of {keys[c][1]}, {s.flat} duds" + f", with {s.used}" * (s.used is not None)
    def shelf(s):
        """What stands beside the board and may be taken up: seeds, pieces, tools, towers. By its looks, so that we know it again."""
        e = s.e
        if e.t - s.shelved < 3: return s.stock                                                  # it stays where it is, and looking takes a while
        s.shelved = e.t; x0, y0, px, py, _, R, C = s.c.at; box = (x0 - .7 * px, y0 - .7 * py, x0 + (C - .3) * px, y0 + (R - .3) * py); words = s.h.words()
        s.stock = {s.h.look(o.x, o.y): (o.x, o.y) for o in [*e.objects(), *e.blobs((e.img.max(2).astype(int) - e.img.min(2) > 70).astype(np.uint8), 12)] if .0002 * e.W * e.H < o.area < .02 * e.W * e.H and .4 < o.w / o.h < 2.5 and not (box[0] < o.x < box[2] and box[1] < o.y < box[3]) and not any(abs(o.x - x) < .04 * e.W and abs(o.y - y) < .02 * e.H for x, y, v in words)}
        return s.stock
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
    def reach(s, c, R, C): return frozenset(d for d in s.law if 0 <= c[0] + d[0] < R and 0 <= c[1] + d[1] < C)
    def solve(s, K):
        """If every click so far switched one and the same pattern between two kinds: which clicks make all cells alike?"""
        S = [q for q in s.stamps if q[2] == 2][-6:]; two = np.unique(K); R, C = K.shape
        if len(two) != 2 or R * C > 200: return None
        if not s.law:
            if len(S) < 3 or len(S) < .8 * len(s.stamps[-6:]): return None
            s.law = frozenset().union(*(q[1] for q in S))
            if not 1 < len(s.law) < 14 or any(q[1] != s.reach(q[0], R, C) for q in S): s.law = None; return None
        whole = s.law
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
        super().__init__(a); self.reflex, self.grid = Reflex(a), Grid(self); self.begun = False; self.mine = []; self.pays = []; self.mash = None; self.won = 0.0; self.shopped = 0.0; self.new = []; self.dead = -9.0; self.useful = -99.0; self.settled = True; self.trial = None; self.wins = []; self.tested = {}; self.places_ = []; self.traffic = np.zeros((20, 32), np.float32); self.towers = self.b.has(TOWERS); self.picks = self.b.has(r"\b(?:select|choose|pick|place|plant|put|assign|equip|build|use|buy)s?\b|\bthen (?:click|an?|the)\b"); self.named = self.names()
    def sees(self): return self.grid.seek() or self.reflex.lively                                    # for the agent: is this the game already?
    def game_over(self): super().game_over(); self.reflex.game_over(); self.grid.fresh(); self.mash = self.trial = None; self.settled = False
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
        e, t = self.eye, self.eye.t; self.won += self.got if self.a.watcher.sure else 0; self.wins = (self.wins + [self.a.watcher.got] * (self.a.watcher.got > 0))[-8:]; self.reflex.look(self.mine, self.grid.c.at is not None); self.settled = False
        for o in self.reflex.things:                                                     # where do things go by?
            if not o.lost and len(o.path) > 2 and max(map(abs, o.speed())) > .015 * e.W: self.traffic[min(19, int(o.y / e.H * 20)), min(31, int(o.x / e.W * 32))] += 1
        p = self.mashing()
        if p: self.mode_ = "mash"; self.settled = True; self.alive = t; return p
        if self.reflex.lively:
            self.mode_ = "reflex"; p = self.reflex.act(); self.settled = t - self.reflex.wins < 4 and (self.reflex.proof > 0 or not self.a.watcher.sure)
            if p:
                self.why = "reflex: " + self.reflex.why; self.last = None
                for z in self.reflex.blows[-2:]: self.sent(z[1], z[2])
                return p
            if self.settled and (self.reflex.proof > 0 or len(self.reflex.came) > 4): self.why = "reflex: nothing to hit"; return self.prog().hold((), 200)
        if t > self.dead and not (self.reflex.proof > 1 and self.reflex.came) and self.grid.seek():
            self.mode_ = "grid"; gain = self.won; p = self.grid.step(gain)
            if self.grid.last or p is None: self.won = 0.0 if p else self.won; self.last = None
            if p is not False:
                self.settled = t - max(self.useful, self.a.play_since) < 6; self.alive = t                       # it waits for us, and when nothing answers any more the grid says so itself
                if p: self.sent(*self.a.cursor or (0, 0)); return p
                return None
            self.dead = t + 3; self.grid.forget(); p = self.anew()
            if p: return p
        self.mode_ = "spots"
        if not self.last and t - max(self.a.watcher.changed, self.watched) > 25:              # at first, and whenever nothing has come of our clicks for long: hands off, and see whether something comes by itself
            self.watching = self.watching or t; self.why = "hands off: does something come by itself?"; self.alive = t
            if t - self.watching < 2.4: return self.prog().hold((), 200)
            self.watched, self.watching = t, 0
        if self.last and not (e.news > .01 and t - self.did < 2.5): self.judge()
        if self.flat > 5:                                                                      # nothing answers here either
            p = self.anew()
            if p: self.flat = 0; self.dud = {}; return p
        return self.follow() or self.point()
    # -- one place that pays
    def judge(self):
        """Besides what Wander learns from it: does this place pay every time? And what has our click made appear?"""
        kind, spot, old = self.last; paid = self.gain > 0 and self.a.watcher.sure; self.new = []
        self.places_ = self.places_[-3:] + [spot] + [self.both] * (kind[0] == "use")
        if paid and kind[0] in ("click", "use") and not self.trial:
            for q in reversed(self.places_):                                             # one of the last clicks was worth something: is it a place that pays every time?
                k = (round(q[0] / 30), round(q[1] / 30))
                if self.eye.t - self.tested.get(k, -99) > 45: self.tested[k] = self.eye.t; self.trial = [q, self.eye.t, self.a.watcher.points]; break
        for q in self.places_[-2 if kind[0] == "use" else -1:]:                              # used, and nothing gained: the next time rather somewhere else
            k = (round(q[0] / 24), round(q[1] / 24)); self.dud[k] = self.dud.get(k, 0) + .35
        if paid: self.dud = {}
        if self.flat > 2: self.deeds.tell(kind, -.3)                                       # do something else
        if old.shape == self.eye.gray.shape:
            m = cv2.morphologyEx((cv2.absdiff(old, self.eye.gray) > 22).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            if .0004 < m.mean() < .4: self.new = [o for o in self.eye.blobs(m, 30) if abs(o.x - spot[0]) + abs(o.y - spot[1]) > .5 * max(o.w, o.h)][:8]
        super().judge()
    def follow(self):
        """Something has appeared because of our click, a list of choices perhaps: choose from it, before anything else."""
        new, self.new = self.new, []; words = self.words()
        new = [o for o in new if not any(w.number is not None and abs(o.x - w.x) < .6 * w.w + 4 and abs(o.y - w.y) < w.h for w in self.numbers())]      # a score that has just changed is no choice
        new = [o for o in new if o.area > .0004 * self.eye.W * self.eye.H and not any(v < 0 and abs(o.x - x) < .06 * self.eye.W and abs(o.y - y) < .035 * self.eye.H for x, y, v in words)]
        if not new or self.followed > 1 or self.last: self.followed = 0; return None
        o = max(new, key=lambda o: self.spots.value(("click", self.look(o.x, o.y))) - .5 * self.dud.get((round(o.x / 24), round(o.y / 24)), 0) + .4 * self.rng.random()); self.followed += 1
        self.last = (("click",), (o.x, o.y), self.eye.gray.copy()); self.sig = self.look(o.x, o.y); self.did = self.eye.t; self.why = "one of the things that just appeared"; p = self.prog().click(o.x, o.y).hold((), 150); p.commit = True; return p
    watched = -99.0; watching = 0; read_ = None; followed = 0; both = (0, 0)
    def mashing(self):
        """Click the same place as fast as we can, as long as it pays. Every few seconds see what else there is, a shop above all."""
        t = self.eye.t; w = self.a.watcher; again = lambda q: self.prog().hold((), 50, q, "left").hold((), 50, q).hold((), 50, q, "left").hold((), 50, q)
        if self.trial:
            q, since, ups = self.trial; self.why = "does this place pay every time?"; self.last = None
            if t - since < 1.05: return again(q)
            if t - since < 1.7: return self.prog().hold((), 200)
            self.trial = None
            if w.points - ups >= 4 * min(self.wins or [1]): self.mash = [q, t, t, w.points]
        if not self.mash: return None
        spot, since, last, points = self.mash
        if w.points > points: self.mash[2:] = [t, w.points]
        elif t - last > 2.5: self.mash = None; return None
        if (t - since) % 9 > 7 and (self.shop or t - since > 20): self.mash[2] = t; return None            # time to look round
        self.last = None; self.why = "mash: this place pays"; return again(spot)
    def busy(self, g):
        """For a game of towers: how much goes by close to each cell, from 0 to 1."""
        if not self.towers or self.traffic.max() < 3: return {}
        m = cv2.blur(np.minimum(self.traffic, 20), (5, 5)); m = m / m.max(); R, C = g.c.at[5:]; W, H = self.eye.W, self.eye.H
        return {c: .5 * float(m[min(19, max(0, int(y / H * 20))), min(31, max(0, int(x / W * 32)))]) for c in np.ndindex(R, C) for x, y in [g.c.xy(*c)]}
    def anew(self):
        """Nothing answers: this board is finished. Press what goes on, or starts again."""
        from watcher import GO
        page = self.a.watcher.page; t = self.eye.t
        for w in [*(k for k, again in self.named.items() if again), *GO] if page else ():
            for hit, sure in page.find(w):
                x = (hit[0].x - hit[0].w / 2 + hit[-1].x + hit[-1].w / 2) / 2; k = ("anew", w, round(x / 30))
                if len(page.line(hit[0])) > len(hit) + 4 or t - self.tested.get(k, -99) < 8: continue
                self.tested[k] = t; self.why = f"nothing answers: click {w.lower()}"; self.grid.looked = t; p = self.prog().click(x, hit[0].y).hold((), 400); p.commit = True; return p
        return None
    # -- places
    def numbers(self):
        import reader
        p = self.a.watcher.page; return reader.numbers(p.words) if p else []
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
        if self.read_ is p: return self.words_
        self.read_, self.words_ = p, out
        rows = {}
        for w in p.words: rows.setdefault(w.row, []).append(w)
        for ws in rows.values():
            ws.sort(key=lambda w: w.x); part = [ws[0]]; parts = []
            for a, b in zip(ws, ws[1:]):
                if b.x - b.w / 2 - a.x - a.w / 2 > 1.2 * b.h: parts.append(part); part = []
                part.append(b)
            for q in parts + [part]:
                if len(q) <= 4 and sum(len(w.p) for w in q) > 1: out.append([(q[0].x - q[0].w / 2 + q[-1].x + q[-1].w / 2) / 2, q[0].y, .1])
        for names, v in ((GO + ("EASY",), .5), ([w for w, again in self.named.items() if not again], .5), ([w for w in AWAY if self.named.get(w, True)], -1)):
            for w in names:
                for hit, sure in p.find(w):
                    x, y = (hit[0].x - hit[0].w / 2 + hit[-1].x + hit[-1].w / 2) / 2, hit[0].y; near = [q for q in out if abs(q[0] - x) < .5 * sum(h.w for h in hit) + 8 and abs(q[1] - y) < hit[0].h]
                    if not near and v > 0: near = [[x, y, v]]; out += near
                    for q in near: q[2] = v
        return out
    def choices(self):
        """Places worth a click, (x, y, size, how good a sign): things, buttons, what the last click made appear, and choices in writing. What is no part of the game is left out."""
        e, W, H = self.eye, self.eye.W, self.eye.H; words = self.words(); out = []
        for q in [(x, y, .05 * W, v) for x, y, v in words if v > .1] + [(o.x, o.y, max(o.w, o.h), .4) for o in self.new] + [(x, y, .05 * W, .1) for x, y, v in words if v == .1] + [(x, y, .05 * W, .15) for x, y in e.buttons()] \
                + [(o.x + o.vx * .3, o.y + o.vy * .3, max(o.w, o.h), .15) for o in e.track(e.things()) if o.area > .0002 * W * H and max(o.w / W, o.h / H) < .4][:40]:
            if 0 <= q[0] < W and 0 <= q[1] < H and all(abs(q[0] - o[0]) + abs(q[1] - o[1]) > .012 * W for o in out) and not any(v < 0 and abs(q[0] - x) < .06 * W and abs(q[1] - y) < .035 * H for x, y, v in words): out.append(q)
        return out
    def worn(self, q): return self.dud.get((round(q[0] / 24), round(q[1] / 24)), 0)
    def target(self, deed):
        W, H = self.eye.W, self.eye.H; sure = self.a.watcher.sure; spots = self.choices() + [(self.rng.uniform(.04, .96) * W, self.rng.uniform(.05, .95) * H, .06 * W, 0) for _ in range(6)]
        return max(spots, key=lambda q: self.spots.value((deed, self.look(*q[:2]))) - .5 * self.worn(q) + q[3] + .15 * min(1, q[2] / (.05 * W)) + self.rng.random() * (.2 if sure else .4))[:3]
    def couple(self):
        """Something to take up, and somewhere to use it. Which kinds go together is learned by their looks."""
        import puzzles
        e, W = self.eye, self.eye.W; things = self.choices()[:20]
        for X, Y, A, B in puzzles.rects(e.gray, .05, .3)[:24]:                               # plots, slots and squares often differ from the ground by a shade only
            q = ((X + A / 2) * e.k, (Y + B / 2) * e.k, max(A, B) * e.k, .1)
            if all(abs(q[0] - o[0]) + abs(q[1] - o[1]) > .03 * W for o in things) and len(things) < 28: things.append(q)
        looks = [self.look(*q[:2]) for q in things]; tired = [.4 * self.worn(q) - .5 * q[3] for q in things]; best = None
        for i, a in enumerate(things):
            for j, b in enumerate(things):
                if i == j or abs(a[0] - b[0]) + abs(a[1] - b[1]) < .03 * W: continue
                v = self.spots.value(("use", looks[i] + looks[j])) - tired[i] - tired[j] + .15 * (looks[i] != looks[j]) + self.rng.random() * .3       # at most 750 pairs
                if best is None or v > best[0]: best = (v, a, b)
        out = best[1:] if best else ((W / 2, e.H / 2, .05 * W), (W / 2, e.H / 2, .05 * W)); self.both = out[0][:2]; return out[0][:3], out[1][:3]
