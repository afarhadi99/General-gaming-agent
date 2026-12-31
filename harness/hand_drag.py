"""Dragging, for any game played with the pointer where a plain click is not enough. What a drag does shows when we let go:

    swap   it changes places with its neighbour: swap so that equal things line up       fly   it flies off: learn the shot, correct it, repeat what scored
    put    it stays where we put it: learn what may go where                             cut   it cuts: cross what moves and brings points, not what ends the game
    lead   nothing is pressed at all: something follows the pointer, or the pointer is us

The brief's words say which comes first. Each way gets a turn, is judged by points and by whether the picture answers as it should, and the best goes on.
Nothing here knows a particular game. Where no way has an answer, Wander's own trying about goes on."""
import math, re
import cv2, numpy as np
import launch, match, puzzles, reaction
from skills import Luck, Wander

WORDS = {"swap": r"\bswap|\bneighbou?r|\badjacent|\bexchange|\bswitch(?:es|ing)? (?:two|places|the)|\btrade places",
         "fly": r"\baim|\blet(?:ting)? go|\breleas|\bpull(?:s|ing)? back|\bthrow|\bshoot|\blaunch|\bsling|\bcatapult|\bfling|\bflick|\btoss|\bharder|\bfurther|\bputt|\bstronger|\bpower",
         "cut": r"\bslic|\bcut(?:s|ting)?\b|\bslash|\bchop|\bswipe (?:across|through|over)|\bdrag (?:across|through|over)",
         "put": r"\bonto\b|\binto\b|\bplace[sd]?\b|\bsort|\bdrop (?:it|them|the)|\bput\b|\bfit\b|\bpieces? (?:to|in)\b|\bto (?:its|their|the right|the matching)\b|\bmatching\b|\bstack|\bcards?\b"}
NONE = "none"                                                              # a player's reply when it has no answer. None means: wait

class Hand(Wander):
    name = "drag"
    TURN = 14.0                                                            # seconds a way of dragging gets before it is judged
    def __init__(self, a):
        super().__init__(a); b = self.b; self.quiet, self.stir = 0, 0; self.settled = self.shoots = False; self.way, self.end, self.won = None, 0.0, 0.0; self.lead_only = self.pointing and not b.point & {"click", "drag", "draw", "swipe", "hold"}
        self.prior = {"lead": 1.0} if self.lead_only else {"lead": .9 * b.has(r"\b(?:mouse )?(?:pointer|cursor)\b|\bfollows? the mouse|\bwhere(?:ver)? the mouse|\bmove the mouse") * ("drag" not in b.point), **{w: .8 if b.has(p) else .0 for w, p in WORDS.items()}}
        if self.prior.get("swap"): self.prior["put"] = self.prior["fly"] = 0.0                  # "drop it on its neighbour", "the ones above drop"
        if self.prior.get("lead"): self.prior["put"] = self.prior["fly"] = 0.0
        if self.prior.get("cut"): self.prior["fly"] = self.prior["put"] = 0.0                   # "fruit is thrown up"
        if self.prior.get("fly") and self.prior.get("put"): self.prior["put"] = .4               # "get the ball into the hole"
        if self.prior.get("fly"): self.prior["volley"] = .3                                      # the same with other means, in case the first way learns nothing
        self.prior["other"] = .8 if "draw" in b.point else .1; self.turns_ = Luck(self.rng, .4); self.crew, self.rates = {}, {}; self.knock, self.doors, self.seen_doors, self.calm, self.moved = 0.0, {}, [], 0, 0.0
        self.own_start = self.prior.get('swap', 0) > .5 or self.prior.get('fly', 0) > .5      # these two know how to get past a first page
        self.bad_shades = set(reaction.words(b.text)[1]) if hasattr(reaction, "words") else set()
    def game_over(self):
        super().game_over(); self.doors = {}; [getattr(p, "over", int)() for p in self.crew.values()]
    def make(self, w): return {"swap": Swap, "fly": Shoot, "volley": Volley, "cut": Cut, "put": Put, "lead": Lead}[w](self)
    def feel_rest(self):
        """How long has everything been at rest? What moves in the same place all the time (a flag, a clock) does not count."""
        e = self.eye; m = e.diff > 18; wide = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
        if self.haunt is None or self.haunt.shape != wide.shape: self.haunt = np.zeros_like(wide); self.seen_n = 0
        self.seen_n += 1; a = max(.02, 1 / (15 + self.seen_n)); self.haunt += a * (wide - self.haunt) if not self.busy else 0; self.free = self.haunt < .12; self.stir = int((m & self.free).sum()); self.quiet = 0 if self.stir > 6 else self.quiet + 1
    haunt, free = None, None
    def still(self, x, y): f, k = self.free, self.eye.k; return bool(f[max(0, min(int(y / k), f.shape[0] - 1)), max(0, min(int(x / k), f.shape[1] - 1))])      # no scenery that moves by itself
    @property
    def busy(self): return bool(self.way and self.way in self.crew and self.crew[self.way].busy)      # what our own doing moves is no scenery
    def written(self, x, y):
        """Is this a word or a number on the screen?"""
        w = self.a.watcher; return any(abs(x - a) < 1.3 * b and abs(y - c) < 1.2 * d for a, c, b, d in w.boxes()) or any(abs(x - q.x) < .8 * q.w and abs(y - q.y) < .8 * q.h for q in w.slots if q.seen > self.eye.t - 5)
    def do(self):
        if not self.pointing or self.b.types: return super().do()
        t = self.eye.t; self.feel_rest(); q = self.door(t)
        if q: self.why = "a button that nobody has pressed"; self.last = None; p = self.prog().click(*q).hold((), 400); p.commit = True; return p
        self.won += self.got if self.a.watcher.sure else 0; r = NONE
        for _ in range(3):
            if self.way is None or t > self.end and (t > self.end + 6 or not getattr(self.crew.get(self.way), "busy", False)): self.choose(t)
            if self.way == "other": break
            p = self.crew.get(self.way) or self.crew.setdefault(self.way, self.make(self.way)); r = p.go()
            if not isinstance(r, str): break
            self.turns_.tell(self.way, 0.0 if p.lends else -.6)
            if p.lends and "volley" in self.prior: p.lends = False; self.rates.setdefault(self.way, 0.0); self.way = "volley"; self.won = 0.0; self.from_ = (t, self.a.watcher.points); self.end = t + 1.5 * self.TURN; continue
            self.rates.setdefault(self.way, 0.0); self.way = None                  # it finds nothing to work with
        self.settled = self.way not in (None, "other") and (self.crew[self.way].sees or self.crew[self.way].busy)
        if self.settled: self.alive = t
        if isinstance(r, str): return super().do()
        self.last = None; self.why = f"{self.way}: {self.crew[self.way].why}"; return r
    def door(self, t):
        """Nothing answers to our dragging and no point has come: we may still be on a first page. Something that looks like a button and stays there is pressed, twice at most."""
        e = self.eye; self.calm = 0 if e.news > .002 else self.calm + 1; self.moved = t if self.calm == 0 else self.moved
        ended = t - max(self.a.watcher.changed, self.moved, self.a.play_since) > 12           # the picture has stood still for long, whatever we do: a last page
        if t < self.knock or not ended and (self.busy or self.a.watcher.points or any(p.proof > 0 or p.playing for p in self.crew.values())): return None
        self.knock = t + 2.5; now = e.buttons()[:3]
        if ended: now += [(o.x, o.y) for o in e.objects() if .03 * e.W < o.w < .4 * e.W and .03 * e.H < o.h < .25 * e.H][:8]
        old, self.seen_doors = self.seen_doors, now
        for q in now:
            k = (round(q[0] / 24), round(q[1] / 24))
            if self.doors.get(k, 0) < 2 and any(abs(q[0] - o[0]) + abs(q[1] - o[1]) < 10 for o in old): self.doors[k] = self.doors.get(k, 0) + 1; return q
        return None
    def choose(self, t):
        """Who drags next. While no way has brought points: the brief's words, what each has shown so far, and curiosity. Once points come: the way that brings
        most of them in the same time, but each way the words allow gets one turn before that is settled, unless the first one does well from the start."""
        w, pts = self.way, self.a.watcher.points
        if w:
            p = self.crew.get(w); self.turns_.tell(w, min(1.0, .5 * self.won) + (.3 * p.proof if p else 0) - .5 * (w == "volley" and self.won <= 0)); long = max(4.0, t - self.from_[0]); now = max(0, pts - self.from_[1]) / long
            self.rates[w] = now if w not in self.rates else .6 * self.rates[w] + .4 * now
        top = max(self.rates.values(), default=0); new = [q for q in self.prior if self.prior[q] >= .3 and q not in self.rates]
        if top > 0 and new and t > 60: self.way = new[0]
        elif top > 0:
            best = max(self.rates, key=self.rates.get); self.steady += 1; self.way = best if self.steady % 6 else self.turns_.pick(list(self.rates), lambda q: self.prior[q])
        elif new and w: self.way = max(new, key=self.prior.get)                              # a whole turn without a point: somebody else
        else: self.way = self.turns_.pick(list(self.prior), lambda q: self.prior[q])
        self.won = 0.0; self.from_ = (t, pts); self.end = t + self.TURN * (1.5 if self.way in ("fly", "volley") else 1); self.last = None
    from_, steady = (0.0, 0), 0

class Player:
    """One way of dragging. go() returns a program, None to wait, or NONE. sees: it knows what it plays with. proof: 0 to 1, how well the picture answers."""
    sees, proof, why, busy, playing, lends = False, 0.0, "", False, False, False      # lends: it lets another way try, without having failed
    def __init__(s, h): s.h, s.eye, s.b = h, h.eye, h.b
    def prog(s): p = s.h.prog(); return p

class Swap(Player):
    """A lattice of pieces: the board reader of match.py finds it in the picture, whatever the brief calls it."""
    def __init__(s, h): super().__init__(h); s.hand = match.Swaps(h.a); s.blind = 0
    def go(s):
        k = s.hand
        if k.b_.at is None and not s.sees:
            s.blind += 1; s.why = "looking for a board"
            if s.blind > 12: s.blind = 0; return NONE
            if not k.b_.find(s.eye.full): return None
            k.found(); k.grown = 0; k.b_.hold = 1
        s.sees = True; s.blind = 0; r = k.step(); s.why = getattr(k, "why", ""); s.proof = float(k.rounds == 0 and k.duds < 3)
        if k.blind > 40: s.sees = False; return NONE
        return r
    def over(s): s.hand.reset()

class Shoot(Player):
    """A thing that flies when we let go: launch.py measures the flights and plans the next pull, whatever the brief calls it."""
    def __init__(s, h): super().__init__(h); s.hand = launch.Launch(h.a); s.hand.how = "drag"; s.sees = True; s.n = 0; s.begun = h.eye.t; s.rest = .6; s.last = 0
    @property
    def busy(s): return s.hand.phase == "watch"
    def go(s):
        s.rest = .97 * s.rest + .03 * (s.h.quiet >= 2 and float((s.h.haunt > .12).mean()) < .12)      # where much of the picture is in motion all the time, that is no scenery
        if s.rest < .2 and s.eye.t - s.begun > 10 and s.last < 1 and not s.h.a.watcher.points: s.last += 1; s.rest = .6; s.begun = s.eye.t; s.why, s.lends = 'nothing ever rests here', True; return NONE
        k = s.hand; r = k.step(); s.why = getattr(k, "why", ""); s.n += r is not None and k.phase == "watch"; hits = len(k.speeds); s.proof = min(1.0, hits / max(3, s.n)); s.sees = k.fails < 6
        if k.fails > 8 and s.n % 3 == 0: k.fails = 3; return NONE
        return r

class Volley(Player):
    """Shots at things that never rest: pull, let go, and again at once. Where to take hold and whether the shot goes with the pull or against it is learned
    from points and from what flies away from our hand; until then every way gets its turn."""
    def __init__(s, h):
        super().__init__(h); s.grips, s.ways = Luck(h.rng, .3), Luck(h.rng, .3); s.step_, s.spots, s.looked, s.shots, s.now, s.n, s.quick = 0, [], -9.0, [], None, 0, 1200.0; s.toward = h.b.has(r"\bdrag (?:towards?|in the direction)|\btowards? where"); s.begun = h.eye.t
    @property
    def busy(s): return s.step_ > 0
    def over(s): s.step_, s.shots, s.looked = 0, [], -9.0
    def hold_of(s):
        """Where we may take hold: things that stay in their place, round ones and those in the middle of an edge first."""
        e, h, W, H = s.eye, s.h, s.eye.W, s.eye.H; out = []
        for p in launch.parts(e.full):
            if p.r > .17 * min(W, H) or p.r < .008 * W or p.text > 1 or h.written(p.x, p.y) or not h.still(p.x, p.y): continue
            mid = min(abs(p.x / W - .5), abs(p.y / H - .5)); out.append((.4 * p.round - .8 * mid + .3 * (p.y > .5 * H) - .2 * p.edge, p.x, p.y))
        out.sort(reverse=True); keep = []
        for _, x, y in out:
            if all(math.hypot(x - a, y - b) > .07 * W for a, b in keep): keep.append((x, y))
        s.spots = keep[:6] or [(W / 2, .75 * H)]
    def key(s, g): return round(g[0] / (.07 * s.eye.W)), round(g[1] / (.07 * s.eye.W))
    def credit(s, t):
        """Points belong to the shot that was in the air. Something fast that leaves our hand shows that the hold and the direction are right."""
        e, h, W = s.eye, s.h, s.eye.W; s.shots = [q for q in s.shots if t - q["t"] < 2.5]
        for q in s.shots:
            if not q["flew"] and .1 < t - q["t"] < .9:
                for o in e.tracks:
                    v = math.hypot(o.vx, o.vy); x, y = o.x - q["at"][0], o.y - q["at"][1]; d = math.hypot(x, y)
                    if o.age and v > .5 * W and d > .04 * W and x * o.vx + y * o.vy > .9 * d * v:
                        c = (o.vx * q["pull"][0] + o.vy * q["pull"][1]) / (v * math.hypot(*q["pull"]))
                        if abs(c) > .9: q["flew"] = True; s.quick += .3 * (v - s.quick); s.grips.tell(s.key(q["at"]), .3); s.ways.tell(1 if c > 0 else -1, .4); break
        if h.got > 0 and s.shots: q = s.shots[0]; s.grips.tell(s.key(q["at"]), min(1.0, h.got)); s.ways.tell(q["way"], .5 * min(1.0, h.got)); q["won"] = True
    def go(s):
        e, h, t, W, H = s.eye, s.h, s.eye.t, s.eye.W, s.eye.H; L = min(W, H); e.track(e.movers(10)); s.credit(t); s.sees = s.proof > 0 or t - s.begun < 8
        if s.step_:                                                            # pulled: hold for one reply, then let go
            q = s.now; at = (q["at"][0] + q["pull"][0], q["at"][1] + q["pull"][1]); s.step_ -= 1; p = s.prog()
            if s.step_: return p.hold((), 200, at, "left")
            q["t"] = t + .2; s.shots.append(q); s.n += 1; return p.hold((), 50, at, "left").hold((), 150, at)
        if t - s.looked > 6: s.looked = t; s.hold_of()
        tried = s.n > 5 * len(s.spots) and not any(v > 0 for v in s.grips.sums.values()); s.proof = float(any(v > .2 for v in s.grips.sums.values()))
        if tried: s.n = 0; return NONE
        rank = {s.key(g): i for i, g in enumerate(s.spots)}; k = s.grips.pick(list(rank), lambda k: -.06 * rank[k]); g = s.spots[rank[k]]
        way = s.ways.pick([-1, 1], lambda w: .15 * ((w > 0) == s.toward)); foes = [o for o in e.tracks if o.area > .0004 * W * H and o.w < .4 * W and o.h < .4 * H and math.hypot(o.x - g[0], o.y - g[1]) > .12 * W and h.still(g[0], g[1]) and not h.written(o.x, o.y)]
        o = min(foes, key=lambda o: math.hypot(o.x - g[0], o.y - g[1]) - 2 * max(0, s.near(o)), default=None)
        if o: f = .6 + math.hypot(o.x - g[0], o.y - g[1]) / s.quick; vx, vy = (o.vx, o.vy) if o.age and math.hypot(o.vx, o.vy) < .5 * W else (0, 0); x, y = o.x + f * vx - g[0], o.y + f * vy - g[1]
        else: a = 2.39996 * s.n; x, y = math.cos(a), -abs(math.sin(a))
        d = math.hypot(x, y) or 1; n = (.3, .22, .4)[s.n % 3] * L; v = (way * x / d * n, way * y / d * n); f = 1.0
        for p0, q0, m in ((g[0], v[0], W), (g[1], v[1], H)): f = min(f, max(.1, (m - 6 - p0) / q0) if q0 > 0 else max(.1, (p0 - 6) / -q0) if q0 < 0 else 1.0)
        v = (v[0] * f, v[1] * f); s.now = dict(at=g, pull=v, way=way, t=t, flew=False); s.step_ = 2; s.why = f"{'at ' + h.shade(o) if o else 'anywhere'}, held at {g[0]:.0f},{g[1]:.0f}, {'with' if way > 0 else 'against'} the pull"; h.quiet = 0
        return s.prog().hold((), 50, g).hold((), 50, g, "left").hold((), 50, (g[0] + .5 * v[0], g[1] + .5 * v[1]), "left").hold((), 50, (g[0] + v[0], g[1] + v[1]), "left")
    def near(s, o):
        """Things that come down on us, or are about to leave, first."""
        return o.vy * .3

class Cut(Player):
    """Cross what moves, where it will be when the stroke arrives, and keep clear of what costs us. Where nothing moves, cut things that stand still: it may be a menu."""
    def __init__(s, h): super().__init__(h); s.cuts, s.still, s.calm = [], -9.0, 0; s.door = s.good = None; s.fall, s.speeds, s.hurt, s.first = 0.0, {}, -9.0, {}
    def over(s): s.cuts = []; s.h.dud = {}
    def colour(s, o):
        """Gives a moving thing its own colour, without the ground behind it. Returns whether much of it has a colour the brief warns of."""
        e, k = s.eye, s.eye.k; c = np.s_[max(0, int(o.top / k)):int(o.bottom / k) + 1, max(0, int(o.left / k)):int(o.right / k) + 1]; now = e.img[c].reshape(-1, 3)
        if e.prev_img is None or not len(now): return False
        own = now[np.abs(now.astype(int) - e.prev_img[c].reshape(-1, 3)).max(1) > 14]
        if len(own) < 8: return False
        o.color = tuple(int(v) for v in np.median(own, 0)); m = reaction.shades(own); return any(m[reaction.COLOURS.index(b)] > .25 for b in s.h.bad_shades if b in reaction.COLOURS)
    REACH = .05
    def bad(s, o, k): return s.h.taste.get(k, 0) < -.5 or s.h.shade(o) in s.h.bad_shades
    def go(s):
        e, h, t, W = s.eye, s.h, s.eye.t, s.eye.W; new = [o for o in e.track(e.movers(10)) if .0002 * W * e.H < o.w * o.h and o.w < .3 * W and o.h < .4 * e.H]; s.cuts = [q for q in s.cuts if t - q[0] < 1.4]; h.close = []      # a game mostly ends by what we missed, so what we cut last is not to blame
        for k in list(h.taste): h.taste[k] *= .998                             # and one mistake is forgotten in the end
        if h.got > 0:
            for _, k in s.cuts: h.taste[k] = min(3, h.taste.get(k, 0) + .3)
            s.proof = 1.0
        if e.change > .3 and h.got <= 0 and t > s.hurt + 2:                    # a flash right after a cut, and no points: that was a mistake
            s.hurt = t
            for k in {k for u, k in s.cuts if .1 < t - u < 1.0}: h.taste[k] = h.taste.get(k, 0) - .8
        s.first = {o.id: s.first.get(o.id, (o.x, o.y)) for o in new}            # what only grows or turns in its place has not moved
        moving = [o for o in new if o.age and math.hypot(o.vx, o.vy) > .06 * W and math.hypot(o.x - s.first[o.id][0], o.y - s.first[o.id][1]) > .04 * W]; s.calm = 0 if moving else s.calm + 1; s.sees = s.calm < 15; s.playing = s.calm < 8; good, bad = [], []
        for o in moving: dark = s.colour(o); k = h.kind_of(o); (bad if dark or s.bad(o, k) else good).append((o, k))
        for o in moving:                                                       # how fast do things fall here?
            if o.id in s.speeds and o.age > 1: a = (o.vy - s.speeds[o.id]) / e.dt; s.fall += .15 * (max(-.5 * e.H, min(3.0 * e.H, a)) - s.fall)
        s.speeds = {o.id: o.vy for o in moving}; L = .3; drop = s.fall * (.1 * L + L * L / 2); spot = lambda o: (o.x + L * o.vx, o.y + L * o.vy + drop)
        line = []
        for o, k in sorted(good, key=lambda q: (-h.taste.get(q[1], 0), -abs(q[0].y - e.H / 2))):
            x, y = spot(o)
            if len(line) == 3 or not (0 < x < W and 0 < y < e.H): continue
            r = .5 * max(o.w, o.h) + s.REACH * W; last = line[-1:]; d = math.hypot(x - last[0][0], y - last[0][1]) or 1 if last else 1
            for a in (0.0, .8, -.8, 1.57, 3.14, 2.34, 3.94, 4.71) if not last else (math.atan2(y - last[0][1], x - last[0][0]),):
                B = (x + r * math.cos(a), y + r * math.sin(a)); way = [last[0] if last else (x - r * math.cos(a), y - r * math.sin(a)), B]
                if all(s.off(spot(q), *way) > .6 * max(q.w, q.h) + .02 * W for q, _ in bad): break
            else: continue
            line = line + [B] if line else way; s.cuts.append((t, k)); s.why = f"across {h.shade(o)} at {x:.0f},{y:.0f}"
        if line:
            (x, y), (a, b) = line[:2]; g = 8 / (math.hypot(a - x, b - y) or 1); line.insert(1, (x + g * (a - x), y + g * (b - y))); p = s.prog()      # many games take the first small move as the start of a stroke
            for q in line: p.hold((), 50, q, "left")
            return p.hold((), 200 - p.ms, line[-1])                            # with two things the next reply lets go
        if h.got > 0 and s.door: s.good, s.door = s.door, None                 # the last thing we cut in a menu led to a game that brings points
        if s.calm > 5 and t - s.still > 1.2:
            s.still = t; q = s.alive(new)
            if q:
                x, y, w = q; k = (round(x / 24), round(y / 24)); h.dud[k] = h.dud.get(k, 0) + 1; s.door = q; r = .5 * w + .04 * W; s.why = f"nothing moves: across {x:.0f},{y:.0f}"; p = s.prog(); p.drag((x - r, y - .3 * r), (x + r, y + .3 * r), 250); p.commit = True; return p
        s.why = "waiting for something to cut"; return s.prog().hold((), 200)
    def alive(s, new):
        """What to cut on a page that stands still: what led to points before, then what turns or glows in its place, then anything else."""
        e, h, W = s.eye, s.h, s.eye.W; hot = cv2.morphologyEx((e.heat > .3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); q = [(o.x, o.y, o.w, .5 * min(1, o.w / (.08 * W))) for o in e.blobs(hot, 30)[:8] if o.w < .4 * W] + [(o.x, o.y, o.w, .0) for o in new[:12]] + [(x, y, .1 * W, .1) for x, y in e.buttons()[:3]] + [(o.x, o.y, o.w, .05) for o in e.objects()[:10] if .02 * W < o.w < .3 * W]
        if s.good: q.append((*s.good, 1.0))
        return max(q, key=lambda o: o[3] + .3 * (1 - abs(o[0] / W - .5) * 2) - .4 * h.dud.get((round(o[0] / 24), round(o[1] / 24)), 0), default=(None,))[:3] if q else None
    @staticmethod
    def off(p, a, b): d = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 or 1; f = max(0, min(1, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / d)); return math.hypot(a[0] + f * (b[0] - a[0]) - p[0], a[1] + f * (b[1] - a[1]) - p[1])

class Put(Player):
    """Take a thing somewhere and see whether it stays. What can be moved, and what may go onto what, is learned by looks, so one good pair is repeated on all like it."""
    def __init__(s, h): super().__init__(h); s.pairs, s.loose, s.sorts = Luck(h.rng, .2), Luck(h.rng, .3), Luck(h.rng, .2); s.last = None; s.tried = {}; s.log = []; s.since = 0.0
    rel, fled = None, 0
    def over(s): s.last = None; s.tried = {}; s.busy = False
    def places(s):
        """Separate things, and faint fields: slots and plots often differ from the ground by a shade only."""
        e, W, H = s.eye, s.eye.W, s.eye.H; q = [(o.x, o.y, o.w, o.h) for o in e.things() if o.area > .0005 * W * H and o.w < .4 * W and o.h < .4 * H][:24]
        for x, y, w, h in puzzles.rects(e.gray, .03, .35)[:40]:
            c = ((x + w / 2) * e.k, (y + h / 2) * e.k, w * e.k, h * e.k)
            if len(q) < 36 and all(abs(c[0] - o[0]) + abs(c[1] - o[1]) > .02 * W for o in q): q.append(c)
        text = s.h.a.watcher.boxes(); return [o for o in q if not any(abs(o[0] - x) < w and abs(o[1] - y) < h and o[3] < 3 * h for x, y, w, h in text)]
    def bit(s, img, o): k = s.eye.k; r = max(2, int(.3 * min(o[2], o[3]) / k)); x, y = int(o[0] / k), int(o[1] / k); return img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].astype(int)
    def tone(s, o):
        """Its colour without the ground, and whether it is hollow: an outline, a slot, an empty field."""
        e, k = s.eye, s.eye.k; e.background(); q = e.img[max(0, int((o[1] - o[3] / 2) / k)):int((o[1] + o[3] / 2) / k) + 1, max(0, int((o[0] - o[2] / 2) / k)):int((o[0] + o[2] / 2) / k) + 1].reshape(-1, 3).astype(int); own = q[np.abs(q - e.bg).max(1) > 40]; mid = s.bit(e.img, o).reshape(-1, 3)
        return (np.median(own, 0) if len(own) > 5 else e.bg), bool(len(mid) and float((np.abs(mid - e.bg).max(1) > 40).mean()) < .3)
    def relation(s, A, B):
        """How two things compare, in words that hold for other pairs as well: same colour or not, a hollow place or a full one, the same size or not."""
        return float(np.abs(A[0][0] - B[0][0]).max()) < 45, B[0][1], abs(math.log(A[1] / B[1])) < .4
    def go(s):
        e, h, t = s.eye, s.h, s.eye.t
        if s.last:
            a, b, ka, kb, old, gain = s.last; s.last[5] += h.got
            if (h.quiet < 2 or t - s.since < .6) and t - s.since < 3: s.why = "does it stay?"; return None
            s.last = None; s.busy = False
            if old.shape == e.img.shape:
                left = float(np.abs(s.bit(old, a) - s.bit(e.img, a)).mean()) > 12; came = float(np.abs(s.bit(old, b) - s.bit(e.img, b)).mean()) > 8; stays = left and came; v = .4 * stays + min(1.0, s.last_gain(gain, h)); s.log = s.log[-7:] + [stays or gain > 0]; s.proof = sum(s.log) / len(s.log); s.sees = any(s.log)
                s.fled += left and not came and gain <= 0
                if s.fled > 1 and s.fled > 2 * sum(s.log): h.prior["fly"] = max(1.0, h.prior.get("fly", 0)); h.prior["volley"] = .3; s.fled = 0; h.end = 0.0      # it did not stay where we put it: it flies
                s.pairs.tell((ka, kb), v - .1); s.sorts.tell(s.rel, v - .1); s.loose.tell(ka, .5 * left + min(1.0, gain) - .1)
                if not stays: k = s.key(a, b); s.tried[k] = s.tried.get(k, 0) + 1
                else: s.tried = {}
        if h.quiet < 2 and t - s.since < 3.5: s.why = "waiting for rest"; return None
        q = s.places()
        if len(q) < 2 or len(s.log) == 8 and not any(s.log) and h.rng.random() < .2: s.log = []; return NONE
        looks = [h.look(*o[:2]) for o in q]; best = None; W = e.W; T = [(s.tone(o), max(o[2], o[3])) for o in q]; rels = {}
        for i, a in enumerate(q):
            if a[2] > .25 * W: continue
            base = s.loose.value(looks[i]) + (.15 if s.loose.n.get(looks[i], 0) == 0 else 0) - .4 * T[i][0][1]
            for j, b in enumerate(q):
                if i == j or abs(a[0] - b[0]) + abs(a[1] - b[1]) < .05 * W: continue
                rel = s.relation(T[i], T[j]); u = rels.setdefault(rel, s.sorts.value(rel) + .15 * rel[0] + .15 * rel[1] + .05 * rel[2]); v = base + 1.2 * s.pairs.value((looks[i], looks[j])) + 1.2 * u - .4 * s.tried.get(s.key(a, b), 0) + .12 * h.rng.random()
                if best is None or v > best[0]: best = (v, i, j)
        if best is None: return NONE
        _, i, j = best; a, b = q[i], q[j]; s.rel = s.relation(T[i], T[j]); s.last = [a, b, looks[i], looks[j], e.img.copy(), 0.0]; p = s.prog(); p.drag(a[:2], b[:2], 300, rest=100); p.commit = True; s.since = t + .2 + p.ms / 1000; s.busy = True; h.quiet = 0; s.why = f"{a[0]:.0f},{a[1]:.0f} onto {b[0]:.0f},{b[1]:.0f}"; return p
    def last_gain(s, g, h): return g
    @staticmethod
    def key(a, b): return tuple(round(v / 24) for v in (*a[:2], *b[:2]))

class Lead(Player):
    """The pointer itself steers. Go to what brings points, by way of what does not hurt; what something is worth shows when we are near it."""
    def __init__(s, h): super().__init__(h); s.near, s.follows, s.goal, s.shun, s.sees = [], {}, None, [], True
    def over(s): s.near = []; s.goal = None
    def go(s):
        e, h, t, W, H = s.eye, s.h, s.eye.t, s.eye.W, s.eye.H; at = h.a.cursor or (W / 2, H / 2); new = [o for o in e.track(e.things()) if o.area > .0002 * W * H and o.w < .3 * W and o.h < .4 * H]
        s.near = [q for q in s.near if t - q[0] < 1.0] + [(t, h.kind_of(o)) for o in new if math.hypot(o.x - at[0], o.y - at[1]) < .5 * max(o.w, o.h) + .05 * W]; h.close = sorted({k for _, k in s.near})
        if h.got > 0:
            for k in h.close: h.taste[k] = min(3, h.taste.get(k, 0) + .3)
            s.proof = 1.0
        for o in new:                                                          # what keeps coming to the pointer is ours
            v, x, y = math.hypot(o.vx, o.vy), at[0] - o.x, at[1] - o.y; d = math.hypot(x, y)
            if o.age and v > .05 * W and d > .03 * W: k = h.kind_of(o); s.follows[k] = max(-6, min(20, s.follows.get(k, 0) + (1 if o.vx * x + o.vy * y > .9 * v * d else -1.5)))
        me = [o for o in new if s.follows.get(h.kind_of(o), 0) > 3] or [o for o in new if math.hypot(o.x - at[0], o.y - at[1]) < .06 * W and math.hypot(o.vx, o.vy) > .05 * W]; us = (me[0].x, me[0].y) if me and s.follows.get(h.kind_of(me[0]), 0) > 3 else at; foes = [o for o in new if o not in me and (h.likes(o) < -.4 or h.shade(o) in h.bad_shades)]
        def worth(o): far = math.hypot(o.x - us[0], o.y - us[1]) / W; return h.likes(o) - .8 * far - sum(max(0, 1 - math.hypot(o.x - f.x, o.y - f.y) / (.15 * W)) for f in foes)
        if s.goal:                                                              # stay with one aim until it is gone. One that nothing happens to for 3 seconds is left alone for a while
            keep = min((o for o in new if o not in me and math.hypot(o.x - s.goal[0], o.y - s.goal[1]) < .04 * W), key=lambda o: math.hypot(o.x - s.goal[0], o.y - s.goal[1]), default=None)
            if keep and t - s.goal[2] > 3: s.shun = [q for q in s.shun if t - q[2] < 6] + [(keep.x, keep.y, t)]
            s.goal = (keep.x, keep.y, s.goal[2]) if keep and t - s.goal[2] <= 3 and keep not in foes else None
        o = keep if s.goal else max((o for o in new if not any(math.hypot(o.x - q[0], o.y - q[1]) < .04 * W and t - q[2] < 6 for q in s.shun) and o not in me and o not in foes and (us is not at or math.hypot(o.x - at[0], o.y - at[1]) > .02 * W)), key=worth, default=None); s.goal = s.goal or ((o.x, o.y, t) if o else None); x, y = (o.x + .3 * o.vx, o.y + .3 * o.vy) if o else (W * (.5 + .35 * math.cos(t / 1.3)), H * (.5 + .35 * math.sin(t / 1.7))); s.why = f"to {h.shade(o)} at {x:.0f},{y:.0f}" if o else "looking about"
        for f in foes:
            d = math.hypot(f.x + .3 * f.vx - at[0], f.y + .3 * f.vy - at[1]) or 1; r = .7 * max(f.w, f.h) + .08 * W
            if d < r: x, y = at[0] + (at[0] - f.x) / d * .2 * W, at[1] + (at[1] - f.y) / d * .2 * W; s.why = "away from what hurts"
        p = s.prog(); return p.hold((), 100, ((at[0] + x) / 2, (at[1] + y) / 2)).hold((), 100, (x, y))
