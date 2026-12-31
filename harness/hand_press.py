"""Pressing: one button or a few and no steering, where the right moment decides. What a press does differs from game to game, so several players share the
time and the points say who goes on:

    beats    press in a steady rhythm. Which one suits is learned over many short lives; rhythms that are alike share what they earned
    body     something of ours answers to the button (body.py): foresee where each way of pressing takes it and what it would run into
    mash     as often as the keys allow, where the brief asks for it
    lanes    several keys side by side: things come down to a line, and each key belongs to a strip

A life ends when the game does. Points per life count, or the time we lasted where no score can be read."""
import math
import numpy as np
import reaction
from skills import Wander
from body import Answer, Ahead, plan
SLOT = .05
OVER = ("GAMEOVER", "YOUDIED", "YOULOSE", "YOULOST", "TRYAGAIN", "PLAYAGAIN", "YOUCRASHED", "FINALSCORE")
POINT = {"click": "@click", "hold": "@click", "right-click": "@right-click"}

class Purse:
    """What each player earned: points, seconds and lives."""
    def __init__(s): s.points = s.time = s.lives = 0.0; s.runs = []; s.turns = 0

class Hand(Wander):
    name = "press"; page = None; over = stirred = False; calm = 0; gained = -9.0
    def __init__(self, a):
        super().__init__(a); b = self.b; off = {k for k in a.hands_off if k not in b.both} | {"Escape", "Tab"}
        ks = [k for k in dict.fromkeys([b.jump, b.act, *b.other, b.fire, *(POINT[g] for g in sorted(b.point) if g in POINT)]) if k and k not in off]; ks = ks or [k for k in b.start if k not in off] or ["@click"]
        self.fires = b.fire if b.fire in ks and b.fire != ks[0] and len(ks) > 1 else None                         # a second key that shoots is simply used all the time
        same = {"@click"} if "@click" in ks and len(ks) > 1 else set(); self.press_keys = [k for k in ks if k not in same and k != self.fires] or ks[:1]; self.key = self.press_keys[0]
        self.beats = [(8, 2), (12, 2), (16, 2), (6, 2), (24, 2), (12, 6), (20, 10), (36, 2), (4, 2), (24, 16), (8, 4), (10, 7), (40, 30), (60, 2)]
        if b.has(r"\b(?:hold|holding|longer|release)\b"): self.beats = [(12, 6), (8, 4), (12, 2), (20, 10), (24, 16), (8, 2), (10, 7), (40, 30), (24, 2), (16, 4), (30, 12), (6, 2), (60, 45)]
        self.mash = b.mash or b.has(r"\bas (?:often|fast|quickly|many times) as\b|\b(?:rapidly|repeatedly|mash)\b"); self.best_run = b.has(r"\b(?:best|longest|highest|one|single) (?:run|flight|game|life|round|try)\b")
        self.purses = {}; self.now = None; self.since = self.last_t = -9.0; self.life = 0; self.won = 0.0; self.start_points = 0; self.down = False; self.phase = 0; self.long = 0.0; self.starts = 0; self.counted_at = 0
        self.guests = {}                                                       # players that exist already and need nothing but several keys, or a thing to press and a shop
        if a.params.get("guests", True) and len(self.press_keys) > 2: self.guests["lanes"] = reaction.Rhythm(a)
        if a.params.get("guests", True) and self.shop and self.mash: self.guests["shop"] = reaction.Clicker(a)
        self.answer = Answer(a.eye); self.ahead = Ahead(a.eye, self.answer); self.settled = True
    def game_over(self): self.end(True)
    def end(self, dead):
        """A life or a turn is over: put what it brought in the purse."""
        if self.now is None: return
        t = self.last_t; q = self.purses.setdefault(self.now, Purse()); lived = max(0.0, t - self.since)
        if lived > .5: q.points += self.won; q.time += lived; q.lives += dead; q.runs.append((self.won, lived, dead)); q.turns += 1
        if dead: self.ahead.died(t)
        self.now = None; self.won = 0.0
    def value(self, q):
        """Points a run would bring at this rate, or just the seconds it lasts."""
        T = q.time + 1e-6; life = min(60.0, (T + 4) / (q.lives + .4)); rate = q.points / T
        return (rate * (life if self.best_run else 20.0), life)
    def choose(self):
        """Who plays the next life: the best so far, with the benefit of the doubt for those who played less. Rhythms learn from their neighbours."""
        arms = [("beat", *q) for q in self.beats]
        if self.mash: arms.insert(0, ("beat", 2, 1))
        bodies = [("body",), ("body", "seek")] if self.answer.rule and self.answer.blob is not None else []; arms = bodies + arms
        if self.guests: arms = [(k,) for k in self.guests] + arms
        if not self.answer.rule and not self.guests and not self.mash and self.purses.get(("probe",), Purse()).time < (8 if self.a.watcher.points else 16): return ("probe",)
        got = any(z.points for z in self.purses.values()); turns = lambda k: self.purses.get(k, Purse()).turns
        for k in bodies:                                                                                     # who sees what happens goes first
            if turns(k) < (1 if got else 3 if k == ("body",) else 2): return k
        if bodies and not got and sum(z.turns for z in self.purses.values()) % 6: return max(bodies, key=lambda k: self.value(self.purses[k])[1] / (1 + turns(k)))
        V = {k: self.value(q) for k, q in self.purses.items()}; top = max((v[0] for v in V.values()), default=0) or 1; far = max((v[1] for v in V.values()), default=0) or 1; known = any(v[0] for v in V.values()); worth = {k: .85 * v[0] / top + .15 * v[1] / far if known else v[1] / far for k, v in V.items()}; N = 1 + sum(q.turns for q in self.purses.values())
        if sum(q.turns for k, q in self.purses.items() if k[0] == "beat") >= 6 and any(q.points for k, q in self.purses.items() if k[0] == "beat"):
            a, h = self.spare(); near = [(max(2, round(a * f)), max(1, round(h * f * g))) for f, g in ((.8, 1), (1.25, 1), (1, .5), (1, 1.6))]; arms += [k for k in dict.fromkeys(("beat", a, min(h, a - 1)) for a, h in near) if k not in arms]      # try variations of what works
        def score(k):
            n = m = 0.0
            for o, q in self.purses.items():
                w = 1.0 if o == k else 0 if o[0] != "beat" or k[0] != "beat" else math.exp(-((math.log(o[1] / k[1]) / .35) ** 2 + ((o[2] / o[1] - k[2] / k[1]) / .2) ** 2))
                n += w * q.turns; m += w * q.turns * worth[o]
            return (m + (.55 if k[0] == "body" else .3)) / (n + .6) + (.32 if k[0] == "beat" else .55) * math.sqrt(math.log(1 + N) / (n + .5)) - .012 * min(15, arms.index(k))
        return max(arms, key=score)
    def do(self):
        e, t, b = self.eye, self.eye.t, self.b; self.answer.rule and e.pair(e.things()); self.answer.look(); self.ahead.look(); w = self.a.watcher
        gap = t - self.last_t
        if gap > .7: self.end(True); self.down = False                                                      # the agent was busy with a menu
        if w.mine and w.mine.starts != self.starts: self.end(w.mine.starts > self.starts); self.starts = w.mine.starts
        if w.page is not None and w.page is not self.page:                                                  # we may press the next game on before anybody reads that this one is over
            self.page = w.page; over = any(w.page.find(q) for q in OVER)
            if over and not self.over: self.end(True)
            self.over = over
        self.last_t = t; got = w.points - self.counted_at if w.sure else 0; self.counted_at = w.points; self.won += max(0, got)
        if got > 0: self.ahead.won(t)
        if got > 0: self.gained = t
        if self.now:                                                                                         # a life that goes well is not interrupted
            idle = t - max(self.since, self.gained); gone = False
            if self.now[0] == "body": stop = idle > (25 if self.won else 14) or self.slow(t); gone = t - max(self.since, self.answer.seen) > 1.2      # it is not there any more: that was a life
            elif self.now[0] != "probe" and self.now[0] in self.guests: stop = idle > 15
            else: stop = t - self.since > (9 if self.purses.get(self.now, Purse()).turns < 2 else 20) or (self.now[0] == "probe" or not any(z.points for z in self.purses.values()) and not self.won) and self.trusted() and self.answer.blob is not None and self.answer.seen == t
            if stop or gone: self.end(gone)
        self.calm = self.calm + 1 if e.news < .00004 else 0; self.stirred = self.stirred or e.news > .003
        if self.calm == 6 and self.stirred and self.pressed_lately(): self.end(True); self.stirred = False; self.a.still_since = t - 99; self.a.probed = self.a.still_since      # it moved, now nothing does whatever we press: that was a life. Don't wait long
        if self.now is None: self.now = self.choose(); self.since = t; self.phase = 0
        if self.now[0] in self.guests: g = self.guests[self.now[0]]; p = g.step(); self.why = f"{self.now[0]}: {getattr(g, 'why', '')}"; self.alive = getattr(g, "alive", -9.0); return p or self.prog().hold((), 200)
        on = self.body() if self.now[0] == "body" else self.probe() if self.now[0] == "probe" else self.beat(*self.now[1:]); return self.give(on)
    def pressed_lately(self): k = self.answer.slot(self.eye.t); return any(self.answer.held.get(i) for i in range(k - 18, k))
    def beat(self, period, hold):
        on = [(self.phase + i) % period < hold for i in range(4)]; self.phase += 4; self.why = f"every {period * SLOT:.1f} s for {hold * SLOT:.2f}"; return on
    UNEVEN = np.array([q for gap, hold in ((9, 2), (13, 2), (17, 6), (7, 2), (12, 4), (21, 2), (10, 8), (15, 2)) for q in [True] * hold + [False] * (gap - hold)])
    def slow(self, t):
        """A body may live long and earn little. In its first two lives it hands over after a while if a rhythm did better, or if none has had a chance yet."""
        q = self.purses; long = t - self.since; others = [z for k, z in q.items() if k[0] != "body"]; best = max((z.points / (z.time + 1) for z in others), default=0)
        return long > 15 and best > 0 and q.get(self.now, Purse()).turns < 2 and self.won / long < 1.5 * best
    def spare(self):
        """The rhythm that did best so far, for moments when the body is out of sight."""
        V = {k: self.value(q) for k, q in self.purses.items() if k[0] == "beat" and q.points}; return max(V, key=V.get)[1:] if V else (12, 2)
    def trusted(self):
        """Is the body worth more than the rhythm that is on now? New ones are, until they have shown what they can do."""
        return bool(self.answer.rule) and self.choose()[0] == "body"
    def probe(self):
        """Presses of uneven length at uneven moments show best what a press does. A steady rhythm soon has us stuck at one edge."""
        n = len(self.UNEVEN); on = [bool(self.UNEVEN[(self.phase + i) % n]) for i in range(4)]; self.phase += 4; self.why = "what does a press do?"; return on
    def body(self):
        self.ahead.seek = len(self.now) > 1
        on = plan(self.answer, self.ahead, self.down, self.rng)
        if on is None: p = self.spare(); on = self.beat(*p); self.why = "lost myself"; return on
        self.why = f"{self.answer.rule[3]}{' seek' * self.ahead.seek} risk {self.ahead.risk:.1f}"; return on
    def give(self, on):
        """Four slots of 50 ms, from the moment this reply lands."""
        p = self.prog(); self.answer.press(self.eye.t + .2, on); self.n_given = getattr(self, "n_given", 0) + 1; ks = self.press_keys; key = ks[(self.life + len(self.purses)) % len(ks)] if len(ks) > 1 else self.key
        for i, q in enumerate(on): p.hold(([key] if q else []) + ([self.fires] if self.fires and (self.n_given * 4 + i) % 4 < 2 else []), SLOT * 1000)
        self.down = bool(on[-1]); return p
