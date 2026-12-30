"""Decides whether the skill in charge should stay. A brief can mislead us about the kind of game. When we can see the score and a skill
earns nothing for a good while, others whose controls fit get a turn, and the one with the most points a minute stays."""
import skills, brief

class Coach:
    FIRST, TURN = 80.0, 45.0      # seconds of play without a point before we doubt a skill, and how long another one may try
    def __init__(s, a):
        s.a = a; s.kind = a.brief.kind if a.brief.kind in skills.route() else "wander"; s.now = s.kind; s.time, s.won, s.last, s.dry, s.seen, s.trial = {}, {}, None, 0.0, 0, None
        b = a.brief; fits = lambda k: brief.FITS.get(k, lambda b: True)(b); s.others = [k for k in ["wander", "platform" if b.jump else None, "shooter" if b.fire or b.act else None, "aim" if b.mouse and b.dirs else None, "maze" if len(b.dirs) == 4 and not b.act else None] if k and k != s.kind and (k == "wander" or fits(k))]
    def make(s, k): return skills.route().get(k, skills.Wander)(s.a)
    def rate(s, k): return s.won.get(k, 0) / max(20.0, s.time.get(k, 0))
    def watch(s, t):
        """Once for every reply given while a game is on."""
        board = s.a.board; dt = 0 if s.last is None else min(.6, t - s.last); s.last = t; got = board.points - s.seen; s.seen = board.points
        if type(s.a.skill) is skills.Wander and s.now != "wander": s.now = "wander"; s.dry = 0.0                       # the agent gave up on the skill by itself
        s.time[s.now] = s.time.get(s.now, 0) + dt; s.won[s.now] = s.won.get(s.now, 0) + got; s.dry = 0.0 if got else s.dry + dt
        if board.mine is None or board.mine.label < 1 or not s.others: s.dry = min(s.dry, s.FIRST - 10); return             # we cannot see a score, so silence means nothing
        if s.dry < (s.FIRST if s.now == s.kind else s.TURN) or got: return
        new = [k for k in [s.kind] + s.others if k not in s.time]; best = max(s.time, key=s.rate)
        k = new[0] if new else best if s.rate(best) > 0 and best != s.now else min(s.time, key=s.time.get)
        if k != s.now: s.now = k; s.a.skill = s.make(k)
        s.dry = 0.0
