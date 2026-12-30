"""Decides whether the skill in charge should stay. A brief can mislead us about the kind of game. When we can see the score and a skill
earns nothing for a good while, or dies again and again without beating its record, others whose controls fit get a turn. What each gets in
one game is compared, and the best stays. If there is a vision model (model_player.py), it is one of them."""
import skills, brief, model_player

class Coach:
    FIRST, TURN, STALE = 75.0, 45.0, 120.0      # seconds without a point before we doubt a skill, how long another may try, and how long a skill may go without a record
    def __init__(s, a):
        s.a = a; s.kind = s.now = a.brief.kind if a.brief.kind in skills.route() else "wander"; s.time, s.games = {}, {}; s.last, s.dry, s.seen, s.stale, s.top, s.peak, s.long, s.starts, s.turn = None, 0.0, 0, 0.0, 0, 0, 0.0, 0, 0.0
        b = a.brief; fits = lambda k: brief.FITS.get(k, lambda b: True)(b); s.others = [k for k in ["wander", "platform" if b.jump else None, "shooter" if b.fire else None, "aim" if b.mouse and b.dirs else None] if k and k != s.kind and (k == "wander" or fits(k))]
        if a.pilot.link: s.invite()
    def invite(s):
        """There is a model. In some kinds of game it starts and our skill is its first guest, in the others it is the other way round."""
        s.TURN = 65.0; s.trial = s.kind in model_player.LEAD | model_player.TRIAL                               # its answers take seconds and its notes come every quarter of a minute, so everybody's turns are longer
        if s.kind in model_player.LEAD: s.others.insert(0, s.kind); s.kind = s.now = "model"; s.a.skill = model_player.Model(s.a)
        else: s.others.insert(0, "model")
    trial = False
    def result(s, k): g = sorted(s.games.get(k, [0]))[-6:]; return sum(g) / len(g)
    def ended(s):
        """A game is over: note what it brought, and see whether somebody else should play the next one."""
        if s.long < 2: return
        s.games.setdefault(s.now, []).append(s.peak); s.games[s.now] = s.games[s.now][-12:]; s.top = max(s.top, s.peak); s.peak = 0; s.long = 0.0
        if not s.known(): return
        poor = s.now != s.kind and s.result(s.now) < .5 * s.result(s.kind)
        if poor and s.time[s.now] > 10 or s.stale > (s.STALE if s.now == s.kind else s.TURN): s.change()
    def known(s):
        """Is there a score we trust? With a model in the game, a number that keeps rising will do, also without a word beside it."""
        w = s.a.watcher; return w.mine is not None and (w.mine.label >= 1 or bool(s.a.pilot.link) and w.sure) and bool(s.others)
    def change(s, silent=False):
        """silent: the one in charge has earned nothing for long, so it cannot stay, however good it once was."""
        had = {k: v for k, v in s.time.items() if not silent or k != s.now} or s.time; new = [k for k in s.others if k not in s.time]; best = max(had, key=s.result); k = new[0] if new else best if s.result(best) > 0 else min(had, key=had.get); s.dry = s.stale = 0.0
        if not new: s.stale = -1e9 if s.result(best) > 0 else 0.0                                              # everyone has had a turn: the best one stays, unless it earns nothing any more
        s.turn = 0.0
        if k != s.now: s.now = k; s.a.skill = skills.route().get(k, skills.Wander)(s.a)
    def watch(s, t):
        """Once for every reply given while a game is on."""
        board = s.a.watcher; dt = 0 if s.last is None else min(.6, t - s.last); s.last = t; got = board.points - s.seen; s.seen = board.points
        if s.now == "model" and not s.a.pilot.link.up: return                                                          # the model is not there yet: what its filler earns says nothing about it
        if type(s.a.skill) is skills.Wander and s.now != "wander": s.now = "wander"; s.dry = 0.0                       # the agent gave up on the skill by itself
        if board.mine and board.mine.starts != s.starts: s.starts = board.mine.starts; s.ended()
        s.turn += dt; s.time[s.now] = s.time.get(s.now, 0) + dt; s.long += dt; s.dry = 0.0 if got else s.dry + dt; s.peak += got; s.stale = 0.0 if s.peak > s.top else s.stale + dt
        if not s.known(): s.dry = min(s.dry, s.FIRST - 10); return                                                     # we cannot see a score, so silence means nothing
        late = s.now != s.kind and s.stale > -1 and s.turn > 1.4 * s.TURN and s.stale > 10                              # a guest has had its turn, and the game does not end by itself
        if s.trial and s.kind == s.now and s.others[0] not in s.time and s.a.pilot.link.up and s.turn > 1.4 * s.TURN: s.games.setdefault(s.now, []).append(s.peak); s.top = max(s.top, s.peak); s.peak = 0; s.change(); return      # both get an equal first turn, also when the first one earns
        if s.dry > (s.FIRST if s.now == s.kind else s.TURN) or late: s.games.setdefault(s.now, []).append(s.peak); s.peak = 0; s.change(not late)
