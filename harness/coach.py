"""Decides whether the skill in charge should stay. A brief can mislead us about the kind of game. When we can see the score and a skill
earns nothing for a good while, or dies again and again without beating its record, others whose controls fit get a turn. What each gets in
one game is compared, and the best stays."""
import skills, brief

class Coach:
    FIRST, TURN, STALE, REST = 75.0, 45.0, 120.0, 240.0      # seconds without a point before we doubt a skill, how long another may try, how long a skill may go without a record, and how long nobody is doubted after a guest did worse
    PROVEN = 2.0                                       # kinds with a skill of their own that has scored are doubted this many times more slowly
    until = 0.0
    def __init__(s, a):
        s.a = a; s.kind = s.now = a.brief.kind if a.brief.kind in skills.route() else "wander"; s.time, s.games = {}, {}; s.last, s.dry, s.seen, s.stale, s.top, s.peak, s.long, s.starts, s.turn = None, 0.0, 0, 0.0, 0, 0, 0.0, 0, 0.0
        b = a.brief; fits = lambda k: brief.FITS.get(k, lambda b: True)(b); s.others = [k for k in ["wander", "platform" if b.jump else None, "shooter" if b.fire else None, "aim" if b.mouse and b.dirs else None] if k and k != s.kind and (k == "wander" or fits(k))]
        s.makers = {}
    def add(s, name, make):
        """Let another player take turns as well. make(agent) returns something with step(), which may return None when it has no answer yet."""
        s.makers[name] = make; s.others.append(name)
    def result(s, k): g = sorted(s.games.get(k, [0]))[-6:]; return sum(g) / len(g)
    def ended(s):
        """A game is over: note what it brought, and see whether somebody else should play the next one."""
        if s.long < 2: return
        s.games.setdefault(s.now, []).append(s.peak); s.games[s.now] = s.games[s.now][-12:]; s.top = max(s.top, s.peak); s.peak = 0; s.long = 0.0
        if not s.known(): return
        if s.now != s.kind and s.result(s.now) < .5 * s.result(s.kind) and s.time[s.now] > 10: s.home(); return
        if s.last is not None and s.last > s.until and s.stale > s.patience(s.STALE): s.change()
    def known(s): return s.a.watcher.mine is not None and s.a.watcher.mine.label >= 1 and bool(s.others) and not s.a.watcher.doubtful
    def patience(s, base):
        """How long the one in charge may go on without what we hope for."""
        return s.TURN if s.now != s.kind else base * (s.PROVEN if s.kind != "wander" and s.watched > 0 else 1)
    watched = 0
    def home(s):
        """The guest did worse: back to our own skill at once, and no more doubts for a long time."""
        s.until = s.last + s.REST; s.dry = s.stale = s.turn = 0.0; s.now = s.kind; s.a.skill = (s.makers.get(s.kind) or skills.route().get(s.kind, skills.Wander))(s.a)
    def change(s, silent=False):
        """silent: the one in charge has earned nothing for long, so it cannot stay, however good it once was."""
        had = {k: v for k, v in s.time.items() if not silent or k != s.now} or s.time; new = [k for k in s.others if k not in s.time]; best = max(had, key=s.result); k = new[0] if new else best if s.result(best) > 0 else min(had, key=had.get); s.dry = s.stale = 0.0
        if not new: s.stale = -1e9 if s.result(best) > 0 else 0.0                                              # everyone has had a turn: the best one stays, unless it earns nothing any more
        s.turn = 0.0
        if not new and s.result(best) > 0 and k == best != s.kind: s.others = [q for q in s.others if q != k] + [s.kind]; s.kind = k; s.watched = 0      # the winner is now the one at home
        if k != s.now: s.now = k; s.a.skill = (s.makers.get(k) or skills.route().get(k, skills.Wander))(s.a)
    adrift, gone, quits = 0.0, 0.0, 0
    def resigned(s, dt):
        """A skill that cannot find what it plays with says so: resign, or lost_long, is True. After half a minute somebody else takes over."""
        k = s.a.skill; out = bool(getattr(k, "resign", False) or getattr(k, "lost_long", False)) and type(k) is not skills.Wander
        s.adrift += dt * out; s.gone = 0.0 if out else s.gone + dt
        if s.gone > 5: s.adrift = 0.0                                                          # it has been fine for a while
        if s.adrift < 30 or s.a.watcher.doubtful is False and s.dry < 15: return False            # points come in all the same
        s.adrift = 0.0; s.quits += 1; s.games.setdefault(s.now, []).append(s.peak); s.peak = 0; new = [q for q in s.others if q not in s.time]; k = new[0] if new else "wander"
        if s.now == s.kind: s.kind = k; s.others = [q for q in s.others if q != k] + [s.now] * (s.quits < 2)
        s.now = k; s.turn = s.dry = s.stale = 0.0; s.until = (s.last or 0) + 60; s.a.skill = (s.makers.get(k) or skills.route().get(k, skills.Wander))(s.a); return True
    def watch(s, t):
        """Once for every reply given while a game is on."""
        board = s.a.watcher; dt = 0 if s.last is None else min(.6, t - s.last); s.last = t; got = board.points - s.seen; s.seen = board.points
        if type(s.a.skill) is skills.Wander and s.now != "wander": s.now = "wander"; s.dry = 0.0                       # the agent gave up on the skill by itself
        if board.mine and board.mine.starts != s.starts: s.starts = board.mine.starts; s.ended()
        s.turn += dt; s.time[s.now] = s.time.get(s.now, 0) + dt; s.long += dt; s.dry = 0.0 if got else s.dry + dt; s.peak += got; s.watched += got * (s.now == s.kind); s.stale = 0.0 if s.peak > s.top else s.stale + dt
        if s.resigned(dt): return
        if not s.known():
            if s.now != s.kind and s.turn > 1.4 * s.TURN: s.home()                                                      # a guest nobody can judge does not stay
            s.dry = min(s.dry, s.FIRST - 10); return                                                     # we cannot see a score, so silence means nothing
        late = s.now != s.kind and s.stale > -1 and s.turn > 1.4 * s.TURN and s.stale > 10                              # a guest has had its turn, and the game does not end by itself
        if t < s.until and s.now == s.kind: return
        if s.dry > s.patience(s.FIRST) or late:
            s.games.setdefault(s.now, []).append(s.peak); s.peak = 0
            if s.now != s.kind and s.result(s.now) < s.result(s.kind): s.home()
            else: s.change(not late)
