"""Decides whether the skill in charge should stay. A brief can mislead us about the kind of game. When we can see the score and a skill
earns nothing for a good while, or dies again and again without beating its record, others whose controls fit get a turn. What each gets in
one game is compared, and the best stays. If there is a vision model (model_player.py), it is one of them. If there is a decision model (deciders.py),
it may say which skill comes next once one has failed. It never picks the first."""
import hands, kinds, model_player, skills
from chooser import Chooser

class Coach:
    FIRST, TURN, STALE, REST = 75.0, 45.0, 120.0, 240.0      # seconds without a point before we doubt a skill, how long another may try, how long a skill may go without a record, and how long nobody is doubted after a guest did worse
    PROVEN = 2.0                                       # kinds with a skill of their own that has scored are doubted this many times more slowly
    until = 0.0
    def __init__(s, a):
        s.a = a; s.kind = s.now = a.brief.kind if a.brief.kind in skills.route() else "wander"; s.time, s.games = {}, {}; s.last, s.dry, s.seen, s.stale, s.top, s.peak, s.long, s.starts, s.turn = None, 0.0, 0, 0.0, 0, 0, 0.0, 0, 0.0
        # what else the brief may mean, best first; the fallback last
        s.others = [k for k in a.brief.others if k in skills.route() and k != s.kind][:2] + ["wander"] * (s.kind != "wander")
        s.makers = {}; s.duel = False; s.beats = set()
        if a.params.get("chooser") and a.deciders.url and not a.params.get("general"): s.makers["plain"] = hands.pick; s.others.append("plain"); s.duel = s.kind == "wander"      # the general player with and without the decision model
        s.able, s.tip, s.asked = kinds.able(a.brief), None, None
        if a.pilot.link: s.invite()
    def add(s, name, make):
        """Let another player take turns as well. make(agent) returns something with step(), which may return None when it has no answer yet."""
        s.makers[name] = make; s.others.append(name)
    def invite(s):
        """There is a model. In some kinds of game it starts and our skill is its first guest, in the others it is the other way round."""
        s.TURN = 65.0; everywhere = s.a.params.get("qwen_lead") == "all" and s.kind not in model_player.OURS; s.trial = everywhere or s.kind in model_player.LEAD | model_player.TRIAL                               # its answers take seconds and its notes come every quarter of a minute, so everybody's turns are longer
        s.prove = s.a.params.get("qwen_lead") == "prove" and s.kind not in model_player.OURS | model_player.LEAD; s.trial = s.trial or s.prove
        if everywhere or s.kind in model_player.LEAD: s.others.insert(0, s.kind); s.kind = s.now = "model"; s.a.skill = model_player.Model(s.a)
        else: s.others.insert(0, "model")
    DUEL = 50.0                                        # seconds each of the two general players gets at first, where a score can be read
    def make(s, k): return s.makers[k](s.a) if k in s.makers else s.a.make(k)
    trial = prove = False
    SILENT, UNSEEN = 25.0, 45.0                        # with a model there: seconds our skill gets to earn its first point, where we can read the score and where we can't
    def proven(s, t, got):
        """Our skill starts, because where it fits it is far better than the model. But a brief misleads, and in nearly all games sensible play scores
        within 15 seconds. So without points the model soon takes its place, and where points come all the time nobody interrupts."""
        if got: s.beats.add(int(s.turn // 5))
        if s.watched > 0 or not s.a.pilot.link.up or s.now != s.kind or "model" in s.time: return False
        w = s.a.watcher; seen = s.known(); alive = w.timed and t - s.a.last_restart > s.UNSEEN                  # where time is the score, living on is the proof
        if s.turn < (s.SILENT if seen else s.UNSEEN) or alive or not seen and getattr(s.a.skill, "in_game", False): return False
        s.hand_over(t); return True
    def hand_over(s, t):
        """The model takes the place of our skill, which comes back only as its guest."""
        ours = s.kind; s.games.setdefault(ours, []).append(s.peak); s.peak = 0; s.others = [k for k in s.others if k not in ("model", ours)] + [ours]; s.kind = s.now = "model"; s.prove = s.trial = False
        s.turn = s.dry = s.stale = s.long = 0.0; s.until = t + 60; s.a.skill = s.make("model");
    def steady(s): return s.prove and len(s.beats) >= .5 * s.turn / 5
    def untried(s):
        """Who could come next, our own guess first. While nobody has earned anything, also the skills our reader liked but left out."""
        more = [k for _, own, k, _ in s.a.brief.ranked if own and k in s.able][:8] if hasattr(s.a.brief, "ranked") and s.others and not any(map(s.result, s.games)) else []
        return [k for k in dict.fromkeys([*s.others, *more]) if k not in s.time and k != s.kind]
    def consult(s):
        """The skill in charge is not doing well: ask who should be next, before we need to know. One question for each set of candidates."""
        d = s.a.deciders; got = d.better("skill", None)
        if got: s.tip = got
        from adviser import ABOUT
        new = [k for k in s.untried() if k in ABOUT and k not in ("model", *s.makers)]
        if len(new) < 2 or s.asked == (s.now, *new): return
        b = s.a.brief; tried = ", ".join(k for k in s.time if k in ABOUT)
        if d.ask("skill", f"{b.text}" + (f"\nThese were tried and did not work: {tried}." if tried else ""), "Several programs can each play one kind of browser game. Which one fits the game described here?", {k: ABOUT[k] for k in new[:15]}): s.asked, s.tip = (s.now, *new), None
    def newcomers(s):
        """Those who have not had a turn, the next one first."""
        new = [k for k in s.others if k not in s.time and (k != "plain" or s.a.deciders.up)]
        if s.tip and s.tip in s.untried(): new = [s.tip] + [k for k in new if k != s.tip]; s.others = [k for k in s.others if k in s.time] + new
        s.tip = None; return new
    def result(s, k): g = sorted(s.games.get(k, [0]))[-6:]; return sum(g) / len(g)
    def ended(s):
        """A game is over: note what it brought, and see whether somebody else should play the next one."""
        if s.long < 2: return
        s.games.setdefault(s.now, []).append(s.peak); s.games[s.now] = s.games[s.now][-12:]; s.top = max(s.top, s.peak); s.peak = 0; s.long = 0.0
        if not s.known() or s.duel and s.kind == "wander" and s.now in ("wander", "plain"): return
        if s.now != s.kind and s.result(s.now) < .5 * s.result(s.kind) and s.time.get(s.now, 0) > 10: s.home(); return
        if s.last is not None and s.last > s.until and s.stale > s.patience(s.STALE): s.change()
    def known(s):
        """Is there a score we trust? With a model in the game, a number that keeps rising will do, also without a word beside it."""
        w = s.a.watcher
        if w.mine is None or s.a.eye.t - w.mine.seen > 4 or w.timed and not w.sure: return False      # it must still stand there. And where time is the score, silence says nothing: often it is not shown at all
        return (w.mine.label >= 1 or bool(s.a.pilot.link) and w.sure) and bool(s.others) and not w.doubtful
    def patience(s, base):
        """How long the one in charge may go on without what we hope for."""
        return s.TURN if s.now != s.kind else base * (s.PROVEN if s.kind != "wander" and s.watched > 0 else 1)
    watched = 0
    def home(s):
        """The guest did worse: back to our own skill at once, and no more doubts for a long time."""
        s.until = s.last + s.REST; s.dry = s.stale = s.turn = 0.0; s.now = s.kind; s.a.skill = s.make(s.kind)
    def change(s, silent=False):
        """silent: the one in charge has earned nothing for long, so it cannot stay, however good it once was."""
        had = {k: v for k, v in s.time.items() if not silent or k != s.now} or s.time; new = s.newcomers(); best = max(had, key=s.result); k = new[0] if new else best if s.result(best) > 0 else min(had, key=had.get); s.dry = s.stale = 0.0
        if not new: s.stale = -1e9 if s.result(best) > 0 else 0.0                                              # everyone has had a turn: the best one stays, unless it earns nothing any more
        s.turn = 0.0
        if not new and s.result(best) > 0 and k == best != s.kind: s.others = [q for q in s.others if q != k] + [s.kind]; s.kind = k; s.watched = 0      # the winner is now the one at home
        if k != s.now: s.now = k; s.a.skill = s.make(k)
    def duelling(s):
        """Our general player lets the decision model choose, or decides by itself: which is better depends on the game. Both get an equal turn, and the
        better one stays. The one with the model starts, and stays if neither earns anything."""
        if not s.duel or s.kind != "wander" or s.now not in ("wander", "plain"): return False
        w = s.a.watcher
        if not w.sure or w.doubtful or s.a.eye.t - w.mine.seen > 4: return False                                            # a number that keeps rising will do here, also without a word beside it
        if s.now == "wander" and not s.a.deciders.up: s.turn = 0.0; return False            # the model is not there: both would be the same player
        if s.turn < s.DUEL: return True                                                     # nobody is doubted before the turn is over
        g = s.games.setdefault(s.now, [])
        if not g or s.peak > s.result(s.now): g.append(s.peak)                              # a game cut short counts only if it helps
        s.top = max(s.top, s.peak); s.peak = 0; s.turn = s.dry = s.stale = s.long = 0.0
        if s.now == "wander" and "plain" not in s.time: s.now = "plain"; s.a.skill = s.make("plain"); return True
        s.duel = False
        if s.result("plain") > s.result("wander"): s.kind = s.now = "plain"; s.others = [k for k in s.others if k != "plain"] + ["wander"]; s.until = s.last + s.REST
        else: s.home()
        return True
    adrift, gone, quits = 0.0, 0.0, 0
    def resigned(s, dt):
        """A skill that cannot find what it plays with says so: resign, or lost_long, is True. After half a minute somebody else takes over."""
        k = s.a.skill; out = any(getattr(k, q, False) in (True,) for q in ("resign", "lost_long")) and not isinstance(k, skills.Wander)
        s.adrift += dt * out; s.gone = 0.0 if out else s.gone + dt
        if s.gone > 5: s.adrift = 0.0                                                          # it has been fine for a while
        if s.adrift < 30 or s.a.watcher.doubtful is False and s.dry < 15: return False            # points come in all the same
        s.adrift = 0.0; s.quits += 1; s.games.setdefault(s.now, []).append(s.peak); s.peak = 0; new = s.newcomers(); k = new[0] if new else "wander"
        s.duel = k == "wander" and "plain" in s.makers and "plain" not in s.time
        if s.now == s.kind: s.kind = k; s.others = [q for q in s.others if q != k] + [s.now] * (s.quits < 2)
        s.now = k; s.turn = s.dry = s.stale = 0.0; s.until = (s.last or 0) + 60; s.a.skill = s.make(k); return True
    def watch(s, t):
        """Once for every reply given while a game is on."""
        board = s.a.watcher; dt = 0 if s.last is None else min(.6, t - s.last); s.last = t; got = board.points - s.seen; s.seen = board.points
        if s.now == "model" and not s.a.pilot.link.up: return                                                          # the model is not there yet: what its filler earns says nothing about it
        if isinstance(s.a.skill, skills.Wander) and s.now not in ("wander", "plain"): s.now = "wander"; s.dry = 0.0                       # the agent gave up on the skill by itself
        if s.prove and s.now == "wander" and "model" not in s.time and s.a.pilot.link.up and not s.watched: s.hand_over(t); return        # then the model is next, not our general player
        if board.mine and board.mine.starts != s.starts: s.starts = board.mine.starts; s.ended()
        s.turn += dt; s.time[s.now] = s.time.get(s.now, 0) + dt; s.long += dt; s.dry = 0.0 if got else s.dry + dt; s.peak += got; s.watched += got * (s.now == s.kind); s.stale = 0.0 if s.peak > s.top else s.stale + dt
        if s.a.deciders.url and (s.adrift > 5 or s.dry > .5 * s.patience(s.FIRST) or s.stale > .5 * s.patience(s.STALE) or s.now != s.kind): s.consult()
        if s.resigned(dt): return
        if s.duelling(): return
        if s.prove and s.proven(t, got): return
        if not s.known():
            if s.now != s.kind and s.turn > 1.4 * s.TURN: s.home()                                                      # a guest nobody can judge does not stay
            s.dry = min(s.dry, s.FIRST - 10); return                                                     # we cannot see a score, so silence means nothing
        late = s.now != s.kind and s.stale > -1 and s.turn > 1.4 * s.TURN and s.stale > 10                              # a guest has had its turn, and the game does not end by itself
        if s.trial and s.kind == s.now and s.others[0] not in s.time and not s.steady() and s.a.pilot.link.up and s.turn > 1.4 * s.TURN: s.games.setdefault(s.now, []).append(s.peak); s.top = max(s.top, s.peak); s.peak = 0; s.change(); return      # both get an equal first turn, also when the first one earns
        if t < s.until and s.now == s.kind: return
        if s.dry > s.patience(s.FIRST) or late:
            s.games.setdefault(s.now, []).append(s.peak); s.peak = 0
            if s.now != s.kind and s.result(s.now) < s.result(s.kind): s.home()
            else: s.change(not late)
