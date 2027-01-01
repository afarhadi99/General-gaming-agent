"""Is play really over? Our player guesses that from small signs. In recorded runs 34 of 35 restarts because "nothing obeys" and 27 of 40 because
"a panel has appeared" cut into a running game. So while the general player or the vision model is in charge, a guess needs proof.

    strange   the picture was cut (another page within a second), does not look like play since, and nothing has obeyed or paid since
    strikes   how often a cause of restarts was wrong: it changed nothing, or threw away a score that was rising. It is then asked less often
Each rule has a switch in params.json: lost_proof, panel_proof, says_proof, still_proof, restart_trust, and qwen_pages for the vision model."""
import skills, watcher

PAGE = tuple(k for k in dict.fromkeys(watcher.OVER + watcher.GO + ("MENU", "MAINMENU")) if len(k) > 3)      # two letters are too easily misread
class Proof:
    CUT, SAME = .25, .15                        # shares of the picture: so much differs after a cut, so little between two pictures of one scene
    PATIENCE = 20.0                             # seconds without obedience, points or a cut, before we may start again anyway
    STANDS = 12.0                                # a panel that stands this long, with nothing alive, needs no other proof
    WIDE = 5.0                                  # the same for a whole new scene that came with a cut
    def __init__(s, a): s.a = a; s.past, s.plays, s.cut, s.strange, s.strikes, s.open, s.kept, s.usual, s.early = [], [], -99.0, False, {}, None, -9.0, [], False
    def on(s, k): return bool(s.a.params.get(k)) and (s.leads() or isinstance(s.a.skill, skills.Wander))      # skills that know their game have their own signs
    def leads(s):
        """The vision model is in charge and answers: it sees a page itself."""
        a = s.a; return a.coach.now == "model" and a.pilot.link is not None and a.pilot.link.up and a.pilot.waiting < 5
    def silent(s): return bool(s.a.params.get("qwen_pages")) and s.leads()                                   # our guesses keep quiet then
    def alive(s):
        """When something last obeyed us or paid."""
        return max(getattr(s.a.skill, "held", None) or -9.0, s.a.watcher.changed)
    def look(s, t):
        """Once for every reply."""
        a = s.a; now = a.thumb(); s.past = [q for q in s.past if q[0] > t - 1.3] + [(t, now)]; s.judge(t, now)
        if a.mode != "play": s.strange = False; s.cut = t; return                                          # what comes after a page is taken for play until it is cut
        if t - s.cut > 1.3:                                                                               # a world that scrolls past us changes a lot all the time: a cut must be more than that
            new = a.alike(now, s.past[0][1]); far = sorted(q for when, q in s.usual if when < t - 1.5)
            if new > max(s.CUT, 1.5 * far[int(.8 * len(far))] if len(far) > 5 else 0):
                s.cut, s.strange, s.early = t, True, t - a.play_since < 5      # early: perhaps the game is only coming up, after a title
                if getattr(a.skill, "pointing", False) and s.alive() < a.play_since: s.plays = []; a.panels.album = []      # nothing ever paid in the scene we leave: it may have been a title, and is no proof of play
            if not s.strange and (not s.usual or t - s.usual[-1][0] > .5): s.usual = s.usual[-39:] + [(t, new)]
        if s.strange and (s.alive() > s.cut + .4 or any(a.alike(now, q) < s.SAME for q in s.plays)): s.strange = False
        if not s.strange and t - s.cut > 1.3 and t - s.kept > 2: s.kept = t; s.plays = s.plays[-11:] + [s.past[0][1]]
    def began(s, cause, t, good=True):
        """We start again because of this. What comes of it is judged a few seconds later. good: there was proof, not only patience."""
        w = s.a.watcher; s.open = (cause, t, s.a.thumb(), good, w.mine.starts if w.mine else 0, t - w.changed < 10)
    def judge(s, t, now):
        if s.open is None or t - s.open[1] < 3: return
        cause, _, was, good, starts, rising = s.open; s.open = None; w = s.a.watcher; thrown = rising and not good and w.mine is not None and w.mine.starts > starts
        s.strikes[cause] = s.strikes.get(cause, 0) + 2 if thrown else 0 if good and s.a.alike(was, now) > s.CUT else s.strikes.get(cause, 0) + (not good and cause in ("lost", "panel"))
    def tired(s, cause, t):
        """This cause has been wrong before: wait, twice as long each time."""
        n = s.strikes.get(cause, 0); return bool(s.a.params.get("restart_trust")) and n > 0 and t - s.a.last_restart < min(240, 6 * 2 ** n)

    # -- the guesses, each asked before the agent starts again because of it
    def lost(s, t):
        """Nothing obeys us. Is this a page, or a game in which we do not find ourselves?"""
        if s.silent(): return False
        if not s.on("lost_proof"): return True
        return t - s.a.watcher.changed > 8 and not s.tired("lost", t) and (s.strange and not s.early or t - max(s.alive(), s.a.play_since) > s.PATIENCE * 2 ** min(3, s.strikes.get("lost", 0)))
    def panel(s, t):
        """Something solid stands there that was not there before. Is it a page, or a piece of the game?"""
        if s.silent(): return False
        if not s.on("panel_proof"): return True
        q = s.a.panels.now; small = q["box"][2] < s.a.panels.WIDE; page = s.strange and small or s.inside(q)      # what fills the width is a scene and no panel
        if s.alive() > q["t"] + .2 or s.tired("panel", t) and not s.strange: return False      # we went on playing behind it, or this place looked the same before
        return bool(page and (q["known"] > .5 or s.inside(q))) or s.strange and not small and t - q["t"] > s.WIDE or q["known"] > .6 and q["pics"] > 4 and small and t - q["t"] > s.STANDS
    def inside(s, q):
        """Words of a page on this panel."""
        w = s.a.watcher; k = s.a.eye.W / s.a.panels.WIDE; x, y, a, b = (v * k for v in q["box"])
        return [c for c in PAGE for h, _ in (w.page.find(c) if w.page else ()) if x <= h[0].x <= x + a and y <= h[0].y <= y + b and sum(len(o.p) for o in w.page.line(h[0])) < (32 if c in watcher.OVER else len(c) + 7)]      # on a button it stands alone, in a sentence it means nothing
    def words(s, told, t):
        """What we read was pieced together from the last pictures, and some words stand beside a running game. So: do no points come, and is it still there?
        Because we look again, a reading may be two seconds old: one that had to fall on the picture we answer could be missed for twenty seconds."""
        w = s.a.watcher
        if not told or not s.on("says_proof"): return told
        if t - w.changed < 1.5: return None
        w.page = watcher.Page(w.scan(), t); return w.message()
