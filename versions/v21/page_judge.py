"""Asks the decision model what kind of page the picture shows: the game, a menu, the end, or something that waits for us. Always in the background.
  playing             no reason to start again, and no more keys to get past a menu that is gone
  menu, over, waiting (twice running) the ways past a page are tried, as if we had read "game over" ourselves
Without a model, or when it is not sure enough (deciders.LIMITS), nothing changes."""
PAGES = {"playing": "the game is running and can be played", "menu": "a title page or menu, the game has not begun", "over": "the game has ended: game over, a result, or an offer to try again",
         "waiting": "text or a question that waits for us to click or press a key before the game goes on"}

class Judge:
    CALM, SOON = 2.0, .5                                            # seconds between questions while all is well, and while something looks odd
    BELIEF = 20.0                                                   # a picture that stands still for longer is not believed to be the game: it may be paused
    def __init__(s, a, deciders): s.a, s.d = a, deciders; s.alive = s.asked = s.moved = s.tried = -9.0; s.said, s.twice, s.gap, s.on = "", False, 4.0, True
    def look(s, t):
        """Called for every picture. Collects an answer and asks again when it is time."""
        a = s.a
        if not s.on or not s.d.url: return
        if a.eye.news > .0004: s.moved = t
        k = s.d.better("page", "")
        if k:
            s.twice = k == s.said; s.said = k
            if k == "playing": s.alive = t + 4 if t - s.moved < s.BELIEF else s.alive; s.gap = 4.0 if s.twice and t - s.tried > 10 else s.gap
        odd = a.mode == "start" or s.said not in ("", "playing") or t - s.moved > 1 or a.eye.change > .4 or getattr(a.skill, "lost_long", False)
        if t - s.asked > (s.SOON if odd else s.CALM):
            from chooser import small
            jpeg = a.jpeg
            if s.d.ask("page", f"The game: {a.brief.text}", "What does this picture of a browser game show right now?", PAGES, lambda: small(jpeg)): s.asked = t
    def playing(s, t): return s.said == "playing" and t < s.alive
    def page(s, t):
        """The kind of page to get past now, or None. What did not help is tried less and less often."""
        a = s.a
        if s.said in ("", "playing") or not s.twice or getattr(a.skill, "in_game", False) or t - s.tried < s.gap or t - a.play_since < 1 or t - a.watcher.changed < 1.5: return None
        if not a.adrift(t) and (s.said != "over" or t - a.watcher.changed < 2.5): return None              # a skill at work is stopped only by the end of the game, as in Agent.heed
        s.gap = min(60.0, 2 * s.gap); s.tried = t; s.twice = False; return s.said
