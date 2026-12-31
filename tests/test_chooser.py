"""Checks of the player that lets the decision model choose (chooser.py), and of its judge of pages (page_judge.py): python tests/test_chooser.py (about 40 seconds)"""
import json, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, numpy as np
import skills
from agent import Agent
from chooser import MOST, OLD, Chooser, small
from protocol import Observation
GAMES = json.loads((ROOT / "tests/made_up/games.json").read_text()); W, H = 800, 600

def picture(i, still=False):
    """A blue block that is ours, falling red discs, yellow ones that stay."""
    img = np.full((H, W, 3), 30, np.uint8); i = 0 if still else i
    for k in range(3): cv2.circle(img, (150 + 230 * k, (60 + 130 * k + 9 * i) % H), 16, (40, 40, 230), -1); cv2.circle(img, (90 + 300 * k, 330), 12, (0, 220, 255), -1)
    cv2.rectangle(img, (380, 520), (430, 550), (230, 120, 30), -1); return cv2.imencode(".jpg", img)[1].tobytes()

class Fake:
    """In the place of Deciders. pick(options) -> (name, probability) answers what to do, page what kind of page it is."""
    url, up = "somewhere", True
    def __init__(s, pick=None, page="", age=.2): s.pick, s.page, s.age, s.open, s.asked = pick, page, age, None, []
    def new_game(s): s.open = None
    def ask(s, name, state, instructions, options, jpeg=None):
        assert (name == "skill" or len(jpeg()) > 500) and 2 <= len(options) <= MOST
        if name == "act": s.open = options; s.asked.append((state, options))
        return True
    def answer(s, name):
        if name != "act" or not s.pick or not s.open: return None
        got = s.pick(s.open); s.open = None; return got and (*got, s.age)
    def better(s, name, ours): return s.page or ours

def play(game, general, fake=None, n=60, still=False):
    a = Agent(); a.params["general"] = general; d, c = GAMES[game] if isinstance(game, str) else game; out = []
    if fake: a.deciders = fake
    for i in range(n):
        r = a.step(Observation(picture(i, still), .2 * i, {"description": d, "controls": c, "remaining_s": 600, "width": W, "height": H}, [], [], {}), []); out.append((r.tool, json.dumps(r.params, sort_keys=True), a.note, a.mode))
    return a, out
def played(out, want):
    """The keys of the replies that carry this choice out."""
    return {tuple(sorted(json.loads(q[1])["steps"][0]["keys"])) for q in out if f"direct: {want} (" in q[2]}

class T(unittest.TestCase):
    def test_without_the_model_it_is_our_own_player(self):
        for g in ("coins", "moles", "notes"):
            for how in ("direct", "guided"): self.assertEqual([q[:2] for q in play(g, how)[1]], [q[:2] for q in play(g, "wander")[1]], (g, how))
    def test_silent_or_late_answers_change_nothing(self):
        """The pictures are looked at once more by the asking, but never twice by the tracking: things keep their speed."""
        a, _ = play("coins", "direct", Fake(lambda o: ("go left", 1.0), age=OLD + .1)); self.assertEqual(a.skill.count["chosen"], 0); self.assertTrue(any(abs(o.vy) > 20 for o in a.eye.tracks))
        a, _ = play("moles", "direct", Fake()); self.assertEqual(a.skill.count["chosen"], 0)
    def test_the_choice_is_played(self):
        for want, keys in (("go left", ["a"]), ("go up", ["w"]), ("wait", [])):
            _, out = play("coins", "direct", Fake(lambda o: (want, .9)), 40); self.assertEqual(played(out, want), {tuple(keys)}, want)
        _, out = play("wings", "direct", Fake(lambda o: ("go right and press Space", .9)), 40); self.assertEqual(played(out, "go right and press Space"), {("ArrowRight", "Space")})
        _, out = play("moles", "direct", Fake(lambda o: (next((k for k in o if "yellow" in k and "column 1" in k), "wait"), .9)), 50); hit = [s for q in out for s in json.loads(q[1]).get("steps", []) if s["buttons"] and "direct: click" in q[2]]
        self.assertTrue(hit and all(abs(s["x"] - 90) < 12 and abs(s["y"] - 330) < 12 for s in hit), hit[:2])
    def test_every_game_gives_a_good_list(self):
        for g, q in GAMES.items():
            for how in ("direct", "guided"):
                f = Fake(lambda o: (list(o)[len(f.asked) % len(o)], .5)); a, _ = play(g, how, f, 40)
                if a.skill.can: self.assertTrue(f.asked, g); self.assertTrue(all("wait" in o for _, o in f.asked)); self.assertLess(max(len(s) for s, _ in f.asked), 1500)
                else: self.assertTrue(a.brief.types or a.brief.point & {"drag", "draw", "swipe"}, g)      # dragging, drawing and typing stay with our own player
    def test_guided_goes_and_avoids(self):
        """The mover walks towards what was chosen, once it knows which one we are."""
        def side(want):
            f = Fake(lambda o: (want, .9) if want in o else None); a, _ = play("coins", "guided", f, 30); s = a.skill; s.me.pos = (400.0, 330.0); s.avatar.update = lambda push: None; s.avatar.ever = False; s.me.update = lambda push: None; a.play_since = a.last_t; s.now = (want, ("to", want.split()[3]) if want.startswith("go") else ("from", want.split()[4]), .9); s.since = s.eye.t; s.play(s.now[1]); return s
        s = side("go to the yellow things"); self.assertEqual((s.plan, s.liked), ("fetch", "yellow")); s = side("stay away from the red things"); self.assertEqual(s.plan, "flee"); self.assertGreater(s.shy["red"], s.eye.t)
    def test_what_does_not_help_gets_a_rest(self):
        f = Fake(lambda o: ("go left", .9) if "go left" in o else ("wait", .9)); play("coins", "direct", f, 120); self.assertTrue(any("go left" not in o for _, o in f.asked))
    def test_pages(self):
        """'over' twice starts again, 'playing' keeps us from starting again although nothing moves, and no answer is as before."""
        game = ("Fly on and on. Score is metres.", "Press Enter to start. Left and right arrows move. Press R after a crash.")
        tries = lambda page, still: sum("start: try" in q[2] or "restart" in q[2] or "sees a page" in q[2] for q in play(game, "wander", Fake(page=page), 60, still)[1][12:])
        self.assertGreater(tries("over", False), tries("", False)); self.assertGreater(tries("", True), tries("playing", True))
    def next_one(self, tip, points=lambda t: 0, seconds=400, model=True):
        """Who plays, one after the other, in a game that brings our first skill nothing. tip(options) is the model's advice."""
        class Advice(Fake):
            url = "somewhere" if model else None; skill = None; put = []
            def ask(s, name, state, instructions, options, jpeg=None):
                if name == "skill": s.put.append((state, list(options))); s.skill = tip(list(options))
                return True
            def better(s, name, ours): got, s.skill = (s.skill, None) if name == "skill" else (None, s.skill); return got or ours
        a = Agent(); a.deciders = d = Advice(); d.put = []; a.new_game({"description": "Fly your ship and aim at the enemy ships. Score is points.", "controls": "WASD moves, the mouse aims, hold the left button to fire."}); w = a.watcher
        w.mine = type("Mine", (), dict(seen=1e9, label=3, starts=0, v=1, ups=5, downs=0))(); old, type(w).doubtful = type(w).doubtful, False; who = []
        try:
            for i in range(seconds * 5):
                w.points += points(i * .2); a.coach.watch(i * .2)
                if not who or who[-1] != a.coach.now: who.append(a.coach.now)
        finally: type(w).doubtful = old
        return who, d.put, a
    def test_the_model_says_who_comes_next(self):
        """Never who starts, only among those not tried yet, and without advice the order is ours."""
        ours, asked, a = self.next_one(lambda o: None); self.assertTrue(asked); alone, none, _ = self.next_one(lambda o: None, model=False); n = ours.index("plain") if "plain" in ours else len(ours); self.assertGreater(n, 2); self.assertEqual(ours[:n], alone[:n]); self.assertNotIn("plain", alone); self.assertFalse(none)
        want = next(k for k in asked[0][1] if k != ours[1]); who, asked, a = self.next_one(lambda o: want if want in o else None)
        self.assertEqual(who[:2], [ours[0], want]); self.assertNotIn(ours[0], asked[0][1]); self.assertTrue(all(want not in o for _, o in asked[1:] if a.coach.time.get(want))); self.assertIn("did not work: " + ours[0], asked[0][0])
        self.assertEqual(self.next_one(lambda o: "nonsense")[0], ours)
        self.assertEqual(self.next_one(lambda o: want, lambda t: 10 * (int(t * 5) % 100 == 0))[:2], ([ours[0]], []))              # it scores: nobody is asked, nobody is replaced
    def test_the_general_player_can_be_the_choosing_one(self):
        a = Agent(); a.deciders = Fake(); a.params["chooser"] = ""; info = {"description": "Help the gardener finish the day.", "controls": "Arrow keys walk, Space waters."}; a.new_game(info); self.assertIs(type(a.skill), skills.Wander)
        a.params["chooser"] = "guided"; a.new_game(info); self.assertIs(type(a.skill), Chooser); a.new_game({"description": GAMES["wings"][0], "controls": GAMES["wings"][1]}); self.assertIsNot(type(a.skill), Chooser)
    def duel(self, rate, up=True, seconds=160, over=None, brief=None, label=3, ups=5):
        """A game no skill knows. rate(who) points a second. Returns who played, with the times."""
        a = Agent(); d = a.deciders = Fake(); d.up = up; a.new_game(brief or {"description": "Help the gardener finish the day. Score is flowers.", "controls": "Arrow keys walk, Space waters."}); w = a.watcher
        w.mine = type("Mine", (), dict(seen=1e9, label=label, starts=0, v=1, ups=ups, downs=0))(); old, type(w).doubtful = type(w).doubtful, False; who = []; have = 0.0
        try:
            for i in range(seconds * 5):
                have += rate(a.coach.now) / 5; w.points = int(have); a.coach.watch(i * .2)
                if over and i % (5 * over) == 0: a.coach.ended()
                if not who or who[-1][0] != a.coach.now: who.append((a.coach.now, round(i * .2), type(a.skill)))
        finally: type(w).doubtful = old
        return [q[0] for q in who], who
    def test_both_general_players_get_a_turn(self):
        for over in (None, 9):
            order, who = self.duel(lambda k: 2 if k == "plain" else 1, over=over); self.assertEqual(order, ["wander", "plain"], over); self.assertEqual([q[2] for q in who], [Chooser, skills.Wander]); self.assertTrue(45 < who[1][1] < 60)
            order, who = self.duel(lambda k: 1 if k == "plain" else 2, over=over); self.assertEqual(order, ["wander", "plain", "wander"], over); self.assertTrue(95 < who[2][1] < 110)
        self.assertEqual(self.duel(lambda k: 0)[0][:3], ["wander", "plain", "wander"])                                   # nobody earns anything: the model's player stays
        self.assertEqual(self.duel(lambda k: 2 if k == "plain" else 1, label=0)[0], ["wander", "plain"]); self.assertEqual(self.duel(lambda k: 1, label=0, ups=2)[0], ["wander"])      # a bare number that rises will do, one we are not sure of will not
        self.assertNotIn("plain", self.duel(lambda k: 1, up=False)[0])                                                    # no model, no second player
        self.assertEqual(self.duel(lambda k: 1, brief={"description": GAMES["wings"][0], "controls": GAMES["wings"][1]})[0], ["gunner"])      # a skill that fits stays in charge
    def test_a_game_that_ends_just_after_a_change(self):
        """The newcomer has not played for a moment yet when the game is over: no reason to stumble."""
        _, _, a = self.next_one(lambda o: None, seconds=30, model=False); c = a.coach; a.watcher.mine.seen = 1e9; c.known = lambda: True; c.games[c.kind] = [9]; c.now = next(k for k in c.others if k not in c.time); c.long, c.peak = 5.0, 0; c.ended(); self.assertEqual(c.games[c.now], [0])
    def test_a_game_without_points_gets_more_to_choose_from(self):
        f = Fake(lambda o: ("wait", .9)); play("road", "guided", f, 150); self.assertNotIn("go up", f.asked[3][1]); self.assertIn("go up", f.asked[-1][1]); self.assertLessEqual(max(len(o) for _, o in f.asked), MOST)
    def test_flat_patches(self):
        """A door on the floor and a faint plot: no separate things, but places to go."""
        from chooser import patches
        img = np.full((600, 800, 3), (42, 74, 90), np.uint8); cv2.rectangle(img, (0, 560), (800, 600), (100, 160, 170), -1); cv2.rectangle(img, (700, 500), (740, 559), (68, 68, 119), -1); cv2.rectangle(img, (200, 200), (330, 330), (20, 42, 58), -1)
        got = [(round(x), round(y)) for x, y, *_ in patches(img, 1)]; self.assertTrue(all(any(abs(x - a) < 6 and abs(y - b) < 6 for a, b in got) for x, y in ((720, 530), (265, 265))), got)
    def test_the_picture_is_small(self): self.assertEqual(cv2.imdecode(np.frombuffer(small(picture(0)), np.uint8), 1).shape, (336, 448, 3))

if __name__ == "__main__": unittest.main()
