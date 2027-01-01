"""Checks of the two short questions to the model: python tests/test_adviser.py (about 15 seconds)"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_model_player as t
from test_model_player import Agent, Observation, cv2, mp, np, picture, play
from adviser import corrected, form
from brief import Brief
F = lambda **k: {**dict(SKILL="none", SECOND="none", MOVE="none", JUMP="none", FIRE="none", START="none", AGAIN="none", LEAVE="none", GOOD="none", BAD="none"), **{a.upper(): b for a, b in k.items()}}

class T(unittest.TestCase):
    setUp, tearDown, start = t.T.setUp, t.T.tearDown, t.T.start
    def test_a_missed_control_is_added(self):
        old = Brief("Reach the flag.", "A and D walk, K makes you leap over gaps. Begin with J."); old.kind, old.dirs, old.jump, old.first, old.start = "unknown", {}, None, [], []      # as if we had understood none of it
        b, new = corrected(old, F(skill="platform", move="left=a right=d", jump="K", start="J")); self.assertTrue(new)
        self.assertEqual((b.kind, b.dirs, b.jump, b.first[0], b.start[0]), ("platform", {"left": "a", "right": "d"}, "k", ("key", "j"), "j"))
    def test_invented_keys_and_skills_are_ignored(self):
        old = Brief("Eat the dots in the maze and avoid the ghosts.", "Arrow keys steer. Press Enter to start."); b, _ = corrected(old, F(skill="maze", move="left=q right=e up=w down=s", jump="x", fire="Space", start="F5", again="r", leave="p Escape")); self.assertEqual((b.kind, b.dirs, b.jump, b.fire, b.first, b.again), ("maze", old.dirs, old.jump, old.fire, old.first, old.again)); self.assertFalse(corrected(old, F(skill="maze"))[1])
        self.assertEqual(corrected(old, F(skill="hacking"))[0].kind, "maze"); self.assertEqual(corrected(old, F(skill="mines"))[0].kind, "maze"); self.assertEqual(corrected(old, F(skill="none"))[0].kind, "unknown"); self.assertEqual(corrected(old, {})[0].kind, "maze")      # mines needs a mouse
    def test_the_old_brief_is_not_touched(self):
        old = Brief("Shoot the rocks.", "Space fires, arrow keys turn. P pauses."); was = repr(sorted((k, str(v)) for k, v in old.__dict__.items())); corrected(old, F(skill="none", fire="Space", leave="Space p", good="red", move="left=ArrowRight")); self.assertEqual(was, repr(sorted((k, str(v)) for k, v in old.__dict__.items())))
    def test_at_once_it_may_only_add(self):
        """What we found ourselves stays: the kind, the keys to move, the start. What we missed is filled in."""
        old = Brief("Eat the dots in the maze and avoid the ghosts.", "Arrow keys steer. Press Enter to start. The Q key gives a hint."); f = F(skill="crawl", second="slide", move="left=ArrowRight right=ArrowLeft", start="q", fire="q", good="red"); b, new = corrected(old, f, False)
        self.assertTrue(new); self.assertEqual((b.kind, b.dirs, b.first[0], b.start[0], b.fire, b.second), ("maze", old.dirs, ("key", "Enter"), "Enter", "q", "slide")); self.assertEqual(corrected(old, f, True)[0].kind, "crawl")
    def test_our_skill_gets_its_chance_first(self):
        """A wrong or a right answer may replace our skill only when a score is in sight and nothing was won for a while."""
        def kind(points, label, seconds):
            self.start(self.port, bad=0, coach=99, actor=(.02, .04), form="SKILL: snake\nSECOND: none", page="PAGE: game"); self.port += 1; a = Agent(); info = dict(t.VAGUE, description="Eat the dots in the maze and avoid the ghosts.", controls="Arrow keys steer."); play(a, .4, info)
            real = a.watcher; a.watcher = type("W", (), {"points": points, "sure": points > 0, "doubtful": False, "mine": type("M", (), dict(label=label, starts=0, v=0, seen=0.0))() if label is not None else None, "said": frozenset(), "page": None, "look": lambda s, *k: None, "message": lambda s, *k: None, "ways": lambda s, *k: [], "b": None, "__getattr__": lambda s, k: getattr(real, k)})(); play_on(a, seconds, info); self.server.shutdown(); self.server.server_close(); self.server = None; mp.Pilot.LINKS.clear(); return a.brief.kind
        self.port = 18471; self.assertEqual([kind(0, 1, 15), kind(0, 1, 60), kind(7, 1, 60), kind(0, None, 60)], ["maze", "snake", "maze", "maze"])
    def test_the_model_knows_every_skill(self):
        import adviser, skills
        self.assertEqual(set(adviser.ABOUT), set(skills.route()) - {"model"}, "a new skill needs a line in ABOUT in adviser.py")
    def test_the_form_may_be_untidy(self): self.assertEqual(form("Sure!\n**SKILL:** maze.\n- second: none\nMOVE : left=a"), {"SKILL": "maze", "SECOND": "none", "MOVE": "left=a"})
    def test_the_answer_changes_the_game(self):
        """Ours first, then the model's reading. Not once our skill has scored, and not when the next game has begun."""
        info = dict(t.VAGUE, description="Bring the lamp home.", controls="A and D are for the feet, K is for the ledges."); self.start(18461, bad=0, coach=9, actor=(.1, .15), form="SKILL: platform\nSECOND: fight\nMOVE: left=a right=d\nJUMP: K"); a = Agent(); play(a, .4, info); first = a.brief; self.assertNotEqual(first.kind, "platform"); play_on(a, 12, info); self.assertEqual((a.brief.kind, a.brief.jump, self.pretend.seen["brief"]), ("platform", "k", 1)); self.assertIsNot(a.brief, first)
        body = self.pretend.last["brief"]; self.assertEqual(len(body["messages"][1]["content"]), 1); self.assertIn("Bring the lamp home", body["messages"][1]["content"][0]["text"]); self.assertEqual(a.coach.others[:2], ["model", "fight"] if a.coach.others[0] == "model" else ["fight", a.coach.others[1]])
        b = Agent(); play(b, .4, info); b.adviser.scoring = lambda: True; play_on(b, 12, info); self.assertNotEqual(b.brief.kind, "platform")
    def test_a_menu_is_left(self):
        """A still page that our own keys do not get past: the model says where to click. The same page is not asked about for ever."""
        self.start(18462, bad=0, coach=9, actor=(.05, .1), form="SKILL: none", page="PAGE: end\nPRESS: click 250 750"); a = Agent(); play(a, 6); page = np.full((480, 640, 3), 90, np.uint8); cv2.putText(page, "zzz", (200, 200), 0, 3, (0, 0, 0), 5); jpg = cv2.imencode(".jpg", page)[1].tobytes(); clicks = []
        for i in range(150):
            import time; at = 6 + .2 * (i + 1); r = a.step(Observation(jpg, at, {**t.VAGUE, "remaining_s": 500}), []); time.sleep(.03); s = (r.params or {}).get("steps") or [{}]
            if "model sees a page" in a.note and r.tool == "sequence": clicks.append((s[0].get("x"), s[0].get("y")))
        self.assertTrue(1 <= len(clicks) <= 6, clicks); self.assertEqual(set(clicks), {(160, 360)}); self.assertIn("without effect: click 250 750", self.pretend.last["page"]["messages"][1]["content"][1]["text"])
    def test_a_game_that_waits_is_left_in_peace(self):
        """A board that stands still because it is our turn is no reason to restart."""
        count = {}
        for page in ("PAGE: game\nPRESS: none", "PAGE: loading\nPRESS: none"):
            self.start(18463 + len(count), bad=0, coach=99, actor=(.03, .05), form="SKILL: maze\nMOVE: left=ArrowLeft right=ArrowRight up=ArrowUp down=ArrowDown", page=page); a = Agent(); play(a, 5, dict(t.VAGUE, controls="Arrow keys walk, Space waters. R restarts.")); n = 0
            for i in range(60): import time; a.step(Observation(picture(25), 5 + .2 * (i + 1), {**t.VAGUE, "remaining_s": 500}), []); time.sleep(.03); n += "restarting" in a.note
            count[page[:9]] = n; self.server.shutdown(); self.server.server_close(); self.server = None; mp.Pilot.LINKS.clear()
        self.assertLess(count["PAGE: gam"], count["PAGE: loa"])

def play_on(a, seconds, info):
    """Goes on with a game that is already running."""
    import time
    for i in range(int(seconds * 5)): at = a.last_t + .2; a.step(Observation(picture(int(at * 5)), at, {**info, "remaining_s": 600 - at}), []); time.sleep(.04)

if __name__ == "__main__": unittest.main()
