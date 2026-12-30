"""Checks of the model player with a pretend server: python tests/test_model_player.py (about 70 seconds, or name one test: T.test_commands)"""
import importlib, os, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, numpy as np
import model_player as mp
from agent import Agent
from program import Program
from protocol import Observation
from stand_in_model import Pretend, serve
PORT = 18431
VAGUE = dict(description="Help the gardener finish the day. Score is flowers watered.", controls="Arrow keys walk, Space waters.", width=640, height=480, remaining_s=600)

def picture(i, w=640, h=480):
    img = np.full((h, w, 3), 30, np.uint8); cv2.rectangle(img, (40 + i * 7 % 500, 200), (70 + i * 7 % 500, 230), (0, 220, 255), -1); cv2.circle(img, (300, 60 + i * 5 % 380), 9, (40, 40, 255), -1); return cv2.imencode(".jpg", img)[1].tobytes()

def play(a, seconds, info=VAGUE, start=0, pace=.05):
    """Game time runs four times as fast as the clock here, so the pretend server is four times as fast too. Returns replies and their times in ms."""
    out, ms = [], []
    for i in range(int(seconds * 5)):
        t = .2 * (i + 1); o = Observation(picture(start + i), t, {**info, "remaining_s": 600 - t}); s = time.perf_counter(); r = a.step(o, []); ms.append((time.perf_counter() - s) * 1000); out.append((r.tool, r.params, a.note)); time.sleep(max(0, pace - ms[-1] / 1000))
    return out, ms

class T(unittest.TestCase):
    def setUp(self): os.environ.pop("MODEL_URL", None); mp.Pilot.LINKS.clear(); self.server = None
    def tearDown(self):
        os.environ.pop("MODEL_URL", None)
        if self.server: self.server.shutdown(); self.server.server_close()
    def start(self, port, **k): self.pretend = Pretend(**k); self.server = serve(port, self.pretend); os.environ["MODEL_URL"] = f"http://127.0.0.1:{port}"

    def test_commands(self):
        c = lambda s: mp.compile(mp.understand(s), p := Program(1600, 1000), lambda x, y: (x * 1.6, y), ["m"]) and p.steps
        self.assertEqual(c("click 500 500")[1]["x"], 800); self.assertEqual(c("tap 1")[0]["keys"], ["1"]); self.assertEqual(c("ACT: hold w+mouse 610 340")[0]["buttons"], ["left"]); self.assertEqual(c("hold ArrowUp+Space 200")[0]["keys"], ["ArrowUp", "Space"])
        for junk in ("I would click there", "click five", "hold m", "", "click 5"): self.assertFalse(c(junk), junk)
    def test_without_a_model_nothing_changes(self):
        """No address, or an address where nobody answers: the same replies as ever."""
        a, _ = play(Agent(), 20, pace=0); os.environ["MODEL_URL"] = "http://127.0.0.1:9"; b, ms = play(Agent(), 20, pace=0); self.assertEqual(a, b)
    def test_plays_and_never_waits(self):
        self.start(PORT, bad=.2, coach=2.5, actor=(.06, .13)); a = Agent(); out, ms = play(a, 100); by = [n for _, _, n in out]
        self.assertGreater(sum("model" in n or "coach" in n or "playing on" in n for n in by), 100); self.assertGreater(self.pretend.seen["act"], 30); self.assertGreater(self.pretend.seen["coach"], 3); self.assertEqual(self.pretend.errors, [])
        self.assertLess(sorted(ms)[int(len(ms) * .98)], 110); keep = 0
        for tool, params, _ in out:
            for s in (params or {}).get("steps", ()): self.assertTrue(0 <= s.get("x", 0) < 640 and 0 <= s.get("y", 0) < 480 and s["duration_ms"] % 50 == 0)
    def test_a_server_that_comes_late_and_dies(self):
        self.start(PORT + 1, bad=0, ready=2.0, coach=1, actor=(.05, .1), turns=0); a = Agent(); out, _ = play(a, 12); self.assertFalse(any("model" in n for _, _, n in out[:20])); out, _ = play(a, 60); self.assertTrue(any("model" in n for _, _, n in out))
        self.server.shutdown(); self.server.server_close(); self.server = None; out, ms = play(a, 40); self.assertFalse(any("model" in n for _, _, n in out[-40:])); self.assertLess(sorted(ms)[int(len(ms) * .98)], 110)
    def test_sure_skills_keep_their_game(self):
        self.start(PORT + 2, bad=0, coach=1, actor=(.05, .1)); out, _ = play(Agent(), 25, dict(VAGUE, description="Eat the dots in the maze and avoid the ghosts.", controls="Arrow keys steer.")); self.assertFalse(any("model" in n or "coach" in n for _, _, n in out)); self.assertEqual(self.pretend.seen["act"], 0)
    def test_who_plays(self):
        """With a score to go by, the one who earns more ends up with the game. A sure skill is only doubted when it earns nothing."""
        def game(kind, skill, model, seconds=600):
            a = Agent(); a.step(Observation(picture(0), .2, VAGUE), []); a.brief.kind = kind; board = type("B", (), {"points": 0, "mine": type("M", (), {"label": 1})})(); a.board = board; p = mp.Pilot(a); late = 0
            for i in range(seconds * 5):
                t = .2 * (i + 1); who = "model" if p.leads(t) else "skill"; late += (who == "model") * (t > seconds / 2)
                if i % 10 == 0: board.points += skill if who == "skill" else model
            return late / (seconds * 2.5)
        self.assertGreater(game("unknown", 1, 5), .9); self.assertLess(game("unknown", 5, 1), .1); self.assertEqual(game("maze", 1, 9), 0); self.assertGreater(game("maze", 0, 1), .9); self.assertTrue(.2 < game("unknown", 0, 0) < .8)
    def test_nothing_is_carried_into_the_next_game(self):
        self.start(PORT + 3, bad=0, coach=1, actor=(.05, .1), turns=1); a = Agent(); play(a, 30); self.assertTrue(a.pilot.notes); first = a.pilot; play(a, 1); self.assertIsNot(a.pilot, first); self.assertEqual((a.pilot.notes, a.pilot.mode, a.pilot.log), ({}, "live", [])); self.assertIs(a.pilot.link, first.link)

if __name__ == "__main__": unittest.main()
