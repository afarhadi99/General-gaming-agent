"""Fast checks every candidate must pass before it is played."""
import json, re, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, numpy as np
from agent import Agent
from brief import Brief
from protocol import TOOLS, Observation, compile_action
import games
GAMES = games.load()

def frame(w, h, i, rng):
    im = np.full((h, w, 3), (30, 20, 20), np.uint8)
    for j in range(5): cv2.rectangle(im, (int(40 + 90 * j + 9 * i) % w, 60 + 70 * j), (int(70 + 90 * j + 9 * i) % w, 90 + 70 * j), (60 * j, 200, 255 - 40 * j), -1)
    cv2.rectangle(im, (w // 2 - 30, h - 40), (w // 2 + 30, h - 28), (255, 255, 255), -1)
    return cv2.imencode(".jpg", im)[1].tobytes()

class T(unittest.TestCase):
    def drive(self, agent, g, n=30, blank=False):
        w, h = g["viewport"]; rng = np.random.default_rng(0); hist, slow = [], []
        for i in range(n):
            img = frame(w, h, 0 if blank else i, rng)
            o = Observation(img, i * .2, {"description": g["description"], "controls": g["controls"], "remaining_s": 60 - i * .2, "width": w, "height": h}, [], hist[-8:], {})
            t0 = time.thread_time(); a = agent.step(o, TOOLS); slow.append(time.thread_time() - t0)      # our own work only, not a busy computer
            hist.append((i * .2, img))
            if a.tool != "skip": compile_action(a, (frozenset(), frozenset(), 0, 0), w, h)      # raises if it would be refused
        return sorted(slow)[int(n * .9)]
    def test_every_brief_plays_without_errors_or_refusals(self):
        agent = Agent()                                                                          # one instance for all games, as on Kaggle
        for gid, g in GAMES.items():
            with self.subTest(gid):
                self.assertLess(self.drive(agent, g), .15, "too slow: a reply must arrive within 150 ms"); self.drive(agent, g, 20, blank=True)
    def test_state_resets_between_games(self):
        a, b = Agent(), Agent(); gs = list(GAMES.values()); self.drive(a, gs[0]); self.drive(a, gs[1]); self.drive(b, gs[1])
        self.assertEqual(a.skill.name, b.skill.name); self.assertEqual(vars(a.brief), vars(b.brief))
    def test_no_game_is_named(self):
        code = " ".join(f.read_text().lower() for f in (ROOT / "harness").glob("*.py"))
        for gid, g in GAMES.items():
            if g["group"] != "added" and g["title"].lower() not in ("pong", "tetris", "breakout"): self.assertNotIn(g["title"].lower(), code)
            if g["group"] != "added": self.assertIsNone(re.search(rf"['\"]{gid}['\"]", code), gid)
        for w in ("pong", "tetris", "breakout"): self.assertNotIn(f'"{w}"', code)
    def test_briefs(self):
        b = Brief("", "Press 1 to start a one-player game. Q moves your left paddle up and A moves it down."); self.assertEqual((b.dirs, b.start), ({"up": "q", "down": "a"}, ["1"]))
        b = Brief("", "Press Space to start, to fire and to play again. Left and right arrows move."); self.assertEqual((b.axis, b.fire, b.start), ("x", "Space", ["Space"]))
        b = Brief("", "Up arrow accelerates, down brakes, left and right steer."); self.assertEqual(b.gas, "ArrowUp"); self.assertIn("left", b.dirs)
    def test_colour_words(self):
        from follow import colour_words
        self.assertEqual(colour_words("Follow the yellow path. Red blocks hurt you and pink hearts heal you."), {"line": ["yellow"], "good": ["pink"], "bad": ["red"]})
        self.assertEqual(colour_words("Keep to the white road; grab gold coins but dodge purple mines."), {"line": ["white"], "good": ["gold"], "bad": ["purple"]})
if __name__ == "__main__": unittest.main()
