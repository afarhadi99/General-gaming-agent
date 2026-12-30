"""Checks of the interpreter for programs written by a model: python tests/test_autopilot.py (a few seconds)"""
import random, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, numpy as np
from autopilot import GUIDE, Autopilot, Wrong
from vision import Eye

def look(eye, t, ball=(200, 100), bat=300):
    img = np.full((480, 640, 3), 20, np.uint8); cv2.circle(img, (int(ball[0]), int(ball[1])), 10, (30, 30, 230), -1); cv2.rectangle(img, (int(bat) - 40, 440), (int(bat) + 40, 455), (230, 60, 30), -1); eye.see(cv2.imencode(".jpg", img, [1, 92])[1].tobytes(), t); return eye
def ready(): return look(look(Eye(), .2, (190, 90)), .4)
def run(text, eye=None): return Autopilot(text, eye or ready(), (0, 0, 640, 480)).call(.4)

HOSTILE = ["import os\nreturn os.name", "from os import *", "return __import__('os').system('ls')", "return open('/etc/passwd').read()", "return ().__class__.__bases__", "return me.__globals__", "return find.__code__", "x = [0]\nreturn x.append(1)", "eval('1')", "exec('1')",
           "while True: pass", "def f(): return 1", "class A: pass", "f = lambda: 1", "return (lambda: 1)()", "global x", "del t", "with open('a') as f: pass", "try:\n    x = 1\nexcept Exception: pass", "raise Exception", "assert False", "yield 1", "return find('red')[0].__dict__", "find = 1", "return getattr(t, 'real')", "print(1)", "return f'{t:>99999999}'", "return f'{t!r}'", "return 2 ** 99999999", "return 'a' * 999999999", "return [1] * 999999999", "return 1 << 99999", "return x", "return find('red')[99].x", "return 1 / 0", "return 5", "x.y = 1", "return find('no such colour')", "return find((1, 2))", "return {1: 2}", "return {'a'}", "return find(colour='red')", "return *t"]
SLOW = ["for a in range(999999999):\n    for b in range(999999999):\n        x = a * b", "x = [1]\nfor i in range(100): x = [x, x]\ny = [1]\nfor i in range(100): y = [y, y]\nreturn '' if x == y else ''", "x = 9\nfor i in range(100): x = x * x\nreturn ''", "x = 'aaaaaaaaaa'\nfor i in range(100): x = f'{x}{x}'\nreturn x", "return round(5, -999999999)", "return [a for a in range(99999) for b in range(99999)]", "return " + "-" * 2900 + "1", "return " + "(" * 1400 + "1" + ")" * 1400, "return [" * 900, "for a in range(120): x = find((a, a, a))", "x = 1\n" * 600]

class T(unittest.TestCase):
    def test_hostile_programs_are_refused(self):
        for text in HOSTILE:
            with self.subTest(text): self.assertRaises(Wrong, run, text)
    def test_no_program_can_hang(self):
        for text in SLOW:
            with self.subTest(text[:60]):
                s = time.perf_counter()
                try: run(text)
                except Wrong: pass
                self.assertLess(time.perf_counter() - s, .1)
    def test_it_cannot_touch_anything_outside(self):
        """Whatever a program does, only its own variables change."""
        a = Autopilot("n = 1 if first else n + 1\nxs = [o.x for o in find('red') if o.size > 1]\nreturn f'click {len(xs)} {n}'", ready(), (0, 0, 640, 480)); self.assertEqual([a.call(.4), a.call(.6)], ["click 1 1", "click 1 2"]); self.assertTrue(set(a.env) <= {"n", "xs", "o", "t", "first"})
    def test_it_sees(self):
        e = ready(); self.assertEqual(run("b = find('red')[0]\nreturn f'move {b.x} {b.y}'", e), "move 312 208"); self.assertEqual(run("return 'done' if me() is None else ''", e), "done"); self.assertEqual(run("a = find('red')\nb = find((30, 60, 230))\nif nearest(a, b[0]) == a[0] and dist(a[0], b[0]) > 100: return 'tap Space'", e), "tap Space")
    def test_the_example_in_the_guide_plays(self):
        """A ball falls, a bat must be under it. The coach's own example has to win this, a bat that stands still does not."""
        text = GUIDE.split("```")[-2].replace("moving()", "find('red')")
        def game(text, seconds=60):
            r = random.Random(3); e = Eye(); bat, held, x, y, vx, got, all_ = 320.0, None, 320.0, 0.0, 60.0, 0, 0; a = Autopilot(text, look(e, 0, (x, y), bat), (0, 0, 640, 480)); nxt = None
            for i in range(seconds * 5):
                held, nxt = nxt if nxt != "" else held, a.call(.2 * (i + 1))
                for _ in range(4):
                    bat = min(600, max(40, bat + (12 if "Right" in (held or "") else -12 if "Left" in (held or "") else 0))); x += vx * .05; y += 9; vx = -vx if not 10 < x < 630 else vx
                    if y > 440: all_ += 1; got += abs(x - bat) < 55; x, y, vx = r.uniform(40, 600), 0.0, r.uniform(-90, 90)
                look(e, .2 * (i + 2), (x, y), bat)
            return got / all_
        self.assertGreater(game(text), .8); self.assertLess(game("return 'wait 100'"), .4)

if __name__ == "__main__": unittest.main()
