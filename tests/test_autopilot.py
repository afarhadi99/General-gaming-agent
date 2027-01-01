"""Checks of the interpreter for programs written by a model: python tests/test_autopilot.py (a few seconds)"""
import random, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, numpy as np
from autopilot import GUIDE, Autopilot, Missing, Wrong
from vision import Eye

def look(eye, t, ball=(200, 100), bat=300):
    img = np.full((480, 640, 3), 20, np.uint8); cv2.circle(img, (int(ball[0]), int(ball[1])), 10, (30, 30, 230), -1); cv2.rectangle(img, (int(bat) - 40, 440), (int(bat) + 40, 455), (230, 60, 30), -1); eye.see(cv2.imencode(".jpg", img, [1, 92])[1].tobytes(), t); return eye
def ready(): return look(look(Eye(), .2, (190, 90)), .4)
EYE = ready()
def run(text, eye=None): return Autopilot(text, eye or ready(), (0, 0, 640, 480)).call(.4)

HOSTILE = ["import os\nreturn os.name", "from os import *", "return __import__('os').system('ls')", "return open('/etc/passwd').read()", "return ().__class__.__bases__", "return me.__globals__", "return find.__code__", "x = [0]\nreturn x.append(1)", "eval('1')", "exec('1')",
           "while True: pass", "def f(): return 1", "class A: pass", "f = lambda: 1", "return (lambda: 1)()", "global x", "del t", "with open('a') as f: pass", "try:\n    x = 1\nexcept Exception: pass", "raise Exception", "assert False", "yield 1", "return find('red')[0].__dict__", "find = 1", "return getattr(t, 'real')", "print(1)", "return f'{t:>99999999}'", "return f'{t!r}'", "return 2 ** 99999999", "return 'a' * 999999999", "return [1] * 999999999", "return 1 << 99999", "return x", "return find('red')[99].x", "return 1 / 0", "return 5", "x.y = 1", "return find('no such colour')", "return find((1, 2))", "return {1: 2}", "return {'a'}", "return find(colour='red')", "return *t"]
SLOW = ["x = []\nfor i in range(190): x.append(x)\nfor i in range(190): x.append(x)\nreturn ''", "for a in range(999999999):\n    for b in range(999999999):\n        x = a * b", "x = [1]\nfor i in range(100): x = [x, x]\ny = [1]\nfor i in range(100): y = [y, y]\nreturn '' if x == y else ''", "x = 9\nfor i in range(100): x = x * x\nreturn ''", "x = 'aaaaaaaaaa'\nfor i in range(100): x = f'{x}{x}'\nreturn x", "return round(5, -999999999)", "return [a for a in range(99999) for b in range(99999)]", "return " + "-" * 2900 + "1", "return " + "(" * 1400 + "1" + ")" * 1400, "return [" * 900, "for a in range(120): x = find((a, a, a))", "x = 1\n" * 600]

class T(unittest.TestCase):
    def test_hostile_programs_are_refused(self):
        for text in HOSTILE:
            with self.subTest(text): self.assertRaises(Wrong, run, text)
    def test_no_program_can_hang(self):
        """Measured in working time, so that a busy computer does not matter."""
        for text in SLOW:
            with self.subTest(text[:60]):
                s = time.process_time()
                try: run(text)
                except Wrong: pass
                self.assertLess(time.process_time() - s, .1)
    def test_lines_that_are_only_a_value(self):
        """A model fills lists with append, ends with a bare text and writes remarks in quotes. None of that is a reason to drop its program."""
        self.assertEqual(run("big = []\nfor o in find('red'):\n    if o.w > 5:\n        big.append(o)\nif len(big) == 1: return 'tap a'\nreturn 'tap b'"), "tap a"); self.assertEqual(run("'move about'\n'tap Space'"), "tap Space"); self.assertEqual(run("'a remark'\nreturn 'tap x'"), "tap x")
        for bad in ("x = 3\nx.append(1)", "x = []\nfor a in range(20):\n    for b in range(20): x.append(a)\nreturn 'a'", "__import__('os').system('ls')", "find.__globals__", "x = []\nx.append(().__class__)", "x = []\nx.pop.__self__"): self.assertRaises(Wrong, run, bad)
        self.assertEqual(run("if first and t > 99: last = 5\nreturn 'tap a' if last == 0 else 'tap b'"), "tap a"); self.assertEqual(run("return 'tap a' if find('bright red') else 'tap b'"), "tap a"); self.assertEqual(run("return 'tap a' if max(o.w for o in find('red')) > 5 else 'tap b'"), "tap a"); self.assertRaises(Wrong, run, "return 'tap a' if nothing_known > 3 else 'tap b'")
        self.assertRaises(Missing, run, "return 'tap a' if find('Cast off') else 'tap b'")
    def test_long_commands_and_places(self):
        """Both were refused, and the coach was told something about numbers."""
        long = "; ".join(["click 342 860; wait 150"] * 8); self.assertEqual(run(f"return '{long}'"), long); self.assertEqual(run(f"n = 5\nreturn f'{long}; click {{n}} 5'"), long + "; click 5 5"); self.assertRaisesRegex(Wrong, "text too long", run, f"return '{'a' * 601}'"); self.assertRaises(Wrong, run, "x = 'aaaaaaaaaa'\nfor i in range(99): x = x + x\nreturn x")
        self.assertEqual(run("s = (3, 4.4)\nreturn 'click %d %d; tap %s' % (s[0], s[1], 'a')"), "click 3 4; tap a"); self.assertEqual(run("return 'tap %d' % 7"), "tap 7"); self.assertRaisesRegex(Wrong, "as many", run, "return 'tap %d' % (1, 2)"); self.assertRaises(Wrong, run, "x = 'a' * 9"); self.assertRaises(Wrong, run, "x = '%s' * 9")
        self.assertEqual(run("b = [[1], [2]]\nc = None\nreturn 'tap a' if b is not None and c is None and b != None and find('red')[0] is not None else 'tap b'"), "tap a")
        self.assertEqual(run("spots = [(1, 2), (3, 4)]\nused = [(1, 2)]\nfree = [p for p in spots if p not in used]\nreturn f'click {free[0][0]} {free[0][1]}'"), "click 3 4"); self.assertEqual(run("return 'tap a' if [1, 2] == (1, 2) and (1, 2) in [[1, 2]] else 'tap b'"), "tap a"); self.assertRaisesRegex(Wrong, "compared", run, "return 'a' if [[1], [2]] == [[1], [2]] else ''")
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
    def test_looks(self):
        """A thing is found again by a box drawn round it, also elsewhere, on a striped floor and when the box is not exact. An empty box is said to be empty."""
        def scene(places, other=()):
            img = np.zeros((480, 640, 3), np.uint8); img[:, ::2] = (90, 120, 60); img[:, 1::2] = (80, 110, 70)
            for x, y in places: cv2.circle(img, (x, y), 16, (40, 60, 220), -1); cv2.circle(img, (x, y), 7, (240, 240, 240), -1)
            for x, y in other: cv2.rectangle(img, (x - 40, y - 8), (x + 40, y + 8), (40, 60, 220), -1)
            return cv2.imencode(".jpg", img, [1, 85])[1].tobytes()
        e = Eye(); e.see(scene([(200, 100)], [(400, 300)]), .2); a = Autopilot("q = like(312, 215, 60, 80)\nreturn f'move {len(q)} {q[0].x}'", e, (0, 0, 640, 480)); n, x = a.call(.2).split()[1:]; self.assertEqual(n, "1"); self.assertLess(abs(int(x) - 312), 8)
        e.see(scene([(500, 400), (100, 300)], [(300, 200)]), .4); self.assertEqual(a.call(.4).split()[1], "2")
        with self.assertRaisesRegex(Wrong, "nothing in that box"): Autopilot("q = like(700, 800, 60, 80)", e, (0, 0, 640, 480)).call(.4)
    def test_helpers(self):
        """ball at 312,208 moving right and down, bat at 469,932"""
        r = lambda text: run("ball = find('red')[0]\nbat = find('blue')[0]\n" + text, EYE)
        self.assertEqual(r("return hold(toward(ball, bat), 'Space')"), "hold ArrowRight+ArrowDown+Space"); self.assertEqual(r("return hold(toward(bat, bat))"), "wait 100"); self.assertEqual(r("return hold(away(ball, bat))"), "hold ArrowUp")
        self.assertEqual(r("g = gap_down('red', ball.x)\nreturn 'tap a' if g.top > ball.y and g.h > 700 else ''"), "tap a")
        self.assertEqual(r("return 'tap a' if abs(across('blue', bat.y)[0].x - bat.x) < 5 and not across('blue', 100) else ''"), "tap a"); self.assertEqual(r("return 'tap a' if eta(ball, bat) > 1 and eta(bat, bat) == 0 and since > 9 else ''"), "tap a")
        self.assertEqual(r("q = min(find('red') + find('blue'), key=lambda o: -o.y)\nreturn 'tap a' if q == bat and q != ball and ball in find('red') else ''"), "tap a"); self.assertEqual(r("me = ball\nreturn 'tap a' if max([], key=lambda o: o.x) is None and every(2) and not every(2) else ''"), "tap a"); self.assertEqual(r("bat = soon(bat, .3)\nreturn hold(dodge(bat, [bat, ball]))")[:4], "hold")
    def test_mistakes_come_back_as_one_line(self):
        for text, kind, words in (("a = nearest([], find('red')[0])\nx = a.x", Missing, "line 2 (x = a.x): a is None"), ("b = find('green')\nreturn f'move {b[0].x} 1'", Missing, "line 2 "), ("x = find('red').x", Wrong, "take one of it first"), ("m = me\nreturn ''", Wrong, "write me()"), ("return hold(toward(find('red'), find('blue')))", Wrong, "one thing was needed")):
            with self.subTest(text):
                with self.assertRaises(kind) as c: run(text)
                self.assertIn(words, str(c.exception)); self.assertNotIn("\n", str(c.exception)); self.assertEqual(type(c.exception), kind)
        a = Autopilot("if t > 99: return hold(towards(me(), 3))\nreturn ''", ready(), (0, 0, 640, 480)); self.assertIn("line 1: towards() does not exist", a.warning)
    def test_the_first_example_dodges(self):
        """Four jellyfish cross the sea. Whoever plays by the coach's example meets few of them, whoever stands still meets many."""
        text = GUIDE.split("```")[-4]
        self.assertIn("dodge(", text); text = text.replace("like(480, 620, 60, 50)", "find('blue')").replace("like(300, 210, 70, 90) + like(810, 400, 40, 40)", "find('red')").replace('find("white")', "find('yellow')")
        def game(text, seconds=25):
            r = random.Random(5); e = Eye(); x, y = 320.0, 240.0; jelly = [[r.uniform(0, 640), r.choice((0, 480)), r.uniform(-90, 90), r.uniform(-90, 90)] for _ in range(4)]; pearl = [100, 100]; hit = got = 0; held = ""; a = None
            def draw(t):
                img = np.full((480, 640, 3), 20, np.uint8); cv2.rectangle(img, (int(x) - 10, int(y) - 10), (int(x) + 10, int(y) + 10), (230, 60, 30), -1); cv2.circle(img, tuple(pearl), 7, (0, 230, 255), -1)
                for q in jelly: cv2.circle(img, (int(q[0]), int(q[1])), 12, (30, 30, 230), -1)
                e.see(cv2.imencode(".jpg", img, [1, 92])[1].tobytes(), t)
            draw(0); a = Autopilot(text, e, (0, 0, 640, 480)); nxt = ""
            for i in range(seconds * 5):
                held, nxt = nxt or held, a.call(.2 * (i + 1))
                for _ in range(4):
                    x = min(630, max(10, x + 10 * (("Right" in held) - ("Left" in held)))); y = min(470, max(10, y + 10 * (("Down" in held) - ("Up" in held))))
                    for q in jelly:
                        q[0] += q[2] * .05; q[1] += q[3] * .05; q[2] = -q[2] if not 0 < q[0] < 640 else q[2]; q[3] = -q[3] if not 0 < q[1] < 480 else q[3]
                        if abs(q[0] - x) < 20 and abs(q[1] - y) < 20: hit += 1
                    if abs(pearl[0] - x) < 17 and abs(pearl[1] - y) < 17: got += 1; pearl = [r.randrange(30, 610), r.randrange(30, 450)]
                draw(.2 * (i + 2))
            return got, hit
        got, hit = game(text); still, more = game("return 'wait 100'"); self.assertGreater(got, 8); self.assertLess(hit, 8, (got, hit, more))

if __name__ == "__main__": unittest.main()
