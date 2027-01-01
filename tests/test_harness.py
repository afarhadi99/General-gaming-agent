"""Fast checks every candidate must pass before it is played."""
import csv, json, re, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab"), str(ROOT / "tests")]
import cv2, numpy as np
from agent import Agent
from brief import Brief
from program import Program
from protocol import TOOLS, Observation, compile_action
import games
GAMES = games.load()
LIMITS = {"work": (.95, .02, .88), "exam": (.89, .04, .7)}      # least share with the best skill, most with a wrong one, least with every control right

# Made-up games of many kinds. For each: description, controls, the kinds that would be sensible, and what the brief must have understood
K, C = (lambda *k: [("key", q) for q in k]), ("click", None)
MADE_UP = {
    "warehouse": ("Push the crates onto the marked places. Score is rooms finished.", "Arrow keys walk and push. R restarts the room.", "board", dict(dirs=dict(left="ArrowLeft", right="ArrowRight", up="ArrowUp", down="ArrowDown"))),
    "picture cards": ("Find the matching pairs of cards. Score is pairs found.", "Click a card to turn it over. Click New game to play again.", "board", dict(first=[C])),
    "five stones": ("Get five stones in a row before the computer does. Score is games won.", "Click a point to place a stone.", "board", {}),
    "rhythm": ("Hit each note as it crosses the line at the bottom. Score is points from hits.", "Press Enter to start. D, F, J and K play the four lanes, P pauses.", "rhythm", dict(first=K("Enter"), avoid=["p"], other=["Enter", "d", "f", "j", "k"], dirs={}, point=set())),
    "fishing": ("Lower the hook past the junk and bring up the biggest fish. Score is the money from your catch.", "Click to cast the line. Hold the left button to reel in and release to let it sink. Click Sell to go on.", "unknown drop", dict(dirs={}, point={"click", "hold"}, start=[], mouse=True)),
    "golf": ("Get the ball into each hole in as few shots as you can. Score is holes finished.", "Click Start. Drag back from the ball and release to shoot; a longer drag hits harder. R restarts the hole.", "launch", dict(first=[C], again=K("r"), point={"drag"}, click_start=True, act=None)),
    "stacking": ("Place each sliding slab on top of the pile; whatever hangs over is cut off. Score is the height of the pile.", "Press Space to place the slab, and to start again after a miss.", "drop", dict(act="Space", again=K("Space"), first=[], dirs={}, point=set())),
    "cards": ("Move every card to the four piles in order. Score is cards on the piles.", "Drag a card onto another, double-click sends it to a pile, click the deck to deal. U undoes a move, N deals a new game.", "unknown", dict(first=K("n"), avoid=["u"], point={"click", "drag"}, dirs={})),
    "words": ("Find the hidden word in six guesses. Score is words solved.", "Type letters on the keyboard, Enter submits a guess and Backspace deletes. Click New word to go on.", "unknown", dict(types=True, dirs={}, again=[C], first=[])),
    "merge": ("Matching fruit merge into bigger ones. The game ends when the box overflows. Score is points.", "Move the mouse to choose a place, click to drop a fruit. Click Retry after a loss.", "unknown drop", dict(dirs={}, again=[C], first=[], point={"move", "click"}, clicks_act=True)),
    "clicker": ("Earn as many coins as possible.", "Click the big gem for coins, click upgrades in the shop on the right to buy them. S saves the game, M mutes the sound.", "clicker", dict(avoid=["s", "m"], point={"click"}, act=None, first=[], dirs={})),
    "stealth": ("Sneak past the guards, take the paintings and leave by the exit without being seen. Score is rooms finished.", "Press any key to begin. WASD moves, hold Shift to creep, E picks things up, M shows the map.", "maze dungeon unknown", dict(first=K("Space", "Enter"), avoid=["m"], dirs=dict(left="a", right="d", up="w", down="s"), other=["Shift", "e"])),
    "parking": ("Park the car in the marked space without touching the others. Score is levels finished.", "Arrow keys drive and steer, Space is the handbrake, R restarts the level, Esc opens the menu.", "unknown", dict(again=K("r"), avoid=["Escape"], first=[], act="Space", axis="xy", point=set())),
    "sling": ("Knock down the towers with pumpkins. Score is points from things broken.", "Click Play. Pull back the sling with the mouse and release to fire. Click the arrow for the next level.", "launch", dict(first=[C], click_start=True, point={"drag"}, dirs={})),
    "bubbles": ("Shoot bubbles to make groups of three or more of one colour before the rows reach you. Score is points.", "Click Play to start. Move the mouse to aim and click to shoot.", "match", dict(first=[C], point={"move", "click"}, dirs={}, clicks_act=True)),
    "gems": ("Swap neighbours to line up three or more gems of one kind. Score is points in one minute.", "Tap to begin. Click a gem and then a neighbour, or drag one onto the next, to swap them.", "match", dict(first=[C], point={"click", "drag"}, dirs={})),
    "tug": ("Pull the rope over the line before the computer does. Score is rounds won.", "Press Space to begin. Press A and D in turn as fast as you can to pull.", "unknown", dict(first=K("Space"), mash=True, other=["Space", "a", "d"], point=set())),
    "grapple": ("Swing across the gaps and reach the flag. Score is flags reached.", "A and D move, W jumps, hold the left mouse button to fire the grapple at the pointer and release to let go. Esc pauses, R tries again.", "platform", dict(dirs=dict(left="a", right="d"), jump="w", point={"hold"}, avoid=["Escape"], first=[])),
    "mouse paddle": ("Keep the ball in play with the paddle.", "Click to start. Move the mouse to move the paddle left and right.", "paddle", dict(first=[C], dirs=dict(left="@left", right="@right"), axis="x")),
    "swipes": ("Slide the tiles; equal tiles merge.", "Swipe up, down, left or right to move the tiles.", "slide", dict(dirs={w: "@swipe-" + w for w in ("left", "right", "up", "down")}, first=[])),
    "tapping": ("Fly between the pipes.", "Click or tap to flap. Click Restart after a crash.", "flap", dict(jump="@click", first=[], again=[C])),
    "two sticks": ("Survive the waves of robots.", "Press Enter to start. Move with WASD and shoot with the arrow keys. M toggles music.", "unknown aim", dict(first=K("Enter"), avoid=["m"], dirs=dict(left="a", right="d", up="w", down="s"), fire_dirs=dict(left="ArrowLeft", right="ArrowRight", up="ArrowUp", down="ArrowDown"))),
    "runes": ("Draw signs to move the stone into the enemies before they reach the tower.", "Hold the left mouse button and draw a sign at the bottom.", "unknown", dict(point={"hold", "draw"}, first=[], dirs={})),
    "swipe menu": ("Clear every tile. Score is boards cleared.", "Drag left to start. Click a tile to use it. Drag right to reset the board, drag left to skip it.", "unknown", dict(first=[("drag", "left")], again=[("drag", "right")], point={"click"}, click_start=False)),
    "key menu": ("Lead the robot to the exit of each level.", "WASD moves, K jumps and confirms, hold L to aim, Enter pauses.", "platform", dict(first=K("k"), jump="k", avoid=["Enter"], dirs=dict(left="a", right="d", up="w", down="s"))),
}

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
    def test_made_up_games_are_understood(self):
        for name, (text, controls, kinds, want) in MADE_UP.items():
            b = Brief(text, controls)
            with self.subTest(name): self.assertIn(b.kind, kinds.split()); self.assertEqual({k: getattr(b, k) for k in want}, want)
    def test_hand_labelled_briefs(self):
        """tests/briefs: how many get the right skill, a wrong one, and every control right. Raise the limits when the reader gets better."""
        import score_briefs as sb
        for part, (best, wrong, controls) in LIMITS.items():
            n, _, _ = sb.score(Brief, sb.load(part))
            with self.subTest(part): self.assertGreaterEqual(n["best"] / n["all"], best); self.assertLessEqual(n["wrong"] / n["all"], wrong); self.assertGreaterEqual(n["controls"] / n["all"], controls)
    def test_games_keep_their_kind(self):
        for gid, kind in json.loads((ROOT / "tests/briefs/games.json").read_text()).items():
            if gid in GAMES:
                with self.subTest(gid): self.assertEqual(Brief(GAMES[gid]["description"], GAMES[gid]["controls"]).kind, kind)
        for r in csv.DictReader((ROOT / "games/kaggle.csv").read_text().splitlines()):
            for text in (f"{r['goal']}. Score is {r['score'].lower()}.", f"{r['goal']}."):
                with self.subTest(r["game"]): self.assertEqual(Brief(text, r["controls"] + ".").kind, r["skill"])
    def test_made_up_games_play_without_refusals_or_forbidden_keys(self):
        agent = Agent(); size = {"viewport": (800, 600)}
        for name, (text, controls, _, want) in MADE_UP.items():
            with self.subTest(name): self.drive(agent, {**size, "description": text, "controls": controls}); self.assertFalse({k for _, ks in agent.log for k in ks} & set(want.get("avoid", ())))
    def test_the_other_skills_can_be_tried(self):
        """brief.others may name a skill whose keys the brief does not mention: it must still play without errors."""
        import score_briefs as sb, skills
        agent = Agent(); done = {}; info = {"remaining_s": 600, "width": 800, "height": 600}; shots = [frame(800, 600, i, None) for i in range(6)]
        for name, _, text, controls, _ in sb.load("work")[::3]:
            for kind in Brief(text, controls).others:
                if done.setdefault(kind, 0) >= 5: continue
                done[kind] += 1; info = {**info, "description": text, "controls": controls}; agent.last_t = None; agent.new_game(info); agent.last_t = -.2; agent.skill = skills.route()[kind](agent); agent.mode = "play"
                with self.subTest(kind=kind, brief=name):
                    for i, im in enumerate(shots): agent.step(Observation(im, i * .2, info, [], [], {}), TOOLS)
        self.assertGreater(len(done), 20)
    def test_a_skill_may_restart_on_purpose(self):
        """The fallback must not press the restart key while it tries keys, but a skill that asks for a new game must get it."""
        agent = Agent(); self.drive(agent, {"viewport": (800, 600), "description": "Race against other cars on a winding road.", "controls": "Arrow keys drive: up accelerates. Press X to start. When the race is over, press Z to restart."})
        class Asks:
            name = "asks"
            def step(self): return Program(800, 600).tap("z")
        agent.skill = Asks(); agent.mode = "play"; agent.act = lambda t: agent.skill.step(); agent.busy = 0; obs = Observation(frame(800, 600, 40, None), agent.last_t + .2, {"description": "", "controls": "", "remaining_s": 50, "width": 800, "height": 600}, [], [], {})
        a = agent.step(obs, TOOLS); self.assertIn("z", [k for s in a.params["steps"] for k in s["keys"]])
    def test_gestures(self):
        p = Program(800, 600, (100, 100)); p.drag((400, 300), (200, 300), 200); held = [(s["x"], s["y"]) for s in p.steps if s["buttons"]]; self.assertEqual((held[0], held[-1]), ((400, 300), (200, 300))); self.assertEqual(p.steps[-1]["buttons"], [])
        p = Program(800, 600, (100, 100)); p.hold("@right", 200); self.assertEqual([s["y"] for s in p.steps], [100] * 4); self.assertGreater(p.steps[-1]["x"], 200)
        p = Program(800, 600); p.tap("@swipe-up"); held = [s for s in p.steps if s["buttons"]]; self.assertLess(held[-1]["y"], held[0]["y"] - 80); p = Program(800, 600); p.tap("@click"); self.assertEqual([s["buttons"] for s in p.steps], [["left"], []])
    def picture(self, text, size, font=None, w=420, h=80):
        from PIL import Image, ImageDraw, ImageFont
        im = Image.new("RGB", (w, h), (20, 24, 40)); f = ImageFont.truetype(font, size) if font else ImageFont.load_default(size); ImageDraw.Draw(im).text((30, 14), text, font=f, fill=(240, 240, 230)); return cv2.imencode(".jpg", np.array(im)[..., ::-1], [1, 75])[1].tobytes()
    def test_numbers_with_gaps_are_read_whole(self):
        import reader
        from PIL import ImageFont
        fonts = [None]
        for n in ("DejaVuSans.ttf", "DejaVuSansMono.ttf", "LiberationSerif-Regular.ttf", "LiberationMono-Bold.ttf", "arial.ttf"):      # those this computer has
            try: ImageFont.truetype(n, 20); fonts.append(n)
            except OSError: pass
        for font in fonts:
            for text, value in {"$ 1 380": 1380, "$ 2 330": 2330, "12,450": 12450, "3.250": 3250, "$1380": 1380, "1 204 500": 1204500, "725": 725, "1.2k": 1200, "3.4M": 3400000}.items():
                with self.subTest(font=font, text=text): self.assertIn(value, [q.number for q in reader.numbers(reader.read(cv2.imdecode(np.frombuffer(self.picture(text, 24, font), np.uint8), 0)))])
        self.assertNotIn(3120, [q.number for q in reader.numbers(reader.read(cv2.imdecode(np.frombuffer(self.picture("3      120", 24), np.uint8), 0)))])      # two numbers far apart
    def watch(self, texts, brief="Score is money earned from kills."):
        from vision import Eye; from watcher import Watcher
        e = Eye(); w = Watcher(Brief(brief, "Arrow keys move."), e)
        for i, x in enumerate(texts): e.see(self.picture(x, 24, None, 640, 400), i * .2); w.look(i * .2, True, True)
        return w
    def test_money_with_gaps_is_counted(self):
        say = [f"$ {v // 1000} {v % 1000:03d}" if v > 999 else f"$ {v}" for v in (0, 280, 640, 980, 1380, 2330, 3410)]; w = self.watch([s for s in say for _ in range(10)])
        self.assertTrue(w.sure); self.assertGreater(w.points, 2700); self.assertLess(w.points, 3500)
    def test_a_moment_misread_is_not_a_win(self):
        w = self.watch(["Score 40"] * 12 + ["Score 1380"] * 10 + ["Score 1"] * 3 + ["Score 1380"] * 10); self.assertEqual(w.points, 1340)
    def test_half_a_number_is_neither_loss_nor_win(self):
        w = self.watch(["Score 4 330"] * 12 + ["Score 4"] * 8 + ["Score 4 330"] * 8 + ["Score 4 410"] * 12); self.assertEqual(w.points, 80); self.assertEqual(w.mine.downs, 0)
    def test_zeros_like_a_d_are_digits(self):
        import reader
        word = lambda t: reader.Word([(12 * i, 5, 10, 16, 1) for i in range(len(t))], np.eye(len(reader.CLASSES))[[reader.CODE[c] for c in t]], 0, 1)
        for t, v in (("16D", 160), ("1DDD", 1000), ("S1380", 1380), ("2B5", 285), ("BOSS", None), ("DAY", None)): self.assertEqual(word(t).number, v, t)
    def test_coach_is_slow_to_doubt(self):
        def play(points, last=400):
            a = Agent(); a.new_game({"description": "Fly your ship and aim at the enemy ships. Score is points.", "controls": "WASD moves, the mouse aims, hold the left button to fire."}); w = a.watcher
            class Mine: seen = 1e9; label, starts, v, ups, downs = 3, 0, 1, 5, 0
            w.mine = Mine(); type(w).doubtful, old = False, type(w).doubtful; who = []; first = a.coach.kind
            for i in range(last * 5): w.points += points(i * .2, a.coach.now == first); a.coach.watch(i * .2); who.append(a.coach.now == first)
            type(w).doubtful = old; return who
        self.assertTrue(all(play(lambda t, own: 10 * (int(t * 5) % 300 == 0))))                                       # a point a minute is slow, but it is something
        who = play(lambda t, own: 10 * (t < 30 and own), 600); self.assertFalse(all(who)); self.assertTrue(all(who[:170 * 5])); self.assertGreater(sum(who), .75 * len(who))      # the guest earned nothing: a short visit

    def test_a_number_that_is_gone_is_no_score(self):
        """A skill was taken out after 75 seconds because a stray number, long gone, was taken for a score that never rose."""
        from types import SimpleNamespace as N
        from coach import Coach
        def knows(seen, timed=False, ups=0):
            c = Coach.__new__(Coach); m = N(seen=seen, label=2.2, ups=ups); c.others = ["wander"]
            c.a = N(eye=N(t=100.0), pilot=N(link=None), watcher=N(mine=m, timed=timed, sure=ups > 0, doubtful=False)); return c.known()
        self.assertTrue(knows(99)); self.assertFalse(knows(60)); self.assertFalse(knows(99, timed=True)); self.assertTrue(knows(99, timed=True, ups=2))

    def test_the_marble_map_has_an_edge(self):
        """The way out was looked for beyond the end of the map."""
        import ballmaze
        r = np.random.default_rng(1)
        for i in range(400):
            K = r.choice([0, 1, 2], (128, 128), p=[.5, .35, .15]).astype(int); me = tuple(int(v) for v in r.integers(1, 127, 2)); K[me[1], me[0]] = 1
            ballmaze.plan(K, me, ((1, 1), (-1, 1), (1, -1), (-1, -1))[i % 4], int(r.integers(8, 60)))

    def restarts(self, page=None, led=False, seconds=50, **switch):
        """A game in which nothing obeys us while things drift about. From second 30 on a page may cover it. Returns when and why we started again."""
        a = Agent(); a.params.update(general="wander", **switch); out = []; rng = np.random.default_rng(0); last = ""
        for i in range(seconds * 5):
            t = i * .2; im = cv2.imdecode(np.frombuffer(frame(640, 480, i, rng), np.uint8), 1)
            if page and t > 30: im[:] = (150, 110, 60); cv2.putText(im, page, (60, 240), 0, 1.6, (255, 255, 255), 4); cv2.circle(im, (100 + 8 * i % 400, 400), 20, (90, 200, 90), -1)
            a.step(Observation(cv2.imencode(".jpg", im)[1].tobytes(), t, {"description": "Lead the fox home. Score is berries eaten.", "controls": "Arrow keys walk. Press Space to start.", "width": 640, "height": 480, "remaining_s": 600 - t}), [])
            if led and not i: a.proof.leads = lambda: True
            if a.note != last and a.note.startswith(("nothing to play", "a panel", "it says")): out.append((t, a.note))
            last = a.note
        return out
    def test_a_start_key_is_pressed_once_between_two_games(self):
        """Hammering the keys while the page changes broke a game for good."""
        from types import SimpleNamespace as N
        def sent(over, **switch):
            a = Agent(); a.params.update(**switch); a.new_game({"description": "Flap between the pipes.", "controls": "Press Space to start and to flap. After a crash press Enter, then Space."}); a.last_t = 0.0; a.mode = "play"; a.skill = N(step=lambda: Program(800, 600).tap("Space", 50, 50).tap("Enter", 50, 50), name="x", filler=None, game_over=int); a.act = lambda t: a.skill.step(); n = 0
            for i in range(50):
                t = .2 * i; a.watcher.look = lambda *q: None; a.watcher.page = N(t=t, words=[]); a.watcher.said = {("GAMEOVER", 1)} if over else set(); p = a.step(Observation(frame(800, 600, 3, None), t, {"description": "", "controls": "", "remaining_s": 50, "width": 800, "height": 600}, [], [], {}), TOOLS).params; n += sum("Space" in q["keys"] for q in p.get("steps", []))
            return n
        self.assertTrue(4 <= sent(True) <= 9, sent(True)); self.assertEqual(sent(False), 50); self.assertEqual(sent(True, gentle=0), 50)
    def test_a_running_game_is_not_restarted(self):
        """Not finding ourselves is no proof that play has ended. A page that comes suddenly is, and the vision model sees pages itself."""
        old = self.restarts(lost_proof=0, panel_proof=0, restart_trust=0); new = self.restarts(); self.assertGreater(len(old), 3); self.assertLess(len(new), 3)
        page = self.restarts("wombat xylo"); self.assertTrue(any(30 < t < 45 for t, _ in page), page); self.assertFalse(self.restarts("wombat xylo", led=True, qwen_pages=1))

if __name__ == "__main__": unittest.main()
