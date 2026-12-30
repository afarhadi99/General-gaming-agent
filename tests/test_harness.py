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
    def test_pictures_between_decisions(self):
        """A ball that bounces off the right wall between two decisions: its speed must be known at once. Without the pictures nothing breaks."""
        from between import chain, spots, straight
        from vision import Eye
        still = np.full((400, 600, 3), 30, np.uint8)
        def at(t): x, y = 520 + 400 * t, 100 + 200 * t; return (x if x < 560 else 1120 - x), y
        def pic(t): im = still.copy(); x, y = at(t); cv2.circle(im, (round(x * 16), round(y * 16)), 8 * 16, (240, 240, 240), -1, cv2.LINE_AA, 4); return cv2.imencode(".jpg", im)[1].tobytes()
        e = Eye(); e.see(pic(0), 1.0); self.assertEqual(e.between(), [])
        frames = [(round(1 + t, 3), pic(t)) for t in (.05, .1, .15, .2)]; e.see(frames[-1][1], 1.2, frames); got = e.between()
        self.assertEqual([round(t, 2) for t, _ in got], [1.05, 1.1, 1.15]); self.assertIs(e.between(), got); self.assertEqual(e.between(grey=True, half=True)[0][1].shape, (200, 300))
        sets = [[(t, *p) for p in spots(im, still, (440, 60, 600, 200), 16, (240, 240, 240))] for t, im in got]; a, b = (1.0, *at(0)), (1.2, *at(.2)); P = [a, *chain(a, sets, b, 447), b]
        self.assertEqual(len(P), 5); n, x, y, vx, vy = straight(P, 1.7); self.assertEqual(n, 3); self.assertLess(abs(vx + 400) + abs(vy - 200), 40)
        same = frames[0][1]; e.see(frames[-1][1], 1.4, [(1.25, same), (1.3, same), (1.35, same), (1.4, frames[-1][1])]); self.assertEqual(len(e.between()), 1)      # a repeated picture says nothing
if __name__ == "__main__": unittest.main()
