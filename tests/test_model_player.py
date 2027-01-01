"""Checks of the model player with a pretend server: python tests/test_model_player.py (about 70 seconds, or name one test: T.test_commands)"""
import importlib, json, os, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, numpy as np
import model_player as mp
from agent import Agent
from coach import Coach
from program import Program
from protocol import Observation
from stand_in_model import Pretend, serve
PORT = 20000 + os.getpid() % 20000
VAGUE = dict(description="Help the gardener finish the day. Score is flowers watered.", controls="Arrow keys walk, Space waters.", width=640, height=480, remaining_s=600)

def picture(i, w=640, h=480):
    img = np.full((h, w, 3), 30, np.uint8); cv2.rectangle(img, (40 + i * 7 % 500, 200), (70 + i * 7 % 500, 230), (0, 220, 255), -1); cv2.circle(img, (300, 60 + i * 5 % 380), 9, (40, 40, 255), -1); return cv2.imencode(".jpg", img)[1].tobytes()

def play(a, seconds, info=VAGUE, start=0, pace=.05):
    """Game time runs four times as fast as the clock here, so the pretend server is four times as fast too. Returns replies and their times in ms."""
    out, ms = [], []
    for i in range(int(seconds * 5)):
        t = .2 * (i + 1); o = Observation(picture(start + i), t, {**info, "remaining_s": 600 - t}); s = time.perf_counter(); r = a.step(o, []); ms.append((time.perf_counter() - s) * 1000); out.append((r.tool, r.params, a.note)); time.sleep(max(0, pace - ms[-1] / 1000))
    return out, ms

def led(note): return note.startswith("model: ") and "filling in" not in note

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
        a, _ = play(Agent(), 20, pace=0); os.environ["MODEL_URL"] = "http://127.0.0.1:9"; b, ms = play(Agent(), 20, pace=0); self.assertEqual([q[:2] for q in a], [q[:2] for q in b])
    def test_plays_and_never_waits(self):
        self.start(PORT, bad=.2, coach=2.5, actor=(.06, .13)); a = Agent(); out, ms = play(a, 100); by = [n for _, _, n in out]
        self.assertGreater(sum(map(led, by)), 100); self.assertGreater(self.pretend.seen["act"], 15); self.assertTrue(any("program:" in n for n in by)); self.assertGreater(self.pretend.seen["coach"], 3); self.assertEqual(self.pretend.errors, [])
        self.assertLess(sorted(ms)[int(len(ms) * .98)], 110); keep = 0
        for tool, params, _ in out:
            for s in (params or {}).get("steps", ()): self.assertTrue(0 <= s.get("x", 0) < 640 and 0 <= s.get("y", 0) < 480 and s["duration_ms"] % 50 == 0)
    def test_a_coach_cut_off_while_thinking_finishes(self):
        """Its answer must not be lost: it is asked once more, without thinking, with what it had worked out."""
        self.start(PORT + 8, bad=0); asked = []
        def answer(body): asked.append(body); return 200, "<think>the red one hurts" if body["chat_template_kwargs"]["enable_thinking"] else "SCREEN: a game"
        self.pretend.answer = answer; l = mp.Link(mp.address())
        for _ in range(100):
            if l.up: break
            time.sleep(.05)
        l.ask("coach", "x", lambda: dict(messages=[{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "q"}]}], max_tokens=9, chat_template_kwargs={"enable_thinking": True})); got = None
        for _ in range(100):
            got = got or l.answer("coach")
            if got: break
            time.sleep(.05)
        self.assertEqual(got, ("x", "SCREEN: a game")); self.assertEqual(len(asked), 2); self.assertIn("the red one hurts", asked[1]["messages"][1]["content"][-1]["text"]); self.assertEqual((l.stats["cut"], l.stats["failed"]), (1, 0))
    def coached(self, switch, seconds, answer, pic=picture, on=None, **more):
        """Plays against a link that answers at once, without a server. answer(kind, body) gives the text. Returns the questions, as (kind, body)."""
        asked = []
        class Now:
            up = True; stats, times = {}, {}
            def __init__(s): s.out = {}
            def free(s, k): return k not in s.out
            def ask(s, k, tag, make): body = make(); asked.append((k, body)); s.out[k] = (tag, answer(k, body)); return True
            def answer(s, k): return s.out.pop(k, None)
        a = Agent(); a.params.update({**{k: 1 for k in switch}, **more}); a.new_game(VAGUE); a.pilot.link = Now(); a.coach.invite(); a.adviser.link = None; a.mode = "play"
        for i in range(int(seconds * 5)):
            t = .2 * i; a.eye.see(pic(i), t); a.jpeg = pic(i); on and on(a, t); a.pilot.step(a.jpeg, t)
        return [q for q in asked], a.pilot
    words = staticmethod(lambda body: body["messages"][-1]["content"][-1]["text"]); shots = staticmethod(lambda m: sum(p["type"] == "image_url" for p in m["content"]) if isinstance(m["content"], list) else 0)
    def test_a_skill_has_to_prove_itself(self):
        """qwen_lead "prove": our skill starts. Without points the model takes its place soon; where points come steadily, nobody interrupts."""
        def play(points, sees=True, last=200, controls="Left and right arrows move the basket.", goal="Catch the falling apples in the basket. Score is points.", timed=False, restarts=(), on=None):
            a = Agent(); a.params["qwen_lead"] = "prove"; a.new_game({"description": goal, "controls": controls}); a.pilot.link = type("L", (), {"up": True, "where": None})(); a.coach = Coach(a); w = a.watcher; w.timed = timed; c = a.coach; first = c.kind; who = []
            class Mine: seen = 1e9 if sees else -99.0; label, starts, v, ups, downs, flips, total = 3, 0, 1, 5, 0, [], 9
            w.mine = Mine(); a.last_restart = -99.0
            for i in range(last * 5):
                if i / 5 in restarts: a.last_restart = i / 5
                if on: on(a, i / 5)
                w.points += points(i * .2, c.now == first); a.eye.t = i * .2; c.watch(i * .2); who.append(c.now)
            return first, who
        when = lambda who: who.index("model") / 5 if "model" in who else None; first, who = play(lambda t, own: 0); self.assertNotIn(first, ("model", "unknown", "wander")); self.assertTrue(24 < when(who) < 28, when(who))
        self.assertTrue(44 < when(play(lambda t, own: 0, sees=False)[1]) < 48); self.assertIsNone(when(play(lambda t, own: 10 * (int(t * 5) % 15 == 0))[1]))
        once = play(lambda t, own: 10 * own * (int(t * 5) == 50))[1]; self.assertTrue(85 < when(once) < 100, when(once))                                # one point early on: both get their turn
        def gives_up(a, t):
            if abs(t - 10) < .01: a.skill = a.make("wander")
        self.assertTrue(10 <= when(play(lambda t, own: 0, sees=False, on=gives_up)[1]) < 11)                                                               # the agent gave up on the skill: the model is next, not our general player
        self.assertIsNone(when(play(lambda t, own: 0, sees=False, timed=True, last=90)[1])); self.assertIsNotNone(when(play(lambda t, own: 0, sees=False, timed=True, last=90, restarts=(20, 40, 60, 80))[1]))      # staying alive is the proof
    def test_the_coach_keeps_one_conversation(self):
        n = [0]
        def answer(k, body): n[0] += k == "coach"; return f"SCREEN: visit {n[0]}\nPLAN: go on\nMODE: live" if k == "coach" else "hold ArrowLeft"
        asked, p = self.coached(["qwen_talk"], 420, answer); c = [b for k, b in asked if k == "coach"]; self.assertGreater(len(c), 20)
        self.assertEqual([m["role"] for m in c[2]["messages"]], ["system", "user", "assistant", "user", "assistant", "user"]); self.assertIn("visit 1", c[2]["messages"][2]["content"]); self.assertIn("Brief:", c[2]["messages"][1]["content"][-1]["text"]); self.assertNotIn("Brief:", self.words(c[2]))
        size = [len(b["messages"]) for b in c]; self.assertLess(max(size), 60); self.assertLess(min(size[10:]), 12)                          # it is cut, and goes on from the last exchanges
        cut = next(b for b, q in zip(c[1:], size) if len(b["messages"]) < q); self.assertEqual(self.shots(cut["messages"][1]), 0); self.assertIn("Brief:", cut["messages"][1]["content"][-1]["text"]); self.assertIn("Your notes from it", cut["messages"][1]["content"][-1]["text"])
        for b in c: self.assertLess(sum(660 * self.shots(m) + len(m["content"] if isinstance(m["content"], str) else m["content"][-1]["text"]) / 3 for m in b["messages"]) + 3200, 32768)
        asked, _ = self.coached([], 60, answer); self.assertTrue(all(len(b["messages"]) == 2 for _, b in asked))
    def test_the_coach_sees_what_came_before(self):
        """A sudden change, and a loss the agent noticed: once each, with the pictures from just before."""
        dark = cv2.imencode(".jpg", np.full((480, 640, 3), 200, np.uint8))[1].tobytes(); say = lambda k, b: "SCREEN: x\nMODE: live" if k == "coach" else "hold ArrowLeft"
        asked, _ = self.coached(["qwen_before"], 50, say, pic=lambda i: picture(i) if i < 100 else dark); told = [b for k, b in asked if k == "coach" and "what went wrong" in self.words(b)]; self.assertEqual(len(told), 1); self.assertIn("The first 2 pictures", self.words(told[0])); self.assertGreaterEqual(self.shots(told[0]["messages"][-1]), 3)
        asked, _ = self.coached(["qwen_before"], 50, say, on=lambda a, t: abs(t - 20) < .01 and a.skill.game_over()); self.assertEqual(sum("what went wrong" in self.words(b) for k, b in asked if k == "coach"), 1)
        asked, _ = self.coached([], 50, say, pic=lambda i: picture(i) if i < 100 else dark, on=lambda a, t: abs(t - 20) < .01 and a.skill.game_over()); self.assertFalse(any("what went wrong" in self.words(b) for _, b in asked))
    def test_what_did_nothing_is_listed(self):
        """Per screen: another screen has a list of its own, and what works is not on it."""
        still = lambda i: picture(0) if i < 150 else cv2.imencode(".jpg", np.full((480, 640, 3), 120, np.uint8))[1].tobytes(); n = [0]
        def answer(k, body): n[0] += 1; return "SCREEN: x\nMODE: live" if k == "coach" else "tap Space" if n[0] < 40 else "tap Enter"
        asked, _ = self.coached(["qwen_duds"], 40, answer, pic=still); act = [self.words(b) for k, b in asked if k == "act"]; self.assertTrue(any("did nothing: tap Space" in w for w in act)); self.assertTrue(any("WARNING" in w for w in act)); self.assertTrue(any("did nothing" in self.words(b) for k, b in asked if k == "coach"))
        first = next(b for k, b in asked if k == "act" and "Played 31 s" in self.words(b)); self.assertNotIn("nothing: tap Space", self.words(first))
        asked, _ = self.coached(["qwen_duds"], 40, answer); self.assertFalse(any("did nothing:" in self.words(b) for _, b in asked))                    # here every picture moves
        asked, _ = self.coached([], 40, answer, pic=still); self.assertFalse(any("did nothing:" in self.words(b) or "WARNING" in self.words(b) for _, b in asked))
    def test_commands_as_models_write_them(self):
        u = mp.understand
        for text, want in (("hold ArrowRight 400ms", [["hold", ["ArrowRight"], [400]]]), ("hold ArrowRight 400 ms; tap a", [["hold", ["ArrowRight"], [400]], ["tap", ["a"], []]]), ("tap ArrowUp x3", [["tap", ["ArrowUp"], [3]]]), ("tap ArrowUp 3x", [["tap", ["ArrowUp"], [3]]]), ("tap Space 3 times", [["tap", ["Space"], [3]]]),
                           ("press 1", [["tap", ["1"], []]]), ("press Enter", [["tap", ["Enter"], []]]), ("clicks 480 520 15", [["click", [], [480, 520, 15]]]), ("dblclick 10 20", [["click", [], [10, 20, 2]]]), ("tap x", [["tap", ["x"], []]]), ("hold x+ArrowUp 300", [["hold", ["x+ArrowUp"], [300]]]), ("tap x 3", [["tap", ["x"], [3]]]), ("ACT: press Space; wait 200ms", [["tap", ["Space"], []], ["wait", [], [200]]])): self.assertEqual(u(text), want, text)
    def test_the_brief_rules_out(self):
        from brief import Brief
        rule = lambda d, c: mp.limits(Brief(d, c)); ok = lambda line, r: mp.allowed(mp.understand(line), r); line = "click 5 5; hold ArrowUp+mouse 1 2 300; tap Space; tap k"
        self.assertEqual(rule("Walk the maze.", "Arrow keys move, click to start."), (False, None)); self.assertEqual(ok(line, (False, None)), mp.understand(line))
        r = rule("Walk the maze.", "Arrow keys move. No mouse."); self.assertEqual(ok(line, r), [["hold", ["ArrowUp"], [300]], ["tap", ["Space"], []], ["tap", ["k"], []]])
        r = rule("Jump over things.", "Only the space bar is used. Press Enter to start."); self.assertEqual(r[1], {"Space", "Enter"}); self.assertEqual([o[1] for o in ok("tap Space; tap k; tap Enter", r)], [["Space"], ["Enter"]])
    def test_who_leads(self):
        self.start(PORT + 9, bad=0)
        def first(brief, lead): a = Agent(); a.params["qwen_lead"] = lead; a.new_game(brief); return a.coach.now, a.coach.others[0], a.coach.trial
        snake = {"description": "Steer the snake, eat the apples and do not bite yourself.", "controls": "Arrow keys steer, Enter starts."}; kind = first(snake, "unknown")[0]; self.assertNotEqual(kind, "model"); self.assertEqual(first(snake, "all"), ("model", kind, True))
        self.assertEqual(first(VAGUE, "unknown")[0], "model")
        for k in mp.OURS: self.assertIn(k, __import__("skills").route())
        a = Agent(); a.params["qwen_lead"] = "all"; a.new_game(snake); a.brief.kind = "crawl"; self.assertEqual(Coach(a).now, "crawl")
    def test_changes_and_colours_and_searches(self):
        say = lambda k, b: "SCREEN: x\nMODE: live\nCODE:\n```\na = find((0, 0, 0))\nreturn 'tap Space'\n```" if k == "coach" else "hold ArrowLeft"
        asked, _ = self.coached(["qwen_changes", "qwen_eyes"], 60, say); c = [b for k, b in asked if k == "coach"]; self.assertNotIn("made by a program", self.words(c[0])); self.assertIn("made by a program", self.words(c[1])); self.assertEqual(self.shots(c[1]["messages"][-1]), 4)
        self.assertRegex(self.words(c[1]), r"colour \(\d+, \d+, \d+\)"); self.assertRegex(self.words(c[1]), r"searches found last:\n  \(0, 0, 0\): \d+ found")
        import base64
        pic = mp.changes(picture(0), picture(20), None); im = cv2.imdecode(np.frombuffer(base64.b64decode(pic["image_url"]["url"].split(",")[1]), np.uint8), 1); self.assertGreater(im[215, 195].max(), 180); self.assertLess(im[400, 600].max(), 40)
        asked, _ = self.coached([], 60, say); self.assertFalse(any(w in self.words(b) for _, b in asked for w in ("made by a program", "colour (", "searches found")))
    def test_a_broken_program_goes_back_at_once(self):
        """Twice at most, until one works."""
        when = lambda switch, say: [float(__import__("re").search(r"Played (\d+)", self.words(b))[1]) for k, b in self.coached(switch, 30, say)[0] if k == "coach"]; bad = lambda k, b: "SCREEN: x\nMODE: live\nCODE:\n```\nimport os\n```" if k == "coach" else "hold ArrowLeft"
        t = when(["qwen_eyes"], bad); self.assertLess(t[1] - t[0], 3.1); self.assertLess(t[2] - t[1], 3.1); self.assertGreater(t[3] - t[2], 5); self.assertGreater(when([], bad)[1], 5)
    def test_lessons(self):
        n = [0]
        def say(k, b):
            if k != "coach": return "hold ArrowLeft"
            n[0] += "Add one more line" in self.words(b); return f"SCREEN: x\nMODE: live" + (f"\nLESSON: hit wall {n[0]}; turn earlier" if "Add one more line" in self.words(b) else "")
        on = lambda a, t: round(t * 5) % 75 == 50 and a.skill.game_over(); asked, p = self.coached(["qwen_lesson"], 90, say, on=on); self.assertGreater(n[0], 3); self.assertEqual(len(p.lessons), 3); self.assertIn("hit wall 1; turn earlier", "".join(self.words(b) for k, b in asked if k == "act")); self.assertIn("earlier losses", self.words([b for k, b in asked if k == "coach"][-1])); self.assertNotIn("LESSON", p.notes)
        self.coached([], 60, say, on=on); n[0] = 0; asked, p = self.coached([], 60, say, on=on); self.assertEqual((n[0], p.lessons), (0, []))
    def test_turns_need_the_mouse(self):
        for act, switch, mode in (("tap ArrowUp", ["qwen_mouse"], "live"), ("click 5 5", ["qwen_mouse"], "turns"), ("tap ArrowUp", [], "turns")): self.assertEqual(self.coached(switch, 5, lambda k, b: f"SCREEN: x\nMODE: turns\nACT: {act}" if k == "coach" else "tap a")[1].mode, mode, act)
    def test_tactics_fit_the_brief(self):
        import tactics
        from brief import Brief
        for want, d, c in (("walk", "Walk the maze and eat the dots.", "Arrow keys steer."), ("drive", "Race your car around the track.", "Arrow keys: up accelerates, left and right steer."), ("side", "Jump over the gaps and reach the flag.", "A and D walk, Space jumps."), ("click", "Clear groups of blocks of the same colour.", "Click a group."), ("press", "Fly through the gaps between the pipes.", "Press Space to flap."), ("drag", "Get the ball into the hole.", "Drag back from the ball and release.")): self.assertEqual(tactics.ways(Brief(d, c))[:1], [want], d)
        for q in json.loads((ROOT / "tests/made_up/games.json").read_text()).values(): b = Brief(*q); self.assertTrue(5 <= len(tactics.lines(b)) <= 12 and len(tactics.lines(b, True)) <= 6)
        say = lambda k, b: "SCREEN: x\nMODE: live" if k == "coach" else "tap a"; asked, _ = self.coached(["qwen_tactics"], 10, say); self.assertTrue(all("Never press New game" in self.words(b) for _, b in asked)); self.assertFalse(any("Never press New game" in self.words(b) for _, b in self.coached([], 10, say)[0]))
    def test_tactics_for_the_kind_of_game(self):
        """qwen_tactics 2: rules by kind, a line for the time left, 12 lines at most for the coach and 6 for the player."""
        import tactics
        from brief import Brief
        for g, (name, coach, few, late) in tactics.GENRES.items():
            self.assertTrue(name and 3 <= len(coach) <= 5 and 2 <= len(few) <= 3, g)
            for q in (*coach, *few, late): self.assertLess(len(q), 231, q); self.assertNotIn("\n", q)
        self.assertLessEqual(set(tactics.OF.values()) | set(tactics.EXTRA) | {b for _, b, _ in tactics.SPLIT} | set(tactics.LEARNED["briefs"]), set(tactics.GENRES)); self.assertLessEqual({*tactics.kinds.KINDS, *tactics.kinds.NO_SKILL}, set(tactics.OF))
        for want, d, c in (("platform", "Run and jump to the flag at the end of the level, avoid enemies and collect coins.", "Arrow keys run, Space jumps."), ("horde", "Survive the waves of monsters. Your weapons fire by themselves. Collect gems to level up.", "WASD moves."), ("dodge", "Bullets fly at you and your ship cannot shoot. Avoid them. Score is seconds survived.", "Arrow keys move.")): self.assertEqual(tactics.genres(Brief(d, c))[:1], [want], d)
        self.assertEqual(tactics.genres(Brief("Have fun.", "")), []); self.assertIn("Stay alive first", tactics.hint(Brief("Have fun.", "")))
        for q in json.loads((ROOT / "tests/made_up/games.json").read_text()).values(): b = Brief(*q); self.assertTrue(len(tactics.genres(b)) <= 2 and 6 <= len(tactics.lines2(b)) <= 11 and len(tactics.lines2(b, True)) <= 5)
        b = Brief("Click the cookie.", "Click upgrades to buy them."); self.assertIn("First minute", tactics.clock(b, 5, 595)); self.assertIn("improve", tactics.clock(b, 300, 300)); self.assertIn("earns back", tactics.clock(b, 500, 100)); self.assertEqual(tactics.clock(b, 300, 300, True), "")
        say = lambda k, b: "SCREEN: x\nMODE: live" if k == "coach" else "tap a"
        for talk in ([], ["qwen_talk"]): asked, _ = self.coached(talk, 20, say, qwen_tactics=2); self.assertTrue(all("First minute" in self.words(b) for k, b in asked if k == "coach")); self.assertTrue(all("Never press New game" in str(b["messages"]) for _, b in asked))
    def test_a_silent_program_gives_the_game_back(self):
        """It may wait for something, but not for ever. An empty answer after an open hold means that the key stays down."""
        mute = "SCREEN: x\nMODE: live\nCODE:\n```\nif first: return 'tap Enter'\nreturn ''\n```"; down = "SCREEN: x\nMODE: live\nCODE:\n```\nif first: return 'hold ArrowUp'\nreturn ''\n```"; say = lambda code: lambda k, b: code if k == "coach" else "tap a"
        asked, p = self.coached(["qwen_idle"], 30, say(mute)); off = [b for k, b in asked if k == "act" and "Played" in self.words(b)]; self.assertGreater(len(off), 12); self.assertTrue(any("returned nothing for 6 seconds" in self.words(b) for k, b in asked if k == "coach")); self.assertTrue(any(who == "program" and "nothing" in text for _, who, text in p.diary))
        asked, _ = self.coached([], 30, say(mute)); self.assertGreater(sum(k == "act" for k, _ in asked), 12); self.assertFalse(any("returned nothing for 6 seconds" in self.words(b) for k, b in asked if k == "coach"))      # without the switch the actor plays, too, but the program is not stopped
        asked, p = self.coached(["qwen_idle"], 30, say(down)); self.assertLess(sum(k == "act" for k, _ in asked), 5); self.assertTrue(p.auto_on)
    def test_a_program_that_earns_nothing(self):
        def on(a, t): a.watcher = type("W", (), {"sure": True, "doubtful": False, "changed": 0.0, "page": None, "said": (), "ways": lambda *q: [], "mine": type("M", (), {"seen": t, "v": 3})()})()
        say = lambda k, b: "SCREEN: x\nMODE: live\nCODE:\n```\nreturn 'tap Tab'\n```" if k == "coach" else "tap a"
        asked, p = self.coached(["qwen_idle"], 40, say, on=on); self.assertTrue(any("earned nothing for 20 seconds" in self.words(b) for k, b in asked if k == "coach")); self.assertFalse(any("earned nothing" in self.words(b) for _, b in self.coached([], 40, say, on=on)[0]))
    def test_a_coach_that_repeats_itself_looks_afresh(self):
        """Twenty-two times the same move that did nothing, in one game: its old answers stood in the question, and it copied them."""
        say = lambda k, b: "hold ArrowLeft 300" if k == "act" else "SCREEN: a board with a pink block\nSCORE: 50\nLEARNED: drag the block\nPLAN: put it on the right\nMODE: turns\nACT: drag 840 680 600 188\nCODE: none"; still = lambda i: picture(0)
        for on, most in ((["qwen_talk"], 1), (["qwen_talk", "qwen_fresh"], 0)):
            asked, p = self.coached(on, 60, say, still); c = [b for k, b in asked if k == "coach"]; self.assertGreater(len(c), 4); told = ["word for word" in self.words(b) for b in c]; self.assertEqual(any(told), not most)
        i = told.index(True); self.assertEqual(i, 2); self.assertEqual(len(c[i]["messages"]), 2); self.assertIn("In vain so far: drag 840 680 600 188", self.words(c[i])); self.assertIn("Brief:", self.words(c[i])); self.assertNotIn("PLAN: put it", self.words(c[i]))
        n = [0]
        def vary(k, b): n[0] += 1; return say(k, b).replace("a board with a pink block", "%030d" % (n[0] * 7919 ** 5) * 9)
        asked, p = self.coached(["qwen_talk", "qwen_fresh"], 60, vary, still); self.assertFalse(any("word for word" in self.words(b) for k, b in asked if k == "coach"))
    def test_a_cut_answer_does_not_see_the_old_ones(self):
        say = lambda k, b: "hold ArrowLeft 300" if k == "act" else f"SCREEN: {'%030d' % (time.time_ns() * 7919 ** 3) * 9}\nLEARNED: red hurts\nPLAN: an old plan\nMODE: live\nACT: none\nCODE: none"
        asked, p = self.coached(["qwen_talk", "qwen_fresh"], 60, say); last = [b for k, b in asked if k == "coach"][-1]; self.assertGreater(len(last["messages"]), 3); self.assertEqual(len(last["alone"]), 2); words = last["alone"][1]["content"][-1]["text"]
        self.assertIn("Brief:", words); self.assertIn("red hurts", words); self.assertNotIn("an old plan", words); self.assertEqual(self.shots(last["alone"][1]), self.shots(last["messages"][-1]))
        self.start(PORT + 9, bad=0); got = []; out = None
        def answer(body): got.append(body); return 200, "<think>go left" if body["chat_template_kwargs"]["enable_thinking"] else "SCREEN: a game"
        self.pretend.answer = answer; l = mp.Link(mp.address())
        for _ in range(100):
            if l.up: break
            time.sleep(.05)
        l.ask("coach", "x", lambda: last)
        for _ in range(100):
            out = out or l.answer("coach")
            if out: break
            time.sleep(.05)
        self.assertEqual(out, ("x", "SCREEN: a game")); self.assertNotIn("alone", got[0]); self.assertEqual(len(got[1]["messages"]), 2); self.assertEqual(got[1]["temperature"], .6); self.assertIn("go left", self.words(got[1]))
    def test_an_answer_that_broke_off_is_written_again(self):
        from unittest import mock
        l = mp.Link.__new__(mp.Link); l.where, l.stats, l.times, l.fails, l.up, l.done = dict(name="x"), dict(asked=0, answered=0, failed=0, seconds=0.0), {"coach": []}, 0, True, {}; got = []
        class Stop(Exception): pass
        ask = dict(messages=[{"role": "user", "content": [{"type": "text", "text": "q"}]}]); left = [("tag", lambda: ask)]
        def post(body, wait): got.append(json.dumps(body)); l.broke = len(got) == 1; return ("SCREEN: a\nCODE:\nif x" if l.broke else "SCREEN: a\nCODE: whole"), ""
        class Jobs:
            def get(self):
                if not left: raise Stop
                return left.pop()
        l.post, l.jobs = post, {"coach": Jobs()}; self.assertRaises(Stop, l.work, "coach"); self.assertEqual(l.done["coach"], ("tag", "SCREEN: a\nCODE: whole")); self.assertEqual((len(got), l.stats["short"]), (2, 1)); self.assertIn("if x", got[1]); self.assertIn("whole and shorter", got[1])
    def test_broken_programs_are_forgiven(self):
        """Three mistakes in the first minute must not end all programs for the other nine."""
        n = [0]
        def say(k, b):
            if k == "act": return "hold ArrowLeft 300"
            n[0] += 1; return f"SCREEN: {n[0]}\nMODE: live\nACT: none\nCODE:\n```\n{'return ((' if n[0] < 6 else 'return ' + repr('hold ArrowLeft 200')}\n```"
        asked, p = self.coached([], 200, say); self.assertGreaterEqual(len(p.broken), 3); self.assertTrue(p.auto)
    def test_quick_questions(self):
        """Short moves in a game that moves: the next question leaves with the move. Not after a click or a start key, nor where the picture stands still."""
        n = lambda switch, act, pic=picture: sum(k == "act" for k, _ in self.coached(switch, 20, lambda k, b: "SCREEN: x\nMODE: live" if k == "coach" else act, pic=pic)[0]); slow = n([], "tap a"); self.assertGreater(n(["qwen_quick"], "tap a"), 1.3 * slow); self.assertGreater(n(["qwen_quick"], "hold a"), 1.3 * slow)
        self.assertLessEqual(n(["qwen_quick"], "click 5 5"), slow); self.assertLessEqual(n(["qwen_quick"], "tap a", lambda i: picture(0)), slow + 1)
    def test_whole_lists_where_the_picture_stands_still(self):
        step = lambda pic, switch, act="tap a 11": [float(__import__("re").search(r"Played (\d+)", self.words(b))[1]) for k, b in self.coached(switch, 40, lambda k, b: "SCREEN: x\nMODE: live" if k == "coach" else act, pic=pic)[0] if k == "act"]
        still = lambda i: picture(i // 20); self.assertLess(len(step(still, ["qwen_whole"])), .85 * len(step(still, []))); self.assertEqual(step(picture, ["qwen_whole"]), step(picture, []))
        p = Program(640, 480); self.assertEqual(mp.compile(mp.understand("drag 1 1 5 5 300; wait 3000"), p, lambda x, y: (x, y)), 1500); self.assertEqual(mp.compile(mp.understand("drag 1 1 5 5 300; wait 3000"), Program(640, 480), lambda x, y: (x, y), longest=mp.WHOLE), 3450)
    def test_clearer_words(self):
        from brief import Brief
        say = lambda k, b: "SCREEN: a blue page\nPLAN: go left\nMODE: live" if k == "coach" else "move 5 5"; asked, p = self.coached(["qwen_clear"], 12, say); act = [b for k, b in asked if k == "act"]; self.assertIn("give MS, 100 to 300", act[0]["messages"][0]["content"]); self.assertNotIn("a blue page", self.words(act[-1])); self.assertRegex(self.words(act[-1]), r"the game \d+ s ago:\nPLAN: go left")
        self.assertTrue(any("left out: this game is played with keys" in self.words(b) for b in act)); self.assertFalse(any("left out" in self.words(b) for _, b in self.coached([], 12, say)[0]))
        asked, _ = self.coached(["qwen_clear"], 12, lambda k, b: say(k, b) if k == "coach" else "tap a 9"); self.assertTrue(any(__import__("re").search(r"tap a 9 -> still running, [^\n]* so far\n", self.words(b)) for k, b in asked if k == "act")); self.assertTrue(any("times in a row" in self.words(b) for _, b in asked)); self.assertIn("In live write none", next(b for k, b in asked if k == "coach")["messages"][0]["content"])
        for want, d, c in ((True, "Swim about.", "Click Play. Arrow keys swim."), (False, "Shoot.", "WASD moves, the mouse aims, click shoots."), (False, "Lead the bee.", "Move the mouse to steer."), (False, "Pop groups.", "Click a group.")): self.assertEqual(mp.keys_only(Brief(d, c)), want, c)
    def test_no_blind_clicks_on_a_moving_page(self):
        a = Agent(); a.params["qwen_calm"] = 1; a.new_game(VAGUE); a.coach.now = "model"; a.pilot.link = type("L", (), {"up": True})(); a.queue, a.lively = [("click", (5, 5))], 6; a.watcher.ways = lambda *w: []; self.assertTrue(a.calm(5)); self.assertFalse(a.calm(20))
        a.queue = [("key", "Enter")]; self.assertFalse(a.calm(5)); a.queue = [("click", (5, 5))]; a.lively = 2; self.assertFalse(a.calm(5)); a.lively = 6; a.watcher.ways = lambda *w: [("click", (5, 5))]; self.assertFalse(a.calm(5)); a.params["qwen_calm"] = 0; a.watcher.ways = lambda *w: []; self.assertFalse(a.calm(5))
    def test_a_server_that_comes_late_and_dies(self):
        self.start(PORT + 1, bad=0, ready=2.0, coach=1, actor=(.05, .1), turns=0, form="SKILL: none"); a = Agent(); out, _ = play(a, 12); self.assertFalse(any(led(n) for _, _, n in out[:20])); out, _ = play(a, 60); self.assertTrue(any(led(n) for _, _, n in out))
        self.server.shutdown(); self.server.server_close(); self.server = None; out, ms = play(a, 40); self.assertFalse(any(led(n) for _, _, n in out[-40:])); self.assertLess(sorted(ms)[int(len(ms) * .98)], 110)
    def test_sure_skills_keep_their_game(self):
        self.start(PORT + 2, bad=0, coach=1, actor=(.05, .1), form="SKILL: maze", page="PAGE: game"); out, _ = play(Agent(), 25, dict(VAGUE, description="Eat the dots in the maze and avoid the ghosts.", controls="Arrow keys steer.")); self.assertFalse(any(n.startswith("model") for _, _, n in out)); self.assertEqual(self.pretend.seen["act"], 0)
    def test_who_plays(self):
        """coach.py decides. Where our skill is weak the model starts, both get a turn, and the one who earns more ends up with most of the time."""
        self.start(PORT + 4, bad=0, coach=1, actor=(.05, .1)); play(Agent(), 8); link = next(iter(mp.Pilot.LINKS.values())); self.assertTrue(link.up)
        def game(kind, skill, model, seconds=600, up=True, label=1, sure=False):
            a = Agent(); a.new_game(VAGUE); a.eye.see(picture(0), 0); a.brief.kind = kind; a.skill = a.choose(); slot = type("M", (), {"seen": 1e9, "label": label, "starts": 0})(); w = a.watcher = type("W", (), {"points": 0, "mine": slot, "timed": False, "sure": sure, "doubtful": False})(); c = Coach(a); first, late, link.up = c.now, 0, up
            for i in range(seconds * 5):
                t = .2 * (i + 1); c.watch(t); late += (c.now == "model") * (t > seconds / 2); w.points += (model if c.now == "model" else skill) * (i % 10 == 0)
            link.up = True; return first, late / (seconds * 2.5)
        first, share = game("aim", 1, 5); self.assertEqual(first, "model"); self.assertGreater(share, .8); self.assertLess(game("aim", 5, 1)[1], .2)
        first, share = game("shooter", 1, 5); self.assertEqual(first, "shooter"); self.assertGreater(share, .8); self.assertLess(game("shooter", 5, 1)[1], .2); self.assertEqual(game("shooter", 5, 9, label=0)[1], 0); self.assertGreater(game("shooter", 5, 9, label=0, sure=True)[1], .3); self.assertEqual(game("maze", 1, 9), ("maze", 0)); first, share = game("maze", 0, 1); self.assertEqual(first, "maze"); self.assertGreater(share, .8)
        self.assertEqual(game("aim", 5, 0, 200, up=False)[1], 1)          # no model yet: its filler plays, and nobody is judged by that
    def test_programs_of_the_coach(self):
        """Good ones play between the answers, one that breaks is dropped for good, and after three of those none is taken for a minute and a half."""
        good, late, evil = "CODE: ```\nreturn 'hold ArrowLeft' if t % 2 < 1 else 'hold ArrowRight'\n```", "CODE:\n```python\nif t > 1: return nothing\nreturn 'tap Space'\n```", "CODE: ```\nimport os\n```"
        os.environ["MODEL_URL"] = "http://127.0.0.1:9"; a = Agent(); play(a, 2, pace=0); p = a.pilot; e = a.eye; t = 2.0
        def go(n):
            nonlocal t; out = []
            for _ in range(n): t += .2; e.see(picture(int(t * 5)), t); p.moved = t; out.append(p.fly(t) if p.auto_on else None)
            return out
        p.take_code(good, t); self.assertTrue(p.auto_on); keys = {k for q in go(20) if q and q[0] for s in q[0].steps for k in s["keys"]}; self.assertEqual(keys, {"ArrowLeft", "ArrowRight"}); p.take_code("CODE: none", t); self.assertFalse(p.auto_on); p.take_code("CODE: keep", t); self.assertTrue(p.auto_on)
        p.take_code(late, t); self.assertTrue(p.auto_on); go(12); self.assertFalse(p.auto_on); self.assertIsNone(p.auto); self.assertIn("nothing is not known", p.said); p.take_code("CODE: keep", t); self.assertFalse(p.auto_on)
        p.take_code(evil, t); self.assertIn("Import does not exist", p.said); p.take_code(evil, t); p.take_code(good, t); self.assertFalse(p.auto_on); self.assertEqual(len(p.broken), 3); p.take_code(good, t + 80); self.assertFalse(p.auto_on); p.take_code(good, t + 99); self.assertTrue(p.auto_on)
    def test_a_program_survives_a_pause_and_a_missing_thing(self):
        """A flash pauses it and movement wakes it. Nothing found for one picture is no mistake, and two commands in one line are played to their end."""
        os.environ["MODEL_URL"] = "http://127.0.0.1:9"; a = Agent(); play(a, 2, pace=0); p = a.pilot; e = a.eye; t = 2.0; sent = []
        def go(n, pic=None):
            nonlocal t; out = []
            for _ in range(n):
                t += .2; e.see(pic if pic is not None else picture(int(t * 5)), t); p.moved = t if e.news > .0004 else p.moved
                if p.resting is not None: p.wake(t)
                out.append(p.fly(t) if p.auto_on else None)
            return out
        white = cv2.imencode(".jpg", np.full((480, 640, 3), 250, np.uint8))[1].tobytes()
        p.take_code("CODE:\n```\nb = find('yellow')\nreturn f'move {b[0].x} {b[0].y}'\n```", t); self.assertTrue(all(q for q in go(5))); go(1, white); self.assertFalse(p.auto_on); self.assertIn("paused", p.said); go(3, white); self.assertFalse(p.auto_on); go(8); self.assertTrue(p.auto_on); self.assertFalse(p.broken)
        p.take_code("CODE:\n```\nb = find('green')\nreturn f'move {b[0].x} {b[0].y}'\n```", t); self.assertIn("accepted, but line 2", p.said); go(20); self.assertTrue(p.auto_on); self.assertIn("so the player plays instead", p.said); self.assertEqual(p.fly(t), None)
        p.take_code("CODE:\n```\nreturn 'hold ArrowLeft 400; hold ArrowRight 300'\n```", t); got = [bool(q and q[0]) for q in go(8)]; self.assertEqual(sum(got), 2, got)
        p.take_code("CODE:\n```\nif t > 99: return towards(1)\nreturn 'tap Space'\n```", t); self.assertTrue(p.auto_on); self.assertIn("accepted, but line 1: towards() does not exist", p.said)
    def test_who_may_press_the_restart_key(self):
        """The model may, because it can read a page. The fallback that fills in for it may not, and nobody may press pause."""
        info = dict(VAGUE, controls="Arrow keys walk, Space waters. R restarts. P pauses."); os.environ["MODEL_URL"] = "http://127.0.0.1:9"; a = Agent(); play(a, 3, info, pace=0); self.assertEqual(a.skill.name, "model"); self.assertIn("r", a.hands_off)
        def keys(free):
            p = a.prog().hold(["r", "p", "Space"], 100); p.free = free; a.mode = "play"; a.busy = 0; a.act = lambda t: p; o = Observation(picture(1), a.last_t + .2, {**info, "remaining_s": 590}); return a.step(o, []).params["steps"][0]["keys"]
        self.assertEqual(keys(True), ["r", "Space"]); self.assertEqual(keys(False), ["Space"])
    def test_nothing_is_carried_into_the_next_game(self):
        self.start(PORT + 3, bad=0, coach=1, actor=(.05, .1), turns=1); a = Agent(); play(a, 30); self.assertTrue(a.pilot.notes); first = a.pilot; play(a, 1); self.assertIsNot(a.pilot, first); self.assertEqual((a.pilot.notes, a.pilot.mode, a.pilot.log), ({}, "live", [])); self.assertIs(a.pilot.link, first.link)

if __name__ == "__main__": unittest.main()
