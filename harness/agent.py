"""The agent: watch the frame, decide whether we are in a menu, playing or stuck, and let one skill act.

Everything it knows comes from the frame and the brief. It is never told which game it is in, and never sees a score.
"""
import json, random
from pathlib import Path
try: from gga.protocol import Action                 # on Kaggle
except ImportError: from protocol import Action      # in this lab
import cv2
from brief import Brief
from program import Program
from vision import Eye
from model_player import Pilot
from adviser import Adviser
from watcher import OVER, Watcher
from coach import Coach
from pages import Panels
from chooser import Chooser
from deciders import Deciders
from page_judge import Judge
from proof import Proof
import hands, skills

OVER_FOR_SURE = ("GAMEOVER", "YOUDIED", "YOULOSE", "YOULOST", "YOUAREDEAD", "YOUREDEAD", "YOUCRASHED", "TIMEISUP", "TIMESUP", "TIMEUP", "OUTOFTIME", "TRYAGAIN", "PLAYAGAIN", "FINALSCORE")
PARAMS = json.loads(Path(__file__).with_name("params.json").read_text())

class Agent:
    judging = True
    def __init__(self): self.params, self.last_t, self.note = dict(PARAMS), None, ""; self.deciders = Deciders(); skills.route(); hands.load()      # loads every skill now, not during the first reply

    def new_game(self, info):
        self.rng = random.Random(0); self.eye = Eye(); self.deciders.new_game(); self.judge = Judge(self, self.deciders); self.judge.on = self.judging; self.brief = b = Brief(info.get("description", ""), info.get("controls", "")); self.length = float(info.get("remaining_s") or 600)
        self.mode, self.tries, self.busy, self.still_since, self.last_restart, self.frozen = "start", 0, 0.0, None, -99.0, False; self.lively = 0
        self.cursor, self.sent = None, None; self.hunting, self.hunt, self.asked = False, -1, None; self.luck, self.fails, self.menus, self.back, self.log = {}, 0, [], 0, []; self.hands_off = {k for k in b.avoid} | {k for g, k in b.again if g == "key" and k not in b.both}
        self.vague = b.kind == "unknown" and not b.start and not b.first
        if not b.start and not b.first and not self.vague: self.mode = "play"      # the brief mentions no menu
        self.next_look, self.pressed, self.looked, self.play_since = 0.0, {}, None, 0.0; self.watcher, self.told = Watcher(b, self.eye), False; self.panels, self.panel, self.acted_on, self.probed, self.thaws = Panels(), False, {}, None, 0; self.signs = {}; self.once, self.held_now, self.jolt, self.last_press = {}, set(), -9.0, -9.0; self.used, self.tried_at, self.trials = {}, 0.0, {}; self.pilot = Pilot(self); self.skill = self.choose(); self.coach = Coach(self); self.adviser = Adviser(self); self.proof = Proof(self)
        self.only_general()
        if getattr(self.skill, "own_start", False): self.mode = "play"

    def only_general(self):
        """For tests (params: general): the special skill must not come back later. A vision model may take part."""
        if self.params.get("general"): self.coach.others = []; self.coach.kind = self.coach.now = "wander"; self.pilot.link and self.coach.invite()

    def adopt(self, b):
        """A better reading of the brief has come: start afresh with it, except that menus we got past stay behind us."""
        self.brief = self.watcher.b = b; self.hands_off = set(b.avoid) | {k for g, k in b.again if g == "key" and k not in b.both}; self.vague = False; self.skill = self.choose(); self.coach = Coach(self)
        self.only_general()
        if not self.params.get("general"): self.second_choice(b.second)
        if self.mode == "start": self.tries = 0
        if getattr(self.skill, "own_start", False): self.mode = "play"
    def second_choice(self, k):
        if k and k not in (self.coach.kind, self.coach.now): self.coach.others = [k] + [q for q in self.coach.others if q != k] if self.coach.kind != "model" else self.coach.others[:1] + [k] + [q for q in self.coach.others[1:] if q != k]
    def choose(self):
        g = self.params.get("general")                                        # for tests: "wander", "direct" or "guided" plays everything, whatever the brief says
        if g: return hands.pick(self) if g == "wander" else Chooser(self, self.deciders, g)
        return self.make(self.brief.kind)
    def make(self, kind):
        """The skill for this kind of game. Where none fits, the general player, which may let the decision model choose (params: chooser)."""
        how = self.params.get("chooser") if self.deciders.url else ""
        general = kind == "wander" or kind not in skills.route()
        if general: return Chooser(self, self.deciders, how) if how else hands.pick(self)
        return skills.route()[kind](self)
    def prog(self): return Program(self.eye.W, self.eye.H, self.cursor)

    def step(self, obs, tools):
        t = obs.elapsed_s
        if self.last_t is None or t < self.last_t: self.new_game(obs.info)      # one instance plays every game
        self.last_t = t; self.jpeg = obs.image; self.eye.see(obs.image, t)
        self.still_since = t if self.still_since is None or self.eye.news > .00004 else self.still_since; self.lively = self.lively + 1 if self.eye.news > .0004 else 0
        if (obs.last_action or {}).get("ok") is False: self.busy = 0
        ready = t >= self.busy - .2001; self.panels.look(self.eye, t, self.mode == "play", self.proof.on("panel_proof"))
        if ready or self.mode == "play": self.watcher.look(t, self.mode == "play", self.mode == "play" and t - self.play_since > 1.5)
        if not ready: return Action("skip", {})
        self.follow(); self.judge.look(t); self.proof.look(t); p = self.act(t)
        if p is None or not p.steps: self.sent = None; return Action("skip", {})
        if self.mode == "play":                                                 # pause and mute are not for playing with. Neither is a restart key, unless a skill that knows its game presses it on purpose
            off = self.hands_off if isinstance(getattr(self.skill, "filler", self.skill), skills.Wander) and not getattr(p, "free", False) else set(self.brief.avoid)
            for s in p.steps: s["keys"] = [k for k in s["keys"] if k not in off]
        if self.params.get("gentle"): self.gently(t, p.steps)
        self.busy = t + .2 + p.ms / 1000 if getattr(p, "commit", False) else 0; self.sent = p.steps, bool(self.busy)
        for s in p.steps: self.used.update({k: t for k in s["keys"]}); self.used.update({"@" + ("click" if q == "left" else "right-click"): t for q in s["buttons"]})
        self.log = self.log[-15:] + [(t + .2, {k for s in p.steps[:4] for k in s["keys"]})]
        return Action("sequence", {"steps": p.steps})

    jolt, last_press = -9.0, -9.0
    def gently(self, t, steps):
        """Between two games a start key is pressed once, and then we wait. Hammering it while the page changes breaks some games for good: nothing
        but the background is left, for all of the ten minutes. Once the game runs, nothing is held back."""
        if self.eye.change > .5: self.jolt = t
        w = self.watcher; over = bool(w.page) and t - w.page.t < 1 and any(k[0] in OVER for k in w.said); b = self.brief; held = set(self.held_now); keys = {k for g, k in [*b.first, *b.again] if g == "key"} | set(b.start) | {"Enter", "Escape"}
        for q in steps:
            new = set(q["keys"]) - held
            for k in sorted(new & keys):
                if (over or t - self.jolt < 1) and (t - self.once.get(k, -9) < 1.2 or t - self.last_press < .6): q["keys"] = [x for x in q["keys"] if x != k]
                else: self.once[k] = self.last_press = t
            held = set(q["keys"])
        self.held_now = held
    def game_over(self): getattr(self.skill, "game_over", int)(); self.coach.ended()
    def neglected(self, t):
        """The brief names a control for playing that nobody has used for a minute, and we are not doing well: try it. First a tap, next time held,
        then held together with a direction."""
        b = self.brief; dry = t - max(self.watcher.changed, self.play_since)
        if t - self.play_since < 4 or t - self.tried_at < 2.5 or dry < (6 if isinstance(self.skill, skills.Wander) else 25) or getattr(self.skill, "in_game", False) or b.types: return None
        w = self.watcher
        if not self.adrift(t) and (not w.sure or w.timed or t - w.mine.seen > 4): return None      # a skill at work is helped only if a score that stands there does not rise. Where time is the score, it is left alone
        point = {"click": "@click", "hold": "@click", "right-click": "@right-click"}; ctl = [k for k in dict.fromkeys([b.act, b.fire, b.jump, *b.other, *(point[g] for g in sorted(b.point) if g in point)]) if k and k not in self.hands_off and not (k in b.start and k not in b.both and k not in (b.fire, b.jump))]
        k = next((k for k in ctl if t - self.used.get(k, -99) > 60), None)
        if k is None: return None
        n = self.trials[k] = self.trials.get(k, 0) + 1; self.tried_at = t; way = list(b.dirs.values())[n % len(b.dirs)] if b.dirs else None; p = self.prog(); self.note = f"nobody has used {k} for long"
        if n % 3 == 1: p.hold([k], 150).hold((), 50)
        elif n % 3 == 2: p.hold([k], 800)
        else: p.hold([way], 100).hold([way, k], 400)
        p.commit = True; return p
    def probe(self, t):
        """Nothing moves. Before we call that a frozen page and start again, press everything the brief gives us for playing, one after the
        other: a game of moves stands still until we act. Any movement ends this by itself."""
        b = self.brief; keys = [k for k in dict.fromkeys([*b.dirs.values(), b.act, b.jump, b.fire, *b.other]) if k and k not in self.hands_off and k not in b.start][:7]
        if getattr(self, "probing", None) != self.still_since: self.probing, self.probe_n = self.still_since, 0
        if self.probe_n >= len(keys) or getattr(self.skill, "alive", -9) > t - 3 or not isinstance(self.skill, skills.Wander): self.probed = self.still_since; return None
        k = keys[self.probe_n]; self.probe_n += 1; self.note = f"it stands still: trying {k}"; p = self.prog().tap(k, 100, 100); p.commit = True; return p
    def adrift(self, t):
        """Has the skill said for three seconds on end that it cannot find what it plays with? Between two shots or two balls that is normal."""
        if self.proof.silent(): return False                          # the model sees a page itself
        if isinstance(self.skill, skills.Wander) and not getattr(self.skill, "settled", False): return True      # a general part may say that it sees what it plays with
        out = any(getattr(self.skill, k, False) in (True,) for k in ("lost", "lost_long", "resign"))      # in some skills "lost" is a function
        if not out or t - self.asked_at > .5: self.lost_from = None if not out else t
        self.asked_at = t; self.lost_from = self.lost_from if self.lost_from is not None or not out else t; return out and t - self.lost_from > 3
    asked_at, lost_from = -9.0, None
    def not_decor(self, told, t):
        """"Tap to restart" can stand on the page all the time, and each restart hides it for a moment, as if that had helped. So after doing as it
        says four times, leave it alone for a few seconds: if points come meanwhile, the game was running and the words mean nothing."""
        k = told[0] if told else None
        if not k or not self.params.get("decor"): return told
        n, until = self.signs.get(k, (0, None))
        if until is None: return told if n < 4 else (self.signs.update({k: (n, t + 5)}), None)[1]
        if self.watcher.changed > until - 5: self.signs[k] = (n, 1e9)                       # points came although we did nothing about it
        if t < until: return None
        self.signs[k] = (1, None); return told
    over_since = None
    def heed(self, told, t):
        """Whether to act on what the page says. Instructions printed on the page and "next level" signs are no concern of a skill that is doing
        its work. Only the plain news that the game is over counts then, and only once it has stood there for a while without any points."""
        if self.adrift(t): self.over_since = None; return told
        sure = any(k[0] in OVER_FOR_SURE for k in self.watcher.said); self.over_since = None if not sure else t if self.over_since is None else self.over_since
        return told if told and sure and not getattr(self.skill, "in_game", False) and t - max(self.over_since, self.watcher.changed) > 2.5 else None
    def new_panel(self, t):
        """A panel stands there that was not there before, and no points have come since. Each one is acted on a few times, less and less often."""
        q = self.panels.now
        if not q or getattr(self.skill, "in_game", False) or not .9 < t - q["t"] or t - self.last_restart < 1 or t - self.play_since < 3 or t - self.watcher.changed < .8: return False
        if not self.adrift(t): return False                                                # a skill that sees what it plays with knows better
        k = self.panels.key(); n, last = self.acted_on.get(k, (0, -99.0))
        if t - last < min(60, 4 * 2 ** n): return False
        if not self.proof.panel(t): return False
        q["acted"] = True; self.acted_on[k] = (n + 1, t); return True
    def follow(self):
        """Where the pointer will be when this reply lands: a program is cut off after 200 ms unless we let it finish."""
        left = 1e9 if self.sent and self.sent[1] else 200
        for s in self.sent[0] if self.sent else ():
            if left <= 0: break
            if "x" in s: self.cursor = (s["x"], s["y"])
            left -= s["duration_ms"]

    def act(self, t):
        p = self.adviser.step(t)
        if p:
            if p.page == "end": self.game_over()
            self.mode, self.note = "play", p.why; self.still_since = self.play_since = t; return p
        if self.mode == "start":
            p = self.through(True) if self.tries and (self.judge.playing(t) or self.calm(t)) else self.start_try()
            if p: self.note = f"start: try {self.tries}"; return p
            self.mode = "play"; self.still_since = self.play_since = t
        self.still_since = max(self.still_since, getattr(self.skill, "alive", -9), min(t, self.adviser.alive), min(t, self.judge.alive), self.watcher.changed if self.proof.on("still_proof") else -9.0); wait = self.params["stuck_s"] * min(3, 1 + self.fails)      # restarts that change nothing are tried less and less often
        lost = getattr(self.skill, "lost_long", False) and (self.brief.start or self.brief.first) and not self.judge.playing(t) and not (self.params.get("decor") and t - self.watcher.changed < 8)  # the skill cannot find what it plays with: probably a menu
        lost = lost and self.proof.lost(t)
        if t - self.still_since > min(wait, 1.4) and not self.thaws and self.probed != self.still_since and not lost:
            p = self.probe(t)                                                   # perhaps it only waits for us
            if p: return p
        if (t - self.still_since > wait or lost) and t - self.last_restart > wait:
            if self.fails >= 2 and not isinstance(self.skill, skills.Wander) and not getattr(self.skill, "stays", False): self.skill = self.make("wander")      # neither this skill nor any restart does anything: explore instead
            held = getattr(self.skill, "held", None); self.hunting = lost and held is not None and t - self.still_since <= wait
            if self.hunting:                                                    # one try at a time, then see whether anything obeys us again
                if held > self.last_restart and self.asked: self.luck[self.asked] = max(0, self.luck.get(self.asked, 0)) + 3; self.hunt = 0
                else: self.hunt += 1
            self.proof.began("lost" if lost else "still", t, self.proof.strange or not lost); self.last_restart, self.mode, self.tries, self.frozen = t, "start", 0, True; self.note = "nothing to play with: restarting" if lost else "screen is frozen: restarting"
            self.game_over(); return self.start_try()
        told = self.proof.words(self.heed(self.not_decor(self.watcher.message(2.0 if self.proof.on("says_proof") else 0.0), t), t), t)                               # the page says that the game is over, or which key goes on
        if told and t - self.last_restart > .7: self.signs[told[0]] = (self.signs.get(told[0], (0, None))[0] + 1, None); self.mode, self.tries, self.frozen, self.hunting, self.told = "start", 0, True, False, True; self.last_restart = t; self.note = f"it says {told[0]}"; self.game_over(); return self.start_try()
        kind = self.judge.page(t)
        if kind:
            self.mode, self.tries, self.frozen, self.hunting = "start", 0, kind != "menu", False; self.last_restart = t; self.note = f"the model sees a page: {kind}"
            if kind == "over": self.game_over()
            return self.start_try()
        if self.new_panel(t): self.proof.began("panel", t, self.proof.strange and self.panels.now["box"][2] < self.panels.WIDE or bool(self.proof.inside(self.panels.now))); self.mode, self.tries, self.frozen, self.hunting, self.told, self.panel = "start", 0, True, False, False, True; self.last_restart = t; self.note = "a panel has appeared"; self.game_over(); return self.start_try()
        if self.menu_again(t): self.mode, self.tries, self.frozen, self.hunting = "start", 0, False, False; self.last_restart = t; self.note = "back at the menu"; self.game_over(); return self.start_try()
        led = self.proof.silent(); way = None if led or getattr(self.skill, "in_game", False) or not (self.adrift(t) or t - self.play_since > 10) else self.watcher.menu(self.play_since)
        if way: self.note = f"still in a menu: {way[0]}"; p = self.prog().click(*way[1]).hold((), 500); p.commit = True; return p
        spot = None if led else self.menu_button(t)
        if spot: self.note = "a button is still waiting: click it"; p = self.prog().click(*spot).hold((), 400); p.commit = True; return p
        self.coach.watch(t); extra = self.neglected(t)
        if extra: return extra
        p = self.skill.step(); self.note = f"{self.skill.name}: {getattr(self.skill, 'why', '')}".rstrip(": ")
        return p

    def patch(self, spot, img=None):
        g = self.eye.gray if img is None else img; k = self.eye.k; x, y, a, b = int(spot[0] / k), int(spot[1] / k), g.shape[1] // 14, g.shape[0] // 40
        return g[max(0, y - b):y + b + 1, max(0, x - a):x + a + 1].astype(int)
    def patch_changed(self, spot, old): return float(abs(self.patch(spot) - self.patch(spot, old)).mean())

    def menu_button(self, t):
        """A menu can hide behind an animation. If the brief says to click to start and a button sits unchanged for 3 seconds, press it."""
        if getattr(self.skill, "own_start", False) or getattr(self.skill, "in_game", False) or not self.brief.click_start or t < self.next_look or (t - self.play_since > 8 and not getattr(self.skill, "lost", False)): return None
        self.next_look = t + 3; now = self.buttons()[:3]; old, self.looked = getattr(self, "looked", None), (now, self.eye.gray.copy())
        words = self.watcher.page.words if self.watcher.page else []; named = [q[1] for q in self.watcher.ways() if q[0] == "click"]
        if len(words) > 1: now = [b for b in now if any(abs(b[0] - x) < .1 * self.eye.W and abs(b[1] - y) < .05 * self.eye.H for x, y in named)]      # we can read, and it does not say play
        for b in now if old and old[1].shape == self.eye.gray.shape else ():
            k = (round(b[0] / 20), round(b[1] / 20))
            if self.pressed.get(k, 0) < 2 and any(abs(b[0] - o[0]) + abs(b[1] - o[1]) < 10 for o in old[0]) and self.patch_changed(b, old[1]) < 3: self.pressed[k] = self.pressed.get(k, 0) + 1; return b
        return None

    def buttons(self): return getattr(self.skill, "menu_spots", self.eye.buttons)()      # a skill may have a better eye for its kind of menu
    def thumb(self, img=None): return cv2.resize(self.eye.gray if img is None else img, (48, 30), interpolation=cv2.INTER_AREA)
    def alike(self, a, b): return float((cv2.absdiff(a, b) > 18).mean())
    def menu_again(self, t):
        """Some games go back to a menu or a "game over" page that moves, and so never looks frozen. Remember the pages we got past, and
        how different the game looked two seconds later: a page that is easy to tell from play is recognised at once the next time."""
        if not self.menus: return False
        now = self.thumb(); m = self.menus[-1]
        if m[2] is None:
            if t - self.play_since > 2: m[2] = self.alike(now, m[0])
            return False
        self.back = self.back + 1 if any(q[2] and q[2] > .25 and self.alike(now, q[0]) < min(.04, .2 * q[2]) for q in self.menus) else 0
        return self.back >= 3 and t - self.last_restart > 3

    def calm(self, t):
        """The page moves and only a click at a guess is left to try: in the first seconds the vision model, which sees what this is, decides instead."""
        return bool(self.params.get("qwen_calm")) and t < 15 and self.lively >= 5 and self.coach.now == "model" and self.pilot.link.up and bool(self.queue) and self.queue[0][0] == "click" and self.queue[0] not in self.watcher.ways()
    def start_try(self):
        """Ways past a menu: what the brief says starts the game, then things that look like buttons, then the usual keys, then
        a drag. A click that leaves the same menu on screen did not work, so look again (it may still have been loading)."""
        b, e = self.brief, self.eye
        says = [q for q in self.watcher.ways() if q[0] == "click" or q[1] not in b.avoid] if self.tries == 0 else []
        if self.tries == 0:
            self.menu = e.gray.copy(); self.froze = self.frozen; self.laps = self.turned = 0; self.how = None; again = [k for g, k in b.again if g == "key" and k in b.start]; keys = [k for k in b.start if k not in again]
            spots = self.buttons()[:4] if says else []; says = [("click", min(near, key=lambda q: abs(q[0] - w[0]) + abs(q[1] - w[1]))) if g == "click" and (near := [q for q in spots if abs(q[0] - w[0]) < .1 * e.W and abs(q[1] - w[1]) < .04 * e.H]) else (g, w) for g, w in says]      # a word on a button we see: click the button's middle
            strokes = [("drag", w) for g, w in b.first + (b.again if self.frozen else []) if g in ("drag", "swipe") and w]
            self.queue = strokes + [("key", k) for k in (again + keys if self.frozen else keys)[:2 + len(again) * self.frozen]]
            if b.click_start or not b.start and not strokes: self.queue += [q for q in says if q[0] == "click"] + [("click", s) for s in self.buttons()[:4]]
            if self.vague: self.queue = [("key", "Space"), ("key", "Enter")] + self.queue
            if self.frozen: self.queue += [m for m in b.guesses if m[0] == "key" and m not in self.queue and m[1] not in ("Space", "Enter")]      # keys the brief names without saying clearly that they begin the game
            if not b.start and not self.queue or self.frozen: self.queue += [("click", (e.W / 2, e.H / 2)), ("key", "Space"), ("key", "Enter")]
            if self.frozen and self.fails: self.queue += [("key", k) for k in b.avoid[:2]] + [("drag", w) for w in ("left", "up") if not b.dirs]      # perhaps it is paused, or wants a swipe
            if self.frozen and self.fails: self.queue += [q for q in [("click", s) for s in self.buttons()[:3]] if q not in self.queue]                      # perhaps it wants us to choose something
            if self.frozen: self.queue = self.suspects() + self.queue
            self.queue.sort(key=lambda q: -self.luck.get(self.name(q), 0) if abs(self.luck.get(self.name(q), 0)) > 2 else 0)      # what worked before goes first, what failed three times last
            if self.panel:                                                                          # what the brief says starts again, in its own way; what worked on a panel before goes first
                spots = [("click", s) for s in self.panels.spots(e)] if self.panels.now else []; keys = [("key", k) for g, k in b.again + b.first if g == "key"]; mouse = any(g == "click" for g, _ in b.again + b.first)
                q = [q for q in says if q[0] == "click"] + (spots + keys if mouse or not keys else keys + spots) + [("click", (e.W / 2, e.H / 2)), ("key", "Enter"), ("key", "Space")]
                if getattr(self, "panel_key", None) in q: q.insert(0, self.panel_key)
                self.queue = list(dict.fromkeys(q))[:7]
            if self.told: self.queue = (says[:1] + says + [q for q in self.queue if q not in says])[:len(says) + 4]; self.watcher.acted()
            if self.hunting: self.queue = [q for q in self.queue if q not in b.again or getattr(self.skill, "held", -1) > 0]; known = [q for q in self.queue if self.luck.get(self.name(q), 0) > 2]; q = known[0] if known and self.hunt % 3 < 2 else self.queue[self.hunt % len(self.queue)]; self.queue = [q]; self.asked = self.name(q)
        elif self.hunting: self.hunting = self.frozen = False; return None
        elif self.tries >= 1:
            if self.told:
                if self.watcher.gone():
                    more = [q for q in self.watcher.ways(("STARTGAME", "START", "PLAY", "BEGIN", "CONTINUE")) if q[0] == "click"]      # "try again" often leads to the first page, not to the game
                    self.watcher.helped(); r = self.through(True)
                    if not more: return r
                    self.queue, self.told = more[:1], True; self.watcher.said = frozenset()
            if self.menu.shape != e.gray.shape: return self.through(True)
            if self.panel and not self.panels.now: self.panel_key = (self.how, self.spot); self.acted_on = {}; return self.through(True)
            if self.told or self.panel: pass
            elif self.frozen and e.news > .0002: self.frozen = False; return self.through(True)              # it was frozen and now it moves
            elif self.how != "click" and float((cv2.absdiff(self.menu, e.gray) > 25).mean()) > .02: return self.through(True)
            elif self.how == "click" and self.patch_changed(self.spot, self.menu) > 14: return self.through(True)      # the button we clicked is gone
            if self.frozen and self.how == "key" and ("key", self.spot) in b.again and float((cv2.absdiff(self.menu, e.gray) > 25).mean()) > .0008: return self.through(True)
            if self.frozen and not self.told and not self.panel and self.turned < 10 and float((cv2.absdiff(self.menu, e.gray) > 25).mean()) > .0008: self.turned += 1; self.menu = e.gray.copy(); self.queue.insert(0, (self.how, self.spot))      # a little of the page changed, as in a story: the same again
            else: k = self.name((self.how, self.spot)); self.luck[k] = min(0, self.luck.get(k, 0)) - 1
            if not self.queue and b.click_start and not self.told and not self.panel and self.laps < 4: self.laps += 1; self.menu = e.gray.copy(); self.queue = [("click", s) for s in self.buttons()[:4]] or [("click", (e.W / 2, e.H / 2))]
        if not self.queue: return self.through(False)
        self.how, what = self.queue.pop(0); self.spot = what; self.tries += 1; p = self.prog()
        if self.how == "key": p.tap(what, 100, 50)
        elif self.how == "drag": p.swipe(what, 200, .7)
        else: p.click(*what)
        p.hold((), 400 if self.told or self.panel else self.params["restart_wait_s"] * 1000 - 200); p.commit = True; return p
    def name(self, q): return (q[0], q[1] if q[0] != "click" else tuple(round(v / 30) for v in q[1]))
    def suspects(self):
        """A key we pressed just before everything stopped may be a pause key the brief did not mention: press it once more."""
        b = self.brief; fine = {*b.dirs.values(), *b.start, b.fire, b.jump, b.gas}; self.doubt = {k for t, ks in self.log if -.7 < t - self.still_since < .3 for k in ks if k not in fine}
        return [("key", k) for k in sorted(self.doubt)[:2]]
    def through(self, ok):
        """Remember what got us past this screen, or that nothing did. Always returns None: the menu is behind us."""
        if ok and self.how:
            k = self.name((self.how, self.spot)); self.luck[k] = max(0, self.luck.get(k, 0)) + 3; self.fails = 0; new = self.thumb(self.menu); self.menus = self.menus if self.panel else ([q for q in self.menus if q[2] is not None and self.alike(new, q[0]) > .04] + [[new, self.how, None]])[-5:]; self.back = 0
            if self.how == "key" and self.spot in getattr(self, "doubt", ()): self.hands_off.add(self.spot)
        elif self.frozen and not self.told: self.fails += 1
        self.thaws += bool(ok and self.froze and not self.told and not self.panel); self.panels.past = []                    # what comes after a page is no panel
        self.told = self.panel = False; return None
