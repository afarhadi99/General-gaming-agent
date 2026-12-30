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
import skills

PARAMS = json.loads(Path(__file__).with_name("params.json").read_text())

class Agent:
    def __init__(self): self.params, self.last_t, self.note = dict(PARAMS), None, ""

    def new_game(self, info):
        self.rng = random.Random(0); self.eye = Eye(); self.brief = Brief(info.get("description", ""), info.get("controls", "")); self.length = float(info.get("remaining_s") or 600)
        self.mode, self.tries, self.busy, self.still_since, self.last_restart, self.frozen = "start", 0, 0.0, None, -99.0, False
        self.vague = self.brief.kind == "unknown" and not self.brief.start
        if not self.brief.start and not self.brief.click_start and not self.vague: self.mode = "play"      # the brief mentions no menu
        self.next_look, self.pressed, self.looked, self.play_since = 0.0, {}, None, 0.0; self.skill = self.choose()
        if getattr(self.skill, "own_start", False): self.mode = "play"

    def choose(self): return skills.route().get(self.brief.kind, skills.Wander)(self)
    def prog(self): return Program(self.eye.W, self.eye.H)

    def step(self, obs, tools):
        t = obs.elapsed_s
        if self.last_t is None or t < self.last_t: self.new_game(obs.info)      # one instance plays every game
        self.last_t = t; self.eye.see(obs.image, t)
        self.still_since = t if self.still_since is None or self.eye.news > .00004 else self.still_since
        if (obs.last_action or {}).get("ok") is False: self.busy = 0
        if t < self.busy - .2001: return Action("skip", {})
        p = self.act(t)
        if p is None or not p.steps: return Action("skip", {})
        self.busy = t + .2 + p.ms / 1000 if getattr(p, "commit", False) else 0
        return Action("sequence", {"steps": p.steps})

    def act(self, t):
        if self.mode == "start":
            p = self.start_try()
            if p: self.note = f"start: try {self.tries}"; return p
            self.mode = "play"; self.still_since = self.play_since = t
        self.still_since = max(self.still_since, getattr(self.skill, "alive", -9))
        lost = getattr(self.skill, "lost_long", False) and self.brief.start                    # the skill cannot find what it plays with: probably a menu
        if (t - self.still_since > self.params["stuck_s"] or lost) and t - self.last_restart > self.params["stuck_s"]:
            self.last_restart, self.mode, self.tries, self.frozen = t, "start", 0, True; self.note = "nothing to play with: restarting" if lost else "screen is frozen: restarting"
            return self.start_try()
        spot = self.menu_button(t)
        if spot: self.note = "a button is still waiting: click it"; p = self.prog().click(*spot).hold((), 400); p.commit = True; return p
        p = self.skill.step(); self.note = f"{self.skill.name}: {getattr(self.skill, 'why', '')}".rstrip(": ")
        return p

    def patch(self, spot, img=None):
        g = self.eye.gray if img is None else img; k = self.eye.k; x, y, a, b = int(spot[0] / k), int(spot[1] / k), g.shape[1] // 14, g.shape[0] // 40
        return g[max(0, y - b):y + b + 1, max(0, x - a):x + a + 1].astype(int)
    def patch_changed(self, spot, old): return float(abs(self.patch(spot) - self.patch(spot, old)).mean())

    def menu_button(self, t):
        """A menu can hide behind an animation. If the brief says to click to start and a button sits unchanged for 3 seconds, press it."""
        if getattr(self.skill, "own_start", False) or not self.brief.click_start or t < self.next_look or (t - self.play_since > 8 and not getattr(self.skill, "lost", False)): return None
        self.next_look = t + 3; now = self.eye.buttons()[:3]; old, self.looked = getattr(self, "looked", None), (now, self.eye.gray.copy())
        for b in now if old and old[1].shape == self.eye.gray.shape else ():
            k = (round(b[0] / 20), round(b[1] / 20))
            if self.pressed.get(k, 0) < 2 and any(abs(b[0] - o[0]) + abs(b[1] - o[1]) < 10 for o in old[0]) and self.patch_changed(b, old[1]) < 3: self.pressed[k] = self.pressed.get(k, 0) + 1; return b
        return None

    def start_try(self):
        """Ways past a menu: the keys the brief names, then things that look like buttons, then the usual keys.
        A click that leaves the same menu on screen did not work, so look again (it may still have been loading)."""
        b, e = self.brief, self.eye
        if self.tries == 0:
            self.menu = e.gray.copy(); self.laps = 0; self.queue = [("key", k) for k in b.start[:2]]
            if b.click_start or not b.start: self.queue += [("click", s) for s in e.buttons()[:4]]
            if self.vague: self.queue = [("key", "Space"), ("key", "Enter")] + self.queue
            if not b.start and not self.queue or self.frozen: self.queue += [("click", (e.W / 2, e.H / 2)), ("key", "Space"), ("key", "Enter")]
        elif self.tries >= 1:
            if self.menu.shape != e.gray.shape: return None
            if self.frozen and e.news > .0002: self.frozen = False; return None                      # it was frozen and now it moves
            if self.how == "key" and float((cv2.absdiff(self.menu, e.gray) > 25).mean()) > .02: return None
            if self.how == "click" and self.patch_changed(self.spot, self.menu) > 14: return None      # the button we clicked is gone
            if not self.queue and b.click_start and self.laps < 4: self.laps += 1; self.menu = e.gray.copy(); self.queue = [("click", s) for s in e.buttons()[:4]] or [("click", (e.W / 2, e.H / 2))]
        if not self.queue: return None
        self.how, what = self.queue.pop(0); self.spot = what; self.tries += 1; p = self.prog()
        p.tap(what, 100, 50) if self.how == "key" else p.click(*what)
        p.hold((), self.params["restart_wait_s"] * 1000 - 200); p.commit = True; return p
