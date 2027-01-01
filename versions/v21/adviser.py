"""Two short questions for the vision model, if there is one (model_player.py). We never wait for an answer: our own reading plays until it comes.

  the brief   once a game, words only: which of our skills fits, what each control does, how to start, what is good and what hurts. A model
              reads a brief better than our patterns do, but it can also make things up. So a key counts only if the brief names it, a skill only
              if it can work with these controls (kinds.py knows). At once it may only add controls we missed. Our choice of skill, and controls we did
              find, give way only if our reading found no kind of game, or if a score is in sight and still nothing was won after DOUBT seconds.
  the page    when the whole picture changed, or nothing we press does anything: is this a menu, an end page, or the game? What gets us on?"""
import copy, re
import brief as reading, kinds as rules, skills
from model_player import HELP, compile, key, show, understand

ABOUT = {   # what our skills can do, in words a stranger would use
    "platform": "side view, run and jump through levels", "runner": "runs by itself, jump or duck in time", "flap": "one button lifts us, fly through gaps", "roam": "open field from above, no shooting key: eat, collect, dodge, survive", "maze": "walk a maze, eat or collect, avoid hunters", "snake": "a growing line that must not hit itself",
    "shooter": "ship at one edge shoots at rows or waves", "dogfight": "fly freely with keys, aim and shoot with the mouse", "aim": "walk from above, aim and shoot with the mouse", "dungeon": "rooms from above, walk, shoot or hit monsters", "fight": "hand to hand fighting", "crawl": "turn-based, one square a key press",
    "race": "drive a car on a track or road", "lanes": "change lanes to avoid traffic", "follow": "stay on a line or path that comes toward us", "paddle": "a bat keeps a ball in play", "falling": "falling pieces fill rows", "slide": "equal numbered tiles slide and merge", "match": "boards of coloured pieces to match or clear",
    "mines": "minefield with number clues", "board": "pairs, lights out, box pushing, four in a row, reversi, sliding puzzle", "roll": "roll a ball through a maze", "dig": "dig tunnels, collect, rocks fall", "launch": "aim, set the power, let go: golf, slingshot, cannon", "drop": "press at the right moment: swinging, stacking, claws",
    "clicker": "click as fast as possible and buy upgrades", "rhythm": "press the key of a lane when its note arrives", "targets": "click or slice what pops up before it is gone", "catch": "move a basket under falling things", "gunner": "fly or drive freely, shoot straight ahead",
    "towers": "build towers beside a road against waves", "defense": "defend something with the mouse", "command": "send one unit, dig and build"}
def reader(kinds):
    """The form, with the skills there are."""
    return f"""You prepare a program for a browser game. It sees only the screen. From the brief, fill in this form. Use only keys that the brief names, written like
ArrowLeft, Space, Enter, w. Write "none" where the brief says nothing. Do not explain.

SKILL: the best of the skills below, or none if none really fits
SECOND: the next best, or none
MOVE: left=KEY right=KEY up=KEY down=KEY (only those that exist), or mouse, or none
JUMP: KEY, click or none
FIRE: KEY, click or none (also hit, attack, drop, use)
START: KEY or click
AGAIN: KEY or click (after a loss)
LEAVE: keys that pause, mute or leave
GOOD: colours of things to touch or collect, if the brief names colours
BAD: colours of things to avoid

Skills:
""" + "\n".join(f"{k}: {v}" for k, v in ABOUT.items() if k in kinds)
PAGER = f"""You see one picture of a browser game that a program is playing. Decide what kind of page it is, and what gets the program into play.

{HELP}

Answer in exactly two lines:
PAGE: game (being played, also if it waits for our move), menu, end (game over or level done), story (text to click through), paused, or loading
PRESS: one line of commands that leads on to playing, or none if this is the game"""
DOUBT = 45.0
GAP, CALM, TRIES = 5.0, 20.0, 5                     # seconds between two questions about the page, when it was only the game after all, and presses on one page

def form(text):
    """The filled-in lines of a form."""
    return {m[1].upper(): m[2].strip(" `*.\t\r") for m in re.finditer(r"(?m)^\W*([A-Za-z]+)\W*?:[ \t]*(.*)$", text)}

def corrected(old, f, full=True, kinds=None):
    """(a new Brief with what the model read, whether it differs). Unless full, only what we had not found ourselves is taken. Whatever is missing or not in the brief stays as we had it."""
    b = copy.deepcopy(old); kinds = kinds or skills.route()
    named = {k for k in old._keys(old.text)} | {k for k in old.dirs.values()} | {k for k in old.start + old.other + old.avoid} | ({"Space", "Enter"} if re.search(r"\b(?:any|a) key\b", old.text.lower()) else set())
    def control(word):
        """One control of the form: a key the brief names, or a click."""
        w = (f.get(word) or "none").split(",")[0].split(" or ")[0].strip(); k = key(w.split()[0]) if w else None
        return "@click" if re.match(r"(?:left[- ])?(?:click|mouse)", w, re.I) and old.mouse else k if k in named else None
    ways = {d.lower(): key(k) for d, k in re.findall(r"\b(left|right|up|down)\s*=\s*([^\s,]+)", f.get("MOVE", ""), re.I)}; ways = {d: k for d, k in ways.items() if k in named}
    if ways and (full or not old.dirs) and not (set(old.dirs) == set(ways) and all(v[0] == "@" for v in old.dirs.values())): b.dirs = {**{d: k for d, k in old.dirs.items() if d not in ways and k not in ways.values()}, **ways}      # what it does not mention stays
    off = [k for k in (key(w) for w in re.split(r"[\s,]+", f.get("LEAVE", "")) if w) if k in named and k not in b.dirs.values()]
    for word, field in (("JUMP", "jump"), ("FIRE", "fire")):
        c = control(word)
        if c and c not in off and (getattr(b, field) is None or full and c != "@click"): setattr(b, field, c)
    b.avoid = list(dict.fromkeys(b.avoid + [k for k in off if k not in (b.jump, b.fire)])); start, again = control("START"), control("AGAIN")
    for c, field in ((start, "first"), (again, "again")):
        if c and c not in b.avoid:
            m = ("click", None) if c == "@click" else ("key", c); setattr(b, field, [m] + [q for q in getattr(b, field) if q != m] if full or not getattr(b, field) else getattr(b, field) + [m] * (m not in getattr(b, field)))
            if c == "@click": b.click_start = True
            else: b.start = [c] + [k for k in b.start if k != c] if field == "first" and (full or not b.start) else b.start + [c] * (c not in b.start)
    b.again = [m for m in b.again if m not in b.first]; b.act = b.fire or b.jump or b.act if full or not old.act else old.act
    for word, field in (("GOOD", "likes"), ("BAD", "shuns")): setattr(b, field, list(dict.fromkeys(getattr(b, field) + [c for c in re.findall(rf"\b({reading.COLORS})\b", f.get(word, "").lower()) if c in old.text.lower()])))
    able = rules.able(b) if b.dirs or b.point or b.other else set(); fits = lambda k: k in ABOUT and k in kinds and k in able; pick = [k for k in (re.sub(r"[^a-z]", "", (f.get(w) or "").lower()) for w in ("SKILL", "SECOND"))]
    if full: b.kind = pick[0] if fits(pick[0]) else "unknown" if pick[0] == "none" else old.kind
    b.second = pick[1] if fits(pick[1]) and pick[1] != b.kind else None
    same = all(getattr(b, k) == getattr(old, k) for k in ("kind", "dirs", "jump", "fire", "first", "again", "avoid", "start", "likes", "shuns", "act", "click_start"))
    return b, not same

class Adviser:
    def __init__(self, a): self.a = a; self.link = a.pilot.link; self.game = object(); self.read = False; self.asked, self.gap, self.tries, self.told = -99.0, GAP, [], ""; self.alive = -9.0; self.cut = None; self.seen = None; self.moved = -9.0; self.form = None
    def step(self, t):
        """Called for every picture. Returns a program that gets us past a page, or None."""
        a = self.a
        if self.link is None: return None
        got = self.link.answer("read"); p = None
        if got and got[0][0] is self.game and got[1]: p = self.learn(form(got[1])) if got[0][1] == "brief" else self.turn(form(got[1]), got[0][2], t)
        if self.form and t - self.since > DOUBT:                             # our skill has had its chance
            f, self.form = self.form, None
            if a.watcher.mine is not None and a.watcher.mine.label >= 1 and not a.watcher.points and a.coach.now == a.coach.kind: self.accept(f, True)
        if a.eye.change > .5: self.cut = t; self.tries = []
        if a.eye.news > .0004: self.moved = t                               # looked at here, because a player that keeps pressing in vain believes that all is well
        if self.link.free("read"):
            if not self.read:
                self.read = True
                if t < 200 and not self.scoring(): text = f"Brief: {a.brief.text}"; self.ask("brief", t, reader(skills.route()), text, 170)
            elif t - self.asked > (2.0 if self.tries else self.gap) and len(self.tries) < TRIES and (self.cut is not None and .5 < t - self.cut < 9 or t - self.moved > 1.6 or getattr(a.skill, "lost_long", False)):
                self.cut = None; now = a.thumb(); self.tries = self.tries if self.seen is not None and a.alike(now, self.seen) < .1 else []; self.seen = now; tried = "; ".join(self.tries); self.ask("page", t, PAGER, f"Brief: {a.brief.text}" + (f"\nTried on this page without effect: {tried}" if tried else "") + "\nThe picture is now.", 70, a.jpeg)
        return p
    def scoring(self): w = self.a.watcher; return w.sure and w.points > 0
    def ask(self, what, t, system, text, tokens, jpeg=None):
        self.asked = t; make = lambda: dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": [*([show(jpeg, None)] if jpeg else []), {"type": "text", "text": text}]}], temperature=0, max_tokens=tokens, chat_template_kwargs={"enable_thinking": False}); self.link.ask("read", (self.game, what, t), make)
    def learn(self, f):
        """The brief as the model reads it. A skill that has scored stays, with the controls it knows."""
        a = self.a
        if self.scoring() or not f: return
        self.since = max(a.play_since, a.eye.t - DOUBT / 2); full = a.brief.kind == "unknown"; self.accept(f, full); self.form = None if full else f
    def accept(self, f, full):
        a = self.a; old = a.brief; b, new = corrected(old, f, full)
        if a.params.get("keep_kind"): b.kind, b.second = old.kind, None; new = new and any(getattr(b, k) != getattr(old, k) for k in ("dirs", "jump", "fire", "first", "again", "avoid", "start", "act", "click_start"))      # for tests: it may correct the keys, but not give the game to another skill
        if not new: self.told = "the model agrees with our reading"; a.second_choice(b.second); return
        self.told = f"the model reads {b.kind}, we read {old.kind}"; a.adopt(b)
    def turn(self, f, asked, t):
        """What kind of page this is, and the way on, if it is still the page we asked about."""
        a = self.a; page = re.sub(r"[^a-z]", "", f.get("PAGE", "").lower())[:9]
        if page.startswith("game"): self.alive = t + 6; self.gap = min(CALM, self.gap * 2); return      # it waits for us: no reason to start again
        if not page or page.startswith("load") or t - asked > 4 or a.alike(a.thumb(), self.seen) > .25: return
        ops = understand(f.get("PRESS", ""))
        if not ops: return
        p = a.prog(); compile(ops, p, lambda x, y: (min(999, max(0, x)) * a.eye.W / 1000, min(999, max(0, y)) * a.eye.H / 1000), a.brief.avoid if not page.startswith("pause") else ())
        if not p.steps: return
        self.gap = GAP; self.moved = t; self.tries.append(f["PRESS"][:60]); p.hold((), 200); p.commit = p.free = True; p.page = page; p.why = f"the model sees a page ({page}): {f['PRESS'][:40]}"; return p
