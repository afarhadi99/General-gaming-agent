"""A vision model behind the skills, for games nobody wrote a skill for.

Two helpers share one model, reached over the OpenAI chat format at MODEL_URL (or the address in model.json beside this file):
  the actor   looks at the newest picture and answers with one line of commands, a few tenths of a second later
  the coach   looks at the last seconds, thinks for several seconds, and writes the notes the actor plays by. In games that wait for us
              ("turns") the coach makes the moves itself
Both work on their own threads, so a reply to the game never waits for them. Between answers the last program runs on, or the skill plays.
Without an address nothing here does anything, and the agent plays exactly as it does without this file.

The idea of a fast actor beside a slow coach, the command line and the turns mode come from public Kaggle notebooks (see
THIRD_PARTY_NOTICES.md). The code is our own."""
import base64, json, os, queue, re, threading, time, urllib.request
from pathlib import Path
import cv2, numpy as np

# How well each kind of skill plays decides who starts. SURE: the skill keeps the game unless it earns nothing. All others share it with the model.
SURE = {"board", "command", "crawl", "dig", "dogfight", "drop", "falling", "flap", "follow", "maze", "match", "mines", "paddle", "roll", "runner", "slide", "snake", "towers"}
ACT_OLD, TURN_OLD = 1.6, 40.0                      # an answer about a picture older than this many game seconds is thrown away
COACH_EVERY, COACH_GAP, SETTLE = 15.0, 6.0, .8     # seconds between two visits of the coach, at least, and how long to let a move play out
LONGEST, TAIL = 1500, 1600                         # ms: the longest program that is played to its end, and how long an open hold lasts
DRY, TURN = 60.0, 45.0                             # seconds without a point before a SURE skill is doubted, and how long each may play when both are on trial

def address():
    """Where the model is, or None."""
    if os.environ.get("MODEL_URL"): return dict(url=os.environ["MODEL_URL"].rstrip("/"), name=os.environ.get("MODEL_NAME", "model"))
    f = Path(__file__).with_name("model.json")
    try: d = json.loads(f.read_text()); return dict(url=d["url"].rstrip("/"), name=d.get("name", "model"))
    except (OSError, ValueError, KeyError, AttributeError, TypeError): return None

class Link:
    """Asks the model in the background: one question at a time for the actor and one for the coach. Never raises and never waits."""
    def __init__(self, where):
        self.where, self.up, self.fails, self.stats = where, False, 0, dict(asked=0, answered=0, failed=0, seconds=0.0); self.jobs = {k: queue.Queue(1) for k in ("act", "coach")}; self.busy = {k: None for k in self.jobs}; self.done = {k: None for k in self.jobs}
        threading.Thread(target=self.knock, daemon=True).start()
        for k in self.jobs: threading.Thread(target=self.work, args=(k,), daemon=True).start()
    def knock(self):
        """Is the server there? Look often while it is not, and again after failures."""
        wait = 1.0
        while True:
            if not self.up:
                try:
                    with urllib.request.urlopen(self.where["url"] + "/v1/models", timeout=3) as r: ok = r.status == 200
                except Exception: ok = False
                if ok: self.up, self.fails, wait = True, 0, 1.0 if self.fails < 3 else min(30.0, wait * 2)      # it answers but kept failing: come back more slowly each time
                else: wait = min(10.0, wait * 1.3)
            time.sleep(wait)
    def free(self, kind): return self.up and self.busy[kind] is None
    def ask(self, kind, tag, make):
        """make() builds the question on the worker's thread, because pictures take a few milliseconds to prepare."""
        if not self.free(kind): return False
        self.busy[kind] = tag; self.done[kind] = None; self.jobs[kind].put((tag, make)); return True
    def answer(self, kind):
        """(tag, text) once, when an answer has come. The text is empty if the question failed."""
        out = self.done[kind]
        if out is not None: self.done[kind] = None; self.busy[kind] = None
        return out
    def work(self, kind):
        while True:
            tag, make = self.jobs[kind].get(); t = time.time(); text = ""; self.stats["asked"] += 1
            try:
                body = {"model": self.where["name"], **make()}; q = urllib.request.Request(self.where["url"] + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(q, timeout=6 if kind == "act" else 60) as r: text = json.loads(r.read())["choices"][0]["message"].get("content") or ""
                text = re.sub(r"(?s)<think>.*?(</think>|$)", "", str(text)).strip(); self.fails = 0; self.stats["answered"] += 1; self.stats["seconds"] += time.time() - t
            except Exception as e:
                self.fails += 1; self.stats["failed"] += 1; self.stats["error"] = f"{type(e).__name__}: {e}"[:120]
                if self.fails >= 3: self.up = False                                 # leave it alone until it answers again
            self.done[kind] = (tag, text)

# ---- the command line ------------------------------------------------------------------------------------------------------------------
NAMES = {"space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape", "tab": "Tab", "shift": "Shift", "ctrl": "Control", "control": "Control", "alt": "Alt", "backspace": "Backspace", "delete": "Delete",
         **{p + k: "Arrow" + k.capitalize() for k in ("left", "right", "up", "down") for p in ("", "arrow")}}
MOUSE = {"mouse": "left", "lmb": "left", "leftmouse": "left", "rmb": "right", "rightmouse": "right"}
def key(word):
    w = word.strip("\"'`.,:()[]"); return NAMES.get(w.lower()) or (w.lower() if len(w) == 1 and w.isascii() and w.isprintable() else None)

HELP = """Commands. X and Y go from 0 (left, top) to 999 (right, bottom); the faint lines on the picture mark every 100. MS is milliseconds.
  click X Y [TIMES]          rclick X Y (right button)          move X Y [MS]
  drag X Y X2 Y2 [MS]        press at the first point, let go at the second
  tap KEY [TIMES]            hold KEY+KEY [MS]                  hold KEY+mouse X Y [MS] (also hold the left button there)
  wait MS                    type WORDS
Keys: letters, digits, ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab. Join commands with ; and they run in order,
for example:  hold ArrowRight 400; hold ArrowRight+Space 200; hold ArrowRight"""

def understand(text):
    """The commands in one line, as [name, words, numbers]. Anything unknown is left out."""
    line = next((l for l in text.replace("`", " ").replace("*", " ").splitlines() if re.match(r"\s*(?:ACT\s*:)?\s*(?:click|rclick|move|drag|tap|hold|wait|type)\b", l, re.I)), ""); out = []
    for part in re.sub(r"^\s*ACT\s*:", "", line, flags=re.I).split(";")[:12]:
        w = part.strip().split()
        if not w: continue
        name, rest = w[0].lower(), w[1:]
        if name == "type": out.append([name, " ".join(rest)[:30], []]); continue
        rest = re.sub(r"[(),]", " ", " ".join(rest)).split(); nums = [float(q) for q in rest if re.fullmatch(r"-?\d{1,6}(?:\.\d+)?", q)]; words = [q for q in rest if not re.fullmatch(r"-?\d{1,6}(?:\.\d+)?", q)]
        if name == "tap" and not words and nums: words, nums = [rest[0]], nums[1:]                 # "tap 1" is the key 1
        if name == "hold" and not words and nums and len(rest[0]) == 1: words, nums = [rest[0]], nums[1:]
        need = {"click": 2, "rclick": 2, "move": 2, "drag": 4, "wait": 1}.get(name, 0)
        if name in ("click", "rclick", "move", "drag", "wait", "tap", "hold") and len(nums) >= need and (need or words): out.append([name, words, nums])
    return out

def compile(ops, prog, place, avoid=()):
    """Commands to a Program. place turns model coordinates into screen pixels. Returns the milliseconds that must not be cut short."""
    lim = lambda v, a, b: int(max(a, min(b, v)))
    for i, (name, words, n) in enumerate(ops):
        last = i == len(ops) - 1
        if name in ("click", "rclick"):
            for _ in range(lim(n[2], 1, 15) if len(n) > 2 else 1): prog.click(*place(n[0], n[1]), "left" if name == "click" else "right")
        elif name == "move": prog.hold((), lim(n[2], 50, 3000) if len(n) > 2 else 100, place(n[0], n[1]))
        elif name == "drag": prog.drag(place(n[0], n[1]), place(n[2], n[3]), lim(n[4], 100, 2000) if len(n) > 4 else 300)
        elif name == "wait": prog.hold((), lim(n[0], 50, 3000))
        elif name == "type":
            for c in words:
                if key(c) or c == " ": prog.tap("Space" if c == " " else key(c), 50, 50)
        else:
            parts = [q for w in words for q in w.split("+") if q]; keys = [k for k in map(key, parts) if k and k not in avoid]; button = next((MOUSE[q.lower()] for q in parts if q.lower() in MOUSE), None); at = None
            if name == "tap":
                if keys:
                    for _ in range(lim(n[0], 1, 12) if n else 1): prog.hold(keys, 100).hold((), 100)
                continue
            if len(n) >= 2: at, n = place(n[0], n[1]), n[2:]
            if keys or button:
                if n or not last: prog.hold(keys, lim(n[0], 50, 3000) if n else 300, at, button)
                else: must = prog.ms; prog.hold(keys, TAIL, at, button); return min(must + 200, LONGEST)      # goes on until the next answer
    return min(prog.ms, LONGEST)

# ---- what the model is shown -------------------------------------------------------------------------------------------------------------
def playfield(img):
    """Many games draw a small board in the middle of a plain page. Returns that part as (x, y, w, h), or None for the whole picture."""
    H, W = img.shape[:2]; edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.int16); bg = np.median(edge, 0)
    if (np.abs(edge - bg).max(1) < 14).mean() < .97: return None
    on = (np.abs(img[::2, ::2].astype(np.int16) - bg).max(2) > 14); cols, rows = np.flatnonzero(on.mean(0) > .004), np.flatnonzero(on.mean(1) > .004)
    if len(cols) < 2 or len(rows) < 2: return None
    m = .01 * W; x0, y0, x1, y1 = max(0, 2 * cols[0] - m), max(0, 2 * rows[0] - m), min(W, 2 * cols[-1] + 2 + m), min(H, 2 * rows[-1] + 2 + m)
    return (x0, y0, x1 - x0, y1 - y0) if (x1 - x0) * (y1 - y0) < .85 * W * H and x1 - x0 > .25 * W and y1 - y0 > .25 * H else None

def show(jpeg, box, side=1024):
    """The picture as the model sees it: the playfield only, with faint numbered lines so that it can name places."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if box: x, y, w, h = (int(v) for v in box); img = img[y:y + h, x:x + w]
    k = side / max(img.shape[:2]); k = min(k, 3.0); img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR); H, W = img.shape[:2]; lines = img.copy()
    for v in range(100, 1000, 100): x, y = round(v * W / 1000), round(v * H / 1000); cv2.line(lines, (x, 0), (x, H), (255, 0, 255), 1); cv2.line(lines, (0, y), (W, y), (255, 0, 255), 1)
    img = cv2.addWeighted(lines, .2, img, .8, 0)
    for v in range(100, 1000, 100):
        for p in ((round(v * W / 1000) + 2, 11), (2, round(v * H / 1000) + 11)): cv2.putText(img, str(v), p, 0, .36, (0, 0, 0), 3); cv2.putText(img, str(v), p, 0, .36, (255, 255, 255), 1)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [1, 88])[1]).decode()}}

ACTOR = f"""You play a browser game you have never seen, from pictures of the screen. It keeps running while you think. The score is the best value reached in ten minutes; doing nothing earns nothing.

{HELP}

Follow the brief and your coach's notes. On a title, menu, pause or game over page, get back into play: click its button or press the key it names. Aim at the middle of things. If your last commands changed nothing, do something else. In fast games send short programs of 300 to 800 ms and end with a hold without MS: it lasts until your next answer. In games of single steps use tap.
Answer with one line of commands and nothing else."""
COACH = f"""You coach a player of a browser game neither of you has seen before. You get pictures of the last seconds, the newest last, the brief, your earlier notes, and what the last commands changed. Work out the rules and how to earn more. The score is the best value reached in ten minutes, so after a loss start again at once.

{HELP}

What tends to work: in clicking and shop games click the main thing fast and buy whatever can be paid for, but never reset. In puzzles find the rule first, make moves that bring you closer, and never repeat a move that did nothing. In shooters keep moving and keep firing. In races hold the gas and follow the road. In platform games head for the goal and jump gaps. Read any text on the screen and do what it asks. If a life was lost, say why in LEARNED.
MODE is "live" if the game moves by itself or needs many quick moves, and "turns" if nothing happens until we act and every move counts. In turns only your ACT is played, once, before you are asked again.

Answer in exactly these lines:
SCREEN: what is on the screen now
SCORE: the score, money or level it shows, or ?
LEARNED: the rules found so far, and what the last commands did
PLAN: what to do for the next half minute, with places and keys
MODE: live or turns
ACT: one line of commands to play now"""

class Pilot:
    """Plays from the model's answers, and decides when the model plays and when the skill does."""
    LINKS = {}                                                     # one connection for all games: threads must not pile up
    def __init__(self, a):
        w = address(); self.a = a; self.game = object()
        if w and w["url"] not in self.LINKS: self.LINKS[w["url"]] = Link(w)
        self.link = self.LINKS[w["url"]] if w else None
        self.notes, self.mode, self.log, self.old, self.scores = {}, "live", [], [], []; self.coached = self.until = self.must = self.moved = -99.0; self.move = None; self.box, self.boxed = None, 0; self.ran = None; self.alive = -9.0; self.big = 0.0; self.why = ""; self.mistakes = 0
        self.who, self.since, self.time, self.won, self.seen, self.quiet = None, 0.0, {"skill": 0.0, "model": 0.0}, {"skill": 0.0, "model": 0.0}, 0, 0.0; self.last = None; self.waiting = 0.0

    # ---- who plays ----------------------------------------------------------------------------------------------------------------------
    def points(self):
        """Points won so far, if the score can be read off the screen. None if it cannot."""
        b = getattr(self.a, "board", None); return None if b is None or getattr(b, "mine", None) is None or getattr(b.mine, "label", 0) < 1 else b.points
    def rate(self, w): return self.won[w] / max(10.0, self.time[w])
    def leads(self, t):
        """Is it the model's turn? A sure skill keeps the game while it earns. Otherwise both play in turn, and the better one gets most of the time."""
        dt = 0.0 if self.last is None else min(.6, t - self.last); self.last = t; got = self.points(); sure = self.a.brief.kind in SURE; self.who = self.who or ("skill" if sure else "model")
        self.time[self.who] += dt
        if got is None: self.who = "skill" if sure else "model"; return self.who == "model"        # no score to go by
        gain = max(0, got - self.seen); self.seen = got; self.won[self.who] += gain; self.quiet = 0.0 if gain else self.quiet + dt; self.since += dt; other = "model" if self.who == "skill" else "skill"
        tried = min(self.time.values()) > .8 * TURN
        if sure and self.who == "skill" and not tried: change = self.quiet > DRY
        elif not tried: change = self.since > TURN
        else: change = self.rate(other) > 1.1 * self.rate(self.who) or self.quiet > 2 * DRY and self.since > TURN
        if change and self.since > 20: self.who = other; self.since = self.quiet = 0.0; self.until = self.must = -99.0; self.move = None
        return self.who == "model"

    # ---- every reply --------------------------------------------------------------------------------------------------------------------
    def step(self, jpeg, t):
        """(True, program or None) when the model has the game, (False, None) when the skill should play."""
        if self.link is None: return False, None
        lead = self.leads(t); e = self.a.eye
        if not self.link.up or not lead: self.ran = None; return False, None
        if self.ran: self.ran[2] = max(self.ran[2], e.change)
        if not self.old or t - self.old[-1][0] > .9: self.old = [q for q in self.old if q[0] > t - 9] + [(t, jpeg)]
        if self.boxed < 40 and t * 5 % 5 < 1: self.boxed += 1; b = playfield(e.full); self.box = b if self.boxed == 1 else None if b is None or self.box is None else (min(b[0], self.box[0]), min(b[1], self.box[1]), max(b[0] + b[2], self.box[0] + self.box[2]) - min(b[0], self.box[0]), max(b[1] + b[3], self.box[1] + self.box[3]) - min(b[1], self.box[1]))
        self.moved = t if e.news > .0004 else self.moved; self.listen(t); self.call_coach(jpeg, t); wait = self.mode == "turns" and t - self.coached < TURN_OLD + 10
        if self.move:                                                      # a new program: play it from its start
            ops, self.move = self.move, None; p = self.a.prog(); box = self.view(); must = compile(ops, p, lambda x, y: (box[0] + min(999, max(0, x)) * box[2] / 1000, box[1] + min(999, max(0, y)) * box[3] / 1000), self.a.brief.avoid)
            if p.steps: self.until, self.must = t + .2 + p.ms / 1000, t + .2 + must / 1000; p.free = True; self.note(ops, t); self.waiting = 0.0; self.alive = t; return True, p
        if wait: self.alive = t; self.why = "waiting for the coach's move"; return True, None        # nothing else may touch the game
        if self.link.free("act") and t > self.must - .5: self.link.ask("act", (self.game, "act", t), lambda: self.actor_question(jpeg, t))
        if t < self.until - .2: self.why = "playing on"; return True, None
        self.waiting += e.dt; return self.waiting < .5, None                # no answer yet: the skill fills in
    def view(self): return self.box or (0, 0, self.a.eye.W, self.a.eye.H)
    def listen(self, t):
        got = self.link.answer("act")
        if got and got[0][0] is self.game and self.mode == "live":
            ops = understand(got[1]); self.mistakes += not ops
            if ops and t - got[0][2] < ACT_OLD and t > self.must - .25: self.move = ops; self.why = f"model: {got[1].splitlines()[0][:60]}"
        got = self.link.answer("coach")
        if got and got[0][0] is self.game and got[1]:
            f = {m[1].upper(): m[2].strip()[:500] for m in re.finditer(r"(?im)^\W*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT)\W*:\s*(.*)$", got[1])}
            if not f: self.mistakes += 1; return
            self.notes = {**self.notes, **{k: v for k, v in f.items() if v}}; ops = understand(f.get("ACT", "")); self.mode = "turns" if f.get("MODE", "").lower().startswith("turn") and ops else "live"
            if f.get("SCORE", "?") != "?": self.scores = self.scores[-5:] + [f"{got[0][2]:.0f}s: {f['SCORE'][:20]}"]
            if self.mode == "turns" and t - got[0][2] < TURN_OLD: self.move = ops; self.until = self.must = -99.0; self.why = f"coach's move: {f['ACT'][:50]}"
    def note(self, ops, t):
        if self.ran: self.log = self.log[-7:] + [self.ran]
        self.ran = [t, "; ".join(" ".join([o[0], *([o[1]] if isinstance(o[1], str) else o[1]), *(f"{v:g}" for v in o[2])]) for o in ops)[:120], 0.0]

    # ---- questions ------------------------------------------------------------------------------------------------------------------------
    def brief(self, t):
        b = self.a.brief; keys = ", ".join(f"{d} is {k}" for d, k in b.dirs.items()); return f"Brief: {b.text}" + (f"\nKeys we found in it: {keys}" if keys else "") + f"\nPlayed {t:.0f} s, {max(0, self.a.length - t):.0f} s left."
    def past(self):
        rows = [f"  {q[0]:.0f}s: {q[1]} -> {'nothing changed' if q[2] < .0005 else f'{100 * q[2]:.1f}% of the picture changed'}" for q in self.log[-6:]]; return "Last commands:\n" + "\n".join(rows) if rows else "No commands yet."
    def actor_question(self, jpeg, t):
        notes = "\n".join(f"{k}: {self.notes[k]}" for k in ("SCREEN", "LEARNED", "PLAN") if k in self.notes)
        text = "\n".join(q for q in (self.brief(t), "Notes from your coach:\n" + notes if notes else "", self.past(), "The picture is now. Your commands:") if q)
        return dict(messages=[{"role": "system", "content": ACTOR}, {"role": "user", "content": [show(jpeg, self.box), {"type": "text", "text": text}]}], temperature=0, max_tokens=60, stop=["\n"], chat_template_kwargs={"enable_thinking": False})
    def call_coach(self, jpeg, t):
        """Regularly, soon after the picture changed completely, and in turns as soon as the last move has played out."""
        since = t - self.coached; self.big = max(self.big, self.a.eye.change)
        due = t > self.until + SETTLE and (t - self.moved > .5 or since > 6) and not self.move if self.mode == "turns" else since > COACH_EVERY or since > COACH_GAP and (self.big > .5 or self.stuck())
        if not due or not self.link.free("coach"): return
        self.coached = t; self.big = 0.0; e = self.a.eye; seen = self.old[:1] + self.old[-3:-2] + [(t, jpeg)]; seen = [q for i, q in enumerate(seen) if i == len(seen) - 1 or q[0] < t - .5 and q not in seen[:i]]; box, k = self.view(), 1000
        things = [f"{o.w * k / box[2]:.0f}x{o.h * k / box[3]:.0f} at {(o.x - box[0]) * k / box[2]:.0f},{(o.y - box[1]) * k / box[3]:.0f}" + (f" moving {o.vx * k / box[2]:.0f},{o.vy * k / box[3]:.0f} a second" if o.age and abs(o.vx) + abs(o.vy) > 9 else "") for o in e.track()[:9]]
        text = "\n".join(q for q in (self.brief(t), "Your last notes:\n" + "\n".join(f"{k}: {v}" for k, v in self.notes.items()) if self.notes else "", "Scores you read: " + ", ".join(self.scores) if self.scores else "", self.past(), "Things found by a simple program (width x height at x,y): " + "; ".join(things) if things else "", f"Pictures from {', '.join(f'{t - q[0]:.0f} s ago' for q in seen[:-1]) + ' and ' if len(seen) > 1 else ''}now."))
        make = lambda: dict(messages=[{"role": "system", "content": COACH}, {"role": "user", "content": [show(q[1], self.box) for q in seen] + [{"type": "text", "text": text}]}], temperature=.6, top_p=.95, max_tokens=2600, chat_template_kwargs={"enable_thinking": True})
        self.link.ask("coach", (self.game, "coach", t), make)
    def stuck(self): return len(self.log) > 3 and all(q[2] < .0005 for q in self.log[-4:])
