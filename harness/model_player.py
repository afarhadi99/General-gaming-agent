"""A vision model behind the skills, for games nobody wrote a skill for.

Two helpers share one model, reached over the OpenAI chat format at MODEL_URL (or the address in model.json beside this file):
  the actor   looks at the newest picture and answers with one line of commands, a few tenths of a second later
  the coach   looks at the last seconds, thinks for several seconds, and writes the notes the actor plays by. In games that wait for us
              ("turns") the coach makes the moves itself
Both work on their own threads, so a reply to the game never waits for them. Between answers the last program runs on, or the skill plays.
Switches in params.json, each off until it has been measured:
  qwen_lead     "unknown": it starts where our skills are weak. "all": it starts everywhere except in the kinds of OURS
  qwen_talk     the coach keeps one conversation for the whole game          qwen_before   after a loss or a sudden change it also sees what came just before
  qwen_duds     both are told what did nothing on this very screen           qwen_changes  the coach also gets a picture of what changed since its last one
  qwen_mouse    the coach makes the moves itself only if its move is made with the mouse; with keys, many quick moves win
  qwen_eyes     the coach gets colours as numbers and what its program's searches found, and a broken program goes back to it at once
  qwen_lesson   after a loss it writes one line, cause and change; the last three stay in both prompts
  qwen_tactics  1: short rules for this way of playing (tactics.py)          qwen_calm     no blind clicks of ours on a page that moves (agent.py)
                2: rules for this kind of game instead, and one line for the time left
  qwen_idle     a program of the coach that says nothing, or earns nothing, gives the game back to the actor, and the coach hears why
  qwen_quick    the next question leaves together with a short move, not one reply later: an answer every .4 s instead of every .6 s
  qwen_whole    where the picture can stand still, a list of commands is played to its end, waits included, and the next picture is taken after it
  qwen_clear    clearer words: how long to hold, when the mouse is of use, what the last command was, how old the notes are. Where the brief
                steers with keys only, commands that just move the pointer are left out
  qwen_fresh    an answer cut off while thinking is finished from those thoughts, without the old answers in view: it copied them. A coach that says
                the same again while nothing is earned forgets the talk, hears what it had tried in vain, and looks again
Whatever is switched on, diary holds what the two said and why a program ended (tests/trace_whole.py writes it down).
Without an address nothing here does anything, and the agent plays exactly as it does without this file.

The idea of a fast actor beside a slow coach, the command line and the turns mode come from public Kaggle notebooks (see
THIRD_PARTY_NOTICES.md). The code is our own."""
import base64, difflib, json, os, queue, re, threading, time, urllib.request
from pathlib import Path
import cv2, numpy as np
import autopilot, finder, skills, tactics

# Who plays is decided in coach.py. LEAD: kinds of game where the model starts. TRIAL: our own skill starts, and if we can read the score the
# model gets an equal turn, after which points decide. In every other kind the model is a guest, asked in only when our skill earns nothing.
LEAD = {"unknown", "wander", "aim", "defense"}
OURS = {"dogfight", "crawl", "command", "follow"}     # with qwen_lead "all": the kinds where our skill is known to be better
TRIAL = {"race", "platform", "launch", "lanes", "dungeon", "fight", "shooter"}
ACT_OLD, TURN_OLD = 1.6, 40.0                      # an answer about a picture older than this many game seconds is thrown away
COACH_EVERY, COACH_GAP, SETTLE, COACH_FLY, RENEW, BROKEN, FORGIVE = 15.0, 6.0, .8, 8.0, 75.0, 3, 90.0     # seconds between two visits of the coach, at least, and how long to let a move play out
TALK, KEPT = 22000, 3                              # the coach's conversation: about so many tokens at most, and how many exchanges are left after a cut. The server holds 32,768 with the answer
IDLE, BLIND, WAKE = 2.5, 15, .4                     # a program: seconds it may find nothing before the player helps out, mistakes in a row before it is dropped, and how long a pause lasts at least
LONGEST, TAIL = 1500, 1600                         # ms: the longest program that is played to its end, and how long an open hold lasts
WHOLE, CALM = 4000, 20.0                           # ms: the same where the picture can stand still, and for how many seconds we trust that it can
SILENT, SPEECHLESS, BARREN = 1.6, 6.0, 20.0        # seconds a program may say nothing until the actor plays meanwhile, until it is paused, and that it may earn nothing where the score can be read

def address():
    """Where the model is, or None."""
    if os.environ.get("MODEL_URL"): return dict(url=os.environ["MODEL_URL"].rstrip("/"), name=os.environ.get("MODEL_NAME", "model"))
    f = Path(__file__).with_name("model.json")
    try: d = json.loads(f.read_text()); return dict(url=d["url"].rstrip("/"), name=d.get("name", "model"))
    except (OSError, ValueError, KeyError, AttributeError, TypeError): return None

class Link:
    """Asks the model in the background: one question at a time for each of actor, coach and adviser (adviser.py). Never raises and never waits."""
    def __init__(self, where):
        self.where, self.up, self.fails, self.stats = where, False, 0, dict(asked=0, answered=0, failed=0, seconds=0.0); self.times = {k: [] for k in ("act", "coach", "read")}; self.jobs = {k: queue.Queue(1) for k in ("act", "coach", "read")}; self.busy = {k: None for k in self.jobs}; self.done = {k: None for k in self.jobs}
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
        """make() prepares the pictures on the worker's thread, because that takes a few milliseconds. The words are ready by then."""
        if not self.free(kind): return False
        self.busy[kind] = tag; self.done[kind] = None; self.jobs[kind].put((tag, make)); return True
    def answer(self, kind):
        """(tag, text) once, when an answer has come. The text is empty if the question failed."""
        out = self.done[kind]
        if out is not None: self.done[kind] = None; self.busy[kind] = None
        return out
    def post(self, body, wait):
        """(the answer, the thinking before it)"""
        q = urllib.request.Request(self.where["url"] + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(q, timeout=wait) as r: m = json.loads(r.read())["choices"][0]
        self.broke = m.get("finish_reason") == "length"; m = m["message"]
        text = str(m.get("content") or ""); inside = re.search(r"(?s)<think>(.*?)(</think>|$)", text); return re.sub(r"(?s)<think>.*?(</think>|$)", "", text).strip(), str(m.get("reasoning_content") or (inside[1] if inside else "")).strip()
    def work(self, kind):
        while True:
            tag, make = self.jobs[kind].get(); t = time.time(); text = ""; self.stats["asked"] += 1
            try:
                body = {"model": self.where["name"], **make()}; alone = body.pop("alone", None); text, thought = self.post(body, 60 if kind == "coach" else 8)
                if kind == "coach" and not text:                                    # it thought until its answer was cut off: let it finish from there, without thinking
                    self.stats["cut"] = self.stats.get("cut", 0) + 1
                    if alone: body["messages"] = alone
                    last = body["messages"][-1]["content"]; last[-1] = {"type": "text", "text": last[-1]["text"] + (f"\n\nWhat you have worked out so far (not finished):\n{thought[-6000 if alone else -3000:]}" if thought else "") + "\n\nAnswer now, in exactly the lines asked for."}
                    text = self.post({**body, "temperature": .6 if alone else 0, "max_tokens": 1200, "chat_template_kwargs": {"enable_thinking": False}}, 30)[0]
                elif kind == "coach" and self.broke:                                # its thinking left too little room for the answer, and the program in it stops in the middle
                    self.stats["short"] = self.stats.get("short", 0) + 1; last = body["messages"][-1]["content"]; last[-1] = {"type": "text", "text": last[-1]["text"] + f"\n\nYour answer so far broke off for lack of room:\n{text[-4000:]}\n\nWrite it again, whole and shorter, in exactly the lines asked for."}
                    text = self.post({**body, "temperature": 0, "max_tokens": 1500, "chat_template_kwargs": {"enable_thinking": False}}, 30)[0] or text
                self.fails = 0; self.stats["answered"] += 1; self.stats["seconds"] += time.time() - t; self.times[kind] = self.times[kind][-499:] + [round(time.time() - t, 2)]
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
    line = next((l for l in text.replace("`", " ").replace("*", " ").splitlines() if re.match(r"\s*(?:ACT\s*:)?\s*(?:clicks?|dblclick|rclick|move|aim|drag|tap|press|hold|wait|type)\b", l, re.I)), ""); out = []
    for part in re.sub(r"^\s*ACT\s*:", "", line, flags=re.I).split(";")[:12]:
        w = part.strip().split()
        if not w: continue
        name, rest = w[0].lower(), w[1:]; name = {"clicks": "click", "dblclick": "click", "press": "tap", "aim": "move"}.get(name, name); rest = rest + ["2"] if w[0].lower() == "dblclick" else rest
        if name == "type": out.append([name, " ".join(rest)[:30], []]); continue
        rest = re.sub(r"[(),]", " ", " ".join(rest)); rest = re.sub(r"(?i)(?<=\d)\s*ms\b|(?<=\s)x(?=\d)|(?<=\s\d)x\b|\btimes\b", "", " " + rest).split();      # 400ms, x3, 3x
        nums = [float(q) for q in rest if re.fullmatch(r"-?\d{1,6}(?:\.\d+)?", q)]; words = [q for q in rest if not re.fullmatch(r"-?\d{1,6}(?:\.\d+)?", q)]
        if name == "tap" and not words and nums: words, nums = [rest[0]], nums[1:]                 # "tap 1" is the key 1
        if name == "hold" and not words and nums and len(rest[0]) == 1: words, nums = [rest[0]], nums[1:]
        need = {"click": 2, "rclick": 2, "move": 2, "drag": 4, "wait": 1}.get(name, 0)
        if name in ("click", "rclick", "move", "drag", "wait", "tap", "hold") and len(nums) >= need and (need or words): out.append([name, words, nums])
    if not out:                                                                       # only the name of a key, or "hold" without one
        w = text.strip().strip("`'\".").split()
        if len(w) == 1 and len(w[0]) > 1 and all(key(q) for q in w[0].split("+")): out.append(["hold", w, [300.0]])
        elif re.match(r"(?i)\s*hold\b\W*$", text): out.append(["wait", [], [100.0]])
    return out

NAMED = {"space": "Space", "spacebar": "Space", "space bar": "Space", "enter": "Enter"}
def limits(b):
    """What the brief rules out: (no mouse?, the only keys or None)."""
    low = b.text.lower(); mouse = bool(re.search(r"\bno mouse\b|\bwithout (?:a |the )?mouse\b|\bmouse is(?: not|n't) (?:used|needed)|\bkeyboard only\b|\bonly the keyboard\b", low)) and not re.search(r"\bclick", low)
    m = re.search(r"\bonly (?:the |one key:? ?(?:the )?)?(space ?bar|space|enter)\b|\b(space ?bar|space|enter)\b(?: key)? is the only (?:key|control)", low); k = NAMED.get((m[1] or m[2])) if m else None
    return mouse, {k, *b.start, *(q for g, q in b.again if g == "key")} if k else None
def allowed(ops, rule):
    """The commands without what the brief rules out."""
    mouse, only = rule; out = []
    if not mouse and not only: return ops
    for name, words, n in ops:
        if name in ("tap", "hold"):
            parts = [q for w in words for q in w.split("+") if q]; parts = [q for q in parts if not (mouse and q.lower() in MOUSE) and not (only and key(q) and key(q) not in only)]
            if parts: out.append([name, parts, n if not (mouse and len(n) >= 2 and name == "hold") else n[2:]])
        elif not (mouse and name in ("click", "rclick", "move", "drag")): out.append([name, words, n])
    return out
def keys_only(b):
    """Does the brief steer with keys and give the mouse nothing to do but press buttons?"""
    return bool(b.dirs) and not any(str(k).startswith("@") for k in b.dirs.values()) and not b.point and not re.search(r"\b(?:mouse|pointer|cursor|aim|drag|swipe|touch|finger)", b.text.lower())
def open_hold(ops): return bool(ops) and ops[-1][0] == "hold" and len(ops[-1][2]) in (0, 2)      # it goes on until the next answer
def compile(ops, prog, place, avoid=(), longest=LONGEST):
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
                else: must = prog.ms; prog.hold(keys, TAIL, at, button); return min(must + 200, longest)      # goes on until the next answer
    return min(prog.ms, longest)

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

def changes(old, new, box, side=768):
    """What changed between two pictures, in its colours. Everything else is dark."""
    a, b = (cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in (old, new))
    if a.shape != b.shape: return None
    if box: x, y, w, h = (int(v) for v in box); a, b = a[y:y + h, x:x + w], b[y:y + h, x:x + w]
    k = min(1.0, side / max(b.shape[:2])); a, b = (cv2.resize(q, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for q in (a, b)); m = cv2.dilate((cv2.absdiff(a, b).max(2) > 22).astype(np.uint8), np.ones((5, 5), np.uint8))[..., None]
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", (b * m + (b // 8 + 12) * (1 - m)).astype(np.uint8), [1, 85])[1]).decode()}}
def told(q):
    """One thing we told the coach: its pictures, drawn once and kept, and the words."""
    if "shown" not in q: q["shown"] = [v for v in (show(p[1], q["crop"]) if len(p) == 2 else changes(p[1], p[2], q["crop"]) for p in q["pics"]) if v]
    return [*q["shown"], {"type": "text", "text": q["text"]}]
ACTOR = f"""You play a browser game you have never seen, from pictures of the screen. It keeps running while you think. The score is the best value reached in ten minutes; doing nothing earns nothing.

{HELP}

Follow the brief and your coach's notes. On a title, menu, pause or game over page, get back into play: click its button or press the key it names. Aim at the middle of things. If your last commands changed nothing, do something else. In fast games send short programs of 300 to 800 ms and end with a hold without MS: it lasts until your next answer. In games of single steps use tap.
Answer with one line of commands and nothing else."""
OLD_WAY = "In fast games send short programs of 300 to 800 ms and end with a hold without MS: it lasts until your next answer. In games of single steps use tap."
CLEAR = """In fast games send one or two commands, 600 ms at most: the rest of a long list is played blind. A hold without MS at the end goes on until your next answer, up to 1.6 s: that is for walking, driving or firing on. Where the length of a press decides, as with thrust, flapping, jumping or anything that runs on while a key is down, always give MS, 100 to 300, look at what came of it, and let go in between. In games of single steps use tap; tap KEY N presses it N times, five times a second.
move only moves the mouse pointer. Use mouse commands only if the brief gives the mouse something to do, or to click a button of a page. Press the key that starts the game once, then look before you go on. Words like "tap to restart" that still stand there after you did it, while things move, are decoration: each further click throws the running game away. Play on.
The last line of the list of commands is the one you sent just now: it may still be running. Your coach's notes are some seconds old: where the picture says something else, trust the picture."""
assert OLD_WAY in ACTOR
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
ACT: one line of commands to play now
CODE: none, keep, or a program

{autopilot.GUIDE}"""

OLD_ACT = "ACT: one line of commands to play now"
CLEAR_ACT = "ACT: one line of commands to play now. It is played only in turns. In live write none: the player acts by itself"
CLEAR_COACH = """The player answers every half second, sees one picture, thinks about nothing, and reads only your LEARNED and PLAN. Write orders it can follow: which key, for how many ms, at which sight, and when to let go. "Be careful" helps nobody. If it did the same thing again and again without earning anything, name that thing and say what to do instead.
"""
assert OLD_ACT in COACH and "Answer in exactly these lines:" in COACH
ACTOR_CLEAR, COACH_CLEAR = ACTOR.replace(OLD_WAY, CLEAR), COACH.replace(OLD_ACT, CLEAR_ACT).replace("Answer in exactly these lines:", CLEAR_COACH + "\nAnswer in exactly these lines:")

class Pilot:
    """Plays from the model's answers."""
    LINKS = {}                                                     # one connection for all games: threads must not pile up
    def __init__(self, a):
        w = address(); self.a = a; self.game = object()
        if w and w["url"] not in self.LINKS: self.LINKS[w["url"]] = Link(w)
        self.link = self.LINKS[w["url"]] if w else None
        self.notes, self.mode, self.log, self.old, self.scores = {}, "live", [], [], []; self.coached = self.until = self.must = self.moved = -99.0; self.move = None; self.box, self.boxed = None, 0; self.ran = None; self.alive = -9.0; self.big = 0.0; self.why = ""; self.mistakes = 0
        self.auto, self.auto_on, self.auto_t, self.auto_sent, self.broken, self.said = None, False, -99.0, ("", -9.0), [], ""
        self.who, self.looks, self.resting, self.blind, self.busy, self.began = finder.Finder(a.eye), {}, None, 0, -99.0, -99.0      # which thing we are, what the coach pointed at, and a program that is paused
        self.waiting = 0.0; on = lambda k: bool(a.params.get(k)); self.talks, self.befores, self.dudding = on("qwen_talk"), on("qwen_before"), on("qwen_duds"); self.changing, self.mousing, self.eyes, self.lessoned = on("qwen_changes"), on("qwen_mouse"), on("qwen_eyes"), on("qwen_lesson"); self.rule = limits(a.brief)
        self.seen, self.fell, self.lessons, self.mend, self.mends = None, None, [], False, 0; self.tactics = int(a.params.get("qwen_tactics") or 0); self.hints = {k: tactics.hint(a.brief, k == "act") if self.tactics == 2 else "How such games are played, as a rule:\n" + "\n".join("- " + q for q in tactics.lines(a.brief, k == "act")) if self.tactics else "" for k in ("act", "coach")}
        self.talk, self.saying, self.last, self.before, self.earlier, self.dead, self.at = [], None, None, None, None, [], (None, None)
        self.idling, self.quick, self.wholes, self.clear = on("qwen_idle"), on("qwen_quick"), on("qwen_whole"), on("qwen_clear"); self.freshen, self.echo, self.vain, self.told_last, self.worth = on("qwen_fresh"), 0, [], "", None; self.keyed = self.clear and keys_only(a.brief); self.diary, self.stood, self.look, self.spoke, self.began = [], -99.0, .5, -9.0, -9.0
    def write(self, who, text):
        """For people who want to know what happened. Nothing here reads it."""
        if len(self.diary) < 5000: self.diary.append((round(self.a.eye.t, 1), who, str(text)[:3000]))

    # ---- every reply --------------------------------------------------------------------------------------------------------------------
    def step(self, jpeg, t):
        """(True, program or None), or (False, None) when there is nothing from the model to play."""
        e = self.a.eye
        if self.link is None or not self.link.up: self.ran = None; return False, None
        if self.ran:                                                       # what we do shows up two pictures later: until then a change belongs to the commands before
            q = self.earlier if self.dudding and self.earlier and t < self.ran[0] + .3 else self.ran; q[2] = max(q[2], e.change)
        if self.befores and e.change > .5 and self.last: self.remember(self.last[0], [q for q in self.old if q[0] < self.last[0] - .8][-1:] + [self.last])
        self.last = (t, jpeg)
        if not self.old or t - self.old[-1][0] > .9: self.old = [q for q in self.old if q[0] > t - 9] + [(t, jpeg)]
        if self.boxed < 40 and t * 5 % 5 < 1: self.boxed += 1; b = playfield(e.full); self.box = b if self.boxed == 1 else None if b is None or self.box is None else (min(b[0], self.box[0]), min(b[1], self.box[1]), max(b[0] + b[2], self.box[0] + self.box[2]) - min(b[0], self.box[0]), max(b[1] + b[3], self.box[1] + self.box[3]) - min(b[1], self.box[1]))
        if e.change > .3: self.stood = -99.0                               # another page
        elif e.news <= .00004 and t > .5: self.stood = t                   # the picture can stand still: nothing runs away while we act
        self.moved = t if e.news > .0004 else self.moved; self.listen(t); self.call_coach(jpeg, t); wait = self.mode == "turns" and t - self.coached < TURN_OLD + 10
        if self.a.brief.dirs: self.who.look(finder.pushed(self.a))
        if self.resting is not None: self.wake(t)
        if self.auto_on and not self.move:
            got = self.fly(t)
            if got is not None: return True, got[0]
        if self.move:                                                      # a new program: play it from its start
            ops, self.move = self.move, None; p = self.a.prog(); box = self.view(); calm = t - self.stood < CALM; whole = self.wholes and calm; must = compile(ops, p, lambda x, y: (box[0] + min(999, max(0, x)) * box[2] / 1000, box[1] + min(999, max(0, y)) * box[3] / 1000), self.a.brief.avoid, WHOLE if whole else LONGEST); self.look = .05 if whole and must > 400 else .5
            if p.steps:
                self.until, self.must = t + .2 + p.ms / 1000, t + .2 + must / 1000; p.free = True; self.note(ops, t); self.waiting = 0.0; self.alive = t
                if self.quick and not calm and not wait and must <= 300 and e.change < .5 and self.in_play(ops) and self.link.free("act"): self.link.ask("act", (self.game, "act", t), self.actor_question(jpeg, t))
                return True, p
        if wait: self.alive = t; self.why = "waiting for the coach's move"; return True, None        # nothing else may touch the game
        if self.link.free("act") and t > self.must - self.look: self.link.ask("act", (self.game, "act", t), self.actor_question(jpeg, t))
        if t < self.until - .2: self.why = "playing on"; return True, None
        self.waiting += e.dt; return self.waiting < .5, None                # no answer yet: the skill fills in
    def in_play(self, ops):
        """Only commands for playing: no click, and no key that starts a game. After those we look first."""
        b = self.a.brief; start = {*b.start, *(k for g, k in b.again if g == "key")} - set(b.both); return all(o[0] in ("hold", "tap", "move", "wait") and not any(key(q) in start for w in o[1] for q in w.split("+")) for o in ops)
    def view(self): return self.box or (0, 0, self.a.eye.W, self.a.eye.H)
    def listen(self, t):
        got = self.link.answer("act")
        if got and got[0][0] is self.game and self.mode == "live":
            ops = allowed(understand(got[1]), self.rule); self.mistakes += not ops; self.write("actor", got[1][:200])
            if self.keyed and any(o[0] == "move" for o in ops):
                ops = [o for o in ops if o[0] != "move"]
                if not ops: self.log = self.log[-7:] + [[t, "move", -1.0]]
            if ops and t - got[0][2] < ACT_OLD and t > self.must - .25: self.move = ops; self.why = got[1].splitlines()[0][:60]
        got = self.link.answer("coach")
        if got and got[0][0] is self.game and got[1]:
            self.write("coach", f"(asked at {got[0][2]:.1f}) {got[1]}"); self.heard = got[0][2]
            f = {m[1].upper(): m[2].strip()[:500] for m in re.finditer(r"(?im)^\W*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT|LESSON)\W*:\s*(.*)$", got[1])}
            if not f: self.mistakes += 1; self.saying = None; return
            again = self.freshen and self.echoes(got[1], f.get("ACT", ""))
            if self.talks and self.saying: self.talk.append({**self.saying, "answer": got[1][:3000]}); self.saying = None
            self.notes = {**self.notes, **{k: v for k, v in f.items() if v}}; ops = allowed(understand(f.get("ACT", "")), self.rule); self.mode = "turns" if f.get("MODE", "").lower().startswith("turn") and ops and (not self.mousing or any(o[0] in ("click", "rclick", "drag") for o in ops)) else "live"; lesson = self.notes.pop("LESSON", "")
            if self.lessoned and len(lesson) > 8 and not lesson.lower().startswith("none") and lesson not in self.lessons: self.lessons = self.lessons[-2:] + [lesson[:160]]
            self.take_code(got[1], t) if self.mode == "live" else setattr(self, "auto_on", False)
            if f.get("SCORE", "?") != "?": self.scores = self.scores[-5:] + [f"{got[0][2]:.0f}s: {f['SCORE'][:20]}"]
            if again: self.talk = []
            if again and self.echo == 1 and self.mode == "turns": self.coached = self.until = self.must = -99.0; self.why = "the same move again: looking afresh"      # once. If it still wants that move after a fresh look, it gets it
            elif self.mode == "turns" and t - got[0][2] < TURN_OLD: self.move = ops; self.until = self.must = -99.0; self.why = f"coach's move: {f['ACT'][:50]}"
    def echoes(self, text, act):
        """Is this the last answer over again, though nothing was earned with it? Where the score rises it may say what it likes."""
        w = self.a.watcher; worth = w.mine.v if w.sure else None; now = re.sub(r"\s+", " ", text)[:700]; old, was = self.told_last, self.worth; self.told_last, self.worth = now, worth
        if not old or difflib.SequenceMatcher(None, old, now, autojunk=False).ratio() < .93 or worth is not None and was is not None and worth > was: self.echo = 0; self.vain = []; return False
        self.echo += 1; self.link.stats["echo"] = self.link.stats.get("echo", 0) + 1
        if act and not act.lower().startswith("none") and act[:120] not in self.vain: self.vain = self.vain[-3:] + [act[:120]]
        return True
    def remember(self, t, pics):
        """Keep the last pictures before everything changed, until the coach has seen them."""
        if pics and (self.before is None or t - self.before[0] > 4): self.before = (t, pics)
    coachings = 0; heard = 0.0; same = 0                                      # same: how often the newest commands were sent in a row
    def lost(self):
        """The agent says that the game is over. It notices a second or two after the fact."""
        t = self.a.eye.t; self.who.forget()
        if self.befores: self.remember(t, [q for q in self.old if t - 4 < q[0] < t - 1][-2:])
        if self.lessoned and (self.fell is None or t - self.fell > 4): self.fell = t; self.big = 1.0                # the coach should hear of it soon
    def screen(self):
        """What did nothing on this very screen so far: a list that belongs to it. A screen is known again by how it looks."""
        now = self.a.thumb(); q = next((q for q in self.dead if self.a.alike(now, q[0]) < .02), None)
        if q is None: q = (now, []); self.dead = self.dead[-19:] + [q]
        return q[1]
    def settle(self, ran, at):
        if ran and at is not None and ran[2] < .0005 and ran[1][:60] not in at: at.append(ran[1][:60])
    def duds(self):
        if not self.dudding: return ""
        if self.a.eye.t > self.until + .5: self.settle(self.ran, self.at[1])                 # it has played out, and nothing came of it
        gone = self.screen()[-6:]; last = [q for q in self.log[-4:]]; same = len(last) == 4 and len({q[1] for q in last}) == 1 and max(q[2] for q in last) < .02
        return "\n".join(([f"On this very screen these did nothing: {' | '.join(gone)}"] if gone else []) + (["WARNING: you sent the same commands four times with almost no effect. Do something else."] if same else []))
    def note(self, ops, t):
        if self.dudding:
            self.settle(self.earlier, self.at[0]); self.earlier = self.ran; self.at = (self.at[1], self.screen())      # the lists of the screens on which the last two were sent
        if self.ran: self.log = self.log[-7:] + [self.ran]
        old = self.ran; self.ran = [t, "; ".join(" ".join([o[0], *([o[1]] if isinstance(o[1], str) else o[1]), *(f"{v:g}" for v in o[2])]) for o in ops)[:120], 0.0]; self.same = self.same + 1 if old and old[1] == self.ran[1] else 1

    # ---- the coach's small programs (autopilot.py) -----------------------------------------------------------------------------------------
    def take_code(self, text, t):
        """The coach's CODE: a new program is checked and tried on the picture before us. After a few broken ones we take none for a while."""
        m = re.search(r"(?im)^\W*CODE\W*?:", text)
        if not m: return
        rest = text[m.end():].strip(); word = re.sub(r"[^a-z]", "", rest[:12].lower())
        if self.auto and (word.startswith("keep") or rest.strip("` \n") == self.auto.text): self.spoke, self.began = (self.spoke, self.began) if self.auto_on else (t, t); self.auto_on, self.auto_t, self.resting = True, t, None; return
        if word.startswith("keep"): return                                          # there is none to keep
        self.resting = None
        if not rest or word.startswith("none"): self.auto_on = False; return
        if sum(t - q < FORGIVE for q in self.broken) >= BROKEN: self.auto_on = False; self.said = "not run: three of your programs broke in a short time, so the player plays for now. Write orders for it in PLAN, and a short, simple program a minute from now"; return
        fence = re.search(r"(?s)```[a-z]*\n(.*?)(?:```|$)", rest); code = (fence[1] if fence else rest).strip("\n"); odd = ""
        try:
            new = autopilot.Autopilot(code, self.a.eye, self.canvas(), self)
            try: new.call(t)
            except autopilot.Missing as e: odd = str(e)                            # it may be fine as soon as there is something to see
            new.calls, new.env, new.start, new.sent = 0, {}, None, []; new.text = code.strip("` \n"); self.mends = 0 if not new.warning else self.mends; self.auto, self.auto_on, self.auto_t, self.auto_sent, self.blind, self.busy, self.began = new, True, t, ("", t), 0, -99.0, t; self.said = "accepted" + (f", but {new.warning or odd}" if new.warning or odd else ""); self.spoke = t; self.write("program", self.said + ":\n" + new.text)
            if new.warning and self.eyes and self.mends < 2: self.mend, self.mends = True, self.mends + 1
        except autopilot.Wrong as e: self.crash(e)
    def canvas(self): return self.seen[2] if self.seen else self.view()                     # a program's numbers belong to the picture it was written for, also if we cut out another part later
    def shown(self):
        """The picture the coach drew its boxes on, as small as the eye's, and the part of it that it saw."""
        if not self.seen: return None
        e = self.a.eye; img = cv2.imdecode(np.frombuffer(self.seen[1], np.uint8), cv2.IMREAD_COLOR); return cv2.resize(img, (e.img.shape[1], e.img.shape[0]), interpolation=cv2.INTER_AREA), self.seen[2]
    def drop(self, why, t):
        """A program that runs but brings nothing. It is gone, so that "keep" cannot bring it back, and the coach sees it once more with the reason."""
        self.write("program", why); self.said = f"your program was stopped: {why}. The player plays. Write another one, or none. This was it:\n{self.auto.text}"; self.auto, self.auto_on, self.resting = None, False, None
        if self.mends < 2: self.mend, self.mends = True, self.mends + 1
    def crash(self, e):
        self.write("program", f"dropped: {e}")
        if self.eyes and self.mends < 2: self.mend, self.mends = True, self.mends + 1          # it may repair it at once, but not for ever
        self.broken = self.broken[-9:] + [self.a.eye.t]; self.said = f"your program was dropped: {e}"; self.auto, self.auto_on, self.resting = None, False, None
    def wake(self, t):
        """A program that was paused goes on by itself as soon as the game moves again."""
        e = self.a.eye                                                         # at the first movement: in some games the first second decides
        if self.auto and self.mode == "live" and e.news > .0004 and e.change < .5 and t - self.resting > WAKE: self.auto_on, self.resting, self.auto_sent, self.said, self.began = True, None, ("", t), "accepted", t
    def fly(self, t):
        """One call of the program. (what to play,) or None when it hands back to the actor."""
        e = self.a.eye
        if t - self.auto_t > RENEW: self.auto_on = False; self.said = "your program was paused: you did not renew it"; self.write("program", self.said); return None
        if e.change > .5 or t - max(self.moved, self.began) > 2.5: self.auto_on, self.resting = False, t; self.said = "your program is paused until the game moves again: " + ("the picture changed completely" if e.change > .5 else "nothing moved any more"); self.write("program", self.said); return None
        if t < self.busy - .05: self.alive = t; return (None,)                       # several commands in one line are played to their end
        old, when = self.auto_sent
        try: line = self.auto.call(t); self.blind = 0; self.said = self.said if not self.said.startswith("running, but") else "accepted"
        except autopilot.Missing as err:
            self.blind += 1; self.said = f"running, but {err}"; line = ""
            if self.blind >= BLIND and not any(v[1] for v in self.auto.past.values()): self.blind = 0
            elif self.blind >= BLIND: self.crash(err); return None
        except autopilot.Wrong as err: self.crash(err); return None
        if line.strip().lower() == "done": self.auto_on = False; self.said = "your program said done"; self.write("program", self.said); return None
        if self.idling:
            w = self.a.watcher
            if not line.strip() and open_hold(allowed(understand(old), self.rule)): line = old                                   # "go on as before" means that the key stays down
            self.spoke = t if line.strip() else self.spoke
            if t - self.spoke > SPEECHLESS: self.drop(f"it returned nothing for {SPEECHLESS:.0f} seconds, so nobody played. Perhaps its searches find nothing", t); return None
            if w.sure and not w.doubtful and w.mine and t - w.mine.seen < 4 and t - max(self.began, w.changed) > BARREN: self.drop(f"it earned nothing for {BARREN:.0f} seconds", t); return None
            if t - self.spoke > SILENT: return None                                # it is waiting for something: the actor plays until it speaks again
        if not line.strip() and t - when > IDLE and (not any(self.auto.found.values()) or t - when > 10): self.said = f"running, but it has returned nothing to play for {t - when:.0f} s, so the player plays instead"; return None
        self.alive = t if t - self.moved < 1 else self.alive; self.until = self.must = t; self.why = f"program: {line[:50] or 'as before'}"
        if not line.strip() or line == old and line.startswith("hold") and ";" not in line and t - when < 1.0: return (None,)      # the same hold is still running
        ops = allowed(understand(line), self.rule); p = self.a.prog(); box = self.auto.view
        if not ops: self.crash(autopilot.Wrong(f"not a line of commands: {line[:40]}")); return None
        must = compile(ops, p, lambda x, y: (box[0] + min(999, max(0, x)) * box[2] / 1000, box[1] + min(999, max(0, y)) * box[3] / 1000), self.a.brief.avoid)
        if not p.steps: return (None,)
        if len(ops) > 1 or ops[0][0] in ("drag", "type") or ops[0][0] in ("click", "tap") and p.ms > 200: self.busy = t + (must - (200 if ops[-1][0] == "hold" and p.steps[-1]["duration_ms"] == TAIL else 0)) / 1000
        self.auto_sent = (line, t); p.free = True; self.note(ops, t); return (p,)

    # ---- questions ------------------------------------------------------------------------------------------------------------------------
    def brief(self, t):
        b = self.a.brief; keys = ", ".join(f"{d} is {k}" for d, k in b.dirs.items()); return f"Brief: {b.text}" + (f"\nKeys we found in it: {keys}" if keys else "") + f"\nPlayed {t:.0f} s, {max(0, self.a.length - t):.0f} s left." + self.page()
    def page(self):
        """What our own reader makes of the screen: the score, a game over, and the keys and buttons a page names."""
        w = self.a.watcher; box = self.view(); out = f"\nThe score on the screen reads {w.mine.v}." if w.sure and w.mine.v is not None else ""; said = sorted({k[0] for k in w.said}) if w.page and w.page.t > self.a.eye.t - 1.5 else []
        ways = [f"press {v}" if k == "key" else f"click {(v[0] - box[0]) * 1000 / box[2]:.0f} {(v[1] - box[1]) * 1000 / box[3]:.0f}" for k, v in w.ways()[:4]] if said else []
        return out + (f"\nThe page seems to say: {', '.join(said)[:80].lower()}" if said else "") + (f". It offers: {'; '.join(ways)}" if ways else "")
    def past(self):
        if self.clear:
            say = lambda q: "left out: this game is played with keys" if q[2] < 0 else "nothing changed" if q[2] < .0005 else f"{100 * q[2]:.1f}% of the picture changed"; now = self.a.eye.t; rows = [f"  {q[0]:.1f}s: {q[1]} -> {say(q)}" for q in self.log[-6:]]
            if self.ran: rows.append(f"  {self.ran[0]:.1f}s: {self.ran[1]} -> " + ("sent just now, not in the picture yet" if now - self.ran[0] < .3 else ("still running, " if now < self.until else "") + say(self.ran) + " so far"))
            return f"Commands so far, the newest last. Now it is {now:.1f}s.\n" + "\n".join(rows) + (f"\nYou have sent the last one {self.same} times in a row. If that earned nothing, do something else now." if self.same > 5 else "") if rows else "No commands yet."
        rows = [f"  {q[0]:.0f}s: {q[1]} -> {'nothing changed' if q[2] < .0005 else f'{100 * q[2]:.1f}% of the picture changed'}" for q in self.log[-6:]]; return "Last commands:\n" + "\n".join(rows) if rows else "No commands yet."
    def actor_question(self, jpeg, t):
        notes = "\n".join(f"{k}: {self.notes[k]}" for k in ("SCREEN", "LEARNED", "PLAN")[self.clear:] if k in self.notes); head = f"Notes from your coach, about the game {t - self.heard:.0f} s ago:\n" if self.clear else "Notes from your coach:\n"
        text = "\n".join(q for q in (self.brief(t), head + notes if notes else "", self.past(), self.duds(), self.learnt(), self.hints["act"], self.clock(t, True), "The picture is now. Your commands:") if q)
        box = self.box; return lambda: dict(messages=[{"role": "system", "content": ACTOR_CLEAR if self.clear else ACTOR}, {"role": "user", "content": [show(jpeg, box), {"type": "text", "text": text}]}], temperature=0, max_tokens=60, stop=["\n"], chat_template_kwargs={"enable_thinking": False})
    def call_coach(self, jpeg, t):
        """Regularly, soon after the picture changed completely, and in turns as soon as the last move has played out."""
        since = t - self.coached; self.big = max(self.big, self.a.eye.change)
        every = COACH_FLY if self.auto_on else COACH_EVERY; due = t > self.until + SETTLE and (t - self.moved > .5 or since > 6) and not self.move if self.mode == "turns" else since > every or since > COACH_GAP and (self.big > .5 or self.stuck()) or self.mend and since > 1
        if not due or not self.link.free("coach"): return
        self.coached = t; self.big = 0.0; self.mend = False; e = self.a.eye; seen = self.old[:1] + self.old[-3:-2] + [(t, jpeg)]; seen = [q for i, q in enumerate(seen) if i == len(seen) - 1 or q[0] < t - .5 and q not in seen[:i]]; box, k = self.view(), 1000
        hue = lambda o: f" colour ({', '.join(str(int(v)) for v in o.color[::-1])})" if self.eyes else ""; things = [f"{o.w * k / box[2]:.0f}x{o.h * k / box[3]:.0f} at {(o.x - box[0]) * k / box[2]:.0f},{(o.y - box[1]) * k / box[3]:.0f}" + (f" moving {o.vx * k / box[2]:.0f},{o.vy * k / box[3]:.0f} a second" if o.age and abs(o.vx) + abs(o.vy) > 9 else "") + hue(o) for o in e.track()[:9]]
        talk = self.talked() if self.talks else []; seen = seen[-2:] if talk else seen      # what it saw earlier is in the conversation already
        story = f"The whole picture changed, or the game was lost, {t - self.before[0]:.0f} s ago. The first {len(self.before[1])} pictures are from just before that. Look at them: what went wrong, or what was completed? Put the cause, and how to avoid it, in LEARNED." if self.before and t - self.before[0] < 20 else ""
        text = "\n".join(q for q in (self.brief(t) if not talk else f"Played {t:.0f} s, {max(0, self.a.length - t):.0f} s left." + self.page(), "Your last notes:\n" + "\n".join(f"{k}: {v}" for k, v in self.notes.items() if not (self.freshen and self.echo) or k == "LEARNED") if self.notes and not talk else "", story, "Scores you read: " + ", ".join(self.scores) if self.scores else "", self.past(), self.duds(), self.learnt(), self.hints["coach"] if not talk else "", self.clock(t), f"We lost the game {t - self.fell:.0f} s ago. Add one more line after LEARNED:\nLESSON: the cause; what to do differently" if self.fell is not None else "", self.looked(), "Your program: " + ((self.said.replace("accepted", "running") if self.auto_on else self.said) + "\n" + self.auto.text if self.auto else self.said or "none"), "Things found by a simple program (width x height at x,y): " + "; ".join(things) if things else "", ("Then pictures" if story else "Pictures") + f" from {', '.join(f'{t - q[0]:.0f} s ago' for q in seen[:-1]) + ' and ' if len(seen) > 1 else ''}now."))
        if self.freshen and self.echo: text += "\nYou gave the same answer again, word for word, and nothing was earned with it." + (f" In vain so far: {' | '.join(self.vain)}." if self.vain else "") + " Your notes may be wrong. Trust only the pictures: say what you see now, find what you have not tried, and do that."
        pics = (self.before[1] if story else []) + seen; self.before = self.fell = None
        if self.changing and self.seen and self.seen[0] > t - 60: pics = pics + [(self.seen[0], self.seen[1], jpeg)]; text += f" The last picture is made by a program: in colour what changed since {t - self.seen[0]:.0f} s ago, the rest dark."
        self.seen = (t, jpeg, box); crop = self.box; now = {"pics": pics, "crop": crop, "text": text, "each": int(min(box[2], box[3]) / max(box[2], box[3]) * 1024) + 20};      # each: about the tokens one picture takes, a 32nd of 1024 pixels squared
        self.saying = now if self.talks else None
        # It thinks until it is cut off and then has to answer, at some 140 tokens a second. With 3200 every answer took half a minute, and a game was over before it had a plan.
        think = 3200 if not self.a.params.get("qwen_think") else 600 if not self.coachings else 1800 if story or "We lost the game" in text or self.stuck() else 1200; self.coachings += 1
        base = f"{self.brief(t)}\nWhat you had LEARNED: {self.notes.get('LEARNED', 'nothing yet')}\n{self.hints['coach']}\n"
        make = lambda: dict(messages=[{"role": "system", "content": COACH_CLEAR if self.clear else COACH}, *(m for q in talk for m in ({"role": "user", "content": told(q)}, {"role": "assistant", "content": q["answer"]})), {"role": "user", "content": told(now)}], temperature=.6, top_p=.95, max_tokens=think, chat_template_kwargs={"enable_thinking": True}, **(dict(alone=[{"role": "system", "content": COACH_CLEAR if self.clear else COACH}, {"role": "user", "content": [*told(now)[:-1], {"type": "text", "text": f"{base}{text}"}]}]) if self.freshen and talk else {}))
        self.link.ask("coach", (self.game, "coach", t), make)
    def clock(self, t, few=False): return tactics.clock(self.a.brief, t, self.a.length - t, few) if self.tactics == 2 else ""
    def learnt(self): return "What earlier losses taught us:\n" + "\n".join("- " + q for q in self.lessons) if self.lessons else ""
    def looked(self):
        """What the searches of its program found in the last picture: a search that finds nothing, or the whole background, is a mistake it cannot see by itself."""
        return "What your program's searches found last:\n" + self.auto.report() if self.eyes and self.auto and self.auto.past else ""
    def talked(self):
        """The conversation so far. Too long: only the last exchanges stay, without their pictures, and the brief and the newest notes are told again."""
        size = sum(q["each"] * len(q["pics"]) + (len(q["text"]) + len(q["answer"])) // 3 for q in self.talk)
        if size > TALK:
            self.talk = [{**q, "pics": [], "shown": []} for q in self.talk[-KEPT:]]; first = self.talk[0]; notes = "\n".join(f"{k}: {v}" for k, v in self.notes.items())
            self.talk[0] = {**first, "text": f"{self.brief(self.a.eye.t)}\nEarlier talk was cut. Your notes from it:\n{notes}\n{self.hints['coach']}\n\n{first['text']}"[:9000]}
        return list(self.talk)
    def stuck(self): return len(self.log) > 3 and all(q[2] < .0005 for q in self.log[-4:])

class Model(skills.Skill):
    """The model as one of the skills. While it has nothing to say, the skill for this kind of game fills in."""
    name = "model"
    def __init__(self, a): super().__init__(a); self.pilot = a.pilot; self.filler = a.choose()                      # where no skill fits, that is our general player as it is today
    def step(self):
        mine, p = self.pilot.step(self.a.jpeg, self.eye.t)
        if mine: self.why = self.pilot.why; return p
        p = self.filler.step(); self.why = f"filling in with {self.filler.name}, {getattr(self.filler, 'why', '')}"; return p
    @property
    def stays(self): return self.pilot.link.up
    @property
    def alive(self): return max(self.pilot.alive, getattr(self.filler, "alive", -9.0))
    @property
    def lost_long(self): return not self.stays and getattr(self.filler, "lost_long", False)
    @property
    def resign(self): return not self.stays and bool(getattr(self.filler, "resign", False))      # the filler may be lost, the model is not
    def game_over(self): self.pilot.lost(); getattr(self.filler, "game_over", int)()
    def __getattr__(self, k):                                               # anything else the agent asks a skill about
        if k in ("filler", "pilot") or k.startswith("__"): raise AttributeError(k)
        return getattr(self.filler, k)
