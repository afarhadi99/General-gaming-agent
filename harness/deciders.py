"""Puts a choice between a few named options to a decision model, in the background. Nobody waits for it, and our own answer is the default.

    d = Deciders()                                                  # one for the whole run
    d.new_game()                                                    # forgets what was asked in the last game
    d.ask("page", state, instructions, {"menu": "a page with buttons", "playing": None}, jpeg)   # True if it was sent
    d.better("page", ours)                                          # the model's answer if it is fresh and sure enough, otherwise ours

The model is reached at CHOOSE_URL, or at "choose" in model.json beside this file (submit/decision_server.py answers there). Without an address nothing happens.
An answer counts only within LIMITS. These come from measurements (submit/gpu_choice_test.py prints how often an answer is right at each probability, and how
long it takes). None means not measured yet: the answer can be looked at with answer(), but better() never uses it."""
import base64, json, math, os, queue, threading, time, urllib.request
from pathlib import Path

LIMITS = {"skill": (.70, 300.0), "page": (.70, 1.0), "act": None}               # name: (least probability, greatest age in seconds)
GIVE_UP = {"act": 2.0}                                              # seconds until a question is dropped; 10 for the others

def address():
    if os.environ.get("CHOOSE_URL"): return os.environ["CHOOSE_URL"].rstrip("/")
    try: return str(json.loads(Path(__file__).with_name("model.json").read_text())["choose"]).rstrip("/")
    except (OSError, ValueError, KeyError, TypeError): return None

class Line:
    """One kind of question with its own thread, so that a slow one does not hold up another."""
    def __init__(s): s.jobs, s.busy, s.done = queue.Queue(1), False, None

class Deciders:
    def __init__(s, url=None, limits=None):
        s.url, s.limits, s.game, s.up, s.fails = url or address(), LIMITS if limits is None else limits, 0, False, 0; s.lock = threading.Lock(); s.lines = {}
        s.stats = dict(asked=0, answered=0, failed=0, used=0)
        if s.url: threading.Thread(target=s.knock, daemon=True).start()
    def knock(s):
        """Is the server there? It answers 503 while it loads. After three failures in a row it is left alone for a while."""
        wait = 1.0
        while True:
            if not s.up:
                try:
                    with urllib.request.urlopen(s.url + "/v1/models", timeout=3) as r: ok = r.status == 200
                except Exception: ok = False
                if ok: s.warm(); wait = min(30.0, wait * 2) if s.fails >= 3 else 1.0; s.fails = 0; s.up = True
                else: wait = min(10.0, wait * 1.3)
            time.sleep(wait)
    def warm(s):
        """The very first picture takes the model seconds. Better now than in the middle of a game."""
        try:
            import cv2, numpy as np
            body = dict(state="A test.", instructions="Is this a test?", options={"yes": None, "no": None}, images=[base64.b64encode(cv2.imencode(".jpg", np.full((280, 448, 3), 90, np.uint8))[1].tobytes()).decode()])
            urllib.request.urlopen(urllib.request.Request(s.url + "/choose", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=30).read()
        except Exception: pass                                      # it will show again with the first real question
    def new_game(s):
        with s.lock:
            s.game += 1
            for l in s.lines.values(): l.done = None
    def ask(s, name, state, instructions, options, jpeg=None):
        """jpeg: the picture's bytes, or a function that makes them, which then runs on the other thread. A new question throws away an answer nobody fetched."""
        if not s.url or not s.up or len(options) < 2: return False
        with s.lock:
            l = s.lines.get(name)
            if l is None: l = s.lines[name] = Line(); threading.Thread(target=s.work, args=(name, l), daemon=True).start()
            if l.busy: return False
            l.busy, l.done = True, None; l.jobs.put_nowait((s.game, time.monotonic(), state, instructions, dict(options), jpeg)); s.stats["asked"] += 1; return True
    def work(s, name, l):
        while True:
            game, t, state, instructions, options, jpeg = l.jobs.get(); out = None
            try:
                pic = jpeg() if callable(jpeg) else jpeg
                body = dict(state=state, instructions=instructions, options=options, images=[base64.b64encode(pic).decode()] if pic else [])
                q = urllib.request.Request(s.url + "/choose", json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(q, timeout=GIVE_UP.get(name, 10)) as r: p = json.loads(r.read())["probabilities"]
                p = {k: float(v) for k, v in p.items() if k in options}
                if not p or not all(math.isfinite(v) and 0 <= v <= 1.001 for v in p.values()): raise ValueError("no usable probabilities")
                best = max(p, key=p.get); out = (best, p[best], t)
            except Exception as e: error = f"{type(e).__name__}: {e}"[:120]
            with s.lock:
                if out: s.fails = 0; s.stats["answered"] += 1
                else:
                    s.fails += 1; s.stats["failed"] += 1; s.stats["error"] = error
                    if s.fails >= 3: s.up = False
                if game == s.game: l.done = out                     # an answer about the last game is of no use
                l.busy = False
    def answer(s, name):
        """(option, probability, seconds since it was asked), once. None if there is nothing."""
        with s.lock:
            l = s.lines.get(name)
            if l is None or l.done is None: return None
            (o, p, t), l.done = l.done, None; return o, p, time.monotonic() - t
    def better(s, name, ours):
        got, limit = s.answer(name), s.limits.get(name)
        if not got or not limit or got[1] < limit[0] or got[2] > limit[1]: return ours
        s.stats["used"] += 1; return got[0]
