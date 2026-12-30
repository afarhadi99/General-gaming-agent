"""Second session on Kaggle's GPU: the two models the organisers recommend, side by side. python gpu_choice_test.py

  a  which pair fits on the card together, how much memory it takes, how long until both answer (a submission gets 15 minutes)
  b  how fast they answer, alone and at the same time       c  which skill fits a brief: Drex, Gemma, our own reader
  d  what page is this: Drex, Gemma, our own code           e  which action next: does Drex beat chance?

For c, d and e it also prints how often an answer is right when its probability is high: the limits in harness/ are to come from these tables.
It ends by itself: after LONGEST minutes at the latest, at once on the wrong card, and if the first pair is not up after SERVER minutes."""
import base64, collections, json, os, random, re, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import gpu_test as g
from gpu_test import HERE, OUT, RESULTS, keep, left, say, spread, table
PRETEND = os.environ.get("PRETEND", os.environ.get("NO_GPU_CHECK", "")) not in ("", "0"); MANY = int(os.environ.get("BRIEFS", 999)); REPEAT = int(os.environ.get("REPEAT", 10)); running = {}
PAIRS = [(("drex", 8101), ("gemma-12b", 8102)), (("drex", 8101), ("gemma-31b-4bit", 8103)), (("drex-8bit", 8104), ("gemma-31b", 8105))]
CUT = (.5, .6, .7, .8, .9, .95); WHO = "drex"          # gpu_test.py puts the same questions to its own model: it changes WHO and passes itself in the place of a port
says_how_sure = lambda who: getattr(who, "sure", True)

def ask(port, path, body, wait=60):
    """(the answer or None, seconds)"""
    t = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=wait) as r: return json.loads(r.read()), time.time() - t
    except Exception as e: RESULTS.setdefault("failures", []).append(f"{path} {type(e).__name__}: {e}"[:150]); return None, time.time() - t
def choose(port, state, instructions, options, jpegs=()):
    if hasattr(port, "choose"): return port.choose(state, instructions, options, jpegs)
    d, s = ask(port, "/choose", dict(state=state, instructions=instructions, options=options, images=[base64.b64encode(j).decode() for j in jpegs])); p = (d or {}).get("probabilities") or {}; k = max(p, key=p.get, default=None); return k, p.get(k, 0.0), s
def write(port, system, content, limit):
    if hasattr(port, "write"): return port.write(system, content, limit)
    d, s = ask(port, "/v1/chat/completions", dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": content}], temperature=0, max_tokens=limit)); return ((d or {}).get("choices") or [{}])[0].get("message", {}).get("content") or "", s
def smaller(jpeg, side):
    import cv2, numpy as np
    i = cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1); k = side / max(i.shape[:2]); return cv2.imencode(".jpg", cv2.resize(i, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR), [1, 90])[1].tobytes()
def memory():
    try: return round(int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=30).stdout.split()[0]) / 1024, 1)
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired): return "?"

# ---- a: starting and stopping ------------------------------------------------------------------------------------------------------------
def start(which, port):
    if which not in running: running[which] = (subprocess.Popen([sys.executable, str(HERE / "decision_server.py"), which, str(port), *(["--pretend"] if PRETEND else [])], stdout=open(OUT / f"{which}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True), port, time.time())
def stop(which):
    if which in running:
        p = running.pop(which)[0]
        try: os.killpg(p.pid, signal.SIGKILL); p.wait(20)
        except (OSError, subprocess.TimeoutExpired): pass
def up(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r: return r.status == 200
    except Exception: return False
def pair(ps, limit):
    """Starts what is missing of a pair, both at once. Returns whether both answer."""
    for q in [q for q in running if q not in [w for w, _ in ps]]: stop(q)
    time.sleep(0 if PRETEND else 5); t = time.time(); [start(*q) for q in ps]; new = [w for w, _ in ps if running[w][2] >= t - .1]; ready = {}
    while len(ready) < len(ps):
        for w, port in ps:
            if w not in ready and up(port): ready[w] = time.time() - t
            elif w not in ready and running[w][0].poll() is not None: say(f"{w} did not load. Its last words:"); print((OUT / f"{w}.log").read_text()[-2500:], flush=True); return row(ps, "no: " + w, "-")
        if time.time() - t > limit: return row(ps, "no: too slow", "-")
        time.sleep(1)
    row(ps, "yes", f"{max(ready.values()) / 60:.1f} ({', '.join(new) or 'both were up'})"); return True
rows_a = []
def row(ps, fits, minutes): rows_a.append([" + ".join(w for w, _ in ps), fits, memory(), minutes]); keep("a pairs", rows_a); say("A. pair", *rows_a[-1]); return False

# ---- b: speed ------------------------------------------------------------------------------------------------------------------------------
def b_speed(drex, gemma, name, dname="drex"):
    import adviser
    pages = sorted((HERE / "pages").glob("*.jpg")); pic = {s: smaller(pages[0].read_bytes(), s) for s in (448, 768)}; rows = []; brief = [{"type": "text", "text": "Brief: Walk the maze and eat the dots. Score is dots eaten. Arrow keys steer, Enter starts, P pauses."}]; page = lambda: [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(pic[768]).decode()}}, *brief]
    kinds = list(adviser.ABOUT.items()); options = lambda n: dict((kinds + [(f"other {i}", None) for i in range(40)])[:n]); jobs = {"brief": (adviser.reader(set(adviser.ABOUT)), lambda: brief, 170), "page": (adviser.PAGER, page, 70)}
    def drex_times(how):
        for n in (4, 8, 16, 32):
            for s in (None, 448, 768): rows.append([dname, f"{n} options, {f'picture {s}' if s else 'no picture'}", how, *spread([choose(drex, "Walk the maze and eat the dots.", "Which kind of game is this?", options(n), [pic[s]] if s else [])[2] for _ in range(REPEAT) if left() > 60])])
    def gemma_times(how, n):
        for k, (system, content, limit) in jobs.items(): rows.append([name, k, how, *spread([write(gemma, system, content(), limit)[1] for _ in range(n) if left() > 60])])
    if f"{dname} alone" not in RESULTS: drex_times("alone"); keep(f"{dname} alone", True)
    gemma_times("alone", max(2, REPEAT // 2)); stop_it = threading.Event()
    def busy(f):
        while not stop_it.is_set(): f()
    for f, then in ((lambda: write(gemma, jobs["brief"][0], brief, 170), lambda: drex_times(f"while {name} writes")), (lambda: choose(drex, "x", "Which kind of game is this?", options(16), [pic[448]]), lambda: gemma_times(f"while {dname} answers", max(2, REPEAT // 2)))):
        stop_it.clear(); th = threading.Thread(target=busy, args=(f,)); th.start(); then(); stop_it.set(); th.join()
    say("B. seconds until an answer"); table(["who", "question", "how", "asked", "median", "90% under", "slowest"], rows); keep(f"b speed {name}", rows)

def trust(title, answers):
    """How far to trust a probability. answers: (probability, right?) for every question."""
    rows = [[f"{c:.2f}", len(q), f"{len(q) / max(1, len(answers)):.0%}", f"{sum(r for _, r in q) / len(q):.0%}" if q else "-"] for c in (0, *CUT) for q in [[a for a in answers if a[0] >= c]]]; print(f"  {title}: right when its probability is at least ..."); table(["at least", "answers", "share of all", "right"], rows); print(flush=True); keep(title, rows)

# ---- c: which skill fits a brief ---------------------------------------------------------------------------------------------------------------
READER = {}
def c_briefs(drex, gemma, name, parts=("exam", "work")):
    import score_briefs as sb
    from adviser import ABOUT, corrected, form, reader
    from brief import Brief
    new = "drex briefs" not in RESULTS; rows = []; none = {"none": "none of these really fits"}
    for part, step, note in (("exam", 1, "never used to build our reader"), ("work", 9, "our reader was BUILT on these")):
        if part not in parts or part == "work" and not new: continue
        briefs = sb.load(part)[::step][:MANY]; own = [Brief(b[2], b[3]) for b in briefs]; gold = [b[1] for b in briefs]; say(f"C. {part}: {len(briefs)} briefs, {note}"); worth = lambda picks: [sb.worth(k or "unknown", q) for k, q in zip(picks, gold)]
        def line(who, picks, secs=()): v = worth(picks); n = max(1, len(v)); rows.append([part, who, len(v), f"{sum(x == 1 for x in v) / n:.0%}", f"{sum(x >= .7 for x in v) / n:.0%}", f"{sum(x == 0 for x in v) / n:.0%}", f"{sum(v) / n:.3f}", f"{sorted(secs)[len(secs) // 2]:.2f}" if secs else "-"])
        if new:
            line("our reader", [b.kind for b in own])
            for who, options in ((f"{WHO}, our reader's best 8", lambda b: {k: ABOUT[k] for k in list(dict.fromkeys([k for _, o, k, _ in b.ranked if o and k in ABOUT] + b.others))[:8]}), (f"{WHO}, all kinds", lambda b: dict(ABOUT))):
                got = [choose(drex, f"Description: {q[2]}\nControls: {q[3]}", "Several programs can each play one kind of browser game. Which one fits the game described here?", {**options(b), **none}) for q, b in zip(briefs, own) if left() > 900]; picks = [None if k == "none" else k for k, _, _ in got]; line(who, picks, [s for _, _, s in got])
                if part == "exam":
                    ok = worth(picks)
                    if says_how_sure(drex): trust(f"C. {who}", [(p, w >= .7) for (_, p, _), w in zip(got, ok)])
                    for c in (.5, .7, .9) if says_how_sure(drex) else (): line(f"ours, unless {who.split(',')[0]} ({who.split(',')[1].strip()}) is {c:.0%} sure", [k if p >= c else b.kind for k, (_, p, _), b in zip(picks, got, own)])
                    line(f"ours, {who.split(',')[0]} only where ours finds none", [k if b.kind == "unknown" else b.kind for k, b in zip(picks, own)])
        if gemma is None: continue
        end = time.time() + 600; got = []
        for q in briefs:
            if left() < 900 or time.time() > end: break
            got.append(write(gemma, reader(set(ABOUT)), [{"type": "text", "text": f"Brief: {q[2]} {q[3]}"}], 170))
        fs = [form(t) for t, _ in got]; full = [corrected(b, f, True, set(ABOUT))[0] for b, f in zip(own, fs)]; line(f"{name}", [re.sub(r"[^a-z]", "", (f.get("SKILL") or "").lower()) if f.get("SKILL", "").lower().strip() in ABOUT else None for f in fs], [s for _, s in got]); line(f"ours, {name} only where ours finds none", [c.kind if b.kind == "unknown" else b.kind for b, c in zip(own, full)])
        for who, bs in (("our reader", own[:len(full)]), (name, full), (f"ours plus what {name} adds", [corrected(b, f, False, set(ABOUT))[0] for b, f in zip(own, fs)])): bad = [sb.controls_wrong(b, q[4]) for b, q in zip(bs, briefs)]; READER[part, who] = f"{sum(not x for x in bad) / max(1, len(bad)):.0%} of {len(bad)}"
    table(["briefs", "who chooses", "number", "best skill", "best or 2nd", "wrong skill", "value", "seconds"], rows); print("\n  every control right:", "; ".join(f"{p}, {w}: {v}" for (p, w), v in READER.items()), flush=True); keep(f"c briefs {name}", rows); keep("drex briefs", True); keep("c controls", {f"{p} {w}": v for (p, w), v in READER.items()})

# ---- d: what page is this ----------------------------------------------------------------------------------------------------------------------
PAGES = {"playing": "the game is running and can be played", "menu": "a title page or menu, the game has not begun", "over": "the game has ended: game over, a result, or an offer to try again", "waiting": "text or a question that waits for us to click or press a key before the game goes on"}
def d_pages(drex, gemma, name):
    from adviser import PAGER, form
    from brief import Brief
    from vision import Eye
    from watcher import Watcher
    known = json.loads((HERE / "pages/pages.json").read_text())[:MANY]; true = {"game": "playing", "menu": "menu", "end": "over", "story": "waiting"}; new = "drex pages" not in RESULTS; rows = []
    def line(who, said, secs=()): n = len(said); rows.append([who, n, f"{sum((a == 'playing') == (p['page'] == 'game') for a, p in zip(said, known)) / max(1, n):.0%}", f"{sum(a == true[p['page']] for a, p in zip(said, known)) / max(1, n):.0%}", f"{sorted(secs)[len(secs) // 2]:.2f}" if secs else "-"])
    if new:
        ours = []
        for p in known:
            e = Eye(); w = Watcher(Brief(p["brief"], ""), e); b = (HERE / "pages" / p["file"]).read_bytes(); told = None
            for i in range(8): e.see(b, .2 + .2 * i); w.look(.2 + .2 * i, True, True); told = told or w.message() or bool(w.ways())
            ours.append(("over" if any(k[0] in ("GAMEOVER", "YOUDIED", "TIMEISUP", "YOULOSE") for k in w.said) else "menu") if told else "playing")
        line("our code", ours)
        for side in (448, 768):
            got = [choose(drex, f"The game: {p['brief']}", "What does this picture of a browser game show right now?", PAGES, [smaller((HERE / "pages" / p["file"]).read_bytes(), side)]) for p in known if left() > 600]; line(f"{WHO}, picture {side}", [k for k, _, _ in got], [s for _, _, s in got])
            if says_how_sure(drex): trust(f"D. {WHO} {side}, playing or not", [(p, (k == "playing") == (q["page"] == "game")) for (k, p, _), q in zip(got, known)])
    got = [write(gemma, PAGER, [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode((HERE / "pages" / p["file"]).read_bytes()).decode()}}, {"type": "text", "text": f"Brief: {p['brief']}\nThe picture is now."}], 70) for p in known if left() > 600] if gemma is not None else []
    if got: line(name, [{"game": "playing", "menu": "menu", "end": "over", "story": "waiting"}.get(re.sub(r"[^a-z]", "", form(t).get("PAGE", "").lower())[:5].replace("playi", "game"), "?") for t, _ in got], [s for _, s in got]); say("D. what page is this?"); table(["who", "pictures", "playing or not: right", "exactly right", "seconds"], rows); keep(f"d pages {name}", rows); keep("drex pages", True)

# ---- e: which action next -------------------------------------------------------------------------------------------------------------------------
def scenes(n):
    """Two small games drawn here, in many positions, each with the one action that is right."""
    import cv2, numpy as np
    r = random.Random(5); out = {"catch": [], "mole": []}
    for i in range(n):
        im = np.full((600, 800, 3), [int(v) for v in np.random.default_rng(i).integers(20, 90, 3)], np.uint8); x, want = r.randrange(230, 570), ("move left", "move right", "stay")[i % 3]; b = x + {"move left": 1, "move right": -1, "stay": 0}[want] * r.randrange(110, 170)
        cv2.circle(im, (x, r.randrange(80, 420)), 18, (40, 40, 230), -1); cv2.rectangle(im, (b - 50, 540), (b + 50, 566), (90, 190, 240), -1); out["catch"].append((cv2.imencode(".jpg", im)[1].tobytes(), want))
        im = np.full((600, 800, 3), (50, 120, 60), np.uint8); c = r.randrange(16)
        for k in range(16): cv2.ellipse(im, (100 + 200 * (k % 4), 110 + 140 * (k // 4)), (60, 26), 0, 0, 360, (30, 60, 40), -1)
        cv2.circle(im, (100 + 200 * (c % 4), 95 + 140 * (c // 4)), 34, (70, 110, 160), -1); cv2.circle(im, (90 + 200 * (c % 4), 88 + 140 * (c // 4)), 5, (0, 0, 0), -1); cv2.circle(im, (112 + 200 * (c % 4), 88 + 140 * (c // 4)), 5, (0, 0, 0), -1); out["mole"].append((cv2.imencode(".jpg", im)[1].tobytes(), f"hit row {c // 4 + 1}, column {c % 4 + 1}"))
    return out
GAMES = {"catch": ("Catch the falling red apple with the basket at the bottom. Left and right arrows move the basket.", "What should the player do right now?", {"move left": "the apple is to the left of the basket", "move right": "the apple is to the right of the basket", "stay": "the basket is right under the apple"}),
         "mole": ("Hit the mole that looks out of one of the sixteen holes. There are four rows and four columns.", "Where should the player click right now?", {f"hit row {k // 4 + 1}, column {k % 4 + 1}": None for k in range(16)})}
def e_actions(drex):
    rows = []; s = scenes(min(48, max(6, MANY)))
    for k, (state, question, options) in GAMES.items():
        for side in (448, 768):
            got = [(choose(drex, state, question, options, [smaller(j, side)]), want) for j, want in s[k] if left() > 300]; ok = [(p, a == want) for (a, p, _), want in got]; rows.append([k, f"picture {side}", len(options), len(got), f"{1 / len(options):.0%}", f"{sum(q for _, q in ok) / max(1, len(ok)):.0%}", f"{sorted(x[0][2] for x in got)[len(got) // 2]:.2f}" if got else "-"])
        if says_how_sure(drex): trust(f"E. {k}, picture 768", ok)
    say("E. the next action"); table(["game", "asked with", "options", "asked", "chance", "right", "seconds"], rows); keep("e actions", rows)

def end(why):
    say(why); keep("minutes", round((time.time() - g.START) / 60, 1)); [stop(q) for q in list(running)]; sys.stdout.flush(); os._exit(0)

if __name__ == "__main__":
    def guard(): time.sleep(max(1, g.LONGEST - 20)); end("STOPPED: the time is up")
    threading.Thread(target=guard, daemon=True).start()
    if not g.right_card(): end("nothing else can be tested")
    def part(f, *a):
        try: f(*a)
        except Exception: import traceback; say(f"{f.__name__} failed:"); traceback.print_exc()
        print(flush=True)
    a, b = PAIRS[0]
    if not pair(PAIRS[0], g.SERVER):                                            # perhaps only one of the two is to blame: Drex alone is still worth knowing
        if not (a[0] in running and up(a[1])): end("Drex did not come up: nothing else can be tested")
    for i, ps in enumerate(PAIRS):
        need = 0 if i == 0 else 1500 if i == 1 else 900
        if left() < need: say("no time left for", " + ".join(w for w, _ in ps)); break
        if i and not pair(ps, min(g.SERVER, left() - 600)): continue
        (dn, dp), (gn, gp) = ps
        if gn in running: part(b_speed, dp, gp, gn, dn)
        if i < 2 and gn in running: part(c_briefs, dp, gp, gn); part(d_pages, dp, gp, gn)
        if i == 0: part(e_actions, dp)
    say("A. which pairs fit"); table(["pair", "fits", "GB in use", "minutes until both answer"], rows_a)
    if RESULTS.get("failures"): print("failed questions:", len(RESULTS["failures"]), collections.Counter(RESULTS["failures"]).most_common(3))
    end("done")
