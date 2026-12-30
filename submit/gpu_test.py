"""One short session on Kaggle's GPU that answers what we cannot find out without one, and prints it as small tables: python gpu_test.py

  a  does the model's server start, and how long does it take?       c, d, e  the same questions as gpu_choice_test.py: which skill, what page, which action
  b  how long do its answers take, alone and all at once?            w  does it name a way past menus and end pages?
  g  three minutes of each sample game in the official runner with the model leading: valid commands, late replies, errors
  f  the questions of c, d and e once more with probabilities, if the server gives them

It ends by itself: after LONGEST minutes at the very latest, and at once if the server is not up after SERVER minutes."""
import collections, json, os, random, re, shutil, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; START = time.time(); LONGEST, SERVER = float(os.environ.get("LONGEST", 90)) * 60, float(os.environ.get("SERVER", 20)) * 60; MINUTES = float(os.environ.get("GAME_MINUTES", 3))
SRC = HERE / "harness"; sys.path[:0] = [str(SRC), str(HERE / "tests"), str(HERE / "lab")]; OUT = Path(os.environ.get("OUT", "/kaggle/working")); RESULTS = {}
left = lambda: LONGEST - (time.time() - START)
def say(*a): print(f"[{(time.time() - START) / 60:5.1f} min]", *a, flush=True)
def keep(name, v): RESULTS[name] = v; (OUT / "results.json").write_text(json.dumps(RESULTS, indent=1))
def table(head, rows):
    rows = [[str(c) for c in r] for r in [head, *rows]]; w = [max(len(r[i]) for r in rows) for i in range(len(head))]
    for i, r in enumerate(rows): print("  " + " | ".join(c.ljust(n) for c, n in zip(r, w)) + ("\n  " + "-+-".join("-" * n for n in w) if i == 0 else ""), flush=True)
def spread(ms): s = sorted(ms); return [len(s), *(f"{s[min(len(s) - 1, int(len(s) * q))]:.2f}" for q in (.5, .9)), f"{s[-1]:.2f}"] if s else [0, "-", "-", "-"]

class Model:
    def __init__(s): d = json.loads((SRC / "model.json").read_text()); s.url, s.name = d["url"], d["name"]
    def ask(s, body, wait=60):
        """(text, seconds). An answer that fails counts as empty."""
        t = time.time()
        try:
            q = urllib.request.Request(s.url + "/v1/chat/completions", json.dumps({"model": s.name, **body}).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=wait) as r: c = json.loads(r.read())["choices"][0]
            s.words = (c.get("logprobs") or {}).get("content"); return re.sub(r"(?s)<think>.*?(</think>|$)", "", c["message"].get("content") or "").strip(), time.time() - t
        except Exception as e: RESULTS.setdefault("failures", []).append(f"{type(e).__name__}: {e}"[:150]); return "", time.time() - t

def right_card():
    """The wrong machine would only burn time."""
    if not os.environ.get("NO_GPU_CHECK"):
        try: card = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True, capture_output=True, timeout=60).stdout.strip()
        except (OSError, subprocess.TimeoutExpired): card = ""
        say("graphics card:", card or "none"); keep("card", card)
        if "6000" not in card: say("this is not an RTX Pro 6000: stopping at once"); return False
    return True

def server_log():
    """The server's own log, also copied to the output."""
    f = Path(os.environ.get("MODEL_HOME", "/tmp/sgl-intel")) / "server.log"
    try: text = f.read_text(errors="replace"); (OUT / "server.log").write_text(text[-3_000_000:]); return text
    except OSError as e: return f"no server.log: {e}"

def a_server():
    global server
    if not right_card(): return False
    (SRC / "model.json").unlink(missing_ok=True); log = OUT / "model.log"; server = subprocess.Popen([sys.executable, str(HERE / "model_server.py"), str(SRC)], stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True); t = time.time(); shown = 0
    while not (SRC / "model.json").exists():
        if server.poll() is not None or time.time() - t > SERVER: say("A. THE SERVER DID NOT START. What our starter says:"); print(log.read_text()[-5000:]); print("The last 80 lines of the server itself:\n" + "\n".join(server_log().splitlines()[-80:]), flush=True); keep("server", None); return False
        new = log.read_text().splitlines()
        for l in new[shown:]: print("   ", l[:300], flush=True)
        shown = len(new); time.sleep(1)
    server_log(); keep("server", round(time.time() - t)); say(f"A. the server answers after {time.time() - t:.0f} s"); print("  " + "\n  ".join(log.read_text().strip().splitlines()[-6:]), flush=True); return True

def questions():
    """The questions the player really asks, taken from the player itself while it looks at a few pictures."""
    import cv2, numpy as np
    from agent import Agent
    from gga.protocol import Observation
    import inspect
    got = {}
    class Ear:
        up = True; stats = {}
        def free(s, k): return True
        def ask(s, k, tag, make): got[tag[1]] = make(); return True
        def answer(s, k): return None
    fields = inspect.signature(Observation).parameters; a = Agent(); info = dict(description="Water the flowers and mind the bees. Score is flowers watered.", controls="Press Enter to start. Arrow keys walk, Space waters, R restarts.", remaining_s=600, width=1280, height=800); a.new_game(info)
    ear = Ear(); a.pilot.link = a.adviser.link = ear; a.last_t = 0.0; a.coach.invite()
    for i in range(80):
        r = random.Random(i // 40); img = np.full((800, 1280, 3), (60, 110, 70) if i < 40 else (30, 30, 40), np.uint8)
        for _ in range(60): x, y = r.randrange(1280), r.randrange(800); cv2.circle(img, (x + i * 3, y), r.randrange(6, 40), tuple(r.randrange(255) for _ in range(3)), -1)
        t = .2 * (i + 1); d = dict(image=cv2.imencode(".jpg", img)[1].tobytes(), elapsed_s=t, info=info, frames=[], history=[], last_action={}); a.step(Observation(**{k: v for k, v in {**dict(held={}, program_left_s=0, frame=0, program=[]), **d}.items() if k in fields}), [])
    return got

def b_speed(m):
    q = questions(); names = {"act": "actor", "coach": "coach", "brief": "brief", "page": "page"}; q = {k: q[k] for k in names if k in q}; rows = []; alone = {}
    for k, body in q.items(): alone[k] = [m.ask(body)[1] for _ in range(4 if k == "coach" else 20) if left() > 0]; rows.append([names[k], "alone", *spread(alone[k])]); keep("speed", dict(alone=alone)); keep(f"example {k}", m.ask(body)[0][:1500])
    mixed, end = {k: [] for k in q}, time.time() + float(os.environ.get("MIX", 60))
    def go(k, pause):
        while time.time() < end: mixed[k].append(m.ask(q[k])[1]); time.sleep(pause)
    ts = [threading.Thread(target=go, args=(k, {"act": .05, "coach": 2, "brief": 6, "page": 5}[k])) for k in q]; [t.start() for t in ts]; [t.join() for t in ts]
    rows += [[names[k], "all at once", *spread(mixed[k])] for k in q]; say("B. seconds until an answer"); table(["question", "how", "asked", "median", "90% under", "slowest"], rows); keep("speed", dict(alone=alone, mixed=mixed))

class Chooser:
    """Our model in the place of the decision model of gpu_choice_test.py: the same questions, answered with the name of one option."""
    def __init__(s, m): s.m, s.sure, s.lost = m, False, 0
    def write(s, system, content, limit): return s.m.ask(dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": content}], temperature=0, max_tokens=limit, chat_template_kwargs={"enable_thinking": False}))
    def choose(s, state, instructions, options, jpegs=()):
        """(option or None, probability, seconds). The probability is that of the whole name, and 0 unless sure is on."""
        import base64, math
        text = f"{state}\n\n{instructions}\nOptions:\n" + "\n".join(f"- {k}: {v}" if v else f"- {k}" for k, v in options.items()); pics = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(j).decode()}} for j in jpegs]
        body = dict(messages=[{"role": "system", "content": "You choose one option. Answer with the name of that option exactly as it is written, and nothing else."}, {"role": "user", "content": [*pics, {"type": "text", "text": text}]}], temperature=0, max_tokens=24, chat_template_kwargs={"enable_thinking": False})
        s.m.words = None; said, t = s.m.ask({**body, **({"logprobs": True, "top_logprobs": 1} if s.sure else {})}); plain = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
        k = next((k for k in options if plain(k) == plain(said)), None) or max((k for k in options if re.search(rf"\b{re.escape(k.lower())}\b", said.lower())), key=len, default=None); s.lost += k is None
        return k, math.exp(sum(w["logprob"] for w in s.m.words)) if s.sure and s.m.words else 0.0, t

def same(m):
    """Parts c, d and e of gpu_choice_test.py, word for word the same questions."""
    global chooser
    import gpu_choice_test as two
    two.WHO = "qwen"; two.REPEAT = 0; chooser = Chooser(m)
    two.c_briefs(chooser, chooser, "qwen, whole form"); print(flush=True); two.d_pages(chooser, chooser, "qwen, whole form"); print(flush=True); two.e_actions(chooser); say("answers that named no option:", chooser.lost); keep("no option named", chooser.lost)

def how_sure(m):
    """The same once more with probabilities. Last of all, because a server that guesses words ahead may refuse this question or fall over it."""
    import gpu_choice_test as two
    chooser.sure = True; k, p, _ = chooser.choose("Two and two is four.", "Is that right?", {"yes": None, "no": None})
    if not p: say("F. this server does not say how sure it is"); keep("how sure", None); return
    say("F. the same questions once more, now with probabilities"); [RESULTS.pop(x, None) for x in ("drex briefs", "drex pages")]
    two.c_briefs(chooser, None, "with probabilities", ("exam",)); two.d_pages(chooser, None, "with probabilities"); two.e_actions(chooser)

def ways_on(m):
    """Pictures with a known answer: what kind of page it is, and which keys or places lead on."""
    from adviser import PAGER, form
    from model_player import key, show, understand
    known = json.loads((HERE / "pages/pages.json").read_text()) if (HERE / "pages/pages.json").exists() else []; right = collections.Counter(); all_ = collections.Counter(); on = collections.Counter(); rows = []
    for p in known:
        if left() < 1500: break
        x = m.ask(dict(messages=[{"role": "system", "content": PAGER}, {"role": "user", "content": [show((HERE / "pages" / p["file"]).read_bytes(), None), {"type": "text", "text": f"Brief: {p['brief']}\nThe picture is now."}]}], temperature=0, max_tokens=70, chat_template_kwargs={"enable_thinking": False}))[0]
        f = form(x); said = re.sub(r"[^a-z]", "", f.get("PAGE", "").lower())[:7]; ops = understand(f.get("PRESS", "")); game = p["page"] == "game"; ok = said.startswith("game") == game; all_[p["page"]] += 1; right[p["page"]] += ok; way = False
        for name, words, n in ops[:1]:
            if name in ("tap", "hold"): way = any(key(k) in p.get("keys", []) for w in words for k in w.split("+"))
            elif name == "click": way = any(a <= n[0] <= c and b <= n[1] <= d for a, b, c, d in p.get("boxes", []))
        on[p["page"]] += way; keep("pages", rows); rows.append([p["file"], p["page"], said, f.get("PRESS", "")[:40], "" if game else "yes" if way else "no"])
    say("W. what kind of page, and how to get on?"); table(["page is", "pictures", "game or not: right", "names a way on that works"], [[k, all_[k], right[k], "-" if k == "game" else on[k]] for k in all_]); print(); table(["picture", "is", "model says", "press", "works"], rows); keep("pages", rows)

def games(m):
    """The model leads in every kind of game here, which it would not do in a real run: this is about commands and time, not about scores."""
    import skills
    lead = HERE / "harness_lead"; shutil.rmtree(lead, ignore_errors=True); shutil.copytree(SRC, lead); f = lead / "model_player.py"; s, n = re.subn(r"(?m)^LEAD = \{.*\}$", "LEAD = " + repr({*skills.route(), "unknown", "wander"} - {"model"}), f.read_text()); assert n == 1; f.write_text(s)
    data = next(iter(sorted(Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input")).rglob("gga/protocol.py")))).parent.parent; rows = []
    for g in json.loads((data / "games.json").read_text())["games"]:
        need = MINUTES * 60 * 1.6 + 90
        if left() < need + 60: say("no time left for", g); continue
        out = OUT / f"play_{g}"; p = subprocess.Popen([sys.executable, str(HERE / "official.py"), str(data), g, str(MINUTES), str(out), str(lead)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True)
        try: p.wait(need)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)
        L = [json.loads(l) for l in open(out / "steps.jsonl")] if (out / "steps.jsonl").exists() else []; c = lambda f: sum(map(f, L)); n = [x for x in L if x["note"].startswith("model")]
        if not L: rows.append([g, "did not run: " + ((out / "run.log").read_text().strip().splitlines() or ["no log"])[-1][:60] if (out / "run.log").exists() else "did not run"] + [""] * 6); continue
        rows.append([g, f"{L[-1]['t']:.0f} s", len(L), c(lambda x: x["ms"] > 130), c(lambda x: bool(x["err"])), c(lambda x: bool(x["refused"])), f"{sum('filling in' not in x['note'] for x in n) / max(1, len(n)):.0%}", sum("program:" in x["note"] for x in n)]); keep("games", rows); say("played", *rows[-1])
    say("G. the sample games, model leading"); table(["game", "played", "replies", "late", "errors", "refused", "model had an answer", "replies by its programs"], rows); keep("games", rows)

server = chooser = None
def end(why, code=0):
    say(why); server_log(); keep("minutes", round((time.time() - START) / 60, 1))
    if server and server.poll() is None:
        try: os.killpg(server.pid, signal.SIGTERM); server.wait(20)
        except (OSError, subprocess.TimeoutExpired): os.killpg(server.pid, signal.SIGKILL)
    sys.stdout.flush(); os._exit(code)

if __name__ == "__main__":
    def guard(): time.sleep(max(1, LONGEST - 20)); end("STOPPED: the time is up")
    threading.Thread(target=guard, daemon=True).start()
    sys.modules["gpu_test"] = sys.modules["__main__"]                           # gpu_choice_test.py must share our clock and results
    if not a_server(): end("nothing else can be tested")
    m = Model()
    for name, part in dict(b=b_speed, c=same, w=ways_on, g=games, f=how_sure).items():
        if name not in os.environ.get("PARTS", "bcwgf"): continue
        try: part(m)
        except Exception as e: import traceback; say(f"{part.__name__} failed:"); traceback.print_exc()
        print(flush=True)
        if left() < 60: break
    if RESULTS.get("failures"): print("failed questions:", len(RESULTS["failures"]), collections.Counter(RESULTS["failures"]).most_common(3))
    end("done")
