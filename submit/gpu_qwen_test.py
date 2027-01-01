"""Does Qwen3.8-Flash-Next, with our eyes and hands around it, play unknown games better than our general player, and than Drex? python gpu_qwen_test.py

The agent of the repository with the vision model beside it (harness/model_player.py: actor, coach, turns). It may correct the keys we read in the brief,
but not hand the game to one of our skills: this is about how it plays. 150 seconds a game on the real clock, seed 10, in this order:
  1  the made-up games that no skill of ours fits        2  eight real games no skill was built for, where only the general player and the model may play
  3  the made-up games a skill fits, for as long as there is time
The same agent without a model has played the same before (qwen_baseline.json; it also holds what the agent with Drex got on 30 December, where that is known).
It ends by itself: after LONGEST minutes at the latest, at once on the wrong card, and if the server is not up after SERVER minutes."""
import json, os, signal, subprocess, sys, threading, time
from pathlib import Path
os.environ.setdefault("LONGEST", "105"); os.environ.setdefault("SERVER", "45")
HERE = Path(__file__).resolve().parent; MADE = HERE / "tests/made_up"; SECONDS = int(os.environ.get("SECONDS", 150)); done, playing = {}, []
FIRST = "road lander tale picture quiet chests garden foreign".split(); REAL = "archerymaster emojiswap trampofelines triskaidekapool orbiter pixelcopter packetjumpr clumsybird".split()

def look(trace, log, real):
    """What happened in one game. Points are counted while they rise, so that what was won before a loss counts too."""
    v = [float(x.get("also") or 0) for x in log]; n = min(len(trace), len(v)); trace = trace[:n]; up = [max(0.0, v[i + 1] - v[i]) for i in range(n - 1)] + [0.0]; parts = []
    for i, x in enumerate(trace):
        who = "model" if x["now"] == "model" else {"wander": "general"}.get(x["now"], x["now"])
        if not parts or parts[-1][0] != who: parts.append([who, i, i, 0.0])
        parts[-1][2] = i; parts[-1][3] += up[i]
    side = {"model": [0, 0.0], "ours": [0, 0.0]}
    for i, x in enumerate(trace): q = side["model" if x["now"] == "model" else "ours"]; q[0] += 1; q[1] += up[i]
    lead = [x["model"] for x in trace if x["now"] == "model"]; m = len(lead)
    return dict(who=[[w, round(trace[i]["t"]), round(trace[j]["t"]), round(p, 1)] for w, i, j, p in parts], end=parts[-1][0] if parts else "", total=round(sum(up), 1), rate={k: round(p / (c * .2) * 50, 2) if c > 100 else None for k, (c, p) in side.items()}, hands={k: round(lead.count(k) / m, 2) for k in ("actor", "coach", "program", "waiting", "ours")} if m else {}, read=round(sum(x["sure"] for x in trace) / max(1, n), 2))

def play(name, out):
    from gpu_test import OUT, keep, say
    where = json.loads((HERE / "harness/model.json").read_text()); f = OUT / f"qwen_{name}.log"
    p = subprocess.Popen([sys.executable, str(HERE / "tests/play_made_up.py"), "one", str(SECONDS), "10", name, str(HERE / "harness"), str(out)], env={**os.environ, "MODEL_URL": where["url"], "MODEL_NAME": where["name"], "GENERAL": "wander" if name in REAL else "", "KEEP_KIND": "1", "TRACE": "1", "PACE": "1", "OMP_NUM_THREADS": "2", "PYTHONHASHSEED": "0"}, stdout=open(f, "w"), stderr=subprocess.STDOUT, start_new_session=True); playing[:] = [p]
    try: p.wait(1.6 * SECONDS + 60)
    except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
    playing.clear()
    try: r = json.loads(f.read_text().strip().splitlines()[-1]); d = look(json.loads((out / f"{name}-s10.trace.json").read_text()), [json.loads(l) for l in open(out / f"{name}-s10.jsonl")], name in REAL)
    except (ValueError, IndexError, OSError): say(name, "did not run:", f.read_text()[-400:]); return
    v = r["vision"] or {}; T = v.get("times", {}); mid = lambda q: sorted(q)[len(q) // 2] if q else None
    d.update(raw=r["raw"], real_time=round(r["real_s"] / SECONDS, 2), ms=r["ms_p95"], asked=v.get("asked"), failed=v.get("failed"), error=v.get("error"), actor_s=mid(T.get("act")), coach_s=mid(T.get("coach")), actor_n=len(T.get("act", [])), coach_n=len(T.get("coach", [])), crashes=r["crashes"][:1]); done[name] = d; keep("qwen", done)
    say(f"{name:15} {r['raw']:g} points |", ", then ".join(f"{w} {a}-{b} s: {q:g}" for w, a, b, q in d["who"][:6]), f"| actor {d['actor_n']} answers, {d['actor_s']} s; coach {d['coach_n']}, {d['coach_s']} s; {d['failed']} failed", *([f"| real time x {d['real_time']}"] if d["real_time"] > 1.05 else []), *(["| CRASHED: " + r["crashes"][0][-200:]] if r["crashes"] else []))

def sum_up(base):
    from gpu_test import say, table
    if not done: return
    g = lambda v: "-" if v is None else f"{v:g}"; drex = base["drex 30 December"]
    say("1. POINTS, the best single game")
    for title, names in (("made-up games no skill fits", FIRST), ("real games, general player only", REAL), ("made-up games a skill fits", [n for n in done if n not in FIRST + REAL])):
        rows, duel, d2, share = [], [0, 0, 0], [0, 0, 0], [[], []]
        for n in [n for n in names if n in done]:
            a, q, x = base["without a model"][n]["raw"], done[n]["raw"], drex.get(n); duel[0 if q > a else 1 if q == a else 2] += 1; top = max(a, q, 1e-9); share[0].append(a / top); share[1].append(q / top)
            if x is not None: d2[0 if q > x else 1 if q == x else 2] += 1
            rows.append([n, g(a), g(x), g(q), "better" if q > a else "worse" if q < a else "same", g(done[n]["rate"]["model"]), g(done[n]["rate"]["ours"]), done[n]["end"], f"{done[n]['read']:.0%}"])
        if rows: print(f"\n  {title}"); table(["game", "without a model", "Drex, 30 Dec", "Qwen", "", "points per 50 s, model in charge", "ours in charge", "in charge at the end", "score read"], rows); print(f"  Qwen against no model: {duel[0]} better, {duel[1]} same, {duel[2]} worse; mean share of the better one: {sum(share[0]) / len(rows):.2f} without, {sum(share[1]) / len(rows):.2f} with." + (f" Against Drex: {d2[0]} better, {d2[1]} same, {d2[2]} worse." if sum(d2) else ""))
    print(); say("2. HOW THE MODEL PLAYED (share of the replies while it was in charge)"); table(["game", "actor's line", "coach's move", "its program", "waiting for a move", "our player filled in", "actor s", "coach s", "actor answers", "coach answers", "failed"], [[n, *(f"{d['hands'].get(k, 0):.0%}" for k in ("actor", "coach", "program", "waiting", "ours")), g(d["actor_s"]), g(d["coach_s"]), d["actor_n"], d["coach_n"], d["failed"]] for n, d in done.items()])
    print(); say("3. WHO PLAYED WHEN (seconds: points earned meanwhile)"); table(["game", "who"], [[n, ", ".join(f"{w} {a}-{b}: {p:g}" for w, a, b, p in d["who"][:9])] for n, d in done.items()]); print(flush=True)

if __name__ == "__main__":
    import gpu_test as g
    from gpu_test import OUT, left, say
    base = json.loads((HERE / "qwen_baseline.json").read_text()); made = json.loads((MADE / "games.json").read_text()); names = [n for n in os.environ.get("GAMES", ",".join(FIRST + REAL + [n for n in made if n not in FIRST])).split(",") if n in base["without a model"]]
    say("switches:", os.environ.get("PARAMS") or "none")
    link = HERE / "games/files/made+up"; link.parent.mkdir(parents=True, exist_ok=True); link.exists() or link.symlink_to(MADE)
    def guard():
        time.sleep(max(1, g.LONGEST - 25)); say("the time is up"); [os.killpg(p.pid, signal.SIGKILL) for p in playing]; sum_up(base); g.end("STOPPED: the time is up")
    threading.Thread(target=guard, daemon=True).start()
    if not g.a_server(): g.end("the server is not up: nothing to play with")
    try:
        missed = []
        for n in names:
            if left() > SECONDS + 50: play(n, OUT / "qwen")
            else: missed.append(n)
        if missed: say("no time left for", ", ".join(missed))
        sum_up(base)
    except Exception: import traceback; traceback.print_exc(); g.end("STOPPED by a mistake in this program")
    g.end("done")
