"""Fourth session on Kaggle's GPU: the whole agent as it would be submitted, with the real Drex Max, on our made-up games. python gpu_whole_test.py

Nothing is forced: the agent chooses its skill, Drex judges pages, says who comes next, and plays where no skill fits, and both general players get their turn.
150 seconds a game on the real clock, so that both turns and what follows are seen. Games that no skill fits come first: there Drex matters most.
The same agent without a model has played the same games, seeds and seconds before, on our own computer (whole_baseline.json).
It ends by itself: after LONGEST minutes at the latest, at once on the wrong card, and if Drex is not up after SERVER minutes."""
import json, os, signal, subprocess, sys, threading, time
from pathlib import Path
os.environ.setdefault("LONGEST", "60")
HERE = Path(__file__).resolve().parent; MADE = HERE / "tests/made_up"; SECONDS = int(os.environ.get("SECONDS", 150)); URL = "http://127.0.0.1:8101"; done, playing = {}, []
FIRST = "road lander tale picture quiet chests garden foreign".split()

def look(trace, log):
    """What happened in one game, from the notes of tests/trace_whole.py and the arena's log. "all" counts every point ever earned, also in games that ended."""
    all_ = [x.get("also") or 0 for x in log]; n = min(len(trace), len(all_)); trace = trace[:n]; parts = []
    for i, x in enumerate(trace):
        who = {"wander": "general", "plain": "ours"}.get(x["now"], x["now"])
        if not parts or parts[-1][0] != who: parts.append([who, i, i])
        parts[-1][2] = i
    won = lambda i, j: all_[min(n - 1, j + 1)] - all_[i]; gain = lambda i: all_[min(n - 1, i + 5)] - all_[i]                # an act shows its worth within a second
    fresh = lambda f: [i for i, x in enumerate(trace) if f(x) and not (i and f(trace[i - 1]))]; hit = {j for i, x in enumerate(trace) if x["long"] for j in range(i, min(n - 1, i + 5)) if all_[j + 1] > all_[j]}
    d = dict(total=all_[n - 1] if n else 0, who=[[w, round(trace[i]["t"]), round(trace[j]["t"]), won(i, j)] for w, i, j in parts], end=parts[-1][0] if parts else "", read=round(sum(x["sure"] for x in trace) / max(1, n), 2), drex=round(sum(x["drex"] for x in trace) / max(1, n), 2),
             wide=round(sum(x["wide"] for x in trace) / max(1, n), 2), long=sum(x["long"] for x in trace), long_points=sum(all_[j + 1] - all_[j] for j in hit), pages=len(fresh(lambda x: bool(x["page"]))), kinds=sorted({x["page"] for x in trace if x["page"]}), tips=[x["tip"] for x in trace if x["tip"]], duel=None)
    a, b = next((k for k, p in enumerate(parts) if p[0] == "general"), None), next((k for k, p in enumerate(parts) if p[0] == "ours"), None)
    if a is not None and b == a + 1:                                            # both had a turn, one right after the other
        rate = lambda i, j: won(i, j) / max(1, trace[j]["t"] - trace[i]["t"] + .2) * 50; i0 = next((i for i in range(parts[a][1], parts[a][2] + 1) if trace[i]["drex"]), parts[a][1]); over = next((i for i in range(parts[b][1], n) if not trace[i]["duel"]), None)
        if over is not None and over - parts[b][1] > 5: stays = {"wander": "general", "plain": "ours"}.get(trace[over]["now"], trace[over]["now"]); d["duel"] = dict(drex=round(rate(i0, parts[a][2]), 1), ours=round(rate(parts[b][1], over - 1), 1), chosen="Drex" if stays == "general" else stays, after=round(rate(over, n - 1), 1) if n - over > 50 else None)
    return d

def play(name, seed, out):
    from gpu_test import OUT, keep, say
    f = OUT / f"whole_{name}-{seed}.log"; p = subprocess.Popen([sys.executable, str(HERE / "tests/play_made_up.py"), "one", str(SECONDS), str(seed), name, str(HERE / "harness"), str(out)], env={**os.environ, "CHOOSE_URL": URL, "GENERAL": "", "TRACE": "1", "PACE": "1", "OMP_NUM_THREADS": "2", "PYTHONHASHSEED": "0"}, stdout=open(f, "w"), stderr=subprocess.STDOUT, start_new_session=True); playing[:] = [p]
    try: p.wait(1.6 * SECONDS + 60)
    except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
    playing.clear()
    try: r = json.loads(f.read_text().strip().splitlines()[-1]); d = look(json.loads((out / f"{name}-s{seed}.trace.json").read_text()), [json.loads(l) for l in open(out / f"{name}-s{seed}.jsonl")])
    except (ValueError, IndexError, OSError): say(name, seed, "did not run:", f.read_text()[-400:]); return
    d.update(raw=r["raw"], late=round(r["real_s"] / SECONDS, 2), ms=r["ms_p95"], failed=r["model"]["failed"], crashes=r["crashes"][:1]); done[f"{name} {seed}"] = d; keep("whole", done)
    say(f"{name:8} seed {seed}: {r['raw']:g} points |", ", then ".join(f"{w} {a}-{b} s: {v:g}" for w, a, b, v in d["who"]), *([f"| real time x {d['late']}"] if d["late"] > 1.05 else []), *(["| CRASHED: " + r["crashes"][0][-200:]] if r["crashes"] else []))

def sum_up(names, base):
    from gpu_test import keep, say, table
    if not done: return
    g = lambda v: f"{v:g}"; rows, duel = [], {}; share = {"without a model": [], "with Drex": []}
    for n in names:
        s = [k for k in (f"{n} 10", f"{n} 11") if k in done]
        if not s: continue
        a, b = (sum(q[k]["raw"] for k in s) / len(s) for q in (base, done)); ta, tb = (sum(q[k]["total"] for k in s) / len(s) for q in (base, done)); top = max(a, b, 1e-9); share["without a model"].append(a / top); share["with Drex"].append(b / top); q = "better" if b > a else "worse" if b < a else "same"
        fits = "no" if n in FIRST else "yes"; duel.setdefault(fits, dict(better=0, same=0, worse=0))[q] += 1; rows.append([n, fits, len(s), g(a), g(b), q, g(ta), g(tb), *(f"{sum(done[k][w] for k in s) / len(s):.0%}" for w in ("read", "drex", "wide")), sum(done[k]["long"] for k in s), g(sum(done[k]["long_points"] for k in s)), sum(done[k]["pages"] for k in s), ",".join(t for k in s for t in done[k]["tips"]) or "-"])
    say("1. POINTS. best: the best single game, which is what counts; all: every point earned"); table(["game", "a skill fits", "seeds", "best, no model", "best, Drex", "", "all, no model", "all, Drex", "score read", "Drex chose", "long list on", "long choices", "points within 1 s of one", "page judge acted", "next skill from Drex"], rows)
    print(); table(["a skill fits", "better", "same", "worse"], [[k, *v.values()] for k, v in duel.items()]); print("  mean share of the better of the two:", ", ".join(f"{k} {sum(v) / len(v):.2f}" for k, v in share.items()), "\n")
    say("2. WHO PLAYED WHEN (seconds: points earned meanwhile; general = our general player with Drex choosing, ours = without)"); table(["game", "who"], [[k, ", ".join(f"{w} {a}-{b}: {v:g}" for w, a, b, v in d["who"][:9]) + (" ..." if len(d["who"]) > 9 else "")] for k, d in done.items()]); print()
    two = [(k, d["duel"]) for k, d in done.items() if d["duel"]]; say("3. THE TWO TURNS (points per 50 s, all points)")
    if two:
        rows = []; fit = [0, 0, 0]; later = [0, 0, 0]
        for k, d in two:
            mine, other = (d["drex"], d["ours"]) if d["chosen"] == "Drex" else (d["ours"], d["drex"]); w = 0 if mine > other else 1 if mine == other else 2; fit[w] += 1; e = None if d["after"] is None else 0 if d["after"] > other else 1 if d["after"] == other else 2
            if e is not None: later[e] += 1
            rows.append([k, d["drex"], d["ours"], d["chosen"], ("yes", "equal", "NO")[w], "-" if d["after"] is None else d["after"], "-" if e is None else ("yes", "equal", "NO")[e]])
        table(["game", "Drex's turn", "our turn", "the coach chose", "that one had earned more", "chosen one afterwards", "more than the other had"], rows); print(f"  the choice fits the points of the two turns: {fit[0]} yes, {fit[1]} equal, {fit[2]} no. Afterwards the chosen one did better than the other had: {later[0]}, equal {later[1]}, worse {later[2]}.\n  What the other one WOULD have earned afterwards cannot be known.")
    else: print("  no game got both turns")
    print(flush=True); keep("whole", done)

if __name__ == "__main__":
    import gpu_test as g, gpu_choice_test as two
    from gpu_test import OUT, left, say
    base = json.loads((HERE / "whole_baseline.json").read_text()); names = json.loads((MADE / "games.json").read_text()); names = [n for n in os.environ.get("GAMES", ",".join(FIRST + [n for n in names if n not in FIRST])).split(",") if n]
    link = HERE / "games/files/made+up"; link.parent.mkdir(parents=True, exist_ok=True); link.exists() or link.symlink_to(MADE)
    def guard():
        time.sleep(max(1, g.LONGEST - 25)); say("the time is up"); [os.killpg(p.pid, signal.SIGKILL) for p in playing]; sum_up(names, base); two.end("STOPPED: the time is up")
    threading.Thread(target=guard, daemon=True).start()
    if not g.right_card(): two.end("nothing else can be tested")
    if not two.pair((("drex", 8101),), g.SERVER): two.end("Drex did not come up: nothing else can be tested")
    try:
        for seed in (10, 11):
            missed = []
            for n in names:
                if left() > SECONDS + 50: play(n, seed, OUT / "made_up")
                else: missed.append(n)
            if missed: say(f"seed {seed}: no time left for", ", ".join(missed))
        sum_up(names, base)
    except Exception: import traceback; traceback.print_exc(); two.end("STOPPED by a mistake in this program")
    two.end("done")
