"""Third session on Kaggle's GPU: does Drex Max PLAY better than our general player? python gpu_play_test.py

  p  the made-up games in tests/made_up, 60 seconds each on the real clock (the game runs on while the model thinks), same games and seeds for all:
       ours         our general player without a model (played before, on our own computer: play_baseline.json)
       direct       Drex chooses among actions          guided   Drex chooses where to go or what to avoid, our code moves
       chance       the same two with random answers in the place of Drex's (also played before). What Drex adds is what it wins over these
  s  two of the competition's sample games, 3 minutes each in the official runner, played by Drex in the better of the two ways, with Drex judging pages too
Every game is played with the first seed before any with the second, so that the time limit costs repeats and not games.
It ends by itself: after LONGEST minutes at the latest, at once on the wrong card, and if Drex is not up after SERVER minutes."""
import json, os, shutil, signal, subprocess, sys, threading, time
from pathlib import Path
os.environ.setdefault("LONGEST", "60")
import gpu_test as g, gpu_choice_test as two
from gpu_test import HERE, OUT, RESULTS, keep, left, say, table
MADE = HERE / "tests/made_up"; NAMES = [n for n in os.environ.get("GAMES", ",".join(json.loads((MADE / "games.json").read_text()))).split(",") if n]; SECONDS = int(os.environ.get("SECONDS", 60)); SAMPLES = os.environ.get("SAMPLES", "cavebots,off_line"); MINUTES = float(os.environ.get("GAME_MINUTES", 3)); URL = "http://127.0.0.1:8101"
link = HERE / "games/files/made+up"
if not link.exists(): link.parent.mkdir(parents=True, exist_ok=True); link.symlink_to(MADE)
BASE = json.loads((HERE / "play_baseline.json").read_text()); done = {}

def arms(name):
    """The ways in which Drex can play this game."""
    from brief import Brief
    b = Brief(*json.loads((MADE / "games.json").read_text())[name]); return [] if b.types or not b.dirs and b.point & {"drag", "draw", "swipe"} else ["direct", "guided"] if b.dirs else ["direct"]
def run(cmd, wait, env, log):
    p = subprocess.Popen(cmd, env={**os.environ, **env}, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    try: p.wait(wait)
    except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
def play(name, seed, how):
    log = OUT / f"{name}-{seed}-{how}.log"; run([sys.executable, str(HERE / "tests/play_made_up.py"), "one", str(SECONDS), str(seed), name, str(HERE / "harness"), str(OUT / "made_up" / how)], 2.5 * SECONDS + 60, dict(CHOOSE_URL=URL, GENERAL=how, PACE="1", NO_JUDGE="1", OMP_NUM_THREADS="2", PYTHONHASHSEED="0"), log)
    try: r = json.loads(log.read_text().strip().splitlines()[-1])
    except (ValueError, IndexError): say(name, seed, how, "did not run:", log.read_text()[-300:]); return
    c, m = r["choices"] or {}, r["model"]; done[f"{name} {seed} {how}"] = d = dict(raw=r["raw"], late=round(r["real_s"] / SECONDS, 2), chosen=round(c.get("chosen", 0) / max(1, c.get("replies", 0)), 2), asked=m["asked"], failed=m["failed"], crashes=r["crashes"][:1], ms=r["ms_p95"]); keep("plays", done)
    say(f"{name:8} seed {seed} {how:7} {r['raw']:>7g}  | Drex's choice in {d['chosen']:.0%} of replies, {m['answered']} answers, {m['failed']} failed | real time x {d['late']}, 95% of replies under {d['ms']:.0f} ms", *(["| CRASHED: " + r["crashes"][0][-200:]] if r["crashes"] else []))

def sum_up():
    """Per game the mean of the seeds that everyone played. Points are put side by side as shares of the best mean in that game."""
    who = ["ours", "chance direct", "direct", "chance guided", "guided"]; rows, share, duel = [], {w: [] for w in who}, {}
    for n in NAMES:
        ways = arms(n); seeds = [s for s in (10, 11) if ways and all(f"{n} {s} {h}" in done for h in ways)]
        if not seeds: continue
        get = lambda w: None if w.split()[-1] in ("direct", "guided") and w.split()[-1] not in ways else [done[f"{n} {s} {w}"]["raw"] if w in ways else BASE[f"{n} {s} {w}"]["raw"] for s in seeds]
        v = {w: q and sum(q) / len(q) for w, q in ((w, get(w)) for w in who)}; top = max([q for q in v.values() if q is not None] + [1e-9]); rows.append([n, len(seeds), *("-" if v[w] is None else f"{v[w]:g}" for w in who)])
        v["guided"] = v["direct"] if v["guided"] is None else v["guided"]; v["chance guided"] = v["chance direct"] if v["chance guided"] is None else v["chance guided"]           # pointer games: both ways are the same
        for w in who: share[w].append(v[w] / top)
        for w in ("direct", "guided"):
            for o in ("ours", "chance " + w): d = duel.setdefault((w, o), [0, 0, 0]); d[0 if v[w] > v[o] else 2 if v[w] < v[o] else 1] += 1
    say("P. mean points"); table(["game", "seeds", *who], rows); print()
    if rows: table(["player", "games", "mean share of the best"], [[w, len(share[w]), f"{sum(share[w]) / len(share[w]):.2f}"] for w in who]); print(); table(["duel over games", "better", "same", "worse"], [[f"{w} against {o}", *d] for (w, o), d in duel.items()])
    keep("summary", dict(rows=rows, share={w: sum(q) / max(1, len(q)) for w, q in share.items()}, duels={f"{w} against {o}": d for (w, o), d in duel.items()})); return "guided" if rows and sum(share["guided"]) > sum(share["direct"]) else "direct"

def samples(how):
    copy = HERE / "harness_drex"; shutil.rmtree(copy, ignore_errors=True); shutil.copytree(HERE / "harness", copy); f = copy / "params.json"; f.write_text(json.dumps({**json.loads(f.read_text()), "general": how})); (copy / "model.json").write_text(json.dumps({"choose": URL})); rows = []
    data = next(iter(sorted(Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input")).rglob("gga/protocol.py")))).parent.parent
    for n in [n for n in SAMPLES.split(",") if n]:
        need = MINUTES * 60 * 1.6 + 90
        if left() < need + 60: say("no time left for", n); continue
        out = OUT / f"play_{n}"; run([sys.executable, str(HERE / "official.py"), str(data), n, str(MINUTES), str(out), str(copy)], need, {}, OUT / f"{n}.log"); L = [json.loads(l) for l in open(out / "steps.jsonl")] if (out / "steps.jsonl").exists() else []
        if not L: rows.append([n, "did not run"] + [""] * 6); print((out / "run.log").read_text()[-800:] if (out / "run.log").exists() else "no log"); continue
        c = lambda f: sum(map(f, L)); score = f"{L[-1]['points']:g}" + ("" if L[-1]["sure"] else " (unsure)")      # the public runner tells no score, so this is what our agent reads; last.jpg shows the real one
        rows.append([n, f"{L[-1]['t']:.0f} s", score, len(L), c(lambda x: x["ms"] > 130), c(lambda x: bool(x["err"])), c(lambda x: bool(x["refused"])), f"{c(lambda x: f'{how}: ' in x['note']) / len(L):.0%}"]); keep("samples", rows); say("played", *rows[-1])
    say(f"S. the sample games, Drex {how}"); table(["game", "played", "points as we read them", "replies", "late", "errors", "refused", "chosen by Drex"], rows); keep("samples", rows)

if __name__ == "__main__":
    def guard(): time.sleep(max(1, g.LONGEST - 20)); say("the time is up"); sum_up(); two.end("STOPPED: the time is up")
    threading.Thread(target=guard, daemon=True).start()
    if not g.right_card(): two.end("nothing else can be tested")
    if not two.pair((("drex", 8101),), g.SERVER): two.end("Drex did not come up: nothing else can be tested")
    try:
        best = "direct"; spare = 2 * (MINUTES * 96 + 90) + 120 if SAMPLES else 60
        for seed in (10, 11):
            for n in NAMES:
                for how in arms(n):
                    if left() > SECONDS + 40 + (spare if seed == 10 else 60): play(n, seed, how)
                    else: say("no time left for", n, seed, how)
            best = sum_up(); print(flush=True)
            if seed == 10 and SAMPLES:
                try: samples(best)
                except Exception: import traceback; traceback.print_exc()
                print(flush=True)
    except Exception: import traceback; traceback.print_exc(); two.end("STOPPED by a mistake in this program")
    two.end("done")
