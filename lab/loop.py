"""The self-improving loop.

Each round: look at what failed -> edit harness/ -> test it on every game -> keep it or put the old one back.

    python lab/loop.py start                       # play the baseline and open round 1
    python lab/loop.py report                      # what is failing now, for whoever writes the next change
    python lab/loop.py round "title" "why"         # test the edits in harness/, then keep or reject
    python lab/loop.py auto --rounds 5             # an LLM writes the edits (--proposer), rounds run unattended
    python lab/loop.py tune --rounds 10            # no LLM: random changes to harness/params.json
    python lab/loop.py add <link>                  # add any web game by its link; it joins every later round
    python lab/loop.py confirm pacman              # replay the best version on fresh seeds: does the score come back?
    python lab/loop.py remeasure v00 v03           # after changing the runner: score these versions again
    python lab/loop.py rescore mygame              # after editing games/added/mygame.json: play it again
    python lab/loop.py queue                       # work through links added on the monitoring page
All history is in runs/state.json, which the monitoring page reads.
"""
import argparse, json, random, shutil, subprocess, sys, time
from pathlib import Path
import games as listing
from evaluate import GAMES, ROOT, evaluate as _evaluate, fingerprint, table
from gate import compare
STATE = ROOT / "runs/state.json"; SEEDS = (0, 1); SECONDS = 600      # judged at the length the competition plays

def evaluate(*a, **k): return _evaluate(*a, **{"seconds": SECONDS, **k})
def load(): return json.loads(STATE.read_text()) if STATE.exists() else {"rounds": [], "best": None}
def save(s): STATE.write_text(json.dumps(s, indent=1))
def mean(t):
    """The headline average covers the 20 starting games only, so rounds stay comparable when games are added."""
    core = [r["score"] for g, r in t.items() if GAMES[g]["group"] == "dev"]; return sum(core) / len(core)
def copy(a, b):
    shutil.rmtree(b, ignore_errors=True); shutil.copytree(a, b, ignore=shutil.ignore_patterns("__pycache__"))
def entry(n, version, title, why, t, out, verdict=None):
    return {"n": n, "version": version, "title": title, "why": why, "at": time.time(), "mean": round(mean(t), 4), "run": out.name,
            "games": {g: {"score": round(r["score"], 4), "raw": r["raw"]} for g, r in t.items()}, **(verdict or {"keep": True, "why_kept": "baseline"})}

def start(jobs):
    s = load()
    if s["rounds"]: sys.exit("already started; use `round`")
    res, out = evaluate("v00", seeds=SEEDS, jobs=jobs); t = table(res)
    s["rounds"].append(entry(0, "v00", "Baseline", "The starter agent: tries start keys, then random programs from the keys in the brief", t, out))
    s["best"] = "v00"; save(s); print(f"baseline {mean(t):.4f}")
    if not any((ROOT / "harness").glob("*.py")): copy(ROOT / "versions/v00", ROOT / "harness")

def run_round(title, why, jobs):
    s = load(); n = len(s["rounds"]); v = f"v{n:02d}"
    test = subprocess.run([sys.executable, str(ROOT / "tests/test_harness.py")], capture_output=True, text=True)
    if test.returncode: print(test.stderr[-2500:]); sys.exit("tests failed: fix harness/ first, nothing was recorded")
    copy(ROOT / "harness", ROOT / "versions" / v)
    cand, out = evaluate(v, seeds=SEEDS, jobs=jobs, quiet=True); champ, _ = evaluate(s["best"], seeds=SEEDS, jobs=jobs, quiet=True)
    c = compare(cand, champ); t = table(cand)
    s = load(); n = len(s["rounds"])                                          # a game may have been added meanwhile
    s["rounds"].append(entry(n, v, title, why, t, out, {"keep": c["keep"], "why_kept": c["why"], "gain": c["gain"], "low": c["low"], "high": c["high"], "against": s["best"], "delta": c["games"]}))
    print(f"round {n}: mean {mean(t):.4f}, gain {c['gain']:+.4f} [{c['low']:+.4f}, {c['high']:+.4f}] -> {'KEEP' if c['keep'] else 'REJECT'}: {c['why']}")
    for g, d in sorted(c["games"].items(), key=lambda x: x[1]):
        if abs(d) > .004: print(f"   {g:12} {d:+.3f}  now {t[g]['score']:.3f}  raw {t[g]['raw']}")
    if c["keep"]: s["best"] = v
    elif fingerprint(ROOT / "harness") == fingerprint(ROOT / "versions" / v):      # unless the next edit has already begun
        copy(ROOT / "versions" / s["best"], ROOT / "harness")                    # the rejected edit stays in versions/ for study
    save(s); return c["keep"]

def remeasure(versions, jobs):
    """After a change to the runner: play these versions again and replace their scores."""
    for v in versions:
        res, out = evaluate(v, seeds=SEEDS, jobs=jobs, quiet=True); t = table(res); s = load()
        for r in s["rounds"]:
            if r["version"] == v: r.update(mean=round(mean(t), 4), run=out.name, games={g: {"score": round(x["score"], 4), "raw": x["raw"]} for g, x in t.items()}); r.pop("old_runner", None)
        save(s); print(v, round(mean(t), 4), {g: [int(q) for q in x["raw"]] for g, x in t.items()}, flush=True)

HELD = ["delta", "binding", "runekeeper", "blackhole", "kaboom", "monkeywarp"]
def heldout(jobs):
    """Do the gains carry over? Plays the baseline and the best version on games that were never watched or tuned on."""
    s = load(); a, b = (table(evaluate(v, HELD, SEEDS, jobs=jobs, quiet=True)[0]) for v in ("v00", s["best"])); s = load(); up = sum(b[g]["score"] > a[g]["score"] for g in HELD)
    s["held_out"] = {"version": s["best"], "before": round(sum(x["score"] for x in a.values()) / len(a), 4), "after": round(sum(x["score"] for x in b.values()) / len(b), 4), "games": [{"id": g, "title": GAMES[g]["title"], "before": a[g]["score"], "after": b[g]["score"], "raw": [a[g]["raw"], b[g]["raw"]]} for g in HELD],
                     "note": f"{len(HELD)} other games, {len(SEEDS)} runs each. It did better on {up} of them. None of the starting 20 are here."}
    save(s); print(json.dumps(s["held_out"], indent=1))

def recompare(jobs):
    """After remeasuring: work out every round's gain again from the new scores. Decisions already made are kept, and any the
    new scores would change are printed."""
    s = load()
    for r in s["rounds"][1:]:
        old, _ = evaluate(r["against"], seeds=SEEDS, jobs=jobs, quiet=True); new, _ = evaluate(r["version"], seeds=SEEDS, jobs=jobs, quiet=True); c = compare(new, old)
        r.update(gain=c["gain"], low=c["low"], high=c["high"], delta=c["games"], why_kept=c["why"]); print(r["version"], "vs", r["against"], c["gain"], c["low"], "same decision" if c["keep"] == r["keep"] else "DECISION WOULD CHANGE", flush=True)
    now = load(); [q.update(r) for q, r in zip(now["rounds"], s["rounds"])]; save(now)

def confirm(name, jobs, runs=8):
    """A best score only counts if it comes back. Replays the best harness and the baseline on fresh seeds, and plays two of
    them a second time to see whether the same version and seed give the same score."""
    s = load(); best = s["best"]; seeds = tuple(range(100, 100 + runs)); new, _ = evaluate(best, [name], seeds, jobs=jobs, quiet=True); old, _ = evaluate("v00", [name], seeds, jobs=jobs, quiet=True)
    raw, base = [new[name, i]["raw"] for i in seeds], [old[name, i]["raw"] for i in seeds]; again = ROOT / "versions" / "again"; copy(ROOT / "versions" / best, again); (again / "again.json").write_text("{}")
    twice, _ = evaluate("again", [name], seeds[:2], jobs=jobs, quiet=True); shutil.rmtree(again); same = [(new[name, i]["raw"], twice[name, i]["raw"]) for i in seeds[:2]]; m, b = sum(raw) / runs, sum(base) / runs
    s.setdefault("confirmed", {})[name] = {"version": best, "seeds": list(seeds), "raw": raw, "baseline_raw": base, "mean": m, "base": b, "low": min(raw), "high": max(raw), "runs": runs, "same_seed_twice": same}; save(s)
    print(f"{name}: {best} averaged {m:.0f} over {runs} fresh seeds {[int(r) for r in raw]}; the baseline averaged {b:.0f} {[int(r) for r in base]}" + (f": {m / b:.1f} times" if b else "") + f". Same seed played twice: {same}")

def report():
    s = load(); best = next(r for r in s["rounds"] if r["version"] == s["best"]); run = ROOT / "runs" / best["run"]
    L = [f"Best harness: {s['best']}, mean {best['mean']:.3f} (1.0 = our target for a good 10 minutes).", "", "Weakest games first:"]
    for g, r in sorted(best["games"].items(), key=lambda kv: kv[1]["score"]):
        e = json.loads((run / f"{g}-s0.json").read_text()); G = GAMES[g]
        steps = [json.loads(l) for l in (run / f"{g}-s0.jsonl").read_text().splitlines()]
        notes = {}
        for x in steps: notes[x["note"][:60]] = notes.get(x["note"][:60], 0) + 1
        L += [f"- {g} score {r['score']:.3f} raw {r['raw']} | {G['description']} | {G['controls']}",
              f"    score over time {e.get('curve', [])[::5]} | what the agent was doing {dict(sorted(notes.items(), key=lambda x: -x[1])[:4])} | last frame {run / (g + '-s0.jpg')}"]
    L += ["", "Already tried:"] + [f"- {r['title']}: {'kept' if r['keep'] else 'rejected'} ({r.get('gain', 0):+.3f}) {r['why_kept']}" for r in s["rounds"][1:]]
    return "\n".join(L)

PROMPT = """You improve a game-playing agent in {harness}. It must work on games it has never seen: only the frame, the brief and past
frames reach it. Never branch on a game's name, and never add coordinates or colours taken from one game.
Read the report, look at the frames it names, pick ONE change that should help several games, and edit files in harness/ only.
Finish with exactly two lines: TITLE: <under 8 words> and WHY: <one sentence>.

{report}"""
def auto(rounds, proposer, jobs):
    for _ in range(rounds):
        p = subprocess.run([*proposer.split(), PROMPT.format(harness=ROOT / "harness", report=report())], cwd=ROOT, capture_output=True, text=True)
        get = lambda k, d: next((l.split(":", 1)[1].strip() for l in reversed(p.stdout.splitlines()) if l.startswith(k + ":")), d)
        run_round(get("TITLE", "Automatic change"), get("WHY", p.stdout.strip()[-200:]), jobs)

def tune(rounds, jobs, seed):
    rng = random.Random(seed); f = ROOT / "harness/params.json"
    for _ in range(rounds):
        P = json.loads(f.read_text()); k = rng.choice(sorted(P)); old = P[k]; P[k] = type(old)(round(old * rng.choice([.6, .8, 1.25, 1.6]), 3))
        if P[k] == old: P[k] = old + 1
        f.write_text(json.dumps(P, indent=1)); run_round(f"Tune {k}: {old} to {P[k]}", "Random change to one setting", jobs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "report", "round", "auto", "tune", "add", "queue", "confirm", "remeasure", "recompare", "heldout", "rescore"]); ap.add_argument("text", nargs="*")
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proposer", default="claude -p --permission-mode acceptEdits")
    a = ap.parse_args()
    if a.command == "start": start(a.jobs)
    elif a.command == "report": print(report())
    elif a.command == "round": run_round(a.text[0], a.text[1], a.jobs)
    elif a.command == "rescore":
        import add_game; g = listing.added().get(a.text[0]) or sys.exit(f"there is no games/added/{a.text[0]}.json")
        add_game.finish(a.text[0], g, lambda: listing.keep(a.text[0], g), a.jobs); print(a.text[0], g["first"], "1.0 means", g["human"], "\nreplays:", *(evaluate(v, [a.text[0]], quiet=True)[1] for v in g["first"]))
    elif a.command in ("add", "queue"):
        import add_game
        if a.command == "add": add_game.request(a.text[0])
        add_game.work(a.jobs)
    elif a.command == "heldout": heldout(a.jobs)
    elif a.command == "recompare": recompare(a.jobs)
    elif a.command == "remeasure": remeasure(a.text, a.jobs)
    elif a.command == "confirm": confirm(a.text[0], a.jobs)
    elif a.command == "auto": auto(a.rounds, a.proposer, a.jobs)
    else: tune(a.rounds, a.jobs, a.seed)
