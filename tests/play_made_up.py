"""Plays the made-up games in tests/made_up, to see how the agent copes with games nobody tuned it for.

    python tests/play_made_up.py [seconds] [seeds] [games] [harness folder]        for example: 120 10,11 coins,road
"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "lab")]
import games
BRIEFS = json.loads((ROOT / "tests/made_up/games.json").read_text())
arg = lambda i, d: sys.argv[i] if len(sys.argv) > i else d
if __name__ == "__main__" and arg(1, "") != "one":
    seconds, seeds, names = arg(1, "60"), arg(2, "10,11").split(","), arg(3, "all"); names = list(BRIEFS) if names == "all" else names.split(","); harness = arg(4, str(ROOT / "harness")); out = ROOT / "runs" / ("made_up-" + Path(harness).name); out.mkdir(parents=True, exist_ok=True)
    link = ROOT / "games/files/made+up"; link.parent.mkdir(exist_ok=True)
    if not link.exists(): link.symlink_to(ROOT / "tests/made_up")
    run = lambda j: subprocess.run([sys.executable, __file__, "one", seconds, j[1], j[0], harness, str(out)], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
    jobs = [(n, s) for n in names for s in seeds]
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 4))) as ex: res = list(ex.map(run, jobs))
    for n in names: rs = [json.loads(r.stdout) if r.returncode == 0 else {"raw": -1, "crashes": [r.stderr[-300:]]} for j, r in zip(jobs, res) if j[0] == n]; print(f"{n:9}", [r["raw"] for r in rs], "ms", max(r.get("ms_p95", 0) for r in rs), *[c for r in rs for c in r["crashes"] + r.get("refusals", [])][:2], flush=True)
elif __name__ == "__main__":
    _, _, seconds, seed, name, harness, out = sys.argv; sys.path[:0] = [harness]
    import arena
    from playwright.sync_api import sync_playwright
    from agent import Agent
    if os.environ.get("TRACE"): from trace_whole import Agent                       # writes down who plays and why, from outside
    a = Agent(); a.params["general"] = os.environ.get("GENERAL", "")                # wander, direct or guided: that player plays everything
    if name not in BRIEFS: arena.GAMES[name] = {**arena.GAMES[name], "also": arena.GAMES[name]["read"]}      # one of the real games: what its score reads now, not only the best
    else: d, c = BRIEFS[name]; arena.GAMES[name] = {"title": name, "description": d, "controls": c, "read": "best", "viewport": [800, 600], "repo": "made/up", "entry": name + ".html", "also": "all", "patch": [], "group": "test", "human": 1}
    a.params.update({k: float(v) if v.replace(".", "", 1).isdigit() else v for k, v in (q.split("=") for q in os.environ.get("PARAMS", "").split(",") if q)})      # for example PARAMS=qwen_talk=1,qwen_duds=1
    if os.environ.get("KEEP_KIND"): a.params["keep_kind"] = True                  # the vision model may correct the keys it reads in the brief, but not the kind of game
    if os.environ.get("NO_JUDGE"): a.judging = False                                # the decision model may choose moves, but not say what page this is
    with sync_playwright() as pw: b = arena.launch(pw); r = arena.play(b, name, a, float(seconds), int(seed), out, record=bool(os.environ.get("RECORD")), pace=bool(os.environ.get("PACE"))); b.close()
    if hasattr(a, "trace"): Path(out, f"{name}-s{seed}.trace.json").write_text(json.dumps(a.trace))
    if getattr(a, "talk", None): Path(out, f"{name}-s{seed}.talk.jsonl").write_text("".join(json.dumps(dict(t=t, who=who, text=text)) + "\n" for t, who, text in a.talk))      # what the vision model said
    print(json.dumps({**r, "model": a.deciders.stats, "vision": {**a.pilot.link.stats, "times": a.pilot.link.times} if a.pilot.link else None, "choices": a.skill.count if hasattr(a.skill, "how") and hasattr(a.skill, "guided") else None}))
