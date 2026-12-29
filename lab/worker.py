"""Plays a list of episodes, each with a fresh agent so that a result never depends on what ran before it.
The competition keeps ONE agent for all games: tests/ checks that an agent resets itself between games."""
import argparse, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
for a in ("harness", "jobs", "out"): ap.add_argument("--" + a, required=True)
ap.add_argument("--seconds", type=float, default=60); ap.add_argument("--live"); ap.add_argument("--record", action="store_true")
ap.add_argument("--real-latency", action="store_true")
a = ap.parse_args()
sys.path[:0] = [str(Path(a.harness).resolve()), str(HERE)]
from playwright.sync_api import sync_playwright
import arena
from agent import Agent
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as pw:
    b = arena.launch(pw)
    for gid, seed in json.loads(a.jobs):
        t = time.time()
        try: r = arena.play(b, gid, Agent(), a.seconds, seed, out, a.live, a.record, a.real_latency)
        except Exception as e:
            r = {"game": gid, "seed": seed, "raw": 0, "score": 0, "failed": f"{type(e).__name__}: {e}"[:400]}
            b.close(); b = arena.launch(pw)
        r["wall_s"] = round(time.time() - t, 1)
        (out / f"{gid}-s{seed}.json").write_text(json.dumps(r))
        print(f"{gid:12} s{seed} raw {r['raw']:<8g} score {r['score']:.3f}  {r['wall_s']}s {r.get('failed','')}", flush=True)
    b.close()
