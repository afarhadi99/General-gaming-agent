"""Plays every game several times with one harness version and saves the results.

    python lab/evaluate.py v00                     # 20 games x 3 seeds
    python lab/evaluate.py work --games pong,snakes --seeds 0,1
Finished episodes are kept: a version that did not change is never played twice.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
ROOT = Path(__file__).resolve().parent.parent
import games
GAMES = games.load()
SLOW = ("racer", "astray", "glory", "tower", "claw", "platformer", "radius", "elematter")      # started first, to finish together

RUNNER = "6"      # raise this when a change to the runner can change scores: every version is then measured afresh

def harness_dir(v): return ROOT / "harness" if v == "work" else ROOT / "versions" / v
def fingerprint(d):
    h = hashlib.sha256(RUNNER.encode())
    for f in sorted(Path(d).rglob("*")):
        if f.suffix in (".py", ".json"): h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:10]

def target(g, seconds):
    """What counts as 1.0: the 10-minute target for long runs, the one-minute target for quick checks."""
    return g.get("human10") or 10 * (g["human"] or 0) if seconds >= 300 else g["human"]

def evaluate(version, names=None, seeds=(0, 1, 2), seconds=60, jobs=4, record=False, quiet=False, frames=None):
    d = harness_dir(version); fp = fingerprint(d); out = ROOT / "runs" / (f"{version}-{fp}" + (f"-{seconds:g}s" if seconds != 60 else "") + (f"-frames-{frames}" if frames not in (None, "auto") else ""))      # short runs never replace full ones
    out.mkdir(parents=True, exist_ok=True); (ROOT / "runs/live").mkdir(exist_ok=True)
    if version == "work":                       # freeze a copy, so edits made while it plays cannot leak in
        import shutil; shutil.copytree(d, out / "code", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")); d = out / "code"
    GAMES.update(games.load()); names = list(names or games.in_loop(GAMES))
    for g in names:                             # an added game's file can be edited: scores from before the edit no longer count
        if GAMES[g]["group"] != "added": continue
        now = hashlib.sha256(json.dumps({k: v for k, v in GAMES[g].items() if k not in ("human", "first")}, sort_keys=True).encode()).hexdigest(); mark = out / f"{g}.def"
        if not mark.exists() or mark.read_text() != now: [f.unlink() for f in out.glob(f"{g}-s*.json")]; mark.write_text(now)
    todo = [(g, s) for g in sorted(names, key=lambda g: SLOW.index(g) if g in SLOW else 99) for s in seeds
            if not ((out / f"{g}-s{s}.json").exists() and json.loads((out / f"{g}-s{s}.json").read_text()).get("seconds") == seconds)]
    total, done, lock, t0, free = len(todo), [0], Lock(), time.time(), list(range(jobs))
    def status(state): (ROOT / "runs/live/status.json").write_text(json.dumps({"version": version, "run": out.name, "done": done[0], "total": total, "state": state, "since": t0}))
    status("playing")
    def one(job):
        with lock: slot = free.pop()
        cmd = [sys.executable, str(ROOT / "lab/worker.py"), "--harness", str(d), "--jobs", json.dumps([job]), "--out", str(out),
               "--seconds", str(seconds), "--live", str(ROOT / f"runs/live/slot{slot}")] + (["--record"] if record else []) + (["--frames", frames] if frames else [])
        p = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
        with lock: free.append(slot); done[0] += 1; status("playing")
        if not quiet: print(p.stdout.strip() or p.stderr[-800:], flush=True)
    with ThreadPoolExecutor(jobs) as ex: list(ex.map(one, todo))
    status("idle")
    res = {(g, s): json.loads((out / f"{g}-s{s}.json").read_text()) for g in names for s in seeds}
    for (g, s), r in res.items(): r["score"] = min(1.0, r["raw"] / (target(GAMES[g], seconds) or 1e9))       # so a changed reference needs no replay
    return res, out

def table(res):
    by = {}
    for (g, s), r in res.items(): by.setdefault(g, []).append(r)
    return {g: {"score": sum(r["score"] for r in rs) / len(rs), "raw": [r["raw"] for r in rs]} for g, rs in by.items()}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("version"); ap.add_argument("--games"); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--seconds", type=float, default=60); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--record", action="store_true")
    ap.add_argument("--frames", choices=("auto", "on", "off"), help="photograph the pictures between decisions: while the agent reads them (auto), always, or never")
    a = ap.parse_args()
    res, out = evaluate(a.version, a.games.split(",") if a.games else None, [int(x) for x in a.seeds.split(",")], a.seconds, a.jobs, a.record, frames=a.frames)
    t = table(res)
    for g, r in sorted(t.items(), key=lambda kv: -kv[1]["score"]): print(f"{g:12} {r['score']:.3f}  raw {r['raw']}")
    bad = [r for r in res.values() if r.get("failed") or r.get("crashes") or r.get("refused")]
    print(f"MEAN {sum(r['score'] for r in t.values()) / len(t):.4f}   episodes with problems: {len(bad)}   {out}")
    for r in bad[:6]: print("  ", r["game"], r["seed"], r.get("failed") or r.get("crashes") or r.get("refusals"))
