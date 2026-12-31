"""Tests the general player alone: every special skill is switched off, so this shows how we do in games no skill fits.

    python lab/general.py walk,press --seeds 10,11 --seconds 60       the games of these ways of playing (see harness/hands.py), or: all
    python lab/general.py --games trex,floppy                         these games

For every game: the general player's points as a share of the game's target, and which way of playing it was taken for."""
import argparse, collections, json, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import evaluate, games, hands
from brief import Brief
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ways", nargs="?", default="all"); ap.add_argument("--games"); ap.add_argument("--seeds", default="10,11"); ap.add_argument("--seconds", type=float, default=60); ap.add_argument("--jobs", type=int, default=4); o = ap.parse_args()
    G = games.load(); W = {k: hands.way(Brief(g["description"], g["controls"])) for k, g in G.items() if g["group"] != "held_out"}
    names = o.games.split(",") if o.games else [k for k, w in W.items() if o.ways == "all" or w in o.ways.split(",")]
    d = ROOT / "versions/try_general"; shutil.rmtree(d, ignore_errors=True); shutil.copytree(ROOT / "harness", d, ignore=shutil.ignore_patterns("__pycache__")); p = d / "params.json"; p.write_text(json.dumps({**json.loads(p.read_text()), "general": "wander"}))
    seeds = [int(s) for s in o.seeds.split(",")]; res = evaluate.evaluate("try_general", names, seeds, o.seconds, o.jobs); res = res[0] if isinstance(res, tuple) else res; by = collections.defaultdict(list)
    out = ROOT / "runs" / (f"try_general-{evaluate.fingerprint(d)}" + (f"-{o.seconds:g}s" if o.seconds != 60 else ""))
    for g in names:
        t = evaluate.target(G[g], o.seconds); r = [json.loads((out / f"{g}-s{s}.json").read_text()) for s in seeds if (out / f"{g}-s{s}.json").exists()]
        if r and t: by[W[g]].append((sum(min(1, max(0, x["raw"]) / t) for x in r) / len(r), g, [round(x["raw"], 1) for x in r], sum(len(x["crashes"]) for x in r)))
    print()
    for w, v in sorted(by.items(), key=lambda q: str(q[0])): print(f"{str(w):6} {sum(x[0] for x in v) / len(v):.3f}  " + "  ".join(f"{g} {s:.2f} {raw}{' CRASHED' if c else ''}" for s, g, raw, c in sorted(v)))
