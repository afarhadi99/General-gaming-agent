"""Tries several settings on practice seeds, which are never used for judging:
   python lab/sweep.py pacman 10-17 "danger_cells=4,race_cost=0" "race_cost=25" ..."""
import json, shutil, sys
from evaluate import ROOT, evaluate, GAMES
from pathlib import Path
names = sys.argv[1].split(","); a, b = sys.argv[2].split("-"); seeds = list(range(int(a), int(b) + 1))
todo = []
for i, setting in enumerate(sys.argv[3:]):                       # copy everything first, so edits made meanwhile cannot leak in
    d = ROOT / "versions" / f"try{i}"; shutil.rmtree(d, ignore_errors=True); shutil.copytree(ROOT / "harness", d, ignore=shutil.ignore_patterns("__pycache__")); p = json.loads((d / "params.json").read_text())
    p.update({k: float(v) for k, v in (kv.split("=") for kv in setting.split(",") if "=" in kv)}); (d / "params.json").write_text(json.dumps(p, indent=1)); todo.append((d, setting))
for d, setting in todo:
    res, _ = evaluate(d.name, names, seeds, quiet=True); shutil.rmtree(d)
    for g in names: raw = [res[g, s]["raw"] for s in seeds]; print(f"{setting or 'as it is':52} {g:10} average {sum(raw) / len(raw):7.0f}   {[int(r) for r in raw]}", flush=True)
