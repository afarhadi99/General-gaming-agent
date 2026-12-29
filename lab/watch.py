"""How one run went, a line per seed:   python lab/watch.py runs/<run> pacman"""
import json, sys
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob(sys.argv[2] + "-s*.jsonl")):
    L = [json.loads(l) for l in f.read_text().splitlines()]; n = {}
    for x in L: k = " ".join(w for w in x["note"].split()[:3] if not w[:1].isdigit())[:26] if "(" not in x["note"] else x["note"].split("(")[1].split(")")[0]; n[k] = n.get(k, 0) + .2
    print(f.stem, "scores", [int(x["score"]) for x in L[::25]], int(L[-1]["score"]), "|", ", ".join(f"{k} {v:.0f}s" for k, v in sorted(n.items(), key=lambda z: -z[1])[:7]), "| slowest replies", sorted(x["ms"] for x in L)[-3:])
