"""Does the same version and seed give exactly the same game? Plays each game several times at once on a busy computer and
compares every picture, action and score.    python lab/repeat.py v03 radius,trex [times] [seed]"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import games
R = Path(__file__).resolve().parent.parent; v, names = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 4; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
names = [k for k, g in games.load().items() if g.get("group") != "held_out"] if names == "all" else names.split(",")
folder = R / "harness" if v == "work" else R / "versions" / v; bad = 0
for g in names:
    with tempfile.TemporaryDirectory() as t:
        ps = [subprocess.Popen([sys.executable, str(R / "lab/worker.py"), "--harness", str(folder), "--jobs", json.dumps([[g, seed]]), "--out", f"{t}/{i}", "--seconds", os.environ.get("SECONDS_EACH", "20")],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONHASHSEED": "0"}) for i in range(n)]
        [p.wait() for p in ps]; runs = [[json.loads(l) for l in open(f"{t}/{i}/{g}-s{seed}.jsonl")] for i in range(n)]
        diff = []
        for b in runs[1:]:
            for key in ("pic", "peeks", "params", "score"):
                at = next((x["t"] for x, y in zip(runs[0], b) if x.get(key) != y.get(key)), None)
                if at is not None: diff.append(f"{key} from {at}s"); break
        bad += bool(diff); print(f"{g:12} {'identical in all ' + str(n) + ' runs' if not diff else 'DIFFERS: ' + ', '.join(diff)}   score {[r[-1]['score'] for r in runs]}", flush=True)
sys.exit(bool(bad))
