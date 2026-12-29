"""Shows what a skill sees on frames saved with --record:   python lab/offline.py runs/<run>/<game>-s10 out.jpg start count"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [__import__("os").environ.get("HARNESS", str(ROOT / "harness")), str(ROOT / "lab")]
import cv2, numpy as np
from agent import Agent
from protocol import Observation, TOOLS
d = Path(sys.argv[1]); gid = d.name.rsplit("-s", 1)[0]; import games; g = games.load()[gid]; w, h = g["viewport"]
fs = sorted(d.glob("*.jpg")); st, n = int(sys.argv[3]), int(sys.argv[4]); a = Agent(); tiles = []; done = [json.loads(l) for l in d.with_suffix('.jsonl').read_text().splitlines()] if d.with_suffix('.jsonl').exists() else []; way = None
for i, f in enumerate(fs[:st + n]):
    if i and done and done[i - 1]["tool"] != "skip":                    # the recording shows what THAT agent pressed, so tell the skill that
        ks = [k for q in done[i - 1]["params"].get("steps", []) for k in q["keys"] if k.startswith("Arrow")]; way = ks[0][5:].lower() if ks else None
    if hasattr(a, "skill") and hasattr(a.skill, "dir"): a.skill.dir = way
    b = f.read_bytes(); a.step(Observation(b, i * .2, {"description": g["description"], "controls": g["controls"], "remaining_s": 60 - i * .2, "width": w, "height": h}), TOOLS)
    if i < st: continue
    im = cv2.imdecode(np.frombuffer(b, np.uint8), 1); s = a.skill
    if hasattr(s, "marks"):
        for x, y, c in s.marks(): cv2.circle(im, (int(x), int(y)), 9, c, 3)
    CROP = [int(v) for v in sys.argv[5].split(',')] if len(sys.argv) > 5 else None
    if CROP: im = im[CROP[1]:CROP[3], CROP[0]:CROP[2]]
    im = cv2.resize(im, (240, 240 * im.shape[0] // im.shape[1])); cv2.putText(im, f"{i*.2:.1f} {a.note[:34]}", (3, 11), 0, .33, (0, 0, 255), 1); tiles.append(im)
while len(tiles) % 7: tiles.append(np.full_like(tiles[0], 255))
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(tiles[i:i + 7]) for i in range(0, len(tiles), 7)]))
