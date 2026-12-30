"""Show the launch skill a recorded run again and print what it learned from every shot (no browser needed):
python lab/dev/launch_replay.py runs/<run>/<game>-s10 [last second] [harness folder]. Record the run with --record."""
import sys, json; from pathlib import Path; ROOT = Path(__file__).resolve().parent.parent.parent
run = Path(sys.argv[1]); T = float(sys.argv[2]) if len(sys.argv) > 2 else 60; sys.path[:0] = [str(Path(sys.argv[3]).resolve()) if len(sys.argv) > 3 else str(ROOT / "harness"), str(ROOT / "lab")]
import numpy as np, games
from agent import Agent; from protocol import Observation, TOOLS
import launch
g = games.load()[run.name.rsplit("-s", 1)[0]]; A = Agent(); learn, watch = launch.Launch.learn, launch.Launch.watch; now = [0]
def show(s):
    was = s.at; learn(s)
    print(f"   {now[0]:.1f} {s.result}: from ({was[0]:.0f},{was[1]:.0f}) now ({s.at[0]:.0f},{s.at[1]:.0f}) r{s.r:.0f} picture {s.picture is not None} shift {s.shift[0]:.0f},{s.shift[1]:.0f} lost {s.lost_camera} raw {s.raw} carry {[round(c, 2) for c in s.carry]} sign {s.sign} golf {s.golf} off {s.off():.2f} grip {s.grip[0]:.0f},{s.grip[1]:.0f} curve {tuple(round(float(c), 1) for c in getattr(s, 'curve', ()))} grav {tuple(round(q) for q in s.grav())} lag {s.lag} last v {s.speeds[-1][1] if s.speeds else 0:.0f}")
    print("      seen", [(round(o[0], 2), [tuple(int(v) for v in p) for p in o[1][:4]]) for o in s.obs[:9]]); print("      path", [tuple(int(v) for v in p) for p in s.path][:12], "walls", [tuple(int(v) for v in c) for c in s.wall_cols], "targets", [(round(w, 2), int(p.x), int(p.y), int(p.r)) for w, p in s.targets[:4]])
launch.Launch.learn = show; note = ""; log = [json.loads(l) for l in run.with_suffix(".jsonl").read_text().splitlines()]
for f, l in zip(sorted(run.glob("*.jpg")), log):
    now[0] = t = l["t"]
    if t > T: break
    a = A.step(Observation(f.read_bytes(), t, dict(description=g["description"], controls=g["controls"], remaining_s=60 - t, width=g["viewport"][0], height=g["viewport"][1], fps=20, grid_frames=4), [], [], {"ok": True}), TOOLS)
    if A.note != note and "watching" not in A.note: note = A.note; print(f"{t:.1f} {note} | score {l['score']}" + ("" if a.params == l["params"] else "  (differs from the recording from here on)"))
