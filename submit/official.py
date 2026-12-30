"""Plays one of the competition's own sample games in Kaggle's official runner, with a log line for every reply.

    python submit/official.py <data folder> <game> <minutes> <out folder> [harness folder]

The data folder is the unpacked download from the competition's Data page (it holds gga/ and games.json). Join the competition to get it, and keep it
to yourself: its rules don't allow sharing it, so it must never be committed. Replies count against the real clock here, so run one game at a time on a
computer that does nothing else. Pictures (one every 5 seconds, and last.jpg), steps.jsonl and run.log end up in the out folder. Without a
screen it needs Mesa's EGL (apt-get install libegl-mesa0 libegl1), or games are drawn at half speed and some not at all."""
import json, os, shutil, statistics, subprocess, sys
from pathlib import Path

WRAP = '''import sys, json, time, traceback
OUT = {out!r}
sys.path.insert(0, OUT + "/harness")
from player import Agent as Player
class Agent(Player):
    n = 0
    def step(self, obs, tools):
        t = time.perf_counter(); err = a = None
        try: a = super().step(obs, tools)
        except Exception: err = traceback.format_exc()[-900:]
        with open(OUT + "/steps.jsonl", "a") as f: f.write(json.dumps(dict(t=round(obs.elapsed_s, 2), ms=round((time.perf_counter() - t) * 1000), skill=self.skill.name, note=self.note[:120], points=self.watcher.points, sure=self.watcher.sure, refused=obs.last_action.get("error"), tool=a and a.tool, params=a and a.params, err=err)) + "\\n")
        if self.n % 25 == 0: open(f"{{OUT}}/{{self.n:05d}}.jpg", "wb").write(obs.image)
        if obs.info.get("remaining_s", 9) < 1: open(OUT + "/last.jpg", "wb").write(obs.image)
        self.n += 1
        if err: raise RuntimeError("see steps.jsonl")
        return a
'''
LAUNCH = '''import sys
if __name__ == "__main__":        # the runner starts this file a second time, for the agent
    sys.path.insert(0, sys.argv.pop(1))
    from pathlib import Path
    from playwright.async_api import BrowserType
    real, exe = BrowserType.launch, "/opt/pw-browsers/chromium"
    if Path(exe).exists(): BrowserType.launch = lambda self, **k: real(self, **{**k, "executable_path": exe})
    import gga.game
    gga.game.WALL_SLACK_S = 3000.0      # a computer that draws slower than real time still gets to the end; replies are timed as before
    gga.game.main()
'''

if __name__ == "__main__":
    data, game, minutes, out = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], Path(sys.argv[4]).resolve()
    harness = Path(sys.argv[5] if len(sys.argv) > 5 else Path(__file__).parent.parent / "harness").resolve()
    out.mkdir(parents=True, exist_ok=True); shutil.rmtree(out / "harness", ignore_errors=True); (out / "steps.jsonl").unlink(missing_ok=True)
    shutil.copytree(harness, out / "harness", ignore=shutil.ignore_patterns("__pycache__")); (out / "harness/agent.py").rename(out / "harness/player.py")
    (out / "agent.py").write_text(WRAP.format(out=str(out))); (out / "launch.py").write_text(LAUNCH)
    with open(out / "run.log", "w") as log:
        subprocess.run([sys.executable, str(out / "launch.py"), str(data), "--game", game, "--agent", str(out / "agent.py"), "--minutes", minutes], cwd=data, stdout=log, stderr=log,
                       env={**os.environ, "GGA_HEADLESS": os.environ.get("GGA_HEADLESS", "1"), "PYTHONPATH": str(data)})
    steps = [json.loads(l) for l in open(out / "steps.jsonl")] if (out / "steps.jsonl").exists() else []
    ms = sorted(s["ms"] for s in steps) or [0]
    print(f"{game}: {len(steps)} replies up to {steps[-1]['t'] if steps else 0} s of play | median {statistics.median(ms):.0f} ms, 95% under {ms[int(len(ms) * .95)]} ms, slowest {ms[-1]} ms"
          f" | over 130 ms: {sum(m > 130 for m in ms)} | errors {sum(bool(s['err']) for s in steps)} | refused {sum(bool(s['refused']) for s in steps)}")
    print("last line of run.log:", (open(out / "run.log").read().strip().splitlines() or [""])[-1][:300])
