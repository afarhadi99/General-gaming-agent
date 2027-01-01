"""A private notebook that scores us the way the competition does, with the four sample games: python submit/build_gateway_check.py v14 out.ipynb [minutes] [games] [--drex | --gpu]

Kaggle's own gateway runs in one program and our submitted agent in another, all games one after the other with one agent. That is as close to the scored run
as we can get: only the readers of the scores are not public, so the pictures show them. No accelerator, no internet, submits nothing.
With --drex the decision model runs beside it, started by the same cells as in the submission: then it needs the accelerator RTX Pro 6000 and nace-ai/drex-max.
With --gpu it is the vision model: the same accelerator, and the inputs of submission_gpu.ipynb."""
import json, sys
from build_notebook import AGENT, DREX, MODEL, ROOT, SETUP, pack

LOG = '''

class Agent(Agent):
    """The same agent, writing down how each reply went."""
    n = 0; game = "?"
    def step(self, obs, tools):
        import json, time
        t = time.perf_counter(); err = a = None; self.game = obs.info.get("game_id") or self.game
        try: a = super().step(obs, tools); return a
        except Exception as e: err = repr(e)[:300]; raise
        finally:
            la = obs.last_action or {}; f = "/kaggle/working/gate_" + str(self.game)
            with open(f + ".jsonl", "a") as out: out.write(json.dumps(dict(t=round(obs.elapsed_s, 2), ms=round((time.perf_counter() - t) * 1000), seen=la.get("wall_latency_s"), refused=la.get("error"), skill=getattr(getattr(self, "skill", None), "name", None), note=getattr(self, "note", "")[:80], err=err, pics=[len(obs.image), len(obs.frames), len(obs.history)])) + "\\n")
            if self.n % 150 == 0 or obs.info.get("remaining_s", 9) < 1: open(f"{f}_{int(obs.elapsed_s):03d}.jpg", "wb").write(obs.image)
            self.n += 1
'''
RUN = '''import json, os, subprocess, sys, time
from pathlib import Path
KIT = next(iter(sorted(Path("/kaggle/input").rglob("kit/wheels"))), None); W = Path("/kaggle/working")
if KIT:
    subprocess.run(f"cp -r {KIT.parent}/browsers /tmp/ && chmod -R +x /tmp/browsers; dpkg -i {KIT.parent}/debs/*.deb > /dev/null 2>&1; {sys.executable} -m pip install -q --no-index --find-links {KIT} playwright", shell=True); os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "/tmp/browsers"
subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(2)
(W / "agent.py").write_text(AGENT); (W / "serve.py").write_text("import sys; sys.path.insert(0, sys.argv[1])\\nfrom kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer\\nGGAInferenceServer().run()\\n")
(W / "gate.py").write_text("""import sys, os; sys.path.insert(0, sys.argv[1])
from pathlib import Path
from playwright.async_api import BrowserType
real, exe = BrowserType.launch, "/opt/pw-browsers/chromium"
if Path(exe).exists(): BrowserType.launch = lambda self, **k: real(self, **{**k, "executable_path": exe})
from kaggle_evaluation.gga_gateway import GGAGateway
g = GGAGateway(); print("order:", g._select_games(), flush=True)
for score, row in g.generate_game_results(): print("ROW", row.item(), score.item(), flush=True)
""")
env = {**os.environ, "KAGGLE_IS_COMPETITION_RERUN": "1", "GGA_ROOT": str(DATA), "DISPLAY": ":99", "GGA_MINUTES": "@MINUTES@", "GGA_GAMES": "@GAMES@"}
s = subprocess.Popen([sys.executable, "-u", str(W / "serve.py"), str(DATA)], env=env, stdout=open(W / "serve.log", "w"), stderr=subprocess.STDOUT, cwd=W)
g = subprocess.Popen([sys.executable, "-u", str(W / "gate.py"), str(DATA)], env={k: v for k, v in env.items() if k != "KAGGLE_IS_COMPETITION_RERUN"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=W)
for line in g.stdout: print(line[:300], end="", flush=True)
g.wait(); s.terminate(); print("--- the agent's side:"); print((W / "serve.log").read_text()[-1500:])
for f in sorted(W.glob("gate_*.jsonl")):
    L = [json.loads(l) for l in open(f)]; ms = sorted(x["ms"] for x in L); seen = sorted(x["seen"] * 1000 for x in L if x["seen"] is not None) or [0]; q = lambda v, p: v[min(len(v) - 1, int(len(v) * p))]; step = [round(b["t"] - a["t"], 1) for a, b in zip(L, L[1:])]
    print(f"{f.stem[5:]:20} {len(L)} replies up to {L[-1]['t']} s | we took {q(ms, .5)} ms, 95% under {q(ms, .95)} | the game saw {q(seen, .5):.0f} ms, 95% under {q(seen, .95):.0f} | replies one step late or more: {sum(d > .25 for d in step) / max(1, len(step)):.1%} | errors {sum(bool(x['err']) for x in L)} | refused {sum(bool(x['refused']) for x in L)} | {L[-1]['pics']}", flush=True)
'''
if __name__ == "__main__":
    drex, gpu = "--drex" in sys.argv, "--gpu" in sys.argv; sys.argv = [a for a in sys.argv if a not in ("--drex", "--gpu")]; v, out = sys.argv[1:3]; minutes = sys.argv[3] if len(sys.argv) > 3 else "10"; games = sys.argv[4] if len(sys.argv) > 4 else "all"
    code = [SETUP, pack(ROOT / ("harness" if v == "work" else f"versions/{v}")), *(["%%writefile /kaggle/working/decision_server.py\n" + (ROOT / "submit/decision_server.py").read_text(), DREX.replace("@WAIT@", "10")] if drex else ["%%writefile /kaggle/working/model_server.py\n" + (ROOT / "submit/model_server.py").read_text(), MODEL.replace("@WAIT@", "12")] if gpu else []), "AGENT = " + repr(AGENT + LOG) + "\n" + RUN.replace("@MINUTES@", minutes).replace("@GAMES@", games)]
    cells = [{"cell_type": "markdown", "id": "m", "metadata": {}, "source": [f"# Our agent in the competition's own scoring program (private)\n\n`versions/{v}`, the sample games only. Submits nothing."]}] + [{"cell_type": "code", "id": f"c{i}", "metadata": {}, "source": c.splitlines(True), "outputs": [], "execution_count": None} for i, c in enumerate(code)]
    open(out, "w").write(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}, "cells": cells})); print("wrote", out)
