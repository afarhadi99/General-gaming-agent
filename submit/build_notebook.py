"""Writes submission.ipynb: the agent in harness/ as a Kaggle notebook.

    python submit/build_notebook.py              # the working copy
    python submit/build_notebook.py v07          # a saved version
    python submit/build_notebook.py v16 --gpu    # with a vision model behind the skills: writes submission_gpu.ipynb instead
    python submit/build_notebook.py v18 --drex   # with the decision model Drex Max beside the skills: writes submission_drex.ipynb instead

On Kaggle: create a notebook, choose File > Import Notebook, attach the competition's data, turn the internet off, choose
the accelerator RTX Pro 6000, press Save & Run All, then Submit to Competition. One submission a day; the score takes about 6 hours.
ALWAYS choose that accelerator, also without a model: on a computer without a graphics card some games are drawn at a third of their speed, and the
competition ends every game after 14 real minutes, so most of the ten minutes would never be played. The ones with a model need the inputs listed at their top.
"""
import base64, json, sys, zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

SETUP = '''# The attached competition data holds the game interface (gga/) and the server that plays the games (kaggle_evaluation/).
import os, sys
from pathlib import Path
FOUND = sorted(Path("/kaggle/input").rglob("gga/protocol.py"))
assert FOUND, "Attach the competition's data to this notebook: Add Input > Competition"
DATA = FOUND[0].parent.parent
sys.path.insert(0, str(DATA)); os.environ["PYTHONPATH"] = f"{DATA}:" + os.environ.get("PYTHONPATH", "")
Path("/kaggle/working/harness").mkdir(parents=True, exist_ok=True)
import cv2, numpy; print("data:", DATA, "| cv2", cv2.__version__, "| numpy", numpy.__version__)'''

AGENT = '''"""What the competition loads. The player itself is in harness/."""
import sys
sys.path.insert(0, "/kaggle/working/harness")
from player import Agent as Player
import skills

class Agent(Player):
    """The player with a safety net: a skill that keeps failing is swapped for simple play, so no game is spent doing nothing."""
    failed = 0
    def new_game(self, info): self.failed = 0; super().new_game(info)
    def step(self, obs, tools):
        try: a = super().step(obs, tools); self.failed = 0; return a
        except Exception:
            self.failed += 1
            if self.failed == 3 and hasattr(self, "eye"): self.skill = skills.Wander(self); self.mode = "play"
            raise                                        # the competition plays "skip" for this one reply'''

UNPACK = '''# The player: every file of @FROM@ in the repository named above, where it can be read. Packed here because it is too long for a notebook.
import base64, json, zlib
PACK = """
@DATA@
"""
for name, text in json.loads(zlib.decompress(base64.b64decode(PACK))).items(): Path("/kaggle/working/harness", name).write_text(text)
print(sorted(p.name for p in Path("/kaggle/working/harness").iterdir()))'''

TRY = '''# A quick rehearsal: thirty made-up pictures through the real agent and the real action check.
import importlib.util, cv2, numpy as np
spec = importlib.util.spec_from_file_location("agent", "/kaggle/working/agent.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
from gga.protocol import Observation
import inspect
fields = inspect.signature(Observation).parameters
player, used = mod.Agent(), {}
for brief, keys in (("Eat the dots in the maze and avoid the ghosts.", "Arrow keys steer. Press Enter to start."), ("Shoot the rocks.", "Space fires, arrow keys turn.")):
    for i in range(30):
        img = np.full((480, 640, 3), 25, np.uint8); cv2.rectangle(img, (40 + 12 * i, 200), (70 + 12 * i, 230), (0, 220, 255), -1); jpg = cv2.imencode(".jpg", img)[1].tobytes()
        known = dict(image=jpg, elapsed_s=i * .2, info=dict(description=brief, controls=keys, remaining_s=600 - i * .2, width=640, height=480), frames=[], history=[], last_action={})
        a = player.step(Observation(**{k: v for k, v in known.items() if k in fields}), []); used[a.tool] = used.get(a.tool, 0) + 1
print("rehearsal fine:", used)'''

MODEL = '''# The vision model starts in the background, as a program of its own. If it never comes up, the skills play alone, as in the version without a GPU.
import subprocess, sys, time
from pathlib import Path
LOG = Path("/kaggle/working/model.log"); server = subprocess.Popen([sys.executable, "/kaggle/working/model_server.py", "/kaggle/working/harness"], stdout=open(LOG, "w"), stderr=subprocess.STDOUT, start_new_session=True)
READY, end = Path("/kaggle/working/harness/model.json"), time.time() + 60 * @WAIT@            # Kaggle wants us to be ready within 15 minutes. Waiting a while costs nothing and gives the first game the model too
while not READY.exists() and server.poll() is None and time.time() < end: time.sleep(2)
print(LOG.read_text()[-3000:]); print("the model is ready" if READY.exists() else "starting without the model; it joins in when it is ready")'''

INPUTS = """

It also has a vision model for games that none of its skills know. Turn the internet off, choose the accelerator RTX Pro 6000, and attach:
the competition; the datasets `dfranzen/pennyroyal-v253`; the models `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` and
`dfranzen/albucino-qwen3-8-flash-next-drafter`; the notebook output `ozertuu/gga-0-414-sglang-cache-builder` (optional, saves minutes).

Credits: the model is Qwen3.8-Flash-Next, prepared and served the way dfranzen worked out. The idea of a fast actor beside a slow coach comes from
the public notebooks of nihilisticneuralnet, lightningv08, kindasomethin and ozertuu. The code here is our own."""

DREX = '''# The decision model starts in the background, as a program of its own. If it never comes up, or dies later, the skills play alone, as in the version without a GPU.
import json, os, subprocess, sys, threading, time, urllib.request
from pathlib import Path
LOG, URL = Path("/kaggle/working/drex.log"), "http://127.0.0.1:8101"
Path("/kaggle/working/harness/model.json").write_text(json.dumps({"choose": URL}))      # the player looks there by itself until somebody answers
def is_up():
    try: return urllib.request.urlopen(URL + "/v1/models", timeout=3).status == 200
    except Exception: return False
done = threading.Event()
def keep_going():
    """Starts it again if it stops, three times at most."""
    for n in range(3):
        if done.is_set(): return
        with open(LOG, "a") as f: p = subprocess.Popen([sys.executable, "/kaggle/working/decision_server.py", "drex", "8101", *os.environ.get("DREX_EXTRA", "").split()], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        p.wait(); open(LOG, "a").write(f"it stopped with code {p.returncode} (start {n + 1} of 3)\\n"); time.sleep(5)
keeper = threading.Thread(target=keep_going, daemon=True); keeper.start()
end = time.time() + 60 * float(os.environ.get("DREX_WAIT", @WAIT@))                     # Kaggle wants us to be ready within 15 minutes
while keeper.is_alive() and time.time() < end and not is_up(): time.sleep(1)
print(LOG.read_text()[-3000:] if LOG.exists() else "no log"); print("the model is ready" if is_up() else "starting without the model; it joins in when it is ready")'''

DREX_INPUTS = """

Beside the skills it has a decision model that says what kind of page is on the screen, and which skill comes next when one gets nowhere. Turn the internet off,
choose the accelerator RTX Pro 6000, and attach the competition and the model `nace-ai/drex-max/Transformers/v1/1`.

Credits: Drex Max is by Nace.AI (Open RAIL-M licence). How to load and ask it follows the starter notebook of martynaplomecka. The code here is our own."""

CARD = """

**Choose the accelerator RTX Pro 6000 before you submit, whether or not there is a model.** The games are drawn on this computer, and without a graphics card some
of them run at a third of their speed. The competition ends every game after 14 real minutes, so most of it would never be played."""

SERVE = '''# Last cell, always run: plays all 32 games in the scored rerun, and writes a placeholder otherwise.
import subprocess
try: card = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, capture_output=True, timeout=60).stdout.strip()
except Exception: card = ""
print("graphics card:", card) if card else print("!" * 100 + "\\nWARNING: THERE IS NO GRAPHICS CARD. Some games will run at a third of their speed and be cut off before half of their time is played.\\n"
      "Do not submit this version. Choose the accelerator RTX Pro 6000 (Session options) and save again.\\n" + "!" * 100, flush=True)
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
server = GGAInferenceServer()
server.run()
if "done" in globals() and not os.environ.get("KAGGLE_IS_COMPETITION_RERUN"): done.set(); subprocess.run(["pkill", "-f", "decision_server.py"]); print("not the scored run: the decision model is switched off")'''

def pack(src):
    """The cell that writes the player's files."""
    files = {}
    for f in sorted([*src.glob("*.py"), *src.glob("*.json")]): files["player.py" if f.name == "agent.py" else f.name] = f.read_text(); assert "/home/" not in f.read_text(), f
    text = base64.b64encode(zlib.compress(json.dumps(files).encode(), 9)).decode(); lines = "\n".join(text[k:k + 200] for k in range(0, len(text), 200))      # Kaggle notebooks can hold about 1 MB
    return UNPACK.replace("@DATA@", lines).replace("@FROM@", str(src.relative_to(ROOT)))

def build(src, gpu=False, wait=8, drex=False):
    wait = 11 if gpu else wait                                                          # the vision model needs six or seven minutes
    cells = [("markdown", f"# Generalist Gaming Agent\n\nOne agent for browser games it has never seen. It reads the brief, picks a skill for that kind of game, and plays from the picture alone. "
              f"{'The skills come first.' if gpu or drex else 'No model.'} Built from `{src.relative_to(ROOT)}` of https://github.com/afarhadi99/General-gaming-agent" + CARD + (INPUTS if gpu else DREX_INPUTS if drex else "")), ("code", SETUP)]
    cells.append(("code", pack(src)))
    cells += [("code", "%%writefile /kaggle/working/agent.py\n" + AGENT), ("code", TRY)]
    if gpu: assert (src / "model_player.py").exists(), f"{src} has no model player: build a newer version"; cells += [("code", "%%writefile /kaggle/working/model_server.py\n" + (ROOT / "submit/model_server.py").read_text()), ("code", MODEL.replace("@WAIT@", str(wait)))]
    if drex: assert (src / "deciders.py").exists(), f"{src} cannot use the decision model: build a newer version"; cells += [("code", "%%writefile /kaggle/working/decision_server.py\n" + (ROOT / "submit/decision_server.py").read_text()), ("code", DREX.replace("@WAIT@", str(wait)))]
    cells.append(("code", SERVE))
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
            "cells": [{"cell_type": k, "id": f"c{i}", "metadata": {}, "source": s.splitlines(True), **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(cells)]}

if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]; gpu, drex = "--gpu" in sys.argv, "--drex" in sys.argv; v = names[0] if names else "work"; src = ROOT / ("harness" if v == "work" else f"versions/{v}"); out = ROOT / f"submit/submission{'_gpu' if gpu else '_drex' if drex else ''}.ipynb"
    out.write_text(json.dumps(build(src, gpu, drex=drex), indent=1)); print("wrote", out.relative_to(ROOT), f"{out.stat().st_size / 1000:.0f} KB from {src.relative_to(ROOT)}")
