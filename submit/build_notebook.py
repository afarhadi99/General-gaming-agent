"""Writes submission.ipynb: the agent in harness/ as a Kaggle notebook.

    python submit/build_notebook.py              # the working copy
    python submit/build_notebook.py v07          # a saved version

On Kaggle: create a notebook, choose File > Import Notebook, attach the competition's data, turn the internet off, leave the
accelerator on None, press Save & Run All, then Submit to Competition. One submission a day; the score takes about 6 hours.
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

SERVE = '''# Last cell, always run: plays all 32 games in the scored rerun, and writes a placeholder otherwise.
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
server = GGAInferenceServer()
server.run()'''

def pack(src):
    """The cell that writes the player's files."""
    files = {}
    for f in sorted([*src.glob("*.py"), *src.glob("*.json")]): files["player.py" if f.name == "agent.py" else f.name] = f.read_text(); assert "/home/" not in f.read_text(), f
    text = base64.b64encode(zlib.compress(json.dumps(files).encode(), 9)).decode(); lines = "\n".join(text[k:k + 200] for k in range(0, len(text), 200))      # Kaggle notebooks can hold about 1 MB
    return UNPACK.replace("@DATA@", lines).replace("@FROM@", str(src.relative_to(ROOT)))

def build(src):
    cells = [("markdown", f"# Generalist Gaming Agent\n\nOne agent for browser games it has never seen. It reads the brief, picks a skill for that kind of game, and plays from the picture alone. "
              f"No model and no GPU. Built from `{src.relative_to(ROOT)}` of https://github.com/afarhadi99/General-gaming-agent"), ("code", SETUP)]
    cells.append(("code", pack(src)))
    cells += [("code", "%%writefile /kaggle/working/agent.py\n" + AGENT), ("code", TRY), ("code", SERVE)]
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
            "cells": [{"cell_type": k, "id": f"c{i}", "metadata": {}, "source": s.splitlines(True), **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(cells)]}

if __name__ == "__main__":
    v = sys.argv[1] if len(sys.argv) > 1 else "work"; src = ROOT / ("harness" if v == "work" else f"versions/{v}"); out = ROOT / "submit/submission.ipynb"
    out.write_text(json.dumps(build(src), indent=1)); print("wrote", out.relative_to(ROOT), f"{out.stat().st_size / 1000:.0f} KB from {src.relative_to(ROOT)}")
