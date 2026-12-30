"""Packs submit/gpu_test.py and all it needs into one private notebook: python submit/make_pages.py runs/pages
    python submit/build_gpu_test.py runs/pages submit/gpu_test.ipynb                    # the vision model Qwen3.8-Flash-Next
    python submit/build_gpu_test.py runs/pages submit/gpu_choice_test.ipynb choice      # Drex Max and Gemma 4, side by side
    python submit/build_gpu_test.py none submit/gpu_whole_test.ipynb whole             # the whole agent as submitted, with Drex Max, against itself without
    python submit/build_gpu_test.py none submit/gpu_play_test.ipynb play               # does Drex Max play better than our general player?

The pictures come from our own made-up games (submit/make_pages.py). Keep the notebook private on Kaggle. It needs the accelerator RTX Pro 6000, no internet,
and the inputs listed at its top. It ends by itself after 90 (play: 60) minutes at the latest."""
import base64, io, json, lzma, sys, tarfile
from pathlib import Path
from build_notebook import INPUTS, ROOT

RUN = '''# Everything happens here. Results are printed as tables, and kept in results.json.
import os, subprocess, sys
from pathlib import Path
DATA = sorted(Path("/kaggle/input").rglob("gga/protocol.py"))[0].parent.parent; KIT = next(iter(sorted(Path("/kaggle/input").rglob("kit/wheels"))), None)
env = {**os.environ, "PYTHONPATH": str(DATA), "DISPLAY": ":99", "PLAYWRIGHT_BROWSERS_PATH": "/tmp/browsers"}
if KIT:                                                                     # the competition's own browser, for the sample games
    subprocess.run(f"cp -r {KIT.parent}/browsers /tmp/ && chmod -R +x /tmp/browsers; dpkg -i {KIT.parent}/debs/*.deb > /dev/null 2>&1; {sys.executable} -m pip install -q --no-index --find-links {KIT} playwright compressed-tensors", shell=True)
    try: subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError: print("no Xvfb here: the sample games may be slow or fail")
p = subprocess.Popen([sys.executable, "-u", "/kaggle/working/test/@SCRIPT@"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with open("/kaggle/working/test.log", "w") as log:
    for line in p.stdout: print(line, end="", flush=True); log.write(line); log.flush()
p.wait()'''
UNPACK = '''import base64, io, lzma, tarfile
from pathlib import Path
PACK = """
@DATA@
"""
Path("/kaggle/working/test").mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b85decode("".join(PACK.split()))))) as t: t.extractall("/kaggle/working/test", filter="data")
print(sorted(str(p.relative_to("/kaggle/working/test")) for p in Path("/kaggle/working/test").iterdir()))'''

CHOICE = """

The two models the organisers recommend, side by side. Turn the internet off, choose the accelerator RTX Pro 6000, and attach: the competition, and the
models `nace-ai/drex-max/Transformers/v1/1`, `google/gemma-4/Other/gemma-4-12b-it-qat-w4a16-ct/2` and `google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2`.

Credits: how to load and ask both models follows the starter notebooks of martynaplomecka. Drex Max is by Nace.AI (Open RAIL-M licence), Gemma 4 by Google
(Apache 2.0). The code here is our own."""

WHOLE = """

The whole agent as it would be submitted, with the decision model beside it, on our own made-up games. Turn the internet off, choose the accelerator
RTX Pro 6000, and attach: the competition, and the model `nace-ai/drex-max/Transformers/v1/1`. It ends after 60 minutes at the latest.

Credits: how to load and ask the model follows the starter notebook of martynaplomecka. Drex Max is by Nace.AI (Open RAIL-M licence). The code here is our own."""

PLAY = """

Does the decision model play better than our own general player? Turn the internet off, choose the accelerator RTX Pro 6000, and attach: the competition, and
the model `nace-ai/drex-max/Transformers/v1/1`. The games are our own (tests/made_up), and two of the competition's samples. It ends after 60 minutes at the latest.

Credits: how to load and ask the model follows the starter notebook of martynaplomecka. Drex Max is by Nace.AI (Open RAIL-M licence). The code here is our own."""

def pack(pages, play=False):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        def add(f, name): d = f.read_bytes(); i = tarfile.TarInfo(name); i.size = len(d); t.addfile(i, io.BytesIO(d))
        for f in sorted([*(ROOT / "harness").glob("*.py"), *(ROOT / "harness").glob("*.json")]): add(f, f"harness/{f.name}")
        for f in ("gpu_test.py", "gpu_choice_test.py", "model_server.py", "decision_server.py", "official.py"): add(ROOT / "submit" / f, f)
        if play:
            for f in [*(ROOT / "tests/made_up").glob("*"), ROOT / "tests/play_made_up.py", ROOT / "tests/trace_whole.py", *(ROOT / "lab" / n for n in ("arena.py", "clock.js", "games.py", "protocol.py"))]: add(f, str(f.relative_to(ROOT)))
            for f in ("gpu_play_test.py", "play_baseline.json", "gpu_whole_test.py", "whole_baseline.json"): add(ROOT / "submit" / f, f)
            i = tarfile.TarInfo("games/games.json"); i.size = 2; t.addfile(i, io.BytesIO(b"{}"))                       # none of the other games come along
        for f in [ROOT / "tests/score_briefs.py", *sorted((ROOT / "tests/briefs").glob("*.txt"))] if not play else ():
            if f.exists(): add(f, str(f.relative_to(ROOT)))
        for f in sorted(Path(pages).glob("*")) if pages else []: add(f, f"pages/{f.name}")
    return base64.b85encode(lzma.compress(buf.getvalue(), preset=9)).decode()

if __name__ == "__main__":
    pages, out, which = (sys.argv[1:] + [None, None, None])[:3]; pages = None if pages == "none" else pages; choice = which == "choice"; whole = which == "whole"; play = which in ("play", "whole"); text = pack(pages, play); assert '"""' not in text; lines = "\n".join(text[k:k + 200] for k in range(0, len(text), 200)); out = Path(out or ROOT / "runs/gpu_test.ipynb").resolve()
    cells = [("markdown", "# A test session for the vision model (private)\n\nIt answers five questions and stops by itself. Nothing here is submitted." + (CHOICE if choice else WHOLE if whole else PLAY if play else INPUTS)), ("code", UNPACK.replace("@DATA@", lines)), ("code", RUN.replace("@SCRIPT@", "gpu_choice_test.py" if choice else "gpu_whole_test.py" if whole else "gpu_play_test.py" if play else "gpu_test.py"))]
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}, "cells": [{"cell_type": k, "id": f"c{i}", "metadata": {}, "source": s.splitlines(True), **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(cells)]}
    out.write_text(json.dumps(nb)); print("wrote", out, f"{out.stat().st_size / 1000:.0f} KB"); assert out.stat().st_size < 1e6, "Kaggle takes notebooks of up to about 1 MB: use fewer or smaller pictures"
