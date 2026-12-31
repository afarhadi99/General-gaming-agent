"""Packs submit/gpu_test.py and all it needs into one private notebook: python submit/make_pages.py runs/pages
    python submit/build_gpu_test.py runs/pages submit/gpu_test.ipynb                    # the vision model Qwen3.8-Flash-Next
    python submit/build_gpu_test.py runs/pages submit/gpu_choice_test.ipynb choice      # Drex Max and Gemma 4, side by side
    python submit/build_gpu_test.py none submit/gpu_start_test.ipynb start             # does Qwen's server start, and how fast does it answer?
    python submit/build_gpu_test.py none runs/gpu_qwen_test.ipynb qwen                 # does Qwen play better than our general player? Holds other people's
                                                                                       # games: first python games/fetch.py --only <names in REAL>, and never commit it.
                                                                                       # A fourth word sets switches of params.json, for example qwen_talk=1,qwen_duds=1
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
env = {**os.environ, "PYTHONPATH": str(DATA), "DISPLAY": ":99", "PARAMS": "@SWITCHES@", "PLAYWRIGHT_BROWSERS_PATH": "/tmp/browsers"}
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

def real_games(add, t):
    """Eight real games for a private test. Their files stay out of the repository. Long music is replaced by the game's own shortest sound: nobody hears it, it would not fit, and without a real sound file some games never finish loading."""
    from gpu_qwen_test import REAL
    for n in REAL:
        g = json.loads((ROOT / f"games/added/{n}.json").read_text()); add(ROOT / f"games/added/{n}.json", f"games/added/{n}.json"); base = ROOT / "games/files" / g["repo"].replace("/", "+"); home = (base / g["entry"]).parent; assert (base / g["entry"]).exists(), f"{n} is not here: python games/fetch.py --only {n}"
        for f in sorted(home.rglob("*")):
            if not f.is_file() or {".git", "node_modules"} & set(f.relative_to(home).parts) or f.name.startswith((".", "favicon", "touch-icon")): continue      # .c.png and the like are the gallery's own previews
            if f.suffix in (".mp3", ".ogg") and f.stat().st_size > 50_000: add(min(home.rglob("*" + f.suffix), key=lambda q: q.stat().st_size), str(f.relative_to(ROOT)))
            else: add(f, str(f.relative_to(ROOT)))

def pack(pages, play=False, which=""):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        def add(f, name): d = f.read_bytes(); i = tarfile.TarInfo(name); i.size = len(d); t.addfile(i, io.BytesIO(d))
        for f in sorted([*(ROOT / "harness").glob("*.py"), *(ROOT / "harness").glob("*.json")]): add(f, f"harness/{f.name}")
        for f in ("gpu_test.py", "model_server.py", *(("gpu_choice_test.py", "decision_server.py", "official.py") if which != "qwen" else ())): add(ROOT / "submit" / f, f)
        if play:
            for f in [*(ROOT / "tests/made_up").glob("*"), ROOT / "tests/play_made_up.py", ROOT / "tests/trace_whole.py", *(ROOT / "lab" / n for n in ("arena.py", "clock.js", "games.py", "protocol.py"))]: add(f, str(f.relative_to(ROOT)))
            for f in ("gpu_play_test.py", "play_baseline.json", "gpu_whole_test.py", "whole_baseline.json") if which != "qwen" else (): add(ROOT / "submit" / f, f)
            if which == "qwen": real_games(add, t); [add(ROOT / "submit" / f, f) for f in ("gpu_qwen_test.py", "qwen_baseline.json")]
            i = tarfile.TarInfo("games/games.json"); i.size = 2; t.addfile(i, io.BytesIO(b"{}"))                       # none of the other games come along
        if which == "start": add(ROOT / "submit/gpu_start_test.py", "gpu_start_test.py")
        for f in [ROOT / "tests/score_briefs.py", *sorted((ROOT / "tests/briefs").glob("*.txt"))] if not play else ():
            if f.exists(): add(f, str(f.relative_to(ROOT)))
        for f in sorted(Path(pages).glob("*")) if pages else []: add(f, f"pages/{f.name}")
    return base64.b85encode(lzma.compress(buf.getvalue(), preset=9)).decode()

if __name__ == "__main__":
    pages, out, which, switches = (sys.argv[1:] + [None] * 4)[:4]; pages = None if pages == "none" else pages; choice = which == "choice"; whole = which == "whole"; play = which in ("play", "whole", "qwen"); text = pack(pages, play, which); assert '"""' not in text; lines = "\n".join(text[k:k + 200] for k in range(0, len(text), 200)); out = Path(out or ROOT / "runs/gpu_test.ipynb").resolve()
    cells = [("markdown", "# A test session for the vision model (private)\n\nIt answers a few questions and stops by itself. Nothing here is submitted." + (CHOICE if choice else WHOLE if whole else INPUTS if which == "qwen" else PLAY if play else INPUTS)), ("code", UNPACK.replace("@DATA@", lines)), ("code", RUN.replace("@SWITCHES@", switches or "").replace("@SCRIPT@", "gpu_choice_test.py" if choice else "gpu_start_test.py" if which == "start" else "gpu_qwen_test.py" if which == "qwen" else "gpu_whole_test.py" if whole else "gpu_play_test.py" if play else "gpu_test.py"))]
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}, "cells": [{"cell_type": k, "id": f"c{i}", "metadata": {}, "source": s.splitlines(True), **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(cells)]}
    out.write_text(json.dumps(nb)); print("wrote", out, f"{out.stat().st_size / 1000:.0f} KB"); assert out.stat().st_size < 1e6, "Kaggle takes notebooks of up to about 1 MB: use fewer or smaller pictures"
