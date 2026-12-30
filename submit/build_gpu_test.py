"""Packs submit/gpu_test.py and all it needs into one private notebook: python submit/make_pages.py runs/pages && python submit/build_gpu_test.py runs/pages submit/gpu_test.ipynb

The pictures come from our own made-up games (submit/make_pages.py). Keep the notebook private on Kaggle. It needs the accelerator RTX Pro 6000, no internet,
and the same inputs as the notebook with a model (submit/build_notebook.py lists them). It ends by itself after 90 minutes at the latest."""
import base64, io, json, lzma, sys, tarfile
from pathlib import Path
from build_notebook import INPUTS, ROOT

RUN = '''# Everything happens here. Results are printed as tables, and kept in results.json.
import os, subprocess, sys
from pathlib import Path
DATA = sorted(Path("/kaggle/input").rglob("gga/protocol.py"))[0].parent.parent; KIT = next(iter(sorted(Path("/kaggle/input").rglob("kit/wheels"))), None)
env = {**os.environ, "PYTHONPATH": str(DATA), "DISPLAY": ":99", "PLAYWRIGHT_BROWSERS_PATH": "/tmp/browsers"}
if KIT:                                                                     # the competition's own browser, for the sample games
    subprocess.run(f"cp -r {KIT.parent}/browsers /tmp/ && chmod -R +x /tmp/browsers; dpkg -i {KIT.parent}/debs/*.deb > /dev/null 2>&1; {sys.executable} -m pip install -q --no-index --find-links {KIT} playwright", shell=True)
    try: subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError: print("no Xvfb here: the sample games may be slow or fail")
p = subprocess.Popen([sys.executable, "-u", "/kaggle/working/test/gpu_test.py"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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

def pack(pages):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        def add(f, name): d = f.read_bytes(); i = tarfile.TarInfo(name); i.size = len(d); t.addfile(i, io.BytesIO(d))
        for f in sorted([*(ROOT / "harness").glob("*.py"), *(ROOT / "harness").glob("*.json")]): add(f, f"harness/{f.name}")
        for f in ("gpu_test.py", "model_server.py", "official.py"): add(ROOT / "submit" / f, f)
        for f in [ROOT / "tests/score_briefs.py", *sorted((ROOT / "tests/briefs").glob("*.txt"))]:
            if f.exists(): add(f, str(f.relative_to(ROOT)))
        for f in sorted(Path(pages).glob("*")) if pages else []: add(f, f"pages/{f.name}")
    return base64.b85encode(lzma.compress(buf.getvalue(), preset=9)).decode()

if __name__ == "__main__":
    pages, out = (sys.argv[1:] + [None, None])[:2]; text = pack(pages); assert '"""' not in text; lines = "\n".join(text[k:k + 200] for k in range(0, len(text), 200)); out = Path(out or ROOT / "runs/gpu_test.ipynb").resolve()
    cells = [("markdown", "# A test session for the vision model (private)\n\nIt answers five questions and stops by itself. Nothing here is submitted." + INPUTS), ("code", UNPACK.replace("@DATA@", lines)), ("code", RUN)]
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}, "cells": [{"cell_type": k, "id": f"c{i}", "metadata": {}, "source": s.splitlines(True), **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(cells)]}
    out.write_text(json.dumps(nb)); print("wrote", out, f"{out.stat().st_size / 1000:.0f} KB"); assert out.stat().st_size < 1e6, "Kaggle takes notebooks of up to about 1 MB: use fewer or smaller pictures"
