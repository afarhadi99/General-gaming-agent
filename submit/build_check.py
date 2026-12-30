"""A private notebook that plays the four sample games on Kaggle's own computer, to see how fast our replies are there: python submit/build_check.py v14 [out.ipynb]

It needs the competition's data and no accelerator, takes about an hour, and submits nothing. Kaggle's computers differ from ours: this is the only way to
learn whether replies come in time there. Results are printed as they come; pictures (the last one shows the score) are in the output files."""
import json, sys
from build_notebook import ROOT, SETUP, UNPACK, pack

RUN = '''# The competition's own browser, then one game after the other in its own runner.
import json, os, subprocess, sys, time
from pathlib import Path
KIT = sorted(Path("/kaggle/input").rglob("kit/wheels"))[0].parent
subprocess.run(f"cp -r {KIT}/browsers /tmp/ && chmod -R +x /tmp/browsers; dpkg -i {KIT}/debs/*.deb > /dev/null 2>&1; {sys.executable} -m pip install -q --no-index --find-links {KIT}/wheels playwright", shell=True)
subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(2)
print(subprocess.run("nproc; grep -m1 'model name' /proc/cpuinfo; free -g | sed -n 2p", shell=True, capture_output=True, text=True).stdout)
Path("/kaggle/working/official.py").write_text(OFFICIAL); os.rename("/kaggle/working/harness/player.py", "/kaggle/working/harness/agent.py")
env = {**os.environ, "DISPLAY": ":99", "PLAYWRIGHT_BROWSERS_PATH": "/tmp/browsers", "GGA_ROOT": str(DATA), "GGA_HEADLESS": "0"}
for game in ("off_line", "blarglike", "asteroid_capitalist", "cavebots"):
    out = Path("/kaggle/working/play", game); t = time.time()
    p = subprocess.run([sys.executable, "/kaggle/working/official.py", str(DATA), game, "@MINUTES@", str(out), "/kaggle/working/harness"], env=env, capture_output=True, text=True); print(p.stdout.strip() or p.stderr[-1500:], f"| {time.time() - t:.0f} s of real time", flush=True)
    L = [json.loads(l) for l in open(out / "steps.jsonl")] if (out / "steps.jsonl").exists() else []
    for a in range(0, 600, 120):
        ms = sorted(x["ms"] for x in L if a <= x["t"] < a + 120)
        if ms: print(f"   {a:3}-{a + 120:3} s: {len(ms)} replies, median {ms[len(ms) // 2]} ms, 95% under {ms[int(len(ms) * .95)]}, over 130 ms: {sum(m > 130 for m in ms)}", flush=True)
    keep = sorted(out.glob("0*.jpg")); [f.unlink() for i, f in enumerate(keep) if i % 6]                      # a picture every 30 seconds is enough'''

if __name__ == "__main__":
    v = sys.argv[1]; src = ROOT / ("harness" if v == "work" else f"versions/{v}"); out = sys.argv[2] if len(sys.argv) > 2 else ROOT / "runs/check.ipynb"; minutes = sys.argv[3] if len(sys.argv) > 3 else "10"
    code = [SETUP, pack(src), "OFFICIAL = " + repr((ROOT / "submit/official.py").read_text()) + "\n" + RUN.replace("@MINUTES@", minutes)]
    cells = [{"cell_type": "markdown", "id": "m", "metadata": {}, "source": [f"# How fast are we on Kaggle's computers? (private)\n\nPlays the four sample games with `versions/{v}`. Submits nothing."]}] + [{"cell_type": "code", "id": f"c{i}", "metadata": {}, "source": c.splitlines(True), "outputs": [], "execution_count": None} for i, c in enumerate(code)]
    open(out, "w").write(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}, "cells": cells})); print("wrote", out)
