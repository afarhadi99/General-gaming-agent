"""Writes the page's data as one JSON file per database document, for the shared page.   python ui/export.py status|all"""
import base64, io, json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, state
OUT = ROOT / "runs/export"; (OUT / "v").mkdir(parents=True, exist_ok=True)
runs = {}
def video(run, g):
    v = run.split("-")[0]; src = ROOT / "runs" / run / f"{g}-s0.mp4"; dst = OUT / "v" / f"{g}-{v}.mp4"
    if src.exists() and not dst.exists(): shutil.copy(src, dst)
    return f"v/{g}-{v}.mp4"
s = state(video)
if s["status"]:
    for n in s["status"]["now"]:
        from PIL import Image
        im = Image.open(ROOT / n["img"].split("?")[0].lstrip("/")).convert("RGB"); im.thumbnail((300, 300)); b = io.BytesIO(); im.save(b, "JPEG", quality=60)
        n["img"] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    (OUT / "status.json").write_text(json.dumps(s["status"]))
if sys.argv[1:] == ["all"]:
    (OUT / "proof.json").write_text(json.dumps(s["proof"]))
    for r in s["rounds"]: (OUT / f"round-{r['n']:02d}.json").write_text(json.dumps(r))
    for g, d in s["games"].items(): (OUT / f"game-{g}.json").write_text(json.dumps(d))
for i, r in s["requests"].items(): (OUT / f"request-{i}.json").write_text(json.dumps(r))
print(sorted(p.name for p in OUT.glob("*.json"))[:40], s["status"] and s["status"]["text"])
