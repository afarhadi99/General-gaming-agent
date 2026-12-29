"""A contact sheet of a run, with what the agent was thinking:   python lab/film.py out.jpg runs/<run>/<game>-s0 ..."""
import json, sys, tempfile, subprocess
from pathlib import Path
from PIL import Image, ImageDraw
def sheet(stems, out, n=8, w=230):
    rows = []
    for st in stems:
        st = Path(st); steps = [json.loads(l) for l in st.with_suffix(".jsonl").read_text().splitlines()]; picks = [int(i * (len(steps) - 1) / (n - 1)) for i in range(n)]
        with tempfile.TemporaryDirectory() as d:
            sel = "+".join(f"eq(n\\,{i})" for i in picks); subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(st.with_suffix(".mp4")), "-vf", f"select={sel},scale={w}:-1", "-vsync", "0", f"{d}/%02d.jpg"], check=True)
            ims = [Image.open(f).convert("RGB") for f in sorted(Path(d).glob("*.jpg"))]
        h = max(i.height for i in ims); r = Image.new("RGB", (w * n, h + 40), "white"); D = ImageDraw.Draw(r)
        for k, (im, i) in enumerate(zip(ims, picks)): r.paste(im, (k * w, 40)); s = steps[i]; D.text((k * w + 2, 2), f"{st.name if not k else ''} t={s['t']:.0f} score={s['score']:g}", fill="black"); D.text((k * w + 2, 16), s["note"][:38], fill="black")
        rows.append(r)
    S = Image.new("RGB", (w * n, sum(r.height for r in rows)), "white"); y = 0
    for r in rows: S.paste(r, (0, y)); y += r.height
    S.save(out, quality=80)
if __name__ == "__main__": sheet(sys.argv[2:], sys.argv[1])
