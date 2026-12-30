"""What the board finder sees in a picture.   python lab/dev/board.py picture.jpg ..."""
import sys; from pathlib import Path; ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, match
for f in sys.argv[1:]:
    im = cv2.imdecode(cv2.imencode(".jpg", cv2.imread(f), [1, 75])[1], 1); b = match.Board(); ok = b.find(im) or b.find(im) or b.find(im); print(f, im.shape, [round(float(v), 2) for v in b.at or ()])
    if ok:
        b.read(im); g = b.read(im); b.grow(im); g = b.read(im); print(len(b.looks), "looks"); print("\n".join(" ".join(f"{v:2}" for v in r) for r in g))
