"""Trains the letter reader (harness/letters.json) on pictures of letters in many fonts. Only the trained numbers are kept, no font.

    pip install scikit-learn && python lab/train_reader.py <folder with .ttf and .otf files> ...
"""
import base64, io, json, random, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "harness"))
import reader
CHARS = "0123456789" * 3 + "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 2 + "abcdefghijklmnopqrstuvwxyz"

def page(job):
    """A picture full of random letters in one font, cut up exactly as the agent does it."""
    path, seed = job; r = random.Random(seed); X, Y = [], []; W, H = 640, 480
    a, b = [tuple(r.randrange(256) for _ in range(3)) for _ in range(2)]; lum = lambda c: .3 * c[0] + .6 * c[1] + .1 * c[2]
    if abs(lum(a) - lum(b)) < 70: a, b = ((0, 0, 0), (255, 255, 255)) if r.random() < .5 else ((255, 255, 255), (20, 20, 40))
    im = Image.new("RGB", (W, H), a); d = ImageDraw.Draw(im); boxes = []; y = 6
    while y < H - 60:
        size = round(9 * 5 ** r.random()) + (r.random() < .2) * 6; x = 6
        try: f = ImageFont.truetype(path, size)
        except Exception: return X, Y
        gap = r.choice([0, 0, 1, 2]); edge = r.choice([0, 0, 0, 0, 1, 2]) if size > 16 else 0; ink = tuple(r.randrange(256) for _ in range(3)) if edge else None
        while x < W - 60:
            c = r.choice(CHARS); bb = d.textbbox((x, y), c, font=f)
            if r.random() < .1: x += size // 2
            d.text((x, y), c, font=f, fill=b, stroke_width=edge, stroke_fill=ink); bb = d.textbbox((x, y), c, font=f); boxes.append((c, bb)); x += max(2, round(d.textlength(c, font=f))) + gap + 2 * edge
        y += round(size * 1.35) + 4
    for _ in range(12):                                                                     # things that are no letters
        x, z, s = r.randrange(W - 60), r.randrange(H - 60, H - 20), r.randrange(8, 36); k = r.randrange(4); box = (x, z, x + s, z + r.randrange(8, 36)); boxes.append(("#", box))
        if k == 0: d.rectangle(box, fill=b)
        elif k == 1: d.ellipse(box, fill=b)
        elif k == 2: d.polygon([(x + r.randrange(s), z + r.randrange(s)) for _ in range(r.randrange(3, 7))], fill=b)
        else: [d.rectangle((x + 4 * (q % 8), z + 4 * (q // 8), x + 4 * (q % 8) + 3, z + 4 * (q // 8) + 3), fill=b) for q in range(64) if r.random() < .6]
    im = np.array(im); im = cv2.resize(im, None, fx=q, fy=q, interpolation=cv2.INTER_AREA) if (q := r.choice([1, 1, 1, .8, 1.25])) != 1 else im
    _, jpg = cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 75]); gray = cv2.cvtColor(cv2.imdecode(jpg, 1), cv2.COLOR_BGR2GRAY)
    found, pics, _ = reader.marks(gray)
    for (x, y, w, h, light), p in zip(found, pics):
        x, y, w, h = x / q, y / q, w / q, h / q; hits = [(c, bb) for c, bb in boxes if min(x + w, bb[2]) - max(x, bb[0]) > .35 * min(w, bb[2] - bb[0]) and min(y + h, bb[3]) - max(y, bb[1]) > .2 * h]; c = "#"
        if len(hits) == 1 and hits[0][0] != "#":
            bb = hits[0][1]
            if h > .6 * (bb[3] - bb[1]) and w > .6 * (bb[2] - bb[0]) and (light == (lum(b) > lum(a)) or edge): c = hits[0][0].upper()
            if c != "#" and w * h < .55 * (bb[2] - bb[0]) * (bb[3] - bb[1]): continue
        if c == "#" and r.random() < .5: continue
        X.append((p * 255).astype(np.uint8)); Y.append(reader.CODE[c])
    return X, Y

def usable(path):
    """Leave out fonts without Latin letters, and symbol fonts."""
    try: f = ImageFont.truetype(path, 30); a = [f.getmask(c).getbbox() for c in "AZaz09"]; return all(a) and len({bytes(f.getmask(c)) for c in "ABCabc123"}) >= 6
    except Exception: return False

if __name__ == "__main__":
    fonts = [str(p) for d in sys.argv[1:] for p in sorted(Path(d).rglob("*")) if p.suffix in (".ttf", ".otf") and usable(str(p)) and "thin" not in p.name.lower()]; random.Random(1).shuffle(fonts); hold, fonts = fonts[:12], fonts[12:]; print(len(fonts), "fonts; tested on", [Path(f).stem for f in hold])
    with Pool(4) as pool: a = pool.map(page, [(f, i) for i in range(12) for f in fonts], chunksize=8); b = pool.map(page, [(f, 9999 + i) for i in range(4) for f in hold])
    X, Y, x, y = [np.array([v for q in part for v in q[i]]) for part in (a, b) for i in (0, 1)]; print(X.shape, x.shape)
    from sklearn.neural_network import MLPClassifier
    m = MLPClassifier((96, 64), batch_size=256, alpha=1e-4, early_stopping=False, max_iter=14, random_state=0, learning_rate_init=1.5e-3, verbose=True); m.fit(X.reshape(len(X), -1).astype(np.float32) / 255, Y); layers = []
    for w, c in zip(m.coefs_, m.intercepts_):
        for v in (w, c): k = float(abs(v).max()) / 127; layers.append([base64.b64encode(np.round(v / k).astype(np.int8).tobytes()).decode(), list(v.shape), k])
    (ROOT / "harness/letters.json").write_text(json.dumps({"layers": layers})); reader.net.cache_clear()
    for n, (A, B) in {"seen fonts": (X[:20000], Y[:20000]), "new fonts": (x, y)}.items():
        g = reader.classify(list(A.astype(np.float32) / 255)).argmax(1); print(n, "all", (g == B).mean().round(4), "digits", (g == B)[B < 10].mean().round(4))
        if n == "new fonts": bad = [reader.CLASSES[i] + ">" + reader.CLASSES[j] for i, j in zip(B, g) if i != j]; print(sorted(((bad.count(q), q) for q in set(bad)), reverse=True)[:25])
