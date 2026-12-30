"""Reads words and numbers off the screen, in any ordinary font: "SCORE 1200", "Game over", "Press Enter to play again".

A tiny neural network (letters.json, trained on many fonts by lab/train_reader.py) looks at every letter-sized mark. Reading is not
perfect, so words are looked for with some letters allowed to be wrong, and a number is believed only when it is seen twice."""
import base64, functools, json
from pathlib import Path
import cv2, numpy as np

CLASSES = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ#"      # O reads as 0 and I as 1, because many fonts draw them alike. # is anything that is no letter
CODE = {**{c: i for i, c in enumerate(CLASSES)}, "O": 0, "I": 1}; SIDE, JUNK = 16, len(CLASSES) - 1

@functools.lru_cache(1)
def net():
    d = json.loads(Path(__file__).with_name("letters.json").read_text()); return [np.frombuffer(base64.b64decode(b), np.int8).reshape(s).astype(np.float32) * k for b, s, k in d["layers"]]

def marks(gray):
    """Letter-sized marks, as rows (x, y, w, h, light), and their pictures. Light marks on dark and dark marks on light are both looked for."""
    out, pics, raw = [], [], []; H, W = gray.shape; n = 41 if min(H, W) > 45 else max(11, min(H, W) // 2 * 2 - 1); mean = cv2.blur(gray, (n, n)); g = gray
    for light in (1, 0):
        d = cv2.subtract(g, mean) if light else cv2.subtract(mean, g); m = (d > 16).astype(np.uint8); k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        w, h, a = st[:, 2], st[:, 3], st[:, 4]; wide = np.flatnonzero((h >= 7) & (h <= 48) & (w > 1.8 * h) & (w < 14 * h) & (a > .2 * w * h)); wide = wide[wide > 0][:60]; apart = set()
        for i in wide:                                                                      # small bold letters run into each other: only their brightest parts are separate
            x, y, w1, h1 = (int(v) for v in st[i, :4]); q = d[y:y + h1, x:x + w1] * (lab[y:y + h1, x:x + w1] == i)
            for u, v, w2, h2 in bright(q): apart.add(int(i)); out.append((x + u, y + v, w2, h2, light)); raw.append(q[v:v + h2, u:u + w2]); pics.append(picture(raw[-1]))
        ok = (h >= 7) & (h <= 48) & (w >= 1) & (w <= 1.8 * h) & (a >= .12 * w * h) & (a >= 6); ok[0] = False; ok[list(apart)] = False; idx = np.flatnonzero(ok)
        if len(idx) > 350: idx = idx[:350]                                                  # a page full of letters: enough is enough
        for i in idx:
            x, y, w, h = (int(v) for v in st[i, :4])
            if h > 5 * max(1, w) and h > 40: continue
            out.append((x, y, w, h, light)); raw.append(d[y:y + h, x:x + w]); pics.append(picture(raw[-1]))
    return out, pics, raw

def bright(q):
    """The separate bright parts of a mark, if it has more than one."""
    n, _, st, _ = cv2.connectedComponentsWithStats((q > .5 * float(q.max())).astype(np.uint8), connectivity=8); st = [tuple(int(v) for v in z[:4]) for z in st[1:] if z[3] >= .6 * q.shape[0] and z[4] >= 6 and z[2] <= 1.8 * z[3]]
    return st if len(st) > 1 else []

def picture(p):
    """One mark as the network sees it: 16 by 16, middle-aligned, its shape kept, full contrast."""
    h, w = p.shape; k = SIDE / max(h, w); a, b = max(1, round(w * k)), max(1, round(h * k)); q = cv2.resize(p, (a, b), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR).astype(np.float32)
    v = np.zeros((SIDE, SIDE), np.float32); x, y = (SIDE - a) // 2, (SIDE - b) // 2; v[y:y + b, x:x + a] = q / max(1.0, float(q.max())); return v

def classify(pics):
    """How likely each mark is to be each letter."""
    x = np.stack(pics).reshape(len(pics), -1); w = net()
    for i in range(0, len(w), 2):
        x = x @ w[i] + w[i + 1]
        if i < len(w) - 2: x = np.maximum(x, 0)
    x = np.exp(x - x.max(1, keepdims=True)); return x / x.sum(1, keepdims=True)

class Word:
    """Marks that stand together: their likely letters, and where they are in the picture."""
    __slots__ = ("p", "x", "y", "w", "h", "row", "light", "cuts")
    def __init__(s, marks, p, row, k):
        x, y = min(m[0] for m in marks), min(m[1] for m in marks); s.p, s.row, s.light = p, row, marks[0][4]; s.w, s.h = (max(m[0] + m[2] for m in marks) - x) * k, (max(m[1] + m[3] for m in marks) - y) * k; s.x, s.y = x * k + s.w / 2, y * k + s.h / 2
    @property
    def text(s): return "".join(CLASSES[i] for i in s.p.argmax(1))
    @property
    def number(s):
        """Its value, if all its marks look like digits. A comma or a dot is too small to be a mark."""
        d = s.p[:, :10]; return int("".join(str(i) for i in d.argmax(1))) if len(d) <= 9 and float(d.max(1).min()) > .45 else None
    def like(s, word):
        """How well it matches a word, from 0 to 1. One letter in five may be wrong."""
        if len(word) != len(s.p): return 0.0
        q = s.p[np.arange(len(word)), [CODE[c] for c in word]]; bad = int((q < .25).sum()); return 0.0 if bad > len(word) // 5 else float(np.clip(q, .05, 1).mean())

def read(gray, k=1.0):
    """All words in a grey picture, as rows from top to bottom. k: how many screen pixels one pixel of this picture is."""
    found, pics, raw = marks(gray)
    if not found: return []
    p = classify(pics); cut = []; bars = np.array([m[2] < .36 * m[3] for m in found]); p[bars, 1] += .8 * p[bars, JUNK]; p[bars, JUNK] *= .2      # a bare stroke may well be an I or an l
    for i in [i for i in np.flatnonzero(p[:, JUNK] > .5) if .8 * found[i][3] < found[i][2] < 2.4 * found[i][3]][:40]:                       # two letters that touch: cut where there is least ink
        x, y, w, h, light = found[i]; d = raw[i]; ink = d.sum(0, dtype=np.float32); a, b = int(.28 * w), max(int(.28 * w) + 1, int(.72 * w)); c = a + int(ink[a:b].argmin())
        parts = bright(d)
        if parts:
            for u, v, w2, h2 in parts: cut.append((i, (x + u, y + v, w2, h2, light), picture(d[v:v + h2, u:u + w2])))
            continue
        if min(c, w - c) < 2: continue
        for u, v in ((0, c), (c, w)):
            z = np.flatnonzero(d[:, u:v].max(1) > 16)
            if len(z): cut.append((i, (x + u, y + int(z[0]), v - u, int(z[-1] - z[0]) + 1, light), picture(d[z[0]:z[-1] + 1, u:v])))
    if cut:
        q = classify([c[2] for c in cut]); good = {}
        for c, r in zip(cut, q): good.setdefault(c[0], []).append((c[1], r))
        more = [z for g in good.values() if len(g) >= 2 and all(z[1].argmax() != JUNK and z[1].max() > .5 for z in g) for z in g]
        if more: found = found + [z[0] for z in more]; p = np.concatenate([p] + [z[1][None] for z in more])
    keep = [i for i in range(len(found)) if p[i, JUNK] < .5]; rows = []
    for i in sorted(keep, key=lambda i: (found[i][4], found[i][1] + found[i][3], found[i][0])):
        m = found[i]
        for r in rows[-10:]:                                                                # the same line: side by side, though "y" hangs lower and "T" stands higher
            if any(q[4] == m[4] and min(q[1] + q[3], m[1] + m[3]) - max(q[1], m[1]) > .65 * min(q[3], m[3]) and max(q[3], m[3]) < 2.2 * min(q[3], m[3]) for q in (found[r[0]], found[r[-1]])): r.append(i); break
        else: rows.append([i])
    words = []
    for n, r in enumerate(rows):
        r.sort(key=lambda i: found[i][0]); size = sorted(found[i][3] for i in r)[int(len(r) * .7)]; run = []
        def flush():
            if run: words.append(Word([found[i] for i in run], p[run], n, k))
            run.clear()
        for i in r:
            x, y, w, h, _ = found[i]
            if h < .5 * size or h > 1.9 * size: continue
            if run:
                q = found[run[-1]]; gap = x - q[0] - q[2]
                if gap < -.6 * min(w, q[2]): continue                                      # a mark inside another
                if gap > .42 * size or max(h, q[3]) > 1.75 * min(h, q[3]): flush()
            run.append(i)
        flush()
    return words
