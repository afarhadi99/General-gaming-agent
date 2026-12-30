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

def marks(gray, most=350):
    """Letter-sized marks, as rows (x, y, w, h, light), and their pictures. Light marks on dark and dark marks on light are both looked for."""
    out, pics, raw = [], [], []; H, W = gray.shape; n = 41 if min(H, W) > 45 else max(11, min(H, W) // 2 * 2 - 1); mean = cv2.blur(gray, (n, n)); g = gray
    for light in (1, 0):
        d = cv2.subtract(g, mean) if light else cv2.subtract(mean, g); m = (d > 16).astype(np.uint8); k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        w, h, a = st[:, 2], st[:, 3], st[:, 4]; wide = np.flatnonzero((h >= 7) & (h <= 48) & (w > 1.8 * h) & (w < 14 * h) & (a > .2 * w * h)); wide = wide[wide > 0][:60]; apart = set()
        for i in wide:                                                                      # small bold letters run into each other: only their brightest parts are separate
            x, y, w1, h1 = (int(v) for v in st[i, :4]); q = d[y:y + h1, x:x + w1] * (lab[y:y + h1, x:x + w1] == i)
            for u, v, w2, h2 in bright(q): apart.add(int(i)); out.append((x + u, y + v, w2, h2, light)); raw.append(q[v:v + h2, u:u + w2]); pics.append(picture(raw[-1]))
        ok = (h >= 7) & (h <= 48) & (w >= 1) & (w <= 1.8 * h) & (a >= .12 * w * h) & (a >= 6); ok[0] = False; ok[list(apart)] = False; idx = np.flatnonzero(ok)
        if len(idx) > most: idx = idx[:most]                                                  # a page full of letters: enough is enough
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

ALIKE = (("D", 0), ("Q", 0), ("L", 1), ("S", 5), ("B", 8), ("Z", 2))      # letters that may be digits, in a word that is otherwise a number
class Word:
    """Marks that stand together: their likely letters, and where they are in the picture."""
    __slots__ = ("p", "x", "y", "w", "h", "row", "light", "marks")
    def __init__(s, marks, p, row, k):
        x, y = min(m[0] for m in marks), min(m[1] for m in marks); s.p, s.row, s.light = p, row, marks[0][4]; s.w, s.h = (max(m[0] + m[2] for m in marks) - x) * k, (max(m[1] + m[3] for m in marks) - y) * k; s.x, s.y = x * k + s.w / 2, y * k + s.h / 2; s.marks = [m[:4] for m in marks]
    @property
    def text(s): return "".join(CLASSES[i] for i in s.p.argmax(1))
    @property
    def number(s):
        """Its value, if all its marks look like digits. A comma or a dot is too small to be a mark."""
        return s.value()[0]
    def value(s, loose=False):
        """(its value or None, how many of its marks are plain digits, what a K or M behind them multiplies by). "120 M" without a dot is metres, and marked by a minus. "$1380" and "1.2K" are numbers too,
        and so is "16D": many zeros look like a D. loose: a number has stood here before, so letters that look like digits are digits."""
        n = len(s.p)
        if n > 13: return None, 0, 0
        best = s.p.argmax(1); p = s.p[:, :10]; d = p.max(1) > .45
        if not d.all():
            q = p.copy()
            for c, v in ALIKE: q[:, v] = np.maximum(q[:, v], s.p[:, CODE[c]])
            like = q.max(1) > .45; txt = s.text
            if like[1:].all() and (loose or ((best >= 2) & (best < 10)).sum() >= 1 and d.sum() * 2 >= n or n > 1 and txt[0] == "1" and set(txt) <= set("10DQ")) and (like[0] or txt[0] in "S#"): p, d = q, like
        a, b = 0, n; big = 0; tall = sorted(m[3] for m in s.marks)[n // 2]
        if n > 1 and (CLASSES[best[0]] in "S#" or s.marks[0][3] > 1.14 * tall and CLASSES[s.p[0].argmax()] in "S58#"): a = 1                 # a money sign, which is taller than the digits
        gaps = [q[0] - p[0] - p[2] for p, q in zip(s.marks, s.marks[1:])]; dot = [i for i, g in enumerate(gaps[a:b - 1], a) if g > .22 * tall and g > 1.6 * max(0, sorted(gaps)[(len(gaps) - 1) // 2]) + 1]
        if b - a > 1 and not d[-1] and CLASSES[s.p[-1].argmax()] in "KM": big = 1000 if CLASSES[s.p[-1].argmax()] == "K" else 1000000; b -= 1; dot = [i for i in dot if i < b - 1]
        if b <= a or b - a > 9 or not d[a:b].all(): return None, 0, 0
        v = int("".join(str(i) for i in p[a:b].argmax(1)))
        if big and dot and b - a <= 3: return round(v * big / 10 ** (b - 1 - dot[-1])), b - a, 0
        return (v, b - a, -big) if big == 1000000 else (v * (big or 1), b - a, big)
    def like(s, word):
        """How well it matches a word, from 0 to 1. One letter in five may be wrong."""
        if len(word) != len(s.p): return 0.0
        q = s.p[np.arange(len(word)), [CODE[c] for c in word]]; bad = int((q < .25).sum()); return 0.0 if bad > len(word) // 5 else float(np.clip(q, .05, 1).mean())

class Number:
    """A number on the screen: its value and its place."""
    __slots__ = ("number", "x", "y", "w", "h", "row", "light")
    def __init__(s, v, ws): a, b = ws[0], ws[-1]; l = a.x - a.w / 2; s.number, s.row, s.light, s.y, s.h = v, a.row, a.light, a.y, a.h; s.w = b.x + b.w / 2 - l; s.x = l + s.w / 2

def numbers(words, loose=False):
    """All numbers among these words. "1 380" is one number: words of exactly three digits belong to a shorter one close before them."""
    out, rows = [], {}
    for w in words: rows.setdefault((w.row, w.light), []).append(w)
    for r in rows.values():
        r.sort(key=lambda w: w.x); run, v = [], None
        for w in r + [None]:
            q, n, big = w.value(loose) if w else (None, 0, 0); gap = w.x - w.w / 2 - run[-1].x - run[-1].w / 2 if w and run else 99
            if run and big and n <= 2 and not last[1] and last[0] <= 3 and gap < 1.35 * w.h: out.append(Number(round((v + (q if big < 0 else q / big) / 10 ** n) * abs(big)), run + [w])); run = []; continue      # "1." and "2K"
            big = max(0, big)
            if run and q is not None and n in (3, 6) and n == len(w.p) and not big and not last[1] and last[0] <= 3 and gap < 1.45 * w.h and .8 < w.h / run[-1].h < 1.25 and v < 10 ** 9: run.append(w); v = v * 10 ** n + q; last = (3, 0); continue
            if run: out.append(Number(v, run))
            run, v, last = ([w], q, (n, big)) if q is not None else ([], None, None)
    return [q for q in out if not any(o.light != q.light and o.h * o.w > 1.5 * q.h * q.w and abs(o.x - q.x) < .5 * o.w + .4 * o.h and abs(o.y - q.y) < .6 * o.h for o in out)]      # a hole or a shadow of another number

def halves(run, found, p, size):
    """Narrow spaces: "Score 40" may look like one word. Cut where letters turn into digits, or back, and the gap is wider than the others."""
    if len(run) < 2: return [run] if run else []
    gap = [found[b][0] - found[a][0] - found[a][2] for a, b in zip(run, run[1:])]; usual = sorted(gap)[(len(gap) - 1) // 2] if len(gap) > 1 else .18 * size; best = p[run].argmax(1); out = [[run[0]]]
    letter = (best >= 10) & (best != JUNK)                    # 0 and 1 may be an O and an I
    for j, g in enumerate(gap):
        left, right = letter[:j + 1], letter[j + 1:]; a, b = bool(left[-2:].any()), bool(right[:2].any()); da, db = not letter[max(0, j - 1):j + 1].any(), not letter[j + 1:j + 3].any()
        wide = g > max(.2 * size, 1.5 * max(usual, 0) + .5); out.append([]) if wide and (a and db or da and b) else None; out[-1].append(run[j + 1])
    return out

def read(gray, k=1.0, most=350):
    """All words in a grey picture, as rows from top to bottom. k: how many screen pixels one pixel of this picture is."""
    found, pics, raw = marks(gray, most)
    if not found: return []
    p = classify(pics); cut = []; bars = np.array([m[2] < .36 * m[3] for m in found]); p[bars, 1] += .8 * p[bars, JUNK]; p[bars, JUNK] *= .2      # a bare stroke may well be an I or an l
    M = np.array(found); firm = p[:, :JUNK].max(1) > .7; mid = M[:, :2] + M[:, 2:4] / 2
    for i in [i for i in np.flatnonzero(p[:, JUNK] > .5) if .8 * found[i][3] < found[i][2] < 2.4 * found[i][3]][:40]:                       # two letters that touch: cut where there is least ink
        x, y, w, h, light = found[i]; d = raw[i]
        if int((firm & (M[:, 4] != light) & (mid[:, 0] > x) & (mid[:, 0] < x + w) & (mid[:, 1] > y) & (mid[:, 1] < y + h)).sum()) >= 2: continue      # the shadow around some letters
        ink = d.sum(0, dtype=np.float32); a, b = int(.28 * w), max(int(.28 * w) + 1, int(.72 * w)); c = a + int(ink[a:b].argmin())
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
            for part in halves(run, found, p, size): words.append(Word([found[i] for i in part], p[part], n, k))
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
