"""Which button does the brief mean? "Click New Game to start again" names one. We draw that name ourselves in a few plain fonts and
compare it with the writing on every button, so that a button that does something else (a hint, a computer player) is left alone."""
import functools, re, cv2, numpy as np
WORDS = r"new game|new round|play again|try again|start again|start over|restart|replay|retry|play|start|continue|next level|next|again|ok"
FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX)
WIDE = {**{c: .56 for c in "abdeghnopquvxyL0123456789"}, **{c: .24 for c in "ijl"}, **{c: .5 for c in "ckszJ"}, **{c: .3 for c in "ftrI() -!"}, "m": .84, "w": .74, "M": .83, "W": .94}

def names(text):
    """Names of buttons that begin a new game, as the brief writes them: "click X", "press the X button"."""
    out = [m[1] for m in re.finditer(rf"\b(?:[Cc]lick|[Pp]ress|[Tt]ap|[Hh]it|[Cc]hoose|[Ss]elect|or)(?:ing)? (?:on )?(?:the )?[\"'“]?((?i:{WORDS}))\b(?! (?:to|a|an|the|by|with) (?:a|the)\b)", text) if m[1][0].isupper()]
    return list(dict.fromkeys(out))

def ink(full, x, y):
    t = writing(full, x, y, 0); return writing(full, x, y, 1) if t is None else t      # thick letters can cover more than the button around them
def writing(full, x, y, nth):
    """The writing on the button at x, y as a black and white picture, or None."""
    H, W = full.shape[:2]; h, w = int(.09 * H), int(.3 * W); x, y = int(x), int(y); a, b = max(0, y - h), max(0, x - w); p = full[a:y + h, b:x + w]; cy, cx = y - a, x - b
    q = p[max(0, cy - 12):cy + 12, max(0, cx - 40):cx + 40].reshape(-1, 3) >> 3
    if not len(q): return None
    code = (q[:, 0].astype(int) << 10) | (q[:, 1].astype(int) << 5) | q[:, 2]; n = np.bincount(code); hue = lambda m: np.array([(m >> 10) * 8 + 4, (m >> 5 & 31) * 8 + 4, (m & 31) * 8 + 4]); bg = hue(int(n.argmax()))
    if nth:                                                                    # the commonest colour that is clearly another one
        bg = next((hue(int(m)) for m in np.argsort(-n, kind="stable")[:12] if n[m] and np.abs(hue(int(m)) - bg).max() > 48), None)
        if bg is None: return None
    d = np.abs(p.astype(int) - bg).max(2); n, lab, st, _ = cv2.connectedComponentsWithStats((d < 26).astype(np.uint8)); near = lab[max(0, cy - 12):cy + 12, max(0, cx - 40):cx + 40]; near = near[near > 0]
    if not len(near): return None
    x0, y0, bw, bh, _ = st[int(np.bincount(near).argmax())]; d = d[y0:y0 + bh, x0:x0 + bw]
    if bw < 24 or bh < 10: return None
    t = (d > .45 * max(40, np.percentile(d, 98))).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
    good = [i for i in range(1, n) if st[i, 0] > 0 and st[i, 1] > 0 and st[i, 0] + st[i, 2] < bw and st[i, 1] + st[i, 3] < bh and st[i, 4] > 2]       # letters stand clear of the edge
    if len(good) < 2: return None
    t = np.isin(lab, good).astype(np.uint8); r, c = np.where(t.any(1))[0], np.where(t.any(0))[0]; return t[r[0]:r[-1] + 1, c[0]:c[-1] + 1]

def split(t, n):
    """Cuts writing into words at gaps wider than those between letters. The gaps must be clear if n words are expected."""
    full = np.where(t.any(0))[0]; gap = np.diff(full); at = np.sort(np.argsort(-gap, kind="stable")[:n - 1]) if n > 1 else []
    others = np.delete(gap, at); wide = max(3, .28 * t.shape[0])
    if n > 1 and gap[at].min() < wide or (others >= max(wide + 1, .8 * gap[at].min() if n > 1 else 0)).any(): return None
    return [t[:, a:b + 1] for a, b in zip([full[0], *full[1:][at]] if n > 1 else [full[0]], [*full[:-1][at], full[-1]] if n > 1 else [full[-1]])]
def flat(t, n): return cv2.GaussianBlur(cv2.resize(t.astype(np.float32) * 255, (13 * n, 20), interpolation=cv2.INTER_AREA), (0, 0), 2.0).ravel()
@functools.lru_cache(64)
def drawn(word):
    """The name in each of our fonts, ready to compare."""
    out = []
    for f in FONTS:
        q = []
        for w in word.split(): s = np.zeros((70, 60 * len(w) + 40), np.uint8); cv2.putText(s, w, (10, 45), f, 1.2, 255, 2); q.append(s > 0)
        rows = np.where(np.concatenate(q, 1).any(1))[0]; out.append(np.concatenate([flat(k[rows[0]:rows[-1] + 1, np.where(k.any(0))[0][0]:np.where(k.any(0))[0][-1] + 1], len(w)) for k, w in zip(q, word.split())]))
    return out
def best(full, spots, names):
    """For every spot, how much the writing there looks like one of the names. Works on a copy at most 1000 pixels wide."""
    k = max(1.0, full.shape[1] / 1000); im = cv2.resize(full, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else full; out = {}
    for s in spots[:12]: t = ink(im, s[0] / k, s[1] / k); out[s] = max(alike(t, n) for n in names)
    return out
def likeness(full, x, y, name): return alike(ink(full, x, y), name)
def alike(t, name):
    """How much some writing looks like name: about 1 for the same words, much less for others."""
    parts = split(t, len(name.split())) if t is not None else None
    if not parts: return 0.0
    best = 0.0
    for word in dict.fromkeys((name, name[0].upper() + name[1:].lower(), name.title(), name.upper())):
        ws = word.split(); long = np.array([sum(WIDE.get(c, .67) for c in w) for w in ws]); real = np.array([p.shape[1] for p in parts], float); off = float(np.abs(np.log(real / real.sum() * long.sum() / long)).max()) if len(ws) > 1 else abs(np.log(t.shape[1] / t.shape[0] / long[0] * .75))
        more = max(0, cv2.connectedComponents(t, connectivity=8)[0] - 1 - sum(c in "ij" for c in word) - len(word.replace(" ", "")))      # letters can run together, but not fall apart
        x = np.concatenate([flat(a, len(w)) for a, w in zip(parts, ws)]); best = max(best, max(float(np.corrcoef(x, q)[0, 1]) for q in drawn(word)) - max(0.0, off - .12) - .12 * more)
    return round(best, 3)

# -- reading letters: the same idea for single letters and digits in a font we have never seen
UPPER, LOWER, DIGIT = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz", "0123456789"
SIGNS = "+-×÷=/*?"
@functools.lru_cache(1)
def letters():
    """Every letter, digit and sign in the fonts that come with OpenCV and Pillow: (characters, shapes, width / height)."""
    draw = []
    for f, thick in [(f, t) for f in FONTS for t in (3, 6)]:
        def hershey(c, f=f, thick=thick): im = np.zeros((130, 130), np.uint8); cv2.putText(im, c, (20, 95), f, 2.6, 255, thick, cv2.LINE_AA); return im
        draw.append((hershey, UPPER + LOWER + DIGIT + "+=/*?"))
    if hasattr(cv2, "FontFace"):                                                # newer versions of OpenCV carry real fonts
        try:
            for face, weight in (("sans", 400), ("sans", 700), ("italic", 500)):
                font = cv2.FontFace(face)
                def real(c, font=font, weight=weight): im = np.zeros((130, 130, 3), np.uint8); cv2.putText(im, c, (20, 95), (255, 255, 255), font, 72, weight); return im[:, :, 0]
                real("A"); draw.append((real, UPPER + LOWER + DIGIT + "+=/*?"))
        except (cv2.error, TypeError): pass
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.load_default(72)
        for bold in (0, 3):
            def aileron(c, bold=bold): im = Image.new("L", (130, 130)); ImageDraw.Draw(im).text((20, 20), c, 255, font, stroke_width=bold); return np.array(im)
            draw.append((aileron, UPPER + LOWER + DIGIT + "+=/*?"))
    except (ImportError, TypeError, OSError): pass
    for t in (8, 14):                                                           # signs that some fonts lack
        def sign(c, t=t):
            im = np.zeros((130, 130), np.uint8)
            if c == "-": cv2.rectangle(im, (30, 60), (90, 60 + t), 255, -1)
            if c == "×": cv2.line(im, (35, 40), (85, 90), 255, t); cv2.line(im, (85, 40), (35, 90), 255, t)
            if c == "÷": cv2.rectangle(im, (30, 62), (92, 62 + t - 4), 255, -1); cv2.circle(im, (61, 42), t - 1, 255, -1); cv2.circle(im, (61, 86), t - 1, 255, -1)
            return im
        draw.append((sign, "-×÷"))
    cs, vs, ws = [], [], []
    for f, chars in draw:
        for c in chars:
            im = f(c); r, k = np.where((im > 100).any(1))[0], np.where((im > 100).any(0))[0]
            if len(r) and len(k): g = im[r[0]:r[-1] + 1, k[0]:k[-1] + 1]; cs.append(c); vs.append(shape(g)); ws.append(g.shape[1] / g.shape[0])
    return np.array(cs), np.array(vs), np.array(ws)
def shape(g):
    """One mark, stretched to a common size and softened, ready to compare."""
    v = np.zeros((30, 22), np.float32); v[3:27, 3:19] = cv2.resize(g.astype(np.float32), (16, 24), interpolation=cv2.INTER_AREA if g.shape[0] > 24 else cv2.INTER_LINEAR); v = cv2.GaussianBlur(v, (0, 0), 1.3).ravel(); v -= v.mean(); return v / (np.linalg.norm(v) + 1e-6)

ALL = UPPER + LOWER + DIGIT + SIGNS; AT = {c: i for i, c in enumerate(ALL)}
class Letters:
    """Reads marks one at a time. What the page itself showed us (a keyboard on the screen, a letter we typed) counts more than our own fonts."""
    def __init__(self):
        cs, vs, ws = letters(); o = np.argsort([AT[c] for c in cs], kind="stable"); at = np.array([AT[c] for c in cs])[o]; self.vs, self.ws = vs[o], np.log(ws[o]); self.starts = np.searchsorted(at, np.arange(len(ALL))); self.known = {}; self.memo = {}
    def learn(self, c, g):
        """This mark on the page is certainly a c."""
        q = self.known.setdefault(AT[c], []); v = shape(g)
        if all(float(v @ o[0]) < .97 for o in q) and len(q) < 6: q.append((v, g.shape[1] / g.shape[0])); self.memo.clear()
    def table(self, looks):
        """How much each mark looks like every character of ALL: about 1 for the same letter."""
        keys = [(g.shape, g.tobytes()) for g in looks]; new = [i for i, k in enumerate(keys) if k not in self.memo]
        if len(self.memo) > 3000: self.memo.clear(); new = range(len(keys))
        if len(new):
            Q = np.array([shape(looks[i]) for i in new]); w = np.array([looks[i].shape[1] / looks[i].shape[0] for i in new]); S = Q @ self.vs.T - .28 * np.maximum(0, np.abs(np.log(w)[:, None] - self.ws[None]) - .12); S = np.maximum.reduceat(S, self.starts, axis=1)
            for c, l in self.known.items():
                for v, r in l: S[:, c] = np.maximum(S[:, c], Q @ v + .06 - .5 * np.maximum(0, np.abs(np.log(w / r)) - .06))
            for i, q in zip(new, S): self.memo[keys[i]] = q
        return np.array([self.memo[k] for k in keys])
    def read(self, looks, chars):
        """The most likely of `chars` for every mark, and how sure we are on average."""
        i = [AT[c] for c in chars]; T = self.table(looks)[:, i]; return "".join(chars[k] for k in T.argmax(1)), float(T.max(1).mean())
    def says(self, looks, name):
        """How much a run of marks looks like `name`, in capitals or small letters."""
        T = self.table(looks); return float(np.mean([max(T[k, AT[c.upper()]], T[k, AT[c.lower()]]) for k, c in enumerate(name)]))

def marks(gray, least=7, most=90, contrast=45):
    """Everything on the picture that could be a letter, dark or light: rows of words, each word a list of (x, y, w, h, look). Dots
    belong to the letter under or over them."""
    H, W = gray.shape; out = []; g = gray.astype(np.int16)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * (least + 10) + 1, 2 * (least + 10) + 1))
    for sign in (1, -1):
        hat = cv2.subtract(gray, cv2.morphologyEx(gray, cv2.MORPH_OPEN, k)) if sign > 0 else cv2.subtract(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k), gray)
        m = (hat > contrast).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); items = []
        for i in range(1, min(n, 1500)):
            x, y, w, h, a = st[i]
            if a >= 3 and h <= most and w <= 1.6 * most and x > 0 and y > 0 and x + w < W and y + h < H: items.append([int(x), int(y), int(w), int(h), int(a)])
        for r in rows(items, least): out.append((sign, hat, finer(hat, r, least)))
    return out
def finer(hat, line, least):
    """Letters of a small font run together. Cut the line out again with a threshold that suits its own contrast."""
    x0, y0, x1, y1 = min(q[0] for q in line), min(q[1] for q in line), max(q[0] + q[2] for q in line), max(q[1] + q[3] for q in line); part = hat[y0:y1, x0:x1]; top = float(np.percentile(part, 97))
    if top * .42 <= 46 or y1 - y0 > 40: return line
    n, _, st, _ = cv2.connectedComponentsWithStats((part > .42 * top).astype(np.uint8), connectivity=4 if y1 - y0 < 22 else 8); items = [[int(x) + x0, int(y) + y0, int(w), int(h), int(a)] for x, y, w, h, a in st[1:] if a >= 2]; new = rows(items, max(4, least - 2)); new = max(new, key=len) if new else line
    return new if len(new) >= len(line) else line
def rows(items, least=7):
    """Puts marks into lines and words."""
    flat = lambda q: q[2] > 1.7 * q[3] and q[2] >= 6                             # a minus, or half of an equals sign
    big = sorted((q for q in items if (q[3] >= least or flat(q) and q[3] > 1) and q[2] < (7 if q[3] < 24 else 2.2) * q[3] + 4 and q[4] > .1 * q[2] * q[3]), key=lambda q: q[0]); lines = []
    for q in big:
        best = None
        for l in lines:
            p = l[-1]; gap = q[0] - p[0] - p[2]; h = max(z[3] for z in l[-3:]); over = min(p[1] + p[3], q[1] + q[3]) - max(p[1], q[1])
            if (-.2 * h < gap or flat(q) and flat(p) and abs(q[0] - p[0]) < .2 * q[2] + 2) and gap < 1.6 * h and (min(z[1] for z in l[-3:]) < q[1] + q[3] / 2 < max(z[1] + z[3] for z in l[-3:]) if flat(q) else over > (.4 if not flat(p) else 0) * min(p[3], q[3]) and max(q[3], h) < 2.3 * min(q[3], h)) and (best is None or gap < best[0]): best = (gap, l)
        if best: best[1].append(q)
        else: lines.append([q])
    small = [q for q in items if q[3] < least or q[2] < 1.6 * q[3] and q[3] < 14] if len(big) < 400 else []
    for l in lines:
        h = max(q[3] for q in l); x0, x1, y0, y1 = l[0][0], l[-1][0] + l[-1][2], min(q[1] for q in l), max(q[1] + q[3] for q in l)
        for q in [q for q in small if q[3] < .45 * h and q not in l]:                                                         # dots of i and j, bars of minus and equals
            if x0 - 1.2 * h < q[0] < x1 + 1.2 * h and y0 - .5 * h < q[1] and q[1] + q[3] < y1 + .15 * h and q[2] < 1.2 * h: l.append(list(q))
        l.sort(key=lambda q: q[0]); i = 0
        while i < len(l) - 1:                                                   # parts that stand above each other are one letter
            a, b = l[i], l[i + 1]; over = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
            if over > .5 * min(a[2], b[2]): x, y = min(a[0], b[0]), min(a[1], b[1]); l[i:i + 2] = [[x, y, max(a[0] + a[2], b[0] + b[2]) - x, max(a[1] + a[3], b[1] + b[3]) - y, a[4] + b[4]]]
            else: i += 1
    return lines
def words(line, wide=.3):
    """Cuts one line at the gaps between words."""
    h = float(np.percentile([q[3] for q in line], 85)); out = [[line[0]]]
    for a, b in zip(line, line[1:]):
        if b[0] - a[0] - a[2] > wide * h: out.append([b])
        else: out[-1].append(b)
    return out
