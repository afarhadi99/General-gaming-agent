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
