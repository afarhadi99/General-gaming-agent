"""Notices a panel that has just appeared: a solid patch that was not there a moment ago and has not moved since, while the game may go on
behind it. End pages, level results and choices look like that, whatever they say and in whatever language."""
import cv2, numpy as np

class Panels:
    WIDE = 120
    def __init__(s): s.past = []; s.now = None; s.since = 0.0; s.rest = {}; s.shape = None; s.fresh, s.album = [], []
    def look(s, e, t, playing=False, picky=False):
        """Once for every picture. Returns True as long as a new panel is standing there. While playing, an album of older pictures is kept: what it
        shows is a part of the game that something had covered. picky: such a part is no panel, and a panel nobody acted on does not hide the next one."""
        w = s.WIDE; h = max(20, round(w * e.H / e.W)); g = cv2.resize(e.gray, (w, h), interpolation=cv2.INTER_AREA)
        if s.shape != g.shape: s.past = []; s.now = None; s.shape = g.shape; s.fresh, s.album = [], []
        s.past = s.past[-24:] + [(t, g)]
        if not playing or s.now: s.fresh = []
        elif not s.fresh or t - s.fresh[-1][0] > .9:
            s.fresh.append((t, g))
            if t - s.fresh[0][0] > 2.9: s.album = s.album[-59:] + [s.fresh.pop(0)[1]]
        if s.now:
            x, y, a, b = s.now["box"]; part = g[y:y + b, x:x + a]
            if float((cv2.absdiff(part, s.now["look"]) > 20)[s.now["mask"]].mean()) > .35: s.past = s.past if picky and not s.now.get("acted") else []; s.now = None                 # what was behind it is no news
            return s.now is not None
        if len(s.past) < 9: return False
        last = [q for _, q in s.past[-5:]]; still = (np.max(last, 0).astype(int) - np.min(last, 0)) < 9; before = [q for _, q in s.past[:-6]][-8:]
        new = still & (np.min([cv2.absdiff(g, q) for q in before], 0) > 14)              # unlike anything that stood here before
        m = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        for i in np.argsort(-st[1:, 4])[:2] + 1 if n > 1 else ():
            x, y, a, b, area = (int(v) for v in st[i])
            if a > .22 * w and b > .1 * h and area > .035 * w * h and area > .62 * a * b and area < .75 * w * h and .25 < (x + a / 2) / w < .75 and .15 < (y + b / 2) / h < .85:
                q = dict(box=(x, y, a, b), look=g[y:y + b, x:x + a].copy(), mask=lab[y:y + b, x:x + a] == i, t=t, pics=len(s.album))
                q["known"] = min((float((cv2.absdiff(q["look"], o[y:y + b, x:x + a]) > 14)[q["mask"]].mean()) for o in s.album), default=1.0)      # the share that looks unlike every older picture
                if picky and q["known"] < .35: continue
                s.now = q; return True
        return False
    def key(s): x, y, a, b = s.now["box"]; return ("panel", round(x / 12), round(y / 12), round(a / 12), round(b / 12))
    def spots(s, e):
        """Places on the panel that look like something to press, best first: patches of another colour, vivid ones and low ones before the others."""
        x, y, a, b = s.now["box"]; f = e.img.shape[1] / s.WIDE; x0, y0, x1, y1 = (int(v * f) for v in (x, y, x + a, y + b)); im = e.img[y0:y1, x0:x1]
        if im.size == 0: return []
        q = (im >> 4).astype(int); code = q[..., 0] << 8 | q[..., 1] << 4 | q[..., 2]; v, c = np.unique(code, return_counts=True); m = int(v[c.argmax()]); base = np.array([(m >> 8 & 15) * 16 + 8, (m >> 4 & 15) * 16 + 8, (m & 15) * 16 + 8])
        n, lab, st, ce = cv2.connectedComponentsWithStats((np.abs(im.astype(int) - base).max(2) > 45).astype(np.uint8)); out = []; H, W = im.shape[:2]
        for i in range(1, min(n, 200)):
            X, Y, A, B, area = (int(z) for z in st[i])
            if not (.07 * W < A < .95 * W and .06 * H < B < .7 * H and area > .3 * A * B): continue
            col = np.median(im[lab == i], 0); vivid = float(col.max() - col.min()) / 255; out.append((vivid + 1.2 * (Y + B / 2) / H + .5 * (1 - abs((X + A / 2) / W - .5) * 2) + .4 * min(1, A / (.3 * W)), ((x0 + X + A / 2) * e.k, (y0 + Y + B / 2) * e.k)))
        return [q for _, q in sorted(out, reverse=True)[:4]]
