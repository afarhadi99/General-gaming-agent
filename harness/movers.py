"""Things that move by themselves, in a place that scrolls: the scrolling is measured and taken away, and what still changed is followed."""
import cv2, numpy as np

class Body:
    """One fighter: where it is, how big, and how well it does what our keys say."""
    @property
    def went(s): return float(np.hypot(s.ox, s.oy))      # how far it got through the place since we first saw it
    # stuck: for how many pictures it kept its place on the screen while the place went by: writing, not a person
    def __init__(s, x, y, w, h, t): s.x, s.y, s.w, s.h, s.t, s.born = x, y, w, h, t, t; s.obey = 0.0; s.step = 0.0; s.hits = 1; s.e = 0.0; s.ox = s.oy = 0.0; s.hid = 0; s.stuck = 0; s.look = s.shot = None
class Stage:
    """Works on a picture 240 wide; all positions it gives are in those pixels. level: seen from the side, where near things scroll
    faster than far ones. Otherwise seen from above, where the whole place scrolls as one, in any direction."""
    WIDE, BANDS, FAR = 240, 20, 10
    def __init__(s, level=True): s.level = level; s.rise = 0.0; s.grey = s.window = None; s.prev = None; s.old = []; s.sum = np.zeros(s.BANDS); s.climb = 0.0; s.bodies = []; s.k = 1.0; s.pan = [0] * s.BANDS; s.busy = 0.0; s.mean = 0.0
    def shifts(s, a, b):
        """How far each strip of the place moved sideways since the last picture: near things scroll faster than far ones."""
        H, R, n = a.shape[0], s.FAR, s.BANDS; out = []; a, b = a[::2, :, 1].astype(np.int16), b[::2, :, 1].astype(np.int16); H = a.shape[0]
        for i in range(n):
            y0, y1 = i * H // n, (i + 1) * H // n; p = b[y0:y1, R:-R]; c = np.array([np.minimum(np.abs(p - a[y0:y1, R - q:a.shape[1] - R - q]), 40).mean() + .02 * abs(q) for q in range(-R, R + 1)]); j = int(c.argmin()); out.append(j - R if c[R] - c[j] > .6 else 0)
        return out
    def slide(s, im):
        """How far the whole place moved since the last picture."""
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32); old, s.grey = s.grey, g
        if old is None or old.shape != g.shape: s.window = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F); s.rise = 0.0; return [0.0] * s.BANDS
        (x, y), sure = cv2.phaseCorrelate(old, g, s.window); x, y = (x, y) if sure > .15 and abs(x) < 40 and abs(y) < 40 else (0, 0); s.rise = y if abs(y) > .4 else 0.0; return [x if abs(x) > .4 else 0.0] * s.BANDS
    def moved(s, a, sh, up):
        """An old picture brought to where the place is now, and which part of it is known."""
        H, W, n = a.shape[0], a.shape[1], s.BANDS; ok = np.ones((H, W), np.uint8)
        if not s.level:
            x = sh[0]; o = cv2.warpAffine(a, np.float32([[1, 0, x], [0, 1, up]]), (W, H), borderMode=cv2.BORDER_REPLICATE) if x or up else a; m, u = int(np.ceil(abs(x))) + (x != 0), int(np.ceil(abs(up))) + (up != 0)
            if m: ok[:, :m] = ok[:, :m] * (x < 0); ok[:, W - m:] = ok[:, W - m:] * (x > 0)
            if u: ok[:u] = ok[:u] * (up < 0); ok[H - u:] = ok[H - u:] * (up > 0)
            return o, ok
        o = a.copy()
        for i, q in enumerate(sh):
            if not q: continue
            y0, y1 = i * H // n, (i + 1) * H // n; o[y0:y1] = np.roll(a[y0:y1], q, 1); q = max(-W + 1, min(W - 1, q))
            if q > 0: ok[y0:y1, :q + 1] = 0
            else: ok[y0:y1, q - 1:] = 0
        return o, ok
    def band(s, y): return s.pan[max(0, min(s.BANDS - 1, int(y / s.H * s.BANDS)))]
    def look(s, e, way):
        """way: which way our keys pushed us lately, -1 to 1. Returns the bodies."""
        W = s.WIDE; h, w = e.img.shape[:2]; im = cv2.resize(e.img, (W, round(h * W / w)), interpolation=cv2.INTER_AREA); s.H = im.shape[0]; s.k = e.W / W; prev, s.prev, t = s.prev, im, e.t
        if prev is None or prev.shape != im.shape: s.old = [(im, np.zeros(s.BANDS), 0.0)]; s.sum = np.zeros(s.BANDS); s.climb = 0.0; s.bodies = []; s.grey = None; s.pan = [0] * s.BANDS; _ = None if s.level else s.slide(im); return []
        s.pan = s.shifts(prev, im) if s.level else s.slide(im); K = np.ones((3, 3), np.uint8); s.im = im; s.sum = s.sum + s.pan; s.climb += s.rise; d = None
        for back in (1, 3, 7):                                                                  # different from every one of these: it is here now and was not before. Ground that somebody just left was there earlier
            if back > len(s.old): break
            a, sh, up = s.old[-back]; q, ok = s.moved(a, (s.sum - sh) if not s.level else [int(v) for v in s.sum - sh], s.climb - up)
            new = (cv2.max(cv2.subtract(im, cv2.dilate(q, K)), cv2.subtract(cv2.erode(q, K), im)).max(2) > 24).astype(np.uint8)
            if back == 1: d = new * ok; s.busy = float(d.mean())
            else: d &= new | (1 - ok)
        s.old = s.old[-6:] + [(im, s.sum, s.climb)]
        if s.busy > .25: return s.bodies                                                       # another screen
        hot = cv2.morphologyEx(cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((4, 3), np.uint8)); hot[:int(.14 * s.H)] = 0
        n, _, st, ce = cv2.connectedComponentsWithStats(hot, connectivity=8); tall = s.tall(); bs = []
        for i in range(1, n):
            x, y, bw, bh, a = st[i]
            if bh < max(6, .35 * tall) or a < 20 or bh < .5 * bw and bw > 2.2 * tall: continue
            bs.append((x + bw / 2, y + bh / 2, bw, bh, int(d[y:y + bh, x:x + bw].sum())))
        s.code = ((im[..., 0] >> 5).astype(np.int32) << 6) | ((im[..., 1] >> 5).astype(np.int32) << 3) | (im[..., 2] >> 5); s.d = d; s.match(bs, way - s.mean, t); s.mean += .1 * (way - s.mean); return s.bodies
    def tall(s): return float(np.median([b.h for b in s.bodies])) if s.bodies else .12 * s.WIDE
    def cut(s, b, x, y):
        """The picture where a body stands, always of one size."""
        w, h = int(b.w), int(b.h); x0, y0 = int(x - w / 2), int(y - h / 2); c = s.im[max(0, y0):y0 + h, max(0, x0):x0 + w]; return cv2.resize(c, (8, 12), interpolation=cv2.INTER_AREA).astype(np.int16) if min(c.shape) > 2 else None
    def match(s, bs, way, t):
        for b in s.bodies: b.x += s.band(b.y); b.y += s.rise; b.e *= .93
        near = .11 * s.WIDE; tall = s.tall(); left = []
        for q in bs:                                                                           # two that stand close make one wide heap
            if q[2] > 1.2 * max(q[3], .8 * tall): left += [(q[0] - q[2] / 4, q[1], q[2] / 2, q[3], q[4] / 2), (q[0] + q[2] / 4, q[1], q[2] / 2, q[3], q[4] / 2)]
            else: left.append(q)
        pairs = sorted((abs(q[0] - b.x) + .5 * abs(q[1] - b.y) - min(4, .01 * b.e), i, j) for i, b in enumerate(s.bodies) for j, q in enumerate(left)); done, used = set(), set()
        for c, i, j in pairs:
            b = s.bodies[i]; x, y, w, h, a = left[j]
            if i in done or j in used or c > near + .3 * w: continue
            done.add(i); used.add(j); pan = s.band(b.y), s.rise; b.stuck = b.stuck if abs(pan[0]) + abs(pan[1]) < 2 else b.stuck + 1 if abs(x - b.x + pan[0]) + abs(y - b.y + pan[1]) < 1.6 else max(0, b.stuck - 2); b.w += .3 * (w - b.w); b.h += .3 * (h - b.h); dx = x - b.x; b.step = .5 * b.step + .5 * dx; b.ox += .8 * dx; b.oy += .5 * (y - b.y); b.x += .8 * dx; b.y += .5 * (y - b.y); b.t = t; b.hits += 1; b.e += .07 * a
            b.obey = .96 * b.obey + max(-1.5, min(1.5, dx * way)) * (abs(way) > .15); b.hid = 0; b.shot = s.cut(b, b.x, b.y); x0, y0 = max(0, int(x - w / 2)), max(0, int(y - h / 2)); box = slice(y0, int(y + h / 2) + 1), slice(x0, int(x + w / 2) + 1); c = s.code[box][s.d[box] > 0]
            if len(c) > 12 and w < 1.1 * h: c = np.bincount(c, minlength=512).astype(np.float32); c /= np.linalg.norm(c); b.look = c if b.look is None else .9 * b.look + .1 * c
        for j, (x, y, w, h, a) in enumerate(left):
            if j not in used and all(abs(x - b.x) > .4 * b.w + 2 or abs(y - b.y) > .7 * b.h for b in s.bodies): s.bodies.append(Body(x, y, w, h, t))
        s.bodies.sort(key=lambda b: -b.e); keep = []
        for b in s.bodies:
            over = next((o for o in keep if abs(b.x - o.x) < .7 * o.w + 2 and abs(b.y - o.y) < .8 * o.h), None); known = b.hits > 2 and b.w < 1.3 * b.h
            if b.t < t and known:                                                              # not seen to move. It still looks the same there: it stands still. Somebody else is there: it may be behind
                off = [(float(np.abs(c - b.shot).mean()), q) for q in (0, -2, 2, -4, 4) for c in [s.cut(b, b.x + q, b.y)] if c is not None and b.shot is not None]; same = bool(off) and min(off)[0] < (24 if s.level else 16); b.x += min(off)[1] * .5 if same else 0
                if same: b.hid = max(0, b.hid - 1); b.e /= .94
                else: b.hid += (.3 if over.w > .85 * over.h else .8) if over else 2
            if (b.hid < 7 if known else t - b.t < .7) and t - b.t < (20 if b.hits > 5 else 5) and -5 < b.x < s.WIDE + 5: keep.append(b)
        s.bodies = keep[:12]
