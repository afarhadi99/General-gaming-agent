"""What code can see in a frame: change, moving things, separate objects, buttons. No model, a few milliseconds."""
import cv2, numpy as np
cv2.setNumThreads(1)

class Blob:
    __slots__ = ("x", "y", "w", "h", "area", "color", "vx", "vy", "age", "id")
    def __init__(s, x, y, w, h, area, color): s.x, s.y, s.w, s.h, s.area, s.color, s.vx, s.vy, s.age, s.id = x, y, w, h, area, color, 0.0, 0.0, 0, 0
    @property
    def left(s): return s.x - s.w / 2
    @property
    def right(s): return s.x + s.w / 2
    @property
    def top(s): return s.y - s.h / 2
    @property
    def bottom(s): return s.y + s.h / 2
    def __repr__(s): return f"({s.x:.0f},{s.y:.0f} {s.w:.0f}x{s.h:.0f} v{s.vx:.0f},{s.vy:.0f})"

class Eye:
    """Works on a copy at most 480 px wide. Every position it reports is in real screen pixels."""
    WIDE = 480
    def __init__(self): self.img = self.gray = self.prev = self.prev2 = self.prev_img = None; self.t = self.dt = 0.0; self.k = 1.0; self.tracks = []; self.anchor = None

    def see(self, jpeg, t):
        full = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR); h, w = full.shape[:2]
        self.k = max(1.0, w / self.WIDE); self.W, self.H = w, h
        img = cv2.resize(full, (round(w / self.k), round(h / self.k)), interpolation=cv2.INTER_AREA) if self.k > 1 else full
        same = self.gray is not None and self.gray.shape == img.shape[:2]
        self.prev2 = self.prev if same else None; self.prev, self.prev_img = (self.gray, self.img) if same else (None, None); self.img = img; self.gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.dt = max(1e-3, t - self.t); self.t = t; self.full = full
        self.diff = cv2.absdiff(self.gray, self.prev) if same else np.zeros_like(self.gray)
        moved = (self.diff > 18).astype(np.float32); self.change = float(moved.mean()); self._fg = None
        # a frame counter or a blinking light changes all the time and says nothing about the game: ignore pixels that always change
        if not same: self.heat = np.zeros_like(moved)
        self.news = float((moved * (cv2.dilate(self.heat, np.ones((5, 5))) < .13)).mean()); self.heat = .93 * self.heat + .07 * moved
        return self

    def background(self):
        """The most common colour, and a mask of everything that differs from it."""
        if self._fg is None:
            q = (self.img >> 4).astype(np.int32); code = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
            v, c = np.unique(code, return_counts=True); m = int(v[c.argmax()])
            self.bg = np.array([(m >> 8 & 15) * 16 + 8, (m >> 4 & 15) * 16 + 8, (m & 15) * 16 + 8]); self.bg_share = c.max() / code.size
            self._fg = (np.abs(self.img.astype(np.int16) - self.bg).max(2) > 40).astype(np.uint8)
        return self._fg

    def blobs(self, mask, min_area=6, max_share=.25):
        n, _, st, ce = cv2.connectedComponentsWithStats(mask, connectivity=8); k, out = self.k, []
        lim = max_share * mask.size
        for i in np.argsort(-st[1:, 4])[:120] + 1:
            x, y, w, h, a = st[i]
            if a < min_area: break
            if a > lim: continue
            c = self.img[min(int(ce[i][1]), self.img.shape[0] - 1), min(int(ce[i][0]), self.img.shape[1] - 1)]
            x, y, w, h, a = map(float, (x, y, w, h, a)); out.append(Blob((x + w / 2) * k, (y + h / 2) * k, w * k, h * k, a * k * k, tuple(int(v) for v in c)))
        return out

    def objects(self): return self.blobs(self.background())
    def things(self):
        """Separate objects, also on a patterned floor. On a plain one they are whatever has another colour. Otherwise we remember what each
        place looks like when nothing happens there, and see what differs from that now. Call it once for every picture."""
        fg = self.background(); same = self.prev is not None and self.diff.shape == self.gray.shape
        if not same or self.change > .3 or getattr(self, "scene", None) is None or self.scene.shape != self.img.shape: self.scene = self.img.copy(); self.rest = np.zeros(self.gray.shape, np.uint8); self.fresh = self.t
        else:
            self.rest = np.where(self.diff < 10, np.minimum(self.rest, 200) + 1, 0).astype(np.uint8); m = self.rest >= 15; self.scene[m] = self.img[m]
        if self.bg_share > .45: return self.blobs(fg)
        m = (cv2.absdiff(self.img, self.scene).max(2) > 30).astype(np.uint8); return self.blobs(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))) if m.mean() < .2 else self.blobs(fg)
    def lively(self, b):
        """Did the picture change here in the last second and a half? Things in a row that follow each other look as if they stood still."""
        k = self.k; y, x = int(b.y / k), int(b.x / k); r = max(1, int(.25 * min(b.w, b.h) / k)); q = self.rest[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]; return bool(q.size) and float(q.mean()) < 8 and self.t - self.fresh > 1.6
    def movers(self, min_area=8):
        """Where moving things are NOW. A plain frame difference also lights up where they just were, so a pixel must
        differ from both of the last two frames."""
        m = self.diff > 18
        if self.prev2 is not None and self.prev2.shape == self.gray.shape: m = m & (cv2.absdiff(self.gray, self.prev2) > 18)
        return self.blobs(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), min_area)

    def track(self, blobs=None):
        """Match objects to the last frame's by position and size, which gives each a velocity in pixels a second."""
        new = self.objects() if blobs is None else blobs; old = list(self.tracks); dt = self.dt
        for b in new:
            best, bd = None, 1e9
            for o in old:
                if abs(o.w - b.w) > 6 + .35 * o.w or abs(o.h - b.h) > 6 + .35 * o.h: continue
                d = abs(o.x + o.vx * dt - b.x) + abs(o.y + o.vy * dt - b.y) + .3 * (abs(o.x - b.x) + abs(o.y - b.y))
                if d < bd: best, bd = o, d
            if best is not None and bd < 900 * dt + 20:
                vx, vy = (b.x - best.x) / dt, (b.y - best.y) / dt; b.age = best.age + 1; b.vx, b.vy = vx, vy; b.id = best.id; old.remove(best)
            else: self.ids = b.id = getattr(self, "ids", 0) + 1
        self.tracks = new; return new

    def pair(self, new):
        """Like track, but among many lookalikes: the closest pairs are matched first, and colour counts as well."""
        old, dt, far = self.tracks, self.dt, 900 * self.dt + 20; pairs = []
        for i, b in enumerate(new):
            for j, o in enumerate(old):
                if abs(o.x - b.x) + abs(o.y - b.y) > 1.5 * far or abs(o.w - b.w) > 6 + .35 * o.w or abs(o.h - b.h) > 6 + .35 * o.h: continue
                d = abs(o.x + o.vx * dt - b.x) + abs(o.y + o.vy * dt - b.y) + .3 * (abs(o.x - b.x) + abs(o.y - b.y)); other = sum(abs(int(p) - int(q)) for p, q in zip(o.color, b.color)) > 150
                if d < far: pairs.append((d + .06 * self.W * other, i, j))
        a, c = set(), set()
        for d, i, j in sorted(pairs):
            if i in a or j in c: continue
            a.add(i); c.add(j); b, o = new[i], old[j]; b.age = o.age + 1; b.vx, b.vy = (b.x - o.x) / dt, (b.y - o.y) / dt; b.id = o.id
        for b in new:
            if not b.id: self.ids = b.id = getattr(self, "ids", 0) + 1
        self.tracks = new; return new

    def buttons(self):
        """Filled rectangles about the size and shape of a button, most likely first."""
        out = []
        g = cv2.GaussianBlur(cv2.createCLAHE(4.0, (6, 6)).apply(self.gray), (3, 3), 0); e = cv2.dilate(cv2.Canny(g, 40, 120), np.ones((2, 2), np.uint8))      # contrast raised: dark menus have faint buttons
        cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE); H, W = self.gray.shape
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if not (.06 * W < w < .7 * W and .025 * H < h < .2 * H and 1.2 < w / h < 9): continue
            cx, cy = x + w / 2, y + h / 2; fill = cv2.contourArea(c) / (w * h)
            out.append((fill + .5 * (1 - abs(cx / W - .5) * 2) + 1.2 * (cy / H) + 1.6 * min(1, w / (.4 * W)), cx * self.k, cy * self.k, w * self.k))
        out.sort(reverse=True); keep = []
        for s, x, y, w in out:
            if all(abs(x - a) + abs(y - b) > 24 for a, b, _ in keep): keep.append((x, y, w))
        # a column of buttons is a menu, and menus put "play" on top
        if keep: col = [b for b in keep if abs(b[0] - keep[0][0]) < .04 * self.W and .8 < b[2] / keep[0][2] < 1.25]; keep = sorted(col, key=lambda b: b[1]) + [b for b in keep if b not in col]
        return [b[:2] for b in keep[:6]]
