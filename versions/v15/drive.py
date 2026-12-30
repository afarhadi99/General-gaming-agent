"""Driving a car along a road, seen from behind in perspective or from straight above.

1. Find the part of the page that is the game (what moves), and our own car (what stays put, low in the picture, while the road goes by).
2. Trace the road's left and right edge row by row. Its half-width w in a row says how far away that row is (1 / w), whatever the hills do.
   Sideways positions are measured in half-widths: u = -1 is the left edge, +1 the right one.
3. In every column the lowest pixel that is not road is where something stands on it. Those are followed from picture to picture.
4. Plan about two seconds ahead: where each thing will be, how far a bend will push us, which way round is cheapest, and whether
   slowing down saves more than it costs. How strongly steering and bends move us is learned while driving.
"""
import re
import cv2, numpy as np
from skills import Skill
WIDE = 400                                   # the game is looked at this many pixels wide
KNOTS = np.array([1., 5., 10., 17., 27., 40.])
VS = np.arange(0, 28, .4)                    # speeds considered, in distances-to-our-car a second
_DG = .05; _G = np.arange(1.25, 7.5, _DG); _U = np.array([-1.6, -1.35, -1.08, -.33, 0, .33, 1.08, 1.35, 1.6])

def pedals(brief):
    """Which key is gas, brake, left and right, however the brief puts it: "W to accelerate", "X brakes", "hold Space for gas"."""
    d, gas, brake = dict(brief.dirs), brief.gas, None
    for c in re.split(r"[.;,]|\band\b(?= [A-Za-z]+(?: arrow| key)?s? (?:to |for |is )?(?:brak|slow|accel|gas|steer))", brief.controls):
        ks, low = brief._keys(c), c.lower()
        if not ks:
            m = re.search(r"\b(up|down)\b", low); ks = [d[m[1]]] if m and m[1] in d else []
        if len(ks) > 2:                                                          # "the arrow keys: up to accelerate" names all four, so go by the word
            m = re.findall(r"\b(up|down)\b", low); ks = [d[q] for q in m if q in d][:1] if m else []
        if not ks: continue
        if re.search(r"\bbrak|slow|reverse|decelerat", low): brake = brake or ks[-1]
        if re.search(r"(?<!de)(?<!de-)accelerat|throttle|\bgas\b|speed up|go faster|drive forward|full speed", low): gas = ks[0]
    ks = brief._keys(brief.controls)
    if {"w", "a", "s", "d"} <= set(ks) and not {"up", "left"} <= set(d): d = dict(up="w", down="s", left="a", right="d", **{k: v for k, v in d.items() if k not in ("up", "down", "left", "right")})
    if not d.get("left"):
        for a, b in (("a", "d"), ("ArrowLeft", "ArrowRight"), ("q", "d"), ("z", "x")):
            if a in ks and b in ks and gas not in (a, b): d["left"], d["right"] = a, b; break
    gas = gas or d.get("up"); brake = brake or d.get("down")
    return gas, (None if brake == gas else brake), d.get("left"), d.get("right")

def hat(z, j):
    """Hat function number j over KNOTS; the last one stays up."""
    e = np.zeros(len(KNOTS)); e[j] = 1; return np.interp(z, KNOTS, e)
_Z = np.arange(1., 60., .25)
_PHI = np.stack([np.cumsum(np.cumsum(hat(_Z, j)) * .25) * .25 for j in range(len(KNOTS))])      # how far each piece of bend carries the road sideways

def apart(A, colour):
    """How far every pixel is from a colour, in the channel where they differ most."""
    a, b, c = cv2.split(cv2.absdiff(A, tuple(float(v) for v in colour) + (0.,))); return cv2.max(cv2.max(a, b), c)

class Thing:
    """Something standing on the road: sideways place, half-width, distance (1 = where our car is), its own speed, and how sure we are."""
    __slots__ = ("u", "hw", "z", "c", "P", "t", "age", "du")
    def __init__(s, u, hw, z, c, sure, t): s.u, s.hw, s.z, s.c, s.t, s.age, s.du, s.P = u, hw, z, c, t, 0, 0., np.array([[noise(z) ** 2, 0], [0, sure ** 2]])
    def move(s, dt, V): F = np.array([[1, dt], [0, 1]]); s.z += (s.c - V) * dt; s.P = F @ s.P @ F.T + np.diag([.01, .3 * dt])
    def see(s, u, hw, z, t, dt):
        k = s.P[:, 0] / (s.P[0, 0] + noise(z) ** 2); e = z - s.z; s.z += k[0] * e; s.c += k[1] * e; s.P = s.P - np.outer(k, s.P[0]); s.hw = max(hw, .9 * s.hw); s.du = .7 * s.du + .3 * np.clip((u - s.u) / dt, -1.5, 1.5) if s.age else 0.; s.u = u; s.t = t; s.age += 1
def noise(z): return .15 + z * z / 130

class Drive(Skill):
    name = "drive"
    def __init__(self, a):
        super().__init__(a); self.keys = pedals(self.b); self.heat = None; self.box = None; self.me = self.stay = self.patch = None; self.slides = 0; self.ref = None
        self.slope = self.wide = None; self.cams = []; self.row = None; self.things = []; self.V = 5.; self.gassed = True; self.usual = None; self.side_hist = np.zeros((2, 16384), np.float32); self.side_n = [0, 0]; self.side = 0; self.Vtop = 6.; self.belief = np.exp(-((VS - 2) / 6) ** 2).astype(np.float32); self.th = np.array([.4, .8, .3]); self.P = np.diag([.04, .04, .0002]); self.gain, self.tau = 1., .3
        self.u = 0.; self.was = None; self.did = [0., 0.]; self.kappa = np.zeros(len(KNOTS)); self.seen_t = -9.; self.n = 0; self.flat = False; self.steer = 0; self.dbg = {}
        self.sure, self.fine, self.off = None, 0, 0; self.dull, self.out, self.outs, self.way = 0, 0, 0, 0; self.fit = (0., 0., 0., 1.); self.ear, self.ear_best, self.mute = np.zeros(2), 0., 0

    # ---- what part of the picture is the game ----
    def panel(self):
        e = self.eye
        if e.diff.shape != (self.heat.shape if self.heat is not None else None): self.heat = np.zeros(e.diff.shape, np.float32); self.box = None
        self.heat = np.maximum(self.heat * .995, (e.diff > 14).astype(np.float32)); H, W = self.heat.shape
        if self.box is not None and self.n % 10: return
        def span(f, n):
            on = np.flatnonzero(f > .12)
            if not len(on): return None
            cut = np.flatnonzero(np.diff(on) > .06 * n); a = np.r_[0, cut + 1]; b = np.r_[cut, len(on) - 1]; i = int(np.argmax(on[b] - on[a])); return int(on[a[i]]), int(on[b[i]]) + 1
        x = span(self.heat[H // 3:].mean(0), W)
        y = span(self.heat[:, x[0]:x[1]].mean(1), H) if x else None
        if not y or x[1] - x[0] < (.3 if self.box or self.n > 9 else .6) * W or y[1] - y[0] < (.25 if self.box or self.n > 9 else .5) * H: return
        x0, x1 = (0 if x[0] < .015 * W else x[0]), (W if x[1] > .985 * W else x[1]); y1 = H if y[1] > .985 * H else y[1]; y0 = 0 if y[0] < .3 * H else y[0]
        new = tuple(int(round(v * e.k)) for v in (x0, y0, x1, y1)); old = self.box
        if old and (new[2] - new[0]) * (new[3] - new[1]) < .8 * (old[2] - old[0]) * (old[3] - old[1]): return
        if old is None or max(abs(a - b) for a, b in zip(new, old)) > .025 * e.W: self.box = new; self.me = self.stay = self.row = self.patch = None; self.slides = 0; self.wide = None; self.cams = []; self.ref = None if old is None or abs(new[2] - new[0] - old[2] + old[0]) > .1 * e.W else self.ref

    # ---- our own car ----
    def myself(self, I):
        """The patch low in the middle that is not road and does not change while everything else does."""
        H, W = I.shape[:2]; x, y, w, h = self.me or (.5 * W, .87 * H, .24 * W, .22 * H)
        if self.ref is None: return
        L = self.L; lo = H // 2; m = (apart(L[lo:], self.ref) > 26).astype(np.float32)
        if self.stay is None or self.stay.shape != m.shape: self.stay = m * .4; self.mean = L[lo:].copy(); self.wob = np.full(m.shape, 20., np.float32); self.stay_n = 0; return
        self.stay_n += 1; a, b, c = cv2.split(cv2.absdiff(L[lo:], self.mean)); cv2.accumulateWeighted(L[lo:], self.mean, .15); cv2.accumulateWeighted(cv2.max(cv2.max(a, b), c), self.wob, .15); cv2.accumulateWeighted(m, self.stay, .12)
        if self.me and self.patch is not None:                                  # some cameras stay put and we slide: look for the same patch near by
            P = self.patch; h_, w_ = P.shape[:2]; X0, Y0 = int(x - w_ / 2), int(y - h_ / 2); a, b = max(0, X0 - int(.14 * W)), max(0, Y0 - 6); view = I[b:Y0 + h_ + 6, a:X0 + w_ + int(.14 * W)]
            if view.shape[0] >= h_ and view.shape[1] >= w_:
                q = cv2.matchTemplate(view, P, cv2.TM_CCOEFF_NORMED); _, best, _, (i, j) = cv2.minMaxLoc(q); here = float(q[min(Y0 - b, q.shape[0] - 1), min(X0 - a, q.shape[1] - 1)])
                if best > .75 and best > here + .1: self.me = (a + i + w_ / 2, b + j + h_ / 2, w, h); self.slides = self.slides + 1
                elif best < .6:                                                 # it jumped, for example to a new start
                    q = cv2.matchTemplate(I[b:Y0 + h_ + 6], P, cv2.TM_CCOEFF_NORMED); _, best, _, (i, j) = cv2.minMaxLoc(q)
                    if best > .8: self.me = (i + w_ / 2, b + j + h_ / 2, w, h); self.was = None
        if self.stay_n < 10 or self.stay_n % 5 and self.me or self.slides > 3: return
        s = cv2.morphologyEx(((self.stay > .7) & (self.wob < 30)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, _, st, ce = cv2.connectedComponentsWithStats(s); best = None
        for i in range(1, n):
            a, b, c, d_, area = st[i]
            if area < .002 * H * W or c > .4 * W or not .2 * W < a + c / 2 < .8 * W or area < .35 * c * d_: continue
            sc = area * (1 - 1.2 * abs((a + c / 2) / W - .5))
            if best is None or sc > best[0]: best = (sc, a + c / 2, lo + b + d_ / 2, c, d_)
        if best:
            if self.me is None: q = best[1:]; self.patch = I[max(0, int(q[1] - q[3] / 2)):int(q[1] + q[3] / 2), max(0, int(q[0] - q[2] / 2)):int(q[0] + q[2] / 2)].copy()
            new = best[1:]                                                     # once known it keeps its size: a merge with a passing thing is not us
            if self.me is None or all(abs(a - b) < .15 * self.me[2] for a, b in zip(new, self.me)): self.me = new if self.me is None else tuple(.8 * o + .2 * q for o, q in zip(self.me, new)); self.odd = 0
            else:
                self.odd = getattr(self, "odd", 0) + 1
                if self.odd > 12 and new[2] * new[3] < self.me[2] * self.me[3]: self.me = new; self.odd = 0

    # ---- the road ----
    def learn_colour(self, I, L):
        H, W = I.shape[:2]; p = L[int(.6 * H):int(.97 * H), int(.2 * W):int(.8 * W)].reshape(-1, 3); q = (p.astype(np.int32) // 10) @ np.array([1024, 32, 1])
        v, c = np.unique(q, return_counts=True); k = p[q == v[c.argmax()]].mean(0); self.ref = p[np.abs(p - k).max(1) < 10].mean(0)

    def edge(self, cs, at, reach, k, way, y=0):
        """Where not-road turns into road (way = 1, the left edge) or road into not-road (-1), near `at`."""
        W = len(cs) - 1; a, b = int(max(k, at - reach)), int(min(W - k, at + reach))
        if b <= a: return None
        i = np.arange(a, b + 1); K = int(2.4 * k) + 1; q = cs[i + k] - cs[i], cs[i] - cs[np.maximum(i - K, 0)], cs[i] - cs[i - k], cs[np.minimum(i + K, W)] - cs[i]      # wider than a painted line on the outside
        s = (q[0] / k - q[1] / np.minimum(i, K) if way > 0 else q[2] / k - q[3] / np.minimum(W - i, K)) - .3 * np.abs(i - at) / max(1, reach); t0, c0, c1 = self.hide
        if y > t0: s[(i > c0 - k - 1) & (i < c1 + k + 1)] = -9                  # that is our own car
        j = int(s.argmax()); return float(i[j]) if s[j] > .45 else None

    def find(self, L, mx):
        """Once the camera is known (half-width `wide` at the bottom row, shrinking by `slope` a row) only our place, the bend and the hill are
        open: try them all on the nearest rows and keep what most edges agree with. Cars and trees in the way hide some edges, never all."""
        H, W = L.shape[:2]; ys = np.arange(H - 3, int(.45 * H), -3); w0 = self.wide - self.slope * (H - ys); ys = ys[w0 > .2 * self.wide]; n = len(ys)
        M = (apart(L[ys], self.ref) < 14).astype(np.float32); t0, c0, c1 = self.hide; low = ys > t0; M[low, c0:c1] = .5; cs = np.concatenate([np.zeros((n, 1), np.float32), np.cumsum(M, 1)], 1); X = np.arange(W + 1)[None]; k = np.clip(.07 * w0[w0 > .2 * self.wide], 3, 12).astype(int)[:, None]; r = np.arange(n)[:, None]
        E = (cs[r, np.minimum(X + k, W)] - 2 * cs[r, X] + cs[r, np.maximum(X - k, 0)]) / k; E[:, :4] = 0; E[:, -4:] = 0; E[low, max(0, c0 - 6):c1 + 6] = 0        # +1 where road begins, -1 where it ends
        us = np.arange(-2.6, 2.61, .04); bs = np.array([-.045, -.03, -.015, 0, .015, .03, .045]) * (12 if self.flat else 1); best = None; road = cs / 1.
        near = -.8 * np.clip(np.abs(us - self.u) - .15, 0, .8)
        for hill in (1.,) if self.flat else (1., .85, 1.15, .7, .55, 1.4, 1.8):
            w = self.wide - self.slope * hill * (H - ys); w = np.maximum(w, .1 * self.wide); z = self.depth(ys, w, H); off = -us[:, None, None] + bs[None, :, None] * (z - 1 if self.flat else (z - 1) ** 2 / 2)[None, None]       # us x bends x rows
            c = mx + off * w; l = np.clip(np.rint(c - w), 0, W).astype(int); q = np.clip(np.rint(c + w), 0, W).astype(int); i = np.arange(n)[None, None]; wt = np.sqrt(w) / np.sqrt(w).sum()
            s = ((np.clip(E[i, l], -.3, 1) + np.clip(-E[i, q], -.3, 1)) * wt).sum(2); inn = cs[i, q] - cs[i, l]; s += 3 * ((2 * (inn + (W - q + l) - (cs[i, -1] - inn)) / W - 1) * wt).sum(2) + near[:, None] - (.1 if self.flat else 1.5) * np.abs(bs)[None] - .25 * abs(hill - 1); j = int(s.argmax())
            if best is None or s.flat[j] > best[0]: a, b = np.unravel_index(j, s.shape); best = (float(s[a, b]), float(us[a]), float(bs[b]), hill)
        self.fit = best; return best if best[0] > 1.5 else None

    def beyond(self, cs, x, k, way, w):
        """The first place outward from x where the road's colour stops for more than a painted line."""
        W = len(cs) - 1; i = np.arange(int(x), int(np.clip(x + way * 1.5 * w, k + 1, W - k - 1)), way)
        if not len(i): return None
        q = (cs[i + k] - cs[i] if way > 0 else cs[i] - cs[i - k]) / k; j = np.flatnonzero(q < .3); return float(i[j[0]]) if len(j) else None

    def depth(self, y, w, H): return 1 + (H - y) / self.wide * 1. if self.flat else self.wide / np.maximum(w, 1)

    def trace(self, L, mx):
        H, W = L.shape[:2]; thr = 13; rows = range(int(.97 * H), int(.2 * H), -2); ref = self.ref; known = self.wide is not None and self.find(L, mx)
        if self.wide is not None and not known: return None
        def cum(y, r): m = np.abs(L[y] - r).max(1) < thr; return np.concatenate([[0], np.cumsum(m)]), m
        # an anchor: a row across which the whole road is seen
        cand = []
        for y in () if known else range(int(.42 * H), int(.9 * H), 6):
            cs, m = cum(y, ref); g = cv2.morphologyEx(m[None].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, max(3, int(.16 * W))), np.uint8))[0]
            on = np.flatnonzero(np.diff(np.r_[0, g, 0]))
            for a, b in zip(on[::2], on[1::2]):
                full = (cs[b] - cs[a]) / (b - a); inside = a > 3 and b < W - 3
                if b - a < .08 * W or full < .35: continue
                s = (b - a) / W * full + .6 * inside + (0 if self.row is None else -1.5 * min(1, abs((a + b) / 2 - np.interp(y, *self.row)) / W)) - .5 * abs(y / H - .62)
                cand.append((s, y, float(a), float(b), inside))
        out = {}
        if known:
            _, u, bend, hill = known; sl = self.slope * hill; f = np.arange(H - 1, 0, -2); w = self.wide - sl * (H - f); keep = (w > .42 * self.wide) if not self.flat else f > .75 * H; f, w = f[keep], w[keep]; c = mx + w * (-u + bend * (self.depth(f, w, H) - 1 if self.flat else (self.depth(f, w, H) - 1) ** 2 / 2))
            for y, a, b, w_ in zip(f, c - w, c + w, w):                          # look closely where the model says the edges are
                k = int(max(2, min(12, .09 * w_))); cs, m = cum(int(y), ref); a_, b_ = (self.edge(cs, q, .14 * w_, k, s, y) if k + 2 < q < W - k - 2 else None for q, s in ((a, 1), (b, -1)))
                if a_ is not None and b_ is not None and abs(b_ - a_ - 2 * w_) > .12 * w_: a_ = b_ = None
                out[int(y)] = (a_, a_ + 2 * w_, True, b_ is not None) if a_ is not None else (b_ - 2 * w_, b_, False, True) if b_ is not None else (a, b, False, False)
            y0, l0, r0 = int(f[-1]), c[-1] - w[-1], c[-1] + w[-1]
        elif not cand: return None
        else: _, y0, l0, r0, both = max(cand); sl = .9
        for step in (-2,) if known else (-2, 2):
            l, r, dl, dr = l0, r0, 0., 0.; s0 = sl; first = True; miss = jumps = 0; rf = ref.copy(); y = y0 + (2 if step > 0 else 0)
            dl, dr = -s0 * step, s0 * step
            if known: dl += (c[-1] - c[-2]); dr += (c[-1] - c[-2])
            while .15 * H < y < H - 2:
                w = (r - l) / 2; k = int(max(2, min(12, .09 * w))); reach = max(4, .16 * w) * (1.6 if first and not known else 1); cs, m = cum(int(y), rf); pl, pr = l + (0 if first and not known else dl), r + (0 if first and not known else dr)
                a = self.edge(cs, pl, reach, k, 1, y); b = self.edge(cs, pr, reach, k, -1, y)
                wider = blind = False
                if known:                                                       # road-coloured on beyond the edge we expected: it is wider than we thought
                    n = max(3, int(.12 * w)); full = lambda i: cs[int(np.clip(i + n, 0, W))] - cs[int(np.clip(i, 0, W))] > .75 * n
                    if a is None and pl > k + 2 and full(pl - n): a = self.beyond(cs, pl, k, -1, w); wider = a is not None; pl = pl if wider else 0.; blind |= not wider
                    if b is None and pr < W - k - 2 and full(pr): b = self.beyond(cs, pr, k, 1, w); wider |= b is not None; pr = pr if b is not None else float(W); blind |= b is None
                if a is not None and b is not None and not first and not wider and abs((b - a) / 2 - (pr - pl) / 2) > .05 * w + 1.5:      # they disagree: keep the one nearer to where it should be
                    if abs(a - pl) < abs(b - pr): b = None
                    else: a = None
                miss = 0 if a is not None or b is not None else miss + 1
                if miss > 6 and step < 0:                                       # over a crest the road goes on, narrower: find it again
                    on = np.flatnonzero(np.diff(np.r_[0, cv2.morphologyEx(m[None].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 2 * k + 1), np.uint8))[0], 0])); runs = [(b_ - a_, a_, b_) for a_, b_ in zip(on[::2], on[1::2]) if .06 * W < b_ - a_ < 1.7 * w and abs((a_ + b_) / 2 - (l + r) / 2) < w]
                    if runs and jumps < 2: _, a_, b_ = max(runs); l, r = float(a_), float(b_); dl, dr = sl, -sl; miss = 0; jumps += 1; out[int(y)] = (l, r, True, True); y += step; continue
                    if miss > 14: break
                elif miss > 14: break
                nl = a if a is not None else (b - (pr - pl) if b is not None else pl); nr = b if b is not None else (a + (pr - pl) if a is not None else pr)
                if not first: f = .3 if a is not None and b is not None else .1; dl += f * (nl - l - dl); dr += f * (nr - r - dr)
                l, r = nl, nr
                if r - l < .028 * W: break
                out[int(y)] = (l, r, a is not None and not blind, b is not None and not blind); i0, i1 = int(max(0, l + .1 * w)), int(min(W, r - .1 * w)); q = m[i0:i1]
                if q.sum() > .3 * w: rf += .25 * (L[int(y)][i0:i1][q].mean(0) - rf)
                y += step; first = False
        ys = np.array(sorted(out)); 
        if len(ys) < 8: return None
        q = np.array([out[y] for y in ys]); return ys, q[:, 0], q[:, 1], q[:, 2] > 0, q[:, 3] > 0

    def road(self, L, mx, foot):
        tr = self.trace(L, mx); H, W = L.shape[:2]
        if tr is None: return False
        ys, l, r, a, b = tr; both = a & b; w = np.maximum((r - l) / 2, 3)
        yy, ww = ys[both], w[both]; m = ww > .35 * ww.max() if self.wide is None and len(ww) else (ww < .4 * (self.wide or 0)) & (ww > .12 * (self.wide or 0))
        if m.sum() > 8 and (self.wide is None or self.n % 2 == 0):              # learn the camera from rows with both edges in view
            s, c = np.polyfit(yy[m], ww[m], 1); err = np.abs(s * yy[m] + c - ww[m]).mean(); s = max(0, s)
            if err < .03 * ww[m].max(): self.cams = (self.cams + [(s, s * H + c)])[-60:]
            if len(self.cams) >= 4:
                new = self.wide is None; self.slope, self.wide = (float(np.median([h[i] for h in self.cams])) for i in (0, 1)); self.flat = self.slope * .5 * H < .25 * self.wide
                if new: self.u = float((mx - np.interp(H, ys, (l + r) / 2)) / self.wide) if self.flat else 0.
        self.ys, self.cx, self.w = ys.astype(float), (l + r) / 2, w; self.ok = a | b; self.wc = float(self.width_at(foot)); self.z = 1 + (foot - self.ys) / self.wc if self.flat else self.wc / w
        self.row = (self.ys, self.cx); return True

    def width_at(self, y):
        """Half-width of the road at a row, also below the lowest row where it could be seen."""
        y = np.asarray(y, float); s = .9 if self.slope is None else self.slope; return np.where(y > self.ys[-1], self.w[-1] + s * (y - self.ys[-1]), np.interp(y, self.ys, self.w))

    def shape(self, mx, my):
        """Our place across the road, and how much it bends at several distances."""
        z = self.z; u = (mx - self.cx) / self.w; m = self.ok & (z < 45); 
        if m.sum() < 6: m = z < 1e9
        z, u = z[m], u[m]; Z = np.clip(z, 1, 58); A = np.stack([np.ones_like(z), (z - 1) * .1] + [-np.interp(Z, _Z, p) for p in _PHI], 1); wt = self.w[m] / 1.5
        n = A.shape[1]; R = np.diag([.01, .3 if self.flat else 30.] + [90. if self.flat else 900.] * (n - 2)); D = np.zeros((n - 3, n)); r = np.ones(len(z))
        for i in range(n - 3): D[i, i + 2], D[i, i + 3] = -60, 60
        for _ in range(3):                                                      # rows that do not fit the rest (something hid the edge) count for less
            Q = A * (wt * r)[:, None]; x = np.linalg.solve(Q.T @ Q + R + D.T @ D, Q.T @ (u * wt * r)); r = 1 / np.sqrt(1 + (np.abs(A @ x - u) * wt / 1.5) ** 2)
        self.line = float(x[0]) + A @ x - x[0] if self.flat else None; self.line_z = z; return float(x[0]), x[2:]

    # ---- what stands on it ----
    def obstacles(self, L, mx, my, mw, mh):
        H, W = L.shape[:2]; ys = np.arange(int(self.ys[0]), H); w = self.width_at(ys); lo = self.ys[-1]; n = min(12, len(self.ys) - 1); k = (self.cx[-1] - self.cx[-1 - n]) / max(1, self.ys[-1] - self.ys[-1 - n])
        Z = np.interp(ys, self.ys, self.z); cx = np.where(ys > lo, self.cx[-1] + k * (ys - lo), np.interp(ys, self.ys, self.cx)); X = np.arange(W)[None]; U = (X - cx[:, None]) / w[:, None]
        R = L[ys[0]:]; A = np.abs(U); ins = A < .95; D = apart(R, self.ref); like = (D < 32) & ins; n_ = like.sum(1); base = np.where((n_ > 8)[:, None], (R * like[..., None]).sum(1) / np.maximum(1, n_)[:, None], self.ref)
        a, b, c = cv2.split(np.abs(R - base[:, None].astype(np.float32))); code = self.colours(R); near = Z < 14
        if self.n % 3 == 0 or self.usual is None: self.learn_side(code, (A > 1.02) & (A < 1.15) & near[:, None], (A > 1.2) & (A < 1.7) & near[:, None])
        N = (cv2.max(cv2.max(a, b), c) > 26) & (A < 1.35) & ~self.usual[code]
        N[int(max(0, my - mh / 2 - ys[0] - 3)):, int(max(0, mx - mw * .56)):int(mx + mw * .56)] = False
        # thin things are paint on the road: a pixel takes the side of most of its neighbours left and right
        cs = np.concatenate([np.zeros((len(ys), 1)), np.cumsum(N, 1)], 1); half = np.maximum(1, w * .08).astype(int)[:, None]; a, b = np.clip(X - half, 0, W), np.clip(X + half + 1, 0, W); rows = np.arange(len(ys))[:, None]
        N = (cs[rows, b] - cs[rows, a]) > .5 * (2 * half + 1); self.N = N
        # a white or black band across the whole road is paint too
        share = N.sum(1) / np.maximum(1, ins.sum(1)); N[share > .72] = False
        N = cv2.morphologyEx(cv2.morphologyEx(N.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 1), np.uint8)); bottom = np.where(N.any(0), len(ys) - 1 - N[::-1].argmax(0), -1); out = []; x = 0
        at = np.abs(U[np.maximum(bottom, 0), np.arange(W)])
        self.votes = self.beside(R, U, Z, lo - ys[0])
        while x < W:
            if bottom[x] < 0: x += 1; continue
            a = x; lowest = bottom[x]; tol = lambda i: 1.5 + .05 * w[i]
            while x + 1 < W and bottom[x + 1] >= 0 and abs(bottom[x + 1] - bottom[x]) < tol(bottom[x]): x += 1; lowest = max(lowest, bottom[x])
            x += 1; i = int(lowest); ww = w[i]; hw = (x - a) / 2 / ww
            h = max(3, int(.16 * ww)); tall = N[max(0, i - h):i + 1, a:x].mean()
            if hw < .05 or (at[a:x] < .97).mean() < .3 or tall < .35: continue       # too thin, beside the road, or flat on the ground
            out.append(((a + x) / 2 / ww - cx[i] / ww, hw, float(Z[i])))
        return out

    def colours(self, R): q = R.astype(np.int32) >> np.array([4, 3, 3]); return (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]
    def learn_side(self, code, *zones):
        """The usual colours of the kerb and of the ground beyond it. What is neither those nor road stands on the road."""
        for i, z in enumerate(zones):
            q = code[z]
            if len(q) < 60: continue
            h = np.bincount(q, minlength=16384).astype(np.float32) / len(q); self.side_hist[i] = h if self.side_n[i] == 0 else self.side_hist[i] + max(.05, 1 / (1 + self.side_n[i])) * (h - self.side_hist[i]); self.side_n[i] += 1
        u = ((self.side_hist[0] > .05) | (self.side_hist[1] > .05)).reshape(16, 32, 32); v = u.copy()
        for ax in range(3): v = v | np.roll(v, 1, ax) | np.roll(v, -1, ax)
        self.usual = v.ravel()

    def beside(self, R, U, Z, last):
        """Our own speed, from what stands beside the road: every pair of feet, one now and one in the last picture, votes for a speed."""
        n = min(len(R), int(last) + 1); R, U = R[:n, ::4].copy(), U[:n, ::4]; o = (np.abs(U) > 1.3) & (np.abs(U) < 4.5); pts = []
        for sd in (U < 0, U > 0):
            m = o & sd; q = R[m]
            if len(q) < 200: continue
            q = q[:: max(1, len(q) // 1500)]; c = (q // 12).astype(int) @ np.array([1024, 32, 1]); v, k = np.unique(c, return_counts=True); ref = q[c == v[k.argmax()]].mean(0)
            N = m & (apart(R, ref) > 24); N[1:] &= N[:-1]; cols = np.flatnonzero(N.any(0)); i = n - 1 - N[::-1].argmax(0)[cols]; ok = i < n - 3; ok &= m[np.minimum(i + 2, n - 1), cols]; pts.append(np.stack([U[i, cols], Z[i]], 1)[ok])
        now = np.concatenate(pts) if pts else np.zeros((0, 2)); old, self.feet = getattr(self, "feet", None), now; dt = self.eye.dt; votes = np.zeros(len(VS))
        if old is not None and len(old) and len(now) and dt < .5:
            du = np.abs(old[:, None, 0] - now[None, :, 0]); v = (old[:, None, 1] - now[None, :, 1]) / dt; m = (du < .1) & (v > -1.5) & (v < 32) & (old[:, None, 1] < 16); z = np.broadcast_to(old[:, None, 1], v.shape)[m]; v = v[m]
            if len(v): s = .5 + z ** 2 / self.wc * 1.2 / dt; votes = (np.exp(-.5 * ((VS[:, None] - v) / s) ** 2) / (1 + z)).sum(1); votes *= VS > 2.5; votes /= votes.max() + 1e-9
        return votes

    def speed(self, votes, L, seen):
        """How fast the ground comes: a belief over speeds, fed by the pattern on and beside the road sliding towards us, by the feet of
        things beside it, and by the cars ahead, which keep their own speed. Stripes repeat, so continuity settles which multiple it is."""
        W = L.shape[1]; ys = np.interp(-_G, -self.z, self.ys); w = np.interp(ys, self.ys, self.w); c = np.interp(ys, self.ys, self.cx); X = c[:, None] + w[:, None] * _U; bad = (X < 1) | (X > W - 2) | (_G > self.z.max())[:, None]; mx, my, mw, mh = self.spot
        S = cv2.remap(L, X.astype(np.float32), np.repeat(ys[:, None], len(_U), 1).astype(np.float32), cv2.INTER_LINEAR); bad |= (np.abs(X - mx) < .55 * mw) & (ys[:, None] > my - .55 * mh); S = S.sum(2) * np.where(bad, 0, 1); old, self.strip = getattr(self, "strip", None), (S, bad); dt = self.eye.dt
        soft = cv2.GaussianBlur(self.belief[None], (0, 0), 2.2)[0]; up = np.interp(VS - .2 * self.Vtop * dt, VS, soft)      # with the gas down we gain speed until the top: standing still at half speed is odd
        soft = np.where(VS > .88 * self.Vtop, np.maximum(soft, up), .4 * soft + .6 * up) if self.gassed else soft
        soft = soft + .0003
        B = soft * .99 + (.15 if any(o.z < 3 and abs(o.u - self.u) < .5 for o in self.things) else .03 if abs(self.u) > .9 else .001) * (np.cumsum(self.belief[::-1])[::-1] / len(VS) + .1 / len(VS)); like = .6 * votes      # speeding up is slow, a crash is sudden
        if old is not None and dt < .5:
            cor = np.zeros(len(VS)); n = len(_G)
            for i, v in enumerate(VS):
                k = int(round(v * dt / _DG))
                if n - k < 20: break
                a, b = old[0][k:], S[:n - k]; ok = ~(old[1][k:] | bad[:n - k]); q = ok.sum(0); g = q > 15
                if not g.any(): continue
                q = np.maximum(q, 1); da, db = (a - (a * ok).sum(0) / q) * ok, (b - (b * ok).sum(0) / q) * ok; sa, sb = (da ** 2).sum(0), (db ** 2).sum(0); g &= (sa > 30 * q) & (sb > 30 * q)
                cor[i] = np.clip((da * db).sum(0)[g] / np.sqrt(sa[g] * sb[g]), -.3, 1).sum() / 3 if g.any() else 0
            like = like + 3 * np.minimum(cor, 1.5); self.cor = cor
        if self.eye.change > .02: like = like - 4 * (VS < 1.4)                         # the picture moves, so we do
        elif self.eye.change < .006: like = like - 4 * (VS > 1.4)
        for o in self.things:                                                           # cars we have watched for a while keep their speed, so they show ours
            near = [z for u, hw, z in seen if abs(u - o.u) < .15 + .3 * o.hw and abs(z - o.z) < 3 + .3 * o.z]
            if o.age >= 3 and near and o.z < 14: s2 = o.P[0, 0] + dt * dt * o.P[1, 1] + noise(o.z) ** 2; like = like + np.maximum(-7., max((-.5 * (z - o.z - (o.c - VS) * dt) ** 2 / s2 for z in near), key=lambda q: q.max()))
        B = B * np.exp(like - like.max()); self.belief = (B / B.sum()).astype(np.float32); i = int(self.belief.argmax()); q = slice(max(0, i - 3), i + 4); V = max(1., float((VS[q] * self.belief[q]).sum() / self.belief[q].sum()))
        if V > .6 * self.V or getattr(self, "fell", False): self.V = V; self.fell = False
        else: self.fell = True                                                       # believe a sudden stop when it is seen twice
        self.Vtop = max(self.V, .999 * self.Vtop)

    def follow(self, seen, t, dt):
        """Match what stands on the road now to what stood there before. Each thing keeps its own steady speed while ours changes."""
        old = self.things; new = []; V = self.V
        for o in old: o.move(dt, V)
        for u, hw, z in sorted(seen, key=lambda q: q[2]):
            best = None
            for o in old:
                c = (abs(u - o.u) / .2) ** 2 + (z - o.z) ** 2 / (o.P[0, 0] + noise(z) ** 2)
                if abs(u - o.u) < .3 + .3 * o.hw and c < 9 and (best is None or c < best[0]): best = (c, o)
            if best: o = best[1]; old = [q for q in old if q is not o]; o.see(u, hw, z, t, dt); o.c = float(np.clip(o.c, -V - 3, 1.5 * V + 3)); new.append(o)
            else: new.append(Thing(u, hw, z, .45 * V, .3 * self.Vtop + 1, t))
        for o in old:                                              # out of sight for a moment, or hidden behind our own car
            if o.age >= 2 and o.z > -.5 and (t - o.t < .3 or o.z < 3 and t - o.t < .9): new.append(o)
        self.things = new[:24]

    # ---- how the car answers ----
    def learn(self, u, dt):
        """du/dt = steer * (th0 + th1 * V / 10) - bend * V^2 * th2, corrected a little after every picture."""
        if self.was is not None and dt < .5:
            V = getattr(self, "V_was", self.V); y = (u - self.was) / dt - (self.drift(1.1, V) if self.flat else 0); x = np.array([self.did[0], self.did[0] * V / 10, 0. if self.flat else -self.bend(1.5) * V ** 2])
            if abs(y) < 4 and abs(u) < 1.2:
                self.ear = .973 * self.ear + np.array([self.did[0] * (y - x[2] * self.th[2]), self.did[0] ** 2])      # does the car still do what we say?
                P = self.P + np.diag([.0004, .0004, .000002]); err = y - x @ self.th; K = P @ x / ((.12 + x @ P @ x) * max(1, abs(err) / .6)); self.th = np.clip(self.th + K * err, [0, 0, .05], [4., 3., .8]); self.P = P - np.outer(K, x @ P)
        self.was = u; self.V_was = self.V; self.gain = float(max(.25, self.th[0] + self.th[1] * self.V / 10)); self.tau = float(self.th[2])
    def deaf(self):
        """The car goes its own way whatever we steer: the race is over and what we see is a show."""
        if self.ear[1] < 6: self.mute = 0; return False
        r = self.ear[0] / self.ear[1]; self.ear_best = max(self.ear_best, r); self.mute = self.mute + 1 if self.ear_best > .3 and r < .15 * self.ear_best else 0; return self.mute > 10
    def drift(self, z, v):
        """How fast we move across the road without steering. Behind the car, bends throw us outwards; from above, the road itself goes sideways."""
        if not self.flat: return -self.tau * self.bend(z) * v ** 2
        i = np.argsort(self.line_z); f = lambda q: np.interp(q, self.line_z[i], self.line[i]); return float(f(z + .25) - f(z - .25)) / .5 * v
    def bend(self, z): return np.interp(z, KNOTS, self.kappa)

    # ---- where to go ----
    def plan(self, u, my_hw, slow):
        """Cheapest way through the next two seconds. slow: 0 gas, 1 roll, 2 brake (for the first half second)."""
        dt, T = .1, 24; top = max(self.V, self.Vtop); g = np.linspace(-1.6, 1.6, 65); gain = self.gain; dec = (0, .2, 1.)[slow]
        rise = .2 * top; s = np.array([max(.05 * self.V, self.V - dec * top * min(i * dt, .5) + rise * (i * dt if slow == 0 else max(0, i * dt - .5))) for i in range(T + 1)]); s = np.minimum(s, top); s /= self.V; dist = np.concatenate([[0], np.cumsum(s[:-1])]) * dt * self.V
        val = np.zeros((T + 1, len(g))); act = np.zeros((T, len(g)), int); side = np.abs(g); base = 30 * np.clip(side - (.95 - .9 * my_hw), 0, 1) + (side > .97) * 6 + .15 * side ** 2; moves = (0, -1, 1); d = np.zeros(T)
        for i in range(T): d[i] = self.drift(1 + dist[i], self.V * s[i])
        cost = np.repeat(base[None], T + 1, 0)
        for o in self.things:
            v_o = o.c
            for i in range(T + 1):
                z = o.z - (dist[i] - v_o * i * dt); near = np.clip(1.6 - abs(z - .9) / .9 if not self.flat else 1 - (abs(z - 1) - self.body) / .5, 0, 1) * np.clip((s[i] * self.V - v_o) / (.4 * top), 0, 1)
                if near > 0:
                    gap = np.abs(g - o.u - np.clip(o.du, -.4, .4) * min(i * dt, 1.)) - (o.hw + my_hw); cost[i] += near * (34 * (gap < 0) + 10 * np.clip(1 - gap / .2, 0, 1)) * (1 if o.age else .5)
        val[T] = cost[T] * 2
        for i in range(T - 1, -1, -1):
            q = np.stack([np.interp(g + dt * (gain * a * s[i] + d[i]), g, val[i + 1]) + .05 * abs(a) + (.3 * abs(a - self.did[1]) if i == 0 else 0) for a in moves]); act[i] = q.argmin(0); val[i] = q.min(0) + cost[i]
        x, path = u, []
        for i in range(T):
            j = int(np.clip(round((x - g[0]) / (g[1] - g[0])), 0, len(g) - 1)); a = moves[act[i, j]]; path.append(a); x = float(np.clip(x + dt * (gain * a * s[i] + d[i]), -1.6, 1.6))
        end = s[-1] * self.V / top; return float(np.interp(u, g, val[0])) + 40 * ((T * dt * top - dist[-1]) / top + 2.5 * (1 - end) ** 2), path

    def decide(self, u, my_hw, brake=True):
        """Steering for the next steps, and gas (0), roll (1) or brake (2)."""
        push = self.did[1]; u1 = u + .2 * (self.gain * push + self.drift(1.5, self.V))      # where we will be when this reply counts
        for o in self.things: o.z += .2 * (o.c - self.V)
        plans = [(c + extra, w, i) for i, extra in ((0, 0), (1, .5), (2, 1)) if i == 0 or (brake if i == 2 else True) for c, w in [self.plan(u1, my_hw, i)]]
        for o in self.things: o.z -= .2 * (o.c - self.V)
        cost, path, how = min(plans, key=lambda q: q[0])
        if self.me is None and self.n < 40 and (self.flat or self.wide is None): path = [0] * 24                # hold still until we have seen which car is ours
        elif abs(u) > .97: path, how = [-1 if u > 0 else 1] * 24, 0                    # off the road nothing matters but getting back
        self.path = path; self.gassed = how == 0; self.did = [push, (path[0] + path[1]) / 2]
        return path, how

    def escape(self):
        """Gas down and yet nothing moves: something holds us. Steer the other way for a while, and from the second try on back off first."""
        gas, brake, left, right = self.keys; self.dull = self.dull + 1 if self.eye.change < .012 and self.n > 25 else 0
        if self.dull >= 10 and not self.out: self.outs += 1; self.out = 20 + 5 * min(self.outs, 4); self.way = -(self.way or 1)
        elif self.eye.change > .05 and not self.out and self.n % 50 == 0: self.outs = 0
        if not self.out: return None
        self.out -= 1; back = self.outs > 1 and self.out > 5 * min(self.outs, 4) + 12; self.dull = 0; self.why = "stuck: " + ("backing off" if back else "steering the other way")
        self.did = [self.did[1], 0 if back else self.way]; return self.prog().hold([brake if back else gas, None if back else right if self.way > 0 else left], 400)

    def step(self):
        e, p = self.eye, self.prog(); gas, brake, left, right = self.keys; self.n += 1; self.panel(); self.why = "looking for the road"
        if self.box is None and self.n > 12: self.box = (0, 0, int(e.W), int(e.H))      # too little moves to tell: take it all
        if self.box is None: return p.hold(gas, 400)
        x0, y0, x1, y1 = self.box; k = WIDE / (x1 - x0); I = cv2.resize(e.full[y0:y1, x0:x1], (WIDE, max(40, int((y1 - y0) * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR); H, W = I.shape[:2]
        L = self.L = cv2.cvtColor(I, cv2.COLOR_BGR2LAB).astype(np.float32); self.I = I
        if self.ref is None: self.learn_colour(I, L)
        self.myself(I); mx, my, mw, mh = self.me or (.5 * W, .87 * H, .24 * W, .2 * H); foot = my + mh / 2; self.hide = (my - .55 * mh, int(max(0, mx - .54 * mw)), int(mx + .54 * mw))
        stuck = self.escape()
        if not self.road(L, mx, foot):
            self.lost = getattr(self, "lost_n", 0); self.lost_n = self.lost + 1
            if self.lost_n % 15 == 0: self.ref = self.sure if self.sure is not None and self.lost_n % 60 else None; self.row = None      # what lies before us now may be grass
            if self.lost_n % 45 == 0: self.wide = None; self.cams = []
            m = apart(L[int(.5 * H):], self.ref if self.ref is not None else (0, 0, 0)) < 14; at = float(np.flatnonzero(m.any(0)).mean()) if m.mean() < .01 and m.any() else float((m.sum(0) * np.arange(W)).sum() / max(1, m.sum()))
            d = (at - mx) / W if m.mean() > .004 else -self.side * 1.                    # towards what looks like road, or back from the side we left it
            if stuck: return stuck
            self.did = [self.did[1], np.sign(d) if abs(d) > .08 else 0]; self.was = None; self.way = self.did[1] or self.way; return p.hold([gas, (right if d > 0 else left) if abs(d) > .08 else None], 400)
        self.lost_n = 0; self.lost = False; u, kap = self.shape(mx, foot); self.kappa = .4 * np.interp(KNOTS + self.V * e.dt, KNOTS, self.kappa) + .6 * kap; self.learn(u, e.dt); self.u = u; self.side = np.sign(u) if abs(u) > .5 else self.side; my_hw = .5 * mw / self.wc
        self.fine = self.fine + 1 if abs(u) < .9 else 0; self.off = self.off + 1 if abs(u) > 1.5 else 0
        if self.fine > 25: self.sure = self.ref                                          # this colour is the road for certain: we have driven on it for five seconds
        elif self.off > 12 and self.sure is not None and self.ref is not self.sure: self.ref = self.sure; self.row = None; self.off = 0
        self.my_hw = my_hw; self.body = mh / self.wc + .1
        self.spot = (mx, my, mw, mh); seen = self.obstacles(L, mx, my, mw, mh); self.speed(self.votes, L, seen); self.follow(seen, e.t, e.dt)
        path, how = self.decide(u, my_hw, brake)
        self.way = next((v for v in path[:5] if v), self.way)
        if stuck and not (abs(u) < .9 and self.fit[0] > 2 and e.change > .05): self.was = None; return stuck
        self.out = 0; self.why = f"at {u:+.2f}, bend {self.bend(3.) * 100:+.1f}, {len(self.things)} ahead" + ("", ", easing off", ", braking")[how]; pedal = (gas, None, brake)[how]
        for i in range(5): a = path[i]; p.hold([pedal if i < 2 else gas, right if a > 0 else left if a < 0 else None], 100)
        return p
    def marks(self):
        if not self.box or not hasattr(self, "ys"): return []
        k = (self.box[2] - self.box[0]) / WIDE; f = lambda x, y, c: (self.box[0] + x * k, self.box[1] + y * k, c); out = []
        for i in range(0, len(self.ys), 6): out += [f(self.cx[i] - self.w[i], self.ys[i], (0, 0, 255)), f(self.cx[i] + self.w[i], self.ys[i], (255, 0, 255))]
        for o in self.things:
            ww = 1; y = float(np.interp(-o.z, -self.z, self.ys)); ww = float(np.interp(y, self.ys, self.w)); out.append(f(np.interp(y, self.ys, self.cx) + o.u * ww, y, (0, 255, 255)))
        return out
