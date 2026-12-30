"""Offline copy of a pseudo-3D racer for quick tests. python sim.py seed seconds [variant] [filmdir]"""
import sys, math, random, json, re, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, numpy as np
cv2.setNumThreads(1)
G = ROOT / "games/files/jakesgordon+javascript-racer"      # its pictures, fetched with games/fetch.py
SH = cv2.imread(str(G / "images/sprites.png"), cv2.IMREAD_UNCHANGED); BG = cv2.imread(str(G / "images/background.png"), cv2.IMREAD_UNCHANGED)
if SH.dtype == np.uint16: SH = (SH >> 8).astype(np.uint8)
if BG.dtype == np.uint16: BG = (BG >> 8).astype(np.uint8)
SP = {m[1]: tuple(int(v) for v in m.groups()[1:]) for m in re.finditer(r"(\w+):\s*\{ x:\s*(\d+), y:\s*(\d+), w:\s*(\d+), h:\s*(\d+) \}", (G / "common.js").read_text().split("var SPRITES")[1])}
PLANTS = "TREE1 TREE2 DEAD_TREE1 DEAD_TREE2 PALM_TREE BUSH1 BUSH2 CACTUS STUMP BOULDER1 BOULDER2 BOULDER3".split(); CARS = "CAR01 CAR02 CAR03 CAR04 SEMI TRUCK".split(); BB = [f"BILLBOARD0{i}" for i in range(1, 10)]
SCALE = .3 / 80
CACHE = {}
import functools
@functools.lru_cache(None)
def hx(s): return tuple(int(s[i:i + 2], 16) for i in (5, 3, 1))
V = {"base": dict(road=(hx("#6B6B6B"), hx("#696969")), grass=(hx("#10AA10"), hx("#009A00")), rumble=(hx("#555555"), hx("#BBBBBB")), lane=hx("#CCCCCC"), page=(1000, 640), at=(330, 10), size=(640, 480), cam=1000, rw=2000, lanes=3, fov=100, hills=1),
     }
V["fast"] = dict(V["base"], page=(400, 300), at=(0, 0), size=(400, 300))
V["full"] = dict(V["base"], page=(1000, 640), at=(0, 0), size=(1000, 640))
V["sand"] = dict(V["base"], road=((90, 80, 70), (84, 74, 66)), grass=((120, 190, 220), (110, 175, 205)), rumble=((40, 40, 200), (240, 240, 240)), page=(1600, 1000), at=(0, 0), size=(1600, 1000), cam=1400, rw=1800, lanes=2)
V["night"] = dict(V["base"], road=((40, 36, 34), (40, 36, 34)), grass=((60, 30, 20), (60, 30, 20)), rumble=((200, 80, 220), (200, 80, 220)), lane=(220, 220, 60), page=(800, 600), at=(0, 0), size=(800, 600), cam=1200, rw=1600, hills=0)
class Game:
    def __init__(s, seed, var="base"):
        s.v = v = V[var]; r = s.r = random.Random(seed); s.W, s.H = 1024, 768; s.seg = []; s.y = 0; E, M, L = 25, 50, 100
        R = s.road
        def low(n=25, h=20): R(n, 0, h / 2); R(n, 0, -h); R(n, 2, h); R(n, 0, 0); R(n, -2, h / 2); R(n, 0, 0)
        def sc(): R(50, -2, 0); R(50, 4, 40); R(50, 2, -20); R(50, -2, 40); R(50, -4, -40)
        def bumps():
            for h in (5, -2, -5, 8, 5, -7, 5, -2): R(10, 0, h)
        R(25, 0, 0); low(); sc(); R(50, 4, 20); bumps(); low(); R(200, 4, 40); R(50, 0, 0); R(50, 0, 60); sc(); R(100, -4, 0); R(100, 0, 60); R(100, 4, -20); bumps(); R(100, 0, -40); R(50, 0, 0); sc(); R(200, -2, -s.y / 200)
        N = s.N = len(s.seg); s.c = np.array([q[0] for q in s.seg]); s.y1 = np.array([q[1] for q in s.seg]); s.y2 = np.array([q[2] for q in s.seg])
        s.sp = [[] for _ in range(N)]; add = lambda n, k, o: s.sp[n].append((k, o)) if n < N else None
        for i, b in enumerate((7, 6, 8, 9, 1, 2, 3, 4, 5)): add(20 + 20 * i, f"BILLBOARD0{b}", -1)
        add(240, "BILLBOARD07", -1.2); add(240, "BILLBOARD06", 1.2)
        n = 10
        while n < 200: add(n, "PALM_TREE", .5 + r.random() * .5); add(n, "PALM_TREE", 1 + r.random() * 2); n += 4 + n // 100
        for n in range(250, 1000, 5): add(n, "COLUMN", 1.1); add(n + r.randint(0, 5), "TREE1", -1 - r.random() * 2); add(n + r.randint(0, 5), "TREE2", -1 - r.random() * 2)
        for n in range(200, N, 3): add(n, r.choice(PLANTS), r.choice((1, -1)) * (2 + r.random() * 5))
        for n in range(1000, N - 50, 100):
            side = r.choice((1, -1)); add(n + r.randint(0, 50), r.choice(BB), -side)
            for i in range(20): add(n + r.randint(0, 50), r.choice(PLANTS), side * (1.5 + r.random()))
        s.cars = []
        for n in range(200):
            o = r.random() * r.choice((-.8, .8)); k = r.choice(CARS); s.cars.append(dict(o=o, z=r.randrange(N) * 200., k=k, v=3000 + r.random() * 12000 / (4 if k == "SEMI" else 2), w=SP[k][2] * SCALE))
        s.L = N * 200.; s.pos = 0.; s.v_ = 0.; s.x = 0.; s.dist = 0.; s.cd = 1 / math.tan(math.radians(v["fov"] / 2)); s.pz = v["cam"] * s.cd; s.keys = set(); s.log = []; s.t = 0; s.off = 0
    def road(s, n, c, h):
        y0 = s.y; y1 = y0 + int(h) * 200 * s.v["hills"]; T = 3 * n
        eio = lambda a, b, p: a + (b - a) * ((-math.cos(p * math.pi) / 2) + .5)
        for i in range(T):
            cc = c * (i / n) ** 2 if i < n else c if i < 2 * n else eio(c, 0, (i - 2 * n) / n)
            y = eio(y0, y1, i / T); s.seg.append((cc, s.y, y)); s.y = y
    def tick(s):
        dt = 1 / 60; k = s.keys; M = 12000; N = s.N; ps = int((s.pos + s.pz) / 200) % N; pw = .3; sp = s.v_ / M; dx = dt * 2 * sp; s.t += dt
        if s.t < .02 or int(s.t * 60) % 12 == 0: s.near = [c for c in s.cars if (int(c["z"] / 200) - ps + 40) % N < 200]
        ov = lambda a, wa, b, wb, p=1: not (a + wa * p / 2 < b - wb * p / 2 or a - wa * p / 2 > b + wb * p / 2)
        s.n = getattr(s, "n", 0) + 1
        for c in s.cars:
            z = int(c["z"] / 200) % N; d = 0; rel = (z - ps) % N
            if rel < 120 or rel > N - 25:
                if c["o"] < -.9: d = .1
                elif c["o"] > .9: d = -.1
                q = (ps - z) % N
                if 0 < q < 20 and c["v"] > s.v_ and ov(s.x, pw, c["o"], c["w"], 1.2): d = (-1 if s.x > .5 else 1 if s.x < -.5 else 1 if c["o"] > s.x else -1) / q * (c["v"] - s.v_) / M
                else:
                    best = 20
                    for o in s.near:
                        q = (int(o["z"] / 200) - z) % N
                        if 0 < q < best and c["v"] > o["v"] and ov(c["o"], c["w"], o["o"], o["w"], 1.2): best = q; d = (-1 if o["o"] > .5 else 1 if o["o"] < -.5 else 1 if c["o"] > o["o"] else -1) / q * (c["v"] - o["v"]) / M
            c["o"] += d; c["z"] = (c["z"] + dt * c["v"]) % s.L
        s.pos = (s.pos + dt * s.v_) % s.L; s.dist += dt * s.v_
        if "ArrowLeft" in k: s.x -= dx
        elif "ArrowRight" in k: s.x += dx
        s.x -= dx * sp * s.c[ps] * .3; s.v_ += dt * (2400 if "ArrowUp" in k else -12000 if "ArrowDown" in k else -2400)
        if abs(s.x) > 1:
            s.off += dt
            if s.v_ > 3000: s.v_ -= 6000 * dt
            for q, o in s.sp[ps]:
                w = SP[q][2] * SCALE
                if ov(s.x, pw, o + w / 2 * (1 if o > 0 else -1), w): s.log.append((round(s.t, 1), "tree", round(s.v_ / M, 2))); s.v_ = 2400; s.pos = (ps * 200 - s.pz) % s.L; break
        for c in s.near:
            if int(c["z"] / 200) % N == ps and s.v_ > c["v"] and ov(s.x, pw, c["o"], c["w"], .8):
                s.log.append((round(s.t, 1), "car", round(s.v_ / M, 2), c["k"], round(c["o"], 2))); s.v_ = c["v"] ** 2 / s.v_; s.pos = (c["z"] - s.pz) % s.L; break
        s.x = max(-3, min(3, s.x)); s.v_ = max(0, min(M, s.v_))
    def sprite(s, im, k, sc, X, Y, ox, clip, kx=1, ky=1):
        x, y, w, h = SP[k]; dw, dh = w * sc * s.W / 2 * SCALE * s.v["rw"], h * sc * s.W / 2 * SCALE * s.v["rw"]; X = X + dw * ox; Y = Y - dh; dw, dh = dw * kx, dh * ky; X *= kx; Y *= ky; clip *= ky
        H, W = im.shape[:2]; x0, y0, x1, y1 = round(X), round(Y), round(X + dw), round(min(Y + dh, clip)); iw, ih = x1 - x0, round(Y + dh) - y0
        if iw < 1 or ih < 1 or x1 <= 0 or x0 >= W or y1 <= max(y0, 0) or iw > 3000: return
        a, b, c, d = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if c <= a or d <= b: return
        q = max(6, round(1.06 ** round(math.log(iw) / math.log(1.06)))); q = min(q, 420); src = CACHE.get((k, q))
        if src is None:
            p = cv2.resize(SH[y:y + h, x:x + w], (q, max(1, round(q * h / w * ky / kx))), interpolation=cv2.INTER_AREA if q < w else cv2.INTER_LINEAR); src = CACHE[(k, q)] = (p[..., :3].copy(), p[..., 3] > 110)
        p, m = src; yy = ((np.arange(b, d) - y0) * p.shape[0] // ih).clip(0, p.shape[0] - 1); xx = ((np.arange(a, c) - x0) * q // iw).clip(0, q - 1)
        np.copyto(im[b:d, a:c], p[yy][:, xx], where=m[yy][:, xx][..., None])
    def render(s):
        v = s.v; w, h = v["size"]; im = np.empty((h, w, 3), np.uint8); im[:] = hx("#72D7EE"); W, H = s.W, s.H; kx, ky = w / W, h / H; N = s.N; b0 = int(s.pos / 200) % N; bp = s.pos % 200 / 200; ps = int((s.pos + s.pz) / 200) % N; pp = (s.pos + s.pz) % 200 / 200
        py = s.y1[ps] + (s.y2[ps] - s.y1[ps]) * pp
        im[int(h * .3):int(h * .55)] = (60, 130, 40); im[int(h * .45):int(h * .55)] = hx("#005108")
        n = np.arange(300); idx = (b0 + n) % N; c = s.c[idx]; dx0 = -c[0] * bp; dxs = dx0 + np.concatenate([[0], np.cumsum(c)[:-1]]); xs = np.concatenate([[0], np.cumsum(dxs)]); z = n * 200. - bp * 200
        def pr(zz, y, xx): sc = np.where(zz > 1, s.cd / np.maximum(zz, 1), 0); return sc, np.round(W / 2 + sc * (xx - s.x * v["rw"]) * W / 2), np.round(H / 2 - sc * (y - py - v["cam"]) * H / 2), np.round(sc * v["rw"] * W / 2)
        s1, X1, Y1, W1 = pr(z, s.y1[idx], xs[:-1]); s2, X2, Y2, W2 = pr(z + 200, s.y2[idx], xs[1:]); maxy = H; clip = []; s.geo = []
        for i in range(160):
            clip.append(maxy)
            if z[i] <= s.cd or Y2[i] >= Y1[i] or Y2[i] >= maxy: continue
            x1, y1, w1, x2, y2, w2 = X1[i], Y1[i], W1[i], X2[i], Y2[i], W2[i]; j = int(idx[i]); d = j // 3 % 2; f = math.exp(-(i / 300) ** 2 * 5); cl = lambda q: tuple(int(q[m] * f + hx("#005108")[m] * (1 - f)) for m in range(3))
            poly = lambda a, b, c_, d_, col: cv2.fillConvexPoly(im, np.int32([[a * kx * 16, y1 * ky * 16], [b * kx * 16, y1 * ky * 16], [c_ * kx * 16, y2 * ky * 16], [d_ * kx * 16, y2 * ky * 16]]), col, cv2.LINE_8, 4)
            q = 1e5
            cv2.rectangle(im, (0, int(y2 * ky)), (w, int(y1 * ky)), cl(v["grass"][d]), -1)
            r1, r2 = w1 / 6, w2 / 6; special = {4: (255, 255, 255), 5: (255, 255, 255)}.get(j - 2) or ((0, 0, 0) if j >= N - 3 else None); lim = lambda t: max(-4000 / kx, min(5600 / kx, t))
            poly(lim(x1 - w1 - r1), lim(x1 + w1 + r1), lim(x2 + w2 + r2), lim(x2 - w2 - r2), cl(special or v["rumble"][d])); poly(lim(x1 - w1), lim(x1 + w1), lim(x2 + w2), lim(x2 - w2), cl(special or v["road"][d]))
            if d == 0 and not special:
                for l in range(1, v["lanes"]):
                    a, b = x1 - w1 + l * w1 * 2 / v["lanes"], x2 - w2 + l * w2 * 2 / v["lanes"]; poly(lim(a - w1 / 48), lim(a + w1 / 48), lim(b + w2 / 48), lim(b - w2 / 48), cl(v["lane"]))
            s.geo.append((i, x1 * kx, y1 * ky, w1 * kx)); maxy = y1
        by = {}
        for c_ in s.cars: by.setdefault(int(c_["z"] / 200) % N, []).append(c_)
        for i in range(120, 0, -1):
            j = int(idx[i])
            if s1[i] <= 0: continue
            for c_ in by.get(j, ()):
                p = c_["z"] % 200 / 200; sc = s1[i] + (s2[i] - s1[i]) * p; s.sprite(im, c_["k"], sc, X1[i] + (X2[i] - X1[i]) * p + sc * c_["o"] * v["rw"] * W / 2, Y1[i] + (Y2[i] - Y1[i]) * p, -.5, clip[i], kx, ky)
            for k, o in s.sp[j]: s.sprite(im, k, s1[i], X1[i] + s1[i] * o * v["rw"] * W / 2, Y1[i], -1 if o < 0 else 0, clip[i], kx, ky)
            if j == ps:
                up = s.y2[ps] > s.y1[ps]; st = "LEFT" if "ArrowLeft" in s.keys else "RIGHT" if "ArrowRight" in s.keys else "STRAIGHT"; b = 1.5 * s.r.random() * s.v_ / 12000 * 1.6 * s.r.choice((-1, 1))
                s.sprite(im, ("PLAYER_UPHILL_" if up else "PLAYER_") + st, s.cd / s.pz, W / 2, H / 2 + s.cd / s.pz * v["cam"] * H / 2 + b, -.5, 1e9, kx, ky)
        cv2.rectangle(im, (0, 0), (w, 30), (110, 120, 200), -1); cv2.putText(im, f"{int(s.v_ / 100)} mph  Time {s.t:.1f}", (20, 20), 0, .5, (0, 0, 0), 1)
        pg = np.full((v["page"][1], v["page"][0], 3), 255, np.uint8); X, Y = v["at"]; pg[Y:Y + h, X:X + w] = im; cv2.rectangle(pg, (X - 1, Y - 1), (X + w, Y + h), (0, 0, 0), 1)
        if X: cv2.putText(pg, "Resolution: High", (40, 60), 0, .5, (0, 0, 0), 1); cv2.rectangle(pg, (20, 250), (260, 290), (0, 0, 0), 1); cv2.putText(pg, "Use the arrow keys to drive", (26, 275), 0, .45, (0, 0, 0), 1)
        return pg
def play(seed, secs, var="base", hook=None, desc="Drive as far as you can. Leaving the road or hitting a car or tree slows you down. Score is distance driven.", ctl="Up arrow accelerates, down brakes, left and right steer.", game=None):
    from agent import Agent
    from protocol import Observation, TOOLS, compile_action
    g = game or Game(seed, var); w, h = g.v["page"]; a = Agent(); prog = []; pend = None; ms = []; st = (frozenset(), frozenset(), w // 2, h // 2)
    for f in range(0, int(secs * 20), 4):
        if pend is not None and pend.tool != "skip": prog = compile_action(pend, st, w, h)
        jpg = cv2.imencode(".jpg", g.render(), [1, 75])[1].tobytes(); t0 = time.process_time()
        pend = a.step(Observation(jpg, f / 20, dict(description=desc, controls=ctl, remaining_s=secs - f / 20, width=w, height=h)), TOOLS); ms.append((time.process_time() - t0) * 1000)
        if hook: hook(g, a, f / 20, jpg)
        for i in range(4):
            if prog: st = prog.pop(0)
            g.keys = set(st[0])
            for _ in range(3): g.tick()
    return g, a, ms
if __name__ == "__main__":
    var = sys.argv[3] if len(sys.argv) > 3 else "base"; secs = float(sys.argv[2])
    for sd in sys.argv[1].split(","):
        t = time.time(); g, a, ms = play(int(sd), secs, var); ms.sort()
        print(sd, var, "dist", round(g.dist / 100), "per min", round(g.dist / 100 / secs * 60), "off", round(g.off, 1), "crashes", len(g.log), "tree", sum(q[1] == "tree" for q in g.log), "ms", round(ms[len(ms) // 2]), round(ms[int(len(ms) * .95)]), "wall", round(time.time() - t), g.log[:8], flush=True)
