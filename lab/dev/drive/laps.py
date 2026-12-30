"""A closed circuit from above, where the car turns round the screen: laps.py seeds secs [look] [film.jpg]
Looks: fit (whole track on the screen), follow (camera on the car), edge (camera follows near the edges), auto (drives by itself), dirt, busy (other cars)."""
import sys, math, random, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab"), str(ROOT / "lab/dev/drive")]
import cv2, numpy as np
cv2.setNumThreads(1)
LOOKS = {   # page, world, half-width of the road, car, top speed, turn rate, colours of grass, road, centre line, kerb
    "fit": dict(page=(960, 640), world=(960, 640), hw=38, car=(26, 14), v=190, w=3.2, grass=(70, 150, 70), road=(100, 100, 100), line=(230, 230, 230), kerb=(240, 240, 240), cam="fit"),
    "follow": dict(page=(800, 600), world=(2400, 1800), hw=75, car=(44, 22), v=420, w=2.6, grass=(60, 160, 90), road=(75, 75, 80), line=None, kerb=(60, 60, 220), cam="follow"),
    "edge": dict(page=(1000, 800), world=(2200, 1700), hw=55, car=(50, 26), v=300, w=2.4, grass=(30, 120, 30), road=(170, 170, 170), line=(255, 255, 255), kerb=None, cam="edge"),
    "auto": dict(page=(900, 900), world=(2200, 1700), hw=60, car=(50, 26), v=190, w=2.2, grass=(0, 128, 0), road=(170, 170, 170), line=(255, 255, 255), kerb=None, cam="edge", auto=True),
    "dirt": dict(page=(1280, 720), world=(1280, 720), hw=46, car=(30, 16), v=230, w=3.4, grass=(120, 190, 220), road=(70, 100, 140), line=None, kerb=(50, 70, 100), cam="fit"),
    "busy": dict(page=(800, 600), world=(2400, 1800), hw=80, car=(44, 22), v=400, w=2.8, grass=(60, 140, 60), road=(90, 90, 90), line=(240, 240, 240), kerb=(255, 255, 255), cam="follow", cars=4)}
class Circuit:
    def __init__(s, seed, look="fit"):
        s.v = v = LOOKS[look]; s.r = r = random.Random(seed); W, H = v["world"]; m = v["hw"] + 25; n = 9; s.keys = set(); s.t = 0.; s.log = []; s.offt = 0.; s.hist = []
        for _ in range(300):
            R = [r.uniform(.42, 1.) for _ in range(n)]; a = np.arange(n) / n * 2 * math.pi; P = np.stack([W / 2 + (W / 2 - m) * np.array(R) * np.cos(a), H / 2 + (H / 2 - m) * np.array(R) * np.sin(a)], 1); q = []
            for i in range(n):
                a0, a1, a2, a3 = (P[(i + k) % n] for k in (-1, 0, 1, 2))
                for t in np.arange(0, 1, .02): q.append(.5 * (2 * a1 + (a2 - a0) * t + (2 * a0 - 5 * a1 + 4 * a2 - a3) * t * t + (3 * a1 - a0 - 3 * a2 + a3) * t ** 3))
            q = np.array(q); d = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[q, q[:1]], axis=0).T))]; g = np.arange(0, d[-1], 5.); c = np.stack([np.interp(g, d, np.r_[q[:, k], q[:1, k]]) for k in (0, 1)], 1)
            t = np.roll(c, -4, 0) - np.roll(c, 4, 0); h = np.unwrap(np.arctan2(t[:, 1], t[:, 0])); bend = np.abs(np.roll(h, -4) - np.roll(h, 4)); bend = np.minimum(bend, abs(2 * math.pi - bend)) / 40
            if bend.max() < 1 / (v["hw"] * 1.15): break
        if r.random() < .5: c = c[::-1]
        s.c = c; pts = np.int32(c * 16); im = np.empty((H, W, 3), np.uint8); im[:] = v["grass"]
        for _ in range(W * H // 14000): x, y = r.randrange(W), r.randrange(H); cv2.circle(im, (x, y), r.randrange(8, 22), tuple(int(k * r.uniform(.55, .8)) for k in v["grass"]), -1)
        road = np.zeros((H, W), np.uint8); cv2.polylines(road, [pts], True, 255, 2 * v["hw"], cv2.LINE_8, 4); s.road = road
        if v["kerb"]: k = road * 0; cv2.polylines(k, [pts], True, 255, 2 * v["hw"] + 12, cv2.LINE_8, 4); im[k > 0] = v["kerb"]
        im[road > 0] = v["road"]
        if v["line"]:
            for i in range(0, len(c) - 5, 12): cv2.line(im, tuple(int(k) for k in c[i]), tuple(int(k) for k in c[i + 5]), v["line"], 3)
        a, b = c[0], c[1] - c[0]; b = b / np.hypot(*b); nx = np.array([-b[1], b[0]])
        for i in range(-6, 6):
            for j in (0, 1): p = a + nx * v["hw"] * i / 6 + b * 7 * j; cv2.fillConvexPoly(im, np.int32([p, p + nx * v["hw"] / 6, p + nx * v["hw"] / 6 + b * 7, p + b * 7]), (250,) * 3 if (i + j) % 2 else (15,) * 3)
        s.im = im; p = c[-12]; d = c[-8] - c[-12]; s.x, s.y, s.h, s.s = p[0], p[1], math.atan2(d[1], d[0]), 0.; s.i = len(c) - 12; s.prog = 0.; s.camx = s.camy = 0; s.dist = 0.; s.cars = [[(30 + 40 * k) % len(c), r.uniform(.4, .7), r.uniform(-.5, .5) * v["hw"], r.choice(((230, 60, 40), (40, 200, 230), (200, 60, 200)))] for k in range(v.get("cars", 0))]; s.hit = 0
    def tick(s):
        v = s.v; dt = 1 / 60; s.t += dt; K = s.keys; top = v["v"]; H, W = s.road.shape; on = s.road[min(H - 1, max(0, int(s.y))), min(W - 1, max(0, int(s.x)))] > 0
        if v.get("auto"): s.s = top * (2.2 if "Space" in K else 1)
        else: s.s += dt * (top * .8 if "ArrowUp" in K else -top * 1.6 if "ArrowDown" in K else -top * .35); s.s = max(-.25 * top if "ArrowDown" in K else 0, min(top, s.s))
        if not on: s.offt += dt; s.s = min(s.s, max(.3 * top, s.s - 3 * top * dt)) if not v.get("auto") else s.s
        s.h += dt * v["w"] * (("ArrowRight" in K) - ("ArrowLeft" in K)) * min(1, abs(s.s) / (.25 * top)) * (1 if s.s >= 0 else -1); s.x = min(W - 12, max(12, s.x + dt * s.s * math.cos(s.h))); s.y = min(H - 12, max(12, s.y + dt * s.s * math.sin(s.h))); s.hit -= dt
        for q in s.cars:
            q[0] = (q[0] + q[1] * top * dt / 5) % len(s.c); x, y, _ = s.at(q)
            if s.hit < 0 and math.hypot(x - s.x, y - s.y) < v["car"][0] * .75: s.hit = 1.5; s.s *= .2; s.log.append(round(s.t, 1))
        n = len(s.c); w = (s.i + np.arange(-30, 31)) % n; d = np.hypot(s.c[w, 0] - s.x, s.c[w, 1] - s.y); j = int(d.argmin())
        if d[j] < v["hw"] * 1.6: s.prog += (j - 30) * 5; s.i = int(w[j])
        else: d = np.hypot(s.c[:, 0] - s.x, s.c[:, 1] - s.y); j = int(d.argmin()); s.i = j if d[j] < v["hw"] else s.i      # back on somewhere else: no credit for the way there
        s.dist = max(s.dist, s.prog)
    def at(s, q): i = int(q[0]); a, b = s.c[i], s.c[(i + 3) % len(s.c)]; h = math.atan2(b[1] - a[1], b[0] - a[0]); return a[0] - math.sin(h) * q[2], a[1] + math.cos(h) * q[2], h
    def render(s):
        v = s.v; w, h = v["page"]; H, W = s.im.shape[:2]
        if v["cam"] == "follow": s.camx, s.camy = s.x - w / 2, s.y - h / 2
        elif v["cam"] == "edge": m = .38; s.camx = min(max(s.camx, s.x - w * (1 - m)), s.x - w * m); s.camy = min(max(s.camy, s.y - h * (1 - m)), s.y - h * m)
        im = np.empty((h, w, 3), np.uint8); im[:] = v["grass"]; cx, cy = int(round(s.camx)), int(round(s.camy)); a, b, c, d = max(0, cx), max(0, cy), min(W, cx + w), min(H, cy + h); im[b - cy:d - cy, a - cx:c - cx] = s.im[b:d, a:c]
        def car(x, y, a, col):
            L, B = v["car"]; r = lambda l0, l1, b0, b1, q: cv2.fillConvexPoly(im, np.int32([[(x - cx + math.cos(a) * l - math.sin(a) * t) * 16, (y - cy + math.sin(a) * l + math.cos(a) * t) * 16] for l, t in ((l0, b0), (l1, b0), (l1, b1), (l0, b1))]), q, cv2.LINE_AA, 4)
            r(-L / 2, L / 2, -B / 2, B / 2, col); r(L * .05, L * .22, -B * .4, B * .4, (40, 30, 30)); r(-L * .38, -L * .28, -B * .4, B * .4, (40, 30, 30))
        for q in s.cars: car(*s.at(q), q[3])
        car(s.x, s.y, s.h, (40, 40, 230)); cv2.putText(im, f"Lap {int(s.prog // (5 * len(s.c)))}  {s.t:.0f}", (10, 24), 0, .7, (255, 255, 255), 2); return im
if __name__ == "__main__":
    from sim import play
    secs = float(sys.argv[2]); looks = (sys.argv[3] if len(sys.argv) > 3 else "fit").split(","); film = sys.argv[4] if len(sys.argv) > 4 else None
    for look in looks:
        for sd in sys.argv[1].split(","):
            tiles = []; n = [0]; g = Circuit(int(sd), look); auto = g.v.get("auto")
            def hook(g, a, t, j):
                n[0] += 1; s = a.skill
                if film and n[0] % max(1, int(secs * 5 / 16)) == 0:
                    im = cv2.imdecode(np.frombuffer(j, np.uint8), 1)
                    for x, y, c in (s.marks() if hasattr(s, "marks") else ()): cv2.circle(im, (int(x), int(y)), 4, c, -1)
                    im = cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))); cv2.putText(im, f"{t:.1f} v{g.s:.0f} h{math.degrees(g.h) % 360:.0f} {getattr(s, 'why', '')}"[:62], (3, im.shape[0] - 6), 0, .42, (0, 0, 255), 1); tiles.append(im)
            ctl = "Left and right arrow keys steer the car, Space boosts its speed." if auto else "Arrow keys: up to accelerate, down to brake, left and right to steer."
            t = time.time(); g, a, ms = play(int(sd), secs, hook=hook, game=g, desc="Drive laps around the race track. Leaving the road slows you down. Score is the distance driven.", ctl=ctl); ms.sort()
            print(f"{look:7} s{sd} share of top {g.dist / secs / g.v['v']:.2f} laps {g.dist / 5 / len(g.c):.1f} off {g.offt / secs:.2f} hits {len(g.log)} ms {ms[len(ms) // 2]:.0f}/{ms[int(.99 * len(ms))]:.0f} wall {time.time() - t:.0f}", flush=True)
            if film and tiles: cv2.imwrite(film, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) // 4 * 4, 4)]))
