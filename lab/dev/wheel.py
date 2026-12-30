"""A rough copy of the turning wheel.   python lab/dev/wheel.py <seed> <seconds> [print every n decisions]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); import mock, random, math, numpy as np, cv2, types
COL = [(60,76,231),(15,196,241),(219,152,52),(113,204,46)]
def flood(B, s, j):
    c = B[s][j][0]; seen = {(s, j)}; todo = [(s, j)]
    while todo:
        a, b = todo.pop()
        for q in ((a, b+1), (a, b-1), ((a+1) % 6, b), ((a-1) % 6, b)):
            if q not in seen and 0 <= q[1] < len(B[q[0]]) and B[q[0]][q[1]][0] == c: seen.add(q); todo.append(q)
    return seen
class Wheel:
    """The falling-blocks wheel, simplified: clears are instant after a short fade"""
    size = (800, 640); key = "hextris"; sc = .8
    def __init__(s, seed): s.r = random.Random(seed); s.best = 0; s.games = 0; s.on = False; s.new()
    def new(s): s.B = [[] for _ in range(6)]; s.air = []; s.pos = 0; s.vis = 0.0; s.score = 0; s.dead = False; s.dif = 1; s.next = 2700.; s.last = 0; s.ct = 0; s.lastk = -9; s.combo = -999; s.mult = 1; s.kt = 9; s.pat = 0; s.games += 1; s.fade = []
    def add(s, lane, c, it): s.air.append([lane % 6, c, 340 * s.sc, it])
    def frame(s):
        s.ct += 1; ms = s.ct * 16.667; r = s.r; d3 = s.dif / 15 * 3
        if s.dif < 35: s.dif += 16.667 / (5166667 if s.dif < 8 else 72333333) * .65 / 2
        if ms - s.last > s.next + (500 if s.pat == 3 else 0):
            s.last = ms; s.next -= (11 * s.next / 1300 * .65) if s.next > 600 else 0; c = lambda: r.randrange(4); i = r.randrange(6)
            if s.pat == 0: s.add(i, c(), (1.6 + d3) * .65)
            elif s.pat == 1: s.add(i, c(), (1.5 + d3) * .65); s.add(i + 1, c(), (1.5 + d3) * .65)
            elif s.pat == 2: q = c(); s.add(i, q, (.6 + d3) * .65); s.add(i + 3, q, (.6 + d3) * .65)
            else:
                q = r.sample(range(4), r.randrange(1, 4))
                for k in range(6): s.add(k, q[k % len(q)], (1.5 + d3) * .65)
            s.n = getattr(s, "n", 0) + (1 if s.pat == 0 else 2)
            if s.pat == 3: s.pat = r.randrange(4) % 3; s.n = 0
            elif s.pat == 0 and s.n > 5: q = r.randrange(24); s.pat = 1 if q > 15 else 2 if q > 7 else 3 if q > 1 else 0; s.n = 0
            elif s.pat and s.n > 8 and r.random() < .5: s.pat = 0; s.n = 0
        for b in list(s.air):
            h = s.B[(s.pos - b[0]) % 6]; floor = 69.6 * .866 + 16 * len(h)
            b[2] -= b[3] * s.sc
            if b[2] <= floor: s.air.remove(b); h.append([b[1], s.ct]); s.check([((s.pos - b[0]) % 6, len(h) - 1)])
        s.vis += max(-8, min(8, s.pos_un - s.vis)) if hasattr(s, "pos_un") else 0
        if any(len(h) > 8 for h in s.B): s.dead = True
    def check(s, todo):
        while todo:
            a, j = todo.pop()
            if j >= len(s.B[a]): continue
            g = flood(s.B, a, j)
            if len(g) >= 3:
                s.mult = s.mult + 1 if s.ct - s.combo < 1 / .65 * s.next / 16.667 * 3 else 1; s.combo = s.ct; s.score += len(g) ** 2 * s.mult; s.best = max(s.best, s.score); low = {}
                for q in sorted(g, reverse=True): del s.B[q[0]][q[1]]; low[q[0]] = q[1]
                s.next -= len(g) * (30 if s.next > 1350 else 8 if s.next > 600 else 0) * .65; s.dif = min(35, s.dif + .085 * .65 * len(g)); todo += [(a, b) for a, l in low.items() for b in range(l, len(s.B[a]))]
    def keys(s, now, was):
        s.rush = 4 if "ArrowDown" in now else 1
        for k in now - was:
            if k == "Enter":
                if not s.on: s.on = True
                else: s.new()
            if k in ("ArrowLeft", "ArrowRight") and s.ct - s.lastk >= 4.5 and not s.dead:
                n = 1 if k == "ArrowLeft" else -1; s.lastk = s.ct; s.pos = (s.pos + n) % 6; s.pos_un = getattr(s, "pos_un", 0) - 60 * n
    def tick(s, dt, *a):
        for _ in range(3 * getattr(s, "rush", 1)):
            if s.on and not s.dead: s.frame()
    def poly(s, im, R, th, col): cv2.fillPoly(im, [np.array([(400 + R * math.sin(math.radians(th + 60 * k)), 320 - R * math.cos(math.radians(th + 60 * k))) for k in range(6)]).round().astype(int)], col)
    def block(s, im, ang, r, c):
        a = math.radians(ang); u, v = (math.sin(a), -math.cos(a)), (math.cos(a), math.sin(a)); w = r / math.sqrt(3), (r + 16) / math.sqrt(3)
        cv2.fillPoly(im, [np.array([(400 + u[0]*q + v[0]*z, 320 + u[1]*q + v[1]*z) for q, z in ((r, -w[0]), (r, w[0]), (r + 16, w[1]), (r + 16, -w[1]))]).round().astype(int)], COL[c])
    def draw(s):
        im = np.full((640, 800, 3), (241, 240, 236), np.uint8); s.poly(im, 8 * 16 * 1.1547 + 69.6, 30, (199, 195, 189))
        for a, h in enumerate(s.B):
            for j, (c, born) in enumerate(h): s.block(im, 60 - 60 * ((-a) % 6) - 60 * 0 + s.vis - 0, 60.3 + 16 * j, c)
        for b in s.air: s.block(im, 60 - 60 * b[0], b[2], b[1])
        s.poly(im, 69.6, 30 + s.vis, (80, 62, 44)); cv2.putText(im, str(s.score), (380, 330), 0, .8, (255,)*3, 2); return im
def run(seed, secs, verbose=0):
    G = Wheel(seed); import json; d = json.loads((mock.ROOT / "games/added/hextris.json").read_text()); a = mock.Agent(); st = (frozenset(), frozenset(), 0, 0); prog, pend = [], None; ms = []
    for f in range(0, int(secs * 20), 4):
        if pend and pend.tool != "skip": prog = mock.compile_action(pend, st, 800, 640)
        im = G.draw(); j = cv2.imencode(".jpg", im, [1, 75])[1].tobytes(); t = f / 20; t0 = mock.time.thread_time(); pend = a.step(mock.Observation(j, t, {"description": d["description"], "controls": d["controls"], "remaining_s": secs - t, "width": 800, "height": 640}, [], [], {}), mock.TOOLS); ms.append(mock.time.thread_time() - t0)
        if verbose and (f // 4) % verbose == 0: print(f"{t:.1f} {a.note} | S {getattr(a.skill,'S',None)} true {G.B and [[c for c,_ in h] for h in G.B]} pos {G.pos} score {G.score}", flush=True)
        for _ in range(4): new = prog.pop(0) if prog else st; G.keys(new[0], st[0]); G.tick(.05); st = new
    ms.sort(); print("wheel", seed, "best", G.best, "games", G.games, "dif %.1f next %.0f" % (G.dif, G.next), f"ms {1e3*ms[len(ms)//2]:.0f} / {1e3*ms[int(len(ms)*.95)]:.0f}", flush=True)
if __name__ == "__main__": run(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
