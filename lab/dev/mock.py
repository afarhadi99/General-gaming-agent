"""Rough copies of the three kinds of game, to try the skill without a browser.     python lab/dev/mock.py swap|pop|shoot <seed> <seconds> [print every n decisions]
The shooter needs its sprites: python games/fetch.py --only bubbleshooterhtml5"""
import sys, random, time, math, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, numpy as np
from agent import Agent; from protocol import Observation, TOOLS, compile_action
PAL = [(128,128,255),(128,255,128),(255,128,128),(128,255,255),(255,128,255),(255,255,128),(255,255,255)]
class Swap:
    size = (660, 500); key = "match3gamehtml5"
    def __init__(s, seed): s.r = random.Random(seed); s.score = s.best = 0; s.new()
    def new(s):
        while True:
            s.B = [[s.r.randrange(7) for _ in range(8)] for _ in range(8)]
            while s.clear(False): pass
            if s.moves(): break
        s.score = 0; s.sel = None; s.t = None; s.drag = False; s.dead = False
    def runs(s):
        B = s.B; out = []
        for r in range(8):
            for L in ([(r, i) for i in range(8)], [(i, r) for i in range(8)]):
                k = 0
                while k < 8:
                    j = k
                    while j < 8 and B[L[j][0]][L[j][1]] == B[L[k][0]][L[k][1]]: j += 1
                    if j - k >= 3: out.append(L[k:j])
                    k = j
        return out
    def moves(s):
        n = 0
        for r in range(8):
            for c in range(8):
                for a, b in ((r, c+1), (r+1, c)):
                    if a < 8 and b < 8: s.sw(r, c, a, b); n += bool(s.runs()); s.sw(r, c, a, b)
        return n
    def sw(s, r, c, a, b): s.B[r][c], s.B[a][b] = s.B[a][b], s.B[r][c]
    def clear(s, score=True):
        R = s.runs()
        if not R: return False
        if score: s.score += sum(100 * (len(q) - 2) for q in R); s.best = max(s.best, s.score)
        dead = {q for L in R for q in L}
        for c in range(8):
            col = [s.B[r][c] for r in range(8) if (r, c) not in dead]; col = [s.r.randrange(7) for _ in range(8 - len(col))] + col
            for r in range(8): s.B[r][c] = col[r]
        return True
    def tick(s, dt, x, y, down, was):
        if s.t is not None:
            s.t += dt
            if s.stage == "swap" and s.t >= .3:
                s.sw(*s.mv); s.t = 0
                if s.runs(): s.stage = "hit"
                else: s.sw(*s.mv); s.stage = "back"
            elif s.stage == "back" and s.t >= .3: s.t = None
            elif s.stage == "hit" and s.t >= .6: s.t = 0 if (s.clear(), s.runs())[1] else None; s.dead = s.t is None and not s.moves()
        c, r = int((x - 258) // 40), int((y - 121) // 40); ok = 0 <= r < 8 and 0 <= c < 8
        if down and not was:
            if 38 <= x < 188 and 248 <= y < 298: s.new(); return
            if ok:
                if s.sel and abs(s.sel[0] - r) + abs(s.sel[1] - c) == 1: s.go(r, c)
                elif s.sel == (r, c): s.sel = None
                else: s.sel = (r, c)
        elif down and ok and s.sel and abs(s.sel[0] - r) + abs(s.sel[1] - c) == 1: s.go(r, c)
    def go(s, r, c): s.mv = (*s.sel, r, c); s.sel = None; s.t = 0; s.stage = "swap"
    def draw(s):
        im = np.full((500, 660, 3), 235, np.uint8); im[117:445, 254:582] = 0; im[8:73, 8:648] = 48
        for i, n in enumerate(("New Game", "Show Moves", "Enable AI")): im[248 + 60*i:298 + 60*i, 38:188] = 0; cv2.putText(im, n, (55, 278 + 60*i), 0, .6, (255,)*3, 1)
        cv2.putText(im, str(s.score), (90, 190), 0, .8, (0,)*3, 1)
        for r in range(8):
            for c in range(8):
                x, y = 258 + 40*c, 121 + 40*r; col = PAL[s.B[r][c]]
                if s.t is not None and s.stage == "swap":
                    if (r, c) == s.mv[:2]: x += int(40*s.t/.3*(s.mv[3]-c)); y += int(40*s.t/.3*(s.mv[2]-r))
                    elif (r, c) == s.mv[2:]: x += int(40*s.t/.3*(s.mv[1]-c)); y += int(40*s.t/.3*(s.mv[0]-r))
                if s.t is not None and s.stage == "hit" and s.t > .3 and any((r, c) in q for q in s.runs()): continue
                if s.sel == (r, c): col = (0, 0, 255)
                im[y+2:y+38, x+2:x+38] = col
        if s.dead: im[121:441, 258:578] = im[121:441, 258:578] // 5; cv2.putText(im, "Game Over!", (340, 285), 0, .8, (255,)*3, 1)
        return im
class Pop:
    size = (640, 480); key = "jsame4k"; COL = [(0x3b,0x4e,0x91),(0x76,0x83,0x7b),(0x87,0x62,0x3d),(0x52,0x86,0xaf),(0x4b,0x2c,0x26)]
    def __init__(s, seed): s.r = random.Random(seed); s.best = 0; s.new()
    def new(s): s.B = np.array([[s.r.randrange(4) for _ in range(20)] for _ in range(15)]); s.score = 0; s.mark = set()
    def flood(s, r, c):
        if not (0 <= r < 15 and 0 <= c < 20) or s.B[r, c] == 4: return set()
        out, todo = {(r, c)}, [(r, c)]
        while todo:
            a, b = todo.pop()
            for q in ((a+1, b), (a-1, b), (a, b+1), (a, b-1)):
                if 0 <= q[0] < 15 and 0 <= q[1] < 20 and q not in out and s.B[q] == s.B[r, c]: out.add(q); todo.append(q)
        return out
    def tick(s, dt, x, y, down, was):
        x -= 56; y -= 31; c, r = int((x - 4) // 26), int((y - 4) // 26); s.mark = s.flood(r, c)
        if down and not was:
            if 0 < x < 175 and 398 < y < 418: s.new(); return
            if len(s.mark) > 1:
                n = len(s.mark); s.score += (n - 2) ** 2
                for q in s.mark: s.B[q] = 4
                cols = [[v for v in s.B[:, c] if v != 4] for c in range(20)]; cols = [q for q in cols if q]; s.B[:] = 4
                for c, q in enumerate(cols): s.B[15 - len(q):, c] = q
                if not cols: s.score += 1000
                s.best = max(s.best, s.score); s.mark = s.flood(r, c)
    def draw(s):
        im = np.full((480, 640, 3), 255, np.uint8); im[31:449, 56:584] = s.COL[4]; im[429:449, 56:584] = 98
        for i, n in enumerate(("New Game", "", f"Score: {s.score}")): im[429:449, 56 + 176*i:57+176*i] = 72; im[429:449, 231 + 176*i:232+176*i] = 72; im[[429, 448], 56:584] = 72; cv2.putText(im, n, (110 + 176*i, 443), 0, .4, (255,)*3, 1)
        for r in range(15):
            for c in range(20):
                k = np.array(s.COL[s.B[r, c]], float); m = (r, c) in s.mark and len(s.mark) > 1; k = np.minimum(k / .7, 255) if m else k; x, y = 60 + 26*c, 35 + 26*r
                im[y:y+26, x:x+26] = k * .7; im[y:y+25, x:x+25] = k; im[y+1:y+24, x+1:x+24] = np.minimum(k / .7, 255); im[y+2:y+22, x+2:x+22] = np.minimum(k / .85, 255)
                if m: im[y+8:y+18, x+8:x+18] = k * .7
        return im
class Shoot:
    size = (644, 644); key = "bubbleshooterhtml5"; SPR = cv2.imread(str(ROOT / "games/files/rembound+Bubble-Shooter-HTML5/bubble-sprites.png"), -1)
    def __init__(s, seed): s.r = random.Random(seed); s.best = 0; s.new()
    def new(s):
        s.T = {}; s.off = 0; s.turn = 0; s.score = 0; s.over = False; s.fly = None; s.wait = 0; s.ang = math.pi / 2
        for j in range(7):
            v = s.r.randrange(7); n = 0
            for i in range(15):
                if n >= 2: w = s.r.randrange(7); v = (w + 1) % 7 if w == v else w; n = 0
                n += 1; s.T[(i, j)] = v
        s.now, s.nxt = s.pick(), s.pick()
    def pick(s): k = sorted(set(s.T.values())); return s.r.choice(k) if k else 0
    def pos(s, i, j): return 4 + 40*i + (20 if (j + s.off) % 2 else 0), 83 + 34*j
    def nb(s, i, j):
        o = [(1,0),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1)] if (j + s.off) % 2 == 0 else [(1,0),(1,1),(0,1),(-1,0),(0,-1),(1,-1)]
        return [(i+a, j+b) for a, b in o if (i+a, j+b) in s.T]
    def comp(s, q, same):
        out, todo = {q}, [q]
        while todo:
            for n in s.nb(*todo.pop()):
                if n not in out and (not same or s.T[n] == s.T[q]): out.add(n); todo.append(n)
        return out
    def tick(s, dt, x, y, down, was):
        x -= 8; y -= 8; X, Y = 294, 565
        a = math.atan2(Y + 20 - y, x - X - 20); a = a if a >= -math.pi / 2 else a + 2 * math.pi; s.ang = min(math.radians(172), max(math.radians(8), a))
        if s.wait > 0: s.wait -= dt
        elif down and not was:
            if s.over: s.new()
            elif not s.fly: s.fly = [X, Y, s.ang]
        for _ in range(3):
            if s.fly: s.move(1 / 60)
    def move(s, dt):
        f = s.fly; f[0] += dt * 1000 * math.cos(f[2]); f[1] -= dt * 1000 * math.sin(f[2])
        if f[0] <= 4: f[2] = math.pi - f[2]; f[0] = 4
        elif f[0] + 40 >= 624: f[2] = math.pi - f[2]; f[0] = 584
        if f[1] <= 83: f[1] = 83; return s.snap()
        for q in s.T:
            p = s.pos(*q)
            if (p[0] - f[0]) ** 2 + (p[1] - f[1]) ** 2 < 1600: return s.snap()
    def snap(s):
        f = s.fly; j = int((f[1] + 20 - 83) // 34); i = int((f[0] + 20 - (20 if (j + s.off) % 2 else 0) - 4) // 40); i = max(0, min(14, i)); j = max(0, min(13, j)); s.fly = None
        while (i, j) in s.T and j < 13: j += 1
        s.landed = (j, i); s.T[(i, j)] = s.now; pop = False
        if j == 13: s.over = True; return
        g = s.comp((i, j), True)
        if len(g) >= 3:
            pop = True; s.wait = .3
            for q in g: del s.T[q]
            live = set()
            for q in [q for q in s.T if q[1] == 0]:
                if q not in live: live |= s.comp(q, False)
            dead = set(s.T) - live
            for q in dead: del s.T[q]
            s.score += 100 * (len(g) + len(dead)); s.best = max(s.best, s.score); s.over = not s.T
        else:
            s.turn += 1
            if s.turn >= 5:
                s.turn = 0; k = sorted(set(s.T.values())); s.T = {(i, j + 1): v for (i, j), v in s.T.items()}; s.off = 1 - s.off
                for i in range(15): s.T[(i, 0)] = s.r.choice(k)
                s.over = any(q[1] >= 13 for q in s.T)
        s.now, s.nxt = s.nxt, s.pick()
    def bub(s, im, x, y, v): t = s.SPR[:40, 40*v:40*v+40]; x, y = int(x) + 8, int(y) + 8; p = im[y:y+40, x:x+40]; a = t[:p.shape[0], :p.shape[1], 3:] / 255.; p[:] = p * (1 - a) + t[:p.shape[0], :p.shape[1], :3] * a
    def draw(s):
        im = np.full((644, 644, 3), 236, np.uint8); im[8:87, 8:636] = 48; im[87:553, 8:636] = 140; im[553:636, 8:636] = 101; cv2.circle(im, (322, 593), 32, (122,)*3, -1)
        for q, v in s.T.items(): s.bub(im, *s.pos(*q), v)
        cv2.line(im, (322, 593), (int(322 + 60*math.cos(s.ang)), int(593 - 60*math.sin(s.ang))), (255, 0, 0), 2)
        s.bub(im, 214, 565, s.nxt); s.bub(im, *(s.fly[:2] if s.fly else (294, 565)), s.now); cv2.putText(im, str(s.score), (520, 610), 0, .8, (255,)*3, 1)
        if s.over: im[87:636, 8:636] = im[87:636, 8:636] // 5; cv2.putText(im, "Game Over! Click to start", (180, 320), 0, .8, (255,)*3, 1)
        return im
GAMES = dict(swap=Swap, pop=Pop, shoot=Shoot)
def run(kind, seed, secs, save=None, verbose=0):
    G = GAMES[kind](seed); d = json.loads((ROOT / f"games/added/{G.key}.json").read_text()); a = Agent(); w, h = G.size; st = (frozenset(), frozenset(), w // 2, h // 2); prog, pend = [], None; ms = []; last = {}
    for f in range(0, int(secs * 20), 4):
        if pend and pend.tool != "skip": prog = compile_action(pend, st, w, h)
        im = G.draw(); j = cv2.imencode(".jpg", im, [1, 75])[1].tobytes(); t = f / 20; t0 = time.thread_time()
        pend = a.step(Observation(j, t, {"description": d["description"], "controls": d["controls"], "remaining_s": secs - t, "width": w, "height": h}, [], [], last), TOOLS); ms.append(time.thread_time() - t0)
        if verbose and f % (4 * verbose) == 0 or verbose == 1: print(f"{t:.1f} {a.note} | {pend.tool} best {G.best} {getattr(G,'landed','')}", flush=True)
        if save and f // 4 in save: cv2.imwrite(f"{save[f // 4]}", im)
        for _ in range(4):
            new = prog.pop(0) if prog else st; G.tick(.05, new[2], new[3], "left" in new[1], "left" in st[1]); st = new
    ms.sort(); print(kind, seed, "best", G.best, "now", G.score, f"ms {1e3*ms[len(ms)//2]:.0f} / {1e3*ms[int(len(ms)*.95)]:.0f} / {1e3*ms[-1]:.0f}", flush=True); return G
if __name__ == "__main__": run(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), verbose=int(sys.argv[4]) if len(sys.argv) > 4 else 0)
