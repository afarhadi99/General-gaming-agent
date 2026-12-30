"""The wheel without pictures: tests only the planning, a 600-second game in a second or so.   python lab/dev/wheel_fast.py [seconds] [NAME=value ...]
NAME is a number in spin.Spin, such as STEEP, HIGH or PAIR."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); import wheel, mock, spin, types, random, numpy as np, time
def game(seed, secs, patch=None):
    G = wheel.Wheel(seed); G.on = True; a = mock.Agent(); a.new_game({"description": "turn the hexagon same colour", "controls": "Left and right arrows turn. The down arrow makes blocks fall faster"}); s = a.skill; e = a.eye; e.W, e.H = 800, 640; e.full = None; s.rest = 0.0
    s.find = lambda im: (400., 320., 60.3, float((np.radians(G.vis) + np.pi / 6) % (np.pi / 3) - np.pi / 6))
    s.len = [16] * 5; s.was_h = (5, 0), 16.0
    def read(im):
        k = round(-G.vis / 60)
        return [[c for c, _ in G.B[(i - 1 + k) % 6]] for i in range(6)], [((1 - b[0]) % 6, b[2], b[1]) for b in G.air if b[2] < 320]
    s.read = read
    if patch: patch(s)
    prog, pend, st = [], None, frozenset(); overs = []; peak = 0
    for f in range(0, int(secs * 20), 4):
        if pend and pend.steps: prog = [frozenset(q["keys"]) for q in pend.steps for _ in range(q["duration_ms"] // 50)] + ([frozenset()] if len(pend.steps) > 1 else [])
        e.t = f / 20; pend = s.step()
        for _ in range(4): new = prog.pop(0) if prog else st; G.keys(new, st); G.tick(.05); st = new
        if G.dead: overs.append((round(e.t), G.score)); G.new(); G.pos_un = 0; s.want = None
    return G.best, overs, round(G.dif, 1), round(s.rate, 1)
def play(a):
    for q in a[2]: k, v = q.split("="); setattr(spin.Spin, k, float(v))
    return game(*a[:2])
if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 300
    from multiprocessing import Pool
    with Pool(2) as p: R = p.map(play, [(n, secs, sys.argv[2:]) for n in range(11, 59)])
    b = np.array([r[0] for r in R], float); print(sys.argv[2:], "mean %.0f +- %.0f, median %.0f, above 8000: %d of %d," % (b.mean(), b.std() / len(b) ** .5, np.median(b), (b > 8000).sum(), len(b)), "games lost", sum(len(r[1]) for r in R))
