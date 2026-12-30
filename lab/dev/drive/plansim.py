"""planner alone, with the game's state plus noise instead of pictures: plansim.py seeds secs [noise] """
from sim import *
import drive
def run(sd, secs, nz=1.0, cls=drive.Drive):
    g = Game(sd); r = random.Random(sd); d = cls.__new__(cls); d.things = []; d.did = [0, 0]; d.Vtop = 6.; d.gassed = True; d.path = []; d.flat = False; d.me = 1; prog = []; pend = None; tr = {}; fail = 0; slow = [0, 0, 0]
    for f in range(0, int(secs * 20), 4):
        if pend is not None: prog = pend
        t = f / 20; V = max(1., g.v_ / g.pz); eV = r.gauss(0, .06 * nz) if r.random() > .05 * nz else r.choice((-.5, .3)); d.V = max(1., V * (1 + eV)); d.Vtop = max(d.Vtop * .999, d.V); d.gain = max(.25, 2 * g.v_ / 12000 * (1 + r.gauss(-.12, .12) * nz)); d.tau = .333 * (1 - .3 * nz)
        kn = lambda z: g.c[(int(g.pos / 200) + int(z * g.pz / 200)) % g.N] * (g.pz / 200) ** 2 / g.v["rw"]
        d.kappa = np.array([kn(z) * (1 - .015 * z * nz) + r.gauss(0, .003 * nz) for z in drive.KNOTS]); u = g.x + r.gauss(0, .015 * nz); th = []
        for i, c in enumerate(g.cars):
            z = ((c["z"] - g.pos) % g.L) / g.pz
            if .3 < z < 20:
                a = tr[i] = tr.get(i, 0) + 1
                if a < 2 or r.random() < .1 * nz and z > 5: continue
                o = drive.Thing(c["o"] + r.gauss(0, .03 * nz), c["w"] / 2 + r.gauss(0, .02 * nz), z * (1 + r.gauss(.02, .04) * nz), c["v"] / g.pz + r.gauss(0, (1 if a > 4 else 2.5) * nz), .1, t); o.age = a; th.append(o)
            else: tr.pop(i, None)
        d.things = th; path, how = d.decide(u, .15); slow[how] += 1
        pend = []
        for i in range(5):
            k = {("ArrowUp", None, "ArrowDown")[how] if i < 2 else "ArrowUp"} | ({"ArrowRight"} if path[i] > 0 else {"ArrowLeft"} if path[i] < 0 else set()); pend += [k] * 2
        for i in range(4):
            g.keys = prog.pop(0) if prog else set()
            for _ in range(3): g.tick()
    ev = [e for i, e in enumerate(g.log) if i == 0 or e[0] - g.log[i - 1][0] > .3]
    return g.dist / 100 / secs * 60, sum(e[1] == "car" for e in ev) / secs * 60, sum(e[1] == "tree" for e in ev) / secs * 60, g.off / secs * 60, slow
if __name__ == "__main__":
    nz = float(sys.argv[3]) if len(sys.argv) > 3 else 1.; R = [run(int(s), float(sys.argv[2]), nz) for s in sys.argv[1].split(",")]
    print("noise", nz, [round(q[0]) for q in R], "mean", round(np.mean([q[0] for q in R])), "per min: cars", round(np.mean([q[1] for q in R]), 2), "trees", round(np.mean([q[2] for q in R]), 2), "off", round(np.mean([q[3] for q in R]), 2), "roll/brake", np.sum([q[4] for q in R], 0))
