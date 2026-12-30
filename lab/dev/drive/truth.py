"""how well are the road, the bends, our speed and other cars seen?  truth.py seed var secs [out.jpg]"""
from sim import *
sd, var, secs = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]); out = sys.argv[4] if len(sys.argv) > 4 else None
R = dict(u=[], V=[], kap=[], miss=0, hit=0, false=0, dz=[], dv=[], duu=[]); bad = []; steps=[]
def hook(g, a, t, j):
    s = a.skill
    if t < 3 or not s.box: return
    pz = g.pz; ps = int((g.pos + g.pz) / 200) % g.N; R["u"].append(abs(g.x - s.u)); V = g.v_ / pz; R["V"].append((V, s.V)); steps.append((t, round(V,1), round(s.V,1), round(g.v_/6000,1), round(float(s.gain),1), round(float(s.tau),2)));
    zt = [2, 5, 10, 17]; b = int(g.pos / 200)
    for z in zt: R["kap"].append((z, g.c[(b + int(z * pz / 200)) % g.N] * (pz / 200) ** 2 * 200 / g.v["rw"] / 200, float(s.bend(z))))
    cars = [((c["z"] - g.pos) % g.L / pz, c["o"], c["w"] / 2, c["v"] / pz, c["k"]) for c in g.cars]; cars = [c for c in cars if 1.3 < c[0] < 18]; th = [o for o in s.things if o.age >= 1 and 1.3 < o.z < 18]; f = []
    for z, o, hw, v, k in cars:
        m = [q for q in th if abs(q.u - o) < .25 and abs(q.z - z) < .25 * z + .5]
        hid = any(0 < z - c[0] and abs(c[1] - o) < .3 for c in cars)
        if m: R["hit"] += 1; q = min(m, key=lambda q: abs(q.u - o)); R["dz"].append(q.z / z); R["duu"].append(abs(q.u - o)); R["dv"].append(s.V-q.c - (V - v))
        elif not hid: R["miss"] += 1; f.append(("miss", round(z, 1), round(o, 2)))
    for q in th:
        if q.z < 14 and not any(abs(q.u - o) < hw + q.hw + .1 and abs(q.z - z) < .35 * z + .6 for z, o, hw, v, k in cars): R["false"] += 1; f.append(("false", round(q.z, 1), round(q.u, 2), round(q.hw, 2), q.age))
    if f and len(bad) < 200: 
        im = cv2.imdecode(np.frombuffer(j, np.uint8), 1); 
        for x, y, c in s.marks(): cv2.circle(im, (int(x), int(y)), 3, c, -1)
        im = im[s.box[1]:s.box[3], s.box[0]:s.box[2]]; im = cv2.resize(im, (480, 360)); cv2.putText(im, f"{t:.1f} {f[:3]}", (3, 12), 0, .35, (0, 0, 255), 1); 
        if hasattr(s, "N"): n = cv2.resize(s.N.astype(np.uint8) * 255, (480, 360 * s.N.shape[0] // s.L.shape[0])); im = np.vstack([im, cv2.cvtColor(n, cv2.COLOR_GRAY2BGR), np.zeros((360 - n.shape[0], 480, 3), np.uint8)])
        bad.append(im)
g, a, ms = play(sd, secs, var, hook)
v = np.array(R["V"]); k = np.array(R["kap"]); q = lambda x: [round(float(z), 3) for z in np.percentile(x, [10, 50, 90])] if len(x) else None
print(sd, var, "dist/min", round(g.dist / 100 / secs * 60), "off", round(g.off, 1), "ms", round(sorted(ms)[len(ms) // 2]), [e for i, e in enumerate(g.log) if i == 0 or e[0] - g.log[i - 1][0] > .3][:9])
print(" |u err|", q(R["u"]), "V ratio", q(v[:, 1] / np.maximum(1, v[:, 0])), "cars hit/miss/false", R["hit"], R["miss"], R["false"], "z ratio", q(R["dz"]), "du", q(R["duu"]), "dv", q(R["dv"]))
print("camera", a.skill.slope, a.skill.wide, a.skill.flat, a.skill.th)
print(steps[::3])
for z in (2, 5, 10, 17): m = k[:, 0] == z; print("  bend at", z, "slope", round(float((k[m, 1] * k[m, 2]).sum() / max(1e-9, (k[m, 1] ** 2).sum())), 2), "corr", round(float(np.corrcoef(k[m, 1], k[m, 2])[0, 1]), 2), "noise", round(float(np.median(np.abs(k[m, 1] - k[m, 2]))), 4), "size", round(float(np.abs(k[m, 1]).max()), 3))
if out and bad:
    pick = [bad[int(i * len(bad) / 12)] for i in range(12)] if len(bad) >= 12 else (bad * 12)[:12]; cv2.imwrite(out, np.vstack([np.hstack(pick[i:i + 4]) for i in (0, 4, 8)]))
