"""raw detections and tracks against the truth, by distance; pictures of the worst"""
from sim import *
import drive
sd, secs = int(sys.argv[1]), float(sys.argv[2]); B = [1.3, 3, 5, 8, 12, 18]; C = {k: [0] * 5 for k in ("rawhit", "rawmiss", "rawfalse", "trkhit", "trkmiss", "trkfalse", "extra")}; bad = []; raw = [None]
o_ = drive.Drive.obstacles
def obs(self, *a): raw[0] = o_(self, *a); return raw[0]
drive.Drive.obstacles = obs; dz = []; dv = [];
def hook(g, a, t, j):
    s = a.skill
    if t < 3 or raw[0] is None: return
    band = lambda z: next((i for i in range(5) if B[i] <= z < B[i + 1]), None); pz = g.pz
    cars = [((c["z"] - g.pos) % g.L / pz, c["o"], c["w"] / 2, c["v"] / pz) for c in g.cars]; cars = [c for c in cars if .8 < c[0] < 20]; f = []
    vis = [c for c in cars if not any(0 < c[0] - q[0] and abs(q[1] - c[1]) < .3 for q in cars) and any(abs(c[1] - 0) < 2 for _ in [0])]
    for nm, L in (("raw", raw[0]), ("trk", [(o.u, o.hw, o.z) for o in s.things if o.age >= 1])):
        for c in vis:
            b = band(c[0])
            if b is None: continue
            m = [q for q in L if abs(q[0] - c[1]) < .2 and abs(q[2] - c[0]) < .2 * c[0] + .4]; C[nm + ("hit" if m else "miss")][b] += 1
            if not m and c[0] < 10: f.append((nm, "miss", round(c[0], 1), round(c[1], 2)))
            if nm == "raw" and len(m) > 1: C["extra"][b] += 1
            if nm == "raw" and m: dz.append((m[0][2] / c[0], m[0][1] - c[2]))
        for q in L:
            b = band(q[2])
            if b is not None and not any(abs(q[0] - c[1]) < c[2] + q[1] + .1 and abs(q[2] - c[0]) < .3 * c[0] + .6 for c in cars): C[nm + "false"][b] += 1; f.append((nm, "false", round(float(q[2]), 1), round(float(q[0]), 2), round(float(q[1]), 2))) if q[2] < 8 else 0
    if f:
        im = cv2.imdecode(np.frombuffer(j, np.uint8), 1)
        for x, y, c in s.marks(): cv2.circle(im, (int(x), int(y)), 2, c, -1)
        for i, q in enumerate(f[:5]): cv2.putText(im, str(q), (3, 12 + 11 * i), 0, .33, (0, 0, 255), 1)
        n = np.zeros((300, 400), np.uint8); n[-s.N.shape[0]:] = s.N.astype(np.uint8) * 255; bad.append(np.vstack([im, cv2.cvtColor(n[150:], cv2.COLOR_GRAY2BGR)]))
g, a, ms = play(sd, secs, "fast", hook); print("bands", B); [print(k, v) for k, v in C.items()]; print("z ratio", np.percentile([q[0] for q in dz], [10, 50, 90]).round(2), "hw err", np.percentile([q[1] for q in dz], [10, 50, 90]).round(3), "dist/min", g.dist / 100 / secs * 60, len(bad))
pick = bad[:: max(1, len(bad) // 15)][:15]; cv2.imwrite("d.jpg", np.vstack([np.hstack(pick[i:i + 5]) for i in range(0, len(pick) // 5 * 5, 5)]))
