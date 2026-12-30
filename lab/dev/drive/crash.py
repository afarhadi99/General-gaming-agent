"""crash.py seed secs var out [n]: the five pictures before each crash"""
from sim import *
sd, secs, var, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]; T0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0; buf = []; rows = []; seen = [0]; last=[-9]
def hook(g, a, t, j):
    s = a.skill; im = cv2.imdecode(np.frombuffer(j, np.uint8), 1)
    for x, y, c in s.marks(): cv2.circle(im, (int(x), int(y)), 2, c, -1)
    if s.box: im = im[s.box[1]:s.box[3], s.box[0]:s.box[2]]
    im = cv2.resize(im, (400, 300)); T = lambda q, y: cv2.putText(im, q, (2, y), 0, .36, (0, 0, 200), 1)
    T(f"{t:.1f} u{g.x:+.2f}/{s.u:+.2f} V{g.v_/g.pz:.1f}/{s.V:.1f} g{2*g.v_/12000:.1f}/{s.gain:.1f} tau{s.tau:.2f}", 10); T(s.why + f" true {g.c[int(g.pos/200)%g.N]*(g.pz/200)**2/g.v['rw']*100:+.1f}", 22); T("".join("<.>"[q + 1] for q in getattr(s, "path", [])), 34)
    th = sorted(s.things, key=lambda o: o.z)[:4]; 
    for i, o in enumerate(th): T(f"u{o.u:+.2f} w{o.hw:.2f} z{o.z:.1f} v{s.V-o.c:.1f} a{o.age}", 46 + 11 * i)
    ps = (g.pos) / g.pz; cs = sorted((((c["z"] - g.pos) % g.L) / g.pz, c["o"], (g.v_ - c["v"]) / g.pz) for c in g.cars)[:3]
    for i, c in enumerate(cs): T(f"true u{c[1]:+.2f} z{c[0]:.1f} v{c[2]:.1f}", 260 + 11 * i)
    buf.append(im); del buf[:-6]
    new = [e for e in g.log[seen[0]:]]; seen[0] = len(g.log)
    if new and t > T0 and t - last[0] > 1.5 and len(buf) == 6: rows.append(np.hstack(buf[:6])); print(new[0], flush=True)
    if new: last[0] = t
    if g.v_ < 3200 and t > max(8, T0) and int(t * 5) % 10 == 0 and len(rows) < 5: rows.append(np.hstack(buf[:6]))
g, a, ms = play(sd, secs, var, hook); print("dist/min", g.dist / 100 / secs * 60, "off", g.off, "cpu", sorted(ms)[len(ms) // 2])
cv2.imwrite(out, np.vstack(rows[:5]))
