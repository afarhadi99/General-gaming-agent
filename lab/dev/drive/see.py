"""What the circuit skill makes of one moment: see.py seed look second out.jpg (true view, map, road grid, distance along the road, chosen path)"""
import sys; from laps import *; from sim import play
sd, look, at, out = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), sys.argv[4]
def hook(g, a, t, j):
    s = a.skill
    if at <= t < at + .19 and s.now is s.top:
        c = s.top; o = c.me; k = c.eye.k; H, W = c.eye.gray.shape; im = c.eye.img.copy(); ox, oy = c.at; im[c.F] = (255, 0, 255); print("true", round(g.x / k), round(g.y / k), "h", round(g.h % 6.28, 2), "v", round(g.s / k), "miss", round(c.miss, 3), "shift", c.shift)
        for m in c.movers: print("  me" if m is o else "    ", "at", round(m.x - ox), round(m.y - oy), "size", round(m.L), round(m.B), "h", m.h and round(m.h % 6.28, 2), "v", round(m.v), "vote", round(m.vote, 2), "age", m.age)
        print(s.why, c.cmd)
        if o is not None and hasattr(c, "grid"):
            maps = c.road(); x0, y0, q, G = c.grid; f = maps[2]; v = cv2.applyColorMap((f / f.max() * 255).astype(np.uint8), cv2.COLORMAP_JET); v[maps[0] <= 0] //= 3; J = c.plan(maps); print("J", J[0], J[1], J[2], "ded", J[4])
            for x, y in J[3]: cv2.circle(v, (int((x - x0) / q), int((y - y0) / q)), 1, (255, 255, 255), -1)
            im = np.hstack([cv2.resize(im, None, fx=640 / H, fy=640 / H), cv2.resize(v, (640, 640), interpolation=cv2.INTER_NEAREST)])
        cv2.imwrite(out, im)
g = Circuit(sd, look); play(sd, at + .3, hook=hook, game=g, desc="Drive laps around the race track.", ctl="Left and right arrow keys steer the car, Space boosts its speed." if g.v.get("auto") else "Arrow keys: up to accelerate, down to brake, left and right to steer.")
