"""Estimates against the truth, one line a step: trace.py seed look from to"""
import sys; from laps import *; from sim import play
sd, look, a0, a1 = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
def hook(g, a, t, j):
    s = a.skill; c = s.top
    if not a0 <= t <= a1: return
    p, q = g.c[g.i], g.c[(g.i + 3) % len(g.c)]; course = math.atan2(q[1] - p[1], q[0] - p[0]); off = min(np.hypot(g.c[:, 0] - g.x, g.c[:, 1] - g.y)) / g.v["hw"]; o = c.me; k = c.eye.k
    line = f"{t:5.1f} speed {g.s / k:4.0f} across {off:4.1f} facing {w(g.h - course):+5.2f} |"
    if o is not None and s.now is c and o.h is not None:
        ox, oy = c.at; line += f" pos err {np.hypot((o.x - ox) * k - (g.x - g.camx), (o.y - oy) * k - (g.y - g.camy)) / g.v['car'][0]:4.1f} cars, h err {w(o.h - g.h):+5.2f}, v {o.v:4.0f}/{c.top or 0:.0f}, course err {w(c.trail[-1][2] - course) if c.trail else 0:+5.2f}, share {getattr(c, 'share', 0):.1f}, did {c.cmd[1]}"
    print(line, s.why[:40], f"miss {c.miss:.2f}")
g = Circuit(sd, look); play(sd, a1 + .3, hook=hook, game=g, desc="Drive laps around the race track.", ctl="Left and right arrow keys steer the car, Space boosts its speed." if g.v.get("auto") else "Arrow keys: up to accelerate, down to brake, left and right to steer.")
