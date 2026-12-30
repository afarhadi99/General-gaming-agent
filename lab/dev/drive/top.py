"""A road from straight above that scrolls down: top.py seed secs [bend] [end]  (end: a crash ends the run, Enter restarts)"""
from sim import *
class Top:
    v = dict(page=(480, 640))
    def __init__(s, seed, bend=0, end=0, look=0):
        s.r = random.Random(seed); s.bend, s.end = bend, end; s.t = s.dist = s.v_ = 0.; s.x = 240.; s.keys = set(); s.log = []; s.off = 0; s.cars = []; s.over = False; s.nextz = 700; s.look = look; s.total = 0; s.free = 0
    def c(s, d): return 240 + s.bend * math.sin(d / 260) * min(1, d / 900) if s.bend else 240
    def tick(s):
        dt = 1 / 60; s.t += dt
        if s.over:
            if "Enter" in s.keys: s.over = False; s.dist = 0; s.v_ = 0; s.x = 240.; s.cars = []; s.nextz = 700
            return
        gas = "ArrowUp" in s.keys; s.v_ += dt * (120 if gas else -400 if "ArrowDown" in s.keys else -100); s.v_ = max(0, min(420, s.v_)); s.dist += s.v_ * dt; s.total += s.v_ * dt
        s.x += 260 * dt * min(1, s.v_ / 100) * (("ArrowRight" in s.keys) - ("ArrowLeft" in s.keys)); s.x = max(20, min(460, s.x)); s.free -= dt
        off = abs(s.x - s.c(s.dist)) > 140
        if off: s.off += dt; s.v_ = max(min(s.v_, 100), s.v_ - 600 * dt)
        while s.nextz < s.dist + 700: s.cars.append([s.nextz, s.r.uniform(-105, 105), s.r.uniform(40, 220), s.r.choice(((40, 60, 220), (220, 120, 40), (60, 200, 230)))]); s.nextz += s.r.uniform(170, 420)
        for c in s.cars:
            c[0] += c[2] * dt
            if abs(c[0] - s.dist) < 66 and abs(s.c(c[0]) + c[1] - s.x) < 38 and s.free < 0:
                s.log.append((round(s.t, 1), "car", round(s.v_ / 420, 2))); s.v_ = 60; s.free = 1.5; s.over = bool(s.end)
        s.cars = [c for c in s.cars if c[0] > s.dist - 200]
    def render(s):
        im = np.empty((640, 480, 3), np.uint8); im[:] = (60, 140, 60); ys = np.arange(640); d = s.dist + 540 - ys
        for y in range(0, 640, 4):
            c = s.c(d[y]); im[y:y + 4, int(c - 150):int(c + 150)] = (235, 235, 235); im[y:y + 4, int(c - 140):int(c + 140)] = (90, 90, 90)
            if int(d[y] // 40) % 2 == 0:
                for l in (-47, 47): im[y:y + 4, int(c + l - 3):int(c + l + 3)] = (240, 240, 240)
        def car(x, y, col):
            x, y = int(x), int(y); cv2.rectangle(im, (x - 19, y - 33), (x + 19, y + 33), col, -1); cv2.rectangle(im, (x - 14, y - 16), (x + 14, y - 4), (40, 40, 40), -1); cv2.rectangle(im, (x - 14, y + 14), (x + 14, y + 22), (40, 40, 40), -1)
        for c in s.cars: car(s.c(c[0]) + c[1], 540 - (c[0] - s.dist), c[3])
        car(s.x, 540, (200, 40, 200)); cv2.putText(im, f"SCORE {int(s.dist)}", (10, 24), 0, .6, (255, 255, 255), 2)
        if s.over: cv2.putText(im, "GAME OVER press Enter", (90, 300), 0, .8, (0, 0, 255), 2)
        return im
if __name__ == "__main__":
    sd, secs, bend, end = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); tiles = []; n = [0]
    def hook(g, a, t, j):
        s = a.skill.drive if a.skill.now is a.skill.drive else a.skill; n[0] += 1
        if n[0] % max(1, int(secs * 5 / 16)) == 0:
            im = cv2.imdecode(np.frombuffer(j, np.uint8), 1)
            for x, y, c in s.marks(): cv2.circle(im, (int(x), int(y)), 4, c, -1)
            if getattr(s, 'box', None) and s.me: k = (s.box[2] - s.box[0]) / 400; x, y, w, h = [v * k for v in s.me]; cv2.rectangle(im, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), (255, 255, 0), 2)
            for i, q in enumerate((f"{t:.1f} true u{(g.x-g.c(g.dist))/140:+.2f} est{getattr(s, 'u', 0):+.2f} V{g.v_/140:.1f}/{getattr(s, 'V', 0):.1f}", s.why, 'circuit' if hasattr(s, 'top') else f'flat{s.flat}')): cv2.putText(im, q, (3, 50 + 18 * i), 0, .42, (0, 0, 255), 1)
            tiles.append(cv2.resize(im, (300, 400)))
    g = Top(sd, bend, end); g, a, ms = play(sd, secs, hook=hook, game=g, desc="Drive along the road and overtake the other cars. Hitting one slows you down. Score is distance.", ctl="Arrow keys: up to accelerate, down to brake, left and right to steer." + (" Press Enter to restart after a crash." if end else ""))
    print(sd, bend, "speed share", round(g.total / secs / 420, 2), "off", round(g.off, 1), len(g.log), g.log[:9], "ms", round(sorted(ms)[len(ms) // 2])); cv2.imwrite("top.jpg", np.vstack([np.hstack(tiles[:8]), np.hstack(tiles[8:16])]))
