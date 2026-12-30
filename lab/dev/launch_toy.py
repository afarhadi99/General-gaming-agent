"""Toy launch games, drawn with OpenCV and played through the real agent interface. python lab/dev/launch_toy.py <variant or all> <seconds> [folder for pictures, or -] [seed]. LOG=1 prints every shot."""
import sys, math, random, time
from pathlib import Path; HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent
sys.path[:0] = [__import__('os').environ.get('HARNESS', str(ROOT / 'harness')), str(ROOT / 'lab')]
import cv2, numpy as np
from protocol import Observation, TOOLS, compile_action, FPS, GRID

class Toy:
    """side: gravity, ball goes back to the launcher. top: golf, ball stays where it stopped."""
    def __init__(s, kind='side', sign=-1, grab=True, gain=5., cap=400, g=500, wind=0, fric=.9, mode='drag', W=960, H=640, seed=0, blocks=True, stay=False, keep=False, brief=None, rest=.6, absolute=False, mill=False):
        s.__dict__.update(locals()); s.rng = random.Random(seed); s.hits = s.shots = 0; s.drag = None; s.new()
        s.ang, s.pw, s.was = -math.pi/4, 0, False
    def new(s):
        r, W, H = s.rng, s.W, s.H; s.v = None; s.walls = []
        if s.kind == 'side':
            s.floor = H * .74; s.home = s.b = (r.uniform(.12, .2) * W, s.floor - r.uniform(20, .2 * H)); s.tgt = (r.uniform(.5, .92) * W, s.floor - r.uniform(20, .5 * H)); s.tr = 26
            if s.blocks: x = r.uniform(.35, .6) * W; h = r.uniform(.1, .5) * H; s.walls.append((x, s.floor - h, x + 60, s.floor))
            s.stand = s.b
        else:
            x0, y0, x1, y1 = .2 * W, .06 * H, .8 * W, .94 * H; t = 8; s.walls = [(x0, y0, x1, y0 + t), (x0, y1 - t, x1, y1), (x0, y0, x0 + t, y1), (x1 - t, y0, x1, y1)]
            s.b = (r.uniform(x0 + 60, x1 - 60), y1 - 60); s.tgt = (r.uniform(x0 + 60, x1 - 60), y0 + 60); s.tr = 13
            if s.blocks: x = r.uniform(x0 + 40, x1 - 260); y = r.uniform(.35, .6) * H; s.walls.append((x, y, x + 220, y + t))
        s.start = s.b
    def draw(s):
        W, H = s.W, s.H; im = np.zeros((H, W, 3), np.uint8)
        if s.kind == 'side':
            im[:] = (235, 205, 150); cv2.rectangle(im, (0, int(s.floor)), (W, H), (70, 140, 80), -1); cv2.rectangle(im, (int(s.stand[0] - 14), int(s.stand[1] + 8)), (int(s.stand[0] + 14), int(s.floor)), (60, 80, 110), -1)
        else:
            im[:] = (120, 180, 120); x0, y0, x1, y1 = int(.2 * W), int(.06 * H), int(.8 * W), int(.94 * H); im[y0:y1, x0:x1] = (100, 170, 100)
            for i in range(x0, x1, 80):
                for j in range(y0, y1, 80):
                    if (i // 80 + j // 80) % 2: im[j:min(j + 80, y1), i:min(i + 80, x1)] = (90, 155, 90)
        for a, b, c, d in s.walls: cv2.rectangle(im, (int(a), int(b)), (int(c), int(d)), (40, 50, 60), -1)
        t = tuple(map(int, s.tgt))
        if s.kind == 'side': cv2.circle(im, t, s.tr, (60, 60, 230), -1); cv2.circle(im, t, s.tr // 2, (240, 240, 240), -1)
        else: cv2.circle(im, t, s.tr, (30, 40, 30), 2)
        if s.drag and s.mode == 'drag': cv2.line(im, tuple(map(int, s.b)), tuple(map(int, (s.b[0] + s.u[0], s.b[1] + s.u[1]))), (255, 255, 255), 2)
        if s.mode != 'drag' and s.v is None: cv2.line(im, tuple(map(int, s.b)), (int(s.b[0] + 50 * math.cos(s.ang)), int(s.b[1] + 50 * math.sin(s.ang))), (30, 30, 30), 5); cv2.rectangle(im, (20, 60), (20 + int(100 * s.pw), 74), (0, 0, 255), -1)
        if s.mill: s.th = getattr(s, 'th', 0) + .3; mx, my = s.W * .5, s.H * .72; cv2.line(im, (int(mx - 50 * math.cos(s.th)), int(my - 50 * math.sin(s.th))), (int(mx + 50 * math.cos(s.th)), int(my + 50 * math.sin(s.th))), (170, 170, 170), 8)
        cv2.circle(im, tuple(map(int, s.b)), 9 if s.kind == 'side' else 7, (250, 250, 250), -1, cv2.LINE_AA); cv2.circle(im, tuple(map(int, s.b)), 9 if s.kind == 'side' else 7, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(im, f"Hits {s.hits}  Shots {s.shots}", (10, 30), 0, .7, (20, 20, 20), 2); return im
    def fire(s, vx, vy): s.v = (vx, vy); s.shots += 1; s.t0 = 0
    def frame(s, keys, btn, x, y):
        down = 'left' in btn
        if s.v is None:
            if s.mode == 'drag':
                if down and not s.was and (not s.grab or math.hypot(x - s.b[0], y - s.b[1]) < 22): s.drag = (x, y); s.u = (0, 0)
                if s.drag and down: a = s.b if s.absolute else s.drag; s.u = (x - a[0], y - a[1])
                if s.drag and not down:
                    d = math.hypot(*s.u); s.drag = None
                    if d > 8: k = min(d, s.cap) / d * s.gain * s.sign; s.fire(s.u[0] * k, s.u[1] * k)
            elif s.mode == 'mouse':
                s.ang = math.atan2(y - s.b[1], x - s.b[0])
                if down: s.pw = min(1, s.pw + .05)
                elif s.pw > 0: s.fire(math.cos(s.ang) * s.pw * s.cap * s.gain, math.sin(s.ang) * s.pw * s.cap * s.gain); s.pw = 0
            elif s.mode == 'keys':
                s.ang += .03 * (('ArrowDown' in keys) - ('ArrowUp' in keys) + ('ArrowRight' in keys) - ('ArrowLeft' in keys))
                if 'Space' in keys: s.pw = min(1, s.pw + .05)
                elif s.pw > 0: s.fire(math.cos(s.ang) * s.pw * s.cap * s.gain, math.sin(s.ang) * s.pw * s.cap * s.gain); s.pw = 0
        s.was = down
        if s.v is not None:
            for _ in range(12):
                dt = 1 / FPS / 12; vx, vy = s.v; bx, by = s.b
                if s.kind == 'side': vy += s.g * dt; vx += s.wind * dt
                else: k = math.exp(-s.fric * dt); vx *= k; vy *= k
                nx, ny = bx + vx * dt, by + vy * dt; r = 6
                for a, b, c, d in s.walls:
                    if a - r < nx < c + r and b - r < ny < d + r:
                        if s.kind == 'side': s.v = None; break
                        if a - r < bx < c + r: vy = -vy * s.rest; ny = by
                        else: vx = -vx * s.rest; nx = bx
                if s.v is None: break
                s.b = (nx, ny); s.v = (vx, vy)
                if math.hypot(nx - s.tgt[0], ny - s.tgt[1]) < s.tr + (4 if s.kind == 'side' else -2): s.hits += 1; s.new(); return
                if s.kind == 'side' and (ny > s.floor or not -50 < nx < s.W + 50): s.v = None; break
                if s.kind == 'top' and math.hypot(vx, vy) < 10: s.v = None; break
            if s.v is None and s.kind == 'side': s.b = s.home
V = dict(side=dict(), sidefwd=dict(sign=1, grab=False, absolute=True, gain=4), wind=dict(wind=200), lowg=dict(g=250, gain=2.5, W=800, H=500), big=dict(W=1600, H=900, gain=6),
         top=dict(kind='top', gain=1.75, grab=False), topgrab=dict(kind='top', gain=3, grab=True, fric=1.6), topmill=dict(kind='top', gain=1.75, grab=False, mill=True), topbare=dict(kind='top', gain=1.75, blocks=False),
         mouse=dict(mode='mouse', gain=2.4), keys=dict(mode='keys', gain=2.4), topmouse=dict(kind='top', mode='mouse', gain=2))
BR = dict(drag=("Launch the ball so that it hits the target. Score is hits.", "Drag the ball back with the mouse and release to shoot. A longer drag shoots harder."),
          mouse=("Launch the ball so that it hits the target. Score is hits.", "The mouse aims. Hold the left mouse button to build up power and release to shoot."),
          keys=("Launch the ball so that it hits the target. Score is hits.", "Up and down arrows change the angle. Hold Space to build up power and release to shoot."))
def run(name, secs=60, out=None, seed=0):
    from agent import Agent
    T = Toy(**V[name], seed=seed); A = Agent(); state = (frozenset(), frozenset(), T.W // 2, T.H // 2); f = 0; pend = None; prog = []; ms = []; last = {}
    while f < secs * FPS:
        if pend is not None:
            last = dict(tool=pend.tool, ok=True, error=None)
            if pend.tool != 'skip': prog = compile_action(pend, state, T.W, T.H)
        im = T.draw(); j = cv2.imencode('.jpg', im, [1, 75])[1].tobytes(); d, c = BR[T.mode] if T.kind == 'side' else (BR[T.mode][0].replace('target', 'round hole') + ' Mini golf seen from above.', BR[T.mode][1])
        t0 = time.thread_time(); pend = A.step(Observation(j, f / FPS, dict(description=d, controls=c, remaining_s=secs - f / FPS, width=T.W, height=T.H, fps=FPS, grid_frames=GRID), [], [], last), TOOLS); ms.append((time.thread_time() - t0) * 1000)
        if out:
            q = im.copy(); s = A.skill
            for x, y, cc in (s.marks() if hasattr(s, 'marks') else ()): cv2.circle(q, (int(x), int(y)), 12, cc, 2)
            cv2.putText(q, A.note[:70], (10, T.H - 12), 0, .6, (0, 0, 200), 2); cv2.imwrite(f"{out}/{name}-{f:05d}.jpg", q)
        n = A.note + ' | ' + getattr(A.skill, 'result', '')
        if __import__('os').environ.get('LOG') and n != getattr(T, 'n', '') and 'watching' not in n and 'waiting' not in n: T.n = n; sk = A.skill; print(f"  {f/FPS:5.1f} {n} hits {T.hits} curve {[round(float(q),2) for q in getattr(sk,'curve',())]} turn {[round(q,2) for q in getattr(sk,'turn',[])[-3:]]} acc {[tuple(np.round(q)) for q in getattr(sk,'acc',[])[-2:]]} k {[round(q,2) for q in getattr(sk,'drags',[])[-3:]]} T {[(round(w,2),int(p.x),int(p.y),int(p.r),p.flat) for w,p in sk.targets[:4]] if hasattr(sk,"targets") else 0} G {[(int(p.r),p.flat,p.col) for p in getattr(sk,"good",())]} B {[(int(p.r),p.flat,p.col) for p in getattr(sk,"bad",())]} path {len(getattr(sk,'path',()))} at {tuple(int(q) for q in getattr(sk,'at',()))} lag {getattr(sk,"lag",0)} nud {[int(q) for q in getattr(sk,"nudge",(0,0))]} blk {len(getattr(sk,'blocked',()))} any {getattr(sk,'anywhere',0)}")
        for i in range(GRID):
            state = prog.pop(0) if prog else state; T.frame(state[0], state[1], state[2], state[3])
        f += GRID
    ms.sort(); print(f"{name:9} seed {seed} hits {T.hits:3} shots {T.shots:3}  ms p50 {ms[len(ms)//2]:.0f} p95 {ms[int(len(ms)*.95)]:.0f} max {ms[-1]:.0f}", flush=True); return T.hits
if __name__ == '__main__':
    names = list(V) if sys.argv[1] == 'all' else sys.argv[1].split(',')
    for n in names:
        for sd in ([0, 1] if len(sys.argv) < 5 else [int(sys.argv[4])]): run(n, float(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != '-' else None, sd)
