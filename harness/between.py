"""Following one small thing through the pictures drawn between two decisions.

At five pictures a second a ball that bounces between two of them leaves us guessing. With the pictures in between (Eye.between) we see on
which side of the bounce each one lies, and the last straight piece of its path gives its direction at once."""
import itertools, math
import cv2, numpy as np

def straight(P, tol, most=12):
    """The longest straight, steady piece at the end of a path of (time, x, y): (points, x, y, vx, vy), with the place at the last time."""
    best = None
    for n in range(2, min(most, len(P)) + 1):
        T = [p[0] - P[-1][0] for p in P[-n:]]; m = sum(T) / n; q = sum((t - m) ** 2 for t in T)
        if q <= 0: break
        fit = []
        for k in (1, 2):
            X = [p[k] for p in P[-n:]]; u = sum(X) / n; v = sum((t - m) * (x - u) for t, x in zip(T, X)) / q; fit.append((u - v * m, v, max(abs(u + v * (t - m) - x) for t, x in zip(T, X))))
        if max(f[2] for f in fit) > tol: break
        best = (n, fit[0][0], fit[1][0], fit[0][1], fit[1][1])
    return best

def chain(a, sets, b, speed):
    """One place from each set, or none, so that the steps from a to b are the most alike a steady speed. a and b: (time, x, y)."""
    best = (1e9, [])
    for pick in itertools.product(*[[None] + s[:3] for s in sets]):
        path = [a] + [p for p in pick if p] + [b]; cost = 6.0 * sum(p is None for p in pick)
        for p, q in zip(path, path[1:]):
            far, want = math.hypot(q[1] - p[1], q[2] - p[2]), speed * (q[0] - p[0]); cost += max(0, far - want) * 1.5 + max(0, want - far) * .5 if far < 1.5 * want + 5 else 1e3
        if cost < best[0]: best = (cost, path[1:-1])
    return best[1] if best[0] < 1e3 else []

def spots(img, back, box, size, color, hide=()):
    """Things of about this size and colour that are not in the still picture, inside box (x0, y0, x1, y1): their middles.
    hide: boxes in the same coordinates to leave out, such as a paddle."""
    H, W = img.shape[:2]; x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(W, int(box[2]) + 1), min(H, int(box[3]) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3: return []
    im = img[y0:y1, x0:x1]; a, b, c = cv2.split(cv2.absdiff(im, back[y0:y1, x0:x1])); m = cv2.compare(cv2.max(cv2.max(a, b), c), 28, cv2.CMP_GT)
    m = cv2.bitwise_and(m, cv2.inRange(im, tuple(v - 95 for v in color), tuple(v + 95 for v in color)))
    for u0, v0, u1, v1 in hide: m[max(0, int(v0) - y0):max(0, int(v1) - y0), max(0, int(u0) - x0):max(0, int(u1) - x0)] = 0
    n, _, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    good = [(abs((w + h) / 2 - size), cx + x0 + .5, cy + y0 + .5) for (x, y, w, h, area), (cx, cy) in zip(st[1:].tolist(), ce[1:].tolist()) if area >= 6 and .45 * size < (w + h) / 2 < 1.7 * size and .4 < w / h < 2.5]
    return [g[1:] for g in sorted(good)]
