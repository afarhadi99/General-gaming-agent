"""One button and something of ours that answers to it: who is it, how does it move, and what will it run into?

    Answer   which thing on the screen changes its way when we press, on which axis, and by what rule. A handful of rules cover flapping, jumping, thrust,
             turning gravity over, turning round and lifts. Each is a straight-line fit over what was seen between presses, and the one that fits best counts
    Ahead    what will be where in the next second: scenery slides on as it did, separate things keep their speed. Which colours hurt, carry
             or pay is learned from what we touched when we died, stood still or won
    plan     tries out many ways to press in the second to come and takes the one that touches the least harm"""
import functools
import cv2, numpy as np
SLOT = .05

def waves(rule, held, edge, flips=0): return _waves(rule, tuple(map(bool, held)), tuple(map(bool, edge)), flips).copy()
@functools.lru_cache(4000)
def _waves(rule, held, edge, flips):
    """How each unknown of a rule moves us, slot by slot, from rest: columns are press, falling free, falling while held, and the speed we came with. The path is a weighted sum of them."""
    n = len(held); v = np.zeros(4); y = np.zeros(4); v[3] = 1.0; out = np.zeros((n + 1, 4)); s = -1.0 if flips % 2 else 1.0
    if rule == "glide": v[3] = 0
    if rule == "turn": v[:] = (s, 0, 0, 0)
    for i in range(n):
        if edge[i]:
            if rule == "set": v[:] = (1, 0, 0, 0)
            elif rule == "add": v[0] += 1
            elif rule in ("flip", "turn", "kick"): s = -s
            if rule == "kick": v[:] = (s, 0, 0, 0)
        if rule == "glide": v[:] = (held[i], not held[i], 0, 0)
        elif rule == "turn": v[:] = (s, 0, 0, 0)
        elif rule in ("flip", "kick"): a = np.array([0, s, 0, 0]) * SLOT; y += a * SLOT / 2; v += a
        else: a = np.array([0, 1, 0, 0] if not held[i] or rule == "add" else [0, 0, 1, 0]) * SLOT; y += a * SLOT / 2; v += a
        y = y + v * SLOT; out[i + 1] = y
    return out

RULES = ("set", "add", "thrust", "flip", "glide", "turn", "hop", "kick")
class Patches:
    """Small moving pieces of the picture, each followed by its look. Needs no plain background."""
    MOST = 7
    def __init__(s, eye): s.e = eye; s.all = {}; s.n = 0; s.old = []; s.marks = []
    def small(s):
        e = s.e; s.k = e.img.shape[1] / 240; s.img = cv2.resize(e.img, (240, round(e.img.shape[0] / s.k)), interpolation=cv2.INTER_AREA) if s.k > 1 else e.img; s.k *= e.k; return s.img
    def match(s, look, box):
        h, w = look.shape[:2]; H, W = s.img.shape[:2]; x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(W, int(box[2])), min(H, int(box[3]))
        if x1 - x0 < w or y1 - y0 < h: return None
        _, v, _, at = cv2.minMaxLoc(cv2.matchTemplate(s.img[y0:y1, x0:x1], look, cv2.TM_CCOEFF_NORMED)); return v, x0 + at[0] + w / 2, y0 + at[1] + h / 2
    def follow(s, only=None):
        """Finds every patch again, near where it was heading."""
        e = s.e; H, W = s.small().shape[:2]; t = e.t
        for i, q in list(s.all.items()):
            if only is not None and i != only: continue
            dt = min(.4, t - q["t"]); h, w = q["look"].shape[:2]; x, y = q["x"] + q["vx"] * dt, q["y"] + q["vy"] * dt; far = (.06 + .4 * dt) * H; best = None
            for look in (q["look"], q["last"]):
                m = s.match(look, (x - .7 * far - w / 2, y - far - h / 2, x + .7 * far + w / 2 + 1, y + far + h / 2 + 1))
                if m and (best is None or m[0] > best[0]): best = m
            if best and best[0] > .62:
                v, x, y = best; d = max(.05, t - q["t"]); q["vx"], q["vy"] = (x - q["x"]) / d, (y - q["y"]) / d; q["still"] = 0 if abs(x - q["x"]) + abs(y - q["y"]) > 1.2 else q["still"] + 1; q["x"], q["y"], q["t"] = x, y, t; q["age"] += 1
                a, b = int(round(y - h / 2)), int(round(x - w / 2))
                if v > .75 and a >= 0 and b >= 0 and a + h <= H and b + w <= W: q["last"] = s.img[a:a + h, b:b + w].copy()
            elif t - q["t"] > .5: s.drop(i)
            if i in s.all and (q["still"] > 6 or not .02 * W < q["x"] < .98 * W) and only is None: s.drop(i)
    def drop(s, i): s.old.append((i, s.all.pop(i)))
    def spawn(s):
        """New patches where something small moves that nobody follows yet."""
        e = s.e; H, W = s.img.shape[:2]; new = [b for b in e.movers() if .012 * e.H < b.h < .3 * e.H and b.w < .25 * e.W]; col = lambda b: sum(abs(b.x - x) < .03 * e.W and abs(b.y - y) > .03 * e.H for _, x, y in s.marks) - sum(abs(b.x - x) > .03 * e.W and abs(b.y - y) < .015 * e.H for _, x, y in s.marks)
        new.sort(key=lambda b: -col(b)); room = 2                                                          # we mostly go up and down in one column, while scenery slides along its rows
        good = [col(b) > 1 for b in new]; s.marks = [m for m in s.marks if m[0] > e.t - 2.5] + [(e.t, b.x, b.y) for b in new[:12]]
        for b, fine in zip(new, good):
            if len(s.all) >= s.MOST:
                if not fine or not room: break
                old = [i for i, q in s.all.items() if q["age"] > 4 or q["still"] > 1]
                if not old: break
                s.drop(min(old, key=lambda i: np.ptp([z[2] for z in s.all[i]["P"][-9:]] or [0]))); room -= 1
            w, h, x, y = b.w / s.k, b.h / s.k, b.x / s.k, b.y / s.k
            if not (3 <= w < .2 * W and 3 <= h < .25 * H) or b.area < .25 * b.w * b.h or not .04 * W < x < .9 * W: continue
            if any(abs(q["x"] - x) < .6 * (q["look"].shape[1] + w) and abs(q["y"] - y) < .6 * (q["look"].shape[0] + h) for q in s.all.values()): continue
            a, c = max(0, int(y - h / 2 - 1)), max(0, int(x - w / 2 - 1)); look = s.img[a:int(y + h / 2 + 2), c:int(x + w / 2 + 2)]
            if min(look.shape[:2]) < 4 or look.std(axis=(0, 1)).max() < 14: continue
            s.n += 1; s.all[s.n] = {"look": look.copy(), "last": look.copy(), "x": c + look.shape[1] / 2, "y": a + look.shape[0] / 2, "vx": 0.0, "vy": 0.0, "t": e.t, "age": 0, "still": 0, "P": []}

class Answer:
    """Follows small things for a while and asks whether our presses explain their way better than coasting does."""
    LONG = 5                                          # pictures in one stretch
    def __init__(s, eye): s.e = eye; s.patches = Patches(eye); s.held = {}; s.sorts = []; s.book = []; s.todo = []; s.banned = set(); s.me = None; s.pos = None; s.rule = None; s.n = 0; s.seen = -9.0; s.blob = None; s.looks = []; s.rest = 0; s.level = None
    def slot(s, t): return int(round(t / SLOT))
    def press(s, t, on):
        """Slots of 50 ms that start at t: was the button down?"""
        for i, q in enumerate(on): s.held[s.slot(t) + i] = bool(q)
        if len(s.held) > 600: s.held = {k: v for k, v in s.held.items() if k > s.slot(t) - 400}
    def presses(s, a, b): h = [s.held.get(i, False) for i in range(a, b)]; return h, [q and not (h[i - 1] if i else s.held.get(a - 1, False)) for i, q in enumerate(h)]
    def sort_of(s, q):
        """Patches that look alike are the same sort of thing, also in the next life."""
        look = q["look"]; h, w = look.shape[:2]
        for i, o in enumerate(s.sorts):
            a, b = o.shape[:2]
            if not (.6 < w / b < 1.67 and .6 < h / a < 1.67): continue
            big, small = (o, look) if a * b >= h * w else (look, o); small = small[:big.shape[0], :big.shape[1]]
            if cv2.minMaxLoc(cv2.matchTemplate(big, small, cv2.TM_CCOEFF_NORMED))[1] > .72 and np.abs(o.mean((0, 1)) - look.mean((0, 1))).max() < 45: return i
        if len(s.sorts) < 60: s.sorts.append(look.copy()); s.book.append({})
        return len(s.sorts) - 1
    def look(s):
        """Once for every picture."""
        e = s.e; k = s.slot(e.t); s.n += 1; p = s.patches; sure = s.rule is not None and s.me in p.all and s.rule[0] > 2.5; p.follow(s.me if sure else None)
        for i, q in p.old: s.enter(q)
        p.old = []
        for i, q in p.all.items():
            if q["t"] == e.t: q["P"] = q["P"][-40:] + [(k, q["x"] * p.k, q["y"] * p.k)]
            if "sort" not in q and q["age"] > 1: q["sort"] = s.sort_of(q)
        if not sure: p.spawn()
        full = [q for q in p.all.values() if len(q["P"]) >= s.LONG and q["P"][-1][0] - q.get("done", 0) >= 4 * (s.LONG + 1)]
        for q in full[:3]: s.enter(q)
        s.study()
        if s.n % 3 == 0: s.judge()
        s.where()
    def enter(s, q):
        """Adds what is new of one path to the book of its sort of thing."""
        P = [z for z in q["P"] if z[0] >= q.get("done", 0)]
        if "sort" not in q: return
        for i in range(0, len(P) - 3, 2):
            z = P[i:i + s.LONG]
            if len(z) < s.LONG - 1: break
            q["done"] = P[i + 2][0]; s.todo.append((z, q["sort"]))
        s.todo = s.todo[-70:]
    def study(s, most=9):
        """Works through the stretches that wait, a fixed number for every picture."""
        now, s.todo = s.todo[:most], s.todo[most:]
        for z, sort in now:
            h, d = s.presses(z[0][0], z[-1][0]); at = np.array([p[0] - z[0][0] for p in z])
            for ax in (0, 1):
                y = np.array([p[1 + ax] for p in z]) / s.e.H
                if np.ptp(y) < .006: continue
                B = s.book[sort].setdefault(ax, {"rows": [], "fit": None, "new": False}); B["rows"] = B["rows"][-29:] + [s.row(y, h, d, at)]; B["new"] = True
    def row(s, y, h, d, at):
        """One stretch, with everything that does not depend on the other stretches worked out once."""
        out = {"pressed": any(d) or any(h) and not all(h)}; X = np.vander(at * SLOT, 2 if len(at) < 6 else 3); c = np.linalg.lstsq(X, y, rcond=None)[0]; out["plain"] = float(np.sqrt(((y - X @ c) ** 2).mean()))
        for rule in RULES:
            hh, dd, keep = h, d, np.ones(len(at), bool); still = np.r_[False, np.abs(np.diff(y)) < .005]
            if rule == "hop":                                                   # only a press while we stand counts, and only until we stand again
                go = next((j for j in range(len(d)) if d[j] and still[max(0, np.searchsorted(at, j, "right") - 1)]), None)
                if go is None: continue
                a = int(np.searchsorted(at, go, "right") - 1); z = next((b for b in range(a + 2, len(at)) if still[b] or y[b] > y[a] + .02), len(at)); keep = (np.arange(len(at)) >= a) & (np.arange(len(at)) < z)
                if keep.sum() < 4 or y[keep].min() > y[a] - .02: continue
                dd = [j == go for j in range(len(d))]
            w = waves("set" if rule == "hop" else rule, hh, dd, 0)
            if rule == "hop": w[:go + 1] = 0
            w = w[at][keep]; yy = y[keep]; own = np.c_[np.ones(len(yy)), w[:, 3]] if rule not in ("glide", "turn", "hop", "kick") else np.ones((len(yy), 1)); own = own[:, np.abs(own).max(0) > 1e-9]; Q = np.linalg.qr(own)[0]; M = w[:, :3] - Q @ (Q.T @ w[:, :3]); z = yy - Q @ (Q.T @ yy)
            if rule in ("flip", "turn", "kick") and (M[:, 1 if rule == "flip" else 0] @ z) < 0: M = -M      # we don't know which way up we started
            out[rule] = (M, z, M.T @ M, M.T @ z)
        return out
    def fit(s, rows, rule):
        """Least squares over all stretches, then once more without the third that fits worst: there we may have bumped into something."""
        R = [(*r[rule], r["plain"]) for r in rows if rule in r]
        if len(R) < 3: return None
        for _ in (0, 1): p = np.linalg.solve(sum(r[2] for r in R) + np.eye(3) * 1e-5, sum(r[3] for r in R)); miss = np.array([np.sqrt(((r[1] - r[0] @ p) ** 2).mean()) for r in R]); R = [R[i] for i in np.argsort(miss)[:max(3, int(np.ceil(len(R) * .67)))]]
        return p, float(np.sqrt((miss ** 2).mean())), float(np.sqrt(np.mean([r[4] ** 2 for r in R])))
    def judge(s):
        """The thing whose way our presses explain best is us."""
        best = None; todo = 3
        for i, book in enumerate(s.book):
            for ax, B in book.items():
                rows = [r for r in B["rows"] if r["pressed"]]
                if len(rows) < 3: continue
                if B["new"] and todo:
                    todo -= 1; B["new"] = False; got = []
                    for rule in RULES:
                        if (i, ax, rule) in s.banned: continue
                        f = s.fit(rows, rule)
                        if f is None: continue
                        p, m, plain = f; force = {"set": -p[0], "add": -p[0], "hop": -p[0], "thrust": abs(p[1] - p[2]) / 2, "glide": 2 * abs(p[0] - p[1]), "flip": abs(p[1]) / 3, "turn": abs(p[0]), "kick": abs(p[0])}[rule]
                        if ax == 0 and rule in ("set", "add"): force = abs(force)
                        if force < .12: continue                                 # too weak to matter
                        got.append(((plain + .002) / (m + .002) / (1.25 if rule in ("add", "thrust", "hop", "flip", "turn", "kick") else 1) / (1.3 if ax == 0 else 1) * min(1, len(rows) / 7), rule, p, m))
                    B["fit"] = max(got, key=lambda q: q[0]) if got else None
                if not B["fit"]: continue
                gain, rule, p, m = B["fit"]
                if gain > 1.7 and m < .02 and (best is None or gain > best[0]): best = (gain, i, ax, rule, p, m)
        if best and (s.rule is None or best[1] == s.rule[1] or best[0] > 1.3 * s.rule[0]): s.rule = best
    def where(s):
        """Finds us in this picture: the patch we followed, one of our sort, or a place that looks like us."""
        from vision import Blob
        e, p = s.e, s.patches; old = s.blob; s.blob = None
        if not s.rule: return
        if s.trace and e.t - s.seen > 1.2 or s.kept != s.rule[1:4]: s.fair = [0.0, 0.0, 0] if s.kept != s.rule[1:4] else s.fair; s.trace = []; s.kept = s.rule[1:4]; s.v = None
        guess = s.foresee() if s.trace else None; q = p.all.get(s.me); ok = lambda z: z["t"] == e.t and z.get("sort") == s.rule[1] and (guess is None or abs(z["y"] * p.k - guess[1]) + abs(z["x"] * p.k - guess[0]) < .25 * e.H)
        if q is None or q["t"] < e.t or q.get("sort") != s.rule[1]:
            mine = [i for i, z in p.all.items() if ok(z)]; s.me = min(mine, key=lambda i: abs(p.all[i]["x"] * p.k - guess[0]) + abs(p.all[i]["y"] * p.k - guess[1]) if guess else 0) if mine else None; q = p.all.get(s.me); best = None
            if q is None:
                H, W = p.img.shape[:2]
                for look in [*s.looks[-4:], s.sorts[s.rule[1]]]:
                    h, w = look.shape[:2]; m = p.match(look, (guess[0] / p.k - .8 * w - 6, guess[1] / p.k - .12 * H - h / 2, guess[0] / p.k + .8 * w + 6, guess[1] / p.k + .12 * H + h / 2) if guess else (s.pos[0] / p.k - .15 * W if s.pos else 0, 0, s.pos[0] / p.k + .15 * W if s.pos else W, H))
                    if m and (best is None or m[0] > best[0][0]): best = m, look
                if best and best[0][0] > (.55 if guess else .7): m, look = best; p.n += 1; s.me = p.n; q = p.all[p.n] = {"look": look, "last": look, "x": m[1], "y": m[2], "vx": 0.0, "vy": 0.0, "t": e.t, "age": 0, "still": 0, "P": [(s.slot(e.t), m[1] * p.k, m[2] * p.k)], "sort": s.rule[1]}
        if q is None:
            if guess and e.t - s.seen < .7: s.blob = b = Blob(guess[0], guess[1], *s.size, s.size[0] * s.size[1], (0, 0, 0)); b.id = -1; b.age = 1; s.v = guess[2]; s.rest = 0      # out of sight for a moment: trust the rule
            return
        if guess and len(s.trace) > 1 and s.slot(e.t) - s.trace[-1][0] == 4 and s.trace[-1][0] - s.trace[-2][0] == 4 and any(s.presses(s.slot(e.t) - 6, s.slot(e.t))[1]): s.check(q, guess, p.k)
        if not s.rule: return
        h, w = q["last"].shape[:2]; s.blob = b = Blob(q["x"] * p.k, q["y"] * p.k, w * p.k, h * p.k, w * h * p.k ** 2, tuple(int(v) for v in q["last"][h // 2, w // 2])); b.id = -1; b.age = q["age"]; s.size = (b.w, b.h)
        if s.n % 4 == 0 and all(z.shape != q["last"].shape or np.abs(z.astype(int) - q["last"]).mean() > 12 for z in s.looks): s.looks = s.looks[-5:] + [q["last"]]                      # we turn and flap our wings: keep several looks
        still = old is not None and abs(old.y - b.y) < .005 * e.H; s.rest = s.rest + 1 if still else 0; s.pos = (b.x, b.y); s.seen = e.t; s.trace = s.trace[-5:] + [(s.slot(e.t), b.x, b.y)]
        if s.rest: s.level = b.y / e.H
        s.v = s.speed()
    def check(s, q, guess, k):
        """After a press: did the rule foresee this better than going on as before would have? If it keeps failing, it was chance."""
        ax = s.rule[2]; now = (q["x"], q["y"])[ax] * k; a, b = s.trace[-2][1 + ax], s.trace[-1][1 + ax]; small = .01 * s.e.H
        s.fair = [.9 * s.fair[0] + min(abs(now - guess[ax]), .2 * s.e.H) + small, .9 * s.fair[1] + min(abs(now - 2 * b + a), .2 * s.e.H) + small, s.fair[2] + 1]
        if s.fair[2] > 7 and s.fair[0] > .95 * s.fair[1]: s.banned.add((s.rule[1], ax, s.rule[3])); s.book[s.rule[1]][ax]["fit"] = None; s.rule = None; s.trace = []; s.fair = [0.0, 0.0, 0]
    fair = [0.0, 0.0, 0]
    trace, kept, v, size = [], None, None, (0, 0)
    def foresee(s):
        """Where the rule says we are now, and how fast, from where we were last seen."""
        k, x, y = s.trace[-1]; n = s.slot(s.e.t) - k; v = s.v or [0.0, 0.0]; ax = s.rule[2]
        if n <= 0: return x, y, v
        P = s.paths_of(np.array([s.presses(k, k + n)[0]], bool), s.held.get(k - 1, False), v[ax], True)[0]; go = [v[0] * n * SLOT, v[1] * n * SLOT]; go[ax] = P[-1]; u = list(v); u[ax] = float((P[-1] - (P[-2] if n > 1 else 0)) / SLOT); return x + go[0] * s.e.H, y + go[1] * s.e.H, u
    def speed(s):
        """Our speed now on both axes, in screen heights a second, from the last few sightings and the rule."""
        g, i, ax, rule, p, _ = s.rule; P = [q for q in s.trace[-4:] if q[0] > s.trace[-1][0] - 20]; H = s.e.H; v = [0.0, 0.0]
        for a in (0, 1):
            y = np.array([q[1 + a] for q in P]) / H; at = [q[0] - P[0][0] for q in P]
            if len(P) < 2: continue
            if a != ax: v[a] = float(np.median(np.diff(y) / np.maximum(1, np.diff(at)) / SLOT)); continue
            
            if rule in ("flip", "turn", "kick"): s.way = float(np.sign(np.diff(y)[-1]) or getattr(s, "way", 1))
            if rule == "turn": v[a] = abs(p[0]) * s.way; continue
            if rule == "hop" and s.rest: continue
            if rule in ("flip", "kick"):                                         # the way we fall now: from the last turn on
                h, d = s.presses(P[-1][0] - 4, P[-1][0]); v[a] = float(np.diff(y)[-1] / SLOT / max(1, at[-1] - at[-2])); s.way = float(np.sign(np.diff(y)[-1])) if not any(d) and abs(np.diff(y)[-1]) > .01 else s.side(); continue
            h, d = s.presses(P[0][0], P[-1][0]); w = waves("set" if rule == "hop" else rule, h, d); f = y - w[at][:, :3] @ p; X = np.c_[np.ones(len(at)), w[at][:, 3]]
            c = np.linalg.lstsq(X, f, rcond=None)[0] if rule not in ("glide", "turn") else (0, 0); u = waves("set" if rule == "hop" else rule, h + [False], d + [False]); u = (u[-1] - u[-2]) / SLOT; v[a] = float(u[:3] @ p + u[3] * c[1])
        return v
    turned = None
    def side(s):
        """Which way gravity points for us, kept up with our own presses when the picture does not tell."""
        P = s.trace; h, d = s.presses(P[-2][0] if len(P) > 1 else P[-1][0] - 4, P[-1][0]); return getattr(s, "way", 1.0) * (-1) ** sum(d)
    def paths_of(s, on, before, v0, alone=False):
        """Where many ways to press lead. on: (ways, slots) of pressed or not; before: was it down just before. Returns our offset on the axis that answers, in screen heights, after each slot."""
        g, i, ax, rule, p, _ = s.rule; n, T = on.shape; y = np.zeros(n); v = np.full(n, float(v0)); up = np.full(n, not s.rest or s.level is None); out = np.zeros((n, T)); was = np.full(n, before); sg = np.full(n, 1.0)
        if rule in ("flip", "kick"): sg[:] = getattr(s, "way", 1) * np.sign(p[1] or 1)
        for j in range(T):
            h = on[:, j]; edge = h & ~was; was = h
            if rule == "hop": edge &= ~up; up |= edge; v = np.where(edge, p[0], v)
            if rule == "set": v = np.where(edge, p[0], v)
            elif rule == "add": v = v + edge * p[0]
            if rule == "glide": v = np.where(h, p[0], p[1]); y = y + v * SLOT
            elif rule == "turn": v = np.where(edge, -v, v); y = y + v * SLOT
            elif rule in ("flip", "kick"): sg = np.where(edge, -sg, sg); v = np.where(edge, sg * abs(p[0]), v) if rule == "kick" else v; a = sg * p[1]; y = y + v * SLOT + a * SLOT ** 2 / 2; v = v + a * SLOT
            else: a = np.where(h & (rule != "add"), p[2], p[1]); y = y + v * SLOT + a * SLOT ** 2 / 2; v = v + a * SLOT
            if rule == "hop": y = np.where(up, y, 0); v = np.where(up, v, 0); low = s.level - s.trace[-1][2] / s.e.H if s.level is not None else 9; land = up & (y > low) & (v > 0); y = np.where(land, low, y); v = np.where(land, 0, v); up &= ~land
            out[:, j] = y
        return out

class Ahead:
    """What is where in the next second, on a coarse grid, and what touching it means."""
    seek = False                                      # go for moving things that never hurt us, instead of keeping clear of all
    W, H, STEP, T = 120, 120, 2, 14                     # grid, slots in a step, steps ahead
    def __init__(s, eye, answer): s.e, s.me = eye, answer; s.old = None; s.scroll = (0.0, 0.0); s.votes = []; s.touch = {}; s.recent = []; s.risk = 0.0; s.colors = []; s.lo = None
    def color(s, c):
        c = [int(v) for v in c]
        for i, q in enumerate(s.colors):
            if abs(q[0] - c[0]) + abs(q[1] - c[1]) + abs(q[2] - c[2]) < 90: return i
        if len(s.colors) < 24: s.colors.append(tuple(int(v) for v in c)); return len(s.colors) - 1
        return min(range(len(s.colors)), key=lambda i: sum(abs(s.colors[i][j] - c[j]) for j in range(3)))
    def look(s):
        e = s.e; fg = e.background(); s.small = cv2.resize(e.img, (s.W, s.H), interpolation=cv2.INTER_NEAREST); share = cv2.resize(fg.astype(np.float32), (s.W, s.H), interpolation=cv2.INTER_AREA); s.fg = share > .3
        b = s.me.blob if s.me.rule else None; kx, ky = s.W / e.W, s.H / e.H; g = s.fg.copy()
        if b: g[max(0, int(b.top * ky) - 1):int(b.bottom * ky) + 2, max(0, int(b.left * kx) - 1):int(b.right * kx) + 2] = False
        s.solid = g; f = cv2.resize(fg.astype(np.float32), (240, 60), interpolation=cv2.INTER_AREA)
        if s.old is not None and .1 < e.dt < .5 and e.change < .5:                                             # by how much did the scenery slide?
            a, c = s.old, f; best = (0, 0.0, 0.0); base = float((a * c).sum())
            still = float(np.abs(a - c).sum())
            if still > 20:
                for d in range(-60, 61):
                    x, y = (a[:, max(0, -d):240 - max(0, d)], c[:, max(0, d):240 - max(0, -d)]); m = still / 240 * (240 - abs(d)) - float(np.abs(x - y).sum())
                    if m > best[0] * 1.05 + .5: best = (m, d / 240 / e.dt, 0.0)
                for d in range(-20, 21):
                    x, y = (a[max(0, -d):60 - max(0, d)], c[max(0, d):60 - max(0, -d)]); m = still / 60 * (60 - abs(d)) - float(np.abs(x - y).sum())
                    if m > best[0] * 1.15 + .5: best = (m, 0.0, d / 60 / e.dt)
                s.votes = s.votes[-6:] + [best[1:]]; s.scroll = tuple(float(np.median([v[i] for v in s.votes])) for i in (0, 1))
        s.old = f
        if b:
            y0, y1, x0, x1 = int(b.top * ky), int(b.bottom * ky) + 1, int(b.left * kx), int(b.right * kx) + 1; box = (slice(max(0, y0 - 1), y1 + 1), slice(max(0, x0 - 1), x1 + 1)); m = s.solid[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2]; px = s.small[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2][m]
            near = {s.color(c) for c in px[::3]}; s.recent = [q for q in s.recent if q[0] > e.t - 1.2] + [(e.t, near, (b.x / e.W, b.y / e.H))]
            for c in near: q = s.touch.setdefault(c, [0.0, 0.0, 0.0]); q[0] += 1
            s.lo = (b.y / e.H, b.y / e.H) if s.lo is None else (min(s.lo[0], b.y / e.H), max(s.lo[1], b.y / e.H))
    def died(s, t):
        for c in {c for u, near, _ in s.recent[-3:] for c in near}: s.touch.setdefault(c, [0.0, 0.0, 0.0])[1] += 1
        s.recent = []
    def won(s, t):
        for c in {c for u, near, _ in s.recent[-3:] for c in near}: s.touch.setdefault(c, [0.0, 0.0, 0.0])[2] += 1
    def harm(s, i): n, d, w = s.touch.get(i, (0, 0, 0)); return max(-.3, min(1.0, (1.5 * d + .6 - .5 * w) / (.5 * n + 1.5 * d + 1.0)))
    def cost(s):
        """How bad each cell of the grid is at each step ahead, counted from when this reply lands."""
        e = s.e; kx, ky = s.W / e.W, s.H / e.H; g = s.solid.copy(); moving = []
        for b in e.tracks:
            m = s.me.blob
            if m is not None and abs(b.x - m.x) < .6 * (b.w + m.w) and abs(b.y - m.y) < .6 * (b.h + m.h) and b.w < 3 * m.w and b.h < 3 * m.h: g[max(0, int(b.top * ky)):int(b.bottom * ky) + 1, max(0, int(b.left * kx)):int(b.right * kx) + 1] = False; continue      # that is us
            if b.age < 2 or b.area < .45 * b.w * b.h or b.w > .3 * e.W or b.h > .3 * e.H: continue             # a frame or a row of things is not one thing
            vx, vy = b.vx / e.W, b.vy / e.H
            if abs(vx - s.scroll[0]) + abs(vy - s.scroll[1]) > .06 and abs(vx) + abs(vy) < 3: g[max(0, int(b.top * ky)):int(b.bottom * ky) + 1, max(0, int(b.left * kx)):int(b.right * kx) + 1] = False; i = s.color(b.color); moving.append((b, vx, vy, -.6 if s.seek and not s.touch.get(i, (0, 0))[1] else s.harm(i)))
        ys, xs = np.nonzero(g); val = np.zeros(g.shape, np.float32); C = np.zeros((s.T, s.H, s.W), np.float32)
        if len(ys):
            q = (s.small[ys, xs] >> 5).astype(int); code = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]; u, first, inv = np.unique(code, return_index=True, return_inverse=True); h = np.array([s.harm(s.color(s.small[ys[i], xs[i]])) for i in first[:40]] + [.5] * max(0, len(u) - 40)); val[ys, xs] = h[inv.ravel()]
        for j in range(s.T):
            dt = .2 + (j + 1) * s.STEP * SLOT; dx, dy = int(round(s.scroll[0] * dt * s.W)), int(round(s.scroll[1] * dt * s.H)); a = C[j]
            if abs(dx) < s.W and abs(dy) < s.H: a[max(0, dy):s.H + min(0, dy), max(0, dx):s.W + min(0, dx)] = val[max(0, -dy):s.H - max(0, dy), max(0, -dx):s.W - max(0, dx)]
            for b, vx, vy, h in moving[:30]:
                x, y = (b.x / e.W + vx * dt) * s.W, (b.y / e.H + vy * dt) * s.H; rx, ry = b.w * kx / 2, b.h * ky / 2; a[max(0, int(y - ry)):max(0, int(y + ry) + 1), max(0, int(x - rx)):max(0, int(x + rx) + 1)] = h
        return C

def ways(T, rng):
    """Ways to press in the slots ahead: nothing, all the time, one or two presses of different lengths at different moments."""
    W = [np.zeros(T, bool), np.ones(T, bool)]
    def add(*spans):
        q = np.zeros(T, bool)
        for a, n in spans: q[a:a + n] = True
        W.append(q)
    for a in range(T - 2):
        for n in (2, 5, 12): add((a, n))
        for g in range(4, 21, 2):
            add((a, 2), (a + g, 2)); add(*[(z, 2) for z in range(a, T, g)])
            if a % 2 == 0: add((a, 5), (a + 5 + g, 5)); add((a, 2), (a + g, 2), (a + 2 * g + 3, 2)); add((a, 2), (a + g, 2), (a + max(4, 2 * g - 4), 2))
    for g in (4, 8, 12): add((0, g)); add((g, T))
    W = list({q.tobytes(): q for q in W}.values())
    return np.array(W)
WAYS = {}
def plan(me, ahead, down, rng):
    """The next four slots, or None if we cannot find ourselves."""
    if not me.rule or me.blob is None: return None
    e = me.e; ax = me.rule[2]; T = ahead.T * ahead.STEP; on = WAYS[T] if T in WAYS else WAYS.setdefault(T, ways(T, rng)); v = me.v or [0.0, 0.0]; h, d = me.presses(me.slot(e.t), me.slot(e.t) + 4); H, W = e.H, e.W
    # what is already decided: the slots until this reply lands
    lead = np.zeros((len(on), 4), bool); lead[:] = np.array(h, bool); full = np.concatenate([lead, on], 1); P = me.paths_of(full, me.held.get(me.slot(e.t) - 1, False), v[ax])[:, 4:]
    at = np.arange(ahead.STEP - 1, T, ahead.STEP); C = ahead.cost(); b = me.blob; t = (at + 1) * SLOT + .2
    y = b.y / H + (P[:, at] if ax == 1 else v[1] * t[None] + np.zeros((len(on), 1))); x = b.x / W + (P[:, at] * H / W if ax == 0 else v[0] * H / W * t[None] * (abs(v[0]) > .1) + np.zeros((len(on), 1)))
    rx, ry = max(1, b.w / W * ahead.W / 2), max(1, b.h / H * ahead.H / 2); K = np.ones((2 * int(np.ceil(ry)) + 1, 2 * int(np.ceil(rx)) + 1), np.uint8); D = np.stack([cv2.dilate(c, K) for c in C]); wide = np.stack([cv2.blur(cv2.dilate(c, K), (5, 11)) for c in C])
    X = np.clip((x * ahead.W).astype(int), 0, ahead.W - 1); Y = np.clip((y * ahead.H).astype(int), 0, ahead.H - 1); J = np.arange(len(at))[None]; fade = .95 ** np.arange(len(at)); hit = 1.5 * np.maximum(0, D[J, Y, X]) ** 1.7; near = np.maximum(0, wide[J, Y, X]); good = np.stack([cv2.dilate(np.maximum(0, -c), K) for c in C])[J, Y, X] if ahead.seek or C.min() < 0 else 0
    out = np.clip(np.maximum(.02 - y, y - .98) * 30, 0, 1) if ax == 1 else 0 * y; edge = ((y - .5) ** 2) if ax == 1 else ((x - .5) ** 2); c = ((hit - .8 * good + 1.0 * out + .3 * near) * fade).sum(1) + .25 * edge.mean(1) + .004 * (np.diff(full.astype(int), axis=1) > 0).sum(1)
    i = int(np.argmin(c)); ahead.risk = float(c[i]); return [bool(q) for q in on[i][:4]]
