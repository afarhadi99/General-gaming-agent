"""Small programs that the coach writes for fast games, where asking the model for every move is far too slow. One is run for every picture.

These programs are written by a model that looks at a stranger's game, so they are never handed to Python. The text is only parsed, and the
interpreter below walks through it. It knows numbers, short texts, lists, if, for, and the functions in SENSES and MATHS: there is no way to
write an import, a file, a network address or an attribute that is not in FIELDS. Every call may take LIMIT steps.

Two sorts of mistakes: Wrong ends a program (it can never work), Missing is a thing that was not there in this one picture, so the program may
go on with the next. Both say in one line where and what. Names and functions that do not exist are found before anything runs (warnings).

The idea of such programs, and of finding a thing by a box drawn round it, comes from public Kaggle notebooks (THIRD_PARTY_NOTICES.md). The code is our own."""
import ast, math, random, re
import cv2, numpy as np
import finder, follow

LIMIT, LOOKS, LONG, WORDS = 3000, 8, 120, 600     # steps and different searches allowed in one call, the longest list, and the longest text: a list of commands may be long
FIELDS = ("x", "y", "w", "h", "vx", "vy", "size", "still", "left", "right", "top", "bottom")
LOST = .5                                   # when a search misses things on the move, they are taken to go on as they did, for so many seconds at most
DELAY = .3                                  # seconds until what a program returns can be seen in the picture
GUIDE = """CODE is for every game that moves by itself (dodge, shoot, catch, steer, jump, fly, click what pops up). The player needs half a second for a move, a program plays
five times a second. In such a game write one in your very first answer, and mend it in the next ones. Write "none", "keep", or a program between ``` lines. It looks
like Python, but only this exists: assignments, if / elif / else, for ... in, return, + - * / // %, comparisons, and, or, not, lists, [x for x in list if ...],
f-strings. No import, def, while or methods. Variables keep their values from call to call; `first` is True in the very first one, `t` counts seconds.
SEE. Numbers are the 0 to 999 of the picture. A thing has x y (its middle) w h left right top bottom, vx vy (speed a second) and still (seconds without moving).
  like(x, y, w, h)   all that looks like what is in this box (middle, size) on the newest picture you were given. The surest way to find us, enemies, goods: draw the
                     box closely. If you send a changed program later, keep the numbers of boxes that worked
  find("red")  find((250, 40, 40))   things of a colour, biggest first         moving()  what moves now         things()  everything
  me(like(...))      which of these we are        me()   the thing that obeys our keys. None while unknown
  gap_down(what, x)  the biggest free stretch in the column x, what being a colour or a list (.y is its middle)      gap_across(what, y)   the same in the row y
  down(colour, x)  across(colour, y)   the stretches of a colour there, biggest first: across("grey", 800)[0].x is the middle of a grey road
JUDGE. nearest(list, a)  furthest(list, a)  dist(a, b)  soon(a, 0.3) = a as it will be then  eta(a, b) = seconds until they touch, 99 if never
  min(list, key=lambda o: o.y)  max  sorted  len  abs  round  sqrt  random(a, b)  every(2) = True once in 2 seconds  since = seconds since our last tap or click
ACT. toward(a, b)  away(a, b)  dodge(us, dangers, goal) give direction keys as text. hold(keys, "Space") holds them and lets go of all others. hold() lets go of all
Return hold(...) or a line of commands as above, "" to go on as before, "done" to hand back. Good to know:
- What you return shows .3 seconds later. Aim at soon(a), jump when eta(us, a) < 0.6, start to turn or brake early, and after a tap wait for since > 0.3.
- Flying by taps: if us.bottom + max(us.vy, 0) * 0.2 > gap.y + 30 and since > 0.3: return "tap Space" (we sink fast, so tap early).
- A search may find nothing: test before you use .x. Signs and counters look like things: leave them out by place (o.y > 100) or by o.still < 3.
- The program rests by itself on a game over page and goes on after it. If it finds nothing, the player plays. So write only the playing, no menus.
Two examples, a diver who collects pearls and shuns jellyfish, and a seal that must be under the ball which comes down next:
```
us = me(like(480, 620, 60, 50))
jelly = like(300, 210, 70, 90) + like(810, 400, 40, 40)
pearls = find("white")
if not us: return ""
return hold(dodge(us, jelly, nearest(pearls, us)))
```
```
seal = find("blue")
if not seal: return ""
balls = [b for b in moving() if b != seal[0]]
if not balls: return hold()
ball = max(balls, key=lambda b: b.y)
return hold(toward(seal[0], soon(ball), 20))
```"""

class Wrong(Exception): pass
class Missing(Wrong): pass
class Done(Exception):
    def __init__(s, v): s.v = v

class Thing:
    __slots__ = ("x", "y", "w", "h", "vx", "vy", "size", "still", "t", "n", "home")          # t, n: when it was last seen, and in how many pictures; home: where the coach drew its box
    def __init__(s, x, y, w, h, vx=0.0, vy=0.0): s.x, s.y, s.w, s.h, s.vx, s.vy, s.size, s.still, s.t, s.n, s.home = x, y, w, h, vx, vy, w * h, 0.0, None, 1, None
    left, right, top, bottom = (property(lambda s: s.x - s.w / 2), property(lambda s: s.x + s.w / 2), property(lambda s: s.y - s.h / 2), property(lambda s: s.y + s.h / 2))
def same(a, b):
    """Two searches can find the same thing: it is the same if the middle of the smaller one lies inside the other."""
    if not (isinstance(a, Thing) and isinstance(b, Thing)): return a is b
    return a is b or abs(a.x - b.x) <= max(4, .5 * max(a.w, b.w)) and abs(a.y - b.y) <= max(4, .5 * max(a.h, b.h)) and .2 < (a.size + 1) / (b.size + 1) < 5

STATEMENTS = (ast.Assign, ast.AugAssign, ast.If, ast.For, ast.Return, ast.Pass, ast.Break, ast.Continue, ast.Expr)
MATHS = {"abs": abs, "round": lambda v: round(v), "int": lambda v: int(v), "sqrt": lambda v: math.sqrt(max(0, v)), "sign": lambda v: (v > 0) - (v < 0), "min": min, "max": max, "len": len,
         "floor": lambda v: math.floor(v), "ceil": lambda v: math.ceil(v), "hypot": lambda a, b: math.hypot(a, b), "sum": lambda *v: sum(v), "any": lambda v: any(v), "all": lambda v: all(v)}
KEPT = ("find", "len", "min", "max", "abs")     # names that cannot be given to a variable. The others can: "me = me()" is fine, for a name before ( is always the function
WAYS = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1), "a": (-1, 0), "d": (1, 0), "w": (0, -1), "s": (0, 1)}

class Look:
    """What a thing looks like: its own colours, which the floor around it does not have, how much of each, its outline and its size. Learned from a box on a picture."""
    LIKE = .5
    def __init__(s, img, x, y, w, h):
        H, W = img.shape[:2]; cut = lambda m: img[max(0, int(y - h * m)):int(y + h * m) + 1, max(0, int(x - w * m)):int(x + w * m) + 1].reshape(-1, 3)
        small = min(w, h) < 12; inner, outer = cut(.75 if small else .5), cut(1.6 if small else .85)
        if len(inner) < 4: raise Wrong("nothing of the picture is in that box")
        code = lambda p: s.code(p[None])[0]; a, b, whole = (np.bincount(code(p), minlength=4096) for p in (inner, outer, img[::3, ::3].reshape(-1, 3))); ring = (b - a).clip(0); inside = a / len(inner); around = ring / max(1, ring.sum()); common = whole / whole.sum()
        own = [int(c) for c in np.argsort(-inside)[:60] if inside[c] > .006 and inside[c] > 3 * around[c] and common[c] < (.2 if inside[c] > .4 else .06)]
        s.alone = not own                                                                     # the walls have its colour too: then only what stands free counts
        if s.alone: own = [int(c) for c in np.argsort(-inside)[:12] if inside[c] > .02 and inside[c] > 3 * around[c]]
        if sum(inside[c] for c in own) < (.05 if small else .12): raise Wrong("nothing in that box stands out from what is around it")
        codes = np.arange(4096); mid = np.stack([codes >> 8 & 15, codes >> 4 & 15, codes & 15], 1); lut = np.zeros(4096, np.uint8)
        for c in own: lut[np.abs(mid - mid[c]).max(1) <= 1] = 1
        lut[(around > .03) & (around > inside) | (common > .06) & (inside < .4) & (not s.alone)] = 0; s.lut = lut; s.like = .35 if small else s.LIKE; s.w, s.h = float(w), float(h); s.hist = None; near = [q for q in s.boxes(img) if abs(q[0] - x) < .6 * w and abs(q[1] - y) < .6 * h and .45 * w < q[2] < 1.45 * w and .45 * h < q[3] < 1.45 * h]
        if near: x, y, s.w, s.h = max(near, key=lambda q: q[2] * q[3])[:4]                     # a box drawn by eye is never exact
        codes = s.code(img); s.hist = s.colours(codes, x, y, s.w, s.h); s.outline = s.form(s.lut[codes], x, y, s.w, s.h); p = s.peaks(img); H, W = p.shape; s.zoom = z = 2 if min(s.w, s.h) >= 14 else 1; s.peak = max(.1, float(p[max(0, min(H - 1, int(y / z))), max(0, min(W - 1, int(x / z)))]))
    last = (None, None)
    @staticmethod
    def code(img):
        """Every pixel's colour as one number, 16 steps for each of the three. All looks share the work."""
        if Look.last[0] is not img: q = img.astype(np.uint16); Look.last = img, ((q[..., 0] & 240) << 4 | q[..., 1] & 240 | q[..., 2] >> 4)
        return Look.last[1]
    def colours(s, codes, x, y, w, h):
        """How much there is of each of its colours, in 64 steps of two sizes, so that a little more light does not matter."""
        c = codes[max(0, int(y - h / 2)):int(y + h / 2) + 1, max(0, int(x - w / 2)):int(x + w / 2) + 1].ravel(); c = c[s.lut[c] > 0]; r, g, b = c.astype(np.int32) >> 8, c.astype(np.int32) >> 4 & 15, c.astype(np.int32) & 15; out = []
        for o in (0, 2): out.append(np.bincount(((r + o) // 4) * 25 + ((g + o) // 4) * 5 + (b + o) // 4, minlength=125))
        v = np.concatenate(out).astype(float); return v / max(1.0, v.sum())
    def boxes(s, img):
        m = s.lut[s.code(img)]; r = int(max(3, min(9, .3 * min(s.w, s.h)))) | 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((r, r), np.uint8)); n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); return [(x + w / 2, y + h / 2, float(w), float(h), a) for x, y, w, h, a in st[1:][np.argsort(-st[1:, 4])[:60]] if a >= 5]
    def form(s, mask, x, y, w, h):
        """Its outline, as 10 x 10 cells."""
        q = mask[max(0, int(y - h / 2)):int(y + h / 2) + 1, max(0, int(x - w / 2)):int(x + w / 2) + 1]; return cv2.resize(q.astype(np.float32), (10, 10), interpolation=cv2.INTER_AREA)
    def fit(s, codes, mask, x, y, w, h):
        """How much it is like ours, 0 to 1: the colours count most, the outline a little, for figures turn and wave their arms."""
        a, b = s.outline, s.form(mask, x, y, w, h); return float(np.minimum(s.hist, s.colours(codes, x, y, w, h)).sum()) * (.5 + .5 * float(np.minimum(a, b).sum() / (np.maximum(a, b).sum() + 1e-6)))
    def find(s, img, hints=()):
        """Everything of about its size and colours, the most alike first. At the edge of the picture a part is enough, and if there is none at all, something less alike near the hints, where one is expected."""
        H, W = img.shape[:2]; out, big = [], []; codes = s.code(img); mask = s.lut[codes]
        for x, y, w, h, a in s.boxes(img):
            edge = x - w / 2 < 2 or y - h / 2 < 2 or x + w / 2 > W - 2 or y + h / 2 > H - 2; low = .15 if edge else .45
            if low * s.w <= w <= 1.9 * s.w and low * s.h <= h <= 1.9 * s.h:
                fit = s.fit(codes, mask, x, y, w, h)
                if fit > s.like: (big if not s.alone and (w > 1.35 * s.w or h > 1.35 * s.h) else out).append((-fit, x, y, w, h))
        if s.alone: return [q[1:] for q in sorted(out)]
        p = s.peaks(img); top = cv2.dilate(p, np.ones((int(s.h / s.zoom) | 1, int(s.w / s.zoom) | 1), np.uint8)); ys, xs = np.nonzero((p >= top) & (p > (.3 if hints else .6) * s.peak)); spots = []      # some touch things of their own colours: also the densest places of its size
        for i in np.argsort(-p[ys, xs], kind="stable")[:400]:
            y, x = int(ys[i] * s.zoom + s.zoom // 2), int(xs[i] * s.zoom + s.zoom // 2)
            if all(abs(x - q[0]) > .5 * s.w or abs(y - q[1]) > .5 * s.h for q in spots): spots.append((x, y))
            if len(spots) > 11: break
        weak = []
        for x, y in spots:
            if any(abs(x - q[1]) < .5 * (s.w + q[3]) and abs(y - q[2]) < .5 * (s.h + q[4]) for q in out): continue
            fit = s.fit(codes, mask, x, y, s.w, s.h)
            if fit > s.like + .1 and p[int(y / s.zoom), int(x / s.zoom)] > .6 * s.peak: out.append((-fit, float(x), float(y), s.w, s.h))
            elif fit > .6 * s.like and any(abs(x - u) < 1.5 * s.w and abs(y - v) < 1.5 * s.h for u, v in hints): weak.append((-fit, float(x), float(y), s.w, s.h))
        out += [q for q in big if not any(abs(q[1] - o[1]) < .5 * (q[3] + o[3]) and abs(q[2] - o[2]) < .5 * (q[4] + o[4]) for o in out)]      # much bigger: it touches something else, so a place of the right size inside it is better
        out = out or weak[:1]
        return [q[1:] for q in sorted(out)]
    def peaks(s, img):
        """How much more of its colours there is in a window of its size than in the ring around it, for every place. Big things are looked at in half the detail."""
        m = s.lut[s.code(img)]; z = 2 if min(s.w, s.h) >= 14 else 1; m = (cv2.resize(m * 255, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) if z == 2 else m * 255); w, h = max(3, int(s.w / z)) | 1, max(3, int(s.h / z)) | 1; big = (int(1.6 * w) | 1, int(1.6 * h) | 1); a, b = (cv2.boxFilter(m, cv2.CV_32F, q) / 255 for q in ((w, h), big)); k = w * h / (big[0] * big[1]); return a - (b - k * a) / (1 - k)

class Autopilot:
    """One program: checked when it is made, then called for every picture. pilot: the player it belongs to (model_player.py), which knows the keys,
    which thing we are, and the picture the coach was looking at."""
    def __init__(s, text, eye, view, pilot=None):
        s.eye, s.view, s.text, s.pilot = eye, view, text, pilot; s.env, s.start, s.push, s.past, s.calls, s.line = {}, None, (0, 0), {}, 0, 0
        s.who = pilot.who if pilot else finder.Finder(eye); s.looks = pilot.looks if pilot else {}; s.mine = None; s.trail = []; s.pace, s.short, s.last, s.part = [0.0, 0.0], None, (0, 0), (0, 0); s.pressed = -99.0; s.clocks, s.rng, s.sent = {}, random.Random(0), []
        if len(text) > 3000: raise Wrong("too long")
        body = "\n".join(l for l in text.strip("\n").splitlines() if not l.strip().startswith("```")); pad = min((len(l) - len(l.lstrip()) for l in body.splitlines() if l.strip()), default=0); body = "\n".join(l[pad:] for l in body.splitlines()); s.rows = body.splitlines()
        try: s.body = ast.parse("def play():\n" + "\n".join("    " + l for l in body.splitlines()) + "\n    pass").body
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e: raise Wrong(f"line {getattr(e, 'lineno', 1) and (getattr(e, 'lineno', None) or 2) - 1}: {getattr(e, 'msg', 'cannot be read')}")
        if len(s.body) != 1: raise Wrong("only plain lines, no def")
        s.body = s.body[0].body; s.check(s.body, 0); s.given = {q.id for b in s.body for q in ast.walk(b) if isinstance(q, ast.Name) and isinstance(q.ctx, ast.Store)}; s.warning = s.warn()
    def check(s, body, deep):
        """Every statement must be of a known sort before anything runs. Expressions are checked as they are worked out."""
        if deep > 8: raise Wrong("too many levels")
        for q in body:
            if not isinstance(q, STATEMENTS): raise Wrong(f"line {q.lineno - 1}: {type(q).__name__} does not exist here")
            for more in ("body", "orelse"): s.check(getattr(q, more, []), deep + 1)
    def warn(s):
        """The first name, function or field that does not exist, also in a part of the program that seldom runs."""
        try: nodes = [q for b in s.body for q in ast.walk(b)]
        except RecursionError: raise Wrong("too many levels")
        known = {q.id for q in nodes if isinstance(q, ast.Name) and isinstance(q.ctx, ast.Store)} | {a.arg for q in nodes if isinstance(q, ast.Lambda) for a in q.args.args} | {"t", "first", "since", "None", "math"}; calls = {id(q.func) for q in nodes if isinstance(q, ast.Call)}
        for q in nodes:
            if isinstance(q, ast.Call) and isinstance(q.func, ast.Name) and q.func.id not in SENSES and q.func.id not in MATHS and q.func.id not in ("range", "sorted", "str"): return f"line {q.lineno - 1}: {q.func.id}() does not exist here"
            if isinstance(q, ast.Name) and isinstance(q.ctx, ast.Load) and id(q) not in calls and q.id not in known: return f"line {q.lineno - 1}: {q.id} is not known" + (": write " + q.id + "()" if q.id in SENSES else "")
            if isinstance(q, ast.Attribute) and id(q) not in calls and q.attr not in FIELDS: return f"line {q.lineno - 1}: .{q.attr} does not exist"
        return ""

    # ---- one call ------------------------------------------------------------------------------------------------------------------------
    def call(s, t):
        """The line of commands the program returns. Raises Wrong or Missing at the first mistake, with its line."""
        s.start = t if s.start is None else s.start; s.steps, s.found, s.now, s.short = 0, {}, t, None
        if not s.pilot and re.search(r'\b(me|dodge)\(', s.text): s.who.look(s.push)
        s.env.update(t=t - s.start, first=s.calls == 0); s.calls += 1; out = ""; said = lambda e: f"line {s.line}" + (f" ({s.rows[s.line - 1].strip()[:50]})" if 0 < s.line <= len(s.rows) else "") + f": {e}"
        try: s.run(s.body)
        except Done as d: out = d.v
        except (Break, Next): raise Wrong("break outside a loop")
        except Wrong as e: raise type(e)(said(e))
        except IndexError: raise Missing(said("the list is shorter than that: test it first"))
        except (ArithmeticError, TypeError, ValueError, KeyError, AttributeError, RecursionError) as e: raise Wrong(said(f"{type(e).__name__}: {str(e)[:80]}"))
        if out is None: out = ""
        if not isinstance(out, str): raise Wrong(said("return a line of commands"))
        if out: held = [WAYS[k] for k in re.split(r"[\s+]+", out.split(";")[-1]) if k in WAYS]; s.push = (max(-1, min(1, sum(k[0] for k in held))), max(-1, min(1, sum(k[1] for k in held))))
        m = s.short and re.match(r"hold \S+ (\d+)(;|$)", out) if out else None; s.part = tuple(v * int(m[1]) / 200 for v in s.last) if m else s.push if out else s.part
        if re.match(r"\s*(tap|press|click|type)\b", out): s.pressed = t
        s.sent = s.sent[-24:] + [out]; return out
    def tick(s, n=1):
        s.steps += n
        if s.steps > LIMIT: raise Wrong("too many steps")
    def run(s, body):
        for q in body:
            s.tick(); s.line = q.lineno - 1
            if isinstance(q, ast.Assign):
                v = s.value(q.value)
                for to in q.targets: s.put(to, v)
            elif isinstance(q, ast.AugAssign): s.put(q.target, s.sum(q.op, s.value(q.target), s.value(q.value)))
            elif isinstance(q, ast.If): s.run(q.body if s.value(q.test) else q.orelse)
            elif isinstance(q, ast.For):
                for v in list(s.many(s.value(q.iter))):
                    s.tick(); s.put(q.target, v)
                    try: s.run(q.body)
                    except Next: continue
                    except Break: break
            elif isinstance(q, ast.Return): raise Done(s.value(q.value) if q.value else "")
            elif isinstance(q, ast.Expr): s.alone(q.value, all(isinstance(z, ast.Pass) for z in body[body.index(q) + 1:]))
            elif isinstance(q, ast.Break): raise Break()
            elif isinstance(q, ast.Continue): raise Next()
    def alone(s, v, last):
        """A line that is only a value. names.append(thing) fills a list, a text in the last line is what it wants to return, anything else does nothing."""
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "append" and isinstance(v.func.value, ast.Name) and len(v.args) == 1:
            old = s.env.get(v.func.value.id)
            if not isinstance(old, (list, tuple)): raise Wrong(f"{v.func.value.id} is not a list")
            if len(old) >= 200: raise Wrong("the list is too long")
            s.env[v.func.value.id] = [*old, s.value(v.args[0])]
        elif last and isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value.strip(): raise Done(v.value)
        elif not isinstance(v, ast.Constant): s.value(v)
    def put(s, to, v):
        if isinstance(to, ast.Name):
            if to.id in KEPT or len(s.env) > 80: raise Wrong(f"cannot set {to.id}")
            s.env[to.id] = v
        elif isinstance(to, ast.Tuple) and len(to.elts) == len(s.many(v)): [s.put(a, b) for a, b in zip(to.elts, v)]
        else: raise Wrong("only names can be set")
    @staticmethod
    def flat(v): return isinstance(v, tuple) and len(v) <= 8 and all(isinstance(k, (int, float, str)) for k in v)
    @classmethod
    def spot(s, v):
        """A place like (375, 355) or [375, 355] can be compared, and looked up in a list of places."""
        return tuple(v) if isinstance(v, list) and s.flat(tuple(v)) else v
    @staticmethod
    def many(v):
        if v is None: raise Missing("nothing here (None), a list was needed: test it first")
        if not isinstance(v, (list, tuple)): raise Wrong("not a list")
        return v
    @staticmethod
    def number(v):
        if v is None: raise Missing("nothing here (None), a number was needed: test it first")
        if not isinstance(v, (int, float)) or not -1e9 < v < 1e9: raise Wrong("not a usable number")
        return v
    def sum(s, op, a, b):
        if isinstance(op, ast.Mod) and isinstance(a, str):                      # "click %d %d" % (x, y)
            b = [*(b if isinstance(b, tuple) else (b,))]; n = len(re.findall("%[disf]", a))
            if n != len(b) or n > 20: raise Wrong("not as many values as places in the text")
            out = re.sub("%[disf]", lambda m: v if isinstance(v := b.pop(0), str) else f"{round(s.number(v))}", a)
            if len(out) > WORDS: raise Wrong("text too long")
            return out
        if isinstance(op, ast.Add) and isinstance(a, str) and isinstance(b, str):
            if len(a) + len(b) > WORDS: raise Wrong("text too long")
            return a + b
        if isinstance(op, ast.Add) and isinstance(a, list) and isinstance(b, list): return (a + b)[:LONG]
        a, b = s.number(a), s.number(b)
        f = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b, ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b}.get(type(op))
        if not f: raise Wrong(f"{type(op).__name__} does not exist here")
        return s.number(f())
    def value(s, q):
        s.tick(); k = type(q)
        if k is ast.Constant:
            if q.value is None or isinstance(q.value, bool): return q.value
            if isinstance(q.value, str):
                if len(q.value) > WORDS: raise Wrong("text too long")
                return q.value
            return s.number(q.value)
        if k is ast.Name:
            if q.id in s.env: return s.env[q.id]
            if q.id == "since": return min(99.0, s.now - s.pressed)
            if q.id in s.given: return 0                                       # the program sets it somewhere, only not yet
            raise Wrong(f"{q.id} is not known" + (f": write {q.id}()" if q.id in SENSES else ""))
        if k is ast.Attribute:
            v = s.value(q.value)
            if v is None and q.attr in FIELDS: raise Missing(f"{q.value.id if isinstance(q.value, ast.Name) else 'it'} is None, nothing was found: test it before .{q.attr}")
            if q.attr not in FIELDS or not isinstance(v, Thing): raise Wrong(f".{q.attr} does not exist" + (" on a list: take one of it first, [0] or nearest()" if isinstance(v, (list, tuple)) else ""))
            return getattr(v, q.attr)
        if k is ast.BinOp: return s.sum(q.op, s.value(q.left), s.value(q.right))
        if k is ast.UnaryOp:
            v = s.value(q.operand)
            if isinstance(q.op, ast.Not): return not v
            if isinstance(q.op, (ast.USub, ast.UAdd)): return -s.number(v) if isinstance(q.op, ast.USub) else s.number(v)
        if k is ast.BoolOp:
            for p in q.values:
                v = s.value(p)
                if bool(v) != isinstance(q.op, ast.And): return v
            return v
        if k is ast.Compare:
            a = s.spot(s.value(q.left))
            for op, p in zip(q.ops, q.comparators):
                b = s.value(p); o = type(op)
                if (a is None or b is None) and o in (ast.Is, ast.IsNot, ast.Eq, ast.NotEq):
                    if (a is b) != (o in (ast.Is, ast.Eq)): return False
                    a = b; continue
                b = [s.spot(v) for v in s.many(b)] if o in (ast.In, ast.NotIn) else s.spot(b)
                for v in (a, *(s.many(b) if o in (ast.In, ast.NotIn) else [b])):
                    if v is not None and not isinstance(v, (int, float, str, Thing)) and not s.flat(v): raise Wrong("lists cannot be compared")      # comparing nested lists could take for ever
                if o in (ast.Eq, ast.Is): ok = same(a, b) if isinstance(a, Thing) or isinstance(b, Thing) or a is None or b is None else a == b
                elif o in (ast.NotEq, ast.IsNot): ok = not same(a, b) if isinstance(a, Thing) or isinstance(b, Thing) or a is None or b is None else a != b
                elif o in (ast.In, ast.NotIn): ok = any(same(a, v) if isinstance(a, Thing) or isinstance(v, Thing) else a == v for v in s.many(b)) == (o is ast.In)
                else: a, b = s.number(a), s.number(b); ok = {ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b}[o]
                if not ok: return False
                a = b
            return True
        if k is ast.IfExp: return s.value(q.body if s.value(q.test) else q.orelse)
        if k in (ast.List, ast.Tuple) and len(q.elts) <= LONG: v = [s.value(p) for p in q.elts]; return v if k is ast.List else tuple(v)
        if k is ast.Subscript:
            if isinstance(q.slice, ast.Slice):
                if q.slice.step: raise Wrong("no steps in [ ]")
                cut = [None if p is None else s.value(p) for p in (q.slice.lower, q.slice.upper)]
                if any(not isinstance(p, (int, type(None))) for p in cut): raise Wrong("only whole numbers in [ ]")
                return list(s.many(s.value(q.value))[cut[0]:cut[1]])
            i = s.value(q.slice)
            if not isinstance(i, int): raise Wrong("only whole numbers in [ ]")
            return s.many(s.value(q.value))[i]
        if k in (ast.ListComp, ast.GeneratorExp) and len(q.generators) == 1 and not q.generators[0].is_async:
            g, out = q.generators[0], []
            for v in s.many(s.value(g.iter)):
                s.tick(); s.put(g.target, v)
                if all(s.value(c) for c in g.ifs): out.append(s.value(q.elt))
            return out[:LONG]
        if k is ast.JoinedStr:
            out = ""
            for p in q.values:
                if isinstance(p, ast.Constant): out += str(p.value)
                else:
                    if p.format_spec is not None or p.conversion != -1: raise Wrong("no formats in { }")
                    v = s.value(p.value); out += v if isinstance(v, str) else f"{round(s.number(v))}"
                if len(out) > WORDS: raise Wrong("text too long")
            return out
        if k is ast.Call and (isinstance(q.func, ast.Name) or isinstance(q.func, ast.Attribute) and isinstance(q.func.value, ast.Name) and q.func.value.id == "math" and q.func.attr in MATHS):
            name = q.func.id if isinstance(q.func, ast.Name) else q.func.attr
            if name in ("min", "max", "sorted") and len(q.args) == 1 and (q.keywords or name == "sorted"): return s.by(name, q)
            args = [s.value(p) for p in q.args]
            if q.keywords or len(args) > 12: raise Wrong(f"{name}: too many or named arguments")
            if name in SENSES:
                s.tick(20)
                try: return SENSES[name](s, *args)
                except TypeError: raise Wrong(f"{name}() was given the wrong things")
            if name in MATHS:
                for v in args if name not in ("len", "any", "all") else (): [s.number(w) for w in (v if name in ("min", "max", "sum") and isinstance(v, (list, tuple)) else [v])]
                if name == "len": s.many(*args)
                if name in ("any", "all"): return MATHS[name]([bool(v) for v in s.many(*args)])
                if name == "sum": return s.number(sum(w for v in args for w in (v if isinstance(v, (list, tuple)) else [v])))
                if name in ("min", "max") and len(args) == 1 and not s.many(args[0]): raise Missing(f"{name}() of an empty list: test it first")
                return MATHS[name](*args)
            if name == "str" and len(args) == 1: return args[0] if isinstance(args[0], str) else f"{round(s.number(args[0]))}"
            if name == "range": n = [int(s.number(v)) for v in args]; r = range(*n); return list(r[:LONG])
        raise Wrong(f"{getattr(getattr(q, 'func', None), 'id', None) or k.__name__} does not exist here")
    def by(s, name, q):
        """min, max and sorted with key=lambda o: ... An empty list gives None."""
        group = list(s.many(s.value(q.args[0]))); how = {w.arg: w.value for w in q.keywords}; key = how.pop("key", None); back = bool(s.value(how.pop("reverse"))) if "reverse" in how else False; how.pop("default", None)
        if how or key is not None and not (isinstance(key, ast.Lambda) and len(key.args.args) == 1): raise Wrong(f"{name}: only key=lambda o: ...")
        def rank(v):
            if key is None: return s.number(v)
            s.tick(); old = s.env.get(key.args.args[0].arg); s.env[key.args.args[0].arg] = v; r = s.value(key.body)
            if old is None: s.env.pop(key.args.args[0].arg, None)
            else: s.env[key.args.args[0].arg] = old
            return s.number(r)
        ranks = [rank(v) for v in group]; order = sorted(range(len(group)), key=ranks.__getitem__, reverse=back or name == "max"); return [group[i] for i in order] if name == "sorted" else group[order[0]] if order else None

    # ---- what it can see ------------------------------------------------------------------------------------------------------------------
    def seen(s, key, blobs):
        """Blobs as Things in the model's units, each with a speed from where the one like it was in the picture before."""
        if key in s.found: return list(s.found[key])
        if len(s.found) >= LOOKS: raise Wrong("too many different searches")
        x0, y0, w, h = s.view; now = s.eye.t; out = [Thing((b[0] - x0) * 1000 / w, (b[1] - y0) * 1000 / h, b[2] * 1000 / w, b[3] * 1000 / h) for b in blobs() if x0 <= b[0] <= x0 + w and y0 <= b[1] <= y0 + h][:40]; old = [p for p in s.past.get(key, (None, []))[1] if .05 < now - p.t < .75]; a, b = set(), set()
        for d, i, j in sorted((min(abs(p.x + p.vx * (now - p.t) - o.x) + abs(p.y + p.vy * (now - p.t) - o.y), 20 + abs(p.x - o.x) + abs(p.y - o.y)), i, j) for i, o in enumerate(out) for j, p in enumerate(old) if .4 < (p.size + 9) / (o.size + 9) < 2.5 or o.right > 990 or o.left < 10):
            if d > 200 or i in a or j in b: continue
            a.add(i); b.add(j); s.went(out[i], old[j], now - old[j].t); out[i].n = old[j].n + 1
        for o in out: o.t = now
        lost = [p for j, p in enumerate(old) if j not in b and p.n > 1 and now - p.t < LOST and key != "moving"]; s.past[key] = (now, out + lost); s.past = dict(list(s.past.items())[-20:])
        new = any(o.n == 1 for o in out); ghosts = [s.ahead(p, now - p.t) for p in lost if abs(p.vx) + abs(p.vy) > 20 and (not out or not new and now - p.t < .3)]      # one vanishes and a new one appears: the old one is really gone
        s.found[key] = out + [q for q in ghosts if 0 < q.x < 1000 and 0 < q.y < 1000 and not any(same(q, o) for o in out)]; return list(s.found[key])
    @staticmethod
    def went(o, p, dt):
        """How fast o moves, if it was p before. A thing that comes in over an edge grows: there its other side tells."""
        o.vx = ((o.left - p.left) if max(o.right, p.right) > 990 else (o.right - p.right) if min(o.left, p.left) < 10 else o.x - p.x) / dt
        o.vy = ((o.top - p.top) if max(o.bottom, p.bottom) > 990 else (o.bottom - p.bottom) if min(o.top, p.top) < 10 else o.y - p.y) / dt
        o.still = p.still + dt if abs(o.x - p.x) + abs(o.y - p.y) < 5 else 0.0
    @staticmethod
    def plain(blobs): return [(b.x, b.y, b.w, b.h) for b in blobs]
    def paint(s, colour, img):
        """Which pixels have this colour: a name, or three numbers."""
        if isinstance(colour, str):
            if colour.lower() not in follow.HUES: colour = next((w for w in reversed(re.findall("[a-z]+", colour.lower())) if w in follow.HUES), colour)      # light grey, dark blue
            if colour.lower() not in follow.HUES: raise Missing(f"colour {colour[:20]} is not known: use three numbers. find() looks for colours, not for words")
            return follow.paint(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), [colour.lower()])
        c = np.array([max(0, min(255, s.number(v))) for v in s.many(colour)])
        if len(c) != 3: raise Wrong("a colour has three numbers")
        c = c[::-1]; return cv2.inRange(img, tuple(map(float, c - 35)), tuple(map(float, c + 35)))
    def find(s, colour):
        e = s.eye; key = colour.lower() if isinstance(colour, str) else tuple(s.many(colour)); return s.seen(key, lambda: s.plain(e.blobs(s.paint(colour, e.img))))
    def moving(s): return s.seen("moving", lambda: s.plain(s.eye.movers(10)))
    def things(s):
        e = s.eye; e.background(); return s.seen("things", lambda: s.plain(e.objects() if e.bg_share > .35 else e.things()))
    def like(s, x, y, w, h):
        """Things that look like what was in this box on the picture the coach saw."""
        key = tuple(round(s.number(v)) for v in (x, y, w, h)); look = s.looks.get(key); k = s.eye.k
        if look is None:
            img, view = (s.pilot and s.pilot.shown()) or (s.eye.img, s.view); q = view[2] / 1000 / k, view[3] / 1000 / k
            try: look = Look(img, view[0] / k + key[0] * q[0], view[1] / k + key[1] * q[1], max(3, key[2] * q[0]), max(3, key[3] * q[1]))
            except Wrong as e: raise Wrong(f"like{key}: {e}")
            s.looks[key] = look
        hints = [((s.view[0] + q.x * s.view[2] / 1000) / k, (s.view[1] + q.y * s.view[3] / 1000) / k) for p in s.past.get("like" + str(key), (0, []))[1][:6] if p.n > 1 and s.eye.t - p.t < .7 for q in (s.ahead(p, s.eye.t - p.t), p)]
        out = s.seen("like" + str(key), lambda: [tuple(v * k for v in q) for q in look.find(s.eye.img, hints)])
        for o in out: o.home = Thing(*key)
        return sorted(out, key=lambda o: o.still > 3)      # what never moves (a sign, a counter) comes last
    def myself(s, what=None):
        """Ourselves: the thing that obeys our keys. With `what` (a colour or a list) the one of those that is us: near where we were, or near what obeys."""
        x0, y0, w, h = s.view; f = s.who.tell() if s.who.e.img is not None and not s.who.guess else None; at = Thing((f[0] - x0) * 1000 / w, (f[1] - y0) * 1000 / h, f[2] * 1000 / w, f[3] * 1000 / h) if f else None
        if at and s.trail and .05 < s.now - s.trail[0] < .7: s.went(at, s.trail[1], s.now - s.trail[0])
        if at and (not s.trail or s.trail[0] != s.now): s.next = (s.now, at); s.trail = s.next
        if what is None: return at
        group = s.find(what) if isinstance(what, str) or len(s.many(what)) == 3 and not any(isinstance(v, Thing) for v in what) else list(s.many(what)); was = s.mine if s.mine and s.now - s.mine[0] < 2 else None
        if not group: return s.ahead(was[1], s.now - was[0]) if was and s.now - was[0] < .7 else at
        far = lambda o, p: abs(o.x - p.x) + abs(o.y - p.y); pick = min(enumerate(group), key=lambda q: 150 * q[0] + (.5 * far(q[1], q[1].home) if q[1].home else 0))[1]
        if was: p = s.ahead(was[1], s.now - was[0]); pick = min(group, key=lambda o: far(o, p))
        if at and s.who.sure or at and not was: q = min(group, key=lambda o: far(o, at)); pick = q if far(q, at) < 90 else pick
        s.mine = (s.now, pick); return pick
    def line_of(s, what, at, down):
        """The stretches of one line through the picture that are `what` (a colour, or the boxes of things), as (from, to) in the model's units."""
        at = max(0, min(999, s.number(at))); x0, y0, w, h = s.view; k = s.eye.k
        if isinstance(what, (list, tuple)) and (not what or isinstance(what[0], Thing)):
            rows = sorted((o.top, o.bottom) if down else (o.left, o.right) for o in what if isinstance(o, Thing) and (o.left <= at <= o.right if down else o.top <= at <= o.bottom)); out = []
            for a, b in rows:
                if out and a <= out[-1][1]: out[-1] = (out[-1][0], max(b, out[-1][1]))
                else: out.append((a, b))
            return out
        img = s.eye.img; H, W = img.shape[:2]; c = lambda v, top: int(max(0, min(top, v)))
        if down: x = c((x0 + at * w / 1000) / k, W - 2); cut = img[c(y0 / k, H):c((y0 + h) / k, H), max(0, x - 1):x + 2].transpose(1, 0, 2)
        else: y = c((y0 + at * h / 1000) / k, H - 2); cut = img[max(0, y - 1):y + 2, c(x0 / k, W):c((x0 + w) / k, W)]
        on = (s.paint(what, np.ascontiguousarray(cut)) > 0).sum(0) * 2 > cut.shape[0]; on = cv2.morphologyEx(on.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))[0]; d = np.diff(np.r_[0, on, 0].astype(int)); n = len(on)
        return [(a * 1000 / n, b * 1000 / n) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a > 1]
    def stretch(s, a, b, at, down): return Thing(at, (a + b) / 2, 1, b - a) if down else Thing((a + b) / 2, at, b - a, 1)
    def along(s, what, at, down): return [s.stretch(a, b, at, down) for a, b in sorted(s.line_of(what, at, down), key=lambda q: q[0] - q[1])][:40]
    def gap(s, what, at, down):
        """The biggest stretch of that line without any of it."""
        ends = [0, *(v for q in s.line_of(what, at, down) for v in q), 1000]; free = [(a, b) for a, b in zip(ends[::2], ends[1::2]) if b - a > 2]; return s.stretch(*max(free, key=lambda q: q[1] - q[0]), at, down) if free else None

    # ---- choosing and looking ahead --------------------------------------------------------------------------------------------------------
    @staticmethod
    def thing(v):
        if isinstance(v, Thing): return v
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(q, (int, float)) for q in v): return Thing(*v, 1, 1)
        if v is None: raise Missing("nothing here (None), a thing was needed: test it first")
        raise Wrong("a list was given, one thing was needed: take [0] or nearest()" if isinstance(v, (list, tuple)) else "a thing was needed")
    def far(s, a, b): a, b = s.thing(a), s.thing(b); return math.hypot(a.x - b.x, a.y - b.y)
    def nearest(s, group, a): return min((o for o in s.many(group) if not same(o, a)), key=lambda o: s.far(o, a), default=None)
    def furthest(s, group, a): return max((o for o in s.many(group) if not same(o, a)), key=lambda o: s.far(o, a), default=None)
    def ahead(s, o, dt=DELAY): o = s.thing(o); q = Thing(o.x + o.vx * s.number(dt), o.y + o.vy * dt, o.w, o.h, o.vx, o.vy); q.still, q.t, q.n = o.still, o.t, o.n; return q
    def eta(s, a, b):
        """Seconds until the two touch if both go on as now, or 99."""
        a, b = s.thing(a), s.thing(b); i = np.arange(0, 4, .05); gap = np.maximum(np.abs(a.x - b.x + (a.vx - b.vx) * i) - (a.w + b.w) / 2, np.abs(a.y - b.y + (a.vy - b.vy) * i) - (a.h + b.h) / 2); hit = np.flatnonzero(gap <= 0); return float(i[hit[0]]) if len(hit) else 99.0

    # ---- what it can do -------------------------------------------------------------------------------------------------------------------
    def keys(s, dx, dy):
        """The keys of this game for a direction, joined by +."""
        d = s.ways(); return "+".join(d[w] for w in (("left" if dx < 0 else "right") if dx else None, ("up" if dy < 0 else "down") if dy else None) if w in d)
    def ways(s):
        d = {w: k for w, k in s.pilot.a.brief.dirs.items() if k and k[0] != "@"} if s.pilot else {}; return d or {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown"}
    def toward(s, a, b, near=15):
        """Seen from where a will be when the key arrives, for the last keys work until then: otherwise we shoot past and turn back for ever. The last bit
        is a shorter press (see hold)."""
        a, b = s.thing(a), s.thing(b); near = s.number(near); out = [0, 0]; need = []
        for i, (gap, v) in enumerate(((b.x - a.x, a.vx), (b.y - a.y, a.vy))):
            s.pace[i] = max(.97 * s.pace[i], min(1500.0, abs(v))) if s.push[i] else s.pace[i]; gap -= s.part[i] * s.pace[i] * .2
            if abs(gap) > near: out[i] = 1 if gap > 0 else -1; need.append(abs(gap) / (s.pace[i] or 1))
        keys = s.keys(*out); s.last = out; s.short = (keys, max(50, round(max(need) * 20) * 50)) if len(need) == 1 and need[0] < .17 and s.pace[0 if out[0] else 1] > 60 else None; return keys
    def away(s, a, b): a, b = s.thing(a), s.thing(b); dx, dy = a.x - b.x, a.y - b.y; return s.keys(dx if abs(dx) > .3 * abs(dy) else 0, dy if abs(dy) > .3 * abs(dx) else 0)
    def dodge(s, a, dangers, goal=None):
        """The keys that lead away from all of them and from the edges, over the next second, and towards the goal if there is room."""
        a = s.thing(a); bad = [o for o in s.many(dangers) if isinstance(o, Thing) and not same(o, a)]; bad = sorted(bad, key=lambda o: abs(o.x - a.x) + abs(o.y - a.y))[:16]; d = s.ways(); v = s.who.pace; vx, vy = (v * 1000 / s.view[2], v * 1000 / s.view[3]) if v else (300.0, 300.0 * s.view[2] / s.view[3]); i = np.arange(.1, 1.15, .1); g = s.thing(goal) if goal is not None else None; best = None
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                if dx and ("left" if dx < 0 else "right") not in d or dy and ("up" if dy < 0 else "down") not in d: continue
                late = np.minimum(i, .2); on = i - late; f = .71 if dx and dy else 1.0; f0 = .71 if s.push[0] and s.push[1] else 1.0; x = a.x + vx * (s.push[0] * f0 * late + dx * f * on); y = a.y + vy * (s.push[1] * f0 * late + dy * f * on); cost = 0.0
                if g is not None: way = abs(g.x - x) + abs(g.y - y); j = int(way.argmin()); x[j:], y[j:] = x[j], y[j]; cost += .014 * float(way[j])      # there we would stop
                for o in bad: room = np.maximum(np.abs(o.x + o.vx * i - x) - (o.w + a.w) / 2, np.abs(o.y + o.vy * i - y) - (o.h + a.h) / 2); cost += float((np.exp(-np.maximum(room, 0) / 45) * (1.2 - .5 * i) + 2 * (room < 8)).sum())
                wall = np.minimum(np.minimum(x - a.w / 2, 1000 - x - a.w / 2), np.minimum(y - a.h / 2, 1000 - y - a.h / 2)); cost += float(np.exp(-np.maximum(wall, 0) / 30).sum())
                cost += .05 * ((dx, dy) != s.push)
                if best is None or cost < best[0] - 1e-9: best = (cost, dx, dy)
        return s.keys(best[1], best[2])
    def hold(s, *what):
        """A line that holds these keys and lets go of all others. Nothing to hold: let go."""
        ms = [round(v) for v in what if isinstance(v, (int, float)) and not isinstance(v, bool)]; keys = "+".join(k for k in what if isinstance(k, str) and k)
        if any(not isinstance(v, (int, float, str, type(None))) for v in what): raise Wrong("hold needs names of keys")
        if s.short and s.short[0] and not ms and s.short[0] in what: rest = "+".join(k for k in what if isinstance(k, str) and k and k != s.short[0]); return f"hold {keys} {s.short[1]}" + (f"; hold {rest}" if rest else "")
        return (f"hold {keys}" if keys else "wait") + (f" {ms[0]}" if ms else "" if keys else " 100")
    def every(s, seconds):
        """True once in so many seconds."""
        k = s.number(seconds); ok = s.now - s.clocks.get(k, -99.0) >= k - .05
        if ok: s.clocks[k] = s.now
        return ok
    def chance(s, a=0, b=1): return s.rng.uniform(s.number(a), s.number(b))

    # ---- what the coach is told about it ----------------------------------------------------------------------------------------------------
    def report(s):
        """What its searches found in the last picture, whether we know who we are, and what it sent: mistakes it cannot see by itself."""
        name = lambda q: q if isinstance(q, str) else f"({', '.join(str(int(v)) for v in q)})"; row = lambda q, v: f"  {name(q)}: {len(v)} found" + (", first " + "; ".join(f"{o.w:.0f}x{o.h:.0f} at {o.x:.0f},{o.y:.0f}" for o in v[:3]) if v else ""); out = [row(q, v) for q, (_, v) in list(s.past.items())[-6:]]
        if "me(" in s.text: out.append("  me(): " + (f"at {s.mine[1].x:.0f},{s.mine[1].y:.0f}" if s.mine and s.now - s.mine[0] < 1 else f"at {s.trail[1].x:.0f},{s.trail[1].y:.0f}" if s.trail and s.now - s.trail[0] < 1 else "None, nothing has obeyed our keys so far"))
        n = {}
        for q in s.sent: n[q] = n.get(q, 0) + 1
        return "\n".join(out + [f"  it returned: " + ", ".join(f"{k or chr(34) * 2} {v} times" for k, v in sorted(n.items(), key=lambda q: -q[1])[:4])] * bool(n))
class Break(Exception): pass
class Next(Exception): pass
SENSES = {"find": Autopilot.find, "moving": Autopilot.moving, "things": Autopilot.things, "me": Autopilot.myself, "dist": Autopilot.far, "nearest": Autopilot.nearest, "furthest": Autopilot.furthest, "like": Autopilot.like,
          "across": lambda s, what, y: s.along(what, y, False), "down": lambda s, what, x: s.along(what, x, True), "gap_across": lambda s, what, y: s.gap(what, y, False), "gap_down": lambda s, what, x: s.gap(what, x, True),
          "soon": Autopilot.ahead, "eta": Autopilot.eta, "toward": Autopilot.toward, "away": Autopilot.away, "dodge": Autopilot.dodge, "hold": Autopilot.hold, "every": Autopilot.every, "random": Autopilot.chance}
