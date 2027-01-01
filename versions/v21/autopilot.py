"""Small programs that the coach writes for fast games, where asking the model for every move is far too slow. One is run for every picture.

These programs are written by a model that looks at a stranger's game, so they are never handed to Python. The text is only parsed, and the
interpreter below walks through it. It knows numbers, short texts, lists, if, for, and the functions in SENSES and MATHS: there is no way to
write an import, a file, a network address or an attribute that is not in FIELDS. Every call may take LIMIT steps. The first mistake ends a
program for good."""
import ast, math, re
import cv2, numpy as np
import follow, skills

LIMIT, LOOKS, LONG = 3000, 8, 120           # steps and different searches allowed in one call, and the longest list or text
FIELDS = ("x", "y", "w", "h", "vx", "vy", "size")
GUIDE = """CODE is for fast games, where even the player's half second is too slow: shooting, dodging, catching, steering, jumping in time. It runs five times a
second and plays instead of the player until you change it. Write "none", "keep", or a small program between ``` lines. It looks like Python, but only this
exists: assignments, if / elif / else, for ... in, return, + - * / // %, comparisons, and, or, not, lists, f-strings. No import, def, while, lambda or method calls.
Variables keep their values from call to call, and `first` is True in the very first one.
  find("red") or find((250, 40, 40))   things of that colour, biggest first    moving()   everything that moves    things()   everything
  me()                                 ourselves, or None while that is unknown (then use find)
  nearest(list, a)   furthest(list, a)   dist(a, b)   len abs min max round int sqrt sign      t   seconds since the program began
Every thing has x y (its middle) w h vx vy (speed a second) size, all in the 0 to 999 units of the picture. Lists may be empty, so test them first.
Return one line of commands as above, "" to go on as before, or "done" to hand back to the player. For example:
```
ball = moving()
bat = find("blue")
if not ball or not bat: return ""
aim = ball[0].x + ball[0].vx * 0.3
if aim < bat[0].x - 20: return "hold ArrowLeft"
if aim > bat[0].x + 20: return "hold ArrowRight"
return "wait 100"
```"""

class Wrong(Exception): pass
class Done(Exception):
    def __init__(s, v): s.v = v

class Thing:
    __slots__ = FIELDS
    def __init__(s, x, y, w, h): s.x, s.y, s.w, s.h, s.vx, s.vy, s.size = x, y, w, h, 0.0, 0.0, w * h

STATEMENTS = (ast.Assign, ast.AugAssign, ast.If, ast.For, ast.Return, ast.Pass, ast.Break, ast.Continue)
MATHS = {"abs": abs, "round": lambda v: round(v), "int": lambda v: int(v), "sqrt": lambda v: math.sqrt(max(0, v)), "sign": lambda v: (v > 0) - (v < 0), "min": min, "max": max, "len": len}

class Autopilot:
    """One program: checked when it is made, then called for every picture."""
    def __init__(s, text, eye, view):
        s.eye, s.view, s.text = eye, view, text; s.env, s.start, s.me, s.push, s.past, s.calls = {}, None, skills.Self(eye), (0, 0), {}, 0
        if len(text) > 3000: raise Wrong("too long")
        body = "\n".join(l for l in text.strip().splitlines() if not l.strip().startswith("```"))
        try: s.body = ast.parse("def play():\n" + "\n".join("    " + l for l in body.splitlines()) + "\n    pass").body
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e: raise Wrong(f"line {getattr(e, 'lineno', 1) and (getattr(e, 'lineno', None) or 2) - 1}: {getattr(e, 'msg', 'cannot be read')}")
        if len(s.body) != 1: raise Wrong("only plain lines, no def")
        s.body = s.body[0].body; s.check(s.body, 0)
    def check(s, body, deep):
        """Every statement must be of a known sort before anything runs. Expressions are checked as they are worked out."""
        if deep > 8: raise Wrong("too many levels")
        for q in body:
            if not isinstance(q, STATEMENTS): raise Wrong(f"line {q.lineno - 1}: {type(q).__name__} does not exist here")
            for more in ("body", "orelse"): s.check(getattr(q, more, []), deep + 1)

    # ---- one call ------------------------------------------------------------------------------------------------------------------------
    def call(s, t):
        """The line of commands the program returns. Raises Wrong at the first mistake."""
        s.start = t if s.start is None else s.start; s.steps, s.found = 0, {}; s.me.update(s.push); s.env.update(t=t - s.start, first=s.calls == 0); s.calls += 1; out = ""
        try: s.run(s.body)
        except Done as d: out = d.v
        except (Break, Next): raise Wrong("break outside a loop")
        except Wrong: raise
        except (ArithmeticError, TypeError, ValueError, IndexError, KeyError, AttributeError, RecursionError) as e: raise Wrong(f"{type(e).__name__}: {str(e)[:80]}")
        if out is None: out = ""
        if not isinstance(out, str): raise Wrong("return a line of commands")
        ways = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1), "a": (-1, 0), "d": (1, 0), "w": (0, -1), "s": (0, 1)}
        if out: held = [ways[k] for k in re.split(r"[\s+]+", out.split(";")[-1]) if k in ways]; s.push = (max(-1, min(1, sum(k[0] for k in held))), max(-1, min(1, sum(k[1] for k in held))))
        return out
    def tick(s, n=1):
        s.steps += n
        if s.steps > LIMIT: raise Wrong("too many steps")
    def run(s, body):
        for q in body:
            s.tick()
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
            elif isinstance(q, ast.Break): raise Break()
            elif isinstance(q, ast.Continue): raise Next()
    def put(s, to, v):
        if isinstance(to, ast.Name):
            if to.id in SENSES or to.id in MATHS or len(s.env) > 80: raise Wrong(f"cannot set {to.id}")
            s.env[to.id] = v
        elif isinstance(to, ast.Tuple) and len(to.elts) == len(s.many(v)): [s.put(a, b) for a, b in zip(to.elts, v)]
        else: raise Wrong("only names can be set")
    @staticmethod
    def many(v):
        if not isinstance(v, (list, tuple)): raise Wrong("not a list")
        return v
    @staticmethod
    def number(v):
        if not isinstance(v, (int, float)) or not -1e9 < v < 1e9: raise Wrong("not a usable number")
        return v
    def sum(s, op, a, b):
        a, b = s.number(a), s.number(b)
        f = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b, ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b}.get(type(op))
        if not f: raise Wrong(f"{type(op).__name__} does not exist here")
        return s.number(f())
    def value(s, q):
        s.tick(); k = type(q)
        if k is ast.Constant:
            if q.value is None or isinstance(q.value, bool): return q.value
            if isinstance(q.value, str) and len(q.value) <= LONG: return q.value
            return s.number(q.value)
        if k is ast.Name:
            if q.id in s.env: return s.env[q.id]
            raise Wrong(f"{q.id} is not known")
        if k is ast.Attribute:
            v = s.value(q.value)
            if q.attr not in FIELDS or not isinstance(v, Thing): raise Wrong(f".{q.attr} does not exist" + (" (the thing is None)" if v is None else ""))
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
            a = s.value(q.left)
            for op, p in zip(q.ops, q.comparators):
                b = s.value(p); o = type(op)
                for v in (a, *(s.many(b) if o in (ast.In, ast.NotIn) else [b])):
                    if v is not None and not isinstance(v, (int, float, str, Thing)): raise Wrong("lists cannot be compared")      # comparing nested lists could take for ever
                if o in (ast.Eq, ast.Is): ok = a is b if isinstance(a, Thing) or isinstance(b, Thing) or a is None or b is None else a == b
                elif o in (ast.NotEq, ast.IsNot): ok = a is not b if isinstance(a, Thing) or isinstance(b, Thing) or a is None or b is None else a != b
                elif o in (ast.In, ast.NotIn): ok = (a in s.many(b)) == (o is ast.In)
                else: a, b = s.number(a), s.number(b); ok = {ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b}[o]
                if not ok: return False
                a = b
            return True
        if k is ast.IfExp: return s.value(q.body if s.value(q.test) else q.orelse)
        if k in (ast.List, ast.Tuple) and len(q.elts) <= LONG: v = [s.value(p) for p in q.elts]; return v if k is ast.List else tuple(v)
        if k is ast.Subscript:
            i = s.value(q.slice)
            if not isinstance(i, int): raise Wrong("only whole numbers in [ ]")
            return s.many(s.value(q.value))[i]
        if k is ast.ListComp and len(q.generators) == 1 and not q.generators[0].is_async:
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
                if len(out) > LONG: raise Wrong("text too long")
            return out
        if k is ast.Call and isinstance(q.func, ast.Name):
            name = q.func.id; args = [s.value(p) for p in q.args]
            if q.keywords or len(args) > 12: raise Wrong(f"{name}: too many or named arguments")
            if name in SENSES: s.tick(20); return SENSES[name](s, *args)
            if name in MATHS:
                for v in args if name != "len" else (): [s.number(w) for w in (v if name in ("min", "max") and isinstance(v, (list, tuple)) else [v])]
                if name == "len": s.many(*args)
                return MATHS[name](*args)
            if name == "range": n = [int(s.number(v)) for v in args]; r = range(*n); return list(r[:LONG])
        raise Wrong(f"{getattr(getattr(q, 'func', None), 'id', None) or k.__name__} does not exist here")

    # ---- what it can see ------------------------------------------------------------------------------------------------------------------
    def seen(s, key, blobs):
        """Blobs as Things in the model's units, each with a speed from where the nearest one like it was in the picture before."""
        if key in s.found: return s.found[key]
        if len(s.found) >= LOOKS: raise Wrong("too many different searches")
        x0, y0, w, h = s.view; out = [Thing((b.x - x0) * 1000 / w, (b.y - y0) * 1000 / h, b.w * 1000 / w, b.h * 1000 / h) for b in blobs() if x0 <= b.x <= x0 + w and y0 <= b.y <= y0 + h][:40]; when, old = s.past.get(key, (None, [])); dt = s.eye.t - when if when is not None else 9; free = list(old)
        for o in out if .05 < dt < .7 else ():
            near = min(free, key=lambda p: abs(p.x + p.vx * dt - o.x) + abs(p.y + p.vy * dt - o.y), default=None)
            if near and abs(near.x + near.vx * dt - o.x) + abs(near.y + near.vy * dt - o.y) < 160 and .5 < (near.size + 9) / (o.size + 9) < 2: o.vx, o.vy = (o.x - near.x) / dt, (o.y - near.y) / dt; free.remove(near)
        s.past[key] = (s.eye.t, out); s.past = dict(list(s.past.items())[-20:]); s.found[key] = out; return list(out)
    def find(s, colour):
        e = s.eye
        if isinstance(colour, str):
            if colour.lower() not in follow.HUES: raise Wrong(f"colour {colour[:20]} is not known")
            return s.seen(colour.lower(), lambda: e.blobs(follow.paint(cv2.cvtColor(e.img, cv2.COLOR_BGR2HSV), [colour.lower()])))
        c = np.array([max(0, min(255, s.number(v))) for v in s.many(colour)])
        if len(c) != 3: raise Wrong("a colour has three numbers")
        c = c[::-1]; return s.seen(tuple(c), lambda: e.blobs(cv2.inRange(e.img, tuple(map(float, c - 35)), tuple(map(float, c + 35)))))
    def moving(s): return s.seen("moving", lambda: s.eye.movers(10))
    def things(s): return s.seen("things", lambda: s.eye.objects())
    def myself(s):
        if not s.me.pos: return None
        x0, y0, w, h = s.view; z = (s.me.size or 20) * 1000; return Thing((s.me.pos[0] - x0) * 1000 / w, (s.me.pos[1] - y0) * 1000 / h, z / w, z / h)
    @staticmethod
    def far(a, b):
        if not isinstance(a, Thing) or not isinstance(b, Thing): raise Wrong("dist needs two things")
        return math.hypot(a.x - b.x, a.y - b.y)
    def nearest(s, group, a): return min(s.many(group), key=lambda o: s.far(o, a), default=None)
    def furthest(s, group, a): return max(s.many(group), key=lambda o: s.far(o, a), default=None)
class Break(Exception): pass
class Next(Exception): pass
SENSES = {"find": Autopilot.find, "moving": Autopilot.moving, "things": Autopilot.things, "me": Autopilot.myself, "dist": lambda s, a, b: s.far(a, b), "nearest": Autopilot.nearest, "furthest": Autopilot.furthest}
