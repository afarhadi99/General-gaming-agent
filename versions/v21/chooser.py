"""A general player that lets the decision model (deciders.py) choose what to do next. It is the player of skills.Wander, for games no skill knows, with
its decisions taken over while the model's answers are fresh. When there is none, Wander decides as always, so the model can only be missed, never waited for.

Two ways of asking, at most MOST options each:
  direct   the options are actions: go left, press Space, go left and press Space, click the red thing in row 2, column 3, wait
  guided   the options are aims: go to the yellow things, stay away from the red things, look around, line up and shoot. Our own code does the moving
Where only the pointer plays, both are the same. Drawing, dragging and typing stay with Wander.
In a game that brings nothing for a while the list gets wider: plain directions and keys also when guided, and flat patches that touch other things or hardly
stand out (a door on the floor, an empty plot). Lists that bring points stay as they are."""
import copy
import cv2, numpy as np
import skills
from vision import Blob

MOST, OLD, SIDE = 16, .45, 448                 # options; seconds after which an answer to "what now?" is too old to begin with; longest side of the picture
HOLD = .7                                      # seconds the last choice goes on while no newer one comes. After that Wander decides
DRY = 15.0                                     # seconds without a point before the list gets wider
VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}

def blob(x, y, w, h, c): return Blob(x, y, w, h, w * h, c)
def small(jpeg, side=SIDE):
    """The picture as the model gets it. Runs on the asking thread."""
    i = cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1); k = side / max(i.shape[:2])
    return cv2.imencode(".jpg", cv2.resize(i, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR), [1, 90])[1].tobytes()

def patches(img, k, n=8):
    """Flat areas of one colour with an edge all around, biggest first: (x, y, w, h, colour). Unlike the eye's things they may touch each other."""
    f = max(1, img.shape[1] // 480); q = img[::f, ::f]; k = k * img.shape[1] / q.shape[1]; H, W = q.shape[:2]
    edge = cv2.morphologyEx(q, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)).max(2) > 14; m, lab, st, mid = cv2.connectedComponentsWithStats((~edge).astype(np.uint8), connectivity=4); out = []
    for i in np.argsort(-st[1:, 4])[:60] + 1 if m > 1 else ():
        x, y, w, h, a = st[i]
        if .02 * W < w < .3 * W and .01 * H <= h < .35 * H and a > .6 * w * h and a > .0008 * W * H: out.append(((x + w / 2) * k, (y + h / 2) * k, w * k, h * k, tuple(int(v) for v in q[lab == i].mean(0))))
    return out[:n]

class Chooser(skills.Wander):
    def __init__(s, a, deciders, way="direct"):
        super().__init__(a); s.d, s.how = deciders, way; s.b = copy.copy(a.brief); s.asked, s.now, s.since, s.past, s.tired = {}, None, -9.0, [], {}; s.fresh = False; s.shy = {}; s.sizes = {}; s.wide = s.kept = False; s.begun = a.eye.t; s.liked = None; s.calm, s.run, s.rose = 0.0, 0.0, -99.0; s.count = dict(replies=0, chosen=0)
        s.can = not s.b.types and not (s.pointing and s.b.point & {"drag", "draw", "swipe"}); s.guided = way == "guided" and bool(s.b.dirs)
        s.acts = [k for k in dict.fromkeys([s.b.fire, s.b.jump, s.b.act, *s.keys]) if k and k != "@click" and k not in s.b.avoid][:4]

    # -- what is there to choose from
    def called(s, o):
        """Its colour, and its size only where things of that colour come in two clearly different sizes."""
        c = s.shade(o); m = s.sizes.get(c); return c if m is None else ("small " if max(o.w, o.h) < m else "big ") + c
    def measure(s, things):
        by = {}
        for o in things: by.setdefault(s.shade(o), []).append(max(o.w, o.h))
        for c, v in by.items():
            if c not in s.sizes and max(v) > 2.5 * min(v): s.sizes[c] = (max(v) * min(v)) ** .5      # stays for the rest of the game, so that names do not change under way
    def place(s, x, y): return f"row {min(4, int(4 * y / s.eye.H) + 1)}, column {min(4, int(4 * x / s.eye.W) + 1)}"
    def found(s):
        """The separate things on the screen, without us, writing and scenery."""
        e = s.eye; text = s.a.watcher.boxes(); me = s.me.pos
        return [o for o in e.tracks if o.area > .00015 * e.W * e.H and o.w < .4 * e.W and o.h < .4 * e.H and o.id != s.avatar.id and not (me and abs(o.x - me[0]) + abs(o.y - me[1]) < 6) and not any(abs(o.x - x) < w and abs(o.y - y) < h for x, y, w, h in text)]
    def extra(s, things):
        """Patches that are not among the things already."""
        me = s.me.pos; return [q for q in patches(s.eye.img, s.eye.k) if all(abs(o.x - q[0]) > .3 * max(o.w, q[2]) or abs(o.y - q[1]) > .3 * max(o.h, q[3]) for o in things) and not (me and abs(me[0] - q[0]) < q[2] / 2 and abs(me[1] - q[1]) < q[3] / 2) and not any(abs(q[0] - x) < w and abs(q[1] - y) < h for x, y, w, h in s.a.watcher.boxes())]
    def options(s):
        """{name: (description, what it means)}"""
        s.wide = s.kept or s.eye.t - max(s.rose, s.begun) > DRY                  # counted across restarts: who loses quickly brings nothing either
        b, out = s.b, {}; things = sorted(s.found(), key=lambda o: -o.area); s.measure(things); ways = [w for w in VEC if b.dirs.get(w)]; led = any(str(b.dirs[w]).startswith("@") for w in ways)
        if s.guided:
            n = {}
            for o in things: n.setdefault(s.called(o), []).append(o)
            for k, os in sorted(n.items(), key=lambda q: len(q[1]) > 12)[:4 if s.wide else 6]:
                where = "at " + "; ".join(s.place(o.x, o.y) for o in os[:3]); out[f"go to the {k} things"] = where, ("to", k); out[f"stay away from the {k} things"] = where, ("from", k)
            if s.b.fire or s.b.fire_dirs or s.b.clicks_act: out["line up with the nearest enemy and shoot"] = None, ("shoot", None)
            out["look around"] = "walk to places we have not been", ("explore", None)
            if s.wide and not led:
                for w in ways: out[f"go {w}"] = None, ("go", w, None)
                for k in s.acts[:1]: out[f"press {k}"] = None, ("go", None, k)
                for x, y, w, h, c in s.extra(things)[:max(0, MOST - 1 - len(out))]: out[f"go to the {s.shade(blob(x, y, w, h, c))} patch in {s.place(x, y)}"] = None, ("spot", x, y, w, h, c)
        else:
            if not led:
                for w in ways: out[f"go {w}"] = None, ("go", w, None)
            for k in s.acts:
                out[f"press {k}"] = None, ("go", None, k)
                for w in ways if not led and k == s.acts[0] and not s.steps else (): out[f"go {w} and press {k}"] = None, ("go", w, k)
            for w, k in (b.fire_dirs or {}).items(): out[f"shoot {w}"] = None, ("go", None, k)
            if led or s.pointing or b.clicks_act:
                do = "move the pointer to" if led and not b.clicks_act else "click"; room = MOST - 1 - len(out)
                if s.pointing: things = things + [type("Spot", (), dict(x=x, y=y, w=0, h=0, vx=0.0, vy=0.0, area=0, color=None))() for x, y in s.eye.buttons() if all(abs(o.x - x) > .5 * o.w or abs(o.y - y) > .5 * o.h for o in things)]
                if s.wide: things = things[:8] + [blob(*q) for q in s.extra(things)] + things[8:]
                for o in things:
                    if room <= 0: break
                    k = f"{do} the {s.called(o) + ' thing' if o.color is not None else 'button'} in {s.place(o.x, o.y)}"
                    if k not in out: out[k] = None, ("at", o.x + .3 * o.vx, o.y + .3 * o.vy, do == "click"); room -= 1
        out["wait"] = "do nothing for a moment", ("wait",); t = s.eye.t; keep = {k: v for k, v in out.items() if s.tired.get(k, -9) < t}
        keep = keep if len(keep) > 1 else out; return dict(list(keep.items())[:MOST - 1] + [("wait", out["wait"])] if len(keep) > MOST else keep.items())
    def state(s):
        b = s.b; lines = [f"The game: {s.a.brief.text}", "The picture is the game now. It has rows 1 (top) to 4 (bottom) and columns 1 (left) to 4 (right)."]; me = s.me.pos; t = s.eye.t
        if me: lines.append(f"We are in {s.place(*me)}.")
        ok = [w for w, v in VEC.items() if b.dirs.get(w) and t - s.obeyed.get(v, -99) < 30]
        if ok: lines.append("Seen to work: " + ", ".join(f"going {w}" for w in ok) + ".")
        if s.past: lines.append("Our last choices: " + "; ".join(f"{k} ({'the score rose' if won else 'no points'})" for k, won in s.past[-3:]) + ".")
        if s.a.watcher.sure: lines.append(f"Score so far: {s.a.watcher.points}.")
        return "\n".join(lines)

    # -- every reply
    def do(s):
        s.count["replies"] += 1
        if not s.can: return super().do()
        t = s.eye.t
        if not s.guided: s.eye.pair(s.eye.things()) if s.b.dirs else s.eye.track(s.eye.things()); s.b.dirs and s.feel()          # steer() looks by itself, we have to do it here
        s.listen(t); s.put(t)
        if s.now is None or t - s.since > HOLD: s.now = s.liked = None; s.fresh = False; return s.own()
        s.count["chosen"] += 1; s.why = f"{s.how}: {s.now[0]} ({s.now[2]:.2f})"; return s.play(s.now[1])
    def own(s):
        """Wander's own reply. The things were tracked already, and tracking the same picture twice would stop them all."""
        if s.guided: return super().do()
        e, me = s.eye, s.me.pos; e.pair = e.track = lambda new=None: e.tracks; e.things = lambda: e.tracks; s.feel = lambda: me
        try: return super().do()
        finally: del e.pair, e.track, e.things, s.feel
    def listen(s, t):
        won = s.got > 0 and s.a.watcher.sure
        if won: s.rose = t; s.kept = s.kept or s.wide                          # what brought points stays on offer
        if won and s.past: s.past[-1] = (s.past[-1][0], True)
        got = s.d.answer("act")
        if not got or got[2] > OLD or got[0] not in s.asked: return
        k, p, _ = got
        if s.now is None or s.now[0] != k: s.run = t; s.past = s.past[-5:] + [(k, False)]
        if t - max(s.run, s.rose) > (3 if s.pointing or k == "wait" else 8): s.tired[k] = t + 3          # it has had its chance: leave it out for a while
        s.now, s.since, s.fresh = (k, s.asked[k][1], p), t, True
    def put(s, t):
        o = s.options(); jpeg = s.a.jpeg
        if len(o) > 1 and s.d.ask("act", s.state(), "Which of these is best for the score right now?", {k: v[0] for k, v in o.items()}, lambda: small(jpeg)): s.asked = o
    def likes(s, o):
        if s.liked and (o.id == -1 if s.liked == "spot" else s.called(o) == s.liked): return 2.0
        return -2.0 if s.shy.get(s.called(o), -9) > s.eye.t else super().likes(o)
    def play(s, what):
        b, p, t, first = s.b, s.prog(), s.eye.t, s.fresh; s.fresh = False; kind = what[0]
        if kind == "wait":
            if s.guided: s.eye.pair(s.eye.things()); s.feel()
            s.push = (0, 0); return p.hold((), 200)
        if kind in ("to", "from", "explore", "shoot"):
            s.liked = what[1] if kind == "to" else None
            if kind == "from": s.shy[what[1]] = t + 3; s.liked = None
            plan = {"to": "fetch", "from": "flee", "explore": "explore", "shoot": "level" if abs(s.flow[0]) > abs(s.flow[1]) else "under"}[kind]
            if s.plan != plan: s.plan, s.gain, s.turn = plan, 0.0, 0.0
            s.until = t + 1; why = s.why; r = s.steer(); s.why = why; return r
        if kind == "spot":                                                     # a thing that is not there for the eye: put it among the others while we steer
            e, b0, pair = s.eye, blob(*what[1:]), s.eye.pair; b0.id, b0.age = -1, 9; s.liked = "spot"; s.plan, s.until, why = "fetch", t + 1, s.why
            def with_it(new): e.tracks = [o for o in e.tracks if o.id != -1]; pair(new); e.tracks = e.tracks + [b0]
            e.pair = with_it
            try: r = s.steer()
            finally: del e.pair; e.tracks = [o for o in e.tracks if o.id != -1]
            s.why = why; return r
        if kind == "at":
            _, x, y, click = what; s.push = (0, 0)
            if not click: return p.hold((), 200, (x, y))
            return p.click(x, y) if first else p.hold((), 200)
        if s.guided: s.eye.pair(s.eye.things()); s.feel()
        way, k = what[1:]; s.push = VEC[way] if way else (0, 0); keys = [b.dirs[way]] if way else []
        if s.steps: return p.hold(keys + [k], 100).hold((), 100) if first else p.hold((), 200)                  # one press, one step: never more than was chosen
        if k and k == b.fire: return p.hold(keys + [k], 200)
        return p.hold(keys + [k], 150).hold(keys, 50) if k else p.hold(keys, 200)
