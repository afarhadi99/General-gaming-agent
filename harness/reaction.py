"""Quick-reaction games: hit or slice what appears, catch what falls, press a key as its note reaches the line, and click to buy
helpers that click. All four share one way of seeing: learn what the empty scene looks like, and call everything else a thing. Things
that look alike are one kind, and each kind earns its name by what follows when we hit it: the score moves, a life is lost, or nothing."""
import re, cv2, numpy as np
from skills import Skill, Luck
COLOURS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "white", "grey", "black")
NOUNS = {   # the colour people usually give a thing, for telling good from bad before we have tried either
    "bomb|mine|coal|spike\\w*|dynamite|soot|bat|crow|spider|grenade": "black", "rock|stone|boulder|robot|anvil|knife|knives|trap": "grey", "skull|bone|ghost|egg|snow\\w*|pearl|milk|feather": "white", "poison|venom": "purple green",
    "fire|flame|heart|apple|strawberr\\w*|cherr\\w*|tomato\\w*|lava": "red", "orange|pumpkin|carrot|basketball": "orange", "banana|lemon|coin|gold|golden|star|honey|cheese|chick|duck": "yellow", "leaf|leaves|frog|slime|lime|clover|cactus|watermelon": "green",
    "diamond|gem|ice|water|raindrop|drop": "blue", "grape|plum|eggplant": "purple", "candy|pig|donut": "pink", "mole|nut|acorn|cookie|chocolate|poop|mud|log": "brown"}
BAD = r"\b(?:avoid\w*|dodg\w*|don't|do not|never|not (?:touch|hit|click|catch|slice)|beware|except|costs?|loses?|losing|ends? (?:the|your)|hurts?|explod\w*|penalt\w*|minus|deadly|bad)\b"

def words(text):
    """Colours of good and of bad things, from the nouns and colours in the brief. A clause such as "a mole that gets away costs a life" is about missing it."""
    good, bad = {}, {}
    for part in re.split(r"[.;:!]|, (?:and|but|so) |, | and so does | but ", text.lower()):
        found = [c for c in COLOURS if re.search(rf"\b{c}\b", part)] + [c for p, cs in NOUNS.items() if re.search(rf"\b(?:{p})e?s?\b", part) for c in cs.split()]
        missed = re.search(r"\b(?:miss\w*|gets? (?:away|past)|escap\w*|falls? (?:out|to|past)|gets? through|leaves?)\b", part); to = bad if re.search(BAD, part) and not missed else good
        for c in found: to[c] = to.get(c, 0) + 1
    if re.search(r"\bbombs?\b|\bdynamite\b", text.lower()): bad["black"] = bad.get("black", 0) + 1; good.pop("black", None)
    return {c for c in good if c not in bad}, {c for c in bad if c not in good}

def shades(px):
    """How much of some pixels (BGR, n by 3) is each of the named colours."""
    q = cv2.cvtColor(px.reshape(1, -1, 3), cv2.COLOR_BGR2HSV)[0].astype(int); h, s, v = q.T; n = np.select([(v < 60) | (v < 88) & ((s < 90) | (h > 86) & (h < 150)), (s < 60) & (v > 185), s < 60, (h < 8) | (h > 172), (h < 21) & (v > 175), h < 21, h < 35, h < 86, h < 129, h < 150], [10, 8, 9, 0, 1, 7, 2, 3, 4, 5], 6)
    return np.bincount(n, minlength=11) / max(1, len(n))
def look_of(px):
    """The colours of a thing as a blurred count, so that a turn or a change of light makes little difference."""
    q = px.astype(int) // 43; c = np.bincount(q[:, 0] * 36 + q[:, 1] * 6 + q[:, 2], minlength=216).reshape(6, 6, 6).astype(float)
    for ax in range(3): p = np.pad(c, [(1, 1) if a == ax else (0, 0) for a in range(3)]); c = .5 * c + .25 * (p.take(range(0, 6), ax) + p.take(range(2, 8), ax))
    return np.sqrt(c.ravel() / c.sum())

def top(a): b, g, r = cv2.split(a); return cv2.max(cv2.max(b, g), r)                      # the largest difference over the three colours

class Kind:
    """Things that look alike, and what came of hitting them."""
    def __init__(s, look, shade, size): s.size = size; s.look, s.shade, s.seen, s.n, s.good, s.loss, s.over, s.tough, s.mine, s.scrap, s.move = look, shade, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, .5, None
class Thing:
    def __init__(s, x, y, w, h, area, kind, t): s.x, s.y, s.w, s.h, s.area, s.kind, s.path, s.born, s.hit, s.lost, s.debris, s.fit, s.ink, s.dire, s.keep = x, y, w, h, area, kind, [(t, x, y, area)], t, -9.0, 0, 0.0, None, None, -9.0, 1; s.rose = False; s.first = y; s.tried = 0
    def motion(s, fall):
        """Place, speed and pull (only up and down) from its last places. Leaves out places where it was still half hidden. With few places the pull
        is the one usual here."""
        if s.fit and s.fit[0] == (len(s.path), s.path[-1][0], fall): return s.fit[1]
        p = s.sure()[-5:]; t0 = p[-1][0]
        if len(p) < 2 or max(abs(q[1] - p[0][1]) + abs(q[2] - p[0][2]) for q in p) < 5: out = (t0, p[-1][1], p[-1][2], 0.0, 0.0, 0.0)
        else:
            T = np.array([q[0] - t0 for q in p]); X = np.array([q[1] for q in p]); Y = np.array([q[2] for q in p]); A = np.c_[np.ones(len(p)), T]; (x, vx), (y, vy) = np.linalg.lstsq(A, X, rcond=None)[0], np.linalg.lstsq(A, Y, rcond=None)[0]; g = 0.0
            if len(p) > 2 or fall: B = np.vstack([np.c_[A, .5 * T * T], [0, 0, .012]]); y, vy, g = np.linalg.lstsq(B, np.r_[Y, .012 * fall], rcond=None)[0]
            out = (t0, float(x), float(y), float(vx), float(vy), float(g))
        s.fit = ((len(s.path), s.path[-1][0], fall), out); return out
    def sure(s): a = s.path[-1][3]; return [q for q in s.path if .6 * a < q[3] < 1.7 * a]                       # places seen at its present size: not half hidden, not run together with a neighbour
    def firm(s): return len(s.sure())
    def at(s, t, fall=0.0): t0, x, y, vx, vy, g = s.motion(fall); d = t - t0; return x + vx * d, y + vy * d + .5 * g * d * d
    def speed(s, fall=0.0): return s.motion(fall)[3:5]

class Scene:
    """The empty scene, learned pixel by pixel as the colour seen most of the time, and the things in front of it, followed from picture to picture."""
    def __init__(s, eye): s.e = eye; s.bg = None; s.things = []; s.kinds = []; s.fall = 0.0; s.falls = []; s.since = 0.0; s.new = False; s.lively = .5; s.guard = None; s.album = []; s.saved = 0.0; s.i = 0
    def reset(s): s.bg = s.e.img.copy(); s.cand = s.bg.copy(); s.n = np.ones(s.bg.shape[:2], np.int16); s.m = np.zeros(s.bg.shape[:2], np.int16); s.things = []; s.since = s.e.t
    def save(s):
        """Keep the empty scene of a game in full swing, to have it back at once after a menu or a dimmed screen."""
        if s.e.t - s.since < 4 or s.e.t - s.saved < 4 or s.bg is None: return
        s.saved = s.e.t; s.album = [a for a in s.album if a.shape == s.bg.shape and s.off(a, s.bg) > .1][-2:] + [s.bg.copy()]
    @staticmethod
    def off(a, b): return float((top(cv2.absdiff(a[::2, ::2], b[::2, ::2])) > 16).mean())
    def recall(s):
        """Is this a scene we know? Then things are what differs from that, not from the last screen."""
        img = s.e.img; known = [(s.off(a, img), i) for i, a in enumerate(s.album) if a.shape == img.shape]
        if known and min(known)[0] < min(.12, .5 * s.off(s.bg, img)): a = s.album[min(known)[1]]; s.reset(); s.bg = a.copy(); s.n[:] = 20; return True
        return False
    def see(s, hide=None):
        e = s.e; img = e.img; s.new = False
        if s.bg is None or s.bg.shape != img.shape: s.reset(); s.new = True; return s.things
        if e.prev_img is not None and float((top(cv2.absdiff(img, e.prev_img)) > 26).mean()) > .3: s.reset(); s.recall(); s.new = True; return s.things
        s.i += 1
        if s.i % 3 == 0: s.recall()
        same = top(cv2.absdiff(img, s.bg)) < 18; as_c = top(cv2.absdiff(img, s.cand)) < 18; s.n = np.where(same, np.minimum(s.n + 1, 40), np.maximum(s.n - 1, 0)).astype(np.int16)
        s.m = np.where(as_c, s.m + 1, 1).astype(np.int16); s.cand[~as_c] = img[~as_c]; swap = (s.m > s.n) & ~same
        if s.guard: x0, y0, x1, y1 = (max(0, int(v / e.k)) for v in s.guard); swap[y0:y1, x0:x1] = False                       # we stand here: not part of the scene, however long we stay
        if swap.any(): s.bg[swap] = s.cand[swap]; s.n[swap] = np.minimum(s.m[swap], 40)
        k3 = np.ones((3, 3), np.uint8); d = top(cv2.max(cv2.subtract(cv2.erode(s.bg, k3), img), cv2.subtract(img, cv2.dilate(s.bg, k3)))); m = (d > 24).astype(np.uint8)
        if hide is not None: m[hide] = 0
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); s.mask = m
        n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8); H, W = m.shape; now = []; k = e.k
        for i in (np.argsort(-st[1:, 4], kind="stable")[:40] + 1) if n > 1 else ():
            x, y, w, h, a = (int(v) for v in st[i])
            if a < .0004 * W * H or w > .4 * W or h > .5 * H: continue
            px = img[y:y + h, x:x + w][(lab[y:y + h, x:x + w] == i) & (d[y:y + h, x:x + w] > 24)]
            if len(px) < 8 or a < .2 * w * h or max(w, h) > 7 * min(w, h): continue                    # a stroke, a thin bar
            few = px[::max(1, len(px) // 600)]; now.append(Thing((x + w / 2) * k, (y + h / 2) * k, w * k, h * k, a * k * k, s.kind(few, a), e.t)); now[-1].ink = shades(few) * len(px)
        s.follow(now); return s.things
    def kind(s, px, size):
        v = look_of(px); best = max(s.kinds, key=lambda q: float(q.look @ v) - .2 * max(0, abs(np.log(size / q.size)) - .35), default=None)
        if best is None or float(best.look @ v) < .9 or not .6 < size / best.size < 1.7:
            if len(s.kinds) >= 40: s.kinds.remove(min(s.kinds, key=lambda q: q.seen + 20 * q.n))
            best = Kind(v, shades(px), size); s.kinds.append(best)
        elif best.seen < 60: r = 1 / (best.seen + 2); best.size += r * (size - best.size); best.look = best.look + r * (v - best.look); best.look /= np.linalg.norm(best.look); best.shade = best.shade + r * (shades(px) - best.shade)
        best.seen += 1; return best
    def follow(s, now):
        t = s.e.t; W = s.e.W; pairs = []
        for i, o in enumerate(s.things):
            ox, oy = o.at(t, s.fall); reach = max(.5 * max(o.w, o.h), (.05 if o.firm() > 1 else .14) * W)
            for j, q in enumerate(now):
                d = min(np.hypot(q.x - ox, q.y - oy), np.hypot(q.x - o.x, q.y - o.y) + .2 * reach)
                if d < reach and .3 < (q.area + 20) / (o.area + 20) < 3.4 or d < .3 * max(o.w, o.h): pairs.append((d + (0 if q.kind is o.kind else .5 * reach), i, j))
        a, b = set(), set(); keep = []
        for d, i, j in sorted(pairs):
            if i in a or j in b: continue
            a.add(i); b.add(j); o, q = s.things[i], now[j]; o.x, o.y, o.w, o.h, o.area, o.lost = q.x, q.y, q.w, q.h, q.area, 0; o.path = o.path[-5:] + [(t, q.x, q.y, q.area)]
            o.kind, o.ink = q.kind, q.ink
            keep.append(o)
            if len(o.path) == 2: went = abs(q.x - o.path[0][1]) + abs(q.y - o.path[0][2]) > .025 * W; s.lively = .93 * s.lively + .07 * went; o.kind.move = float(went) if o.kind.move is None else .7 * o.kind.move + .3 * went
            if len(o.path) >= 3:
                (t0, _, y0, _), (t1, _, y1, _), (t2, _, y2, _) = o.path[-3:]
                if abs(y2 - y0) > .03 * s.e.H: s.falls = s.falls[-60:] + [((y2 - y1) / (t2 - t1) - (y1 - y0) / (t1 - t0)) / (.5 * (t2 - t0))]
        if len(s.falls) > 8: g = float(np.median(s.falls)); s.fall = g if g > .25 * s.e.H and np.percentile(s.falls, 25) > .1 * s.e.H else 0.0
        for i, o in enumerate(s.things):
            if i not in a and o.lost < o.keep and len(o.path) > 1: o.lost += 1; o.x, o.y = o.at(t, s.fall); keep += [o] * (0 < o.x < W and 0 < o.y < s.e.H)      # hidden for a moment
        s.things = keep + [q for j, q in enumerate(now) if j not in b]

class Bells:
    """Small places that change now and then while what is around them stands still: score, lives, clock. Which of them rings when we hit something tells what it was worth."""
    R, C = 50, 80
    def __init__(s): s.busy = None; s.n = 0; s.lab = None; s.places = []; s.rang = {}
    def look(s, e):
        moved = cv2.resize((e.diff > 25).astype(np.float32), (s.C, s.R), interpolation=cv2.INTER_AREA) > .06; s.n += 1; s.rang = {}
        if s.busy is None: s.busy = np.zeros(moved.shape, np.float32)
        if moved.mean() > .25: return
        s.busy += (moved - s.busy) * max(.004, 1 / (s.n + 5))
        if s.n % 25 == 10:
            m = cv2.morphologyEx((s.busy > .004).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8)); k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); old = s.places; s.places = []; s.lab = np.zeros_like(lab)
            for i in range(1, k):
                x, y, w, h, a = st[i]
                if w <= 16 and h <= 5 and len(s.places) < 12:
                    c = (x + w / 2, y + h / 2); was = next((q for q in old if abs(q["c"][0] - c[0]) < 3 and abs(q["c"][1] - c[1]) < 2), None); s.places.append({"c": c, "rate": was["rate"] if was else float(s.busy[lab == i].max()), "hit": was["hit"] if was else 0.0, "tries": was["tries"] if was else 0.0, "id": was["id"] if was else (round(c[0]), round(c[1]), s.n)}); s.lab[lab == i] = len(s.places)
        for i, q in enumerate(s.places): on = bool(moved[s.lab == i + 1].any()); q["rate"] += .02 * (on - q["rate"]); s.rang[q["id"]] = on
    def told(s, rung):
        """Something was hit, and these places rang after it. Returns (the score moved, a life was lost), as far as we know the places."""
        good = loss = 0.0
        for q in s.places: q["tries"] = .97 * q["tries"] + 1; q["hit"] = .97 * q["hit"] + (q["id"] in rung)
        score = s.score()
        if score is None: return None, 0.0
        for q in s.places:
            if q["id"] in rung:
                if q is score: good = 1.0
                elif q["rate"] < .06 and q["hit"] / q["tries"] < .4: loss = 1.0
        return good, loss
    def score(s):
        ok = [q for q in s.places if q["tries"] > 3 and q["hit"] / q["tries"] > .35 + 2 * q["rate"]]; return max(ok, key=lambda q: q["hit"] / q["tries"] - 2 * q["rate"], default=None)

class Round(Skill):
    """Notices when a round has ended and starts the next one at once: a button that was not there during play is the way on."""
    def __init__(s, a): super().__init__(a); s.live = -9.0; s.usual = []; s.peeked = -9.0; s.asked = -9.0; s.pressed = []; s.in_game = False
    def awake(s, on):
        """Call every step, with whether the game is clearly running. Returns a click when it has clearly stopped."""
        t = s.eye.t; s.live = t if on else s.live; s.in_game = t - s.live < 2; W = s.eye.W
        if s.live < 0: return None
        if on:
            s.pressed = []; s.scene.save()
            if t - s.peeked > 4: s.peeked = t; s.usual = [b for b in s.usual[-20:] if b not in s.usual[-20:][:6]] + s.eye.buttons()
            return None
        if t - s.live < 1.3 or t - s.asked < 1.1: return None
        keys = [k for g, k in s.b.again + s.b.first if g == "key"]
        if keys and s.pressed.count("key") <= s.pressed.count("other"): s.pressed.append("key"); s.asked = t; s.a.still_since = t; s.why = "the round is over: press " + keys[0]; p = s.prog().tap(keys[0], 100, 200); p.commit = True; return p
        s.pressed.append("other"); new = [b for b in s.eye.buttons() if all(abs(b[0] - u[0]) + abs(b[1] - u[1]) > .04 * W for u in s.usual)]; new = [b for b in new if s.pressed.count((round(b[0] / 20), round(b[1] / 20))) < 2]
        if not new and t - s.live > 2 and any(m[0] == "click" for m in s.b.again): new = [(s.eye.W / 2, s.eye.H / 2)] * (s.pressed.count("middle") < 3); s.pressed.append("middle")      # "click to play again", and nothing looks like a button
        if not new: return None
        b = new[0]; s.pressed.append((round(b[0] / 20), round(b[1] / 20))); s.asked = t; s.a.still_since = t; s.why = "the round is over: click the new button"; p = s.prog().click(*b).hold((), 200); p.commit = True; return p

class Reactor(Round):
    """What the hitting and the catching share: things, what they are worth, and waking up a game that has ended."""
    def __init__(s, a): super().__init__(a); s.scene = Scene(a.eye); s.bells = Bells(); s.good, s.bad = words(s.b.text); s.open = []; s.wins = -9.0; s.n = 0; s.last_new = -9.0; s.blows = []; s.entry = []; s.dark = 0.0; s.darks = []; s.trail = []; s.heed = s.b.has(BAD)
    def marks(s): return [(o.x, o.y, (0, 255, 0) if s.worth(o.kind) > 0 else (0, 0, 255)) for o in s.scene.things]
    def fear(s, k):
        """How bad a kind looks from the brief alone: from -1, the colour of something good, to 1."""
        if not s.bad: return 0.0
        f = lambda names: sum(k.shade[COLOURS.index(c)] for c in names); return float(np.clip(2 * f(s.bad) - f(s.good), -1, 1))
    def worth(s, k):
        f = s.fear(k); n = k.n + 1.5; blame = .15 if s.bad and f < .2 else 1                        # the brief says what is bad, and this is not it: chance, probably
        return (k.good + 1.5 * (.7 - 2.2 * max(0, f - .3) + .2 * max(0, -f))) / n - blame * (1.5 * k.loss + 4 * k.over) / n
    def grim(s, o):
        """Is something bad in this thing, perhaps hidden behind something good? Counts its bad-coloured spots against those of the bad things seen whole."""
        ink = sum(o.ink[COLOURS.index(c)] for c in s.bad); proven = o.kind.n > 1.5 and o.kind.good > .5 * o.kind.n; bad = s.worth(o.kind) < .12 and s.fear(o.kind) + o.kind.over + o.kind.loss > .2 or not proven and (s.fear(o.kind) > .4 or s.dark > 0 and ink > max(.6 * s.dark, .13 * o.ink.sum()))
        if bad: o.dire = s.eye.t; o.keep = 4
        return bad or s.eye.t - o.dire < .5
    def sense(s):
        """Look, and settle what came of earlier hits."""
        e = s.eye; s.n += 1; hide = None; s.bells.look(e)
        if s.bells.places:
            full = cv2.resize((s.bells.lab > 0).astype(np.uint8), (e.img.shape[1], e.img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0; hide = full
        things = s.scene.see(hide); rung = {i for i, on in s.bells.rang.items() if on}
        if s.scene.new:
            if e.t - s.last_new > 1:
                late = [h for h in s.open if e.t - h[0] < 1.2]
                for h in late: h[1].over += 1 / len(late)
            for h in s.open: h[1].n += 1
            s.open = []; s.last_new = e.t
        keep = []
        for h in s.open:                                                            # (when it landed, kind, places that rang since, the thing)
            if e.t > h[0]: h[2].update(rung)
            if e.t - h[0] < .55: keep.append(h); continue
            good, loss = s.bells.told(h[2]); h[1].n += 1; gone = h[3] not in things; h[1].tough += (not gone)
            h[1].good += (.6 if gone else .1) if good is None else good; h[1].loss += loss
            if good or good is None and gone: s.wins = e.t
        s.open = keep; at = s.trail[-1] if s.trail else None
        for o in things:
            if s.bad and not o.lost and s.fear(o.kind) > .5 and o.firm() > 2: n = sum(o.ink[COLOURS.index(c)] for c in s.bad); s.darks = s.darks[-20:] + [n]; s.dark = float(np.median(s.darks))
            if not o.rose and not o.lost and o.firm() > 1 and o.speed(s.scene.fall)[1] < -.2 * e.H: o.rose = True; o.kind.scrap *= .5; s.entry = s.entry[-15:] + [o.first]              # pieces do not fly up
            if len(o.path) > 1 or o.born != e.t: continue
            close = any(-.1 < e.t - z[0] < .5 and np.hypot(o.x - z[1], o.y - z[2]) < .06 * e.W + .8 * z[3] for z in s.blows); o.kind.scrap += .1 * (1 - o.kind.scrap) if close else -.25 * o.kind.scrap
            if close and o.kind.scrap > .5: o.debris = e.t + (1.2 if s.scene.lively > .6 else .4)       # looks like the pieces that are left when we hit something
            if at: k = o.kind; k.mine += .15 * ((np.hypot(o.x - at[0], o.y - at[1]) < .06 * e.W) - k.mine)      # what always appears where we point is our own hammer, or a "+10"
        s.blows = [z for z in s.blows if e.t - z[0] < .6]; s.trail = s.trail[-3:] + [s.a.cursor or (0, 0)]
        for k in s.scene.kinds:
            if k.n > 12: f = 12 / k.n; k.n, k.good, k.loss, k.over, k.tough = (v * f for v in (k.n, k.good, k.loss, k.over, k.tough))
        return things
    def struck(s, o, t):
        x, y = o.at(t, s.scene.fall); s.blows.append((t, x, y, max(o.w, o.h))); again = t - o.hit < .5; o.hit = t; o.tried += 1
        if not again: s.open.append([t, o.kind, set(), o])
    def game_over(s):
        for h in s.open: h[1].over += .5 / len(s.open); h[1].n += 1
        s.open = []

class Targets(Reactor):
    """Click, or slice, what appears: the most valuable first, then what leaves soonest. Two clicks fit in one reply, aimed at where things will be."""
    name = "targets"
    def __init__(s, a):
        super().__init__(a); b = s.b; s.cut = bool(b.point & {"drag", "swipe", "draw"}) and b.has(r"\bslic\w*|\bslash\w*|\bcut\w*|\bswip\w*|\bdrag\b"); s.crowd = np.zeros(8); s.moved = -9.0; s.doors = {}; s.picked = -9.0
        go = " ".join(q for q in re.split(r"(?<=[.;!])\s+", b.text) if re.search(r"\bstart|\bbegin", q.lower())); s.go = words(go)[0]; s.mid = bool(re.search(r"\bmiddle\b|\bcent(?:er|re)\b", go.lower()))
    def place(s, o): return round(o.x / (.08 * s.eye.W)), round(o.y / (.08 * s.eye.W))
    def ready(s):
        W, H = s.eye.W, s.eye.H; t = s.eye.t; out = []
        for o in s.things:
            v = s.worth(o.kind)
            if o.lost or t < o.debris and o.kind.scrap > .5 or s.trail and np.hypot(o.x - s.trail[-2 if len(s.trail) > 1 else -1][0], o.y - s.trail[-2 if len(s.trail) > 1 else -1][1]) < .02 * W and not s.cut and t - o.born < .3 and o.kind.mine > .2 or o.kind.mine > .5 or o.firm() < 2 and (s.cut or (s.scene.lively if o.kind.move is None else o.kind.move) > .6) or t - o.hit < (.08 if s.cut else .38) or max(o.w, o.h) < .02 * W or v < .12 or s.grim(o): continue
            if s.cut and o.kind.scrap > .55 and not o.rose: v *= .3                             # a piece, probably: only when there is nothing better
            if s.cut and max(map(abs, o.speed(s.scene.fall))) < 15:                       # it hangs still: a mark, or a choice in a menu. Take what the brief says starts the game, and not the same thing over and over
                if s.scene.lively > .6 and o.firm() > 2 and not s.scene.new and t - s.moved < 2.5: continue
                if t - s.picked < .9 or o.firm() < 3: continue                                                      # one choice at a time, then see what comes of it
                v += sum(o.kind.shade[COLOURS.index(c)] for c in s.go) - .4 * s.doors.get(s.place(o), 0) + s.mid * (.6 - 2 * abs(o.x / W - .5))
            elif s.cut and o.firm() > 2: s.moved = t
            x, y = o.at(t + .25, s.scene.fall)
            if not (0 < x < W and 0 < y < H): continue
            vx, vy = o.speed(s.scene.fall); left = 9.0
            if abs(vx) + abs(vy) > .04 * W:
                for d in (.4, .6, .8, 1.0): 
                    q = o.at(t + d, s.scene.fall)
                    if not (0 < q[0] < W and 0 < q[1] < H): left = d; break
            else: left = max(.5, 3 - (t - o.born))
            out.append((-(v * (1 + 1 / (left + .3))) * (1 if s.cut else .6 ** o.tried), o.born, o))                       # hit before and still here: scenery, or something tough. It can wait
        out.sort(key=lambda q: q[:2]); return [q[2] for q in out]
    def step(s):
        s.things = s.sense(); p = s.prog(); t = s.eye.t; todo = s.ready(); go = s.awake(any(o.born == t and s.worth(o.kind) > .12 for o in s.things) and not s.scene.new and t - s.scene.since > .5)
        if go: return go
        s.why = f"{len(todo)} of {len(s.things)} things"
        return s.slice(p, todo) if s.cut else s.click(p, todo)
    def click(s, p, todo):
        t = s.eye.t
        for i, o in enumerate(todo[:2]):
            at = o.at(t + .22 + .1 * i, s.scene.fall); p.hold((), 50, at, "left").hold((), 50, at); s.struck(o, t + .2 + .1 * i)
        return p.hold((), 200 - p.ms, s.park()) if p.ms < 200 else p
    def park(s):
        """Between hits the pointer waits at the quietest place on the edge, so that a hammer drawn there hides nothing."""
        W, H = s.eye.W, s.eye.H; P = [(.03, .97), (.97, .97), (.5, .97), (.03, .5), (.97, .5), (.03, .2), (.97, .2), (.5, .03)]
        for o in s.things:
            if not o.lost and o.kind.mine < .5: s.crowd = .999 * s.crowd + [np.hypot(o.x - x * W, o.y - y * H) < .1 * W + .5 * max(o.w, o.h) for x, y in P]
        x, y = P[int(s.crowd.argmin())]; return x * W, y * H
    def slice(s, p, todo):
        """One stroke through up to two things, not reaching past the edge where new ones, perhaps bad ones, are about to come in, in whichever slanting direction keeps clear of the bad ones."""
        t = s.eye.t; f = s.scene.fall; still = lambda o: max(map(abs, o.speed(f))) < 15; todo = todo[:1] if todo and still(todo[0]) else [o for o in todo if not still(o)]; edge = float(np.median(s.entry)) + .02 * s.eye.H if s.bad and len(s.entry) > 3 else 9e9; todo = [o for o in todo if o.at(t + .3, f)[1] < edge]; foes = [o for o in s.things if s.grim(o) and (o.firm() < 3 or max(map(abs, o.speed(f))) > 15)]; best = None      # a bad thing that never moves is part of a menu
        if not todo: return p.hold((), 200)
        for n in range(min(2, len(todo)), 0, -1):
            for i in range(16):
                a = i * np.pi / 4 + .4; wide = 1.2 if i < 8 else .55; r = wide * max(todo[0].w, todo[0].h); x, y = todo[0].at(t + .3, f); q = [(x - r * np.cos(a), y - r * np.sin(a))]; risk = 0.0; vx, vy = todo[0].speed(f); along = .2 * abs(vx * np.cos(a) + vy * np.sin(a)) / (np.hypot(vx, vy) + 50)      # we are mostly wrong about how far it has flown, so cut along its way
                for j, o in enumerate(todo[:n]):
                    x, y = o.at(t + .3 + .05 * j, f); dx, dy = x - q[-1][0], y - q[-1][1]; d = max(1.0, float(np.hypot(dx, dy))); r = wide * max(o.w, o.h); q.append((x + dx / d * r, y + dy / d * r))
                    for z in foes:
                        zx, zy = z.at(t + .3 + .05 * j, f); ax, ay = q[-2]; bx, by = q[-1]; u = np.clip(((zx - ax) * (bx - ax) + (zy - ay) * (by - ay)) / max(1.0, (bx - ax) ** 2 + (by - ay) ** 2), 0, 1); gap = np.hypot(ax + u * (bx - ax) - zx, ay + u * (by - ay) - zy) - .75 * max(z.w, z.h) - (z.firm() < 2) * .1 * s.eye.W; risk += max(0.0, 1 - gap / (.03 * s.eye.W)) if gap < .03 * s.eye.W else 0
                if best is None or n - 5 * risk + along > best[0] + .01: best = (n - 5 * risk + along, q, n)
        if best[0] <= .2: s.why = "something bad is in the way"; return p.hold((), 200)
        q = [(x, min(y, edge)) for x, y in best[1]]; g = 8 / max(8.0, float(np.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]))); q.insert(1, (q[0][0] + g * (q[1][0] - q[0][0]), q[0][1] + g * (q[1][1] - q[0][1])))      # many games take the first small move as the start of a stroke
        for at in q: p.hold((), 50, at, "left")
        for o in todo[:best[2]]:
            if still(o): s.picked = t; s.doors[s.place(o)] = s.doors.get(s.place(o), 0) + 1
            s.struck(o, t + .3)
        return p.hold((), max(50, 200 - p.ms))

class Catch(Reactor):
    """A basket under a rain of good and bad things. Measure how it answers, then look two seconds ahead: every place at every moment has
    a worth (something good arrives there, something bad passes), and the best way through them is found by working backwards from the end."""
    name = "catch"
    def __init__(s, a):
        super().__init__(a); b = s.b; s.hold = bool(b.point & {"drag", "hold", "swipe"}); s.mice = s.hold or "move" in b.point or str(b.dirs.get("left", "")).startswith("@"); s.keys = [b.dirs.get("left"), b.dirs.get("right")]
        if not s.mice and not s.keys[0]: s.mice = True
        s.N, s.DT, s.T = (48, .05, 40) if s.mice else (240, .1, 36)
        s.me = None; s.size = None; s.votes = {}; s.sent = []; s.rows = []; s.pace = [.5 * a.eye.W if hasattr(a.eye, "W") else 400.0, 0.0]; s.x = None; s.xs = []; s.flip = 1; s.stay = 0
    def game_over(s): super().game_over(); s.sent = []
    def moved(s, t0, t1):
        """What we asked for between two moments: with keys (time held, times pressed), signed; with the mouse the last place."""
        a = b = 0.0
        for t, ms, way, new in s.sent: over = max(0.0, min(t1, t + ms / 1000) - max(t0, t)); a += way * over; b += way * new * (t0 <= t < t1)
        return a, b
    def find(s):
        """The basket: what stands low on the screen and goes where we send it."""
        e = s.eye; W, H = e.W, e.H; t = e.t; best = None
        for o in s.scene.things:
            if o.y < .5 * H or o.lost or o.w > .4 * W: continue
            if len(o.path) < 2:
                if s.votes.get(id(o.kind), 0) > 2 and s.size and abs(o.y - s.size[2]) < .04 * H and (best is None or best[0] < 2): best = (2.0, o)      # it jumped too far to follow, but it looks right and stands in our row
                continue
            vx, vy = o.speed(); (t0, x0, y0, _), (t1, x1, y1, _) = o.path[-2:]
            if abs(y1 - y0) > .012 * H: s.votes[id(o.kind)] = .8 * s.votes.get(id(o.kind), 0) - .5; continue
            if s.mice: want = next((x for tt, x in reversed(s.sent) if tt <= t1 - .05), None); ok = want is not None and abs(x1 - want) < .06 * W; go = abs(x1 - x0) > .01 * W
            else: a, b = s.moved(t0 - .02, t1 - .02); ok = (a + .05 * b) * (x1 - x0) > 0; go = abs(x1 - x0) > .004 * W
            if go or ok and s.mice: s.votes[id(o.kind)] = min(8, .95 * s.votes.get(id(o.kind), 0) + ((1 if go else .15) if ok else -.7))
            elif not s.mice and s.xs and abs(a) > .15 and min(s.xs) + .06 * W < x1 < max(s.xs) - .06 * W: s.votes[id(o.kind)] = s.votes.get(id(o.kind), 0) - .5                  # pushed, not at a wall, and it stands still
            v = s.votes.get(id(o.kind), 0) + (1.0 if s.me is o else 0)
            if v > .9 and (best is None or v > best[0]): best = (v, o)
        o = best[1] if best else s.me if s.me in s.scene.things else None
        if o is not None:
            if not s.mice and len(o.path) > 1 and o.lost == 0:
                (t0, x0, _, _), (t1, x1, _, _) = o.path[-2:]; a, b = s.moved(t0 - .02, t1 - .02)
                if abs(a) > .04 and .04 * W < x1 < .96 * W and (x1 - x0) * a >= 0: s.rows.append((abs(a), abs(b), abs(x1 - x0))); one, two = ([r for r in s.rows if (r[1] > 1) == q][-15:] for q in (False, True)); s.rows = one + two       # some of each kind, or steps and gliding cannot be told apart
                if len(s.rows) > 3:                                                      # does it glide while a key is held, or make a step for every press?
                    M = np.array(s.rows); on = M[:, 0] > .04; fits = [(float(np.median(np.abs(M[:, 2] - v * M[:, c]))), c, v) for c in (0, 1) for q in [M[on & (M[:, c] > 0)]] if len(q) for v in [float(np.median(q[:, 2] / q[:, c]))]]; _, c, v = min(fits, default=(0, 0, s.pace[0])); s.pace = [v, 0.0] if c == 0 else [0.0, v]
            s.xs = s.xs[-200:] + [o.x]; s.me = o; now = (o.w, o.h, o.y); s.size = now if s.size is None else tuple(.9 * p + .1 * q for p, q in zip(s.size, now))
        return o
    def step(s):
        if len(s.votes) > 200: s.votes = {id(k): s.votes[id(k)] for k in s.scene.kinds if id(k) in s.votes}
        m = s.me; s.scene.guard = (m.x - .6 * m.w, m.y - .6 * m.h, m.x + .6 * m.w, m.y + .6 * m.h) if m is not None and m.lost == 0 and m in s.scene.things and m.w < .3 * s.eye.W else None
        things = s.sense(); e = s.eye; t = e.t; W, H = e.W, e.H; me = s.find(); w, h, y = s.size or (.1 * W, .08 * H, .85 * H); p = s.prog(); s.sent = [q for q in s.sent if q[0] > t - 1.5]
        x = me.x if me is not None else s.x if s.x is not None else W / 2; pace = max(s.pace[0], s.pace[1] / .1, .1 * W); tapping = s.pace[1] > 0
        if s.mice: x = s.sent[-1][1] if s.sent else x
        else: a, b = s.moved((me.path[-1][0] if me is not None and not me.lost else t) - .02, t + .2); x += a * s.pace[0] + b * s.pace[1]
        x = min(W, max(0, x)); N, DT, T = s.N, s.DT, s.T; X = (np.arange(N) + .5) * W / N; R = np.zeros((T, N)); drops = []; rain = False; top, low = y - h / 2, y + h / 2
        for o in things:
            vx, vy = o.speed()
            if o is me or o.lost or vy < .04 * H and s.scene.fall == 0 or o.y > low or o.w > .3 * W: continue
            v = s.worth(o.kind); f = s.scene.fall; t0 = None; rain = True; k = o.kind; v = v if s.fear(k) > .3 or not s.bad and k.loss + 2 * k.over > .4 * k.n + .5 else max(.4, v)      # good until it has done harm
            for i in range(T):
                q = o.at(t + .2 + i * DT, f)
                if q[1] + o.h * (.1 if v > .1 else .5) >= top and q[1] - o.h / 2 <= low:       # some baskets catch at the rim, some only what is well inside: be there till then
                    near = np.abs(X - q[0]); reach = .5 * w + .3 * o.w
                    if v > .1:
                        if t0 is None: t0 = i; drops.append((o, t + .2 + i * DT, q[0])); R[:i] -= .02 * v * near / W * 1 / (T * DT); at0 = (i - t0) * DT; R[i] += v * 2 * DT / .3 * np.clip(1.25 - near / reach, 0, 1) if at0 < .29 else 0           # stay a moment: we may be wrong about when
                    else: R[i] -= (1.5 + 2 * abs(v)) * np.clip(1.35 - near / (reach + .25 * o.w), 0, 1)
                elif t0 is not None: break
        reach = N if s.mice else int(np.clip(.93 * pace * DT / (W / N), 1, 40)); V = R[-1].copy(); ways = []; cost = .004 if s.mice else .002; Z = np.abs(np.arange(-reach, reach + 1)) * cost if not s.mice else None
        if s.mice: C = np.abs(np.subtract.outer(np.arange(N), np.arange(N))) * cost
        for i in range(T - 2, -1, -1):
            if s.mice: M = V[None] - C; j = M.argmax(1); V = R[i] + M[np.arange(N), j]
            else: P = np.pad(V, reach, constant_values=-1e9); M = np.lib.stride_tricks.sliding_window_view(P, 2 * reach + 1) - Z; j = M.argmax(1) + np.arange(N) - reach; V = R[i] + M.max(1)
            ways.append(j)
        ways.reverse(); i = int(min(N - 1, x / W * N)); path = []
        if s.mice: i = int((V - np.abs(np.arange(N) - i) * cost).argmax())
        for k in range(min(T - 1, 8)): path.append(i if s.mice else ways[k][i]); i = ways[k][i]
        go = s.awake(rain); s.settle(drops, x, w)
        if go: return go
        s.why = f"{len(drops)} coming, {'basket' if me is not None else 'no basket yet'} {w:.0f} wide, pace {s.pace[0]:.0f}+{s.pace[1]:.0f}"
        if s.mice:
            at = [float(X[c]) for c in path[:4]]
            if me is None and not drops or not s.sent: s.flip = -s.flip if s.n % 3 == 0 else s.flip; at = [W * (.5 + .12 * s.flip)] * 4       # show ourselves which thing answers
            for k, c in enumerate(at): p.hold((), 50, (c, min(H - 2, y)), "left" if s.hold else None); s.sent.append((t + .2 + .05 * k, c))
            s.x = at[-1]; return p
        goal = float(X[path[min(len(path) - 1, 3)]]) if not (me is None and not drops) else W * (.5 + .2 * (1 if s.n // 5 % 2 else -1)); gap = goal - x; way = 1 if gap > 0 else -1; key = s.keys[way > 0]
        if abs(gap) < max(.1 * w, .5 * s.pace[1]): s.x = x; return p.hold((), 200)
        if len(s.rows) < 6 and s.n < 60:                                                  # first find out what a press does: hold one way, then the other, then tap
            way = 1 if s.n // 2 % 2 else -1; key = s.keys[way > 0]
            if s.n % 8 < 4: s.sent.append((t + .2, 200, way, 1)); return p.hold(key, 200)
            for k in range(2): s.sent.append((t + .2 + .1 * k, 50, way, 1)); p.hold(key, 50).hold((), 50)
            return p
        if tapping:
            for k in range(2):
                if abs(gap) < .6 * s.pace[1] and k: break
                s.sent.append((t + .2 + .1 * k, 50, way, 1)); p.hold(key, 50).hold((), 50); gap -= way * s.pace[1]
        else: ms = int(min(200, max(50, 50 * round(abs(gap) / pace * 20)))); s.sent.append((t + .2, ms, way, 1)); p.hold(key, ms)
        s.x = x; return p.hold((), 200 - p.ms) if p.ms < 200 else p
    def settle(s, drops, x, w):
        """A thing that crosses our row over the basket counts as a hit."""
        for o, when, at in drops:
            if when <= s.eye.t + .4 and abs(at - x) < .5 * w and s.eye.t - o.hit > 2: s.struck(o, when)

class Rhythm(Round):
    """Notes slide along lanes to a line. The speed is the shift that best lines two pictures up, so notes need not be told apart. Which key
    belongs to which lane follows the order in the brief until the notes say otherwise. A pressed note vanishes: the places where presses work
    lie evenly around the line."""
    name = "rhythm"
    def __init__(s, a):
        super().__init__(a); b = s.b; order = ("ArrowLeft", "ArrowDown", "ArrowUp", "ArrowRight"); ks = [k for k in b.other if k not in a.hands_off and k not in ("Escape", "Tab", "Enter")]
        arrows = [k for k in order if k in b.dirs.values()]; ks = [k for k in ks if k not in arrows]; s.keys = arrows if len(arrows) > len(ks) else ks or arrows; s.scene = Scene(a.eye); s.up = False; s.reset(); s.n = 0; s.v = None; s.line = None; s.votes = None; s.up = False; s.ups = 0.0
        s.shift = 0.0; s.thick = []; s.tries = []; s.tests = {}
    def turn(s, a): return a[::-1] if s.up else a                                    # notes that rise: look at everything upside down
    def reset(s): s.lanes = None; s.seen = None; s.hist = []; s.last = {}; s.book = {}
    def game_over(s): s.hist = []; s.last = {}; s.book = {}
    def columns(s):
        """Lanes: equal strips between the leftmost and the rightmost place where things come down. A note passes every height, a word stays at one."""
        m = s.turn(s.scene.mask); H = m.shape[0]; new = m[int(.05 * H):int(.65 * H)] > 0
        if s.eye.t - s.scene.since > 1: s.seen = new if s.seen is None or s.seen.shape != new.shape else s.seen | new
    def step(s):
        e = s.eye; t = e.t; s.scene.see(); s.n += 1; p = s.prog(); H, W = e.gray.shape; k = e.k; n = len(s.keys); s.why = "watching"
        if s.scene.new or not hasattr(s.scene, "mask"): s.hist = []; return p.hold((), 200)
        m = s.turn(s.scene.mask); s.columns(); s.heading()
        if s.n % 10 == 5 or s.lanes is None: s.find_lanes(W, n)
        if s.lanes is None: return p.hold((), 200)
        prof = np.array([(m[:, a + (b - a) // 5:b - (b - a) // 5] > 0).mean(1) > .3 for a, b in s.lanes]); s.hist = s.hist[-3:] + [(t, prof)]; s.pace()
        if s.line is None or s.n % 25 == 0: s.find_line(H)
        if not s.v or s.line is None: return p.hold((), 200)
        plan = []; cut = lambda col: (lambda e: list(zip(e[::2], e[1::2])))(np.flatnonzero(np.diff(np.r_[0, col.astype(int), 0]))); s.thick = (s.thick + [b - a for col in prof for a, b in cut(col) if 2 < b - a < .12 * H and b < .6 * H and a > 2])[-60:]; half = s.half = .5 * float(np.median(s.thick)) if s.thick else .01 * H; s.learn(prof, cut, H)
        for i, col in enumerate(prof):
            book = s.book.setdefault(i, [])                                              # arrivals in this lane: [when, times seen]. A word that stays put arrives later each time we look, and never adds up
            for a, b in cut(col):
                arr = t + (s.line - (b - half)) / s.v; same = min(book, key=lambda q: abs(q[0] - arr), default=None)
                if b - a < 3 or arr < t: continue
                if same is not None and abs(same[0] - arr) < .045 and same[2] < t: same[0] += (arr - same[0]) / min(3, same[1] + 1); same[1] += 1; same[2] = t
                else: book.append([arr, 1, t])
            s.book[i] = book = sorted(q for q in book if q[0] > t - .3)[:24]
            for q in book:
                when = q[0] + s.shift
                if q[1] > 1 and -.05 < when - t - .2 <= .175 and when - s.last.get(i, -9) > .09: plan.append((i, when - t - .2)); s.last[i] = when; s.tries.append((q[0], i, s.shift))
        go = s.awake(bool(plan))
        if go: return go
        slots = [[] for _ in range(4)]
        for i, d in plan:
            j = int(np.clip(round(d / .05), 0, 3)); slots[j].append(s.keys[i])
        for j in range(4): p.hold(slots[j], 50)
        s.why = f"{len(plan)} notes now, {s.v * k:.0f} px/s, line at {s.line * k:.0f}"; return p
    def find_lanes(s, W, n):
        if s.seen is None or s.n < 8: return
        c = s.seen.mean(0); on = np.flatnonzero(c > .6 * c.max()) if c.max() > .11 else []
        if len(on) < 6: return
        lo, hi = on[0], on[-1] + 1; w = (hi - lo) / n; s.lanes = [(int(lo + i * w), int(lo + (i + 1) * w)) for i in range(n)]
    def pace(s):
        """Pixels a second, from every pair of pictures in a row: the shift under which the notes of one picture cover those of the next."""
        if len(s.hist) < 2: return
        (t0, a), (t1, b) = s.hist[-2:]; dt = t1 - t0; H = a.shape[1]
        if a.shape != b.shape or a.sum() < 6: return
        a, b = a.astype(np.float32), b.astype(np.float32); sc = np.array([2 * (a[:, :H - d] * b[:, d:]).sum() / (a[:, :H - d].sum() + b[:, d:].sum() + 20) for d in range(3, int(.7 * H))]); s.votes = sc if s.votes is None or s.votes.shape != sc.shape else .97 * s.votes + sc; d = int(s.votes.argmax())
        if s.votes[d] > 1.5:
            q = s.votes[max(0, d - 2):d + 3]; s.v = (3 + max(0, d - 2) + float((q * np.arange(len(q))).sum() / q.sum())) / dt
    def heading(s):
        """Do the notes fall or rise? The shift of the things in front of the scene from one picture to the next tells."""
        m = cv2.resize(s.scene.mask, (32, 160), interpolation=cv2.INTER_AREA).astype(np.float32); old, s.old = getattr(s, "old", None), m
        if old is None or s.scene.new or abs(s.ups) > 12: return
        sc = lambda a, b: max(2 * float((a[:160 - d] * b[d:]).sum()) / (float(a.sum() + b.sum()) + 1) for d in range(6, 90, 2)); down, up = sc(old, m), sc(m, old)
        if old.sum() > 4 and m.sum() > 4: s.ups += np.clip(up - down, -.5, .5) * 4
        if (s.ups > 1.5) != s.up: s.up = not s.up; s.votes = s.v = s.line = s.lanes = s.seen = None; s.hist = []; s.thick = []; s.book = {}
    def find_line(s, H):
        """Where to hit: the row in the lower part of the empty scene where every lane has the same edges, a line across all or a ring in each."""
        g = s.turn(cv2.cvtColor(s.scene.bg, cv2.COLOR_BGR2GRAY)).astype(int); r = np.zeros(H)
        d = np.abs(g[2:] - g[:-2]) > 12; each = np.array([d[:, a:b].mean(1) for a, b in s.lanes]); w = max(3, int(.03 * H)) | 1; soft = cv2.blur(each.astype(np.float32), (w, 1)); r[1:-1] = soft.min(0); r[:int(.5 * H)] = 0; r[int(.97 * H):] = 0; y = int(r.argmax())
        if r[y] > .02: a, b = max(0, y - 2 * w), min(H - 2, y + 2 * w); q = each[:, a:b].min(0) * (np.abs(np.arange(a, b) - y) <= 1.5 * w); s.line = float((q * np.arange(a, b)).sum() / q.sum()) + 1 if q.sum() > 0 else float(y)
        elif s.line is None and s.n > 40: s.line = .82 * H
    def learn(s, prof, cut, H):
        """A note that was hit is gone. If most stay, the right moment is a little earlier or later than it looks."""
        t = s.eye.t; keep = []
        for when, i, shift in s.tries:
            if t < when + .1: keep.append((when, i, shift)); continue
            y = s.line + s.v * (t - when); seen = y < .97 * H and any(abs(b - s.half - y) < .03 * H for _, b in cut(prof[i]))
            if y < .97 * H: q = s.tests.setdefault(shift, [0.0, 0.0]); q[0] = .9 * q[0] + (not seen); q[1] = .9 * q[1] + 1
        s.tries = keep; q = s.tests.get(s.shift)
        if q and q[1] > 5 and q[0] / q[1] < .5:                                          # this does not work: try the others, then stay with the best
            fresh = [z for z in (0.0, .05, -.05, .1, -.1, .15, -.15, .2) if z not in s.tests or s.tests[z][1] <= 5]; s.shift = fresh[0] if fresh else max(s.tests, key=lambda z: s.tests[z][0] / s.tests[z][1])

class Clicker(Skill):
    """Click the big thing, buy what clicks for us. Without reading a price: dearer things pay better, but only once they can be had, so buy
    a few of each and then save for the next."""
    name = "clicker"; ENOUGH = 5
    def __init__(s, a):
        super().__init__(a); b = s.b; s.key = next((k for k in [b.act] + b.other if k and k not in a.hands_off and k not in ("Escape", "Tab", "@click")), None); s.n = 0; s.spot = None; s.goods = []; s.open = None; s.bought = 0.0
        s.scan = -9.0; s.queue = None; s.test = None; s.best = (0.0, None); s.answer = 0.0; s.tried = -9.0; s.yes = []; s.no = []
    def boxes(s):
        """Everything that is drawn as a filled box: buttons, cards, rows of a list."""
        e = s.eye; g = e.gray; H, W = g.shape; out = []
        ed = cv2.dilate(cv2.Canny(cv2.GaussianBlur(cv2.createCLAHE(3.0, (6, 6)).apply(g), (3, 3), 0), 30, 90), np.ones((2, 2), np.uint8)); cs, _ = cv2.findContours(ed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if w < .05 * W or h < .02 * H or h > .35 * H or w > .99 * W or w * h > .3 * W * H or w < .8 * h or cv2.contourArea(c) < .75 * w * h: continue
            if all(abs(x - q[0]) + abs(y - q[1]) + abs(x + w - q[0] - q[2]) + abs(y + h - q[1] - q[3]) > .04 * W for q in out): out.append((x, y, w, h))
        return [q for q in out if not any(r is not q and r[0] <= q[0] + 2 and r[1] <= q[1] + 2 and r[0] + r[2] >= q[0] + q[2] - 2 and r[1] + r[3] >= q[1] + q[3] - 2 and r[2] * r[3] > q[2] * q[3] for r in out)]
    def outside(s, spot):
        """How much changed away from where we click, leaving out what changes anyway."""
        e = s.eye; d = (e.diff > 25) & (cv2.dilate(e.heat, np.ones((3, 3))) < (.1 if s.test else 9)); x, y = int(spot[0] / e.k), int(spot[1] / e.k); r = e.gray.shape[1] // 14; d[max(0, y - r // 2):y + r // 2, max(0, x - r):x + r] = False; return float(d.sum())
    def seek(s, p):
        """Which thing earns something when it is clicked? Try the likely ones for a second each and see whether a number somewhere else moves."""
        e = s.eye; t = e.t; W, H = e.W, e.H; k = e.k
        if s.queue is None:
            c = [((x + w / 2) * k, (y + h / 2) * k, w * h * k * k) for x, y, w, h in s.boxes()] + [(o.x, o.y, o.w * o.h) for o in e.objects() if .06 * W < o.w < .6 * W and .5 < o.w / o.h < 2] + [(W / 2, H / 2, .02 * W * H)]
            c.sort(key=lambda q: -min(q[2], .08 * W * H) / (W * H) * (1.4 - abs(q[0] / W - .5) - .5 * abs(q[1] / H - .5))); s.queue = []
            for q in c:
                if all(abs(q[0] - r[0]) + abs(q[1] - r[1]) > .05 * W for r in s.queue) and len(s.queue) < 9: s.queue.append(q)
            s.best = (0.0, None); s.test = None
        if s.test:
            spot, since, hits, n = s.test
            if t - since > .39: hits += s.outside(spot) > 3; n += 1
            s.test = (spot, since, hits, n)
            if n >= 4:
                if hits / n > s.best[0]: s.best = (hits / n, spot)
                s.test = None
                if hits == n: s.queue = []
        if not s.test:
            if not s.queue: s.spot = s.best[1] or (W / 2, H / 2); s.queue = None; s.answer = t; s.why = f"the thing to click is at {s.spot[0]:.0f},{s.spot[1]:.0f}"; return p.hold((), 200)
            q = s.queue.pop(0); s.test = (q[:2], t, 0, 0)
        spot = s.test[0]; s.why = f"does {spot[0]:.0f},{spot[1]:.0f} earn anything?"
        for _ in range(2): p.hold((), 50, spot, "left").hold((), 50, spot)
        return p
    def crop(s, q): x, y, w, h = q; return s.eye.gray[y:y + h, x:x + w].copy()
    def lit(s, c):
        """Does it look like the things we could afford, and not like those we could not? None: we cannot tell them apart yet."""
        if len(s.yes) < 3 or len(s.no) < 3: return None
        a, b = np.median(s.yes, 0), np.median(s.no, 0); q = np.array([c.mean(), c.std()]); return bool(np.abs(q - a).sum() < np.abs(q - b).sum()) if np.abs(a - b).sum() > 8 else None
    def differs(s, a, b): return 1.0 if a.shape != b.shape else float((cv2.absdiff(a, b) > 22).mean())
    def stock(s):
        """Refresh the list of what can be bought: boxes that stay where they are."""
        e = s.eye; s.scan = e.t; x0, y0 = s.spot[0] / e.k, s.spot[1] / e.k; W = e.gray.shape[1]
        for q in s.boxes():
            if q[0] - 3 <= x0 <= q[0] + q[2] + 3 and q[1] - 3 <= y0 <= q[1] + q[3] + 3: continue
            g = next((g for g in s.goods if abs(g["box"][0] - q[0]) + abs(g["box"][1] - q[1]) < .03 * W and abs(g["box"][2] - q[2]) < .05 * W), None)
            if g is None: s.goods.append({"box": q, "n": 0, "at": -99.0, "fail": None, "bad": False, "looks": [], "seen": e.t})
            else: g["seen"] = e.t; g["box"] = q
        s.goods = [g for g in s.goods if e.t - g["seen"] < 9 or g["n"]][-60:]; s.goods.sort(key=lambda g: (g["box"][1] // 6, g["box"][0]))
    def pick(s):
        """What to try next: the dearest first. Of the cheaper ones only a few, unless there is nothing left to save for or it takes too long."""
        t = s.eye.t; W = s.eye.gray.shape[1]; real = [g for g in s.goods if g["n"]]; like = lambda g: not real or any(abs(g["box"][2] - r["box"][2]) < .06 * W for r in real); enough = s.ENOUGH * (1 + int((t - s.bought) // 120)); goal = False
        for g in reversed(s.goods):
            if g["bad"] or t - g["seen"] > 9: continue
            if g["n"] >= enough and goal: continue
            if not g["n"] and like(g): goal = True
            can = s.lit(s.crop(g["box"])) if like(g) else None
            if can and t - g["at"] > .7: return g
            wait = 8.0 if can is False else 1.5 if like(g) else 12.0
            if t - g["at"] > wait or can is None and g["fail"] is not None and t - g["at"] > .7 and s.differs(s.crop(g["box"]), g["fail"]) > .08: return g
        return None
    def step(s):
        e = s.eye; t = e.t; s.n += 1; p = s.prog(); s.alive = t
        if s.n < 3: return p.hold((), 200)
        if s.spot is None: return s.seek(p)
        if s.outside(s.spot) > 3: s.answer = t
        if t - s.answer > 6: s.spot = None; s.queue = None; s.open = None; return s.seek(p)
        if s.open and t - s.open[1] > .55:
            g, at, old = s.open; s.open = None; now = s.crop(g["box"]); d = s.differs(old, now); whole = float((e.diff > 25).mean())
            done = d > .012 or s.lit(old)
            if done and any(s.differs(old, q) < .002 for q in g["looks"]): g["bad"] = True; g["n"] = 0; s.scan = -9.0      # it looks as it did before an earlier click: a switch, such as "mute". What we buy counts up
            elif done: g["looks"] = g["looks"][-5:] + [old]
            done = done and not g["bad"]
            if done: g["n"] += 1; s.bought = t; g["fail"] = None; s.scan = -9.0
            else: g["fail"] = now
            k = s.yes if done else s.no; k.append((float(old.mean()), float(old.std()))) if d > .012 or not done else None; del k[:-20]
            if s.differs(s.page, e.gray) > .3 and g["n"] < 2: g["bad"] = True
        if t - s.scan > 2 and not s.open: s.stock()
        g = s.pick() if not s.open else None; x, y = s.spot; keys = [s.key] if s.key else []
        if g: q = g["box"]; at = ((q[0] + q[2] / 2) * e.k, (q[1] + q[3] / 2) * e.k); s.open = (g, t, s.crop(q)); s.page = e.gray.copy(); g["at"] = t; p.hold(keys, 50, at, "left").hold((), 50, at)
        while p.ms < 200: p.hold(keys, 50, (x, y), "left").hold((), 50, (x, y))
        s.why = f"{sum(g['n'] for g in s.goods)} bought, {len(s.goods)} on offer, " + " ".join(str(g["n"]) for g in s.goods if g["n"]); return p
