"""Fights seen from the side: one against one, or a brawl with enemies from both sides. Fighters are whatever moves when the scrolling
of the place behind them is taken away. The one that goes where our keys send it is us."""
import re
import cv2, numpy as np
import labels
from fight import controls
from movers import Stage
from skills import Luck, Skill

def side(b):
    """Seen from the side, or from above? Whoever can jump, or cannot walk up and down, fights on a floor."""
    return b.has(r"\bfrom the side\b|\bside[- ]view\b|\bjump") or not {"up", "down"} <= set(b.dirs) or b.has(r"\b(?:down|up)\b[^.;,]*\b(?:duck|crouch|block|defend)")
def pick(a):
    from fight import Arena
    return Fighter(a) if side(a.brief) else Arena(a)

def button_names(text):
    """Names of buttons the brief tells us to click: "Click Start to begin, and Next Enemy after each win"."""
    out = []
    for s in re.split(r"[.;]", text):
        m = re.search(r"\b(?:[Cc]lick|[Pp]ress|[Tt]ap|[Cc]hoose|[Ss]elect)\b", s)
        if not m or re.search(r"\bkeys?\b|\barrows?\b", s): continue
        for n in re.findall(r"(?:(?:on|the|and|or|then|[Cc]lick|[Pp]ress|[Tt]ap|[Cc]hoose|[Ss]elect) )+[\"'“]?((?:[A-Z][A-Za-z]+ ?){1,3})", s[m.start():]):
            n = n.strip()
            if not re.fullmatch(r"(?i)(?:space|enter|escape|shift|ctrl|[a-z]|wasd|left|right|up|down)(?: .*)?", n): out.append(n)
    return list(dict.fromkeys(out))
def jobs(b):
    """The keys that guard, and the ones that jump, even when they are arrows: "Up arrow defends", "S blocks"."""
    out = {"guard": [], "jump": []}
    for c in re.split(r"[.;,]|\band (?=(?:the )?(?:[A-Z]\b|\w+ arrow|[Ss]pace|[Ss]hift))", b.controls):
        for job, words in (("guard", r"\bblock|\bguard|\bshield|\bparr|\bdefen[dcs]"), ("jump", r"\bjump")):
            if re.search(words, c.lower()): out[job] += b._keys(c)
    return out
class Doors:
    """Buttons that bear one of the names, however small they are."""
    def __init__(self, names): self.names = names
    def find(self, e):
        if not self.names: return None
        k = max(1.0, e.W / 1000); g = cv2.cvtColor(e.full, cv2.COLOR_BGR2GRAY); g = cv2.resize(g, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else g; H, W = g.shape
        cs, _ = cv2.findContours(cv2.dilate(cv2.Canny(g, 40, 120), np.ones((2, 2), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE); spots = []
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if .03 * W < w < .6 * W and .018 * H < h < .2 * H and 1.4 < w / h < 12 and cv2.contourArea(c) > .6 * w * h and all(abs(x + w / 2 - a) + abs(y + h / 2 - b) > 10 for a, b in spots): spots.append((x + w / 2, y + h / 2))
        like = labels.best(e.full, [(x * k, y * k) for x, y in spots[:12]], self.names); at = max(like, key=like.get, default=None)
        return at if at and like[at] > .6 else None

class Bars:
    """Health bars: thin strips of one strong colour near the top or bottom that only get shorter during a fight. The left one is ours."""
    def __init__(s): s.slots = []; s.n = 0
    def runs(s, row):
        """Stretches of one strong colour in a row of the picture."""
        c = row.astype(np.int16); same = np.abs(np.diff(c, axis=0)).max(1) < 14; cut = np.concatenate([[-1], np.nonzero(~same)[0], [len(row) - 1]])
        for a, b in zip(cut[:-1] + 1, cut[1:] + 1):
            if b - a >= .1 * len(row) and a > 2 and b < len(row) - 2 and np.ptp(c[(a + b) // 2]) > 60 and b - a < .6 * len(row): yield int(a), int(b)
    def look(s, e):
        """Share of each bar that is left, ours first, or None when we do not see them."""
        im = e.img; H, W = im.shape[:2]; s.n += 1
        if s.n % 4 == 1:
            for y in [*range(2, int(.24 * H)), *range(int(.88 * H), H - 3)]:
                for a, b in s.runs(im[y]):
                    x = (a + b) // 2; m = im[y, x].astype(np.int16); low = y
                    while low + 1 < H and low - y < .06 * H and np.abs(im[low + 1, x].astype(np.int16) - m).max() < 40: low += 1
                    t = max(4, int(.02 * H)); up, down = im[max(0, y - t), x].astype(np.int16), im[min(H - 1, low + t), x].astype(np.int16)
                    if low == y or low - y >= .06 * H or min(np.abs(m - up).max(), np.abs(m - down).max()) < 50: continue                 # a hairline, or a wide patch of colour
                    old = next((q for q in s.slots if abs((y + low) // 2 - q[0]) < .05 * H and a < q[2] and b > q[1]), None)
                    if old is None: s.slots.append([(y + low) // 2, a, b, 0])
                    elif b - a > old[2] - old[1]: old[:3] = (y + low) // 2, min(a, old[1]), max(b, old[2])
            for q in s.slots: q[3] = min(40, q[3] + (4 if s.left(im, q) > .02 else -3))
            s.slots = sorted([q for q in s.slots if q[3] > -9], key=lambda q: q[1])[:4]
        good = [q for q in s.slots if q[3] > 0]
        return [s.left(im, q) for q in good[:2]] or None
    def left(s, im, q):
        y, a, b, _ = q; r = im[y, a:b].astype(np.int16); best = 0.0; t = int(.05 * len(im)) + 2; out = im[y - t if y >= t else y + t, a:b].astype(np.int16)
        for z, o in ((r, out), (r[::-1], out[::-1])):
            c = z[min(3, len(z) - 1)]
            if np.ptp(c) > 60 and np.abs(c - o[3]).max() > 50: off = np.abs(np.diff(z, axis=0)).max(1) > 40; off[:3] = off[-2:] = False; best = max(best, (int(off.argmax()) + 1 if off.any() else len(z)) / len(z))
        return best

class Fighter(Skill):
    """Walk up to the nearest foe, face it, and hit. Which attack, and whether to guard in between, is learned from the health bars."""
    name = "brawl"
    def __init__(self, a):
        super().__init__(a); self.stage = Stage(); us = controls(self.b); hits = [u[1] for u in us if u[2] == "strike"]; names = button_names(self.b.controls); self.doors = Doors(names); self.own_start = bool(names)
        self.hits = list(dict.fromkeys(hits)) or [("key", self.b.fire or self.b.act or "Space")]; does = jobs(self.b); self.guard = ("key", does["guard"][0]) if does["guard"] else next((u[1] for u in us if u[2] == "guard"), None)
        self.deep = {"up", "down"} <= set(self.b.dirs) and not {self.b.dirs["up"], self.b.dirs["down"]} & {*does["guard"], *does["jump"]} and not self.b.has(r"\bduck|\bcrouch")      # up and down lead into the picture
        self.me = None; self.team = []; self.mine = self.theirs = None; self.alone = 0.0; self.face = 1; self.way = [0, 0, 0]; self.next_door = 0.0; self.seen = -9.0; self.fought = 0.0; self.n = 0; self.reach = .75; self.bars = Bars(); self.plan = "mash"; self.until = 0.0; self.health = None; self.pay = 0.0; self.luck = Luck(self.rng, .25); self.beat = 0; self.roam = 1; self.why = ""
    def marks(self):
        k = self.stage.k; return [(b.x * k, b.y * k, (255, 0, 0) if b is self.me else (0, 0, 255)) for b in self.team]
    def press(self, p, what, ms, keys=()): return p.hold(list(keys) + [what[1]], ms) if what[0] == "key" else p.hold(keys, ms, None, what[1])
    def walk(self, v): return [self.b.dirs["right" if v > 0 else "left"]] if v and "left" in self.b.dirs else []
    def who(self):
        """The body that obeys best is us, and we look the way we looked before. Until that is clear: the left one of two, or the middle one of many."""
        top = max((b.e for b in self.stage.bodies), default=0); me = self.me
        level = lambda b: me is not None and (abs(b.y + b.h / 2 - me.y - me.h / 2) < .3 * me.h or self.deep) and .4 < b.h / me.h < 1.7      # stands on our floor and is about our size
        bs = [b for b in self.stage.bodies if b.hits > 2 and (b is me or level(b) and (b.e > .04 * top or b.t < self.eye.t) or b.e > (.6 if me else .22) * top)]; self.team = bs; t = self.eye.t
        if self.me not in bs: self.me = None
        if not bs: self.alone = t; return []
        if len(bs) < 2 and self.me is None and t - self.alone < 1.2: return []                 # wait until everybody has shown up
        like = lambda b: 0.0 if b.look is None else sum(k * float(b.look @ m) / (float(np.linalg.norm(m)) + 1e-6) for k, m in ((1, self.mine), (-1, self.theirs)) if m is not None) if self.mine is not None and self.theirs is not None else 0.0
        sure = {b: max(-6, min(6, b.obey)) + 14 * like(b) for b in bs}; best = max(bs, key=sure.get)
        if self.me is None: self.me = best if sure[best] > 2.5 else min(bs, key=lambda b: b.x) if len(bs) < 3 else min(bs, key=lambda b: abs(b.x - self.stage.WIDE / 2))
        elif best is not self.me and sure[best] > max(3, sure[self.me] + 3.5): self.me = best
        other = max((b.obey for b in bs if b is not self.me), default=0)
        if self.me.obey > other + 3 and self.me.obey > 3:                                      # quite sure: remember our looks, and theirs
            for b in bs:
                if b.look is None or b.hits < 8: continue
                if b is self.me: self.mine = b.look.copy() if self.mine is None else .97 * self.mine + .03 * b.look
                elif b.e > .4 * top: self.theirs = b.look.copy() if self.theirs is None else .97 * self.theirs + .03 * b.look
        out = []
        for b in bs:
            if b is self.me or not (self.deep or abs(b.y - self.me.y) < .9 * self.me.h + 4): continue
            b.far = getattr(b, "far", False) or b.hits > 2 and abs(b.x - self.me.x) > .8 * self.me.h      # what was never seen apart from us is probably our own arm or leg
            if b.far or b.hits > 14: out.append(b)
        return out
    def learn(self, t):
        """Every few seconds of fighting: did this way of fighting cost them more than us?"""
        now = self.bars.look(self.eye) if self.n % 2 == 0 and self.stage.bodies else self.health
        if now and self.health and len(now) == len(self.health):
            for i, (a, b) in enumerate(zip(self.health, now)):
                if .01 < a - b < .7: self.pay += (a - b) * (-1.0 if i == 0 else 1.0)
        self.health = now
        if t < self.until: return
        if self.until and self.fought > self.until - 1.5 and self.health: self.luck.tell(self.plan, self.pay)
        plans = ["mash", "poke"] + ["guard"] * bool(self.guard) + ["other"] * (len(self.hits) > 1); self.pay = 0.0; self.until = t + 4; self.beat = 0
        self.plan = self.luck.pick(plans, lambda k: .05 * (k == "mash")) if self.health and len(self.health) > 1 else "mash"
    def blow(self, p, v):
        """One move of the plan we are trying, close to the foe."""
        k = self.beat; self.beat += 1; hit = self.hits[1] if self.plan == "other" and k % 2 else self.hits[0]
        if self.plan == "guard" and k % 4 < 2: return self.press(p, self.guard, 200)
        if self.plan == "poke" and k % 5 > 2: self.way[-1] = -v; return p.hold(self.walk(-v), 200)
        return self.press(self.press(p, hit, 50).hold((), 50), hit, 50).hold((), 50)
    def step(self):
        e, t = self.eye, self.eye.t; p = self.prog(); self.stage.look(e, self.way[1]); self.way = self.way[1:] + [0]; self.n += 1; self.learn(t); foes = self.who(); me = self.me
        if t >= self.next_door:
            self.next_door = t + (1.2 if not foes else 2.4); at = self.doors.find(e)
            if at: self.why = "a button the brief names"; self.stage.__init__(); self.me = None; self.alive = t; self.next_door = t + 2; p.click(*at).hold((), 400); p.commit = True; return p
        if foes: self.seen = t
        if self.me is None: self.why = "who is who?"; v = 1 if self.n % 6 < 4 else -1; self.way[-1] = v; return p.hold(self.walk(v), 200)      # see who obeys
        if not foes:
            self.why = "nobody here"
            if t - self.fought < 1.2 and self.fought > 0: self.why = "still hitting"; return self.press(self.press(p, self.hits[0], 50, self.walk(self.face)).hold((), 50), self.hits[0], 50).hold((), 50)
            if t - self.seen > 2: self.roam = -self.roam; self.seen = t
            v = self.roam if t - self.seen > .4 else self.face; self.way[-1] = v; return p.hold(self.walk(v), 200)
        near = lambda b: abs(b.x - me.x + 2 * (b.step - me.step)) + 4 * (np.sign(b.x - me.x) != self.face)             # where they will be when this reply is acted on
        f = min(foes, key=near); gap = f.x - me.x; soon = gap + 2 * (f.step - me.step); d = min(abs(gap), abs(soon)) if soon * gap > 0 else 0; v = 1 if gap > 0 else -1; reach = self.reach * me.h; self.why = f"foe at {gap:.0f} of {len(foes)}, reach {reach:.0f} {self.plan} {[round(h, 2) for h in self.health or []]}"; self.fought = t; hit = self.hits[0]
        across = f.y + f.h / 2 - me.y - me.h / 2; aside = [self.b.dirs["down" if across > 0 else "up"]] if self.deep and abs(across) > .2 * me.h else []
        if aside and d < 1.2 * reach: return p.hold(aside, 200)                                 # get in line first
        if d > 1.6 * reach: self.face = v; self.way[-1] = v; return p.hold(self.walk(v) + aside, 200)
        if v != self.face or d > 1.1 * reach: self.face = v; self.way[-1] = .4 * v; return self.press(p.hold(self.walk(v), 50).hold((), 50), hit, 50).hold((), 50)      # a small step or a turn, never through them
        return self.blow(p, v)
