"""One small controller per kind of play. A skill sees the agent's eye and brief, and returns a Program (or None to wait)."""
import whoami
class Skill:
    name = "skill"
    def __init__(self, a): self.a, self.eye, self.b, self.rng, self.p = a, a.eye, a.brief, a.rng, a.params
    def prog(self): return self.a.prog()

class Luck:
    """Which of several things to do, learned by trying: each has an average reward, and what was tried less gets the benefit of the doubt."""
    def __init__(self, rng, curious=.5): self.rng, self.curious, self.sums, self.n = rng, curious, {}, {}
    def value(self, k): return self.sums.get(k, 0) / (self.n.get(k, 0) + 1)
    def pick(self, ks, prior=lambda k: 0):
        import math
        total = 1 + sum(self.n.get(k, 0) for k in ks); return max(ks, key=lambda k: self.value(k) + prior(k) + self.curious * math.sqrt(math.log(total + 1) / (self.n.get(k, 0) + 1)) + self.rng.random() * .05)
    def tell(self, k, reward, fade=.97): self.n[k] = fade * self.n.get(k, 0) + 1; self.sums[k] = fade * self.sums.get(k, 0) + reward

class Counters:
    """Small places on the screen that change while everything around them stands still: a score, a clock, lives. Each is compared with
    its own habits, so a clock that ticks on the beat says nothing, and a score that jumps says that something good was just done."""
    ROWS, COLS = 50, 80
    def __init__(self): self.busy = None; self.n = 0; self.places, self.rates = None, []
    def look(self, e):
        import cv2, numpy as np
        moved = cv2.resize((e.diff > 25).astype(np.float32), (self.COLS, self.ROWS), interpolation=cv2.INTER_AREA) > .06; self.n += 1
        if self.busy is None: self.busy = np.zeros(moved.shape, np.float32)
        if moved.mean() > .3: return 0.0                                          # another screen
        self.busy += (moved - self.busy) * max(.004, 1 / (self.n + 5))
        if self.n % 25 == 10:                                                     # look again where the islands of change are
            m = cv2.morphologyEx((self.busy > .004).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8)); k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); old, self.places = self.places, np.zeros_like(lab); rates = []
            for i in range(1, k):
                x, y, w, h, a = st[i]
                if w <= 14 and h <= 4 and len(rates) < 12:
                    here = lab == i; was = np.bincount(old[here]).argmax() if old is not None else 0; rates.append(self.rates[was - 1] if was else float(self.busy[here].max())); self.places[here] = len(rates)
            self.rates = rates
        out = 0.0
        for i in range(len(self.rates)):
            hit = float(moved[self.places == i + 1].any()); out += (hit - self.rates[i]) * (1 - self.rates[i]); self.rates[i] += .02 * (hit - self.rates[i])
        return out

class Wander(Skill):
    """Nobody wrote a skill for this kind of game. Try everything the brief mentions, notice what changes the picture or a counter
    on it, do more of that, and do less of whatever came just before the game ended."""
    name = "wander"; WORDS = "arise count moldy pound crane light bumpy fresh tower blink ghost shape".split()
    def __init__(self, a):
        super().__init__(a); b = self.b; self.me, self.counters = Self(a.eye), Counters(); self.avatar = whoami.Avatar(a.eye); self.plans, self.deeds, self.spots = Luck(self.rng), Luck(self.rng, .8), Luck(self.rng, .35)
        self.plan, self.until, self.gain, self.push, self.n, self.seen = None, 0.0, 0.0, (0, 0), 0, {}
        self.steps = b.has(r"\b(?:each|every|per|one|single) (?:key ?)?press|\bhops?\b|\bone (?:step|square|tile|cell|space|lane)\b|\bat a time\b"); self.uphill = b.has(r"\bacross\b|\bclimb|\bto the top\b|\bupwards?\b|\bcross(?:es|ing)?\b"); self.pace = .3 * a.eye.W if hasattr(a.eye, "W") else 300.0; self.obeyed, self.ran, self.held, self.patience = {}, ((0, 0), 0), -9.0, 7.0; self.flow = [0.0, 0.0]; self.usual = 0.0; self.roomy = b.has(r"\brooms?\b|\bexplor|\bfind\b|\bexit\b|\bdungeon|\bsearch"); self.last, self.did, self.dud, self.flat, self.pages, self.turns = None, 0.0, {}, 0, {}, 0
        self.keys = [k for k in b.other if k not in a.hands_off and k not in b.start and k not in ("Escape", "Tab", b.fire, b.jump)]; self.keys = ([b.act] if b.act and b.act not in self.keys else []) + self.keys
        self.did_before, self.idle = None, 0.0; self.shop, self.spent = b.has(r"\bbuy|\bupgrade|\bshop\b"), 0; self.taste, self.close, self.sorts, self.near, self.leads = {}, [], [], [], {}; self.hungry = b.has(r"\b(?:collect|eat|grab|catch|gather|pick up|fetch|visit|deliver)\w*\b")
        self.pointing = not b.dirs and (bool(b.point) or b.mouse or not self.keys)
    def marks(self): return [(*self.me.pos, (0, 0, 255))] if self.me.pos and self.b.dirs else []
    def game_over(self):
        """The agent says the game just ended: what we were doing did not help."""
        if self.plan and (self.me.pos or not self.b.dirs): self.plans.tell(self.plan, self.gain - (.7 if self.a.board.sure and not self.b.has(r"\bavoid|\bdodge|\bsurviv|\bas long as") else 1.5))              # if we never saw ourselves, it was a menu and no fault of the plan
        self.plan = None
        for k in self.close: self.taste[k] = max(-3, self.taste.get(k, 0) - .6)                                         # what we touched when it ended
        known = max(self.a.luck.values(), default=0) > 2; self.patience = (5.0 if known else 7.0) if self.held > self.a.play_since or known and self.a.hunt < 6 else min(14.0 if self.held > 0 else 120.0, 2 * self.patience); self.obeyed = {}      # if starting again gives us nothing to steer, ask less often
        self.gain = 0.0; self.last = None; self.avatar.forget()
    @property
    def lost_long(self):
        """We steer and nothing on the screen obeys: the game is probably over, even if its last page still moves."""
        return not self.pointing and bool(self.b.dirs) and not self.b.types and self.eye.t - max(self.held, self.a.play_since) > self.patience * (2.5 if self.playing else 1)
    @property
    def playing(self): m = self.a.board.mine; return m is not None and self.eye.t - m.seen < 1.5                 # the score is still up, so this is most likely the game
    def feel(self):
        """Find ourselves, and note when we last went the way we pushed. Scenery drifts one way whatever we do, so only something that
        has lately obeyed in two different directions, twice running each time, is really ours."""
        used, old = getattr(self.me, "before", (0, 0)), self.me.pos; self.me.update(self.push); mine = self.avatar.update(self.push)
        if mine: self.me.pos = (mine.x, mine.y); self.me.size = max(mine.w, mine.h); self.me.moved = self.eye.t
        elif self.avatar.id is not None and self.eye.t - self.avatar.seen < 1: self.me.pos = self.avatar.pos            # hidden for a moment
        elif self.avatar.ever or self.eye.t - self.a.play_since < 4 and len(self.eye.tracks) > 2: self.me.pos = None           # better not to know than to be wrong
        me = self.me.pos; self.known = mine is not None
        if me and old and any(used):
            dx, dy = me[0] - old[0], me[1] - old[1]; n = (dx * dx + dy * dy) ** .5
            if 2 < n < .15 * self.eye.W:
                ok = (dx * used[0] + dy * used[1]) / n > .6; ran = self.ran[1] + 1 if ok and self.ran[0] == used else int(ok); self.ran = (used, ran)
                if ran >= 2: self.obeyed[used] = self.eye.t; self.pace = .8 * self.pace + .2 * n / self.eye.dt
        times = sorted(self.obeyed.values()); self.held = max(self.held, times[-2]) if len(times) > 1 else self.held
        return me
    def step(self):
        self.n += 1; self.got = self.counters.look(self.eye); board = self.a.board
        won = board.points - getattr(self, "counted", board.points); self.counted = board.points                    # since we were last asked, which can be a second ago
        if board.sure: self.plans.curious = .3                                       # real points tell plans apart faster than guesses do
        if won or self.eye.change > .3: self.news = self.eye.t
        if board.sure: self.got = self.worth(won)                              # we can read the score, so points are what counts
        self.gain += self.got
        return self.type() if self.b.types and not self.b.point - {"click"} else self.point() if self.pointing else self.steer() if self.b.dirs else self.press()

    def worth(self, got):
        """Points as a reward: compared with what a win usually brings here, so that games counting in ones and in thousands look alike."""
        if got <= 0: return 0.0
        self.usual_win = got if not getattr(self, "usual_win", 0) else .9 * self.usual_win + .1 * got; return min(2.0, .6 * got / self.usual_win)

    # -- keys and no directions: a timing game, a rhythm game, a tug of war
    def press(self):
        t, p, ks = self.eye.t, self.prog(), self.keys
        if t >= self.until or self.plan is None:
            if self.plan: self.plans.tell(self.plan, max(-1, min(1, self.gain)))
            self.gain = 0.0; self.until = t + 3; self.plan = self.plans.pick([("turns", 50), ("turns", 100)] * (len(ks) > 1) + [(k, ms) for k in ks[:6] for ms in (100, 300, 800)] + [(k, 100) for g, k in self.b.first if g == "key" and k not in ks], lambda k: .6 if self.b.mash and k[0] == "turns" else 0)
        k, ms = self.plan; self.why = f"pressing {k} {ms}"
        if k == "turns":
            for i in range(4 if ms == 50 else 2): p.hold(ks[(self.n * 2 + i) % len(ks)], ms).hold((), 50 if ms == 50 else 0)
            return p
        p.hold(k, ms).hold((), 100 if ms < 300 else 300); p.commit = True; return p
    def type(self):
        w = self.WORDS[self.n % len(self.WORDS)]; p = self.prog(); self.why = f"typing {w}"; [p.tap(c, 50, 50) for c in w]; p.tap("Enter", 100, 1500); p.commit = True; return p

    # -- directions: plans of a few seconds, each a simple way to move about
    def shade(self, o):
        """The name of a colour, as a brief would say it."""
        import cv2, numpy as np
        h, s, v = cv2.cvtColor(np.uint8([[o.color]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
        if s < 60: return "white" if v > 190 else "black" if v < 60 else "grey"
        return "red" if h < 8 or h > 172 else ("orange" if v > 150 else "brown") if h < 20 else "yellow" if h < 34 else "green" if h < 85 else "cyan" if h < 98 else "blue" if h < 128 else "purple" if h < 150 else "pink"
    def likes(self, o):
        """Is this worth going to? Its colour and size, by what happened when we touched such a thing before; until then, by the brief."""
        c = self.shade(o); b = self.b; k = self.kind_of(o)
        return 2.0 if c in b.likes else -2.0 if c in b.shuns else self.taste.get(k, 0) + (0 if b.likes or abs(self.taste.get(k, 0)) >= .5 else .4 if self.hungry else .31 if not self.shoots and abs(o.vx) + abs(o.vy) < .03 * self.eye.W else 0)          # something new that stands still is worth a touch
    def kind_of(self, o):
        """The number of the first thing we saw that looked like this."""
        c, r = o.color, max(o.w, o.h)
        for i, (q, s) in enumerate(self.sorts):
            if sum(abs(int(a) - int(b)) for a, b in zip(c, q)) < 100 and .6 < r / s < 1.6: return i
        if len(self.sorts) < 60: self.sorts.append((c, r))
        return len(self.sorts) - 1
    def steer(self):
        import math
        e, b, t, p = self.eye, self.b, self.eye.t, self.prog(); d = b.dirs; e.pair(e.things()); me = self.feel(); W, H = e.W, e.H
        shoots = bool(b.fire or b.fire_dirs or b.clicks_act and "click" in b.point | {"hold"} & b.point); ways = [w for w in ("left", "right", "up", "down") if d.get(w)]
        self.shoots = shoots; fx, fy = abs(self.flow[0]), abs(self.flow[1])                                          # do things mostly come from one side? then line up with them
        if t >= self.until or self.plan is None:
            if self.plan and (me or self.plan == "sway" or isinstance(self.plan, tuple) or self.gain > .3): self.plans.tell(self.plan, max(-1, min(1, self.gain)))      # the others need to know where we are, or prove nothing
            plans = ["sway", "explore", "flee"] + ["fetch"] * bool(self.hungry or b.likes or not shoots or max(self.taste.values(), default=0) > .4) + ["level", "under"] * shoots + ["chase"] * (not b.has(r"\bavoid|\bdodge|\bsurvive") or b.fire_dirs != {}) + [("hold", w) for w in ways]
            bored = t - max(getattr(self, "news", 0), self.a.play_since) > 25 and self.n % 2 == 0             # no points and no new picture for long: whatever we do here is not it
            self.gain = 0.0; self.until = t + 4 + 4 * bored; self.plan = min(plans, key=lambda k: (self.plans.n.get(k, 0) + 2 * (k != "explore") + (isinstance(k, tuple)), str(k))) if bored else self.plans.pick(plans, lambda k: {"sway": .3, "fetch": .8 if self.hungry or b.likes else .35, "level": .7 if fx > .2 and fx > fy else .3, "under": .7 if fy > .2 and fy > fx else .2, "explore": .6 if self.roomy else .2}.get(k, 0) if isinstance(k, str) else .5 if k[1] == "up" and self.uphill else -.25 if self.roomy else -.1); self.turn = 0.0
        plan = self.plan; near = lambda o: math.hypot(o.x - me[0], o.y - me[1]); things = [o for o in e.tracks if o.area < .05 * W * H and o.age] if me or b.likes else []
        size = self.me.size or .05 * W; others = [o for o in things if o.id != self.avatar.id and (not me or self.known or near(o) > .8 * size)]; foes = [o for o in others if (abs(o.vx) + abs(o.vy) > .03 * W or e.lively(o)) and .3 * size < max(o.w, o.h) < 5 * size and not (me and max(o.w, o.h) < .6 * size and o.vx * (o.x - me[0]) + o.vy * (o.y - me[1]) > 0)]      # small and flying away: our own shot
        value = {id(o): self.likes(o) for o in others} if me else {}
        if me:
            if self.got > 0 and self.a.board.sure and (self.hungry or b.likes or not shoots):             # where we shoot, points come from shots, not from touching
                for k in {k for _, k, i in self.near if all(o.id != i for o in others)}: self.taste[k] = min(3, self.taste.get(k, 0) + .5)      # it was within reach, and now it is gone
            by = [o for o in others if near(o) < .8 * size + .6 * max(o.w, o.h)][:3]; self.close = [self.kind_of(o) for o in by]
            self.near = [q for q in self.near if q[0] > t - .7] + [(t, self.kind_of(o), o.id) for o in others if near(o) < 1.2 * size + .6 * max(o.w, o.h) + .2 * self.pace][:20]
        foes = [o for o in foes if value.get(id(o), 0) < .3]
        want = [0.0, 0.0]; toward = lambda o, g: [want.__setitem__(0, want[0] + g * (o.x - me[0]) / max(size, near(o))), want.__setitem__(1, want[1] + g * (o.y - me[1]) / max(size, near(o)))]
        for o in [o for o in foes if abs(o.vx) + abs(o.vy) > .03 * W][:12]: v = abs(o.vx) + abs(o.vy); self.flow = [self.flow[0] * .98 + .02 * o.vx / v, self.flow[1] * .98 + .02 * o.vy / v]
        i = 0 if plan == "level" else 1; coming = [o for o in foes if (o.x - me[0], o.y - me[1])[i] * self.flow[i] < 0] if me and plan in ("level", "under") and abs(self.flow[i]) > .2 else []
        foe = min(coming or foes, key=near) if me and foes else None
        if coming or me and plan in ("level", "under") and abs(self.flow[i]) > .2: far = .85 if self.flow[i] > 0 else .15; want[i] += max(-.8, min(.8, 4 * (far - me[i] / (W, H)[i])))      # keep our distance from where they appear
        if me:
            cell = (int(me[0] * 16 / W), int(me[1] * 10 / H)); self.seen[cell] = self.seen.get(cell, 0) + 1
            for o in others:
                c = self.shade(o) if b.likes or b.shuns else ""; r = near(o)
                if c in b.shuns and r < .2 * W: toward(o, -2 * (1 - r / (.2 * W)))
                elif c in b.likes and .1 * size < max(o.w, o.h) < 4 * size: toward(o, .6 * size / (r + size))
        if e.change > .3 and self.usual < .1: self.gain += .7                                     # we got somewhere new
        self.usual = .9 * self.usual + .1 * e.change
        if me and (plan == "explore" or self.roomy and not foes and not isinstance(plan, tuple)):                                                              # walk to places we have not been. Ways out are often in the middle of an edge
            doors = {(-1, 0): (.01, .5), (16, 0): (.99, .5), (0, -1): (.5, .01), (0, 10): (.5, .99)}
            if e.change > .3: self.seen = {min(doors, key=lambda q: abs(doors[q][0] * W - me[0]) + abs(doors[q][1] * H - me[1])): 6}; self.goal = None      # another room, and we stand where we came in
            goal = getattr(self, "goal", None); was, self.was = getattr(self, "was", me), me; self.jam = 0 if abs(was[0] - me[0]) + abs(was[1] - me[1]) > .004 * W else getattr(self, "jam", 0) + 1
            if goal and (goal[2] not in doors and abs(goal[0] - me[0]) + abs(goal[1] - me[1]) < 1.2 * size or self.jam > 5 or t - self.set_out > 7): self.seen[goal[2]] = self.seen.get(goal[2], 0) + 4; goal = None; self.jam = 0
            if not goal: self.set_out = t; goal = min([((i + .5) * W / 16, (j + .5) * H / 10, (i, j)) for i in range(16) for j in range(10)] + [(u * W, v * H, q) for q, (u, v) in doors.items()], key=lambda q: self.seen.get(q[2], 0) - (4 if self.roomy else 1) * (q[2] in doors) + self.rng.random() * 2)
            self.goal = goal; want[0] += (abs(goal[0] - me[0]) > .4 * size) * (1 if goal[0] > me[0] else -1); want[1] += (abs(goal[1] - me[1]) > .4 * size) * (1 if goal[1] > me[1] else -1)
        if plan == "fetch" and me:
            axes = [i for i, w in ((0, "left"), (1, "up")) if d.get(w)]; best = None; ahead = .2 * self.pace * (self.held > t - 3); X, Y = me[0] + self.push[0] * ahead, me[1] + self.push[1] * ahead      # where we will be when this reply lands
            for o in others:
                if value[id(o)] < .3 or max(o.w, o.h) > 5 * size: continue
                x, y = o.x + .4 * o.vx, o.y + .4 * o.vy
                if axes == [0]:                                                       # we only go sideways: meet it where it comes down to us
                    if o.vy > 10 and o.y < me[1]: T = (me[1] - o.y) / o.vy; x = o.x + o.vx * T; far = abs(x - X) / self.pace; late = far > T; c = T + 5 * late
                    else: continue
                else: c = math.hypot(x - X, y - Y) / self.pace
                c -= .5 * value[id(o)]
                if best is None or c < best[0]: best = (c, x, y)
            if best: dx, dy = best[1] - X, best[2] - Y; m = max(abs(dx), abs(dy), 1); want = [2 * dx / m if abs(dx) > .25 * size else 0, 2 * dy / m if abs(dy) > .25 * size else 0]
        if foe and plan in ("level", "under", "chase", "flee"):
            r = near(foe); dx, dy = foe.x + foe.vx * .3 - me[0], foe.y + foe.vy * .3 - me[1]
            if plan == "chase": toward(foe, 1.0)
            elif plan == "level": want[1] += dy / size if abs(dy) > .3 * size else 0; want[0] -= .8 * (dx > 0) - .8 * (dx < 0) if r < .15 * W else 0
            elif plan == "under": want[0] += dx / size if abs(dx) > .3 * size else 0; want[1] -= .8 * (dy > 0) - .8 * (dy < 0) if r < .15 * W else 0
        if isinstance(plan, tuple): want[0 if plan[1] in ("left", "right") else 1] += .8 if plan[1] in ("right", "down") else -.8
        elif not (plan == "fetch" and me and best) and abs(want[0]) + abs(want[1]) < .3 or plan == "sway":                                     # nothing to go by: keep going, and turn now and then or when nothing happens
            if t >= self.turn or e.change < .0005:
                pick = [w for w in ways if w != getattr(self, "way", None)] or ways
                self.way = self.rng.choice(pick); self.turn = t + self.p["turn_every_s"] * self.rng.uniform(.5, 1.6)
            v = Explore.VEC[self.way]; want = [want[0] + v[0], want[1] + v[1]]
        if len(ways) > 1 and self.held < t - 1 and (t - max(self.held, self.a.play_since) > self.patience * (2.5 if self.playing else 1) - 3 or self.a.hunt >= 0 and self.held < self.a.play_since > t - 2):           # do our keys still do anything? Go one way, then the other
            v = Explore.VEC[ways[self.n // 4 % 2]]; want = [2.0 * v[0], 2.0 * v[1]]
        elif foes and me and plan != "chase": want = self.dodge(want, foes, me, size)
        keys = []; m = max(abs(want[0]), abs(want[1]), 1e-6); ax = want[0] / m if d.get("left") or d.get("right") else 0; ay = want[1] / m if d.get("up") or d.get("down") else 0; self.push = (round(ax) if abs(ax) > .4 else 0, round(ay) if abs(ay) > .4 else 0)
        if self.push[0]: keys.append(d.get("right" if self.push[0] > 0 else "left"))
        if self.push[1]: keys.append(d.get("down" if self.push[1] > 0 else "up"))
        if me and any(self.push) and all(k and k in ("@left", "@right", "@up", "@down") for k in keys):         # the pointer leads us: put it where we want to be, not ever further ahead
            aim = best[1:] if plan == "fetch" and best and self.push == (round(want[0] / m) if abs(want[0] / m) > .4 else 0, round(want[1] / m) if abs(want[1] / m) > .4 else 0) else (me[0] + self.push[0] * .2 * H, me[1] + self.push[1] * .2 * H)
            self.why = f"{plan}, leading with the pointer"; return p.hold([b.act] if b.act and b.act != "@click" else (), 200, aim, "left" if b.act == "@click" and self.n % 2 else None)
        if keys and keys[0] and keys[0].startswith("@swipe"): self.why = f"{plan}, swiping"; return p.tap(keys[self.n % len(keys)], 100, 100)
        self.why = f"{plan}, {len(foes)} moving things" + ("" if me else ", where am I?"); at = btn = None; act = b.act
        if len(self.keys) > 1 and self.n % 9 == 0: act = self.keys[(self.n // 9) % len(self.keys)]                         # the other keys may do something as well
        tap = self.steps or not me and int(t / 4) % 2 == 1                                               # one press, one step: let go in between. When we cannot find ourselves, try that too
        if b.fire_dirs:
            if foe: dx, dy = foe.x - me[0], foe.y - me[1]; act = b.fire_dirs["right" if dx > 0 else "left"] if abs(dx) > abs(dy) else b.fire_dirs["down" if dy > 0 else "up"]
            else: act = list(b.fire_dirs.values())[self.n // 4 % 4] if self.n % 40 > 31 else None      # shooting at nothing only makes it harder to see which one is us
            return p.hold(keys + [act], 150).hold([act], 50).hold(keys + [act], 200) if tap else p.hold(keys + [act], 400)
        if b.clicks_act and (self.n % 3 == 0 or "hold" in b.point or foe):
            at = (foe.x + foe.vx * .3, foe.y + foe.vy * .3) if foe else (self.rng.uniform(.1, .9) * W, self.rng.uniform(.1, .9) * H); btn = "left"
        return p.hold(keys + [act], 100, at, btn).hold(keys, 50 if tap else 100, at).hold((), 50 if tap else 0)

    # -- the mouse and no directions: click, hold, drag and draw on whatever is there
    def look(self, x, y):
        """What a place looks like, roughly: its colours, so that one lucky click tells us about others like it."""
        g, k = self.eye.img, self.eye.k; r = max(2, g.shape[1] // 90); q = g[max(0, int(y / k) - r):int(y / k) + r + 1, max(0, int(x / k) - r):int(x / k) + r + 1].reshape(-1, 3); return tuple(int(v) for v in q.mean(0) // 40) + (int(q.std() // 25),)
    def judge(self):
        """What did the last thing we did change? Places that change by themselves do not count."""
        import cv2, numpy as np
        e = self.eye; kind, spot, old = self.last; self.last = None
        if old.shape != e.gray.shape: return
        m = (cv2.absdiff(old, e.gray) > 22) & (cv2.dilate(e.heat, np.ones((5, 5))) < .3)
        if kind[0] == "draw": x0, x1, y0, y1 = (int(v / e.k) for v in self.area); m[y0:y1, x0:x1] = False       # our own ink is not news
        place = (cv2.resize(e.gray, (24, 15), interpolation=cv2.INTER_AREA) // 32).tobytes(); known = self.pages.get(place, 0); self.pages[place] = known + 1      # going back to a picture we have had is not progress
        if len(self.pages) > 4000: self.pages = {}
        share = float(m.mean()); worked = share > .0004; self.flat = 0 if worked else self.flat + 1; x, y, q = int(spot[0] / e.k), int(spot[1] / e.k), m.shape[1] // 9; close = float(m[max(0, y - q):y + q, max(0, x - q):x + q].sum()) / max(1, int(m.sum())); good = (.05 + .3 * close if kind[0] != "draw" else .35) * worked / (1 + known)      # an answer where we clicked is part of the game, a whole new picture is mostly a menu
        if share > .15 and self.gain <= 0: self.leads[self.sig] = self.leads.get(self.sig, 0) + 1; good = .2 - .2 * self.leads[self.sig]        # it leads to other pages, but not to points
        if self.spots.value((kind[0], self.sig)) < .1: self.idle += .1 * (self.gain - self.idle)                     # points that come wherever we click are no credit to this click
        good += (1.0 if self.a.board.sure else .6) * max(-1, min(1, self.gain - (self.idle if self.a.board.sure else 0))); self.gain = 0.0; m = self.a.board.mine; spent = m.downs if m else 0
        if self.shop and spent > self.spent: good += .8                                             # we bought something
        self.spent = spent
        if worked: self.useful = e.t; self.turns = max(0, self.turns - .2)
        key = (round(spot[0] / 24), round(spot[1] / 24))
        if share > .15: self.dud = {}                                                            # another screen: everything is worth a new try
        elif not worked and good < .1: self.dud[key] = self.dud.get(key, 0) + 1
        else: self.dud.pop(key, None)
        self.spots.tell((kind[0], self.sig), good); self.deeds.tell(kind, good); was, self.did_before = self.did_before, (kind, self.sig)
        if was and self.a.board.sure and good > .3: k, q = was; self.spots.sums[k[0], q] = self.spots.sums.get((k[0], q), 0) + .5 * good; self.deeds.sums[k] = self.deeds.sums.get(k, 0) + .3 * good      # a number is believed only at the second look, so the one before may deserve it
    def dodge(self, want, foes, me, size):
        """Look a second ahead for each way we could go. Keep to the plan unless something would hit us, then take the clearest way."""
        import numpy as np
        d = self.b.dirs; xs = [0] + [i for i, w in ((-1, "left"), (1, "right")) if d.get(w)]; ys = [0] + [i for i, w in ((-1, "up"), (1, "down")) if d.get(w)]; ways = np.array([(x, y) for x in xs for y in ys], float)
        near = sorted(foes, key=lambda o: abs(o.x - me[0]) + abs(o.y - me[1]))[:12]; at = np.array([(o.x, o.y) for o in near]); v = np.array([(o.vx, o.vy) for o in near]); reach = np.array([.5 * max(o.w, o.h) + .9 * size for o in near])
        T = np.arange(1, 7) * .2; here = np.array(me) + np.array(self.push) * self.pace * .2                # this reply takes effect one step from now
        mine = here + ways[:, None] * self.pace * (T[None, :, None] - .2); edge = .4 * size; mine = np.clip(mine, edge, [self.eye.W - edge, self.eye.H - edge]); gap = np.linalg.norm(mine[:, :, None] - (at + v * T[:, None, None])[None], axis=3)
        risk = (np.maximum(0, 1 - gap / reach) * (1.5 - T)[None, :, None]).max(2).sum(1); m = max(abs(want[0]), abs(want[1]), 1e-6); plan = np.array([round(want[0] / m) if len(xs) > 1 else 0, round(want[1] / m) if len(ys) > 1 else 0])
        i = int(np.abs(ways - plan).sum(1).argmin())
        if risk[i] < .15: return want
        return list(ways[int((risk + .05 * np.abs(ways - plan).sum(1)).argmin())])
    def point(self):
        import math
        e, b, p, W, H = self.eye, self.b, self.prog(), self.eye.W, self.eye.H; p.commit = True
        if self.last:
            if e.news > .01 and e.t - self.did < 2.5: self.why = "waiting for it to settle"; p.commit = False; return p.hold((), 200)
            self.judge()
        if e.t - getattr(self, "useful", -99) < 8 or e.t - self.a.play_since < 8: self.alive = e.t                # it waits for us: that is not a frozen screen
        if self.flat >= 5 + 3 * min(self.turns, 5) and (b.first or b.again):                       # nothing answers: another page of the menu, or a puzzle gone wrong. Start, start over, skip, in turn
            moves = [m for m in (b.first + b.again if int(self.turns) % 2 == 0 else b.again + b.first) if m[0] == "key" or m[1]]; self.flat = 0; self.turns += 1
            if moves: self.why = f"nothing answers: {moves[0]}"; self.dud = {}; g, w = moves[0]; self.did = e.t; return (p.tap(w, 100, 300) if g == "key" else p.swipe(w, 200, .7).hold((), 200))
        have = b.point or {"click"}; deeds = []
        if have & {"click", "move"} or b.clicks_act and not have & {"draw", "hold", "drag"}: deeds += [("click",)]
        if "hold" in have and "draw" not in have: deeds += [("hold", ms) for ms in (300, 800, 1600)]
        if "swipe" in have: deeds += [("swipe", w) for w in ("left", "right", "up", "down")]
        if "drag" in have: deeds += [("sling", i, r) for i in range(8) for r in (.12, .3)] + [("onto",)]
        if have & {"drag", "click"} and b.has(r"\bswap|\bneighbou?r|\badjacent|\bnext to\b"): deeds += [("pair", i) for i in range(4)]
        if "draw" in have: deeds += [("draw", s, i) for s in ("line-up", "line-down", "line-left", "line-right", "vee", "caret", "circle", "zigzag", "box") for i in range(len(self.places()))]
        deed = self.deeds.pick(deeds, lambda k: .15 if k[0] in ("click", "onto") else 0); self.did = e.t; self.why = " ".join(map(str, deed)) + f", {self.flat} duds"
        if deed[0] == "draw": x, y, r = self.places()[deed[2]]; self.area = (max(0, x - 2 * r), x + 2 * r, max(0, y - 2 * r), y + 2 * r)
        else: x, y, r = self.target(deed[0])
        self.last = (deed, (x, y), e.gray.copy()); self.sig = self.look(x, y)
        if deed[0] == "click": p.click(x, y)
        elif deed[0] == "hold": p.press(x, y, deed[1])
        elif deed[0] == "swipe": p.swipe(deed[1], 200, .6)
        elif deed[0] == "sling": a = deed[1] * math.pi / 4 + self.rng.uniform(-.3, .3); f = deed[2] * H; p.drag((x, y), (x + f * math.cos(a), y + f * math.sin(a)), 300, rest=100)
        elif deed[0] == "onto": q = self.target("drop"); p.drag((x, y), q[:2], 350, rest=100)
        elif deed[0] == "pair": a = deed[1] * math.pi / 2; q = (x + 1.15 * r * round(math.cos(a)), y + 1.15 * r * round(math.sin(a))); p.click(x, y).hold((), 100).click(*q) if "click" in have else p.drag((x, y), q, 200)
        else: p.stroke(self.shape(deed[1], x, y, r), 600)
        return p.hold((), 150)
    def target(self, deed):
        """A place to act on: things and buttons on the screen first, and now and then anywhere at all."""
        e, W, H = self.eye, self.eye.W, self.eye.H; spots = [(o.x + o.vx * .3, o.y + o.vy * .3, max(o.w, o.h)) for o in e.track(e.things()) if o.area > .0002 * W * H and max(o.w / W, o.h / H) < .4][:40]
        spots += [(x, y, .05 * W) for x, y in e.buttons()] + [(self.rng.uniform(.04, .96) * W, self.rng.uniform(.05, .95) * H, .06 * W) for _ in range(12)]; n = len(spots) - 12
        spots = [q for q in spots if 0 <= q[0] < W and 0 <= q[1] < H]; keys = {i: (deed, self.look(*q[:2])) for i, q in enumerate(spots)}; best = self.spots.pick(list(set(keys.values())), lambda k: 0) if deed != "drop" and self.rng.random() < .5 else None
        known = [self.spots.value(k) - .5 * self.dud.get((round(spots[i][0] / 24), round(spots[i][1] / 24)), 0) for i, k in keys.items()]
        if self.a.board.sure and max(known) > .12 and self.rng.random() < .75: return spots[known.index(max(known))]              # we know what brings points: mostly do that
        def worth(i):
            q = spots[i]; return self.spots.value(keys[i]) + .3 * (keys[i] == best) - .5 * self.dud.get((round(q[0] / 24), round(q[1] / 24)), 0) + .15 * (i < n) + .15 * min(1, q[2] / (.05 * W)) + self.rng.random() * (.2 if self.a.board.sure else .4)
        return spots[max(range(len(spots)), key=worth)]
    def places(self):
        """Where to draw: the part of the screen the brief names, or the middle."""
        b, W, H = self.b, self.eye.W, self.eye.H; y, r = (.84, .11) if b.has(r"\bat the bottom|\blower (?:part|half)|below") else (.16, .11) if b.has(r"\bat the top|\bupper (?:part|half)") else (.5, .25)
        return [(x * W, y * H, r * H) for x in ((.25, .75) if b.has(r"\bleft half\b|\bright half\b|\bleft side\b") else (.5,))]
    @staticmethod
    def shape(s, x, y, r):
        import math
        q = {"line-up": [(0, 1), (0, -1)], "line-down": [(0, -1), (0, 1)], "line-left": [(1, 0), (-1, 0)], "line-right": [(-1, 0), (1, 0)], "vee": [(-1, -1), (0, 1), (1, -1)], "caret": [(-1, 1), (0, -1), (1, 1)], "zigzag": [(-1, -1), (1, -1), (-1, 1), (1, 1)],
             "box": [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], "circle": [(math.sin(i * math.pi / 6), -math.cos(i * math.pi / 6)) for i in range(13)]}[s]
        return [(x + a * r * .8, y + b * r * .8) for a, b in q]

class Me:
    """Finds which object on screen is ours: the one that moves the way we push."""
    def __init__(self): self.score, self.blob, self.speed = {}, None, None
    def update(self, eye, push, axis):
        """push: the (x, y) direction chosen last time, each -1, 0 or 1. A choice takes effect one decision later, so the
        movement we can see now came from the choice BEFORE that one."""
        push, self.before = getattr(self, "before", (0, 0)), push
        best = None
        for b in eye.tracks:
            k = (round(b.w / 12), round(b.h / 12), round((b.y if axis == "x" else b.x) / 24) if axis != "xy" else 0)
            along = b.vx * push[0] + b.vy * push[1]; off = abs(b.vx) * (not push[0]) + abs(b.vy) * (not push[1])
            if b.age and any(push): self.score[k] = .9 * self.score.get(k, 0) + (1 if along > 25 else -.6 if along < -25 else -.15) - (.4 if off > 60 else 0)
            s = self.score.get(k, 0)
            if s > .8 and (best is None or s > best[0]): best = (s, b)
        if best: self.blob = best[1]
        return self.blob if best else None

class Race(Skill):
    """Hold the accelerator and steer toward the middle of the road ahead, around anything on it."""
    name = "race"
    def step(self):
        import cv2, numpy as np
        e, b = self.eye, self.b; g = cv2.cvtColor(e.img, cv2.COLOR_BGR2LAB).astype(np.int16); H, W = g.shape[:2]; c = W // 2; best = None
        rows = [int(H * f) for f in (.62, .66, .70, .74)]; xs, blocked = [], False
        for y in rows:
            for x0 in (c, c - W // 9, c + W // 9):
                near = np.median(g[y - 2:y + 3, x0 - 4:x0 + 5].reshape(-1, 3), 0); m = np.abs(g[y] - near).max(1) < 14
                if m.mean() > .2: break
            if m.mean() > .15:
                idx = np.flatnonzero(m); lo, hi = np.percentile(idx, [4, 96]); xs.append((lo + hi) / 2)
        err = (sum(xs) / len(xs) - c) / W if xs else 0; self.why = f"road is {err:+.2f} from centre"
        last = getattr(self, "err", err); self.err = err; u = err * self.p["steer_gain"] + (err - last) * self.p["steer_damp"]
        ms = min(200, 50 * round(abs(u) * 20)); p = self.prog(); gas = b.gas or b.dirs.get("up")
        if ms: p.hold([gas, b.dirs.get("right" if u > 0 else "left")], ms)
        return p.hold(gas, 400 - ms)

class Slide(Skill):
    """Sliding tiles: keep the big ones in one corner. Move away from it only when nothing else moves."""
    name = "slide"
    def __init__(self, a): super().__init__(a); self.miss = 0
    def step(self):
        d = self.b.dirs; self.miss = 0 if self.eye.change > .002 else self.miss + 1; p = self.prog(); self.why = "corner strategy"
        order = [("down", "left"), ("down", "left"), ("right", "down"), ("up", "down")][min(self.miss, 3)]
        for k in order: p.tap(d.get(k), 50, 50)
        return p

def scenery_free(eye, long=.12):
    """Foreground with long straight lines (floors, borders) removed, so things standing on a floor come apart from it."""
    import cv2, numpy as np
    m = eye.background().copy(); H, W = m.shape
    lines = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, max(9, int(W * long))), np.uint8))
    m[lines > 0] = 0; return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))

class Runner(Skill):
    """Something runs toward us from the right: jump so that we are at the top when it passes under."""
    name = "runner"
    def __init__(self, a): super().__init__(a); self.speed, self.me_x, self.jumped, self.floor, self.rows = None, None, -9, None, []
    def step(self):
        e, t = self.eye, self.eye.t; bs = [b for b in e.track(e.blobs(scenery_free(e), 10)) if b.h > .04 * e.H and b.w < .3 * e.W]
        fast = [b for b in bs if b.age and b.vx < -.15 * e.W]
        for b in fast:                                        # a mismatched pair gives a wild speed, so use the middle of the last nine
            self.seen = (getattr(self, "seen", []) + [-b.vx])[-9:]; self.speed = sorted(self.seen)[len(self.seen) // 2]
        still = [b for b in bs if b.age >= 2 and abs(b.vx) < 20 and b.x < .4 * e.W]
        if still: m = max(still, key=lambda b: b.h * min(b.w, b.h * 1.5)); self.rows = self.rows[-14:] + [(m.right, m.bottom, m.h)]; self.me_x, self.floor, self.size = (sorted(r[i] for r in self.rows)[len(self.rows) // 2] for i in range(3))
        if self.me_x is None: self.me_x, self.floor, self.size = .14 * e.W, .85 * e.H, .2 * e.H
        v = self.speed or .6 * e.W; p = self.prog(); self.why = f"nothing coming, speed {v:.0f}"
        ahead = sorted((b for b in bs if b.left > self.me_x + 2 and b.bottom > self.floor - .75 * self.size and b not in still), key=lambda b: b.left)
        for b in ahead:
            eta = (b.left - self.me_x) / v - .2; lead = self.p["jump_lead_s"] - .5 * b.w / v                      # seconds from when this reply lands
            wait = eta - lead
            if wait > .2: break
            if t - self.jumped > .35:
                self.jumped = t + .2 + max(0, wait); self.why = f"jump, contact in {eta:.2f}s"; wait = max(0, 50 * round(wait * 20))
                p.hold((), wait).hold(self.b.jump or self.b.fire or "Space", 200); p.commit = True; return p
        return p.hold((), 200)

class Shooter(Skill):
    """Ship on a line, targets above: line up with the lowest target, keep firing, step out from under anything falling."""
    name = "shooter"
    def __init__(self, a): super().__init__(a); self.me, self.push = Me(), 0
    def step(self):
        e, b = self.eye, self.b; e.track(); me = self.me.update(e, (self.push, 0), "x"); self.speed = getattr(self, "speed", .3 * e.W); fire = b.fire or "Space"; L, R = b.dirs.get("left"), b.dirs.get("right")
        low = [o for o in e.tracks if o.y > .6 * e.H and o.w < .2 * e.W]
        if me is None and low and not self.me.score: me = max(low, key=lambda o: o.y)
        d = 0
        if me is None: self.why = "finding my ship"; d = 1 if int(self.eye.t / .4) % 2 else -1
        else:
            if self.push and me.age: self.speed = .7 * self.speed + .3 * max(30, abs(me.vx))
            x = me.x + self.push * self.speed * .2; danger = [o for o in e.tracks if o is not me and o.vy > .05 * e.H and o.y < me.y and o.area < me.area * 1.5 and abs(o.x + o.vx * .3 - x) < me.w * .8 + o.w and (me.y - o.y) / max(1, o.vy) < 1.1]
            if danger: o = min(danger, key=lambda o: me.y - o.y); d = 1 if o.x <= x else -1; d = -d if not .08 * e.W < x + d * me.w < .92 * e.W else d; self.why = "dodging"
            else:
                foes = [o for o in e.tracks if o is not me and o.bottom < me.top - .05 * e.H and .3 * me.w < o.w < 4 * me.w and o.h > .3 * me.h]
                if foes:
                    o = min(foes, key=lambda o: abs(o.x + o.vx * .6 - x) - .3 * o.y); tx = o.x + o.vx * (.2 + (me.y - o.y) / (1.0 * e.H)); self.why = f"aiming at {len(foes)} targets"
                    d = 0 if abs(tx - x) < .35 * me.w else (1 if tx > x else -1)
                else: self.why = "no targets"; d = 1 if int(e.t) % 4 < 2 else -1
        self.push = d; k = R if d > 0 else L if d < 0 else None
        return self.prog().hold([k, fire], 100).hold(k, 50).hold([k, fire], 50)

class Aim(Skill):
    """Mouse shooter: point at the nearest threat, lead it, hold fire, and back away from the crowd."""
    name = "aim"
    def __init__(self, a): super().__init__(a); self.me, self.push, self.pos = Me(), (0, 0), None
    def step(self):
        e, b = self.eye, self.b; e.track(); me = self.me.update(e, self.push, "xy")
        if me: self.pos = (me.x, me.y)
        x, y = self.pos or (e.W / 2, e.H / 2); foes = [o for o in e.tracks if o is not me and o.age >= 1 and .0002 * e.W * e.H < o.area < .03 * e.W * e.H and (abs(o.vx) + abs(o.vy)) > .02 * e.W and abs(o.x - x) + abs(o.y - y) > .05 * e.W and .06 * e.H < o.y < .95 * e.H]
        p = self.prog(); keys = []; self.push = (0, 0)
        if foes:
            o = min(foes, key=lambda o: (o.x - x) ** 2 + (o.y - y) ** 2); at = (o.x + o.vx * .3, o.y + o.vy * .3); ax = sum((x - q.x) / max(900, (x - q.x) ** 2 + (y - q.y) ** 2) for q in foes); ay = sum((y - q.y) / max(900, (x - q.x) ** 2 + (y - q.y) ** 2) for q in foes)
            ax += (e.W / 2 - x) / e.W ** 2 * 6; ay += (e.H / 2 - y) / e.H ** 2 * 6; n = max(abs(ax), abs(ay), 1e-9)
            self.push = (round(ax / n), round(ay / n)); self.why = f"{len(foes)} targets"
        else:
            import math
            at = (x + .3 * e.W * math.cos(e.t * 3), y + .3 * e.H * math.sin(e.t * 3)); self.why = "sweeping"; self.push = (1 if math.sin(e.t * .7) > 0 else -1, 0)
        d = b.dirs
        if self.push[0]: keys.append(d.get("right" if self.push[0] > 0 else "left"))
        if self.push[1]: keys.append(d.get("down" if self.push[1] > 0 else "up"))
        return p.hold(keys, 300, at, "left")

class Drop(Skill):
    """Something swings or slides and we choose the moment: press when it will be over the middle. If we can steer it, steer, press, wait."""
    name = "drop"
    def __init__(self, a): super().__init__(a); self.last = -9; self.xs = []; self.n = 0
    def press(self, p): return p.tap(self.b.start[0] if self.b.start else self.b.act or "Space", 100, 50) if not self.b.click_start and self.b.dirs or not self.b.mouse and self.b.act else p.click(self.eye.W / 2, self.eye.H * .55)
    def step(self):
        e, t = self.eye, self.eye.t; p = self.prog()
        if self.b.dirs:                                                        # steerable: try different places, then let it finish
            if t < self.last + .4: return p.hold((), 200)
            if e.change > .004 and t - self.last < 4: self.why = "waiting for it to finish"; return p.hold((), 200)
            self.n += 1; self.last = t; way = self.b.dirs.get("right" if self.n % 3 else "left"); self.why = f"attempt {self.n}"
            p.hold(way, self.rng.choice([150, 300, 450, 700, 1000])); self.press(p); p.commit = True; return p
        up = [b for b in e.movers(20) if b.y < .6 * e.H and .06 * e.W < b.w < .5 * e.W]
        if up and e.change < .5: o = max(up, key=lambda b: b.area); self.xs = [q for q in self.xs if q[0] > t - 3] + [(t, o.x)]
        fit = self.swing(t); self.why = "watching the swing"; self.seen_swing = t if fit else getattr(self, "seen_swing", t); self.lost = t - self.seen_swing > 5
        if fit and t - self.last > .8:
            c, x_at, amp = fit; best = min(range(4), key=lambda i: abs(x_at(t + .25 + .05 * i) - c)); miss = abs(x_at(t + .25 + .05 * best) - c); self.why = f"swing of {amp:.0f}px, off by {miss:.0f}"
            if miss < max(4, .12 * amp): self.last = t; self.xs = []; p.hold((), 50 * best); self.press(p); p.commit = True; return p
        elif t - self.last > 7: self.last = t; self.xs = []; return self.press(p)
        return p.hold((), 200)
    def swing(self, t):
        """Fit x = c + a sin(wt) + b cos(wt) to the last few seconds. Nothing to go on yet, or a bad fit, gives None."""
        import numpy as np
        if len(self.xs) < 7: return None
        T = np.array([q[0] - t for q in self.xs]); X = np.array([q[1] for q in self.xs]); best = None
        for w in np.arange(1.2, 13, .2):
            M = np.stack([np.ones_like(T), np.sin(w * T), np.cos(w * T)], 1); s, *_ = np.linalg.lstsq(M, X, rcond=None); r = float(np.abs(M @ s - X).mean())
            if best is None or r < best[0] - 1e-6: best = (r, w, s)
        r, w, s = best; amp = float(np.hypot(s[1], s[2]))
        if amp < .02 * self.eye.W or amp > .6 * self.eye.W or r > .25 * amp: return None
        return float(s[0]), (lambda q: float(s[0] + s[1] * np.sin(w * (q - t)) + s[2] * np.cos(w * (q - t)))), amp

class Self:
    """Keeps hold of our own character: the moving thing whose moves match our keys. It stays where it was while it stands still."""
    def __init__(self, eye): self.e, self.pos, self.size, self.votes, self.old, self.color, self.sure, self.moved, self.move = eye, None, None, {}, [], None, 0, -9.0, {}
    def key(self, b): return tuple((c + 32) // 64 for c in b.color)
    def probe(self, n):
        """Who are we? Pick a moving thing and push against its heading: if it is us, it turns round."""
        live = [(self.votes.get(k, 0), k, m) for k, m in self.move.items() if self.e.t - m[2] < .5]
        if not live: return None
        live.sort(key=lambda q: -q[0]); _, _, (dx, dy, _) = live[(n // 3) % min(4, len(live))]
        return ("left" if dx > 0 else "right") if abs(dx) > abs(dy) else ("up" if dy > 0 else "down")
    def update(self, push):
        import numpy as np
        push, self.before = getattr(self, "before", (0, 0)), push           # what we see now came from the choice before last
        e = self.e; now = [b for b in e.movers(6) if b.w < .16 * e.W and b.h < .2 * e.H]; hit = None
        spots = self.spots = {q: ts for q, ts in getattr(self, "spots", {}).items() if ts[-1] > e.t - 6}; keep = []
        for b in now:                                                            # something that keeps changing in one place is blinking, not moving
            q = (round(b.x / 5), round(b.y / 5)); ts = spots.setdefault(q, []); ts.append(e.t); near = [t for i in (-1, 0, 1) for j in (-1, 0, 1) for t in spots.get((q[0] + i, q[1] + j), []) if t > e.t - 6]
            if len(near) < 4 or self.pos and abs(b.x - self.pos[0]) + abs(b.y - self.pos[1]) < 8 and self.moved > e.t - 2: keep.append(b)
        now = keep
        for b in now:
            b.color = None
            y0, x0 = max(0, int(b.top / e.k) - 5), max(0, int(b.left / e.k) - 5); pad = e.img[y0:int(b.bottom / e.k) + 6, x0:int(b.right / e.k) + 6].reshape(-1, 3).astype(int)      # its main colour, told apart from the floor by looking just outside it
            if len(pad):
                q = (pad >> 5) @ np.array([64, 8, 1]); v, c = np.unique(q, return_counts=True); own = pad[(np.abs(pad - np.median(pad[q == v[c.argmax()]], 0)).max(1) > 45)]
                if len(own) > 3: q = (own >> 5) @ np.array([64, 8, 1]); v, c = np.unique(q, return_counts=True); b.color = tuple(int(z) for z in np.median(own[q == v[c.argmax()]], 0))
            if b.color is None: continue
            near = [o for o in self.old if self.key(o) == self.key(b) and abs(o.x - b.x) + abs(o.y - b.y) < .12 * e.W]
            if not near: continue
            o = min(near, key=lambda o: abs(o.x - b.x) + abs(o.y - b.y)); dx, dy = b.x - o.x, b.y - o.y; n = abs(dx) + abs(dy)
            if n < 2: continue
            k = self.key(b); was = self.move.get(k); self.move[k] = (dx / n, dy / n, e.t)
            if not any(push): continue
            fit = (dx * push[0] + dy * push[1]) / n; turned = was and e.t - was[2] < .7 and (was[0] * dx + was[1] * dy) / n < -.6      # it was going the other way until we pushed
            self.votes[k] = .94 * self.votes.get(k, 0) + ((1.6 if turned else .7) if fit > .8 else -.35)
        now = [b for b in now if b.color is not None]; good = [b for b in now if self.votes.get(self.key(b), 0) > 1]
        if self.pos: good = [b for b in good if abs(b.x - self.pos[0]) + abs(b.y - self.pos[1]) < .15 * e.W] or ([] if self.sure < 8 else good)
        self.sure = 0 if good else self.sure + 1
        if good:
            hit = max(good, key=lambda b: self.votes[self.key(b)] - (abs(b.x - self.pos[0]) + abs(b.y - self.pos[1])) / e.W * 10 if self.pos else self.votes[self.key(b)])
            if self.pos and abs(hit.x - self.pos[0]) + abs(hit.y - self.pos[1]) > 4: self.moved = e.t
            self.pos = (hit.x, hit.y); s = max(hit.w, hit.h); self.size = s if self.size is None else .9 * self.size + .1 * s
        elif self.sure > 40: self.pos = None; self.votes = {}; self.sure = 0
        self.old = now; return hit

class Explore(Skill):
    """Mazes and dungeons. Learn which colours stop us and which let us through, then walk the shortest way to the nearest
    place we have not been, or thing worth picking up."""
    name = "explore"
    BACK = {"left": "right", "right": "left", "up": "down", "down": "up"}; VEC = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
    def __init__(self, a): super().__init__(a); self.me = Self(a.eye); self.dir = None; self.seen = {}; self.bad = {}; self.ox = self.oy = 0.0; self.was = None; self.ahead = None; self.stay = 0; self.n = 0
    def marks(self): return [(*self.me.pos, (0, 0, 255))] if self.me.pos else []
    def scroll(self):
        """How far the camera moved since the last frame, from the shift that best lines the two frames up."""
        import cv2, numpy as np
        e = self.eye
        if e.prev is None or e.change < .06: return 0, 0                      # a moving camera changes most of the picture
        (dx, dy), r = cv2.phaseCorrelate(np.float32(e.prev), np.float32(e.gray)); return (dx * e.k, dy * e.k) if r > .12 and abs(dx) + abs(dy) > .8 else (0, 0)
    def step(self):
        e, b, t = self.eye, self.b, self.eye.t; dirs = [d for d in self.VEC if b.dirs.get(d)]; dx, dy = self.scroll(); self.ox += dx; self.oy += dy; self.n += 1
        push = self.VEC.get(self.dir, (0, 0)); self.me.update(push); self.size = self.me.size or .05 * e.W; c = self.size
        x, y = self.me.pos or (e.W / 2, e.H / 2); wx, wy = x - self.ox, y - self.oy; cell = lambda i, j: (int(i // c), int(j // c)); here = cell(wx, wy); self.seen[here] = self.seen.get(here, 0) + 1
        step = abs(wx - self.was[0]) + abs(wy - self.was[1]) if self.was else 99; moved = step > .004 * e.W or (self.me.pos is None and e.change > .004); self.was = (wx, wy)
        acted, self.acted = getattr(self, "acted", None), self.dir
        if acted and not moved: self.stay += 1; self.bad[(here, acted)] = t
        else: self.stay = 0
        if not dirs: return self.prog().hold((), 200)
        loot = [o for o in e.objects() if o.w < 1.2 * c and o.h < 1.2 * c and o.area > 6 and abs(o.x - x) + abs(o.y - y) > .6 * c] if self.me.pos else []
        def worth(d):
            vx, vy = self.VEC[d]; s = sum(-self.seen.get(cell(wx + vx * c * i, wy + vy * c * i), 0) * .35 / i for i in (1, 2, 3, 4))
            for o in loot:
                f = (o.x - x) * vx + (o.y - y) * vy; side = abs((o.x - x) * vy) + abs((o.y - y) * vx)
                if f > 0 and side < .5 * c: s += 1.6 * c / (f + c)
            if t - self.bad.get((here, d), -99) < self.p["blocked_memory_s"]: s -= 8
            if d == self.BACK.get(self.dir): s -= self.p["turn_back_cost"]
            if d == self.dir and moved: s += 1.0
            return s + self.rng.random() * .5
        ranked = sorted(dirs, key=worth, reverse=True); best = ranked[0]
        if self.me.pos is None: d = self.me.probe(self.n); best = self.dir if self.n % 3 and self.dir in dirs else d if d in dirs else dirs[(self.n // 2) % len(dirs)]                              # try each way in turn and watch what follows
        elif self.stay >= 3 and self.stay % 3 == 0: best = self.rng.choice(dirs)                     # nothing we believe in works, so shake things up
        self.why = f"{'moving' if moved else 'blocked'}, going {best}" + ("" if self.me.pos else " (looking for myself)"); self.dir = best; p = self.prog(); keys = [b.dirs.get(best)]
        if b.fire and self.n % 3 == 0: return p.hold(keys + [b.fire], 150).hold(keys, 50)
        return p.hold(keys, 300)

class Platform(Skill):
    """Side-on world: keep going one way, jump often, turn round when we stop making progress."""
    name = "platform"
    def __init__(self, a): super().__init__(a); self.dir, self.since, self.j = "right", 0, 0
    def step(self):
        t, b = self.eye.t, self.b; me = getattr(self, "me", None) or Me(); self.me = me; self.eye.track(); m = me.update(self.eye, (1 if self.dir == "right" else -1, 0), "x")
        x = m.x if m else None; hist = self.hist = [h for h in getattr(self, "hist", []) if h[0] > t - 1.4] + ([(t, x)] if x is not None else [])
        stuck = len(hist) > 4 and hist[-1][0] - hist[0][0] > 1 and abs(hist[-1][1] - hist[0][1]) < .03 * self.eye.W
        if t - self.since > self.p["one_way_s"] * self.rng.uniform(.6, 1.4) or stuck: self.dir = "left" if self.dir == "right" else "right"; self.since = t; self.hist = []
        k = b.dirs.get(self.dir); self.j += 1; self.why = f"heading {self.dir}"; p = self.prog()
        return p.hold([k, b.jump], 200) if self.j % 5 < 3 else p.hold(k, 200)

def route():
    """Which skill plays which kind of game. One per line, so that two people adding skills rarely collide."""
    import ballmaze, crawl, dig, dogfight, dungeon, fight, flap, follow, maze, mines, paddle, platform_plan, puzzles, tiles, towers
    return {
        "aim": Aim,
        "crawl": crawl.Crawl,
        "defense": puzzles.Poke,
        "dig": dig.Dig,
        "dogfight": dogfight.Dogfight,
        "drop": Drop,
        "dungeon": dungeon.Dungeon,
        "falling": puzzles.Falling,
        "fight": fight.Arena,
        "flap": flap.Flap,
        "follow": follow.Follow,
        "maze": maze.Maze,
        "mines": mines.Mines,
        "paddle": paddle.Rally,
        "platform": platform_plan.Planner,
        "race": Race,
        "roll": ballmaze.Roll,
        "runner": Runner,
        "shooter": Shooter,
        "slide": tiles.Tiles,
        "snake": puzzles.Snake,
        "towers": towers.Towers,
    }
