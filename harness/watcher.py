"""Follows what is written on the screen: which number is our score, and whether a page tells us that the game is over or how to go on.

A number is known by its place. Which one is the score follows from the words beside it, from what the brief says the score is, and from
how it behaves: a score rises, by uneven steps, and starts again with the game; a clock ticks; lives fall.

How to ask, once agent.step() has seen the picture (agent.watcher is this object; look() runs once for every picture):
    watcher.points   all points won so far in these ten minutes, over all games. Take the difference between two moments to judge who played better
    watcher.got      points won since the picture before
    watcher.sure     True once the score has been found and has risen. While it is False, points = 0 means "cannot tell", not "nothing won"
    watcher.mine     the place of the score, or None. watcher.mine.v is the number on the screen now, and watcher.mine.starts counts how often it began again
    watcher.doubtful True while another number seems to be the better one: do not judge anyone then
    watcher.message()  what the page says if play has stopped ("GAMEOVER", ...), or None; watcher.ways() lists the keys and buttons it names"""
import re
import cv2, numpy as np
import reader

KEYS = {"SPACE": "Space", "SPACEBAR": "Space", "ENTER": "Enter", "RETURN": "Enter", "ANYKEY": "Space"}
OVER = ("GAMEOVER", "YOUDIED", "YOULOSE", "YOULOST", "YOUAREDEAD", "YOUREDEAD", "YOUCRASHED", "YOUWIN", "YOUWON", "TRYAGAIN", "PLAYAGAIN", "STARTAGAIN", "ONEMORETRY", "RETRY", "REPLAY", "FINALSCORE", "YOURSCORE", "TIMEISUP", "TIMESUP", "TIMEUP", "OUTOFTIME",
        "LEVELCOMPLETE", "LEVELCLEAR", "STAGECLEAR", "NEXTLEVEL", "TOCONTINUE", "TORESTART", "TOSTART", "TOPLAY", "TOBEGIN", "CONGRATULATIONS",)
HALT = ("PAUSED", "GAMEPAUSED")
GO = ("PLAYAGAIN", "TRYAGAIN", "RETRY", "REPLAY", "RESTART", "AGAIN", "NEXTLEVEL", "NEXT", "CONTINUE", "RESUME", "NEWGAME", "STARTGAME", "START", "PLAY", "BEGIN", "OK")      # written on buttons, best first
ASK = ("PRESS", "CLICK", "TAP", "HIT")
GOOD = {"SCORE": 4, "POINTS": 3, "POINT": 2, "PTS": 2, "KILLS": 1, "COINS": 1, "MONEY": 1, "CASH": 1, "GOLD": 1, "HITS": 1, "DISTANCE": 1, "LINES": .5, "LEVEL": -1, "STAGE": -1, "WAVE": -1, "ROOM": -1, "ROUND": -1}
BAD = {w: -4 for w in ("BEST", "HIGH", "HISCORE", "HIGHSCORE", "HI", "TOP", "RECORD")} | {w: -3 for w in ("TIME", "TIMER", "LIVES", "LIFE", "HEALTH", "HP", "AMMO", "SHOTS", "MOVES", "FPS", "SPEED", "MPH", "COMBO", "LEFT", "ENERGY", "FUEL", "SHIELD", "SECONDS")}

TWINS = (("S", "5"), ("Y", "4"), ("A", "4"), ("B", "8"), ("G", "6"), ("E", "6"), ("Z", "2"))      # letters that some fonts draw like a digit
class Page:
    """One reading of the screen, ready to be searched for words."""
    def __init__(s, words, t):
        s.words, s.t = [w for w in words if len(w.p) < 40], t; s.at = [i for i, w in enumerate(s.words) for _ in w.p]; s.first = {i for i in range(len(s.at)) if i == 0 or s.at[i] != s.at[i - 1]}; s.P = np.concatenate([w.p for w in s.words] or [np.zeros((0, len(reader.CLASSES)))]); s.L = s.P.copy()
        for a, d in TWINS: s.L[:, reader.CODE[a]] = np.maximum(s.L[:, reader.CODE[a]], .85 * s.P[:, reader.CODE[d]])                # square fonts: a Y looks like a 4
        s.begin = np.array(sorted(s.first), int); s.begin2 = np.array(sorted(s.first | {i + 1 for i in s.first}), int)
        s.row = np.array([w.row for w in s.words])[s.at] if s.words else np.zeros(0)
    def find(s, word):
        """Where a word (or words run together) stands: (words it is made of, how sure). It must start and end with whole words."""
        n, m = len(word), len(s.P); out = []
        if m < n: return out
        at = s.begin if n < 7 else s.begin2; at = at[at <= m - n]
        if not len(at): return out
        q = s.L[at[:, None] + np.arange(n), [reader.CODE[c] for c in word]]; ok = np.flatnonzero(q.sum(1) > .62 * n)
        for i, j0 in zip(at[ok].tolist(), ok):
            if int((q[j0] < .2).sum()) > (n >= 5) + (n >= 10): continue
            j = i + n; stop = lambda j: j == m or j in s.first                                 # a "!" or a bracket reads as a letter
            if s.row[i] == s.row[j - 1] and (i in s.first or i - 1 in s.first and n > 6) and (stop(j) or stop(j + 1) and s.P[j].argmax() == 1): out.append((s.words[s.at[i]:s.at[i + n - 1] + 1], float(q[j0].mean())))
        return out
    def line(s, w): return [q for q in s.words if q.row == w.row]

class Slot:
    """A place where a number stands."""
    def __init__(s, w, t): s.move(w, t); s.v = s.new = None; s.since = t; s.label = 0.0; s.names = {}; s.ups, s.downs, s.low, s.wrote, s.steps, s.starts, s.total, s.paid, s.dip, s.flips = 0, 0, 0, -9.0, [], 0, 0, 0, None, []
    def move(s, w, t): s.x, s.y, s.w, s.h, s.light, s.seen = w.x, w.y, w.w, w.h, w.light, t
    def near(s, w): return abs(s.y - w.y) < .35 * max(s.h, w.h) and .6 < s.h / w.h < 1.6 and abs(s.x - w.x) < .5 * (s.w + w.w) + .5 * s.h or w.number == s.v and w.number and abs(s.y - w.y) < 1.8 * s.h and abs(s.x - w.x) < 1.8 * s.h and .8 < s.h / w.h < 1.25      # the picture may shake
    def tell(s, v, t, calm):
        """A new reading. It counts once it is seen twice, or when a number that never rests goes on rising. Returns how much it rose."""
        rising = s.new is not None and s.new < v <= s.new + max(20, .1 * s.new); sure = v if v == s.new else s.new if rising else None; s.new = v; got = 0
        if sure is None: return 0
        old, now = str(s.v), str(sure)
        if s.v and len(old) >= len(now) + 3 and old.startswith(now) and t - s.wrote < 60: s.flips = [q for q in s.flips if q > t - 60] + [t]; return 0      # "4" where "4 330" stood: only half of it was read
        if s.v and len(now) >= len(old) + 3 and now.startswith(old): s.flips = [q for q in s.flips if q > t - 60] + [t]; s.v = sure; s.wrote = t; return 0
        if s.v is None: s.low = sure
        elif s.dip and sure >= s.dip[1] and sure != s.v and t - s.dip[0] < 5:                    # it was misread for a moment: only what is new counts
            got = sure - s.dip[1] if calm else 0; s.starts -= s.dip[2]; s.downs -= not s.dip[2]; s.dip = None
        elif sure <= s.low < s.v: s.dip = (t, s.v, 1); s.starts += 1                                         # back at the beginning: a new game
        elif sure != s.v and calm:
            if sure > s.v:
                got = sure - s.v; s.ups += 1; s.steps = s.steps[-11:] + [(t - s.wrote, got)]; s.wrote = t
            else: s.dip = (t, s.v, 0); s.downs += 1; s.wrote = t
        s.v = sure; s.total += got; return got

class Watcher:
    def __init__(s, brief, eye):
        s.b, s.e, s.slots, s.page, s.mine, s.points, s.got, s.n, s.changed = brief, eye, [], None, None, 0, 0, 0, -9.0; s.half, s.first, s.next, s.pressed = None, {}, None, {}; s.half, s.hurry, s.seen, s.strips, s.last = [], 0, {}, {}, None
        low = brief.text.lower(); m = re.search(r"\bscore is (?:the )?([^.]*)", low); goal = m[1] if m else ""; s.timed = bool(re.search(r"\bsecond|\btime\b|\bsurviv|\blong\b|\bdistance", goal))
        s.names = {**BAD, **GOOD}
        for w in re.findall(r"[a-z]{4,}", goal):
            if w not in ("from", "with", "each", "most", "number", "different", "highest", "before", "game", "finished", "solved", "during", "earned"): s.names[w.upper()] = 3; s.names[w.upper().removesuffix("S")] = 2.5
        if re.search(r"\blevels?\b|\brooms?\b|\bpuzzles?\b|\bstages?\b|\bfloors?\b|\bwaves?\b|\brounds?\b", goal): s.names |= {w: 2.5 for w in ("LEVEL", "STAGE", "ROOM", "PUZZLE", "FLOOR", "WAVE", "ROUND")}

    def scan(s, box=None, most=350):
        """Read the whole screen, or one part of it."""
        W, H = s.e.W, s.e.H; k = s.k = max(1.0, W / 960); x0, y0, x1, y1 = (0, 0, W, H) if box is None else (max(0, int(v)) for v in box)
        g = cv2.cvtColor(s.e.full[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if g.size == 0: return []
        if k > 1: g = cv2.resize(g, (max(1, round(g.shape[1] / k)), max(1, round(g.shape[0] / k))), interpolation=cv2.INTER_AREA)
        words = reader.read(g, k, most)
        for w in words: w.x += x0; w.y += y0
        return words
    def same(s, name, box):
        """Has this part of the screen not changed since we last read it?"""
        k = s.e.k; x0, y0, x1, y1 = (max(0, int(v / k)) for v in box); g = s.e.gray[y0:y1 + 1, x0:x1 + 1]; old = s.seen.get(name); s.seen[name] = g.copy()
        return old is not None and old.shape == g.shape and g.size > 0 and int((cv2.absdiff(old, g) > 16).sum()) == 0
    def look(s, t, playing, calm):
        """Once for every picture. playing: a game is on. calm: no menu or restart lately, so a change of a number means something.
        Reading costs time, so it is rationed, by counting pictures: the score on every other one, and in between a strip of the screen.
        After a big change strips follow each other without a pause. What has not changed is not read again."""
        s.n += 1; s.got = 0
        if s.e.change > .12: s.hurry = s.STRIPS + 1
        if s.page is None or not playing: s.half = []; s.whole(s.scan(), t, calm); return
        q = s.mine or s.next
        if s.hurry > 0 or s.n % 2 or q is None:
            s.hurry -= 1; s.half.append(s.part(len(s.half)))
            if len(s.half) == s.STRIPS: words, s.half = sum(s.half, []), []; s.whole(words, t, calm)
        else:
            box = (q.x - q.w / 2 - 3 * q.h, q.y - 1.2 * q.h, q.x + q.w / 2 + 3.5 * q.h, q.y + 1.2 * q.h)
            if s.same("score", box) and s.last is q and q.new is not None: q.seen = t; s.count(q, q.tell(q.new, t, calm)); return
            s.last = q; words = [w for w in reader.numbers(s.scan(box, 60), True) if q.near(w)]
            if words: w = min(words, key=lambda w: abs(w.x - q.x)); q.move(w, t); s.count(q, q.tell(w.number, t, calm))
    def count(s, q, got):
        if q is s.mine and got: s.got += got; s.points += got; q.paid += got; s.changed = s.e.t

    STRIPS = 4
    def part(s, i):
        """The words of one strip of the screen, the first at the top."""
        W, H = s.e.W, s.e.H; a, b = i * H / s.STRIPS, (i + 1) * H / s.STRIPS; box = (0, a - 30, W, b + 30)
        if s.same(i, box) and i in s.strips: return s.strips[i]
        words = s.strips[i] = [w for w in s.scan(box, 90) if a <= w.y < b]
        for w in words: w.row += 10000 * i
        return words
    def whole(s, words, t, calm):
        s.page = p = Page(words, t); used = set(); names = [(w, v, i) for w, v in s.names.items() for hit, _ in p.find(w) for i in [hit[0]]]
        nums = reader.numbers(p.words)
        for w in nums:
            v = w.number
            if w.h < 8: continue
            q = min((q for q in s.slots if id(q) not in used and q.near(w)), key=lambda q: abs(q.x - w.x), default=None)
            if q is None:
                if len(s.slots) > 40: continue
                q = Slot(w, t); s.slots.append(q)
            used.add(id(q)); q.move(w, t); s.count(q, q.tell(v, t, calm)); label = 0.0
            side = [0.0, 0.0, 0.0]                                                         # what the words to its left say, those just above it, those to its right
            for name, worth, a in names:
                gap = w.x - w.w / 2 - a.x - a.w / 2; right = a.x - a.w / 2 - w.x - w.w / 2; level = abs(a.y - w.y) < .7 * max(a.h, w.h)
                if level and gap > -.3 * w.h: i, far = 0, gap / w.h
                elif level and right > -.3 * w.h: i, far = 2, 1 + right / w.h
                elif 0 < w.y - a.y < 2.8 * max(a.h, w.h) and abs(a.x - w.x) < .6 * (a.w + w.w): i, far = 1, 1 + abs(a.x - w.x) / (a.w + w.w)
                else: continue
                if far > 6 or i != 1 and any(o is not w and abs(o.y - w.y) < .5 * w.h and min(a.x, w.x) < o.x < max(a.x, w.x) for o in nums): continue          # another number between them: the word belongs to that one
                g = worth * (1 - far / 12); side[i] = g if abs(g) > abs(side[i]) and not side[i] < -2 or g < -2 else side[i]
            label = next((g for g in side if g), 0.0)
            q.label += (label - q.label) * (1 if q.v is None else .3)
        s.slots = [q for q in s.slots if t - q.seen < 40 or q is s.mine]
        ranked = sorted(((s.worth(q), i) for i, q in enumerate(s.slots)), reverse=True)
        s.next = s.slots[ranked[0][1]] if ranked and ranked[0][0] > -1.5 else None; old = s.mine
        if ranked and ranked[0][0] > 1.2: q = s.slots[ranked[0][1]]; s.mine = q if s.mine is None or s.mine not in s.slots or ranked[0][0] > s.worth(s.mine) + .5 else s.mine
        elif s.mine and s.worth(s.mine) < .5: s.mine = None
        if s.mine is not old and s.mine: s.points += (s.mine.total - s.mine.paid) * (old is None and not s.points); s.mine.paid = s.mine.total                     # what it won before we knew it was the score
    def clock(s, q): return q.ups > 4 and sum(.65 < v / d < 1.5 and v < 4 for d, v in q.steps) > .55 * len(q.steps)      # one a second, as a rule
    def worth(s, q):
        n = q.ups + q.downs; clock = s.clock(q)
        return q.label + 1.6 * min(1, q.ups / 2) - 4 * q.downs / (n + 1) - 2.5 * (clock and not s.timed) - (1.0 if not n else 0) - (q.h > .09 * s.e.H) * 1.0
    @property
    def doubtful(s):
        """Another number that is no clock, best score or the like is winning far more than the one we follow: we may be following the wrong one."""
        m = s.mine; return m is None or m.downs > m.ups or len(m.flips) > 2 and m.flips[-1] > s.e.t - 30 or any(q is not m and q.label > -1 and q.ups >= 3 and q.ups > 2 * q.downs and q.total > 5 * max(4, m.total) and not s.clock(q) and s.e.t - q.seen < 30 for q in s.slots)
    @property
    def sure(s): return s.mine is not None and (s.mine.ups >= 1 and s.mine.label >= 1 or s.mine.ups >= 3)

    def boxes(s):
        """Where words and numbers stand: (x, y, half the width, half the height)."""
        if s.page is None: return []
        if getattr(s, "boxed", None) is not s.page: s.boxed = s.page; rows = {}; [rows.setdefault(w.row, []).append(w) for w in s.page.words]; s.places = [(w.x, w.y, .5 * w.w + .3 * w.h, .8 * w.h) for r in rows.values() if sum(len(w.p) for w in r) >= 4 for w in r][:60]
        return s.places

    # -- pages that are not the game
    def menu(s, t0):
        """A button with a word such as PLAY on it, while no points have come since t0, the time play began: we are still in a menu, or in a page beside it.
        Returns where to click, or None. The same place is pressed again only after a while."""
        p = s.page; t = s.e.t
        if p is None or p.t != t or t - t0 < 1.5 or s.changed > t0 or t - s.changed < 4: return None
        for words, wait in ((("CONTINUE", "RESUME", "STARTGAME", "START", "PLAY", "BEGIN"), 0), (("MENU", "BACK", "CLOSE", "MAINMENU", "RETURN"), 5)):
            if t - t0 < wait: continue
            for w in words:
                for hit, sure in p.find(w):
                    line = p.line(hit[0]); x = (hit[0].x - hit[0].w / 2 + hit[-1].x + hit[-1].w / 2) / 2; k = (w, round(x / 40), round(hit[0].y / 40)); n, last = s.pressed.get(k, (0, -99.0))
                    if len(line) > len(hit) + 1 or sure < .75 or t - last < 3 * 2 ** n: continue
                    s.pressed[k] = (n + 1, t); return w, (x, hit[0].y)
        return None
    def message(s, old=0.0):
        """Something on the screen says that play has stopped. Returns a name for what we read, or None. Words that stay whatever we do
        belong to the furniture, so each is acted on only twice until it has been away for a while. old: how many seconds ago it may have been read."""
        p = s.page
        if p is None or s.e.t - p.t > old: return None
        said = {(w, round(hit[0].y / 40)) for w in OVER + HALT * (s.e.news < .0003) for hit, _ in p.find(w) if (w not in HALT or len(hit) == 1) and sum(len(q.p) for q in p.line(hit[0])) < 32}      # a long line is an explanation, not an announcement
        for w in ASK:
            for hit, _ in p.find(w):
                if len(p.line(hit[0])) < 9 and (s.keys(p.line(hit[0])) or w != "HIT" and hit[0] is p.line(hit[0])[0] and (any(q for v in GO for q in p.find(v)) or len(p.line(hit[0])) > 1 and p.line(hit[0])[1].text in ("T0", "ANYWHERE", "ANYWHER", "HERE", "ANY"))): said.add((w, round(hit[0].y / 40)))
        for w in KEYS:
            for hit, _ in p.find(w):
                if hit[0] is p.line(hit[0])[0] and len(p.line(hit[0])) < 9: said.add((w, round(hit[0].y / 40)))
        new = None
        for k in said:
            a = s.first.get(k)
            if a is None or p.t - a[1] > 3.5: s.first[k] = a = [p.t, p.t, 0 if a is None or a[2] < 6 else a[2] - 3]      # it has just appeared
            a[1] = p.t
            if a[2] < 2: new = k if new is None else new
        s.said = said; return new
    said = frozenset()
    def acted(s):
        for k in s.said: s.first[k][2] += 1
    def helped(s):
        """The words went away after what we did."""
        for k in s.said: s.first[k][2] = 0
    def gone(s): return bool(s.said) and s.page.t == s.e.t and not any(s.page.find(k[0]) for k in s.said)
    def keys(s, line):
        """The key a line of text asks for."""
        low = "".join(w.text for w in line); out = [v for k, v in KEYS.items() if k.replace("O", "0").replace("I", "1") in low]
        for a, b in zip(line, line[1:]):
            if any(a.like(q) > .6 for q in ("PRESS", "HIT", "KEY")) and len(b.p) == 1: c = b.text.lower(); out += [c] if c.isalpha() else ["o"] if c == "0" else ["1"] if c == "1" else [c] if c.isdigit() else []
        return list(dict.fromkeys(out))
    def ways(s, words=GO):
        """What the page itself says we should do now, best first: ("key", name) or ("click", place)."""
        p = s.page; out = []
        if p is None: return out
        for i, w in enumerate(words):
            for hit, sure in p.find(w):
                line = p.line(hit[0]); ks = s.keys(line); x = (hit[0].x - hit[0].w / 2 + hit[-1].x + hit[-1].w / 2) / 2
                if ks: out += [(-2 + i * .01, ("key", k)) for k in ks]
                elif len(line) <= len(hit) + 2: out.append((i * .1 - (hit[0].h / s.e.H) * 5, ("click", (x, hit[0].y))))
        for w in (*ASK, *KEYS) if words is GO else ():
            for hit, _ in p.find(w):
                line = p.line(hit[0]); ks = s.keys(line)
                if ks and len(line) < 12: out += [(-1, ("key", k)) for k in ks]
                elif w in ("CLICK", "TAP") and len(line) < 9: out.append((1, ("click", (hit[0].x, hit[0].y))))
        out.sort(key=lambda q: q[0]); done = []
        for _, q in out:
            if not any(q == o or q[0] == o[0] == "click" and abs(q[1][0] - o[1][0]) + abs(q[1][1] - o[1][1]) < 20 for o in done): done.append(q)
        return done[:4]
