"""Reads numbers written on the screen in a font we have never seen. A number that ticks by one each turn shows us its ten digits
in order; after that every number in the same font can be read."""
import cv2, numpy as np

class Counter:
    def __init__(s): s.looks, s.next, s.digit, s.slots, s.old, s.votes, s.now, s.fuel, s.size = [], {}, {}, {}, None, {}, {}, None, 0
    def glyphs(s, gray, boxes):
        """Every letter-sized mark in the given parts of the picture: (row, x, y, w, h, look)."""
        out = []
        for x0, y0, x1, y1 in boxes:
            a = gray[y0:y1, x0:x1]
            if a.size == 0 or min(a.shape) < 8: continue
            d = cv2.absdiff(a, int(np.median(a))); m = (d > 70).astype(np.uint8); n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for x, y, w, h, area in st[1:min(n, 400)]:
                if 7 <= h <= 70 and 2 <= w <= 1.3 * h and area > 8: out.append((x + x0, y + y0, w, h, d[y:y + h, x:x + w]))
        out.sort(key=lambda g: (g[1] + g[3], g[0])); rows = []
        for g in out:                                                                  # letters that stand on one line
            for r in rows[-4:]:
                if abs(r[0][1] + r[0][3] - g[1] - g[3]) <= .3 * g[3]: r.append(g); break
            else: rows.append([g])
        return [sorted(r, key=lambda g: g[0]) for r in rows]
    def look(s, g):
        """Which of the shapes seen so far is this? A new shape gets a new number."""
        x, y, w, h, d = g; v = np.zeros((14, 10), np.float32); k = 14 / h; t = max(1, min(10, round(w * k))); r = cv2.resize(d, (t, 14), interpolation=cv2.INTER_AREA).astype(np.float32); v[:, (10 - t) // 2:(10 - t) // 2 + t] = r; v = v / (v.max() + 1)
        best = min(((float(np.abs(v - q).mean()), i) for i, q in enumerate(s.looks)), default=(9, -1))
        if best[0] < .085: return best[1]
        if len(s.looks) > 60: return -1
        s.looks.append(v); return len(s.looks) - 1
    def see(s, gray, boxes, plain):
        """plain: exactly one ordinary turn has passed since the last call. Returns the numbers now on screen, once we can read."""
        rows = s.glyphs(gray, boxes)
        if len(s.digit) < 10:
            now = {}
            for r in rows:
                for g in r:
                    if .3 * g[3] < g[2] + 4: q = g[0] + g[2] / 2, g[1] + g[3]; now[next((o for o in s.slots if abs(o[0] - q[0]) + abs(o[1] - q[1]) < 4), q)] = g
            if plain and s.old is not None:
                for q, g in now.items():
                    o = s.old.get(q)
                    if o is None: continue
                    if o[4].shape == g[4].shape and float(cv2.absdiff(o[4], g[4]).mean()) < 16: s.slots[q] = .8 * s.slots.get(q, 0); continue
                    s.slots[q] = .8 * s.slots.get(q, 0) + .2
                    if s.slots[q] > .55:                                                # this place changes every turn: the last digit of a counter
                        a, b = s.look(o), s.look(g); s.size = int(g[3])
                        if a != b and a >= 0 and b >= 0: d = s.next.setdefault(a, {}); d[b] = d.get(b, 0) + 1
                s.learn()
            s.old = now; s.slots = {q: s.slots.get(q, 0) for q in now}
        if len(s.digit) < 10: return {}
        out = {}
        for i, r in enumerate(rows):
            nums = []; end = None
            for g in r:
                d = s.digit.get(s.look(g)) if abs(g[3] - s.size) <= .2 * s.size + 1 else None
                if d is None: end = None; continue
                if end is not None and g[0] - end < .75 * s.size: nums[-1] = nums[-1] * 10 + d
                else: nums.append(d)
                end = g[0] + g[2]
            for j, v in enumerate(nums): out[(round((r[0][1] + r[0][3]) / 12), j, len(nums))] = v
        if plain and s.now:
            for k, v in out.items():
                if k in s.now: s.votes[k] = .9 * s.votes.get(k, 0) + (1 if v == s.now[k] - 1 else -.3)
            best = max(s.votes, key=s.votes.get, default=None)
            if best is not None and s.votes[best] > 2: s.fuel = best
        s.now = out; return out
    def learn(s):
        """Ten shapes that follow each other in a ring are the digits. An 8 holds more ink than a 1, which tells up from down."""
        go = {a: max(d, key=d.get) for a, d in s.next.items()}
        for a in go:
            ring = [a]
            while len(ring) < 11 and go.get(ring[-1]) is not None and go[ring[-1]] not in ring: ring.append(go[ring[-1]])
            if len(ring) != 10: continue
            ink = [float(s.looks[i].sum()) for i in ring]; best = None
            for k in range(10):
                for up in (1, -1):
                    v = {ring[(k + up * d) % 10]: d for d in range(10)}; e = ink[(k + up * 8) % 10] - ink[(k + up) % 10] + .5 * (ink[(k + up * 0) % 10] - ink[(k + up * 7) % 10])
                    holes = sum((s.holes(s.looks[i]) == {8: 2, 0: 1, 6: 1, 9: 1, 4: 1}.get(d, 0)) for i, d in v.items())
                    if best is None or (holes, e) > best[0]: best = ((holes, e), v)
            s.digit = best[1]; return
    @staticmethod
    def holes(v):
        m = (cv2.resize(v, (40, 56), interpolation=cv2.INTER_LINEAR) < .38).astype(np.uint8); m = cv2.copyMakeBorder(m, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=1); n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        return int((st[1:, 4] > 12).sum()) - 1
