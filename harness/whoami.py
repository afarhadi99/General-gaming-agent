"""Which of the things on the screen are we? Each thing keeps a tally of how often it moved, turned or sped up the way we had just
pushed, and of how often it did something else. Works on separate objects, so it needs a picture where they can be told apart."""

class Avatar:
    def __init__(s, eye): s.e, s.tally, s.was, s.id, s.look, s.pos, s.seen, s.before = eye, {}, {}, None, None, None, -9.0, (0, 0); s.proof, s.ever, s.sorts, s.faith, s.sort = {}, False, [], [], {}
    def alike(s, b): w, h, c = s.look; return abs(b.w - w) < .3 * w + 3 and abs(b.h - h) < .3 * h + 3 and sum(abs(int(p) - int(q)) for p, q in zip(b.color, c)) < 110
    def sort_of(s, b):
        """Things that look the same share their record, for the whole ten minutes: another of them may be us in the next game."""
        for i, (w, h, c) in enumerate(s.sorts):
            if abs(b.w - w) < .3 * w + 3 and abs(b.h - h) < .3 * h + 3 and sum(abs(int(p) - int(q)) for p, q in zip(b.color, c)) < 110: return i
        if len(s.sorts) < 40: s.sorts.append((b.w, b.h, b.color)); s.faith.append(0.0)
        return len(s.sorts) - 1
    def forget(s): s.tally, s.was, s.id, s.pos, s.proof = {}, {}, None, None, {}              # a new game; we probably still look the same
    def update(s, push):
        """push: the direction just chosen. What can be seen now came from the choice before that one. Returns our blob, or None."""
        push, s.before = s.before, push; e = s.e; W = e.W; tally, was, proof, kinds = {}, {}, {}, {}; obeyed = set(); n = sum(v * v for v in push) ** .5 or 1
        for b in e.tracks:
            if b.w > .25 * W or b.h > .3 * e.H or b.area < 12: continue
            t = s.tally.get(b.id)
            if t is None: t = (1.2 if s.id is None else .8 * max(0, s.tally.get(s.id, 0)) if abs(b.x - s.pos[0]) + abs(b.y - s.pos[1]) < .15 * W and s.id not in {o.id for o in e.tracks} else 0) if s.look and s.alike(b) else 0.0
            sure = proof[b.id] = s.proof[b.id] if b.id in s.proof else {"look"} if t > 0 else set()           # different kinds of evidence: something that goes one way all the time may only happen to go ours
            k = s.sort.get(b.id); k = s.sort_of(b) if k is None else k; kinds[b.id] = k; old = t
            v = (b.vx ** 2 + b.vy ** 2) ** .5
            if b.age and any(push):
                along = (b.vx * push[0] + b.vy * push[1]) / n; o = s.was.get(b.id); more = along - (o[0] * push[0] + o[1] * push[1]) / n if o else 0
                t = .95 * t + (1.5 if o and more > .1 * W and along > .03 * W else 1.0 if v > .03 * W and along > .75 * v else .5 if more > .03 * W else -.8 if v > .03 * W else -.06)
                if v > .03 * W and along > .75 * v: obeyed.add(b.id); sure.add(push); o and more > .1 * W and sure.add("go")
                elif v > .03 * W and more < .03 * W: sure.clear()                                          # it goes its own way
            elif b.age and v > .05 * W: t -= .3
            s.faith[k] = max(-5, min(30, s.faith[k] + .2 * (t - old))) if any(push) and b.age else s.faith[k]; tally[b.id] = min(t, 12.0); 
            if b.age: was[b.id] = (b.vx, b.vy)
        if any(push) and s.id in tally and s.id not in obeyed and obeyed: tally[s.id] -= 1.0      # we stood still while something else went our way: then that is us
        s.tally, s.was, s.proof, s.sort = tally, was, proof, kinds; top = max([1.0] + s.faith); trust = {i: v + 5 * s.faith[kinds[i]] / top for i, v in tally.items()}; sound = {i: trust[i] for i, v in tally.items() if len(proof[i]) > 1 and v >= 1.5}; best = max(sound, key=sound.get, default=None)
        if best is not None and (s.id not in tally or tally[s.id] < 1 or trust[best] > trust[s.id] + 2): s.id = best
        b = next((b for b in e.tracks if b.id == s.id), None) if s.id in tally and tally[s.id] >= 1 else None
        if b: s.pos = (b.x, b.y); s.look = (b.w, b.h, b.color) if tally[b.id] > 4 else s.look; s.seen = e.t; s.ever = True
        elif e.t - s.seen > 1.5: s.id = None
        return b
