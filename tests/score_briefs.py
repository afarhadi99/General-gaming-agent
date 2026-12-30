"""How well does harness/brief.py understand briefs? Scores it on the hand-labelled ones in tests/briefs (see the README there).

    python tests/score_briefs.py            # both parts
    python tests/score_briefs.py work -v    # and every mistake in one part. Don't do this with the exam
    python tests/score_briefs.py --code DIR # an older harness, to compare
"""
import argparse, collections, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ARROWS = dict(left="ArrowLeft", right="ArrowRight", up="ArrowUp", down="ArrowDown"); WASD = dict(left="a", right="d", up="w", down="s")
part = lambda d, *ways: {w: d[w] for w in ways}
SETS = {"arrows": ARROWS, "wasd": WASD, "lr": part(ARROWS, "left", "right"), "ud": part(ARROWS, "up", "down"), "ad": part(WASD, "left", "right"), "ws": part(WASD, "up", "down"),
        "mouse": {w: "@" + w for w in ARROWS}, "mouse-lr": dict(left="@left", right="@right"), "mouse-ud": dict(up="@up", down="@down"),
        "swipe": {w: "@swipe-" + w for w in ARROWS}, "swipe-lr": {w: "@swipe-" + w for w in ("left", "right")}, "swipe-ud": {w: "@swipe-" + w for w in ("up", "down")}}
KEYS = {"Left": "ArrowLeft", "Right": "ArrowRight", "Up": "ArrowUp", "Down": "ArrowDown"}
WORDS = ("move", "aim", "fire", "jump", "gas", "use", "start", "again", "avoid", "point", "maybe")
POINT = ("click", "hold", "drag", "swipe", "draw", "move", "right-click", "scroll")

def key(k): return KEYS.get(k, k)
def ways(v):
    """'arrows|left=a,right=d' -> the sets of directions that would be right."""
    if "=" not in v: v = v.replace(",", "|")
    return [SETS[o] if o in SETS else {q.split("=")[0]: key(q.split("=")[1]) for q in o.split(",")} for o in v.split("|")]
def move(k):
    """One way past a menu: ('key', 'Enter'), ('click', None), ('drag', 'left')."""
    g, _, w = k.partition("-"); return ("right-click", None) if k == "right-click" else (g, w or None) if g in POINT else ("key", key(k))
def load(name):
    out = []
    for block in re.split(r"\n\s*\n", (HERE / "briefs" / f"{name}.txt").read_text().strip()):
        at, kinds, text, controls, gold = (s.strip() for s in block.split("\n"))
        assert at[0] == "@" and kinds[0] == "?" and controls[0] == ">" and gold[0] == "=", block
        want = dict(w.split(":", 1) for w in gold[1:].split()); assert set(want) <= set(WORDS), block
        out.append((at[2:], re.split(r"[ /]+", kinds[2:].strip()), text, controls[2:], want))
    return out

def controls_wrong(b, want):
    """The controls that were misunderstood, as short words. Empty when all is well."""
    bad = []; maybe = set(want.get("maybe", "").split(",")) - {""}; loose = {key(k) for k in maybe}; lst = lambda w: [k for k in want.get(w, "").split(",") if k]
    lent = {key(k) for w in ("jump", "gas", "use", "maybe", "fire") for k in re.split(r"[|,]", want.get(w, ""))} | (set(ARROWS.values()) if "arrows" in maybe else set()); plain = lambda d: {w: k for w, k in d.items() if k not in lent}      # "up jumps" may be a direction or a jump key: skills look at both
    if "move" not in maybe or "move" in want and not b.dirs:
        if not any(plain(b.dirs) == plain(d) for d in (ways(want["move"]) if "move" in want else [{}])): bad.append(f"move {b.dirs}")
    if "aim" not in maybe and not any(b.fire_dirs == d for d in (ways(want["aim"]) if "aim" in want else [{}])): bad.append(f"aim {b.fire_dirs}")
    for w in ("fire", "jump", "gas"):
        got = getattr(b, w); ok = [("@click" if k == "click" else key(k)) for k in re.split(r"[|,]", want[w])] if w in want else [None]
        if w not in maybe and (w in want or w != "gas") and got not in ok and not (got is None and ("@click" in ok and set(b.point) & {"click", "hold"} or w == "jump" and b.dirs.get("up") in ok)): bad.append(f"{w} {got}")
    skip = {move(k) for k in maybe}; first, again = {move(k) for k in lst("start")}, {move(k) for k in lst("again")}
    if not {"start", "again"} & maybe and ({*b.first, *b.again} ^ (first | again)) - skip: bad.append(f"start {b.first} again {b.again}")      # taken together: which of the two it is makes little difference to the agent
    avoid = {key(k) for k in lst("avoid")}
    if (set(b.avoid) ^ avoid) - loose - {"Control", "?"}: bad.append(f"avoid {b.avoid}")
    if set(lst("point")) & {"drag", "swipe", "draw"}: loose |= {"hold"}                       # holding the button is part of a drag
    if (set(b.point) ^ set(lst("point"))) - loose: bad.append(f"point {sorted(b.point)}")
    can = {*(["click"] if "click" in b.point else []), *b.other, b.act, b.fire, b.jump, b.gas, *b.dirs.values(), *b.fire_dirs.values()} - set(b.avoid); lost = [k for k in map(key, lst("use")) if k not in can and k not in loose]
    if lost: bad.append(f"use {lost}")
    return bad

PRICE = dict(start=1, move=1, aim=.8, fire=.8, jump=.8, point=.5, again=.5, gas=.3, use=.2, avoid=.2)      # the share of a game that is lost, about, when we are wrong about this
def price(b, want):
    """What the misread controls would cost in play, from 0 to 1 (about: the share of the game that is lost). No way to start costs everything unless the agent's
    own tries (Space, Enter, a click) find it; a second candidate that is right costs a few seconds; a wrong key costs more than a missing one."""
    cost = 0; wrong = {q.split()[0] for q in controls_wrong(b, want)}; maybe = set(want.get("maybe", "").split(",")); lst = lambda w: [move(k) for k in want.get(w, "").split(",") if k]
    tried = [m for m in b.first + b.again] + [("key", k) for k in b.start]; guess = list(getattr(b, "guesses", []))
    for w in ("start", "again"):
        gold = lst(w)
        if not gold or w in maybe: continue
        if any(m in tried for m in gold) or w == "again" and any(m in tried for m in lst("start")) and "start" not in wrong: at = 0
        elif any(m in guess for m in gold): at = .1 if next(i for i, m in enumerate(guess) if m in gold) < 3 else .25
        elif any(m[0] in ("click", "swipe", "drag") or m[1] in ("Space", "Enter") for m in gold): at = .25      # found by the agent's own tries, after a while
        else: at = 1
        cost += at * PRICE[w]
    extra = {m for m in tried if m[0] == "key"} - set(lst("start") + lst("again")) - {move(k) for k in maybe if k}; cost += .05 * len(extra)
    if "move" in wrong:
        golds = ways(want["move"]) if "move" in want else [{}]; have = b.dirs
        if not golds[0]: cost += .3                                                         # directions where there are none
        elif not have: cost += .8 * PRICE["move"]
        else: cost += min(min(1, sum(1 if w in ("left", "right") or len(g) == 4 else .3 for w in g if have.get(w) != g[w]) / len(g) + .1 * len(set(have) - set(g))) for g in golds) * PRICE["move"]
    for w in ("aim", "fire", "jump", "gas"):
        if w == "fire" and w in wrong and b.fire is None and b.act in [key(k) for k in re.split(r"[|,]", want.get(w, ""))]: cost += .1; continue      # skills then use the key that nobody explained
        if w in wrong: cost += PRICE[w] * (.7 if not getattr(b, {"aim": "fire_dirs"}.get(w, w)) else 1 if w in want else .4)
    if "point" in wrong:
        gold, have = set(want.get("point", "").split(",")) - {""}, set(b.point); cost += PRICE["point"] * (1 if any(gold & g and not have & g for g in ({"click", "hold"}, {"drag", "swipe", "draw"}, {"move"})) else .3)
    if "use" in wrong: cost += PRICE["use"]
    if "avoid" in wrong:
        gold = {key(k) for k in want.get("avoid", "").split(",") if k}; pressed = {b.act, b.fire, b.jump, *b.dirs.values(), *b.other}
        cost += PRICE["avoid"] * (2 if (gold - set(b.avoid)) & pressed else 1)
    return min(1, cost)

def worth(kind, kinds):
    """1 for the best kind, .7 for a second choice, .3 for 'unknown' where a skill would fit, 0 for a wrong skill."""
    return 1 if kind == kinds[0] else .7 if kind in kinds else .3 if kind == "unknown" else 0
def score(Brief, briefs, show=False):
    n = collections.Counter(); mixed = collections.Counter(); value = 0
    for name, kinds, text, controls, want in briefs:
        b = Brief(text, controls); bad = controls_wrong(b, want); v = worth(b.kind, kinds); value += v; n["all"] += 1; n["best"] += v == 1; n["fits"] += v >= .7; n["silent"] += v == .3; n["wrong"] += v == 0; n["controls"] += not bad; n["price"] += price(b, want); n["backed"] += v == .3 and (getattr(b, "others", None) or [""])[0] in kinds; n["backed2"] += v == .3 and any(k in kinds for k in (getattr(b, "others", None) or [])[:2])
        n["next"] += v >= .7 or any(k in kinds[:1] for k in getattr(b, "others", [])[:2])
        for q in bad: n["bad " + q.split()[0]] += 1
        if v < .7: mixed[f"{kinds[0]} -> {b.kind}"] += 1
        if show and (v < .7 or bad): print(f"{name}: " + (f"{b.kind} instead of {'/'.join(kinds)}; others {getattr(b, 'others', None)} " if v < .7 else "") + ("; ".join(bad)))
    return n, mixed, value / max(1, n["all"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part", nargs="*", default=["work", "exam"]); ap.add_argument("-v", action="store_true"); ap.add_argument("--code", default=str(HERE.parent / "harness")); a = ap.parse_args()
    sys.path[:0] = [a.code, str(HERE.parent / "harness")]
    from brief import Brief
    for p in a.part or ["work", "exam"]:
        n, mixed, v = score(Brief, load(p), a.v and p != "exam"); pc = lambda k: f"{n[k]} ({n[k] / n['all']:.0%})"
        print(f"{p}: {n['all']} briefs | best skill {pc('best')}, best or second choice {pc('fits')}, 'unknown' although a skill fits {pc('silent')}, wrong skill {pc('wrong')} | value {v:.3f} | right skill within three tries {pc('next')}")
        print(f"   every control right {pc('controls')}; misread: " + ", ".join(f"{k[4:]} {c}" for k, c in n.most_common() if k.startswith("bad ")))
        print(f"   lost to misread controls, about: {n['price'] / n['all']:.1%} of play | when 'unknown' although a skill fits, `others` begins with one that fits: {n['backed']} of {n['silent']}, has one among its first two: {n['backed2']}")
        if p != "exam" and mixed: print("   confused: " + ", ".join(f"{k} x{c}" for k, c in mixed.most_common(12)))
