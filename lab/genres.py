"""What games have in common, whatever they are called: how they are controlled, what the goal is, and what is dangerous.

    python lab/genres.py            tables over the real games and over our test briefs
    python lab/genres.py games      one line for every real game

It reads only briefs (description and controls), the same words the agent gets."""
import collections, glob, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "tests"), str(ROOT / "lab")]
from brief import Brief

def controls(b, text):
    """The control family: what the hands do."""
    D = set(b.dirs); starts = {k for g, k in [*b.first, *b.again] if g == "key"} | set(b.start); four = {"left", "right", "up", "down"} <= D; side = {"left", "right"} <= D; act = [k for k in dict.fromkeys((b.act, b.fire, b.jump, *b.other)) if k and not str(k).startswith("@") and (k not in starts or k in b.both)]; point = set(b.point)
    if (D or act) and not b.mouse and not b.clicks_act and point <= {"click"}: point = set()                     # a click that only starts the game is no control
    if b.types: return "typing"
    if not D and not act and (point or b.mouse): return "pointer: drag, aim or draw" if point & {"drag", "draw", "swipe"} else "pointer: follow the mouse" if not point & {"click", "hold"} else "pointer: click things"
    if not D: return "one button" if len(act) <= 1 and not point else "a few buttons" if not point else "buttons and pointer"
    if b.has(r"\b(?:accelerat|brake|gas\b|throttle|steer(?:s|ing)? (?:the )?(?:car|truck|bike|wheel))"): return "driving: gas, brake, steer"
    if four and (b.mouse or point) and not b.jump: return "four directions and a mouse to aim or click"
    if b.has(r"one (?:square|step|cell|tile|move)|square at a time|turn-based|each (?:key ?)?press moves|per press"): return "four directions, one step at a time"
    if b.jump: return "sideways and jump"
    if four: return "four directions and a button" if act else "four directions only"
    if side: return "sideways and a button" if act else "sideways only"
    return "other directions"
GOALS = (("solve or match", r"\bmatch|\bpuzzle|\bsolve|\bpairs?\b|\bsort|\bmerge|\bclear (?:the |every |all |full )?(?:board|rows?|lines?|tiles?)|\bconnect|in a row|\bflip"), ("shoot or fight", r"\bshoot|\bfire|\bkill|\bdestroy|\bdefeat|\bfight|\bslay|\bblast|\bhit (?:the )?enem"),
         ("build or grow", r"\bbuild|\bbuy|\bupgrade|\btower|\bplant|\bearn|\bfarm"), ("collect or catch", r"\bcollect|\bcatch|\bgather|\bpick up|\beat\b|\bgrab|\bcoins?\b|\bgems?\b"), ("reach or go far", r"\breach|\bexit|\bfinish|\bdistance|\bfurther|\bfar\b|\blevels?\b|\blaps?\b|\bescape|\bclimb"),
         ("survive or avoid", r"\bsurviv|\bavoid|\bdodge|\bas long as|\bstay"), ("right moment or aim", r"\brhythm|\btiming|\bin time|\bnotes?\b|\bhole|\btarget|\bpop|\bwhack|\bthrow|\blaunch"))
def goal(t):
    m = re.search(r"\bscore is\b[^.]*", t); hits = [(3 * bool(m and re.search(p, m[0])) + len(re.findall(p, t)), -i, n) for i, (n, p) in enumerate(GOALS)]; best = max(hits); return best[2] if best[0] else "other"
DANGER = (("things that touch us", r"enem|monster|ghost|obstacle|spike|\bcars?\b|traffic|rock|bomb|zombie|asteroid|hazard|crash|\bhit by|caught|bullet"), ("falling", r"\bfall(?:s|ing)? (?:off|into|down)|\bpits?\b|\bgaps?\b|\bholes?\b"), ("time", r"\btime(?:r)?\b|second|clock|minute"), ("running out", r"\blives?\b|health|energy|fuel|battery|moves left|miss"))
danger = lambda t: [n for n, p in DANGER if re.search(p, t)] or ["none named"]

def real():
    G = {k: (g["title"], g["description"], g["controls"]) for k, g in json.loads((ROOT / "games/games.json").read_text()).items() if g.get("group") != "held_out"}
    for f in sorted(glob.glob(str(ROOT / "games/added/*.json"))): g = json.load(open(f)); g = g.get("game", g); G[Path(f).stem] = (g.get("title", Path(f).stem), g["description"], g["controls"])
    return G
def look(d, c): b = Brief(d, c); t = f"{d} {c}".lower(); return controls(b, t), goal(t), danger(t), b.kind
if __name__ == "__main__":
    R = {k: (v[0], look(v[1], v[2])) for k, v in real().items()}
    if sys.argv[1:] == ["games"]:
        for k, (t, l) in sorted(R.items(), key=lambda q: q[1][1][:2]): print(f"{l[0]:44} {l[1]:20} {t[:26]:27} {l[3]:10} {', '.join(l[2])}")
        sys.exit()
    import score_briefs as sb
    B = [look(t, c) for p in ("work", "exam") for _, _, t, c, _ in sb.load(p)]; A = [l for _, l in R.values()]
    for i, name in ((0, "CONTROLS"), (1, "GOAL")):
        a, b = collections.Counter(l[i] for l in A), collections.Counter(l[i] for l in B); done = 0; print(f"\n{name:44} real games ({len(A)})   test briefs ({len(B)})   adding up")
        for k, n in sorted(a.items() | {(k, 0) for k in b if k not in a}, key=lambda q: -a[q[0]] / len(A) - b[q[0]] / len(B)): done += (a[k] / len(A) + b[k] / len(B)) / 2; print(f"{k:44} {a[k]:4} {a[k] / len(A):6.0%}       {b[k]:4} {b[k] / len(B):6.0%}        {done:5.0%}")
    a, b = (collections.Counter(d for l in L for d in l[2]) for L in (A, B)); print("\nDANGER (several possible)"); [print(f"{k:44} {a[k] / len(A):6.0%} {b[k] / len(B):14.0%}") for k in sorted(set(a) | set(b), key=lambda k: -b[k])]
    X = collections.Counter((l[0], l[1]) for l in A + B); print("\nPAIRS of controls and goal, most common first:"); n = 0
    for (c, g), v in X.most_common(16): n += v; print(f"{v:4} {n / len(A + B):5.0%}  {c}  +  {g}")
