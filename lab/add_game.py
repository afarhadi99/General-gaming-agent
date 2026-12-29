"""Adds a game from a link: download it, find the page to open, find its score, play a baseline, and put it in the loop.

A link is all it needs. GitHub, GitHub Pages and js13kGames links are fetched as source code. For any other site the
live page is opened once and saved (capture.py). The goal, controls and score are worked out from the game itself.
Requests live in runs/requests.json; the monitoring page writes them there and shows how far each one has got.
"""
import json, os, re, subprocess, sys, time
from pathlib import Path
from urllib.parse import unquote, urlparse
import games
from games import ROOT
REQ = ROOT / "runs/requests.json"; FILES = ROOT / "games/files"; MAX_MB = 200
class Problem(Exception): "Something the person who added the link should read."

def requests(): return json.loads(REQ.read_text()) if REQ.exists() else {}
def put(rid, **kw):
    r = requests(); r.setdefault(rid, {}).update(kw); REQ.parent.mkdir(exist_ok=True); REQ.write_text(json.dumps(r, indent=1)); print(f"{r[rid].get('url')}: {kw.get('state', '')} {kw.get('detail', '')}", flush=True)
def request(url):
    rid = "r" + format(int(time.time() * 1000), "x"); put(rid, url=url.strip(), state="waiting", at=time.time()); return rid

def where(url):
    """link -> (owner/repo, folder or page inside it), or None when it is an ordinary web page"""
    u = urlparse(url if "://" in url else "https://" + url); host = (u.hostname or "").lower().removeprefix("www."); p = [unquote(x) for x in u.path.split("/") if x]
    if any(x in ("..", ".git") for x in p): raise Problem("That link has a path we can't use.")
    name = lambda s: re.fullmatch(r"[\w.-]{1,100}", s) and not s.startswith("-")
    if host in ("play.js13kgames.com", "js13kgames.com") and p: slug = p[-1] if p[-1] != "index.html" else p[-2]; found = ("js13kGames/games", f"games/{slug}")
    elif host == "github.com" and len(p) >= 2: found = (f"{p[0]}/{p[1].removesuffix('.git')}", "/".join(p[4:]) if len(p) > 4 and p[2] in ("tree", "blob") else "")
    elif host.endswith(".github.io"): o = host.split(".")[0]; found = (f"{o}/{p[0]}", "/".join(p[1:])) if p else (f"{o}/{o}.github.io", "")
    else: return None
    if not all(name(x) for x in found[0].split("/")): raise Problem("That doesn't look like a repo name.")
    return found

def git(d, *a, timeout=150): return subprocess.run(["git", "-c", "core.hooksPath=", *a], cwd=d, check=True, capture_output=True, text=True, timeout=timeout, env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}).stdout.strip()
def download(repo, inside):
    d = FILES / repo.replace("/", "+")
    try:
        if repo == "js13kGames/games": git(d, "sparse-checkout", "add", inside); return d, git(d, "rev-parse", "HEAD")
        if not (d / ".git").exists(): d.mkdir(parents=True, exist_ok=True); git(d.parent, "clone", "-q", "--depth", "1", f"https://github.com/{repo}.git", d.name)
    except subprocess.TimeoutExpired: raise Problem("The download took too long.")
    except subprocess.CalledProcessError: raise Problem("GitHub wouldn't let us download that. Check that the repo exists and is public.")
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file() and not f.is_symlink()) / 1e6
    if size > MAX_MB: raise Problem(f"The game is {size:.0f} MB. The limit is {MAX_MB} MB.")
    return d, git(d, "rev-parse", "HEAD")

def page(d, inside):
    root = (d / inside).resolve()
    if not root.is_relative_to(d.resolve()): raise Problem("That link has a path we can't use.")
    if root.is_file(): return str(root.relative_to(d.resolve()))
    for sub in ("", "docs", "dist", "public", "build", "game", "src", "www", "app", "web"):
        if (root / sub / "index.html").is_file(): return str((root / sub / "index.html").relative_to(d.resolve()))
    hs = sorted((f for f in root.rglob("*.htm*") if "node_modules" not in f.parts and ".git" not in f.parts), key=lambda f: (len(f.parts), "index" not in f.name, len(f.name))) if root.is_dir() else []
    if not hs: raise Problem("No web page was found in that repo. It may need a build step before it can be played.")
    return str(hs[0].relative_to(d.resolve()))

KEYS = r"\b(arrows?|wasd|space ?bar|space\b|enter\b|mouse|left[- ]click|right[- ]click|click|tap|swipe|drag|keys?\b|press)\b"
def explain(texts, code):
    """The brief: what the game itself says about its controls, or failing that, which keys its code listens for."""
    lines = [re.sub(r"\s+", " ", l).strip(" -|:>") for t in texts for l in re.split(r"\n|(?<=[.!]) ", t)]; bad = r"npm|install|licen[sc]e|https?:|browser|cookie|privacy|download|subscribe|sign ?(in|up)|log ?in|advert|share|donat|comment|keyword|shell|terminal|command line|clone|localhost"
    said = [l for l in dict.fromkeys(lines) if 5 < len(l) < 150 and re.search(KEYS, l, re.I) and not re.search(bad, l, re.I) and len(l.split()) > 1]; said.sort(key=lambda l: -len(re.findall(KEYS, l, re.I)))
    controls = ". ".join(l.rstrip(".! ") for l in said[:4]); has = lambda p: re.search(p, code) is not None; found = []
    if not re.search(r"arrow|wasd|\bkeys\b", controls, re.I):
        if has(r"Arrow(Left|Right|Up|Down)|(keyCode|which)\W{1,6}3[789]\b|case 3[789]\b|\[3[789]\]|LEFT_ARROW|cursors|\b3[789]\s*:\s*['\"]"): found.append("Arrow keys move")
        elif has(r"KeyW|Key[AD]\b|(keyCode|which)\W{1,6}(65|68|87)\b|case (65|68|87)\b"): found.append("WASD moves")
    if "space" not in controls.lower() and has(r"['\"]Space['\"]|(keyCode|which)\W{1,6}32\b|case 32\b|\[32\]|SPACEBAR"): found.append("Space acts")
    if not re.search(r"click|mouse|tap", controls, re.I) and has(r"mousedown|pointerdown|onclick|['\"]click['\"]|touchstart"): found.append("Click or drag with the mouse")
    return ". ".join(x for x in [controls, *found] if x)[:420] or "Keyboard and mouse."
def tell(texts):
    """The goal: the first sentence that says what to do."""
    for t in texts:
        for l in re.split(r"\n|(?<=[.!]) ", t or ""):
            l = re.sub(r"\s+", " ", l).strip()
            if 15 < len(l) < 220 and re.search(r"\b(you (?:must|need|have|are|control|play)|your (?:goal|aim|job|mission|task)|avoid|collect|shoot|destroy|reach|eat|match|build|defend|survive|escape|jump|drive|race|score|catch|solve|clear|help|guide|dodge|fight|play as)\b", l, re.I) and not re.search(r"cookie|privacy|npm|licen[sc]e|browser|https?:|sign ?in|install|shell|terminal|command|clone|folder|localhost|repo\b|pull request|contribut|custom|blog", l, re.I): return l
    return "Score as many points as you can."
def words(d, entry):
    """Title and readable text of a downloaded repo's page and README."""
    read = lambda f: f.read_text(errors="ignore")[:200000]; h = read(d / entry); near = (d / entry).parent; title = re.search(r"<title[^>]*>([^<]{2,70})", h, re.I); title = re.split(r" [-|–] ", title[1])[0].strip() if title else ""
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", h, flags=re.S | re.I); out = [re.sub(r"<[^>]+>", "\n", text)]
    for f in (*near.glob("[Rr][Ee][Aa][Dd][Mm][Ee]*"), *d.glob("[Rr][Ee][Aa][Dd][Mm][Ee]*")): out.append(re.sub(r"!?\[([^\]]*)\]\([^)]*\)|[*#`>_|]", r"\1 ", re.sub(r"<[^>]+>", " ", read(f))))
    return title or d.name.split("+")[-1], out
def code_of(d, g):
    """The game's own scripts, for finding its score and its keys."""
    if g.get("snapshot"): i = json.loads((d / "index.json").read_text()); fs = [d / f["file"] for f in i["files"].values() if "file" in f and re.search(r"javascript|html", f["type"])]
    else: fs = [f for f in list((d / g["entry"]).parent.rglob("*"))[:3000] if f.suffix in (".js", ".html", ".htm") and f.is_file() and "node_modules" not in f.parts and ".git" not in f.parts]
    return " ".join(f.read_text(errors="ignore")[:900000] for f in fs[:120] if not re.search(r"jquery|bootstrap|analytics", f.name, re.I))

def find_score(gid, g, src):
    """Play with a do-nothing agent and with our agents, and see which score-like number goes up because of the playing."""
    tops = list(dict.fromkeys(re.findall(r"(?:^|[\n;{>])\s*(?:let|const|var|class)\s+([A-Za-z_$][\w$]*)", src)))[:300]; found = {}
    g["read"] = "__lab.watch(" + json.dumps(tops) + ")"; games.keep(gid, g)
    code = """
import sys, json; sys.path[:0] = [sys.argv[1], sys.argv[2]]
from playwright.sync_api import sync_playwright
import arena; from agent import Agent
with sync_playwright() as pw:
    b = arena.launch(pw); keep = {}
    r = arena.play(b, sys.argv[3], Agent(), 24, 5, inspect=lambda p: keep.update(s=p.evaluate("__lab.watched"), h=p.evaluate("__lab.heard()"))); b.close()
print("SERIES" + json.dumps([keep.get("s", {}), keep.get("h", [])]))"""
    best = json.loads((ROOT / "runs/state.json").read_text())["best"]; rise, heard = {}, []
    runs = {who: subprocess.Popen([sys.executable, "-c", code, str(ROOT / "versions" / who), str(ROOT / "lab"), gid], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for who in ("idle", "v00", best)}
    for who, p in runs.items():
        try: stdout, stderr = p.communicate(timeout=240)
        except subprocess.TimeoutExpired:
            for q in runs.values(): q.kill()
            raise Problem("The game runs too slowly here to be tested.")
        line = next((l for l in stdout.splitlines() if l.startswith("SERIES")), None)
        if not line: raise Problem("The game didn't load in the browser: " + (stderr.strip().splitlines() or ["no reason given"])[-1][:140])
        series, h = json.loads(line[6:]); heard += h; rise[who] = {}
        for k, (first, high) in series.items(): rise[who][k] = (high - first, high)
    good = []
    for k in {k for r in rise.values() for k in r}:
        won, idle = max(rise[w].get(k, (0, 0))[0] for w in ("v00", best)), rise["idle"].get(k, (0, 0))[0]
        if won <= 0 or won <= idle * 1.2 or re.search(r"high|best|hi_?score|record|max|image|img|size|width|height|text|font|color|\b[xy]$", k, re.I): continue
        good.append((("score" in k.lower()) * 4 + (re.search(r"points|kills|coins|money|cash|distance|lines", k, re.I) is not None) * 2 + ("text(" not in k) - k.count(".") * .3 - k.count("[") * .5, k))
    names = sorted({k for r in rise.values() for k in r if "score" in k.lower() and not re.search(r"high|best", k, re.I)}, key=len)
    return max(good)[1] if good else None, names[:6], list(dict.fromkeys(heard))

def add(rid, jobs=4):
    r = requests()[rid]; put(rid, state="downloading", detail=""); src = where(r["url"]); allg = games.load(); again = next((k for k, g in allg.items() if g.get("link") == r["url"]), None)
    if src:
        repo, inside = src; d, commit = download(repo, inside); entry = page(d, inside); title, texts = words(d, entry); name = Path(inside).name if repo == "js13kGames/games" else repo.split("/")[1]; g = dict(repo=repo, commit=commit, entry=entry)
        again = again or next((k for k, x in allg.items() if x["repo"] == repo and x["entry"] == entry), None); view = [960, 640]; missing = []
    else:
        from capture import Blocked, capture
        u = urlparse(r["url"] if "://" in r["url"] else "https://" + r["url"]); name = [x for x in u.path.split("/") if x and not re.fullmatch(r"(index\.html?|games?|play|\d+)", x)][-1:] or [(u.hostname or "game").removeprefix("www.").split(".")[0]]; name = name[0].split(".")[0]; name = "mygame" if name.isdigit() or name == "localhost" else name; folder = "web+" + re.sub(r"[^a-z0-9]+", "-", name.lower())[:30].strip("-"); d = FILES / folder
        put(rid, state="saving a copy")
        try: c = capture(r["url"], d, allow_local=os.environ.get("LAB_ALLOW_LOCAL") == "1")
        except Blocked as e:
            if str(e).startswith("HOST:"): put(rid, state="needs access", detail=f"This session isn't allowed to open {str(e)[5:]} yet.", host=str(e)[5:]); return None
            raise Problem(str(e))
        title = re.split(r" [-|–:] ", c["title"])[0].strip() or name; texts = [c["about"], c["text"]]; g = dict(repo=folder, commit="", entry=c["entry"], snapshot=True); view = [960, 640]; missing = c["missing"]
    if again and allg[again]["group"] != "added": raise Problem("That game is already in the starting 20.")
    gid = again or re.sub(r"[^a-z0-9]+", "", name.lower().removeprefix("javascript"))[:18] or "game"; n = 2; base = gid
    while not again and gid in allg: gid = f"{base}{n}"; n += 1
    g.update(title=title[:60], genre="Added", link=r["url"], description=tell(texts), controls="", read="0", human=None, patch=[], viewport=view, group="added"); code = code_of(d, g); g["controls"] = explain(texts, code)
    put(rid, state="finding the score", game=gid, title=g["title"]); read, seen, heard = find_score(gid, g, code)
    g["controls"] = explain([*texts, "\n".join(heard)], code); g["description"] = tell([*texts, "\n".join(heard)]); guess = not read; read = read or (seen[0] if seen else None); g["read"] = f"Number({read})||0" if read else "0"      # what the game wrote on its canvas counts too
    save = lambda: games.keep(gid, g); save()
    if not read: games.drop(gid); put(rid, state="needs help", detail="The game runs, but we couldn't find where it keeps its score." + (f" Parts of it load from {', '.join(missing[:3])}, which we can't reach." if missing else "")); return None
    put(rid, state="playing the baseline"); finish(gid, g, save, jobs); put(rid, state="in the loop", detail="1.0 means 4 times the best score at the time it was added" if g["human"] else f"but nothing has scored a point yet. The score was a guess ({read}), so check 'read' first, then the controls" if guess else "but nothing has scored a point yet. Check the controls"); return gid

def finish(gid, g, save, jobs):
    """Play the baseline and the best version. The first scores are kept in the game's own file, so that adding a game never
    touches the shared history."""
    from evaluate import evaluate, GAMES
    best = json.loads((ROOT / "runs/state.json").read_text())["best"]; GAMES[gid] = g; g["first"] = {}
    for v in dict.fromkeys(("v00", best)): res, _ = evaluate(v, [gid], jobs=jobs, quiet=True); g["first"][v] = [r["raw"] for r in res.values()]
    top = max(max(x) for x in g["first"].values())
    if not g["human"] and top > 0: g["human"] = round(4 * top, 2)
    save()

def drop_half(rid):
    """A game that failed while it was being set up must not stay in the loop."""
    gid = requests()[rid].get("game")
    if gid and "first" not in games.added().get(gid, {"first": 1}): games.drop(gid)

def work(jobs=4):
    for rid, r in requests().items():
        if r.get("state") != "waiting": continue
        try: add(rid, jobs)
        except Problem as e: drop_half(rid); put(rid, state="couldn't add it", detail=str(e))
        except Exception as e: drop_half(rid); put(rid, state="couldn't add it", detail=f"Something broke on our side: {type(e).__name__}: {e}"[:200])
