"""Checks games before they join: is the file well formed, does the game load, does its score move, does it repeat exactly?

    python lab/check_game.py games/added/mygame.json ...
    python lab/check_game.py                               # every added game

The same check runs on every pull request. It fails only for real problems, and warns about the rest.
"""
import json, re, sys
from pathlib import Path
from urllib.parse import urlparse
import games
from games import ROOT
NEED = {"title": str, "description": str, "controls": str, "read": str, "repo": str, "entry": str, "viewport": list, "group": str, "link": str, "patch": list}

def form(f):
    """Problems with the file itself."""
    if not re.fullmatch(r"[a-z0-9]{1,24}", f.stem): return [f"name the file with 1 to 24 small letters and digits, not '{f.stem}'"]
    try: g = json.loads(f.read_text())
    except ValueError as e: return [f"not valid JSON: {e}"]
    bad = [f"'{k}' is missing or has the wrong type" for k, t in NEED.items() if not isinstance(g.get(k), t)]
    if bad: return bad
    if f.stem in json.loads((ROOT / "games/games.json").read_text()): bad.append("one of the starting games already has this name")
    if g["group"] != "added": bad.append("'group' must be 'added'")
    host = (urlparse(g["link"]).hostname or "").lower()
    if not re.match(r"https?://", g["link"]) or "." not in host: bad.append("'link' must be a web address that everyone can open")
    elif re.fullmatch(r"[\d.]+", host) or host.endswith((".local", ".localhost")): bad.append("'link' points at your own computer. Put the game on GitHub first, then add that link")
    if ".." in Path(g["entry"]).parts and not g.get("snapshot"): bad.append("'entry' can't leave the game's folder")
    if g.get("snapshot"): bad += [] if re.fullmatch(r"web\+[a-z0-9-]{1,40}", g["repo"]) else ["'repo' of a saved page must look like web+name"]
    elif not re.fullmatch(r"[\w.-]{1,100}/[\w.-]{1,100}", g["repo"]) or not re.fullmatch(r"[0-9a-f]{40}", g.get("commit", "")): bad.append("'repo' must be owner/name and 'commit' a full 40-character id")
    if not (len(g["viewport"]) == 2 and all(isinstance(v, int) and 200 <= v <= 1600 for v in g["viewport"])): bad.append("'viewport' must be two whole numbers from 200 to 1600")
    if not 10 <= len(g["description"]) <= 400 or not 5 <= len(g["controls"]) <= 500: bad.append("'description' needs 10 to 400 letters and 'controls' 5 to 500")
    if g["read"] in ("", "0"): bad.append("'read' must say where the score is")
    twin = [k for k, x in games.load().items() if k != f.stem and x["repo"] == g["repo"] and x["entry"] == g["entry"]]
    return bad + ([f"this game is already here as '{twin[0]}'"] if twin else [])

def play(gid):
    from evaluate import evaluate
    best = json.loads((ROOT / "runs/state.json").read_text())["best"]; bad, warn, out = [], [], {}
    for v in ("v00", best):
        res, _ = evaluate(v, [gid], seeds=(0, 1), seconds=30, jobs=2, quiet=True); out[v] = [r["raw"] for r in res.values()]
        for r in res.values():
            if r.get("failed"): bad.append(f"{v} could not play it: {str(r['failed'])[-200:]}")
            if r.get("page_errors"): warn.append(f"the game reported an error: {r['page_errors'][0]}")
    before = [q for x in json.loads((games.ADDED / f"{gid}.json").read_text()).get("first", {}).values() for q in x]
    if not bad and max([0, *before, *(q for x in out.values() for q in x)]) <= 0: warn.append("nothing has scored yet, in full runs or in these short ones. Check that 'read' really follows the score")
    return bad, warn, out

if __name__ == "__main__":
    files = [Path(a).resolve() for a in sys.argv[1:]] or sorted(games.ADDED.glob("*.json")); failed = 0
    if not files: print("No added games to check.")
    for f in files:
        bad = form(f) if f.is_file() and f.parent == games.ADDED.resolve() else ["put the file in games/added/"]; warn, out = [], {}
        if not bad: bad, warn, out = play(f.stem)
        failed += bool(bad); print(f"\n{f.name}: {'PROBLEM' if bad else 'ok'}", *[f"  - {b}" for b in bad], *[f"  - warning: {w}" for w in dict.fromkeys(warn)], *[f"  {v}: {r}" for v, r in out.items()], sep="\n")
    sys.exit(bool(failed))
