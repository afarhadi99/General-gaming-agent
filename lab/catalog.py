"""Writes the list of games tested, with controls and results: GAMES.md to read, games/games.csv to open as a spreadsheet.

    python lab/catalog.py

Both files are made from games/ and runs/state.json. Don't edit them by hand: GitHub remakes them after every merge.
"""
import csv, json
import games
from games import ROOT

def link(g): return g.get("link") or f"https://github.com/{g['repo']}" + (f"/tree/{g['commit']}/{g['entry'].rsplit('/', 1)[0]}" if g["repo"] == "js13kGames/games" else "")
def rows():
    s = json.loads((ROOT / "runs/state.json").read_text()); best = next(r for r in s["rounds"] if r["version"] == s["best"]); base = s["rounds"][0]
    old = s.get("held_out_minute") or {}; held = {h["id"]: h["raw"] for h in old.get("games", [])}; out = []
    for gid, g in games.load().items():
        first = g.get("first", {}); new = first and list(first)[-1]
        if gid in held: (a, b), v, kind = held[gid], old["version"], "Held out"
        elif gid in best["games"]: a, b, v, kind = (base["games"].get(gid) or {}).get("raw"), best["games"][gid]["raw"], best["version"], "Added" if g["group"] == "added" else "Starting 20"
        elif first: a, b, v, kind = first.get("v00"), first[new], new, "Added"
        else: continue
        one = (g["human"] if kind == "Held out" or gid not in best["games"] else g.get("human10") or 10 * (g["human"] or 0)) or 1e9      # the target for one minute or for ten
        avg = lambda x: sum(x) / len(x) if x else None; score = lambda x: sum(min(1, q / one) for q in x) / len(x) if x else None
        out.append({"id": gid, "game": g["title"], "type": g["genre"], "group": kind, "link": link(g), "goal": g["description"], "controls": g["controls"], "baseline_points": avg(a), "best_points": avg(b),
                    "baseline_score": score(a), "best_score": score(b), "points_for_1.0": one if one < 1e9 else None, "best_version": v, "runs_each": len(b)})
    return out, s

def waiting():
    """Suggested games that are not in the lab yet, by name or by link."""
    f = ROOT / "games/waiting.csv"
    if not f.exists(): return []
    key = lambda t: "".join(c for c in t.lower() if c.isalnum()); bare = lambda u: u.lower().split("?")[0].rstrip("/"); have = games.load().values(); names, links = {key(g["title"]) for g in have}, {bare(link(g)) for g in have}; out = []
    for r in csv.DictReader(f.open(encoding="utf-8")):
        if key(r["game"]) not in names and bare(r["link"]) not in links: out.append(r); names.add(key(r["game"])); links.add(bare(r["link"]))
    return out

def md(t): return str(t).replace("|", "\\|").replace("\n", " ").replace("<", "&lt;").strip()
def pts(x): return "–" if x is None else f"{x:,.0f}" if x >= 10 or x == int(x) else f"{x:.1f}"
def gain(r):
    a, b = r["baseline_points"], r["best_points"]
    return "Not scoring yet" if not b else "Not compared" if a is None else "From 0" if not a else "Same" if abs(b / a - 1) < .05 else f"{b / a:.1f} times"
def table(rs):
    out = ["| Game | Type | Controls | Baseline | Now | Gain | Score |", "|---|---|---|--:|--:|---|--:|"]
    for r in sorted(rs, key=lambda r: -(r["best_score"] or 0)): out.append(f"| [{md(r['game'])}]({r['link'].replace(')', '%29').replace(' ', '%20')}) | {md(r['type'])} | {md(r['controls'])} | {pts(r['baseline_points'])} | {pts(r['best_points'])} | {gain(r)} | {r['best_score']:.2f} |")
    return out

def write():
    rs, s = rows(); by = lambda k: [r for r in rs if r["group"] == k]; first, last = s["rounds"][0]["mean"], next(r["mean"] for r in s["rounds"] if r["version"] == s["best"])
    L = ["# Games tested", "", f"{len(rs)} games. The same list with goals and links is in [games/games.csv](games/games.csv), which opens as a spreadsheet.", "",
         "- **Baseline** and **Now** are average points over two full 10-minute runs, the length Kaggle plays: the first agent, then the best one.",
         "- **Score** puts every game on one scale. 1.00 is our rough guess at a good player's 10 minutes, not a measured human score.",
         "- The [README](README.md#results-so-far) has the scores that were confirmed on fresh runs.",
         "- This file is made by `python lab/catalog.py`. Please don't edit it by hand.", "",
         "## The starting 20", "", f"Average score: {first:.2f} at baseline, {last:.2f} now, with {s['best']}.", "", *table(by("Starting 20")), "", "## Added later", ""]
    L += table(by("Added")) if by("Added") else ["None yet. [Add the first one](CONTRIBUTING.md#add-a-game)."]
    f = ROOT / "games/kaggle.csv"
    if f.exists(): L += ["", "## The real Kaggle games", "", "The competition has 32 games. These 4 are published as samples. **The other 28 are secret**, and 16 of those decide the final ranking.", "The competition's own files aren't here: download them from its Data tab after joining, and please don't share them.", "",
                         "| Game | Type | Controls | Goal | Score | Our skill | Our score in Kaggle's official runner |", "|---|---|---|---|---|---|---|"] + [f"| {md(r['game'])} | {md(r['type'])} | {md(r['controls'])} | {md(r['goal'])} | {md(r['score'])} | {md(r['skill'])} | {md(r.get('official runner'))} |" for r in csv.DictReader(f.open(encoding="utf-8"))]
    if by("Held out"): L += ["", "## Practice for games it has never met", "", "Not tuned on until version 8. The numbers are from one-minute runs with version 7. The 12 games of our newer exam aren't listed, so that it stays an exam.", "", *table(by("Held out"))]
    wait = waiting(); can, live = [r for r in wait if not r.get("cannot_test")], [r for r in wait if r.get("cannot_test")]; or_not = lambda t: md(t) or "Not checked yet"
    if can: L += ["", "## Waiting to be tested", "", f"{len(can)} games suggested by students that nobody has added yet. Pick one, and see [how to add a game](CONTRIBUTING.md#add-a-game). To suggest one, add a line to",
                  "[games/waiting.csv](games/waiting.csv). A game leaves this list by itself once it is added.", "", "| Game | Type | Controls | What it is |", "|---|---|---|---|"] + [f"| [{md(r['game'])}]({r['link']}) | {or_not(r['type'])} | {or_not(r['controls'])} | {or_not(r['about'])} |" for r in can]
    if live: L += ["", "## Suggested, but can't be tested here", "", "These are live multiplayer games. The lab plays a private offline copy of each game, and these need a server and other players. Please",
                   "don't point the agent at the real servers: it would be playing against real people, and many such sites don't allow bots.", "", "| Game | Type | What it is |", "|---|---|---|"] + [f"| [{md(r['game'])}]({r['link']}) | {or_not(r['type'])} | {or_not(r['about'])} |" for r in live]
    (ROOT / "GAMES.md").write_text("\n".join(L) + "\n")
    with open(ROOT / "games/games.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader()
        for r in rs: w.writerow({k: "" if v is None else round(v, 3) if isinstance(v, float) else "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v for k, v in r.items()})      # a cell can't start a formula
    return len(rs)
if __name__ == "__main__": print(write(), "games written to GAMES.md and games/games.csv")
