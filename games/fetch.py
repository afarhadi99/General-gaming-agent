"""Downloads every game at its pinned commit into games/files/.   python games/fetch.py [--only name ...]"""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lab"))
import games
HERE = Path(__file__).resolve().parent
GAMES = {**json.loads((HERE / "games.json").read_text()), **games.added()}

def folder(g): return HERE / "files" / g["repo"].replace("/", "+")

def get(g):
    d = folder(g)
    if g.get("snapshot"):                        # a live page: everyone saves their own copy of it
        if not (d / "index.json").exists():
            from capture import capture
            try: g["entry"] = capture(g["link"], d)["entry"]
            except Exception as e: print("could not save", g["link"], str(e)[:120])
        return d
    run = lambda *a: subprocess.run(["git", "-c", "core.hooksPath=", *a], cwd=d, check=True, capture_output=True, text=True)
    if not (d / ".git").exists():
        d.mkdir(parents=True, exist_ok=True)
        run("init", "-q")
        if g["repo"] == "js13kGames/games":      # 2,800 games: take only the ones we use
            run("sparse-checkout", "set", *sorted({str(Path(x["entry"]).parent) for x in GAMES.values() if x["repo"] == g["repo"]}))
        run("fetch", "-q", "--depth", "1", "--filter=blob:none", f"https://github.com/{g['repo']}.git", g["commit"])
        run("config", "remote.origin.url", f"https://github.com/{g['repo']}.git")
        run("config", "extensions.partialClone", "origin")
        run("checkout", "-q", "FETCH_HEAD")
    elif g["repo"] == "js13kGames/games": run("sparse-checkout", "add", *sorted({str(Path(x["entry"]).parent) for x in GAMES.values() if x["repo"] == g["repo"]}))
    return d

def main():
    if "--only" in sys.argv: keep = {Path(a).stem for a in sys.argv[sys.argv.index("--only") + 1:]}; [GAMES.pop(k) for k in list(GAMES) if k not in keep]
    unique = {g["repo"]: g for g in GAMES.values()}
    with ThreadPoolExecutor(8) as ex: list(ex.map(get, [g for g in unique.values() if not g.get("snapshot")]))
    for g in unique.values():
        if g.get("snapshot"): get(g)
    bad = 0
    for gid, g in GAMES.items():
        if g.get("snapshot"): there = (folder(g) / "index.json").exists(); bad += not there; print(f"{gid:12} {'ok' if there else 'not saved'}"); continue
        problems = [] if (folder(g) / g["entry"]).is_file() else ["entry page missing"]
        for rel, old, _ in g["patch"]:
            n = (folder(g) / rel).read_text(errors="ignore").count(old)
            if n != 1: problems.append(f"score hook found {n} times in {rel}")
        bad += bool(problems); print(f"{gid:12} {'ok' if not problems else problems}")
    return bad
if __name__ == "__main__": sys.exit(main())
