"""All games: the 20 we started with (games.json) and any added by link, one small file each in games/added/."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
ADDED = ROOT / "games/added"
def added():
    out = {}
    for f in sorted(ADDED.glob("*.json")):
        try: g = json.loads(f.read_text())
        except ValueError: g = None
        if isinstance(g, dict) and all(k in g for k in ("title", "description", "controls", "read", "repo", "entry", "viewport", "group", "patch")) : out[f.stem] = {"human": None, **g}
        else: print(f"skipping {f.name}: run python lab/check_game.py {f} to see what is wrong", file=sys.stderr)      # one broken file must not stop everyone
    return out
def keep(gid, g): ADDED.mkdir(exist_ok=True); t = ADDED / f"{gid}.tmp"; t.write_text(json.dumps(g, indent=1) + "\n"); t.replace(ADDED / f"{gid}.json")
def drop(gid): (ADDED / f"{gid}.json").unlink(missing_ok=True)
def load(): return {**json.loads((ROOT / "games/games.json").read_text()), **added()}
def in_loop(games=None): return [k for k, g in (games or load()).items() if g["group"] in ("dev", "added")]
