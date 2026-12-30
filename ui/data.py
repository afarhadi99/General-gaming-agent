"""Turns runs/ into the data the monitoring page shows. Used by serve.py (live) and export.py (for the shared page)."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lab"))
import games as listing
REQUESTS = ROOT / "runs/requests.json"

def first(g, v):
    raw = g.get("first", {}).get(v); return raw and {"raw": raw, "score": round(sum(min(1, x / (g["human"] or 1e9)) for x in raw) / len(raw), 4)}

def state(video=lambda run, g: f"/runs/{run}/{g}-s0.mp4"):
    GAMES = listing.load(); f = ROOT / "runs/state.json"; s = json.loads(f.read_text()) if f.exists() else {"rounds": [], "best": None}
    base = s["rounds"][0] if s["rounds"] else None; best = next((r for r in s["rounds"] if r["version"] == s["best"]), base)
    def side(r, g):
        """A game's scores in one round, or its first scores if it was added after that round."""
        d = r and (r["games"].get(g) or first(GAMES[g], r["version"])); return {**d, "version": r["version"], "video": video(r["run"], g)} if d else None
    order = listing.in_loop(GAMES)
    games = {g: {"title": GAMES[g]["title"], "description": GAMES[g]["description"], "controls": GAMES[g]["controls"], "human": GAMES[g].get("human10") or GAMES[g]["human"], "added": GAMES[g]["group"] == "added",
                 "order": i, "confirmed": s.get("confirmed", {}).get(g), "baseline": side(base, g), "best": side(best, g)} for i, g in enumerate(order)}
    return {"rounds": s["rounds"], "games": games, "status": status(), "proof": {**notes(), "confirmed": s.get("confirmed", {}), "held": s.get("held_out"), "repeat": again(s)}, "requests": json.loads(REQUESTS.read_text()) if REQUESTS.exists() else {}}

def notes():
    """What people should know that the scores don't say. Written by hand in ui/notes.json."""
    f = Path(__file__).with_name("notes.json"); return json.loads(f.read_text()) if f.exists() else {}

def again(s):
    """Did every seed that was played twice give the same score?"""
    pairs = [p for c in s.get("confirmed", {}).values() for p in c["same_seed_twice"]]; same = sum(a == b for a, b in pairs)
    return f"{len(pairs)} of these runs were played a second time. " + ("Every one gave exactly the same score." if same == len(pairs) else f"{same} gave exactly the same score.") if pairs else None

def status():
    live = ROOT / "runs/live"; f = live / "status.json"
    if not f.exists(): return {"text": "Nothing has run yet", "done": 0, "total": 0, "now": []}
    try: s = json.loads(f.read_text())
    except ValueError: return None
    if s["state"] != "playing": return {"text": "Idle. Waiting for the next change", "done": 0, "total": 0, "now": []}
    now = []
    for p in sorted(live.glob("slot*.json")):
        if time.time() - p.stat().st_mtime < 20:
            try: now.append({**json.loads(p.read_text()), "img": f"/runs/live/{p.stem}.jpg?{int(p.stat().st_mtime * 10)}"})
            except ValueError: pass
    return {"text": f"Playing {s['version']}: {s['done']} of {s['total']} runs done", "done": s["done"], "total": s["total"], "now": now}
