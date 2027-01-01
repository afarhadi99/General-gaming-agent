"""Counts which words go with which kind of game in the labelled briefs, for harness/tactics.py: python tests/learn_genres.py

Labels: tests/briefs/genres.json, one list per set of briefs, in their order; "a/b" means that both fit, a better. The exams are never learned from."""
import collections, glob, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "tests")]
from score_briefs import load
from kinds import words_of
from brief import Brief

def briefs(name):
    """[(name, description, controls, the kinds that fit)]: work, exam, long, games, made_up"""
    gold = json.loads((ROOT / "tests/briefs/genres.json").read_text())[name]
    if name in ("work", "exam"): rows = [(t, d, c) for t, _, d, c, _ in load(name)]
    elif name in ("long", "long_exam"): rows = [tuple(q.strip() for q in l.split(" | ")) for l in (ROOT / f"tests/briefs/{name}.txt").read_text().splitlines() if l.strip()]
    elif name == "made_up": G = json.loads((ROOT / "tests/made_up/games.json").read_text()); return [(k, *G[k], g.split("/")) for k, g in gold.items()]
    else:
        G = json.loads((ROOT / "games/games.json").read_text()); new = {Path(f).stem: json.loads(Path(f).read_text()) for f in glob.glob(str(ROOT / "games/added/*.json"))}; G.update({k: g.get("game", g) for k, g in new.items()})
        return [(k, G[k]["description"], G[k]["controls"], g.split("/")) for k, g in gold.items() if k in G]
    assert len(rows) == len(gold), name; return [(*r, g.split("/")) for r, g in zip(rows, gold)]
def learn(rows, seen=None):
    seen = {} if seen is None else seen
    n, by = collections.Counter(), collections.defaultdict(collections.Counter)
    for _, d, c, g in rows:
        if (d, c) not in seen: seen[d, c] = words_of(Brief(d, c).text)
        n[g[0]] += 1; by[g[0]].update(seen[d, c])
    often = collections.Counter(w for c in by.values() for w in c.elements())
    return {"briefs": dict(sorted(n.items())), "words": {w: {k: by[k][w] for k in sorted(by) if by[k][w]} for w in sorted(often) if often[w] > 1}}
if __name__ == "__main__":
    out = learn([r for s in ("work", "games", "long") for r in briefs(s)]); (ROOT / "harness/genre_words.json").write_text(json.dumps(out, separators=(",", ":")).replace('},"', '},\n"') + "\n"); print(sum(out["briefs"].values()), "briefs,", len(out["words"]), "words")
