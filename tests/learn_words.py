"""Counts which words go with which kind of game in tests/briefs/work.txt and saves them for harness/kinds.py. Run it after adding briefs:

    python tests/learn_words.py

The exam is never used here."""
import collections, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "tests")]
from score_briefs import load
from kinds import words_of

def learn(briefs):
    n, by = collections.Counter(), collections.defaultdict(collections.Counter)
    for _, kinds, text, controls, _ in briefs: n[kinds[0]] += 1; by[kinds[0]].update(words_of(text + " " + controls))
    often = collections.Counter(w for c in by.values() for w in c.elements())
    return {"briefs": dict(sorted(n.items())), "words": {w: {k: by[k][w] for k in sorted(by) if by[k][w]} for w in sorted(often) if often[w] > 1}}
if __name__ == "__main__":
    out = learn(load("work")); (ROOT / "harness/words.json").write_text(json.dumps(out, separators=(",", ":")).replace('},"', '},\n"') + "\n"); print(sum(out["briefs"].values()), "briefs,", len(out["words"]), "words")
