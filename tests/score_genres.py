"""How surely does harness/tactics.py find the kind of game in a brief?

    python tests/score_genres.py             every set of briefs
    python tests/score_genres.py games -v    the mistakes too. Don't do this with the exams
    python tests/score_genres.py --fold      work, games and long, each tenth judged with words learned from the other nine (the signs have seen them all)"""
import collections, random, sys
import learn_genres as lg
import tactics
from brief import Brief

def judge(rows, say=False):
    n = collections.Counter()
    for name, d, c, gold in rows:
        b = Brief(d, c); got = tactics.genres(b); how = "unsure" if not got else "right" if got[0] in gold else "second" if set(got) & set(gold) else "wrong"; n[how] += 1; n["two named"] += len(got) > 1
        if say and how != "right": print(f"  {how}: {name}, {'/'.join(gold)}, not {got}", tactics.scores(b)[:3])
    return n
def tell(name, n):
    N = sum(n[k] for k in ("right", "second", "wrong", "unsure")); print(f"{name:8} {N:4} briefs | right {n['right'] / N:6.1%}, right as the second {n['second'] / N:5.1%}, unsure (general rules) {n['unsure'] / N:5.1%}, wrong {n['wrong'] / N:5.1%} | two named {n['two named'] / N:5.1%}")
if __name__ == "__main__":
    seen = {}                                                  # reading a brief takes a while, so each is read once
    args = [a for a in sys.argv[1:] if a[0] != "-"]
    if "--fold" in sys.argv:
        rows = [(s, r) for s in ("work", "games", "long") for r in lg.briefs(s)]; random.Random(0).shuffle(rows); by = collections.defaultdict(collections.Counter)
        for i in range(10):
            tactics.LEARNED = lg.learn([r for j, (_, r) in enumerate(rows) if j % 10 != i], seen)
            for s, r in rows[i::10]: by[s].update(judge([r]))
        for s, n in by.items(): tell(s, n)
    else:
        for s in args or ("games", "work", "long", "made_up", "exam", "long_exam"): tell(s, judge(lg.briefs(s), "-v" in sys.argv))
