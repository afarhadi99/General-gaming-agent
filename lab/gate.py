"""Decides whether a candidate harness replaces the current best.

Both play the same games with the same seeds. The gain is averaged per game, then over games, because the
leaderboard is a mean over games. We resample games and seeds 4,000 times for a 90% interval.
Keep a candidate only if the mean gain is at least MIN_GAIN, the interval's low end is above -0.002, and
it neither crashes nor sends actions the competition would refuse.
"""
import random
MIN_GAIN = 0.005

def compare(cand, champ, n=4000):
    keys = sorted(set(cand) & set(champ)); games = sorted({g for g, _ in keys})
    d = {g: [cand[k]["score"] - champ[k]["score"] for k in keys if k[0] == g] for g in games}
    mean = lambda x: sum(x) / len(x)
    gain = mean([mean(d[g]) for g in games]); rng = random.Random(1)
    boot = sorted(mean([mean(rng.choices(d[g], k=len(d[g]))) for g in rng.choices(games, k=len(games))]) for _ in range(n))
    lo, hi = boot[int(n * .05)], boot[int(n * .95)]
    bad = sum(bool(r.get("failed") or r.get("crashes") or r.get("refused")) for r in cand.values())
    why = ([f"gain {gain:+.3f} is below {MIN_GAIN}"] if gain < MIN_GAIN else []) + ([f"could be noise (90% range {lo:+.3f} to {hi:+.3f})"] if lo < -0.002 else []) \
        + ([f"{bad} runs crashed or sent refused actions"] if bad else [])
    return {"gain": round(gain, 4), "low": round(lo, 4), "high": round(hi, 4), "keep": not why, "why": "; ".join(why) or "gain holds up",
            "games": {g: round(mean(d[g]), 4) for g in games}}
