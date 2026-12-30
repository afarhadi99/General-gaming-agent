"""Swapping without pictures: tests only the planning.   python lab/dev/swap_fast.py moves|endless <games> [colours] [NAME=value ...]
moves: 30 swaps a game, points a game. endless: until no swap is left (at most 450 swaps, about what fits in 10 minutes).
NAME is a number in match.Swaps."""
import sys; from pathlib import Path; from multiprocessing import Pool
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import numpy as np, match
def game(a):
    mode, seed, K, kw = a; r = np.random.default_rng(seed); S = match.Swaps; [setattr(S, k, v) for k, v in kw.items()]; s = S.__new__(S); s.short = mode == "moves"; s.K = K
    def fill(B, score):
        pts = 0
        while True:
            hit, _ = S.runs(B)
            if not hit.any(): return pts
            for A in (B, B.T):
                for row in A:
                    j = 0
                    while j < len(row):
                        k = j
                        while k < len(row) and row[k] == row[j]: k += 1
                        if k - j >= 3: pts += k - j - 2
                        j = k
            for c in range(B.shape[1]): keep = B[~hit[:, c], c]; n = len(B) - len(keep); B[:, c] = np.concatenate([r.integers(0, K, n), keep])
    while True:
        B = r.integers(0, K, (8, 8)); fill(B, 0)
        if S.legal(B): break
    pts = n = 0
    while n < (30 if mode == "moves" else 450):
        m = s.choose(B)
        if m is None:
            if mode != "moves": break
            B = r.integers(0, K, (8, 8)); fill(B, 0); continue          # the board is shuffled for free
        (a, b, c, d) = m[1]; B[a, b], B[c, d] = B[c, d], B[a, b]; pts += fill(B, 1); n += 1
    return pts, n
if __name__ == "__main__":
    mode, N = sys.argv[1], int(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 7 - (mode == "moves"); kw = {k: float(v) for k, v in (q.split("=") for q in sys.argv[3:] if "=" in q)}
    with Pool(3) as p: R = np.array(p.map(game, [(mode, 1000 + i, K, kw) for i in range(N)]), float)
    print(mode, K, kw, "points %.1f +- %.1f" % (R[:, 0].mean(), R[:, 0].std() / N ** .5), "best tenth %.0f" % np.sort(R[:, 0])[-max(1, N // 10):].mean(), "swaps %.0f" % R[:, 1].mean(), "ran dry %d" % (R[:, 1] < 450).sum() if mode != "moves" else "", flush=True)
