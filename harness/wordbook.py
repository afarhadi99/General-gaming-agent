"""A small English word list, and what can be asked of it: words that fit a pattern, the best next guess, the word that some marks spell."""
import base64, functools, json, lzma, re
from pathlib import Path
import numpy as np
@functools.lru_cache(1)
def book():
    """length -> (words, their letters as numbers, how common each is)."""
    out = {}
    for rank, text in enumerate(json.loads(Path(__file__).with_name("words.json").read_text())["words"]):
        old = ""
        for k, rest in re.findall(r"(\d)([a-z]*)", lzma.decompress(base64.b85decode(text)).decode()): old = old[:int(k)] + rest; out.setdefault(len(old), []).append((old, (1.0, .35, .08)[rank]))
    return {n: ([w for w, _ in v], np.frombuffer("".join(w for w, _ in v).encode(), np.uint8).reshape(-1, n) - 97, np.array([c for _, c in v], np.float32)) for n, v in out.items()}
EMPTY = ([], np.zeros((0, 1), np.uint8), np.zeros(0, np.float32))
def of(n): return book().get(n, EMPTY)

# -- letter by letter: which letter is most likely in a word we can partly see
def letter(pattern, tried):
    """`pattern` is a list of letters and None. The untried letter that most of the fitting words have, and how many words fit."""
    ws, A, w = of(len(pattern)); ok = np.ones(len(ws), bool); shown = {c for c in pattern if c}; gone = [ord(c) - 97 for c in tried if c not in shown]
    for i, c in enumerate(pattern):
        if c: ok &= A[:, i] == ord(c) - 97
        else: ok &= ~np.isin(A[:, i], [ord(q) - 97 for q in tried]) if len(ws) else ok
    for c in gone: ok &= ~(A == c).any(1)
    n = int(ok.sum()); free = [c for c in range(26) if chr(c + 97) not in tried]
    if not free: return None, 0
    if n: part = A[ok]; wt = w[ok]; gain = [float((wt * (part == c).any(1)).sum()) for c in free]
    else:                                                                       # no word we know: go by neighbours, letter pairs of all words
        P = pairs(); gain = []
        for c in free:
            g = 0.0
            for i, q in enumerate(pattern):
                if q is None: a = pattern[i - 1] if i else "^"; b = pattern[i + 1] if i + 1 < len(pattern) else "$"; g += P["a"].get((a, c), P["n"][c]) * P["b"].get((c, b), P["n"][c]) if a or b else P["n"][c] ** 2
            gain.append(g)
    return chr(free[int(np.argmax(gain))] + 97), n
@functools.lru_cache(1)
def pairs():
    a, b, n = {}, {}, np.ones(26)
    for ws, A, w in book().values():
        for word, c in zip(ws, w):
            if c < 1: continue
            q = "^" + word + "$"
            for x, y in zip(q, q[1:]):
                if y != "$": a[x, ord(y) - 97] = a.get((x, ord(y) - 97), 0) + 1; n[ord(y) - 97] += 1
                if x != "^": b[ord(x) - 97, y] = b.get((ord(x) - 97, y), 0) + 1
    start, end = {}, {}
    for (x, c), v in a.items(): start[x] = start.get(x, 0) + v
    for (c, y), v in b.items(): end[y] = end.get(y, 0) + v
    return {"a": {k: v / start[k[0]] for k, v in a.items()}, "b": {k: v / end[k[1]] for k, v in b.items()}, "n": n / n.sum()}

# -- whole words with an answer for every place: right, elsewhere, not in the word
def answers(G, S):
    """The answer to every guess in G if the word were each of S: a number in base 3, 2 for right, 1 for elsewhere."""
    n = G.shape[1]; hit = G[:, None] == S[None]; out = np.where(hit, 2, 0).astype(np.int32); left = [np.where(hit[:, :, j], 255, S[None, :, j]) for j in range(n)]
    for i in range(n):
        free = ~hit[:, :, i]
        for j in range(n): m = free & (left[j] == G[:, None, i]); out[:, :, i][m] = 1; left[j] = np.where(m, 255, left[j]); free &= ~m
    return out @ (3 ** np.arange(n))
class Guesser:
    """Keeps the words that agree with every answer so far, and picks the guess that splits them best."""
    def __init__(self, n):
        self.words, self.A, w = of(n); self.n = n; self.plain = w * np.array([.4 if q.endswith("s") and not q.endswith("ss") else 1 for q in self.words], np.float32); self.no = set(); self.has = np.stack([(self.A == c).any(1) for c in range(26)], 1).astype(np.float32); self.no_ = np.zeros(len(self.words), bool); self.reset()
    def reset(self): self.ok = np.ones(len(self.words), bool); self.said = []
    def tell(self, word, marks): code = sum(m * 3 ** i for i, m in enumerate(marks)); self.said.append(word); self.ok &= answers(np.array([[ord(c) - 97 for c in word]], np.uint8), self.A)[0] == code
    def refuse(self, word): self.no.add(word); self.no_ |= np.array([q == word for q in self.words])
    def next(self, last=False):
        left = np.where(self.ok & ~self.no_)[0]
        if not len(left): return next((self.words[i] for i in np.argsort(-self.plain, kind="stable") if self.words[i] not in self.no and self.words[i] not in self.said), None)
        left = left[np.argsort(-self.plain[left], kind="stable")]
        if last or len(left) < 3: return self.words[left[0]]
        S = self.A[left[:250]]; ws = self.plain[left[:250]]; hot = np.zeros(26)
        for c in range(26): p = float((ws * (S == c).any(1)).sum() / ws.sum()); hot[c] = p * (1 - p)
        rough = (self.has @ hot + .02 * self.ok) * (self.plain > .05) - 9 * self.no_
        G = np.unique(np.r_[left[:40], np.argsort(-rough, kind="stable")[:60]]); code = answers(self.A[G], S); best = None
        for g, row in zip(G, code):
            p = np.bincount(row, ws); p = p[p > 0] / ws.sum(); e = float(-(p * np.log2(p)).sum()) + .9 * float(self.plain[g] / ws.sum()) * bool(self.ok[g])
            if best is None or e > best[0]: best = (e, g)
        return self.words[best[1]]

# -- marks on the screen, each with its likeness to every letter
def spell(scores):
    """`scores` is letters x 26. The word of our list that fits best with its mean likeness, and the plain reading with its own."""
    n = len(scores); raw = "".join(chr(97 + int(c)) for c in scores.argmax(1)), float(scores.max(1).mean()); ws, A, w = of(n)
    if not len(ws): return raw, raw
    s = scores[np.arange(n)[None], A].mean(1) + .02 * w; i = int(s.argmax()); return (ws[i], float(s[i])), raw
