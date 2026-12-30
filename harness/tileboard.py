"""Reads a world made of square tiles from the picture: where the tiles are, and which of them look the same. It knows nothing about any
rules, so every skill for tile worlds can use it.

    board = Board(); board.find(picture)      # once, or again when the picture turns out to be laid out differently
    now = board.read(picture)                 # an array [row, column] of look numbers; board.looks[number] is what it looks like
"""
import cv2, numpy as np

class Board:
    SIDE, SAME, MOST = 6, 17, 150            # a tile is compared as 6 x 6 pixels; looks closer than 17 (of 255) are the same; looks remembered
    def __init__(self): self.grid = None; self.looks = np.zeros((0, self.SIDE * self.SIDE * 3), np.float32); self.last = self.now = None; self.used = []; self.turn = 0; self.fresh = []
    def at(self, c):
        """The middle of tile (column, row), in the picture's pixels."""
        X, Y, s, _, _ = self.grid; return X + (c[0] + .5) * s, Y + (c[1] + .5) * s

    def find(self, picture):
        """The tile size is the step at which the picture's edges repeat, both across and down."""
        g = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32); H, W = g.shape; best = None; found = []
        gx, gy = np.abs(np.diff(g, axis=1)).mean(0), np.abs(np.diff(g, axis=0)).mean(1); gx, gy = gx - cv2.blur(gx.reshape(1, -1), (61, 1)).ravel(), gy - cv2.blur(gy.reshape(1, -1), (61, 1)).ravel()
        def fold(v, s): n = len(v) // s * s; return v[:n].reshape(-1, s).mean(0)
        for s in range(max(12, W // 80), W // 12):
            q = sum(fold(v, s).max() / (v.std() + 1e-6) * np.sqrt(len(v) // s) / np.sqrt(np.log(s)) for v in (gx, gy)); found.append((q, s))
        def pictures(X, Y, s, share):                                         # how many different pictures it takes, and how well they fit
            self.grid = X, Y, s, (W - X) // s, (H - Y) // s; T = self.tiles(picture); T = T[::max(1, len(T) // 300)]; full = len(T); n = 0; off = 0.0
            while len(T) > share * full and n < 40: n += 1; d = np.abs(T - T[len(T) // 2]).mean(1); ok = d < self.SAME; off += float(d[ok].sum()); T = T[~ok]
            return n + len(T) / full + off / full
        for q, s in sorted(found, reverse=True)[:7]:                          # the right size explains the board with the fewest different pictures
            X, Y = ((int(fold(v, s).argmax()) + 1) % s for v in (gx, gy)); n = pictures(X, Y, s, .15)
            if best is None or n < best[0]: best = (n, X, Y, s)
        _, X, Y, s = best
        for k in (3, 2, 2):                                                    # tiles that are made of smaller equal tiles
            if s // k < 12 or s % k: continue
            self.grid = X, Y, s, (W - X) // s, (H - Y) // s; T = self.tiles(picture).reshape(-1, self.SIDE, self.SIDE, 3); T = T[T.reshape(len(T), -1, 3).std(1).max(1) > 6]; h = self.SIDE // k
            if len(T) and (np.maximum(np.abs(T[:, h:] - T[:, :-h]).mean((1, 2, 3)), np.abs(T[:, :, h:] - T[:, :, :-h]).mean((1, 2, 3))) < self.SAME / 2).mean() > .5: s //= k; X %= s; Y %= s
        for _ in range(2):                                                     # and so does the right position
            X = min({(X + q) % s for q in (-2, -1, 0, 1, 2)} | {(int(q) + 1) % s for q in fold(gx, s).argsort()[-5:]}, key=lambda q: pictures(q, Y, s, .08)); Y = min({(Y + q) % s for q in (-2, -1, 0, 1, 2)} | {(int(q) + 1) % s for q in fold(gy, s).argsort()[-6:]}, key=lambda q: pictures(X, q, s, .08))
        for _ in range(2):                                                     # half tiles fit the edges as well as whole ones: does twice the size explain the board with fewer pictures?
            if 2 * s > W // 10: break
            n = pictures(X, Y, s, .08); x, y = min(((x, y) for x in (X, X + s) for y in (Y, Y + s)), key=lambda q: pictures(*q, 2 * s, .08))
            x = min((x, x - 1, x + 1), key=lambda q: pictures(q % (2 * s), y, 2 * s, .08)) % (2 * s); y = min((y, y - 1, y + 1), key=lambda q: pictures(x, q % (2 * s), 2 * s, .08)) % (2 * s)
            if pictures(x, y, 2 * s, .08) >= n: break
            X, Y, s = x, y, 2 * s
        self.grid = X, Y, s, (W - X) // s, (H - Y) // s; self.last = self.now = None; self.looks = self.looks[:0]; self.used = []

    def tiles(self, picture):
        X, Y, s, n, m = self.grid; k = self.SIDE; f = cv2.resize(picture[Y:Y + m * s, X:X + n * s], (n * k, m * k), interpolation=cv2.INTER_AREA).astype(np.float32); return f.reshape(m, k, n, k, 3).transpose(0, 2, 1, 3, 4).reshape(m * n, -1)

    def read(self, picture):
        """Look numbers of all tiles. Only tiles that changed since the last picture are compared again. `fresh` lists the numbers that are new;
        when there are too many looks, the number of the one not seen for longest is given to a new one."""
        T = self.tiles(picture); self.fresh = []; self.turn += 1
        if self.last is None: out = np.full(len(T), -1)
        else: out = self.now.ravel().copy(); out[np.abs(T - self.last).mean(1) > 3] = -1
        left = np.flatnonzero(out < 0)
        if len(left) and len(self.looks):
            for a in range(0, len(left), 64):
                q = left[a:a + 64]; d = np.abs(T[q][:, None] - self.looks[None]).mean(2); k = d.argmin(1); ok = d[np.arange(len(q)), k] < self.SAME; out[q[ok]] = k[ok]
        for k in np.unique(out[out >= 0]): self.used[k] = self.turn
        while (out < 0).any():
            left = np.flatnonzero(out < 0); look = T[left[0]].copy(); k = len(self.looks)
            if k < self.MOST: self.looks = np.vstack([self.looks, look]); self.used.append(self.turn)
            else:
                k = min(range(k), key=lambda q: self.used[q])
                if self.used[k] >= self.turn - 1: out[left] = int(out.max()); break
                self.looks[k] = look; self.used[k] = self.turn
            self.fresh.append(k); out[left[np.abs(T[left] - look).mean(1) < self.SAME]] = k
        self.last, self.now = T, out.reshape(self.grid[4], self.grid[3]); return self.now

    def flat(self, k): return float(self.looks[k].reshape(-1, 3).std(0).max())          # how plain a look is: 0 for one single colour
    def shape(self, k):
        """The look without its colours, to recognise a thing that was repainted."""
        g = self.looks[k].reshape(-1, 3) @ np.array([.114, .587, .299], np.float32); g = g - g.mean(); return g / (np.linalg.norm(g) + 1e-6)
