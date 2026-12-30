"""Play a real game and print what the driving skill thinks at every step: real.py game seed seconds [from] [film.jpg]"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import cv2, numpy as np
from playwright.sync_api import sync_playwright
import arena
from agent import Agent
gid, seed, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); start = float(sys.argv[4]) if len(sys.argv) > 4 else 0; film = sys.argv[5] if len(sys.argv) > 5 else None; tiles = []
class Spy(Agent):
    def step(self, obs, tools):
        r = super().step(obs, tools); t = obs.elapsed_s; s = self.skill
        if t < start: return r
        c = getattr(s, "top", None); line = f"{t:5.1f} {self.note[:78]:78}"
        if c is not None and s.__dict__.get("now") is c:
            o = c.me; line += f" | miss {c.miss:.2f} shift {c.shift} share {getattr(c, 'share', 0):.1f} cars {len(c.movers)}"
            if o is not None and o.h is not None: line += f" me {o.x - c.at[0]:.0f},{o.y - c.at[1]:.0f} {o.L:.0f}x{o.B:.0f} h {o.h:+.2f} way {getattr(c, 'fwd', 0):+.2f} v {o.v:.0f}/{c.top or 0:.0f} did {c.cmd[1]}"
        elif c is not None: line += f" | behind; yes {s.yes:.1f} no {s.no} sure {s.sure}"
        print(line, flush=True)
        if film and len(tiles) < 24 and round(t * 5) % max(1, int((secs - start) * 5 / 24)) == 0:
            im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), 1)
            if c is not None and getattr(c, 'F', None) is not None and s.__dict__.get('now') is c: im[cv2.resize(c.F.astype(np.uint8), im.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0] = (255, 0, 255)
            for x, y, q in s.marks(): cv2.circle(im, (int(x), int(y)), 5, q, -1)
            im = cv2.resize(im, (400, int(400 * im.shape[0] / im.shape[1]))); cv2.putText(im, f"{t:.1f} {self.note[7:60]}", (3, 14), 0, .4, (0, 0, 255), 1); tiles.append(im)
        return r
with sync_playwright() as pw: b = arena.launch(pw); print("score", arena.play(b, gid, Spy(), secs, seed)["raw"]); b.close()
if film and tiles: tiles += [tiles[0] * 0] * (-len(tiles) % 6); cv2.imwrite(film, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
