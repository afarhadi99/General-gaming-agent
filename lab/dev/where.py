"""Where is the figure we steer, really? A measuring tool for harness/finder.py. The truth below is read out of the game for the test only; the agent never sees it.

    python lab/dev/where.py record <folder> [games] [seeds] [seconds]     plays with aimless walking (runs, stops, taps, the button) and keeps every picture with the truth
    python lab/dev/where.py record <folder ending in -play> ...           the same with the real player: how often does it know where it is, and what does it score
    python lab/dev/where.py score <folder> [games] [--old] [--sure]       (--sure: only what it is sure of) replays the pictures to the finder (or to whoami.Avatar) and compares"""
import collections, json, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "lab")]
import games
BOX = "(c=>{const r=c.getBoundingClientRect();return [r.left,r.top,r.width/c.width,r.height/c.height]})"
def on(canvas, x, y, w, h): return f"(()=>{{const [l,t,a,b]={BOX}({canvas});return [l+a*({x}),t+b*({y}),a*({w}),b*({h})]}})()"       # middle and size in the picture
TRUTH = {
    "pacman": ([["pacman.js", "nextWhole = next(position, direction);", "nextWhole = next(position, direction); globalThis.__b=[position.x/10*map.blockSize,position.y/10*map.blockSize,map.blockSize,+new Date];"]],
               "globalThis.__b&&new Date-__b[3]<1500?" + on("document.querySelector('canvas')", "__b[0]+__b[2]/2", "__b[1]+__b[2]/2", "__b[2]", "__b[2]") + ":null"),
    "boulder": ([["boulderdash.js", "this.foundRockford = this.frame;", "this.foundRockford = this.frame; globalThis.__b=[p.x,p.y,+new Date];"]],
                "globalThis.__b&&new Date-__b[2]<400?(()=>{const c=document.getElementById('canvas'),r=c.getBoundingClientRect(),w=r.width/40,h=r.height/23;return [r.left+w*(__b[0]+.5),r.top+h*(__b[1]+1.5),w,h]})():null"),
    "gauntlet": ([["js/gauntlet.js", "this.player      = new Player();", "this.player      = new Player(); globalThis.__b=this;"]],
                 "globalThis.__b&&__b.is('playing')&&__b.viewport?" + on("[...document.querySelectorAll('canvas')].sort((a,b)=>b.width*b.height-a.width*a.height)[0]", "__b.player.x-__b.viewport.x+16", "__b.player.y-__b.viewport.y+16", "32", "32") + ":null"),
    "snakes": ([], "game&&game.current=='game'&&game.snake?(()=>{const r=game.runner.canvas.getBoundingClientRect(),a=r.width/game.w,b=r.height/game.h,p=game.snake.head;return [r.left+a*(p.x+.5),r.top+b*(p.y+.5),1.5*a,1.5*b]})():null"),
    "tetris": ([], "playing&&current?(()=>{const X=[],Y=[];eachblock(current.type,current.x,current.y,current.dir,(x,y)=>{X.push(x);Y.push(y)});const a=Math.min(...X),b=Math.max(...X)+1,c=Math.min(...Y),d=Math.max(...Y)+1;return " + on("canvas", "(a+b)/2*dx", "(c+d)/2*dy", "(b-a)*dx", "(d-c)*dy").replace("[l,t,a,b]", "[l,t,sx,sy]").replace("l+a*", "l+sx*").replace("t+b*", "t+sy*").replace(",a*(", ",sx*(").replace(",b*(", ",sy*(") + "})():null"),
    "astray": ([["index.html", "camera.position.z += (5 - camera.position.z) * 0.1;", "camera.position.z += (5 - camera.position.z) * 0.1; globalThis.__b=[ballMesh.position.x-camera.position.x,ballMesh.position.y-camera.position.y,camera.position.z-ballRadius];"]],
               "globalThis.__b?(()=>{const f=innerHeight/2/Math.tan(Math.PI/6)/__b[2];return [innerWidth/2+f*__b[0],innerHeight/2-f*__b[1],f/2,f/2]})():null"),
    "blackcatsurvivor": ([], "H&&H.x?[innerWidth/2,innerHeight/2,50,60]:null"),
    "dodger": ([], "_.you&&_.collided==0?" + on("_.canvas.c", "_.you.pos.x", "_.you.pos.y", "2*_.you.radius", "2*_.you.radius") + ":null"),
    "floorthirteen": ([["games/floor-thirteen/index.html", "Lb=new function(){", "__q=(globalThis.__b=()=>{const s=Kb.g(Ob),x=s&&s.g(Z).gfx;return x?[x._x,x._y]:null}),Lb=new function(){"]],
                      "document.getElementById('p').className=='g'&&__b()?" + on("document.getElementById('g')", "3*__b()[0]", "3*__b()[1]", "36", "48") + ":null"),
    "cattlost": ([], "entryScreenDiv.classList.contains('fade')&&heroDiv?(()=>{const r=heroDiv.getBoundingClientRect();return [r.left+r.width/2,r.top+r.height/2,r.width,r.height]})():null"),
    "castlerunmaze": ([], on("canvas", "(t.player.x+.5)*canvas.width/20", "(t.player.y/20+t.offset+.025)*canvas.height", "canvas.width/20", "canvas.height/20")),
    "canvasgamebootstra": ([], "!isGameOver?" + on("canvas", "player.pos[0]+20", "player.pos[1]+20", "39", "39") + ":null"),
    "sokoban": ([["sokoban.js", "drawPlayer(state.player.x * tile, state.player.y * tile);", "drawPlayer(state.player.x * tile, state.player.y * tile); globalThis.__b=[(state.player.x+.5)*tile/(devicePixelRatio||1),(state.player.y+.5)*tile/(devicePixelRatio||1),tile/(devicePixelRatio||1)];"]],
                "globalThis.__b?(()=>{const c=document.getElementById('board'),r=c.getBoundingClientRect();return [r.left+__b[0],r.top+__b[1],.7*__b[2],.7*__b[2]]})():null"),
}

def record(job):
    folder, g, s, seconds = job
    import arena, hands, skills
    from agent import Agent
    from playwright.sync_api import sync_playwright
    class Aimless(skills.Wander):
        """Runs, stops and taps, in turn, chosen by a seeded die: what the finder sees is not flattered by a clever player."""
        settled = True
        def step(self):
            r = self.die = getattr(self, "die", None) or random.Random(s); self.left = getattr(self, "left", 0) - 1; b = self.b; p = self.prog()
            if self.left < 0: self.kind = r.choice(["run", "run", "run", "tap", "rest"]); self.left = r.randint(1, 6) if self.kind == "run" else r.randint(1, 4); self.way = r.choice(list(b.dirs))
            self.why = f"{self.kind} {self.way}"
            if self.kind == "rest": return p.hold([b.fire] if b.fire and self.n % 2 else (), 200)
            return p.hold(b.dirs[self.way], 100 if self.kind == "tap" else 400)
    patch, js = TRUTH[g]; G = arena.GAMES[g]; G["patch"] = G["patch"] + patch; G["also"] = "(()=>{try{return " + js + "}catch(e){return 'E '+e}})()"
    a = Agent(); a.params["general"] = "wander"; own = folder.endswith("-play"); hands.parts.update({w: Aimless for w in hands.WAYS if not own})
    with sync_playwright() as pw: b = arena.launch(pw); r = arena.play(b, g, a, seconds, s, Path(folder), None, not folder.endswith("-play")); b.close()
    L = [json.loads(l) for l in (Path(folder) / f"{g}-s{s}.jsonl").read_text().splitlines()]; ok = [l for l in L if isinstance(l["also"], list)]; bad = {l["also"] for l in L if isinstance(l["also"], str)}
    if own:                                                                                        # what the real player believed, next to the truth
        import re; V = arena.GAMES[g]["viewport"][0]; n = collections.Counter()
        for l in ok:
            m = re.search(r"@(-?\d+),(-?\d+)", l["note"]); q = l["also"]; n["silent" if not m else "right" if abs(int(m[1]) - q[0]) < max(q[2], .03 * V) and abs(int(m[2]) - q[1]) < max(q[3], .03 * V) else "wrong"] += 1
        print(f"{g:16} s{s} right {n['right'] / len(ok):.2f} wrong {n['wrong'] / len(ok):.2f} silent {n['silent'] / len(ok):.2f}  raw {r['raw']:g}  ms {r['ms_p50']} {r['ms_p95']}", r["crashes"][:1], flush=True); return
    print(f"{g} s{s}: {len(L)} pictures, truth in {len(ok)}, raw {r['raw']}", r["crashes"][:1], list(bad)[:2], r["page_errors"][:1], flush=True)

def replay(job):
    """Right: our middle lies within one figure (or 3% of the picture) of the true one. Pictures without a figure do not count."""
    folder, stem, old = job; strict = "--sure" in sys.argv; import games as g_; from vision import Eye; from brief import Brief
    G = g_.load()[stem.rsplit("-s", 1)[0]]; b = Brief(G["description"], G["controls"]); vec = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}; by = {k: vec[w] for w, k in b.dirs.items()}
    e = Eye(); L = [json.loads(l) for l in (Path(folder) / f"{stem}.jsonl").read_text().splitlines()]; F = sorted((Path(folder) / stem).glob("*.jpg")); push = (0, 0); out = []; ms = []; why = ""
    if old: import whoami; f = whoami.Avatar(e)
    else: import finder; f = finder.Finder(e)
    for l, pic in zip(L, F):
        jpg = pic.read_bytes(); e.see(jpg, l["t"]); t0 = time.perf_counter()
        if old: e.pair(e.things()); m = f.update(push); at = m and (m.x, m.y, m.w, m.h)
        else: at = f.look(push)
        ms.append(1000 * (time.perf_counter() - t0)); q = l["also"]
        if isinstance(q, list) and l["t"] > 1: out.append((l["t"], None if not at or strict and not f.sure else bool(abs(at[0] - q[0]) < max(q[2], .03 * e.W) and abs(at[1] - q[1]) < max(q[3], .03 * e.W))))
        keys = [k for s in l["params"].get("steps", [])[:1] for k in s["keys"]]; v = [by[k] for k in keys if k in by]; push = (sum(x for x, _ in v), sum(y for _, y in v))
    n = len(out) or 1; yes = [t for t, r in out if r]; bad = [t for t, r in out if r is False]; ms.sort(); t0 = out[0][0] if out else 0; last = max(bad, default=-1)
    return stem, len(out), len(yes) / n, len(bad) / n, 1 - (len(yes) + len(bad)) / n, f"{yes[0] - t0:.1f}" if yes else "-", f"{next((t for t in yes if t > last)) - t0:.1f}" if yes and yes[-1] > last else "never", ms[len(ms) // 2], ms[int(.98 * len(ms))], getattr(f, "why", "")

if __name__ == "__main__":
    what, folder = sys.argv[1:3]; rest = [a for a in sys.argv[3:] if not a.startswith("--")]; names = rest[0].split(",") if rest and rest[0] != "all" else list(TRUTH)
    if what == "one": record((folder, sys.argv[3], int(sys.argv[4]), float(sys.argv[5]))); sys.exit()
    if what == "record":
        seeds = (rest[1] if len(rest) > 1 else "10,11").split(","); secs = rest[2] if len(rest) > 2 else "40"
        run = lambda j: print(subprocess.run([sys.executable, __file__, "one", folder, *j, secs], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}).stdout.strip() or f"{j} FAILED", flush=True)
        with ThreadPoolExecutor(4) as ex: list(ex.map(run, [(g, s) for s in seeds for g in names]))
    if what == "score":
        from multiprocessing import Pool
        old = "--old" in sys.argv; stems = [f.stem for f in sorted(Path(folder).glob("*.jsonl")) if f.stem.rsplit("-s", 1)[0] in names or rest == []]
        with Pool(4) as P: R = P.map(replay, [(folder, s, old) for s in stems])
        for r in R: print("{:20} pictures {:4d}  right {:.2f}  wrong {:.2f}  silent {:.2f}  first right {:>5}  for good {:>5}  ms {:.1f}/{:.1f}".format(*r[:9]), r[9])
        n = len(R); print(f"{'MEAN':20} {'':13}  right {sum(r[2] for r in R) / n:.3f}  wrong {sum(r[3] for r in R) / n:.3f}  silent {sum(r[4] for r in R) / n:.3f}")
