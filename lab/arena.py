"""Plays one game in Chromium with the competition's timing.

20 frames a second, a decision every 4 frames. An action chosen from the screen at decision k takes effect at
decision k+1 (200 ms later), or later still if the agent took more than 150 ms. The game never waits.
Everything runs on a virtual clock with seeded randomness, so the same actions give the same score.
"""
import base64, functools, hashlib, io, json, mimetypes, os, random, subprocess, time, traceback
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse
from PIL import Image
from playwright.sync_api import Error as PlaywrightError
from protocol import FPS, GRID, TICKS, TOOLS, Observation, compile_action

ROOT = Path(__file__).resolve().parent.parent
import games
GAMES = games.load()
CLOCK = (ROOT / "lab/clock.js").read_text()
MIME = {".js": "text/javascript", ".json": "application/json", ".woff": "font/woff", ".woff2": "font/woff2", ".ogg": "audio/ogg", ".wasm": "application/wasm"}

def launch(pw):
    exe = os.environ.get("CHROMIUM") or ("/opt/pw-browsers/chromium" if Path("/opt/pw-browsers/chromium").exists() else None)
    return pw.chromium.launch(executable_path=exe, args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--mute-audio", "--disable-smooth-scrolling", "--no-proxy-server",
                                                         "--disable-partial-raster",      # redraw whole tiles: the edges of a repaired patch depend on how often the real screen refreshed
                                                         "--host-resolver-rules=MAP * ~NOTFOUND",      # the games get no network at all
                                                         "--autoplay-policy=no-user-gesture-required"])

@functools.lru_cache(64)
def still(path):
    """A file as the games get it. Moving pictures (GIF, WebP, PNG) run on the real clock and can't be steered, so games get their first frame."""
    body = Path(path).read_bytes()
    if body[:4] == b"GIF8" or body[8:16] in (b"WEBPVP8X",) or (body[:4] == b"\x89PNG" and b"acTL" in body[:200]):
        im = Image.open(io.BytesIO(body))
        if getattr(im, "n_frames", 1) > 1:
            out = io.BytesIO(); im.seek(0); first = im.convert("RGBA"); first.save(out, "PNG"); return out.getvalue()
    return body

class Replay:
    """A small mp4 of the run, five frames a second."""
    def __init__(self, path, w, h):
        self.p = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            try: self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", "5", "-c:v", "mjpeg", "-i", "-",
                                            "-vf", "scale=360:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "31", "-pix_fmt", "yuv420p", "-threads", "1",
                                            "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
            except FileNotFoundError: pass
    def add(self, jpg):
        if self.p: self.p.stdin.write(jpg)
    def close(self):
        if self.p: self.p.stdin.close(); self.p.wait()

def play(browser, gid, agent, seconds=60, seed=0, out=None, live=None, record=False, real_latency=False, inspect=None, frames=None):
    """frames: photograph the three pictures between two decisions as well, as the competition does. "auto" (normal) does so only while the
    agent says it reads them (agent.peeks), because each photo takes real time; "on" always, "off" never. The game itself is the same."""
    frames = frames or os.environ.get("LAB_FRAMES") or "auto"
    if frames not in ("auto", "on", "off"): raise ValueError(f"frames must be auto, on or off, not {frames!r}")
    g = GAMES[gid]; w, h = g["viewport"]
    base = (ROOT / "games/files" / g["repo"].replace("/", "+")).resolve()
    patches = {}
    for rel, old, new in g["patch"]: patches.setdefault(rel, []).append((old, new))
    cx = browser.new_context(viewport={"width": w, "height": h}, service_workers="block")
    errors = []

    snap = json.loads((base / "index.json").read_text()) if g.get("snapshot") else None
    start = snap["entry"] if snap else "http://game.localhost/" + g["entry"]
    if snap:                                     # the same file is often asked for with a different "?v=123" on the end
        files = dict(snap["files"])
        for u, f in snap["files"].items(): files.setdefault(u.split("?")[0].split("#")[0], f)
    def replay(route):
        u = route.request.url; f = files.get(u) or files.get(u.split("#")[0]) or files.get(u.split("?")[0].split("#")[0])
        for _ in range(5):
            if f and "to" in f: f = files.get(urljoin(u, f["to"] or ""))
        if (not f or "file" not in f) and route.request.is_navigation_request(): return refuse(route)
        if not f or "file" not in f: return route.fulfill(status=204 if route.request.is_navigation_request() or route.request.method != "GET" else 404, body="")
        route.fulfill(status=f["status"], body=still(base / f["file"]), headers={"content-type": f["type"], "access-control-allow-origin": "*"})

    slow = float(os.environ.get("LAB_SLOW", 0)); chance = random.Random()      # for lab/repeat.py: random delays that must change nothing
    def refuse(route):                           # "no content" cancels a jump and leaves the game on screen
        try: stayed[0] = stayed[0] or route.request.frame == page.main_frame
        except PlaywrightError: stayed[0] = True
        route.fulfill(status=204)
    def serve(route):
        if slow: time.sleep(chance.random() * slow)
        if snap: return replay(route)
        u = urlparse(route.request.url)
        if u.hostname != "game.localhost": return refuse(route) if route.request.is_navigation_request() else route.abort()
        f = (base / unquote(u.path).lstrip("/")).resolve()
        if f.is_dir(): f = f / "index.html"
        if not f.is_relative_to(base) or ".git" in f.parts or not f.is_file(): return route.fulfill(status=404, body="")
        body = still(f); rel = str(f.relative_to(base))
        for old, new in patches.get(rel, ()): body = body.replace(old.encode(), new.encode())
        route.fulfill(status=200, body=body, content_type=MIME.get(f.suffix) or mimetypes.guess_type(f.name)[0] or "application/octet-stream")
    cx.route("**/*", serve)
    cx.add_init_script(CLOCK.replace("__SEED__", str(seed * 7919 + 17)).replace("__LAZY__", "true" if g.get("lazy") else "false").replace("__TEXT__", "true" if "__lab." in g["read"] else "false"))
    page = cx.new_page()
    page.on("pageerror", lambda e: errors.append(str(e)[:160]) if len(errors) < 5 else None)
    page.on("dialog", lambda d: d.dismiss())
    cdp = cx.new_cdp_session(page); cdp.send("Animation.enable"); cdp.send("Animation.setPlaybackRate", {"playbackRate": 0})      # fades stand still unless our clock moves them
    page.goto(start, wait_until="load", timeout=240000)      # a busy computer can need minutes to load a game that makes its own sounds
    shot = lambda: base64.b64decode(cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 75, "optimizeForSpeed": True})["data"])
    held = (frozenset(), frozenset(), w // 2, h // 2)
    def nudge():
        """Move the mouse to where it already is, so that the browser notices what is under it now."""
        try: page.mouse.move(held[2], held[3]); page.evaluate("__lab.look()")
        except PlaywrightError: pass
    reloads = in_a_row = 0
    def advance(n, last=True, read=True):
        """Move the game n ticks (last: False if no photo follows, "peek" for a photo in between). A game that reloads itself (some do on "play again") is waited for, not failed."""
        nonlocal reloads, in_a_row
        bad = []
        try:
            while True:
                r = page.evaluate("a => __lab.mine ? __lab.advance(a[0], a[1], a[2]) : null", [n, g["read"] if read else None, last])
                if not r: break                  # a new page that we have not greeted yet
                bad += r["errors"]
                if r.get("leaving"):
                    if left(): break
                elif r["stir"]: nudge()
                n = r["left"]
                if not n: in_a_row = 0; return {"score": None, **r, "errors": bad}
        except PlaywrightError as e:
            if "context was destroyed" not in str(e) and "navigat" not in str(e): raise
        reloads += 1
        in_a_row += 1
        if in_a_row > 20: raise RuntimeError("the page keeps loading itself again")      # without ever getting to play
        greet()
        return {"score": None, "errors": bad}
    stayed = [False]
    def left(limit=30.0):
        """The page has started to leave. Wait in real time until the new one is there. False if it stays after all."""
        end = time.time() + limit
        while time.time() < end and not stayed[0]:
            try:
                if not page.evaluate("__lab.mine"): return True
            except PlaywrightError: pass         # between two pages
            page.wait_for_timeout(5)
        stayed[0] = False; page.evaluate("__lab.stay()"); return False
    def greet():
        """Every new page gets the same time to load on the game's clock, however long it really took."""
        try:
            page.wait_for_load_state("load"); cdp.send("Animation.setPlaybackRate", {"playbackRate": 0}); page.evaluate("__lab.mine = true")
            for _ in range(8):
                settle()
                if page.evaluate("__lab.advance(5)").get("leaving") and left(): return      # gone again: advance() greets the next one
        except PlaywrightError as e:
            if "context was destroyed" not in str(e) and "navigat" not in str(e): raise
    busy = [0]; page.on("request", lambda r: busy.__setitem__(0, busy[0] + 1))
    for n in ("requestfinished", "requestfailed"): page.on(n, lambda r: busy.__setitem__(0, busy[0] - 1))
    def settle(limit=6.0):
        """Wait in real time until nothing is loading, so a busy computer cannot change what the game does."""
        end, calm = time.time() + limit, 0
        while calm < 5 and time.time() < end: calm = calm + 1 if page.evaluate("__lab.settled()") and busy[0] <= 0 else 0
    page.evaluate("__lab.mine = true")
    for _ in range(int(12 * g.get("load_s", 1))): settle(); advance(5)      # one game second to load, before the agent's clock starts

    stem = f"{gid}-s{seed}"; folder = Path(out) if out else None
    video = Replay(folder / f"{stem}.mp4" if folder else None, w, h)
    log = open(folder / f"{stem}.jsonl", "w") if folder else None
    if folder and record: (folder / stem).mkdir(exist_ok=True)
    state = (frozenset(), frozenset(), w // 2, h // 2); held = state
    total, f = int(seconds * FPS), 0
    program, pending, lands, last, history, between = [], None, 0, {}, [], []
    best, curve, refused, waits, crashes, tools_used = 0.0, [], [], [], [], {}

    def inputs(new):
        nonlocal held
        k0, b0, x0, y0 = held; k1, b1, x1, y1 = new
        for b in b0 - b1: page.mouse.up(button=b)
        for k in k0 - k1: page.keyboard.up(k)
        if (x0, y0) != (x1, y1): page.mouse.move(x1, y1)
        for k in k1 - k0: page.keyboard.down(k)
        for b in b1 - b0: page.mouse.down(button=b)
        if new != held:
            try:
                held = new
                for _ in range(3):
                    if not page.evaluate("__lab.refresh()"): break
                    nudge()
            except PlaywrightError: pass         # the page is reloading; advance() deals with that
        held = new

    def photo():
        if busy[0] > 0:                          # a background picture is still on its way: the photo waits, the game cannot tell
            try: settle(2); page.evaluate("__lab.look()")
            except PlaywrightError: pass             # the page is reloading; advance() deals with that
        return shot()

    while f < total:
        if pending is not None and f >= lands:
            last = {"tool": pending.tool, "ok": True, "error": None}
            if pending.tool != "skip":
                try: program = compile_action(pending, state, w, h)
                except Exception as e: last.update(ok=False, error=str(e)[:200]); refused.append(f"{pending.tool}: {e}"[:200])
            pending = None
        if pending is None:
            img = photo(); t = f / FPS
            obs = Observation(img, t, {"description": g["description"], "controls": g["controls"], "remaining_s": (total - f) / FPS,
                                       "width": w, "height": h, "fps": FPS, "grid_frames": GRID}, (between + [(t, img)])[-GRID:] if frames != "off" else [], history[-8:], last)
            seen = [hashlib.md5(j).hexdigest()[:8] for _, j in between[1 - GRID:]]; between = []
            t0 = time.perf_counter()
            try: pending = agent.step(obs, TOOLS)
            except Exception:
                from protocol import Action
                pending = Action("skip")
                if len(crashes) < 3: crashes.append(traceback.format_exc()[-600:])
            ms = (time.perf_counter() - t0) * 1000; waits.append(ms)
            lands = f + (GRID if not real_latency else GRID * max(1, -(-(int(ms // 50) + 1) // GRID)))
            tools_used[pending.tool] = tools_used.get(pending.tool, 0) + 1
            history = history[-7:] + [(t, img)]; video.add(img); note = getattr(agent, "note", "")
            if log: log.write(json.dumps({"t": t, "tool": pending.tool, "params": pending.params, "note": note, "score": best, "ms": round(ms, 1), "pic": hashlib.md5(img).hexdigest()[:8], **({"peeks": seen} if seen else {})}) + "\n")
            if folder and record: (folder / stem / f"{f:05d}.jpg").write_bytes(img)
            if live and (len(waits) % 5 == 1):
                Path(live + ".jpg").write_bytes(img)
                Path(live + ".json").write_text(json.dumps({"game": gid, "title": g["title"], "seed": seed, "t": t, "seconds": seconds, "score": best, "note": note}))
        # play the frames up to the next decision point, joining frames that share the same inputs
        run = 0; peek = frames == "on" or frames == "auto" and getattr(agent, "peeks", False)
        for i in range(GRID):
            nxt = program.pop(0) if program else state
            if nxt != state or i == 0:
                if run: advance(run * TICKS, last=False); run = 0
                state = nxt; inputs(state)
            run += 1
            if peek and i < GRID - 1: advance(run * TICKS, last="peek", read=False); run = 0; between.append((round((f + i + 1) / FPS, 3), photo()))
        r = advance(run * TICKS); f += GRID; between += [(f / FPS, photo())] if peek and pending is not None and f < lands else []
        if r["score"] is not None: best = max(best, r["score"])
        for e in r["errors"]:
            if len(errors) < 5: errors.append(e)
        if f % (FPS * 2) == 0: curve.append(best)
    video.close(); last_img = shot()
    if inspect: inspect(page)
    if folder: (folder / f"{stem}.jpg").write_bytes(last_img)
    if log: log.close()
    cx.close(); waits.sort()
    return {"game": gid, "seed": seed, "raw": best, "score": round(min(1.0, best / ((g.get("human10") or 10 * (g["human"] or 0) if seconds >= 300 else g["human"]) or 1e9)), 4), "curve": curve, "seconds": seconds,
            "decisions": len(waits), "ms_p50": round(waits[len(waits) // 2], 1), "ms_p95": round(waits[int(len(waits) * .95)], 1),
            "refused": len(refused), "refusals": refused[:3], "crashes": crashes, "reloads": reloads, "page_errors": errors[:3], "tools": tools_used}
