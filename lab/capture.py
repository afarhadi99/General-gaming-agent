"""Saves a private, offline copy of a web game from its live page, so it can be replayed thousands of times without
touching the site again.

The page is opened once in a normal browser. Everything it loads is written to games/files/<name>/, we press the obvious
buttons and keys so that later parts load too, and if the game sits in a frame (as on most game sites) we keep that frame.
"""
import hashlib, ipaddress, json, os, re, socket, sys, time
from pathlib import Path
from urllib.parse import urlparse
from playwright.sync_api import Error, sync_playwright
MAX_MB, MAX_FILES = 200, 3000
class Blocked(Exception): pass

def public(host, cache={}):
    """True unless the name points into a private network: a link must not become a way to read this machine or its neighbours."""
    if host in cache: return cache[host]
    try: ips = {ipaddress.ip_address(host.strip("[]"))}
    except ValueError:
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")) or "." not in host: ips = {ipaddress.ip_address("127.0.0.1")}
        else:
            try: ips = {ipaddress.ip_address(a[4][0]) for a in socket.getaddrinfo(host, None)}
            except OSError: ips = set()              # behind a proxy names do not resolve here; the proxy applies its own rules
    cache[host] = all(i.is_global for i in ips); return cache[host]

PLAY = r"^\W*(run game|play( now| game| online)?|start( game)?|new game|launch|begin|continue|accept( all)?|agree|got it|ok|close|skip)\W*$"
CLICK = """re => { const r = new RegExp(re, 'i'); const e = [...document.querySelectorAll('button,a,input[type=button],input[type=submit],[role=button],div,span')].filter(x => x.offsetWidth && x.children.length < 3 && r.test((x.innerText || x.value || x.getAttribute('aria-label') || '').trim()))
  .filter(x => { const a = x.closest('a[href]'); return !a || /^(#|javascript:)/i.test(a.getAttribute('href')) || a.host === location.host; })[0]; if (!e) return null; e.click(); return (e.innerText || e.value || 'button').trim().slice(0, 40); }"""

def capture(url, out, allow_local=False, seconds=16):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); url = url if "://" in url else "https://" + url
    if urlparse(url).scheme not in ("http", "https"): raise Blocked("Only web links work.")
    ok = lambda h: allow_local or public(h or ""); index, size, refused = {}, [0], []
    if not ok(urlparse(url).hostname): raise Blocked("That address is inside a private network.")
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"); exe = os.environ.get("CHROMIUM") or ("/opt/pw-browsers/chromium" if Path("/opt/pw-browsers/chromium").exists() else None)
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=exe, proxy={"server": proxy, "bypass": "localhost,127.0.0.1"} if proxy else None, args=["--mute-audio", "--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--autoplay-policy=no-user-gesture-required"])
        cx = b.new_context(viewport={"width": 1100, "height": 720}, service_workers="block", accept_downloads=False)
        cx.route("**/*", lambda r: r.continue_() if urlparse(r.request.url).scheme in ("data", "blob") or ok(urlparse(r.request.url).hostname) else r.abort())
        page = cx.new_page(); page.on("dialog", lambda d: d.dismiss()); todo = []
        page.on("response", lambda r: todo.append(r)); cx.on("page", lambda p: p.close() if p != page else None); page.on("requestfailed", lambda r: refused.append((r.url, r.failure or "")))
        def drain():
            for r in todo[:]:
                todo.remove(r)
                if r.request.method != "GET" or r.url.startswith(("data:", "blob:")) or r.url in index or len(index) >= MAX_FILES or size[0] > MAX_MB * 1e6: continue
                try:
                    if 300 <= r.status < 400: index[r.url] = {"to": r.header_value("location")}; continue
                    body = r.body()
                except Error: continue
                n = hashlib.sha1(r.url.encode()).hexdigest()[:20]; (out / n).write_bytes(body); size[0] += len(body); index[r.url] = {"file": n, "status": r.status, "type": (r.header_value("content-type") or "application/octet-stream")}
        try: first = page.goto(url, wait_until="domcontentloaded", timeout=30000)
        except Error as e:
            b.close(); m = str(e); host = urlparse(url).hostname
            raise Blocked(f"HOST:{host}" if re.search(r"TUNNEL|PROXY|403", m) else f"{host} did not answer. Check the link." if re.search(r"NAME_NOT|REFUSED|TIMED|Timeout", m) else "The page would not open.")
        if first and first.status >= 400: b.close(); raise Blocked(f"HOST:{urlparse(url).hostname}" if first.status == 403 and proxy and "x-deny-reason" in first.headers else f"The page answered with error {first.status}.")
        end = time.time() + seconds; keys = ["Enter", "Space", "ArrowRight", "ArrowUp"]; i = 0
        while time.time() < end:
            page.wait_for_timeout(900); drain()
            for f in page.frames[:12]:
                try: f.evaluate(CLICK, PLAY)
                except Error: pass
            game = pick(page)
            if i > 4:
                try:
                    if game != page.main_frame: bx = game.frame_element().bounding_box() or {"x": 0, "y": 0, "width": 1100, "height": 720}; page.mouse.click(bx["x"] + bx["width"] / 2, bx["y"] + bx["height"] / 2)
                    else: page.mouse.click(550, 360)
                    page.keyboard.press(keys[i % 4])
                except Error: pass
            i += 1
        try: page.wait_for_load_state("networkidle", timeout=4000)
        except Error: pass
        drain(); game = pick(page); entry = game.url; info = {"title": "", "text": "", "canvas": 0}
        try: info = game.evaluate("({title: document.title, text: (document.body?.innerText || '').slice(0, 3000), canvas: document.querySelectorAll('canvas').length})")
        except Error: pass
        about = page.evaluate("({title: document.title, text: (document.body?.innerText || '').slice(0, 6000), about: document.querySelector('meta[name=description],meta[property=\"og:description\"]')?.content || ''})"); b.close()
    if entry not in index and entry.split("#")[0] not in index: raise Blocked("The game loads in a way we can't save.")
    (out / "index.json").write_text(json.dumps({"entry": entry, "from": url, "files": index})); hosts = sorted({urlparse(u).hostname for u, f in refused if u.startswith("http") and "ABORTED" not in f})
    return {"entry": entry, "title": about["title"] or info["title"], "about": about["about"], "text": about["text"] + "\n" + info["text"], "mb": round(size[0] / 1e6, 1), "files": len(index), "missing": hosts[:5]}

def pick(page):
    """The frame the game is in: the one with the biggest canvas, or else the biggest embedded frame that looks like a game."""
    best = (0, page.main_frame)
    for f in page.frames:
        try: a = f.evaluate("() => { const c = [...document.querySelectorAll('canvas')].map(x => { const r = x.getBoundingClientRect(); return r.width * r.height; }); return [Math.max(0, ...c), innerWidth * innerHeight]; }")
        except Error: continue
        s = a[0] + (a[1] * .3 if f != page.main_frame and re.search(r"game|play|html|embed", f.url, re.I) else 0)
        if s > best[0] * 1.05 and s > 40000: best = (s, f)
    return best[1]
if __name__ == "__main__": print(json.dumps({k: v for k, v in capture(sys.argv[1], sys.argv[2], "--allow-local" in sys.argv).items() if k != "text"}, indent=1))
