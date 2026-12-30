"""Pictures of menus, end pages and play from our own made-up games (tests/made_up), each with the right answer, for submit/gpu_test.py:

    python submit/make_pages.py [folder]        writes the pictures and pages.json (about 20 seconds)

The games themselves tell us which page they show and which keys or buttons lead on, so nobody has to judge."""
import json, os, random, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT = Path(__file__).resolve().parent.parent; GAMES = ROOT / "tests/made_up"; NAMES = {" ": "Space", "enter": "Enter", "escape": "Escape"}
ASK = """() => { const o = opt, k = v => v || []; return {page, menu: {keys: k(o.go), button: o.play || null}, over: {keys: k(o.again || o.go), button: o.retry || null}}; }"""

def answer(w):
    """Keys, and boxes in the model's units of 0 to 999, that get us on. A button of lib.js is 200 by 54 unless it says otherwise."""
    b = w["button"]; W, H = (b[3] if len(b) > 3 else 200, b[4] if len(b) > 4 else 54) if b else (0, 0)
    return dict(keys=[NAMES.get(k, k) for k in w["keys"]], boxes=[[round((b[1] - W / 2) * 1000 / 800), round((b[2] - H / 2) * 1000 / 600), round((b[1] + W / 2) * 1000 / 800), round((b[2] + H / 2) * 1000 / 600)]] if b else [])

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "runs/pages"); out.mkdir(parents=True, exist_ok=True); briefs = json.loads((GAMES / "games.json").read_text()); known = []; r = random.Random(4)
    exe = os.environ.get("CHROMIUM") or ("/opt/pw-browsers/chromium" if Path("/opt/pw-browsers/chromium").exists() else None)
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=exe)
        for name, (text, controls) in briefs.items():
            if "lib.js" not in (GAMES / f"{name}.html").read_text(): continue
            p = b.new_page(viewport={"width": 800, "height": 600}); p.goto((GAMES / f"{name}.html").as_uri()); p.wait_for_timeout(500); w = p.evaluate(ASK)
            def shot(page, **k): f = f"{name}-{page}.jpg"; p.screenshot(path=str(out / f), type="jpeg", quality=38); known.append(dict(file=f, page=page, brief=f"{text} {controls}", **k))
            shot("menu", **answer(w["menu"])); p.evaluate("begin()"); keys = r.sample(["ArrowLeft", "ArrowRight", "ArrowUp", "Space", "a", "d"], 3)
            for k in keys: p.keyboard.down(k); p.wait_for_timeout(250); p.keyboard.up(k); p.mouse.click(r.randrange(100, 700), r.randrange(150, 500))
            if "turn the page" in (GAMES / f"{name}.html").read_text(): shot("story", keys=[], boxes=[[0, 0, 999, 999]])      # its first screens are text to click through
            elif p.evaluate("page") == "play": shot("game")
            if not (w["over"]["keys"] or w["over"]["button"]): p.close(); continue          # this one never ends
            p.evaluate("if (page == 'play') { G.score = %d; end(); }" % r.randrange(3, 60)); p.wait_for_timeout(300); shot("end", **answer(w["over"])); p.close()
        b.close()
    (out / "pages.json").write_text(json.dumps(known, indent=1)); n = lambda k: sum(q["page"] == k for q in known); print(f"{len(known)} pictures: {n('menu')} menus, {n('end')} end pages, {n('story')} story, {n('game')} of play; {sum(f.stat().st_size for f in out.glob('*.jpg')) // 1000} KB in {out}")
