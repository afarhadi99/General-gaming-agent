"""Plays games with a program written by hand, as if the coach of harness/model_player.py had sent it. No model is needed.

    python lab/dev/fly.py lab/dev/programs/new                          every <game>.txt in that folder
    python lab/dev/fly.py lab/dev/programs/new --games trex,snakes --seeds 10,11 --pics /tmp/pics --say
A program that uses like(x, y, w, h) names the picture its boxes were drawn on in its first line: "# picture: 6.5" is the one after 6.5 seconds of
seed 10 in which nobody plays. It is made once and kept in runs/fly/ (the small .jpg there shows what the coach sees, with its grid).
    python lab/dev/fly.py lab/dev/programs/new --look trex 6.5          makes that picture, to draw the boxes on
The coach's first answer comes after --first seconds, each later one ("keep") after --think seconds, and nobody else plays: no actor, no skill.
Only the key that starts the game is pressed every other second while the program does not play, as the actor would.
For each run: points, their share of the one-minute target, the share of the time in which the program played, games lost, and how it ended.
--harness plays another copy of harness/, for comparing. --pics saves a picture every two seconds, --say prints what the program saw and sent."""
import argparse, base64, json, os, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("programs"); ap.add_argument("--games"); ap.add_argument("--seeds", default="10"); ap.add_argument("--seconds", type=float, default=60); ap.add_argument("--first", type=float, default=5); ap.add_argument("--think", type=float, default=4); ap.add_argument("--harness", default=str(ROOT / "harness")); ap.add_argument("--pics"); ap.add_argument("--every", type=float, default=2); ap.add_argument("--say", action="store_true"); ap.add_argument("--look", nargs=2)
o = ap.parse_args(); os.environ["MODEL_URL"] = "http://pretend"; sys.path[:0] = [o.harness, str(ROOT / "lab")]
from playwright.sync_api import sync_playwright
import cv2, numpy as np
import arena, autopilot, games, model_player, skills
from agent import Agent

TOOK, CALL = [], autopilot.Autopilot.call
def timed(s, t):
    u = time.process_time()
    try: return CALL(s, t)
    finally: TOOK.append(1000 * (time.process_time() - u))
autopilot.Autopilot.call = timed

class Coach:
    """Stands in for the link to the model: answers only the coach's questions, always with the same program."""
    up, stats, times = True, dict(asked=0, answered=0, failed=0, seconds=0.0), {}
    def __init__(s, program): s.program, s.sent, s.asked, s.now = program, False, None, 0.0
    def free(s, kind): return kind == "coach" and s.asked is None
    def ask(s, kind, tag, make): s.asked = (tag, s.now + (o.think if s.sent else o.first)); return True
    def answer(s, kind):
        if kind != "coach" or s.asked is None or s.now < s.asked[1]: return None
        tag, s.asked = s.asked[0], None; text = f"SCREEN: the game\nMODE: live\nACT: wait 100\nCODE: " + ("keep" if s.sent else f"\n```\n{s.program}\n```"); s.sent = True; return tag, text

class Nobody(skills.Skill):
    """In place of the actor, who would read the page: while the program does not play, press what starts the game, every other second."""
    name = "nobody"; last, n = -9.0, 0
    def step(self):
        b = self.a.brief; t = self.eye.t; self.why = "the program is not running"; keys = [*b.start, *(k for g, k in b.again if g == "key")][:2] or ["Enter"]
        if t - self.last < 2: return None
        self.n += 1; key = keys[self.n % len(keys)]
        self.last = t; p = self.a.prog().tap(key, 100, 100); p.free = True; return p

def picture(browser, game, at):
    """(the picture, the part of it that the coach sees) after `at` seconds of seed 10 without a player."""
    d = ROOT / "runs/fly"; d.mkdir(parents=True, exist_ok=True); f = d / f"{game}-{at:g}"
    if not f.with_name(f.name + ".raw").exists():
        got = []; fly(browser, game, 'return "wait 100"', 10, at + .3, lambda t, jpeg, box: got.append((jpeg, box)) if t >= at - .01 and not got else None); jpeg, box = got[0]; f.with_name(f.name + ".raw").write_bytes(jpeg); f.with_name(f.name + ".json").write_text(json.dumps(box))
        f.with_name(f.name + ".jpg").write_bytes(base64.b64decode(model_player.show(jpeg, box)["image_url"]["url"].split(",")[1]))
    return f.with_name(f.name + ".raw").read_bytes(), json.loads(f.with_name(f.name + ".json").read_text())

def fly(browser, game, program, seed, seconds=o.seconds, watch=None, seen=None):
    link = Coach(program); model_player.Pilot.LINKS = {os.environ["MODEL_URL"]: link}; a = Agent(); a.params.update(qwen_lead="all", qwen_mouse=1); step = a.step; n = dict(all=0, flown=0, lost=0, slow=0.0); said, lines = [], []; shots = [0]
    def one(obs, tools):
        link.now = obs.elapsed_s
        if o.pics and obs.elapsed_s >= shots[0] * o.every: Path(o.pics).mkdir(parents=True, exist_ok=True); (Path(o.pics) / f"{game}-{seed}-{shots[0]:03}.jpg").write_bytes(obs.image); shots[0] += 1
        fresh = a.last_t is None
        if fresh: a.new_game(obs.info); a.last_t = obs.elapsed_s; a.skill = a.skill if a.skill.name == "model" else model_player.Model(a); a.skill.filler = Nobody(a); a.coach.watch = lambda t: None; ended = a.game_over; seen and setattr(a.pilot, 'shown', lambda: (cv2.resize(cv2.imdecode(np.frombuffer(seen[0], np.uint8), cv2.IMREAD_COLOR), (a.eye.img.shape[1], a.eye.img.shape[0]), interpolation=cv2.INTER_AREA), seen[1])); seen and setattr(a.pilot, 'canvas', lambda: seen[1]); a.game_over = lambda: (n.update(lost=n["lost"] + 1), ended())
        s = time.process_time(); r = step(obs, tools); ms = 1000 * (time.process_time() - s); on = "program:" in a.note and a.pilot.auto_on; n["all"] += 1; n["flown"] += on
        if on: n["slow"] = max(n["slow"], ms)
        p = a.pilot
        if watch: watch(obs.elapsed_s, obs.image, [float(v) for v in p.view()])
        if p.said and (not said or said[-1][1] != p.said): said.append((round(obs.elapsed_s, 1), p.said))
        if o.say:
            found = " ".join(f"{k if isinstance(k, str) else 'c'}:{len(v[1])}" + "".join(f"[{q.x:.0f},{q.y:.0f} {q.w:.0f}x{q.h:.0f} v{q.vx:.0f},{q.vy:.0f}]" for q in v[1][:4]) for k, v in p.auto.past.items()) if p.auto else ""
            me = f"me {p.auto.mine[1].x:.0f},{p.auto.mine[1].y:.0f}" if p.auto and getattr(p.auto, "mine", None) else ""; print(f"{obs.elapsed_s:5.1f} {a.note[:70]:70} {found} {me}")
        return r
    a.step = one; r = arena.play(browser, game, a, seconds, seed); return r, n, said

if __name__ == "__main__":
    G = games.load(); files = {f.stem: f for f in sorted(Path(o.programs).glob("*.txt"))}; total = []
    with sync_playwright() as pw:
        b = arena.launch(pw)
        if o.look: print(picture(b, o.look[0], float(o.look[1]))[1], ROOT / "runs/fly" / f"{o.look[0]}-{float(o.look[1]):g}.jpg"); sys.exit()
        for g in o.games.split(",") if o.games else files:
            for seed in map(int, o.seeds.split(",")):
                text = files[g].read_text().strip("\n"); m = re.match(r"# picture: ([\d.]+)\n", text); TOOK.clear(); r, n, said = fly(b, g, text[m.end():] if m else text, seed, seen=picture(b, g, float(m[1])) if m else None); share = min(1, r["raw"] / (G[g]["human"] or 1e9)); total.append(share)
                print(f"{g:20} s{seed} {r['raw']:<9g} {share:.2f}  played {100 * n['flown'] / n['all']:.0f}% of the time, lost {n['lost']}, a call took {sorted(TOOK)[len(TOOK) // 2] if TOOK else 0:.0f} ms, at most {max(TOOK[3:], default=0):.0f} (the first {max(TOOK[:3], default=0):.0f}), a whole reply at most {n['slow']:.0f}  {said[-4:]} {r['crashes'] or ''}", flush=True)
        b.close()
    print(f"MEAN {sum(total) / len(total):.3f}")
