"""Does the server of Qwen3.8-Flash-Next start on Kaggle, how long does it take, and how fast does it answer? python gpu_start_test.py

Nothing is played. It gives up after 15 minutes if the server is not up, and ends after 19 at the latest. The server's own log is always kept (server.log)."""
import base64, os, random, sys, threading, time
os.environ.setdefault("LONGEST", "19"); os.environ.setdefault("SERVER", "15")
import gpu_test as g
from gpu_test import keep, left, say, spread, table

def pictures(n, side):
    import cv2, numpy as np
    out = []
    for i in range(n):
        r = random.Random(i); im = np.full((side * 5 // 8, side, 3), (60, 90, 50), np.uint8)
        for _ in range(25): cv2.circle(im, (r.randrange(side), r.randrange(side * 5 // 8)), r.randrange(5, side // 14), tuple(r.randrange(256) for _ in range(3)), -1)
        cv2.putText(im, f"Score {137 + i}", (8, side // 16), 0, side / 700, (255, 255, 255), 2); out.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im)[1].tobytes()).decode()}})
    return out
def speed(m):
    ask = lambda pics, text, tokens, think=False: m.ask(dict(messages=[{"role": "system", "content": "You play a browser game from pictures."}, {"role": "user", "content": [*pics, {"type": "text", "text": text}]}], temperature=0, max_tokens=tokens, chat_template_kwargs={"enable_thinking": think}), 90)
    line, notes = "Answer with one line of commands such as: hold ArrowLeft 300; tap Space", "What is on the screen, and what should the player do next? Think it over, then answer in five short lines."; rows = []; p1, p4, big, big3 = pictures(1, 448), pictures(4, 448), pictures(1, 1024), pictures(3, 1024)
    x = ask(p1, "Which number stands behind the word Score? Answer with the number only.", 8); say("a question with a known answer (137):", repr(x[0]), f"in {x[1]:.2f} s"); keep("reads", x[0])
    def do(name, n, *a, **k):
        t = [ask(*a, **k) for _ in range(n) if left() > 40]; rows.append([name, *spread([s for _, s in t]), max((len(q) for q, _ in t), default=0)]); keep("speed", rows); say(*rows[-1])
    do("one line, no picture", 5, [], line, 40); do("one line, one picture of 448", 10, p1, line, 40); do("one line, four of 448", 5, p4, line, 40); do("one line, one of 1024 (as our actor asks)", 10, big, line, 40); do("thinking notes, three of 1024 (as our coach asks)", 3, big3, notes, 1500, think=True)
    stop = threading.Event(); th = threading.Thread(target=lambda: [ask(big3, notes, 1500, think=True) for _ in iter(lambda: stop.is_set() or left() < 60, True)]); th.start(); time.sleep(1); do("one line, one of 1024, while the coach thinks", 15, big, line, 40); stop.set(); th.join(60)
    say("SECONDS UNTIL AN ANSWER"); table(["question", "asked", "median", "90% under", "slowest", "longest answer, letters"], rows)

if __name__ == "__main__":
    sys.modules["gpu_test"] = g
    def guard(): time.sleep(max(1, g.LONGEST - 15)); g.end("STOPPED: the time is up")
    threading.Thread(target=guard, daemon=True).start()
    if not g.a_server(): g.end("the server is not up: nothing to measure")
    try: speed(g.Model())
    except Exception: import traceback; traceback.print_exc()
    if g.RESULTS.get("failures"): print("failed questions:", len(g.RESULTS["failures"]), g.RESULTS["failures"][:3])
    g.end("done")
