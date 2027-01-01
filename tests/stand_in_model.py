"""A pretend model server, to test harness/model_player.py on a computer without a GPU. It answers in the same format and about as slowly
as the real one, and it can be made to fail. Its commands are random, so scores made with it say nothing about the model.

    python tests/stand_in_model.py [port] [share of answers that go wrong] [seconds until it is ready] [coach's seconds]
    MODEL_URL=http://127.0.0.1:8001 python lab/evaluate.py ...
"""
import base64, json, random, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROGRAMS = ["```python\nn = 1 if first else n + 1\nif n % 10 < 5: return 'hold ArrowLeft'\nreturn 'hold ArrowRight+Space'\n```", "```\na = moving()\nif not a: return ''\nreturn f'click {a[0].x} {a[0].y}'\n```", "```\nimport os\nreturn 'tap Space'\n```", "```\nif t > 2: return find('red')[50].x\nreturn 'tap Space'\n```", "none", "keep"]

class Pretend:
    def __init__(self, bad=.1, ready=0.0, coach=10.0, actor=(.25, .5), turns=.3, seed=0, form="", page=""): self.form, self.page = form, page; self.bad, self.ready, self.coach, self.actor, self.turns = bad, time.time() + ready, coach, actor, turns; self.rng = random.Random(seed); self.last = {}; self.seen, self.faults, self.errors, self.lock = {"act": 0, "coach": 0, "brief": 0, "page": 0, "choice": 0}, {}, [], threading.Lock()
    def line(self):
        r = self.rng; x, y = r.randint(50, 950), r.randint(50, 950); arrow = r.choice(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"])
        return r.choice([f"click {x} {y}", f"hold {arrow} 400; hold {arrow}+Space 200; hold {arrow}", f"tap {arrow} 2", f"hold {arrow}+mouse {x} {y}", f"drag {x} {y} {y} {x}", f"move {x} {y}; wait 300", "tap Space; tap Enter"])
    def answer(self, body):
        """(status, text) for one question, after a delay. Also checks that the question is one the real server would accept."""
        with self.lock:
            text = json.dumps(body["messages"][0]); kind = next((k for k, w in {"coach": "You coach", "brief": "You prepare a program", "page": "You see one picture", "choice": "You choose one option"}.items() if w in text), "act"); self.seen[kind] += 1; self.last[kind] = body; pics = [p for p in body["messages"][-1]["content"] if p["type"] == "image_url"]
            if (not pics) != (kind == "brief") and kind != "choice" or any(not base64.b64decode(p["image_url"]["url"].split(",", 1)[1]).startswith(b"\xff\xd8") for p in pics) or not body.get("max_tokens") or not body.get("model"): self.errors.append(f"bad {kind} question")
            wait = self.rng.uniform(*self.actor) if kind != "coach" else self.coach * self.rng.uniform(.7, 1.3); fault = self.rng.choice(["error", "junk", "empty", "slow", "cut"]) if self.rng.random() < self.bad else None; line = self.line(); code = self.rng.choice(PROGRAMS); turns = self.rng.random() < self.turns
            if fault: self.faults[fault] = self.faults.get(fault, 0) + 1
        time.sleep(wait * (6 if fault == "slow" else 1))
        if fault == "error": return 500, ""
        if fault in ("junk", "empty"): return 200, "I am sorry, I cannot see a game here." if fault == "junk" else ""
        if kind == "act": return 200, line
        if kind == "choice": return 200, random.choice(re.findall(r"(?m)^- (.*?)(?=: |$)", body["messages"][-1]["content"][-1]["text"]))
        if kind == "brief": return 200, self.form or f"SKILL: {self.rng.choice(['maze', 'platform', 'none', 'nonsense'])}\nSECOND: shooter\nMOVE: left=ArrowLeft right=ArrowRight\nJUMP: Space\nFIRE: none\nSTART: Enter\nAGAIN: none\nLEAVE: p\nGOOD: none\nBAD: none"
        if kind == "page": return 200, self.page or self.rng.choice(["PAGE: game\nPRESS: none", "PAGE: menu\nPRESS: tap Enter", "PAGE: end\nPRESS: click 500 600"])
        notes = f"SCREEN: a pretend screen\nSCORE: {self.seen['act']}\nLEARNED: nothing real\nPLAN: keep trying\nMODE: {'turns' if turns else 'live'}\nACT: {line}\nCODE: {code}"; return 200, "<think>let me see" if fault == "cut" else "<think>hm</think>" + notes

def serve(port, pretend):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, status, d):
            b = json.dumps(d).encode(); self.send_response(status); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self): self.reply(200 if time.time() > pretend.ready else 503, {"data": [{"id": "pretend"}]})
        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); status, text = pretend.answer(q); more = {"logprobs": {"content": [{"token": w, "logprob": -random.random() / 2} for w in text.split()]}} if q.get("logprobs") else {}
            try: self.reply(status, {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop", **more}]} if status == 200 else {"error": "pretend failure"})
            except OSError: pass                                      # the player gave up on this answer
    s = ThreadingHTTPServer(("127.0.0.1", port), H); s.daemon_threads = True; threading.Thread(target=s.serve_forever, daemon=True).start(); return s

if __name__ == "__main__":
    n = [float(a) for a in sys.argv[1:]] + [None] * 4; p = Pretend(.1 if n[1] is None else n[1], n[2] or 0, 10 if n[3] is None else n[3]); serve(int(n[0] or 8001), p); print("pretending to be a model", flush=True)
    while True: time.sleep(30); print(p.seen, p.faults, p.errors[:3], flush=True)
