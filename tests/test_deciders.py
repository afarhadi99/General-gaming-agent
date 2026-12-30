"""Checks of the line to the decision model, against small servers that pretend to be one: python tests/test_deciders.py (about 15 seconds)"""
import json, os, socket, subprocess, sys, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "harness"))
from deciders import LIMITS, Deciders
OPTIONS = {"menu": "a page with buttons", "playing": None}

def server(reply, delay=0.0):
    """reply(question) gives the text to send back. Returns the server and the questions it got."""
    seen = []
    class H(BaseHTTPRequestHandler):
        def send(self, text): self.send_response(200); self.end_headers(); self.wfile.write(text.encode())
        def do_GET(self): self.send("{}")
        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if q["state"] == "A test.": return self.send(sure(q))           # the warm-up is no question of ours
            seen.append(q); time.sleep(delay)
            try: self.send(reply(q))
            except OSError: pass
        def log_message(self, *a): pass
    h = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=h.serve_forever, daemon=True).start(); return h, seen
sure = lambda q: json.dumps({"probabilities": {"menu": .9, "playing": .1}})

def until(f, seconds=8):
    end = time.time() + seconds
    while time.time() < end:
        if f(): return True
        time.sleep(.02)
    return False

class T(unittest.TestCase):
    def start(self, reply=sure, delay=0.0, limits=None):
        h, self.seen = server(reply, delay); self.addCleanup(h.server_close); self.addCleanup(h.shutdown)
        d = Deciders(f"http://127.0.0.1:{h.server_address[1]}", limits); self.assertTrue(until(lambda: d.up)); return d
    def settled(self, d, name="page"): self.assertTrue(until(lambda: not d.lines[name].busy))
    def test_without_an_address_nothing_happens(self):
        self.assertIsNone(os.environ.get("CHOOSE_URL")); d = Deciders(); self.assertFalse(d.ask("page", "", "", OPTIONS)); self.assertEqual(d.better("page", "ours"), "ours")
    def test_sure_and_fresh_is_used_once(self):
        d = self.start(limits={"page": (.8, 5)}); self.assertTrue(d.ask("page", "s", "i", OPTIONS, lambda: b"jpeg")); self.settled(d)
        self.assertEqual(d.better("page", "playing"), "menu"); self.assertEqual(d.better("page", "playing"), "playing")
        self.assertEqual((self.seen[0]["options"], self.seen[0]["images"]), (OPTIONS, ["anBlZw=="]))
    def test_unsure_old_or_unmeasured_is_not(self):
        for limits, delay in (({"page": (.95, 5)}, 0), ({"page": (.5, .2)}, .4), ({"page": None}, 0), ({}, 0)):
            d = self.start(limits=limits, delay=delay); d.ask("page", "", "", OPTIONS); self.settled(d); self.assertEqual(d.better("page", "ours"), "ours", limits); self.assertEqual(d.stats["answered"], 1)
    def test_asking_never_waits_and_lines_are_apart(self):
        d = self.start(delay=.6); t = time.perf_counter(); self.assertTrue(d.ask("page", "", "", OPTIONS)); self.assertFalse(d.ask("page", "", "", OPTIONS)); self.assertTrue(d.ask("act", "", "", OPTIONS))
        self.assertIsNone(d.answer("page")); self.assertLess(time.perf_counter() - t, .1); self.settled(d); self.settled(d, "act"); self.assertGreater(d.answer("act")[2], .5)
    def test_a_new_game_forgets(self):
        """Both an answer that is there and one that is still on its way."""
        d = self.start(delay=.3); d.ask("page", "", "", OPTIONS); d.new_game(); self.settled(d); self.assertIsNone(d.answer("page"))
        d.ask("page", "", "", OPTIONS); self.settled(d); d.new_game(); self.assertIsNone(d.answer("page"))
    def test_nonsense_is_a_failure_and_three_stop_it(self):
        bad = iter(["not json", '{"probabilities": {"hack": 1.0}}', '{"probabilities": {"menu": NaN}}'])
        d = self.start(lambda q: next(bad), limits={"page": (0, 9)})
        for i in range(3): self.assertTrue(d.ask("page", "", "", OPTIONS)); self.settled(d); self.assertEqual(d.better("page", "ours"), "ours")
        self.assertEqual(d.stats["failed"], 3); self.assertFalse(d.ask("page", "", "", OPTIONS))
    def test_with_the_real_server_program(self):
        """submit/decision_server.py with a pretend model: not asked while it loads, answered afterwards."""
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
        p = subprocess.Popen([sys.executable, str(ROOT / "submit/decision_server.py"), "drex", str(port), "--pretend"], env={**os.environ, "PRETEND_LOAD": "2"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            d = Deciders(f"http://127.0.0.1:{port}"); self.assertFalse(d.ask("page", "s", "i", OPTIONS)); self.assertTrue(until(lambda: d.up, 20)); self.assertTrue(d.ask("page", "s", "i", OPTIONS)); self.settled(d)
            o, chance, age = d.answer("page"); self.assertIn(o, OPTIONS); self.assertTrue(0 < chance <= 1 and age < 10)
        finally: p.terminate(); p.wait()
    def test_limits_were_measured(self):
        """From a run of submit/gpu_choice_test.py on the real card: pages were always right from .70 on, the
        skill for a brief nine times in ten (as a first choice; after a failed one it is not measured). What is None has not been measured in play."""
        self.assertEqual(LIMITS, {"skill": (.70, 300.0), "page": (.70, 1.0), "act": None})

if __name__ == "__main__": unittest.main()
