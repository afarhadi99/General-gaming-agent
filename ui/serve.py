"""The monitoring page with live game screens:   python ui/serve.py   then open http://localhost:8080"""
import json, re, subprocess, sys, threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import REQUESTS, ROOT, state
busy = threading.Lock()
def run_queue():
    with busy: subprocess.run([sys.executable, str(ROOT / "lab/loop.py"), "queue"], cwd=ROOT)
class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=str(ROOT), **k)
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/": self.path = "/ui/index.html"
        elif path == "/api/state":
            b = json.dumps(state()).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Cache-Control", "no-store")
            self.end_headers(); return self.wfile.write(b)
        elif path.startswith("/v/"): self.path = "/runs/export" + path
        elif not path.startswith("/runs/"): return self.send_error(404)
        return super().do_GET()
    def do_POST(self): self.change()
    def do_DELETE(self): self.change()
    def change(self):
        # JSON only and same-origin only, so no other website can queue a download through your browser
        if self.path != "/api/requests" or self.headers.get("Content-Type") != "application/json" or self.headers.get("Origin", "").split("//")[-1] != self.headers.get("Host"): return self.send_error(403)
        b = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 5000))); rid = str(b.pop("id", ""))
        if not re.fullmatch(r"r[a-z0-9]{4,20}", rid): return self.send_error(400)
        r = json.loads(REQUESTS.read_text()) if REQUESTS.exists() else {}
        if self.command == "DELETE": r.pop(rid, None)
        else: r[rid] = {k: str(b.get(k, ""))[:400] for k in ("url",)} | {"state": "waiting", "at": float(b.get("at", 0))}
        REQUESTS.write_text(json.dumps(r, indent=1)); threading.Thread(target=run_queue, daemon=True).start(); self.send_response(204); self.end_headers()
    def log_message(self, *a): pass
if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    print(f"http://localhost:{port}"); ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
