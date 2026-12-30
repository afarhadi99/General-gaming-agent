"""Holds one of the models that the organisers recommend and answers over HTTP: python decision_server.py <which> <port>

  drex            Drex Max by Nace.AI: a question with up to 255 options in, a probability for each option out. About 49 GB
  drex-8bit       the same in about 26 GB
  gemma-12b       Gemma 4 12B, unpacked: about 24 GB          gemma-31b       Gemma 4 31B, unpacked: about 62 GB
  gemma-31b-4bit  Gemma 4 31B left in 4 bits: about 23 GB
  add --pretend   no model at all: answers at random after a realistic delay, for tests on any computer

Each model is a program of its own, so that one that fails cannot take the other, or the player, with it. It answers 503 until it is ready.
  POST /choose                {state, instructions, options: {name: description or null}, images: [jpeg in base64]} -> {probabilities: {name: p}}
  POST /v1/chat/completions   the OpenAI chat format, so harness/model_player.py and harness/adviser.py can talk to Gemma
How to load them follows the organisers' starter notebooks (martynaplomecka on Kaggle). Drex Max is under the Nace.AI Open RAIL-M licence."""
import base64, io, json, os, random, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input")); START = time.time(); PIECE = 64 * 2 ** 20
def say(*a): print(f"[{time.time() - START:5.0f} s]", *a, flush=True)
def find(pattern):
    got = sorted(INPUT.rglob(pattern), key=lambda p: (len(p.parts), str(p))); assert got, f"{pattern} is not attached"; return got[0].parent
def read_ahead(folder):
    """The input folder is slow for one reader and fast for many: read all weights once in 16 streams, so that loading finds them in memory."""
    from concurrent.futures import ThreadPoolExecutor
    def read(job):
        with open(job[0], "rb", buffering=0) as f: f.seek(job[1]); f.read(PIECE)
    jobs = [(f, o) for f in sorted(Path(folder).glob("*.safetensors")) for o in range(0, f.stat().st_size, PIECE)]; ex = ThreadPoolExecutor(16); return ex.map(read, jobs)
def picture(b): from PIL import Image; return Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")

class Drex:
    def __init__(s, which):
        w = find("readout.safetensors"); reading = read_ahead(w); sys.path.insert(0, str(w / "code"))
        from drex_max.model import DecisionModel
        list(reading); say("weights read"); s.m = DecisionModel(w, max_image_pixels=768 * 768, load_in_8bit="8bit" in which)
    def choose(s, state, instructions, options, images):
        q = {"type": "choice", "instructions": instructions, "criteria": options}; row = {"state": state, "question": q, **({"images": [picture(b) for b in images]} if images else {})}; return dict(zip(options, s.m.predict([row])[0]))

class Gemma:
    def __init__(s, which):
        size = "12b" if "12b" in which else "31b"; w = find(f"gemma-4-{size}-it-qat-w4a16-ct/*/config.json"); reading = read_ahead(w)
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
        s.torch = torch; s.p = AutoProcessor.from_pretrained(w); c = AutoConfig.from_pretrained(w); list(reading); say("weights read"); c.quantization_config["dequantize"] = "4bit" not in which
        s.m = AutoModelForImageTextToText.from_pretrained(w, config=c, dtype=torch.bfloat16, device_map="cuda"); s.m.eval()
        if "4bit" not in which:
            from compressed_tensors.offload import remove_dispatch
            remove_dispatch(s.m)                                                    # a left-over wrapper on every layer that slows each word down
    def chat(s, messages, limit, warmth):
        images, out = [], []
        for m in messages:
            parts = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]; new = []
            for p in parts:
                if p["type"] == "image_url": images.append(picture(p["image_url"]["url"].split(",", 1)[1])); new.append({"type": "image"})
                else: new.append({"type": "text", "text": p["text"]})
            out.append({"role": m["role"], "content": new})
        x = s.p(text=s.p.apply_chat_template(out, add_generation_prompt=True), images=images or None, return_tensors="pt").to(s.m.device); n = x["input_ids"].shape[1]
        with s.torch.inference_mode(): y = s.m.generate(**x, max_new_tokens=int(limit), do_sample=False, prompt_lookup_num_tokens=20)
        return s.p.decode(y[0, n:], skip_special_tokens=True).strip()

class Pretend:
    """Answers in the right form after about the right time. A line "right answer: x" in PRETEND_KNOWS makes it favour x, to test what follows from good answers."""
    def __init__(s, which): s.r = random.Random(1); s.knows = os.environ.get("PRETEND_KNOWS", ""); s.fast = float(os.environ.get("PRETEND_SPEED", 1)); time.sleep(float(os.environ.get("PRETEND_LOAD", 2)))
    def choose(s, state, instructions, options, images):
        time.sleep((.08 + .004 * len(options) + .06 * bool(images)) / s.fast); w = [s.r.random() ** 6 + (3 if k == s.knows else 0) for k in options]; return {k: v / sum(w) for k, v in zip(options, w)}
    def chat(s, messages, limit, warmth):
        time.sleep(min(limit, 60) * .03 / s.fast); text = str(messages[0])
        return "SKILL: none\nSECOND: none\nMOVE: none\nJUMP: none\nFIRE: none\nSTART: none\nAGAIN: none\nLEAVE: none\nGOOD: none\nBAD: none" if "prepare a program" in text else "PAGE: menu\nPRESS: tap Enter" if "one picture" in text else "tap Space"

def serve(which, port, pretend=False):
    state = {"model": None, "start_s": None}; lock = threading.Lock()
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, code, d):
            b = json.dumps(d).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self): self.reply(200 if state["model"] else 503, {"data": [{"id": which}], "start_s": state["start_s"]})
        def do_POST(self):
            try:
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); t = time.time(); m = state["model"]
                if not m: return self.reply(503, {"error": "still loading"})
                with lock:                                                          # one at a time: two at once would only make both slow
                    inside = time.time()
                    if self.path == "/choose": d = {"probabilities": m.choose(q.get("state", ""), q.get("instructions", ""), q["options"], q.get("images", []))}
                    else: d = {"choices": [{"message": {"role": "assistant", "content": m.chat(q["messages"], q.get("max_tokens", 100), q.get("temperature", 0))}, "finish_reason": "stop"}]}
                self.reply(200, {**d, "seconds": round(time.time() - inside, 3), "waited": round(inside - t, 3)})
            except OSError: pass                                                    # nobody is waiting for this answer any more
            except Exception as e: say("failed:", traceback.format_exc()[-800:]); self.reply(500, {"error": f"{type(e).__name__}: {e}"[:200]})
    s = ThreadingHTTPServer(("127.0.0.1", port), H); s.daemon_threads = True; threading.Thread(target=s.serve_forever, daemon=True).start(); say("loading", which)
    m = (Pretend if pretend else Drex if which.startswith("drex") else Gemma)(which)
    if hasattr(m, "choose"): m.choose("A test.", "Pick one.", {"yes": None, "no": None}, [])       # the first call is slow: not in a game
    if hasattr(m, "chat"): m.chat([{"role": "user", "content": "Say ok."}], 4, 0)
    state.update(model=m, start_s=round(time.time() - START, 1)); say(which, "is ready"); return s

if __name__ == "__main__":
    a = [q for q in sys.argv[1:] if not q.startswith("--")]
    try: serve(a[0], int(a[1]), "--pretend" in sys.argv)
    except Exception: say("could not load:", traceback.format_exc()[-2500:]); os._exit(1)
    while True: time.sleep(3600)
