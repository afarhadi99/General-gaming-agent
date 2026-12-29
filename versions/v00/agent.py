"""Baseline agent for the Kaggle Generalist Gaming Agent competition.

Two layers:
  1. A vision-language model behind any OpenAI-compatible server (vLLM, SGLang, llama.cpp).
     It sees the previous and current frame plus the brief, and replies with one JSON action.
  2. A model-free fallback, used when there is no server, it is slow, or its reply is unusable.

Set GGA_VLM_URL (e.g. http://127.0.0.1:8000/v1) and GGA_VLM_MODEL to turn layer 1 on.
Standard library only, so it runs on Kaggle with the internet off.
"""
import base64
import json
import os
import random
import re
import time
import urllib.request

try:
    from gga.protocol import Action          # on Kaggle, or with the dataset on sys.path
except ImportError:
    from protocol import Action              # the local runner

KEY_WORDS = {
    "arrowleft": ["ArrowLeft"], "arrowright": ["ArrowRight"], "arrowup": ["ArrowUp"],
    "arrowdown": ["ArrowDown"], "space": ["Space"], "spacebar": ["Space"], "enter": ["Enter"],
    "return": ["Enter"], "escape": ["Escape"], "esc": ["Escape"], "shift": ["Shift"],
    "wasd": ["w", "a", "s", "d"],
}
ALIASES = {"left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp", "down": "ArrowDown",
           "ctrl": "Control", " ": "Space"}

SYSTEM = """You play a browser game you have never seen, in real time. The game keeps running while you think.
You get the goal, the controls, what you recently did, the previous frame and the current frame.
Reply with ONE JSON object and nothing else:
{"note": "<at most 25 words: what you learned, what to do next>", "tool": "<tool>", "params": {...}}
Coordinates x, y (and x2, y2) run from 0 to 999 across the frame, left to right and top to bottom.
Tools:
 click {x,y}   move {x,y}   drag {x,y,x2,y2}   scroll {x,y,dy}
 press_key {key,hold_ms}   hold_keys {keys,duration_ms}   wait {duration_ms}   skip {}
 sequence {steps:[{keys:[..],buttons:[..],x,y,duration_ms}, ..]}  each step is the FULL input state;
   keys not listed are released. A step may omit x,y.
Key names: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift, or a character such as a.
Prefer a sequence covering the next 1 to 2 seconds, so the game is still being played while you think.
On a menu, start screen or game-over screen, get back into play at once. If the last actions changed
nothing, try something different."""


def parse_keys(controls):
    """Pull usable key names out of the free-text controls."""
    text = controls or ""
    low = re.sub(r"arrow (left|right|up|down)", r"arrow\1", text.lower())
    keys = []
    if re.search(r"\barrows?\b|\barrow keys?\b", low):
        directions = re.findall(r"\b(left|right|up|down)\b", low)
        keys += [ALIASES[d] for d in directions] or [ALIASES[d] for d in ("left", "right", "up", "down")]
    for word in re.findall(r"[a-z]+", low):
        keys += KEY_WORDS.get(word, [])
    # Single capitals ("press R"), except the ordinary words A and I.
    keys += [c.lower() for c in re.findall(r"\b([B-HJ-Z])\b", text)]
    return list(dict.fromkeys(keys))


def norm_key(key):
    key = str(key)
    if key.lower() in ALIASES:
        return ALIASES[key.lower()]
    if len(key) == 1:
        return key.lower()
    return KEY_WORDS.get(key.lower(), [key])[0]


def clean_params(tool, params, tools, w, h):
    """Scale 0-999 coordinates to pixels, tidy values, and drop anything the live schema lacks."""
    def px(value, size):
        return max(0, min(size - 1, round(float(value) * size / 1000)))

    def tidy(src):
        out = {}
        for k, v in src.items():
            if v is None:
                continue
            if k in ("x", "x2"):
                v = px(v, w)
            elif k in ("y", "y2"):
                v = px(v, h)
            elif k == "keys":
                v = [norm_key(i) for i in v][:8]
            elif k == "key":
                v = norm_key(v)
            elif k in ("duration_ms", "hold_ms"):
                v = max(50, min(10_000, int(v)))
            elif k in ("dx", "dy"):
                v = int(v)
            out[k] = v
        if ("x" in out) != ("y" in out):     # a lone coordinate is refused
            out.pop("x", None), out.pop("y", None)
        return out

    spec = next((t for t in tools if t.name == tool), None)
    if spec is None:
        raise ValueError(f"unknown tool {tool!r}")
    if tool == "sequence":
        steps = [tidy(s) for s in params["steps"][:200]]
        if not steps:
            raise ValueError("empty sequence")
        for s in steps:
            s.setdefault("keys", [])
            s.setdefault("duration_ms", 200)
        return {"steps": steps}
    out = tidy(params)
    schema = spec.parameters or {}
    if "properties" in schema:
        out = {k: v for k, v in out.items() if k in schema["properties"]}
        missing = [k for k in schema.get("required", []) if k not in out]
        if missing:
            raise ValueError(f"{tool} is missing {missing}")
    return out


class Agent:
    def __init__(self):
        self.url = os.environ.get("GGA_VLM_URL", "").rstrip("/")
        self.model = os.environ.get("GGA_VLM_MODEL", "")
        self.timeout = float(os.environ.get("GGA_VLM_TIMEOUT_S", "8"))   # the hard limit is 90 s
        self.lead = 0.4                # seconds before a program ends to ask the model again
        self.commit = 1.5              # longest stretch of a program that is played without a new look
        self.rng = random.Random(0)
        self.last_elapsed = None
        self.retry_at = 0.0
        self.stats = {"model": 0, "fallback": 0, "errors": 0}
        self.last_error = ""
        self.new_game({})

    def new_game(self, info):
        self.keys = parse_keys(info.get("controls", ""))
        self.log = []            # recent (elapsed_s, action summary, note)
        self.busy_until = 0.0    # when the running program ends
        self.turn = 0

    def step(self, obs, tools):
        # One instance plays all games: the clock dropping back means a new one began.
        if self.last_elapsed is None or obs.elapsed_s < self.last_elapsed:
            self.new_game(obs.info)
        self.last_elapsed = obs.elapsed_s

        last = obs.last_action or {}
        if last.get("ok") is False and self.log:
            t, act, note = self.log[-1]
            self.log[-1] = (t, act, f"REFUSED: {last.get('error')}")
            self.busy_until = 0.0

        # Any reply but skip replaces the running program, so let a planned "move, then jump" play out.
        # Ask the model again shortly before the end, so its reply lands about when the program stops.
        if obs.elapsed_s < self.busy_until - (self.lead if self.url else 0):
            return Action(tool="skip", params={})

        if self.url and time.monotonic() >= self.retry_at:
            try:
                action = self.ask_model(obs, tools)
                self.stats["model"] += 1
                return action
            except (OSError, TimeoutError) as e:          # server down or slow: leave it alone briefly
                self.retry_at = time.monotonic() + 5
                self.fail(e)
            except Exception as e:                        # unusable reply: play this turn without it
                self.fail(e)
        self.stats["fallback"] += 1
        return self.fallback(obs)

    def fail(self, e):
        self.stats["errors"] += 1
        self.last_error = repr(e)[:300]

    # --- layer 1: the model -------------------------------------------------------------------

    def ask_model(self, obs, tools):
        info = obs.info
        recent = "\n".join(f"t={t:.1f}s {a} | {n}" for t, a, n in self.log[-8:]) or "(nothing yet)"
        text = (f"GOAL: {info.get('description', '')}\nCONTROLS: {info.get('controls', '')}\n"
                f"RECENT ACTIONS, oldest first:\n{recent}\n"
                f"Now t={obs.elapsed_s:.1f}s, {info.get('remaining_s', 0):.0f}s left. "
                "Frames: previous (if any), then current.")
        content = [{"type": "text", "text": text}]
        for jpeg in ([obs.history[-1][1]] if obs.history else []) + [obs.image]:
            uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
            content.append({"type": "image_url", "image_url": {"url": uri}})
        body = {"model": self.model, "temperature": 0, "max_tokens": 300,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            reply = json.load(r)["choices"][0]["message"]["content"]
        data = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
        params = clean_params(data["tool"], data.get("params") or {}, tools, info["width"], info["height"])
        summary = f"{data['tool']} {json.dumps(data.get('params') or {})}"[:160]
        self.log.append((obs.elapsed_s, summary, str(data.get("note", ""))[:200]))
        steps = params.get("steps") or [params]
        length = sum(s.get("duration_ms", s.get("hold_ms", 0)) for s in steps) / 1000
        self.busy_until = obs.elapsed_s + min(length, self.commit)
        return Action(tool=data["tool"], params=params)

    # --- layer 2: no model --------------------------------------------------------------------

    def fallback(self, obs):
        """Press start, then play varied random programs from the keys the brief names."""
        if obs.elapsed_s < self.busy_until:       # reached when the model failed near a program's end
            return Action(tool="skip", params={})
        w, h, rng = obs.info["width"], obs.info["height"], self.rng
        self.turn += 1
        # Start screens and game-over screens: try the usual ways in, now and again later.
        if self.turn <= 3 or self.turn % 12 == 0:
            steps = [{"keys": [], "buttons": ["left"], "x": w // 2, "y": h // 2, "duration_ms": 100},
                     {"keys": [], "duration_ms": 100}, {"keys": ["Space"], "duration_ms": 100},
                     {"keys": [], "duration_ms": 100}, {"keys": ["Enter"], "duration_ms": 100},
                     {"keys": [], "duration_ms": 100}]
        else:
            controls = str(obs.info.get("controls", "")).lower()
            mouse = not self.keys or re.search(r"click|mouse|drag|tap", controls)
            steps = []
            for _ in range(6):
                step = {"keys": [], "duration_ms": rng.choice([100, 200, 400])}
                if self.keys:
                    step["keys"] = rng.sample(self.keys, min(len(self.keys), rng.choice([1, 1, 2])))
                if mouse:
                    step.update(x=rng.randrange(w), y=rng.randrange(h), buttons=["left"])
                steps += [step, {"keys": [], "duration_ms": 50}]
        self.busy_until = obs.elapsed_s + sum(s["duration_ms"] for s in steps) / 1000
        self.log.append((obs.elapsed_s, "random program", ""))
        return Action(tool="sequence", params={"steps": steps})
