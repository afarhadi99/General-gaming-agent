"""The competition's agent interface, as described on its Data tab. On Kaggle the real gga.protocol is used instead."""
from dataclasses import dataclass, field

@dataclass
class Action:
    tool: str
    params: dict = field(default_factory=dict)

@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict

@dataclass
class Observation:
    image: bytes                 # JPEG of the current frame; its pixels are the action coordinates
    elapsed_s: float
    info: dict                   # description, controls, remaining_s, width, height, fps, grid_frames
    frames: list = field(default_factory=list)       # (elapsed_s, jpeg), oldest first, 50 ms apart: the last 4 at most, ending with image itself
    history: list = field(default_factory=list)      # up to 8 earlier (elapsed_s, jpeg)
    last_action: dict = field(default_factory=dict)  # tool, ok, error

FPS, GRID, TICKS = 20, 4, 3     # frames per second, frames per decision, 60 Hz ticks per frame
BUTTONS = ("left", "middle", "right")

def _spec(name, req=(), opt=()):
    return ToolSpec(name, name, {"type": "object", "properties": {k: {} for k in (*req, *opt)}, "required": list(req)})
TOOLS = [_spec("click", ("x", "y"), ("button",)), _spec("move", ("x", "y")), _spec("drag", ("x", "y", "x2", "y2"), ("hold_ms", "button")),
         _spec("scroll", ("x", "y", "dy"), ("dx",)), _spec("press_key", ("key",), ("hold_ms",)), _spec("hold_keys", ("keys", "duration_ms")),
         _spec("key_down", ("key",)), _spec("key_up", ("key",)), _spec("wait", ("duration_ms",), ("release_inputs",)),
         _spec("sequence", ("steps",)), _spec("skip")]
SPEC = {t.name: t for t in TOOLS}

def compile_action(a, state, w, h):
    """Turn an action into per-frame input states [(keys, buttons, x, y)]. Raises ValueError when it is refused."""
    if a.tool not in SPEC: raise ValueError(f"unknown tool {a.tool!r}")
    p, props = a.params or {}, SPEC[a.tool].parameters
    extra, missing = set(p) - set(props["properties"]), set(props["required"]) - set(p)
    if extra or missing: raise ValueError(f"unknown {sorted(extra)}, missing {sorted(missing)}")
    keys, btns, x, y = state
    n = lambda ms: max(1, round(float(ms) * FPS / 1000))
    def at(px, py):
        if not (0 <= px < w and 0 <= py < h): raise ValueError(f"({px}, {py}) is outside {w}x{h}")
        return px, py
    def dur(ms):
        if not 0 <= ms <= 10_000: raise ValueError("duration must be 0 to 10000 ms")
        return n(ms)
    if a.tool == "sequence":
        if not 1 <= len(p["steps"]) <= 200: raise ValueError("a sequence has 1 to 200 steps")
        out = []
        for s in p["steps"]:
            if set(s) - {"keys", "buttons", "x", "y", "duration_ms", "duration_frames"}: raise ValueError(f"unknown step field in {sorted(s)}")
            if ("x" in s) != ("y" in s): raise ValueError("x and y go together")
            if "x" in s: x, y = at(s["x"], s["y"])
            if len(s.get("keys", ())) > 8: raise ValueError("at most 8 keys")
            if set(s.get("buttons", ())) - set(BUTTONS): raise ValueError("unknown button")
            f = s["duration_frames"] if "duration_frames" in s else dur(s.get("duration_ms", 50))
            out += [(frozenset(s.get("keys", ())), frozenset(s.get("buttons", ())), x, y)] * f
        return out + [(frozenset(), frozenset(), x, y)]
    if a.tool == "click":
        x, y = at(p["x"], p["y"]); b = frozenset([p.get("button", "left")])
        return [(keys, frozenset(), x, y), (keys, b, x, y), (keys, frozenset(), x, y)]
    if a.tool == "move": return [(keys, btns, *at(p["x"], p["y"]))]
    if a.tool == "drag":
        (x, y), (x2, y2), b = at(p["x"], p["y"]), at(p["x2"], p["y2"]), frozenset([p.get("button", "left")])
        k = max(3, n(p.get("hold_ms", 200)))
        return [(keys, b, round(x + (x2 - x) * i / k), round(y + (y2 - y) * i / k)) for i in range(k + 1)] + [(keys, frozenset(), x2, y2)]
    if a.tool == "press_key": return [(frozenset([p["key"]]), btns, x, y)] * n(p.get("hold_ms", 100)) + [(frozenset(), btns, x, y)]
    if a.tool == "hold_keys": return [(frozenset(p["keys"]), btns, x, y)] * dur(p["duration_ms"]) + [(frozenset(), btns, x, y)]
    if a.tool == "key_down": return [(keys | {p["key"]}, btns, x, y)]
    if a.tool == "key_up": return [(keys - {p["key"]}, btns, x, y)]
    if a.tool == "wait": return [(frozenset(), frozenset(), x, y)] * dur(p["duration_ms"])
    raise ValueError(f"{a.tool} is not supported by this runner")
