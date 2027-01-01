"""The general player, by what the hands do. Seven ways of playing cover 96 of 100 games (lab/genres.py counts them), so there is one general part for each:

    walk    four directions, with or without a button      side    left and right, with or without a jump or a button
    aim     four directions and a mouse                    drive   a vehicle with gas and steering
    click   click on things                                drag    drag, aim, draw, or follow the mouse
    press   one button or a few, at the right moment

A part lives in hand_<way>.py and holds a class Hand, made from skills.Wander. Where a file is missing, or a part has no answer, Wander plays as before.
It plays wherever no special skill fits. It must never know a particular game: only what the brief names and what the picture shows."""
import importlib, re
from pathlib import Path
import skills
WAYS = ("walk", "side", "aim", "drive", "click", "drag", "press")
VEHICLE = r"\b(?:cars?|trucks?|rac(?:e|es|ing|er)|roads?|tracks?|laps?|driv(?:e|es|ing)|karts?|bikes?|vehicles?|traffic|highway)\b"

def way(b):
    """What the hands do in the game of this brief: one of WAYS, or None (typing, or nothing we know)."""
    if b.types: return None
    D = set(b.dirs); four = {"left", "right", "up", "down"} <= D; side = {"left", "right"} <= D
    starts = {k for g, k in [*b.first, *b.again] if g == "key"} | set(b.start); act = [k for k in dict.fromkeys((b.act, b.fire, b.jump, *b.other)) if k and not str(k).startswith("@") and (k not in starts or k in b.both)]; point = set(b.point)
    says = [q for q in re.split(r"[.;!]", b.controls.lower()) if re.search(r"\bclick|\btap|\bpress(?:es)? the .*button", q)]
    menu = bool(says) and all(re.search(r"\bstart|\brestart|\bagain\b|\bbegin|\bmenu|\bbutton\b|\bplay\b|\bnew game|\bcontinue|\bnext\b|\bok\b|\bfocus", q) for q in says)
    if (D or act) and point <= {"click"} and (menu or not b.mouse and not b.clicks_act): point, b_mouse = set(), False      # a click that only starts the game, or starts it again, is no control
    else: b_mouse = b.mouse
    if not D and point & {"drag", "draw", "swipe"} and not b.mash: return "drag"                                # a key beside a drag only cancels or resets
    if not D and not act and not point and b.act: return "press"                                               # one key that starts the game and also plays it
    if D and (b.gas or b.has(r"\bsteer(?:s|ing)? (?:the )?(?:car|truck|bike|wheel|kart)")) and b.has(VEHICLE): return "drive"
    things = re.search(r"\bclick (?:on )?(?:a|an|any|the|two|one of the) (?!(?:\w+ ){0,2}(?:play|start|button|screen|canvas|game|mouse|page|picture|window|word|line|menu|new|again))\w+", b.controls.lower())
    if not D and "click" in point and things and not point & {"drag", "draw", "swipe"} and not re.search(r"\bclick or (?:press|tap|hit|hold)|\bor click\b(?! (?:\w+ )?(?:skip|next|ok|play|close|button))", b.controls.lower()): return "click"      # it names what to click: keys beside it are a second way
    if not D: return "press" if act or not (point or b_mouse) else "drag" if point & {"drag", "draw", "swipe"} or not point & {"click", "hold"} and not (b.has(r"\bclick|\btap\b") and not b.has(r"\bdr(?:ag|aw)|\bswip|\bsli[cd]|\baim|\bpoint|\b(?:move|slide|with) the (?:mouse|pointer|cursor)")) else "click"
    if four and (b_mouse or point) and not b.jump: return "aim"
    if b.jump or not four and side: return "side"
    return "walk"
parts = {}
def load():
    """Loads every part there is, before the first game."""
    for w in WAYS:
        if w not in parts: parts[w] = importlib.import_module(f"hand_{w}").Hand if Path(__file__).with_name(f"hand_{w}.py").exists() else skills.Wander
    return parts
def pick(a): return load().get(way(a.brief), skills.Wander)(a)
