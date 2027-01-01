"""A few rules for the vision model, by the way a game is played. They come from comparing 84 browser games (docs/genres/), where each held for most games of its
kind. The brief decides which ones fit. Never more than MOST lines in one question."""
MOST = 12
ALWAYS = ["Never press New game, Restart, Undo, Reset, Size, Level, Sound or Pause while a game is running. After a loss start again at once.",
          "Find out early what each control does: first do nothing for a second, then tap it, then hold it for a second. If holding moves us only one step, send four or five taps in each answer.",
          "Keep to the direction or goal the brief names, and use the controls it names for playing. A click that only starts the game is no control.",
          "Stay alive first: most games pay more the longer one game lasts. If a loss costs only time, try something new instead.",
          "No point after 20 seconds means that we do the wrong thing. Change the plan, not the speed. Repeat what worked best and change one thing."]
WAYS = {
    "walk": ["What moves without our keys and looks unlike the things to collect is dangerous: keep away from it, in a curve through open space.",
             "Where there are rooms or levels with an exit, getting on brings more than fighting.",
             "Find out what the edge does before running into it: it may kill, stop us, or lead to the other side.",
             "If we cannot walk while firing, fire only when something is in line. A number like 5/8 may be the shots left."],
    "side": ["Hold the direction of the goal, usually right. Do not go back and forth.",
             "Let go of the jump key between two jumps; holding it longer often jumps higher. Never hold jump and duck together.",
             "React only to the next thing that reaches us in our line, and earlier as the game gets faster."],
    "drive": ["Hold the accelerator all the time and steer to the middle of the road. Where a crash ends the game, steering comes before speed.",
              "The same picture for two seconds with the accelerator down means we are stuck: steer towards the road, back up if needed. A rising speed number proves nothing.",
              "Look where the others come from: the brief may say from behind."],
    "aim": ["Keep firing unless holding the fire key charges a shot. Take the nearest enemy.", "Touching an enemy costs most: back away in a curve, stay out of corners.",
            "One long life beats many short ones: later enemies pay more."],
    "press": ["Press by distance or height, never by the clock, and a little early: an answer takes effect about half a second later.", "Find out whether holding does more than tapping.",
              "If nothing moves until we press, take time to look."],
    "click": ["Find the playing field and click only inside it, in the middle of cells or things. Buttons around it are not part of the game.",
              "If a click changed nothing, do not click that place again. Some moves need two clicks that belong together: first choose, then place.",
              "If the game waits for us, think before the click, and wait until the last move has played out.",
              "When a result is shown, click the button for the next round at once."],
    "drag": ["Begin the drag on our own thing or on a tile. Move in small steps, rest at the end, then let go.", "A shot often flies against the pull: let the first one show it. Then repeat the best shot and change one thing.",
             "Wait until the last shot is over before the next drag.", "Without a limit of moves, many quick moves win."]}

def ways(b):
    """How this game is played, by its brief: at most two ways, the surer first."""
    low = b.text.lower(); d = set(k for k, v in b.dirs.items() if v); key = bool(b.jump or b.fire or b.act and not str(b.act).startswith("@")); out = []
    say = lambda *w: any(q in low for q in w)
    if b.point & {"drag", "draw", "swipe"} and not d: out.append("drag")
    if d and say(" race", " car", "drive", "driving", " road", "track", "accelerat", "steer your", "lap"): out.append("drive")
    elif d and (b.jump or say("platform", "jump", "run to the right", "paddle", "catch") or d <= {"left", "right"}): out.append("side")
    elif d: out.append("walk")
    if (b.fire or b.fire_dirs or b.clicks_act and d) and say("shoot", "fire", "aim", "enem", "kill"): out.append("aim")
    if not d and key: out.append("press")
    if not d and (b.point or b.mouse) and not out: out.append("click")
    return list(dict.fromkeys(out))[:2]

def lines(b, few=False):
    """The rules for one question. few: for the fast player, who has little time to read."""
    own = [WAYS[w] for w in ways(b)]; pick = [q for i in range(4) for w in own for q in w[i:i + 1]]
    return (ALWAYS[:3] + pick[:3] if few else ALWAYS + pick)[:MOST]
