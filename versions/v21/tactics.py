"""A few rules for the vision model, by the way a game is played. They come from comparing 84 browser games (docs/genres/), where each held for most games of its
kind. The brief decides which ones fit. Never more than MOST lines in one question.

Two versions, chosen by the switch qwen_tactics in params.json: 1 tells the rules for the controls (ways, lines), 2 those for the kind of game, a platformer or a card
game, and one line for the time left (genres, hint, clock). Where the kind is unsure, 2 falls back on the rules for the controls."""
import json, math, re
from pathlib import Path
import kinds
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

# ---- rules for each kind of game, version 2 ------------------------------------------------------------------------------------------------
# kind: (its name, for the coach, for the player, for the last two minutes if the general advice does not fit). The most useful line first, because only the first ones
# are told when a brief may be two kinds. Comments: "n of m" = held in n of the m games of this kind in docs/genres/games.json; "general" = general knowledge, not compared.
GENRES = {
    "platform": ("platform game", [                                          # one way until blocked 4 of 5; blocked 3 of 5; jump key 2 of 5 (the two Marios); nothing left 2 of 5; landing general
        "Hold the direction of the goal, usually right, and add the jump on top of it. Do not go back and forth.",
        "Walking but not moving for half a second means a step or wall: jump with a long hold, still holding the direction. If that fails twice, take a run-up or another way.",
        "See whether holding jump longer jumps higher, and let go of it between two jumps, or the second one may not happen.",
        "Jump over enemies. Land on them only if the brief says that this beats them. If a fall only costs time, hurry instead of waiting.",
        "Places where we have taken everything bring nothing more: head for prizes still in sight, doors and parts not yet seen."], [
        "Keep the goal's direction held and add jump about one step before an edge, a step or an enemy.", "Long hold for a wide gap or a high step, short tap for a small one. Let go of jump before the next one.", "No progress: jump and keep the direction held."], ""),
    "run": ("running game: the way comes to us", [                            # only the next obstacle in our line 5 of 5; gets harder 5 of 5; longer hold 2 of 5; lanes 1 of 5; the rest general
        "By default do nothing. One jump, duck or change of lane for each obstacle that is in our line, when it is close.",
        "The game gets faster, and a command works half a second late: act earlier and earlier, and tell the player at what distance.",
        "What blocks the whole way must be jumped or ducked, what blocks one lane is passed by one tap to a free lane.",
        "If a longer hold jumps higher, hold long for wide gaps and tap for small things. Never hold jump and duck together.",
        "Coins only when our lane stays free. After a crash start again at once: the best run counts."], [
        "Look one second ahead in our own line. Nothing there: do nothing (wait 200).", "Act once for each obstacle, early rather than late. In the air nothing can be corrected.", "Choose the lane or side that is free for longest, not the one with coins."], ""),
    "flap": ("flying through gaps", [                                         # by height 4 of 5; tap lifts or turns 3 of 5 and hold lifts 2 of 5; menu by mouse, play by key 2 of 5; first seconds 2 of 5
        "In the first seconds find out: does one tap lift us by a fixed step, does holding lift us, or does a tap turn gravity over?",
        "Press by height, never by the clock: tap when we sink below the lower third of the next gap. Before the first gap stay at middle height.",
        "If holding lifts, use short holds of 100 to 200 ms and let go before the height is reached, because we go on rising.",
        "Write CODE for this: find our figure and the next gap, and tap when we are below the gap's middle by a margin. Correct the margin after each crash: hit the top, press later; hit the bottom, earlier.",
        "If nothing comes nearer while we wait, take time and pass at the right moment."], [
        "Compare our height with the next gap: below its lower third tap once, above it do nothing.", "Never tap twice at once unless we are far too low. Falling gets faster, so press a little early.", "Only the nearest gap counts until we are through it."], ""),
    "maze": ("maze", [                                                       # enemies 1 of 2, presses 1 of 2, both general too; the rest general
        "See whether one press is one step (then send many taps) or whether we run on until a wall (then press the next turn before the crossing).",
        "Plan along open corridors, never through walls: go to the nearest thing not yet collected and clear one area completely before the next.",
        "What moves by itself is an enemy until proven otherwise: never enter its corridor, turn off at the crossing before it, keep out of dead ends.",
        "If a special item makes enemies weak, take it when they are close, and chase them only until they change back.",
        "If an exit counts, go for it. Without enemies follow one wall, and note dead ends in LEARNED."], [
        "Go along the corridor with the nearest items left. Give the next turn early.", "An enemy in our corridor: turn round or off at once.", "A press that changed nothing was a wall: take a way across, not the same key."], ""),
    "fixed": ("shooter along one line", [                                     # fire held or automatic 4 of 4; line up 4 of 4; far edge 3 of 4; sidestep 4 of 4; gets harder 4 of 4; drops general
        "Keep the fire key held all the time and move with the other keys, unless shots are counted, or holding fires only once: then tap it quickly.",
        "Shots fly one way: stay at the edge opposite to where enemies come from, in line with the nearest one.",
        "Leave the line only for a shot or an enemy that comes straight at us, one width to the side, and come back. Stay out of the corners.",
        "Living long pays more than single kills: later waves bring more. An enemy that only flies past need not be hit.",
        "Fetch what falls from enemies only if the way is free: it is often a better weapon or a life."], [
        "Hold fire in every command: hold Space+ArrowLeft 300, with the keys of the brief.", "First dodge what comes straight at us, then line up with the nearest enemy, a little ahead of it.", "Never stop in a corner."], ""),
    "free": ("shooter in the open", [                                         # fire 2 of 2, nearest 2 of 2, back away 1 of 2, combo 1 of 2; turning ships general
        "Keep firing all the time at the nearest enemy, a little ahead of its way. If the mouse aims, every command needs a place for it.",
        "Never stand still: back away from the nearest enemy in a wide curve through open space, not into a corner or an edge.",
        "See at the start whether left and right move us or turn us, and whether we glide on. If we glide, use short pushes and turn to brake.",
        "One long life beats many short ones, because later enemies pay more. Shields, dashes and repairs are for when health is low, not for the end.",
        "Money or parts left by enemies are often the real points: fetch them when nothing is near."], [
        "Move and shoot in one command: hold KEY+mouse X Y 400, with X Y on the nearest enemy.", "Move away from the nearest enemy, sideways rather than straight back.", "In a corner: out along the wall with the fewest enemies."], ""),
    "horde": ("survival among crowds", [                                      # circle 2 of 2, drops 2 of 2, upgrade 1 of 2 (the other has none), gap 1 of 2
        "Our weapons fire by themselves, so walking is everything: circle round the crowd in wide curves and never stop.",
        "What enemies leave behind is experience or points. Cross those places when no enemy is nearer to them than we are.",
        "When cards or upgrades appear the game waits: take more damage or a new weapon first, later speed and health.",
        "If enemies close in from two sides, break out through the widest gap at once. Keep away from edges and corners.",
        "One long life is worth far more than several short ones."], [
        "Always be walking: hold one or two directions that lead into open space.", "Curve round the crowd, then pick up the small things behind it.", "Cards on the screen: choose one at once, damage first."], ""),
    "eat": ("eat the smaller, flee the bigger", [                            # all from 1 of 1, and general
        "Compare sizes: go only for things clearly smaller than we are (under 80 %), and keep away from everything of our size or bigger.",
        "Begin with the smallest food. Each meal makes the next ones possible, and bigger prey pays more.",
        "See whether we glide on after letting go. If so, use short taps and brake with the opposite key.",
        "Stay in the middle with room on all sides: big ones come in at the edges. Flee across their way, not straight ahead.",
        "Splitting or dashing often costs size: use it only for prey that is nearly caught."], [
        "Nearest clearly smaller thing: go there. Anything bigger near us: away from it first.", "Send a new direction or mouse place in every answer.", "Stay off the edges."], ""),
    "gather": ("collecting on a field", [                                     # many steps 2 of 2; good and bad things 1 of 2; the rest general
        "See whether one press is one step. If so, send four or five taps in each answer; otherwise hold.",
        "Work out which things count and which hurt: what moves by itself and looks unlike the prizes is dangerous.",
        "Take the nearest prize with a free way, one after the other. Several close together come before a single one far away.",
        "Pass dangers in a curve and wait for a guard to turn away rather than squeeze past. Without dangers never wait.",
        "If we see only a part, go through it in lanes, and towards anything new at once."], [
        "Go straight to the nearest prize with a free way, then to the next without a pause.", "A danger within two lengths of us: step aside first.", "No prize in sight: on to parts not yet seen."], ""),
    "dodge": ("dodging", [                                                   # long life 3 of 3, least movement 2 of 3, gap 1 of 3, edge 1 of 3
        "Staying alive is the score. Move only when something comes at us, and then to the middle of the widest gap about a second ahead.",
        "Stay near the middle, where both ways are open. Find out carefully whether the edge kills.",
        "Look first at what arrives next, not at what is nearest to the side.",
        "Leave speed-up keys alone, and take extras only when nothing is coming.",
        "It gets denser with time: move earlier, in short steps, and go back to the middle after each."], [
        "Nothing in our line: stay still. Something in it: a short step to the nearer free side.", "Aim for the widest gap, not merely away from the nearest thing.", "Afterwards back towards the middle."], "If this life is not yet our best, go on just as carefully: here time alive is the score."),
    "snake": ("snake", [                                                     # turn early 2 of 2, long life 2 of 2, mouse 1 of 2; space general
        "We never stop, and a turn works late: turn three or four cells before a wall, one tap for each turn.",
        "Survival comes before the next bite, as a longer snake usually earns more. Go for food only if there is a way out behind it.",
        "Never press the direction straight back. To turn round use two turns with a cell between them.",
        "When long, move in lanes along the edges and keep open space in front of the head; do not enter a pocket smaller than we are.",
        "If we steer with the mouse, send a new place in every answer, and keep a wide distance from the heads and bodies of others."], [
        "Line up with the food on one axis, then turn once towards it.", "A wall or body within four cells ahead: turn now, to the side with more space.", "Nothing urgent: no key."], ""),
    "fall": ("falling pieces", [                                             # 1 of 1 (the hexagon has colours instead), and general
        "Each piece is one decision: choose its turn and column while it is high, send all taps in one answer, then drop it.",
        "Put it where it leaves no hole and the surface stays low and even. Never cover a hole.",
        "Two to four rows at once usually pay much more than single ones: while the heap is low keep one side column free for the long piece.",
        "Above half the height only lower the heap: take every row at once.",
        "If colours matter, bring each piece to its own colour and keep all stacks equally low."], [
        "One answer for one piece: tap the turn, tap the column as often as needed, then drop.", "Flat on the lowest place without a hole.", "Too high: fill rows, no waiting for the long piece."], ""),
    "match": ("matching groups", [                                           # still board 3 of 4 swap boards, New button 4 of 4 that show one, long lines 3 of 6, drag in small steps 4 of 4 swap boards
        "See what a move is: a swap of two neighbours (drag, or click both) or one click on a group. Work inside the board only.",
        "If moves are counted, choose the longest line or biggest group. If time is, take the first good move and do many.",
        "Wait until everything has stopped falling before the next move: earlier ones are lost.",
        "Without a time limit, moves low on the board set off more chain reactions, and where big groups pay more, clear the other colours first so that one grows.",
        "A move that changed nothing was wrong: read the colours again, do not repeat it."], [
        "One move: two neighbours that complete three in a line, or a group of two or more.", "Drag slowly from the middle of one tile to the middle of the next (400 ms).", "Still falling: wait 300."], "Make quick moves now: any line or group, one after the other, until the end."),
    "slide": ("sliding tiles that merge", [                                  # two directions 1 of 1, and general
        "Choose a corner for the biggest tile and alternate the two directions that lead there, for example down and left.",
        "Use a third direction only when these two change nothing, the fourth almost never, and then go straight back.",
        "Keep the row along the edge full and in order of size, so that the big tile cannot leave its corner.",
        "While there is much space, send many taps at once. With fewer than four free cells look before each move.",
        "MODE live is better than turns: the number of moves counts."], [
        "Send taps in pairs: tap ArrowDown; tap ArrowLeft; tap ArrowDown; tap ArrowLeft.", "Nothing changed: one tap right, then left again at once.", "Up only if nothing else moves."], "Play on quickly with the two main directions. Do not start a new game."),
    "bubble": ("bubble shooter", [                                           # 1 of 1, and general
        "Shoot where two or more of the same colour touch. Best are groups with others hanging from them: what falls pays too.",
        "Wait until the last shot has stuck, then aim again. The next colour is shown: plan two shots.",
        "No group fits: put it next to one of its own colour, far from the losing line, never in front of a good group.",
        "Use the side walls to get behind: the shot comes off at the same angle.",
        "Clear the side that hangs lowest first."], [
        "Click on the free place beside two bubbles of our colour that we can reach in a straight line.", "Blocked: aim at the wall, halfway up to it.", "Shot still flying: wait."], ""),
    "board": ("board game against an opponent", [                            # legal moves 2 of 2, finish games 2 of 2, win/block 1 of 2, easy opponent 1 of 2; the rest general
        "Think before each move and wait for the answer before the next click. MODE turns.",
        "Each time look in this order: can we win now? Must we stop the other's win? Then the safest useful move.",
        "For lines of discs the middle is best, for turning discs the corners (not the cells beside an empty corner), for capturing pieces those not protected.",
        "If only won games pay, choose the easiest opponent before the first move, finish each game and start the next at once.",
        "If a click changed nothing the move was not allowed, or a piece must be chosen first and then its place."], [
        "Play only the coach's move: one click, or the piece and then its place.", "Wait until the opponent has answered.", "Result shown: click the button for the next game."], "Finish the running game with quick moves: only a finished one counts."),
    "cards": ("card or dice game", [                                         # phases 1 of 1, stakes 1 of 1; twenty-one and patience general
        "The buttons change with each phase: find the one for now (bet, deal, take, stop, next round) and leave the rest alone.",
        "Twenty-one: take a card below 12, stop from 17, in between stop only if the dealer shows 2 to 6.",
        "If the highest amount ever reached counts and ruin only means a new start, bet high.",
        "Patience: play aces first, then moves that uncover hidden cards, and draw from the pile last. Empty columns are for kings.",
        "Dice: keep what already counts, throw the rest again, and fill the poor boxes with poor throws."], [
        "Click the button that belongs to this phase, in its middle.", "Patience: drag a card onto one that is one higher and of the other colour.", "Round over: next round at once."], "Bet as high as allowed, if only the best amount counts."),
    "puzzle": ("puzzle that waits for us", [                                 # waits for us 4 of 4, can be worked out 3 of 4, next level 3 of 4; the rest general
        "Nothing happens without us: think the whole solution through, then play it in one go. MODE turns.",
        "Read the board as rows and columns. Use only moves that the visible rules prove right; guess only when nothing is certain.",
        "Find out with one move what it changes, and write the rule down. Never repeat a move that did nothing.",
        "Before a move that cannot be taken back (pushing into a corner, opening a cell) look twice. A hopeless level: restart that level at once.",
        "After a solved level go on at once. Easy levels first: points usually add up."], [
        "Play only the moves your coach lists, in order.", "One click or tap for each step, in the middle of the cell.", "Solved: click Next or press the key for it."], "Finish the level we are in. No new experiments."),
    "memory": ("memory game", [                                              # write down 2 of 2, wait 2 of 2, next round 2 of 2
        "Write in LEARNED what is where (row, column, picture) or in which order things lit up. That list is the whole game.",
        "Pairs: open an unknown card first. If its twin is on the list click it, otherwise open another unknown one.",
        "Sequences: watch until nothing has lit up for a second, then click the whole row in order. Usually only the last step is new.",
        "Clicks are lost while cards turn back or lights play: leave a second between.",
        "Board or round finished: go on to the next at once."], [
        "Follow the coach's list exactly, one click after the other with wait 400 between.", "While something lights up or turns, only wait.", "No list: open cards in a fixed order, row by row."], ""),
    "throw": ("aim and let go", [                                            # start on our thing 7 of 7 that aim, one shot at a time 7 of 7, against the pull 5 of 7, one change 5 of 7, aim shown live 8 of 8
        "Begin the drag on our own ball, bow or bird, go in small steps, rest at the end, let go. If nothing flies, change the starting place.",
        "The first two shots are tests: does it fly against the pull (most do) or with it, and how far? Write drag and landing place in LEARNED.",
        "Then keep the best shot and change one thing at a time: too short, pull further; too far, pull less; wrong side, turn a little.",
        "If a line or dots show the path while we hold, correct until it ends at the goal. Wind and other players' moves change between shots: look again.",
        "Shots are ignored until the last one is over. If it waits for us, use MODE turns; if enemies come, shoot without waiting."], [
        "One drag from our own thing: drag X Y X2 Y2 600.", "Repeat the best shot so far with one small change.", "Something still rolls or flies: wait 300."], "Shoot as often as possible: a miss costs nothing now."),
    "behind": ("race seen from behind", [                                    # gas 2 of 2, stuck 2 of 2, no brake 2 of 2, next race 1 of 2
        "Hold the accelerator all the time and steer with short holds on top of it. The brake is hardly ever needed.",
        "Steer for the middle of the road far ahead, into a bend before it begins: bends push us outwards.",
        "The same picture for two seconds means we are stuck, whatever the speed says: steer towards the road with the accelerator held, or back up first.",
        "Pass other cars by changing sides early, where there is more room. If a crash ends the game, steering comes before speed.",
        "Use turbo on straight free road. Race over: press the key for the next one at once."], [
        "Accelerator in every command: hold ArrowUp+ArrowLeft 250; hold ArrowUp.", "Short steering, 150 to 300 ms, towards the middle of the road ahead.", "Off the road: back to where it is, accelerator held."], ""),
    "above": ("driving seen from above", [                                    # short taps 2 of 2, steering before speed 2 of 2, no boost 1 of 2, where others come from 1 of 2; turning general
        "See whether left and right turn the car (then they mean its own left and right, also when it drives down the screen) or move it sideways by one lane for each tap.",
        "Short taps: a car that turns swings round quickly. Look one or two car lengths ahead along the road.",
        "Steering before speed: no boost, and off the accelerator in tight bends, until we get round without leaving the road.",
        "Find out from which side other cars come (the brief may say from behind) and change lane only into one that is empty there too.",
        "Stuck at a wall: back up, turn, go on."], [
        "Compare where the car points with the direction of the road, and correct with one short tap of 100 to 150 ms.", "Driving down the screen, its left is our right.", "A car in our lane: one change into the empty lane."], ""),
    "click": ("clicker", [                                                   # rate 2 of 2, buy 1 of 2, and general
        "The game has begun when the number goes up with a click. Click the main thing as fast as possible without a pause: click X Y 15.",
        "Look every few seconds what we can pay: buy the first of each new helper, then whatever earns back its price soonest.",
        "Money lying about earns nothing, unless the score is what we hold: then stop buying when it no longer pays back.",
        "Scroll or open tabs of the shop to see more. Never press reset or a new start.",
        "If a round is short, start the next one at once."], [
        "click X Y 15 on the main thing, in every answer.", "Something affordable lights up: one click on it, then go on.", "A rare thing flies past: click it at once."], "Buy only what earns back its price before the end. Otherwise just click."),
    "defence": ("tower defence", [                                             # two clicks 2 of 2, near entrance or bends 2 of 2, spend 2 of 2, start and pause 2 of 2; next wave early general
        "Building takes two clicks: the tool, then a free place beside the path (or the place, then the choice that opens).",
        "First spend all the money on cheap towers beside a bend near the entrance, where they reach two stretches of the path. Then start the waves.",
        "Never save: after each wave add a tower or improve the best one. Nothing appeared? Too dear or a bad place: change both.",
        "While nothing gets through, use the speed button and call the next wave early.",
        "Do not click start again once it runs: it often pauses. If Continue is shown, the game stands still."], [
        "Place the next tower where the coach says: tool, wait 200, place.", "Money left: improve the tower nearest to the enemies.", "Nothing to buy: wait, no other buttons."], "Call the waves as fast as possible and spend everything."),
    "base": ("one worker builds and defends", [                              # general
        "First seconds: find out what each build key makes and costs, and where the worker stands.",
        "Gather first, close to home, then build before the first attack: a wall or gun on the side from which enemies come.",
        "The one who must survive stays behind the defences, away from the edge where enemies appear. Send it to work only between attacks.",
        "Spend everything: a second gun and repairs before luxuries. Each attack is stronger than the last.",
        "If the score is time survived, never take a risk for resources during an attack."], [
        "Between attacks: gather at the nearest place. During attacks: worker behind the guns.", "Build where the coach says: point there, then the key.", "Enemy near the worker: away from it at once."], "Keep the worker safe and put everything into defence."),
    "rhythm": ("rhythm game", [                                              # one speed 1 of 1, order of lanes 1 of 1, shift 1 of 1, and general
        "Lanes and keys go in the same order from left to right. Notes move at one even speed.",
        "Seeing and pressing is too late: work out when a note will reach the line, and press half a second ahead of what the picture shows.",
        "Write CODE for this: for every note, time to the line = distance / speed; tap its key when this falls below the delay.",
        "Nearly all hits early or all late: shift the delay by that amount. An unbroken row multiplies the points, so do not tap without a note.",
        "Choose the easiest song first. Song over: the next at once."], [
        "Tap the keys of all notes that are just before the line, in the order in which they arrive.", "Two at the same height: tap both.", "No note near: nothing."], ""),
    "paddle": ("paddle and ball", [                                          # follow the ball 2 of 2, predict 2 of 2, back to the middle 1 of 2; pinball general
        "Follow only the ball: bring the middle of the paddle to where it will arrive, bounces included, not to where it is now.",
        "Write CODE for this: aim = ball position + its speed x time until it reaches our side, turned back at the walls.",
        "While the ball flies away go back towards the middle. If the mouse moves the paddle, use it: it is faster.",
        "Once we never miss, hit with the outer part of the paddle to send the ball steeply aside: along the edge behind the bricks, or past the opponent.",
        "Ball lost: start the next one at once. Flippers: press only when the ball is on them."], [
        "Move towards the place where the ball will come down; stop when it is above the paddle's middle.", "Ball close and fast: hold towards it without a break.", "Ball flying away: back to the middle."], ""),
    "catch": ("catching", [                                                  # next to land 1 of 1, mouse 1 of 1, bad things 1 of 1, and general
        "Go under the thing that lands next, not under the nearest or dearest one. Then to the one after it.",
        "If mouse and keys both move us, use the mouse: it is there at once.",
        "See whether one press is one step (then several taps) or holding works.",
        "Learn from a picture which things are bad, and step aside only when such a one is about to land on us.",
        "It gets faster: wait near the middle and start early. If misses cost lives, a far one may be given up to save two near ones."], [
        "Find the lowest good thing and move under it.", "A bad thing just above us: one step aside.", "Nothing falling: to the middle."], ""),
    "slice": ("slicing", [                                                   # stroke 1 of 1, menu 1 of 1, bad things 1 of 1, and general
        "Drag strokes through the things near the top of their flight, where they are slow. Start and end clearly outside them.",
        "Aim a little ahead: a stroke lands half a second after the picture.",
        "Bombs or other bad things look different. No stroke whose line comes near one, even if something is missed.",
        "If clicks do not open the menu, slice the thing shown there.",
        "Two or three in one stroke pay more, but never wait for it when a miss costs a life."], [
        "One fast drag across the thing that is highest: drag X Y X2 Y2 150.", "Several in a line: one stroke through all.", "A bomb near the line: another line or no stroke."], ""),
    "pop": ("clicking targets", [                                            # new or moving thing 3 of 3, no wasted clicks 2 of 3, lead 1 of 3, next round 2 of 3
        "Whatever newly appears or moves is the target: click its middle at once, then the next one.",
        "Moving targets: click ahead of them by half a second of their way. First those that vanish soonest.",
        "Learn from a picture what must not be hit, and compare before clicking if a wrong hit costs something.",
        "Fixed places: remember how each looks when empty, and click where the look has changed.",
        "Hidden things: go through the picture part by part with the list, never click at random. Round over: next one at once."], [
        "Click every target in the picture in one answer, the one that leaves soonest first.", "Lead moving ones a little in the direction they go.", "Nothing there: wait 100, no blind clicks."], ""),
    "quiz": ("quiz", [                                                       # submit 1 of 1, repeated questions 1 of 1, and general
        "Read the question and answer it. MODE turns. Often two clicks: the answer, then the button that sends it.",
        "Check that the question has changed before the next click.",
        "Write right answers that are shown into LEARNED: questions often come again in the next round.",
        "If time is counted, answer at once, guesses too, unless a wrong answer costs points.",
        "Round over: start the next one."], [
        "Click the right answer, then Submit or Next if there is one.", "Same question still there: the send button is missing.", "Sums: work them out, then click or type."], "Answer quickly, and guess if need be: every question counts."),
    "stack": ("the right moment", [                                          # wait for the moment 2 of 2, place does not matter 1 of 2, exact hits 1 of 2; merging general
        "Only the moment counts: press when the moving thing is just before its target, because the press works half a second late.",
        "Measure the swing: how long from side to side? Then press at the same point each time and shift it after each result.",
        "Waiting one more swing usually costs nothing, a bad drop does. Exact hits often pay more and more.",
        "If tries are limited, move over the best target, stand still, then press. Read the button again after the press: it may want another.",
        "If dropped things merge, keep the same kinds together and the biggest in a corner."], [
        "Press once, shortly before the thing is over its target.", "Not sure: let it pass and take the next swing.", "Then wait until the next one moves."], ""),
    "fish": ("fishing", [                                                    # general
        "Find the phases first: cast, wait, a bite, pull in. Each usually needs its own press, tap or hold.",
        "Do nothing until the sign for a bite (float goes under, flash, mark), then press at once.",
        "A bar with a moving mark: keep the mark in the coloured zone with short taps, and let go before the line breaks.",
        "Lowering a hook past fish: avoid small ones on the way down, take the big ones deep down, then pull in.",
        "Sell the catch and buy a better rod early if there is a shop."], [
        "Waiting for a bite: no key.", "A bite: press at once. Pulling: short holds, let go when the bar turns red.", "Fish in: cast again at once."], ""),
    "farm": ("running a business", [                                         # general
        "Go through all buttons and tabs once and note what each costs and earns.",
        "Find the shortest circle that earns (plant, pick, sell; or order, cook, serve) and repeat it without a pause.",
        "Put the money back at once into what earns soonest: more fields, helpers, speed. Money lying about earns nothing.",
        "Serve those who leave soonest first. Most steps take two clicks: first the thing, then the place or guest.",
        "If a click did nothing, something is missing: money, goods or an earlier step. Read the small text."], [
        "Carry on the circle from your coach: one step after the other.", "First what is ripe, ready or red, then the rest.", "Thing first, then place."], "Stop investing: sell everything and collect what is ready, if the score is the money we hold."),
    "route": ("directing traffic", [                                         # general
        "Each one goes to the place of its own colour or sign. Look first at the one that arrives or collides next.",
        "If we draw paths: begin on the plane or boat and draw in small steps to the landing place, in from its open end.",
        "Send them one after the other: a detour for the later one is better than two at the same crossing.",
        "With switches or lights: set the way for the next one early, then do not touch it until it has passed.",
        "Never let it get full: clear the longest queue first."], [
        "Direct the one that is next to arrive or to crash.", "drag from its middle to its own place, 600 ms or more.", "Two on one course: bend the later one away."], ""),
    "sport": ("sport", [                                                     # general
        "Running or rowing: tap the two keys in turn as fast as possible, in every answer: tap a; tap d; tap a; tap d.",
        "Ball games: stay between the ball and our own goal, go to where the ball will land, and hit it from behind towards theirs.",
        "Goalkeeper: move only when the shot is on its way, to where it will cross the line.",
        "Bars that swing (power, direction): press shortly before the good zone.",
        "Match over: start the next at once. Choose the weakest opponent if there is a choice."], [
        "Ball coming: to its landing place, then hit forwards.", "Ball near their goal: after it and shoot.", "A race: alternate the two keys without a pause."], "Attack now: a goal against us costs nothing if only ours count."),
    "fight": ("fighting", [                                                  # lessons and block 1 of 1; tapping an attack again and again: one public measurement; the rest general
        "Try every attack key once, and tapping against holding. Attack keys often count only when pressed anew: tap them four times, do not hold.",
        "Stay at the distance where our longest attack just reaches. Step in, strike two or three times, step back.",
        "Strike when the other one has just missed or is getting up. Block or step back when it starts to strike.",
        "Repeat the attack that hit, until it stops working. Keep out of corners.",
        "Several enemies: keep them all on one side and hit the nearest. If a lesson asks for a key, do exactly that until its counter moves."], [
        "In reach: tap the attack key 3 or 4 times. Out of reach: step nearer.", "It strikes: block or step back, then hit at once.", "Always face the nearest enemy."], ""),
    "dungeon": ("rooms with enemies", [                                      # exit 2 of 2, in line 2 of 2, walking and firing 2 of 2 (each cannot or need not), ammunition 1 of 2
        "Getting on usually pays more than fighting: look for the exit, stairs, lift or next door in each room.",
        "Shots fly the way we face: fire only when somebody stands in line with us. See once whether we can walk while firing.",
        "Fight from a doorway, so that they come one by one, and step back after each shot.",
        "A number like 5/8 is the shots left: refill at 0. If health falls by itself, hurry; fetch food and keys on the way.",
        "Try the key for doors or picking up at every new thing that does not move. A room that brings nothing: leave it by the way not yet used."], [
        "Enemy in line: face it and fire. Not in line: on towards the door.", "Two or more near: back to the door.", "On an item, door or lift: press its key."], "Take the nearest sure points now: a close item, a door, one more floor."),
    "crawl": ("rooms step by step", [                                        # general
        "Nothing moves until we do: think before each step when an enemy is near, and use many taps in a free corridor.",
        "Let enemies come to us, so that we strike first. Fight in a corridor, never in the open against several.",
        "Food, oil or battery run down with each step: take the shortest way, prizes near it, then the stairs.",
        "If depth multiplies the score, go down early and collect there.",
        "Low on health: leave by the stairs, or wait out of reach if that heals."], [
        "No enemy in sight: four or five taps along the way to the prize or stairs.", "Enemy two steps away: wait one turn, then strike when it is beside us.", "Never walk back over empty ground."], "Take what is near, then the stairs, with many taps in each answer."),
    "dig": ("digging", [                                                     # need N 1 of 1, never below 1 of 1, and general
        "Hold a direction to dig. Go to the nearest prize, not over the whole field.",
        "Never stop below a loose stone: after digging under one step aside at once.",
        "If a counter says how many are needed, collect these first: the exit opens only then, and time left may pay.",
        "If fuel or air runs down, turn back while half of it is left, sell or fill up, and buy the better drill first.",
        "Lure enemies under stones, or shut them out with earth."], [
        "Dig towards the nearest prize, sideways rather than straight up under a stone.", "A stone above us: step aside now.", "Enough collected: to the exit."], ""),
    "roll": ("rolling ball", [                                               # roll on 1 of 1, dead ends 1 of 1, and general
        "The ball rolls on after we let go: push in short taps and brake with the opposite key before a bend or hole.",
        "See whether several taps push harder than one hold.",
        "Plan the way to the goal first: note dead ends and do not go in twice.",
        "Beside holes and edges go slowly along the wall. On wide ground go fast.",
        "No movement for half a second is a wall: push across, not again the same way."], [
        "A short push towards the next bend, then the opposite key to brake.", "Near a hole: taps of 100 ms.", "Stuck: push across."], ""),
    "follow": ("staying on a line", [                                        # general
        "Staying on the line is the score: look at the line one second ahead and steer towards its middle there.",
        "Short taps of 100 to 200 ms. A long hold overshoots, then we swing from side to side.",
        "Before a bend begin to turn early. Off the line: the shortest way back, at a small angle.",
        "Write CODE for this if line and figure have clear colours: compare our place with the line's middle a little ahead.",
        "Good things only if they lie on the line; bad ones pass on the side with more room."], [
        "Line ahead to our left: a short tap left. To our right: right. Straight: nothing.", "Off the line: back at once.", "Correct a little, and often."], ""),
    "stealth": ("sneaking", [                                                # general
        "Watch the guards for one round before moving: they walk the same way again and again.",
        "Move behind their backs, from cover to cover, and stop outside their light or field of view.",
        "Plan the way out before taking the prize. Several small safe prizes beat one big one.",
        "Running is often heard: walk when somebody is near.",
        "Seen: break the line of sight round a corner, then wait."], [
        "Guard looks away: to the next cover. Guard turns to us: stay behind it.", "Never cross a light or a cone in front of a guard.", "Way free: take the nearest prize."], "Fetch the nearest prize and bring it out, even at some risk."),
    "balance": ("balancing or landing", [                                    # general
        "Short taps, then look: every push goes on working after we let go.",
        "Landing: first kill the sideways speed, stay upright, then brake in short bursts, more the nearer the ground.",
        "Leaning: push against the lean as soon as it begins, and less than it seems to need.",
        "Hills and ramps: gas uphill, ease off before the top, and level the vehicle in the air so that both wheels land together.",
        "Save fuel and time only when it comes down safely every time."], [
        "One tap of 100 ms against the lean or the drift, then look again.", "Falling fast: thrust now. Falling slowly: nothing.", "In the air: level out for the landing."], ""),
    "cross": ("crossing roads and rivers", [                                 # general
        "One press is one hop. Look at the next lane only: hop when the gap will be in front of us half a second from now.",
        "Stop on safe strips to look; never stop on the road.",
        "Cars in one lane keep their speed and distance: wait for the gap, then hop twice if the next lane is free too.",
        "On rivers land on the middle of a log, and leave it before it carries us out of the picture.",
        "If every row pays, always forwards; sideways only for a gap."], [
        "Next lane free for the next second: one tap forwards. Otherwise wait 150.", "A car comes towards our column: hop on or back, do not stand.", "On a log: on as soon as the next one is in reach."], ""),
    "swing": ("swinging on ropes", [                                         # general
        "Hold to grab, let go to fly. Let go when we swing forwards and have just begun to rise: this throws furthest.",
        "Grab the next hook early, while we are still high: a low grab ends on the ground.",
        "Never let go on the way back. One more swing gives more speed.",
        "Tell the player in LEARNED after each fall: let go too early, too late, or grabbed too late.",
        "After a fall start again at once."], [
        "Swinging forwards and rising: let go, and hold again as soon as a hook is ahead.", "Swinging back: keep holding.", "Flying down: hold now."], ""),
    "word": ("word game", [                                                  # general
        "Words that fall or come nearer: type the one nearest to the end first, in full and without a mistake.",
        "Guessing letters: e, a, r, i, o, t, n, s first, then think which words fit.",
        "Guessing words: use the colours of each answer. Letters in the right place stay, the others move, grey ones never again.",
        "Finding words: short ones quickly, endings such as -s, -ed, -er from the same letters.",
        "If it waits for us use MODE turns; if time runs, type WORDS in every answer. Look whether Enter is needed."], [
        "type WORD, then tap Enter if the game needs it.", "The word nearest to the end first.", "Never repeat a letter or word already tried."], ""),
}
NEVER = "Never press New game, Restart, Undo, Reset, Level, Sound or Pause while a game is running. After a loss start again at once."
POINTLESS = "No points for 20 seconds (or nothing we do changes the score) means that we do the wrong thing: change the plan, not the speed."
GOAL = "The score named in the brief is all that counts. Whatever brings it fastest is the plan."
KEEP = "Never press New game, Restart or Pause while a game is running; after a loss start again at once."
# What matters now, by the time played and left. The best value of the whole ten minutes counts, so near the end a loss costs nothing that we have already earned.
EARLY, LATE = 45, 120
PHASE = {"early": "First minute: find out what each control does (nothing for a second, a tap, a hold of a second) and write the result in LEARNED. Then the plan that brings the first point soonest.",
         "middle": "Now improve: keep what brought the best result so far, write its numbers down, and change one thing after each loss.",
         "late": "Under two minutes left. A running game that earns goes on, with more risk if risk brings points faster. After a loss use the plan that worked best, no more experiments."}
PHASE_FEW = {"early": "First seconds: try each control once, a tap and then a hold, and look what it does.", "middle": "", "late": "Little time left: take points quickly, a loss costs nothing we have earned."}

def lines2(b, few=False):
    """Version 2: the rules for the kind of game, or those for its controls (version 1) when the kind is unsure."""
    g = genres(b); i = 2 if few else 1
    if not g: return ([KEEP] + [q for q in lines(b, True) if q not in ALWAYS][:3]) if few else ([NEVER, GOAL, POINTLESS, ALWAYS[3]] + [q for q in lines(b) if q not in ALWAYS][:6])
    own = [GENRES[k][i] for k in g]; pick = own[0] if len(own) == 1 else own[0][:2] + own[1][:1] if few else own[0][:3] + own[1][:3]
    return [KEEP, *pick] if few else [NEVER, GOAL, POINTLESS, *pick]
def hint(b, few=False):
    """The rules as one text for the question."""
    g = genres(b); name = " or ".join(GENRES[k][0] for k in g); return (f"By its brief this is probably: {name}. If the pictures say otherwise, trust the pictures. What works in such games, as a rule:" if g else "What works in such games, as a rule:") + "\n" + "\n".join("- " + q for q in lines2(b, few))
def clock(b, t, left, few=False):
    """One line for the time played and left, the same in every kind of game except near the end."""
    now = "late" if left < LATE else "early" if t < (20 if few else EARLY) else "middle"; g = genres(b); own = GENRES[g[0]][3] if g and now == "late" else ""
    return "Under two minutes left. " + own if own else (PHASE_FEW if few else PHASE)[now]

# ---- the kind of game ---------------------------------------------------------------------------------------------------------------------
# kinds.py already weighs the signs of some 75 kinds of game for choosing a skill. Here only the tactics count, so several of its kinds share one set of rules ...
OF = dict(board="puzzle", match="match", slide="slide", falling="fall", mines="puzzle", towers="defence", command="base", clicker="click", rhythm="rhythm", targets="pop", catch="catch", drop="stack", launch="throw", paddle="paddle", roll="roll", maze="maze", roam="gather",
          snake="snake", dig="dig", crawl="crawl", dungeon="dungeon", fight="fight", platform="platform", runner="run", lanes="run", flap="flap", follow="follow", race="behind", shooter="fixed", gunner="fixed", dogfight="free", aim="free", crossing="cross", balance="balance", lander="balance",
          pinball="paddle", patience="cards", typing="word", words="word", bombs="maze", parking="puzzle", city="farm", drawing="puzzle", bridge="puzzle", quiz="quiz", simon="memory", pipes="puzzle", connect="puzzle", chess="board", ships="board", sudoku="puzzle", mahjong="puzzle",
          puddle="puzzle", fit="puzzle", territory="snake", bouncer="platform", stunt="balance", ski="dodge", fishing="fish", sprint="sport", helpers="puzzle", herding="farm", puck="paddle", kitchen="farm", delivery="gather", helix="platform") | {
          "first person": "free", "sliding cars": "puzzle", "light walls": "snake", "merging fruit": "stack", "rope swing": "swing", "rope cut": "puzzle", "ball sport": "sport", "spot it": "pop", "walk and talk": "puzzle", "traffic control": "route", "colour gate": "flap"}
# ... and some of its kinds are played in several ways. The sign decides, most telling first.
SPLIT = [("gather", "snake", r"\b(?:snake(?:s)?|worms?|caterpillar|tail)\b[^;]*\b(?:longer|length|grow\w*|long)\b"), ("puzzle", "route", r"\b(?:planes?|trains?|boats?|ferr\w+|ships)\b[^;]*\b(?:runways?|stations?|piers?|docks?|land\w*|airport|airfield|collision|collide)\b"),
         ("match", "bubble", r"\b(?:shoot\w*|shot|fir(?:e|es|ing)|cannon|launch\w*|throw\w*)\b[^.]*\b(?:bubbles?|balls?|marbles?|orbs?|ceiling)\b|\b(?:bubbles?|balls?|marbles?)\b[^.]*\b(?:shoot\w*|shot|fire\w*|cannon)\b"),
         ("pop", "slice", r"\bslic\w*|\bslash\w*|\bcut\w* (?:up|them|the|it|every|all|fruit|through)\b|\bchop\w*|\bkatana|\bblade\b"),
         ("puzzle", "memory", r"\bface down\b|\bturn(?:ed|ing)? (?:over|up) two\b|\bremember\w*|\bmemor\w*|\btwo cards\b|\b(?:flip|turn|open|uncover|reveal)\w* (?:over )?two\b|\bpairs? of (?:cards|pictures)\b"),
         ("puzzle", "board", r"\b(?:computer|opponent|ai|machine|other player|your turn|take turns|takes turns|rival|enemy's|noughts|robot)\b"),
         ("behind", "above", r"\b(?:from|seen|viewed?|look\w*)\b[^.]*\b(?:above|the sky|the air|overhead)\b|\btop[- ](?:down|view)\b|\bbird'?s[- ]eye\b"),
         ("gather", "horde", r"\bsurviv\w*[^.]*\b(?:waves?|hordes?|swarms?|minutes?|night|enem\w+|monsters)\b|\b(?:hordes?|swarms?)\b|\b(?:attacks?|weapons?|shoots?|fires?|swings?|fights?|strikes?|drones?)\b[^.]*\b(?:by (?:your|it|them|him|her)sel(?:f|ves)|on (?:its|their|his|her) own|automatic\w*)\b|\b(?:without any help|(?:from|on) (?:all|every) sides?)\b"),
         ("gather", "eat", r"\b(?:smaller|bigger|larger|less big)\b[^.]*\b(?:than|fish|ones?|players?|cells?|blobs?|you)\b|\bgrow\w*\b[^.]*\b(?:bigger|size|mass)\b|\bwhoever is\b"),
         ("gather", "dodge", r"^(?!.*\b(?:collect\w*|gather\w*|eat|towers?|paths?|score is\b[^.]*\bpoints from)\b).*\b(?:dodg\w*|avoid\w*|evad\w*|stay (?:alive|clear|away)|keep (?:clear|away)|surviv\w*|(?:don't|do not) (?:touch|get hit))\b")]
# Signs kinds.py has no use for.
MORE = {"horde": {r"\b(?:weapons?|attacks?|whip|magic|shoots?|fights?|strikes?|drones?)\b[^.]*\b(?:by (?:your|it|them|him|her)sel(?:f|ves)|on (?:its|their|his|her) own|automatic\w*)\b": 2.5, r"\b(?:hordes?|swarms?|hundreds|(?:from|on) (?:all|every) (?:sides?|directions?)|you only walk|thousands|endless waves)\b": 1.2, r"\bsurviv\w*": .8, r"\blevel(?:s|ling)? up\b|\bexperience\b|\bupgrades?\b[^.]*\b(?:choose|pick|level)\b|\b(?:choose|pick)\b[^.]*\bupgrade": 1},
        "dodge": {r"\b(?:cannot|can't|nothing to) (?:shoot|fight|fire)\b": 1.5, r"\b(?:fly|flies|come|comes|rush\w*|rain\w*|fall|falls|shoot) (?:\w+ )?(?:at|towards|on) (?:you|us)\b": 1, r"\b(?:rapids|downhill|current carries)\b": 1.5, r"\b(?:dodg\w*|evad\w*)\b": 1.5, r"\b(?:avoid\w*|stay clear|keep clear|keep away|miss(?:es)? you|(?:don't|do not) (?:touch|get hit))\b": .8, r"\bscore is\b[^.]*\b(?:seconds|time|survived|dodged|alive|miss|last)\b": 1.2, r"\brains? down\b|\bnothing to shoot\b": 1, r"\b(?:as long as you can|stay alive)\b": .8, r"\b(?:falling|meteors?|rocks?|stones?|trees|hail|spikes)\b": .5, "{SHOOT}": -1, r"\bscore is\b[^.]*\b(?:collected|eaten|caught|kills?|passed|blocks|waves)\b": -1.5, r"\bjumps?\b|\bflaps?\b|\btaps?\b|\b(?:lift|lifts)\b": -1, r"\btowers?\b|\bpaddle\b|\bball\b|\bkeep it on\b": -1.5},
        "gather": {r"\b(?:value|worth)\b[^.]*\b(?:brought|found|home)\b|\bbring\b[^.]*\bback to\b": 1, r"\bbring (?:them|it|her|him) (?:home|back)\b|\breach(?:es)? the lights?\b": 1, r"\bscore is\b[^.]*\b(?:collected|gathered|found|eaten|brought|picked|visited|reached|open\w*)\b": 1.5, r"\b(?:collect|gather|pick up|search|fetch|find|eat)\b": .8, r"\bone (?:step|square) per press\b|\beach press\b": .3, r"\bclick (?:a|the|an|every)\b|\bdrag\b": -1.5, r"\bjumps?\b|\bplatforms?\b|\bflag\b|\bnight\b|\bdig\w*\b": -1.2},
        "slice": {r"\bslic\w*": 1, r"\bslic\w*[^.]*\b(?:fruit|vegetables?|veggies|melons?)\b|\b(?:fruit|vegetables?|veggies|melons?)\b[^.]*\b(?:slic\w*|cut)\b": 2}, "bubble": {r"\bbubbles?\b": .3, r"\bcannon\b[^;]*\bbubbles?\b|\bbubbles?\b[^;]*\bcannon\b": 2},
        "stealth": {r"\b(?:sneak\w*|stealth\w*|creep\w*|tiptoe\w*|patrol\w*|looks? the other way|unseen|unnoticed|undetected|torch beams?|cones?|burglar|thief|steal|hide you|hides)\b": 2, r"\b(?:guards?|cameras?|flashlights?|night watch\w*|watchm[ae]n\w*|patrolm[ae]n|lantern|field of view|alarms?)\b": 1, r"\bseen by\b|\bspotted\b|\bcaught\b|\bsees? you\b|\bseen\b|\bhears? you\b": 1, "{SHOOT}": -1.5},
        "cards": {r"\b(?:customers?|ingredients?|restaurant|dish|dishes)\b": -2, r"\b(?:blackjack|poker|dealer|solitaire|patience|klondike|21)\b": 2, r"\b(?:deal|hit|stand|bet|bets|chips)\b": 1, r"\bdice\b": 2.5, r"\bcards? (?:close|open|lie)|\bface down\b": -2},
        "route": {r"\b(?:planes?|trains?|boats?|ships|trucks)\b[^.]*\b(?:runways?|station|pier|dock\w*|land\w*|own colou?r|its colou?r)\b": 2.5, r"\b(?:path|course|way|route)\b[^.]*\b(?:plane|boat|train|it follows|follows it)\b|\bfrom an? (?:plane|boat)\b": 1.5, r"\b(?:never let two|collision|collide|touch)\b": .5},
        "farm": {r"\b(?:customers?|ingredients?|orders?|restaurant)\b": 1, r"\b(?:sell\w*|customers?|guests?|plant\w*|seeds?|crops?|harvest\w*|serv(?:e|es|ing)|shop|money|tips?|railway|company|invest\w*|stock market|feed|pet)\b": 1, r"\b(?:farm|restaurant|kitchen|city|village|hotel|lift|elevator|bakery)\b": .8, r"\bstep\b|\b{FOE}\b": -1.5, "{SHOOT}": -2},
        "base": {r"\b(?:send\w*|command\w*|one|single|lone|only)\b[^.]*\b(?:worker|robot|settler|dwarf|unit|drone|king|core|builder)\b": 1.5, r"\b(?:night|raiders?|attack\w*|bugs come|trolls|waves)\b": .8, r"\b(?:min(?:e|es|ing)|chop\w*|dig\w*|ore|wood|crystals?|gold|stone)\b": .5, r"\b(?:walls?|turrets?|towers?|traps|guns)\b": .5},
        "defence": {r"\b(?:build|weapons?|towers?|turrets?)\b[^.]*\bbefore they\b|\b(?:entrance|exit)\b[^.]*\bfield\b": 1.5, r"\bupgrade or sell\b|\bclick an empty\b": 1},
        "puzzle": {r"\b(?:matching|right|own|correct) (?:hole|place|spot|outline)\b": 1, r"\b(?:laser|mirrors?|tubes?|jigsaw|sokoban|logic|locked|riddles?|pour\w*|peg|pegs|hanoi|bridge|discs? from|solv\w*|puzzles?)\b": 1.2, r"\bown shape\b|\bfit\w*\b": .8, r"\bpairs? of tiles\b|\btiles? is free\b": 3},
        "board": {r"\bin turn\b|\btake turns\b|\btakes turns\b|\byour (?:discs|stones|pieces|men)\b|\bboard game\b": 1, r"\b(?:fleet|reversi|othello|draughts|checkers|chess|gomoku|checkmate)\b": 1.5}, "quiz": {r"\bsums?\b|\barithmetic\b": 2},
        "pop": {r"\b(?:appears?|pops? up|rise|rises|float\w*|fly up)\b[^.]*": .8, r"\bclick (?:a|the|every|each|on)\b": .5, r"\b(?:find|hidden|list|objects)\b[^.]*\b(?:picture|room|list|scene|attic|things)\b": 1.2, r"\bducks?\b": .7},
        "click": {r"\bbuy\b[^.]*\b(?:helpers?|upgrades?)\b|\bas often as\b|\bevery click\b|\bupgrades?\b": .8}, "paddle": {r"\b(?:paddle|bat|racket)\b": .5, r"\bin play\b": 1, r"\bwall of\b|\bblocks\b|\bbricks\b": .5},
        "throw": {r"\b(?:bow|slingshot|catapult|arrows? at|wind bend\w*|take turns)\b": .8, r"\bdrag\w*\b[^.]*\b(?:releas\w*|let go)\b": .8, r"\bhold\b[^.]*\bpower\b": 2, r"\b(?:basket\w*|trampolines?)\b": .8},
        "flap": {r"\b(?:sinks?|falls?)\b[^;]*\b(?:push\w* (?:it|him|her|you) up|lifts?|up again)\b": 1.5, r"\bflip gravity\b|\b(?:gates?|rings?|openings?)\b[^.]*\b(?:through|pass\w*)\b|\bthrough the (?:rings?|openings?|gates?)\b": 1.2, r"\bevery press makes\b": 1.5, r"\bfl(?:y|ies)\b": .3}, "run": {r"\bruns?\b[^.]*\bby (?:it|him|her)self\b": 1.5, r"\bmetres?\b|\bdistance\b": .3},
        "maze": {r"\bmaze\b|\blabyrinth\b": 1}, "platform": {r"\bledges?\b|\bplatforms?\b|\bjetpack\b|\bexit door\b|\btwins\b": .8}, "fight": {r"\b(?:punch\w*|jab\w*|kick\w*|blows?|in the ring|block\w* (?:high|low|while)|duel)\b": 1}, "sport": {r"\b(?:goals?|match|medals?|athlete|hundred metres|100 metres?)\b": .8},
        "follow": {r"\b(?:path|bridge|ribbon|line|track)\b[^.]*\b(?:tiles|turn|bend\w*|wind\w*|narrow\w*)\b|\bstay on\b": 1, r"\b(?:keep \w+|stay|remain) on (?:the|it|this)\b": 1}, "fixed": {}, "free": {r"\bturns?\b[^.]*\bthrusts?\b|\bcircle you\b": 1.5, r"\bpistol\b|\barena\b": .5}, "dungeon": {r"\bfloor by floor\b|\brooms?\b|\bdungeon\b": .5},
        "balance": {r"\b(?:thighs?|calves|lean\w*|stand up)\b": 1}, "fish": {r"\bfishing\b": 1}, "cross": {r"\bover (?:the|a) (?:\w+ ){0,2}(?:road|street|motorway|railway|tracks?|river)\b": 1.5, r"\b(?:each|every) (?:lane|track|row|road)\b": .8, r"\b(?:other side|cross\w*)\b[^.]*\b(?:roads?|motorway|street|river|traffic)\b": .8, r"\bhops?\b": .8, r"\bcubes?\b": .5}, "swing": {}, "snake": {r"\bsnake(?:s)?\b|\bworm\b|\bcaterpillar\b": 1}, "stack": {r"\b(?:claw|crane|needle|dial)\b": .8, r"\blumberjack|\btrunk\b": 2}}
SPLITS = [(a, b, re.compile(p)) for a, b, p in SPLIT]; EXTRA = {g: [(re.compile(kinds.fill(p).pattern), w) for p, w in s.items()] for g, s in MORE.items()}
ENOUGH, NEAR, WORDY = 1.5, .5, .15                            # points a kind of game needs; how close a second one must come; the weight of the words below
# Signs written by hand miss words nobody thought of, so which words went with which kind in our labelled briefs counts too (tests/learn_genres.py makes the file).
try: LEARNED = json.loads(Path(__file__).with_name("genre_words.json").read_text())
except (OSError, ValueError): LEARNED = {"briefs": {}, "words": {}}
def by_words(b):
    """How much the words of this brief speak for each kind (above 0) or against it."""
    n, table = LEARNED["briefs"], LEARNED["words"]; N = sum(n.values()); out = dict.fromkeys(n, 0.0)
    for w in sorted(kinds.words_of(b.text) & table.keys()):
        share = sum(table[w].values()) / N
        for g in n: out[g] += max(-1, min(2.5, math.log((table[w].get(g, 0) + .3 * share) / (n[g] + .3) / share)))
    return out

def scores(b):
    """Every kind of game with its points, best first."""
    low = b.text.lower(); first, _, rest = low.partition("."); main = first + "." + re.sub(r"\bavoid\b[^.,;:]*", "", rest); best = {}          # only a warning: "avoid the cars", said in passing
    for s, _, k, _ in b.ranked + b.unfit: best[OF[k]] = max(best.get(OF[k], 0), s)
    for a, to, p in SPLITS:
        if best.get(a, 0) > 1 and p.search(main): best[to] = max(best.get(to, 0), best[a] + .6); best[a] -= 1
    for g, rows in EXTRA.items(): best[g] = best.get(g, 0) + sum(w for p, w in rows if p.search(main))
    if re.search(r"\b(?:cannot|can't|nothing to) (?:shoot|fight|fire)|\b(?:no|without(?: any| a)?) (?:weapons?|guns?)\b", low):
        for g in ("fixed", "free", "dungeon", "horde"): best[g] = best.get(g, 0) - 3
    said = by_words(b); return sorted(((round(s + WORDY * max(-3, said.get(g, 0)), 2), g) for g, s in best.items()), reverse=True)

def genres(b):
    """The kind of game, or the two it may be, the surer first. Empty: unsure."""
    if not hasattr(b, "genres"): r = scores(b); b.genres = [g for s, g in r if s >= ENOUGH and s > r[0][0] - NEAR][:2]
    return b.genres
