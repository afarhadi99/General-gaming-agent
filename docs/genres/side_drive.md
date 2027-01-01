# Sideways (12 games) and driving (4 games)
Seen: code, briefs, one picture sheet per game, and the action logs of the same runs (60 s, trex 100 s; older builds of our general player, not v20). Facts come from these unless marked "supposed". First-point and life times are rough.

## 1. What nearly all share
- **Few keys:** left/right (or one jump key) and at most two more. Only the unicorn needs the mouse; in the catching game the mouse is much faster than the keys.
- **Real time:** 14 of 16. Only the claw and the unicorn wait for us.
- **Quick start:** 15 of 16 need at most one key or click; Infinite Mario needs three (title, step on the map, enter the level).
- **Losing is cheap:** our measurement keeps the best score so far, and after the end one key, click or nothing starts again. In 9 of 16 the counted score even goes on after a restart.
- **Distance or ground covered is the score in 9 of 16:** all 4 driving games, both runners, both Marios, Clarity.

## 2. Kinds, and how to tell them within 20 seconds
| Kind | Games | Sign |
|---|---|---|
| Stay in line with something | invaders, breakout, catch | Picture stands still, our thing sits at one edge, things come towards that edge. In line to shoot or catch, out of line for bombs |
| Go somewhere | platformer, Clarity, both Marios | Ground and ledges, brief says "jump"; brief names an end ("right end", "exit"), a map to explore, or prizes |
| The world comes to us | trex, rainbow | Ground moves without a key, brief says "run". One reaction per obstacle |
| Aim, then act | claw, unicorn | Nothing threatens us while we wait; brief says "grab", "launch", "a few a day" |
| Turn and match colours | hextris | No figure of ours; "same colour disappear" |
| Driving, from behind the car | racer, racer2 | Road narrows to the horizon; "slows you down" = crashes cost only time. Accelerate always |
| Driving, from above | track404, worstcar | Flat road; "ends the game" = crashes are final. Steer first, speed second |

**Hold or tap is the second split, and the brief tells it.** "each press is one step", "by one side", "change lanes", "once to move one lane" = tap once per step (catch, hextris, rainbow, worstcar). Otherwise hold (10 of the 14 left/right games).

## 3. Rules that hold for most
**Sideways**
1. Hold the direction of the goal; do not share time evenly between left and right: 3 of 4 "go somewhere" games. In both Marios ours pressed left as long as right and covered 4 % and 9 % of the level. Exception: Clarity, where the way winds.
2. React only to the thing that reaches us next and is in our line or lane: 6 of 12 (invaders, breakout, catch, trex, rainbow, hextris).
3. Expect it to get faster, so act earlier as time goes on: 9 of 12. Exceptions: platformer, Clarity, Mario.js.
4. Release the jump key between jumps, hold longer for higher: trex and both Marios (3 of 6 jumping games); platformer and rainbow have one fixed height, Clarity repeats while held.
5. Never press the start key while the game runs. Certain harm in 1 of 12 (hextris: Enter starts afresh), a wasted grab in the claw, lost seconds elsewhere.

**Driving**
6. Accelerator down all the time: 3 of 4. Exception: track404 drives by itself, and its boost is three times as fast.
7. Beside the road is slow in 3 of 4 but not deadly in itself; in track404 it drains a full energy bar in about 4 s. In worstcar the strip beside the road has no traffic at all: holding Up there for 10 minutes gives about 3,700 by the formula (calculated, not played), against 3,500 set as a good human score.
8. Same picture for 2 s with the accelerator down = blocked: steer towards the visible road until free. 2 of 4 (racer, racer2).

**Shared by sideways and driving:** pick one direction and keep it until there is a reason to change; act once on the next obstacle in our lane; treat "no progress" as a signal of its own. In 7 of 16 the score we are judged by is not on the screen as a number, or another number stands there, so progress must be read from the moving picture.

## 4. Surprises
- **We restart running games.** "Nothing to play with: restarting" presses the start key and then waits about a second. It fired at regular intervals in hextris, racer2, claw, trex, Infinite Mario and the unicorn. In hextris (every 6 s or so, Enter begins a new game) that is enough to explain 0 points. The same rule is still in v20's agent.py; whether it still fires in these games was not tested.
- **Two keys that cancel each other.** In trex ours held Down and Space together for 45 of 100 s. A ducking dinosaur cannot jump.
- **A number that lies.** Stuck at a billboard and at a tree, the displays say 25 mph and 052 km/h, and our distance score goes on rising at a small rate. A rising score does not prove that we are free.
- **Danger from behind.** In worstcar the others come from the bottom edge; the brief says so, our driver looks ahead.
- **Screen against brief.** The unicorn's screen says "drag back-down"; with a mouse the code launches towards the pointer, as the brief says. Test it with the first throw.
- **"Loses a life" without lives.** Mario.js has no life counter: a death only starts the level again, so hurrying is right.
