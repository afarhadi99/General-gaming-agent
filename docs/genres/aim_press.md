# Group aim_press: 6 games with directions and a mouse (aim), 12 with one or a few keys (press)
Sources: code, briefs, sheets, logs of our runs. Life lengths and first points without a run are estimates. `restart_keeps_score` means the counter on the screen. "General player" = all special skills off.

**1. What all 18 share.** At most one click or press leads into the game. 17 show the score (not Slither), but only 9 put a word like Score, Distance or Bricks beside it. Sensible play brings a point within 10 s in 16 (not Path to Glory: lessons, 67 s; RoboFlip: about 14 s). In 15 a collision costs or ends the game (not Packet Jumpr, Rhythm, Clicker), so lasting longer is the way to points.

**2. Kinds, and the sign that tells them apart in the first 20 seconds**
*Aim*: (a) we fire with a button held: Radius, Novafall; (b) weapons fire by themselves ("by itself", shots without a press): Cat Survivors, Star Drift; (c) close fight with lessons (a line with a counter like 4/10): Glory; (d) no weapon, the figure follows the pointer: Slither.
*Press*: do nothing for one second, then tap once, then hold for a second.
- We sink, a tap kicks us up: Floppy, Clumsy. We sink, only holding lifts: Pixel-copter, Flappy Ball.
- We run on the ground: Kandi, RoboFlip, Reverse Gravity. A tap turns the pull over: Unicorn, and the second key or second press in the last two.
- Nothing advances or dies while we wait: Packet Jumpr, Flappy Ball, Spacebar Clicker. Here there is time to look.
- We circle, the key changes only the speed: Orbiter. No figure, things cross a line: Rhythm. A number grows with every press: Clicker.

**3. Rules. Aim (of 6)**
1. Never let go of the fire: 4 (two hold it, two fire alone). Not Glory (holding charges a blow) or Slither.
2. Touching an enemy is what costs: 6. Back away in a curve; use the open space.
3. The enemies come to us, take the nearest: 5. Not Slither.
4. One long life beats many short ones, since later enemies come thicker or pay more: 5. Not Slither.

**Press (of 12)**
5. Play with the key the brief names; the mouse is for menus: safe in 12. In 7 a click does nothing during play (Kandi, Flappy Ball, Orbiter, Pixel-copter, Reverse Gravity, Rhythm, RoboFlip).
6. Find out early whether holding differs from tapping: it does in 6 (Kandi, Flappy Ball, Orbiter, Packet Jumpr, Pixel-copter, RoboFlip's gun).
7. Press by height or distance, never by the clock, and plan the next 200 ms ahead: 11. Not the Clicker.
8. The best single run counts, so start again at once and try something else: 10 briefs say so. Not Packet Jumpr and Clicker.

*Both ways share:* stay alive first; look one second ahead at the free space; use the control during play that the brief names for it.

**4. Surprises**
- **The general player recognises "press" in 12 of 12 briefs and then falls back to mouse clicks in 11** (by the code; in Orbiter it never got past starting). There is no `hand_press.py`, so `Wander` takes over, and its `self.pointing` is true as soon as the brief mentions any click, even "Click Play". Only RoboFlip reaches `press()`. Logs: Kandi 130 clicks, 1 Space; Rhythm 66 clicks, each key once. Shares of the one-minute target: Floppy 0, Rhythm .004, Clicker .02, Kandi .14-.23, Unicorn .30-.39. With the special skills: Rhythm and Clicker 1.0.
- `press()` itself works by the clock and uses one key at a time: 0 points in RoboFlip.
- Orbiter shows TAP TO RESTART during play. We click it and restart a running game for 45 s. In the Clicker we look for a start button for a minute (23 presses; a helper costs 30).
- Aim is much better: Novafall .64-.92 by holding fire and swaying alone; Radius .31-.36, Cat Survivors .25-.27, Star Drift .16-.26, Slither 0-.05, Glory 0.
- **Our own briefs are wrong in 6 games** (code; no fault of the player): Flappy Ball (Space must be held, clicks only work the menu, Space doesn't start it, the ball's colour must match the ring); Orbiter (the key changes speed, not orbit; no dots to collect: 5 points per shot survived, 50 per planet of 13 rounds); RoboFlip (one touch kills, no health); Reverse Gravity (a health bar, no holes); Packet Jumpr (Enter or a click starts, not Space); Pixel-copter (no blocks).
- Two targets look out of reach by the code: Packet Jumpr 200 in ten minutes (a full run has at most 140 bricks), Orbiter 400 in one minute (about 205 at full speed). Packet Jumpr's score reader stayed at 0 while the screen said 2 bricks: it only counts on a landing.
