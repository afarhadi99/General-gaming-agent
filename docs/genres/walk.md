# Group "walk": 19 games steered with arrow keys
Sources: brief, code, pictures of 18 games (wandermaze has no picture sheet: its "fails by" is null). Seen = from code, pictures or run logs. Times (first point, typical life) are estimates from code and short runs, not measured with people.

**1. Shared by nearly all**
- At most one press or click lies between the page and the first move (19 of 19; 9 start by themselves). A number that counts our success is on the page in 17 (not floorthirteen, sokoban).
- A loss costs the whole game in 14 and one press, click or short wait brings the next one; only castlerunmaze offers no restart. 15 get harder with time.
- With sensible play the first point comes within about 15 s in 18 (astray: a whole maze first). No point after 20 s means: wrong behaviour, not bad luck.

**2. The kinds, and the sign within 20 s**
| Kind | Games | Sign |
|---|---|---|
| A. One press = one step or push, holding adds nothing | g2048, tetris, astray, castlerunmaze, cattlost, sokoban, wandermaze (7) | Hold a key 600 ms: we move one cell and stop. Briefs often say "per press" or "slide" |
| B. Runs on by itself, a press only turns | pacman, snakes; cableinforest runs on but needs holding | It moves before we touch anything |
| C. Moves while held | boulder, gauntlet, pong, bigfish, blackcatsurvivor, canvasgamebootstra, dodger, floorthirteen, genericspaceshoote (9) | 600 ms moves us far; release stops us |

Second question, for A: does anything change while we press nothing? No: a thinking game (g2048, sokoban, wandermaze), so plan, do not hurry. Yes: many quick presses.
Third question, for C: does the brief name a fire key? Then points come from shots (canvasgamebootstra, genericspaceshoote) or from getting through rooms (gauntlet, floorthirteen; sign: walls around us, the picture moves along).

**3. Rules**
1. Test once whether holding equals one step; if so send 4 or 5 short presses per reply. 7 of 19.
2. After release we stand at once: 9 of the 10 games with holding (the 9 of C and cableinforest). Exception bigfish (no brake at all). astray also rolls on.
3. Restart with the key that started the game: 7 of the 8 games restarted by key (blackcatsurvivor starts by itself). Five need a click on a button, two go on by themselves.
4. One long life beats many short ones, because points per second grow: clearly in 8 of 16 games that can be lost (g2048, snakes, tetris, bigfish, blackcatsurvivor, canvasgamebootstra, dodger, genericspaceshoote).
5. What moves without our key and looks unlike the items is dangerous: 8 of 19 (touch). Exceptions: cattlost (moving animals are the points), bigfish (small ones are food), castlerunmaze and astray (only the ground moves).
6. Getting on brings more than fighting where there are rooms or levels with an exit: gauntlet (exit 1000, monster 10 to 30), floorthirteen (floor 100, guard 10), 2 of 2.
7. Hold fire all the time: only 2 of 4. gauntlet cannot walk while firing, floorthirteen has 8 shots. So test: arrow plus fire, do we still move? Is there an "n / m" number?
8. Find out what the edge does before running into it: deadly in snakes and dodger (and the lower edge in castlerunmaze), leads to the other side in bigfish, otherwise a wall.

**4. Surprises**
- The brief does not tell the real source of points in several games. genericspaceshoote: "points from kills", but the code adds 200 a second for time alone. cableinforest: "distance covered", but each step counts the same, fast or slow, forwards or back; the speed key only adds danger. cattlost: "before time runs out", but I found no clock in the code. gauntlet: the 1000 points per exit are not mentioned.
- Our general player (28 runs of 60 s, 4 of 45 s) does not know where its own figure is in 51 % of its steering decisions here (32 % over all 120 runs of the same series). When it does know, it counts no moving enemy in 75 %. Some of these are right (boards), but not in pacman, where it is 100 %.
- It restarts in the middle of live games: 86 restarts in 32 runs with the note "nothing to play with" or "screen is frozen". I looked at the picture of the first one in 9 games: 7 were running games, 2 real ends. In pacman the key throws the life away; elsewhere it costs about a second each.
- It wastes the presses in kind A games: new arrow presses per reply (5 replies a second) were astray 0.3, tetris 0.5, g2048 0.6, cattlost 0.8, castlerunmaze 0.9, because it holds keys. Four or five would fit. In astray every press is one push, so it has hardly any force.
- Not known: whether the competition's computer repeats a held key as a normal keyboard does. Our lab does not. Rule 1 finds it out.
