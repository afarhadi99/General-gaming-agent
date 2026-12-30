# Handover: aim, choose the power, let go

Branch `game/launch`. The skill is `harness/launch.py`, kind `launch` in `KINDS` (brief.py) and `route()` (skills.py): one line each, plus the import.
No starting game changed its kind (checked by printing the kind of every game before and after). `program.py` is untouched: the skill builds its own drags from `hold`.
This is work in progress. It scores well on one real mini golf run and poorly on the other three practice games.

## Scores that were really measured

All 60 seconds, one run each, played by **different unfinished versions** of the skill, so they don't compare with each other. No 600-second run has been played.

| Game | Seed | Score | 1.0 is (60 s / 600 s) | Skill version |
|---|---|---|---|---|
| putttillyoudie | 10 | 5 holes | 6 / 60 | near the last one |
| putttillyoudie | 11 | 0 | | older (about 15 minutes earlier), cause not examined |
| gorillas | 10 | 0 rounds | 3 / 30 | near the last one |
| gorillas | 11 | 0 | | older |
| unicornlauncher | 11 | 2 clouds | 7 / 60 | older |
| hoop | 11 | 1 star | 12 / 120 | older: it lost 15 s in the start menu and did not find the ball. Both changed since, not replayed |
| golfrog | - | **never played** | 5 / 12 | the test game, see below |

**Before:** only one run of the old harness: putttillyoudie seed 11, 0 holes, in a smaller window (1240 by 820) that cut off the second OK button. The old
harness has not been played on the others. To get a fair "before", play the harness of commit `79af971` on the same games and seeds.
The `human` and `human10` numbers are my estimates. The five files in `games/added/` have no `first` scores yet, and `lab/check_game.py` and
`lab/loop.py rescore` have not been run on them. The score hooks were checked only by counting that each patch text occurs once, not with a film strip.

**The test game is golfrog.** Don't tune on it. I read its code to write its file, and never ran it or looked at a picture. Its first result is still to be reported.

## How the skill works

look (find the ball and candidate targets) -> plan -> pull and let go -> watch every picture -> learn -> look again.
- `parts()`: flat patches inside an outline, and whole figures. `look()` ranks them for "ball" and "target" from looks, colour words and sides named in the brief.
- `fit()`: finds the flight that explains the most pictures in a row; gives speed, gravity and wind, or friction when seen from above.
- `fit_pull()`: pull length to speed (with a possible limit), with or against the drag, and the point the pull is measured from.
- `plan_flight()`: tries angles and pulls in the model, avoids what stopped earlier flights, and does not repeat a miss. `plan_roll()`: mini golf with bounces, water and sand.
- `follow_camera()`, `who_moved()`, `menu()`, `start_screen()`: moving camera, wrong ball, message boxes with a list that opens under a button, start screens.
- Three ways to shoot: drag, mouse aims + hold for power, keys turn + hold for power. The last two have only been tried in the toy games.

## Offline tools (no browser, no slot)

These are my own redrawn copies of the rules, so their hits are **not** scores of the real games. `LOG=1` prints every shot.
- `lab/dev/launch_toy.py all 60`: simple side view and golf games, all three controls. `lab/dev/launch_camera.py 60 - 0`: a following camera.
- `lab/dev/launch_duel.py 120 - 0`: the two gorillas, with wind, opponent and message box. `SEED=1 python lab/dev/launch_plans.py <folder>`: draws each plan.
- `lab/dev/launch_see.py picture.jpg <game> out.jpg`: what the skill sees in one recorded picture. `lab/dev/notes.py`, `lab/dev/sheet.py`: read a recorded run.

Last results there: side view 6 to 11 hits in 40 s, camera 7 to 12 in 60 s, golf 3 to 5 in 40 s, duel 1 to 5 in 90 to 120 s.
Reply times there (own work only): usually 10 ms, 95% under about 90 ms, worst seen 251 ms. That is over the 150 ms limit when it plans.

## Known problems

1. Gorillas, real game, seed 10: ball and target are found correctly in the still pictures, but from the second shot on it aims downwards. My guess, not checked:
   `who_moved()` swaps the right ball for something else after a good first shot.
2. Mini golf: some shots are fired with "0 targets" (seen at 28 s and 37 to 46 s on seed 10), probably while the next hole fades in. It should wait instead.
3. Duel: the background buildings get marked as solid when a bomb ends in front of them, which forces bad plans. After a hit, the wrong thing can be remembered as the target.
4. A target outside the picture is only guessed at. Moving targets and moving obstacles are not predicted.

## Tried, and not worth repeating

- Waiting for a completely still picture: windmills and walking legs never stop. Places that keep moving are now ignored.
- Trusting a flight seen only once or twice: it spoils the speed curve. Such flights count only until there is a longer one.
- Calling anything that changed near the path a "hit": it locks on to scenery. A hit must now still be gone at the next look.
- One gravity and wind for the whole game: wind changes between rounds, so it is kept for each round.

## Next steps, in order

1. Play the four practice games on seeds 10 and 11 for 60 s with `--record`, both the old harness and this one.
2. Fix problems 1 and 2, then hoop (check that ball and stars are found, and that Play again is pressed).
3. Bring the slowest replies under 150 ms: `known_walls()`, `parts()` and `plan_flight()` are the first places to look.
4. Play 600 s on seeds 10 and 11 for each game. Look for getting stuck after messages, and for the end of hoop's five levels.
5. Run `lab/check_game.py` and `lab/loop.py rescore` on the added games, and prove each score with `lab/film.py`.
6. Only then play golfrog, once on each seed, and report that first result as it is.
7. Later: a real game with key or hold controls, and pool (needs ball-to-ball aiming, which is not started).
