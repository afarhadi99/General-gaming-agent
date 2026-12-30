# Handover: scrolling platformers

Tests pass (`python tests/test_harness.py`). Goal: a skill for side-on games larger than the screen (`harness/side_scroll.py`). 600-second runs are what count. Rules that still hold: practise
on seeds 10 to 17 only, never detect a game, never tune on the test game `mariojs` before the end.

## State of the games

All real runs so far used seed 10 only, on a very busy computer. **There is no 600-second run yet, and no fair "before" score.**

| Game | Role | Really measured | Remarks |
|---|---|---|---|
| `mariohtml5` (Infinite Mario) | practice | seed 10, 90 s: 25.3. Seed 10, 120 s, stopped by us at 107 s: 58.1 so far | Both with older versions of the skill than the one committed. Two earlier 60 s runs gave 0, but **don't use them**: the score patch did not match the file's line ends then, so nothing was counted |
| `clarity` (cave to explore) | practice | seed 10, 60 s: 92 with the first draft. Seed 10, 120 s: 211 with a later draft | From 81 s on it stood still at 211: see below |
| `mariojs` | **test** | never played by us | Its code was read to write the score hook. Play it once, at the end, and report that first result |
| `platformer` | must keep 16 points | **not played again since the change** | `side_scroll.Side` hands every picture to the old planner until the view scrolls or the planner gives up |

Score hooks: `mariohtml5` and `mariojs` give 100 for each level finished plus the percentage covered of the current one. `clarity` has no score of its own;
ours counts different blocks reached, plus 500 for the exit. `human` and `human10` are estimates, not measurements. `first` is still empty, and
`lab/check_game.py` was not run, because both `rescore` and the check play seeds 0 to 2.

## What works (seen in the simulator and on recorded pictures)

- The view's movement, from signed edges, with our own speed as a hint when tiles repeat. Without the hint, repeating ground gave wrong shifts.
- Finding ourselves: what goes the way we push and rises when we jump. Colours that cover much of the picture are refused (that was a hill).
- Solid or not, learned from colours: what we stand on against what we pass through. Walls we bump into are remembered by place.
- Physics: running numbers by replaying the last moves, one jump curve fitted to the last eight jumps.
- Creatures, without the ghost of the place they just left and without slower scenery.
- Planning with `platform_plan.play`, two steps deep, with a run-up and long runs added.
- Jump keys that the shared brief misses (S, up arrow) are read by `key_of` in the skill.

Simulator, 60 s each, 100 = one level, before the last tracking change: seed 0 gave 76.7, seed 2 157.5. Seed 1 gave 131.4 in 50 s.
Results swing a lot from one small change to the next, so compare many seeds.

## Half done

- `regain()` (newest, never tried in a real game): finds us again when we locked on to something else, and follows a change of size (big Mario). In the
  recorded Mario run the old version stayed locked on a wall corner after Mario grew. Its replay has not been looked at properly. Simulator seed 1 gave
  58.1 in 30 s with it, which is not comparable with the numbers above. If it hurts, take it out: it is one method and three lines in `play()`.
- `roam()`: walks about on a map between levels. A level was entered after a death in a real run, but walking on after a win was never seen.
- Jump-through platforms (Infinite Mario's hills have the colour of real ground): only their tops should be solid. No special handling yet.
- `clarity` after 81 s: the agent thinks the game is frozen and presses start keys, while the skill waits on the spot. Jump strength had also been
  measured wrong (24 body heights a second squared over twice the pull). The jump fit was rewritten after that run.
- Falling is a little faster in reality than in the model, so we land up to 0.8 body heights lower than expected.
- The run key is known but never used (`self.fast` is always False): at full speed creatures appear too late to dodge.
- Briefs with "run ... avoid", "obstacles" or "road" are routed to other skills before `platform` is tried.

## Tried, don't repeat

- LittleJS's platformer example: too slow without a graphics card ("runs too slowly here to be tested" on the busy computer). Perhaps fine on a free one.
- `meth-meth-method/super-mario`: after a death nothing starts again.
- A penalty for every earlier death at a jump, added up without limit: it made us brake at the edge and fall. It is now small and capped.
- Always running, and judging creatures by one picture right beside us: both caused deaths.
- Celeste Classic was not added. The page `practice_mod.html` is a PICO-8 build, and its room number is hard to read from outside.

## Tools without a browser (`lab/dev/`)

- `scroll_sim.py`: a small platformer of our own. `python lab/dev/scroll_sim.py harness 0,1,2,3 60`
- `scroll_deaths.py`: the last decisions before each death in its output.
- `scroll_replay.py`: what the skill sees on pictures saved with `--record`. The keys are the recorded ones, so its planning means nothing.

## Next steps, in order

1. Play `platformer` on seeds 10 and 11 (60 s): both must give 16.
2. Measure "before" with `v08` and "after" with `work` on `mariohtml5` and `clarity`, seeds 10 and 11, 60 s, with `--record`.
3. Replay the pictures and check `regain()`: are we marked after growing and shrinking? Keep it or take it out.
4. Fix the standstill in `clarity`, then jump-through platforms, then the map after a win.
5. Check reply times on a free computer: 45 to 65 ms of processor time in the simulator on the busy one, 80 to 100 for the slowest twentieth.
6. 600-second runs of both practice games on two seeds, before and after. Then `mariojs`, once, untouched. Then add ladders, springs, moving
   platforms, and Celeste if there is time.
