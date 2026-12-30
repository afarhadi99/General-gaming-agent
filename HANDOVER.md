# Handover: boards of coloured pieces (branch `game/match`)

The next session knows only this branch. Read `AGENTS.md` first. Goal: 600-second runs, on seeds 10 to 17 only, never tuned to one game.

## What is here

| File | What it does |
|---|---|
| `harness/match.py` | `Board` finds the grid (square, or shifted every other row) and sorts pieces by look. Three skills use it: `Swaps`, `Groups`, `Shots`. `pieces()` picks one from the brief |
| `harness/popplan.py` | Plans a whole game of "remove groups of one colour" |
| `harness/spin.py` | A wheel in the middle that we turn while blocks fall on it. Used when the brief has no mouse |
| `lab/dev/` | Offline tools, see below |
| `games/added/*.json` | Six new games |

Shared files touched: one line in `KINDS` (brief.py), one line and an import in `route()` (skills.py), and `self.length` (seconds in the game) in
`new_game` (agent.py). The kind of every game in `games/games.json` was printed after the routing edit, and none of them is `match`.

## Scores measured in the lab

All at **60 seconds**. **No 600-second run has been made yet**, and no fair "before" either.

| Game | Kind | Seed 10 | Seed 11 | `human` / `human10` |
|---|---|---|---|---|
| match3gamehtml5 | swap | not played | 7800 | 3000 / 25000 |
| candycrush | swap, by drag and drop | not played | 424 | 120 / 1200 |
| jsame4k | click a group | 6062 (older code) | 8984 | 2000 / 5000 |
| bubbleshooterhtml5 | bubble shooter | 21200 (older code) | 19100 | 6000 / 20000 |
| hextris | turn a wheel | not played | 268 | 400 / 8000 |
| **bejeweledgame** | swap, 30 moves | **not played** | **not played** | 900 / 2000 |

- Seed 11 was played with the harness code in this branch; the seed 10 results came from versions a little earlier. No refused actions or crashes.
- Before this work: the old agent took match3gamehtml5 for a snake game and scored 0 on seed 10, but that run was only 12 seconds. While filling in
  `first`, `v00` got 2100 there on seeds 0 and 1 (60 s). Nothing else was measured.
- `human` and `human10` are guesses, not measurements. Those of jsame4k were set after its 60-second score on seed 10 was known.
- Replies: median 30 to 190 ms and 95% 85 to 335 ms, on a computer with a load of about 50 on 4 cores. In the offline copies the agent's own work was
  6 to 40 ms (median). Hextris is the slowest. Measure again on an idle computer.
- The score reading was compared with the picture for jsame4k, bubbleshooterhtml5, candycrush and hextris: they agree. Not yet for the other two.

**bejeweledgame is the test game.** It has never been played. Its README and parts of its code were read to write the brief (scoring, 30 moves, buttons), but
nothing was tuned on it. Report its first result as it is, before changing anything. candycrush was meant to be the test, but its pictures were used
while writing the board finder, so it no longer counts as one.

## Scores in the offline copies (rough imitations, not lab results)

Swap: 11000 in 100 s. Groups: 8844 in 240 s. Shooter: 104700 in 600 s. Wheel, planning only: 12790 to 65649 in 600 s over six seeds, with 3 games lost.
The copies are simpler than the real games, so use them to compare ideas, not to predict scores.

## How the skills work, and what the brief changes

- **Swaps** plays every swap through in the head, and four of them one swap further. It values swaps that are left for later, because games end when none is.
  If the brief says "N moves", that matters much less. It tries dragging or clicking first, as the brief says, and changes over when nothing happens.
- **Groups** keeps improving a plan while it plays. If the brief says only the best game counts, it deals again when the plan can't beat the best so far.
- **Shots** follows every angle, bounces included. If the brief says the game is over when all are gone, it keeps a stock of about 30 balls until the last
  25 seconds, and waits for new rows.
- **Spin** reads the blocks along the middle of every side and plans the next three arrivals.
- **Starting again** (`Pieces.again`) tries buttons, the middle of the board and thin bars next to it, one at a time, and remembers what worked.
  In the lab only jsame4k has used it so far.

## Tried, and not worth trying again

- Greedy swapping, or always taking the top or bottom swap: games run dry early (in a simulation about 90 to 290 lines a game, against about 860 now).
- Weights of 1, 1.5, 2 and 3 for swaps left over, without looking a swap further: all worse than the present setting.
- More search in Groups: 8000 tries in 8 separate lines were under 1% better than in one line. More boards help more than more thinking.
- A stock of 60 or 90 balls in Shots: worse and riskier than 30. 14 was about as good.
- In Spin, one common falling speed for all blocks, or ignoring the height of the stack a block lands on: the wheel filled up within a minute or two.
  `STEEP` 1.2 and `PAIR` 3 or 8 were worse than the present values; `STEEP` .45 was about the same.
- Acting as soon as the board looks the same twice (Swaps): it can be the middle of an animation. Wait until no line is left on the board.
- `loop.py add` can't find the score of match3gamehtml5, because it is hidden inside a function. The file has a patch for it.

## Half done

- `first` is missing in all six files: `loop.py rescore <name>` was stopped, because every run waited very long for its turn. The files were written by
  hand after `loop.py add` had been run for two of the games. `lab/check_game.py` has not been run on them.
- `human10` is in the files, but this branch's `lab/evaluate.py` doesn't use it yet. The main branch's does.
- Hextris: the down arrow (blocks fall 4 times faster) is not used. It would bring the fast, high-scoring part of the game sooner.
- Games of falling coloured blocks steered with keys (columns, pairs) go to the ordinary falling-pieces skill, which knows nothing about colours.
- Never tried on a real game: boards that fill up again after a click, groups of at least three, a double click, columns that stay open.

## Next steps, in order

1. `python games/fetch.py --only match3gamehtml5 jsame4k bubbleshooterhtml5 hextris candycrush bejeweledgame` and `python tests/test_harness.py`.
2. First result of the test game, 60 and 600 seconds, seeds 10 and 11. Write it down before changing anything.
3. 600 seconds with `--record` on seeds 10 and 11 for the other five:
   `python lab/evaluate.py work --games match3gamehtml5,jsame4k,bubbleshooterhtml5,hextris,candycrush --seeds 10,11 --seconds 600 --jobs 2 --record`.
   Look at every game over and restart. Watch Hextris at full speed, and check that match3gamehtml5 presses New Game and never the button next to it that
   lets the computer play (a score from that would not be ours).
4. The same games, seeds and lengths with `v08` for an honest "before".
5. `python lab/loop.py rescore <name>` and `python lab/check_game.py games/added/<name>.json` for all six.
6. Fix what step 3 shows. Then try the down arrow in Hextris, and one more bubble shooter or group game nobody has tuned on.

## Offline tools

    python lab/dev/mock.py swap|pop|shoot <seed> <seconds> [print every n decisions]    # the whole agent on a rough copy of the game
    python lab/dev/wheel.py <seed> <seconds> [print every n decisions]                  # the same for the wheel
    python lab/dev/wheel_fast.py <seconds> [STEEP=.7 PAIR=5]                            # planning only, a game takes seconds
    python lab/dev/board.py picture.jpg                                                 # the grid the board finder reads

`mock.py` needs the shooter's sprites, so fetch the games first.
