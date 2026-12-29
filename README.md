# Harness lab

A game-playing agent that improves itself, one tested change at a time. It plays 20 browser games under the timing rules of
Kaggle's Generalist Gaming Agent competition, and any web game you add by link.

**Want to add a game?** Read [CONTRIBUTING.md](CONTRIBUTING.md). It takes a link, one command and a pull request.

**What has been tested?** [GAMES.md](GAMES.md) lists every game with its controls and results.

**Using a coding agent?** It should read [AGENTS.md](AGENTS.md).

## Setup

You need Python 3.11 or newer, git, and `ffmpeg` for the replays.

    python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    playwright install chromium
    python games/fetch.py            # downloads the games at fixed versions, about 200 MB
    python ui/serve.py               # the monitoring page: http://localhost:8080

The page shows scores straight away. Replays appear for the versions you play yourself, for example
`python lab/evaluate.py v07` (about 15 minutes) or `python lab/evaluate.py v07 --games pacman`.

## The loop

    python lab/loop.py report                    # what is weakest, and what has been tried
    # edit harness/
    python lab/loop.py round "title" "why"       # tests it on every game, then keeps it or puts the old one back
    python lab/loop.py confirm pacman            # replays the best version on fresh seeds
    python lab/loop.py heldout                   # plays games it was never tuned on
    python lab/loop.py add https://...           # adds any web game by link
    python lab/loop.py auto --rounds 5           # lets Claude Code write the changes, unattended (uses your account)
    python lab/loop.py tune --rounds 10          # tries random changes to harness/params.json, no model needed

A change is kept only if the average rises by 0.005 or more, the gain is unlikely to be luck, and nothing crashes or sends
an action the competition would refuse. Rejected versions stay in `versions/`.

## Folders

| Folder | What is in it |
|---|---|
| `harness/` | The agent being improved. This is what you would submit |
| `versions/` | Every version tried. `v00` is the baseline |
| `lab/` | The runner, the judge, the loop, and adding games by link |
| `games/` | Where each game comes from, its brief and how its score is read. Yours go in `games/added/` |
| `runs/` | Scores, replays and the history in `state.json` |
| `ui/` | The monitoring page |

## Results so far

**Version 7 is the best judged version.** Average over the 20 starting games: 0.08 at baseline, 0.48 with version 7.

`harness/` is ahead of it. It has five new skills that **have not been judged yet**. These are average points on practice seeds 10 to
17, the seeds they were built on, so expect them to change:

| Game | Before | With the new skill |
|---|---|---|
| Gauntlet | 70 | 2,095 |
| Floppy Bird | about 3 | 37 |
| Astray | 0.25 | 4.25 |
| Tiny Platformer | 5 | 16 |
| Path to Glory | 0 | 0 |

### Scores being measured again

On 29 December 2026 we found that loading could change what a game did on a very busy computer. Pacman was affected: one seed gave
1,740 points in most copies and 490 in another. The runner is fixed. **The scores for version 7 and earlier, including the ones below
and in [GAMES.md](GAMES.md), come from before the fix** and are being measured again.

Points on seeds 100 to 107, averaged over 8 one-minute runs, before the fix:

| Game | Baseline | Version 7 |
|---|---|---|
| Pacman | 73 | 1,104 |
| Tetris | 105 | 1,243 |
| Snakes | 0 | 2,340 |
| Boulder Dash | 0 | 55 |

On 6 games it was never tuned on, the average went from 0.03 to 0.13. Four of the six still score 0.

## Submitting to Kaggle

    python submit/build_notebook.py              # writes submit/submission.ipynb from harness/

Import that notebook on Kaggle, attach the competition's data, turn the internet off, leave the accelerator on None, press **Save & Run
All**, then **Submit to Competition**. Each team gets one submission a day, and the score takes about 6 hours.

| Submitted | Version | Public score |
|---|---|---|
| 29 December 2026 | Version 7 plus five skills not judged yet | Waiting |

## Repeating a result

    python lab/evaluate.py v07 --games pacman --seeds 100,101,102,103,104,105,106,107
    python lab/evaluate.py v00 --games pacman --seeds 100,101,102,103,104,105,106,107
    python lab/repeat.py v07 pacman,tetris 4     # plays the same seed 4 times at once and compares every picture

The same version and seed should give the same game, even on a busy computer, because the game runs on its own clock. If you ever see
one that doesn't, please open an issue. `LAB_SLOW=0.1` in front of the last command adds random loading delays, as a harder test. A different
browser build or operating system can draw letters or curves slightly differently, which may change some runs.

| Seeds | Used for |
|---|---|
| 0 to 2 | Judging rounds |
| 10 to 17 | Practice while writing a change |
| 100 to 107 | `confirm` only |

The held-out games (`HELD` in `lab/loop.py`) have now been looked at once. Use new ones for the next check.

## Worth knowing

- **1.0 is a target we set**, a rough guess at a good one-minute run. It is not a measured human score.
- **Runs last one minute.** The competition plays ten.
- **The agent uses no AI model yet.** It is ordinary code that reads the screen. A vision model could take over the games
  where the code has no matching skill.
- **The agent is never told which game it is playing** and never sees a score. A test fails if a game's name appears in its code.
- **The games are not in this repository.** They belong to their authors. `games/files/` is ignored by git: please keep it so.
- **Some games can't be added:** ones that need a login, a server or other players.

## Licence

The code here is under the [MIT licence](LICENSE). Most score hooks come from the MIT-licensed klaus-gamer test set: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
