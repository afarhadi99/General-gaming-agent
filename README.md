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

All scores are from **full 10-minute games**, the length the competition plays, on two seeds. 1.00 is our own target for a good player.

| Version | 20 starting games | 12 games it had never seen |
|---|---|---|
| Baseline | 0.06 | |
| 8 | 0.52 | 0.105 |
| 11 | 0.84 | |
| 15 | | 0.117 |
| 17 | 0.94 | |
| **20** | **0.97** | not tested yet |

**The right-hand column matters most**, because the final ranking uses 16 secret games. We are very good at games we prepared for and still weak at new ones.
In the exam, a third of all time went to choosing the wrong skill or missing a control, a quarter to menus and "Game over" pages, and none to playing badly
with the right skill. So since version 18 every game goes through the same steps, whatever its kind
(see below). If you improve the agent, test it on a game it has never met.

[GAMES.md](GAMES.md) has the results for every game. Of the starting 20, only Radius Raid (0.49) is clearly below its target.

A replay with the same seed gives the same game: in our last full check, all 20 scores repeated exactly over 10 minutes, with random loading delays added.

Version 8 was also checked on seeds 100 to 107, which were never used to build or judge a version. Points, averaged over 8 one-minute runs:

| Game | Baseline | Version 8 | Gain |
|---|---|---|---|
| Pacman | 73 | 1,072 | 14.8 times |
| Tetris | 105 | 1,243 | 11.8 times |
| Snakes | 0 | 2,340 | from 0 |
| Boulder Dash | 0 | 55 | from 0 |

Two runs of each were played twice, and gave exactly the same score.

**Kaggle's own four games, version 20, played for 10 minutes on Kaggle in its own scoring program**, with a graphics card and Drex Max (one run, December 30.
Not a Kaggle score: the program doesn't tell it to us, so we read it off the pictures):

| Game | Score | Kaggle's reference | Share |
|---|---|---|---|
| Off Line | at least 1,520 | 781 | 1.00 |
| Blarglike | 6,426 | 902 | 1.00 |
| Cavebots | 600 s, no defeat | 600 s | 1.00 |
| Asteroid Capitalist | $5,250 | 5,760 | 0.91 |

Luck plays a part: Asteroid gave between $4,910 and $8,630 in other runs, and earlier versions of the Cavebots skill lost after 271 to 579 seconds.

## How it plays any game

Most games have the same parts: a way to start, something we steer, something to reach or hit, something to avoid, and a score. So one shared layer handles
them for every game: it gets into play and back into play, finds the score on the screen, learns what we steer and what is good or bad, and picks a skill.
While a skill sees what it plays with, the layer leaves it alone. If the skill earns nothing, the next one gets a turn, and at the end a general player.

**With a graphics card, a decision model helps:** [Drex Max](https://www.kaggle.com/models/nace-ai/drex-max), recommended by the organisers. It picks one of at
most 16 options in about 0.15 seconds while our code goes on playing. We measured what it is good for before using it:

| Question | Our code | Drex Max |
|---|---|---|
| Is this the game, or a menu or end page? (55 pictures) | 89% right | **96% right** |
| Which skill fits this brief? (124 briefs) | **90% right** | 88% right |
| Playing where no skill fits: our general player, or Drex choosing where to go (19 games, points as a share of the best) | 0.54 | **0.75** |

So Drex judges pages, plays where no skill fits, and suggests the next skill after one has failed. If a score can be read, it and our own general player each
get 50 seconds, and the better one stays. The table was measured on small games of our own, one or two runs each. How good its suggestions for the next skill are
has not been measured yet. Without a graphics card nothing of it is
needed, and the agent plays with its skills alone.

## Submitting to Kaggle

    python submit/build_notebook.py              # writes submit/submission.ipynb from harness/

Import that notebook on Kaggle, attach the competition's data, turn the internet off, choose the accelerator **RTX Pro 6000** even for an agent without a model (see below), press **Save & Run
All**, then **Submit to Competition**. Each team gets one submission a day, and the score takes 6 to 7 hours.

| Submitted | Version | Public score |
|---|---|---|
| 29 December 2026 | Version 8 | 0.065 (rank 3,432 of 4,005) |
| 30 December 2026 | Version 14 | 0.170 (rank 2,643 of 4,032) |
| 31 December 2026 | Version 20, the first with a graphics card and Drex Max | 0.286 (rank 2,342 of 4,097) |
| 1 January 2027 | Version 21, the first with a vision model (Qwen3.8-Flash-Next) | **0.353** (rank 1,793 of 4,185) |

For comparison: the median team has 0.334 and the best has 0.598. Kaggle's public score covers the 4 published games and 12 secret ones. Version 8 played the
published games badly and had almost nothing for the secret ones. Version 14 did better, but not as well as our own tests of the published games promised: they
alone should have given about 0.23. We found the likely reason: we had submitted
without an accelerator.

Version 21's 0.353 is about 5.6 of 16 points. The four published games should bring about 3.9 of them, so each of the twelve secret ones brings about 0.15 now, against 0.06 with
version 20. That is an estimate: Kaggle doesn't tell the points of single games. The same version scores up to about 0.035 more or less from one submission to the next.

**Always submit with the accelerator on.** Without a graphics card, Kaggle's computers draw three of the four published games at only 0.3 of real speed,
and the competition's own program stops every game after 14 real minutes. An agent then plays about 4 of its 10 minutes. We measured this by running that
program ourselves (`submit/build_gateway_check.py`); on the RTX Pro 6000 machine, the games we timed ran at full speed. 

## Repeating a result

    python lab/evaluate.py v07 --games pacman --seeds 100,101,102,103,104,105,106,107
    python lab/evaluate.py v00 --games pacman --seeds 100,101,102,103,104,105,106,107
    python lab/repeat.py v07 pacman,tetris 4     # plays the same seed 4 times at once and compares every picture

The same version and seed should give the same game, even on a busy computer, because the game runs on its own clock. If you ever see
one that doesn't, please open an issue. `LAB_SLOW=0.1` in front of the last command adds random loading delays, as a harder test. A different
browser build or operating system can draw letters or curves slightly differently, which may change some runs.

| Seeds | Used for |
|---|---|
| 0 to 2 | Judging rounds (0 and 1 from now on) |
| 10 to 17 | Practice while writing a change |
| 100 to 107 | `confirm` only |

The held-out games (`HELD` in `lab/loop.py`) have now been looked at once. Use new ones for the next check.

## Worth knowing

- **1.0 is a target we set**, a rough guess at a good human's 10 minutes (`human10` in `games/games.json`). Nobody measured it. Kaggle has its
  own targets for its own games.
- **Rounds are judged on 10-minute runs**, seeds 0 and 1. One-minute runs, against the smaller `human` target, are only for quick checks.
- **The skills use no AI model.** They are ordinary code that reads the screen. On Kaggle a decision model helps where no skill fits (see above).
- **The agent is never told which game it is playing** and never sees a score. A test fails if a game's name appears in its code.
- **The games are not in this repository.** They belong to their authors. `games/files/` is ignored by git: please keep it so.
- **Some games can't be added:** ones that need a login, a server or other players.

## Licence

The code here is under the [MIT licence](LICENSE). Most score hooks come from the MIT-licensed klaus-gamer test set: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
