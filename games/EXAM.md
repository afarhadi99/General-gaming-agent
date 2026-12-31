# The exam

The games with `"group": "held_out"` in `games/added/` on this branch are an exam. Nobody practises on them or looks at how the
agent plays them. Each version plays them once: 600 seconds, seeds 0 and 1.

**From 31 December 2026 the exam is 11 games, not 12.** `spacebarclicker` is left out, because it became a practice game on main after
versions 8, 10 and 15 had played it. Old and new versions are compared on the same 11. The old averages below are worked out again
from the saved results; nothing was played again.

| Version | Mean of the 11 | Seed 0 | Seed 1 | Earlier mean of 12 |
|---|---|---|---|---|
| v08 | 0.102 | 0.097 | 0.108 | 0.105 |
| v10 | 0.137 | 0.136 | 0.138 | 0.126 |
| v15 | 0.127 | 0.132 | 0.121 | 0.117 |

- 1.0 means the target was reached. The targets are estimates, so these numbers are not on the same scale as a Kaggle score.
- General lessons from version 15's runs, without games' names, were passed on to those who improve the agent. Results of later versions
  are therefore slightly less blind.
- js13kGames is ruled out as a source of practice games, because most exam games come from it.
