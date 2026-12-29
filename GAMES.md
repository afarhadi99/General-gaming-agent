# Games tested

26 games. The same list with goals and links is in [games/games.csv](games/games.csv), which opens as a spreadsheet.

- **Baseline** and **Now** are average points over 3 one-minute runs: the first agent, then the best one.
- Some of these scores are being measured again: see the [README](README.md#scores-being-measured-again).
- **Score** puts every game on one scale. 1.00 is our rough guess at a good one-minute run, not a measured human score.
- The [README](README.md#results-so-far) has the scores that were confirmed on fresh runs.
- This file is made by `python lab/catalog.py`. Please don't edit it by hand.

## The starting 20

Average score: 0.08 at baseline, 0.48 now, with v07.

| Game | Type | Controls | Baseline | Now | Gain | Score |
|---|---|---|--:|--:|---|--:|
| [Tetris](https://github.com/jakesgordon/javascript-tetris) | Puzzle | Press Space to start, and again after a game ends. Left and right arrows move the piece, up rotates it, down drops it faster. | 97 | 1,443 | 14.9 times | 1.00 |
| [T-Rex Runner](https://github.com/wayou/t-rex-runner) | Runner | Press Space to start, to jump and to restart after a crash. Down arrow ducks. | 57 | 663 | 11.6 times | 0.96 |
| [Tower Building](https://github.com/iamkun/tower_game) | Arcade | Click Start, then click to drop a block. | 100 | 475 | 4.8 times | 0.90 |
| [Snakes](https://github.com/jakesgordon/javascript-snakes) | Arcade | Arrow keys and Enter choose in the menu; arrow keys steer the snake. | 0 | 840 | From 0 | 0.89 |
| [Rainbow Claw](https://github.com/js13kGames/games/tree/b83a9e26601a5b4c03105f7e047465d01d7216b7/games/rainbow-claw) | Arcade | Left and right arrows move the claw. Space or click drops it, and continues on other screens. | 0 | 1,039 | From 0 | 0.75 |
| [HTML5 Pacman](https://github.com/daleharvey/pacman) | Arcade | Press N to start a new game. Arrow keys steer. | 70 | 833 | 11.9 times | 0.65 |
| [Breakout](https://github.com/jakesgordon/javascript-breakout) | Arcade | Space to start. Left and right arrows move the paddle. | 415 | 1,792 | 4.3 times | 0.60 |
| [Space Invaders](https://github.com/dwmkerr/spaceinvaders) | Shooter | Press Space to start, to fire and to play again. Left and right arrows move. | 127 | 227 | 1.8 times | 0.57 |
| [2048](https://github.com/gabrielecirulli/2048) | Puzzle | Arrow keys slide all tiles. Click Try again after a loss. | 1,432 | 2,788 | 1.9 times | 0.56 |
| [Outrun Racer](https://github.com/jakesgordon/javascript-racer) | Racing | Up arrow accelerates, down brakes, left and right steer. | 286 | 2,399 | 8.4 times | 0.48 |
| [Radius Raid](https://github.com/jackrugile/radius-raid-js13k) | Shooter | Click Play. WASD or arrow keys move, the mouse aims, hold the left button to fire. After a game over, click Play again. | 0 | 693 | From 0 | 0.46 |
| [Pong](https://github.com/jakesgordon/javascript-pong) | Sports | Press 1 to start a one-player game. Q moves your left paddle up and A moves it down. | 0 | 1.7 | From 0 | 0.42 |
| [Tiny Platformer](https://github.com/jakesgordon/javascript-tiny-platformer) | Platformer | Left and right arrows move, Space jumps. | 2 | 5 | 2.5 times | 0.42 |
| [Boulder Dash](https://github.com/jakesgordon/javascript-boulderdash) | Puzzle | Use the arrow keys to move. | 0 | 47 | From 0 | 0.31 |
| [Minesweeper](https://github.com/kubowania/minesweeper) | Puzzle | Left-click uncovers a square, right-click flags a mine. | 17 | 22 | 1.3 times | 0.30 |
| [Floppy Bird](https://github.com/nebez/floppybird) | Arcade | Click or press Space to flap; click replay after a crash. | 0 | 1.7 | From 0 | 0.14 |
| [Gauntlet](https://github.com/jakesgordon/javascript-gauntlet) | Adventure | Press 1, 2, 3 or 4 to choose a hero. Arrow keys move, hold Space to fire, Enter uses a potion. | 0 | 120 | From 0 | 0.08 |
| [Elematter](https://github.com/jackrugile/elematter-js13k) | Strategy | Click an empty tile and pick a tower to build it; click a tower to upgrade or sell it. Click Play to start the waves. | 0 | 1 | From 0 | 0.04 |
| [Astray](https://github.com/wwwtyro/Astray) | Puzzle | Use the arrow keys to move the ball. | 0 | 0 | Not scoring yet | 0.00 |
| [Path to Glory](https://github.com/js13kGames/games/tree/b83a9e26601a5b4c03105f7e047465d01d7216b7/games/path-to-glory) | Action | Arrow keys or WASD move. Space rolls. Left click strikes, hold left click to charge a heavy attack, right click or Shift blocks. A short tutorial comes first. | 0 | 0 | Not scoring yet | 0.00 |

## Added by students

None yet. [Add the first one](CONTRIBUTING.md#add-a-game).

## Held out

The agent was never tuned on these. They show how well it copes with a game it hasn't met.

| Game | Type | Controls | Baseline | Now | Gain | Score |
|---|---|---|--:|--:|---|--:|
| [Kaboom](https://github.com/pwmarcz/kaboom) | Puzzle | Left-click reveals a square, right-click flags a mine. Click New game after a loss. | 0 | 33 | From 0 | 0.55 |
| [Delta](https://github.com/jakesgordon/javascript-delta) | Shooter | Press Space to start. Arrow keys move, hold Space to shoot. | 300 | 400 | 1.3 times | 0.20 |
| [The Binding](https://github.com/liyupi/binding-of-isaac-webgame) | Action | Click the start button or press Enter. WASD moves, arrow keys shoot, P pauses. | 0 | 0 | Not scoring yet | 0.00 |
| [Runekeeper](https://github.com/arikwex/runekeeper) | Strategy | Hold the left mouse button and draw a rune shape in the dark area at the bottom: the left half moves the stone up and down, the right half sideways. | 0 | 0 | Not scoring yet | 0.00 |
| [Black Hole Square](https://github.com/Quinten/black-hole-square) | Puzzle | Drag left to start. Click a square to use it. Drag right to reset the puzzle, drag left to skip it. | 0 | 0 | Not scoring yet | 0.00 |
| [Monkey Warp](https://github.com/cstoquer/MonkeyWarp) | Platformer | WASD moves, K jumps and confirms, hold L to aim the banana and press L again to warp to it, Enter pauses. | 0 | 0 | Not scoring yet | 0.00 |
