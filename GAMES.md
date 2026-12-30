# Games tested

37 games. The same list with goals and links is in [games/games.csv](games/games.csv), which opens as a spreadsheet.

- **Baseline** and **Now** are average points over 3 one-minute runs: the first agent, then the best one.
- **Score** puts every game on one scale. 1.00 is our rough guess at a good one-minute run, not a measured human score.
- The [README](README.md#results-so-far) has the scores that were confirmed on fresh runs.
- This file is made by `python lab/catalog.py`. Please don't edit it by hand.

## The starting 20

Average score: 0.08 at baseline, 0.65 now, with v08.

| Game | Type | Controls | Baseline | Now | Gain | Score |
|---|---|---|--:|--:|---|--:|
| [Gauntlet](https://github.com/jakesgordon/javascript-gauntlet) | Adventure | Press 1, 2, 3 or 4 to choose a hero. Arrow keys move, hold Space to fire, Enter uses a potion. | 0 | 2,097 | From 0 | 1.00 |
| [Tetris](https://github.com/jakesgordon/javascript-tetris) | Puzzle | Press Space to start, and again after a game ends. Left and right arrows move the piece, up rotates it, down drops it faster. | 97 | 1,443 | 14.9 times | 1.00 |
| [Tiny Platformer](https://github.com/jakesgordon/javascript-tiny-platformer) | Platformer | Left and right arrows move, Space jumps. | 2 | 16 | 8.0 times | 1.00 |
| [Floppy Bird](https://github.com/nebez/floppybird) | Arcade | Click or press Space to flap; click replay after a crash. | 0 | 37 | From 0 | 1.00 |
| [Astray](https://github.com/wwwtyro/Astray) | Puzzle | Use the arrow keys to move the ball. | 0 | 4 | From 0 | 1.00 |
| [T-Rex Runner](https://github.com/wayou/t-rex-runner) | Runner | Press Space to start, to jump and to restart after a crash. Down arrow ducks. | 56 | 653 | 11.7 times | 0.98 |
| [Tower Building](https://github.com/iamkun/tower_game) | Arcade | Click Start, then click to drop a block. | 100 | 475 | 4.8 times | 0.90 |
| [Snakes](https://github.com/jakesgordon/javascript-snakes) | Arcade | Arrow keys and Enter choose in the menu; arrow keys steer the snake. | 0 | 840 | From 0 | 0.89 |
| [HTML5 Pacman](https://github.com/daleharvey/pacman) | Arcade | Press N to start a new game. Arrow keys steer. | 70 | 1,080 | 15.4 times | 0.78 |
| [Rainbow Claw](https://github.com/js13kGames/games/tree/b83a9e26601a5b4c03105f7e047465d01d7216b7/games/rainbow-claw) | Arcade | Left and right arrows move the claw. Space or click drops it, and continues on other screens. | 0 | 1,039 | From 0 | 0.75 |
| [Breakout](https://github.com/jakesgordon/javascript-breakout) | Arcade | Space to start. Left and right arrows move the paddle. | 415 | 1,792 | 4.3 times | 0.60 |
| [Space Invaders](https://github.com/dwmkerr/spaceinvaders) | Shooter | Press Space to start, to fire and to play again. Left and right arrows move. | 127 | 227 | 1.8 times | 0.57 |
| [2048](https://github.com/gabrielecirulli/2048) | Puzzle | Arrow keys slide all tiles. Click Try again after a loss. | 1,432 | 2,788 | 1.9 times | 0.56 |
| [Outrun Racer](https://github.com/jakesgordon/javascript-racer) | Racing | Up arrow accelerates, down brakes, left and right steer. | 286 | 2,399 | 8.4 times | 0.48 |
| [Radius Raid](https://github.com/jackrugile/radius-raid-js13k) | Shooter | Click Play. WASD or arrow keys move, the mouse aims, hold the left button to fire. After a game over, click Play again. | 0 | 718 | From 0 | 0.48 |
| [Pong](https://github.com/jakesgordon/javascript-pong) | Sports | Press 1 to start a one-player game. Q moves your left paddle up and A moves it down. | 0 | 1.7 | From 0 | 0.42 |
| [Boulder Dash](https://github.com/jakesgordon/javascript-boulderdash) | Puzzle | Use the arrow keys to move. | 0 | 47 | From 0 | 0.31 |
| [Minesweeper](https://github.com/kubowania/minesweeper) | Puzzle | Left-click uncovers a square, right-click flags a mine. | 17 | 22 | 1.3 times | 0.30 |
| [Elematter](https://github.com/jackrugile/elematter-js13k) | Strategy | Click an empty tile and pick a tower to build it; click a tower to upgrade or sell it. Click Play to start the waves. | 0 | 0 | Not scoring yet | 0.00 |
| [Path to Glory](https://github.com/js13kGames/games/tree/b83a9e26601a5b4c03105f7e047465d01d7216b7/games/path-to-glory) | Action | Arrow keys or WASD move. Space rolls. Left click strikes, hold left click to charge a heavy attack, right click or Shift blocks. A short tutorial comes first. | 0 | 0 | Not scoring yet | 0.00 |

## Added by students

| Game | Type | Controls | Baseline | Now | Gain | Score |
|---|---|---|--:|--:|---|--:|
| [Star Drift](https://github.com/welcomeansh09-crypto/star-drift) | Shooter | Click Play to start. Arrow keys or WASD fly the ship, or move the mouse to fly it. After a game over, click Play again. | 145 | 433 | 3.0 times | 0.48 |
| [Generic Space Shooter](https://github.com/Jafnee/Generic-Space-Shooter) | Shooter | Click Start Game in the menu. Up and down arrows move the ship, hold Space to shoot. The mouse also moves it, and holding the left button shoots. P pauses. After a game over, click Restart. | 0 | 2,955 | From 0 | 0.37 |
| [racer (js13k)](https://github.com/js13kGames/games/tree/main/games/racer) | Racing | Arrow keys drive: up accelerates, down brakes, left and right steer. X is turbo, Z is the handbrake. Press X to start. When the race is over, press Z to restart. | 20 | 364 | 18.2 times | 0.30 |
| [Your Car Is the Worst](https://github.com/js13kGames/games/tree/main/games/a-driving-game-where-actually-your-car-is-the-worst) | Racing | Press the left or right arrow once to move one lane over. Hold the up arrow to accelerate, press down to brake. Press any key to start, and to play again after a crash. | 22 | 304 | 13.7 times | 0.25 |
| [Rainbow Dash Runner](https://js13kgames.com/2026/games/rainbow-dash-runner) | Runner | The game starts by itself. Left and right arrows change lanes. Up arrow or Space jumps. Click to play again after a game over. | 42 | 38 | 0.9 times | 0.25 |
| [Unicorn Flip](https://js13kgames.com/2026/games/unicorn-flip) | Runner | Press Space or click to start, to flip gravity, and to play again after a game over. | 120 | 116 | Same | 0.23 |
| [Kandi Runner](https://github.com/straker/endless-runner-html5-game/tree/master/part3) | Runner | Click Start Game to begin. Space jumps, and a longer press jumps higher. Click Try again after a game over. | 0 | 53 | From 0 | 0.18 |
| [Balloon Pop](https://github.com/maaz-star/BallonPop) | Reaction | Click a balloon to pop it. Click Start Game to start, and Play Again after a round. | 3.7 | 6 | 1.6 times | 0.17 |
| [track 404](https://github.com/js13kGames/games/tree/main/games/track-404) | Racing | Left and right arrow keys steer the car, Space boosts its speed. Click the page to start, and to play again after a game. | 6 | 7 | 1.2 times | 0.04 |
| [Catch the Falling Object](https://github.com/luma-xdev/catch-the-falling-object) | Reaction | Hold the left mouse button and drag left and right across the game area to move the basket, or press the left and right arrows: each press is one step. Click Start Game to start, and Play Again after a round. | 0 | 2 | From 0 | 0.03 |
| [Whack-A-Mole](https://github.com/SiliconValley007/Whack-A-Mole) | Reaction | Click a mole to hit it. Click Play to start and Play Again after a round. The first time there is a short lesson: click Next, then Practice, or click Skip. P or Escape pauses. | 0 | 0 | Not scoring yet | 0.00 |

## The real Kaggle games

The competition has 32 games. These 4 are published as samples. **The other 28 are secret**, and 16 of those decide the final ranking.
The competition's own files aren't here: download them from its Data tab after joining, and please don't share them.

| Game | Type | Controls | Goal | Score | Our skill | Our score in Kaggle's official runner |
|---|---|---|---|---|---|---|
| Asteroid Capitalist | Shooter | WASD or arrows fly, the mouse aims, hold left button to fire | Shoot rival ships and stay alive | Money earned from kills | dogfight | $8,430 of 5,760 (1.00) |
| Blarglike | Dungeon | Arrows move one square at a time, R restarts | Collect nutrients and take the stairs before the battery runs out | Floor number times nutrients | crawl | 6,426 of 902 (1.00) |
| Cavebots | Strategy | Left-click digs, right-click moves the Core, Q W E R build, arrows scroll | Dig, build and hold off attacks | Seconds the Core survives | command | 464 s and 400 s of 600 (0.77 and 0.67) |
| Off Line | Arcade | Space starts, arrows steer | Stay on the line, collect blue, avoid orange | Time on the line | follow | 3,437 of 781 (1.00) |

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

## Waiting to be tested

43 games suggested by students that nobody has added yet. Pick one, and see [how to add a game](CONTRIBUTING.md#add-a-game). To suggest one, add a line to
[games/waiting.csv](games/waiting.csv). A game leaves this list by itself once it is added.

| Game | Type | Controls | What it is |
|---|---|---|---|
| [Vex 3](https://www.crazygames.com/game/vex-3) | Platformer | Not checked yet | Stickman obstacle course |
| [Vex 4](https://www.crazygames.com/game/vex-4) | Platformer | Not checked yet | Stickman obstacle course, harder |
| [Vex 5](https://www.crazygames.com/game/vex-5) | Platformer | Not checked yet | More stickman parkour |
| [Geometry Dash](https://geometrydash.io/) | Runner | Not checked yet | Jump over obstacles to the rhythm |
| [Slope](https://www.crazygames.com/game/slope) | Racing | Left and right arrows steer | Roll a ball down a 3D course |
| [Slope 2](https://www.crazygames.com/game/slope-2) | Racing | Not checked yet | Fast 3D ball racing |
| [Run 2](https://www.coolmathgames.com/0-run-2) | Runner | Not checked yet | Run through tunnels and change gravity |
| [Run 3](https://run3.io/) | Runner | Left and right arrows move, up jumps | Run through space tunnels and jump the gaps |
| [Bob the Robber](https://www.crazygames.com/game/bob-the-robber) | Stealth | Not checked yet | Sneak past guards |
| [Basketball Legends](https://www.crazygames.com/game/basketball-legends-2020) | Sports | Not checked yet | Basketball matches |
| [Soccer Skills World Cup](https://www.crazygames.com/game/soccer-skills-world-cup) | Sports | Not checked yet | Soccer with directional movement |
| [Rooftop Snipers](https://www.crazygames.com/game/rooftop-snipers) | Shooter | Not checked yet | Two-player shooting |
| [G-Switch 3](https://www.crazygames.com/game/g-switch-3) | Runner | Not checked yet | Switch gravity to keep running |
| [Eggy Car](https://www.crazygames.com/game/eggy-car) | Racing | Not checked yet | Drive without dropping the egg |
| [Happy Wheels](https://totaljerkface.com/happy_wheels.tjf) | Platformer | Not checked yet | Physics obstacle courses |
| [Drive Mad](https://www.crazygames.com/game/drive-mad) | Racing | Not checked yet | Tricky vehicle challenges |
| [Big Tower Tiny Square](https://www.crazygames.com/game/big-tower-tiny-square) | Platformer | Not checked yet | Precision jumps up a tower |
| [Fireboy and Watergirl](https://www.coolmathgames.com/0-fireboy-and-watergirl-forest-temple) | Puzzle | Arrow keys move Fireboy | Solve puzzles with two characters |
| [Fireboy and Watergirl 2](https://www.coolmathgames.com/0-fireboy-and-watergirl-2-light-temple) | Puzzle | Not checked yet | More two-character puzzles |
| [Duck Life](https://www.crazygames.com/game/duck-life) | Racing | Not checked yet | Train and race a duck |
| [World's Hardest Game](https://www.crazygames.com/game/worlds-hardest-game) | Maze | Not checked yet | Reach the end without touching a dot |
| [Wheelie Bike](https://www.crazygames.com/game/wheelie-bike) | Racing | Not checked yet | Balance a bike on one wheel |
| [Super Tunnel Rush](https://www.crazygames.com/game/super-tunnel-rush) | Racing | Not checked yet | Dodge walls in a fast tunnel |
| [Fancy Pants Adventure](https://www.crazygames.com/game/fancy-pants-adventure-world-1) | Platformer | Not checked yet | Cartoon platforming |
| [Getaway Shootout](https://www.crazygames.com/game/getaway-shootout) | Racing | Not checked yet | Race to the getaway |
| [Elastic Man](https://www.crazygames.com/game/elastic-man) | Toy | Not checked yet | Stretch a rubbery face |
| [Moto X3M](https://moto-x3m.com/) | Racing | All four arrow keys | Motorcycle stunts against the clock |
| [Krillion](https://krillion.io/) | Not checked yet | Not checked yet | The daily dive |
| [LibreCorsa](https://librecorsa.org/) | Racing | Not checked yet | Free, open-source racing simulator |
| [Cork7](https://cork7.com/) | Sports | Not checked yet | Skiing, alone or against others |
| [Daily Holes](https://dailyholes.com/) | Not checked yet | Not checked yet | Not checked yet |
| [Retro Bowl](https://retrobowlfree.io/) | Sports | Not checked yet | American football with retro graphics |
| [Cookie Clicker](https://orteil.dashnet.org/cookieclicker/) | Clicker | Not checked yet | Click to bake cookies and buy upgrades |
| [OpenGuessr](https://openguessr.com/) | Geography | Not checked yet | Guess where a street view was taken |
| [Wordle](https://www.nytimes.com/games/wordle/index.html) | Word | Not checked yet | Guess the five-letter word |
| [Newyorkcillion](https://newyorkcillion.com/) | Not checked yet | Not checked yet | The daily descent |
| [Kvellion](https://kvellion.losttribe.gg/) | Trivia | Not checked yet | Free daily Jewish trivia |
| [Fermi](https://fermi.gg/) | Not checked yet | Not checked yet | Not checked yet |
| [Quizzara](https://quizzara.com/) | Not checked yet | Not checked yet | Daily and endless game for Krillion fans |
| [Fermi Estimation Game](https://www.tradermath.org/market-games/fermi-estimation-game/) | Trivia | Not checked yet | Estimate quantities |
| [Drift Boss](https://www.coolmathgames.com/0-drift-boss) | Racing | Not checked yet | Drift round corners without falling off |
| [PolyTrack](https://www.kodub.com/apps/polytrack) | Racing | Not checked yet | Low-poly racing with loops and jumps |
| [Celeste Classic](https://celesteclassic.github.io/) | Platformer | Arrows move, X and C act | Pixel platformer with hard levels |

## Suggested, but can't be tested here

These are live multiplayer games. The lab plays a private offline copy of each game, and these need a server and other players. Please
don't point the agent at the real servers: it would be playing against real people, and many such sites don't allow bots.

| Game | Type | What it is |
|---|---|---|
| [Slither.io](https://slither.io/) | Arena | Grow a snake and cut off other players |
| [Bloxd.io](https://bloxd.io/) | Sandbox | Block-building modes, parkour and Bedwars |
| [Agar.io](https://agar.io/) | Arena | Absorb smaller cells and dodge bigger ones |
| [Shell Shockers](https://shellshock.io/) | Shooter | First-person shooter with eggs |
| [Krunker.io](https://krunker.io/) | Shooter | Fast pixel shooter with quick matches |
| [Diep.io](https://diep.io/) | Shooter | Upgrade a tank by shooting shapes and players |
| [Venge.io](https://venge.io/) | Shooter | 3D shooter with hero abilities |
| [ZombsRoyale.io](https://zombsroyale.io/) | Shooter | 2D battle royale for 100 players |
| [Deeeep.io](https://deeeep.io/) | Arena | Eat and evolve from a tiny fish |
| [Hole.io](https://hole-io.com/) | Arena | Swallow a city with a growing hole |
