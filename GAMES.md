# Games tested

62 games. The same list with goals and links is in [games/games.csv](games/games.csv), which opens as a spreadsheet.

- **Baseline** and **Now** are average points over two full 10-minute runs, the length Kaggle plays: the first agent, then the best one.
- **Score** puts every game on one scale. 1.00 is our rough guess at a good player's 10 minutes, not a measured human score.
- The [README](README.md#results-so-far) has the scores that were confirmed on fresh runs.
- This file is made by `python lab/catalog.py`. Please don't edit it by hand.

## The starting 20

Average score: 0.06 at baseline, 0.97 now, with v20.

| Game | Type | Controls | Baseline | Now | Gain | Score |
|---|---|---|--:|--:|---|--:|
| [HTML5 Pacman](https://github.com/daleharvey/pacman) | Arcade | Press N to start a new game. Arrow keys steer. | 95 | 20,335 | 214.1 times | 1.00 |
| [Space Invaders](https://github.com/dwmkerr/spaceinvaders) | Shooter | Press Space to start, to fire and to play again. Left and right arrows move. | 272 | 15,395 | 56.5 times | 1.00 |
| [2048](https://github.com/gabrielecirulli/2048) | Puzzle | Arrow keys slide all tiles. Click Try again after a loss. | 2,562 | 48,818 | 19.1 times | 1.00 |
| [Tower Building](https://github.com/iamkun/tower_game) | Arcade | Click Start, then click to drop a block. | 112 | 11,800 | 104.9 times | 1.00 |
| [Elematter](https://github.com/jackrugile/elematter-js13k) | Strategy | Click an empty tile and pick a tower to build it; click a tower to upgrade or sell it. Click Play to start the waves. | 12 | 320 | 26.7 times | 1.00 |
| [Boulder Dash](https://github.com/jakesgordon/javascript-boulderdash) | Puzzle | Use the arrow keys to move. | 75 | 1,366 | 18.2 times | 1.00 |
| [Breakout](https://github.com/jakesgordon/javascript-breakout) | Arcade | Space to start. Left and right arrows move the paddle. | 655 | 33,868 | 51.7 times | 1.00 |
| [Pong](https://github.com/jakesgordon/javascript-pong) | Sports | Press 1 to start a one-player game. Q moves your left paddle up and A moves it down. | 0 | 9 | From 0 | 1.00 |
| [Outrun Racer](https://github.com/jakesgordon/javascript-racer) | Racing | Up arrow accelerates, down brakes, left and right steer. | 8,832 | 55,284 | 6.3 times | 1.00 |
| [Snakes](https://github.com/jakesgordon/javascript-snakes) | Arcade | Arrow keys and Enter choose in the menu; arrow keys steer the snake. | 0 | 287,260 | From 0 | 1.00 |
| [Tetris](https://github.com/jakesgordon/javascript-tetris) | Puzzle | Press Space to start, and again after a game ends. Left and right arrows move the piece, up rotates it, down drops it faster. | 220 | 16,020 | 72.8 times | 1.00 |
| [Tiny Platformer](https://github.com/jakesgordon/javascript-tiny-platformer) | Platformer | Left and right arrows move, Space jumps. | 2 | 16 | 8.0 times | 1.00 |
| [Floppy Bird](https://github.com/nebez/floppybird) | Arcade | Click or press Space to flap; click replay after a crash. | 0 | 148 | From 0 | 1.00 |
| [T-Rex Runner](https://github.com/wayou/t-rex-runner) | Runner | Press Space to start, to jump and to restart after a crash. Down arrow ducks. | 70 | 6,930 | 99.7 times | 1.00 |
| [Astray](https://github.com/wwwtyro/Astray) | Puzzle | Use the arrow keys to move the ball. | 0.5 | 13 | 26.0 times | 1.00 |
| [Path to Glory](https://github.com/js13kGames/games/tree/b83a9e26601a5b4c03105f7e047465d01d7216b7/games/path-to-glory) | Action | Arrow keys or WASD move. Space rolls. Left click strikes, hold left click to charge a heavy attack, right click or Shift blocks. A short tutorial comes first. | 0 | 20,550 | From 0 | 1.00 |
| [Rainbow Claw](https://github.com/js13kGames/games/tree/b83a9e26601a5b4c03105f7e047465d01d7216b7/games/rainbow-claw) | Arcade | Left and right arrows move the claw. Space or click drops it, and continues on other screens. | 0 | 38,090 | From 0 | 1.00 |
| [Minesweeper](https://github.com/kubowania/minesweeper) | Puzzle | Left-click uncovers a square, right-click flags a mine. | 26 | 78 | 3.1 times | 0.98 |
| [Gauntlet](https://github.com/jakesgordon/javascript-gauntlet) | Adventure | Press 1, 2, 3 or 4 to choose a hero. Arrow keys move, hold Space to fire, Enter uses a potion. | 0 | 10,180 | From 0 | 0.95 |
| [Radius Raid](https://github.com/jackrugile/radius-raid-js13k) | Shooter | Click Play. WASD or arrow keys move, the mouse aims, hold the left button to fire. After a game over, click Play again. | 538 | 7,358 | 13.7 times | 0.49 |

## Added later

| Game | Type | Controls | Baseline | Now | Gain | Score |
|---|---|---|--:|--:|---|--:|
| [Bejeweled](https://github.com/38AI61/bejeweled-game) | Puzzle | Click a gem and then the one next to it, or drag it there, to swap them. A swap that makes no line does not count. The Shuffle button mixes the gems for free. Click New Game to start again, or Play again after a game ends. | – | 3,930 | Not compared | 1.00 |
| [Bubble Shooter](https://github.com/rembound/Bubble-Shooter-HTML5) | Puzzle | The mouse aims. Click to shoot. Bubbles bounce off the side walls. After a game, click to start again. | – | 160,550 | Not compared | 1.00 |
| [Hextris](https://github.com/Hextris/hextris) | Puzzle | Press Enter to start and to play again; during a game it begins a new one. Left and right arrows turn the hexagon by one side per press. Hold the down arrow to make the blocks fall faster. Space or P pauses. | – | 36,564 | Not compared | 1.00 |
| [JSame4k](https://github.com/gaborbata/jsame4k) | Puzzle | Move the mouse over a group to mark it, and click to remove it. Click New Game in the bar under the field to start again. | – | 10,106 | Not compared | 1.00 |
| [Match 3](https://github.com/rembound/Match-3-Game-HTML5) | Puzzle | The game starts by itself. Click a tile and then a neighbour, or drag a tile onto its neighbour, to swap them. A swap that makes no line is undone. Show Moves marks the possible swaps. New Game starts again and sets the score to 0. | – | 70,700 | Not compared | 1.00 |
| [track 404](https://github.com/js13kGames/games/tree/main/games/track-404) | Racing | Hold the left or right arrow key to steer the car, hold Space to boost its speed. Click the page to start, and to play again a few seconds after a game over. P pauses. | – | 1,061 | Not compared | 1.00 |
| [canvas-game-bootstrap](https://github.com/jlongster/canvas-game-bootstrap) | shooter | The game starts by itself. Hold the arrow keys or WASD to move, hold Space to shoot. The Play Again button starts a new game after a game over. | 333 | 18,667 | 56.0 times | 0.97 |
| [Putt Till You Die](https://play.js13kgames.com/putt-till-you-die/) | Sports | Click the OK button on the title and instruction screens. Hold the left mouse button and pull back to aim: a longer line means a harder putt. Release to putt. Space cancels the aim. Backspace opens a page that resets the whole game. | – | 36 | Not compared | 0.90 |
| [Unicorn Launcher](https://play.js13kgames.com/unicorn-launcher/) | Launch | Click to start. Hold the left mouse button and drag toward where the unicorn should fly: a longer drag launches harder. Release to launch. Click in flight to flap, up to 3 times. After a launch, click to try again. | – | 46 | Not compared | 0.77 |
| [Gorillas](https://github.com/HunorMarton/gorillas) | Artillery | Drag the bomb in your gorilla's hand with the mouse to aim: the bomb flies the other way when you release, and a longer drag throws harder. After a round, point at New Game and click Single Player. | – | 12 | Not compared | 0.73 |
| [Hoop](https://play.js13kgames.com/hoop/) | Sports | Hold the ball with the mouse, pull it back and release to throw it the other way: a longer pull throws harder. The next ball comes when the last one lies still. Click Play again after a game. | – | 66 | Not compared | 0.55 |
| [Candy Crush](https://github.com/kubowania/Candy-Crush) | Puzzle | The game starts by itself. Drag a candy with the mouse and drop it on the candy next to it, above, below, left or right, to swap the two. | – | 1,666 | Not compared | 0.50 |
| [Star Drift](https://github.com/welcomeansh09-crypto/star-drift) | Shooter | Click Play to start. Arrow keys or WASD fly the ship, or move the mouse to fly it. After a game over, click Play again. | 145 | 433 | 3.0 times | 0.48 |
| [Rainbow Dash Runner](https://js13kgames.com/2026/games/rainbow-dash-runner) | Runner | The game starts by itself. Left and right arrows change one lane per press. Up arrow or Space jumps. Click to play again after a game over. | 42 | 38 | 0.9 times | 0.38 |
| [Your Car Is the Worst](https://github.com/js13kGames/games/tree/main/games/a-driving-game-where-actually-your-car-is-the-worst) | Racing | Press any key to start. Press the left or right arrow once to move one lane over. Hold the up arrow to accelerate, press down to brake. After a crash, press any key for the title page and once more to start. | – | 1,310 | Not compared | 0.37 |
| [Generic Space Shooter](https://github.com/Jafnee/Generic-Space-Shooter) | Shooter | Click Start Game in the menu. Hold the up or down arrow to move the ship, hold Space to shoot. The mouse also moves it, and holding the left button shoots. P pauses. After a game over, click Restart. | 0 | 2,955 | From 0 | 0.37 |
| [Clarity](https://github.com/dissimulate/Clarity) | Platformer | Left and right arrows move. Up arrow jumps, and swims up in water or climbs ladders. The level starts by itself. | – | 377 | Not compared | 0.31 |
| [Cable in forest](https://github.com/js13kGames/games/tree/main/games/cable-in-forest) | run | The run starts by itself, and starts again by itself a few seconds after a crash. Hold the left or right arrow to run at a slant. Hold the up arrow to run three times as fast, hold the down arrow to run back. | 257 | 257 | Same | 0.26 |
| [Cattlost](https://github.com/js13kGames/games/tree/main/games/cattlost) | collect | Space starts the game. Arrow keys move one step per press. R starts again, also in the middle of a game, and sets the points back to 0. | 2.7 | 5 | 1.9 times | 0.25 |
| [Golfrog](https://play.js13kgames.com/golfrog/) | Sports | Drag with the mouse to aim and release to jump that way: a longer drag jumps further. Hold the mouse button in the air to dive and bounce. After each hole, click the Continue button; Retry plays the same hole again. | – | 3 | Not compared | 0.25 |
| [Unicorn Flip](https://js13kgames.com/2026/games/unicorn-flip) | Runner | Press Space or click to start, to flip gravity, and to play again after a game over. P pauses. | 120 | 116 | Same | 0.23 |
| [Black Cat Survivor](https://github.com/js13kGames/games/tree/main/games/black-cat-survivor) | Survival | The game starts by itself. Hold the arrow keys or WASD to walk. Press Space to start again after a game. M switches the music off and on. | 4 | 3.7 | 0.9 times | 0.18 |
| [Kandi Runner](https://github.com/straker/endless-runner-html5-game/tree/master/part3) | Runner | Click Start Game to begin. Space jumps, and a longer press jumps higher. Click Try again after a game over. | 0 | 53 | From 0 | 0.18 |
| [Balloon Pop](https://github.com/maaz-star/BallonPop) | Reaction | Click a balloon to pop it. Click Start Game to start, and Play Again after a round. | 3.7 | 6 | 1.6 times | 0.17 |
| [Slither Clone](https://github.com/knagaitsev/slither.io-clone/tree/master/slither-io) | Snake | The snake always moves forward and turns toward the mouse pointer. Hold Space to go faster. The game starts by itself, and nothing starts it again. | 13 | 3 | 0.2 times | 0.15 |
| [Floor Thirteen](https://js13kgames.com/entries/floor-thirteen) | Shooter | Space starts the game and starts again after you die. Hold the arrow keys to walk. X fires in the direction you face, C reloads when the magazine is empty. V picks up what you stand on, and takes the elevator. | – | 65 | Not compared | 0.13 |
| [racer (js13k)](https://github.com/js13kGames/games/tree/main/games/racer) | Racing | Press X to start; a countdown follows. Arrow keys drive: up accelerates, down brakes, left and right steer. X is turbo, Z is the handbrake. When the race is over, press Z to drive it again, or X for the next one if you came first. | – | 1,277 | Not compared | 0.11 |
| [Cat Survivors](https://github.com/js13kGames/games/tree/main/games/cat-survivors) | Survival | Click to start, and to continue after a game. Hold the arrow keys or WASD to move. When you reach a new level, click one of the three upgrades or press 1, 2 or 3 to choose it. | 35 | 5.7 | 0.2 times | 0.09 |
| [Infinite Mario](https://github.com/robertkleffner/mariohtml5) | Platformer | Left and right arrows move. S jumps, higher when held. Hold A to go faster. On the map between levels the arrow keys walk along the paths and S enters a level. S also starts a new game. | – | 55 | Not compared | 0.06 |
| [Mario.js](https://github.com/reruns/mario) | Platformer | Left and right arrows move. X jumps, higher when held. Hold Z to go faster. Down arrow ducks and goes into some pipes. The level starts by itself. | – | 53 | Not compared | 0.05 |
| [Catch the Falling Object](https://github.com/luma-xdev/catch-the-falling-object) | Reaction | Hold the left mouse button and drag left and right across the game area to move the basket, or press the left and right arrows: each press is one step. Click Start Game to start, and Play Again after a round. | 0 | 2 | From 0 | 0.03 |
| [Wandermaze](https://github.com/js13kGames/games/tree/main/games/wandermaze) | maze | Arrow keys move one square per press. The Restart button starts again. | 0 | 0.3 | From 0 | 0.01 |
| [Dodger](https://github.com/js13kGames/games/tree/main/games/dodger) | Dodge | Enter starts the game and plays again after it. Hold the arrow keys to move in 8 directions; you stop when you let go. Escape pauses, Enter goes on. | 6.7 | 1 | 0.1 times | 0.00 |
| [Big Fish](https://github.com/js13kGames/games/tree/main/games/big-fish) | Eat | Click Play! to start and Restart after a game. Hold the arrow keys to swim: the fish gets faster while you hold a key and glides on after you let go. The left and right edges lead to the other side. The ? button in the corner stops the game. | 0 | 0 | Not scoring yet | 0.00 |
| [CastleRun Maze](https://github.com/js13kGames/games/tree/main/games/castlerun-maze) | maze | The game starts by itself after a question about sound. Arrow keys move one square per press; holding a key is no faster. There is no key or button to start again. | 0 | 0 | Not scoring yet | 0.00 |
| [Whack-A-Mole](https://github.com/SiliconValley007/Whack-A-Mole) | Reaction | Click a mole to hit it, or press a number key from 1 to 9 for its hole. Click Play to start and Play Again after a round. The first time there is a short lesson: click Next, then Practice, or click Skip. P or Escape pauses. | 0 | 0 | Not scoring yet | 0.00 |

## The real Kaggle games

The competition has 32 games. These 4 are published as samples. **The other 28 are secret**, and 16 of those decide the final ranking.
The competition's own files aren't here: download them from its Data tab after joining, and please don't share them.

| Game | Type | Controls | Goal | Score | Our skill | Our score in Kaggle's official runner |
|---|---|---|---|---|---|---|
| Asteroid Capitalist | Shooter | WASD or arrows fly, the mouse aims, hold left button to fire | Shoot rival ships and stay alive | Money earned from kills | dogfight | $5,250 of 5,760 (0.91) |
| Blarglike | Dungeon | Arrows move one square at a time, R restarts | Collect nutrients and take the stairs before the battery runs out | Floor number times nutrients | crawl | 6,426 of 902 (1.00) |
| Cavebots | Strategy | Left-click digs, right-click moves the Core, Q W E R build, arrows scroll | Dig, build and hold off attacks | Seconds the Core survives | command | 600 s of 600 (1.00), no defeat |
| Off Line | Arcade | Space starts, arrows steer | Stay on the line, collect blue, avoid orange | Time on the line | follow | at least 1,520 of 781 (1.00) |

## Practice for games it has never met

Not tuned on until version 8. The numbers are from one-minute runs with version 7. The 12 games of our newer exam aren't listed, so that it stays an exam.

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
