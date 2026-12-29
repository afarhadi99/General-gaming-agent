"""Writes games.json: where each test game comes from, the brief the agent sees, and how we read its score.

`human` is the target that counts as 1.0: a ROUGH GUESS at a good 60-second run. It only puts games on a common
0-1 scale so builds can be compared. Nobody measured it, and it says nothing about the leaderboard.
Score hooks marked * are adapted from the MIT-licensed klaus-gamer test set (github.com/Pavogani/klaus-gamer).
"""
import json
from pathlib import Path
G = {}
def add(gid, title, genre, repo, commit, entry, desc, controls, read, human, patch=(), view=(800, 600), group="dev"):
    G[gid] = dict(title=title, genre=genre, repo=repo, commit=commit, entry=entry, description=desc, controls=controls,
                  read=read, human=human, patch=[list(p) for p in patch], viewport=list(view), group=group)
W = "globalThis.__s||0"
def inc(old, expr): return (old, old + f" globalThis.__s=(globalThis.__s||0)+({expr});")
def top(old, expr): return (old, old + f" globalThis.__s=Math.max(globalThis.__s||0,Number({expr})||0);")
J = "jakesgordon/"
JS = ("js13kGames/games", "b83a9e26601a5b4c03105f7e047465d01d7216b7")

add("pacman", "HTML5 Pacman", "Arcade", "daleharvey/pacman", "3acc5e2bb10e93c8f08eceb1562e1a16d672a1c6", "index.html",
    "Eat the dots in the maze and avoid the ghosts. Score is points.", "Press N to start a new game. Arrow keys steer.",
    W, 1200, [("pacman.js", *top("score += nScore;", "score"))], (640, 640))  # *
add("invaders", "Space Invaders", "Shooter", "dwmkerr/spaceinvaders", "5f79c6ae4f3cb1fbda0be5cc5212a3a407fa27ee", "index.html",
    "Destroy the rows of invaders before they reach you and avoid their bombs. Score is points.",
    "Press Space to start, to fire and to play again. Left and right arrows move.", "game.score||0", 400)  # *
add("g2048", "2048", "Puzzle", "gabrielecirulli/2048", "478b6ec346e3787f589e4af751378d06ded4cbbc", "index.html",
    "Slide the tiles; two equal tiles merge into one. Score is the sum of merged tiles in the best game.",
    "Arrow keys slide all tiles. Click Try again after a loss.", "Number(localStorage.getItem('bestScore'))||0", 5000, view=(600, 760))  # *
add("tower", "Tower Building", "Arcade", "iamkun/tower_game", "c6fa84afe179b661fa71cf7cc8788d0c47ca2875", "index.html",
    "Drop swinging blocks to build a tall tower. A well centred block earns more; three misses end the game.",
    "Click Start, then click to drop a block.", W, 500,
    [("index.html", *top("setGameScore: function (s) {", "s"))], (480, 720))  # *
add("elematter", "Elematter", "Strategy", "jackrugile/elematter-js13k", "b7c4c0a9e06446a9afacbd605ea1efb0ae3433ae", "build/index.html",
    "Build elemental towers beside the path to stop the waves. Score is the number of enemies destroyed.",
    "Click an empty tile and pick a tower to build it; click a tower to upgrade or sell it. Click Play to start the waves.",
    W, 25, [("build/index.html", "this.state.setFragments(this.value),this.destroy()",
             "this.state.setFragments(this.value),globalThis.__s=(globalThis.__s||0)+1,this.destroy()")], (960, 640))  # *
add("radius", "Radius Raid", "Shooter", "jackrugile/radius-raid-js13k", "361ab5166570cfc8a29a4fc15c9afba566117b66", "index.html",
    "Blast the waves of enemies before they destroy you. Score is points from kills.",
    "Click Play. WASD or arrow keys move, the mouse aims, hold the left button to fire. After a game over, click Play again.",
    "Math.max($.score||0,($.storage&&$.storage.score)||0)", 1500, view=(800, 600))  # *
add("boulder", "Boulder Dash", "Puzzle", J+"javascript-boulderdash", "61f0bb59785878669a28796c471845bb9a91402e", "index.html",
    "Dig through dirt, pick up jewels and reach the exit before time is up. Do not get crushed by falling boulders. Score is points.",
    "Use the arrow keys to move.", W, 150, [("boulderdash.js", *top("this.score += n;", "this.score"))], (1000, 640))
add("breakout", "Breakout", "Arcade", J+"javascript-breakout", "eed59e2affa9423b93d2ac8ff93061bb88b33284", "index.html",
    "Keep the ball in play with the paddle and break all the bricks. Score is points.",
    "Space to start. Left and right arrows move the paddle.", W, 3000,
    [("breakout.js", *top("this.score.increase(brick.score);", "this.score.score"))], (900, 760))
add("gauntlet", "Gauntlet", "Adventure", J+"javascript-gauntlet", "2f9020dc642ba3bf98fd20a5251bed5c9d84d924", "index.html",
    "Explore the dungeon, kill monsters, collect treasure and food, and find the exit. Score is points.",
    "Press 1, 2, 3 or 4 to choose a hero. Arrow keys move, hold Space to fire, Enter uses a potion.", W, 1500,
    [("js/gauntlet.js", *top("this.score = this.score + (n||0);", "this.score"))], (960, 640))  # *
add("pong", "Pong", "Sports", J+"javascript-pong", "ca3240536e4f79ab7144388e56ed19de715b6662", "index.html",
    "Beat the computer at table tennis; first to 9 wins. Score is the most points you won in one game.",
    "Press 1 to start a one-player game. Q moves your left paddle up and A moves it down.", W, 4,
    [("pong.js", "this.scores[playerNo] += 1;",
      "this.scores[playerNo] += 1; if(playerNo===0) globalThis.__s=Math.max(globalThis.__s||0,this.scores[0]);")], (800, 640))  # *
add("racer", "Outrun Racer", "Racing", J+"javascript-racer", "3e8a060b5900755db27f899612a74a77427c853e", "v4.final.html",
    "Drive as far as you can. Leaving the road or hitting a car or tree slows you down. Score is distance driven.",
    "Up arrow accelerates, down brakes, left and right steer.", "Math.round((globalThis.__s||0)/100)", 5000,
    [("v4.final.html", *inc("position = Util.increase(position, dt * speed, trackLength);", "dt*speed"))], (1000, 640))  # *
add("snakes", "Snakes", "Arcade", J+"javascript-snakes", "4ed98daa36d1c219576dabd3e67bc19236ab2b0b", "index.html",
    "Steer the snake to the fruit and do not hit a wall or yourself. Longer snakes earn more per fruit.",
    "Arrow keys and Enter choose in the menu; arrow keys steer the snake.", "game.score.score||0", 700, view=(800, 640))  # *
add("tetris", "Tetris", "Puzzle", J+"javascript-tetris", "e5c0c42f7dac0f3514a55eff656c6e22e95d68ed", "index.html",
    "Stack the falling pieces and clear full rows. Score is the points shown on the left.",
    "Press Space to start, and again after a game ends. Left and right arrows move the piece, up rotates it, down drops it faster.",
    "Number(score)||0", 1200, view=(800, 640))  # *
add("platformer", "Tiny Platformer", "Platformer", J+"javascript-tiny-platformer", "50cbd06c410efe768b7c76f4458387a194130339", "index.html",
    "Collect gold and jump on monsters. Score is gold collected plus monsters beaten.",
    "Left and right arrows move, Space jumps.", W, 12,
    [("platformer.js", *inc("player.collected++;", "1")), ("platformer.js", *inc("player.killed++;", "1"))], (1100, 700))
add("minesweeper", "Minesweeper", "Puzzle", "kubowania/minesweeper", "a88b0eb0f9da16836dd551ff8cee0a2bdaffef7c", "index.html",
    "Uncover every safe square of the minefield. A number says how many mines touch that square. Score is safe squares uncovered.",
    "Left-click uncovers a square, right-click flags a mine.",
    "document.querySelectorAll('.grid .valid.checked').length", 75, view=(520, 560))
add("floppy", "Floppy Bird", "Arcade", "nebez/floppybird", "efd2c7f740299688e524e57bfa3f635c9b857f82", "index.html",
    "Fly between the pipes. Score is the most pipes passed in one flight.",
    "Click or press Space to flap; click replay after a crash.", "Math.max(Number(score)||0,Number(highscore)||0)", 12, view=(600, 640))  # *
add("trex", "T-Rex Runner", "Runner", "wayou/t-rex-runner", "5455bfa408ec6b707c7300ff194b7390733a766d", "index.html",
    "Run through the desert and avoid cacti and birds. Score is the best distance.",
    "Press Space to start, to jump and to restart after a crash. Down arrow ducks.",
    "Math.round(0.025*Math.max(Runner.instance_.distanceRan,Runner.instance_.highestScore))", 500, view=(640, 400))  # *
add("astray", "Astray", "Puzzle", "wwwtyro/Astray", "d3c4f61f2cbbe35752fbfa205f85a41d7f9fe0f0", "index.html",
    "Roll the ball through the maze to the exit in the far corner. Score is levels finished.",
    "Use the arrow keys to move the ball.", W, 2, [("index.html", *inc("mazeDimension += 2;", "1"))], (640, 480))
add("glory", "Path to Glory", "Action", *JS, "games/path-to-glory/index.html",
    "Fight waves of enemies as a knight and advance along the path. Score is points from fighting.",
    "Arrow keys or WASD move. Space rolls. Left click strikes, hold left click to charge a heavy attack, right click or Shift blocks. A short tutorial comes first.",
    W, 1500, [("games/path-to-glory/index.html", '$.fillText("SCORE: "+this.A.aI.toLocaleString(),0,0)',
               '$.fillText("SCORE: "+this.A.aI.toLocaleString(),0,0),globalThis.__s=Math.max(globalThis.__s||0,this.A.aI)')], (800, 500))
add("claw", "Rainbow Claw", "Arcade", *JS, "games/rainbow-claw/index.html",
    "Grab toys with the claw and meet the daily score goal. You get a few grabs a day. Score is points from toys.",
    "Left and right arrows move the claw. Space or click drops it, and continues on other screens.",
    W, 600, [("games/rainbow-claw/index.html", "this.targetScore=this.currentCombo.finalScore;",
              "this.targetScore=this.currentCombo.finalScore;globalThis.__s=(globalThis.__s||0)+this.targetScore;")], (800, 600))
# Held out: never watched, never tuned on. Only for checking whether gains carry over to games the agent has not met.
H = dict(group="held_out")
add("delta", "Delta", "Shooter", J+"javascript-delta", "ef19b22f9afe7f6054dae3fbf7dc8a4510725c88", "index.html", "Fly a side-scrolling fighter, shoot the alien waves and avoid their fire. Score is points from kills.", "Press Space to start. Arrow keys move, hold Space to shoot.", W, 2000, [("js/delta.js", *top("this.score = s;", "s"))], (900, 640), **H)
add("binding", "The Binding", "Action", "liyupi/binding-of-isaac-webgame", "444138dc4e7c865182f7d80ab0201670837f2939", "index.html", "Fight through the rooms of a dungeon. Score is the number of monsters killed in one run.", "Click the start button or press Enter. WASD moves, arrow keys shoot, P pauses.", "(()=>{const s=globalThis.__game&&globalThis.__game.stats;return s?s.kills:0})()", 12, [("js/main.js", "const game = new Game(cv);", "const game = new Game(cv); globalThis.__game = game;")], (960, 640), **H)
add("runekeeper", "Runekeeper", "Strategy", "arikwex/runekeeper", "d32853ec393a6b97cf10a444ccbfa1320f1b62b8", "game/index.html", "Draw rune symbols to move the runestone into enemies before they reach the tower. Score is enemies slain.", "Hold the left mouse button and draw a rune shape in the dark area at the bottom: the left half moves the stone up and down, the right half sideways.", W, 6, [("game/index.html", "`${i} ${1==i?", "`${(globalThis.__s=Math.max(globalThis.__s||0,i),i)} ${1==i?")], (900, 640), **H)
add("blackhole", "Black Hole Square", "Puzzle", "Quinten/black-hole-square", "4a760a0f3d182c833e345937a0fe4b7704afd737", "public/index.html", "Remove every square from each puzzle. Score is the number of different puzzles solved.", "Drag left to start. Click a square to use it. Drag right to reset the puzzle, drag left to skip it.", "(JSON.parse(localStorage.getItem('Black Hole Square Data')||'{}').solved||[]).length", 4, view=(800, 640), **H)
add("kaboom", "Kaboom", "Puzzle", "pwmarcz/kaboom", "2c5cc170ae7a2ac6faf4da348e13b50c5c3dddb4", "index.html", "Minesweeper where a careless guess always loses. Score is the most squares revealed in one game.", "Left-click reveals a square, right-click flags a mine. Click New game after a loss.", "game.numRevealed||0", 60, view=(1000, 800), **H)
add("monkeywarp", "Monkey Warp", "Platformer", "cstoquer/MonkeyWarp", "f24629c3b36fa3d132d5af8714800fb167732683", "index.html", "Guide the monkey through each level to the exit, using a teleporting banana. Score is the number of levels finished.", "WASD moves, K jumps and confirms, hold L to aim the banana and press L again to warp to it, Enter pauses.", "Math.max(0,(globalThis.__levels?globalThis.__levels.size:0)-1)", 3, [("build/index.js", '$.load=function(t){var e=t+"/";', '$.load=function(t){(globalThis.__levels=globalThis.__levels||new Set).add(t);var e=t+"/";')], (800, 640), **H)
for k in ("racer", "astray", "glory", "claw", "radius", "tower", "platformer", "invaders"): G[k]["lazy"] = True      # these repaint everything every tick
G["tower"]["load_s"] = 5      # has a loading screen
# What a good human might score in 10 minutes, the length the competition plays. These are ESTIMATES too: nobody measured them.
TEN = dict(pacman=8000, invaders=3000, g2048=15000, tower=3000, elematter=200, radius=15000, boulder=1000, breakout=15000, gauntlet=10000, pong=9, racer=50000, snakes=8000, tetris=10000, platformer=16, minesweeper=80, floppy=50, trex=2000, astray=10, glory=15000, claw=5000)
for k, v in TEN.items(): G[k]["human10"] = v
Path(__file__).with_name("games.json").write_text(json.dumps(G, indent=1))
print(len(G), "games")
