# Test briefs

Made-up briefs of browser games, in the style of the competition, with what a good reader should understand noted by hand.
`python tests/score_briefs.py` scores `harness/brief.py` on them; add `-v` to see every mistake.

- `work.txt` (554): look at these as much as you like while improving the reader.
- `exam.txt` (124): written without a look at the reader, and kept apart unseen. **Only score it, don't read the mistakes**, or it stops being an exam.
- `games.json`: the kind that every game in `games/` must keep. Change it when a better skill exists.

- `genres.json`: the kind of game (for `harness/tactics.py`) of every brief in every set, in their order. "a/b": both would do.
- `long.txt` (68), `long_exam.txt` (20): briefs of 78 to 118 words that mention much in passing, as the competition's do. The second is used up: its one mistake was mended.
  `python tests/score_genres.py` says how surely the kind is found, with `--fold` for words the reader has not learned from that brief.

After a change to these, run `python tests/learn_genres.py` (it writes `harness/genre_words.json`).
After adding to `work.txt`, run `python tests/learn_words.py`: it counts which words go with which kind (`harness/words.json`).
When an exam is used up, check its labels, move it to `work.txt` and have a new one written by somebody who has not seen the reader.

"Lost to misread controls" weighs each mistake by what it costs in play (`PRICE` in `score_briefs.py`): no way to start costs the whole game, a
missed extra key little, a wrong key more than a missing one. The prices are estimates, not measured.

Nobody tuned the reader on the exam, so its score is the one to believe: the score on `work.txt` flatters.
Before a bigger change to the reader, write some new briefs first and score those: that shows how it does on text it has not met.

## One brief

    @ jet over the sea                     a label, never shown to the reader
    ? shooter / gunner                     the best kind first, then acceptable second choices
    Fly a jet over the sea and shoot down the enemy planes. The score is points from kills.
    > Press Enter to begin. Arrow keys fly the jet, Z fires, P pauses.
    = start:Enter move:arrows fire:z avoid:p

The `=` line says what every control does. Leave a word out when there is nothing to say.

| Word | Meaning |
|---|---|
| `move` | How we move, steer, or turn. `arrows`, `wasd`, `lr` (left and right arrow), `ud`, `ad`, `ws`, or named: `left=z,right=x`. With the mouse: `mouse` (anywhere), `mouse-lr`, `mouse-ud`. By swiping: `swipe`, `swipe-lr`. `arrows\|wasd` when either will do |
| `aim` | A second set of directions that shoots or aims: `arrows` or `wasd` |
| `fire` | Shoots, attacks, strikes: a key, or `click` |
| `jump` | Jumps, flaps, hops, turns gravity over: a key, or `click` |
| `gas` | Accelerates: a key |
| `use` | Any other keys that are useful in play (dash, reload, drop, rotate, bomb, brake ...), and lane keys |
| `start` | What starts the first game, or continues past other screens: keys, `click`, `drag-left` ... |
| `again` | What starts another game after a loss, or resets the level, unless it is in `start` already |
| `avoid` | Pause, mute, full screen, undo, quit, help, menus: better left alone |
| `point` | What the mouse does in play, not in menus: `click` `hold` `drag` `swipe` `draw` `move` `right-click` `scroll` |
| `maybe` | Controls that a sensible reader could understand either way: not judged |

`start` and `again` are compared together, and an up arrow that jumps may be read as a direction or as the jump key. What a control does in play is always in
`point` too: a click that shoots is `fire:click point:click`. Free typing of letters has no word.

Several values are separated by commas. Keys are written as `Space` `Enter` `Shift` `Control` `Tab` `Escape` `Backspace` `Left` `Right` `Up`
`Down`, and letters and digits as they are, in small letters. "Any key" is `Space,Enter`. A tap is a click.

## The kinds

| Kind | What it plays |
|---|---|
| `board` | Pairs of cards, lights to switch off, boxes to push onto marks, three/four/five in a row or flipping discs against the computer, numbered tiles to slide in order |
| `match` | Swap neighbours to line up three, click groups of one colour, bubble shooters, coloured blocks falling on a wheel we turn |
| `slide` | Slide all tiles, equal ones merge |
| `falling` | Falling pieces, full rows vanish |
| `mines` | Minesweeper |
| `towers` | Tower defence: click to build towers beside a road |
| `command` | One unit sent about with clicks, which builds, digs and holds off attackers |
| `clicker` | Click or press as often as possible and buy helpers and upgrades |
| `rhythm` | Press the key of a lane when its note reaches the line |
| `targets` | Click, tap or slice what appears before it gets away |
| `catch` | Move a basket sideways under falling things |
| `drop` | One button at the right moment: stack blocks, stop a needle, drop a claw |
| `launch` | Aim, choose the power, let go: golf, slingshot, cannon, basketball, pool |
| `paddle` | Keep a ball in play with a bat: brick breaking, table tennis |
| `roll` | Tilt or roll a ball through a maze to the exit |
| `maze` | Walk a maze collecting things while others hunt us; no shooting |
| `snake` | A growing line on a board |
| `dig` | Dig through earth for treasure while rocks fall |
| `crawl` | Turn-based: one tile per key press, monsters or battery, stairs |
| `dungeon` | Rooms or floors seen from above, on foot, shooting monsters or guards, in real time |
| `fight` | Hand-to-hand fighting on foot: sword or fists |
| `platform` | Side-on running and jumping that we steer left and right |
| `runner` | Seen from the side, runs by itself: we only jump, duck, or flip gravity |
| `lanes` | Runs by itself, seen from behind: we change lanes and jump |
| `flap` | One button lifts us, gravity pulls us down, gaps to fly through |
| `follow` | Stay on a line or path that comes towards us |
| `race` | Drive a car along a road or round a track |
| `shooter` | A ship along one side of the screen under rows or waves, or one that turns and thrusts |
| `gunner` | A shooter in which we fly or drive freely up, down and sideways, and shoot straight ahead |
| `dogfight` | Keys move, the mouse aims, and things fight back, in open space |
| `aim` | Keys move and a second set of keys shoots in four directions |
| `roam` | An open field seen from above, no shooting key: eat what is smaller, dodge, collect, or survive waves while our weapon works by itself |
| `unknown` | None of these fits: the agent then tries things out. Better than a wrong skill |
