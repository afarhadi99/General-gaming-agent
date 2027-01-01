# Contributing

**Looking for a game to add?** [games/more_games.csv](games/more_games.csv) lists 1,070 openly licensed browser games of about 100 kinds that are not in the lab yet, with licence, link and
what is known about their controls. "runs and answers" means that it loaded in our test and reacted to keys or clicks. Kinds and controls were read from the code by a program: check them.
Please add no games from the js13k competitions: our exam for finished versions contains some of them.

## Get your own copy

1. Press **Fork** at the top of this page on GitHub.
2. Clone your fork, then follow **Setup** in the [README](README.md).
3. Start a branch for your change: `git checkout -b add-my-game`

Your commits show the name and email address set in git. To keep your address private, turn on "Keep my email addresses
private" in your GitHub email settings, and use the address GitHub gives you there.

## Add a game

1. Give it the link to any web game. A GitHub link works best, because everyone then gets exactly the same version.

       python lab/loop.py add https://github.com/owner/game

   You can also start `python ui/serve.py` and paste the link on the page.

2. It works out the goal, the controls and the score, then plays the baseline and the best version. This takes a few minutes
   and makes **one file**: `games/added/<name>.json`.

3. Open that file and read it. Fix anything it got wrong, above all:

   | Field | What it should say |
   |---|---|
   | `description` | The goal, and what earns points. The agent reads this |
   | `controls` | Every key or mouse action, and how to start. The agent reads this too |
   | `read` | JavaScript that gives the score |
   | `human` | A good one-minute score. This counts as 1.0 |
   | `genre` | One word, such as Puzzle or Racing |

   Don't put playing tips in `description`. The agent has to work those out, as in the competition.

4. If you changed anything, play it again. Then check it and send only that file:

       python lab/loop.py rescore <name>
       python lab/check_game.py games/added/<name>.json
       git add games/added/<name>.json
       git commit -m "Add <name>"
       git push -u origin add-my-game

5. Open a pull request from your fork. GitHub plays the game too and shows the result on the pull request.

**If it can't find the score,** look through the game's code for the variable that holds it, such as `game.score`, and put it in
`read`: `Number(game.score)||0`. Ask in an issue if you get stuck.

**Made the game yourself?** Put it in its own public GitHub repository first, then add that link. [AGENTS.md](AGENTS.md#a-game-the-student-made)
says how to try it before you publish it.

**Never add the game's own files.** They belong to whoever made the game.

## Work with a coding agent

Claude Code, Codex, Cursor and similar tools can do most of this with you. Open your clone in one and say, for example, "Add this
game: <link>". They read [AGENTS.md](AGENTS.md), which has the commands and the rules. Read what they changed before you open the
pull request: you should be able to explain it.

## Improve the agent

1. Change the code in `harness/`. It must work for *kinds* of game. A test fails if a game's name appears in it.
2. Practise on seeds 10 to 17, never on 0 to 2, which are for judging:

       python tests/test_harness.py
       python lab/evaluate.py work --games pacman --seeds 10,11,12,13

3. Open a pull request with your before and after scores. Send only `harness/`, not `versions/` or `runs/state.json`: those are
   updated when a change is merged, so that two people's rounds never collide. The same goes for `GAMES.md` and `games/games.csv`,
   which GitHub remakes by itself.

## For whoever runs the repository

After merging a change to `harness/`, judge it and commit the result:

    python lab/loop.py round "What changed" "Why it should help"
    git add harness versions runs/state.json && git commit -m "Judge round N"

If the round is rejected, `harness/` goes back to the best version by itself.

To check every added game again, open the **Actions** tab on GitHub, choose **Check** and press **Run workflow**. **Remake the games
list** has the same button.

## Teams and the competition

Kaggle doesn't allow teams to share code privately with each other. Keep a repository that several teams use **public**, and post
its link in the competition's discussion forum. Work that only one team should see belongs in that team's own private repository.
