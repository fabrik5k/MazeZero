# monte-carlo

A small AlphaZero-style learner built from scratch: a Monte Carlo Tree Search (MCTS)
guided by a policy/value neural network, trained by self-play on a 4x4 maze.

The maze is tiny on purpose. Everything fits in a few files, the network trains on a
CPU in seconds, and you can watch each decision move by move.

![The trained agent playing its best game](assets/best_game.gif)

*After 1000 self-play games, the agent plays greedily (most visited action at each step)
and reaches the exit in 6 moves, the shortest path. The bars show how the search split its
50 simulations between the four actions.*

## The game

```
S . . #
. # . .
. . . #
# . . G
```

- `S` start, `G` exit, `#` hole, `.` floor.
- 4 actions: `0` up, `1` down, `2` left, `3` right. Moves that leave the map are not allowed.
- Reaching `G` ends the game with reward **+1**. Falling into a hole ends it with **-1**.
  Taking 12 steps without reaching the exit ends it with **0**.
- The game is deterministic and single-player.

The network sees the board as 16 numbers: `1` on the player's cell, `0` everywhere else.

## Files

| File | What it does |
|---|---|
| `maze.py` | The game: rules, `legal_actions()`, `play()`, `observation()`, `clone()`. Also a mode to play it yourself and a random-player baseline. |
| `network.py` | `Network`: a shared trunk (16 → 256 → 256) with two heads, **policy** (4 raw logits) and **value** (1 number in [-1, 1] through `tanh`). |
| `monte_carlo.py` | `Node` and `mcts()`: runs 50 simulations from the current position and returns **π**, the share of visits each action received. |
| `utils.py` | `normalize_actions()`: softmax over the policy logits with illegal actions masked out. |
| `train.py` | Self-play training loop. |

## How it works

**Search.** Each simulation clones the game and walks down the tree, always picking the
child with the highest score:

```
score = Q + c · p · √(N_parent + 1) / (1 + N_child)
```

`Q` is the child's average value so far, `p` is the network's prior for that action, and
`c = 1.25` sets how much to explore. When the walk reaches a new position, the network
evaluates it: the policy becomes the priors of the new children and the value is added
back up the path. When it reaches the end of the game, the real reward goes up instead.

**Self-play.** For every move of a game, the search runs from scratch and the pair
(state, π) is stored. The first 3 moves are sampled from π, so games vary; after that the
most visited action is played.

**Training.** When a game ends, its final reward `z` is attached to every stored state and
the network takes one gradient step on:

```
loss = (z - v)² - Σ π · log p
```

The value head learns to predict the outcome, and the policy head learns to imitate the
search. Adam (`lr=1e-3`, `weight_decay=1e-4`) provides L2 regularization.

The network itself never looks ahead. The search does, and training gradually stores what
the search found in the network, which in turn makes the next searches sharper.

## Running

Requires Python 3.12 and PyTorch.

```bash
python -m venv .venv
.venv/bin/pip install torch numpy
```

Play the maze yourself, or see the random baseline:

```bash
.venv/bin/python maze.py
```

Train (1000 self-play games; prints result and loss for each game):

```bash
.venv/bin/python train.py
```

The trained network is not saved to disk yet, so every run starts from scratch.

## Results

| Player | Wins |
|---|---|
| Random player, 1000 games | ~1% (11 wins, 966 losses, 23 timeouts) |
| After training, last 100 of 1000 self-play games | 100% |

The full training run took about 16 seconds on CPU. After training, the agent takes the
shortest possible path, 6 moves (down, down, right, down, right, right), with π putting
all of its weight on a single action at every step.

## Main limitation: it learned this map, not mazes

The network has no idea what a hole, a wall or an exit is. Its only input is the player's
position (a 1 on one of 16 cells); the map itself is never shown to it. What it learns is,
in effect, "from cell X, going this way works", for this one layout.

So it does not generalize. Move a single hole, or change the map size, and the trained
network is useless: it has to be trained again from scratch.

This was a deliberate choice. The goal of the project was to learn and implement the
algorithm (the search, the network, self-play and the training loop) end to end, not to
build an agent that solves any maze. Making it general would mean feeding the map into
the network (for example, separate input planes for holes, exit and player, probably with
a convolutional network) and training on many random layouts.

## Lesson learned: a falling loss is not a winning agent

An early version backed up the reward of the **real** game instead of the **simulated**
one when a simulation reached the end. The real game was still in progress, so its reward
was always 0: to the search, a hole and the exit looked the same.

The bug fed itself. Every game ended in a hole, so the value head learned that every cell
is worth about -1. Holes still showed up as 0, so they became the search's best option.
The loss kept dropping, because the network was predicting its defeats accurately and
copying a search that walked into holes, while the agent lost 100% of its games.

The loss only measures how well the network matches its targets, not whether the targets
are any good. Track an outside measure, like win rate against the random baseline.
