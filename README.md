<p align="center">
  <img src="assets/best_game.gif" alt="The trained agent reaching the exit in 6 moves" width="720">
</p>

# MazeZero

An AlphaZero-style agent built from scratch: Monte Carlo Tree Search guided by a PyTorch
policy/value network, trained by self-play on a 4x4 maze. It goes from random play (1% wins)
to the shortest path in every game, in about 14 seconds of CPU training.

## Contents

1. [Results](#results)
2. [How it works](#how-it-works)
   - [The maze](#the-maze)
   - [The network](#the-network)
   - [Search: Monte Carlo Tree Search](#search-monte-carlo-tree-search)
   - [Training: self-play and loss](#training-self-play-and-loss)
3. [Inside the trained network](#inside-the-trained-network)
4. [Limitations](#limitations)
5. [Lesson learned](#lesson-learned)
6. [Project structure](#project-structure)
7. [Running it](#running-it)

## Results

One training run: 1000 self-play games, seed 0, CPU.

| Metric | Value |
|---|---|
| Training time | ~14 s |
| First win | game 10 |
| Wins every game from | game 46 |
| Wins, first 100 games | 76 |
| Wins, last 100 games | 100 |
| Moves per game, last 100 | 6.0 (shortest possible) |
| Average loss, first 50 → last 50 games | 1.39 → 0.00 |
| Network alone, no search | wins in 6 moves |
| Random player, 10,000 games | 1.15% wins · 95.9% losses · 3.0% timeouts |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training_dark.png">
  <img src="assets/training_light.png" alt="Loss, win rate and moves per game over the first 200 self-play games">
</picture>

The first 200 games are shown: after game ~100 nothing changes through game 1000
(100% wins, 6 moves, loss ≈ 0). Thin lines are single games; thick lines are 20-game averages.

## How it works

### The maze

```
S . . #
. # . .
. . . #
# . . G
```

- Start at `S`, reach the exit `G`, avoid the holes `#`.
- 4 actions: up, down, left, right. Moves off the map are illegal.
- Reward $`z`$: **+1** at the exit, **−1** in a hole, **0** after 12 steps.
- Deterministic and single-player.

### The network

The input is the player's position as a one-hot vector $`x \in \{0,1\}^{16}`$. A shared trunk
feeds two heads:

```math
h_1 = \mathrm{ReLU}(W_1 x + b_1), \qquad h_2 = \mathrm{ReLU}(W_2 h_1 + b_2) \qquad (h_1, h_2 \in \mathbb{R}^{256})
```

```math
\ell_\theta(s) = W_p h_2 + b_p \in \mathbb{R}^4, \qquad v_\theta(s) = \tanh(w_v^\top h_2 + b_v) \in [-1, 1]
```

The policy logits $`\ell_\theta`$ become a prior over legal moves only, using a masked softmax:

```math
P(s, a) = \frac{e^{\ell_\theta(s)_a} \, \mathbf{1}[a \text{ legal}]}{\sum_b e^{\ell_\theta(s)_b} \, \mathbf{1}[b \text{ legal}]}
```

71,429 parameters in total.

### Search: Monte Carlo Tree Search

Before every real move, the agent runs **50 simulations** from the current state $`s_0`$. Each
node stores a visit count $`N`$, a total value $`W`$ and its prior $`P`$.

**1. Select.** From the root, keep moving to the child with the highest score until reaching a
leaf:

```math
a^* = \arg\max_a \big[\, Q(s,a) + U(s,a) \,\big]
```

```math
Q(s,a) = \begin{cases} \dfrac{W(s,a)}{N(s,a)} & N(s,a) > 0 \\[4pt] 0 & \text{otherwise} \end{cases}
\qquad
U(s,a) = c \cdot P(s,a) \cdot \frac{\sqrt{N(s) + 1}}{1 + N(s,a)}, \quad c = 1.25
```

$`Q`$ exploits what the search already knows; $`U`$ explores moves the network likes but the
search has rarely tried.

**2. Expand and evaluate.** At a new state, the network gives the priors $`P`$ for its children and
a value $`v_\theta`$. At the end of the game, the real reward is used instead:

```math
v = \begin{cases} z & \text{if the game ended} \\ v_\theta(s_{\text{leaf}}) & \text{otherwise} \end{cases}
```

**3. Backup.** Every node on the path, from the leaf to the root, is updated:

```math
N \leftarrow N + 1, \qquad W \leftarrow W + v
```

**Result.** The search policy is the share of visits each root move received:

```math
\pi(a \mid s_0) = \frac{N(s_0, a)}{\sum_b N(s_0, b)}
```

The move actually played is sampled from $`\pi`$ for the first 3 moves (exploration) and is
$`\arg\max_a \pi(a \mid s_0)`$ after that.

### Training: self-play and loss

Each game stores $`(s_t, \pi_t)`$ for every move $`t = 1, \dots, T`$. When it ends, its final reward
$`z`$ is attached to every move, and the network takes one Adam step on:

```math
\mathcal{L}(\theta) = \frac{1}{T} \sum_{t=1}^{T} \Big[ \underbrace{\big(z - v_\theta(s_t)\big)^2}_{\text{value loss}} \; \underbrace{- \sum_{a} \pi_t(a) \, \log \mathrm{softmax}\big(\ell_\theta(s_t)\big)_a}_{\text{policy loss}} \Big]
```

- **Value loss:** the value head learns to predict the outcome of the game.
- **Policy loss:** cross-entropy that teaches the policy head to imitate the search.
- **Regularization:** Adam with `weight_decay` $`= \lambda = 10^{-4}`$ adds $`\lambda\theta`$ to every
  gradient, the same as adding $`\tfrac{\lambda}{2}\lVert\theta\rVert^2`$ to the loss. Learning rate $`10^{-3}`$.

The network never looks ahead; the search does. Training stores what the search found in the
network, and a better network makes the next searches sharper.

## Inside the trained network

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/network_dark.png">
  <img src="assets/network_light.png" alt="Network diagram with neuron activations at the start cell">
</picture>

The trained network at the start cell. Only the start input is on; the hidden layers show
their 10 most active neurons. The output puts 100% on **down** and predicts a win ($`v = +1.00`$).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/learned_dark.png">
  <img src="assets/learned_light.png" alt="Learned value per cell and the policy head's favorite move per cell">
</picture>

- **Left:** the value head expects to win from every safe cell (close to +1).
- **Right:** the policy head alone, with no search, already points toward the exit from every
  cell. Played greedily, it also reaches the exit in 6 moves.

## Limitations

**It learned this map, not mazes.** The input is only the player's position; the map is never
shown to the network. It has no notion of a hole, a wall or an exit. It learns "from cell X,
this way works" for this one layout. Move one hole and it must be trained again from scratch.

This was deliberate: the goal was to learn and implement the algorithm end to end (search,
network, self-play, training loop), not to solve any maze. Generalizing would mean feeding the
map to the network (for example, input planes for holes, exit and player, with a
convolutional network) and training on many random layouts.

## Lesson learned

**A falling loss is not a winning agent.** An early version backed up the reward of the real
game instead of the simulated one. The real game was still in progress, so the reward was
always 0: to the search, a hole and the exit looked the same.

The bug fed itself. Every game ended in a hole, so the value head learned that every cell is
worth about −1, and holes (still 0) became the search's best option. The loss kept dropping
while the agent lost 100% of its games, because the network was accurately predicting its
own defeats and imitating a search that walked into holes.

The loss only measures how well the network matches its targets. Track an outside measure,
such as the win rate against the random player.

## Project structure

| File | Purpose |
|---|---|
| `maze.py` | The game: rules, `legal_actions()`, `play()`, `observation()`, `clone()`, plus a manual mode and the random baseline. |
| `network.py` | `Network`: shared trunk with a policy head and a value head. |
| `monte_carlo.py` | `Node` and `mcts()`: runs the simulations and returns $`\pi`$. |
| `utils.py` | `normalize_actions()`: the masked softmax. |
| `train.py` | Self-play training loop. |
| `assets/` | GIF and charts used in this README. |

## Running it

Requires Python 3.12 and PyTorch.

```bash
python -m venv .venv
.venv/bin/pip install torch numpy

.venv/bin/python maze.py    # play it yourself, or watch the random player
.venv/bin/python train.py   # train for 1000 games, printing result and loss per game
```

The trained network is not saved to disk, so every run trains from scratch.
