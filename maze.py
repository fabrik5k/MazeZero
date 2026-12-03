"""
4x4 MAZE - a very simple game for building the network and Monte Carlo from scratch.

The map:
    S . . #
    . # . .
    . . . #
    # . . G

    S = where you start
    G = the exit (goal)
    # = hole
    . = floor

Rules:
  - You have 4 actions: 0 = up, 1 = down, 2 = left, 3 = right
  - You can't leave the map (those actions are forbidden)
  - Reached the exit   -> done, reward +1
  - Fell into a hole   -> done, reward -1
  - More than 12 steps without reaching it -> done, reward 0
  - No luck involved: the same action, in the same position, always gives the same result.
  - There is only one player (you). No need to flip the value's sign.

Run:  python maze.py
(this file doesn't need PyTorch)
"""

import copy
import random

MAP = [
    "S..#",
    ".#..",
    "...#",
    "#..G",
]
SIZE = 4
MAX_STEPS = 12

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES = ["up", "down", "left", "right"]
N_ACTIONS = 4


class Maze:
    def __init__(self):
        self.pos = (0, 0)       # current position (row, column)
        self.steps = 0          # how many steps taken so far
        self.done = False       # is the game over?
        self.reward = 0.0       # +1 won, -1 lost, 0 draw/timeout

    # --- What Monte Carlo will need --------------------------------------

    def clone(self):
        """Makes an independent copy of the game (to "play in your head")."""
        return copy.deepcopy(self)

    def legal_actions(self):
        """List of the actions allowed right now (can't leave the map)."""
        legal = []
        for action, (dr, dc) in enumerate(MOVES):
            r, c = self.pos[0] + dr, self.pos[1] + dc
            if 0 <= r < SIZE and 0 <= c < SIZE:
                legal.append(action)
        return legal

    def play(self, action):
        """Applies an action and updates the game."""
        if self.done:
            raise ValueError("The game is already over.")
        if action not in self.legal_actions():
            raise ValueError(f"Forbidden action: {ACTION_NAMES[action]}")

        dr, dc = MOVES[action]
        self.pos = (self.pos[0] + dr, self.pos[1] + dc)
        self.steps += 1

        cell = MAP[self.pos[0]][self.pos[1]]
        if cell == "G":
            self.done, self.reward = True, 1.0
        elif cell == "#":
            self.done, self.reward = True, -1.0
        elif self.steps >= MAX_STEPS:
            self.done, self.reward = True, 0.0

    # --- What the network will need --------------------------------------

    def observation(self):
        """
        The network's INPUT: 16 numbers, one for each cell of the map.
        It is 1 where you are and 0 everywhere else.
        (You can change this however you like, for example by adding the steps.)
        """
        obs = [0.0] * (SIZE * SIZE)
        obs[self.pos[0] * SIZE + self.pos[1]] = 1.0
        return obs

    # --- So you can see the game -----------------------------------------

    def show(self):
        for r in range(SIZE):
            row = ""
            for c in range(SIZE):
                row += "@ " if (r, c) == self.pos else MAP[r][c] + " "
            print(row)
        print(f"steps: {self.steps}/{MAX_STEPS}\n")


# -------------------------------------------------------------------------
# Tests: play it yourself, or watch a random player
# -------------------------------------------------------------------------

def play_yourself():
    game = Maze()
    while not game.done:
        game.show()
        legal = game.legal_actions()
        options = ", ".join(f"{a}={ACTION_NAMES[a]}" for a in legal)
        choice = input(f"Your action ({options}): ")
        if not choice.isdigit() or int(choice) not in legal:
            print("Invalid action, try again.\n")
            continue
        game.play(int(choice))
    game.show()
    print("Result:", game.reward)


def random_player(n_games=1000):
    """Shows how well a player WITHOUT intelligence does (your baseline)."""
    scoreboard = {1.0: 0, -1.0: 0, 0.0: 0}
    for _ in range(n_games):
        game = Maze()
        while not game.done:
            game.play(random.choice(game.legal_actions()))
        scoreboard[game.reward] += 1
    print(f"Random player over {n_games} games:")
    print(f"  wins: {scoreboard[1.0]}  losses: {scoreboard[-1.0]}  timeouts: {scoreboard[0.0]}")


if __name__ == "__main__":
    print("1 - Play it yourself")
    print("2 - Watch the random player")
    if input("Choose: ").strip() == "1":
        play_yourself()
    else:
        random_player()


# =========================================================================
# GUIDE for building it from scratch (in another file, importing this one):
#
#   from maze import Maze, N_ACTIONS
#
#   1. THE NETWORK (PyTorch, nn.Module)
#      - input: 16 numbers (game.observation())
#      - output 1: policy -> 4 scores (one per action)
#      - output 2: value  -> 1 number between -1 and +1 (use tanh)
#
#   2. THE TREE (Monte Carlo)
#      - a node stores: N (visits), W (sum of values), p (the network's guess), children
#      - Q = W / N
#      - choosing a child: Q + c * p * sqrt(N of parent) / (1 + N of child)
#      - each simulation: clone the game -> walk down choosing children -> stop at
#        the new position (or at the end of the game) -> get the value -> walk back up adding to N and W
#      - remember: forbidden actions (game.legal_actions()) don't become children
#
#   3. THE GAME
#      - each move: new tree, ~50 simulations, store (observation, π)
#      - π = visits of each action / total visits
#      - at the end: z = game.reward, attached to every move
#
#   4. THE TRAINING
#      - loss = (z - v)² - sum(π * log p)
#      - compare with random_player() to see if it got better
# =========================================================================
