import torch
import utils
from maze import Maze
from torch import nn
from maze import N_ACTIONS

class Node:
    def __init__(self, p, parent, curiosity: float, action: int):
        self.action = action
        self.parent = parent
        self.children = {}
        self.curiosity = curiosity
        self.p = p
        self.n = 0
        self.w = 0

    def visit(self, v):
        self.n += 1
        self.w += v

        parent = self.parent

        while parent:
            parent.n += 1
            parent.w = parent.w + v
            parent = parent.parent

    def score(self):
        q = self.w / self.n if self.n > 0 else 0
        u = self.curiosity * self.p * ( (self.parent.n + 1)**(1/2) / (1 + self.n))
        return q + u


def evaluate(game: Maze, model: nn.Module, no_grad:bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        '''
        Based on the current state of the game, the model forms its opinion about
        the possible moves, giving a probabilistic guess and a value for its move.
        '''

        current_state = torch.tensor(game.observation(), dtype=torch.float32)

        if no_grad:
            with torch.no_grad():
                policy, value = model(current_state)
        else:
            policy, value = model(current_state)

        policy = utils.normalize_actions(policy, game.legal_actions())
        return policy, float(value), current_state


def mcts(game: Maze, model: nn.Module, simulations: int = 50, curiosity:int = 1.25) -> torch.Tensor:

    root_node = Node(p=1.0, parent=None, curiosity=curiosity, action=None)

    for _ in range(simulations):
        node = root_node
        actual_game = game.clone()

        while node.children:
            node = max(
                node.children.values(),
                key=lambda child: child.score()
            )
            actual_game.play(action=node.action)

        if actual_game.done:
            node.visit(actual_game.reward)
        else:
            policy, value, state = evaluate(game=actual_game, model=model)

            legal = actual_game.legal_actions()
            for i in range(N_ACTIONS):
                if i not in legal:
                    continue
                node.children[i] = Node(p=float(policy[i]), parent=node, curiosity=curiosity, action=i)

            node.visit(value)

    pi = torch.zeros(N_ACTIONS)
    for action, child in root_node.children.items():
        pi[action] = child.n

    pi = pi / pi.sum()

    return pi