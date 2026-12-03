import torch
from torch import nn
import torch.nn.functional as F
from maze import Maze, N_ACTIONS

INPUTS = Maze().observation()

class Network(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trunk = nn.Sequential(
            nn.Linear(len(INPUTS), 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU()
        )

        self.policy = nn.Linear(256, N_ACTIONS)
        self.value = nn.Linear(256, 1)

    def forward(self, x):
        x = self.trunk(x)
        policy = self.policy(x)
        value = torch.tanh(self.value(x))

        return policy, value