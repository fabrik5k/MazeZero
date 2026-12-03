import torch
import torch.nn.functional as F
import monte_carlo
from maze import Maze
from network import Network

'''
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
'''

model = Network()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)

def loss_function(pi, reward, policy, value):
    value_error = (reward - value.squeeze(-1)) ** 2
    policy_error = -(pi * F.log_softmax(policy, dim=-1)).sum(dim=-1)

    return (value_error + policy_error).mean()

for i in range(1000):
    game = Maze()
    history = []

    while not game.done:

        pi = monte_carlo.mcts(
            game=game,
            model=model,
        )

        state = torch.tensor(game.observation(), dtype=torch.float32)
        history.append((pi, state))

        if len(history) <= 3:
            action = int(torch.multinomial(pi, 1))
        else:
            action = int(pi.argmax())
        game.play(action=action)


    pi, states = zip(*history)

    pi = torch.stack(pi)
    states = torch.stack(states)

    optimizer.zero_grad()
    policy, value = model(states)

    reward = torch.full((states.shape[0],), game.reward)
    loss = loss_function(reward=reward, pi=pi, value=value, policy=policy)

    loss.backward()
    optimizer.step()

    print(f"Game {i} | result {game.reward} | loss {loss.item():.3f}")