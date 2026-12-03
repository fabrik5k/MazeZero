import torch

def normalize_actions(policy: torch.Tensor, legal_actions:list):
    legal_mask = torch.zeros(policy.shape[-1], dtype=torch.bool)

    for action in legal_actions:
        legal_mask[action] = True

    policy = torch.softmax(policy, dim=-1) * legal_mask
    policy = policy / policy.sum(dim=-1, keepdim=True)

    return policy
