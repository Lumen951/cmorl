"""Small CORE3-style networks; not the paper's verified architecture settings."""

import torch
from torch import nn


class SharedMLP(nn.Module):
    """Explicit consumers make every outgoing connection of a unit discoverable."""

    def __init__(self, input_size: int, width: int, depth: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_size if index == 0 else width, width)
                                     for index in range(depth)])
        self.activations = ()

    def forward(self, x):
        activations = []
        for layer in self.layers:
            x = torch.relu(layer(x))
            activations.append(x.detach())
        self.activations = tuple(activations)
        return x


class VectorQ(nn.Module):
    def __init__(self, state_size: int, width: int, embedding_size: int = 8):
        super().__init__()
        self.preference_encoder = nn.GRU(1, embedding_size, batch_first=True)
        self.shared = SharedMLP(state_size + 2 + embedding_size, width)
        self.heads = nn.ModuleList()
        self.objective_ids = []

    def add_objectives(self, objective_ids):
        added = []
        if tuple(objective_ids[:len(self.objective_ids)]) != tuple(self.objective_ids):
            raise ValueError("Objective heads must expand in stable schema order")
        for objective in objective_ids[len(self.objective_ids):]:
            # Initialize on CPU to retain the existing RNG stream, then match the trunk.
            reference = self.shared.layers[-1].weight
            head = nn.Linear(reference.shape[0], 1, device="cpu").to(reference)
            self.heads.append(head)
            self.objective_ids.append(objective)
            added.extend(head.parameters())
        return added

    def forward(self, state, action, preference):
        if preference.shape[-1] != len(self.heads) or not self.heads:
            raise ValueError("Preference dimension must match encountered Q heads")
        _, embedding = self.preference_encoder(preference.unsqueeze(-1))
        feature = self.shared(torch.cat((state, action, embedding[-1]), dim=-1))
        return torch.cat([head(feature) for head in self.heads], dim=-1)

    def consumers(self, layer_index):
        if layer_index + 1 < len(self.shared.layers):
            return [self.shared.layers[layer_index + 1]]
        return list(self.heads)


class FTNVectorQ(VectorQ):
    """Official discrete interface: coordinate state, (ID, weight) GRU, action heads."""

    def __init__(self, width: int, embedding_size: int = 8):
        nn.Module.__init__(self)
        self.preference_encoder = nn.GRU(2, embedding_size, batch_first=True)
        self.shared = SharedMLP(2 + embedding_size, width, depth=4)
        self.heads = nn.ModuleList()
        self.objective_ids = []

    def add_objectives(self, objective_ids):
        if tuple(objective_ids[:len(self.objective_ids)]) != tuple(self.objective_ids):
            raise ValueError("Objective heads must expand in stable schema order")
        added = []
        for objective in objective_ids[len(self.objective_ids):]:
            # Initialize on CPU to retain the existing RNG stream, then match the trunk.
            reference = self.shared.layers[-1].weight
            head = nn.Linear(reference.shape[0], 2, device="cpu").to(reference)
            self.heads.append(head)
            self.objective_ids.append(objective)
            added.extend(head.parameters())
        return added

    def forward(self, state, action, preference):
        if preference.shape[-1] != len(self.heads) or not self.heads:
            raise ValueError("Preference dimension must match encountered Q heads")
        ids = torch.arange(len(self.heads), device=preference.device,
                           dtype=preference.dtype).expand_as(preference)
        _, embedding = self.preference_encoder(torch.stack((ids, preference), dim=-1))
        feature = self.shared(torch.cat((state, embedding[-1]), dim=-1))
        values = torch.stack([head(feature) for head in self.heads], dim=-1)
        return values[torch.arange(len(state), device=values.device), action.argmax(-1)]


class FixedSlotFTNVectorQ(nn.Module):
    """FTN network with every schema output slot allocated from initialization.

    Unencountered objectives keep their physical output slots and preference
    positions, but callers mask them out of sampling, loss and diagnostics.
    """

    def __init__(self, width: int, objective_ids, embedding_size: int = 8):
        super().__init__()
        objective_ids = tuple(objective_ids)
        if not objective_ids or len(set(objective_ids)) != len(objective_ids):
            raise ValueError("Fixed objective schema must be nonempty and unique")
        if any(not isinstance(item, str) or not item for item in objective_ids):
            raise ValueError("Objective IDs must be nonempty strings")
        self.objective_ids = objective_ids
        self.preference_encoder = nn.GRU(2, embedding_size, batch_first=True)
        self.shared = SharedMLP(2 + embedding_size, width, depth=4)
        self.heads = nn.ModuleList()
        reference = self.shared.layers[-1].weight
        for _ in objective_ids:
            # Initialize on CPU, matching the existing head expansion convention.
            head = nn.Linear(reference.shape[0], 2, device="cpu").to(reference)
            self.heads.append(head)

    def add_objectives(self, objective_ids):
        raise ValueError("Fixed-slot network allocates all objective heads at initialization")

    def forward(self, state, action, preference):
        if preference.shape[-1] != len(self.objective_ids):
            raise ValueError("Preference dimension must match the fixed objective schema")
        ids = torch.arange(len(self.objective_ids), device=preference.device,
                           dtype=preference.dtype).expand_as(preference)
        _, embedding = self.preference_encoder(torch.stack((ids, preference), dim=-1))
        feature = self.shared(torch.cat((state, embedding[-1]), dim=-1))
        values = torch.stack([head(feature) for head in self.heads], dim=-1)
        return values[torch.arange(len(state), device=values.device), action.argmax(-1)]


class RewardModel(nn.Module):
    def __init__(self, state_size: int, width: int):
        super().__init__()
        self.shared = SharedMLP(state_size + 2, width)
        self.heads = nn.ModuleList()
        self.next_state = nn.Linear(width, state_size)
        self.objective_ids = []

    def add_objectives(self, objective_ids):
        added = []
        if tuple(objective_ids[:len(self.objective_ids)]) != tuple(self.objective_ids):
            raise ValueError("Objective heads must expand in stable schema order")
        for objective in objective_ids[len(self.objective_ids):]:
            # Initialize on CPU to retain the existing RNG stream, then match the trunk.
            reference = self.shared.layers[-1].weight
            head = nn.Linear(reference.shape[0], 1, device="cpu").to(reference)
            self.heads.append(head)
            self.objective_ids.append(objective)
            added.extend(head.parameters())
        return added

    def set_active(self, active_ids, freeze_shared=False):
        for module in (self.shared, self.next_state):
            for parameter in module.parameters():
                parameter.requires_grad_(not freeze_shared)
                parameter.grad = None
        for objective, head in zip(self.objective_ids, self.heads):
            for parameter in head.parameters():
                parameter.requires_grad_(objective in active_ids)
                parameter.grad = None

    def forward(self, state, action):
        feature = self.shared(torch.cat((state, action), dim=-1))
        return torch.cat([head(feature) for head in self.heads], dim=-1), self.next_state(feature)


def completed_reward(predicted, observed, mask):
    """Temporary batch completion; never overwrites the original replay labels."""
    return torch.where(mask, observed, predicted)


def bellman_target(reward, next_q, terminated, gamma):
    return reward + gamma * (~terminated).unsqueeze(-1) * next_q
