"""Observed reward table retained across stage-local transition replay resets."""

import torch


class TableRewardMemory:
    def __init__(self):
        self.values = {}

    def observe(self, transition):
        entry = self.values.setdefault((transition.state, transition.action), {})
        for objective, value in zip(transition.reward.objective_ids, transition.reward.values):
            if value is not None:
                entry[objective] = value

    def predict(self, transitions, objective_ids, *, device="cpu"):
        return torch.tensor([[self.values.get((item.state, item.action), {}).get(objective, 0.0)
                              for objective in objective_ids] for item in transitions],
                            dtype=torch.float32, device=device)

    def state_dict(self):
        return [{"state": state, "action": action, "rewards": dict(rewards)}
                for (state, action), rewards in sorted(self.values.items())]

    def load_state_dict(self, rows):
        self.values = {(row["state"], row["action"]): dict(row["rewards"]) for row in rows}
