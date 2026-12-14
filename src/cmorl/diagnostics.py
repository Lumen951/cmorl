"""Read-only FTN diagnostics. Oracle rewards never enter an agent update."""

from dataclasses import dataclass
from math import isfinite, sqrt
import random

import torch


MAX_FITTING_UPDATES = 2000


@torch.no_grad()
def effective_rank(features):
    """Entropy rank of column-centered features, using singular values, not energy."""
    x = features.detach().to(device="cpu", dtype=torch.float64)
    spectrum = torch.linalg.svdvals(x - x.mean(0))
    nonzero = spectrum[spectrum > 0]
    if not len(nonzero):
        return 0.0
    p = nonzero / nonzero.sum()
    return float((-(p * p.log()).sum()).exp())


@torch.no_grad()
def representation_metrics(shared):
    """Read the copied network's fixed-panel activations before fitting."""
    metrics = {}
    for i, (layer, features) in enumerate(zip(shared.layers, shared.activations, strict=True)):
        prefix = f"layer_{i}/"
        activity = features.abs().mean(0)
        score = activity / activity.mean().clamp_min(1e-12)
        for threshold in (0, 0.025, 0.1):
            metrics[prefix + f"dormant_le_{threshold}"] = float((score <= threshold).float().mean())
        metrics[prefix + "effective_rank"] = effective_rank(features)
        metrics[prefix + "weight_l2"] = sqrt(float(layer.weight.square().sum()))
    return metrics


@dataclass(frozen=True)
class DiagnosticsConfig:
    enabled: bool = False
    pair_resolution: int = 20
    simplex_samples: int = 64
    probe_samples: int = 64
    gradient_interval: int = 100
    margin_threshold: float = 0.02
    softmax_temperature: float = 0.1
    fitting_samples: int = 64
    fitting_updates: int = 20
    avalanche: bool = True
    seed: int = 271828
    boundary_plasticity: bool = False

    def __post_init__(self):
        for name in ("enabled", "avalanche", "boundary_plasticity"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Diagnostic {name} must be boolean")
        for name in ("pair_resolution", "simplex_samples", "probe_samples", "gradient_interval", "fitting_samples"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"Diagnostic {name} must be a positive integer")
        for name in ("seed", "fitting_updates"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"Diagnostic {name} must be a nonnegative integer")
        if self.fitting_samples > 1270 or self.fitting_updates > MAX_FITTING_UPDATES or self.seed >= 2 ** 63:
            raise ValueError(f"Avalanche probes require samples <= 1270, updates <= {MAX_FITTING_UPDATES} and seed < 2**63")
        if self.boundary_plasticity and not (self.enabled and self.avalanche and self.fitting_updates):
            raise ValueError("boundary_plasticity requires diagnostics, Avalanche and positive fitting_updates")
        for name in ("margin_threshold", "softmax_temperature"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"Diagnostic {name} must be positive and finite")


def gradient_diagnostics(model):
    """Read existing gradients without backward(), clipping or parameter changes."""
    def norm(parameters, gradient=False):
        return sqrt(sum(float(value.detach().square().sum()) for parameter in parameters
                        if (value := parameter.grad if gradient else parameter) is not None))
    return {"diagnostics/gradient_l2": norm(model.parameters(), True),
            "diagnostics/shared_gradient_l2": norm(model.shared.parameters(), True),
            "diagnostics/preference_gradient_l2": norm(model.preference_encoder.parameters(), True),
            "diagnostics/parameter_l2": norm(model.parameters())}


def pair_integral(values, resolution):
    """Composite trapezoidal quadrature on lambda in [0, 1], not equal endpoint mass."""
    if len(values) != resolution + 1 or resolution < 1:
        raise ValueError("Pair quadrature needs resolution + 1 ordered values")
    return (sum(values) - (values[0] + values[-1]) / 2) / resolution


def action_is_certified_stable(old_values, new_values):
    """An observed perturbation bound, not a claim about future optimizer steps."""
    margin = abs(old_values[1] - old_values[0])
    epsilon = max(abs(a - b) for a, b in zip(old_values, new_values))
    return margin > 2 * epsilon


class FTNDiagnostics:
    def __init__(self, config, definition, gamma):
        self.config, self.definition, self.gamma = config, definition, gamma
        self.previous = {}
        self.previous_stage = None
        self.prefix_panels = {}
        dimension = len(definition.objective_ids)
        for count in range(2, dimension + 1):
            rng = random.Random(config.seed + count)
            panel = []
            for _ in range(config.simplex_samples):
                row = [rng.expovariate(1) for _ in range(count)]
                total = sum(row)
                panel.append(tuple(value / total for value in row) + (0.0,) * (dimension - count))
            self.prefix_panels[count] = panel
        rng = random.Random(config.seed + 100)
        self.fixed_panel = []
        for index in range(config.probe_samples):
            depth = index % definition.depth
            node = 2 ** depth - 1 + rng.randrange(2 ** depth)
            weight = rng.random()
            self.fixed_panel.append((node, index % 2, (weight, 1 - weight) + (0.0,) * (dimension - 2)))

    def panels(self, known_count):
        dimension = len(self.definition.objective_ids)
        groups = {}
        # Nested r and 2r grids allow a convergence diagnostic; not an error bound.
        resolution = 2 * self.config.pair_resolution
        for left in range(known_count):
            for right in range(left + 1, known_count):
                panel = []
                for index in range(resolution + 1):
                    weights = [0.0] * dimension
                    weights[left], weights[right] = index / resolution, 1 - index / resolution
                    panel.append(tuple(weights))
                groups[f"pair_{left}_{right}"] = panel
        groups.update({f"prefix_{count}": self.prefix_panels[count] for count in range(2, known_count + 1)})
        return groups

    @torch.no_grad()
    def _policies(self, agent, weights):
        known = len(agent.stage.known_ids)
        tensor = torch.tensor([row[:known] for row in weights], dtype=torch.float32, device=agent.device)
        nodes = [0] * len(weights)
        paths = [[] for _ in weights]
        for _ in range(self.definition.depth):
            values = agent.action_values(agent.q, agent.states(nodes), tensor)
            scores = (values * tensor.unsqueeze(1)).sum(-1).cpu().tolist()
            actions = [int(pair[1] > pair[0]) for pair in scores]  # Same tie rule as argmax.
            for index, (node, action, pair) in enumerate(zip(nodes, actions, scores)):
                paths[index].append({"node": node, "action": action, "q": pair})
                nodes[index] = 2 * node + 1 + action
        rewards = self.definition.leaf_rewards
        offset = 2 ** self.definition.depth - 1
        records = []
        for row, node, path in zip(weights, nodes, paths):
            leaf = node - offset
            discount = agent.config.evaluation_gamma ** (self.definition.depth - 1)
            utilities = [discount * sum(a * b for a, b in zip(row, reward)) for reward in rewards]
            value = utilities[leaf]
            previous = self.previous.get(row)
            changed = previous is not None and previous["leaf"] != leaf
            flip = None
            if changed:
                for old, new in zip(previous["path"], path):
                    if old["action"] != new["action"]:
                        assert old["node"] == new["node"]
                        flip = {"node": new["node"], "old_q": old["q"], "new_q": new["q"],
                                "certified_stable": action_is_certified_stable(old["q"], new["q"])}
                        break
            records.append({"weights": list(row), "leaf": leaf, "utility": value,
                            "oracle_utility": max(utilities), "regret": max(utilities) - value,
                            "smallest_action_gap": min(abs(p["q"][1] - p["q"][0]) for p in path),
                            "path": path, "has_previous": previous is not None,
                            "changed_leaf": changed, "first_flip": flip})
        return records

    @torch.no_grad()
    def fixed_probe(self, agent):
        """Scalar optimal-Q error on fixed inputs and exact labels, evaluator only."""
        nodes, actions, weights = zip(*self.fixed_panel)
        known = len(agent.stage.known_ids)
        tensor = torch.tensor([w[:known] for w in weights], dtype=torch.float32, device=agent.device)
        action_values = agent.action_values(agent.q, agent.states(nodes), tensor)
        scores = (action_values * tensor.unsqueeze(1)).sum(-1)
        prediction = scores[torch.arange(len(nodes), device=agent.device), torch.tensor(actions, device=agent.device)]
        next_nodes = [2 * node + 1 + action for node, action in zip(nodes, actions)]
        next_values = agent.action_values(agent.target, agent.states(next_nodes), tensor)
        next_scores = (next_values * tensor.unsqueeze(1)).sum(-1).max(-1).values.cpu().tolist()
        exact, bellman = [], []
        depth_limit = self.definition.depth
        for node, child, weights_row, bootstrap in zip(nodes, next_nodes, weights, next_scores):
            depth = (node + 1).bit_length() - 1
            remaining = depth_limit - depth - 1
            child_position = child - (2 ** (depth + 1) - 1)
            start = child_position * 2 ** remaining
            rewards = self.definition.leaf_rewards[start:start + 2 ** remaining]
            utilities = [sum(a * b for a, b in zip(weights_row, reward)) for reward in rewards]
            exact.append(self.gamma ** remaining * max(utilities))
            bellman.append(utilities[0] if remaining == 0 else self.gamma * bootstrap)
        predicted = prediction.cpu().tolist()
        return {"diagnostics/fixed_probe/optimal_q_mse": sum((p - y) ** 2 for p, y in zip(predicted, exact)) / len(exact),
                "diagnostics/fixed_probe/oracle_reward_td_mse": sum((p - y) ** 2 for p, y in zip(predicted, bellman)) / len(exact),
                "diagnostics/fixed_probe/sample_count": len(exact)}

    @torch.no_grad()
    def soft_anchor(self, agent, anchor):
        """Exact expected utility of an auxiliary soft policy; never replaces greedy."""
        known = len(agent.stage.known_ids)
        internal = 2 ** self.definition.depth - 1
        weights = torch.tensor([row[:known] for row in anchor], dtype=torch.float32, device=agent.device)
        repeated = weights.repeat_interleave(internal, dim=0)
        values = agent.action_values(agent.q, agent.states(list(range(internal)) * len(anchor)), repeated)
        scores = (values * repeated.unsqueeze(1)).sum(-1).reshape(len(anchor), internal, 2)
        probabilities = torch.softmax(scores / self.config.softmax_temperature, dim=-1).cpu().tolist()
        utilities = []
        regrets = []
        for weights_row, probability in zip(anchor, probabilities):
            discount = agent.config.evaluation_gamma ** (self.definition.depth - 1)
            leaves = [discount * sum(a * b for a, b in zip(weights_row, reward)) for reward in self.definition.leaf_rewards]
            tree_values = [0.0] * internal + leaves
            for node in range(internal - 1, -1, -1):
                tree_values[node] = sum(probability[node][action] * tree_values[2 * node + 1 + action]
                                        for action in (0, 1))
            utilities.append(tree_values[0])
            regrets.append(max(leaves) - tree_values[0])
        return {"diagnostics/soft_anchor/mean_regret": sum(regrets) / len(regrets),
                "diagnostics/soft_anchor/mean_utility": sum(utilities) / len(utilities)}

    def reward_audit(self, agent):
        """Audit terminal entries against the oracle, without updating the table."""
        scalars = {}
        offset = 2 ** self.definition.depth - 1
        for index, objective in enumerate(agent.stage.known_ids):
            missing_errors, errors = [], []
            observed = 0
            for leaf, reward in enumerate(self.definition.leaf_rewards):
                terminal = offset + leaf
                node, action = (terminal - 1) // 2, (terminal - 1) % 2
                entry = agent.reward_table.values.get((node, action), {})
                present = objective in entry
                error = (entry.get(objective, 0.0) - reward[index]) ** 2
                errors.append(error)
                observed += present
                if not present:
                    missing_errors.append(error)
            prefix = f"diagnostics/reward/{objective}"
            scalars.update({f"{prefix}/terminal_coverage": observed / len(errors),
                            f"{prefix}/missing_terminal_count": len(missing_errors),
                            f"{prefix}/all_terminal_mse": sum(errors) / len(errors)})
            if missing_errors:
                scalars[f"{prefix}/missing_terminal_mse"] = sum(missing_errors) / len(missing_errors)
        return scalars

    def evaluate(self, agent, stage_index):
        # Diagnostics must not overwrite activation snapshots used for train statistics.
        saved = agent.q.shared.activations, agent.target.shared.activations
        try:
            groups = self.panels(len(agent.stage.known_ids))
            weights = sorted({row for panel in groups.values() for row in panel})
            records = self._policies(agent, weights)
            positions = {tuple(row["weights"]): index for index, row in enumerate(records)}
            panel_indices = {name: [positions[row] for row in panel] for name, panel in groups.items()}
            scalars = {}
            for name, indices in panel_indices.items():
                rows = [records[index] for index in indices]
                prefix = f"diagnostics/{name}"
                regrets = [row["regret"] for row in rows]
                scalars.update({f"{prefix}/mean_regret": sum(regrets) / len(rows),
                                f"{prefix}/mean_utility": sum(row["utility"] for row in rows) / len(rows),
                                f"{prefix}/unique_leaves": len({row["leaf"] for row in rows}),
                                f"{prefix}/low_margin_fraction": sum(row["smallest_action_gap"] < self.config.margin_threshold for row in rows) / len(rows)})
                matched = [row for row in rows if row["has_previous"]]
                if matched:
                    scalars[f"{prefix}/changed_leaf_fraction"] = sum(row["changed_leaf"] for row in matched) / len(matched)
                if name.startswith("pair_"):
                    fine = pair_integral(regrets, 2 * self.config.pair_resolution)
                    coarse = pair_integral(regrets[::2], self.config.pair_resolution)
                    scalars.update({f"{prefix}/quadrature_regret": fine,
                                    f"{prefix}/quadrature_coarse_regret": coarse,
                                    f"{prefix}/quadrature_abs_difference": abs(fine - coarse)})
            scalars.update(self.fixed_probe(agent))
            scalars.update(self.soft_anchor(agent, groups["pair_0_1"]))
            scalars.update(self.reward_audit(agent))
            avalanche = None
            if self.config.avalanche:
                from .avalanche_diagnostics import evaluate_policy
                avalanche = evaluate_policy(agent, self.definition, groups)
                differences = []
                for name, group in avalanche["groups"].items():
                    difference = abs(group["mean_regret"] - scalars[f"diagnostics/{name}/mean_regret"])
                    scalars[f"diagnostics/{name}/avalanche_regret"] = group["mean_regret"]
                    differences.append(difference)
                scalars["diagnostics/avalanche/max_regret_difference"] = max(differences, default=0.0)
                avalanche["direct_regret_agrees"] = max(differences, default=0.0) < 1e-5
            result = {"purpose": "privileged_diagnostics_not_training_data",
                      "boundary": self.previous_stage is not None and self.previous_stage != stage_index,
                      "scalars": scalars, "policies": records, "panels": panel_indices,
                      "avalanche": avalanche}
            self.previous = {tuple(row["weights"]): row for row in records}
            self.previous_stage = stage_index
            return result
        finally:
            agent.q.shared.activations, agent.target.shared.activations = saved
