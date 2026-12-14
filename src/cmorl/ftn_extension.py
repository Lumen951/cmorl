"""Development continuations of the same FTN stage-five baseline, outside the paper schedule."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from .analysis import write_table
from .avalanche_diagnostics import run_fitting_probe
from .boundary_checkpoint import load_stage, read_source
from .contracts import ObjectiveStage, validate_schedule
from .core3_probe import resolved_configuration, sample_preferences
from .devices import isolated_rng
from .envs import MaskedTree, TreeDefinition
from .evaluation import evaluate, preference_grid
from .ftn import FTN_SCHEDULE, load_ftn_definition
from .ftn_attribution import measure
from .replay import Transition
from .tracking import RunTracker


ARMS = ('fixed', 'cycle', 'expand')
PERMUTATION_SEED = 84001


def extension(full, arm):
    if arm not in ARMS:
        raise ValueError('Unknown continuation')
    ids, rewards = full.objective_ids, full.leaf_rewards
    stages = []
    for i in range(6):
        if arm == 'expand':
            ids = (*ids, f'permuted_water_{i + 1}')
            labels = [row[5] for row in full.leaf_rewards]
            random.Random(PERMUTATION_SEED + i).shuffle(labels)
            rewards = tuple((*row, label) for row, label in zip(rewards, labels, strict=True))
            pair = ids[-2:]
        elif arm == 'cycle':
            pair = (ids[(i - 1) % 6], ids[i])
        else:
            pair = ids[-2:]
        stages.append(ObjectiveStage(f'phase-{6 + i}', ids, pair))
    validate_schedule(FTN_SCHEDULE + tuple(stages), ids)
    return TreeDefinition(ids, rewards), tuple(stages)


def old_regret(agent, full):
    # Five fixed old preferences. Only the policy sees the zero-padded sequence.
    def policy(node, w):
        return agent.act(node, w + (0.0,) * (len(agent.q.heads) - 6))
    scores = [evaluate(full, policy, w, agent.config.evaluation_gamma)['utility_regret']
              for w in preference_grid(6, (0, 1))]
    return sum(scores) / len(scores)


def train_stage(agent, definition, stage, tracker, start):
    agent.start_stage(stage)
    env = MaskedTree(definition, stage)
    c = agent.config
    before = agent.update_count
    tracker.set_context(stage=stage.name, stage_index=agent.stage_count - 1, stage_step=0,
                        environment_step=start, update=before)
    tracker.event(dict(type='stage_start', known_ids=stage.known_ids, active_ids=stage.active_ids))
    visited = set()
    for episode in range(0, c.steps_per_stage, definition.depth):
        node = env.reset()
        weights = sample_preferences(1, len(stage.known_ids), agent.preference_rng)[0].tolist()
        for offset in range(1, definition.depth + 1):
            action = agent.act(node, weights, explore=True)
            step = env.step(action)
            agent.observe(Transition(node, action, step.reward, step.observation, step.terminated, step.truncated))
            node = step.observation
            tracker.set_context(stage_step=episode + offset, environment_step=start + episode + offset)
            if len(agent.replay) >= max(c.batch_size, c.warmup):
                losses, event = agent.update()
                if event is not None:
                    raise RuntimeError('Expected no recycling in baseline continuation')
                tracker.set_context(update=agent.update_count)
                tracker.scalars('train', losses)
        visited.add(node)
    expected = c.steps_per_stage - max(c.batch_size, c.warmup) + 1
    if agent.update_count - before != expected:
        raise RuntimeError('Incorrect continuation update budget')
    tracker.checkpoint(agent.training_state(), agent.stage_count - 1)
    return len(visited)


def run(root, output, asset, arm, steps=3500):
    source, config = read_source(root)
    full = load_ftn_definition(asset)
    fingerprint = sha256(json.dumps(asdict(full), sort_keys=True).encode()).hexdigest()
    if (config['environment_definition_sha256'] != fingerprint or len(config['schedule']) != 5
            or config['recycling']['method'] != 'none' or config['updates_per_step'] != 1
            or steps % full.depth or steps < max(config['warmup'], config['batch_size'])):
        raise ValueError('Expected original FTN baseline, UTD 1 and complete episodes beyond warmup')
    definition, stages = extension(full, arm)
    with isolated_rng('cpu', config['seed']):
        agent, digest = load_stage(root, 4, source, config)
        if agent.stage != FTN_SCHEDULE[-1] or agent.config.updates_per_step != 1:
            raise ValueError('Unexpected checkpoint schedule')
        agent.config = replace(agent.config, steps_per_stage=steps)
        origin = 5 * config['steps_per_stage']
        initial_updates = agent.update_count
        resolved = resolved_configuration(agent.config, definition, stages, config['asset'])
        resolved['recording'] = dict(config['recording'], checkpoints=True, tensorboard=False)
        resolved['continuation'] = dict(arm=arm, source=source['run_id'], checkpoint_sha256=digest,
                                        initial_steps=origin, initial_updates=initial_updates, source_stage_count=5,
                                        permutation_seed=PERMUTATION_SEED, original_schedule=False,
                                        policy_evaluation='first_pair_only_at_boundaries', fitting='end_only')
        with RunTracker(output, resolved, tensorboard=False, log_interval=resolved['recording']['log_interval']) as tracker:
            tracker.manifest['purpose'] = 'ftn_continuation_development'
            tracker.manifest['diagnostics']['evaluation_engine'] = 'project_policy_and_avalanche_fitting'
            tracker.set_context(stage=agent.stage.name, stage_index=4, stage_step=config['steps_per_stage'],
                                environment_step=origin, update=initial_updates)
            history = []
            for index in range(len(stages) + 1):
                coverage = None
                if index:
                    coverage = train_stage(agent, definition, stages[index - 1], tracker, origin + (index - 1)*steps)
                scalars = {'phase-1/mean_regret': old_regret(agent, full)}
                if coverage is not None:
                    scalars['unique_terminal_count'] = coverage
                tracker.diagnostic(dict(type='retention', scalars=scalars))
                history.append(dict(stage=agent.stage.name, known=len(agent.q.heads), **scalars))
            options = agent.config.diagnostics
            fit = run_fitting_probe(agent, seed=options.seed, samples=options.fitting_samples,
                                    updates=options.fitting_updates, boundary_plasticity=True)
            tracker.diagnostic(dict(type='extension_fitting', result=fit))
            records = [dict(seed=agent.config.seed, arm=arm, teacher=options.seed, branch=name,
                            **measure(branch)) for name, branch in fit['branches'].items()]
            write_table(output / 'evaluation' / 'endpoint.csv', records)
            write_table(output / 'evaluation' / 'retention.csv', history)
            tracker.manifest['additional_steps'] = steps * len(stages)
            tracker.manifest['additional_updates'] = agent.update_count - initial_updates
            tracker.manifest['fitting_updates'] = fit['total_updates']
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ftn-data', required=True, type=Path)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--steps', type=int, default=3500)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(args.output, run(args.run, args.output, args.ftn_data, args.arm, args.steps))
