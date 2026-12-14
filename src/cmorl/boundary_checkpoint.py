"""Read a trusted local FTN boundary run and verify its training state."""

from hashlib import sha256
import json
import tomllib

import torch

from .core3_probe import restore_agent
from .tracking import config_digest


def read_source(root):
    source = json.loads((root / 'manifest.json').read_text())
    config = tomllib.loads((root / 'config.resolved.toml').read_text())
    if (source['status'] != 'completed' or source['config_sha256'] != config_digest(config)
            or config['environment'] != 'ftn7' or not config['diagnostics'].get('boundary_plasticity')):
        raise ValueError('Expected a completed FTN boundary run with matching configuration')
    return source, config


def load_stage(root, index, source, config):
    relative = f'checkpoints/stage-{index:02d}.pt'
    path = root / relative
    artifacts = {item['path']: item['sha256'] for item in source['artifacts']}
    if relative not in artifacts or sha256(path.read_bytes()).hexdigest() != artifacts[relative]:
        raise ValueError(f'Missing or changed checkpoint: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    offset = config.get('continuation', {}).get('source_stage_count', 5 if 'continuation' in config else 0)
    if (not 0 <= index - offset < len(config['schedule']) or state['stage_count'] != index + 1
            or state['stage']['name'] != config['schedule'][index - offset]['name']
            or state['config']['seed'] != config['seed'] or state['config']['environment'] != 'ftn7'):
        raise ValueError(f'Checkpoint does not match the run: {path}')
    return restore_agent(state, device='cpu'), artifacts[relative]
