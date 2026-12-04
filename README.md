# CMORL

[![CI](https://github.com/Lumen951/cmorl/actions/workflows/ci.yml/badge.svg)](https://github.com/Lumen951/cmorl/actions/workflows/ci.yml)

Continual multi-objective reinforcement learning research on **reward memory, stability, and plasticity**.

CMORL studies how an agent can learn newly observed objectives while retaining useful behavior for earlier objectives. This repository provides diagnostic environments, CORE3-style online learning, and neuron recycling experiments with ReDo and continual backpropagation (CBP).

**Status:** research code under active development. The implementation supports a small diagnostic tree and an FTN-7 port. The supplied configurations are program diagnostics and pilot experiments, not a complete reproduction of CORE3 or evidence of a performance advantage. Grid, Ant, and Hopper are not implemented.

## What is included

- Reward visibility masks that distinguish missing labels from observed zero rewards.
- Exact preference-conditioned utility and regret evaluation in deterministic tree environments.
- Preference-conditioned vector Q networks, expanding objective heads, target networks, and stage-specific replay.
- Reward completion using a neural reward model for the diagnostic tree and a reward table for FTN-7.
- Separate `none`, `redo`, and `cbp` variants for recycling units in the shared Q-network layers.
- An Avalanche-based masked reward regression probe, separate from online reinforcement learning.
- TOML configurations, local CSV and TensorBoard logging, optional checkpoints, and comparison plots.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
git clone https://github.com/Lumen951/cmorl.git
cd cmorl
uv sync --locked
```

The project uses Python 3.11 and a committed dependency lockfile. The main dependencies include PyTorch 2.5.1 and Avalanche 0.6.0. Use the project environment through `uv run --locked`.

## Quick start

The diagnostic tree runs without external datasets:

```sh
uv run --locked cmorl-smoke --seed 0
uv run --locked cmorl-avalanche-probe --seed 0 --epochs 5
```

The first command checks environment interaction and exact evaluation without training. The second runs a short supervised reward regression sequence; it does not train an RL policy.

Run the online diagnostic baseline and the two recycling variants:

```sh
uv run --locked cmorl-core3-probe --config configs/diagnostic.toml --method none --run-dir runs/diagnostic-none
uv run --locked cmorl-core3-probe --config configs/diagnostic.toml --method redo --run-dir runs/diagnostic-redo
uv run --locked cmorl-core3-probe --config configs/diagnostic.toml --method cbp --run-dir runs/diagnostic-cbp
```

Each command runs 600 environment interactions per stage across three stages. Existing run directories are rejected; choose fresh paths when repeating commands. Omitting `--run-dir` creates a new directory automatically. CLI arguments override the TOML configuration.

The default device is CPU. The online probe also accepts `--device mps`, `--device cuda`, or `--device auto`; unavailable explicitly requested devices fail instead of silently falling back. GPU availability and performance depend on your local PyTorch build and hardware. CPU and Apple MPS have local validation coverage; CUDA is not validated by this repository's CPU CI.

Inspect the available options with:

```sh
uv run --locked cmorl-core3-probe --help
```

## FTN-7

FTN data is **not bundled**. It is fetched explicitly from a pinned file in the [official CORe3 repository](https://github.com/lilh76/CORe3). The loader checks its SHA-256 and parses literal reward data without importing or executing the downloaded Python file. Check the upstream terms before using or redistributing that material; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Create a fresh asset directory, download the data, and run a short pilot:

```sh
mkdir -p runs/assets
mkdir runs/assets/ftn7-17473bc2
uv run --locked cmorl-ftn-data runs/assets/ftn7-17473bc2/fruit_data.py
uv run --locked cmorl-core3-probe --config configs/ftn7-pilot.toml --ftn-data runs/assets/ftn7-17473bc2/fruit_data.py --method none
```

If the asset already exists, reuse it instead of rerunning the directory creation and download steps. The download command refuses to overwrite files.

The pilot uses the FTN-7 leaf rewards and five-stage objective sequence, but differs from the original training protocol in network width, budgets, exploration, preference sampling, and reward-table update timing. The longer [calibration configuration](configs/ftn7-calibration.toml) is a development configuration, not a final benchmark protocol.

## Logs and plots

Runs are saved locally under `runs/`:

```text
runs/<run-id>/
  config.resolved.toml
  manifest.json
  train/
    scalars.csv
    events.jsonl
  evaluation/
    scalars.csv
  tensorboard/
  summary.json
```

The manifest records configuration and code hashes, Git version information, run status, and recorded artifacts. Checkpoints, weight histograms, and detailed preference evaluations are optional. Source code is not copied into run directories. Use a committed, clean code version for experiments intended to support research conclusions.

To view training curves locally:

```sh
uv run --locked tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

To export a comparison:

```sh
uv run --locked cmorl-plot --runs runs/diagnostic-none runs/diagnostic-redo runs/diagnostic-cbp --output-dir runs/analysis-diagnostic --metric all_seen/mean_regret
```

The plotting command writes PNG, SVG, PDF, CSV, and provenance files to a new output directory. Runs must have compatible configurations. Single-seed plots do not provide uncertainty estimates; multi-seed bands show sample standard deviation, not confidence intervals.

## Tests

```sh
uv lock --check
uv run --locked python -m unittest discover -s tests -v
```

Tests cover reward visibility, exact evaluation, replay and network boundaries, recycling state, FTN parsing, and experiment recording. Synthetic test data allows the test suite to run without downloading the FTN asset.

## Research boundaries

- Missing rewards must not be interpreted as zero. Complete rewards used for privileged evaluation must not enter the training replay.
- The encountered objective set changes across stages. Interpret aggregate scores within their stage and use fixed objective subsets for longitudinal comparisons.
- A return curve or dormant-unit ratio alone does not establish a loss of plasticity. New-target fitting and retention require separate evaluation.
- The default neural reward encoder is frozen after the first stage; the trainable-encoder variant is a separate ablation. These choices are part of the implementation's differences from the source method.
- Checkpoints support state reconstruction in code; an automatic resume CLI is not provided.
- Weights, replay buffers, downloaded assets, experiment logs, and generated analysis outputs are excluded from this source repository.

## References

This work draws on the following methods; their names do not imply an official implementation or endorsement:

- [Continual Multi-Objective Reinforcement Learning via Reward Model Rehearsal (CORE3)](https://github.com/lilh76/CORe3), IJCAI 2024.
- [A Generalized Algorithm for Multi-Objective Reinforcement Learning and Policy Adaptation (Envelope MORL)](https://arxiv.org/abs/1908.08342), NeurIPS 2019.
- [The Dormant Neuron Phenomenon in Deep Reinforcement Learning (ReDo)](https://arxiv.org/abs/2302.12902), ICML 2023.
- [Loss of plasticity in deep continual learning (continual backpropagation)](https://www.nature.com/articles/s41586-024-07711-7), Nature 2024.
- [Avalanche](https://github.com/ContinualAI/avalanche), used for the separate continual reward regression probe.

## Contributing

Small, focused changes with a runnable example or a regression test are welcome. Use `uv add` or `uv remove` for dependency changes and commit the updated lockfile. Describe any change to reward visibility, objective ordering, evaluation definitions, or information and compute budgets. Do not commit experimental artifacts or external datasets.

## License

Project source is available under the [MIT License](LICENSE). External packages and benchmark assets retain their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
