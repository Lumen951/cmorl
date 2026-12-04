# Third-party references and assets

This file identifies important dependencies and research references. It is not an exhaustive license inventory of all transitive dependencies. Installed packages remain subject to their own licenses; the project's license does not replace those terms or grant rights to external datasets.

## Installed dependencies

Dependencies are installed through uv rather than bundled as source. Versions and distribution hashes are pinned in `uv.lock`.

- [Avalanche 0.6.0](https://github.com/ContinualAI/avalanche/tree/v0.6.0) — MIT. Used for the separate continual reward regression probe. CMORL supplies its own missing-label and regression adaptations.
- [PyTorch](https://github.com/pytorch/pytorch) and [torchvision](https://github.com/pytorch/vision) — see each upstream project's license and notices.
- [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), [TensorBoard](https://github.com/tensorflow/tensorboard), and [tomli-w](https://github.com/hukkin/tomli-w) — see the licenses included with the installed distributions.

The repository does not vendor the source trees of these projects.

## CORE3 and FTN-7

Research reference: [Continual Multi-Objective Reinforcement Learning via Reward Model Rehearsal](https://www.ijcai.org/proceedings/2024/0490.pdf), IJCAI 2024.

The FTN loader refers to the official [lilh76/CORe3](https://github.com/lilh76/CORe3) repository at this fixed version:

- Commit: `17473bc2b31eebdc7ae1a1c709597c0ad23f3859`.
- File: `src/envs/ftn/ftn/envs/fruit_data/fruit_data.py`.
- SHA-256: `82ece1eb4cadb3e631be9ad98d8abf48c91887e1d4336a8043597ac65e99ff44`.

Prior local source checks recorded that the depth-5/6/7 reward tables matched those in [RunzheYang/MORL](https://github.com/RunzheYang/MORL), commit `68602002057762f0c5f318ecb9dddf36d0cc91ab`, file `synthetic/envs/fruit_tree.py`. This identifies the recorded source chain; it is not a grant of redistribution rights.

No repository-level license declaration was identified in those recorded checks. Public availability does not itself provide an open-source license. **The FTN reward data and downloaded upstream source are not distributed in this repository.** Users should check upstream terms and obtain any permissions required for their use or redistribution.

The optional `cmorl-ftn-data` command explicitly downloads the pinned file at the user's request. Importing CMORL does not download it. Loading requires the pinned SHA-256, uses Python AST literal parsing instead of importing or executing the downloaded file, and validates the reward-table dimensions and numeric values. Tests use synthetic reward data.

Downloaded files belong under `runs/` or outside the checkout. Direct API results and legacy `--output` JSON can contain the full environment reward table, so those exports must not be assumed safe to redistribute. Experiment artifacts are excluded from the source repository.

The online algorithm is a project implementation inspired by CORE3 and Envelope MORL. It includes simplified configurations and explicit differences from the original protocol; it is not an official implementation or a complete reproduction. ReDo and CBP are implemented as research variants with project-specific state and synchronization rules.

## Other research references

- [Envelope MORL](https://arxiv.org/abs/1908.08342), NeurIPS 2019.
- [ReDo](https://arxiv.org/abs/2302.12902), ICML 2023.
- [Continual backpropagation](https://www.nature.com/articles/s41586-024-07711-7), Nature 2024.

These references credit the source ideas. Their inclusion does not imply endorsement by the original authors or grant rights to their code or data.
