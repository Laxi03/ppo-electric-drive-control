# RLlib Drive Control

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25025525.svg)](https://doi.org/10.5281/zenodo.25025525)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](pyproject.toml)
[![NumPy required](https://img.shields.io/badge/NumPy-required-blue)](pyproject.toml)
[![Matplotlib required](https://img.shields.io/badge/Matplotlib-required-blue)](pyproject.toml)
[![Gymnasium RL](https://img.shields.io/badge/Gymnasium-RL-green)](pyproject.toml)
[![RLlib: PPO + ICM](https://img.shields.io/badge/RLlib-PPO_%2B_ICM-green)](docs/usage.md)
[![Status: research prototype](https://img.shields.io/badge/Status-research_prototype-orange)](#rllib-drive-control)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

Python simulations for comparing classical PI/FOC, PPO, and PPO with intrinsic curiosity (ICM) on brushed DC and permanent-magnet synchronous motor (PMSM) speed tracking.

The learned controller produces a continuous current reference. A shared inner PI/FOC loop handles the voltage command and physical limits. The classical comparator replaces the **outer** learned policy with speed PI. This is a simulation research project, not a hardware controller or a formal stability guarantee.

## Prior work

[DC_PMSM_simulation](https://github.com/Laxi03/DC_PMSM_simulation) contains the previous semester’s TD3 research. This repository is a separate study focused on PPO and the effect of adding ICM.

## Why this project exists

The goal is to offer an inspectable Python workflow for studying whether PPO and intrinsic curiosity help electric-drive control, without requiring MATLAB/Simulink. Students and researchers can reproduce classical baselines and extend the simulation experiments. This is an early-stage research codebase; it does not claim established community adoption.

## Evidence and next steps

The source includes training and evaluation workflows; the one-iteration examples are smoke tests. Historical thesis checkpoints mentioned in the usage guide are not distributed with the source. These examples do not establish that PPO or ICM outperforms PI/FOC. See the [benchmark protocol](docs/benchmarking.md) for reporting requirements and the [research roadmap](docs/roadmap.md) for planned work.

## Historical quantitative results

Values from Table 5.1, printed page 17 (PDF page 22), of the [2026 BME VIK TDK paper](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/public/pdf/tdk-vik-2026.pdf). Nominal DC speed tracking, eight-second mixed reference, evaluation seed 501; PPO and ICM use selected checkpoints trained with seed 123 for 1000 iterations. All three outer controllers share the inner current regulator in the reported study.

| Controller | Speed MAE [rad/s] | Speed RMSE [rad/s] | RMS armature current [A] | Peak armature current [A] |
| --- | ---: | ---: | ---: | ---: |
| PPO | 9.878 | 48.706 | 0.6590 | 3.7514 |
| PPO + ICM | 10.397 | 49.548 | 0.6607 | 3.7507 |
| PI | 7.703 | 49.096 | 0.6712 | 3.7882 |

These are historical paper results, not a fresh run of the current package. PI has lower MAE; PPO has slightly lower RMSE and RMS current. One training seed and one evaluation profile do not establish general PPO or ICM benefit. See [provenance and limitations](docs/results.md).

## Cite the software

The [v0.1.0 source release](https://doi.org/10.5281/zenodo.25025525) is archived on Zenodo. Cite this version for experiments based on it, and record the source revision and configuration. The [all-version DOI](https://doi.org/10.5281/zenodo.25025524) identifies the software across releases. Citation metadata is in [CITATION.cff](CITATION.cff).

## Related research

- Kun László Ákos, [Reinforcement learning for electric-drive speed control](https://github.com/Laxi03/laxi03.github.io/blob/d52ac30dee3ffd8c8aba5ecb1e0a27c28e51989b/public/pdf/tdk-vik-2026.pdf), BME VIK TDK, 2026.
- Author: [ORCID 0009-0005-7903-3810](https://orcid.org/0009-0005-7903-3810).
- [Release and DOI checklist](docs/releasing.md).

## Quick start

Use Python 3.12. From the repository directory on macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .

# Run the classical baselines; no checkpoints or private data required.
rllib-control results --motor dc --controller pi
rllib-control results --motor pmsm --controller foc
```

On Linux, to use CPU-only PyTorch, install it in the environment before installing this project:

```sh
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

Both demos use the **mixed** reference by default and save a report, tracking plots, a current histogram, and raw signals under `outputs/final_results/`. Add `--show` to open figures locally. Reward and t-SNE plots are optional; t-SNE requires `python -m pip install '.[tsne]'`.

## Train and compare

See the [usage guide](docs/usage.md) for separate PPO/ICM training, learned-policy evaluation, classical baselines, disturbances, and the existing thesis checkpoints. Models and generated outputs are intentionally not in Git. Train fresh models or provide trusted checkpoints explicitly; the PI/FOC demos work without them.

```sh
rllib-control --help
rllib-control results --help
```

## Repository layout

```text
src/rllib_control/  CLI, environments, control, evaluation and research protocols
src/sim_*           motor simulators; historical import names retained for checkpoints
tests/              self-contained unit and baseline smoke tests
docs/               usage, reproducibility and GitHub publishing
scripts/            allowlisted public source export
.github/workflows/  wheel build and test workflow
```

Run from your experiment directory or set `RLLIB_CONTROL_WORKSPACE` to an explicit path. Checkpoints and outputs live in that workspace, never inside the installed Python package.

## Development and publication

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

See [contributing](CONTRIBUTING.md) and the [GitHub publishing checklist](docs/publishing.md). Cite this software using [CITATION.cff](CITATION.cff). Source code and repository documentation are released under the [MIT License](LICENSE).
