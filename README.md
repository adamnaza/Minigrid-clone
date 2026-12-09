# Learning negation and disjunction in MiniGrid

This repository accompanies our study of instruction-following reinforcement learning
agents. It trains and evaluates **GRU/CNN** and **frozen FLAN-T5/CNN** agents on
positive, negated, and disjunctive pickup instructions in four environments.
The custom workflow is in `src/minigrid/custom_scripts/`; the original MiniGrid,
BabyAI, and RL starter code is retained as its foundation.

## 1. Set up the environment

Run all commands from the repository root. Python **3.11 or newer** is required;
Python 3.11 is a suitable starting point. Training and evaluation default to CPU.

With [uv](https://docs.astral.sh/uv/), install the locked dependencies:

```bash
# GRU agent and environment dependencies
uv sync --locked

# Also install frozen FLAN-T5 support
uv sync --locked --extra llm
```

Use `uv run --extra llm` for FLAN commands so uv keeps those optional dependencies
installed. The lockfile selects PyTorch's CUDA 12.8 build on Linux/Windows;
this also runs on CPU. Use `--device cuda` only with a compatible NVIDIA GPU and
driver. No display is needed for training or evaluation.

Alternatively, use pip in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[llm]'
```

For GRU only, install `-e .`. With an activated pip environment, replace
`uv run [--extra llm] python` in the examples below with `python`.
Install this checkout rather than the published `minigrid` package, which does
not contain our custom environments. `requirements.txt` also installs this
checkout with FLAN support.

## 2. The four environments

All four use a single 7×7 room, partial visual observations, mission text,
and five actions: turn left, turn right, move forward, pick up, and drop.
Episodes last at most 500 actions. Positions and orientation are randomized.

| Environment | `--task-family` | `--scene-setup` | Scene objects |
| --- | --- | --- | --- |
| Simple negation | `negation` | `two-balls` | 2 balls of different colors |
| Complex negation | `negation` | `mixed` | 5 objects drawn from balls, keys, and boxes |
| Simple disjunction | `disjunction` | `three-balls` | 3 balls of different colors |
| Complex disjunction | `disjunction` | `five-objects` | 5 objects with a randomized 2/2/1 distribution across balls, keys, and boxes |

Examples of instructions are `pick up a red ball`,
`pick up a ball that is not red`, and `pick up a red ball or a green ball`.
All six colors—red, green, blue, purple, yellow, and grey—can occur in scenes.

**Negation split.** Training includes every positive instruction and negations
of red, green, and blue. Negations of purple, yellow, and grey are held out.
Training samples allowed instructions uniformly, giving a 2:1 expected ratio of
positive to negative episodes.

**Disjunction split.** Training includes every positive instruction and all
color pairs except red/green, blue/purple, and yellow/grey. Both word orders of
those three pairs are held out. Training samples positive and disjunctive
episodes with equal probability. Disjunction scenes cover cases where only the
first named color, only the second, or both are available as valid targets.

“Seen” refers to instruction combinations used in training, evaluated in seeded
scenes. “Unseen” refers to the held-out combinations above, not new vocabulary.

To create an environment directly:

```python
import gymnasium as gym
import minigrid.custom_scripts  # registers the custom environments

env = gym.make(
    "BabyAI-PickupNegation-v0",
    scene_setup="two-balls",
    correct_reward=10,
    wrong_reward=-2,
    step_cost=0.1,
    terminate_on_wrong_pickup=False,
)
observation, info = env.reset(seed=0)
print(observation["mission"])
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

For disjunction use `BabyAI-PickupDisjunction-v0` with `three-balls` or
`five-objects`. For a specific negation evaluation instruction, reset with
`options={"task": "negative:purple:ball"}`; ordinary resets sample training tasks.

## 3. Train an agent

First check that the pipeline runs with a short CPU job:

```bash
uv run python -m minigrid.custom_scripts.train \
  --task-family negation --scene-setup two-balls --agent gru \
  --model smoke --frames 128 --procs 1 --frames-per-proc 32 \
  --batch-size 32 --epochs 1 --threads 1
```

This creates `runs/smoke/status.pt`. It checks execution, not learning quality.
For full training, these commands select each environment explicitly:

```bash
uv run python -m minigrid.custom_scripts.train \
  --task-family negation --scene-setup two-balls \
  --agent gru --model gru_negation_simple --seed 0 --frames 3000000

uv run python -m minigrid.custom_scripts.train \
  --task-family negation --scene-setup mixed \
  --agent gru --model gru_negation_complex --seed 0 --frames 3000000

uv run python -m minigrid.custom_scripts.train \
  --task-family disjunction --scene-setup three-balls \
  --agent gru --model gru_disjunction_simple --seed 0 --frames 3000000

uv run python -m minigrid.custom_scripts.train \
  --task-family disjunction --scene-setup five-objects \
  --agent gru --model gru_disjunction_complex --seed 0 --frames 3000000
```

Each command uses the default rewards below. Append reward flags to select an
experimental setting. Use a separate `--model` name for every environment, agent,
reward setting, and training seed.

To use frozen FLAN-T5, change the agent and model name:

```bash
uv run --extra llm python -m minigrid.custom_scripts.train \
  --task-family disjunction --scene-setup three-balls \
  --agent frozen-flan --model flan_disjunction_simple --seed 0 \
  --frames 3000000 --device cuda
```

Omit `--device cuda` to run on CPU. The first FLAN run downloads
`google/flan-t5-base` from Hugging Face. Its encoder stays frozen; pooled text
features pass through a learned 128-dimensional projection into the shared
actor-critic. `--no-text-projection` selects the ablation that uses the full pooled
features. `--llm-model` and `--llm-revision` select the model and revision; use a
revision commit ID when an exact pretrained-model version is required.

Defaults are PPO, 16 parallel environments, 128 rollout steps per environment,
4 epochs per update, minibatches of 256, learning rate 0.001, and no temporal
memory (`--recurrence 1`). The GRU still processes the instruction text.
Use `--procs` to reduce the number of environments on smaller machines.

### Configure rewards and termination

The same flags work for both agents in all four environments.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--correct-reward` | `10` | Correct pickup bonus before any wrong pickup |
| `--later-correct-reward` | Same as `--correct-reward` | Correct pickup bonus after one or more wrong pickups |
| `--wrong-reward` | `-2` | Reward for each actual acquisition of an incorrect object |
| `--step-cost` | `0` | Amount subtracted on **every** action, including terminal actions |
| `--first-pickup-reward-only` | Off | Shorthand for a zero later-correct bonus |
| `--terminate-on-wrong-pickup` | Off | End with failure on an actual wrong pickup; otherwise allow recovery |

A correct pickup always ends the episode, even when its bonus is zero. A failed
pickup attempt is not an acquisition and incurs only the step cost. Dropping and
reacquiring a wrong object incurs another wrong-pickup reward. A positive
`--step-cost 0.1` means a penalty of −0.1 per action.

The paper's eight reward configurations combine these four behaviors with
`--step-cost 0.1` or `--step-cost 1`, always using `--wrong-reward -2`:

| Behavior | Additional training flags |
| --- | --- |
| Continue after wrong pickup; reward any correct pickup | `--correct-reward 10` |
| Continue; reward only a correct first acquisition | `--correct-reward 10 --first-pickup-reward-only` |
| Continue; smaller reward for recovery | `--correct-reward 30 --later-correct-reward 10` |
| End on any actual pickup | `--correct-reward 10 --terminate-on-wrong-pickup` |

### Outputs and resuming

Training writes to `runs/<model>/`, or to `$RL_STORAGE/<model>/` when that
environment variable is set:

- `status.pt`: latest checkpoint, including model, optimizer, counters, and settings.
- `config.json`: training and environment configuration.
- `log.csv`, `log.txt`, and TensorBoard event files: training progress.
- `checkpoint_1000000.pt`, `checkpoint_2000000.pt`, `checkpoint_3000000.pt`:
  default milestone checkpoints; customize with `--checkpoint-frames`.

To resume, repeat the original command with the same model name and settings,
and increase `--frames` to the new **total** step budget. Budgets and milestones
are rounded up to complete rollouts. Reward, environment, and architecture
mismatches are rejected. Random-generator and environment state are not restored,
so resuming is not an exact replay of uninterrupted training.

## 4. Evaluate seen and unseen instructions

Pass a checkpoint explicitly. Evaluation restores its environment, rewards,
termination setting, and agent architecture automatically.

```bash
uv run python -m minigrid.custom_scripts.evaluate \
  --checkpoint runs/gru_negation_simple/status.pt \
  --instruction-set seen --output-dir results/gru_negation_simple/seen

uv run python -m minigrid.custom_scripts.evaluate \
  --checkpoint runs/gru_negation_simple/status.pt \
  --instruction-set unseen --output-dir results/gru_negation_simple/unseen
```

Use the same commands with any of the other checkpoints. For FLAN checkpoints,
use `uv run --extra llm python ...`. Evaluation also defaults to CPU and accepts
`--device cuda`. It samples policy actions using deterministic action seeds.

By default, each selected instruction is evaluated on scene seeds 0–19. Use
`--scene-seeds 0 1` for a quick check and `--tasks negative:purple:ball` to select
an instruction within the chosen set. Disjunction evaluation covers all three
availability conditions and reverses wording on odd scene seeds.
`--instruction-set seen-positive`, `seen-negative` (negation only), and
`seen-disjunction` (disjunction only) select narrower groups.
The optional disjunction `--paired-scenes` diagnostic evaluates held-out pairs
and both word orders on matched scenes.

The output directory contains:

- **`episodes.csv`**: instruction, seeds, reward settings, returns, episode length,
  wrong-pickup count, success, and timeout for each episode.
- **`summary.csv`**: per-instruction and overall return means/standard deviations,
  success rate, first-pickup success rate, timeout rate, and mean episode length.
  Disjunction results also include condition, category, and object-type groups.

`original_return` uses the checkpoint's configured rewards. `common_return` is
`10 × success − 2 × wrong_pickups`, excluding action costs, for comparison across
reward settings. It does not change the policy or the episode's termination rule.
First-pickup success means completing successfully without a previous wrong pickup.
Use separate output directories for seen/unseen evaluations and different
checkpoints; rerunning into an existing directory replaces its evaluation CSVs.

## 5. Verify the custom workflow

```bash
uv run --extra testing --extra llm python -m pytest \
  tests/test_pickup_pipeline.py tests/test_first_pickup_reward.py \
  tests/test_ball_scenes.py tests/test_disjunction.py tests/test_frozen_encoder.py -q
```

These tests cover scene construction, instruction splits, configurable rewards,
termination, short training/resume runs, and seen/unseen evaluation. Frozen-encoder
tests create tiny local models and need no pretrained-model download. Without the
`llm` extra, those tests are skipped. The original upstream tests remain in `tests/`.

The [custom module guide](src/minigrid/custom_scripts/README.md) maps the implementation
files. Local runs and results are ignored by Git; checkpoints and paper outputs
are not bundled with the source. Experiment-specific sweep and batch launchers
have been removed; use the shared trainer and evaluator above.

## Attribution

This project builds on [MiniGrid](https://github.com/Farama-Foundation/Minigrid),
[BabyAI](https://github.com/mila-iqia/babyai), and
[RL starter files](https://github.com/lcswillems/rl-starter-files).
The original licenses are retained in [LICENSE](LICENSE) and
[src/rl_starter_files/LICENSE](src/rl_starter_files/LICENSE).
Upstream documentation remains in `docs/`; it describes the general library.

```bibtex
@inproceedings{MinigridMiniworld23,
  author = {Maxime Chevalier-Boisvert and Bolun Dai and Mark Towers and Rodrigo Perez-Vicente and Lucas Willems and Salem Lahlou and Suman Pal and Pablo Samuel Castro and Jordan Terry},
  title = {Minigrid & Miniworld: Modular & Customizable Reinforcement Learning Environments for Goal-Oriented Tasks},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2023}
}

@article{chevalier2018babyai,
  title = {BabyAI: A Platform to Study the Sample Efficiency of Grounded Language Learning},
  author = {Chevalier-Boisvert, Maxime and Bahdanau, Dzmitry and Lahlou, Salem and Willems, Lucas and Saharia, Chitwan and Nguyen, Thien Huu and Bengio, Yoshua},
  journal = {arXiv preprint arXiv:1810.08272},
  year = {2018}
}
```
