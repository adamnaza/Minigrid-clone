# Custom BabyAI training scripts

This folder trains **GRU/CNN and frozen FLAN-T5/CNN agents** on positive and
color-negation or disjunction pickup instructions, using `BabyAI-PickupDist-v0` as the base.
Both agents share the environment, rewards, and PPO loop. By default their downstream
architecture matches; the optional no-projection FLAN variant widens its head inputs.
Held-out evaluation is available for both agents; the full-LLM agent remains deferred.

## Files and responsibilities

| File | What it does |
|---|---|
| [pickup_tasks.py](pickup_tasks.py) | Defines instruction templates, colors, object types, correct-object matching, the training instruction list, and default environment/reward settings. |
| [pickup_negation.py](pickup_negation.py) | Extends BabyAI's `PickupDist`. Selects instructions, places objects, verifies pickups, and calculates rewards. |
| [disjunction_tasks.py](disjunction_tasks.py) | Defines positive/OR instructions, the held-out color pairs, and the three scene conditions. |
| [pickup_disjunction.py](pickup_disjunction.py) | Generates three-ball scenes; reuses the pickup verifier and reward implementation from the negation environment. |
| [__init__.py](__init__.py) | Registers `BabyAI-PickupNegation-v0` and `BabyAI-PickupDisjunction-v0`. |
| [frozen_llm_model.py](frozen_llm_model.py) | Reuses the starter actor-critic, replacing GRU text processing with frozen FLAN, masked mean pooling, and an optional learned linear projection. |
| [frozen_llm_preprocessor.py](frozen_llm_preprocessor.py) | Tokenizes missions with FLAN’s tokenizer, supplies attention masks, and reuses image preprocessing. |
| [train.py](train.py) | Selects the agent and adapts the starter training script to create our environments, run PPO, log statistics, and save/resume checkpoints. |
| [evaluate.py](evaluate.py) | Evaluates final checkpoints on shared held-out instructions/scenes and writes episode and summary CSVs with original and common returns. |
| [run_reward_sweep.py](run_reward_sweep.py) | Runs original or first-pickup-only reward sweeps for both agents, with separate run directories. |

The GRU model comes from [rl_starter_files/model.py](../../rl_starter_files/model.py).
The trainer also reuses the starter's observation preprocessing and logging
utilities, and uses `torch_ac` for experience collection and PPO updates.

## Instructions and scene generation

Objects are balls, keys, and boxes. Colors are red, green, blue, purple, yellow,
and grey. The instruction templates are:

- Positive: `pick up a {color} {object_type}`.
- Negative: `pick up a {object_type} that is not {color}`.

There are 36 possible instructions. Training uniformly samples from 27:

| Instruction category | Colors named in the instruction | Count |
|---|---|---:|
| Positive | All six colors | 18 |
| Negative, included in training | Red, green, blue | 9 |
| Negative, withheld for later testing | Purple, yellow, grey | 9 |

Each allowed instruction has probability 1/27 at reset. This gives a **2:1
positive/negative episode ratio in expectation**, not exactly balanced counts in
finite runs. All six colors can appear as scene objects and in positive training
instructions. Only their combinations with negation are withheld.

Generation currently chooses the instruction first, then builds a scene for it:

1. Create one 7×7 room with three required objects.
2. Add two random objects, keeping all five type–color combinations distinct.
3. Randomize object positions and the agent's position and orientation.
4. Use BabyAI's reachability check and retry invalid scenes without changing the instruction.

For `pick up a red ball`, required objects could be a red ball, blue ball, and red
key. For `pick up a ball that is not red`, they could be a red ball, blue ball,
and green key. Extra random objects can also be valid targets for negation.
Scene-first instruction selection was discussed but has not been implemented.

Ordinary `reset()` calls sample from `TRAIN_TASKS` as before. Evaluation can select
an instruction with `reset(seed=0, options={"task": "negative:purple:ball"})`.
This override applies only to that reset; the next reset without a task samples
training instructions again. No separate test environment or saved manifest is
required. The seed controls random scene generation.

`CONFIG["max_steps"]` and the configured action count are used directly. The room
size comes from `PickupDist`, and the object count comes from the placement code;
changing the descriptive `room_size` or `objects` entries alone does not alter them.

## Actions, rewards, and observations

| Action ID | Action |
|---|---|
| 0 | Turn left |
| 1 | Turn right |
| 2 | Move forward |
| 3 | Pick up |
| 4 | Drop |

MiniGrid defines these action meanings. The agent can carry one object at a time,
so it must drop a wrong object before picking up another.

| Event | Default reward | Episode behavior |
|---|---:|---|
| Acquire an object satisfying the instruction | +10 | Ends successfully |
| Acquire an incorrect object | −2 | Continues |
| Move, turn, drop, or attempt an unsuccessful pickup | 0 | Continues |
| Reach 500 actions without success | No additional penalty | Truncates |

A penalty is charged only on an actual acquisition. Pressing pickup while already
carrying something does not charge another pickup penalty. Dropping and reacquiring
an incorrect object does. Correct pickup on action 500 still counts as success.

`--step-cost 0.01` subtracts 0.01 from every action, including invalid attempts and
terminal actions. It is optional and defaults to zero. With default pickup rewards:

```text
episode return = 10 × successful_completion − 2 × wrong_pickups − step_cost × actions
```

The agent receives the usual partial observation and mission text. The starter
preprocessor converts the observation image into a tensor and the mission into
word IDs. The model uses a CNN for the observation and a GRU for the instruction,
concatenates their features, and predicts action probabilities and a value estimate.
Temporal memory is disabled by default; the text GRU still processes the mission.
Internal target lists and task matching rules are not supplied to the policy.

## Run training

Run commands from the repository root (the directory containing `pyproject.toml`).
Install the project dependencies first; uv creates and manages `.venv`, so no
manual activation is needed:

```bash
uv sync
```

For installation instructions and automated test commands, see the
[uv run guide](../../../UV_GUIDE.md).

Run training with:

```bash
# Short smoke run in a separate directory.
uv run python -m minigrid.custom_scripts.train --model gru_smoke --frames 4096

# Fresh pilot with the default 3M total environment-step budget.
uv run python -m minigrid.custom_scripts.train --model gru_pilot --seed 1

# Continue the same run to 5M TOTAL steps, not another 5M.
uv run python -m minigrid.custom_scripts.train --model gru_pilot --seed 1 --frames 5000000 --checkpoint-frames 4000000 5000000

# Separate experiment with an action cost.
uv run python -m minigrid.custom_scripts.train --model gru_step_cost --seed 1 --step-cost 0.01
```

Use a new model name for a fresh run. Reusing a directory containing `status.pt`
loads its model, optimizer, and cumulative training counters (plus vocabulary for
the GRU). Resume with the same agent and model/tokenizer settings.

| Setting | Default | Meaning |
|---|---|---|
| `--agent` | `gru` | Choose `gru` or `frozen-flan` |
| `--llm-model` | `google/flan-t5-base` | Pretrained encoder/tokenizer for the frozen agent |
| `--llm-revision` | `main` | Shared Hugging Face revision; use a commit ID to pin an experiment |
| `--no-text-projection` | Off | Frozen FLAN: use all pooled encoder features rather than projecting to 128 |
| `--algo` | `ppo` | Learning algorithm |
| `--frames` | 3,000,000 | Total environment steps, including resumed steps |
| `--procs` | 16 | Environments collecting experience for one shared model |
| `--frames-per-proc` | 128 for PPO | Steps collected per environment before training updates |
| `--batch-size` | 256 | Transitions per PPO minibatch with the default recurrence of 1 |
| `--epochs` | 4 | Passes over each collected rollout |
| `--device` | `cpu` | Training device; use `cuda` with working GPU support |
| `--threads` | 4 | PyTorch intra-operation CPU threads |
| `--recurrence` | 1 | No temporal memory by default |
| `--correct-reward` / `--wrong-reward` / `--step-cost` | 10 / −2 / 0 | Environment reward settings |

With the defaults, each collection cycle gathers 16 × 128 = **2,048 steps** across
all environments. The budget may be exceeded slightly to finish a whole rollout.
Text processing is enabled by default in this custom trainer.

## Logs and checkpoints

Outputs default to `runs/<model>/` at the project root (located by searching
source-file ancestors for `pyproject.toml`; installed packages without that marker
use `./runs/`). An existing `RL_STORAGE`
environment variable overrides this location. The local `runs/` and `results/`
folders are ignored by Git.

- `log.txt`: command, settings, and progress messages.
- `log.csv`: training return/episode-length statistics, speed, and optimization metrics.
- TensorBoard event files: scalar training metrics.
- `config.json`: recorded training and environment settings.
- `status.pt`: latest saved model, optimizer, settings, and counters; GRU checkpoints also include their word vocabulary. FLAN checkpoints include frozen encoder weights, so they are much larger. The tokenizer is loaded from the configured model/revision.
- `checkpoint_1000000.pt`, `checkpoint_2000000.pt`, `checkpoint_3000000.pt`:
  default milestone copies, saved after the rollout that crosses each target.

The recorded checkpoint step count is authoritative; a milestone filename names
the target rather than necessarily the exact step count. `--save-interval` controls
periodic saves in collection/update cycles. Setting it to zero disables only
periodic saves: milestone saves and the save after normal completion still occur.
An interrupted run does not automatically save its latest in-memory state.

Source hashes and custom configuration checks have been removed. **Use a fresh
model name when changing experiment settings.** Incompatible model shapes still
fail during weight loading. Resume restores the optimizer but resets environment
and random-generator state, so it is not an exact continuation of an uninterrupted
random sequence. The recorded configuration is for reference, not validation.

Training logs summarize recent episode returns and lengths. They are not held-out
evaluation results or a complete per-episode dataset.

## Verification performed

Earlier local CPU checks passed for the GRU/CNN pipeline:

- 1,000 generated episodes covered all 27 training instructions and excluded held-out negations.
- Scripted pickups checked recovery, reward values, the optional action cost, and 500-step timeouts.
- Training completed 32,768 steps with 16 environments and resumed to 40,960 steps.
- CNN, GRU, actor, and critic parameters changed and remained finite.
- Checkpoint restoration, CSV logging, and TensorBoard output worked.

After the uv refactor and frozen-agent implementation, CPU checks also passed:

- The environment checks above were rerun against the new package paths.
- GRU training ran for 2,048 steps and resumed to 3,072 steps.
- Real FLAN-T5-base training ran for 128 steps and resumed to 1,024 steps.
- Saved FLAN encoder weights exactly matched the original pretrained encoder;
  the projection, CNN, actor, and critic changed, and optimizer counters continued.
- Two offline tests passed for pooling, padding, frozen weights, gradients, and PPO.
- Existing wrapper tests: 2,051 passed and 192 skipped.

These checks used PyTorch 2.15.0 with CUDA 13.2, whose CUDA build required a newer
driver than the local driver exposes, so they ran on CPU. The project now pins
PyTorch 2.11.0 with CUDA 12.8 on Linux/Windows for compatibility with that driver.
Two incomplete CUDA library installations were repaired before verification.
The new report is `misc/frozen_llm_verification/report.json`.

The verification script, logs, checkpoints, and report are local artifacts under
ignored `misc/` and are not required for training. These checks establish that the
pipeline runs and updates parameters, not convergence or generalization.

## Frozen FLAN-T5/CNN training

Install the optional dependencies and keep the extra on subsequent uv commands:

```bash
uv sync --extra llm

# Short CPU check, using a new model name.
uv run --extra llm python -m minigrid.custom_scripts.train \
  --agent frozen-flan --model flan_smoke --frames 128 \
  --procs 2 --frames-per-proc 16 --batch-size 16 --epochs 1 --device cpu

# Full pilot, once a short run works on the chosen device.
uv run --extra llm python -m minigrid.custom_scripts.train \
  --agent frozen-flan --model flan_pilot --frames 3000000 --device cuda
```

The first FLAN run downloads the public model/tokenizer from Hugging Face. Later
runs reuse downloaded files; **instruction embeddings are not cached**. CPU works
without CUDA. Use `--device cuda` only with a compatible PyTorch build and driver.
A small smoke run verifies execution, not learning quality or the full-run budget.

By default the model uses FLAN-T5-base's **encoder only**, in float32. It averages final token
vectors over non-padding positions, then applies one trainable `Linear(768, 128)`
without extra layers or activations. Concatenating with the 64 CNN features keeps
the actor/critic input at 192 features. The CNN, actor, critic, and forward method
are inherited from the starter `ACModel`; only text encoding is replaced.

With `--no-text-projection`, mean pooling remains, but the projection becomes an
identity operation with no parameters. All **768 pooled features** are concatenated
with the 64 CNN features, giving **832 inputs** to each head. Only the first actor
and critic layers change width; their 64-unit hidden layers and `Tanh` activations
remain unchanged. The encoder is still frozen. This tests the text interface and
its parameterization, not removal of mean pooling or fine-tuning FLAN.

The encoder has gradients disabled and remains in evaluation mode even when PPO
calls `train()`. Its output is computed under `no_grad()`, but the projection is
outside that context and learns normally. Starter initialization runs before FLAN
is attached, preserving pretrained weights. The model's `parameters()` yields only
trainable parameters because torch-ac's gradient-norm logging assumes gradients
exist; `named_parameters()` and `state_dict()` still include the encoder.

The preprocessor returns image tensors plus a nested `DictList` containing token
IDs and attention masks. PPO can slice these together into minibatches. FLAN uses
its pretrained tokenizer, not the GRU's learned word-ID vocabulary.

Use the same `--agent`, `--llm-model`, and `--llm-revision` when resuming a FLAN run.
Keep `--no-text-projection` consistent as well. Changing that flag requires a fresh
model directory; projected checkpoints cannot be resumed as unprojected models.
The evaluator restores the option from the checkpoint automatically. Older
checkpoints without the field use the original 128-dimensional projection.
Use a distinct model directory for each agent. The starter evaluator/visualizer
constructs the GRU architecture and **cannot load FLAN checkpoints**; evaluation for both agents is provided by `minigrid.custom_scripts.evaluate`.

Offline model tests use a tiny local T5 and require no model download:

```bash
uv run --extra testing pytest tests/test_frozen_llm.py tests/test_projection_study.py -q
```

## Shared eight-configuration comparison

This is the common reward matrix for comparing **GRU and frozen FLAN with the
128-dimensional projection** across four environments: two-ball negation,
five-object negation (`mixed`), three-ball disjunction, and five-object
disjunction. Earlier sweeps provide most settings; the 48 additional runs in
`run_matched_training` fill the remaining settings. This records the intended
comparison, not confirmation that every training run and evaluation is finished.

| ID | Pickup behavior | Correct on first pickup | Correct after a wrong pickup | Wrong pickup | Reward per action |
|---|---|---:|---:|---:|---:|
| C1 | Continue after wrong pickup; reward any correct pickup | +10 | +10 | −2 | −0.1 |
| C2 | Continue after wrong pickup; reward any correct pickup | +10 | +10 | −2 | −1 |
| C3 | Continue after wrong pickup; first-pickup-only bonus | +10 | 0 | −2 | −0.1 |
| C4 | Continue after wrong pickup; first-pickup-only bonus | +10 | 0 | −2 | −1 |
| C5 | Continue after wrong pickup; smaller later correct bonus | +30 | +10 | −2 | −0.1 |
| C6 | Continue after wrong pickup; smaller later correct bonus | +30 | +10 | −2 | −1 |
| C7 | End on any actual pickup | +10 | Not applicable | −2 | −0.1 |
| C8 | End on any actual pickup | +10 | Not applicable | −2 | −1 |

“First pickup” means the first **successful acquisition of an object**, not the
first attempted pickup action. In C3–C6, picking up a wrong object removes the
first-pickup bonus eligibility for the rest of that episode. Every correct
pickup ends the episode, including a correct pickup receiving zero bonus in
C3/C4. C7/C8 also end immediately on a wrong pickup. Otherwise, episodes can
continue until the 500-step limit.

The per-action penalty applies to **every action, including the terminal pickup**.
For example, C2 gives +9 on a correct pickup and −3 on a wrong pickup. CLI
`--step-cost` is a positive amount that is subtracted: use `0.1` or `1`, not
negative values.

For all eight settings, use `--wrong-reward -2`. The behavior flags are:

| Settings | Training flags (in addition to `--step-cost`) |
|---|---|
| C1/C2 | `--correct-reward 10` (default continuation and later bonus) |
| C3/C4 | `--correct-reward 10 --first-pickup-reward-only` |
| C5/C6 | `--correct-reward 30 --later-correct-reward 10` |
| C7/C8 | `--correct-reward 10 --terminate-on-wrong-pickup` |

The comparison uses three training runs per agent/setting, a 3-million-step
budget, PPO, partial observations, and no temporal memory (`--recurrence 1`).
The target matrix is **48 runs per environment** (8 settings × 2 agents × 3 runs),
or **192 runs across the four environments**, combining existing and new runs.
Other historical reward settings remain exploratory comparisons outside this matrix.

The frozen-FLAN **no-projection** experiment uses the same eight settings only
in two-ball negation and three-ball disjunction. It adds 24 runs per simple
environment (8 settings × 3 seeds); no-projection runs in the complex
environments are outside the current scope.

## Complete the matched baseline controls on 12 computers

`run_matched_training` trains only the 48 additional controls needed to complete
the eight-setting comparison. These use GRU and frozen FLAN **with projection**,
three training seeds (0, 1, 2), PPO, no memory, and 3 million steps per model.
Every wrong pickup gives −2 and allows the episode to continue. Correct pickups
end the episode; action costs are subtracted on every step.

| Environment | Missing reward settings | Runs |
|---|---|---:|
| Two-ball negation | +10 any correct, +10 first-correct only, +30 first/+10 later; all at cost 0.1 | 18 |
| Five-object negation | +30 first/+10 later at cost 0.1 | 6 |
| Three-ball disjunction | +30 first/+10 later at costs 0.1 and 1 | 12 |
| Five-object disjunction | +30 first/+10 later at costs 0.1 and 1 | 12 |

The fixed plan has **12 disjoint queues**, each containing **two GRU and two
projected-FLAN runs**. Assign a different queue number to each computer sharing
the run storage. Preview a queue before launching it:

```bash
uv run python -m minigrid.custom_scripts.run_matched_training --queue 1 --dry-run
```

Run this on computer 1; use queue numbers 2–12 on the other computers and change
the session name to match:

```bash
tmux new-session -d -s matched-train-1 'uv run python -m minigrid.custom_scripts.run_matched_training --queue 1 --device cuda'
tmux attach -t matched-train-1
```

Outputs default to `runs/matched_comparison/<model_name>/` (or
`$RL_STORAGE/matched_comparison/<model_name>/` when set). Each model saves the
usual `status.pt`, milestone checkpoints, `config.json`, logs, and TensorBoard
events. Use `--output-dir PATH` for a different shared location. Completed
checkpoints are skipped; partial checkpoints resume through the existing
trainer. A training failure stops its queue, which can be restarted with the
same command after resolving the problem. Do not launch duplicate instances of
the same queue. This plan launches training only; evaluation is separate.

Once all 48 models are complete, evaluate seen and unseen instructions with
`evaluate_available_runs`. For computer 1 of 12:

```bash
tmux new-session -d -s matched-eval-1 'uv run python -m minigrid.custom_scripts.evaluate_available_runs --roots runs/matched_comparison --instruction-set both --output-dir results/evaluation_matched --shards 12 --shard 1 --device cuda'
```

On the other computers, change both the session suffix and `--shard` to 2–12.
For six computers, use `--shards 6` consistently and shard numbers 1–6.
The evaluator distributes models using episode counts separately for each agent
type; evaluation queues are independent of training queue numbers. Assignment
does not change as evaluations finish. Keep the checkpoint collection and shard
count fixed while queues are running, and do not launch the same shard twice.
Completed evaluations are skipped when restarting a queue.

Outputs are under
`results/evaluation_matched/{seen,unseen}/runs/matched_comparison/<model_name>/`.
Check all 96 evaluation sets without launching evaluation:

```bash
uv run python -m minigrid.custom_scripts.evaluate_available_runs --roots runs/matched_comparison --instruction-set both --output-dir results/evaluation_matched --dry-run
```

Completion is reported as `Already complete: 96; queued: 0`, with zero skipped
checkpoints and errors. These commands do not include paired-scene diagnostics.

## Projection comparison: negation and disjunction

The `projection-study` preset tests four pickup behaviors at **both 0.1 and 1
step cost**. Every wrong pickup gives −2; every correct pickup ends the episode.

| Behavior | First correct pickup | Correct after a mistake | Wrong pickup |
|---|---:|---:|---|
| Continue; reward any correct pickup | +10 | +10 | −2, continue |
| Continue; first-pickup-only bonus | +10 | 0 | −2, continue |
| Continue; smaller recovery bonus | +30 | +10 | −2, continue |
| End on any actual pickup | +10 | — | −2, end |

The cost is subtracted on every action, including correct/incorrect pickups.
First-pickup eligibility depends on actual acquired objects, not empty pickup
attempts. This preserves the existing reward implementation.

Use **frozen FLAN without projection**, no memory, 3M steps per run, with:

| Task family | Scene setup | Runs per seed |
|---|---|---:|
| Negation | `two-balls` | 8 |
| Negation | `mixed` (five objects, three types) | 8 |
| Disjunction | `three-balls` | 8 |
| Disjunction | `five-objects` | 8 |

There are **32 runs per seed, 96 for seeds 0/1/2**. GRU runs are not repeated by
default. For one setup:

```bash
uv run python -m minigrid.custom_scripts.run_reward_sweep --reward-mode projection-study --task-family negation --scene-setup two-balls --no-text-projection --seed 0 --device cuda
```

Queue all four environments on one computer (from the repository root):

```bash
tmux new-session -d -s babyai-no-projection-seed0 'for spec in negation:two-balls negation:mixed disjunction:three-balls disjunction:five-objects; do uv run python -m minigrid.custom_scripts.run_reward_sweep --reward-mode projection-study --task-family "${spec%%:*}" --scene-setup "${spec#*:}" --no-text-projection --seed 0 --device cuda || exit; done'
```

Change both the session suffix and `--seed` to 1 or 2 on the other computers.
Add `--dry-run` to the sweep command to inspect commands without starting jobs.
Rerunning resumes existing checkpoints and does not update completed runs.

Default output directories (or under `$RL_STORAGE`):

```text
runs/projection_study_negation_two_balls_no_projection/
runs/projection_study_negation_mixed_no_projection/
runs/projection_study_disjunction_three_balls_no_projection/
runs/projection_study_disjunction_five_objects_no_projection/
```

Each model name also ends with `_no_projection`, for example
`frozen-flan_wrong2_cost1_seed0_first30_later10_three_balls_disjunction_no_projection`.
Checkpoints, `config.json`, and evaluation CSVs record `no_text_projection`.

Evaluate a completed setup using the shared evaluator:

```bash
for subset in seen unseen; do
  uv run python -m minigrid.custom_scripts.evaluate --runs-dir runs/projection_study_negation_two_balls_no_projection --instruction-set "$subset" --output-dir "results/evaluation_projection_negation_two_balls_${subset}" --device cuda || break
done
```

Replace the task/scene in both paths for the other setups. For disjunction, the
additional diagnostic uses `--instruction-set unseen --paired-scenes` with a
separate output directory ending in `_paired`. Original and common returns keep
their existing definitions. Evaluation does not require `--no-text-projection`.

Omit `--no-text-projection` from the same training preset to train matched
**projected FLAN controls** in separate directories without that suffix. Reuse
existing controls only when environment, rewards, budget, and training seed match.
In particular, +30 first/+10 later was not part of the original disjunction sweep,
and some negation comparisons do not yet have all three seeds. This preset does
not automatically launch those additional control runs.

## Reward sweep: both agents, eight configurations each

Preview all commands without starting training:

```bash
uv run --extra llm python -m minigrid.custom_scripts.run_reward_sweep --dry-run
```

Start the full sweep:

```bash
uv run --extra llm python -m minigrid.custom_scripts.run_reward_sweep
```

This runs **16 separate training jobs sequentially** (GRU first, then frozen FLAN),
each with 3 million total environment steps, seed 0, and `--device cuda`.
The other exposed training settings match the existing trainer defaults. The full
sweep requests 48 million steps, with each run rounded up to a complete rollout.

Each agent uses all combinations below, always with correct-pickup reward +10:

| Wrong-pickup reward | Per-action reward | Trainer's `--step-cost` |
|---:|---:|---:|
| −2 | 0 | 0 |
| −2 | −1 | 1 |
| −2 | −0.1 | 0.1 |
| −2 | −0.01 | 0.01 |
| −10 | 0 | 0 |
| −10 | −1 | 1 |
| −10 | −0.1 | 0.1 |
| −10 | −0.01 | 0.01 |

The launcher accepts **signed** `--step-penalties` and converts them to positive
costs because the environment subtracts `step_cost`. The cost applies to every
action, including pickups: with cost 1, a correct pickup gives +9 and a wrong
pickup gives −3 or −11. Wrong pickups still allow the episode to continue.
The environment's default rewards are not changed by this script.

Outputs go under `runs/reward_sweep/` by default, or
`$RL_STORAGE/reward_sweep/` if set. Override with `--output-dir`. Each agent/reward/
seed combination has its own directory, for example
`frozen-flan_wrong10_cost0p01_seed0/`, containing the trainer's usual logs and
checkpoints. Training output also remains visible in the terminal.

The sweep stops if a job fails. Rerun the same command to resume from saved
checkpoints; runs already at the target budget perform no additional PPO updates.
Use a new output directory for a fresh sweep, and keep the other training settings
unchanged when resuming. To extend the existing runs, pass `--frames 5000000`.

To run all 16 configurations with LSTM memory:

```bash
uv run --extra llm python -m minigrid.custom_scripts.run_reward_sweep \
  --recurrence 8 --output-dir src/minigrid/custom_scripts/runs/reward_sweep_memory
```

This keeps seed 0 and three million steps per run. Recurrence defaults to 1
(no memory); values above 1 enable memory for both agents. Memory run names
include `_recurrence8` (or the selected value), keeping them separate from
existing no-memory checkpoints even if the same output directory is used.
The default rollout length of 128 and batch size of 256 support recurrence 8.
Add `--dry-run` to preview commands. Evaluate these runs by passing
`--runs-dir src/minigrid/custom_scripts/runs/reward_sweep_memory` and
`--output-dir src/minigrid/custom_scripts/results/evaluation_memory` to the evaluator.

For a short execution check in a **separate** directory:

```bash
uv run --extra llm python -m minigrid.custom_scripts.run_reward_sweep \
  --output-dir misc/reward_sweep_smoke --frames 32 --procs 2 \
  --frames-per-proc 16 --batch-size 16 --epochs 1 \
  --wrong-rewards -2 --step-penalties -0.01 --device cpu
```

This checks both agents on one reward configuration. Select one agent using
`--agents gru` or `--agents frozen-flan`. Other PPO settings, FLAN model selection,
logging, and checkpoint intervals retain the shared trainer's defaults.
Compare agents within each reward configuration; raw returns across different
reward scales are not directly comparable measures of task performance.

## First-pickup-only reward sweep

```bash
uv run --extra llm python -m minigrid.custom_scripts.run_reward_sweep --reward-mode first-pickup
```

Use `--reward-mode original` (the default) for the original reward sweep.
The mode selects both reward behavior and default reward combinations; explicit
`--wrong-rewards`, `--step-penalties`, and `--output-dir` override those defaults.
Add `--dry-run` to preview commands without starting training. Defaults are 16
sequential runs (GRU and frozen FLAN), seed 0, three million steps per run, CUDA,
and no temporal memory (`--recurrence 1`). Wrong-pickup rewards are `-2`, `-6`,
`-10`, and `-14`, each combined with per-action rewards `-1` and `-0.1`. The runner
converts these action penalties to positive `--step-cost` values.

Each run passes `--first-pickup-reward-only` to the trainer. A correct first actual
pickup receives +10 before the step cost; after any wrong pickup, a correct pickup
receives only the negative step reward. Wrong pickups retain their penalty and
allow continuation. Correct pickups always end the episode; the limit remains
500 steps. Empty pickup attempts do not consume bonus eligibility, which resets
every episode. Omitting the flag from `train.py` retains original rewards.

Outputs default to **`runs/first_pickup_reward_sweep/` at the repository root**,
or `$RL_STORAGE/first_pickup_reward_sweep/` when set. Override with `--output-dir`.
Run names include `_first_pickup`, for example:

```text
runs/first_pickup_reward_sweep/
├── gru_wrong2_cost1_seed0_first_pickup/
├── gru_wrong6_cost0p1_seed0_first_pickup/
├── frozen-flan_wrong10_cost1_seed0_first_pickup/
└── frozen-flan_wrong14_cost0p1_seed0_first_pickup/
```

Every run contains `status.pt`, milestone checkpoints, `config.json`, `log.csv`,
`log.txt`, and TensorBoard events. Rerunning resumes saved runs; completed runs
perform no additional updates. The reward-mode flag is saved in the checkpoint;
the trainer rejects resuming with a different mode. Older checkpoints without
the flag retain original rewards.

```bash
uv run --extra llm python -m minigrid.custom_scripts.evaluate \
  --runs-dir runs/first_pickup_reward_sweep \
  --output-dir results/evaluation_first_pickup
```

Evaluation restores the reward mode and records it in CSV metadata. Original
return follows that mode. **Common return is unchanged:
`10 * eventual_completion - 2 * wrong_pickups`**, even when the actual completion
bonus was withheld. `success` still means eventual completion. First-pickup
success can be calculated as `success == 1 and wrong_pickups == 0`.

## Larger correct-pickup rewards

Run the three larger-bonus configurations with both -2 and -5 wrong-pickup
penalties for GRU and frozen FLAN:

```bash
uv run python -m minigrid.custom_scripts.run_reward_sweep \
  --reward-mode large-correct --seed 2
```

| Configuration | First correct pickup | Correct pickup after a mistake | Wrong pickup | Per action |
|---|---:|---:|---:|---:|
| First-pickup only | +30 | 0 | -2 or -5 | -1 |
| Larger first bonus, smaller later bonus | +30 | +10 | -2 or -5 | -1 |
| Original behavior with larger bonus | +30 | +30 | -2 or -5 | -1 |

These are twelve sequential runs, each with three million steps, no memory, and
the same PPO defaults as the earlier sweeps. Every action incurs the cost,
including pickups. Wrong pickups continue the episode; any correct pickup ends
it. Failed pickup attempts do not consume first-pickup eligibility.
Add `--dry-run` to preview. Rerun the same command to resume saved checkpoints.

To run only the six new -5 configurations, use:

```bash
uv run python -m minigrid.custom_scripts.run_reward_sweep \
  --reward-mode large-correct --seed 2 --wrong-rewards -5
```

Outputs default to `runs/large_correct_reward_sweep/` (or under `$RL_STORAGE`).
Run names end in `_first30_later0`, `_first30_later10`, or `_first30_later30`,
for example `gru_wrong2_cost1_seed2_first30_later10` or
`gru_wrong5_cost1_seed2_first30_later10`. Existing run names are
unchanged. For individual training runs, `--correct-reward` sets the first bonus
and `--later-correct-reward` sets the bonus after a wrong pickup. If omitted,
the later bonus equals the correct reward, or zero with `--first-pickup-reward-only`.

```bash
uv run python -m minigrid.custom_scripts.evaluate \
  --runs-dir runs/large_correct_reward_sweep \
  --output-dir results/evaluation_large_correct
```

Evaluation restores both bonuses from the checkpoint. Common return remains
`10 * eventual_completion - 2 * wrong_pickups`, allowing comparison with earlier runs.

## End the episode on an incorrect pickup

```bash
uv run python -m minigrid.custom_scripts.run_reward_sweep \
  --reward-mode stop-on-wrong --seed 0 --device cuda
```

This runs GRU and frozen FLAN with +10 for a correct pickup, incorrect-pickup
penalties of -10 and -2, each with step costs of 1, 0.1, and 0 (twelve runs).
Both correct and incorrect
pickups end the episode. A failed attempt to pick up an object does not end it.
Every action incurs the step cost, including the final pickup: at cost 1,
the correct-pickup step pays +9 and the incorrect-pickup step pays -11.
The 500-step limit, three-million-step training budget, and no-memory setting
remain the defaults. Add `--dry-run` to preview, or change `--seed` for another run.

For training that continues after an SSH disconnect, launch from the repository root:

```bash
tmux new-session -d -s babyai-stop-on-wrong 'uv run python -m minigrid.custom_scripts.run_reward_sweep --reward-mode stop-on-wrong --seed 0 --device cuda'
```

Outputs go to `runs/stop_on_wrong_reward_sweep/`, or under `$RL_STORAGE` if set.
Names include `_stop_on_wrong`, for example `gru_wrong10_cost0p1_seed0_stop_on_wrong`.
Individual training runs can enable the behavior with `--terminate-on-wrong-pickup`.
The setting is saved in checkpoints and restored by evaluation; older checkpoints
default to continuing after incorrect pickups. Resuming with different termination
settings is rejected. Rerunning the same command resumes the saved training progress.

```bash
uv run python -m minigrid.custom_scripts.evaluate \
  --runs-dir runs/stop_on_wrong_reward_sweep \
  --output-dir results/evaluation_stop_on_wrong --device cuda
```

Success and correct-first-pickup rates coincide in this environment. Common return
keeps its existing formula (`10 * success - 2 * wrong_pickups`). Episodes that end
on an incorrect pickup are failures, not timeouts, including at the time limit.
Because termination changes the task, interpret comparisons to continuation runs
alongside the termination setting.

## Current plan: two-ball negation study

This study uses the **two-ball** environment, comparing GRU and frozen
FLAN with eight reward configurations and training seeds 0, 1, and 2. Five-ball
experiments remain deferred; the disjunction study is described below. Use the preset below rather than the
earlier broad ball-comparison loop.

| Configuration | First correct | Later correct | Wrong pickup | Step cost | End on wrong pickup? |
|---|---:|---:|---:|---:|---|
| Original baseline | +10 | +10 | -2 | 1 | No |
| Larger completion bonus | +30 | +30 | -2 | 1 | No |
| First-pickup baseline | +10 | 0 | -2 | 1 | No |
| Larger first-pickup bonus | +30 | 0 | -2 | 1 | No |
| Smaller recovery bonus | +30 | +10 | -2 | 1 | No |
| Stronger wrong penalty | +30 | +10 | -5 | 1 | No |
| Termination comparison | +10 | — | -2 | 1 | Yes |
| Primary configuration | +10 | — | -2 | 0.1 | Yes |

Step cost is subtracted on every action, including the terminal pickup. A correct
pickup always ends the episode. All scenes contain two balls of distinct colors
with exactly one valid target. Training uses six positive instructions and three
seen negations, sampled uniformly (2:1 positive/negative). Negations of purple,
yellow, and grey are held out. Partial observation and the 500-step limit remain.

From the repository root on each remote computer, use a different training seed:

```bash
tmux new-session -d -s babyai-negation-seed0 'uv run python -m minigrid.custom_scripts.run_reward_sweep --reward-mode negation-study --seed 0 --device cuda'
```

For the other two computers, change both `seed0` and `--seed 0` to seed 1 or 2.
There are **16 sequential runs per seed**, three million steps per run, no memory,
and **48 runs across all three seeds**. Earlier lab timings suggest roughly
18–19 training hours per seed, with throughput dependent on the computer and
environment. Keep the same repository revision and dependency versions on all
computers. Inspect with `tmux attach -t babyai-negation-seed0`; detach with
Ctrl+B, then D. Add `--dry-run` to preview commands without launching training.

The preset automatically selects `two-balls` and rejects conflicting reward,
scene, or memory overrides. Results default to `runs/negation_study/`, or under
`$RL_STORAGE`. Names retain the seed, reward settings, and `_two_balls` suffix.
Rerunning resumes saved checkpoints. If these same runs were already started in
`runs/ball_comparison/`, pass `--output-dir runs/ball_comparison` to reuse those
checkpoints. Changing the preset does not change an already-running tmux queue.

After training, evaluate unseen and seen instructions into separate folders:

```bash
uv run python -m minigrid.custom_scripts.evaluate \
  --runs-dir runs/negation_study --output-dir results/evaluation_negation_study \
  --device cuda

uv run python -m minigrid.custom_scripts.evaluate \
  --runs-dir runs/negation_study --instruction-set seen \
  --output-dir results/evaluation_negation_study_seen --device cuda
```

Each checkpoint gets 60 unseen episodes (3 instructions × 20 scene seeds) and
180 seen episodes (9 instructions × 20). Separate seen-positive and seen-negative
episodes during analysis. Report correct-first-pickup rate, both returns, wrong
pickups, success, timeouts, and episode length, including variation across training
seeds. Choose settings on seen-task evidence rather than repeatedly tuning to the
held-out negation scores. The primary configuration above is fixed in advance;
the other seven are reward-design comparisons.

## Disjunction study: three balls

The instruction is `pick up a red ball or a blue ball`, with either alternative
accepted. All scenes contain three differently colored balls in the same 7×7 room,
with partial observations, no memory, and a 500-step limit.

Training explicitly samples **50% positive instructions and 50% disjunctions**.
Positive instructions cover all six colors. Of the 15 unordered color pairs,
12 are used in training and these three are held out in **both word orders**:
red/green, blue/purple, yellow/grey. Every color has four training partners and one
held-out partner. Training samples both word orders equally. The three OR scene
conditions are equally probable and are fixed through scene-generation retries:

| Condition for “red or blue” | Example balls | Valid colors |
|---|---|---|
| `first-only` | red, yellow, grey | red |
| `second-only` | blue, yellow, grey | blue |
| `both` | red, blue, yellow | red or blue |

Positive scenes contain the requested color and two other colors. Positions,
placement order, and agent pose are randomized, and all objects must be reachable.

The preset uses six reward configurations for each of GRU and frozen FLAN:

| Behavior | First correct | Correct after a mistake | Wrong pickup | Step cost |
|---|---:|---:|---:|---:|
| End on any pickup | +10 | — | −2, end | 0.1 |
| End on any pickup | +10 | — | −2, end | 1 |
| Continue after mistakes; first-pickup-only bonus | +10 | 0 | −2, continue | 0.1 |
| Continue after mistakes; first-pickup-only bonus | +10 | 0 | −2, continue | 1 |
| Continue after mistakes; bonus on any correct pickup | +10 | +10 | −2, continue | 0.1 |
| Continue after mistakes; bonus on any correct pickup | +10 | +10 | −2, continue | 1 |

Every correct pickup ends the episode. Step cost is subtracted on **every** action,
including pickups. A failed attempt that acquires no object does not remove bonus
eligibility. The default budget is three million total steps, seed 0.

Run from the repository root, changing the session name and seed on each computer:

```bash
tmux new-session -d -s babyai-disjunction-seed0 'uv run python -m minigrid.custom_scripts.run_reward_sweep --reward-mode disjunction-study --seed 0 --device cuda'
```

There are **12 runs per seed, 36 across seeds 0/1/2**. Add `--dry-run` to inspect
the commands. Rerunning resumes the same checkpoints; completed runs receive no
further updates. Do not run two queues that write to the same model directories.

Continuation runs that always award the correct-pickup bonus have neither the
`_first_pickup` nor `_stop_on_wrong` suffix, for example
`gru_wrong2_cost1_seed0_three_balls_disjunction`. Existing run names are unchanged.
An already-running queue will not pick up changes to this preset; rerun the updated
command after that queue exits to include the added configurations.

Checkpoints and logs go to `runs/disjunction_study/` (or `$RL_STORAGE/disjunction_study`).
For example:

```text
runs/disjunction_study/
  gru_wrong2_cost0p1_seed0_stop_on_wrong_three_balls_disjunction/
    status.pt
    config.json
    log.csv
    log.txt
    ...
  frozen-flan_wrong2_cost1_seed0_first_pickup_three_balls_disjunction/
    ...
```

Individual training also supports `--task-family disjunction`, which selects the
registered disjunction environment and `three-balls` automatically. Specify the
reward flags explicitly for individual runs; the six-setting preset supplies them.
The checkpoint stores the task family and scene settings. Negation remains the
default for old checkpoints; resuming a checkpoint under another family is rejected.

After training, evaluate each completed checkpoint on seen and unseen instructions:

```bash
uv run python -m minigrid.custom_scripts.evaluate --runs-dir runs/disjunction_study --instruction-set seen --device cuda
uv run python -m minigrid.custom_scripts.evaluate --runs-dir runs/disjunction_study --instruction-set unseen --device cuda
```

Outputs default to `results/evaluation_disjunction_seen/<run>/` and
`results/evaluation_disjunction_unseen/<run>/`. Evaluation reads the family from
the checkpoint; no evaluation family flag is needed. Use `--checkpoint` for one
model, `--tasks` to select canonical instruction IDs, or `--instruction-set
seen-positive` / `seen-disjunction` for separate controls. Each pair uses scene
seeds 0–19 for **each condition**, with canonical wording on even seeds and reversed
wording on odd seeds. Thus each model gets 840 seen episodes (720 OR + 120 positive)
and 180 unseen episodes. Evaluation replaces files in its output directory.

The episode CSV adds `color_pair`, `wording_order`, `scene_condition`,
`paired_scene`, and `first_picked_color` to the usual returns, wrong pickups,
success, timeout, and episode length. Summary rows include each instruction,
each scene condition, each instruction category, and overall results. The summary
also records `first_pickup_rate` (success with no wrong pickups / all episodes).
Common return remains `10 * success - 2 * wrong_pickups` for all reward modes.
Compare the first-only and second-only conditions separately; the uniform-object
choice references are 1/3 for single-alternative scenes and 2/3 for both-present.

Run the additional paired-scene diagnostic without retraining:

```bash
uv run python -m minigrid.custom_scripts.evaluate --runs-dir runs/disjunction_study --instruction-set unseen --paired-scenes --device cuda
```

This writes `results/evaluation_disjunction_paired/<run>/`. For a given seed, the
three held-out pairs and both wording orders use the **same grid and agent pose**.
One ball from each held-out pair is present, so changing the instruction changes
the correct ball. Each color is present in ten of the twenty scenes. This adds
120 episodes per model (20 scenes × 3 pairs × 2 word orders). It is a separate
diagnostic, not a replacement for the standard seen/unseen evaluation.

## Disjunction study: five objects and three types

Use `--scene-setup five-objects` with `--reward-mode disjunction-study` to test
the more complex scene. Both alternatives share a type, for example
`pick up a red key or a blue key`. Tasks target balls, keys, and boxes equally.
Every normal scene contains all three types in a randomized **2/2/1** distribution,
with five unique type/color combinations. The singleton type is sampled among all
types for positive and single-alternative scenes; in `both` scenes the requested
type must have two objects, so the singleton is one of the other types.
Wrong-type distractors include instruction colors. Object placement is shuffled
and every object is reachable without first moving another object.

There is exactly one valid target for positive, `first-only`, and `second-only`
scenes, and exactly two for `both`. The uniform-object-choice references are
therefore **20% and 40%**, respectively (not random-action policy success rates).

The existing color-pair split applies separately to every type: red/green,
blue/purple, and yellow/grey are held out for balls, keys, and boxes, in both
word orders. Training remains 50% positive and 50% OR, with equal sampling within
each category, and equal probabilities for the three OR conditions. There are
18 positive training instructions and 36 seen unordered OR pairs (72 word orders).
The test set contains nine held-out unordered pair/type combinations.

Keep the same six reward configurations, agents, no-memory setting, and three-million
step budget as the three-ball study: **12 runs per seed, 36 for seeds 0/1/2**.
This controls total training steps; the larger task vocabulary means fewer
episodes per instruction, so the comparison changes both scene complexity and
task diversity.

From the repository root, use a different seed/session on each computer:

```bash
tmux new-session -d -s babyai-disjunction-five-seed0 'uv run python -m minigrid.custom_scripts.run_reward_sweep --reward-mode disjunction-study --scene-setup five-objects --seed 0 --device cuda'
```

Replace both `seed0` and `--seed 0` for seeds 1 and 2. Add `--dry-run` to inspect
commands without training. Rerunning resumes saved checkpoints. Checkpoints and
logs are stored under `runs/disjunction_study_five_objects/` (or the corresponding
`$RL_STORAGE` directory), for example:

```text
runs/disjunction_study_five_objects/
  gru_wrong2_cost0p1_seed0_stop_on_wrong_five_objects_disjunction/
    status.pt
    log.csv
    ...
  frozen-flan_wrong2_cost1_seed0_first_pickup_five_objects_disjunction/
    ...
```

Evaluate all completed runs with:

```bash
uv run python -m minigrid.custom_scripts.evaluate --runs-dir runs/disjunction_study_five_objects --instruction-set seen --device cuda
uv run python -m minigrid.custom_scripts.evaluate --runs-dir runs/disjunction_study_five_objects --instruction-set unseen --device cuda
```

The checkpoint selects the scene setup automatically. Results are stored in
`results/evaluation_disjunction_five_objects_seen/<run>/` and
`results/evaluation_disjunction_five_objects_unseen/<run>/`. With the default
20 scene seeds there are **2,520 seen episodes** (2,160 OR + 360 positive) and
**540 unseen episodes** per model. CSVs also record `object_type` and
`first_picked_type`, and summaries include results grouped by target type.

The optional paired diagnostic is available with:

```bash
uv run python -m minigrid.custom_scripts.evaluate --runs-dir runs/disjunction_study_five_objects --instruction-set unseen --paired-scenes --device cuda
```

This adds 360 episodes per model under
`results/evaluation_disjunction_five_objects_paired/<run>/`. For each target type
and seed, all three held-out pairs and both word orders share a grid and agent
pose. These diagnostic scenes contain **three objects of the requested type**
(one from each held-out color pair) plus one of each other type. This 3/1/1 layout
is intentionally separate from the normal 2/2/1 evaluations; scenes are matched
within a target type, not across different target types. Report it separately.
The original three-ball commands, run names, and seeded scenes remain supported.

## Earlier broader ball-only scene comparison (deferred)

Select `--scene-setup two-balls` or `--scene-setup five-balls` in the trainer or
sweep runner. The default `mixed` retains the original five mixed objects.
Both ball setups have randomly placed balls with distinct colors, include the
instruction's named color, and require every ball to be reachable without moving
other objects. Room size, partial observations, action set, and 500-step limit
remain unchanged.

| Setup | Objects | Valid targets for a positive instruction | Valid targets for a negation |
|---|---:|---:|---:|
| `two-balls` | 2 balls, 2 colors | 1 | 1 |
| `five-balls` | 5 balls, 5 colors | 1 | 4 |

Training samples uniformly from nine ball instructions: six positive colors and
three negated colors (red, green, blue). This preserves the 2:1 positive/negative
episode ratio. Negations of purple, yellow, and grey remain held out. For an
explicit scene seed and named color, positive and negative instructions generate
the same scene and agent pose, with different target sets. Training still samples
new scenes each episode; it does not schedule explicit pairs of episodes.

The five-ball negative task has an 80% valid-target fraction, compared with 50%
for two balls. Those are uniform-object-choice baselines, not random-action policy
success rates. Account for this difference when interpreting first-pickup accuracy.

The comparison matrix uses -1 per action throughout and retains only rewards
with existing mixed-environment evaluations, including single-seed comparisons:

| Behavior | Correct bonus | Wrong penalties |
|---|---:|---|
| Continue after mistakes (`original`) | +10 on any correct pickup | -2 |
| Continue after mistakes (`original`) | +30 on any correct pickup | -2 |
| Continue with a smaller recovery bonus (`original`) | +30 first correct; +10 later | -2, -5 |
| First-pickup bonus only (`first-pickup`) | +10 first correct; 0 later | -2 |
| First-pickup bonus only (`first-pickup`) | +30 first correct; 0 later | -2 |
| End on any actual pickup (`stop-on-wrong`) | +10 correct | -2, -10 |

This gives **32 runs per seed**: eight reward configurations, two scene setups,
and two agents. The commands use seed 2; the existing +10 original-reward mixed
comparison uses seed 0, so that particular comparison is not seed matched.
From the repository root,
start a persistent session with `tmux new -s babyai-balls`, then run:

```bash
for setup in two-balls five-balls; do
  for mode in original first-pickup stop-on-wrong; do
    for bonus in 10 30; do
      if [ "$mode" = stop-on-wrong ] && [ "$bonus" = 30 ]; then
        continue
      fi
      wrong_rewards="-2"
      if [ "$mode" = stop-on-wrong ]; then
        wrong_rewards="-2 -10"
      fi
      uv run python -m minigrid.custom_scripts.run_reward_sweep \
        --scene-setup "$setup" --reward-mode "$mode" \
        --correct-reward "$bonus" --wrong-rewards $wrong_rewards \
        --step-penalties -1 --seed 2 --device cuda \
        --output-dir runs/ball_comparison || exit
    done
  done
  uv run python -m minigrid.custom_scripts.run_reward_sweep \
    --scene-setup "$setup" --reward-mode original \
    --correct-reward 30 --later-correct-reward 10 --wrong-rewards -2 -5 \
    --step-penalties -1 --seed 2 --device cuda \
    --output-dir runs/ball_comparison || exit
done
```

Each run uses three million steps and no memory by default. Detach with Ctrl+B,
then D; reattach with `tmux attach -t babyai-balls`. Add `--dry-run` to the sweep
command to preview. Repeating the loop resumes checkpoints. Run names include
`_two_balls` or `_five_balls`; non-default correct bonuses include `_correct30`.
An explicit later bonus uses `_first30_later10` instead, matching the reward labels
of the existing mixed-environment runs.
The checkpoint records the setup and rejects resuming with a different setup.
Without an explicit `--output-dir`, each sweep directory also gets a scene suffix.

To queue **only the eight new +30 first / +10 later runs**, use:

```bash
tmux new-session -d -s babyai-balls-recovery 'for setup in two-balls five-balls; do uv run python -m minigrid.custom_scripts.run_reward_sweep --scene-setup "$setup" --reward-mode original --correct-reward 30 --later-correct-reward 10 --wrong-rewards -2 -5 --step-penalties -1 --seed 2 --device cuda --output-dir runs/ball_comparison || exit; done'
```

Incorrect pickups continue the episode. The later bonus applies after any prior
incorrect pickup; failed pickup attempts do not reduce the bonus. The net reward
on a first-correct pickup is +29, and on a later-correct pickup is +9, after the
action cost. Both penalties have three-seed mixed-environment comparisons.

Evaluate both setups from their saved checkpoints:

```bash
uv run python -m minigrid.custom_scripts.evaluate \
  --runs-dir runs/ball_comparison --output-dir results/evaluation_ball_comparison \
  --device cuda
```

Evaluation automatically restores the scene setup and selects only ball
instructions. Unseen evaluation has 3 instructions × 20 seeds = 60 episodes per
agent. `--instruction-set seen` has 9 × 20 = 180 episodes (use a separate output
directory). CSV metadata includes `scene_setup`; old checkpoints default to `mixed`.

## Evaluate trained agents

Evaluate every `*/status.pt` under the reward-sweep directory:

```bash
uv run --extra llm python -m minigrid.custom_scripts.evaluate
```

The default input directory matches the sweep: `runs/reward_sweep/`,
or `$RL_STORAGE/reward_sweep/` if set. Use `--runs-dir` for another sweep directory.
The evaluator reads model type, original rewards, and FLAN model/revision from each
checkpoint. It loads GRU vocabularies rather than building new ones. Model weights
stay fixed, dropout is disabled, and actions are sampled from the policy.

Defaults are CUDA, four CPU threads, all nine unseen negations, and scene seeds
0–19 for each instruction: **180 episodes per checkpoint**, or **2,880 for 16 runs**.
The existing 500-action limit, five-action set, partial view, and recovery after
wrong pickups are retained. Final checkpoints currently contain 3,000,320 steps.

Scene generation is identical across agents for the same instruction/scene seed.
For unseen instructions, action-sampling seeds are `20 × instruction_index + scene_seed`, giving 0–179.
Instruction order is purple, yellow, grey, with ball, key, box within each color.
Subset checks keep the same mapping. Different policies can still choose different
actions; repeatability assumes the same software and device. Different scene seeds
do not guarantee distinct layouts.

### Seen versus unseen instructions

Select evaluation instructions with `--instruction-set`:

| Value | Instructions | Episodes with seeds 0–19 | Default output |
|---|---|---:|---|
| `unseen` (default) | Nine held-out negations: purple/yellow/grey | 180 | `results/evaluation/` |
| `seen-negative` | Nine training negations: red/green/blue | 180 | `results/evaluation_seen_negative/` |
| `seen-positive` | All 18 positive training instructions | 360 | `results/evaluation_seen_positive/` |
| `seen` | All 27 training instructions | 540 | `results/evaluation_seen/` |

Use `seen-negative` for the closest comparison to unseen negation performance.
Seen instructions are evaluated on seeded generated scenes, not replayed training
trajectories. Scene identity across training and evaluation is not excluded by
these seeds. `seen` averages positives and negations in a 2:1 ratio, so its overall
score is not a direct negation-only comparison. Per-instruction summaries remain
available. No policy weights are updated during evaluation.

The action-seed order is fixed: existing unseen tasks first (0–179), then seen
negations (180–359), then positives (360–719). Subsetting does not change a task's
seed. CSVs include instruction categories to distinguish evaluation groups.
As before, an explicit `--output-dir` overrides the default; keep seen and unseen
outputs separate to avoid overwriting results for the same checkpoint.

For the four no-memory runs with wrong reward −2 and step cost 1, run from the
repository root on the machine holding the checkpoints. Set these paths to their
actual locations (older original runs may be under `src/minigrid/custom_scripts/runs/reward_sweep`):

```bash
original_runs=runs/reward_sweep
first_pickup_runs=runs/first_pickup_reward_sweep
for agent in gru frozen-flan; do
  uv run python -m minigrid.custom_scripts.evaluate \
    --checkpoint "$original_runs/${agent}_wrong2_cost1_seed0/status.pt" \
    --instruction-set seen-negative \
    --output-dir results/evaluation_seen_negative --device cuda || break
  uv run python -m minigrid.custom_scripts.evaluate \
    --checkpoint "$first_pickup_runs/${agent}_wrong2_cost1_seed2_first_pickup/status.pt" \
    --instruction-set seen-negative \
    --output-dir results/evaluation_seen_negative --device cuda || break
done
```

This is 720 episodes total. To evaluate the same four agents on **all seen
instructions** (18 positives and nine familiar negations), use:

```bash
original_runs=runs/reward_sweep
first_pickup_runs=runs/first_pickup_reward_sweep

for agent in gru frozen-flan; do
  uv run python -m minigrid.custom_scripts.evaluate \
    --checkpoint "$original_runs/${agent}_wrong2_cost1_seed0/status.pt" \
    --instruction-set seen \
    --output-dir results/evaluation_seen \
    --device cuda || break

  uv run python -m minigrid.custom_scripts.evaluate \
    --checkpoint "$first_pickup_runs/${agent}_wrong2_cost1_seed2_first_pickup/status.pt" \
    --instruction-set seen \
    --output-dir results/evaluation_seen \
    --device cuda || break
done
```

This evaluates 27 instructions × 20 scene seeds = **540 episodes per agent**, or
**2,160 total**. Adjust `original_runs` to the older path above if needed.
Outputs go into `results/evaluation_seen/<run-name>/episodes.csv` and `summary.csv`.
Rerunning replaces those files; existing `evaluation_seen_negative` and unseen
evaluation results remain separate.

Compare each checkpoint's seen versus unseen returns, wrong pickups, lengths, and
first-pickup correctness (`success == 1 and wrong_pickups == 0`). The original and
first-pickup experiments used different training seeds, so their differences do
not isolate the reward rule alone.

To evaluate one checkpoint, or perform a small execution check:

```bash
uv run --extra llm python -m minigrid.custom_scripts.evaluate \
  --checkpoint runs/reward_sweep/gru_wrong2_cost1_seed0/status.pt \
  --tasks negative:purple:ball --scene-seeds 0 1 \
  --output-dir misc/evaluation_smoke --device cpu
```

Each episode produces both scores from the **same trajectory**:

- **Original return:** sum of environment rewards, using the checkpoint's training
  reward settings, including its per-action cost.
- **Common return:** `10 × completion − 2 × wrong_pickups`, with no action cost.

Outputs default to `<project-root>/results/evaluation/`; override
with `--output-dir`. There is one subdirectory per training run:

```text
results/evaluation/
├── gru_wrong2_cost0_seed0/
│   ├── episodes.csv
│   └── summary.csv
└── frozen-flan_wrong2_cost0_seed0/
    ├── episodes.csv
    └── summary.csv
```

`episodes.csv` records the checkpoint path, training step count, agent, device,
original reward settings, instruction, both seeds, both returns, episode length,
wrong pickups, success, and timeout. A correct pickup on the last allowed step
counts as success rather than a timeout. Rows are saved after every episode.

`summary.csv` contains one row per instruction plus an overall row: episode count,
mean and population standard deviation of both returns, mean length and wrong
pickups, and diagnostic success/timeout rates. Summary values use individual
episodes, not training-log windows. No plots are generated automatically.

Rerunning evaluation replaces that run's CSVs; it does not resume partial episode
lists. Use separate output directories for earlier checkpoints or different test
settings. The training checkpoints are read only. Summary files appear only after
that checkpoint's evaluation finishes successfully.

### Evaluate checkpoints across current and legacy training folders

For runs spread across multiple folders, use:

```bash
uv run python -m minigrid.custom_scripts.evaluate_available_runs --dry-run
uv run python -m minigrid.custom_scripts.evaluate_available_runs --device cuda
```

The default is **seen** instructions, including positive instructions. The script
recursively finds `status.pt` under root `runs/`, all of `src/`, and `RL_STORAGE`
when configured. It uses each checkpoint's saved agent, environment, projection,
and reward settings. Checkpoints below 3 million steps and memory-enabled agents
are skipped; add `--include-memory` to include the latter. No training is launched.

Existing evaluations are checked in root `results/`, throughout `src/` (including
`src/minigrid/results/` and `src/minigrid/custom_scripts/results/`), and the output
directory. A result is skipped only when it has a completed summary, the full
expected instruction/scene coverage, and the same recorded checkpoint path and
training-step count. Moved checkpoints whose recorded paths differ are evaluated
again. Interrupted or outdated evaluations restart that evaluation from the first
episode. A failed model is reported and the queue continues with the next model.

New results preserve the checkpoint's source directory to avoid overwriting runs
that share names. For example:

```text
results/evaluation_collected/seen/runs/reward_sweep/<run>/episodes.csv
results/evaluation_collected/seen/runs/reward_sweep/<run>/summary.csv
results/evaluation_collected/seen/src/minigrid/custom_scripts/runs/<sweep>/<run>/...
```

Run from the repository root in a persistent SSH session:

```bash
tmux new-session -d -s evaluate-seen 'uv run python -m minigrid.custom_scripts.evaluate_available_runs --device cuda'
```

Use `--roots runs/my_sweep src/minigrid/custom_scripts/runs/another_sweep` to
restrict the queue or include a folder outside the default locations. Do not run
overlapping queues on computers sharing storage. Use disjoint `--roots` when
splitting work between computers. `--instruction-set unseen` or
`--instruction-set both` selects other evaluation sets; the output separates seen
and unseen folders. Evaluations use scene seeds 0–19 and sampled policy actions,
as in the existing evaluator; paired-scene diagnostics are not included.

#### Split 32 selected runs between two computers

The two launch scripts run **seen** evaluations. Each selects 16 models (eight
GRU and eight frozen FLAN) by the settings saved in `status.pt`. Both search
root `runs/` and all of `src/`; their configuration groups do not overlap.

| Computer / script | Selected configurations | `mixed-seeds` profile | `seed-1` profile |
|---|---|---|---|
| 1: `evaluate_original_half.sh` | +10 correct, −2/−10 wrong, costs 0/0.01/0.1/1; continue | Seed 2 for GRU −2/cost 0, GRU −2/cost 1, FLAN −2/cost 1; seed 0 for the other 13 | Seed 1 for all 16 |
| 2: `evaluate_first_pickup_half.sh` | +10 first-correct only, −2/−6/−10/−14 wrong, costs 0.1/1; continue | Seed 0 for all 16 | Seed 1 for all 16 |

These profiles select one training run per configuration, not every seed present
in the training folders. The zero-cost first-pickup
experiments, memory experiments, and no-projection experiments are excluded.

For the `mixed-seeds` profile, run on computer 1 and computer 2 respectively
(from the repository root):

```bash
tmux new-session -d -s mixed-seen-original 'bash src/minigrid/custom_scripts/evaluate_original_half.sh --profile mixed-seeds'
tmux new-session -d -s mixed-seen-first 'bash src/minigrid/custom_scripts/evaluate_first_pickup_half.sh --profile mixed-seeds'
```

For the uniform `seed-1` profile, run on computer 1 and computer 2 respectively:

```bash
tmux new-session -d -s seed1-seen-original 'bash src/minigrid/custom_scripts/evaluate_original_half.sh --profile seed-1'
tmux new-session -d -s seed1-seen-first 'bash src/minigrid/custom_scripts/evaluate_first_pickup_half.sh --profile seed-1'
```

To preview either queue, run its `bash ... --profile ...` command directly with
`--dry-run` appended. Each should report `Selected 16/16`. Missing or unfinished
checkpoints are listed; other available seeds are not silently substituted.
If more than one checkpoint matches a selected configuration and seed, narrow
`--roots` to the intended training folder(s). Use `--seed N` instead of `--profile`
only when deliberately selecting a uniform seed for all 16 configurations.

Outputs use the same `results/evaluation_collected/seen/` layout described above.
Rerunning either half skips matching completed results. When computers share a
filesystem, give them disjoint `--roots` if their saved checkpoints overlap.

#### Remaining five-object negation seen evaluations

The `remaining-mixed-negation` plan covers the 106 remaining seen evaluations
in the primary run collection. It excludes memory and no-projection experiments,
the simple environments, disjunction, and the four models already confirmed to
have complete seen evaluations in the coverage audit.

| Group | Run selection | Models |
|---|---|---:|
| Original rewards | Seed 0; omit both −2/cost 1 models already evaluated | 14 |
| First-pickup rewards | Main sweep seed 2, omitting both −2/cost 1 models already evaluated; plus zero-cost −2 runs at seeds 0/1/2 | 20 |
| Large correct rewards | All configurations, seeds 0/1/2 | 36 |
| Stop on wrong | All configurations, seeds 0/1/2 | 36 |

This plan complements the two delegated 32-run selections above. Checkpoints
must come from the intended primary run collection; if copies or other sources
have matching configurations and seeds, restrict `--roots` to that collection.

First check checkpoint availability without launching evaluations:

```bash
uv run python -m minigrid.custom_scripts.evaluate_available_runs --plan remaining-mixed-negation --dry-run
```

Then divide the plan across eight computers sharing the same run folders. On
each computer, set `queue` to a **different number from 1 through 8**:

```bash
queue=1
tmux new-session -d -s "mixed-seen-$queue" "uv run python -m minigrid.custom_scripts.evaluate_available_runs --plan remaining-mixed-negation --shards 8 --shard $queue --device cuda"
```

Queues 1–5 contain 14 models each (seven per agent); queues 6–8 contain 12 each
(six per agent). Their assignments are fixed, independent of which checkpoints
or evaluations currently exist, so restarting a queue cannot move work between
computers. Keep the same `--shards 8` setting when resuming. Each model has 540
seen episodes. Outputs use `results/evaluation_collected/seen/` with the source
directory layout preserved. Already-complete matching evaluations are skipped;
missing or unfinished checkpoints are reported while available models proceed.

Combine the overall summaries into one CSV (one row per run, with all metrics
and a `run` column identifying the source directory):

```bash
uv run python -m minigrid.custom_scripts.collect_evaluation
```

This reads `results/evaluation/*/summary.csv` and writes
`results/evaluation/combined_summary.csv`. It collects every available run
(16 for a complete sweep) and prints the run count. Use `--results-dir PATH`
for results elsewhere, `--output PATH` to choose the destination, or
`--include-instructions` to retain per-instruction rows alongside overall rows.
The script uses only the Python standard library.

Focused offline checks:

```bash
uv run --extra llm --extra testing pytest tests/test_evaluate.py tests/test_frozen_llm.py -q
```

`or`, counting tasks, and the full-LLM policy remain later project work.
