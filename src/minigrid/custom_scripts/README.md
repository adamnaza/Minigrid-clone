# Training and evaluation code

See the [repository README](../../../README.md) for installation, commands for all
four environments, reward configuration, and seen/unseen evaluation.

| Module | Responsibility |
| --- | --- |
| `train.py` | Train or resume GRU/CNN and frozen FLAN-T5/CNN agents; save configuration, logs, and checkpoints. |
| `evaluate.py` | Load one checkpoint and report episode and aggregate metrics on seen or unseen instructions. |
| `pickup_negation.py` | Two-ball and five-object negation scenes; shared pickup rewards and termination. |
| `pickup_disjunction.py` | Three-ball and five-object disjunction scenes. |
| `pickup_tasks.py`, `disjunction_tasks.py` | Instruction templates, training/held-out splits, and scene settings. |
| `frozen_llm_model.py`, `frozen_llm_preprocessor.py` | Frozen text encoder, optional projection, and tokenization. |
| `storage.py`, `__init__.py` | Output locations and Gymnasium environment registration. |

The shared actor-critic and preprocessing/logging utilities live in
`src/rl_starter_files/`. The MiniGrid core and BabyAI room/verifier code provide
grid generation, observations, actions, and instruction verification.
