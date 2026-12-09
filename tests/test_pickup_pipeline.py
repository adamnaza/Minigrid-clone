"""End-to-end checks for the paper's four environments, without model downloads."""

import csv
import os
import subprocess
import sys

import gymnasium as gym
import pytest
import torch

from minigrid.custom_scripts import DISJUNCTION_ENV, TRAIN_ENV, evaluate
from minigrid.custom_scripts import disjunction_tasks
from minigrid.custom_scripts.pickup_tasks import TASKS, get_training_tasks


SETUPS = [
    ("negation", "two-balls", 2),
    ("negation", "mixed", 5),
    ("disjunction", "three-balls", 3),
    ("disjunction", "five-objects", 5),
]


@pytest.mark.parametrize("family,scene,count", SETUPS)
def test_registered_scenes_and_instruction_split(family, scene, count):
    env = gym.make(DISJUNCTION_ENV if family == "disjunction" else TRAIN_ENV,
                   scene_setup=scene)
    try:
        tasks = (disjunction_tasks.get_training_tasks(scene) if family == "disjunction"
                 else get_training_tasks(scene))
        for seed in range(30):
            obs, _ = env.reset(seed=seed)
            base = env.unwrapped
            objects = [o for o in base.grid.grid if o and o.can_pickup()]
            assert len(objects) == count
            assert base.task in tasks
            assert not base.task.category.startswith("held_out")
            assert any(base.task.matches(o) for o in objects)
            assert obs["mission"] == base.task.mission
            assert env.observation_space.contains(obs)
        if family == "negation" and scene == "mixed":
            for task in TASKS:
                env.reset(seed=0, options={"task": task.id})
                assert base.task == task
                assert any(task.matches(o) for o in base.grid.grid if o)
    finally:
        env.close()


@pytest.mark.parametrize("family,scene,count", SETUPS)
def test_train_resume_and_evaluate_cli(tmp_path, family, scene, count):
    command = [sys.executable, "-m", "minigrid.custom_scripts.train",
               "--task-family", family, "--scene-setup", scene, "--model", "smoke",
               "--frames", "32", "--procs", "1", "--frames-per-proc", "16",
               "--batch-size", "16", "--epochs", "1", "--threads", "1",
               "--correct-reward", "30", "--later-correct-reward", "10",
               "--wrong-reward", "-5", "--step-cost", "0.1"]
    env_vars = dict(os.environ, RL_STORAGE=str(tmp_path / "runs"))

    def run(args):
        result = subprocess.run(args, env=env_vars, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr

    run(command)
    checkpoint = tmp_path / "runs/smoke/status.pt"
    before = torch.load(checkpoint, weights_only=True)
    assert before["num_frames"] == 32
    assert before["environment_config"]["objects"] == count
    command[command.index("--frames") + 1] = "64"
    run(command)
    after = torch.load(checkpoint, weights_only=True)
    assert after["num_frames"] == 64 and after["update"] > before["update"]
    assert any(not torch.equal(value, after["model_state"][key])
               for key, value in before["model_state"].items())

    sets = (disjunction_tasks.get_instruction_sets(scene) if family == "disjunction"
            else evaluate.INSTRUCTION_SETS)
    for subset in ("seen", "unseen"):
        output = tmp_path / subset
        run([sys.executable, "-m", "minigrid.custom_scripts.evaluate",
             "--checkpoint", str(checkpoint), "--output-dir", str(output),
             "--instruction-set", subset, "--tasks", sets[subset][0].id,
             "--scene-seeds", "0", "--threads", "1"])
        with (output / "episodes.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == (3 if family == "disjunction" else 1)
        assert {row["scene_setup"] for row in rows} == {scene}
        assert all(row["instruction_category"].startswith("held_out") == (subset == "unseen")
                   for row in rows)
        assert (output / "summary.csv").is_file()

    # Reject incompatible resumes before overwriting configuration or checkpoints.
    originals = {name: (checkpoint.parent / name).read_bytes()
                 for name in ("status.pt", "config.json")}
    for flag, value in [("--agent", "frozen-flan"), ("--recurrence", "2"), ("--algo", "a2c")]:
        failed = subprocess.run(command + [flag, value], env=env_vars, capture_output=True, text=True)
        assert failed.returncode != 0 and "Checkpoint" in failed.stderr
        for name, contents in originals.items():
            assert (checkpoint.parent / name).read_bytes() == contents


def test_evaluate_requires_explicit_checkpoint():
    with pytest.raises(SystemExit):
        evaluate.main([])
