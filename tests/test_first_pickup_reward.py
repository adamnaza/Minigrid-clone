import os
import subprocess
import sys

import pytest
import torch

from minigrid.custom_scripts.pickup_negation import PickupNegation
from minigrid.custom_scripts.evaluate import load_agent, run_episode, TEST_TASKS


def face_object(env, obj):
    # Arrange the agent beside an existing object; retain the real pickup/verifier logic.
    for x in range(env.width):
        for y in range(env.height):
            if env.grid.get(x, y) is obj:
                for direction, (dx, dy) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
                    if env.grid.get(x - dx, y - dy) is None:
                        env.agent_pos = (x - dx, y - dy)
                        env.agent_dir = direction
                        return
    raise AssertionError("No reachable adjacent position")


@pytest.mark.parametrize("cost", [0, 0.1, 1])
@pytest.mark.parametrize("correct_pickup", [False, True])
@pytest.mark.parametrize("wrong_reward", [-10, -2])
def test_stop_on_wrong_pickup(cost, correct_pickup, wrong_reward):
    env = PickupNegation(correct_reward=10, wrong_reward=wrong_reward, step_cost=cost,
                         terminate_on_wrong_pickup=True)
    try:
        env.reset(seed=0)
        # A failed pickup attempt incurs only the action cost and does not end the episode.
        empty = next((x, y) for x in range(1, env.width - 2)
                     for y in range(1, env.height - 1)
                     if env.grid.get(x, y) is None and env.grid.get(x + 1, y) is None)
        env.agent_pos, env.agent_dir = empty, 0
        _, reward, terminated, truncated, info = env.step(env.actions.pickup)
        assert reward == -cost and not terminated and not truncated
        assert not info["wrong_pickup"] and not info["success"]
        obj = next(o for o in env.grid.grid if o and o.can_pickup()
                   and bool(env.task.matches(o)) == correct_pickup)
        face_object(env, obj)
        _, reward, terminated, truncated, info = env.step(env.actions.pickup)
        assert reward == pytest.approx((10 if correct_pickup else wrong_reward) - cost)
        assert terminated and not truncated
        assert info["success"] == correct_pickup
        assert info["wrong_pickup"] != correct_pickup
        env.reset(seed=0)
        assert not env.had_wrong_pickup
    finally:
        env.close()


def test_stop_on_wrong_checkpoint_and_evaluation(tmp_path):
    env_vars = dict(os.environ, RL_STORAGE=str(tmp_path))
    command = [sys.executable, "-m", "minigrid.custom_scripts.train", "--model", "stop",
               "--frames", "32", "--procs", "1", "--frames-per-proc", "16",
               "--batch-size", "16", "--epochs", "1", "--device", "cpu", "--threads", "1",
               "--correct-reward", "10", "--wrong-reward", "-10", "--step-cost", "0.1",
               "--terminate-on-wrong-pickup"]
    subprocess.run(command, env=env_vars, check=True, capture_output=True, text=True)
    checkpoint = tmp_path / "stop/status.pt"
    env, model, preprocess, metadata = load_agent(checkpoint, torch.device("cpu"))
    try:
        assert env.terminate_on_wrong_pickup and metadata["terminate_on_wrong_pickup"]
        row = run_episode(env, model, preprocess, TEST_TASKS[0], 0, torch.device("cpu"))
        assert row["wrong_pickups"] <= 1
        assert row["success"] + row["wrong_pickups"] + row["timeout"] == 1
        assert row["original_return"] == pytest.approx(
            10 * row["success"] - 10 * row["wrong_pickups"] - 0.1 * row["episode_length"])
        assert row["common_return"] == 10 * row["success"] - 2 * row["wrong_pickups"]
    finally:
        env.close()
    subprocess.run(command, env=env_vars, check=True, capture_output=True, text=True)
    before = checkpoint.read_bytes()
    failed = subprocess.run(command[:-1], env=env_vars, capture_output=True, text=True)
    assert failed.returncode != 0 and "Checkpoint terminate_on_wrong_pickup differs" in failed.stderr
    assert checkpoint.read_bytes() == before


@pytest.mark.parametrize("mode", [False, True])
@pytest.mark.parametrize("wrong_reward", [-2, -6, -10, -14])
@pytest.mark.parametrize("cost", [1, 0.1])
def test_pickup_sequence_and_reset(mode, wrong_reward, cost):
    env = PickupNegation(first_pickup_reward_only=mode, wrong_reward=wrong_reward, step_cost=cost)
    try:
        env.reset(seed=0)
        objects = [o for o in env.grid.grid if o and o.can_pickup()]
        correct = next(o for o in objects if env.task.matches(o))
        wrong = next(o for o in objects if not env.task.matches(o))
        face_object(env, wrong)
        _, reward, ended, _, _ = env.step(env.actions.pickup)
        assert reward == pytest.approx(wrong_reward - cost) and not ended
        # Attempting another pickup while carrying is not another wrong pickup.
        _, reward, ended, _, info = env.step(env.actions.pickup)
        assert reward == -cost and not ended and not info["wrong_pickup"]
        env.step(env.actions.drop)
        # Reacquiring the same wrong object is penalized again.
        _, reward, ended, _, _ = env.step(env.actions.pickup)
        assert reward == pytest.approx(wrong_reward - cost) and not ended
        env.step(env.actions.drop)
        face_object(env, correct)
        _, reward, ended, _, info = env.step(env.actions.pickup)
        assert reward == pytest.approx((0 if mode else 10) - cost)
        assert ended and info["success"]

        env.reset(seed=0)
        correct = next(o for o in env.grid.grid if o and env.task.matches(o))
        # Face a known empty cell: failed pickup must not consume bonus eligibility.
        empty_pair = next((x, y) for x in range(1, env.width - 2)
                          for y in range(1, env.height - 1)
                          if env.grid.get(x, y) is None and env.grid.get(x + 1, y) is None)
        env.agent_pos, env.agent_dir = empty_pair, 0
        _, reward, ended, _, info = env.step(env.actions.pickup)
        assert reward == -cost and not ended and not info["wrong_pickup"]
        face_object(env, correct)
        _, reward, ended, _, _ = env.step(env.actions.pickup)
        assert reward == pytest.approx(10 - cost) and ended
    finally:
        env.close()


def test_training_resume_and_evaluation(tmp_path):
    env = dict(os.environ, RL_STORAGE=str(tmp_path))
    command = [sys.executable, "-m", "minigrid.custom_scripts.train", "--model", "first",
               "--frames", "32", "--procs", "1", "--frames-per-proc", "16",
               "--batch-size", "16", "--epochs", "1", "--device", "cpu", "--threads", "1",
               "--wrong-reward", "-6", "--step-cost", "0.1", "--first-pickup-reward-only"]
    subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    checkpoint = tmp_path / "first" / "status.pt"
    test_env, model, preprocess, metadata = load_agent(checkpoint, torch.device("cpu"))
    assert test_env.first_pickup_reward_only and metadata["first_pickup_reward_only"]
    torch.set_num_threads(1)
    row = run_episode(test_env, model, preprocess, TEST_TASKS[0], 0, torch.device("cpu"))
    assert row["original_return"] == pytest.approx(
        10 * (row["success"] and row["wrong_pickups"] == 0)
        - 6 * row["wrong_pickups"] - 0.1 * row["episode_length"])
    assert row["common_return"] == 10 * row["success"] - 2 * row["wrong_pickups"]
    test_env.close()
    subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    before = checkpoint.read_bytes()
    config = (checkpoint.parent / "config.json").read_bytes()
    failed = subprocess.run(command[:-1], env=env, capture_output=True, text=True)
    assert failed.returncode != 0 and "Checkpoint reward mode differs" in failed.stderr
    assert checkpoint.read_bytes() == before
    assert (checkpoint.parent / "config.json").read_bytes() == config


@pytest.mark.parametrize("later", [0, 10, 30])
@pytest.mark.parametrize("wrong_reward", [-2, -5])
def test_large_correct_sequence(later, wrong_reward):
    env = PickupNegation(correct_reward=30, later_correct_reward=later,
                         first_pickup_reward_only=later == 0, wrong_reward=wrong_reward, step_cost=1)
    try:
        env.reset(seed=0)
        objects = [o for o in env.grid.grid if o and o.can_pickup()]
        wrong = next(o for o in objects if not env.task.matches(o))
        correct = next(o for o in objects if env.task.matches(o))
        face_object(env, wrong)
        _, reward, ended, _, info = env.step(env.actions.pickup)
        assert reward == wrong_reward - 1 and not ended and info["wrong_pickup"]
        env.step(env.actions.drop)
        face_object(env, correct)
        _, reward, ended, _, info = env.step(env.actions.pickup)
        assert reward == later - 1 and ended and info["success"]
        env.reset(seed=0)
        correct = next(o for o in env.grid.grid if o and env.task.matches(o))
        face_object(env, correct)
        _, reward, ended, _, _ = env.step(env.actions.pickup)
        assert reward == 29 and ended
    finally:
        env.close()


def test_later_bonus_training_and_checkpoint(tmp_path):
    env_vars = dict(os.environ, RL_STORAGE=str(tmp_path))
    command = [sys.executable, "-m", "minigrid.custom_scripts.train", "--model", "later",
               "--frames", "32", "--procs", "1", "--frames-per-proc", "16",
               "--batch-size", "16", "--epochs", "1", "--device", "cpu", "--threads", "1",
               "--correct-reward", "30", "--wrong-reward", "-2", "--step-cost", "1",
               "--later-correct-reward", "10"]
    subprocess.run(command, env=env_vars, check=True, capture_output=True, text=True)
    checkpoint = tmp_path / "later/status.pt"
    env, model, preprocess, metadata = load_agent(checkpoint, torch.device("cpu"))
    try:
        assert env.later_correct_reward == metadata["later_correct_reward"] == 10
        row = run_episode(env, model, preprocess, TEST_TASKS[0], 0, torch.device("cpu"))
        bonus = 30 if row["wrong_pickups"] == 0 else 10
        assert row["original_return"] == bonus * row["success"] - 2 * row["wrong_pickups"] - row["episode_length"]
        assert row["common_return"] == 10 * row["success"] - 2 * row["wrong_pickups"]
    finally:
        env.close()
    subprocess.run(command, env=env_vars, check=True, capture_output=True, text=True)
    before = checkpoint.read_bytes()
    failed = subprocess.run(command[:-1] + ["0"], env=env_vars, capture_output=True, text=True)
    assert failed.returncode != 0 and "Checkpoint later_correct_reward differs" in failed.stderr
    assert checkpoint.read_bytes() == before
