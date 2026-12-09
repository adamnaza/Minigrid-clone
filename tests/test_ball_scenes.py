import csv
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from minigrid.custom_scripts.evaluate import INSTRUCTION_SETS, evaluate, load_agent
from minigrid.custom_scripts.pickup_negation import PickupNegation
from minigrid.custom_scripts.pickup_tasks import COLORS, Task, get_training_tasks


@pytest.mark.parametrize("setup,count", [("two-balls", 2)])
def test_ball_scenes_and_paired_instructions(setup, count):
    env = PickupNegation(scene_setup=setup)
    try:
        for color in COLORS:
            for seed in range(10):
                grids = []
                for kind in ("positive", "negative"):
                    task = Task(kind, color, "ball")
                    obs, _ = env.reset(seed=seed, options={"task": task.id})
                    objects = [o for o in env.grid.grid if o and o.can_pickup()]
                    assert len(objects) == count
                    assert {o.type for o in objects} == {"ball"}
                    assert len({o.color for o in objects}) == count
                    assert color in {o.color for o in objects}
                    matches = {o for o in objects if task.matches(o)}
                    assert len(matches) == (1 if kind == "positive" else count - 1)
                    assert set(env.instrs.desc.obj_set) == matches
                    assert obs["mission"] == task.mission
                    env.check_objs_reachable()
                    grids.append((env.grid.encode().copy(), tuple(env.agent_pos), env.agent_dir))
                np.testing.assert_array_equal(grids[0][0], grids[1][0])
                assert grids[0][1:] == grids[1][1:]
        tasks = get_training_tasks(setup)
        assert len(tasks) == 9
        assert sum(t.kind == "positive" for t in tasks) == 6
        assert all(t.object_type == "ball" and t.category != "held_out_negative" for t in tasks)
        for seed in range(30):
            env.reset(seed=seed)
            assert env.task in tasks
        with pytest.raises(ValueError, match="ball instruction"):
            env.reset(options={"task": "positive:red:key"})
    finally:
        env.close()


@pytest.mark.parametrize("setup", ["two-balls"])
def test_ball_training_evaluation_and_resume(tmp_path, setup):
    env_vars = dict(os.environ, RL_STORAGE=str(tmp_path))
    command = [sys.executable, "-m", "minigrid.custom_scripts.train", "--model", setup,
               "--frames", "32", "--procs", "1", "--frames-per-proc", "16",
               "--batch-size", "16", "--epochs", "1", "--device", "cpu", "--threads", "1",
               "--correct-reward", "30", "--wrong-reward", "-2", "--step-cost", "1",
               "--terminate-on-wrong-pickup", "--scene-setup", setup]
    subprocess.run(command, env=env_vars, check=True, capture_output=True, text=True)
    checkpoint = tmp_path / setup / "status.pt"
    status = torch.load(checkpoint, weights_only=True)
    assert status["environment_config"]["objects"] == (2 if setup == "two-balls" else 5)
    assert "key" not in status["vocab"] and "box" not in status["vocab"]
    env, model, preprocess, metadata = load_agent(checkpoint, torch.device("cpu"))
    assert env.scene_setup == metadata["scene_setup"] == setup
    env.close()
    torch.set_num_threads(1)
    for group, expected in [("unseen", 3), ("seen", 9)]:
        out = tmp_path / setup / group
        evaluate(checkpoint, out, INSTRUCTION_SETS[group], [0], torch.device("cpu"))
        rows = list(csv.DictReader((out / "episodes.csv").open()))
        assert len(rows) == expected
        assert all(r["instruction_id"].endswith(":ball") and r["scene_setup"] == setup for r in rows)
    before = checkpoint.read_bytes()
    failed = subprocess.run(command[:-1] + ["mixed"], env=env_vars, capture_output=True, text=True)
    assert failed.returncode != 0 and "Checkpoint scene_setup differs" in failed.stderr
    assert checkpoint.read_bytes() == before
