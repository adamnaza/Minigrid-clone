"""Train the 48 missing GRU/projected-FLAN controls for the eight-setting comparison."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

import torch

from minigrid.custom_scripts import PROJECT_ROOT, get_storage_dir


# family, scene, correct bonus, later bonus, first-only, action cost
SETTINGS = (
    ("negation", "two-balls", 10.0, None, False, 0.1),
    ("negation", "two-balls", 10.0, None, True, 0.1),
    ("negation", "two-balls", 30.0, 10.0, False, 0.1),
    ("negation", "mixed", 30.0, 10.0, False, 0.1),
    ("disjunction", "three-balls", 30.0, 10.0, False, 0.1),
    ("disjunction", "three-balls", 30.0, 10.0, False, 1.0),
    ("disjunction", "five-objects", 30.0, 10.0, False, 0.1),
    ("disjunction", "five-objects", 30.0, 10.0, False, 1.0),
)


def training_jobs(queue=1):
    jobs = []
    for index, (family, scene, correct, later, first, cost) in enumerate(SETTINGS):
        for seed in (0, 1, 2):
            if (seed * len(SETTINGS) + index) % 12 != queue - 1:
                continue
            for agent in ("gru", "frozen-flan"):
                jobs.append(dict(task_family=family, scene_setup=scene, correct_reward=correct,
                                 later_correct_reward=later, first_pickup_reward_only=first,
                                 step_cost=cost, wrong_reward=-2.0, seed=seed, agent=agent,
                                 recurrence=1, no_text_projection=False, terminate_on_wrong_pickup=False))
    return jobs


def model_name(job):
    cost = f"{job['step_cost']:g}".replace(".", "p")
    name = f"{job['agent']}_wrong2_cost{cost}_seed{job['seed']}"
    if job["later_correct_reward"] is not None:
        name += f"_first{job['correct_reward']:g}_later{job['later_correct_reward']:g}"
    elif job["first_pickup_reward_only"]:
        name += "_first_pickup"
    if job["scene_setup"] != "mixed":
        name += "_" + job["scene_setup"].replace("-", "_")
    if job["task_family"] == "disjunction":
        name += "_disjunction"
    return name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=int, choices=range(1, 13), required=True,
                        help="Computer queue number, 1 through 12 (four runs per queue)")
    parser.add_argument("--frames", type=int, default=3_000_000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--procs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=get_storage_dir() / "matched_comparison")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    jobs = training_jobs(args.queue)
    output = args.output_dir.resolve()
    environment = dict(os.environ, RL_STORAGE=str(output), PYTHONUNBUFFERED="1")
    print(f"Queue {args.queue}/12: {len(jobs)} runs, "
          f"{args.frames:,} total steps each; output: {output}", flush=True)
    completed = 0
    for index, job in enumerate(jobs, 1):
        name = model_name(job)
        checkpoint = output / name / "status.pt"
        steps = 0
        if checkpoint.exists():
            status = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            saved = status["training_config"]
            defaults = {"no_text_projection": False, "terminate_on_wrong_pickup": False,
                        "later_correct_reward": None, "first_pickup_reward_only": False}
            differences = [key for key, value in job.items() if saved.get(key, defaults.get(key)) != value]
            if differences:
                parser.error(f"Checkpoint configuration mismatch for {name}: {', '.join(differences)}")
            steps = int(status["num_frames"])
            del status
        if steps >= args.frames:
            print(f"[{index}/{len(jobs)}] COMPLETE {steps:,} steps: {name}", flush=True)
            completed += 1
            continue
        command = [sys.executable, "-m", "minigrid.custom_scripts.train", "--model", name]
        for key in ("agent", "seed", "task_family", "scene_setup", "correct_reward",
                    "wrong_reward", "step_cost", "recurrence"):
            command.extend(["--" + key.replace("_", "-"), str(job[key])])
        if job["first_pickup_reward_only"]:
            command.append("--first-pickup-reward-only")
        if job["later_correct_reward"] is not None:
            command.extend(["--later-correct-reward", str(job["later_correct_reward"])])
        command.extend(["--frames", str(args.frames), "--device", args.device,
                        "--procs", str(args.procs), "--threads", str(args.threads),
                        "--algo", "ppo", "--epochs", "4", "--batch-size", "256",
                        "--frames-per-proc", "128"])
        state = "RESUME" if steps else "NEW"
        print(f"\n[{index}/{len(jobs)}] {state} from {steps:,} steps: {name}\n"
              f"{shlex.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, env=environment, cwd=PROJECT_ROOT, check=True)
    print(f"\nQueue {'preview' if args.dry_run else 'finished'}: {completed} already complete; "
          f"{len(jobs) - completed} {'planned' if args.dry_run else 'trained/resumed'}.", flush=True)


if __name__ == "__main__":
    main()
