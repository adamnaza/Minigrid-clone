"""Evaluate completed custom-agent checkpoints across root and legacy run folders."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import torch

from minigrid.custom_scripts import PROJECT_ROOT, get_storage_dir
from minigrid.custom_scripts.evaluate import INSTRUCTION_SETS, disjunction


def episode_keys(config, subset):
    """Expected episodes for the evaluator's default scene seeds 0 through 19."""
    is_or = config.get("task_family", "negation") == "disjunction"
    scene = config.get("scene_setup", "three-balls" if is_or else "mixed")
    tasks = (disjunction.get_instruction_sets(scene) if is_or else INSTRUCTION_SETS)[subset]
    if scene in ("two-balls", "three-balls", "five-balls"):
        tasks = [task for task in tasks if task.object_type == "ball"]
    keys = set()
    for task in tasks:
        for seed in range(20):
            actual = (disjunction.DisjunctionTask(task.colors[::-1], task.object_type)
                      if is_or and task.kind != "positive" and seed % 2 else task)
            # Disjunction environments label positive scenes explicitly in the CSV.
            conditions = ("",)
            if is_or:
                conditions = ("positive",) if task.kind == "positive" else disjunction.CONDITIONS
            keys.update((actual.id, seed, condition) for condition in conditions)
    return keys


def result_index(roots):
    """Index existing evaluations by their recorded checkpoint, not run basename."""
    index = defaultdict(set)
    for root in roots:
        for path in root.rglob("episodes.csv"):
            try:
                with path.open() as stream:
                    first = next(csv.DictReader(stream), {})
                if first.get("checkpoint"):
                    index[Path(first["checkpoint"]).resolve()].add(path)
            except (OSError, csv.Error):
                continue
    return index


def is_complete(path, checkpoint, steps, expected):
    try:
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        with path.with_name("summary.csv").open() as stream:
            overall = [row for row in csv.DictReader(stream) if row["instruction_id"] == "overall"]
        keys = {(r["instruction_id"], int(r["scene_seed"]), r.get("scene_condition", ""))
                for r in rows}
        return (len(rows) == len(expected) and keys == expected and len(overall) == 1
                and int(overall[0]["episodes"]) == len(expected)
                and all(int(r["training_steps"]) == steps
                        and Path(r["checkpoint"]).resolve() == checkpoint
                        for r in [*rows, *overall]))
    except (OSError, KeyError, ValueError, csv.Error):
        return False


def reward_group_key(config, group, seed):
    """Select the original 16-model sweeps using saved settings, not folder names."""
    first = group == "first-pickup"
    wrongs = (-2.0, -6.0, -10.0, -14.0) if first else (-2.0, -10.0)
    costs = (0.1, 1.0) if first else (0.0, 0.01, 0.1, 1.0)
    if (config.get("seed") != seed or config.get("agent", "gru") not in ("gru", "frozen-flan")
            or config.get("task_family", "negation") != "negation"
            or config.get("scene_setup", "mixed") != "mixed"
            or config.get("recurrence", 1) != 1 or config.get("no_text_projection", False)
            or config.get("terminate_on_wrong_pickup", False)
            or config.get("first_pickup_reward_only", False) != first
            or config.get("correct_reward") != 10
            or config.get("later_correct_reward") not in (None, 0 if first else 10)
            or config.get("wrong_reward") not in wrongs or config.get("step_cost") not in costs):
        return None
    return config.get("agent", "gru"), config["wrong_reward"], config["step_cost"]


def profile_seed(profile, group, agent, wrong, cost):
    """Training seed selected by a reusable evaluation profile."""
    if profile == "seed-1":
        return 1
    if group == "original" and wrong == -2 and (cost == 1 or (agent == "gru" and cost == 0)):
        return 2
    return 0


def mixed_negation_key(config):
    if (config.get("task_family", "negation") != "negation"
            or config.get("scene_setup", "mixed") != "mixed"
            or config.get("recurrence", 1) != 1 or config.get("no_text_projection", False)):
        return None
    correct = config.get("correct_reward")
    first = config.get("first_pickup_reward_only", False)
    later = config.get("later_correct_reward")
    later = 0 if first else correct if later is None else later
    return (config.get("agent", "gru"), config.get("seed"), correct, later,
            config.get("wrong_reward"), config.get("step_cost"), first,
            config.get("terminate_on_wrong_pickup", False))


def remaining_mixed_negation(shard=1, shards=1):
    """106 seen evaluations after excluding the delegated runs and four completed runs."""
    targets = {}
    for agent in ("gru", "frozen-flan"):
        per_agent = {}

        def add(group, seed, correct, later, wrong, cost, first=False, stop=False):
            key = (agent, seed, correct, later, wrong, cost, first, stop)
            per_agent[key] = (f"{group}: {agent}, seed={seed}, correct={correct}, "
                              f"later={later}, wrong={wrong}, cost={cost}")

        for wrong in (-2, -10):
            for cost in (0, 0.01, 0.1, 1):
                if (wrong, cost) != (-2, 1):  # These two seed-0 models already have seen results.
                    add("original", 0, 10, 10, wrong, cost)
        for wrong in (-2, -6, -10, -14):
            for cost in (0.1, 1):
                if (wrong, cost) != (-2, 1):  # These two seed-2 models already have seen results.
                    add("first-pickup", 2, 10, 0, wrong, cost, first=True)
        for seed in (0, 1, 2):
            add("first-pickup-zero-cost", seed, 10, 0, -2, 0, first=True)
            for wrong in (-2, -5):
                for later in (0, 10, 30):
                    add("large-correct", seed, 30, later, wrong, 1, first=later == 0)
            for wrong in (-2, -10):
                for cost in (0, 0.1, 1):
                    add("stop-on-wrong", seed, 10, 10, wrong, cost, stop=True)
        # Assign each agent independently so every computer gets both GRU and FLAN.
        targets.update((key, label) for index, (key, label) in enumerate(per_agent.items())
                       if index % shards == shard - 1)
    return targets


def split_evaluations(selected, subsets, shards):
    """Balance episode counts within each agent type, before skipping finished results."""
    parts = [[] for _ in range(shards)]
    agents = defaultdict(list)
    for item in selected:
        agents[item[1].get("agent", "gru")].append(item)
    for agent in sorted(agents):
        loads = [0] * shards
        counts = [0] * shards
        weighted = [(sum(len(episode_keys(item[1], subset)) for subset in subsets), item)
                    for item in agents[agent]]
        for weight, item in sorted(weighted, key=lambda pair: (-pair[0], str(pair[1][0]))):
            index = min(range(shards), key=lambda n: (loads[n], counts[n], n))
            parts[index].append(item)
            loads[index] += weight
            counts[index] += 1
    return parts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction-set", choices=("seen", "unseen", "both"), default="seen")
    parser.add_argument("--roots", nargs="+", type=Path,
                        default=[PROJECT_ROOT / "runs", PROJECT_ROOT / "src", get_storage_dir()],
                        help="Folders searched recursively for status.pt")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "evaluation_collected")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--include-memory", action="store_true")
    parser.add_argument("--reward-group", choices=("original", "first-pickup"),
                        help="Select one of the original 16-model sweeps")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--seed", type=int, help="Actual training seed saved in the checkpoint")
    selection.add_argument("--profile", choices=("mixed-seeds", "seed-1"),
                           help="Select the documented mixed-seed or uniform seed-1 configuration")
    parser.add_argument("--plan", choices=("remaining-mixed-negation",),
                        help="The 106 remaining five-object negation seen evaluations")
    parser.add_argument("--shards", type=int, default=1, help="Number of separate evaluation queues")
    parser.add_argument("--shard", type=int, default=1, help="Queue number, starting at 1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.reward_group and args.seed is None and args.profile is None:
        parser.error("--reward-group requires --profile or --seed to select the intended training runs")
    if args.profile and not args.reward_group:
        parser.error("--profile requires --reward-group")
    if not 1 <= args.shard <= args.shards:
        parser.error("Require 1 <= --shard <= --shards")
    if args.plan and (args.reward_group or args.profile or args.seed is not None
                      or args.instruction_set != "seen" or args.include_memory):
        parser.error("The remaining-mixed-negation plan uses seen instructions and its fixed run selection")
    targets = remaining_mixed_negation(args.shard, args.shards) if args.plan else {}
    checkpoints = sorted({p.resolve() for root in args.roots for p in root.rglob("status.pt")})
    if not checkpoints:
        parser.error("No status.pt files found; use --roots to specify the training folders")
    existing = result_index([PROJECT_ROOT / "results", PROJECT_ROOT / "src", args.output_dir])
    subsets = ("seen", "unseen") if args.instruction_set == "both" else (args.instruction_set,)
    queued = completed = skipped = failed = 0
    selected = []
    matched = {}
    for checkpoint in checkpoints:
        try:
            status = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            config, steps = status["training_config"], int(status["num_frames"])
            del status
        except (OSError, RuntimeError, KeyError, ValueError) as error:
            print(f"UNREADABLE {checkpoint}: {error}", flush=True)
            failed += 1
            continue
        target_seed = (profile_seed(args.profile, args.reward_group, config.get("agent", "gru"),
                                   config.get("wrong_reward"), config.get("step_cost"))
                       if args.profile else args.seed)
        key = (mixed_negation_key(config) if args.plan else
               reward_group_key(config, args.reward_group, target_seed) if args.reward_group else None)
        if args.plan and key not in targets:
            continue
        if args.reward_group and key is None:
            continue
        if args.seed is not None and config.get("seed") != args.seed:
            continue
        if steps < 3_000_000 or (config.get("recurrence", 1) > 1 and not args.include_memory):
            print(f"SKIP {checkpoint.parent}: {steps:,} steps, recurrence={config.get('recurrence', 1)}", flush=True)
            skipped += 1
            continue
        if args.reward_group or args.plan:
            if key in matched:
                parser.error(f"Multiple completed checkpoints match {key}: "
                             f"{matched[key]} and {checkpoint}. Restrict --roots to one training source.")
            matched[key] = checkpoint
        selected.append((checkpoint, config, steps))
    if args.plan:
        print(f"Plan {args.plan}, queue {args.shard}/{args.shards}: "
              f"{len(selected)}/{len(targets)} completed checkpoints found", flush=True)
        for key, label in targets.items():
            if key not in matched:
                print(f"MISSING/UNFINISHED {label}", flush=True)
                failed += 1
    if args.reward_group:
        selection_label = args.profile or f"seed {args.seed}"
        print(f"Selected {len(selected)}/16 completed {args.reward_group} models for {selection_label}", flush=True)
        first = args.reward_group == "first-pickup"
        for agent in ("gru", "frozen-flan"):
            for wrong in ((-2, -6, -10, -14) if first else (-2, -10)):
                for cost in ((0.1, 1) if first else (0, 0.01, 0.1, 1)):
                    if (agent, wrong, cost) not in matched:
                        seed = profile_seed(args.profile, args.reward_group, agent, wrong, cost) if args.profile else args.seed
                        print(f"MISSING/UNFINISHED {agent}, wrong={wrong}, cost={cost}, seed={seed}", flush=True)
                        failed += 1
    if not args.plan and args.shards > 1:
        total = len(selected)
        selected = split_evaluations(selected, subsets, args.shards)[args.shard - 1]
        episodes = sum(len(episode_keys(config, subset))
                       for _, config, _ in selected for subset in subsets)
        print(f"Queue {args.shard}/{args.shards}: {len(selected)}/{total} completed checkpoints, "
              f"{episodes} episodes before skipping existing results", flush=True)
    for checkpoint, config, steps in selected:
        for subset in subsets:
            expected = episode_keys(config, subset)
            try:
                relative = checkpoint.parent.relative_to(PROJECT_ROOT)
            except ValueError:
                relative = Path("external") / checkpoint.parent.relative_to(checkpoint.anchor)
            # Mirror the source path so identical run names in different sweeps do not collide.
            output = args.output_dir.resolve() / subset / relative
            candidates = existing[checkpoint] | {output / "episodes.csv"}
            if any(is_complete(p, checkpoint, steps, expected) for p in candidates):
                print(f"COMPLETE {subset}: {checkpoint.parent}", flush=True)
                completed += 1
                continue
            command = [sys.executable, "-m", "minigrid.custom_scripts.evaluate",
                       "--checkpoint", str(checkpoint), "--instruction-set", subset,
                       "--output-dir", str(output.parent), "--device", args.device]
            queued += 1
            print(f"{'WOULD RUN' if args.dry_run else 'RUN'} {subset}: {checkpoint.parent} "
                  f"({len(expected)} episodes) -> {output}", flush=True)
            if not args.dry_run:
                # Each evaluator gets a fresh process so GPU memory is released between models.
                result = subprocess.run(command, cwd=PROJECT_ROOT)
                if result.returncode or not is_complete(output / "episodes.csv", checkpoint, steps, expected):
                    print(f"FAILED {subset}: {checkpoint.parent}", flush=True)
                    failed += 1
    print(f"\nAlready complete: {completed}; {'queued' if args.dry_run else 'attempted'}: {queued}; "
          f"skipped checkpoints: {skipped}; errors: {failed}", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
