"""Disjunction scenes sharing the negation environment's rewards and verifier."""

from .disjunction_tasks import (
    CONDITIONS, HELD_OUT_PAIRS, ALL_TASK_BY_ID, SCENE_SETUPS, get_training_tasks,
)
from .pickup_tasks import COLORS, TYPES
from .pickup_negation import PickupNegation, TaskDesc, TaskPickupInstr


class PickupDisjunction(PickupNegation):
    task_family = "disjunction"
    task_by_id = ALL_TASK_BY_ID

    def __init__(self, scene_setup="three-balls", **kwargs):
        if scene_setup not in SCENE_SETUPS:
            raise ValueError(f"Disjunction scene setup must be one of {SCENE_SETUPS}")
        super().__init__(**kwargs)
        self.scene_setup = scene_setup
        self.object_count = 5 if scene_setup == "five-objects" else 3
        self.training_tasks = get_training_tasks(scene_setup)
        self.positive_tasks = tuple(t for t in self.training_tasks if t.kind == "positive")
        self.or_tasks = tuple(t for t in self.training_tasks if t.kind == "disjunction")

    def reset(self, *, seed=None, options=None):
        options = options or {}
        self._condition = options.get("condition")
        self._paired = options.get("paired", False)
        if self._condition is not None and self._condition not in CONDITIONS:
            raise ValueError(f"Unknown disjunction condition: {self._condition}")
        if self._paired:
            task = self.task_by_id[options["task"]]
            if seed is None or task.category != "held_out_disjunction":
                raise ValueError("Paired scenes require a seed and a held-out disjunction")
            # Complementary variants balance each target color over seeds 0..19.
            self._paired_variant = (seed // 2 % 4) ^ (7 if seed % 2 else 0)
        return super().reset(seed=seed, options=options)

    def _sample_task(self):
        # Sample categories explicitly: 50% positive, 50% disjunction.
        return self._rand_elem(self.positive_tasks if self._rand_int(0, 2) == 0 else self.or_tasks)

    def _gen_grid(self, width, height):
        # Keep the condition fixed through the parent's scene-rejection loop.
        self._episode_condition = self._condition or (None if self._paired else self._rand_elem(CONDITIONS))
        super()._gen_grid(width, height)

    def gen_mission(self):
        task = self.task
        if self._paired:
            # No task-dependent RNG calls: all three instructions recreate this scene.
            colors = [pair[(self._paired_variant >> i) & 1]
                      for i, pair in enumerate(HELD_OUT_PAIRS)]
            self.scene_condition = "first-only" if task.colors[0] in colors else "second-only"
        else:
            self.scene_condition = ("positive" if task.kind == "positive" else
                                    self._episode_condition)
            if self.scene_condition in ("positive", "first-only"):
                colors = [task.colors[0]]
            elif self.scene_condition == "second-only":
                colors = [task.colors[1]]
            else:
                colors = list(task.colors)
            # In mixed scenes use a randomized 2/2/1 type distribution. The
            # requested type is not always the most numerous type.
            target_count = 3
            if self.scene_setup == "five-objects":
                singleton = self._rand_elem([t for t in TYPES
                                            if len(colors) == 1 or t != task.object_type])
                target_count = 1 if singleton == task.object_type else 2
            while len(colors) < target_count:
                colors.append(self._rand_elem([c for c in COLORS
                                               if c not in task.colors and c not in colors]))
            # Placement order must not identify targets or the wording order.
            colors = self._rand_subset(colors, len(colors))
        objects = [(task.object_type, color) for color in colors]
        if self.scene_setup == "five-objects":
            for kind in TYPES:
                if kind == task.object_type:
                    continue
                # Paired diagnostics retain three target-type candidates and
                # one of each other type; their colors cannot depend on the task.
                count = 1 if self._paired or kind == singleton else 2
                distractor_colors = [self._rand_elem(colors if self._paired else task.colors)]
                if count == 2:
                    distractor_colors.append(self._rand_elem([c for c in COLORS if c not in distractor_colors]))
                objects.extend((kind, c) for c in distractor_colors)
            objects = self._rand_subset(objects, len(objects))
        for kind, color in objects:
            self.add_object(0, 0, kind, color)
        self.place_agent(0, 0)
        self.check_objs_reachable()
        self.instrs = TaskPickupInstr(TaskDesc(task), strict=False)
