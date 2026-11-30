"""Shared-type disjunctions with the same held-out color pairs for every type."""

from dataclasses import dataclass
from itertools import combinations

from .pickup_tasks import COLORS, TYPES, CONFIG as BASE_CONFIG

SCENE_SETUPS = ("three-balls", "five-objects")

HELD_OUT_PAIRS = (("red", "green"), ("blue", "purple"), ("yellow", "grey"))
PAIRS = tuple(combinations(COLORS, 2))
CONDITIONS = ("first-only", "second-only", "both")
CONFIG = {**BASE_CONFIG, "scene_setup": "three-balls", "objects": 3,
          "train_negated_colors": [], "held_out_negated_colors": [],
          "held_out_pairs": [list(pair) for pair in HELD_OUT_PAIRS],
          "positive_probability": 0.5, "disjunction_conditions": list(CONDITIONS)}


@dataclass(frozen=True)
class DisjunctionTask:
    colors: tuple[str, ...]
    object_type: str = "ball"

    @property
    def kind(self):
        return "positive" if len(self.colors) == 1 else "disjunction"

    @property
    def color(self):
        return self.colors[0]

    @property
    def id(self):
        return f"{self.kind}:{':'.join(self.colors)}:{self.object_type}"

    @property
    def mission(self):
        return "pick up " + " or ".join(f"a {c} {self.object_type}" for c in self.colors)

    @property
    def pair(self):
        return tuple(sorted(self.colors, key=COLORS.index))

    @property
    def category(self):
        if self.kind == "positive":
            return "positive"
        return "held_out_disjunction" if self.pair in HELD_OUT_PAIRS else "familiar_disjunction"

    def matches(self, obj):
        return obj is not None and obj.type == self.object_type and obj.color in self.colors


POSITIVE_TASKS = tuple(DisjunctionTask((c,)) for c in COLORS)
PAIR_TASKS = tuple(DisjunctionTask(pair) for pair in PAIRS)
TASKS = POSITIVE_TASKS + tuple(t for pair in PAIRS
                              for t in (DisjunctionTask(pair), DisjunctionTask(pair[::-1])))
TASK_BY_ID = {t.id: t for t in TASKS}
TRAIN_OR_TASKS = tuple(t for t in TASKS if t.category == "familiar_disjunction")
TRAIN_TASKS = POSITIVE_TASKS + TRAIN_OR_TASKS
TEST_TASKS = tuple(t for t in PAIR_TASKS if t.category == "held_out_disjunction")
SEEN_OR_TASKS = tuple(t for t in PAIR_TASKS if t.category == "familiar_disjunction")
# Evaluation uses one canonical pair; odd scene seeds reverse the wording.
EVALUATION_TASKS = TEST_TASKS + SEEN_OR_TASKS + POSITIVE_TASKS
INSTRUCTION_SETS = {"unseen": TEST_TASKS, "seen-disjunction": SEEN_OR_TASKS,
                    "seen-positive": POSITIVE_TASKS, "seen": SEEN_OR_TASKS + POSITIVE_TASKS}


def expand_types(tasks):
    # Ball tasks stay first, preserving existing evaluation action seeds.
    return tuple(DisjunctionTask(t.colors, kind) for kind in TYPES for t in tasks)


ALL_TASK_BY_ID = {t.id: t for t in expand_types(TASKS)}
ALL_EVALUATION_TASKS = expand_types(EVALUATION_TASKS)


def get_training_tasks(scene_setup):
    return expand_types(TRAIN_TASKS) if scene_setup == "five-objects" else TRAIN_TASKS


def get_instruction_sets(scene_setup):
    return ({name: expand_types(tasks) for name, tasks in INSTRUCTION_SETS.items()}
            if scene_setup == "five-objects" else INSTRUCTION_SETS)


def get_config(scene_setup):
    return {**CONFIG, "scene_setup": scene_setup,
            "objects": 5 if scene_setup == "five-objects" else 3}
