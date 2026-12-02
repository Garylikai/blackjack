"""Public hand information and an unrelated count from a separate game."""

from collections import Counter
from typing import Any

from blackjack_rl.engine.finite_shoe import FiniteDeckEngine
from blackjack_rl.env import ACTION_IDS, ID_TO_ACTION, snapshot_to_state
from blackjack_rl.experiments.conditions import get_condition
from blackjack_rl.experiments.seeding import derive_seed

from .design import EARLY


def state_key(snap, feature):
    base = snapshot_to_state(snap, observe_count=feature == "count")
    if feature in ("base", "count"):
        return base
    if feature == "split_context":
        index = snap["active_index"]
        pending = sum(not h["finished"] for h in snap["hands"][index + 1 :])
        return (*base, index, pending)
    if feature == "unrelated_count":
        return (*base, snap["unrelated_count_bin"])
    raise ValueError(f"unknown feature: {feature}")


def shadow_bins(seed):
    # This separate game hits below 17 and stands otherwise.
    # Its cards and round boundaries do not depend on the learner's game.
    game = FiniteDeckEngine(
        rules=get_condition("hit_stand").rules, seed=seed, num_decks=6, penetration=0.75
    )
    while True:
        snap: dict[str, Any] = game.new_round(1)
        while not snap["round_over"]:
            yield snap["count_bucket"]
            total = snap["hands"][snap["active_index"]]["total"]
            snap = game.step("stand" if total >= 17 else "hit")


class UnrelatedCountEngine(FiniteDeckEngine):
    def __init__(self, *, seed, **kwargs):
        super().__init__(seed=seed, **kwargs)
        self._bins = shadow_bins(derive_seed(seed, "unrelated_count_shoe"))
        self._current_bin: int | None = None

    def reset_seed(self, seed):
        if seed is None:
            raise ValueError("the unrelated-count experiment requires an explicit seed")
        super().reset_seed(seed)
        self._bins = shadow_bins(derive_seed(seed, "unrelated_count_shoe"))
        self._current_bin = None

    def snapshot(self):
        snap = super().snapshot()
        if not snap["round_over"] and self._current_bin is not None:
            snap["unrelated_count_bin"] = self._current_bin
        return snap

    def _append_bin(self, snap):
        self._current_bin = None if snap["round_over"] else next(self._bins)
        if self._current_bin is not None:
            snap["unrelated_count_bin"] = self._current_bin
        return snap

    def new_round(self, *args, **kwargs):
        return self._append_bin(super().new_round(*args, **kwargs))

    def step(self, action):
        return self._append_bin(super().step(action))


class Exposure:
    """Count actual selections and legal opportunities before the engine consumes an action."""

    def __init__(self):
        self.states: Counter[tuple[tuple[int, ...], int]] = Counter()
        self.phase_actions: Counter[tuple[str, str, str]] = Counter()
        self.by_source: Counter[tuple[str, str, str, str]] = Counter()
        self.bin_visits: Counter[tuple[str, int]] = Counter()
        self.bin_transitions: Counter[tuple[str, int, int]] = Counter()
        self.joint_bins: Counter[tuple[int, int]] = Counter()
        self.previous: dict[str, int] = {}
        self.history: list[dict[str, Any]] = []
        self.total = 0

    def add(self, snap, action, feature, *, source=None):
        actions = snap["available_actions"]
        if ID_TO_ACTION[action] not in actions:
            raise ValueError("training action is illegal")
        phase = "first_20000" if self.total < EARLY else "after_20000"
        self.states[state_key(snap, feature), int(action)] += 1
        for legal in actions:
            self.phase_actions[phase, legal, "legal"] += 1
        self.phase_actions[phase, ID_TO_ACTION[action], "chosen"] += 1
        if source is not None:
            for legal in actions:
                self.by_source[phase, source, legal, "legal"] += 1
            self.by_source[phase, source, ID_TO_ACTION[action], "chosen"] += 1
        for label, key in (
            ("real", "count_bucket"),
            ("unrelated", "unrelated_count_bin"),
        ):
            if key in snap:
                current = int(snap[key])
                self.bin_visits[label, current] += 1
                if label in self.previous:
                    self.bin_transitions[label, self.previous[label], current] += 1
                self.previous[label] = current
        if "unrelated_count_bin" in snap:
            self.joint_bins[snap["count_bucket"], snap["unrelated_count_bin"]] += 1
        self.total += 1

    def tables(self, *, states=False):
        out: dict[str, list[dict[str, Any]]] = {
            "training_exposure": [
                dict(
                    phase=phase,
                    action=a,
                    legal=self.phase_actions[phase, a, "legal"],
                    chosen=self.phase_actions[phase, a, "chosen"],
                )
                for phase in ("first_20000", "after_20000")
                for a in ACTION_IDS
            ],
            "training_bin_visits": [
                dict(series=s, bin=b, decisions=n)
                for (s, b), n in sorted(self.bin_visits.items())
            ],
            "training_bin_transitions": [
                dict(series=s, previous_bin=b, next_bin=c, transitions=n)
                for (s, b, c), n in sorted(self.bin_transitions.items())
            ],
        }
        out["real_and_unrelated_bins"] = [
            dict(real_bin=i, unrelated_bin=j, decisions=n)
            for (i, j), n in sorted(self.joint_bins.items())
        ]
        if states:
            methods = (
                ("ppo_sample",)
                if any(k[1] == "ppo_sample" for k in self.by_source)
                else ("uniform_warmup", "epsilon_random", "greedy")
            )
            rows = []
            for phase in ("first_20000", "after_20000"):
                for a in ACTION_IDS:
                    for field in ("chosen", "legal"):
                        n = sum(self.by_source[phase, m, a, field] for m in methods)
                        if n != self.phase_actions[phase, a, field]:
                            raise ValueError(
                                "neural selection counts do not agree with training exposure"
                            )
                    for method in methods:
                        rows.append(
                            dict(
                                phase=phase,
                                selection=method,
                                action=a,
                                legal=self.by_source[phase, method, a, "legal"],
                                chosen=self.by_source[phase, method, a, "chosen"],
                            )
                        )
            out["neural_action_selection"] = rows
            out["neural_training_states"] = [
                dict(state=list(k), action=ID_TO_ACTION[a], selections=n)
                for (k, a), n in sorted(self.states.items())
            ]
        return out
