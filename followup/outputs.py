"""Files required for a complete secondary analysis and return archive."""

from functools import cache
from math import isclose, isfinite

from blackjack_rl.experiments.learning_curves import curve_evaluation_seed

from .design import LONG_BUDGET, NEURAL, PRIMARY_BUDGET, PROBES, tasks


@cache
def _probe_grid(condition, with_count):
    """List the legal actions at each prespecified two-card opening before observing any results."""
    expected = {}
    for label, (first, second, dealer) in PROBES.items():
        actions = ["stand", "hit"]
        if condition in ("C2", "C3"):
            actions.append("double")
        if condition == "C3" and first == second:
            actions.append("split")
        for bucket in range(5) if with_count else (None,):
            for action in actions:
                expected[label, bucket, action] = (first, second, dealer)
    return expected


def validate_neural_probes(task, rows):
    expected = _probe_grid(task.condition, task.feature == "count")
    quantity = "q_value" if task.agent == "dqn" else "masked_probability"
    seen = set()
    choices: dict[tuple[str, int | None], list[tuple[float, bool]]] = {}
    for row in rows:
        label, bucket, action = row["probe"], row["count_bin"], row["action"]
        key = label, bucket, action
        cards = row["player_first"], row["player_second"], row["dealer"]
        if key in seen or expected.get(key) != cards or row["quantity"] != quantity:
            raise ValueError(
                f"unexpected or duplicate neural probe in {task.key}: {key}"
            )
        seen.add(key)
        value = row["value"]
        if type(row["chosen"]) is not bool or not isfinite(value):
            raise ValueError(f"invalid fitted action or score at probe {key}")
        if task.agent == "ppo" and not 0 <= value <= 1:
            raise ValueError(f"invalid PPO probability at probe {key}")
        choices.setdefault((label, bucket), []).append((value, row["chosen"]))
    if seen != expected.keys():
        raise ValueError(
            f"missing legal actions or openings in neural probes: {task.key}"
        )
    for scores in choices.values():
        selected = [value for value, chosen in scores if chosen]
        if len(selected) != 1 or selected[0] != max(value for value, _ in scores):
            raise ValueError(
                f"neural probe does not identify one maximizing action: {task.key}"
            )
        if task.agent == "ppo" and not isclose(
            sum(value for value, _ in scores), 1.0, abs_tol=1e-6
        ):
            raise ValueError(f"PPO probe probabilities do not sum to one: {task.key}")


def validate_long_curve(task, rows, actual_steps):
    planned = range(PRIMARY_BUDGET, LONG_BUDGET + 1, PRIMARY_BUDGET)
    if len(rows) != len(planned):
        raise ValueError(f"missing longer-budget checkpoint: {task.key}")
    fields = rows[0].keys()
    previous = 0
    for n, row in zip(planned, rows, strict=True):
        actual = row["actual_training_decisions"]
        if (
            row.keys() != fields
            or row["checkpoint_decisions"] != n
            or not previous < actual <= actual_steps
            or actual < n
            or (task.agent in NEURAL and actual != n)
            or row["independent_eval_episodes"] != 2_000
            or row["independent_eval_seed"]
            != curve_evaluation_seed(training_seed=task.seed, checkpoint_decisions=n)
        ):
            raise ValueError(
                f"incorrect longer-budget checkpoint at {n} decisions: {task.key}"
            )
        previous = actual
    if previous != actual_steps:
        raise ValueError(
            f"last checkpoint does not reach the completed fit: {task.key}"
        )


def validate_task_diagnostics(task, tables):
    if task.agent in NEURAL:
        validate_neural_probes(task, tables["neural_probes"])
    if task.arm != "mc_exploration":
        return
    # Only actions that received a backward update have a cumulative importance weight.
    updated = {
        (tuple(r["state"]), r["action"]): r["updates"]
        for r in tables["training_cells"]
        if r["updates"]
    }
    seen = set()
    for row in tables["importance_weights"]:
        key = tuple(row["state"]), row["action"]
        if key in seen or key not in updated:
            raise ValueError(f"unexpected or duplicate importance weights: {task.key}")
        seen.add(key)
        weights, squares, size = (
            row["sum_weight"],
            row["sum_weight_squared"],
            row["effective_sample_size"],
        )
        n = updated[key]
        if (
            not all(isfinite(x) for x in (weights, squares, size))
            or weights < n
            or squares < weights
            or size < 1 - 1e-10
            or size > n * (1 + 1e-10)
            or not isclose(size, weights * weights / squares, rel_tol=1e-12)
        ):
            raise ValueError(
                f"inconsistent importance weights or effective sample size: {task.key}"
            )
    if seen != updated.keys():
        raise ValueError(f"missing weights for updated state-action pairs: {task.key}")


@cache
def _required_probe_rows():
    neural, training = 0, 0
    for task in tasks():
        n = len(
            _probe_grid(task.condition, task.feature in ("count", "unrelated_count"))
        )
        training += n
        if task.agent in NEURAL:
            neural += n
    return neural, training


DENSE = {"training_cells", "neural_training_states", "importance_weights"}

TABLES = DENSE | {
    "action_gains_by_seed",
    "count_sign_magnitudes",
    "evaluation_feature_bins",
    "execution_times",
    "feature_bin_visits",
    "long_curve_summary",
    "long_learning_curve",
    "neural_action_selection",
    "neural_probes",
    "paired_and_direct_returns",
    "primary_returns_and_action_use",
    "real_and_unrelated_bins",
    "reference_openings",
    "run_details",
    "seed_estimates",
    "seed_summary",
    "tie_evaluation",
    "tie_reversals",
    "training_bin_coverage",
    "training_bin_transitions",
    "training_bin_visits",
    "training_exposure",
    "training_probe_counts",
    "training_totals",
}

FIGURES = {
    "budget_effect",
    "observation_controls",
    "paired_and_direct_returns",
    "long_learning_curves",
}
FILES = {name + (".csv.gz" if name in DENSE else ".csv") for name in TABLES} | {
    f"{name}.{ext}" for name in FIGURES for ext in ("pdf", "png")
}
CONTROL_TOTALS = {
    "original_training_counts_and_evaluation_equal": 960,
    "original_policy_tensors_equal": 320,
    "original_optimizer_state_equal": 320,
    "original_200k_checkpoint_equal": 240,
}


def validate_inventory(report):
    if set(report["files"]) != FILES or set(report["table_rows"]) != TABLES:
        raise ValueError("secondary output inventory is incomplete or unexpected")
    if report["checks"] != CONTROL_TOTALS:
        raise ValueError("secondary control results are incomplete")
    rows = report["table_rows"]
    if any(
        not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in rows.values()
    ):
        raise ValueError("empty secondary table")
    neural_rows, training_rows = _required_probe_rows()
    expected = {
        "neural_probes": neural_rows,
        "training_probe_counts": training_rows,
        "run_details": 1440,
        "execution_times": 1440,
        "paired_and_direct_returns": 720,
        "long_learning_curve": 240 * 5,
        "long_curve_summary": 60,
        "tie_evaluation": 240,
        "tie_reversals": 240 * 3,
        "count_sign_magnitudes": 6 * 3,
        "reference_openings": 850 + 3 * 540,
        "neural_action_selection": 280 * (3 + 1) * 2 * 4,
    }
    for name, n in expected.items():
        if rows[name] != n:
            raise ValueError(
                f"unexpected number of rows in {name}: {rows[name]} instead of {n}"
            )
