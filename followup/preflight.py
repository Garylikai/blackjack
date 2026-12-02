"""Check the scientific environment on a compute node before any arrays are released."""

import importlib.metadata
import sys

from .design import SEEDS, tasks
from .storage import ROOT


def main():
    from blackjack_rl.experiments.seeding import (
        assert_unique_derived_seeds,
        derive_seed,
    )
    from blackjack_rl.experiments.study import (
        formal_component_seed_record,
        source_hashes,
    )

    if not (sys.version_info[:2] == (3, 12) and sys.version_info.micro >= 9):
        raise RuntimeError("Use Python 3.12.9 or later within the 3.12 series")
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        name, version = line.split("==")
        actual = importlib.metadata.version(name)
        if actual.split("+")[0] != version:
            raise RuntimeError(f"{name}: expected {version}, found {actual}")
    for name in ("torch", "gymnasium", "stable_baselines3", "sb3_contrib"):
        __import__(name)
    source_hashes()
    # Include the extra shoes in the same collision audit as the formal study streams.
    requests: list[tuple[int, str, int | None]] = []
    for seed in SEEDS:
        requests.extend(
            (seed, role, None)
            for role in (
                "training_cards",
                "terminal_evaluation",
                "mechanism_diagnostic",
                "opening_engine",
                "opening_benchmark_policy",
            )
        )
        requests.extend(
            (seed, role + "_algorithm", None)
            for role in ("mc", "off_policy_mc", "sarsa", "q_learning", "dqn", "ppo")
        )
        for master, labels in (
            ("terminal_evaluation", ("evaluation_policy", "evaluation_reference")),
            (
                "mechanism_diagnostic",
                ("diagnostic_policy", "diagnostic_reference", "diagnostic_branches"),
            ),
        ):
            requests.extend((derive_seed(seed, master), role, None) for role in labels)
        for checkpoint in range(10_000, 200_001, 10_000):
            requests.append((seed, "learning_curve_evaluation", checkpoint))
            cs = derive_seed(seed, "learning_curve_evaluation", checkpoint)
            requests.extend(
                (cs, role, None)
                for role in ("evaluation_policy", "evaluation_reference")
            )
    if (
        len(set(requests))
        != formal_component_seed_record()["unique_component_seed_count"]
    ):
        raise ValueError("primary stream manifest changed")
    for seed in SEEDS:
        for role in ("training_cards", "terminal_evaluation"):
            requests.append((derive_seed(seed, role), "unrelated_count_shoe", None))
        for checkpoint in (400_000, 600_000, 800_000, 1_000_000):
            requests.append((seed, "learning_curve_evaluation", checkpoint))
            cs = derive_seed(seed, "learning_curve_evaluation", checkpoint)
            requests.extend(
                (cs, role, None)
                for role in ("evaluation_policy", "evaluation_reference")
            )
    assert_unique_derived_seeds(requests)
    print(f"Verified dependencies and {len(tasks())} follow-up tasks.")


if __name__ == "__main__":
    main()
