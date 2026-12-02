from __future__ import annotations

import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from blackjack_rl.engine.finite_shoe import FiniteDeckEngine
from blackjack_rl.env import encode_snapshot, snapshot_to_state
from blackjack_rl.experiments.conditions import (
    PRIMARY_CONDITIONS,
    PROTOCOL_ID,
    RUN_SEEDS,
)
from blackjack_rl.experiments.primary import CheckpointStore, RunSpec
from blackjack_rl.experiments.seeding import RANDOM_STREAM_NAMESPACE, derive_seed
from blackjack_rl.experiments.study import (
    formal_component_seed_record,
    formal_specs,
    protocol_record,
)


class FinalProtocolTests(unittest.TestCase):
    def test_python_runtime_rejects_unsupported_versions(self) -> None:
        initializer = Path(__file__).resolve().parents[1] / "src/blackjack_rl/__init__.py"
        for version in ((3, 11, 9), (3, 12, 0), (3, 12, 8), (3, 13, 0)):
            with self.subTest(version=version), patch("sys.version_info", version):
                with self.assertRaisesRegex(RuntimeError, "Python >=3.12.9,<3.13"):
                    runpy.run_path(str(initializer))

    def test_python_runtime_accepts_supported_patch_versions(self) -> None:
        initializer = Path(__file__).resolve().parents[1] / "src/blackjack_rl/__init__.py"
        for version in ((3, 12, 9), (3, 12, 14)):
            with self.subTest(version=version), patch("sys.version_info", version):
                runpy.run_path(str(initializer))

    def test_formal_grid(self) -> None:
        specs = formal_specs()
        self.assertEqual(len(specs), 1320)
        self.assertEqual(sum(spec.observation_mode == "hidden" for spec in specs), 1080)
        self.assertEqual(
            sum(spec.observation_mode == "running_count" for spec in specs),
            240,
        )
        self.assertEqual(len({spec.key for spec in specs}), len(specs))
        self.assertEqual(RUN_SEEDS, tuple(range(1001, 1021)))
        protocol = protocol_record(specs)
        self.assertEqual(protocol["primary_seed_set"], list(range(1001, 1021)))

    def test_named_seed_derivation_is_stable_and_separates_streams(self) -> None:
        first = derive_seed(1001, "training_cards")
        self.assertEqual(RANDOM_STREAM_NAMESPACE, "blackjack_random_streams")
        self.assertEqual(first, 1922712689)
        self.assertEqual(derive_seed(1001, "dqn_algorithm"), 3245575563)
        self.assertEqual(derive_seed(1001, "terminal_evaluation"), 601151442)
        self.assertEqual(derive_seed(1001, "learning_curve_evaluation", 10000), 3067352050)
        self.assertEqual(first, derive_seed(1001, "training_cards"))
        self.assertNotEqual(first, derive_seed(1001, "mc_algorithm"))
        self.assertNotEqual(first, derive_seed(1002, "training_cards"))
        record = formal_component_seed_record()
        self.assertEqual(record["namespace"], RANDOM_STREAM_NAMESPACE)
        self.assertEqual(record["unintended_collisions"], 0)
        self.assertEqual(record["unique_component_seed_count"], 1_520)

    def test_checkpoint_writer_rejects_nonstandard_nan(self) -> None:
        condition = next(iter(PRIMARY_CONDITIONS))
        spec = RunSpec(
            protocol_id=PROTOCOL_ID,
            condition=condition,
            deck="infinite",
            agent="mc",
            seed=1001,
            transition_budget=10,
            eval_episodes=10,
            curve_eval_episodes=0,
            curve_interval=10,
        )
        with tempfile.TemporaryDirectory() as directory:
            store = CheckpointStore(directory)
            with self.assertRaises(ValueError):
                store.save(spec, {"invalid": float("nan")}, [])

    def test_manifest_payload_is_strict_json_compatible(self) -> None:
        spec = formal_specs()[0]
        encoded = json.dumps(spec.__dict__, allow_nan=False)
        self.assertIn(PROTOCOL_ID, encoded)


class RunningCountTests(unittest.TestCase):
    def test_hole_card_enters_count_only_after_reveal(self) -> None:
        engine = FiniteDeckEngine(num_decks=1, penetration=1.0, seed=1)
        # Pop order: player 2, player 3, dealer 8, dealer hole 10.
        engine._shoe = [7] * 22 + [10, 8, 3, 2]
        snapshot = engine.new_round(1)
        self.assertFalse(snapshot["round_over"])
        self.assertEqual(snapshot["running_count"], 2)
        terminal = engine.step("stand")
        self.assertTrue(terminal["round_over"])
        self.assertEqual(terminal["running_count"], 1)

    def test_empty_shoe_does_not_silently_reshuffle_mid_round(self) -> None:
        engine = FiniteDeckEngine(num_decks=1, penetration=1.0, seed=1)
        engine._shoe = []
        with self.assertRaisesRegex(RuntimeError, "exhausted during a round"):
            engine.draw_rank()

    def test_all_agent_families_receive_the_same_five_level_feature(self) -> None:
        engine = FiniteDeckEngine(num_decks=1, penetration=1.0, seed=1)
        engine._shoe = [7] * 22 + [10, 8, 3, 2]
        snapshot = engine.new_round(1)
        deep_observation = encode_snapshot(snapshot, observe_count=True)
        tabular_state = snapshot_to_state(snapshot, observe_count=True)
        self.assertEqual(len(deep_observation), 11)
        self.assertEqual(len(tabular_state), 11)
        self.assertEqual(tabular_state[-1], snapshot["count_bucket"])
        self.assertEqual(
            deep_observation[-1],
            (snapshot["count_bucket"] - 2.0) / 2.0,
        )


if __name__ == "__main__":
    unittest.main()
