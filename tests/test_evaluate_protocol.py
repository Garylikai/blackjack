from __future__ import annotations

import gzip
import json
import tempfile
import unittest

from blackjack_rl.experiments.conditions import PROTOCOL_ID
from blackjack_rl.experiments.primary import (
    CheckpointStore,
    RunSpec,
    build_specs,
    run_experiments,
)


class ProtocolCheckpointTests(unittest.TestCase):
    def test_formal_checkpoint_cannot_collide_with_pilot(self):
        common = {
            "condition": "hit_stand",
            "deck": "infinite",
            "agent": "mc",
            "seed": 1,
            "transition_budget": 200_000,
            "eval_episodes": 20_000,
        }
        formal = RunSpec(protocol_id=PROTOCOL_ID, **common)
        pilot = RunSpec(protocol_id="custom_pilot", **common)
        self.assertNotEqual(formal.key, pilot.key)

    def test_checkpoint_round_trip(self):
        spec = RunSpec(
            protocol_id=PROTOCOL_ID,
            condition="hit_stand",
            deck="infinite",
            agent="random_legal",
            seed=1,
            transition_budget=100,
            eval_episodes=20,
        )
        with tempfile.TemporaryDirectory() as directory:
            store = CheckpointStore(directory)
            store.save(spec, {"mean_return": -0.1}, [{"transitions": 100}])
            self.assertTrue(store.contains(spec))
            self.assertEqual(
                store.load(spec),
                ({"mean_return": -0.1}, [{"transitions": 100}]),
            )

    def test_curve_evaluation_setting_changes_checkpoint_key(self):
        common = {
            "protocol_id": PROTOCOL_ID,
            "condition": "hit_stand",
            "deck": "infinite",
            "agent": "dqn",
            "seed": 1,
            "transition_budget": 200_000,
            "eval_episodes": 20_000,
        }
        no_curve_eval = RunSpec(curve_eval_episodes=0, **common)
        with_curve_eval = RunSpec(curve_eval_episodes=2_000, **common)
        self.assertNotEqual(no_curve_eval.key, with_curve_eval.key)

    def test_curve_interval_changes_checkpoint_key(self):
        common = {
            "protocol_id": PROTOCOL_ID,
            "condition": "hit_stand",
            "deck": "infinite",
            "agent": "dqn",
            "seed": 1,
            "transition_budget": 200_000,
            "eval_episodes": 20_000,
        }
        frozen = RunSpec(curve_interval=10_000, **common)
        incompatible = RunSpec(curve_interval=20_000, **common)
        self.assertNotEqual(frozen.key, incompatible.key)


    def test_tabular_runner_writes_common_independent_curve_metrics(self):
        specs = build_specs(
            agents=["q_learning"],
            conditions=["hit_stand"],
            decks=["infinite"],
            seeds=[7],
            transition_budget=80,
            eval_episodes=20,
            curve_eval_episodes=20,
            curve_interval=40,
        )
        with tempfile.TemporaryDirectory() as directory:
            store = CheckpointStore(f"{directory}/checkpoints")
            run_experiments(
                specs=specs,
                checkpoint_store=store,
                model_root=f"{directory}/models",
            )
            _row, history = store.load(specs[0])
        self.assertEqual(
            [item["checkpoint_decisions"] for item in history],
            [40, 80],
        )
        for item in history:
            self.assertEqual(item["independent_eval_episodes"], 20)
            self.assertIn("independent_eval_mean_return", item)
            self.assertIn("independent_eval_return_se", item)
            self.assertEqual(
                item["independent_eval_illegal_action_count"],
                0,
            )

    def test_custom_protocol_propagates_to_checkpoint_and_model_artifact(self):
        specs = build_specs(
            agents=["q_learning"],
            conditions=["hit_stand"],
            decks=["infinite"],
            seeds=[1001],
            transition_budget=20,
            eval_episodes=10,
            curve_eval_episodes=0,
            curve_interval=20,
            protocol_id="custom_protocol",
        )
        with tempfile.TemporaryDirectory() as directory:
            store = CheckpointStore(f"{directory}/checkpoints")
            run_experiments(
                specs=specs,
                checkpoint_store=store,
                model_root=f"{directory}/models",
                experiment="custom_experiment",
            )
            result, _history = store.load(specs[0])
            artifact = (
                f"{directory}/models/{specs[0].key}/q_learning_final.json.gz"
            )
            with gzip.open(artifact, "rt", encoding="utf-8") as handle:
                model_payload = json.load(handle)
        self.assertEqual(result["protocol_id"], "custom_protocol")
        self.assertEqual(result["experiment"], "custom_experiment")
        self.assertEqual(
            model_payload["metadata"]["protocol_id"],
            "custom_protocol",
        )


if __name__ == "__main__":
    unittest.main()
