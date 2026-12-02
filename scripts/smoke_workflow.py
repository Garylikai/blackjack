"""Small integration checks, never publication performance estimates."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import math
import tempfile
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

from blackjack_rl.agents.deep import SB3BlackjackAgent
from blackjack_rl.agents.masked_dqn import MaskedDQN
from blackjack_rl.diagnostics.decisions import verify_decision_diagnostics
from blackjack_rl.diagnostics.opening import verify_opening_benchmark
from blackjack_rl.env import BlackjackGymEnv
from blackjack_rl.experiments.conditions import deck_config, get_condition
from blackjack_rl.experiments.evaluation import (
    StaticTabularPolicyAdapter,
    evaluate_policy,
)
from blackjack_rl.experiments.primary import (
    LEARNED_AGENTS,
    REFERENCE_AGENTS,
    CheckpointStore,
    build_specs,
    run_experiments,
    strict_json_loads,
)
from blackjack_rl.experiments.reference import basic_strategy_policy_for_deck
from blackjack_rl.experiments.seeding import derive_seed
from blackjack_rl.validation.opening_oracle import (
    CONDITION_NAMES,
    read_opening_oracle_table,
    write_opening_oracle_tables,
)

SMOKE_PROTOCOL_ID = "software_validation"


def check_neural_serialization() -> None:
    """Check model archive round trips before any costly numerical checks."""
    torch.set_num_threads(1)
    rules = get_condition("hit_stand_double_split").rules
    with tempfile.TemporaryDirectory(prefix="blackjack-serialization-") as directory:
        for observe_count in (False, True):
            engine_cls, engine_kwargs = deck_config("finite_6deck" if observe_count else "infinite")
            env = BlackjackGymEnv(
                rules=rules, seed=1001, observe_count=observe_count,
                engine_cls=engine_cls, engine_kwargs=engine_kwargs,
            )
            try:
                for name, model_class, settings in (
                    ("dqn", MaskedDQN, {"buffer_size": 32, "learning_starts": 0}),
                    ("ppo", MaskablePPO, {"n_steps": 8, "batch_size": 8}),
                ):
                    model = model_class("MlpPolicy", env, seed=1001, device="cpu", **settings)
                    path = Path(directory) / f"{name}_count{int(observe_count)}.zip"
                    model.save(path)
                    restored = model_class.load(path, device="cpu")
                    before = model.policy.state_dict()
                    after = restored.policy.state_dict()
                    if before.keys() != after.keys() or any(
                        not torch.equal(value, after[key]) for key, value in before.items()
                    ):
                        raise RuntimeError(f"saved {name} parameters changed during reload")
                    print(f"passed {name} save/reload, count={observe_count}", flush=True)
            finally:
                env.close()
    print("Neural model serialization check passed.", flush=True)


def smoke() -> None:
    """Train each learner in all three dealing/observation combinations."""
    with tempfile.TemporaryDirectory(prefix="blackjack-validation-") as directory:
        root = Path(directory)
        oracle_dir = root / "oracle"
        write_opening_oracle_tables(oracle_dir)
        specs = []
        for deck, mode in (
            ("infinite", "hidden"),
            ("finite_6deck", "hidden"),
            ("finite_6deck", "running_count"),
        ):
            specs.extend(build_specs(
                agents=LEARNED_AGENTS,
                conditions=("hit_stand_double_split",),
                decks=(deck,),
                seeds=(1001,),
                transition_budget=1_600,
                eval_episodes=50,
                curve_eval_episodes=20,
                curve_interval=800,
                observation_modes=(mode,),
                protocol_id=SMOKE_PROTOCOL_ID,
            ))
        specs.extend(build_specs(
            agents=REFERENCE_AGENTS,
            conditions=("hit_stand_double_split",),
            decks=("infinite", "finite_6deck"),
            seeds=(1001,),
            transition_budget=1_600,
            eval_episodes=50,
            curve_eval_episodes=20,
            curve_interval=800,
            protocol_id=SMOKE_PROTOCOL_ID,
        ))
        store = CheckpointStore(str(root / "checkpoints"))
        run_experiments(
            specs=specs,
            checkpoint_store=store,
            model_root=str(root / "models"),
            diagnostic_root=str(root / "diagnostics"),
            diagnostic_episodes=20,
            opening_benchmark_root=str(root / "openings"),
            opening_oracle_root=str(oracle_dir),
            dqn_exploration_anneal_decisions=160,
        )
        for spec in specs:
            result, history = store.load(spec)
            assert math.isfinite(result["mean_return"])
            assert result["illegal_action_count"] == 0
            decisions = result["evaluation_transitions"]
            assert sum(result[f"{action}_count"] for action in ("stand", "hit", "double", "split")) == decisions
            for action in ("double", "split"):
                assert 0 <= result[f"{action}_count"] <= result[f"{action}_legal_opportunity_count"] <= decisions
            if spec.agent not in LEARNED_AGENTS:
                assert not history
                continue
            assert result["engine_seed"] == derive_seed(spec.seed, "training_cards")
            assert result["actual_transitions"] >= 1_600
            assert len(history) == 2
            if spec.agent in {"dqn", "ppo"}:
                assert result["actual_transitions"] == 1_600
                filename = f"{spec.agent}_final.zip"
            else:
                filename = f"{spec.agent}_final.json.gz"
            path = root / "models" / spec.key / filename
            assert hashlib.sha256(path.read_bytes()).hexdigest() == result["model_artifact_sha256"]
            if spec.agent not in {"dqn", "ppo"}:
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    artifact = strict_json_loads(handle.read())
                dimension = 11 if spec.observation_mode == "running_count" else 10
                assert all(len(row["state"]) == dimension for row in artifact["states"])
                restored_policy = StaticTabularPolicyAdapter(
                    name=spec.agent,
                    policy={
                        tuple(row["state"]): row["greedy_action"]
                        for row in artifact["states"] if row["greedy_action"] is not None
                    },
                    observe_count=spec.observation_mode == "running_count",
                )
            else:
                model_class = MaskedDQN if spec.agent == "dqn" else MaskablePPO
                restored_policy = SB3BlackjackAgent(
                    name=spec.agent, model=model_class.load(str(path), device="cpu"),
                    rules=get_condition(spec.condition).rules,
                    observe_count=spec.observation_mode == "running_count",
                )
            engine_cls, engine_kwargs = deck_config(spec.deck)
            replayed = evaluate_policy(
                policy=restored_policy, engine_cls=engine_cls,
                rules=get_condition(spec.condition).rules,
                seed=derive_seed(spec.seed, "terminal_evaluation"), episodes=spec.eval_episodes,
                engine_kwargs=engine_kwargs,
                agreement_policy=basic_strategy_policy_for_deck(spec.deck),
            )
            training_defaults = {
                "budget_unit", "requested_budget", "actual_transitions",
                "actual_training_episodes", "budget_overshoot",
            }
            for key, value in replayed.items():
                if key not in training_defaults:
                    assert value == result[key], f"saved-policy replay mismatch: {spec.key}, {key}"
            if spec.observation_mode == "hidden":
                diagnostic = strict_json_loads((root / "diagnostics" / f"{spec.key}.json").read_text())
                verify_decision_diagnostics(diagnostic["summary"], diagnostic["state_cells"])
            if spec.deck == "infinite" and spec.observation_mode == "hidden":
                payload = strict_json_loads((root / "openings" / f"{spec.key}.json").read_text())
                condition_short = CONDITION_NAMES[spec.condition]
                oracle_rows = read_opening_oracle_table(oracle_dir / f"exact_openings_{condition_short.lower()}.json", condition_short)
                verify_opening_benchmark(payload["summary"], payload["state_rows"], oracle_rows)
        assert len(list((root / "diagnostics").glob("*.json"))) == 12
        assert len(list((root / "openings").glob("*.json"))) == 6
        print("passed 18 learned and 6 reference integration tasks, including exact saved-policy evaluation replay; no study results retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serialization-only", action="store_true",
        help="check DQN/PPO saving and reloading without training or exact calculations",
    )
    if parser.parse_args().serialization_only:
        check_neural_serialization()
    else:
        smoke()
