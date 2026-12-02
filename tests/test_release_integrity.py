"""Check that release gates reject malformed and mismatched experiment records."""

from __future__ import annotations

import hashlib
import json
import shutil
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import pytest

from blackjack_rl.agents.deep import PPO_ROLLOUT_SIZE
from blackjack_rl.analysis.study import analyze, verify_analysis_inputs
from blackjack_rl.diagnostics.decisions import evaluate_policy_with_decision_diagnostics
from blackjack_rl.engine.finite_shoe import FiniteDeckEngine
from blackjack_rl.experiments import study
from blackjack_rl.experiments.conditions import PROTOCOL_ID, get_condition
from blackjack_rl.experiments.evaluation import ReferencePolicyAdapter
from blackjack_rl.experiments.learning_curves import _CURVE_METRICS
from blackjack_rl.experiments.primary import (
    CheckpointStore,
    RunSpec,
    _cpu_model,
    strict_json_loads,
)
from blackjack_rl.experiments.reference import (
    basic_strategy_6deck_s17_policy,
    threshold_17_policy,
)
from blackjack_rl.experiments.seeding import derive_seed
from blackjack_rl.experiments.study import (
    _load_task,
    formal_specs,
    run_local,
    run_task,
    verify_prepared_run,
    verify_run,
)


@pytest.mark.parametrize("processor, contents, expected", [
    ("x86_64", "processor: 0\nmodel name : AMD EPYC test CPU\n", "AMD EPYC test CPU"),
    ("generic CPU", "model name: Intel test CPU\n", "Intel test CPU"),
    ("reported CPU", "model name without a separator\n", "reported CPU"),
    ("", "processor: 0\n", "fallback architecture"),
])
def test_cpu_provenance_uses_available_model_name(
    processor: str, contents: str, expected: str,
) -> None:
    with (
        patch("blackjack_rl.experiments.primary.platform.processor", return_value=processor),
        patch("blackjack_rl.experiments.primary.platform.machine", return_value="fallback architecture"),
        patch("blackjack_rl.experiments.primary.Path.read_text", return_value=contents),
    ):
        assert _cpu_model() == expected


@pytest.mark.parametrize("error", [PermissionError("blocked"), FileNotFoundError("absent")])
def test_cpu_provenance_falls_back_when_proc_is_unavailable(error: OSError) -> None:
    with (
        patch("blackjack_rl.experiments.primary.platform.processor", return_value="reported CPU"),
        patch("blackjack_rl.experiments.primary.Path.read_text", side_effect=error),
    ):
        assert _cpu_model() == "reported CPU"


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_checkpoint_reader_rejects_nonfinite_json_numbers(value: str) -> None:
    with pytest.raises(ValueError):
        strict_json_loads('{"return": ' + value + '}')


def _analysis_input_fixture(tmp_path: Path) -> None:
    _write_analysis_identity_fixture(tmp_path)
    export_dir = tmp_path / "exports"
    export_dir.mkdir()
    names = (
        "run_results.csv", "learning_curves.csv", "diagnostic_summary.csv",
        "diagnostic_state_cells.csv", "opening_first_action_summary.csv",
        "opening_first_action_states.csv",
    )
    hashes = {}
    for name in names:
        path = export_dir / name
        path.write_text("column\noriginal\n")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (export_dir / "export_manifest.json").write_text(
        json.dumps({"protocol_id": PROTOCOL_ID, "sha256": hashes})
    )


def test_analysis_rechecks_each_input_digest(tmp_path: Path) -> None:
    _analysis_input_fixture(tmp_path)
    verify_analysis_inputs(tmp_path)
    export_dir = tmp_path / "exports"
    (export_dir / "learning_curves.csv").write_text("column\nchanged\n")
    with pytest.raises(ValueError, match="learning_curves.csv"):
        verify_analysis_inputs(tmp_path)


def _write_analysis_identity_fixture(root: Path) -> None:
    """Freeze real source/software identities without training any policy."""
    protocol = root / "protocol"
    protocol.mkdir()
    (protocol / "opening_oracle").mkdir()
    (protocol / "protocol.json").write_text(json.dumps({
        "protocol_id": PROTOCOL_ID,
        "source_hashes": study.source_hashes(),
        "environment_at_prepare": study.environment_record(),
        "opening_first_action_benchmark": {"files": {}},
    }))


@pytest.mark.parametrize("change, message", [
    ("source", "runtime source differs"),
    ("dependency", "direct dependency versions differ"),
    ("python", "Python version differs"),
    ("oracle", "opening-oracle protocol tables"),
])
def test_analysis_rejects_identity_drift_before_creating_outputs(
    tmp_path: Path, change: str, message: str,
) -> None:
    # This fixture has intact CSV checksums.
    # It does not contain study data.
    _analysis_input_fixture(tmp_path)
    verify_analysis_inputs(tmp_path)
    path = tmp_path / "protocol/protocol.json"
    protocol = json.loads(path.read_text())
    if change == "source":
        protocol["source_hashes"]["src/blackjack_rl/analysis/study.py"] = "wrong frozen hash"
    elif change == "dependency":
        protocol["environment_at_prepare"]["packages"]["numpy"] = "0.0.0"
    elif change == "python":
        protocol["environment_at_prepare"]["python"] = "0.0.0 controlled mismatch"
    else:
        (tmp_path / "protocol/opening_oracle/unexpected.json").write_text("{}")
    path.write_text(json.dumps(protocol))
    with pytest.raises(RuntimeError, match=message):
        analyze(tmp_path)
    assert not (tmp_path / "analysis").exists()


def _prepared_run_identity_fixture(root: Path, monkeypatch):
    """Small oracle stubs exercise preparation, never evaluation or inference."""
    payloads = {f"exact_openings_c{i}.json": b'{"identity_test_only": true}\n' for i in range(1, 4)}
    monkeypatch.setattr(study, "opening_oracle_payloads", lambda: payloads)
    study.prepare_run_directory(root)
    study.verify_source_identity(root)
    return (root / "protocol/protocol.json").read_bytes()


@pytest.mark.parametrize("field", ["platform", "executable", "all_installed_distributions"])
def test_repeated_preparation_accepts_compatible_hosts_and_retains_provenance(
    tmp_path: Path, monkeypatch, field: str,
) -> None:
    original = _prepared_run_identity_fixture(tmp_path, monkeypatch)
    original_manifest = (tmp_path / "protocol/tasks.jsonl").read_bytes()
    current = study.environment_record()
    current[field] = (
        {**current[field], "unrelated_test_tool": "1.0"}
        if field == "all_installed_distributions"
        else f"compatible alternative {field}"
    )
    monkeypatch.setattr(study, "environment_record", lambda: current)
    study.verify_source_identity(tmp_path)
    study.prepare_run_directory(tmp_path)
    assert (tmp_path / "protocol/protocol.json").read_bytes() == original
    assert (tmp_path / "protocol/tasks.jsonl").read_bytes() == original_manifest
    study.verify_source_identity(tmp_path)


@pytest.mark.parametrize("change", ["source", "dependency", "python", "budget"])
def test_repeated_preparation_still_rejects_incompatible_runs(
    tmp_path: Path, monkeypatch, change: str,
) -> None:
    original = _prepared_run_identity_fixture(tmp_path, monkeypatch)
    if change == "source":
        monkeypatch.setattr(study, "source_hashes", lambda: {"changed source": "hash"})
    elif change == "budget":
        monkeypatch.setattr(study, "TRANSITION_BUDGET", study.TRANSITION_BUDGET + 1)
    else:
        current = study.environment_record()
        if change == "dependency":
            current["packages"]["numpy"] = "0.0.0"
        else:
            current["python"] = "0.0.0 controlled mismatch"
        monkeypatch.setattr(study, "environment_record", lambda: current)
    with pytest.raises(RuntimeError):
        study.prepare_run_directory(tmp_path)
    assert (tmp_path / "protocol/protocol.json").read_bytes() == original


def _evaluation_record(episodes: int, *, finite_shoe: bool) -> dict:
    """Structurally consistent artificial records for corruption tests only."""
    row = {
        "eval_episodes": episodes, "evaluation_transitions": episodes,
        "mean_return": -0.01, "total_net_return": -0.01 * episodes,
        "win_rate": 0.49, "push_rate": 0.01, "loss_rate": 0.5,
        "illegal_action_count": 0, "illegal_action_rate": 0.0,
        "fallback_decision_count": 0, "fallback_decision_rate": 0.0,
        "agreement_decisions": episodes, "basic_strategy_agreement_rate": 1.0,
    }
    for action in ("stand", "hit", "double", "split"):
        chosen = episodes if action == "stand" else 0
        legal = episodes if action in {"stand", "hit"} else 0
        row.update({
            f"{action}_count": chosen, f"{action}_rate": chosen / episodes,
            f"{action}_legal_opportunity_count": legal,
            f"{action}_legal_opportunity_rate": legal / episodes,
            f"{action}_use_given_legal_rate": chosen / legal if legal else None,
        })
    for bucket in range(5):
        visits = episodes if finite_shoe and bucket == 2 else 0
        row[f"count_bucket_{bucket}_visits"] = visits
        row[f"count_bucket_{bucket}_rate"] = visits / episodes
    return row


def _completed_task_fixture(tmp_path: Path, spec: RunSpec):
    """Consistent verification records, not training or performance estimates."""
    extension = "zip" if spec.agent in {"dqn", "ppo"} else "json.gz"
    model = tmp_path / "models" / spec.key / f"{spec.agent}_final.{extension}"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"digest fixture")
    context = {
        "protocol_id": spec.protocol_id,
        "experiment": "action_complexity",
        "condition": spec.condition,
        "deck": spec.deck,
        "agent": spec.agent,
        "seed": spec.seed,
        "observation_mode": spec.observation_mode,
    }
    result = {
        **_evaluation_record(spec.eval_episodes, finite_shoe=spec.deck == "finite_6deck"),
        **context,
        "evaluation_seed": derive_seed(spec.seed, "terminal_evaluation"),
        "requested_budget": spec.transition_budget,
        "actual_transitions": spec.transition_budget,
        "budget_overshoot": 0,
        "engine_seed": derive_seed(spec.seed, "training_cards"),
        "algorithm_seed" if spec.agent in {"dqn", "ppo"} else "exploration_seed": derive_seed(spec.seed, f"{spec.agent}_algorithm"),
        "exploration_anneal_decisions": study.DQN_EXPLORATION_ANNEAL_DECISIONS,
        "model_artifact_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "illegal_action_count": 0,
        "training_illegal_action_count": 0,
    }
    if spec.agent in {"dqn", "ppo"}:
        result.update({
            "training_device": "cpu",
            "torch_num_threads": 1,
            "torch_deterministic_algorithms": True,
            "torch_deterministic_warn_only": False,
        })
    if spec.agent == "ppo":
        result["n_steps"] = PPO_ROLLOUT_SIZE
    curve_metrics = _evaluation_record(spec.curve_eval_episodes, finite_shoe=spec.deck == "finite_6deck")
    history = [
        {
            **context,
            **{f"independent_eval_{key}": value for key, value in curve_metrics.items() if key in _CURVE_METRICS},
            "checkpoint_decisions": step,
            "actual_training_decisions": (
                ((step + PPO_ROLLOUT_SIZE - 1) // PPO_ROLLOUT_SIZE) * PPO_ROLLOUT_SIZE
                if spec.agent == "ppo" else step
            ),
            "checkpoint_overshoot": (
                (-step) % PPO_ROLLOUT_SIZE if spec.agent == "ppo" else 0
            ),
            "independent_eval_episodes": spec.curve_eval_episodes,
            "independent_eval_illegal_action_count": 0,
            "independent_eval_mean_return": -0.01,
            "independent_eval_total_net_return": -0.01 * spec.curve_eval_episodes,
            "independent_eval_seed": derive_seed(spec.seed, "learning_curve_evaluation", step),
        }
        for step in range(spec.curve_interval, spec.transition_budget + 1, spec.curve_interval)
    ]
    store = CheckpointStore(str(tmp_path / "checkpoints"))
    store.save(spec, result, history)
    return store, model, result, history


@pytest.mark.parametrize("agent", ["dqn", "ppo"])
@pytest.mark.parametrize("field, replacement", [
    ("training_device", "cuda:0"),
    ("torch_num_threads", 2),
    ("torch_num_threads", True),
    ("torch_deterministic_algorithms", False),
    ("torch_deterministic_algorithms", 1),
    ("torch_deterministic_warn_only", True),
])
def test_completion_gate_requires_the_neural_runtime_settings(
    tmp_path: Path, agent: str, field: str, replacement,
) -> None:
    spec = next(s for s in formal_specs() if s.agent == agent and s.observation_mode == "running_count")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        assert verify_run(tmp_path, task_specs=[spec])["invalid_checkpoints"] == 0
        result[field] = replacement
        store.save(spec, result, history)
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


@pytest.mark.parametrize("field, replacement", [
    ("agent", "q_learning"), ("deck", "infinite"),
    ("condition", "hit_stand_double"), ("seed", 1002),
    ("seed", 1001.0), ("observation_mode", "hidden"),
    ("protocol_id", "wrong_protocol"), ("experiment", "wrong_experiment"),
    ("checkpoint_overshoot", 1), ("checkpoint_overshoot", 0.5),
])
def test_completion_gate_checks_curve_context_and_overshoot(
    tmp_path: Path, field: str, replacement,
) -> None:
    spec = next(s for s in formal_specs() if s.observation_mode == "running_count" and s.agent == "mc")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        assert verify_run(tmp_path, task_specs=[spec])["invalid_checkpoints"] == 0
        history[0][field] = replacement
        store.save(spec, result, history)
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


@pytest.mark.parametrize("in_history", [False, True])
@pytest.mark.parametrize("field, replacement", [
    ("double_count", 0.5), ("double_count", False),
    ("double_legal_opportunity_count", 20_001),
    ("stand_count", 19_999), ("hit_count", 20_001),
    ("double_use_given_legal_rate", 0.1),
    ("stand_use_given_legal_rate", 0.999),
    ("stand_rate", 0.999), ("hit_legal_opportunity_rate", 0.999),
    ("fallback_decision_count", 20_001), ("fallback_decision_rate", 0.5),
    ("agreement_decisions", 20_001), ("basic_strategy_agreement_rate", 1.1),
    ("win_rate", 0.5),
])
def test_completion_gate_recalculates_final_and_curve_evaluation_counts(
    tmp_path: Path, in_history: bool, field: str, replacement,
) -> None:
    spec = next(s for s in formal_specs() if s.observation_mode == "running_count" and s.agent == "mc")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    record = history[0] if in_history else result
    key = f"independent_eval_{field}" if in_history else field
    record[key] = replacement
    store.save(spec, result, history)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


@pytest.mark.parametrize("agent", ["mc", "dqn"])
def test_completion_gate_rejects_curve_counter_sequences(tmp_path: Path, agent: str) -> None:
    spec = next(s for s in formal_specs() if s.observation_mode == "running_count" and s.agent == agent)
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    # Values pass each node's bounds and have matching overshoots,
    # but either go backwards (MC) or violate DQN's exact checkpoint schedule.
    history[0]["actual_training_decisions"] = 30_000
    history[0]["checkpoint_overshoot"] = 20_000
    store.save(spec, result, history)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


@pytest.mark.parametrize("actual", [10_000, 11_199, 11_201, 19_999])
def test_completion_gate_rejects_ppo_checkpoints_outside_rollout_boundaries(
    tmp_path: Path, actual: int,
) -> None:
    spec = next(s for s in formal_specs() if s.agent == "ppo" and s.observation_mode == "running_count")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        assert verify_run(tmp_path, task_specs=[spec])["invalid_checkpoints"] == 0
        history[0]["actual_training_decisions"] = actual
        history[0]["checkpoint_overshoot"] = actual - history[0]["checkpoint_decisions"]
        store.save(spec, result, history)
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


@pytest.mark.parametrize("agent", ["mc", "off_policy_mc", "sarsa", "q_learning"])
@pytest.mark.parametrize("condition, round_bound", [
    ("hit_stand", 20), ("hit_stand_double_split", 83),
])
@pytest.mark.parametrize("in_history", [False, True])
def test_completion_gate_rejects_impossible_tabular_budget_overshoot(
    tmp_path: Path, agent: str, condition: str, round_bound: int, in_history: bool,
) -> None:
    spec = next(s for s in formal_specs() if s.agent == agent and s.condition == condition and s.observation_mode == "running_count")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    if in_history:
        history[0]["actual_training_decisions"] += round_bound
        history[0]["checkpoint_overshoot"] = round_bound
    else:
        result["actual_transitions"] += round_bound
        result["budget_overshoot"] = round_bound
        history[-1]["actual_training_decisions"] += round_bound
        history[-1]["checkpoint_overshoot"] = round_bound
    store.save(spec, result, history)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


@pytest.mark.parametrize("agent", ["mc", "off_policy_mc", "sarsa", "q_learning"])
@pytest.mark.parametrize("condition, overshoot", [
    ("hit_stand", 19), ("hit_stand_double_split", 82),
])
def test_completion_gate_allows_conservative_tabular_round_bound(
    tmp_path: Path, agent: str, condition: str, overshoot: int,
) -> None:
    spec = next(s for s in formal_specs() if s.agent == agent and s.condition == condition and s.observation_mode == "running_count")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    result["actual_transitions"] += overshoot
    result["budget_overshoot"] = overshoot
    for row in (history[0], history[-1]):
        row["actual_training_decisions"] += overshoot
        row["checkpoint_overshoot"] = overshoot
    store.save(spec, result, history)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        assert verify_run(tmp_path, task_specs=[spec])["invalid_checkpoints"] == 0


@pytest.mark.parametrize("agent", ["mc", "off_policy_mc", "sarsa", "q_learning"])
def test_completion_gate_matches_the_last_curve_and_final_training_counts(
    tmp_path: Path, agent: str,
) -> None:
    spec = next(s for s in formal_specs() if s.agent == agent and s.observation_mode == "running_count")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    # A one-decision overshoot is possible,
    # but the last scheduled snapshot must come from the same completed round as the final policy.
    result["actual_transitions"] += 1
    result["budget_overshoot"] = 1
    store.save(spec, result, history)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


@pytest.mark.parametrize("rollout", [None, True, 1_599, 2_048])
def test_completion_gate_requires_the_prescribed_ppo_rollout_size(
    tmp_path: Path, rollout,
) -> None:
    spec = next(s for s in formal_specs() if s.agent == "ppo" and s.observation_mode == "running_count")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    result["n_steps"] = rollout
    store.save(spec, result, history)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


def test_lightweight_setup_check_requires_preparation(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare the run directory"):
        verify_prepared_run(tmp_path)


@pytest.mark.parametrize("tamper", [None, "missing_task", "reordered_tasks", "changed_spec", "boolean_task_id", "changed_budget", "missing_oracles"])
def test_lightweight_setup_check_validates_settings_and_manifest(
    tmp_path: Path, monkeypatch, tamper: str | None,
) -> None:
    _prepared_run_identity_fixture(tmp_path, monkeypatch)
    manifest = tmp_path / "protocol/tasks.jsonl"
    payloads = [json.loads(line) for line in manifest.read_text().splitlines()]
    if tamper == "missing_task":
        payloads.pop()
    elif tamper == "reordered_tasks":
        payloads[0], payloads[1] = payloads[1], payloads[0]
    elif tamper == "changed_spec":
        payloads[0]["spec"]["eval_episodes"] += 1
    elif tamper == "boolean_task_id":
        payloads[0]["task_id"] = False
    elif tamper in {"changed_budget", "missing_oracles"}:
        path = tmp_path / "protocol/protocol.json"
        protocol = json.loads(path.read_text())
        if tamper == "changed_budget":
            protocol["transition_budget_per_learned_run"] += 1
        else:
            protocol["opening_first_action_benchmark"]["files"] = {}
            for path_to_remove in (tmp_path / "protocol/opening_oracle").glob("*.json"):
                path_to_remove.unlink()
        path.write_text(json.dumps(protocol))
    manifest.write_text("".join(json.dumps(row) + "\n" for row in payloads))
    if tamper is None:
        # A setup check must never rebuild the expensive exact opening table.
        monkeypatch.setattr(study, "opening_oracle_payloads", lambda: pytest.fail("recalculated oracle"))
        assert verify_prepared_run(tmp_path) == 1_320
    else:
        with pytest.raises(RuntimeError):
            verify_prepared_run(tmp_path)


def test_completion_gate_rejects_disabled_actions_with_consistent_rates(tmp_path: Path) -> None:
    spec = next(s for s in formal_specs() if s.observation_mode == "running_count" and s.agent == "mc" and s.condition == "hit_stand")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    result["double_legal_opportunity_count"] = 100
    result["double_legal_opportunity_rate"] = 100 / spec.eval_episodes
    result["double_use_given_legal_rate"] = 0.0
    store.save(spec, result, history)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


def test_completion_gate_checks_total_public_count_visits(tmp_path: Path) -> None:
    spec = next(s for s in formal_specs() if s.observation_mode == "running_count" and s.agent == "mc")
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    result["count_bucket_2_visits"] -= 1
    result["count_bucket_2_rate"] = result["count_bucket_2_visits"] / result["evaluation_transitions"]
    store.save(spec, result, history)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


@pytest.mark.parametrize("tamper", ["budget", "card_seed", "curve_seed", "model"])
def test_formal_verification_rejects_task_artifact_mismatch(tmp_path: Path, tamper: str) -> None:
    # Count-observation tabular runs have neither paired diagnostics nor opening files.
    spec = next(
        s for s in formal_specs()
        if s.observation_mode == "running_count" and s.agent == "mc"
    )
    store, model, result, history = _completed_task_fixture(tmp_path, spec)
    with (
        patch("blackjack_rl.experiments.study.formal_specs", return_value=[spec]),
        patch("blackjack_rl.experiments.study.verify_source_identity"),
    ):
        assert verify_run(tmp_path)["invalid_checkpoints"] == 0
        if tamper == "budget":
            result["actual_transitions"] = spec.transition_budget - 1
        elif tamper == "card_seed":
            result["engine_seed"] += 1
        elif tamper == "curve_seed":
            history[0]["independent_eval_seed"] += 1
        elif tamper == "model":
            model.write_bytes(b"changed digest fixture")
        store.save(spec, result, history)
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path)


@pytest.mark.parametrize("field, replacement, in_history", [
    ("actual_transitions", 200_000.5, False),
    ("eval_episodes", 20_000.5, False),
    ("illegal_action_count", 0.5, False),
    ("illegal_action_count", False, False),
    ("training_illegal_action_count", "0", False),
    ("training_illegal_action_count", None, False),
    ("seed", 1001.5, False),
    ("budget_overshoot", 0.5, False),
    ("checkpoint_decisions", 10_000.5, True),
    ("actual_training_decisions", 10_000.5, True),
    ("independent_eval_episodes", 2_000.5, True),
    ("independent_eval_illegal_action_count", False, True),
])
def test_formal_verification_requires_actual_integer_counters(
    tmp_path: Path, field: str, replacement, in_history: bool,
) -> None:
    spec = next(
        s for s in formal_specs()
        if s.observation_mode == "running_count" and s.agent == "mc"
    )
    store, _model, result, history = _completed_task_fixture(tmp_path, spec)
    record = history[0] if in_history else result
    record[field] = replacement
    store.save(spec, result, history)
    with patch("blackjack_rl.experiments.study.verify_source_identity"):
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            verify_run(tmp_path, task_specs=[spec])


def _installed_source_fixture(tmp_path: Path):
    repository = tmp_path / "checkout"
    package = repository / "src/blackjack_rl"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n")
    for name in (
        "pyproject.toml", "requirements.txt", "requirements-dev.txt",
        "slurm/blackjack_array.slurm", "slurm/blackjack_finalize.slurm",
        "slurm/submit_blackjack.sh",
    ):
        path = repository / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"# {name}\n")
    installed = tmp_path / "venv/lib/python3.12/site-packages/blackjack_rl"
    shutil.copytree(package, installed)
    return repository, package, installed


def test_wheel_and_editable_installs_hash_the_same_complete_source(tmp_path: Path, monkeypatch):
    repository, package, installed = _installed_source_fixture(tmp_path)
    monkeypatch.chdir(repository)
    monkeypatch.setattr(study, "REPOSITORY_ROOT", repository)
    monkeypatch.setattr(study, "PACKAGE_ROOT", package)
    editable_hashes = study.source_hashes()
    monkeypatch.setattr(study, "REPOSITORY_ROOT", installed.parents[1])
    monkeypatch.setattr(study, "PACKAGE_ROOT", installed)
    assert study.source_hashes() == editable_hashes
    assert len(editable_hashes) == 7
    assert "slurm/blackjack_array.slurm" in editable_hashes
    assert "requirements.txt" in editable_hashes


def test_installed_package_cannot_use_hashes_of_different_checkout(tmp_path: Path, monkeypatch):
    repository, _package, installed = _installed_source_fixture(tmp_path)
    (installed / "__init__.py").write_text("VALUE = 2\n")
    monkeypatch.chdir(repository)
    monkeypatch.setattr(study, "REPOSITORY_ROOT", installed.parents[1])
    monkeypatch.setattr(study, "PACKAGE_ROOT", installed)
    with pytest.raises(RuntimeError, match="differs from the source checkout"):
        study.source_hashes()


def test_formal_source_hashes_require_scheduler_and_dependency_files(tmp_path: Path, monkeypatch):
    repository, package, _installed = _installed_source_fixture(tmp_path)
    (repository / "slurm/blackjack_array.slurm").unlink()
    monkeypatch.chdir(repository)
    monkeypatch.setattr(study, "REPOSITORY_ROOT", repository)
    monkeypatch.setattr(study, "PACKAGE_ROOT", package)
    with pytest.raises(RuntimeError, match="complete source checkout"):
        study.source_hashes()


def _diagnostic_task_fixture(tmp_path: Path):
    spec = next(
        s for s in formal_specs()
        if s.deck == "finite_6deck" and s.observation_mode == "hidden"
        and s.agent == "mc" and s.condition == "hit_stand_double_split"
    )
    store, model, _result, _history = _completed_task_fixture(tmp_path, spec)
    context = {key: getattr(spec, key) for key in (
        "protocol_id", "condition", "deck", "agent", "seed", "observation_mode",
    )}
    diagnostic = evaluate_policy_with_decision_diagnostics(
        policy=ReferencePolicyAdapter("mc", threshold_17_policy),
        engine_cls=FiniteDeckEngine, rules=get_condition(spec.condition).rules,
        seed=derive_seed(spec.seed, "mechanism_diagnostic"), episodes=50,
        reference_policy=basic_strategy_6deck_s17_policy,
    )
    payload = {
        "context": context, "summary": {**context, **diagnostic.summary},
        "state_cells": [{**context, **cell} for cell in diagnostic.state_cells],
    }
    path = tmp_path / "diagnostics" / f"{spec.key}.json"
    path.parent.mkdir()
    path.write_text(json.dumps(payload))
    return spec, store, model, path, payload


@pytest.mark.parametrize("tamper", [
    "agreement_rate", "paired_payoff_difference_per_round",
    "paired_payoff_difference_per_decision", "paired_payoff_difference_per_disagreement",
    "paired_payoff_difference_square_sum", "positive_difference_rate",
    "negative_difference_rate", "summary_context", "diagnostic_seed",
    "fractional_visits", "boolean_visits", "cell_mean", "cell_round_contribution",
    "counterfactual_pairs", "counterfactual_payout", "duplicate_cell",
])
def test_formal_verification_recalculates_diagnostics(tmp_path: Path, tamper: str) -> None:
    spec, _store, _model, path, original = _diagnostic_task_fixture(tmp_path)
    with (
        patch("blackjack_rl.experiments.study.verify_source_identity"),
        patch("blackjack_rl.experiments.study.DIAGNOSTIC_EPISODES", 50),
    ):
        assert verify_run(tmp_path, task_specs=[spec])["invalid_diagnostics"] == 0
        payload = deepcopy(original)
        summary, cell = payload["summary"], payload["state_cells"][0]
        if tamper == "summary_context":
            summary["agent"] = "q_learning"
        elif tamper == "diagnostic_seed":
            summary["diagnostic_seed"] += 1
        elif tamper == "fractional_visits":
            cell["visits"] += 0.5
        elif tamper == "boolean_visits":
            cell["visits"] = True
        elif tamper == "cell_mean":
            cell["paired_payoff_difference_mean_per_visit"] += 0.123
        elif tamper == "cell_round_contribution":
            cell["paired_payoff_difference_contribution_per_round"] += 0.123
        elif tamper == "counterfactual_pairs":
            cell["counterfactual_pairs"] += 1
        elif tamper == "counterfactual_payout":
            cell["counterfactual_reference_payout_sum"] += 1
        elif tamper == "duplicate_cell":
            payload["state_cells"].append(deepcopy(cell))
            summary["state_cell_count"] += 1
        else:
            summary[tamper] += 0.123
        path.write_text(json.dumps(payload))
        with pytest.raises(RuntimeError, match="1 diagnostics"):
            verify_run(tmp_path, task_specs=[spec])


@pytest.mark.parametrize("tamper", ["checkpoint", "model", "missing_diagnostic", "diagnostic"])
def test_resume_rejects_corrupt_or_missing_artifacts(tmp_path: Path, tamper: str) -> None:
    spec, store, model, diagnostic, payload = _diagnostic_task_fixture(tmp_path)
    if tamper == "checkpoint":
        Path(store.path_for(spec)).write_text("{invalid JSON")
    elif tamper == "model":
        model.write_bytes(b"changed model")
    elif tamper == "missing_diagnostic":
        diagnostic.unlink()
    else:
        payload["summary"]["agreement_rate"] += 0.123
        diagnostic.write_text(json.dumps(payload))
    with (
        patch("blackjack_rl.experiments.study.verify_source_identity"),
        patch("blackjack_rl.experiments.study._load_task", return_value=spec),
        patch("blackjack_rl.experiments.study.DIAGNOSTIC_EPISODES", 50),
        patch("blackjack_rl.experiments.study.run_experiments") as train,
    ):
        with pytest.raises(RuntimeError, match="incomplete run"):
            run_task(tmp_path, 0)
        train.assert_not_called()


def test_resume_accepts_complete_verified_artifacts_without_retraining(tmp_path: Path) -> None:
    spec, _store, _model, _diagnostic, _payload = _diagnostic_task_fixture(tmp_path)
    with (
        patch("blackjack_rl.experiments.study.verify_source_identity"),
        patch("blackjack_rl.experiments.study._load_task", return_value=spec),
        patch("blackjack_rl.experiments.study.DIAGNOSTIC_EPISODES", 50),
        patch("blackjack_rl.experiments.primary.train_adapter") as train,
    ):
        assert run_task(tmp_path, 0) == spec.key
        train.assert_not_called()


def test_runner_verifies_new_artifacts_before_reporting_success(tmp_path: Path) -> None:
    spec, store, _model, _diagnostic, _payload = _diagnostic_task_fixture(tmp_path)
    checkpoint = Path(store.path_for(spec))
    checkpoint.unlink()

    def broken_completion(**kwargs):
        del kwargs
        checkpoint.write_text("{invalid JSON")

    with (
        patch("blackjack_rl.experiments.study.verify_source_identity"),
        patch("blackjack_rl.experiments.study._load_task", return_value=spec),
        patch("blackjack_rl.experiments.study.DIAGNOSTIC_EPISODES", 50),
        patch("blackjack_rl.experiments.study.run_experiments", side_effect=broken_completion) as train,
    ):
        with pytest.raises(RuntimeError, match="1 checkpoints"):
            run_task(tmp_path, 0)
        train.assert_called_once()


def test_task_loader_rejects_self_consistent_changes_to_formal_grid(tmp_path: Path) -> None:
    spec = formal_specs()[0]
    path = tmp_path / "protocol" / "tasks.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps({"task_id": 0, "run_key": spec.key, "spec": asdict(spec)}) + "\n")
    assert _load_task(tmp_path, 0) == spec
    modified = replace(spec, eval_episodes=spec.eval_episodes + 1)
    path.write_text(json.dumps({"task_id": 0, "run_key": modified.key, "spec": asdict(modified)}) + "\n")
    with pytest.raises(RuntimeError, match="prespecified formal grid"):
        _load_task(tmp_path, 0)


@pytest.mark.parametrize("task_id", [-1, 1320, 0.5, True])
def test_task_loader_rejects_invalid_task_ids(tmp_path: Path, task_id) -> None:
    with pytest.raises(IndexError, match="outside the formal manifest"):
        _load_task(tmp_path, task_id)


def test_parallel_runner_rejects_duplicate_task_ids_before_launch(tmp_path: Path) -> None:
    with patch("blackjack_rl.experiments.study.ProcessPoolExecutor") as pool:
        with pytest.raises(ValueError, match="unique"):
            run_local(tmp_path, workers=2, task_ids=[0, 0])
        pool.assert_not_called()
