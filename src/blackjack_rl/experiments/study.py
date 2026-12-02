"""Formal study manifest, local runner, Slurm task entry point, and exporter."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from blackjack_rl.agents.deep import PPO_ROLLOUT_SIZE
from blackjack_rl.diagnostics.decisions import (
    DIAGNOSTIC_PROTOCOL_ID,
    verify_decision_diagnostics,
)
from blackjack_rl.diagnostics.opening import verify_opening_benchmark
from blackjack_rl.experiments.conditions import (
    ANALYSIS_ID,
    DECKS,
    PRIMARY_CONDITIONS,
    PROTOCOL_ID,
    RUN_SEEDS,
)
from blackjack_rl.experiments.evaluation import verify_evaluation_metrics
from blackjack_rl.experiments.learning_curves import (
    FROZEN_CURVE_EVAL_EPISODES,
    FROZEN_CURVE_INTERVAL,
)
from blackjack_rl.experiments.primary import (
    ALL_AGENTS,
    LEARNED_AGENTS,
    CheckpointStore,
    RunSpec,
    _write_rows,
    build_specs,
    run_experiments,
    strict_json_loads,
)
from blackjack_rl.experiments.seeding import (
    RANDOM_STREAM_NAMESPACE,
    SEED_SCHEME_ID,
    assert_unique_derived_seeds,
    derive_seed,
)
from blackjack_rl.validation.opening_oracle import (
    CONDITION_NAMES,
    EXPECTED_STATE_COUNTS,
    opening_oracle_payloads,
    read_opening_oracle_table,
    write_opening_oracle_tables,
)

TRANSITION_BUDGET = 200_000
EVAL_EPISODES = 20_000
DIAGNOSTIC_EPISODES = 5_000
DQN_EXPLORATION_ANNEAL_DECISIONS = 20_000
PROTOCOL_RECORD_FORMAT = "blackjack_study_protocol"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def formal_component_seed_record() -> dict[str, Any]:
    """Validate and summarize every distinct named component seed."""

    requests: list[tuple[int, str, int | None]] = []
    for seed in RUN_SEEDS:
        requests.extend(
            [
                (seed, "training_cards", None),
                (seed, "terminal_evaluation", None),
                (seed, "mechanism_diagnostic", None),
                (seed, "opening_engine", None),
                (seed, "opening_benchmark_policy", None),
            ]
        )
        requests.extend((seed, f"{agent}_algorithm", None) for agent in LEARNED_AGENTS)
        terminal_seed = derive_seed(seed, "terminal_evaluation")
        requests.extend(
            [
                (terminal_seed, "evaluation_policy", None),
                (terminal_seed, "evaluation_reference", None),
            ]
        )
        diagnostic_seed = derive_seed(seed, "mechanism_diagnostic")
        requests.extend(
            [
                (diagnostic_seed, "diagnostic_policy", None),
                (diagnostic_seed, "diagnostic_reference", None),
                (diagnostic_seed, "diagnostic_branches", None),
            ]
        )
        for checkpoint in range(
            FROZEN_CURVE_INTERVAL,
            TRANSITION_BUDGET + 1,
            FROZEN_CURVE_INTERVAL,
        ):
            requests.append((seed, "learning_curve_evaluation", checkpoint))
            checkpoint_seed = derive_seed(
                seed,
                "learning_curve_evaluation",
                checkpoint,
            )
            requests.extend(
                [
                    (checkpoint_seed, "evaluation_policy", None),
                    (checkpoint_seed, "evaluation_reference", None),
                ]
            )
    manifest = assert_unique_derived_seeds(requests)
    serialized = [
        {
            "base_seed": request[0],
            "stream": request[1],
            "index": request[2],
            "derived_seed": value,
        }
        for request, value in sorted(
            manifest.items(),
            key=lambda item: (
                item[0][0],
                item[0][1],
                -1 if item[0][2] is None else item[0][2],
            ),
        )
    ]
    payload = json.dumps(serialized, sort_keys=True, separators=(",", ":")).encode()
    return {
        "scheme": SEED_SCHEME_ID,
        "namespace": RANDOM_STREAM_NAMESPACE,
        "description": (
            "deterministic component seeds derived from the public seed, "
            "a descriptive stream name, and an optional checkpoint index"
        ),
        "unique_component_seed_count": len(serialized),
        "component_seed_manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "unintended_collisions": 0,
    }


def formal_specs() -> list[RunSpec]:
    """Return the complete, prespecified 1,320-task experiment grid."""

    hidden = build_specs(
        agents=ALL_AGENTS,
        conditions=tuple(PRIMARY_CONDITIONS),
        decks=DECKS,
        seeds=RUN_SEEDS,
        transition_budget=TRANSITION_BUDGET,
        eval_episodes=EVAL_EPISODES,
        curve_eval_episodes=FROZEN_CURVE_EVAL_EPISODES,
        curve_interval=FROZEN_CURVE_INTERVAL,
        observation_modes=("hidden",),
    )
    running_count = build_specs(
        agents=LEARNED_AGENTS,
        conditions=("hit_stand", "hit_stand_double_split"),
        decks=("finite_6deck",),
        seeds=RUN_SEEDS,
        transition_budget=TRANSITION_BUDGET,
        eval_episodes=EVAL_EPISODES,
        curve_eval_episodes=FROZEN_CURVE_EVAL_EPISODES,
        curve_interval=FROZEN_CURVE_INTERVAL,
        observation_modes=("running_count",),
    )
    specs = [*hidden, *running_count]
    keys = [spec.key for spec in specs]
    if len(keys) != len(set(keys)):
        raise RuntimeError("formal experiment grid contains duplicate run keys")
    return specs


def source_hashes() -> dict[str, str]:
    """Hash the executed package and its complete source checkout.

    Non-editable installations must be invoked from the checkout or one
    of its subdirectories. Canonical keys remain the same for either
    install method. An installed wheel cannot borrow hashes
    from different source.
    """

    dependency_files = ("pyproject.toml", "requirements.txt", "requirements-dev.txt")
    scheduler_files = (
        "slurm/blackjack_array.slurm", "slurm/blackjack_finalize.slurm",
        "slurm/submit_blackjack.sh",
    )
    candidates = dict.fromkeys((REPOSITORY_ROOT, Path.cwd(), *Path.cwd().parents))
    repository = next((
        root for root in candidates
        if (root / "src/blackjack_rl").is_dir()
        and all((root / name).is_file() for name in (*dependency_files, *scheduler_files))
    ), None)
    if repository is None:
        raise RuntimeError(
            "formal execution requires a complete source checkout, including "
            "the dependency specifications and all three Slurm scripts; "
            "run this command from the repository root"
        )
    runtime_hashes = {
        path.relative_to(PACKAGE_ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
    }
    checkout_package = repository / "src/blackjack_rl"
    checkout_hashes = {
        path.relative_to(checkout_package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(checkout_package.rglob("*.py"))
    }
    if runtime_hashes != checkout_hashes:
        raise RuntimeError("installed package differs from the source checkout")
    paths = sorted({
        *(repository / name for name in dependency_files),
        *(path for path in (repository / "slurm").glob("*") if path.is_file()),
    })
    return {
        **{f"src/blackjack_rl/{name}": digest for name, digest in runtime_hashes.items()},
        **{
            path.relative_to(repository).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        },
    }


def environment_record() -> dict[str, Any]:
    packages = (
        "numpy",
        "scipy",
        "gymnasium",
        "stable-baselines3",
        "sb3-contrib",
        "torch",
        "matplotlib",
    )
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    installed = sorted(
        {
            distribution.metadata["Name"]: distribution.version
            for distribution in importlib.metadata.distributions()
            if distribution.metadata.get("Name")
        }.items(),
        key=lambda item: item[0].lower(),
    )
    return {
        "python": f"{platform.python_version()} ({platform.python_build()[0]}) [{platform.python_compiler()}]",
        "python_build_sha256": hashlib.sha256(sys.version.encode("utf-8")).hexdigest(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "packages": versions,
        "all_installed_distributions": dict(installed),
    }


def protocol_record(
    specs: Sequence[RunSpec],
    *,
    opening_oracle_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    hidden_count = sum(spec.observation_mode == "hidden" for spec in specs)
    count_count = len(specs) - hidden_count
    return {
        "record_format": PROTOCOL_RECORD_FORMAT,
        "protocol_id": PROTOCOL_ID,
        "analysis_id": ANALYSIS_ID,
        "inferential_unit": "complete training and evaluation seed",
        "primary_seed_set": list(RUN_SEEDS),
        "transition_budget_per_learned_run": TRANSITION_BUDGET,
        "terminal_evaluation_rounds": EVAL_EPISODES,
        "diagnostic_rounds_per_hidden_learned_run": DIAGNOSTIC_EPISODES,
        "decision_diagnostics": {
            "protocol_id": DIAGNOSTIC_PROTOCOL_ID,
            "payoff_difference": "basic-action branch minus learned-action branch",
            "continuation": "basic strategy in both copied rounds",
            "round_denominator": "all dealt diagnostic rounds",
            "observation_mode": "hidden",
            "finite_shoe_scope": "current round only; not the complete-policy return gap",
        },
        "opening_first_action_benchmark": {
            "scope": "infinite-deck learned policies with the base observation",
            "continuation": "exact optimal continuation after the first action",
            "files": dict(opening_oracle_sha256 or {}),
        },
        "learning_curve_interval": FROZEN_CURVE_INTERVAL,
        "learning_curve_evaluation_rounds": FROZEN_CURVE_EVAL_EPISODES,
        "dqn_exploration_anneal_decisions": DQN_EXPLORATION_ANNEAL_DECISIONS,
        "ppo_rollout_decisions": PPO_ROLLOUT_SIZE,
        "neural_execution": {
            "device": "cpu",
            "torch_num_threads": 1,
            "deterministic_algorithms": True,
            "deterministic_warn_only": False,
        },
        "random_streams": formal_component_seed_record(),
        "capital_gamma_definition": (
            "(basic_C3 - basic_C1) - (learner_C3 - learner_C1)"
        ),
        "running_count_feature": {
            "system": "Hi-Lo public running count",
            "bins": ["<=-6", "-5..-2", "-1..1", "2..5", ">=6"],
            "same_information_for_all_algorithms": True,
        },
        "task_count": len(specs),
        "hidden_task_count": hidden_count,
        "running_count_task_count": count_count,
        "learned_task_count": sum(spec.agent in LEARNED_AGENTS for spec in specs),
        "reference_task_count": sum(spec.agent not in LEARNED_AGENTS for spec in specs),
        "source_hashes": source_hashes(),
        "environment_at_prepare": environment_record(),
    }


def _strict_json_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.pending-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _verify_environment_identity(
    prepared_environment: dict[str, Any], current_environment: dict[str, Any],
) -> None:
    """Require the pinned dependencies and Python version on every host."""
    if current_environment["packages"] != prepared_environment.get("packages"):
        raise RuntimeError("direct dependency versions differ from the prepared run")
    prepared_python = str(prepared_environment.get("python", "")).split()
    if not prepared_python or current_environment["python"].split()[0] != prepared_python[0]:
        raise RuntimeError("Python version differs from the prepared run")


def prepare_run_directory(run_dir: Path, *, replace: bool = False) -> Path:
    if replace and any(
        any((run_dir / name).iterdir())
        for name in ("checkpoints", "models", "diagnostics", "opening_benchmarks")
        if (run_dir / name).exists()
    ):
        raise RuntimeError(
            "--replace is only allowed before task artifacts exist; "
            "prepare a new run directory for changed source or settings"
        )
    specs = formal_specs()
    oracle_payloads = opening_oracle_payloads()
    oracle_hashes = {
        filename: hashlib.sha256(data).hexdigest()
        for filename, data in oracle_payloads.items()
    }
    protocol = protocol_record(specs, opening_oracle_sha256=oracle_hashes)
    protocol_path = run_dir / "protocol" / "protocol.json"
    if protocol_path.exists() and not replace:
        existing = strict_json_loads(protocol_path.read_text(encoding="utf-8"))
        existing_settings = {key: value for key, value in existing.items() if key != "environment_at_prepare"}
        current_settings = {key: value for key, value in protocol.items() if key != "environment_at_prepare"}
        if existing_settings != current_settings:
            raise RuntimeError(
                "run directory was prepared from different source or settings; "
                "use a new directory or pass --replace before any formal jobs"
            )
        _verify_environment_identity(
            existing["environment_at_prepare"], protocol["environment_at_prepare"],
        )
        # Host details and executable aliases can differ across cluster nodes.
        # Preserve the original preparation provenance.
        # Each task separately records the host and software that actually execute it.
        protocol = existing
    for name in (
        "checkpoints",
        "models",
        "diagnostics",
        "opening_benchmarks",
        "exports",
        "analysis/tables",
        "analysis/figures",
        "logs",
        "protocol",
        "protocol/opening_oracle",
    ):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    _strict_json_dump(protocol, protocol_path)
    written_oracle_hashes = write_opening_oracle_tables(
        run_dir / "protocol" / "opening_oracle",
        payloads=oracle_payloads,
    )
    if written_oracle_hashes != oracle_hashes:
        raise RuntimeError("opening-oracle files changed while being written")
    manifest_path = run_dir / "protocol" / "tasks.jsonl"
    temporary = manifest_path.with_name(f".{manifest_path.name}.pending-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for task_id, spec in enumerate(specs):
            payload = {
                "task_id": task_id,
                "run_key": spec.key,
                "spec": asdict(spec),
            }
            handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, manifest_path)

    csv_path = run_dir / "protocol" / "tasks.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "task_id",
            "run_key",
            *asdict(specs[0]).keys(),
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for task_id, spec in enumerate(specs):
            writer.writerow(
                {
                    "task_id": task_id,
                    "run_key": spec.key,
                    **asdict(spec),
                }
            )
    return manifest_path


def _load_task(run_dir: Path, task_id: int) -> RunSpec:
    specs = formal_specs()
    if isinstance(task_id, bool) or not isinstance(task_id, int) or not 0 <= task_id < len(specs):
        raise IndexError(f"task_id {task_id} is outside the formal manifest")
    manifest = run_dir / "protocol" / "tasks.jsonl"
    if not manifest.exists():
        raise FileNotFoundError("prepare the run directory before launching tasks")
    with manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            if line_number == task_id:
                payload = strict_json_loads(line)
                if type(payload["task_id"]) is not int or payload["task_id"] != task_id:
                    raise RuntimeError("task manifest line and task_id disagree")
                spec = RunSpec(**payload["spec"])
                if spec.key != payload["run_key"]:
                    raise RuntimeError("task manifest run-key checksum failed")
                if spec != specs[task_id] or spec.key != specs[task_id].key:
                    raise RuntimeError("task manifest differs from the prespecified formal grid")
                return spec
    raise IndexError(f"task_id {task_id} is outside the formal manifest")


def verify_source_identity(run_dir: Path) -> None:
    protocol = strict_json_loads(
        (run_dir / "protocol" / "protocol.json").read_text(encoding="utf-8")
    )
    if protocol["protocol_id"] != PROTOCOL_ID:
        raise RuntimeError("protocol identifier does not match the installed code")
    if protocol["source_hashes"] != source_hashes():
        raise RuntimeError(
            "runtime source differs from the source frozen during prepare"
        )
    current_environment = environment_record()
    prepared_environment = protocol["environment_at_prepare"]
    _verify_environment_identity(prepared_environment, current_environment)
    oracle_dir = run_dir / "protocol" / "opening_oracle"
    actual_oracle_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(oracle_dir.glob("*.json"))
    }
    expected_oracle_hashes = protocol["opening_first_action_benchmark"]["files"]
    if actual_oracle_hashes != expected_oracle_hashes:
        raise RuntimeError("opening-oracle protocol tables are missing or changed")


def verify_prepared_run(run_dir: Path) -> int:
    """Check the frozen setup without running the study.

    This does not train policies, recalculate exact values, or read fitted
    models and completed-task diagnostics.

    This lightweight check is suitable before scheduler submission. Full
    result verification remains the responsibility of verify_run().
    """
    protocol_path = run_dir / "protocol" / "protocol.json"
    if not protocol_path.is_file():
        raise FileNotFoundError(
            "prepare the run directory on a compute node before submission"
        )
    verify_source_identity(run_dir)
    protocol = strict_json_loads(protocol_path.read_text(encoding="utf-8"))
    oracle_names = {f"exact_openings_{name.lower()}.json" for name in CONDITION_NAMES.values()}
    if set(protocol["opening_first_action_benchmark"]["files"]) != oracle_names:
        raise RuntimeError("prepared setup does not contain all three opening-oracle tables")
    specs = formal_specs()
    expected_protocol = protocol_record(
        specs,
        opening_oracle_sha256=protocol["opening_first_action_benchmark"]["files"],
    )
    protocol.pop("environment_at_prepare")
    expected_protocol.pop("environment_at_prepare")
    if protocol != expected_protocol:
        raise RuntimeError("prepared protocol differs from the formal study settings")
    manifest = run_dir / "protocol" / "tasks.jsonl"
    payloads = [
        strict_json_loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
    ]
    if len(payloads) != len(specs):
        raise RuntimeError("prepared task manifest has the wrong number of tasks")
    for task_id, (payload, spec) in enumerate(zip(payloads, specs, strict=True)):
        expected = {"task_id": task_id, "run_key": spec.key, "spec": asdict(spec)}
        if (
            payload != expected
            or type(payload["task_id"]) is not int
            or RunSpec(**payload["spec"]).key != spec.key
        ):
            raise RuntimeError(f"prepared manifest differs at task {task_id}")
    return len(specs)


def run_task(run_dir: Path, task_id: int) -> str:
    verify_source_identity(run_dir)
    spec = _load_task(run_dir, task_id)
    store = CheckpointStore(str(run_dir / "checkpoints"))
    if store.contains(spec):
        # A filename alone does not establish successful completion.
        # Validate its model and diagnostic sidecars before skipping a resumed task.
        verify_run(run_dir, task_specs=[spec])
    run_experiments(
        specs=[spec],
        checkpoint_store=store,
        model_root=str(run_dir / "models"),
        diagnostic_root=str(run_dir / "diagnostics"),
        diagnostic_episodes=DIAGNOSTIC_EPISODES,
        opening_benchmark_root=str(run_dir / "opening_benchmarks"),
        opening_oracle_root=str(run_dir / "protocol" / "opening_oracle"),
        dqn_exploration_anneal_decisions=(DQN_EXPLORATION_ANNEAL_DECISIONS),
    )
    verify_run(run_dir, task_specs=[spec])
    return spec.key


def _worker(payload: tuple[str, int]) -> str:
    run_dir, task_id = payload
    return run_task(Path(run_dir), task_id)


def run_local(run_dir: Path, workers: int, task_ids: Iterable[int]) -> None:
    if workers <= 0:
        raise ValueError("workers must be positive")
    ids = list(task_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("task_ids must be unique to avoid concurrent writes to one task")
    if workers == 1:
        for task_id in ids:
            run_task(run_dir, task_id)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_worker, (str(run_dir), task_id)): task_id for task_id in ids
        }
        for future in as_completed(futures):
            task_id = futures[future]
            key = future.result()
            print(f"completed task_id={task_id} run_key={key}", flush=True)


def _read_diagnostics(
    paths: Iterable[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    for path in sorted(paths):
        payload = strict_json_loads(path.read_text(encoding="utf-8"))
        summaries.append(payload["summary"])
        cells.extend(payload["state_cells"])
    return summaries, cells


def _read_opening_benchmarks(
    paths: Iterable[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []
    for path in sorted(paths):
        payload = strict_json_loads(path.read_text(encoding="utf-8"))
        summaries.append(payload["summary"])
        states.extend(payload["state_rows"])
    return summaries, states


def _nonnegative_integer(record: dict[str, Any], name: str) -> int:
    """Require JSON integer counters and seeds without truncating floats."""
    value = record.get(name)
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def verify_run(
    run_dir: Path, *, require_complete: bool = True,
    task_specs: Sequence[RunSpec] | None = None,
) -> dict[str, int]:
    """Verify all formal artifacts, or a runner's single task before reuse."""
    verify_source_identity(run_dir)
    specs = list(task_specs) if task_specs is not None else formal_specs()
    store = CheckpointStore(str(run_dir / "checkpoints"))
    completed = [spec for spec in specs if store.contains(spec)]
    missing = [spec.key for spec in specs if not store.contains(spec)]
    diagnostic_expected = [
        spec
        for spec in specs
        if spec.agent in LEARNED_AGENTS and spec.observation_mode == "hidden"
    ]
    diagnostic_missing = [
        spec.key
        for spec in diagnostic_expected
        if not (run_dir / "diagnostics" / f"{spec.key}.json").exists()
    ]
    opening_expected = [
        spec
        for spec in specs
        if spec.agent in LEARNED_AGENTS
        and spec.observation_mode == "hidden"
        and spec.deck == "infinite"
    ]
    opening_missing = [
        spec.key
        for spec in opening_expected
        if not (run_dir / "opening_benchmarks" / f"{spec.key}.json").exists()
    ]
    learned_completed = [spec for spec in completed if spec.agent in LEARNED_AGENTS]
    model_missing = [
        spec.key
        for spec in learned_completed
        if not (run_dir / "models" / spec.key).exists()
        or not any((run_dir / "models" / spec.key).iterdir())
    ]
    invalid_checkpoints: list[str] = []
    for spec in completed:
        try:
            result, history = store.load(spec)
            expected_context = {
                "protocol_id": spec.protocol_id,
                "condition": spec.condition, "deck": spec.deck,
                "agent": spec.agent, "seed": spec.seed,
                "observation_mode": spec.observation_mode,
                "experiment": "action_complexity",
            }
            if any(result.get(key) != value for key, value in expected_context.items()):
                raise ValueError("final evaluation context mismatch")
            rules = PRIMARY_CONDITIONS[spec.condition].rules
            allowed_actions = {"stand", "hit"}
            if rules.allow_double:
                allowed_actions.add("double")
            if rules.allow_split:
                allowed_actions.add("split")
            verify_evaluation_metrics(
                result, allowed_actions=allowed_actions,
                count_buckets_expected=spec.deck == "finite_6deck",
            )
            if _nonnegative_integer(result, "seed") != spec.seed:
                raise ValueError("seed mismatch")
            if _nonnegative_integer(result, "eval_episodes") != spec.eval_episodes:
                raise ValueError("final evaluation round count mismatch")
            if _nonnegative_integer(result, "evaluation_seed") != derive_seed(spec.seed, "terminal_evaluation"):
                raise ValueError("final evaluation seed mismatch")
            actual = _nonnegative_integer(result, "actual_transitions")
            # A two-card hand permits at most 20 decisions:
            # every card has value at least one, and a 22nd card must bust the hand.
            # There are at most max_splits + 1 final hands and max_splits split decisions.
            # This is a conservative bound, not a training target.
            split_limit = rules.max_splits if rules.allow_split else 0
            round_decision_bound = 20 * (split_limit + 1) + split_limit
            if spec.agent in LEARNED_AGENTS:
                if _nonnegative_integer(result, "requested_budget") != spec.transition_budget:
                    raise ValueError("requested training budget mismatch")
                if actual < spec.transition_budget:
                    raise ValueError("training did not reach the requested budget")
                if spec.agent in {"dqn", "ppo"} and actual != spec.transition_budget:
                    raise ValueError("deep training did not stop at the exact budget")
                if (
                    spec.agent not in {"dqn", "ppo"}
                    and actual - spec.transition_budget >= round_decision_bound
                ):
                    raise ValueError("tabular budget overshoot exceeds a completed round")
                if spec.agent in {"dqn", "ppo"}:
                    if (
                        result.get("training_device") != "cpu"
                        or result.get("torch_deterministic_algorithms") is not True
                        or result.get("torch_deterministic_warn_only") is not False
                        or type(result.get("torch_num_threads")) is not int
                        or result["torch_num_threads"] != 1
                    ):
                        raise ValueError("neural execution settings differ from the protocol")
                if spec.agent == "ppo" and _nonnegative_integer(result, "n_steps") != PPO_ROLLOUT_SIZE:
                    raise ValueError("PPO rollout size differs from the protocol")
                if _nonnegative_integer(result, "engine_seed") != derive_seed(spec.seed, "training_cards"):
                    raise ValueError("training card seed mismatch")
                random_seed_key = "algorithm_seed" if spec.agent in {"dqn", "ppo"} else "exploration_seed"
                if _nonnegative_integer(result, random_seed_key) != derive_seed(spec.seed, f"{spec.agent}_algorithm"):
                    raise ValueError("algorithm random seed mismatch")
                if _nonnegative_integer(result, "budget_overshoot") != actual - spec.transition_budget:
                    raise ValueError("training budget overshoot mismatch")
                filename = (
                    f"{spec.agent}_final.zip"
                    if spec.agent in {"dqn", "ppo"}
                    else f"{spec.agent}_final.json.gz"
                )
                model_path = run_dir / "models" / spec.key / filename
                model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
                if model_hash != result.get("model_artifact_sha256"):
                    raise ValueError("saved fitted model differs from the task checkpoint")
            expected_history = (
                spec.transition_budget // spec.curve_interval
                if spec.agent in LEARNED_AGENTS
                else 0
            )
            if len(history) != expected_history:
                raise ValueError(
                    f"expected {expected_history} learning-curve rows, got {len(history)}"
                )
            expected_nodes = [
                spec.curve_interval * index for index in range(1, expected_history + 1)
            ]
            if [_nonnegative_integer(row, "checkpoint_decisions") for row in history] != expected_nodes:
                raise ValueError("learning-curve checkpoints are missing or duplicated")
            previous_actual_node = 0
            for row in history:
                if any(row.get(key) != value for key, value in expected_context.items()):
                    raise ValueError("learning-curve context mismatch")
                if _nonnegative_integer(row, "seed") != spec.seed:
                    raise ValueError("learning-curve public seed mismatch")
                verify_evaluation_metrics(
                    row, prefix="independent_eval_", episodes_field="episodes",
                    allowed_actions=allowed_actions,
                )
                if _nonnegative_integer(row, "independent_eval_episodes") != spec.curve_eval_episodes:
                    raise ValueError("learning-curve evaluation round count mismatch")
                if _nonnegative_integer(row, "independent_eval_illegal_action_count") != 0:
                    raise ValueError("learning-curve evaluation contains an illegal action")
                planned = _nonnegative_integer(row, "checkpoint_decisions")
                actual_node = _nonnegative_integer(row, "actual_training_decisions")
                if actual_node < planned or actual_node > actual or actual_node < previous_actual_node:
                    raise ValueError("learning-curve decision count is inconsistent")
                if _nonnegative_integer(row, "checkpoint_overshoot") != actual_node - planned:
                    raise ValueError("learning-curve overshoot mismatch")
                if spec.agent == "dqn" and actual_node != planned:
                    raise ValueError("DQN curve checkpoint did not stop at the planned decision")
                if (
                    spec.agent not in {"dqn", "ppo"}
                    and actual_node - planned >= round_decision_bound
                ):
                    raise ValueError("tabular curve checkpoint overshoot exceeds a completed round")
                if spec.agent == "ppo":
                    expected_actual = (
                        (planned + PPO_ROLLOUT_SIZE - 1) // PPO_ROLLOUT_SIZE
                    ) * PPO_ROLLOUT_SIZE
                    if actual_node != expected_actual:
                        raise ValueError("PPO curve checkpoint is not at the prescribed rollout boundary")
                previous_actual_node = actual_node
                if _nonnegative_integer(row, "independent_eval_seed") != derive_seed(
                    spec.seed, "learning_curve_evaluation", planned
                ):
                    raise ValueError("learning-curve seed mismatch")
            if (
                history and expected_nodes[-1] == spec.transition_budget
                and previous_actual_node != actual
            ):
                raise ValueError("final curve checkpoint differs from the completed training count")
            if _nonnegative_integer(result, "illegal_action_count") != 0:
                raise ValueError("terminal evaluation contains an illegal action")
            if _nonnegative_integer(result, "training_illegal_action_count") != 0:
                raise ValueError("training contains an illegal action")
            if (
                spec.agent == "dqn"
                and _nonnegative_integer(result, "exploration_anneal_decisions")
                != DQN_EXPLORATION_ANNEAL_DECISIONS
            ):
                raise ValueError("DQN exploration schedule changed")
        except Exception:
            invalid_checkpoints.append(spec.key)

    invalid_diagnostics: list[str] = []
    for spec in diagnostic_expected:
        path = run_dir / "diagnostics" / f"{spec.key}.json"
        if not path.exists():
            continue
        try:
            payload = strict_json_loads(path.read_text(encoding="utf-8"))
            context = payload["context"]
            summary = payload["summary"]
            cells = payload["state_cells"]
            expected_scope = (
                "episodic_performance_difference_in_expectation"
                if spec.deck == "infinite"
                else "within_round_conditional_shoe_diagnostic"
            )
            if summary["diagnostic_scope"] != expected_scope:
                raise ValueError("diagnostic scope mismatch")
            expected_context = {
                "protocol_id": spec.protocol_id,
                "condition": spec.condition, "deck": spec.deck,
                "agent": spec.agent, "seed": spec.seed,
                "observation_mode": spec.observation_mode,
            }
            if context != expected_context:
                raise ValueError("diagnostic context mismatch")
            if any(summary.get(key) != value for key, value in context.items()):
                raise ValueError("diagnostic summary context mismatch")
            if summary["diagnostic_seed"] != derive_seed(spec.seed, "mechanism_diagnostic"):
                raise ValueError("diagnostic evaluation seed mismatch")
            if _nonnegative_integer(summary, "diagnostic_episodes") != DIAGNOSTIC_EPISODES:
                raise ValueError("diagnostic episode count mismatch")
            decisions = _nonnegative_integer(summary, "diagnostic_decisions")
            if decisions <= 0:
                raise ValueError("diagnostic contains no decisions")
            for cell in cells:
                if any(cell[key] != context[key] for key in context):
                    raise ValueError("diagnostic state-cell context mismatch")
            verify_decision_diagnostics(summary, cells)
        except Exception:
            invalid_diagnostics.append(spec.key)
    invalid_opening_benchmarks: list[str] = []
    for spec in opening_expected:
        path = run_dir / "opening_benchmarks" / f"{spec.key}.json"
        if not path.exists():
            continue
        try:
            payload = strict_json_loads(path.read_text(encoding="utf-8"))
            context = payload["context"]
            summary = payload["summary"]
            states = payload["state_rows"]
            expected_context = {
                "protocol_id": spec.protocol_id,
                "condition": spec.condition, "deck": spec.deck,
                "agent": spec.agent, "seed": spec.seed,
                "observation_mode": spec.observation_mode,
            }
            if context != expected_context:
                raise ValueError("opening-benchmark context mismatch")
            if any(summary.get(key) != value for key, value in context.items()):
                raise ValueError("opening-benchmark summary context mismatch")
            expected_states = EXPECTED_STATE_COUNTS[CONDITION_NAMES[spec.condition]]
            if _nonnegative_integer(summary, "exact_opening_state_count") != expected_states:
                raise ValueError("opening-benchmark state count mismatch")
            if len(states) != expected_states:
                raise ValueError("opening-benchmark state rows are incomplete")
            if any(any(row.get(key) != value for key, value in context.items()) for row in states):
                raise ValueError("opening-benchmark state context mismatch")
            condition_short = CONDITION_NAMES[spec.condition]
            oracle_rows = read_opening_oracle_table(
                run_dir / "protocol" / "opening_oracle" / f"exact_openings_{condition_short.lower()}.json",
                condition_short,
            )
            verify_opening_benchmark(summary, states, oracle_rows)
        except Exception:
            invalid_opening_benchmarks.append(spec.key)
    if require_complete and (
        missing
        or diagnostic_missing
        or opening_missing
        or model_missing
        or invalid_checkpoints
        or invalid_diagnostics
        or invalid_opening_benchmarks
    ):
        raise RuntimeError(
            "incomplete run: "
            f"{len(missing)} checkpoints, {len(diagnostic_missing)} diagnostics, "
            f"{len(opening_missing)} opening benchmarks, and "
            f"{len(model_missing)} learned-model directories are missing; "
            f"{len(invalid_checkpoints)} checkpoints and "
            f"{len(invalid_diagnostics)} diagnostics and "
            f"{len(invalid_opening_benchmarks)} opening benchmarks are invalid"
        )
    return {
        "expected_tasks": len(specs),
        "completed_tasks": len(completed),
        "missing_tasks": len(missing),
        "expected_diagnostics": len(diagnostic_expected),
        "missing_diagnostics": len(diagnostic_missing),
        "expected_opening_benchmarks": len(opening_expected),
        "missing_opening_benchmarks": len(opening_missing),
        "missing_models": len(model_missing),
        "invalid_checkpoints": len(invalid_checkpoints),
        "invalid_diagnostics": len(invalid_diagnostics),
        "invalid_opening_benchmarks": len(invalid_opening_benchmarks),
    }


def export_run(run_dir: Path) -> None:
    verify_run(run_dir, require_complete=True)
    specs = formal_specs()
    store = CheckpointStore(str(run_dir / "checkpoints"))
    rows, histories = store.collect(specs)
    summaries, cells = _read_diagnostics(
        run_dir / "diagnostics" / f"{spec.key}.json"
        for spec in specs
        if spec.agent in LEARNED_AGENTS and spec.observation_mode == "hidden"
    )
    opening_summaries, opening_states = _read_opening_benchmarks(
        run_dir / "opening_benchmarks" / f"{spec.key}.json"
        for spec in specs
        if spec.agent in LEARNED_AGENTS
        and spec.observation_mode == "hidden"
        and spec.deck == "infinite"
    )
    export_dir = run_dir / "exports"
    _write_rows(rows, str(export_dir / "run_results.csv"))
    _write_rows(histories, str(export_dir / "learning_curves.csv"))
    _write_rows(summaries, str(export_dir / "diagnostic_summary.csv"))
    _write_rows(cells, str(export_dir / "diagnostic_state_cells.csv"))
    _write_rows(
        opening_summaries,
        str(export_dir / "opening_first_action_summary.csv"),
    )
    _write_rows(
        opening_states,
        str(export_dir / "opening_first_action_states.csv"),
    )
    artifacts = {}
    for path in sorted(export_dir.glob("*")):
        if path.is_file() and path.suffix == ".csv":
            artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    raw_artifacts: dict[str, str] = {}
    for folder in (
        "checkpoints",
        "models",
        "diagnostics",
        "opening_benchmarks",
        "protocol",
    ):
        for path in sorted((run_dir / folder).rglob("*")):
            if path.is_file():
                raw_artifacts[path.relative_to(run_dir).as_posix()] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    _strict_json_dump(
        {
            "protocol_id": PROTOCOL_ID,
            "row_counts": {
                "run_results": len(rows),
                "learning_curves": len(histories),
                "diagnostic_summary": len(summaries),
                "diagnostic_state_cells": len(cells),
                "opening_first_action_summary": len(opening_summaries),
                "opening_first_action_states": len(opening_states),
            },
            "sha256": artifacts,
            "raw_artifact_sha256": raw_artifacts,
        },
        export_dir / "export_manifest.json",
    )


def _parse_task_range(text: str, task_count: int) -> range:
    if text == "all":
        return range(task_count)
    if ":" not in text:
        value = int(text)
        return range(value, value + 1)
    start_text, stop_text = text.split(":", 1)
    start = int(start_text) if start_text else 0
    stop = int(stop_text) if stop_text else task_count
    if start < 0 or stop > task_count or start >= stop:
        raise ValueError("task range must satisfy 0 <= start < stop <= task count")
    return range(start, stop)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("plan", help="print the formal task counts")
    prepare = subparsers.add_parser("prepare", help="freeze a new run directory")
    prepare.add_argument("--run-dir", required=True, type=Path)
    prepare.add_argument("--replace", action="store_true")

    setup = subparsers.add_parser("check-setup", help="check the frozen setup before submission")
    setup.add_argument("--run-dir", required=True, type=Path)

    task = subparsers.add_parser("run-task", help="run one manifest task")
    task.add_argument("--run-dir", required=True, type=Path)
    task.add_argument("--task-id", required=True, type=int)

    local = subparsers.add_parser("run-local", help="run tasks with local processes")
    local.add_argument("--run-dir", required=True, type=Path)
    local.add_argument("--workers", type=int, default=1)
    local.add_argument("--tasks", default="all", help="all, one id, or start:stop")

    verify = subparsers.add_parser("verify", help="audit task completeness")
    verify.add_argument("--run-dir", required=True, type=Path)
    verify.add_argument("--allow-incomplete", action="store_true")

    export = subparsers.add_parser("export", help="write the six analysis inputs")
    export.add_argument("--run-dir", required=True, type=Path)

    args = parser.parse_args()
    specs = formal_specs()
    if args.command == "plan":
        record = protocol_record(specs)
        summary_keys = (
            "protocol_id",
            "analysis_id",
            "primary_seed_set",
            "task_count",
            "hidden_task_count",
            "running_count_task_count",
            "learned_task_count",
            "reference_task_count",
        )
        print(
            json.dumps(
                {key: record[key] for key in summary_keys},
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "prepare":
        path = prepare_run_directory(args.run_dir, replace=args.replace)
        print(f"prepared {len(specs)} tasks in {path}")
    elif args.command == "check-setup":
        count = verify_prepared_run(args.run_dir)
        print(f"prepared setup is valid for {count} tasks")
    elif args.command == "run-task":
        print(run_task(args.run_dir, args.task_id))
    elif args.command == "run-local":
        task_ids = _parse_task_range(args.tasks, len(specs))
        run_local(args.run_dir, args.workers, task_ids)
    elif args.command == "verify":
        report = verify_run(args.run_dir, require_complete=not args.allow_incomplete)
        print(json.dumps(report, indent=2, sort_keys=True))
    elif args.command == "export":
        export_run(args.run_dir)


if __name__ == "__main__":
    main()
