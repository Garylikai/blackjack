"""Resumable low-level runner for the formal study manifest."""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import sys
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from blackjack_rl.agents.deep import train_maskable_ppo, train_masked_dqn
from blackjack_rl.agents.tabular import (
    train_first_visit_mc,
    train_off_policy_mc,
    train_q_learning,
    train_sarsa,
)
from blackjack_rl.diagnostics.decisions import (
    evaluate_policy_with_decision_diagnostics,
)
from blackjack_rl.diagnostics.opening import evaluate_opening_actions
from blackjack_rl.experiments.conditions import (
    OBSERVATION_MODES,
    PROTOCOL_ID,
    deck_config,
    get_condition,
)
from blackjack_rl.experiments.evaluation import (
    REFERENCE_POLICIES,
    LearnedPolicyAdapter,
    StaticTabularPolicyAdapter,
    TabularPolicyAdapter,
    evaluate_policy,
    get_reference_policy,
)
from blackjack_rl.experiments.learning_curves import (
    FROZEN_CURVE_EVAL_EPISODES,
    FROZEN_CURVE_INTERVAL,
    evaluate_curve_checkpoint,
)
from blackjack_rl.experiments.reference import basic_strategy_policy_for_deck
from blackjack_rl.experiments.seeding import derive_seed
from blackjack_rl.validation.opening_oracle import (
    CONDITION_NAMES,
    read_opening_oracle_table,
)

LEARNED_AGENTS = (
    "mc",
    "off_policy_mc",
    "sarsa",
    "q_learning",
    "dqn",
    "ppo",
)
REFERENCE_AGENTS = tuple(REFERENCE_POLICIES)
ALL_AGENTS = (*LEARNED_AGENTS, *REFERENCE_AGENTS)
CHECKPOINT_FORMAT = "blackjack_training_checkpoint"


def _finite_json_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("JSON numeric value is not finite")
    return value


def _reject_json_constant(text: str) -> None:
    raise ValueError(f"nonstandard JSON numeric constant: {text}")


def strict_json_loads(text: str) -> Any:
    """Reject NaN, infinities, and numeric overflow when reading saved records."""
    return json.loads(
        text,
        parse_float=_finite_json_float,
        parse_constant=_reject_json_constant,
    )


def _cpu_model() -> str:
    """Prefer Linux's CPU model name over a generic processor architecture."""
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        field, separator, value = line.partition(":")
        if separator and field.strip() == "model name" and value.strip():
            return value.strip()
    return platform.processor() or platform.machine()


def execution_record() -> dict[str, Any]:
    """Record the process that actually executed a task, including Slurm IDs."""
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "numpy", "scipy", "gymnasium", "stable-baselines3",
            "sb3-contrib", "torch", "matplotlib",
        )
    }
    record: dict[str, Any] = {
        "execution_host": platform.node(),
        "execution_cpu_model": _cpu_model(),
        "execution_python_version": sys.version.split()[0],
        "execution_package_versions_json": json.dumps(versions, sort_keys=True),
        "execution_device": "cpu",
    }
    for name in (
        "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
        "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK",
        "SLURM_MEM_PER_NODE", "SLURM_JOB_ACCOUNT", "BLACKJACK_TASK_OFFSET",
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "LOADEDMODULES", "BLACKJACK_MODULES",
    ):
        record[name.lower()] = os.environ.get(name, "")
    return record


@dataclass(frozen=True)
class RunSpec:
    protocol_id: str
    condition: str
    deck: str
    agent: str
    seed: int
    transition_budget: int
    eval_episodes: int
    observation_mode: str = "hidden"
    curve_eval_episodes: int = FROZEN_CURVE_EVAL_EPISODES
    curve_interval: int = FROZEN_CURVE_INTERVAL

    @property
    def key(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        return (
            f"{self.condition}__{self.deck}__{self.agent}__"
            f"{self.observation_mode}__seed{self.seed}__{digest}"
        )

class CheckpointStore:
    def __init__(self, directory: str):
        self.directory = os.path.abspath(directory)
        os.makedirs(self.directory, exist_ok=True)

    def path_for(self, spec: RunSpec) -> str:
        return os.path.join(self.directory, f"{spec.key}.json")

    def contains(self, spec: RunSpec) -> bool:
        return os.path.exists(self.path_for(spec))

    def save(
        self,
        spec: RunSpec,
        result: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> None:
        payload = {
            "record_format": CHECKPOINT_FORMAT,
            "spec": asdict(spec),
            "result": result,
            "history": history,
        }
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.directory,
            prefix=".pending_",
            suffix=".json",
            delete=False,
        )
        try:
            with handle:
                json.dump(
                    payload,
                    handle,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(handle.name, self.path_for(spec))
        except Exception:
            if os.path.exists(handle.name):
                os.unlink(handle.name)
            raise

    def load(
        self,
        spec: RunSpec,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        path = self.path_for(spec)
        try:
            with open(path, encoding="utf-8") as handle:
                payload = strict_json_loads(handle.read())
        except Exception as exc:
            raise RuntimeError(f"checkpoint is unreadable: {path}") from exc
        if payload.get("record_format") != CHECKPOINT_FORMAT:
            raise RuntimeError(f"checkpoint format mismatch: {path}")
        stored_spec = dict(payload.get("spec", {}))
        if stored_spec != asdict(spec):
            raise RuntimeError(f"checkpoint run specification mismatch: {path}")
        return payload["result"], payload["history"]

    def collect(
        self,
        specs: Sequence[RunSpec],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        histories: list[dict[str, Any]] = []
        for spec in specs:
            if self.contains(spec):
                row, history = self.load(spec)
                rows.append(row)
                histories.extend(history)
        return rows, histories


def _write_rows(rows: list[dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        # Do not leave a stale file from another budget/evaluation setting.
        with open(path, "w", newline="", encoding="utf-8"):
            pass
        return
    preferred = [
        "protocol_id",
        "experiment",
        "condition",
        "condition_label",
        "complexity_step",
        "condition_role",
        "observation_mode",
        "agent",
        "reference_policy_variant",
        "reference_scope",
        "deck",
        "seed",
        "curve_checkpoint_interval",
        "curve_eval_episodes",
        "checkpoint_decisions",
        "actual_training_decisions",
        "checkpoint_overshoot",
        "independent_eval_seed",
        "independent_eval_episodes",
        "independent_eval_mean_return",
        "independent_eval_return_se",
        "independent_eval_return_ci95_low",
        "independent_eval_return_ci95_high",
        "independent_eval_illegal_action_count",
        "evaluation_seed",
        "budget_unit",
        "requested_budget",
        "actual_transitions",
        "budget_overshoot",
        "actual_training_episodes",
        "decision_training_episodes",
        "auto_resolved_training_rounds",
        "eval_episodes",
        "mean_return",
        "return_se",
        "return_ci95_low",
        "return_ci95_high",
        "basic_strategy_agreement_rate",
        "illegal_action_count",
        "training_illegal_action_count",
        "wall_clock_train_seconds",
        "wall_clock_eval_seconds",
    ]
    fields = set().union(*(row.keys() for row in rows))
    fieldnames = [name for name in preferred if name in fields]
    fieldnames.extend(sorted(fields - set(fieldnames)))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json_atomic(payload: dict[str, Any], path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=directory,
        prefix=".pending_",
        suffix=".json",
        delete=False,
    )
    try:
        with handle:
            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    except Exception:
        if os.path.exists(handle.name):
            os.unlink(handle.name)
        raise


def _save_tabular_artifact(result, path: str) -> None:
    """Save a portable, strict-JSON snapshot of a fitted tabular agent."""

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = os.path.join(directory, f".pending_{os.getpid()}.json.gz")
    states = sorted(result.q)
    payload = {
        "metadata": result.metadata,
        "states": [
            {
                "state": list(state),
                "q_values": [float(value) for value in result.q[state]],
                "greedy_action": result.policy.get(state),
                "visit_counts": [
                    int(result.visit_counts.get((state, action), 0))
                    for action in range(4)
                ],
                "selection_counts": [
                    int(result.action_selection_counts.get((state, action), 0))
                    for action in range(4)
                ],
            }
            for state in states
        ],
    }
    try:
        # Store the fitted table without a clock value or temporary filename in the gzip header.
        with open(temporary, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
                with io.TextIOWrapper(packed, encoding="utf-8") as handle:
                    json.dump(payload, handle, sort_keys=True, allow_nan=False)
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _history_rows(
    history: Iterable[dict[str, Any]],
    *,
    spec: RunSpec,
    experiment: str = "action_complexity",
) -> list[dict[str, Any]]:
    return [
        {
            "protocol_id": spec.protocol_id,
            "experiment": experiment,
            "condition": spec.condition,
            "deck": spec.deck,
            "agent": spec.agent,
            "seed": spec.seed,
            "observation_mode": spec.observation_mode,
            **row,
        }
        for row in history
    ]


def train_adapter(
    *,
    agent_name: str,
    transition_budget: int,
    seed: int,
    rules,
    engine_cls,
    engine_kwargs,
    model_dir: str,
    curve_eval_episodes: int,
    curve_interval: int,
    protocol_id: str,
    observation_mode: str = "hidden",
    dqn_exploration_anneal_decisions: int | None = None,
):
    if observation_mode not in OBSERVATION_MODES:
        raise ValueError(f"unknown observation mode: {observation_mode}")
    observe_count = observation_mode == "running_count"
    training_card_seed = derive_seed(seed, "training_cards")
    algorithm_seed = derive_seed(seed, f"{agent_name}_algorithm")

    def tabular_checkpoint_evaluator(
        checkpoint_decisions: int,
        actual_training_decisions: int,
        policy,
    ) -> dict[str, Any]:
        adapter = StaticTabularPolicyAdapter(
            name=agent_name,
            policy=policy,
            observe_count=observe_count,
        )
        return evaluate_curve_checkpoint(
            policy=adapter,
            engine_cls=engine_cls,
            rules=rules,
            engine_kwargs=engine_kwargs,
            training_seed=seed,
            checkpoint_decisions=checkpoint_decisions,
            actual_training_decisions=actual_training_decisions,
            episodes=curve_eval_episodes,
        )

    common = {
        "transition_budget": transition_budget,
        "seed": seed,
        "engine_seed": training_card_seed,
        "observe_count": observe_count,
        "rules": rules,
        "engine_cls": engine_cls,
        "engine_kwargs": engine_kwargs,
        "gamma": 1.0,
        "checkpoint_interval": curve_interval,
    }
    tabular_common = {
        **common,
        "exploration_seed": algorithm_seed,
        "checkpoint_evaluator": (
            tabular_checkpoint_evaluator if curve_eval_episodes > 0 else None
        ),
    }

    def tabular_output(name: str, result):
        result.metadata["protocol_id"] = protocol_id
        save_start = perf_counter()
        _save_tabular_artifact(
            result,
            os.path.join(model_dir, f"{name}_final.json.gz"),
        )
        save_seconds = perf_counter() - save_start
        result.metadata.update(
            {
                "curve_checkpoint_interval": curve_interval,
                "curve_eval_episodes": curve_eval_episodes,
                "curve_eval_wall_seconds": sum(
                    float(row.get("curve_eval_wall_seconds", 0.0))
                    for row in result.training_history
                ),
                "checkpoint_save_wall_seconds": save_seconds,
            }
        )
        return TabularPolicyAdapter(name, result), result.training_history

    if agent_name == "mc":
        return tabular_output(
            "mc",
            train_first_visit_mc(**tabular_common),
        )
    if agent_name == "off_policy_mc":
        return tabular_output(
            "off_policy_mc",
            train_off_policy_mc(**tabular_common),
        )
    if agent_name == "sarsa":
        return tabular_output(
            "sarsa",
            train_sarsa(**tabular_common),
        )
    if agent_name == "q_learning":
        return tabular_output(
            "q_learning",
            train_q_learning(**tabular_common),
        )
    deep_common = {
        **common,
        "algorithm_seed": algorithm_seed,
        "device": "cpu",
        # Curves are evaluated online.
        # Only the final fitted model is retained, which avoids thousands of unused intermediate model archives.
        "checkpoint_dir": None,
        "curve_eval_episodes": curve_eval_episodes,
    }
    if agent_name == "dqn":
        agent = train_masked_dqn(
            **deep_common,
            exploration_anneal_decisions=dqn_exploration_anneal_decisions,
        )
        agent.metadata["protocol_id"] = protocol_id
        save_start = perf_counter()
        agent.save(os.path.join(model_dir, "dqn_final"))
        agent.metadata["checkpoint_save_wall_seconds"] += perf_counter() - save_start
        return LearnedPolicyAdapter("dqn", agent), agent.training_history
    if agent_name == "ppo":
        agent = train_maskable_ppo(**deep_common)
        agent.metadata["protocol_id"] = protocol_id
        save_start = perf_counter()
        agent.save(os.path.join(model_dir, "ppo_final"))
        agent.metadata["checkpoint_save_wall_seconds"] += perf_counter() - save_start
        return LearnedPolicyAdapter("ppo", agent), agent.training_history
    raise ValueError(f"not a learned agent: {agent_name}")


def build_specs(
    *,
    agents: Sequence[str],
    conditions: Sequence[str],
    decks: Sequence[str],
    seeds: Sequence[int],
    transition_budget: int,
    eval_episodes: int,
    curve_eval_episodes: int = FROZEN_CURVE_EVAL_EPISODES,
    curve_interval: int = FROZEN_CURVE_INTERVAL,
    observation_modes: Sequence[str] = ("hidden",),
    protocol_id: str = PROTOCOL_ID,
) -> list[RunSpec]:
    if transition_budget <= 0:
        raise ValueError("transition_budget must be positive")
    if eval_episodes <= 0:
        raise ValueError("eval_episodes must be positive")
    if curve_eval_episodes < 0:
        raise ValueError("curve_eval_episodes must be nonnegative")
    if curve_interval <= 0:
        raise ValueError("curve_interval must be positive")
    if any(mode not in OBSERVATION_MODES for mode in observation_modes):
        raise ValueError(f"observation_modes must be drawn from {OBSERVATION_MODES}")
    return [
        RunSpec(
            protocol_id=protocol_id,
            condition=condition,
            deck=deck,
            agent=agent,
            seed=seed,
            transition_budget=transition_budget,
            eval_episodes=eval_episodes,
            observation_mode=observation_mode,
            curve_eval_episodes=curve_eval_episodes,
            curve_interval=curve_interval,
        )
        for observation_mode in observation_modes
        for condition in conditions
        for deck in decks
        for seed in seeds
        for agent in agents
    ]


def run_experiments(
    *,
    specs: Sequence[RunSpec],
    checkpoint_store: CheckpointStore,
    model_root: str,
    diagnostic_root: str | None = None,
    diagnostic_episodes: int = 0,
    opening_benchmark_root: str | None = None,
    opening_oracle_root: str | None = None,
    dqn_exploration_anneal_decisions: int | None = None,
    experiment: str = "action_complexity",
) -> None:
    if diagnostic_episodes < 0:
        raise ValueError("diagnostic_episodes must be nonnegative")
    if (opening_benchmark_root is None) != (opening_oracle_root is None):
        raise ValueError(
            "opening benchmark output and oracle directories must be provided together"
        )
    for spec in specs:
        if checkpoint_store.contains(spec):
            # Reject unreadable or mismatched JSON before reporting completion.
            # The formal task runner additionally verifies all task artifacts.
            checkpoint_store.load(spec)
            print(
                f"skip completed condition={spec.condition} deck={spec.deck} "
                f"seed={spec.seed} agent={spec.agent}",
                flush=True,
            )
            continue
        condition = get_condition(spec.condition)
        if not condition.is_primary:
            raise ValueError("main runner accepts primary conditions only")
        engine_cls, engine_kwargs = deck_config(spec.deck)
        if spec.observation_mode == "running_count" and spec.deck != "finite_6deck":
            raise ValueError("running-count runs require the finite six-deck shoe")
        print(
            f"condition={spec.condition} deck={spec.deck} "
            f"seed={spec.seed} agent={spec.agent}",
            flush=True,
        )

        train_seconds = 0.0
        if spec.agent in REFERENCE_POLICIES:
            adapter = get_reference_policy(spec.agent, spec.deck)
            history: list[dict[str, Any]] = []
        else:
            model_dir = os.path.join(model_root, spec.key)
            os.makedirs(model_dir, exist_ok=True)
            train_start = perf_counter()
            adapter, raw_history = train_adapter(
                agent_name=spec.agent,
                transition_budget=spec.transition_budget,
                seed=spec.seed,
                rules=condition.rules,
                engine_cls=engine_cls,
                engine_kwargs=engine_kwargs,
                model_dir=model_dir,
                curve_eval_episodes=spec.curve_eval_episodes,
                curve_interval=spec.curve_interval,
                protocol_id=spec.protocol_id,
                observation_mode=spec.observation_mode,
                dqn_exploration_anneal_decisions=(
                    dqn_exploration_anneal_decisions
                ),
            )
            training_pipeline_seconds = perf_counter() - train_start
            curve_seconds = float(adapter.metadata.get("curve_eval_wall_seconds", 0.0))
            checkpoint_save_seconds = float(
                adapter.metadata.get("checkpoint_save_wall_seconds", 0.0)
            )
            train_seconds = max(
                0.0,
                training_pipeline_seconds - curve_seconds - checkpoint_save_seconds,
            )
            history = _history_rows(
                raw_history,
                spec=spec,
                experiment=experiment,
            )

        eval_start = perf_counter()
        metrics = evaluate_policy(
            policy=adapter,
            engine_cls=engine_cls,
            rules=condition.rules,
            seed=derive_seed(spec.seed, "terminal_evaluation"),
            episodes=spec.eval_episodes,
            engine_kwargs=engine_kwargs,
            strict_legal=True,
            agreement_policy=basic_strategy_policy_for_deck(spec.deck),
        )
        eval_seconds = perf_counter() - eval_start
        diagnostic_seconds = 0.0
        if (
            diagnostic_root is not None
            and diagnostic_episodes > 0
            and spec.agent in LEARNED_AGENTS
            and spec.observation_mode == "hidden"
        ):
            diagnostic_start = perf_counter()
            diagnostic = evaluate_policy_with_decision_diagnostics(
                policy=adapter,
                engine_cls=engine_cls,
                rules=condition.rules,
                seed=derive_seed(spec.seed, "mechanism_diagnostic"),
                episodes=diagnostic_episodes,
                reference_policy=basic_strategy_policy_for_deck(spec.deck),
                engine_kwargs=engine_kwargs,
            )
            diagnostic_seconds = perf_counter() - diagnostic_start
            context = {
                "protocol_id": spec.protocol_id,
                "condition": spec.condition,
                "deck": spec.deck,
                "agent": spec.agent,
                "seed": spec.seed,
                "observation_mode": spec.observation_mode,
            }
            _write_json_atomic(
                {
                    "context": context,
                    "summary": {**context, **diagnostic.summary},
                    "state_cells": [
                        {**context, **row} for row in diagnostic.state_cells
                    ],
                },
                os.path.join(diagnostic_root, f"{spec.key}.json"),
            )
        opening_benchmark_seconds = 0.0
        opening_summary: dict[str, Any] = {}
        if (
            opening_benchmark_root is not None
            and opening_oracle_root is not None
            and spec.agent in LEARNED_AGENTS
            and spec.observation_mode == "hidden"
            and spec.deck == "infinite"
        ):
            opening_start = perf_counter()
            condition_short = CONDITION_NAMES[spec.condition]
            oracle_rows = read_opening_oracle_table(
                Path(opening_oracle_root)
                / f"exact_openings_{condition_short.lower()}.json",
                condition_short,
            )
            opening = evaluate_opening_actions(
                policy=adapter,
                condition_name=spec.condition,
                public_seed=spec.seed,
                oracle_rows=oracle_rows,
            )
            opening_benchmark_seconds = perf_counter() - opening_start
            context = {
                "protocol_id": spec.protocol_id,
                "condition": spec.condition,
                "deck": spec.deck,
                "agent": spec.agent,
                "seed": spec.seed,
                "observation_mode": spec.observation_mode,
            }
            opening_summary = {**context, **opening.summary}
            _write_json_atomic(
                {
                    "context": context,
                    "summary": opening_summary,
                    "state_rows": [
                        {**context, **row} for row in opening.state_rows
                    ],
                },
                os.path.join(opening_benchmark_root, f"{spec.key}.json"),
            )
        model_artifact_sha256 = ""
        if spec.agent in LEARNED_AGENTS:
            filename = (
                f"{spec.agent}_final.zip"
                if spec.agent in {"dqn", "ppo"}
                else f"{spec.agent}_final.json.gz"
            )
            model_path = Path(model_root) / spec.key / filename
            model_artifact_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        metrics.update(
            {
                "protocol_id": spec.protocol_id,
                "experiment": experiment,
                "condition": spec.condition,
                "condition_label": condition.label,
                "complexity_step": condition.complexity_step,
                "condition_role": condition.role,
                "deck": spec.deck,
                "seed": spec.seed,
                "observation_mode": spec.observation_mode,
                "curve_checkpoint_interval": spec.curve_interval,
                "curve_eval_episodes": spec.curve_eval_episodes,
                "model_artifact_sha256": model_artifact_sha256,
                "wall_clock_train_seconds": train_seconds,
                "wall_clock_training_pipeline_seconds": (
                    training_pipeline_seconds
                    if spec.agent not in REFERENCE_POLICIES
                    else 0.0
                ),
                "wall_clock_curve_eval_seconds": (
                    curve_seconds if spec.agent not in REFERENCE_POLICIES else 0.0
                ),
                "wall_clock_checkpoint_save_seconds": (
                    checkpoint_save_seconds
                    if spec.agent not in REFERENCE_POLICIES
                    else 0.0
                ),
                "wall_clock_eval_seconds": eval_seconds,
                "wall_clock_diagnostic_seconds": diagnostic_seconds,
                "wall_clock_opening_benchmark_seconds": (
                    opening_benchmark_seconds
                ),
                "diagnostic_episodes": (
                    diagnostic_episodes
                    if spec.agent in LEARNED_AGENTS
                    and spec.observation_mode == "hidden"
                    else 0
                ),
                "wall_clock_total_seconds": (
                    (
                        training_pipeline_seconds
                        if spec.agent not in REFERENCE_POLICIES
                        else 0.0
                    )
                    + eval_seconds
                    + diagnostic_seconds
                    + opening_benchmark_seconds
                ),
                **{
                    key: value
                    for key, value in opening_summary.items()
                    if key not in {
                        "protocol_id",
                        "condition",
                        "deck",
                        "agent",
                        "seed",
                        "observation_mode",
                    }
                },
                **execution_record(),
            }
        )
        checkpoint_store.save(spec, metrics, history)
        print(f"checkpointed {spec.key}", flush=True)
