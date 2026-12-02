"""Audit trained policies, fit the secondary arms, and verify completed task records."""

import gzip
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from blackjack_rl.experiments.conditions import get_condition
from blackjack_rl.experiments.evaluation import evaluate_policy
from blackjack_rl.experiments.reference import basic_strategy_policy_for_deck

from .design import CONDITIONS, EVAL_ROUNDS, NEURAL
from .neural import check_original_model, fit_neural, probe
from .outputs import validate_long_curve, validate_task_diagnostics
from .storage import (
    EVAL_FIELDS,
    assert_numbers,
    canon,
    check_curve_prefix,
    file_hash,
    hash_data,
    key_for,
    model_path,
    write_json,
)
from .tabular import TieAudit, engine_spec, fit_table, inspect_table


def evaluate(task, policy, rounds):
    cls, kwargs = engine_spec(task)
    metrics = evaluate_policy(
        policy=policy,
        engine_cls=cls,
        engine_kwargs=kwargs,
        rules=get_condition(CONDITIONS[task.condition]).rules,
        seed=task.streams["evaluation"],
        episodes=rounds,
        agreement_policy=basic_strategy_policy_for_deck(task.deck),
    )
    return {k: metrics[k] for k in EVAL_FIELDS}


def policy_hash(model):
    import torch

    dig = hashlib.sha256()
    for key, tensor in sorted(model.policy.state_dict().items()):
        cpu = tensor.detach().contiguous().cpu()
        dig.update(canon([key, str(cpu.dtype), list(cpu.shape)]))
        dig.update(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return dig.hexdigest()


def compute(
    task,
    anchor,
    original,
    destination,
    *,
    budget=None,
    rounds=EVAL_ROUNDS,
    rollout=1600,
    curve_rounds=None,
):
    budget = task.budget if budget is None else budget
    tables, checks, extra = {}, {}, {}
    training_fields = (
        "actual_transitions",
        "actual_training_episodes",
        "decision_training_episodes",
        "auto_resolved_training_rounds",
    )
    artifact = None
    if task.agent in NEURAL:
        fit, trace, training = fit_neural(
            task,
            budget,
            rollout=rollout,
            checkpoint_interval=(200_000 if task.arm == "long" else 10_000),
            curve_rounds=(2000 if task.arm in ("neural_replay", "long") else 0)
            if curve_rounds is None
            else curve_rounds,
        )
        tables.update(trace.tables(states=True))
        tables["neural_probes"] = probe(task, fit)
        extra["fitted_policy_sha256"] = policy_hash(fit.model)
        extra["optimizer_steps"] = fit.metadata["optimizer_steps"]
        if task.arm == "neural_replay":
            check_original_model(task, fit.model, original)
            checks["original_policy_tensors_equal"] = True
            checks["original_optimizer_state_equal"] = True
        else:
            artifact = "model.zip"
            fit.save(str(destination / artifact))
        result = evaluate(task, fit, rounds)
    else:
        if task.arm == "tabular_audit":
            with gzip.open(original, "rt", encoding="utf-8") as h:
                records = json.load(h)["states"]
            training = {k: int(anchor[k]) for k in training_fields}
        else:
            records, trace, training, weights = fit_table(
                task,
                budget,
                curve_rounds=(
                    2000
                    if task.arm == "long" and curve_rounds is None
                    else (curve_rounds or 0)
                ),
            )
            tables.update(trace.tables())
            tables["importance_weights"] = weights
            artifact = "model.json.gz"
            (destination / artifact).write_bytes(gzip.compress(canon(records), mtime=0))
        policy, alternate, details = inspect_table(task, records)
        tables.update(details)
        extra["fitted_policy_sha256"] = hash_data(records)
        extra["value_updates"] = sum(c["updates"] for c in details["training_cells"])
        if (
            sum(r["chosen"] for r in details["training_totals"])
            != training["actual_transitions"]
        ):
            raise ValueError(
                "training action counts do not sum to the training decision count"
            )
        audit_ties = (
            task.arm == "tabular_audit"
            and task.agent in ("sarsa", "q_learning")
            and task.feature == "base"
        )
        if audit_ties:
            policy.tie_audit = TieAudit(
                task, "original", {"original": policy, "reversed": alternate}
            )
            alternate.tie_audit = TieAudit(task, "reversed", {"reversed": alternate})
        result = evaluate(task, policy, rounds)
        extra["evaluation_tied_decisions"] = policy.tie_decisions
        if task.feature in ("unrelated_count", "count"):
            tables["evaluation_feature_bins"] = [
                dict(bin=b, decisions=policy.eval_bins[b]) for b in range(5)
            ]
        if audit_ties:
            alt = evaluate(task, alternate, rounds)
            reversals = [*policy.tie_audit.rows(), *alternate.tie_audit.rows()]
            if (
                policy.tie_audit.decisions != result["evaluation_transitions"]
                or alternate.tie_audit.decisions != alt["evaluation_transitions"]
                or reversals[1]["actions_different_from_played"] != policy.tie_decisions
            ):
                raise ValueError("tie comparisons disagree with evaluation decisions")
            tables["tie_reversals"] = reversals
            tables["tie_evaluation"] = [
                {
                    **alt,
                    "alternative_tie_decisions": alternate.tie_decisions,
                    "original_tie_decisions": policy.tie_decisions,
                    "return_difference": alt["mean_return"] - result["mean_return"],
                }
            ]
    if task.arm == "long":
        tables["long_learning_curve"] = trace.history
        if budget == task.budget:
            validate_long_curve(task, trace.history, training["actual_transitions"])
    training_decisions = training["actual_transitions"]
    if (
        training_decisions < budget
        or (task.agent in NEURAL and training_decisions != budget)
        or result["eval_episodes"] != rounds
        or result["illegal_action_count"] != 0
        or training["actual_training_episodes"]
        != training["decision_training_episodes"]
        + training["auto_resolved_training_rounds"]
        or sum(result[a + "_count"] for a in ("stand", "hit", "double", "split"))
        != result["evaluation_transitions"]
    ):
        raise ValueError("training or evaluation accounting invariant failed")
    for action in ("stand", "hit", "double", "split"):
        if (
            not 0
            <= result[action + "_count"]
            <= result[action + "_legal_opportunity_count"]
            <= result["evaluation_transitions"]
        ):
            raise ValueError(f"invalid evaluation opportunities for {action}")
    if task.arm in ("tabular_audit", "neural_replay"):
        assert_numbers(
            {**result, **training}, anchor, [*EVAL_FIELDS, *training_fields], task.key
        )
        checks["original_training_counts_and_evaluation_equal"] = True
    validate_task_diagnostics(task, tables)
    return dict(
        task=asdict(task),
        training=training,
        evaluation=result,
        checks=checks,
        extra=extra,
        streams=task.streams,
        tables=tables,
        model_file=artifact,
    )


def validated(folder, task, plan_id):
    manifest = json.loads((folder / "complete.json").read_text())
    if manifest["plan"] != plan_id or manifest["key"] != task.key:
        raise ValueError(f"wrong completion record: {task.key}")
    expected = {"science.json.gz", "execution.json"}
    if task.arm not in ("tabular_audit", "neural_replay"):
        expected.add("model.zip" if task.agent in NEURAL else "model.json.gz")
    if set(manifest["files"]) != expected or any(
        file_hash(folder / k) != v for k, v in manifest["files"].items()
    ):
        raise ValueError(f"incomplete or changed task: {task.key}")
    data = json.loads(gzip.decompress((folder / "science.json.gz").read_bytes()))
    if data["task"] != asdict(task) or hash_data(data) != manifest["science"]:
        raise ValueError(f"scientific record mismatch: {task.key}")
    validate_task_diagnostics(task, data["tables"])
    if task.arm == "long":
        validate_long_curve(
            task,
            data["tables"]["long_learning_curve"],
            data["training"]["actual_transitions"],
        )
    return data


def run_one(run, cfg, anchors, task):
    target = run / "records" / task.key
    if target.exists():
        validated(target, task, cfg["id"])
        return
    anchor = anchors[key_for(task)]
    original = (
        model_path(cfg, anchor)
        if task.arm in ("tabular_audit", "neural_replay")
        else None
    )
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".pending-") as name:
        out = Path(name) / "complete"
        out.mkdir()
        start = perf_counter()
        data = compute(task, anchor, original, out)
        if task.arm == "long":
            check_curve_prefix(
                data["tables"]["long_learning_curve"][0], anchor["primary_200k_curve"]
            )
            data["checks"]["original_200k_checkpoint_equal"] = True
        (out / "science.json.gz").write_bytes(
            gzip.compress(canon(data), compresslevel=5, mtime=0)
        )
        from blackjack_rl.experiments.primary import execution_record

        write_json(
            out / "execution.json",
            dict(
                seconds=perf_counter() - start,
                **execution_record(),
                pilot_task_offset=os.getenv("BLACKJACK_PILOT_OFFSET", ""),
            ),
        )
        hashes = {p.name: file_hash(p) for p in out.iterdir()}
        write_json(
            out / "complete.json",
            dict(plan=cfg["id"], key=task.key, science=hash_data(data), files=hashes),
        )
        out.rename(target)
