"""Seed-paired descriptive comparisons. New analyses do not change the original test families."""

import csv
import gzip
import io
import json
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from blackjack_rl.env import ID_TO_ACTION
from blackjack_rl.validation.opening_oracle import opening_snapshot

from .design import CONDITIONS, DECKS, NEURAL, PROBES, SEEDS, TABULAR, Task, tasks
from .observations import state_key
from .outputs import CONTROL_TOTALS, DENSE, validate_inventory
from .reference import reference_rows
from .storage import file_hash, key_for, read_rows, write_json
from .workers import validated

GROUP = ("arm", "agent", "deck", "condition", "feature", "metric")


def average_ci(values):
    x = np.asarray(values, dtype=float)
    if len(x) != 20 or not np.isfinite(x).all():
        raise ValueError("expected 20 finite independent seed estimates")
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    half = float(student_t.ppf(0.975, 19)) * sd / np.sqrt(20)
    return dict(
        n_seeds=len(x), mean=mean, sd=sd, ci95_low=mean - half, ci95_high=mean + half
    )


class Outputs:
    def __init__(self, dest, stack):
        self.dest, self.stack = dest, stack
        self.writers: dict[str, csv.DictWriter] = {}
        self.counts: Counter[str] = Counter()

    def row(self, table, row):
        if table not in self.writers:
            if table in DENSE:
                raw = self.stack.enter_context(
                    (self.dest / (table + ".csv.gz")).open("wb")
                )
                gz = self.stack.enter_context(
                    gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
                )
                fh = self.stack.enter_context(
                    io.TextIOWrapper(gz, encoding="utf-8", newline="")
                )
            else:
                fh = self.stack.enter_context(
                    (self.dest / (table + ".csv")).open(
                        "w", newline="", encoding="utf-8"
                    )
                )
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader()
            self.writers[table] = writer
        self.writers[table].writerow(
            {
                k: json.dumps(v, separators=(",", ":"))
                if isinstance(v, (list, tuple))
                else v
                for k, v in row.items()
            }
        )
        self.counts[table] += 1


def constraints(task):
    if task.arm == "mc_exploration":
        return "C2", "C3"
    return "C1", "C3"


def exact_return(row):
    # Payoffs come in half-wager units. Subtract per-round returns before converting to floats.
    return Fraction(str(row["total_net_return"])) / int(row["eval_episodes"])


def contrast_rows(evals, anchors):
    # Each fitted variant is paired to the original observation and settings at the same seed.
    rows = []

    def emit(t, condition, metric, value):
        rows.append(
            {
                **asdict(t),
                "condition": condition,
                "metric": metric,
                "value": float(value),
            }
        )

    for t, v in evals.items():
        base = anchors[key_for(t)]
        u = exact_return(v)
        emit(t, t.condition, "absolute_return", u)
        if t.arm not in ("neural_replay", "tabular_audit"):
            emit(t, t.condition, "return_minus_primary", u - exact_return(base))
        if t.feature == "unrelated_count":
            emit(
                t,
                t.condition,
                "return_minus_real_count",
                u - exact_return(anchors[key_for(t, "running_count")]),
            )
        if t.arm in ("tabular_audit", "neural_replay", "split_context"):
            continue
        lo, hi = constraints(t)
        if t.condition != hi:
            continue
        a = Task(t.arm, t.agent, t.deck, lo, t.seed, t.feature)
        delta = u - exact_return(evals[a])
        base_delta = exact_return(base) - exact_return(anchors[key_for(a)])
        paired = f"{hi}_minus_{lo}"
        emit(t, paired, "delta_learner", delta)
        emit(t, paired, "change_in_learner_gain_vs_primary", delta - base_delta)
        if (lo, hi) == ("C1", "C3"):
            bs = [
                exact_return(
                    anchors[
                        key_for(
                            Task("reference", "basic_strategy_s17", t.deck, c, t.seed)
                        )
                    ]
                )
                for c in (lo, hi)
            ]
            delta_basic = bs[1] - bs[0]
            emit(t, paired, "delta_basic", delta_basic)
            emit(t, paired, "capital_gamma", delta_basic - delta)
        if t.feature == "unrelated_count":
            real = exact_return(anchors[key_for(t, "running_count")]) - exact_return(
                anchors[key_for(a, "running_count")]
            )
            emit(t, paired, "real_count_interaction", real - base_delta)
            emit(t, paired, "unrelated_minus_real_interaction", delta - real)
    return rows


def aggregates(rows):
    groups: defaultdict[tuple[str, ...], dict[int, float]] = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in GROUP)
        if r["seed"] in groups[key]:
            raise ValueError("duplicate seed-level statistic")
        groups[key][r["seed"]] = r["value"]
    out = []
    for key, seeds in sorted(groups.items()):
        if set(seeds) != set(SEEDS):
            raise ValueError(f"incomplete matched seeds: {key}")
        out.append(
            {
                **dict(zip(GROUP, key, strict=True)),
                **average_ci([seeds[s] for s in SEEDS]),
            }
        )
    return out


def probe_coverage(task, tables):
    states = {}
    for row in tables.get("training_cells", []):
        states[tuple(row["state"]), row["action"]] = row
    if task.agent in NEURAL:
        visit: Counter[tuple[int, ...]] = Counter()
        for row in tables["neural_training_states"]:
            s = tuple(row["state"])
            visit[s] += row["selections"]
            states[s, row["action"]] = row
    for label, (x, y, up) in PROBES.items():
        snap = opening_snapshot(x, y, up, CONDITIONS[task.condition])
        for bucket in (
            range(5) if task.feature in ("count", "unrelated_count") else (None,)
        ):
            if bucket is not None:
                snap["count_bucket"] = snap["unrelated_count_bin"] = bucket
            s = state_key(snap, task.feature)
            for action in snap["available_actions"]:
                r = states.get((s, action), {})
                yield dict(
                    probe=label,
                    feature_bin=bucket,
                    action=action,
                    opportunities=(
                        visit[s] if task.agent in NEURAL else r.get("state_visits", 0)
                    ),
                    selections=r.get("selections", 0),
                    updates=None if task.agent in NEURAL else r.get("updates", 0),
                )


def summarize(run, cfg, anchors, dest):
    evals = {}
    timing = []
    curve_points: defaultdict[tuple[str, str, str, int], dict[int, float]] = (
        defaultdict(dict)
    )
    rows = []
    checks: Counter[str] = Counter()
    with ExitStack() as stack:
        w = Outputs(dest, stack)

        def metric(t, label, value):
            if value is not None:
                rows.append({**asdict(t), "metric": label, "value": value})

        for task in tasks():
            folder = run / "records" / task.key
            rec = validated(folder, task, cfg["id"])
            keys = asdict(task)
            evals[task] = ev = rec["evaluation"]
            tr = rec["training"]
            tables = rec["tables"]
            if task.arm == "long":
                checkpoints = tables["long_learning_curve"]
                expected = list(range(200_000, 1_000_001, 200_000))
                if [r["checkpoint_decisions"] for r in checkpoints] != expected:
                    raise ValueError("missing longer-budget learning-curve point")
                for r in checkpoints:
                    curve_points[
                        task.agent, task.deck, task.condition, r["checkpoint_decisions"]
                    ][task.seed] = r["independent_eval_mean_return"]
            for r in tables.get("feature_bin_visits", []):
                metric(
                    task,
                    "input_bin_" + str(r["bin"]) + "_training_share",
                    r["decisions"] / tr["actual_transitions"],
                )
            transitions = tables.get("training_bin_transitions", [])
            for label in sorted({r["series"] for r in transitions}):
                lags = [r for r in transitions if r["series"] == label]
                denom = sum(r["transitions"] for r in lags)
                if denom != tr["actual_transitions"] - 1:
                    raise ValueError("missing consecutive count-bin observations")
                metric(
                    task,
                    label + "_same_bin_on_successive_decisions",
                    sum(
                        r["transitions"]
                        for r in lags
                        if r["previous_bin"] == r["next_bin"]
                    )
                    / denom,
                )
            execution = json.loads((folder / "execution.json").read_text())
            timing.append({**keys, **execution})
            checks.update(k for k, v in rec["checks"].items() if v)
            w.row(
                "run_details",
                {
                    **keys,
                    **tr,
                    **ev,
                    "value_updates": rec["extra"].get("value_updates"),
                    "optimizer_steps": rec["extra"].get("optimizer_steps"),
                    "fitted_policy_sha256": rec["extra"]["fitted_policy_sha256"],
                },
            )
            for name, table in tables.items():
                for r in table:
                    w.row(name, {**keys, **r})
            for r in probe_coverage(task, tables):
                w.row("training_probe_counts", {**keys, **r})
            for k, v in tr.items():
                metric(task, k, v)
            for k in ("value_updates", "optimizer_steps"):
                metric(task, k, rec["extra"].get(k))
            for a in ID_TO_ACTION.values():
                legal = ev[f"{a}_legal_opportunity_count"]
                metric(
                    task,
                    "evaluation_" + a + "_given_legal",
                    ev[a + "_count"] / legal if legal else None,
                )
            total = tables.get("training_totals")
            if total is None:
                count: Counter[tuple[str, str]] = Counter()
                for r in tables["training_exposure"]:
                    for k in ("chosen", "legal"):
                        count[r["action"], k] += r[k]
                total = [
                    dict(action=a, legal=count[a, "legal"], chosen=count[a, "chosen"])
                    for a in ID_TO_ACTION.values()
                ]
            for r in total:
                metric(task, "training_" + r["action"] + "_opportunities", r["legal"])
                if r["legal"]:
                    metric(
                        task,
                        "training_" + r["action"] + "_given_legal",
                        r["chosen"] / r["legal"],
                    )
            if tables.get("training_cells"):
                v = [z["updates"] for z in tables["training_cells"]]
                metric(task, "encountered_state_legal_action_cells", len(v))
                metric(
                    task,
                    "fraction_cells_without_update",
                    sum(n == 0 for n in v) / len(v),
                )
                metric(task, "median_updates_per_cell", float(np.median(v)))
            if task.feature in ("count", "unrelated_count") and tables.get(
                "training_cells"
            ):
                for b in range(5):
                    cells = [r for r in tables["training_cells"] if r["state"][-1] == b]
                    counts = [r["updates"] for r in cells]
                    w.row(
                        "training_bin_coverage",
                        {
                            **keys,
                            "feature_bin": b,
                            "encountered_states": len(
                                {tuple(r["state"]) for r in cells}
                            ),
                            "legal_state_action_cells": len(cells),
                            "selections": sum(r["selections"] for r in cells),
                            "updates": sum(counts),
                            "cells_without_update": sum(n == 0 for n in counts),
                            "median_updates_per_cell": float(np.median(counts))
                            if counts
                            else None,
                        },
                    )
            if tables.get("tie_evaluation"):
                z = tables["tie_evaluation"][0]
                reversal = {
                    (r["trajectory"], r["tie_order"]): r
                    for r in tables["tie_reversals"]
                }
                original = reversal["original", "original"]
                for trajectory in ("original", "reversed"):
                    alternative = reversal[trajectory, "reversed"]
                    for direction in (
                        "basic_hit_learner_stand",
                        "basic_stand_learner_hit",
                    ):
                        change = (
                            alternative[direction] / alternative["decisions"]
                            - original[direction] / original["decisions"]
                        )
                        metric(
                            task,
                            direction + "_rate_change_on_" + trajectory + "_trajectory",
                            change,
                        )
                metric(
                    task,
                    "alternative_tie_return_minus_original",
                    z["return_difference"],
                )
                metric(
                    task,
                    "tied_fraction_of_original_decisions",
                    z["original_tie_decisions"] / ev["evaluation_transitions"],
                )
        if checks != CONTROL_TOTALS:
            raise ValueError(f"control checks incomplete: {checks}")
        for t, ev in evals.items():
            if t.condition != "C3" or t.arm in ("split_context", "mc_exploration"):
                continue
            c1_task = Task(t.arm, t.agent, t.deck, "C1", t.seed, t.feature)
            basic_returns = [
                exact_return(
                    anchors[
                        key_for(
                            Task("reference", "basic_strategy_s17", t.deck, c, t.seed)
                        )
                    ]
                )
                for c in ("C1", "C3")
            ]
            dl = exact_return(ev) - exact_return(evals[c1_task])
            db = basic_returns[1] - basic_returns[0]
            base = exact_return(anchors[key_for(t, "hidden")]) - exact_return(
                anchors[key_for(c1_task, "hidden")]
            )
            w.row(
                "action_gains_by_seed",
                {
                    **asdict(t),
                    "condition": "C3_minus_C1",
                    "delta_learner": float(dl),
                    "delta_basic": float(db),
                    "capital_gamma": float(db - dl),
                    "base_200k_delta_learner": float(base),
                    "gain_difference_vs_base_200k": float(dl - base),
                },
            )
        for deck in DECKS:
            for agent in (*TABULAR, *NEURAL, "basic_strategy_s17"):
                for c in CONDITIONS:
                    primary_rows = [
                        anchors[key_for(Task("primary", agent, deck, c, s))]
                        for s in SEEDS
                    ]
                    for metric_name, values in (
                        ("absolute_return", [r["mean_return"] for r in primary_rows]),
                        *(
                            (
                                act + "_given_legal",
                                [
                                    r[act + "_count"]
                                    / r[act + "_legal_opportunity_count"]
                                    for r in primary_rows
                                    if r[act + "_legal_opportunity_count"]
                                ],
                            )
                            for act in ("double", "split")
                        ),
                    ):
                        if values:
                            w.row(
                                "primary_returns_and_action_use",
                                dict(
                                    agent=agent,
                                    deck=deck,
                                    condition=c,
                                    metric=metric_name,
                                    **average_ci(values),
                                ),
                            )
        if len(curve_points) != 60:
            raise ValueError("incomplete longer-budget curve")
        for (agent, deck, c, n), by_seed in sorted(curve_points.items()):
            if set(by_seed) != set(SEEDS):
                raise ValueError("missing learning-curve seed")
            w.row(
                "long_curve_summary",
                dict(
                    agent=agent,
                    deck=deck,
                    condition=c,
                    checkpoint_decisions=n,
                    **average_ci([by_seed[s] for s in SEEDS]),
                ),
            )
        rows.extend(contrast_rows(evals, anchors))
        for r in rows:
            w.row("seed_estimates", r)
        summary = aggregates(rows)
        for r in summary:
            w.row("seed_summary", r)
        exp = Path(cfg["primary"]) / "exports"
        for r in read_rows(exp / "diagnostic_summary.csv"):
            c = next(k for k, v in CONDITIONS.items() if v == r["condition"])
            t = Task("diagnostic", r["agent"], r["deck"], c, int(r["seed"]))
            basic = anchors[
                key_for(Task("reference", "basic_strategy_s17", t.deck, c, t.seed))
            ]
            w.row(
                "paired_and_direct_returns",
                {
                    **asdict(t),
                    "paired_current_round": r["paired_payoff_difference_per_round"],
                    "direct_basic_minus_learner": basic["mean_return"]
                    - anchors[key_for(t)]["mean_return"],
                    "identity_applies": t.deck == "infinite",
                },
            )
        matches: Counter[tuple[str, str, bool]] = Counter()
        for r in reference_rows(exp / "opening_first_action_states.csv"):
            matches[r["deck"], r["condition"], r["match"]] += 1
            w.row("reference_openings", r)
        expected_matches = {("finite_6deck", c, True): 540 for c in CONDITIONS}
        expected_matches.update(
            {
                ("infinite", c, True): n
                for c, n in (("C1", 260), ("C2", 260), ("C3", 330))
            }
        )
        if matches != expected_matches:
            raise ValueError(f"reference audit disagreement: {matches}")
        for agent in (*TABULAR, *NEURAL):
            vals = []
            for s in SEEDS:

                def gain(mode, agent, s):
                    return exact_return(
                        anchors[
                            key_for(Task("audit", agent, "finite_6deck", "C3", s), mode)
                        ]
                    ) - exact_return(
                        anchors[
                            key_for(Task("audit", agent, "finite_6deck", "C1", s), mode)
                        ]
                    )

                vals.append(
                    float(gain("running_count", agent, s) - gain("hidden", agent, s))
                )
            for label, subset in (
                ("negative", [v for v in vals if v < 0]),
                ("zero", [v for v in vals if v == 0]),
                ("positive", [v for v in vals if v > 0]),
            ):
                w.row(
                    "count_sign_magnitudes",
                    dict(
                        agent=agent,
                        sign=label,
                        n=len(subset),
                        mean_among_seeds=float(np.mean(subset)) if subset else None,
                    ),
                )
        for r in timing:
            w.row("execution_times", r)
    from .figures import draw

    draw(summary, dest)
    return dict(completed=len(evals), checks=dict(checks), table_rows=dict(w.counts))


def finalize(run, cfg, anchors):
    from .storage import freeze

    # Verify the original exports again before reading them for the analysis.
    freeze(run, Path(cfg["primary"]))
    final = run / "analysis"
    if final.exists():
        validate_analysis(run, cfg)
        return
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        dest = Path(tmp) / "analysis"
        dest.mkdir()
        report = summarize(run, cfg, anchors, dest)
        report.update(
            plan=cfg["id"],
            files={p.name: file_hash(p) for p in sorted(dest.iterdir())},
            scientific_records=record_signatures(run, cfg, deep=False),
        )
        validate_inventory(report)
        write_json(dest / "complete.json", report)
        os.rename(dest, final)


def record_signatures(run, cfg, *, deep=True):
    result = {}
    for task in tasks():
        folder = run / "records" / task.key
        if deep:
            validated(folder, task, cfg["id"])
        result[task.key] = json.loads((folder / "complete.json").read_text())["science"]
    return result


def validate_analysis(run, cfg):
    p = run / "analysis"
    report = json.loads((p / "complete.json").read_text())
    validate_inventory(report)
    if (
        report["plan"] != cfg["id"]
        or report["completed"] != len(tasks())
        or report["scientific_records"] != record_signatures(run, cfg)
        or not report["files"]
        or any(file_hash(p / k) != v for k, v in report["files"].items())
    ):
        raise ValueError("analysis files or underlying scientific results changed")
    return report
