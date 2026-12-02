"""Compute the ten display CSVs from the archived secondary results."""

from __future__ import annotations

import csv
import gzip
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from scipy.stats import t

AGENTS = ("mc", "off_policy_mc", "sarsa", "q_learning", "dqn", "ppo")
DECKS = ("infinite", "finite_6deck")
SEEDS = set(range(1001, 1021))
PROBES = {
    "hard_11_v_6": (5, 6, 6),
    "hard_10_v_9": (4, 6, 9),
    "soft_18_v_6": (1, 7, 6),
    "hard_16_v_10": (10, 6, 10),
    "pair_8_v_6": (8, 8, 6),
    "pair_10_v_6": (10, 10, 6),
}


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def save(path, records):
    it = iter(records)
    first = next(it)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(it)


def interval(values):
    values = list(values)
    if len(values) != 20 or not all(map(math.isfinite, values)):
        raise ValueError("Expected 20 finite seed estimates.")
    m = st.fmean(values)
    half = t.ppf(0.975, 19) * st.stdev(values) / math.sqrt(20)
    return {"mean": m, "ci95_low": m - half, "ci95_high": m + half}


def bin_records(collection, bin_field, key):
    return [
        r
        for r in collection
        if (r["arm"], r["agent"], r["condition"], r["feature"], int(r[bin_field]))
        == key
    ]


def build(secondary: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for r in rows(secondary / "seed_summary.csv"):
        k = tuple(
            r[x] for x in ("arm", "agent", "deck", "condition", "feature", "metric")
        )
        if k in summaries or int(r["n_seeds"]) != 20:
            raise ValueError(f"Invalid summary group: {k}")
        summaries[k] = {col: float(r[col]) for col in ("mean", "ci95_low", "ci95_high")}

    def summary(arm, a, d, c, f, metric):
        return summaries[arm, a, d, c, f, metric]

    def fields(prefix, v):
        return {prefix + "_" + col: num for col, num in v.items()}

    raw = list(rows(secondary / "run_details.csv"))
    keys = ("arm", "agent", "deck", "condition", "feature")
    grouped = defaultdict(dict)
    for r in raw:
        k = tuple(r[x] for x in keys)
        seed = int(r["seed"])
        if seed in grouped[k]:
            raise ValueError(f"Duplicate seed: {k}, {seed}")
        grouped[k][seed] = r
    if len(raw) != 1440 or any(set(rs) != SEEDS for rs in grouped.values()):
        raise ValueError("Incomplete study design.")
    vals = {
        (r["agent"], r["deck"], r["condition"], r["metric"]): float(r["mean"])
        for r in rows(secondary / "primary_returns_and_action_use.csv")
    }
    overview, longer, exposure, controls, rates = [], [], [], [], []
    for d in DECKS:
        for a in (*AGENTS, "basic_strategy_s17"):
            line = {"deck": d, "agent": a}
            for c in ("C1", "C2", "C3"):
                line["return_" + c] = vals[a, d, c, "absolute_return"]
            for c, act in (("C2", "double"), ("C3", "double"), ("C3", "split")):
                line[act + "_given_legal_" + c] = vals[a, d, c, act + "_given_legal"]
            overview.append(line)
        for a in AGENTS:
            arm = "neural_replay" if a in ("dqn", "ppo") else "tabular_audit"
            for c in ("C1", "C2", "C3"):
                vals20 = grouped[arm, a, d, c, "base"].values()
                line = {"deck": d, "agent": a, "condition": c}
                for m in (
                    "actual_training_episodes",
                    "decision_training_episodes",
                    "training_double_opportunities",
                    "training_split_opportunities",
                    "value_updates",
                    "optimizer_steps",
                ):
                    line[m] = summaries.get((arm, a, d, c, "base", m), {}).get(
                        "mean", ""
                    )
                exposure.append(line)
                if a in ("dqn", "ppo") and c != "C1":
                    rates.append(
                        {
                            "deck": d,
                            "agent": a,
                            "condition": c,
                            **fields(
                                "train",
                                summary(
                                    arm, a, d, c, "base", "training_double_given_legal"
                                ),
                            ),
                            **fields(
                                "final",
                                summary(
                                    arm,
                                    a,
                                    d,
                                    c,
                                    "base",
                                    "evaluation_double_given_legal",
                                ),
                            ),
                            "final_double_total": sum(
                                int(r["double_count"]) for r in vals20
                            ),
                            "final_double_legal_total": sum(
                                int(r["double_legal_opportunity_count"]) for r in vals20
                            ),
                        }
                    )
        for a in ("mc", "dqn", "ppo"):
            k = ("long", a, d)
            line = {"deck": d, "agent": a}
            for c in ("C1", "C3"):
                line["return_" + c] = summary(*k, c, "base", "absolute_return")["mean"]
            for m in (
                "delta_learner",
                "change_in_learner_gain_vs_primary",
                "capital_gamma",
            ):
                line.update(fields(m, summary(*k, "C3_minus_C1", "base", m)))
            longer.append(line)
    for (arm, a, d, c, f, metric), entry in summaries.items():
        if arm in (
            "split_context",
            "unrelated_count",
            "slower_dqn_exploration",
            "ppo_entropy",
            "mc_exploration",
        ):
            if metric in (
                "absolute_return",
                "return_minus_primary",
                "return_minus_real_count",
                "real_count_interaction",
                "unrelated_minus_real_interaction",
                "delta_learner",
                "change_in_learner_gain_vs_primary",
            ):
                controls.append(
                    dict(
                        arm=arm,
                        agent=a,
                        deck=d,
                        condition=c,
                        feature=f,
                        metric=metric,
                        **entry,
                    )
                )
    save(dest / "returns_and_actions.csv", overview)
    save(dest / "training_experience.csv", exposure)
    save(dest / "long_budget.csv", longer)
    save(dest / "control_effects.csv", controls)
    save(dest / "neural_double_rates.csv", rates)

    entries = defaultdict(list)
    for r in rows(secondary / "neural_probes.csv"):
        if (
            r["arm"] == "neural_replay"
            and r["feature"] == "base"
            and r["condition"] == "C3"
        ):
            entries[r["deck"], r["agent"], r["probe"], r["action"]].append(r)
    probes = list(rows(secondary / "training_probe_counts.csv"))
    counts = defaultdict(dict)
    for r in probes:
        if (
            r["arm"] == "neural_replay"
            and r["condition"] == "C3"
            and r["feature"] == "base"
        ):
            counts[r["deck"], r["agent"], r["probe"], r["action"]][int(r["seed"])] = r
    probe_rows = []
    for k, z in entries.items():
        h = counts[k]
        if set(h) != SEEDS or {int(r["seed"]) for r in z} != SEEDS or len(z) != 20:
            raise ValueError("Incomplete fixed-hand probe.")
        probe_rows.append(
            dict(
                zip(("deck", "agent", "probe", "action"), k, strict=True),
                quantity=z[0]["quantity"],
                **interval(float(r["value"]) for r in z),
                fitted_choices=sum(r["chosen"] == "True" for r in z),
                opportunities=sum(int(r["opportunities"]) for r in h.values()),
                selections=sum(int(r["selections"]) for r in h.values()),
            )
        )
    save(dest / "opening_hand_probes.csv", probe_rows)

    # Each fit contributes one bin-share estimate, even if it visited the bin relatively rarely.
    visits = list(rows(secondary / "feature_bin_visits.csv"))
    cover = list(rows(secondary / "training_bin_coverage.csv"))
    bin_rows = []
    for c in ("C1", "C3"):
        for feature, arm in (
            ("count", "tabular_audit"),
            ("unrelated_count", "unrelated_count"),
        ):
            fits = grouped[arm, "mc", "finite_6deck", c, feature]
            for b in range(5):
                key = (arm, "mc", c, feature, b)
                vb = bin_records(visits, "bin", key)
                cb = bin_records(cover, "feature_bin", key)
                if any(
                    {int(r["seed"]) for r in z} != SEEDS or len(z) != 20
                    for z in (vb, cb)
                ):
                    raise ValueError("Incomplete bin coverage.")
                bin_rows.append(
                    dict(
                        condition=c,
                        feature=feature,
                        bin=b,
                        training_share=st.fmean(
                            int(r["decisions"])
                            / int(fits[int(r["seed"])]["actual_transitions"])
                            for r in vb
                        ),
                        legal_cells=st.fmean(
                            int(r["legal_state_action_cells"]) for r in cb
                        ),
                        median_updates_per_cell=st.fmean(
                            float(r["median_updates_per_cell"]) for r in cb
                        ),
                    )
                )
    save(dest / "count_bin_coverage.csv", bin_rows)

    # Probe states use the full base observation, not just the player total and upcard.
    probe_states = {}
    for label, (first, second, up) in PROBES.items():
        soft = int(first == 1 or second == 1)
        state = [
            first + second + 10 * soft,
            up,
            soft,
            1,
            int(first == second),
            0,
            0,
            0,
            1,
            0,
        ]
        probe_states[tuple(state)] = label
    weights = {}
    for r in rows(secondary / "importance_weights.csv.gz"):
        if r["condition"] == "C3" and (
            probe := probe_states.get(tuple(json.loads(r["state"])))
        ):
            weights[r["deck"], int(r["seed"]), probe, r["action"]] = float(
                r["effective_sample_size"]
            )
    off = defaultdict(list)
    for r in probes:
        if (
            r["agent"] == "off_policy_mc"
            and r["condition"] == "C3"
            and r["feature"] == "base"
            and r["action"] in ("double", "split")
        ):
            off[r["deck"], r["arm"], r["probe"], r["action"]].append(r)
    off_rows = []
    for (d, arm, probe, act), z in off.items():
        if {int(r["seed"]) for r in z} != SEEDS or len(z) != 20:
            raise ValueError("Incomplete off-policy probe.")
        ess = []
        if arm == "mc_exploration":
            ess = [
                weights[d, int(r["seed"]), probe, act]
                for r in z
                if int(r["updates"]) > 0
            ]
        off_rows.append(
            dict(
                deck=d,
                arm=arm,
                probe=probe,
                action=act,
                opportunities=sum(int(r["opportunities"]) for r in z),
                selections=sum(int(r["selections"]) for r in z),
                updates=sum(int(r["updates"]) for r in z),
                seeds_with_update=sum(int(r["updates"]) > 0 for r in z),
                median_effective_sample_size=st.median(ess) if ess else "",
            )
        )
    save(dest / "off_policy_update_probes.csv", off_rows)

    times = defaultdict(list)
    for r in rows(secondary / "execution_times.csv"):
        times[r["arm"]].append(float(r["seconds"]))
    save(
        dest / "followup_task_times.csv",
        (
            dict(
                arm=k,
                tasks=len(v),
                median_seconds=st.median(v),
                max_seconds=max(v),
                total_hours=sum(v) / 3600,
            )
            for k, v in times.items()
        ),
    )
    paired = defaultdict(list)
    for r in rows(secondary / "paired_and_direct_returns.csv"):
        paired[r["deck"], r["condition"], r["agent"]].append(r)
    differences = []
    for (d, c, a), z in paired.items():
        if {int(r["seed"]) for r in z} != SEEDS:
            raise ValueError("Incomplete decision comparison.")
        u = [float(r["paired_current_round"]) for r in z]
        v = [float(r["direct_basic_minus_learner"]) for r in z]
        differences.append(
            dict(
                deck=d,
                condition=c,
                agent=a,
                **fields("paired", interval(u)),
                **fields("direct", interval(v)),
                **fields(
                    "paired_minus_direct",
                    interval(i - j for i, j in zip(u, v, strict=True)),
                ),
            )
        )
    save(dest / "paired_and_direct_summary.csv", differences)
