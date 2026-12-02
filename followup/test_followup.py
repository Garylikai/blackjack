"""Behavioral checks for the secondary comparisons, including parity with the original trainers."""

import csv
import gzip
from collections import Counter
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from blackjack_rl.agents.deep import train_maskable_ppo, train_masked_dqn
from blackjack_rl.agents.tabular import (
    train_first_visit_mc,
    train_off_policy_mc,
    train_sarsa,
)
from blackjack_rl.engine.base import BlackjackEngine
from blackjack_rl.engine.finite_shoe import FiniteDeckEngine
from blackjack_rl.experiments.conditions import deck_config, get_condition
from blackjack_rl.validation.opening_oracle import opening_snapshot

from .analysis import Outputs, aggregates, contrast_rows
from .design import CONDITIONS, PROBES, SEEDS, Task, tasks
from .neural import check_original_model, fit_neural, probe
from .observations import UnrelatedCountEngine, state_key
from .reference import reference_rows
from .storage import ROOT, assert_numbers, key_for
from .tabular import fit_table, inspect_table
from .workers import evaluate


def test_grid():
    grid = tasks()
    assert len({t.key for t in grid}) == 1440
    assert Counter(t.arm for t in grid) == {
        "tabular_audit": 640,
        "neural_replay": 320,
        "long": 240,
        "split_context": 40,
        "unrelated_count": 40,
        "slower_dqn_exploration": 40,
        "ppo_entropy": 40,
        "mc_exploration": 80,
    }
    for t in grid:
        if t.arm == "long":
            assert t.budget == 1_000_000 and t.condition in ("C1", "C3")


@pytest.mark.parametrize(
    ("name", "original"),
    [
        ("mc", train_first_visit_mc),
        ("off_policy_mc", train_off_policy_mc),
        ("sarsa", train_sarsa),
    ],
)
@pytest.mark.parametrize(
    ("deck", "feature"), [("infinite", "base"), ("finite_6deck", "count")]
)
def test_tabular_matches_original(name, original, deck, feature):
    t = Task("control", name, deck, "C3", 1001, feature)
    cls, kwargs = deck_config(deck)
    ref = original(
        transition_budget=700,
        seed=t.seed,
        engine_seed=t.streams["cards"],
        exploration_seed=t.streams["algorithm"],
        rules=get_condition(CONDITIONS[t.condition]).rules,
        engine_cls=cls,
        engine_kwargs=kwargs,
        observe_count=feature == "count",
    )
    records, trace, tr, _ = fit_table(t, 700)
    assert tr["actual_transitions"] == ref.metadata["transitions"] == trace.total
    assert tr["actual_training_episodes"] == ref.metadata["episodes"]
    assert {tuple(r["state"]) for r in records} == set(ref.q)
    for r in records:
        s = tuple(r["state"])
        assert np.array_equal(r["q_values"], ref.q[s])
        assert r["greedy_action"] == ref.policy.get(s)
        assert r["selection_counts"] == [
            ref.action_selection_counts.get((s, a), 0) for a in range(4)
        ]
        assert r["visit_counts"] == [ref.visit_counts.get((s, a), 0) for a in range(4)]


def test_split_context_is_public_and_counts_only_unfinished_pending_hands():
    engine = BlackjackEngine(rules=get_condition(CONDITIONS["C3"]).rules, seed=73)
    snap = engine.new_round(
        1, player_cards=[8, 8], dealer_cards=[6, 10], future_cards=[2, 3, 10, 10]
    )
    assert state_key(snap, "split_context")[-2:] == (0, 0)
    split = engine.step("split")
    assert state_key(split, "split_context")[-2:] == (0, 1)
    assert state_key(engine.step("stand"), "split_context")[-2:] == (1, 0)


def test_unrelated_feature_is_separate_from_cards_and_stable_until_a_decision():
    opts: dict[str, Any] = dict(
        rules=get_condition(CONDITIONS["C3"]).rules,
        seed=1004,
        num_decks=6,
        penetration=0.75,
    )
    a, b = FiniteDeckEngine(**opts), UnrelatedCountEngine(**opts)
    pairs: Counter[tuple[int, int]] = Counter()
    for _ in range(180):
        x, y = a.new_round(1), b.new_round(1)
        while not x["round_over"]:
            expected = (*state_key(x, "base"), y["unrelated_count_bin"])
            first_read = state_key(y, "unrelated_count")
            assert first_read == expected
            assert state_key(b.snapshot(), "unrelated_count") == first_read
            assert b.snapshot() == y
            assert {k: v for k, v in y.items() if k != "unrelated_count_bin"} == x
            bucket, hands, index = x["count_bucket"], x["hands"], x["active_index"]
            assert (
                isinstance(bucket, int)
                and isinstance(hands, list)
                and isinstance(index, int)
            )
            pairs[bucket, y["unrelated_count_bin"]] += 1
            take = "hit" if hands[index]["total"] < 17 else "stand"
            x, y = a.step(take), b.step(take)
        assert x["result"] == y["result"]
    assert any(i != j for i, j in pairs) and len({j for _, j in pairs}) >= 3


def test_tie_alternative_cannot_choose_unupdated_action():
    t = Task("tabular_audit", "sarsa", "infinite", "C3", 1001)
    snap = opening_snapshot(5, 6, 6, CONDITIONS["C3"])
    s = state_key(snap, "base")
    rec = dict(
        state=s,
        selection_counts=[4, 3, 0, 0],
        visit_counts=[4, 3, 0, 0],
        q_values=[0.0, 0.0, 99.0, 0.0],
        greedy_action=0,
    )
    first, last, stats = inspect_table(t, [rec])
    assert first.mapping[s] == 0 and last.mapping[s] == 1 and first.tie_states == {s}
    assert (
        next(r["legal"] for r in stats["training_totals"] if r["action"] == "double")
        == 7
    )
    with pytest.raises(ValueError):
        inspect_table(t, [{**rec, "greedy_action": 2}])


@pytest.mark.parametrize("agent", ["dqn", "ppo"])
@pytest.mark.parametrize(
    ("deck", "feature"), [("infinite", "base"), ("finite_6deck", "count")]
)
def test_neural_observers_leave_original_fit_unchanged(tmp_path, agent, deck, feature):
    t = Task("neural_replay", agent, deck, "C3", 1001, feature)
    opts = dict(
        transition_budget=256,
        seed=t.seed,
        algorithm_seed=t.streams["algorithm"],
        engine_seed=t.streams["cards"],
        rules=get_condition(CONDITIONS["C3"]).rules,
        engine_cls=deck_config(deck)[0],
        engine_kwargs=deck_config(deck)[1],
        observe_count=feature == "count",
        checkpoint_interval=128,
        curve_eval_episodes=16,
    )
    baseline = (
        train_masked_dqn(**opts, exploration_anneal_decisions=256)
        if agent == "dqn"
        else train_maskable_ppo(**opts, rollout_size=64)
    )
    path = tmp_path / "original.zip"
    baseline.save(str(path))
    new, trace, stats = fit_neural(
        t, 256, rollout=64, checkpoint_interval=128, curve_rounds=16
    )
    check_original_model(t, new.model, path)
    assert evaluate(t, baseline, 100) == evaluate(t, new, 100)
    assert stats["actual_transitions"] == 256 and new.metadata["optimizer_steps"] > 0
    assert sum(r["chosen"] for r in trace.tables()["training_exposure"]) == 256
    sources = trace.tables(states=True)["neural_action_selection"]
    choices = {
        m: sum(r["chosen"] for r in sources if r["selection"] == m)
        for m in {r["selection"] for r in sources}
    }
    if agent == "dqn":
        assert choices["uniform_warmup"] == 100
        assert choices["epsilon_random"] > 0 and choices["greedy"] > 0
    else:
        assert choices == {"ppo_sample": 256}
    assert sum(choices.values()) == 256
    assert all(0 <= r["chosen"] <= r["legal"] for r in sources)
    probed = probe(t, new)
    assert {r["probe"] for r in probed} == set(PROBES)
    assert sum(r["chosen"] for r in probed) == len(PROBES) * (
        5 if feature == "count" else 1
    )


@pytest.mark.parametrize(
    ("arm", "agent", "feature", "deck"),
    [
        ("split_context", "sarsa", "split_context", "infinite"),
        ("split_context", "mc", "split_context", "infinite"),
        ("unrelated_count", "mc", "unrelated_count", "finite_6deck"),
        ("mc_exploration", "off_policy_mc", "base", "finite_6deck"),
        ("long", "mc", "base", "infinite"),
    ],
)
def test_tabular_variants(arm, agent, feature, deck):
    t = Task(arm, agent, deck, "C3", 1002, feature)
    records, trace, training, weights = fit_table(
        t, 1100, curve_interval=500, curve_rounds=20 if arm == "long" else 0
    )
    policy, _, tables = inspect_table(t, records)
    assert training["actual_transitions"] == sum(
        r["chosen"] for r in tables["training_totals"]
    )
    assert evaluate(t, policy, 120)["eval_episodes"] == 120
    if weights:
        assert all(1 - 1e-9 <= r["effective_sample_size"] for r in weights)
    if feature == "unrelated_count":
        for what in ("real", "unrelated"):
            assert (
                sum(n for (s, _, _), n in trace.bin_transitions.items() if s == what)
                == trace.total - 1
            )
    if arm == "long":
        assert [r["checkpoint_decisions"] for r in trace.history] == [500, 1000]


def test_contrast_orientation_and_seed_unit():
    ev, anchors = {}, {}
    for s in SEEDS:
        for c, u, b, o, r in (
            ("C1", 0.10, 0.20, 0.03, 0.08),
            ("C3", 0.15, 0.40, 0.05, 0.13),
        ):
            t = Task("unrelated_count", "mc", "finite_6deck", c, s, "unrelated_count")
            ev[t] = {
                "mean_return": u,
                "eval_episodes": 100,
                "total_net_return": round(100 * u, 4),
            }
            anchors[key_for(t)] = {
                "mean_return": o,
                "eval_episodes": 100,
                "total_net_return": round(100 * o, 4),
            }
            anchors[key_for(t, "running_count")] = {
                "mean_return": r,
                "eval_episodes": 100,
                "total_net_return": round(100 * r, 4),
            }
            anchors[key_for(replace(t, agent="basic_strategy_s17", feature="base"))] = {
                "mean_return": b,
                "total_net_return": round(100 * b, 4),
                "eval_episodes": 100,
            }
    rows = contrast_rows(ev, anchors)
    m = {r["metric"]: r for r in aggregates(rows) if r["condition"] == "C3_minus_C1"}
    assert m["capital_gamma"]["mean"] == pytest.approx(0.15)
    assert m["change_in_learner_gain_vs_primary"]["mean"] == pytest.approx(0.03)
    assert m["unrelated_minus_real_interaction"]["mean"] == pytest.approx(0)
    with pytest.raises(ValueError):
        aggregates(rows[:-1])
    with pytest.raises(ValueError):
        assert_numbers({"x": ""}, {"x": 0}, ["x"], "missing")


def test_exact_openings_and_finite_chart(tmp_path):
    inp = ROOT / "results/exports/opening_first_action_states.csv.gz"
    out = tmp_path / "openings.csv"
    with gzip.open(inp, "rt") as src, out.open("w") as dst:
        rdr = csv.DictReader(src)
        assert rdr.fieldnames is not None
        w = csv.DictWriter(dst, fieldnames=rdr.fieldnames)
        w.writeheader()
        w.writerows(r for r in rdr if r["agent"] == "dqn" and r["seed"] == "1001")
    assert Counter(
        (r["condition"], r["evidence"], r["match"]) for r in reference_rows(out)
    ) == {
        ("C1", "exact_opening_oracle", True): 260,
        ("C2", "exact_opening_oracle", True): 260,
        ("C3", "exact_opening_oracle", True): 330,
        ("C1", "restricted_chart", True): 540,
        ("C2", "restricted_chart", True): 540,
        ("C3", "six_deck_chart", True): 540,
    }


def test_deterministic_compressed_exports(tmp_path):
    from contextlib import ExitStack

    contents = []
    for sub in ("a", "b"):
        dest = tmp_path / sub
        dest.mkdir()
        with ExitStack() as stack:
            w = Outputs(dest, stack)
            w.row("training_cells", dict(state=[1, 2], action="hit", updates=4))
        contents.append((dest / "training_cells.csv.gz").read_bytes())
    assert contents[0] == contents[1]


def test_record_is_resumable_and_changed_artifact_fails(tmp_path, monkeypatch):
    from . import workers
    from .storage import key_for

    t = Task("split_context", "mc", "infinite", "C3", 1001, "split_context")
    (tmp_path / "records").mkdir()
    func = workers.compute
    calls = []

    def small(*args):
        calls.append(1)
        return func(*args, budget=200, rounds=100, curve_rounds=0)

    monkeypatch.setattr(workers, "compute", small)
    cfg = {"id": "test"}
    workers.run_one(tmp_path, cfg, {key_for(t): {}}, t)
    workers.run_one(tmp_path, cfg, {key_for(t): {}}, t)
    assert len(calls) == 1
    out = tmp_path / "records" / t.key
    data = workers.validated(out, t, "test")
    assert data["evaluation"]["eval_episodes"] == 100
    with (out / "model.json.gz").open("ab") as h:
        h.write(b"X")
    with pytest.raises(ValueError, match="changed task"):
        workers.run_one(tmp_path, cfg, {key_for(t): {}}, t)


def test_both_comparisons_require_named_unique_csv_columns(tmp_path):
    from scripts.compare_blackjack_runs import csv_signature

    from .storage import scientific_signature

    path = tmp_path / "seed_estimates.csv"
    for header in ("", ",mean_return", "seed,  ", "seed,seed"):
        path.write_text(header + "\n1001,0.25\n", encoding="utf-8")
        for signature in (csv_signature, scientific_signature):
            with pytest.raises(ValueError, match="(?i)header"):
                signature(path)
    path.write_text("seed,mean_return\n1001,0.25\n", encoding="utf-8")
    assert csv_signature(path)["rows"] == scientific_signature(path)["rows"] == 1


def test_historical_check_disregards_only_administrative_fields(tmp_path):
    from .storage import scientific_signature

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("seed,mean_return,slurm_job_id\n1001,1.25,100\n1002,0,110\n")
    b.write_text("seed,mean_return,slurm_job_id\n1002,0,300\n1001,1.25,401\n")
    assert scientific_signature(a) == scientific_signature(b)
    b.write_text(b.read_text().replace("1.25", "1.5"))
    assert scientific_signature(a) != scientific_signature(b)


def test_ppo_entropy_and_dqn_schedule(monkeypatch):
    from stable_baselines3.common.base_class import BaseAlgorithm

    from . import neural

    # Inspect the constructed models on entry to learn, before any lengthy fits.
    observed = []

    def capture(self, *args, **kwargs):
        observed.append((self, kwargs["total_timesteps"]))
        raise StopIteration

    monkeypatch.setattr(neural.MaskedDQN, "learn", capture)
    from sb3_contrib import MaskablePPO

    monkeypatch.setattr(MaskablePPO, "learn", capture)
    for arm, agent, budget in (
        ("long", "dqn", 1_000_000),
        ("slower_dqn_exploration", "dqn", 200_000),
        ("ppo_entropy", "ppo", 200_000),
        ("long", "ppo", 1_000_000),
    ):
        t = Task(arm, agent, "infinite", "C3", 1001)
        with pytest.raises(StopIteration):
            neural.fit_neural(t, budget)
    assert all(isinstance(m, BaseAlgorithm) for m, _ in observed)
    assert [m.exploration_fraction * n for m, n in observed[:2]] == [20_000, 100_000]
    assert [m.ent_coef for m, _ in observed[2:]] == [0.01, 0.0]
    assert all(m.n_steps == 1600 for m, _ in observed[2:])


def test_slurm_controller_refuses_existing_primary_and_stops_on_preflight_failure(
    tmp_path,
):
    import os
    import subprocess
    import sys

    repo = ROOT
    primary, follow = tmp_path / "primary", tmp_path / "follow"
    primary.mkdir()
    env = {
        **os.environ,
        "BLACKJACK_SLURM_ACCOUNT": "test",
        "BLACKJACK_PYTHON": sys.executable,
    }
    command = [
        "bash",
        str(repo / "followup/submit.sh"),
        "fresh",
        str(primary),
        str(follow),
    ]
    p = subprocess.run(command, env=env, capture_output=True, text=True)
    assert p.returncode and "Refusing" in p.stderr
    primary.rmdir()
    fake = tmp_path / "sbatch"
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "${!#}" >> "$RECORDER"\nexit 9\n')
    fake.chmod(0o755)
    env.update(
        PATH=str(tmp_path) + ":" + os.environ["PATH"], RECORDER=str(tmp_path / "calls")
    )
    p = subprocess.run(command, env=env, capture_output=True, text=True)
    assert p.returncode == 9 and (tmp_path / "calls").read_text().splitlines() == [
        "preflight"
    ]


def test_tie_reversals_distinguish_the_same_state_from_a_different_trajectory():
    from random import Random

    from blackjack_rl.env import ACTION_IDS

    from .tabular import FrozenPolicy, TieAudit

    task = Task("tabular_audit", "q_learning", "infinite", "C1", 1001)
    hit = opening_snapshot(10, 6, 10, CONDITIONS["C1"])
    stand = opening_snapshot(10, 7, 6, CONDITIONS["C1"])
    s, h = ACTION_IDS["stand"], ACTION_IDS["hit"]
    states = [state_key(x, "base") for x in (hit, stand)]
    original = FrozenPolicy(task, dict.fromkeys(states, s), states)
    reverse = FrozenPolicy(task, dict.fromkeys(states, h), states)
    a = TieAudit(task, "original", {"original": original, "reversed": reverse})
    original.tie_audit = a
    for snapshot in (hit, hit, stand):
        assert original.choose(None, snapshot, Random(1)) == s
    left, right = a.rows()
    assert (left["basic_hit_learner_stand"], left["basic_stand_learner_hit"]) == (2, 0)
    assert (right["basic_hit_learner_stand"], right["basic_stand_learner_hit"]) == (
        0,
        1,
    )
    assert (
        left["decisions"]
        == right["decisions"]
        == right["actions_different_from_played"]
        == 3
    )


def test_long_prefix_checks_the_evaluation_seed_and_all_scientific_values():
    from .storage import check_curve_prefix

    expected = {
        "actual_training_decisions": "200001",
        "independent_eval_episodes": "2000",
        "independent_eval_seed": "1024",
        "independent_eval_mean_return": "-0.0125",
        "independent_eval_split_use_given_legal_rate": "",
    }
    observed = {
        "actual_training_decisions": 200001,
        "independent_eval_episodes": 2000,
        "independent_eval_seed": 1024,
        "independent_eval_mean_return": -0.0125,
        "independent_eval_split_use_given_legal_rate": None,
    }
    check_curve_prefix(observed, expected)
    for field in expected:
        with pytest.raises(ValueError, match="checkpoint"):
            check_curve_prefix({**observed, field: 255}, expected)
    with pytest.raises(ValueError, match="fields"):
        check_curve_prefix({}, expected)


def test_missing_output_cannot_be_removed_from_a_completion_record():
    from .outputs import CONTROL_TOTALS, FILES, TABLES, validate_inventory

    rows = dict.fromkeys(TABLES, 1)
    rows.update(
        run_details=1440,
        execution_times=1440,
        paired_and_direct_returns=720,
        long_learning_curve=1200,
        long_curve_summary=60,
        tie_evaluation=240,
        tie_reversals=720,
        count_sign_magnitudes=18,
        reference_openings=2470,
        neural_action_selection=8960,
        neural_probes=14240,
        training_probe_counts=41840,
    )
    report: dict[str, Any] = dict(
        files=dict.fromkeys(FILES, "hash"), table_rows=rows, checks=CONTROL_TOTALS
    )
    validate_inventory(report)
    for name in ("neural_probes.csv", "budget_effect.pdf"):
        with pytest.raises(ValueError, match="inventory"):
            validate_inventory(
                {
                    **report,
                    "files": {k: v for k, v in report["files"].items() if k != name},
                }
            )
    with pytest.raises(ValueError, match="number of rows"):
        validate_inventory({**report, "table_rows": {**rows, "tie_reversals": 719}})


def test_primary_bundle_rejects_an_analysis_made_from_other_inputs(tmp_path):
    import json

    from .storage import file_hash, primary_analysis_manifest, write_json

    spec = json.loads((ROOT / "results/provenance/analysis_manifest.json").read_text())
    for field in ("sha256", "input_sha256"):
        for name in spec[field]:
            p = (
                tmp_path / name
                if field == "sha256" or name.startswith("protocol/")
                else tmp_path / "exports" / name
            )
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("test input or output: " + name)
            spec[field][name] = file_hash(p)
    path = tmp_path / "analysis/analysis_manifest.json"
    write_json(path, spec)
    primary_analysis_manifest(tmp_path)
    with (tmp_path / "exports/learning_curves.csv").open("a") as h:
        h.write("additional row")
    with pytest.raises(ValueError, match="input changed"):
        primary_analysis_manifest(tmp_path)


def test_review_scheduler_visits_every_index_and_respects_small_pilot_arrays(tmp_path):
    import json
    import os
    import subprocess
    import sys

    primary, run = tmp_path / "primary", tmp_path / "secondary"
    fake = tmp_path / "sbatch"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json,os,pathlib,sys\n"
        "p=pathlib.Path(os.environ['BLACKJACK_PRIMARY_RUN']); r=pathlib.Path(os.environ['BLACKJACK_FOLLOWUP_RUN'])\n"
        "stage=sys.argv[-1]; opt=next((s for s in sys.argv if s.startswith('--array=')),'')\n"
        "with open(os.environ['SUBMISSIONS'],'a') as h: h.write(json.dumps([stage,opt,os.getenv('BLACKJACK_TASK_OFFSET'),os.getenv('BLACKJACK_PILOT_OFFSET')])+'\\n')\n"
        "if stage=='primary-prepare':\n"
        " (p/'protocol').mkdir(); (p/'protocol/tasks.jsonl').write_text('{}\\n'*1320)\n"
        "if stage=='prepare': (r/'tasks.json').write_text(json.dumps([None]*1440))\n"
        "if stage=='finalize': (r/'analysis').mkdir(); (r/'analysis/complete.json').write_text('{}')\n"
        "print('1234')\n"
    )
    fake.chmod(0o755)
    env = {
        **os.environ,
        "SUBMISSIONS": str(tmp_path / "submissions"),
        "PATH": str(tmp_path) + ":" + os.environ["PATH"],
        "BLACKJACK_SLURM_ACCOUNT": "test",
        "BLACKJACK_PYTHON": sys.executable,
        "ARRAY_TASKS_PER_JOB": "40",
        "MAX_CONCURRENT": "3",
    }

    def submit(mode):
        subprocess.run(
            ["bash", str(ROOT / "followup/submit.sh"), mode, str(primary), str(run)],
            env=env,
            capture_output=True,
            check=True,
        )

    submit("fresh")
    rows = [json.loads(r) for r in (tmp_path / "submissions").read_text().splitlines()]
    for stage, expected in (("primary-task", 1320), ("task", 1440)):
        indices: list[int] = []
        for name, opt, offset, _ in rows:
            if name == stage:
                end, limit = opt.split("-")[-1].split("%")
                assert int(limit) == 3
                indices.extend(range(int(offset), int(offset) + int(end) + 1))
        assert indices == list(range(expected))
    assert [r[0] for r in rows].index("pilot") < [r[0] for r in rows].index("task")
    # Stop after pilot submission to check grouping without scheduling the regular arrays again.
    (tmp_path / "submissions").write_text("")
    for f in ("analysis/analysis_manifest.json", "exports/export_manifest.json"):
        p = primary / f
        p.parent.mkdir(exist_ok=True)
        p.write_text("{}")
    env["ARRAY_TASKS_PER_JOB"] = "4"
    fake.write_text(
        fake.read_text().replace(
            "print('1234')", "if stage=='task': sys.exit(9)\nprint('1234')"
        )
    )
    with pytest.raises(subprocess.CalledProcessError) as failure:
        submit("fresh")
    assert b"Submitting pilot: offset=4" in failure.value.stdout
    rows = [json.loads(r) for r in (tmp_path / "submissions").read_text().splitlines()]
    assert [r[1:] for r in rows if r[0] == "pilot"] == [
        ["--array=0-3%3", None, "0"],
        ["--array=0-1%2", None, "4"],
    ]
    assert not any(r[0].startswith("primary-") for r in rows)


def test_resetting_the_unrelated_count_restarts_both_card_streams():
    task = Task("unrelated_count", "mc", "finite_6deck", "C3", 1001, "unrelated_count")

    def opening_bins(engine):
        observed = []
        for _ in range(36):
            snap = engine.new_round(1)
            while not snap["round_over"]:
                observed.append(
                    (
                        snap["dealer_upcard_value"],
                        snap["count_bucket"],
                        snap["unrelated_count_bin"],
                    )
                )
                snap = engine.step("stand")
            assert "unrelated_count_bin" not in engine.snapshot()
        return observed

    rules = get_condition(CONDITIONS["C3"]).rules
    changed = UnrelatedCountEngine(seed=919, rules=rules)
    opening_bins(changed)
    changed.reset_seed(task.streams["cards"])
    fresh = UnrelatedCountEngine(seed=task.streams["cards"], rules=rules)
    assert opening_bins(changed) == opening_bins(fresh)


def test_model_integrity_is_checked_before_secondary_work(tmp_path):
    from .storage import _verify_model_file, file_hash

    path = tmp_path / "ppo_final.zip"
    path.write_bytes(b"original model bytes")
    digest = file_hash(path)
    _verify_model_file(path, digest)
    path.write_bytes(b"different model data")
    with pytest.raises(ValueError, match="changed primary fitted model"):
        _verify_model_file(path, digest)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="primary fitted model"):
        _verify_model_file(path, file_hash(path))


def test_interrupted_preparation_resumes_without_overwriting_results(
    tmp_path, monkeypatch
):
    from . import storage

    config, anchors, manifest = {"id": "example"}, {"key": 123}, [{"seed": 1001}]
    original_write = storage.write_json

    def interrupted(path, value):
        if path.name == "plan.json":
            raise OSError("interrupted before final commit")
        original_write(path, value)

    monkeypatch.setattr(storage, "write_json", interrupted)
    with pytest.raises(OSError):
        storage._install_plan(tmp_path, config, anchors, manifest)
    assert not (tmp_path / "plan.json").exists()
    monkeypatch.setattr(storage, "write_json", original_write)
    with pytest.raises(ValueError, match="different inputs"):
        storage._install_plan(tmp_path, config, {"key": 321}, manifest)
    partial = tmp_path / "records/keep"
    partial.write_text("completed work")
    with pytest.raises(ValueError, match="output exists without its plan"):
        storage._install_plan(tmp_path, config, anchors, manifest)
    assert partial.read_text() == "completed work"
    partial.unlink()
    storage._install_plan(tmp_path, config, anchors, manifest)
    assert (tmp_path / "plan.json").is_file()


def test_neural_probe_validation_checks_coverage_and_probability_mass():
    from .outputs import validate_neural_probes

    t = Task("neural_replay", "ppo", "finite_6deck", "C1", 1001, "count")
    rows = [
        {
            "probe": p,
            "count_bin": b,
            "action": action,
            "quantity": "masked_probability",
            "player_first": x,
            "player_second": y,
            "dealer": up,
            "chosen": action == "stand",
            "value": 0.6 if action == "stand" else 0.4,
        }
        for p, (x, y, up) in PROBES.items()
        for b in range(5)
        for action in ("stand", "hit")
    ]
    validate_neural_probes(t, rows)
    with pytest.raises(ValueError, match="missing legal actions"):
        validate_neural_probes(t, rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        validate_neural_probes(t, rows[:-1] + [rows[0]])
    with pytest.raises(ValueError, match="sum to one"):
        validate_neural_probes(t, [{**rows[0], "value": 0.7}, *rows[1:]])
    with pytest.raises(ValueError, match="maximizing action"):
        validate_neural_probes(
            t, [{**rows[0], "chosen": False}, {**rows[1], "chosen": True}, *rows[2:]]
        )


def test_weights_cover_every_updated_cell_and_reproduce_effective_sample_size():
    from .outputs import validate_task_diagnostics

    t = Task("mc_exploration", "off_policy_mc", "finite_6deck", "C3", 1001)
    cells = [
        {"state": [1], "action": "double", "updates": 2},
        {"state": [1], "action": "hit", "updates": 0},
    ]
    row = {
        "state": [1],
        "action": "double",
        "sum_weight": 3.0,
        "sum_weight_squared": 5.0,
        "effective_sample_size": 1.8,
    }
    tables = {"training_cells": cells, "importance_weights": [row]}
    validate_task_diagnostics(t, tables)
    with pytest.raises(ValueError, match="missing weights"):
        validate_task_diagnostics(t, {**tables, "importance_weights": []})
    with pytest.raises(ValueError, match="effective sample size"):
        validate_task_diagnostics(
            t, {**tables, "importance_weights": [{**row, "effective_sample_size": 2.0}]}
        )
    with pytest.raises(ValueError, match="duplicate"):
        validate_task_diagnostics(t, {**tables, "importance_weights": [row, row]})


def test_long_curve_rejects_a_wrong_later_seed_or_missing_metric():
    from blackjack_rl.experiments.learning_curves import curve_evaluation_seed

    from .outputs import validate_long_curve

    task = Task("long", "mc", "finite_6deck", "C3", 1019)
    rows = [
        dict(
            checkpoint_decisions=n,
            actual_training_decisions=n + 1,
            independent_eval_episodes=2000,
            independent_eval_mean_return=-0.01,
            independent_eval_seed=curve_evaluation_seed(
                training_seed=task.seed, checkpoint_decisions=n
            ),
        )
        for n in range(200_000, 1_000_001, 200_000)
    ]
    validate_long_curve(task, rows, 1_000_001)
    for row in (
        {**rows[3], "independent_eval_seed": rows[0]["independent_eval_seed"]},
        {k: v for k, v in rows[3].items() if k != "independent_eval_mean_return"},
    ):
        with pytest.raises(ValueError, match="800000 decisions"):
            validate_long_curve(task, [*rows[:3], row, rows[4]], 1_000_001)
