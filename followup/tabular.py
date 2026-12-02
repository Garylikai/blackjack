"""Secondary tabular fits and read-only evaluation of original state–action tables."""

from collections import Counter, defaultdict
from random import Random

import numpy as np

from blackjack_rl.agents.tabular import (
    _behavior_action,
    _deterministic_greedy_action,
    _epsilon_greedy_action,
    _final_policy,
    _legal_ids,
)
from blackjack_rl.env import ACTION_IDS, ID_TO_ACTION, legal_action_ids_from_state
from blackjack_rl.experiments.conditions import deck_config, get_condition
from blackjack_rl.experiments.reference import (
    basic_strategy_policy_for_deck,
    threshold_17_policy,
)
from blackjack_rl.experiments.seeding import derive_seed

from .design import CONDITIONS
from .observations import Exposure, UnrelatedCountEngine, state_key

type State = tuple[int, ...]
type StateAction = tuple[State, int]


def engine_spec(task):
    cls, kwargs = deck_config(task.deck)
    return (UnrelatedCountEngine if task.feature == "unrelated_count" else cls), kwargs


class FrozenPolicy:
    def __init__(self, task, mapping, tie_states=()):
        self.name, self.feature = task.agent, task.feature
        self.mapping, self.tie_states = mapping, set(tie_states)
        self.metadata = {}
        self.fallback_decisions = 0
        self.tie_decisions = 0
        self.tie_audit: TieAudit | None = None
        self.eval_bins: Counter[int] = Counter()

    def choose(self, engine, snapshot, rng):
        key = state_key(snapshot, self.feature)
        self.tie_decisions += key in self.tie_states
        if self.feature in ("count", "unrelated_count"):
            self.eval_bins[key[-1]] += 1
        if key in self.mapping:
            action = self.mapping[key]
        else:
            self.fallback_decisions += 1
            action = ACTION_IDS[threshold_17_policy(snapshot, rng)]
        if self.tie_audit is not None:
            self.tie_audit.add(key, snapshot, action)
        return action


class TieAudit:
    """Count directional Hit/Stand disagreements at the same decisions and on the alternative trajectory."""

    def __init__(self, task, trajectory, policies):
        self.reference = basic_strategy_policy_for_deck(task.deck)
        self.reference_rng = Random(
            derive_seed(task.streams["evaluation"], "evaluation_reference")
        )
        self.trajectory, self.policies = trajectory, policies
        self.decisions = 0
        self.counts: Counter[tuple[str, str]] = Counter()

    def add(self, state, snapshot, played):
        basic = self.reference(snapshot, self.reference_rng)
        self.decisions += 1
        for name, policy in self.policies.items():
            # An unseen state uses the same threshold action under either tie order.
            selected = policy.mapping.get(state, played)
            if name == self.trajectory and selected != played:
                raise ValueError("recorded tie policy differs from the action played")
            action = ID_TO_ACTION[selected]
            if (basic, action) in (("hit", "stand"), ("stand", "hit")):
                self.counts[name, basic + "_to_" + action] += 1
            if selected != played:
                self.counts[name, "changed_from_played"] += 1

    def rows(self):
        return [
            dict(
                trajectory=self.trajectory,
                tie_order=name,
                decisions=self.decisions,
                basic_hit_learner_stand=self.counts[name, "hit_to_stand"],
                basic_stand_learner_hit=self.counts[name, "stand_to_hit"],
                actions_different_from_played=self.counts[name, "changed_from_played"],
            )
            for name in self.policies
        ]


def fit_table(task, budget, *, curve_interval=200_000, curve_rounds=0):
    """Use the primary action selection, update order, and end-of-round budget convention."""
    if task.agent not in ("mc", "sarsa", "off_policy_mc"):
        raise ValueError(task.agent)
    cls, kwargs = engine_spec(task)
    rules = get_condition(CONDITIONS[task.condition]).rules
    engine = cls(rules=rules, seed=task.streams["cards"], **kwargs)
    rng = Random(task.streams["algorithm"])
    q: defaultdict[State, np.ndarray] = defaultdict(lambda: np.zeros(4))
    selected: Counter[StateAction] = Counter()
    updated: Counter[StateAction] = Counter()
    returns: defaultdict[StateAction, float] = defaultdict(float)
    weights: defaultdict[StateAction, float] = defaultdict(float)
    squares: defaultdict[StateAction, float] = defaultdict(float)
    trace = Exposure()
    history = []
    next_checkpoint = curve_interval
    rounds = auto = 0
    while trace.total < budget:
        snap = engine.new_round(1)
        rounds += 1
        if snap["round_over"]:
            auto += 1
            continue
        trajectory = []
        next_action = None
        while not snap["round_over"]:
            state = state_key(snap, task.feature)
            legal = _legal_ids(snap)
            prob = 1.0
            if task.agent == "off_policy_mc":
                # Match the primary mean exploration probability over the requested decision budget.
                eps = (
                    0.15 - 0.10 * min(trace.total / max(1, budget - 1), 1.0)
                    if task.arm == "mc_exploration"
                    else 0.10
                )
                action, prob = _behavior_action(q, state, legal, eps, rng)
            else:
                action = (
                    next_action
                    if next_action is not None
                    else _epsilon_greedy_action(q, state, legal, 0.10, rng)
                )
            trace.add(snap, action, task.feature)
            key = (state, action)
            selected[key] += 1
            after = engine.step(ID_TO_ACTION[action])
            terminal = after["round_over"]
            reward = float(after["result"]["total_payout"]) if terminal else 0.0
            if task.agent == "sarsa":
                target = reward
                next_action = None
                if not terminal:
                    successor = state_key(after, task.feature)
                    next_action = _epsilon_greedy_action(
                        q, successor, _legal_ids(after), 0.10, rng
                    )
                    target += float(q[successor][next_action])
                q[state][action] += 0.10 * (target - q[state][action])
                updated[key] += 1
            else:
                trajectory.append((state, action, prob, legal))
            snap = after
        if task.agent == "mc":
            # Rewards are zero before settlement and the discount is one.
            seen = set()
            for state, action, _, _ in trajectory:
                key = (state, action)
                if key not in seen:
                    seen.add(key)
                    returns[key] += reward
                    updated[key] += 1
                    q[state][action] = returns[key] / updated[key]
        elif task.agent == "off_policy_mc":
            weight = 1.0
            for state, action, prob, legal in reversed(trajectory):
                key = (state, action)
                weights[key] += weight
                squares[key] += weight * weight
                updated[key] += 1
                q[state][action] += weight / weights[key] * (reward - q[state][action])
                if action != _deterministic_greedy_action(q, state, legal):
                    break
                weight /= prob
        if curve_rounds and trace.total >= next_checkpoint:
            from blackjack_rl.experiments.learning_curves import (
                evaluate_curve_checkpoint,
            )

            snapshot_policy, _, _ = _final_policy(q, updated, rules)
            checkpoint = evaluate_curve_checkpoint(
                policy=FrozenPolicy(task, snapshot_policy),
                engine_cls=cls,
                rules=rules,
                engine_kwargs=kwargs,
                training_seed=task.seed,
                checkpoint_decisions=next_checkpoint,
                actual_training_decisions=trace.total,
                episodes=curve_rounds,
            )
            history.append(
                dict(
                    checkpoint_decisions=next_checkpoint,
                    actual_training_decisions=trace.total,
                    **{
                        k: v
                        for k, v in checkpoint.items()
                        if k.startswith("independent_")
                    },
                )
            )
            next_checkpoint += curve_interval
    trace.history = history
    mapping, _, _ = _final_policy(q, updated, rules)
    records = [
        dict(
            state=list(s),
            q_values=q[s].tolist(),
            greedy_action=mapping.get(s),
            visit_counts=[updated[s, a] for a in range(4)],
            selection_counts=[selected[s, a] for a in range(4)],
        )
        for s in sorted(q)
    ]
    weight_rows = [
        dict(
            state=list(s),
            action=ID_TO_ACTION[a],
            sum_weight=w,
            sum_weight_squared=squares[s, a],
            effective_sample_size=w * w / squares[s, a],
        )
        for (s, a), w in sorted(weights.items())
    ]
    return (
        records,
        trace,
        dict(
            actual_transitions=trace.total,
            actual_training_episodes=rounds,
            decision_training_episodes=rounds - auto,
            auto_resolved_training_rounds=auto,
        ),
        weight_rows,
    )


def inspect_table(task, records):
    original, alternative, ties = {}, {}, set()
    cells = []
    exposure: Counter[tuple[str, str]] = Counter()
    bins: Counter[int] = Counter()
    for rec in records:
        s = tuple(rec["state"])
        n, u, values = rec["selection_counts"], rec["visit_counts"], rec["q_values"]
        if (
            len(s)
            != {"base": 10, "count": 11, "unrelated_count": 11, "split_context": 12}[
                task.feature
            ]
        ):
            raise ValueError("incorrect observation width")
        if (
            not all(len(v) == 4 for v in (n, u, values))
            or not np.isfinite(values).all()
        ):
            raise ValueError("invalid tabular state")
        if any(not isinstance(x, int) or x < 0 for x in [*n, *u]) or any(
            x > y for x, y in zip(u, n, strict=True)
        ):
            raise ValueError("invalid selection or update counts")
        legal = legal_action_ids_from_state(s)
        if any(n[a] or u[a] for a in range(4) if a not in legal):
            raise ValueError("illegal training counts")
        visits = sum(n)
        if task.feature in ("count", "unrelated_count"):
            bins[s[-1]] += visits
        eligible = [a for a in legal if u[a]]
        if eligible:
            best = max(values[a] for a in eligible)
            tied = [a for a in eligible if np.isclose(values[a], best)]
            original[s], alternative[s] = min(tied), max(tied)
            if len(tied) > 1:
                ties.add(s)
        if rec["greedy_action"] != original.get(s):
            raise ValueError(
                "reconstructed primary action differs from the saved action"
            )
        for a in legal:
            name = ID_TO_ACTION[a]
            exposure[name, "legal"] += visits
            exposure[name, "chosen"] += n[a]
            cells.append(
                dict(
                    state=list(s),
                    action=name,
                    state_visits=visits,
                    selections=n[a],
                    updates=u[a],
                    q=values[a],
                    greedy=(a == original.get(s)),
                    tied_winner=(s in ties and a in tied),
                )
            )
    return (
        FrozenPolicy(task, original, ties),
        FrozenPolicy(task, alternative, ties),
        {
            "training_cells": cells,
            "training_totals": [
                dict(action=a, legal=exposure[a, "legal"], chosen=exposure[a, "chosen"])
                for a in ACTION_IDS
            ],
            "feature_bin_visits": [dict(bin=b, decisions=bins[b]) for b in range(5)]
            if task.feature in ("count", "unrelated_count")
            else [],
        },
    )
