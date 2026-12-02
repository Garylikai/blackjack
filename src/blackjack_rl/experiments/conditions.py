"""Prespecified experiment definitions for the publication study."""

from __future__ import annotations

from dataclasses import dataclass

from blackjack_rl.engine.base import BlackjackEngine, Rules
from blackjack_rl.engine.finite_shoe import FiniteDeckEngine

PROTOCOL_ID = "action_observability"
ANALYSIS_ID = "seed_level_analysis"
DECKS = ("infinite", "finite_6deck")
OBSERVATION_MODES = ("hidden", "running_count")
RUN_SEEDS = tuple(range(1001, 1021))
EngineType = type[BlackjackEngine]


@dataclass(frozen=True)
class ExperimentCondition:
    name: str
    label: str
    rules: Rules
    role: str
    complexity_step: int | None

    @property
    def is_primary(self) -> bool:
        return self.role == "primary_action_complexity"


PRIMARY_CONDITIONS: dict[str, ExperimentCondition] = {
    "hit_stand": ExperimentCondition(
        name="hit_stand",
        label="C1: Hit / Stand",
        role="primary_action_complexity",
        complexity_step=1,
        rules=Rules(
            allow_double=False,
            allow_split=False,
            allow_surrender=False,
            allow_insurance=False,
        ),
    ),
    "hit_stand_double": ExperimentCondition(
        name="hit_stand_double",
        label="C2: Hit / Stand / Double",
        role="primary_action_complexity",
        complexity_step=2,
        rules=Rules(
            allow_double=True,
            allow_split=False,
            allow_surrender=False,
            allow_insurance=False,
        ),
    ),
    "hit_stand_double_split": ExperimentCondition(
        name="hit_stand_double_split",
        label="C3: Hit / Stand / Double / Split",
        role="primary_action_complexity",
        complexity_step=3,
        rules=Rules(
            allow_double=True,
            allow_split=True,
            allow_surrender=False,
            allow_insurance=False,
        ),
    ),
}


ENGINE_EXTENSION_CONDITIONS: dict[str, ExperimentCondition] = {
    "hit_stand_double_split_surrender": ExperimentCondition(
        name="hit_stand_double_split_surrender",
        label="C3 + Surrender",
        role="engine_rule_extension",
        complexity_step=None,
        rules=Rules(
            allow_double=True,
            allow_split=True,
            allow_surrender=True,
            late_surrender=True,
            allow_insurance=False,
        ),
    ),
    "hit_stand_double_split_insurance": ExperimentCondition(
        name="hit_stand_double_split_insurance",
        label="C3 + Insurance",
        role="engine_rule_extension",
        complexity_step=None,
        rules=Rules(
            allow_double=True,
            allow_split=True,
            allow_surrender=False,
            allow_insurance=True,
        ),
    ),
    "full_extended_rules": ExperimentCondition(
        name="full_extended_rules",
        label="C3 + Surrender + Insurance",
        role="engine_rule_extension",
        complexity_step=None,
        rules=Rules(
            allow_double=True,
            allow_split=True,
            allow_surrender=True,
            late_surrender=True,
            allow_insurance=True,
        ),
    ),
}

CONDITIONS = {**PRIMARY_CONDITIONS, **ENGINE_EXTENSION_CONDITIONS}


def get_condition(name: str) -> ExperimentCondition:
    try:
        return CONDITIONS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown condition {name!r}; choose from {sorted(CONDITIONS)}"
        ) from exc


def deck_config(deck: str) -> tuple[EngineType, dict[str, object]]:
    if deck == "infinite":
        return BlackjackEngine, {}
    if deck == "finite_6deck":
        return FiniteDeckEngine, {
            "num_decks": 6,
            "penetration": 0.75,
        }
    raise ValueError(f"unknown deck {deck!r}; choose from {DECKS}")


def validate_primary_rules(rules: Rules) -> None:
    """Reject engine-extension actions in the four-action study interface."""
    if rules.allow_surrender or rules.allow_insurance:
        raise ValueError(
            "The formal study supports Hit/Stand/Double/Split only; "
            "Surrender and Insurance are inactive engine extensions"
        )
