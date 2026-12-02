"""The study grid is deterministic. One seed is one inferential unit."""

from dataclasses import asdict, dataclass
from itertools import product

from blackjack_rl.experiments.seeding import derive_seed

SEEDS = tuple(range(1001, 1021))
DECKS = ("infinite", "finite_6deck")
CONDITIONS = {
    "C1": "hit_stand",
    "C2": "hit_stand_double",
    "C3": "hit_stand_double_split",
}
TABULAR = ("mc", "off_policy_mc", "sarsa", "q_learning")
NEURAL = ("dqn", "ppo")
PRIMARY_BUDGET = 200_000
LONG_BUDGET = 1_000_000
EVAL_ROUNDS = 20_000
EARLY = 20_000
# Fixed before computing the follow-up results: player cards and dealer upcard.
PROBES = {
    "hard_11_v_6": (5, 6, 6),
    "hard_10_v_9": (4, 6, 9),
    "soft_18_v_6": (1, 7, 6),
    "hard_16_v_10": (10, 6, 10),
    "pair_8_v_6": (8, 8, 6),
    "pair_10_v_6": (10, 10, 6),
}


@dataclass(frozen=True)
class Task:
    arm: str
    agent: str
    deck: str
    condition: str
    seed: int
    feature: str = "base"

    @property
    def key(self):
        return "__".join(map(str, asdict(self).values()))

    @property
    def budget(self):
        return LONG_BUDGET if self.arm == "long" else PRIMARY_BUDGET

    @property
    def primary_mode(self):
        return "running_count" if self.feature == "count" else "hidden"

    @property
    def streams(self):
        return {
            k: derive_seed(self.seed, name)
            for k, name in {
                "cards": "training_cards",
                "algorithm": f"{self.agent}_algorithm",
                "evaluation": "terminal_evaluation",
            }.items()
        }


def tasks():
    out = []

    def add(arm, agents, decks, conditions, feature="base"):
        for agent, deck, cond, seed in product(agents, decks, conditions, SEEDS):
            out.append(Task(arm, agent, deck, cond, seed, feature))

    for arm, agents in (("tabular_audit", TABULAR), ("neural_replay", NEURAL)):
        add(arm, agents, DECKS, CONDITIONS)
        add(arm, agents, ("finite_6deck",), ("C1", "C3"), "count")
    add("long", ("mc", *NEURAL), DECKS, ("C1", "C3"))
    add("split_context", ("mc", "sarsa"), ("infinite",), ("C3",), "split_context")
    add("unrelated_count", ("mc",), ("finite_6deck",), ("C1", "C3"), "unrelated_count")
    add("slower_dqn_exploration", ("dqn",), ("infinite",), ("C1", "C3"))
    add("ppo_entropy", ("ppo",), ("infinite",), ("C1", "C3"))
    add("mc_exploration", ("off_policy_mc",), DECKS, ("C2", "C3"))
    if len(out) != 1440 or len({t.key for t in out}) != len(out):
        raise RuntimeError("unexpected study grid")
    return out


def pilot_indices():
    """Return full-study tasks that exercise both neural fits and new observation paths."""
    pilot = [
        Task("neural_replay", "dqn", "finite_6deck", "C3", 1001, "count"),
        Task("neural_replay", "ppo", "finite_6deck", "C3", 1001, "count"),
        Task("long", "dqn", "infinite", "C3", 1001),
        Task("long", "ppo", "infinite", "C3", 1001),
        Task("unrelated_count", "mc", "finite_6deck", "C3", 1001, "unrelated_count"),
        Task("split_context", "sarsa", "infinite", "C3", 1001, "split_context"),
    ]
    grid = tasks()
    return [grid.index(t) for t in pilot]
