import unittest

import pytest

from blackjack_rl.engine.base import BlackjackEngine, Rules
from blackjack_rl.engine.finite_shoe import FiniteDeckEngine
from blackjack_rl.experiments.conditions import PRIMARY_CONDITIONS, get_condition

BLACKJACK_SCENARIOS = [
    {
        "name": "player blackjack beats non-blackjack dealer",
        "player": [1, 13],  # A K
        "dealer": [10, 7],
        "expected_label": "blackjack",
        "expected_payout": 15.0,
        "round_over": True,
    },
    {
        "name": "player blackjack pushes dealer blackjack",
        "player": [1, 13],  # A K
        "dealer": [1, 13],  # A K
        "expected_label": "push",
        "expected_payout": 0.0,
        "round_over": True,
    },
    {
        "name": "dealer blackjack beats player non-blackjack",
        "player": [10, 9],
        "dealer": [1, 13],  # A K
        "expected_label": "dealer_blackjack",
        "expected_payout": -10.0,
        "round_over": True,
    },
]


def test_a_round_can_require_twenty_player_decisions_without_splits() -> None:
    engine = BlackjackEngine(rules=PRIMARY_CONDITIONS["hit_stand"].rules)
    snapshot = engine.new_round(
        player_cards=[1, 1], dealer_cards=[10, 7], future_cards=[1] * 20,
    )
    decisions = 0
    while not snapshot["round_over"]:
        snapshot = engine.step("hit")
        decisions += 1
    assert decisions == 20
    assert engine.state.hands[0].busted
    assert len(engine.state.hands[0].cards) == 22


ACTION_SCENARIOS = [
    {
        "name": "pair of eights can split",
        "player": [8, 8],
        "dealer": [6, 10],
        "expected_actions": ["hit", "stand", "double", "split", "surrender"],
        "insurance_available": False,
    },
    {
        "name": "non-pair cannot split",
        "player": [8, 9],
        "dealer": [6, 10],
        "expected_actions": ["hit", "stand", "double", "surrender"],
        "insurance_available": False,
    },
    {
        "name": "same ten-value cards can split",
        "player": [12, 13],  # Q K
        "dealer": [6, 10],
        "expected_actions": ["hit", "stand", "double", "split", "surrender"],
        "insurance_available": False,
    },
    {
        "name": "dealer ace offers insurance",
        "player": [9, 9],
        "dealer": [1, 6],
        "expected_actions": [],
        "insurance_available": True,
    },
    {
        "name": "dealer ten upcard does not offer insurance",
        "player": [9, 9],
        "dealer": [10, 6],
        "expected_actions": ["hit", "stand", "double", "split", "surrender"],
        "insurance_available": False,
    },
]


PAYOUT_SCENARIOS = [
    {
        "name": "player wins normally",
        "player": [10, 9],
        "dealer": [10, 7],
        "future_cards": [],
        "actions": ["stand"],
        "expected_label": "win",
        "expected_payout": 10.0,
    },
    {
        "name": "player loses normally",
        "player": [10, 6],
        "dealer": [10, 9],
        "future_cards": [],
        "actions": ["stand"],
        "expected_label": "lose",
        "expected_payout": -10.0,
    },
    {
        "name": "player pushes normally",
        "player": [10, 8],
        "dealer": [10, 8],
        "future_cards": [],
        "actions": ["stand"],
        "expected_label": "push",
        "expected_payout": 0.0,
    },
    {
        "name": "player busts after hit",
        "player": [10, 8],
        "dealer": [10, 7],
        "future_cards": [10],
        "actions": ["hit"],
        "expected_label": "bust",
        "expected_payout": -10.0,
    },
    {
        "name": "dealer busts after player stands",
        "player": [10, 8],
        "dealer": [10, 6],
        "future_cards": [8],
        "actions": ["stand"],
        "expected_label": "win",
        "expected_payout": 10.0,
    },
    {
        "name": "player surrenders",
        "player": [10, 6],
        "dealer": [10, 7],
        "future_cards": [],
        "actions": ["surrender"],
        "expected_label": "surrender",
        "expected_payout": -5.0,
    },
    {
        "name": "double win pays double bet",
        "player": [5, 6],
        "dealer": [10, 7],
        "future_cards": [10],
        "actions": ["double"],
        "expected_label": "win",
        "expected_payout": 20.0,
    },
    {
        "name": "double lose loses double bet",
        "player": [5, 6],
        "dealer": [10, 9],
        "future_cards": [2],
        "actions": ["double"],
        "expected_label": "lose",
        "expected_payout": -20.0,
    },
    {
        "name": "double bust loses double bet",
        "player": [10, 6],
        "dealer": [10, 7],
        "future_cards": [10],
        "actions": ["double"],
        "expected_label": "bust",
        "expected_payout": -20.0,
    },
]


class TestBlackjackScenarios(unittest.TestCase):
    def test_blackjack_payout_scenarios(self):
        for scenario in BLACKJACK_SCENARIOS:
            with self.subTest(scenario=scenario["name"]):
                engine = BlackjackEngine(rules=Rules(allow_insurance=False))
                snap = engine.new_round(
                    bet=10,
                    player_cards=scenario["player"],
                    dealer_cards=scenario["dealer"],
                )

                self.assertEqual(snap["round_over"], scenario["round_over"])
                self.assertEqual(
                    snap["result"]["outcome_labels"],
                    [scenario["expected_label"]],
                )
                self.assertEqual(
                    snap["result"]["total_payout"],
                    scenario["expected_payout"],
                )
                self.assertEqual(snap["result"]["player_hands"], snap["hands"])
                self.assertTrue(all(hand["finished"] for hand in snap["hands"]))

    def test_available_action_scenarios(self):
        for scenario in ACTION_SCENARIOS:
            with self.subTest(scenario=scenario["name"]):
                engine = BlackjackEngine(rules=Rules(allow_insurance=True, allow_surrender=True, late_surrender=True))
                snap = engine.new_round(
                    bet=10,
                    player_cards=scenario["player"],
                    dealer_cards=scenario["dealer"],
                )

                self.assertEqual(
                    set(snap["available_actions"]),
                    set(scenario["expected_actions"]),
                )
                self.assertEqual(
                    snap["insurance_available"],
                    scenario["insurance_available"],
                )

    def test_two_card_twenty_one_after_split_is_not_natural_blackjack(self):
        engine = BlackjackEngine(rules=Rules(allow_insurance=False))

        snap = engine.new_round(
            bet=10,
            player_cards=[1, 1],
            dealer_cards=[10, 7],
        )
        self.assertIn("split", snap["available_actions"])

        snap = engine.step("split")

        for hand in snap["hands"]:
            if hand["total"] == 21:
                self.assertFalse(hand["is_blackjack"])

    def test_payout_scenarios(self):
        for scenario in PAYOUT_SCENARIOS:
            with self.subTest(scenario=scenario["name"]):
                engine = BlackjackEngine(rules=Rules(allow_surrender=True, late_surrender=True))
                snap = engine.new_round(
                    bet=10,
                    player_cards=scenario["player"],
                    dealer_cards=scenario["dealer"],
                    future_cards=scenario["future_cards"],
                )

                for action in scenario["actions"]:
                    snap = engine.step(action)

                self.assertTrue(snap["round_over"])
                self.assertEqual(
                    snap["result"]["outcome_labels"],
                    [scenario["expected_label"]],
                )
                self.assertEqual(
                    snap["result"]["total_payout"],
                    scenario["expected_payout"],
                )
                self.assertEqual(snap["result"]["player_hands"], snap["hands"])
                self.assertTrue(all(hand["finished"] for hand in snap["hands"]))


@pytest.mark.parametrize("engine_cls", [BlackjackEngine, FiniteDeckEngine])
@pytest.mark.parametrize("condition", tuple(PRIMARY_CONDITIONS))
@pytest.mark.parametrize("player,dealer,payout", [
    ([1, 10], [9, 7], 1.5),
    ([9, 7], [10, 1], -1.0),
    ([1, 10], [1, 10], 0.0),
])
def test_auto_resolved_terminal_hands_match_the_round_result(
    engine_cls, condition: str, player: list[int], dealer: list[int], payout: float,
) -> None:
    engine = engine_cls(rules=get_condition(condition).rules, seed=1001)
    snap = engine.new_round(player_cards=player, dealer_cards=dealer)
    assert snap["round_over"] is True
    assert snap["available_actions"] == []
    assert snap["result"]["total_payout"] == payout
    assert all(hand["finished"] for hand in snap["hands"])
    assert snap["result"]["player_hands"] == snap["hands"]
    # A later round cannot mutate the completed result returned to a caller.
    saved_hands = snap["result"]["player_hands"]
    engine.new_round(player_cards=[8, 9], dealer_cards=[10, 7])
    assert saved_hands == snap["hands"]
    assert saved_hands[0]["finished"] is True


@pytest.mark.parametrize("engine_cls", [BlackjackEngine, FiniteDeckEngine])
@pytest.mark.parametrize("take_insurance", [False, True])
@pytest.mark.parametrize("peek_for_blackjack", [False, True])
@pytest.mark.parametrize("dealer_hole", [9, 10])
def test_player_natural_after_insurance_has_consistent_terminal_hands(
    engine_cls, take_insurance: bool, peek_for_blackjack: bool, dealer_hole: int,
) -> None:
    # Insurance remains an inactive, tested engine extension in the study.
    engine = engine_cls(
        rules=Rules(allow_insurance=True, peek_for_blackjack=peek_for_blackjack),
        seed=1001,
    )
    snap = engine.new_round(player_cards=[1, 10], dealer_cards=[1, dealer_hole])
    assert snap["round_over"] is False and snap["insurance_available"] is True
    assert snap["available_actions"] == []
    assert snap["dealer_cards"] == ["A"]
    assert snap["result"] is None
    snap = engine.take_insurance(take_insurance)
    assert snap["round_over"] is True
    main_payoff = 0.0 if dealer_hole == 10 else 1.5
    insurance_payoff = (1.0 if dealer_hole == 10 else -0.5) if take_insurance else 0.0
    assert snap["result"]["hand_payouts"] == [main_payoff]
    assert snap["result"]["insurance_payout"] == insurance_payoff
    assert snap["result"]["total_payout"] == main_payoff + insurance_payoff
    assert all(hand["finished"] for hand in snap["hands"])
    assert snap["result"]["player_hands"] == snap["hands"]


@pytest.mark.parametrize("engine_cls", [BlackjackEngine, FiniteDeckEngine])
@pytest.mark.parametrize("dealer, insurance, main_payoff, insurance_payoff", [
    ([1, 10], None, -1.0, 0.0),
    ([10, 1], None, -1.0, 0.0),
    ([1, 9], None, -0.5, 0.0),
    ([10, 6], None, -0.5, 0.0),
    ([1, 10], False, -1.0, 0.0),
    ([1, 10], True, -1.0, 1.0),
    ([1, 9], False, -0.5, 0.0),
    ([1, 9], True, -0.5, -0.5),
])
def test_late_surrender_without_peeking_keeps_insurance_separate(
    engine_cls, dealer: list[int], insurance: bool | None,
    main_payoff: float, insurance_payoff: float,
) -> None:
    engine = engine_cls(
        rules=Rules(
            peek_for_blackjack=False, allow_surrender=True,
            late_surrender=True, allow_insurance=insurance is not None,
        ),
        seed=1001,
    )
    snap = engine.new_round(player_cards=[10, 6], dealer_cards=dealer)
    if insurance is not None:
        snap = engine.take_insurance(insurance)
    assert snap["round_over"] is False
    assert snap["dealer_cards"] == ["A" if dealer[0] == 1 else "10"]
    assert "surrender" in snap["available_actions"]
    snap = engine.step("surrender")
    assert snap["round_over"] is True
    assert snap["result"]["hand_payouts"] == [main_payoff]
    assert snap["result"]["insurance_payout"] == insurance_payoff
    assert snap["result"]["total_payout"] == main_payoff + insurance_payoff
    assert snap["result"]["outcome_labels"] == [
        "dealer_blackjack" if main_payoff == -1.0 else "surrender",
    ]
    assert all(hand["finished"] for hand in snap["hands"])
    assert snap["result"]["player_hands"] == snap["hands"]


if __name__ == "__main__":
    unittest.main()
