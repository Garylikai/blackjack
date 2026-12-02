from __future__ import annotations

import unittest

from blackjack_rl.experiments.conditions import (
    ENGINE_EXTENSION_CONDITIONS,
    PRIMARY_CONDITIONS,
    PROTOCOL_ID,
)


class ProtocolConditionTests(unittest.TestCase):
    def test_protocol_identifier_describes_the_study(self):
        self.assertEqual(
            PROTOCOL_ID,
            "action_observability",
        )

    def test_primary_conditions_are_strictly_nested(self):
        c1 = PRIMARY_CONDITIONS["hit_stand"].rules
        c2 = PRIMARY_CONDITIONS["hit_stand_double"].rules
        c3 = PRIMARY_CONDITIONS["hit_stand_double_split"].rules

        self.assertFalse(c1.allow_double)
        self.assertFalse(c1.allow_split)
        self.assertTrue(c2.allow_double)
        self.assertFalse(c2.allow_split)
        self.assertTrue(c3.allow_double)
        self.assertTrue(c3.allow_split)

    def test_surrender_and_insurance_are_absent_from_primary(self):
        for condition in PRIMARY_CONDITIONS.values():
            self.assertFalse(condition.rules.allow_surrender)
            self.assertFalse(condition.rules.allow_insurance)
            self.assertFalse(condition.rules.late_surrender)

    def test_surrender_and_insurance_remain_testable_engine_extensions(self):
        surrender = ENGINE_EXTENSION_CONDITIONS[
            "hit_stand_double_split_surrender"
        ].rules
        insurance = ENGINE_EXTENSION_CONDITIONS[
            "hit_stand_double_split_insurance"
        ].rules
        self.assertTrue(surrender.allow_surrender)
        self.assertTrue(surrender.late_surrender)
        self.assertFalse(surrender.allow_insurance)
        self.assertFalse(insurance.allow_surrender)
        self.assertTrue(insurance.allow_insurance)


if __name__ == "__main__":
    unittest.main()
